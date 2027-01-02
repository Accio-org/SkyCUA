"""TP=1 dense Qwen3.5. Split packed *weights* into views, never merge a delta.

Each private projection thus has the same GEMM shape and FP32 PEFT accumulation
as UnifiedAgent, including the gated Q rows. No vLLM module is wrapped or patched.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file


def _is_dense_bf16_linear(mod) -> bool:
    w = getattr(mod, "weight", None)
    return isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and w.ndim == 2


class _SharedProjRunner:
    """Share one fused vLLM quantized GEMM across split HF projections on the same input."""

    __slots__ = ("vllm_mod", "total_out", "expected_slices", "_key", "_out", "_seen")

    def __init__(self, vllm_mod, total_out: int, expected_slices: int):
        self.vllm_mod = vllm_mod
        self.total_out = total_out
        self.expected_slices = expected_slices
        self._key = None
        self._out = None
        self._seen = 0

    def run(self, x: torch.Tensor, start: int, end: int) -> torch.Tensor:
        if self.expected_slices == 1:
            return self.vllm_mod.quant_method.apply(self.vllm_mod, x)
        key = (x.data_ptr(), x.shape, x.dtype)
        if self._key == key and self._out is not None:
            full = self._out
            self._seen += 1
        else:
            full = self.vllm_mod.quant_method.apply(self.vllm_mod, x)
            self._key = key
            self._out = full
            self._seen = 1
        if self._seen >= self.expected_slices:
            self._key = None
            self._out = None
            self._seen = 0
        # Return a private contiguous slice so in-place LoRA add never corrupts sibling slices.
        return full[..., start:end].contiguous()


class _VllmQuantLinear(nn.Linear):
    """Drop-in nn.Linear backed by a live vLLM quantized LinearBase (zero extra VRAM)."""

    def __init__(self, runner: _SharedProjRunner, start: int, end: int,
                 in_features: int, out_features: int, device: torch.device, dtype: torch.dtype):
        nn.Module.__init__(self)
        self.in_features = in_features
        self.out_features = out_features
        self._runner = runner
        self._start = start
        self._end = end
        self.register_parameter(
            "weight",
            nn.Parameter(torch.empty((0,), device=device, dtype=dtype), requires_grad=False),
        )
        self.register_parameter("bias", None)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self._runner.run(input, self._start, self._end)


def _yield_linear_or_quant(vllm_mod, splits, device, dtype):
    """Yield ('weight'|'module', hf_name, payload) for BF16 or quantized vLLM linear layers."""
    if _is_dense_bf16_linear(vllm_mod):
        if len(splits) == 1:
            yield "weight", splits[0][0], vllm_mod.weight
        else:
            sizes = [sz for _, sz in splits]
            for (name, _), view in zip(splits, vllm_mod.weight.split(sizes, 0), strict=True):
                yield "weight", name, view
        return

    in_features = getattr(vllm_mod, "input_size_per_partition", None) or getattr(vllm_mod, "input_size")
    total_out = sum(sz for _, sz in splits)
    runner = _SharedProjRunner(vllm_mod, total_out, len(splits))
    offset = 0
    for name, sz in splits:
        yield "module", name, _VllmQuantLinear(runner, offset, offset + sz, in_features, sz, device, dtype)
        offset += sz


def projection_views(layer, device, dtype):
    """Yield ('weight'|'module', HF relative path, tensor or _VllmQuantLinear) for one decoder layer."""
    mlp = layer.mlp
    gate_sz, up_sz = mlp.gate_up_proj.output_sizes
    yield from _yield_linear_or_quant(
        mlp.gate_up_proj, [("mlp.gate_proj", gate_sz), ("mlp.up_proj", up_sz)], device, dtype
    )
    down_out = getattr(mlp.down_proj, "output_size_per_partition", None) or mlp.down_proj.output_size
    yield from _yield_linear_or_quant(mlp.down_proj, [("mlp.down_proj", down_out)], device, dtype)

    if hasattr(layer, "self_attn"):
        attn = layer.self_attn
        kv = attn.kv_size
        qkv_total = getattr(attn.qkv_proj, "output_size_per_partition", None) or attn.qkv_proj.output_size
        q = qkv_total - 2 * kv
        if q not in (attn.q_size, 2 * attn.q_size):
            raise ValueError("Invalid gated query width")
        yield from _yield_linear_or_quant(
            attn.qkv_proj,
            [("self_attn.q_proj", q), ("self_attn.k_proj", kv), ("self_attn.v_proj", kv)],
            device, dtype,
        )
        o_out = getattr(attn.o_proj, "output_size_per_partition", None) or attn.o_proj.output_size
        yield from _yield_linear_or_quant(attn.o_proj, [("self_attn.o_proj", o_out)], device, dtype)
    else:
        gdn = layer.linear_attn
        if gdn.qkvz_layout != "flat":
            raise ValueError("Dense Qwen3.5 requires flat GDN packing")
        sizes = gdn.in_proj_qkvz.output_sizes
        qkv_sz, z_sz = sum(sizes[:-1]), sizes[-1]
        yield from _yield_linear_or_quant(
            gdn.in_proj_qkvz,
            [("linear_attn.in_proj_qkv", qkv_sz), ("linear_attn.in_proj_z", z_sz)],
            device, dtype,
        )
        b_sz, a_sz = gdn.in_proj_ba.output_sizes
        yield from _yield_linear_or_quant(
            gdn.in_proj_ba,
            [("linear_attn.in_proj_b", b_sz), ("linear_attn.in_proj_a", a_sz)],
            device, dtype,
        )
        out_sz = getattr(gdn.out_proj, "output_size_per_partition", None) or gdn.out_proj.output_size
        yield from _yield_linear_or_quant(gdn.out_proj, [("linear_attn.out_proj", out_sz)], device, dtype)


def _replace_submodule(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
    parent_path, _, attr = dotted.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, attr, new_mod)


def shared_backbone(live, path):
    """Instantiate only HF execution metadata and rotary buffers, with no base allocation."""
    from accelerate import init_empty_weights
    from transformers import (
        GenerationConfig,
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
    )

    config = Qwen3_5Config.from_pretrained(path, local_files_only=True)
    if hasattr(config, "quantization_config"):
        config.quantization_config = None
    config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        base = Qwen3_5ForConditionalGeneration(config).requires_grad_(False)
    lm = live.language_model.model
    device = lm.embed_tokens.weight.device
    dtype = lm.embed_tokens.weight.dtype
    if (
        len(lm.layers) != config.text_config.num_hidden_layers
        or dtype != torch.bfloat16
    ):
        raise ValueError("Expected a complete BF16-activation dense Qwen3.5 replica")
    views = {}
    quant_modules = {}
    for i, layer in enumerate(lm.layers):
        for kind, name, payload in projection_views(layer, device, dtype):
            full_name = f"model.language_model.layers.{i}.{name}"
            if kind == "weight":
                views[f"{full_name}.weight"] = payload
            else:
                quant_modules[full_name] = payload

    for mod_name, qmod in quant_modules.items():
        _replace_submodule(base, mod_name, qmod)

    skip_params = {f"{m}.weight" for m in quant_modules}
    state = {}
    for name, param in base.named_parameters():
        if name in skip_params:
            state[name] = param.detach()
            continue
        weight = views.get(name)
        if weight is None:
            if name.startswith("model.visual."):
                weight = live.get_parameter(name.removeprefix("model."))
            elif name == "lm_head.weight":
                weight = live.language_model.lm_head.weight
            else:
                weight = lm.get_parameter(name.removeprefix("model.language_model."))
        if name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
            weight = weight[: param.size(0)]
        if name.endswith((".conv1d.weight", ".patch_embed.proj.weight")):
            weight = weight.view(param.shape)
        if weight.shape != param.shape:
            raise ValueError(f"Invalid shape for {name}: {weight.shape} vs {param.shape}")
        # Separate Parameter identities so GDN precision promotion cannot change native weights.
        state[name] = weight.detach()
    base.load_state_dict(state, assign=True, strict=True)
    meta_left = [n for n, p in base.named_parameters() if p.device.type == "meta"]
    if meta_left:
        raise RuntimeError(f"Unresolved meta parameters: {meta_left[:5]}")
    base.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    return base.to(device)


def load(live, model_path, delta_path):
    from skycua.bundle import policy_weights
    from skycua.native_checkpoint import verify_checkpoint
    from skycua.native_protocol import FORMAT_VERSION, QWEN38_TOOL
    from skycua.unified_agent import UnifiedAgent, UnifiedConfig

    root = Path(delta_path)
    if root.name == "delta.safetensors":
        root = root.parent
    meta = json.loads((root / "config.json").read_text())
    cfg = UnifiedConfig(**meta["model"])
    if (
        meta["version"] != UnifiedAgent.checkpoint_version
        or cfg.backbone_type != "qwen3_5"
        or cfg.format_version not in (FORMAT_VERSION, QWEN38_TOOL)
    ):
        raise ValueError("Expected a dense UnifiedAgent native or tool checkpoint")
    verify_checkpoint(
        model_path,
        root,
        format_version=cfg.format_version,
        system_prompt_variant=cfg.fast_system_prompt_variant,
        native_system_prompt_variant=cfg.native_system_prompt_variant,
    )
    adapter = meta.get("adapter")
    if cfg.stage == "1b":
        if (
            not adapter
            or adapter["r"] != cfg.lora_rank
            or adapter["alpha"] != cfg.lora_alpha
            or adapter["targets"] != list(cfg.lora_targets())
            or adapter.get("start_layer", 16) != cfg.lora_start_layer
        ):
            raise ValueError("Inconsistent dense LoRA metadata")
    elif adapter is not None:
        raise ValueError("Unexpected adapter for frozen stage")
    base = shared_backbone(live, model_path)
    agent = UnifiedAgent(base, cfg)
    if agent.config != cfg:
        raise ValueError("Checkpoint and live decoder layout differ")
    params = agent._delta()
    tensors = load_file(policy_weights(root))
    if params.keys() != tensors.keys():
        raise ValueError("Missing or unexpected LoRA, slot or head tensors")
    with torch.no_grad():
        for name, param in params.items():
            value = tensors[name]
            if value.dtype != torch.float32 or value.shape != param.shape:
                raise ValueError(f"Invalid FP32 checkpoint tensor {name}")
            param.copy_(value)
    return agent.to(base.get_input_embeddings().weight.device).eval()
