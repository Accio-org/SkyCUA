"""TP=1 dense Qwen3.5. Split packed *weights* into views, never merge a delta.

Each private projection thus has the same GEMM shape and FP32 PEFT accumulation
as UnifiedAgent, including the gated Q rows. No vLLM module is wrapped or patched.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def projection_views(layer):
    """Yield HF relative paths and zero-copy slices of one live decoder layer."""
    mlp = layer.mlp
    gate, up = mlp.gate_up_proj.weight.split(mlp.gate_up_proj.output_sizes, 0)
    yield "mlp.gate_proj", gate
    yield "mlp.up_proj", up
    yield "mlp.down_proj", mlp.down_proj.weight

    if hasattr(layer, "self_attn"):
        attn = layer.self_attn
        packed = attn.qkv_proj.weight
        kv = attn.kv_size
        q = packed.shape[0] - 2 * kv
        if q not in (attn.q_size, 2 * attn.q_size):
            raise ValueError("Invalid gated query width")
        for name, view in zip("qkv", packed.split((q, kv, kv), 0), strict=True):
            yield f"self_attn.{name}_proj", view
        yield "self_attn.o_proj", attn.o_proj.weight
    else:
        gdn = layer.linear_attn
        if gdn.qkvz_layout != "flat":
            raise ValueError("Dense Qwen3.5 requires flat GDN packing")
        sizes = gdn.in_proj_qkvz.output_sizes
        qkv, z = gdn.in_proj_qkvz.weight.split((sum(sizes[:-1]), sizes[-1]), 0)
        b, a = gdn.in_proj_ba.weight.split(gdn.in_proj_ba.output_sizes, 0)
        yield "linear_attn.in_proj_qkv", qkv
        yield "linear_attn.in_proj_z", z
        yield "linear_attn.in_proj_b", b
        yield "linear_attn.in_proj_a", a
        yield "linear_attn.out_proj", gdn.out_proj.weight


def shared_backbone(live, path):
    """Instantiate only HF execution metadata and rotary buffers, with no base allocation."""
    from accelerate import init_empty_weights
    from transformers import (
        GenerationConfig,
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
    )

    config = Qwen3_5Config.from_pretrained(path, local_files_only=True)
    config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        base = Qwen3_5ForConditionalGeneration(config).requires_grad_(False)
    lm = live.language_model.model
    if (
        len(lm.layers) != config.text_config.num_hidden_layers
        or lm.embed_tokens.weight.dtype != torch.bfloat16
    ):
        raise ValueError("Expected a complete BF16 dense Qwen3.5 replica")
    views = {
        f"model.language_model.layers.{i}.{name}.weight": tensor
        for i, layer in enumerate(lm.layers)
        for name, tensor in projection_views(layer)
    }
    state = {}
    for name, param in base.named_parameters():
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
    base.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    return base.to(lm.embed_tokens.weight.device)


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
