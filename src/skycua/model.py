"""Single-request SkyCUA routes. Fast requests optionally score a native prefix without decoding."""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterator, NamedTuple

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from transformers import DynamicCache, Qwen3_5Config

from .bundle import policy_weights
from .geometry import decode_tensor
from .prompt_compiler import LATENT_COUNTS, ORDERS, CompiledPrompt

KEY_SOURCES = ("final", "multilayer_23_27_31", "merger_final")
POINTER_MODES = ("standard", "attn_fused", "attn_fused_v2")
# Standalone heads and legacy v1/v2 metadata predate explicit backbone layouts.
_DEFAULT = Qwen3_5Config()
_DEFAULT_TYPES = tuple(_DEFAULT.text_config.layer_types)


def full_layers(layer_types=_DEFAULT_TYPES) -> tuple[int, ...]:
    return tuple(i for i, kind in enumerate(layer_types) if kind == "full_attention")


def backbone_layout(config) -> tuple[str, ...]:
    text = config.text_config
    kinds = tuple("full_attention" if k == "indexed_attention" else k for k in text.layer_types)
    if (len(kinds) != text.num_hidden_layers or not full_layers(kinds)
            or set(kinds) - {"linear_attention", "full_attention"}):
        raise ValueError("Invalid hybrid decoder layout")
    return kinds


@dataclass(frozen=True)
class SkyCUAConfig:
    hidden_size: int = _DEFAULT.text_config.hidden_size
    width: int = 512
    num_latent_slots: int = 4
    key_source: str = "final"
    order: str = "instruction_first"
    stage: str = "1a"
    seed: int = 20261215
    refusal_threshold: float = 0.5
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_start_layer: int = 16
    pointer_mode: str = "standard"
    offset_vision_skip: bool = False
    offset_mode: str = "legacy"
    offset_decode: str = "argmax"
    refusal_spatial_features: bool = False
    router_lr: float | None = None
    native_refusal_prior: bool = False
    layer_types: tuple[str, ...] = _DEFAULT_TYPES
    backbone_type: str = "qwen3_5"
    prefix_bidir: bool = False
    lora_all_full_attn: bool = False

    def lora_targets(self):
        targets = lora_target_names(self.lora_start_layer, self.layer_types, self.lora_all_full_attn)
        # MoE experts are fused 3-D tensors, not dense projection modules.
        if self.backbone_type == "qwen4_moe":
            return tuple(name for name in targets if ".mlp." not in name)
        return targets

    @classmethod
    def from_backbone_config(cls, config, **kwargs):
        return cls(hidden_size=config.text_config.hidden_size, layer_types=backbone_layout(config),
                   backbone_type=config.model_type, **kwargs)

    @classmethod
    def for_backbone(cls, model_path, **kwargs):
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        return cls.from_backbone_config(config, **kwargs)

    def __post_init__(self) -> None:
        object.__setattr__(self, "layer_types", tuple(self.layer_types))
        if type(self.prefix_bidir) is not bool or type(self.lora_all_full_attn) is not bool:
            raise ValueError("Invalid prefix or LoRA flag")
        if any(type(v) is not int or v <= 0 for v in (self.lora_rank, self.lora_alpha)):
            raise ValueError("LoRA rank and alpha must be positive integers")
        _validate_start_layer(self.lora_start_layer, len(self.layer_types))
        if self.router_lr is not None and (not math.isfinite(self.router_lr) or self.router_lr <= 0):
            raise ValueError("Router LR must be positive and finite")
        if self.pointer_mode not in POINTER_MODES or type(self.offset_vision_skip) is not bool:
            raise ValueError("Invalid pointer mode or vision skip flag")
        if (self.offset_mode not in ("legacy", "subpatch_local")
                or self.offset_decode not in ("argmax", "expectation")
                or type(self.refusal_spatial_features) is not bool or type(self.native_refusal_prior) is not bool):
            raise ValueError("Invalid offset or refusal configuration")
        if self.offset_mode != "legacy" and self.offset_vision_skip:
            raise ValueError("offset_vision_skip is for legacy offsets only. Local offsets use pre-merger rows.")
        if (self.stage not in ("1a", "1b", "smoke_overfit") or self.key_source not in KEY_SOURCES
                or self.order not in ORDERS or self.num_latent_slots not in LATENT_COUNTS
                or not 0 <= self.refusal_threshold <= 1.01):
            raise ValueError(f"Invalid model config {self}")


def _validate_start_layer(start_layer: int, depth: int) -> None:
    if type(start_layer) is not int or not 0 <= start_layer < depth:
        raise ValueError(f"LoRA start layer must be an integer in [0, {depth - 1}]")


def lora_target_names(start_layer: int = 16, layer_types=_DEFAULT_TYPES,
                      lora_all_full_attn: bool = False) -> tuple[str, ...]:
    _validate_start_layer(start_layer, len(layer_types))
    names = []
    for i, kind in enumerate(layer_types):
        if i < start_layer and not (lora_all_full_attn and kind == "full_attention"):
            continue
        prefix = f"model.language_model.layers.{i}."
        if kind == "full_attention":
            names.extend(prefix + f"self_attn.{p}_proj" for p in "qkvo")
        else:
            names.extend(prefix + "linear_attn." + p for p in ("in_proj_qkv", "out_proj"))
        if i >= start_layer:
            names.extend(prefix + f"mlp.{p}_proj" for p in ("gate", "up", "down"))
    return tuple(names)


def _attach_lora(base: nn.Module, config: SkyCUAConfig = SkyCUAConfig()) -> nn.Module:
    from peft import LoraConfig, get_peft_model

    start = config.lora_start_layer
    kinds = backbone_layout(base.config)
    targets = config.lora_targets()
    # Each block contributes 3 MLP and 2 GDN or 4 full-attention projections.
    full = kinds[start:].count("full_attention")
    expected_modules = 5 * (len(kinds) - start) + 2 * full
    if config.backbone_type == "qwen4_moe":
        expected_modules -= 3 * (len(kinds) - start)
    if config.lora_all_full_attn:
        expected_modules += 4 * kinds[:start].count("full_attention")
    modules = [base.get_submodule(name) for name in targets]
    if (len(targets) != expected_modules or len(set(targets)) != expected_modules
            or not all(isinstance(m, nn.Linear) for m in modules)):
        raise ValueError(f"Expected {expected_modules} distinct dense language targets")
    # Count A and B from the unwrapped weights, including gated Q and fused GDN QKV.
    expected_params = config.lora_rank * sum(m.in_features + m.out_features for m in modules)
    peft_config = LoraConfig(r=config.lora_rank, lora_alpha=config.lora_alpha, lora_dropout=0.,
                             bias="none", target_modules=list(targets), init_lora_weights=True)
    wrapped = get_peft_model(base, peft_config, autocast_adapter_dtype=True)
    patched = {name for name, m in base.named_modules() if hasattr(m, "lora_A")}
    trainable = [(n, p) for n, p in wrapped.named_parameters() if p.requires_grad]
    actual_params = sum(p.numel() for _, p in trainable)
    if (patched != set(targets) or actual_params != expected_params or len(trainable) != 2 * expected_modules
            or any(".lora_" not in n or p.dtype != torch.float32 for n, p in trainable)):
        raise RuntimeError(f"LoRA mismatch: expected {expected_modules} FP32 module pairs / "
                           f"{expected_params} parameters, got {len(patched)} / {actual_params}")
    return wrapped


def promote_gdn(base: nn.Module) -> None:
    if base.config.model_type == "qwen4_moe":
        return  # Preserve the checkpoint dtypes of the frozen native model.
    layers = base.model.language_model.layers
    kinds = backbone_layout(base.config)
    if len(layers) != len(kinds) or any(
        hasattr(layer, "linear_attn") != (kind == "linear_attention")
        or hasattr(layer, "self_attn") != (kind == "full_attention")
        for layer, kind in zip(layers, kinds)
    ):
        raise ValueError("Wrong hybrid layer layout")
    for layer in layers:
        if hasattr(layer, "linear_attn"):
            linear = layer.linear_attn
            for param in (linear.A_log, linear.norm.weight):
                if param.dtype != torch.float32:
                    param.data = param.data.float()
                if param.dtype != torch.float32 or param.requires_grad:
                    raise RuntimeError("Expected frozen FP32 GDN state")


@contextmanager
def _fp32(device: torch.device) -> Iterator[None]:
    with torch.autocast(device.type, enabled=False):
        if device.type != "cuda":
            yield
            return
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Reuse Qwen's interleaved M-RoPE tables and rotate only the rotary prefix."""
    width = cos.shape[-1]
    left, right = x[..., :width].chunk(2, dim=-1)
    rotated = x[..., :width] * cos + torch.cat((-right, left), -1) * sin
    return torch.cat((rotated, x[..., width:]), -1)


class ActionAttention:
    """Request-local taps on the existing normalized projections, before RoPE.

    Qwen already splits each gated Q projection before q_norm. Neither projection
    needs to run twice. The original attention backend, mask and cache stay intact.
    """

    def __init__(self, layers: nn.ModuleList, prompt: CompiledPrompt):
        if prompt.action_pos is None:
            raise ValueError("Action attention requires a fast prompt")
        self.action = prompt.action_pos
        self.img = prompt.image_positions
        self.modules = [layer.self_attn for layer in layers if hasattr(layer, "self_attn")]
        self.queries: list[Tensor] = []
        self.keys: list[Tensor] = []
        self.rope: tuple[Tensor, Tensor] | None = None

    def _positions(self, module, args, kwargs) -> None:
        if self.rope is None:
            self.rope = kwargs["position_embeddings"] if "position_embeddings" in kwargs else args[1]

    def _query(self, module, args, output: Tensor) -> None:
        # Basic slicing + clone saves no tensors for backward. Release the full Q
        # storage promptly. A differentiable index_select here would break replay.
        # A cached writer continuation traverses the same modules again.
        if output.size(1) > self.action and len(self.queries) < len(self.modules):
            self.queries.append(output[0, self.action].clone())

    def _key(self, module, args, output: Tensor) -> None:
        if output.size(1) > self.action and len(self.keys) < len(self.modules):
            self.keys.append(output)

    @contextmanager
    def capture(self) -> Iterator[None]:
        with ExitStack() as stack:
            # All decoder layers receive the same position_embeddings tuple.
            stack.enter_context(self.modules[0].register_forward_pre_hook(self._positions, with_kwargs=True))
            for module in self.modules:
                stack.enter_context(module.q_norm.register_forward_hook(self._query))
                stack.enter_context(module.k_norm.register_forward_hook(self._key))
            yield

    def logits(self) -> Tensor:
        """Return [layer-major query heads, image patches], with no KV replication."""
        if self.rope is None or len(self.keys) != len(self.modules) or len(self.queries) != len(self.keys):
            raise RuntimeError("Incomplete full-attention capture")
        cos, sin = self.rope
        # Gather after the checkpointed calls. Keep the native rotary rounding,
        # then multiply in FP32 with exactly the decoder's head ordering and scale.
        with _fp32(self.img.device):
            q = _rotate(torch.stack(self.queries), cos[0, self.action], sin[0, self.action])
            k = torch.stack([key[0].index_select(0, self.img) for key in self.keys])
            k = _rotate(k, cos[0].index_select(0, self.img)[:, None],
                        sin[0].index_select(0, self.img)[:, None])
            layers, patches, kv_heads, width = k.shape
            groups = self.modules[0].num_key_value_groups
            q = q.reshape(layers, kv_heads, groups, width)
            # Fuse the dtype conversion with packing the layer and KV axes for bmm.
            packed = k.transpose(1, 2).to(dtype=torch.float32, memory_format=torch.contiguous_format)
            scores = q.float() @ packed.transpose(-1, -2)
            return scores.reshape(-1, patches) * self.modules[0].scaling


def standardize_maps(logits: Tensor, mask: Tensor | None = None) -> Tensor:
    """Per-head population z-scores. Bound amplification of nearly flat heads."""
    x = logits.float()
    if mask is None:
        variance, mean = torch.var_mean(x, dim=-1, correction=0, keepdim=True)
        centered = x - mean
    else:
        count = mask.sum().clamp_min(1)
        mean = x.masked_fill(~mask, 0).sum(-1, keepdim=True) / count
        centered = (x - mean).masked_fill(~mask, 0)
        variance = centered.square().sum(-1, keepdim=True) / count
    return centered * variance.clamp_min(1e-2).rsqrt()


class AttentionRouter(nn.Module):
    def __init__(self, hidden: int, head_count: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.route = nn.Linear(hidden, head_count)  # bias is the learned global prior
        nn.init.zeros_(self.route.weight)
        nn.init.zeros_(self.route.bias)
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, h: Tensor, maps: Tensor, mask: Tensor | None) -> Tensor:
        weights = self.route(self.norm(h)).softmax(0)
        return self.gain * (weights @ standardize_maps(maps, mask))


class SignedAttentionRouter(nn.Module):
    """Signed spatial prior plus a small query-dependent adjustment."""

    def __init__(self, hidden: int, head_count: int):
        super().__init__()
        self.prior = nn.Parameter(torch.zeros(head_count))
        self.norm = nn.LayerNorm(hidden)
        self.route = nn.Linear(hidden, head_count, bias=False)
        nn.init.zeros_(self.route.weight)
        self.cond_scale = nn.Parameter(torch.tensor(.05))

    def forward(self, h: Tensor, z_maps: Tensor) -> Tensor:
        weights = self.prior + self.cond_scale * self.route(self.norm(h))
        return weights @ z_maps


class PointerHead(nn.Module):
    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width, bias=False))
        self.key = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width, bias=False))
        self.scale = math.sqrt(width)

    def forward(self, h: Tensor, keys: Tensor, mask: Tensor | None = None) -> Tensor:
        with _fp32(h.device):
            scores = (self.key(keys.float()) @ self.query(h.float())) / self.scale
            if mask is not None:
                if mask.dtype != torch.bool or mask.shape != scores.shape or not mask.any():
                    raise ValueError("Expected a nonempty boolean candidate mask")
                scores = scores.masked_fill(~mask, -torch.inf)
            return scores


class OffsetHead(nn.Sequential):
    def __init__(self, hidden: int, width: int, vision_skip: bool = False):
        super().__init__(nn.LayerNorm(2*hidden), nn.Linear((3 if vision_skip else 2)*hidden, width),
                         nn.GELU(), nn.Linear(width, 64))

    def forward(self, h: Tensor, selected: Tensor, vision: Tensor | None = None) -> Tensor:
        features = self[0](torch.cat((h.expand_as(selected), selected), dim=-1))
        if vision is not None:
            features = torch.cat((features, vision), dim=-1)
        return self[3](self[2](self[1](features)))


def pre_merger_rows(states: Tensor | tuple[Tensor, ...], patches: int, width: int) -> Tensor:
    """Consecutive groups of four are precisely the rows flattened by Qwen's merger."""
    if isinstance(states, (tuple, list)):
        if len(states) != 1:
            raise ValueError("Expected one screenshot")
        states = states[0]
    if states.ndim == 3 and states.shape[0] == 1:
        states = states.squeeze(0)
    if states.shape != (patches * 4, width):
        raise ValueError(f"Expected {patches * 4} pre-merger rows of width {width}, got {states.shape}")
    return states.reshape(patches, 4, width)


@torch.no_grad()
def gather_3x3_neighbors(indices: Tensor, grid_hw: tuple[int, int], patch_logits: Tensor,
                         z_maps: Tensor | None, head_count: int = len(full_layers()) * _DEFAULT.text_config.num_attention_heads) -> tuple[Tensor, Tensor]:
    """Detached [S, heads*9] and [S, 9] features in row-major neighborhood order."""
    height, width = grid_hw
    offsets = torch.arange(9, device=indices.device)
    rows = indices[:, None] // width + offsets // 3 - 1
    cols = indices[:, None] % width + offsets % 3 - 1
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    flat = (rows * width + cols).masked_fill(~valid, 0).flatten()
    local = patch_logits.index_select(0, flat).view(-1, 9)
    valid = valid & torch.isfinite(local)
    # Replace masked entries before subtraction, including a masked center.
    local = local.masked_fill(~valid, 0.)
    valid = valid & valid[:, 4:5]
    relative = (local - local[:, 4:5]).clamp(-10, 10).masked_fill(~valid, 0.)
    if z_maps is None:
        maps = local.new_zeros((indices.numel(), head_count * 9))
    else:
        # Row gather on the transposed view avoids copying the full grid.
        maps = z_maps.T.index_select(0, flat).reshape(indices.numel(), 9, -1)
        maps = maps.masked_fill(~valid[..., None], 0.).transpose(1, 2).flatten(1)
    return maps, relative


class OffsetHeadV2(nn.Module):
    """Sparse local visual evidence and an additive 8x8 logit model with a joint residual."""

    def __init__(self, hidden: int, vision_width: int, head_count: int):
        super().__init__()
        self.head_count = head_count

        def projection(size: int, width: int) -> nn.Sequential:
            return nn.Sequential(nn.LayerNorm(size), nn.Linear(size, width))

        self.action = projection(hidden, 256)
        self.visual = projection(hidden, 256)
        self.subpatch = projection(vision_width, 128)
        self.attention = projection(head_count * 9, 256)
        self.fuse = nn.Sequential(nn.Linear(3 * 256 + 4 * 128 + 9, 256), nn.GELU())
        self.ox = nn.Linear(256, 8)
        self.oy = nn.Linear(256, 8)
        self.res64 = nn.Linear(256, 64)

    def init_outputs(self) -> None:
        # Keep the first prediction near center while allowing gradients into the trunk.
        nn.init.normal_(self.ox.weight, std=.01)
        nn.init.normal_(self.oy.weight, std=.01)
        nn.init.zeros_(self.res64.weight)
        for layer in (self.ox, self.oy, self.res64):
            nn.init.zeros_(layer.bias)

    def forward(self, h: Tensor, selected: Tensor, subpatch: Tensor,
                maps: Tensor, relative: Tensor) -> Tensor:
        fused = self.fuse(torch.cat((
            self.action(h).expand(len(selected), -1), self.visual(selected),
            self.subpatch(subpatch.float()).flatten(1), self.attention(maps), relative,
        ), dim=-1))
        joint = self.oy(fused)[:, :, None] + self.ox(fused)[:, None, :]
        return joint.flatten(1) + self.res64(fused)


def decode_expectation(j: Tensor, probabilities: Tensor, grid_hw: tuple[int, int]) -> Tensor:
    """Mean of offset cell centers within the selected patch, in normalized xy order."""
    rows, cols = grid_hw
    axis = (torch.arange(8, device=j.device, dtype=probabilities.dtype) + .5) / 8
    joint = probabilities.reshape(8, 8)
    dx = joint.sum(0) @ axis
    dy = joint.sum(1) @ axis
    return torch.stack(((j % cols + dx) / cols, (j // cols + dy) / rows))


@torch.no_grad()
def spatial_refusal_features(logits: Tensor, probabilities: Tensor, entropy: Tensor) -> Tensor:
    """Five detached confidence cues. Only finite candidates count toward grid size."""
    peak, indices = logits.topk(min(5, logits.numel()))
    margin = peak.new_zeros(())
    if peak.numel() > 1:
        second = torch.where(torch.isfinite(peak[1]), peak[1], peak[0])
        margin = (peak[0] - second) / 10
    count = torch.isfinite(logits).sum().clamp_min(2).float()
    top = probabilities.index_select(0, indices)
    return torch.stack(((peak[0] / 10).clamp(-10, 10), top[0], top.sum(),
                        entropy / count.log(), margin.clamp_max(10)))


@torch.no_grad()
def native_refusal_log_odds(logits: Tensor) -> Tensor:
    """Log odds of all non-'[' tokens combined, not a greedy-token margin."""
    other = logits.float().clone()
    other[58] = -torch.inf
    return (other.logsumexp(0) - logits[58].float()).clamp(-20., 20.)


class SkyCUAHeads(nn.Module):
    def __init__(self, config: SkyCUAConfig, num_query_heads: int = _DEFAULT.text_config.num_attention_heads,
                 vision_width: int = _DEFAULT.vision_config.hidden_size):
        super().__init__()
        hidden, width = config.hidden_size, config.width
        self.pointer = PointerHead(hidden, width)
        self.head_count = len(full_layers(config.layer_types)) * num_query_heads
        self.vision_width = vision_width
        self.offset_decode = config.offset_decode
        self.offset = (OffsetHeadV2(hidden, vision_width, self.head_count)
                       if config.offset_mode == "subpatch_local"
                       else OffsetHead(hidden, width, config.offset_vision_skip))
        self.vision_norm = nn.LayerNorm(hidden) if config.offset_vision_skip else None
        self.refusal = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width),
                                     nn.GELU(), nn.Linear(width, 1))
        self.key_source = config.key_source
        if self.key_source != "final":
            weights = [.1, .2, .7] if self.key_source == "multilayer_23_27_31" else [.2, .8]
            self.mix = nn.Parameter(torch.tensor(weights).log())
            self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in weights)
        self.float()
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.native_ref_scale = None
        if config.native_refusal_prior:
            self.native_ref_scale = nn.Parameter(torch.ones((), dtype=torch.float32))
            nn.init.zeros_(self.refusal[-1].weight)
        else:
            nn.init.constant_(self.refusal[-1].bias, math.log(.1/.9))
        if isinstance(self.offset, OffsetHeadV2):
            self.offset.init_outputs()
        self.refusal_spatial_proj = None
        if config.refusal_spatial_features:
            self.refusal_spatial_proj = nn.Linear(5, width, bias=False).float()
            nn.init.zeros_(self.refusal_spatial_proj.weight)
        self.router = None
        self.pointer_scale = None
        if config.pointer_mode == "attn_fused":
            self.router = AttentionRouter(hidden, self.head_count).float()
        elif config.pointer_mode == "attn_fused_v2":
            self.router = SignedAttentionRouter(hidden, self.head_count).float()
            self.pointer_scale = nn.Parameter(torch.tensor(.1, dtype=torch.float32))
            for proj in (self.pointer.query, self.pointer.key):
                nn.init.xavier_uniform_(proj[1].weight, gain=.25)

    def forward(
        self, h: Tensor, visual: Tensor, grid_hw: tuple[int, int], *,
        target_indices: Tensor | None = None, extra_keys: tuple[Tensor, ...] = (),
        candidate_mask: Tensor | None = None, attention_logits: Tensor | None = None,
        merger: Tensor | None = None, pre_merger: Tensor | None = None,
        native_refusal_logit: Tensor | None = None,
        select_patch=None, pointer_only: bool = False,
    ) -> dict[str, Tensor]:
        if visual.shape != (math.prod(grid_hw), h.numel()) or h.ndim != 1:
            raise ValueError("Expected a single action state and one feature per grid cell")
        with _fp32(h.device):
            h, visual = h.float(), visual.float()
            keys = visual
            if self.key_source != "final":
                keys = sum(w * norm(source.float()) for w, norm, source in zip(
                    self.mix.softmax(0).unbind(), self.norms, (*extra_keys, visual), strict=True
                ))
            if self.router is not None and attention_logits is None and not pointer_only:
                raise ValueError("Missing visual attention maps")
            if attention_logits is not None and attention_logits.shape != (self.head_count, len(keys)):
                raise ValueError("Expected one visual attention map per full-attention query head")

            z_maps = None
            if pointer_only:
                if attention_logits is not None:
                    raise ValueError("Pointer-only prediction cannot use action attention")
                logits = self.pointer(h, keys, candidate_mask)
            elif isinstance(self.router, SignedAttentionRouter):
                if candidate_mask is not None and (candidate_mask.dtype != torch.bool
                        or candidate_mask.shape != (len(keys),) or not candidate_mask.any()):
                    raise ValueError("Expected a nonempty boolean candidate mask")
                z_maps = standardize_maps(attention_logits, candidate_mask)
                logits = self.pointer_scale * self.pointer(h, keys) + self.router(h, z_maps)
                # A learned scale may cross zero. Never multiply it by masked infinities.
                if candidate_mask is not None:
                    logits = logits.masked_fill(~candidate_mask, -torch.inf)
            else:
                logits = self.pointer(h, keys, candidate_mask)
                if self.router is not None:
                    logits = logits + self.router(h, attention_logits, candidate_mask)

            p = logits.softmax(0)
            entropy = -torch.special.xlogy(p, p).sum()
            if self.refusal is None:  # Multi-action agents replace refusal with an operation classifier.
                gate = h.new_zeros(())
            elif self.refusal_spatial_proj is None:
                gate = self.refusal(h).squeeze(-1)
            else:
                cues = spatial_refusal_features(logits, p, entropy)
                hidden = self.refusal[1](self.refusal[0](h)) + self.refusal_spatial_proj(cues)
                gate = self.refusal[3](self.refusal[2](hidden)).squeeze(-1)

            if self.native_ref_scale is not None:
                if native_refusal_logit is None:
                    raise ValueError("Missing native refusal log-odds")
                gate = gate + self.native_ref_scale * native_refusal_logit.detach()

            j = logits.argmax() if select_patch is None else select_patch(logits)
            indices = j.view(1) if target_indices is None else torch.cat((j.view(1), target_indices))
            selected = visual.index_select(0, indices)
            if isinstance(self.offset, OffsetHeadV2):
                if pre_merger is None or pre_merger.shape != (len(keys), 4, self.vision_width):
                    raise ValueError("Missing or misaligned pre-merger features")
                if z_maps is None and attention_logits is not None:
                    z_maps = standardize_maps(attention_logits.detach(), candidate_mask)
                maps, relative = gather_3x3_neighbors(indices, grid_hw, logits, z_maps, self.head_count)
                offsets = self.offset(h, selected, pre_merger.index_select(0, indices), maps, relative)
            else:
                vision = None
                if self.vision_norm is not None:
                    if merger is None or merger.shape != visual.shape:
                        raise ValueError("Missing or misaligned post-merger features")
                    vision = self.vision_norm(merger.index_select(0, indices).float())
                offsets = self.offset(h, selected, vision)
            top = offsets[0]
            u = top.argmax()
            patch_prob = p.max() if select_patch is None else p[j]
            p_off = top.softmax(0)
            offset_prob = p_off.max()
            point = (decode_expectation(j, p_off, grid_hw) if self.offset_decode == "expectation"
                     else decode_tensor(j, u, grid_hw))
            return {
                "refusal_logit": gate, "refusal_prob": gate.sigmoid(),
                "patch_logits": logits, "offset_logits": top, "target_offset_logits": offsets[1:],
                "patch_idx": j, "offset_idx": u, "point": point,
                "patch_prob": patch_prob, "offset_prob": offset_prob,
                "confidence": (-gate).sigmoid() * patch_prob * offset_prob,
                "entropy": entropy,
            }


class PreparedInputs(NamedTuple):
    """Frozen inputs shared by the anchor and live forward for one request."""
    embeddings: Tensor
    positions: Tensor
    merger: Tensor
    pre_merger: Tensor | None


class FastFeatures(NamedTuple):
    action: Tensor
    visual: Tensor
    closing: Tensor
    extra_keys: tuple[Tensor, ...]
    attention_logits: Tensor | None
    merger: Tensor | None
    pre_merger: Tensor | None = None
    native_refusal_logit: Tensor | None = None
    anchor_logits: Tensor | None = None

    def head_kwargs(self) -> dict[str, Any]:
        return dict(extra_keys=self.extra_keys, attention_logits=self.attention_logits,
                    merger=self.merger, pre_merger=self.pre_merger, native_refusal_logit=self.native_refusal_logit)


def writer_attention(format_version):
    # CUDA SDPA can change reductions between successive single-query
    # calls. Restrict the causal suffix only, never the visual prefill.
    # Native strict mode applies equally to the HF and graph writers.
    if format_version == "qwen38_tool_v1" or (
        format_version == "venus2_native_v1" and os.getenv("SKYCUA_WRITER_STRICT") == "1"
    ):
        backend = torch.nn.attention.SDPBackend
        return torch.nn.attention.sdpa_kernel([backend.FLASH_ATTENTION, backend.MATH])
    return nullcontext()


class _WriterCache(DynamicCache):
    """Keep prefix GDN state alive for backward, even after suffix consumption.

    Transformers normally copy_ updates into static buffers for generation.
    A chunked continuation saves its initial state for backward. Rebinding
    the buffers avoids modifying those tensors or detaching their history.
    """
    def update_recurrent_state(self, recurrent_states, layer_idx, **kwargs):
        layer = self.layers[layer_idx]
        if hasattr(self, "get_recurrent_state"):
            # Transformers 5.27 indexes states independently. Avoid in-place
            # writes to the prefix state retained by the suffix backward.
            idx = kwargs.get("state_idx", 0)
            layer.recurrent_states[idx] = recurrent_states.float()
            layer.is_recurrent_states_initialized[idx] = True
            return layer.recurrent_states[idx]
        # HF 5.9 allocates the first recurrent buffer in the convolution
        # dtype (often BF16). Keep the original FP32 tensor and its graph.
        layer.recurrent_states = recurrent_states.float()
        layer.is_recurrent_states_initialized = True
        return layer.recurrent_states

    def update_conv_state(self, conv_states, layer_idx, **kwargs):
        layer = self.layers[layer_idx]
        if hasattr(self, "get_conv_state"):
            return super().update_conv_state(conv_states, layer_idx, **kwargs)
        layer.dtype, layer.device = conv_states.dtype, conv_states.device
        layer.max_batch_size, layer.conv_kernel_size = conv_states.shape[0], conv_states.shape[-1]
        layer.conv_states = conv_states
        layer.is_conv_states_initialized = True
        layer.has_previous_state = True
        return conv_states


def _dense_xml_suffix(language, hidden, positions, end, opener):
    """Use decoder-shaped GEMMs, keeping only one layer's writer cache live.

    Replaying a checkpoint builds a fresh cache to bound temporary storage.
    Only the multi-token opener needs a bottom-right mask.
    """
    from types import MethodType
    from transformers.modeling_outputs import BaseModelOutputWithPast
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
    from .qwen4_moe_backbone import _teacher_gdn_step

    stop = end + opener
    spans = [(0, end), (end, stop)] + [(i, i+1) for i in range(stop, hidden.size(1))]
    rope = {a: language.rotary_emb(hidden[:, a:b], positions[..., a:b].contiguous())
            for a, b in spans}
    index = torch.arange(stop, device=hidden.device)
    mask = (index[None, :] <= index[end:, None])[None, None]

    def run_layer(h, layer):
        cache = _WriterCache(config=language.config)
        gdn = getattr(layer, "linear_attn", None)
        pieces = []
        with ExitStack() as stack:
            for left, right in spans:
                if left == end:
                    stack.enter_context(writer_attention("qwen38_tool_v1"))
                if left == stop and gdn is not None and torch.is_grad_enabled():
                    # FLA's recurrent single-token kernel is forward-only.
                    stack.callback(delattr, gdn, "forward")
                    gdn.forward = MethodType(_teacher_gdn_step, gdn)
                pieces.append(Qwen3_5DecoderLayer.forward.__wrapped__(
                    layer, h[:, left:right], position_embeddings=rope[left],
                    attention_mask=mask if left == end and gdn is None else None,
                    cache=cache, use_cache=True, is_causal=False))
        return torch.cat(pieces, 1)

    for layer in language.layers:
        if layer.training and language.gradient_checkpointing and torch.is_grad_enabled():
            hidden = checkpoint(run_layer, hidden, layer, use_reentrant=False)
        else:
            hidden = run_layer(hidden, layer)
    return BaseModelOutputWithPast(last_hidden_state=torch.cat([language.norm(hidden[:, a:b]) for a, b in spans], 1))


class SkyCUAModel(nn.Module):
    heads_cls = SkyCUAHeads
    config_cls = SkyCUAConfig
    checkpoint_version = 1

    def __init__(self, backbone: nn.Module, config: SkyCUAConfig):
        super().__init__()
        if backbone.config.model_type == "qwen4_moe":
            from .qwen4_moe_backbone import install_prefix_indexers
            install_prefix_indexers(backbone.model.language_model)
        config = replace(config, backbone_type=backbone.config.model_type,
                         hidden_size=backbone.config.text_config.hidden_size,
                         layer_types=backbone_layout(backbone.config))
        self.config = config
        self.full_layers = full_layers(config.layer_types)
        if config.key_source == "multilayer_23_27_31" and len(self.full_layers) < 3:
            raise ValueError("Multilayer keys require at least three full-attention blocks")
        self._route_lock = threading.RLock()
        self._native = False
        self.backbone = backbone.requires_grad_(False)
        promote_gdn(backbone)
        emb = backbone.model.get_input_embeddings().weight
        if emb.shape[1] != config.hidden_size:
            raise ValueError("Embedding and head widths differ")
        self.latent_slots = nn.Embedding(max(LATENT_COUNTS), config.hidden_size, dtype=torch.float32)
        self.action_slots = nn.Embedding(1, config.hidden_size, dtype=torch.float32)
        rng = torch.Generator(device="cpu").manual_seed(config.seed)
        with torch.no_grad():
            for table, idx in ((self.latent_slots, 198), (self.action_slots, 58)):
                if emb.is_meta:
                    continue
                source = emb[idx].detach().cpu().float()
                rms = source.square().mean().sqrt()
                noisy = source + .01 * rms * torch.randn(table.weight.shape, generator=rng)
                table.weight.copy_(noisy * (rms / noisy.square().mean(1, keepdim=True).sqrt()))
        vision_width = backbone.config.vision_config.hidden_size
        self.heads = self.heads_cls(config, backbone.config.text_config.num_attention_heads, vision_width)
        self.has_adapter = False
        self._merged_fast_only = False
        self.set_stage(config.stage)
        self.train()

    @property
    def base(self) -> nn.Module:
        return self.backbone.get_base_model() if self.has_adapter else self.backbone

    @classmethod
    def from_pretrained(cls, base_model_path: str, config: SkyCUAConfig,
                        *, attn_implementation: str = "sdpa", cpu_ngram_offload=True) -> SkyCUAModel:
        if config.backbone_type == "qwen4_moe":
            from .qwen4_moe_backbone import load_backbone
            return cls(load_backbone(base_model_path, cpu_ngram_offload, attn_implementation), config)
        from transformers import Qwen3_5ForConditionalGeneration

        base = Qwen3_5ForConditionalGeneration.from_pretrained(
            base_model_path, dtype=torch.bfloat16, attn_implementation=attn_implementation, use_kernels=False,
            local_files_only=True,
        )
        return cls(base, config)

    def set_stage(self, stage: str) -> None:
        cfg = replace(self.config, stage=stage)
        if self.has_adapter and stage != "1b":
            raise ValueError("Use a frozen-probe checkpoint to start a new probe")
        if stage == "1b" and not self.has_adapter:
            self.backbone = _attach_lora(self.backbone, cfg)
            self.has_adapter = True
            self.base.model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            promote_gdn(self.base)
        self.config = cfg
        self.action_slots.requires_grad_(stage == "1b")
        self.latent_slots.requires_grad_(stage == "1b" and cfg.num_latent_slots > 0)
        self.train(self.training)

    def upgrade_probe_heads(self, *, pointer_mode: str | None = None,
                            offset_vision_skip: bool | None = None, offset_mode: str | None = None,
                            offset_decode: str | None = None, refusal_spatial_features: bool | None = None,
                            router_lr: float | None = None, native_refusal_prior: bool | None = None) -> None:
        """Preserve compatible probe weights. A new v2 tower gets its own initialization."""
        if self.has_adapter or self._merged_fast_only:
            raise ValueError("Head upgrades require an unadapted probe")
        old = self.config
        changes = dict(pointer_mode=pointer_mode, offset_vision_skip=offset_vision_skip,
                       offset_mode=offset_mode, offset_decode=offset_decode,
                       refusal_spatial_features=refusal_spatial_features, router_lr=router_lr,
                       native_refusal_prior=native_refusal_prior)
        if offset_mode == "subpatch_local" and offset_vision_skip is None:
            changes["offset_vision_skip"] = False
        cfg = replace(old, **{k: v for k, v in changes.items() if v is not None})
        if cfg == replace(old, router_lr=cfg.router_lr, offset_decode=cfg.offset_decode):
            # LR and decoding changes have no parameters. Keep the training RNG untouched.
            self.heads.offset_decode = cfg.offset_decode
            self.config = cfg
            return
        if (POINTER_MODES.index(cfg.pointer_mode) < POINTER_MODES.index(old.pointer_mode)
                or (old.offset_mode == "subpatch_local" and cfg.offset_mode != old.offset_mode)
                or (old.offset_vision_skip and cfg.offset_mode == "legacy" and not cfg.offset_vision_skip)
                or (old.native_refusal_prior and not cfg.native_refusal_prior)
                or (old.refusal_spatial_features and not cfg.refusal_spatial_features)):
            raise ValueError("Cannot discard trained head branches on transition")
        new = SkyCUAHeads(cfg, self.base.config.text_config.num_attention_heads,
                          self.heads.vision_width).to(self.action_slots.weight.device)
        state = new.state_dict()
        for name, value in self.heads.state_dict().items():
            # The old unscaled pointer and softmax router violate v2's small residual
            # initialization. Never transplant softmax coefficients into a signed sum.
            if (cfg.pointer_mode == "attn_fused_v2" and old.pointer_mode != cfg.pointer_mode
                    and name.startswith(("pointer.", "router."))):
                continue
            if old.offset_mode != cfg.offset_mode and name.startswith(("offset.", "vision_norm.")):
                continue
            if cfg.native_refusal_prior and not old.native_refusal_prior and name.startswith("refusal.3."):
                continue  # Start from exactly the native odds, retaining the residual trunk.
            if name == "offset.1.weight" and value.shape != state[name].shape:
                state[name].zero_()[:, :value.shape[1]].copy_(value)
            else:
                state[name].copy_(value)
        self.heads = new.train(self.training)
        self.config = cfg

    def train(self, mode: bool = True) -> SkyCUAModel:
        super().train(mode)
        if self.config.stage != "1b":
            self.backbone.eval()
        self.base.model.visual.eval()
        return self

    def forward(self, prompt: CompiledPrompt, target_indices: Tensor | None = None, *,
                return_anchor_logits: bool = False, prepared: PreparedInputs | None = None) -> dict[str, Tensor]:
        return self.forward_fast(prompt, target_indices, return_anchor_logits=return_anchor_logits, prepared=prepared)

    def forward_fast(self, prompt: CompiledPrompt, target_indices: Tensor | None = None, *,
                     return_anchor_logits: bool = False, prepared: PreparedInputs | None = None) -> dict[str, Tensor]:
        with self._route_lock:
            feat = self.extract_features(prompt, return_anchor_logits=return_anchor_logits, prepared=prepared)
            result = self.heads(feat.action, feat.visual, prompt.grid_hw, target_indices=target_indices,
                                **feat.head_kwargs())
            if feat.attention_logits is not None:
                result["attention_logits"] = feat.attention_logits
            if feat.anchor_logits is not None:
                result["anchor_logits"] = feat.anchor_logits
            if feat.native_refusal_logit is not None:
                result["native_refusal_logit"] = feat.native_refusal_logit
            result["closing_think_hidden"] = feat.closing
            result["is_refusal"] = result["refusal_prob"] >= self.config.refusal_threshold
            return result

    def _features(self, prompt: CompiledPrompt) -> tuple[Tensor, Tensor, Tensor, tuple[Tensor, ...]]:
        """Preserve the original four outputs for existing causality probes."""
        return self.extract_features(prompt)[:4]

    def prepare_inputs(self, prompt: CompiledPrompt) -> PreparedInputs:
        if (prompt.mode != "fast" or prompt.slot_positions.numel() != self.config.num_latent_slots+1
                or prompt.action_pos is None or prompt.action_pos < 1 or prompt.closing_think_pos is None):
            raise ValueError("Wrong fast prompt layout")
        m = self.base.model
        grid, img = prompt.image_grid_thw, prompt.image_positions
        with torch.no_grad():
            pos, _ = m.get_rope_index(
                input_ids=prompt.input_ids, mm_token_type_ids=prompt.mm_token_type_ids,
                image_grid_thw=grid, attention_mask=prompt.attention_mask,
            )
            if pos.shape != (3, 1, prompt.input_ids.shape[1]):
                raise ValueError("Expected explicit three-axis positions")
            embeddings = m.get_input_embeddings()(prompt.input_ids)
            vis_out = m.get_image_features(pixel_values=prompt.pixel_values, image_grid_thw=grid,
                                           return_dict=True)
            v = vis_out.pooler_output[0].to(embeddings)
            pre = (pre_merger_rows(vis_out.last_hidden_state, img.numel(), self.heads.vision_width)
                   if self.config.offset_mode == "subpatch_local" else None)
            del vis_out
            if v.shape != (img.numel(), self.config.hidden_size):
                raise ValueError("Visual feature count mismatch")
            embeddings.index_copy_(1, img, v.unsqueeze(0))
        return PreparedInputs(embeddings, pos, v, pre)

    def _language_states(self, prompt: CompiledPrompt, inputs: PreparedInputs) -> Tensor:
        return self._language_output(prompt, inputs, use_cache=False).last_hidden_state[0]

    def _language_output(self, prompt, inputs, *, use_cache):
        embeddings, pos = inputs.embeddings, inputs.positions
        slots = torch.cat((self.latent_slots.weight[:self.config.num_latent_slots],
                           self.action_slots.weight), dim=0)
        e = embeddings.index_copy(1, prompt.slot_positions, slots.to(embeddings).unsqueeze(0))
        if self.config.backbone_type == "qwen4_moe":
            # The multimodal wrapper would reverse-lookup the learned embeddings.
            # PLE requires the original discrete IDs, including slot placeholders.
            bidir = self.config.prefix_bidir and not self._native and prompt.mode == "fast"
            if bidir and prompt.writer_prefix_length:
                from .qwen4_moe_backbone import teacher_suffix
                return teacher_suffix(self.base.model.language_model, prompt, e, pos)
            return self.base.model.language_model(
                inputs_embeds=e, position_ids=pos, ple_input_ids=prompt.input_ids,
                cua_prefix_end=prompt.action_pos + 1 if bidir else 0,
                use_cache=use_cache, return_dict=True)
        if self.config.prefix_bidir and not self._native and prompt.mode == "fast":
            return self._prefix_output(e, pos, prompt.action_pos + 1, use_cache,
                                       prompt.writer_prefix_length if getattr(self.config, "format_version", None)
                                       == "qwen38_tool_v1" else 0)
        return self.base.model(
            inputs_embeds=e, position_ids=pos, attention_mask=prompt.attention_mask,
            mm_token_type_ids=prompt.mm_token_type_ids, image_grid_thw=prompt.image_grid_thw,
            use_cache=use_cache, output_hidden_states=False, return_dict=True,
        )

    def _prefix_output(self, embeddings, positions, end, use_cache, opener=0):
        """Single unpadded request. Never expose suffix K/V to a prefix query."""
        model = self.base.model
        language = model.language_model
        # Qwen's merge_with_config_defaults forwards is_causal to FA2/SDPA
        # and builds the corresponding bidirectional mask for eager. GDN
        # only sees the ordinary unpadded causal convolution/recurrence.
        with self._route_lock, ExitStack() as stack:
            if end == embeddings.size(1):
                # Inference prefill and teacher forcing must initialize GDN identically.
                cache = _WriterCache(config=language.config) if use_cache else None
                return model(inputs_embeds=embeddings, position_ids=positions,
                             is_causal=False, past_key_values=cache, use_cache=use_cache, return_dict=True)

            if opener and not use_cache:
                return _dense_xml_suffix(language, embeddings, positions, end, opener)

            cache = _WriterCache(config=language.config)
            if language.training and language.gradient_checkpointing:
                # Replaying a cached layer mutates shared cache buffers in-place, while
                # disabling checkpointing across all 64 layers of 27B OOMs on writer samples.
                # Checkpoint each prefix layer functionally with an isolated cache and
                # return (hidden_states, state_a, state_b) cleanly into `cache`.
                hidden = embeddings[:, :end]
                prefix_pos = positions[..., :end]
                text_pos = prefix_pos[0] if prefix_pos.ndim == 3 and prefix_pos.shape[0] == 4 else None
                rope_pos = prefix_pos[1:] if text_pos is not None else prefix_pos
                pos_emb = language.rotary_emb(hidden, rope_pos)
                layer_types = language.config.layer_types
                for i, layer in enumerate(language.layers[:language.config.num_hidden_layers]):
                    is_lin = layer_types[i] == "linear_attention"

                    def _step(h, _layer=layer, _i=i, _is_lin=is_lin):
                        prev_gc = _layer.gradient_checkpointing
                        _layer.gradient_checkpointing = False
                        try:
                            local = _WriterCache(config=language.config)
                            out_h = _layer(
                                h,
                                position_embeddings=pos_emb,
                                attention_mask=None,
                                position_ids=text_pos,
                                past_key_values=local,
                                use_cache=True,
                                is_causal=False,
                            )
                        finally:
                            _layer.gradient_checkpointing = prev_gc
                        slot = local.layers[_i]
                        if _is_lin:
                            if hasattr(local, "get_conv_state"):
                                return out_h, local.get_conv_state(_i), local.get_recurrent_state(_i)
                            return out_h, slot.conv_states, slot.recurrent_states
                        return out_h, slot.keys, slot.values

                    hidden, state_a, state_b = checkpoint(_step, hidden, use_reentrant=False)
                    if is_lin:
                        cache.update_conv_state(state_a, i)
                        cache.update_recurrent_state(state_b, i)
                    else:
                        cache.update(state_a, state_b, i)
                prefix_hidden = language.norm(hidden)
                for module in (language, *language.layers):
                    if module.gradient_checkpointing:
                        stack.callback(setattr, module, "gradient_checkpointing", True)
                        module.gradient_checkpointing = False
            else:
                prefix = model(inputs_embeds=embeddings[:, :end], position_ids=positions[..., :end],
                               is_causal=False, past_key_values=cache, use_cache=True, return_dict=True)
                prefix_hidden = prefix.last_hidden_state
            suffix = model(inputs_embeds=embeddings[:, end:], position_ids=positions[..., end:],
                           is_causal=True, past_key_values=cache, use_cache=True, return_dict=True)
            suffix.last_hidden_state = torch.cat((prefix_hidden, suffix.last_hidden_state), dim=1)
            if not use_cache:
                if hasattr(suffix, "cache"):
                    suffix.cache = None
                else:
                    suffix.past_key_values = None
            return suffix

    @contextmanager
    def _causal_base(self):
        with self._route_lock, (self.backbone.disable_adapter() if self.has_adapter else nullcontext()):
            previous, self._native = self._native, True
            try:
                yield
            finally:
                self._native = previous

    @torch.no_grad()
    def native_anchor_logits(self, prompt: CompiledPrompt, prepared: PreparedInputs | None = None) -> Tensor:
        """Score both positions on the same current slots with adapters off, before DDP forward."""
        if not self.has_adapter:
            raise RuntimeError("Anchoring requires unmerged Stage 1b adapters")
        with self._causal_base():
            states = self._language_states(prompt, prepared or self.prepare_inputs(prompt))
            a = prompt.action_pos
            return self.base.lm_head(states[a-1:a+1]).float()

    def extract_features(self, prompt: CompiledPrompt, *, return_anchor_logits: bool = False,
                         prepared: PreparedInputs | None = None) -> FastFeatures:
        inputs = prepared or self.prepare_inputs(prompt)
        m, img, v = self.base.model, prompt.image_positions, inputs.merger
        taps: dict[int, Tensor] = {}

        def capture(index: int):
            def hook(module: nn.Module, inputs: tuple, output: Tensor) -> None:
                # Checkpoint replay runs after hooks are removed. Do not create
                # saved tensors (including gather indices) inside this hook.
                taps[index] = output
            return hook

        capture_maps = (ActionAttention(m.language_model.layers, prompt)
                        if self.config.pointer_mode != "standard" else None)
        with ExitStack() as stack:
            if self.config.stage != "1b":
                stack.enter_context(torch.no_grad())
            if capture_maps is not None:
                stack.enter_context(capture_maps.capture())
            if self.config.key_source == "multilayer_23_27_31":
                for i in self.full_layers[-3:-1]:
                    handle = m.language_model.layers[i].register_forward_hook(capture(i))
                    stack.callback(handle.remove)
            states = self._language_states(prompt, inputs)
        a = prompt.action_pos
        anchors = self.base.lm_head(states[a-1:a+1]).float() if return_anchor_logits else None
        prior = None
        if self.config.native_refusal_prior:
            prev = anchors[0] if anchors is not None else self.base.lm_head(states[a-1:a].detach())[0]
            prior = native_refusal_log_odds(prev)
        extra = (v,) if self.config.key_source == "merger_final" else tuple(
            taps[i][0].index_select(0, img) for i in sorted(taps)
        )
        return FastFeatures(states[prompt.action_pos], states.index_select(0, img),
                            states[prompt.closing_think_pos], extra,
                            capture_maps.logits() if capture_maps is not None else None,
                            v if self.config.offset_vision_skip else None, inputs.pre_merger, prior, anchors)

    def merge_lora_for_fast_serve(self) -> SkyCUAModel:
        """Fold LoRA weights into an eval-only in-memory fast copy for zero adapter overhead.
        Does not touch saved checkpoints. Disables native_route on this merged instance."""
        if self.training:
            raise RuntimeError("Call eval() before merging LoRA for fast serving")
        if self.has_adapter:
            self.backbone = self.backbone.merge_and_unload()
            self.backbone.requires_grad_(False)
            self.has_adapter = False
            self._merged_fast_only = True
            promote_gdn(self.base)
        return self

    @contextmanager
    def native_route(self) -> Iterator[None]:
        """Move adapter switching outside paired timing. The caller must be in eval mode."""
        if self.training:
            raise RuntimeError("Call eval() before native generation")
        if self._merged_fast_only:
            raise RuntimeError("Cannot invoke native_route after merge_lora_for_fast_serve()")
        with self._causal_base():
            self.base.model.rope_deltas = None
            try:
                yield
            finally:
                self.base.model.rope_deltas = None

    @torch.inference_mode()
    def generate_native(self, prompt: CompiledPrompt, max_new_tokens: int = 1024, **kwargs: Any) -> Tensor:
        with self.native_route():
            return self.generate_on_native_route(prompt, max_new_tokens, **kwargs)

    def generate_on_native_route(
        self,
        prompt: CompiledPrompt,
        max_new_tokens: int = 1024,
        *,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        force_close_think_tokens: int = 0,
        tokenizer: Any = None,
    ) -> Tensor:
        if prompt.mode not in ("native_think", "native_no_think"):
            raise ValueError("Native generation requires an unmodified template")
        self.base.model.rope_deltas = None
        try:
            gen_kwargs: dict[str, Any] = dict(
                input_ids=prompt.input_ids,
                attention_mask=prompt.attention_mask,
                pixel_values=prompt.pixel_values,
                image_grid_thw=prompt.image_grid_thw,
                mm_token_type_ids=prompt.mm_token_type_ids,
                do_sample=bool(do_sample),
                num_beams=1,
                use_cache=True,
                logits_to_keep=1,
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=False,
            )
            if do_sample:
                gen_kwargs.update(temperature=float(temperature), top_p=float(top_p), top_k=int(top_k))
            ids = self.base.generate(**gen_kwargs)
            gen_ids = ids[0, prompt.input_ids.shape[1]:]
            if (
                force_close_think_tokens > 0
                and tokenizer is not None
                and prompt.mode == "native_think"
                and gen_ids.numel() >= max_new_tokens
            ):
                eos_id = getattr(tokenizer, "eos_token_id", None)
                eos_set = set(eos_id) if isinstance(eos_id, (list, tuple, set)) else ({eos_id} if eos_id is not None else set())
                ended_eos = gen_ids.numel() > 0 and int(gen_ids[-1].item()) in eos_set
                if not ended_eos:
                    raw_p1 = tokenizer.decode(gen_ids, skip_special_tokens=False)
                    suffix_text = "\n</think>\n" if "</think>" not in raw_p1 else "\n"
                    suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)
                    suffix_t = torch.tensor([suffix_ids], dtype=ids.dtype, device=ids.device)
                    new_input_ids = torch.cat([ids, suffix_t], dim=1)
                    new_attn = torch.ones_like(new_input_ids)
                    mm_tids = prompt.mm_token_type_ids
                    if mm_tids is not None:
                        extra_len = new_input_ids.shape[1] - mm_tids.shape[1]
                        if extra_len > 0:
                            mm_tids = torch.cat(
                                [mm_tids, torch.zeros((mm_tids.shape[0], extra_len), dtype=mm_tids.dtype, device=mm_tids.device)],
                                dim=1,
                            )
                    self.base.model.rope_deltas = None
                    ids_p2 = self.base.generate(
                        input_ids=new_input_ids,
                        attention_mask=new_attn,
                        pixel_values=prompt.pixel_values,
                        image_grid_thw=prompt.image_grid_thw,
                        mm_token_type_ids=mm_tids,
                        do_sample=False,
                        num_beams=1,
                        use_cache=True,
                        logits_to_keep=1,
                        max_new_tokens=int(force_close_think_tokens),
                        return_dict_in_generate=False,
                    )
                    return ids_p2[0, prompt.input_ids.shape[1]:]
            return gen_ids
        finally:
            self.base.model.rope_deltas = None

    def _delta(self) -> dict[str, Tensor]:
        return {n: p for n, p in self.named_parameters()
                if not n.startswith("backbone.") or ".lora_" in n}

    def save_checkpoint(self, directory: str | Path, training_state: dict[str, Any] | None = None) -> None:
        """Publish one immutable update atomically. Never serialize original model parameters."""
        dest = Path(directory)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and any(dest.iterdir()):
            raise FileExistsError(dest)
        metadata = {
            "version": self.checkpoint_version, "model": asdict(self.config),
            "precision": {"backbone": "bf16", "gdn_A_log_norm": "fp32", "heads_slots_lora": "fp32"},
            "adapter": {"r": self.config.lora_rank, "alpha": self.config.lora_alpha,
                        "start_layer": self.config.lora_start_layer, "dropout": 0., "bias": "none",
                        "targets": list(self.config.lora_targets())}
                       if self.has_adapter else None,
        }
        if self.config.backbone_type == "qwen4_moe":
            metadata["precision"].pop("gdn_A_log_norm")
        # Keep legacy causal metadata byte-compatible with older readers.
        if not (self.config.prefix_bidir or self.config.lora_all_full_attn):
            for flag in ("prefix_bidir", "lora_all_full_attn"):
                metadata["model"].pop(flag)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".saving-") as tmp:
            root = Path(tmp)
            save_file({n: p.detach().cpu().contiguous() for n, p in self._delta().items()},
                      root / "delta.safetensors")
            if hasattr(self, "_sign_checkpoint"):
                self._sign_checkpoint(root, metadata)
            (root / "config.json").write_text(json.dumps(metadata, indent=2))
            if training_state is not None:
                torch.save(training_state, root / "training.pt")
            os.replace(root, dest)

    @classmethod
    def load_checkpoint(cls, base_model_path: str, ckpt_dir: str | Path, *,
                        attn_implementation: str = "sdpa", cpu_ngram_offload=True) -> SkyCUAModel:
        root = Path(ckpt_dir)
        meta = json.loads((root / "config.json").read_text())
        if meta["version"] != cls.checkpoint_version:
            raise ValueError("Unknown checkpoint version")
        # Version 1 predates configurable adapters. Missing fields use the original 16/32/16.
        cfg = cls.config_cls(**meta["model"])
        adapter = meta.get("adapter")
        if cfg.stage == "1b":
            # Alpha changes behavior without changing tensor shapes.
            if (not adapter or adapter["r"] != cfg.lora_rank or adapter["alpha"] != cfg.lora_alpha
                    or adapter.get("start_layer", 16) != cfg.lora_start_layer
                    or adapter["targets"] != list(cfg.lora_targets())):
                raise ValueError("Inconsistent LoRA checkpoint metadata")
        elif adapter is not None:
            raise ValueError("Frozen checkpoint must not contain an adapter")
        model = cls.from_pretrained(base_model_path, cfg, attn_implementation=attn_implementation,
                                    cpu_ngram_offload=cpu_ngram_offload)
        if model.config.layer_types != cfg.layer_types or model.config.hidden_size != cfg.hidden_size:
            raise ValueError("Checkpoint and backbone layout differ")
        weights = load_file(policy_weights(root))
        params = model._delta()
        if params.keys() != weights.keys():
            raise ValueError("Missing or unexpected slot, head or adapter parameters")
        with torch.no_grad():
            for name, param in params.items():
                value = weights[name]
                if param.shape != value.shape or value.dtype != torch.float32:
                    raise ValueError(f"Incompatible checkpoint tensor {name}")
                param.copy_(value)
        promote_gdn(model.base)
        return model.eval()

    @staticmethod
    def load_training_state(ckpt_dir: str | Path) -> dict[str, Any]:
        return torch.load(Path(ckpt_dir) / "training.pt", map_location="cpu", weights_only=True)
