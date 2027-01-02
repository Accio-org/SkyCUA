"""Fused fast-path ops for Qwen3.5: RMSNorm, RMSNormGated, and zero-copy MLP."""

from __future__ import annotations

import os
from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_and_mul_kernel(
    in_ptr,
    out_ptr,
    M,
    D,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D
    base = row.to(tl.int64) * (2 * D)
    g = tl.load(in_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(in_ptr + base + D + offs, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    tl.store(out_ptr + row.to(tl.int64) * D + offs, y.to(out_ptr.type.element_ty), mask=mask)


@triton.jit
def _add_adapter_strided_kernel(
    base_ptr,
    delta_ptr,
    scale,
    D,
    base_stride_m,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D
    b_idx = row.to(tl.int64) * base_stride_m + offs
    d_idx = row.to(tl.int64) * D + offs
    x = tl.load(base_ptr + b_idx, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(delta_ptr + d_idx, mask=mask, other=0.0)
    tl.store(base_ptr + b_idx, x + y * scale, mask=mask)


def fused_silu_and_mul(full_2d: torch.Tensor) -> torch.Tensor:
    M, two_d = full_2d.shape
    D = two_d // 2
    out = torch.empty((M, D), dtype=full_2d.dtype, device=full_2d.device)
    _silu_and_mul_kernel[(M, triton.cdiv(D, 1024))](full_2d, out, M, D, 1024, num_warps=4)
    return out


def _resolve_vllm_rms_norm():
    if not torch.cuda.is_available():
        return None
    try:
        from vllm import _custom_ops as ops
    except (ImportError, RuntimeError):
        return None
    return getattr(ops, "rms_norm", None)


def _resolve_rms_norm_gated():
    if not torch.cuda.is_available():
        return None
    for module_name in (
        "fla.modules.fused_norm_gate",
        "vllm.third_party.flash_linear_attention.ops.fused_norm_gate",
    ):
        try:
            mod = __import__(module_name, fromlist=["rms_norm_gated"])
            fn = getattr(mod, "rms_norm_gated", None)
            if fn is not None:
                return fn
        except (ImportError, RuntimeError):
            continue
    return None


def _rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return self._orig_forward(x)
    x_2d = x.view(-1, x.shape[-1])
    out = torch.empty_like(x_2d)
    self._vllm_rms_norm(out, x_2d, self._w_plus_1_bf16, self.eps)
    return out.view_as(x)


def _rms_norm_gated_forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if not hidden_states.is_cuda or not gate.is_cuda:
        return self._orig_forward(hidden_states, gate)
    return self._fused_rms_norm_gated(
        hidden_states,
        gate,
        self.weight,
        None,
        activation=self.activation,
        eps=self.variance_epsilon,
    )


def _merged_dense_weight(gp_base, up_base) -> torch.Tensor | None:
    """Return a zero-copy [2*D, K] view if gate_proj and up_proj are adjacent slices."""
    if not (isinstance(gp_base, torch.nn.Linear) and isinstance(up_base, torch.nn.Linear)):
        return None
    if gp_base.bias is not None or up_base.bias is not None:
        return None
    gw, uw = gp_base.weight, up_base.weight
    if (
        gw.shape != uw.shape
        or gw.dtype != uw.dtype
        or gw.device != uw.device
        or not gw.is_contiguous()
        or not uw.is_contiguous()
        or gw.untyped_storage().data_ptr() != uw.untyped_storage().data_ptr()
        or uw.storage_offset() != gw.storage_offset() + gw.numel()
    ):
        return None
    d, k = gw.shape
    return torch.empty((0,), dtype=gw.dtype, device=gw.device).set_(
        gw.untyped_storage(), gw.storage_offset(), (2 * d, k), (k, 1)
    )


def _mlp_fused_forward(self, x: torch.Tensor) -> torch.Tensor:
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not torch.is_inference_mode_enabled()
        or self.training
    ):
        return self._orig_forward(x)
    if self._gu_runner is not None:
        full = self._gu_runner._call_base(x)
    else:
        full = F.linear(x, self._gu_weight)
    full_2d = full.view(-1, full.shape[-1])
    M = full_2d.shape[0]
    D = self._gu_inter
    mode = self._gu_lora_mode
    if mode == "bf16":
        if (
            self.gate_proj.disable_adapters
            or self.up_proj.disable_adapters
            or self.gate_proj.merged
            or self.up_proj.merged
            or self.gate_proj.active_adapters != ["default"]
            or self.up_proj.active_adapters != ["default"]
        ):
            return self._orig_forward(x)
        h = F.linear(x, self._gu_lora_a).view(-1, 2 * self._gu_rank)
        full_2d[:, :D].addmm_(h[:, : self._gu_rank], self._gate_lora_b_t)
        full_2d[:, D:].addmm_(h[:, self._gu_rank :], self._up_lora_b_t)
    elif mode == "fp32":
        gp, up = self.gate_proj, self.up_proj
        if (
            gp.disable_adapters
            or up.disable_adapters
            or gp.merged
            or up.merged
            or gp.active_adapters != ["default"]
            or up.active_adapters != ["default"]
        ):
            return self._orig_forward(x)
        x_f32 = x.float()
        dg = gp.lora_B["default"](gp.lora_A["default"](x_f32)).view(M, D)
        du = up.lora_B["default"](up.lora_A["default"](x_f32)).view(M, D)
        grid = (M, triton.cdiv(D, 1024))
        _add_adapter_strided_kernel[grid](
            full_2d, dg, gp.scaling["default"], D, 2 * D, 1024, enable_fp_fusion=False
        )
        _add_adapter_strided_kernel[grid](
            full_2d[:, D:], du, up.scaling["default"], D, 2 * D, 1024, enable_fp_fusion=False
        )
    act = fused_silu_and_mul(full_2d).view(*x.shape[:-1], D)
    return self.down_proj(act)


def bind_fast_ops(language_model) -> dict[str, int]:
    """Bind fused RMSNorm, RMSNormGated, and zero-copy MLP onto the fast-path HF model."""
    counts = {"rms_norm": 0, "rms_norm_gated": 0, "fused_mlp": 0}
    if os.getenv("SKYCUA_FAST_OPS", "1") == "0":
        return counts

    from peft.tuners.lora.layer import Linear as PeftLinear

    vllm_rms_norm = _resolve_vllm_rms_norm()
    fused_norm_gated = _resolve_rms_norm_gated()

    # 1. Fused (1 + w) RMSNorm and fused RMSNormGated
    for mod in language_model.modules():
        cls_name = type(mod).__name__
        if cls_name == "Qwen3_5RMSNorm" and vllm_rms_norm is not None and not hasattr(mod, "_orig_forward"):
            mod._w_plus_1_bf16 = (1.0 + mod.weight.detach().float()).to(torch.bfloat16).contiguous()
            mod._vllm_rms_norm = vllm_rms_norm
            mod._orig_forward = mod.forward
            mod.forward = MethodType(_rms_norm_forward, mod)
            counts["rms_norm"] += 1
        elif (
            cls_name == "Qwen3_5RMSNormGated"
            and fused_norm_gated is not None
            and not hasattr(mod, "_orig_forward")
        ):
            mod._fused_rms_norm_gated = fused_norm_gated
            mod._orig_forward = mod.forward
            mod.forward = MethodType(_rms_norm_gated_forward, mod)
            counts["rms_norm_gated"] += 1

    # 2. Zero-copy fused Qwen3_5MLP (eliminates separate gate/up copies + F.silu + mul)
    for layer in language_model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or hasattr(mlp, "_orig_forward"):
            continue
        gp, up = mlp.gate_proj, mlp.up_proj
        gp_base = gp.base_layer if isinstance(gp, PeftLinear) else gp
        up_base = up.base_layer if isinstance(up, PeftLinear) else up

        runner = None
        gu_weight = None
        inter = None
        if (
            hasattr(gp_base, "_runner")
            and hasattr(up_base, "_runner")
            and gp_base._runner is up_base._runner
            and getattr(gp_base, "_start", None) == 0
            and getattr(up_base, "_start", None) == getattr(gp_base, "_end", None)
        ):
            runner = gp_base._runner
            inter = gp_base._end
        else:
            gu_weight = _merged_dense_weight(gp_base, up_base)
            if gu_weight is not None:
                inter = gp_base.weight.shape[0]
        if runner is None and gu_weight is None:
            continue

        if isinstance(gp, PeftLinear) and isinstance(up, PeftLinear):
            if hasattr(gp, "_lora_a_bf16") and hasattr(up, "_lora_a_bf16"):
                mlp._gu_lora_mode = "bf16"
                mlp._gu_rank = gp._lora_a_bf16.shape[0]
                mlp._gu_lora_a = torch.cat([gp._lora_a_bf16, up._lora_a_bf16], dim=0).contiguous()
                mlp._gate_lora_b_t = gp._lora_b_bf16_t
                mlp._up_lora_b_t = up._lora_b_bf16_t
            elif (
                "default" in gp.lora_A
                and "default" in up.lora_A
                and gp.lora_A["default"].weight.dtype == torch.float32
                and up.lora_A["default"].weight.dtype == torch.float32
                and "default" not in gp.lora_variant
                and "default" not in up.lora_variant
            ):
                mlp._gu_lora_mode = "fp32"
            else:
                continue
        elif not isinstance(gp, PeftLinear) and not isinstance(up, PeftLinear):
            mlp._gu_lora_mode = None
        else:
            continue

        mlp._gu_runner = runner
        mlp._gu_weight = gu_weight
        mlp._gu_inter = inter
        mlp._orig_forward = mlp.forward
        mlp.forward = MethodType(_mlp_fused_forward, mlp)
        counts["fused_mlp"] += 1

    return counts
