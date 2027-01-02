"""Row-independent reductions for the private prefill's narrow projections."""

import os
from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _project(x, w, y, rows, width: tl.constexpr, outputs: tl.constexpr,
             block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr):
    m = tl.program_id(0) * block_m + tl.arange(0, block_m)
    n = tl.program_id(1) * block_n + tl.arange(0, block_n)
    k = tl.arange(0, block_k)
    acc = tl.zeros((block_m, block_n), tl.float32)
    # One program owns the whole reduction. Never split K based on prompt length.
    for i in range(0, width, block_k):
        a = tl.load(x + m[:, None] * width + i + k[None, :], m[:, None] < rows, 0)
        b = tl.load(w + n[None, :] * width + i + k[:, None], n[None, :] < outputs, 0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
    tl.store(y + m[:, None] * outputs + n[None, :], acc,
             (m[:, None] < rows) & (n[None, :] < outputs))


def _linear(self, x):
    w = self.weight
    outputs, width = w.shape
    rows = x.numel() // width
    if (not x.is_cuda or x.dtype != w.dtype or not x.is_contiguous() or not w.is_contiguous()
            or self.bias is not None or width % 32 or rows <= 16 or rows > 4096):
        return F.linear(x, w, self.bias)
    y = x.new_empty((*x.shape[:-1], outputs))
    _project[(triton.cdiv(rows, 32), triton.cdiv(outputs, 32))](
        x, w, y, rows, width, outputs, 32, 32, 32, num_warps=2,
    )
    return y


def bind_projections(layers):
    """Leave the live model, wide GEMMs and short writer continuations alone."""
    for name, module in layers.named_modules():
        if isinstance(module, torch.nn.Linear) and (
            name.endswith((".in_proj_a", ".in_proj_b")) or ".lora_A." in name
        ):
            module.forward = MethodType(_linear, module)


@triton.jit
def _add_adapter(base, delta, scale, length, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    x = tl.load(base + i, mask=i < length, other=0.).to(tl.float32)
    y = tl.load(delta + i, mask=i < length, other=0.)
    tl.store(base + i, x + y * scale, mask=i < length)


def _adapter(self, x, *args, **kwargs):
    # Keep both GEMM reductions unchanged. Fuse only PEFT's FP32 multiply,
    # residual add and final cast into the private, freshly allocated output.
    if (args or kwargs or self.training or not torch.is_inference_mode_enabled()
            or not x.is_cuda or x.dtype != torch.bfloat16 or self.disable_adapters
            or self.merged or self.active_adapters != ["default"]):
        return self.original_forward(x, *args, **kwargs)
    base = self.base_layer(x)
    delta = self.lora_B["default"](self.lora_A["default"](x.float()))
    _add_adapter[(triton.cdiv(base.numel(), 1024),)](
        base, delta, self.scaling["default"], base.numel(), 1024, enable_fp_fusion=False,
    )
    return base


def _adapter_bf16(self, x, *args, **kwargs):
    # Opt-in BF16 LoRA: eliminates x.float(), FP32 SGEMM, delta alloc, and _add_adapter launch.
    if (args or kwargs or self.training or not torch.is_inference_mode_enabled()
            or not x.is_cuda or x.dtype != torch.bfloat16 or self.disable_adapters
            or self.merged or self.active_adapters != ["default"]):
        return self.original_forward(x, *args, **kwargs)
    base = self.base_layer(x)
    h = F.linear(x, self._lora_a_bf16)
    base.view(-1, base.shape[-1]).addmm_(h.view(-1, h.shape[-1]), self._lora_b_bf16_t)
    return base


def bind_adapters(layers):
    from peft.tuners.lora.layer import Linear

    use_bf16 = os.getenv("SKYCUA_BF16_LORA", "0") == "1"
    for module in layers.modules():
        if (isinstance(module, Linear) and "default" in module.lora_A
                and module.lora_A["default"].weight.dtype in (torch.float32, torch.bfloat16)
                and module.lora_B["default"].weight.dtype in (torch.float32, torch.bfloat16)
                and "default" not in module.lora_variant):
            module.original_forward = module.forward
            if use_bf16:
                a_bf16 = module.lora_A["default"].weight.detach().to(torch.bfloat16).contiguous()
                b_scaled_t = (
                    module.lora_B["default"].weight.detach().float() * module.scaling["default"]
                ).to(torch.bfloat16).T.contiguous()
                module.lora_A["default"].weight.data = a_bf16
                module.lora_B["default"].weight.data = b_scaled_t.T
                module.scaling["default"] = 1.0
                module._lora_a_bf16 = a_bf16
                module._lora_b_bf16_t = b_scaled_t
                module.forward = MethodType(_adapter_bf16, module)
            else:
                module.forward = MethodType(_adapter, module)
