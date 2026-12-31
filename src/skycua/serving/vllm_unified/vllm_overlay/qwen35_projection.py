"""Row-independent reductions for the private prefill's narrow projections."""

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


def bind_adapters(layers):
    from peft.tuners.lora.layer import Linear

    for module in layers.modules():
        if (isinstance(module, Linear) and "default" in module.lora_A
                and module.lora_A["default"].weight.dtype == torch.float32
                and module.lora_B["default"].weight.dtype == torch.float32
                and "default" not in module.lora_variant):
            module.original_forward = module.forward
            module.forward = MethodType(_adapter, module)
