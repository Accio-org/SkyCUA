"""Separable fixed-point RGB bicubic resize with Pillow-compatible rounding."""

import math
from functools import lru_cache

from PIL import Image
import numpy as np
import torch
import triton
import triton.language as tl
from triton.errors import TritonError


def coefficients(src, dst, bits=22):
    scale = src / dst
    width = max(scale, 1.0)
    taps = 2 * math.ceil(width * 2) + 1
    centers = (np.arange(dst) + 0.5) * scale
    starts = np.maximum(0, (centers - 2 * width + 0.5).astype(int))
    pixels = starts[:, None] + np.arange(taps)
    x = np.abs((pixels + 0.5 - centers[:, None]) / width)
    w = np.where(x < 1, 1 + x * x * (1.5 * x - 2.5), np.where(x < 2, -0.5 * (x - 1) * (x - 2) ** 2, 0.0))
    w[pixels >= src] = 0
    w /= w.sum(axis=1, keepdims=True)
    quantized = np.trunc(w * (1 << bits) + np.sign(w) * 0.5)
    return tuple(torch.as_tensor(a, dtype=torch.int32, device="cuda") for a in (starts, quantized))


@triton.jit
def _pass(
    src,
    dst,
    start,
    weights,
    N: tl.constexpr,
    taps: tl.constexpr,
    stride: tl.constexpr,
    before: tl.constexpr,
    after: tl.constexpr,
    block: tl.constexpr,
    bits: tl.constexpr,
):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    axis = idx // stride % after
    origin = tl.load(start + axis)
    base = (idx // (stride * after)) * stride * before + idx % stride
    value = tl.full((block,), 1 << (bits - 1), tl.int32)
    for j in tl.static_range(taps):
        rgb = tl.load(src + base + (origin + j) * stride, (idx < N) & (origin + j < before), 0)
        value += rgb.to(tl.int32) * tl.load(weights + axis * taps + j)
    tl.store(dst + idx, tl.minimum(255, tl.maximum(0, value >> bits)), idx < N)


class Resize:
    def __init__(self, src, dst, bits=22):
        self.src, self.dst = src, dst
        self.bits = bits
        self.tables = [coefficients(a, b, bits) for a, b in zip(src, dst)]

    def __call__(self, image):
        if image.size != self.src or image.mode != "RGB":
            raise ValueError("Expected fixed-size RGB input")
        x = torch.from_numpy(np.array(image)).pin_memory().cuda(non_blocking=True)
        for dim, (start, weights) in zip((1, 0), self.tables):
            if self.src[1 - dim] == self.dst[1 - dim]:
                continue
            shape = list(x.shape)
            shape[dim] = len(start)
            y = x.new_empty(shape)
            _pass[(triton.cdiv(y.numel(), 256),)](
                x,
                y,
                start,
                weights,
                y.numel(),
                weights.size(1),
                x.stride(dim),
                x.shape[dim],
                y.shape[dim],
                256, self.bits,
            )
            x = y
        return x


def resize_rgb(image, size, device):
    """Return HWC uint8, or defer unsupported shapes to the caller's Pillow path."""
    if (device.type != "cuda" or image.mode != "RGB" or min(*image.size, *size) < 1
            or max(*image.size, *size) > 16384
            or any(a > 8 * b for a, b in zip(image.size, size))):
        return None
    try:
        with torch.cuda.device(device):
            return _plan(image.size, size, torch.cuda.current_device())(image)
    except TritonError as exc:
        raise RuntimeError("Unable to launch bicubic resize") from exc


@lru_cache(maxsize=16)
def _plan(src, dst, device_index):
    return Resize(src, dst)


@lru_cache(maxsize=4)
def _dense_plan(size, device_index):
    # The tensor processor uses int16 taps with one precision per axis.
    # Only use the two exhaustively checked vertical resizes for desktop RGB.
    return Resize((1920, 1080), size, bits=15 if size[1] == 1056 else 14)


@lru_cache(maxsize=4)
def _normalized_values(device_index):
    # CUDA division can differ in the last bit. Reproduce the CPU processor
    # on all 256 channel values once and perform a gather on the device.
    return torch.arange(256, dtype=torch.float32).sub_(127.5).div_(127.5).cuda(device_index)


def dense_pixels(image, size, processor, device):
    """Preserve the processor's uint8 rounding before normalization and patchification."""
    if (processor.resample != Image.Resampling.BICUBIC or image.mode != "RGB"
            or not processor.do_normalize or not processor.do_rescale
            or tuple(processor.image_mean) != (0.5,) * 3 or tuple(processor.image_std) != (0.5,) * 3
            or processor.rescale_factor != 1 / 255):
        return None
    with torch.cuda.device(device):
        if image.size == size:
            pixels = torch.from_numpy(np.array(image)).pin_memory().cuda(non_blocking=True)
        elif image.size == (1920, 1080) and size in ((1920, 1056), (1920, 1088)):
            pixels = _dense_plan(size, torch.cuda.current_device())(image)
        else:
            return None
        x = _normalized_values(torch.cuda.current_device())[pixels.int()].permute(2, 0, 1)[None]
        return processor.patchify(x, processor.patch_size, processor.merge_size,
                                  processor.temporal_patch_size)[0][0]
