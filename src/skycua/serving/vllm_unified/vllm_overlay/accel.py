"""Private, serialized, single-request fast-route resources."""

import copy
import os
from collections import OrderedDict
from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F
from PIL import Image

from ...images import image_key


def bucket_size(length, step=256):
    if not step or length > 4096:
        return length
    return ((length + step - 1) // step) * step


def pad_tokens(ids, positions, size):
    """RoPE is computed on the real sequence. Keep every prefix index unchanged."""
    n = ids.size(-1)
    pad = (0, size - n)
    return F.pad(ids, pad), F.pad(positions, pad), torch.arange(size, device=ids.device) < n


def mask_delta(data, valid, *, exponentiated=False):
    """Padding is an identity state transition, including the convolution spill."""
    q, k, v, g, beta = data
    dead = ~valid[:, None]
    return (
        *(x.masked_fill(dead[..., None], 0) for x in (q, k, v)),
        g.masked_fill(dead, float(exponentiated)),
        beta.masked_fill(dead, 0),
    )


@cache
def _capture_stream(device, owner, slot):
    # Pooled streams wrap around to vLLM's live capture streams. Its unpooled
    # handles live until process exit, so allocate once per bounded graph slot.
    try:
        from vllm.utils.torch_utils import new_unpooled_stream
    except ImportError:
        return torch.cuda.Stream(device=device)

    return new_unpooled_stream(device)


@dataclass
class _Capture:
    graph: torch.cuda.CUDAGraph
    static: tuple
    out: object
    keepalive: object
    slot: int


class GraphPool:
    """Only tensor inputs may vary within a key, including action and image indices."""

    def __init__(self, max_graphs=12):
        if type(max_graphs) is not int or not 0 <= max_graphs <= 64:
            raise ValueError("Expected 0..64 fast graphs")
        self.max_graphs = max_graphs
        self.graphs = OrderedDict()
        self.bucket_step = int(os.getenv("SKYCUA_BUCKET_STEP", "256"))
        if self.bucket_step not in (0, 256, 512):
            raise ValueError("Expected bucket step 0, 256 or 512")
        self.replays = self.hits = self.evictions = 0
        self.replay_stream = None

    def decoder_size(self, count, enabled):
        """A zero step disables decoder graphs only. Vision is keyed by grid."""
        if enabled and self.max_graphs and self.bucket_step and count <= 4096:
            return bucket_size(count, self.bucket_step)
        return None

    def _evict(self):
        # Drain the replay and any consumer (including the vision output clone)
        # before releasing the executable, tensors and captured metadata, in order.
        self.replay_stream.synchronize()
        entry = self.graphs.popitem(last=False)[1]
        entry.graph.reset()
        self.evictions += 1

    def execute(self, key, fn, args, *, keepalive=None):
        if key is None or not self.max_graphs:
            return fn(*args)
        caller = torch.cuda.current_stream(args[0].device)
        if self.replay_stream is not None and self.replay_stream != caller:
            self.replay_stream.synchronize()
        self.replay_stream = caller
        if key not in self.graphs:
            while len(self.graphs) >= self.max_graphs:
                self._evict()
            # A capture on a stream still backing another executable can
            # invalidate its resources when either graph is destroyed.
            occupied = {entry.slot for entry in self.graphs.values()}
            slot = next(i for i in range(self.max_graphs) if i not in occupied)
            stream = _capture_stream(args[0].device, type(self), slot)
            # Do not retain or overwrite LRU storage through static input aliases.
            static = tuple(t.clone() for t in args)
            stream.wait_stream(caller)
            with torch.cuda.stream(stream):
                for _ in range(2):
                    fn(*static)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = fn(*static)
            self.graphs[key] = _Capture(graph, static, out, keepalive, slot)
        else:
            self.hits += 1
            self.graphs.move_to_end(key)
            entry = self.graphs[key]
            graph, static, out = entry.graph, entry.static, entry.out
            for dst, src in zip(static, args, strict=True):
                dst.copy_(src)
        graph.replay()
        self.replays += 1
        return out


class VisualCache:
    """Per-replica LRU. Each encoder call owns exactly one image's storage."""

    def __init__(self, capacity=64):
        if not 0 <= capacity <= 128:
            raise ValueError("Expected 0..128 cached images")
        self.capacity = capacity
        self.entries = OrderedDict()
        self.hits = self.misses = 0

    def get(self, image, grid, dtype, device, encode):
        if self.capacity:
            key = (image_key(image), tuple(grid), dtype, device)
            if key in self.entries:
                self.hits += 1
                self.entries.move_to_end(key)
                return self.entries[key]
        self.misses += 1
        features = encode()
        if self.capacity:
            self.entries[key] = features
            if len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
        return features


class FastVision:
    """Image processor for a private copy of the prompt compiler's processor.

    Both Qwen processors expand token runs from the CPU grid. Consume pixels here,
    before text compilation, so even patchification is skipped on a visual hit.
    """

    def __init__(self, processor, device, dtype, encode, prepare=None, *, processor_resize=False):
        self.original = processor.image_processor
        self.processor = copy.copy(processor)
        self.processor.image_processor = self
        self.device, self.dtype, self.encode = device, dtype, encode
        self.cache = VisualCache(int(os.getenv("SKYCUA_VIT_CACHE", "64")))
        self.processor_resize = processor_resize
        self.gpu_resize = device.type == "cuda" and os.getenv("SKYCUA_GPU_RESIZE", "1") != "0"
        self.resize_hits = 0
        self.prepare = prepare
        self.towers = GraphPool(4)
        self.capture = False
        self.events = []

    def __getattr__(self, name):
        return getattr(self.original, name)

    def _resize(self, image, size):
        resized = None
        if self.gpu_resize and image.size != size and image.mode == "RGB":
            try:
                from ...accelerators.resize import resize_rgb

                resized = resize_rgb(image, size, self.device)
            except (ImportError, RuntimeError, ValueError):
                self.gpu_resize = False
            if resized is not None:
                self.resize_hits += 1
                resized = resized.permute(2, 0, 1)
        if resized is None:
            resized = image if image.size == size else image.resize(size, Image.Resampling.BICUBIC)
        return self.original([resized], do_resize=False, return_tensors="pt")

    def _one(self, image, size, grid, bounds):
        # The dense processor uses tensor bicubic interpolation. A PIL-style
        # resize has different rounding and changes downstream logits.
        pixels = None
        if self.processor_resize and self.gpu_resize:
            from ...accelerators.resize import dense_pixels
            pixels = dense_pixels(image, size, self.original, self.device)
            if pixels is not None and image.size != size:
                self.resize_hits += 1
        if pixels is None:
            batch = (self.original([image], size=bounds, return_tensors="pt") if self.processor_resize
                     else self._resize(image, size))
            if batch["image_grid_thw"].tolist() != [list(grid)]:
                raise ValueError("Fast image grid does not match the processor")
            pixels = batch["pixel_values"].to(self.device, non_blocking=True)
        if self.prepare is None:
            return self.encode(pixels, grid)
        # Static vision metadata is referenced by the captured kernels. Hold
        # it until eviction, and never cache a view of a replay output.
        key = grid if self.capture and pixels.size(0) <= 4096 * 4 else None
        meta = None if key in self.towers.graphs else self.prepare(grid)
        if pixels.is_cuda:
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
        features = self.towers.execute(key, lambda x: self.encode(x, grid, meta),
                                       (pixels,), keepalive=meta)
        if key:
            features = tuple(t.clone() for t in features)
        if pixels.is_cuda:
            end.record()
            self.events.append((begin, end))
        return features

    def encoder_ms(self):
        """Read only after the decoder's final event has synchronized."""
        return sum(start.elapsed_time(stop) for start, stop in self.events)

    def __call__(self, images, **kwargs):
        from transformers.feature_extraction_utils import BatchFeature
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        self.events.clear()
        bounds = kwargs.get("size") or self.original.size
        patch = self.original.patch_size
        grids, rows = [], []
        for image in images:
            if image.mode != "RGB":
                image = image.convert("RGB")
            h, w = smart_resize(image.height, image.width, patch * self.original.merge_size,
                                bounds["shortest_edge"], bounds["longest_edge"])
            grid = (1, h // patch, w // patch)
            grids.append(grid)
            rows.append(self.cache.get(image, grid, self.dtype, self.device,
                                       lambda: self._one(image, (w, h), grid, bounds)))
        # Only the current frame's raw subpatch rows enter the precision head.
        self.features = (torch.cat([p for p, _ in rows]) if len(rows) > 1 else rows[0][0], rows[-1][1])
        # The compiler requires a tensor, but no raw pixels cross into decoder graphs.
        return BatchFeature({"image_grid_thw": torch.tensor(grids), "pixel_values": torch.empty(0)})
