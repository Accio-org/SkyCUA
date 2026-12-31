"""Causal writer with fixed storage, private to the serialized fast route."""

import torch

from skycua.model import writer_attention
from .accel import _capture_stream
from .qwen35_gdn import FastWriterCache


class _DecodeCache(FastWriterCache):
    def __init__(self, config, source, capacity, device):
        super().__init__(config, torch.zeros(capacity, dtype=torch.bool, device=device))
        self.valid = None
        self.plan = getattr(source, "plan", None)
        self.indices = torch.arange(capacity, device=device)
        for i, layer in enumerate(self.layers):
            src = source.layers[i]
            if hasattr(layer, "cumulative_length_linear"):
                self.update_conv_state(source.get_conv_state(i), i)
                self.update_recurrent_state(source.get_recurrent_state(i).clone(), i)
            else:
                shape = (*src.keys.shape[:-2], capacity, src.keys.shape[-1])
                layer.keys, layer.values = src.keys.new_zeros(shape), src.values.new_zeros(shape)

    def restore(self, source, length):
        for i, layer in enumerate(self.layers):
            src = source.layers[i]
            if hasattr(layer, "cumulative_length_linear"):
                layer.cumulative_length_linear.copy_(src.cumulative_length_linear)
                self.get_conv_state(i).copy_(source.get_conv_state(i))
                self.get_recurrent_state(i).copy_(source.get_recurrent_state(i))
            else:
                layer.keys[..., :length, :].copy_(src.keys)
                layer.values[..., :length, :].copy_(src.values)

    def update(self, key_states, value_states, layer_idx, **kwargs):
        layer = self.layers[layer_idx]
        layer.keys.index_copy_(-2, self.index, key_states)
        layer.values.index_copy_(-2, self.index, value_states)
        return layer.keys, layer.values

    def update_recurrent_state(self, state, layer_idx, **kwargs):
        target = self.get_recurrent_state(layer_idx)
        if target is None:
            return super().update_recurrent_state(state, layer_idx, **kwargs)
        return target.copy_(state)


class _ExactAttention(torch.overrides.TorchFunctionMode):
    """Keep SDPA outside capture so it sees the same KV length and GQA as HF."""

    def __init__(self, graph, cache):
        self.graph, self.cache = graph, cache

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is not torch.nn.functional.scaled_dot_product_attention:
            return func(*args, **(kwargs or {}))
        q, k, v = args
        output = torch.empty_like(q)
        cache = self.cache

        def attend():
            end = cache.end
            options = dict(kwargs)
            if options.get("attn_mask") is not None:
                options["attn_mask"] = options["attn_mask"][..., :end]
            output.copy_(func(q, k[..., :end, :].contiguous(), v[..., :end, :].contiguous(), **options))

        self.graph.add_eager(attend)
        return output


class WriterGraph:
    """Share one graph per opener length and one for all single-token steps."""

    capacity = 4096 + 256

    @classmethod
    def create(cls, agent):
        try:
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        except ImportError:
            return None
        return cls(agent) if hasattr(BreakableCUDAGraphCapture, "add_eager") else None

    def __init__(self, agent):
        self.graphs = {}
        self.agent = agent
        self.cache = None

    def _run(self, ids, positions, index):
        cache = self.cache
        cache.index = index + cache.indices[:ids.size(1)]
        # Bottom-right causal mask includes each query's own KV slot.
        mask = (cache.indices <= cache.index[:, None])[None, None] if ids.size(1) > 1 else None
        with writer_attention(self.agent.config.format_version):
            out = self.agent.base.model.language_model(
                input_ids=ids, position_ids=positions.view(1, 1, -1).expand(3, 1, -1),
                attention_mask={"full_attention": mask, "linear_attention": None},
                cache=cache, use_cache=True, is_causal=False, return_dict=True,
            )
        return self.agent.base.lm_head(out.last_hidden_state[0, -1]).float()

    def _capture(self, args):
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

        stream = _capture_stream(args[0].device, type(self), len(self.graphs))
        static = tuple(t.clone() for t in args)
        cache = self.cache
        saved = [(x, x.clone()) for layer in cache.layers if hasattr(layer, "conv_states")
                 for x in (layer.conv_states[0], layer.recurrent_states[0], layer.cumulative_length_linear)]
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._run(*static)
            stream.synchronize()
            graph = BreakableCUDAGraphCapture(pool=torch.cuda.graph_pool_handle())
            with graph, _ExactAttention(graph, cache):
                scores = self._run(*static)
        stream.synchronize()
        for dst, src in saved:
            dst.copy_(src)
        return static, graph, scores

    def __call__(self, ids, positions, source, step):
        width = ids.size(1)
        if self.cache is None:
            config = self.agent.base.model.language_model.config
            self.cache = _DecodeCache(config, source, self.capacity, ids.device)
        cache = self.cache
        if step == 0:
            cache.end = next(layer.keys.size(-2) for layer in source.layers if hasattr(layer, "keys"))
            cache.restore(source, cache.end)
        start = cache.end
        cache.end += width
        if cache.end > self.capacity:
            raise ValueError("Writer exceeds static context")
        args = (ids, positions, cache.indices[start:start + 1])
        if width not in self.graphs:
            self.graphs[width] = self._capture(args)
        static, graph, scores = self.graphs[width]
        for dst, src in zip(static, args, strict=True):
            dst.copy_(src)
        with writer_attention(self.agent.config.format_version):
            graph.replay()
        return scores
