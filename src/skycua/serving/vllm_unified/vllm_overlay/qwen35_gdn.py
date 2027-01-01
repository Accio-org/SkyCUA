"""Qwen3.5 single-sequence inference. No global Transformers kernel overrides."""

import copy
import inspect
import os
from types import MethodType, SimpleNamespace

import torch
import torch.nn.functional as F

from skycua.model import _WriterCache
from .accel import mask_delta


class FastWriterCache(_WriterCache):
    """Only this cache selects the private GDN forward."""

    def __init__(self, config, valid):
        super().__init__(config=config)
        self.valid = valid
        self.length = valid.sum()
        self.plan_length = None
        self.tail = self.length - config.linear_conv_kernel_dim + torch.arange(
            config.linear_conv_kernel_dim, device=valid.device
        )
        for layer in self.layers:
            if hasattr(layer, "cumulative_length_linear"):
                layer.cumulative_length_linear = valid.new_zeros((), dtype=torch.long)

    def restore_tail(self, raw, layer_idx):
        """Store the last real projections, including left zeros for a short prefix."""
        tail = raw.index_select(-1, self.tail.clamp_min(0)).masked_fill(self.tail < 0, 0)
        self.get_conv_state(layer_idx).copy_(tail)
        self.layers[layer_idx].cumulative_length_linear.copy_(self.length)


def writer_cache(cache, length):
    """Detach graph-owned state, discarding only the full-attention KV tail."""
    result = copy.copy(cache)
    result.layers = [copy.copy(layer) for layer in cache.layers]
    for layer in result.layers:
        if hasattr(layer, "cumulative_length_linear"):
            layer.cumulative_length_linear = layer.cumulative_length_linear.new_full((), length)
            layer.conv_states = {i: t.clone() for i, t in layer.conv_states.items()}
            layer.recurrent_states = {i: t.clone() for i, t in layer.recurrent_states.items()}
            layer.is_recurrent_states_initialized = layer.is_recurrent_states_initialized.copy()
        else:
            layer.keys = layer.keys[..., :length, :].clone()
            layer.values = layer.values[..., :length, :].clone()
    result.valid = None
    return result


def conv_kernels(device):
    if device.type != "cuda" or os.getenv("SKYCUA_VLLM_CONV", "0") == "0":
        return None
    try:
        from vllm.model_executor.layers.mamba.ops import causal_conv1d as ops

        fn, update = ops.causal_conv1d_fn, ops.causal_conv1d_update
        inspect.signature(fn).bind(None, None, None, None, query_start_loc=None, cache_indices=None,
                                   has_initial_state=None, activation=None, null_block_id=None, metadata=None)
        inspect.signature(update).bind(None, None, None, None, activation=None,
                                       conv_state_indices=None, null_block_id=None, out=None)
        return ops
    except (ImportError, AttributeError, TypeError, ValueError, OSError):
        return None


def conv_plan(x):
    # The installed Triton kernel tiles eight tokens. Supplying the descriptor
    # avoids its CPU seqlens/NumPy branch, which cannot run inside a graph.
    length = x.size(-1)
    chunks = (length + 7) // 8
    offsets = torch.arange(chunks, device=x.device, dtype=torch.int32)
    batch = torch.zeros_like(offsets)
    meta = SimpleNamespace(
        batch_ptr=batch, token_chunk_offset_ptr=offsets,
        nums_dict={8: dict(tot=chunks, mlist=batch, mlist_len=chunks, offsetlist=offsets,
                           batch_ptr=batch, token_chunk_offset_ptr=offsets)},
    )
    cu = torch.arange(2, device=x.device, dtype=torch.int32) * length
    return cu, batch[:1], batch[:1].bool(), meta


def convolution(ops, conv, x, cache, i, activation):
    """Adapt [1,C,T] and HF's width-sized state to vLLM's width-1 history."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_forward

    w, bias = conv.weight.squeeze(1), conv.bias
    width = w.size(-1)
    state = cache.get_conv_state(i)
    if (ops is None or x.size(0) != 1 or not 2 <= width <= 7 or conv.dilation != (1,)
            or activation not in (None, "silu", "swish") or w.dtype != x.dtype):
        return causal_conv1d_forward(conv, x, cache, i, activation=activation)
    if state is not None and x.size(-1) == 1:
        cache.increase_count(i, 0)
        state[..., 0].copy_(state[..., 1])
        return ops.causal_conv1d_update(x, state[..., 1:], w, bias, activation=activation,
                                        conv_state_indices=cache.plan[1], null_block_id=None, out=torch.empty_like(x))
    n = x.size(-1)
    # HF prepends the previous context on the multi-token writer opener.
    full = cache.update_conv_state(x, i, conv_kernel_size=width)
    if cache.plan_length != full.size(-1):
        cache.plan = conv_plan(full)
        cache.plan_length = full.size(-1)
    cu, indices, initial, meta = cache.plan
    scratch = x.new_empty(1, x.size(1), width - 1)
    out = ops.causal_conv1d_fn(full[0], w, bias, scratch, query_start_loc=cu, cache_indices=indices,
                               has_initial_state=initial, activation=activation,
                               null_block_id=None, metadata=meta)
    return out[None, :, -n:]


def _gdn(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    if not isinstance(cache, FastWriterCache):
        return self.original_forward(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    i, n = self.layer_idx, hidden_states.size(1)
    state = cache.get_recurrent_state(i)
    valid = cache.valid
    x = hidden_states if valid is None else hidden_states.masked_fill(~valid[None, :, None], 0)
    raw = self.in_proj_qkv(x).transpose(1, 2)
    mixed = convolution(self.conv_ops, self.conv1d, raw, cache, i, self.activation)
    q, k, v = mixed.transpose(1, 2).split([self.key_dim, self.key_dim, self.value_dim], -1)
    q, k, v = (t.reshape(n, -1, d) for t, d in zip(
        (q, k, v), (self.head_k_dim, self.head_k_dim, self.head_v_dim)))
    beta = self.in_proj_b(x)[0].sigmoid()
    g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x)[0].float() + self.dt_bias)
    if valid is not None:
        q, k, v, g, beta = mask_delta((q, k, v, g, beta), valid)
        # The ordinary cache keeps the tail of the bucket. Gather the last
        # real raw projections instead, before the convolution and activation.
        cache.restore_tail(raw, i)
    rule = self.delta_rules[int(state is not None and n == 1)]
    out, final = rule(q[None], k[None], v[None], g=g[None], beta=beta[None],
                      initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
    cache.update_recurrent_state(final, i)
    z = self.in_proj_z(x).reshape(-1, self.head_v_dim)
    return self.out_proj(self.norm(out.reshape_as(z), z).reshape(1, n, -1))


def delta_rules(device):
    if device.type == "cuda" and os.getenv("SKYCUA_GDN_FUSED", "1") != "0":
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
            return chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        except (ImportError, OSError):
            pass
        try:
            from vllm.third_party.flash_linear_attention.ops import (
                chunk_gated_delta_rule as _vllm_chunk,
                fused_recurrent_gated_delta_rule as _vllm_recurrent,
            )

            def _chunk_rule(q, k, v, *, g, beta, initial_state=None, output_final_state=True,
                            use_qk_l2norm_in_kernel=True):
                return _vllm_chunk(
                    q, k, v, g=g, beta=beta,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )

            def _recurrent_rule(q, k, v, *, g, beta, initial_state=None, output_final_state=True,
                                use_qk_l2norm_in_kernel=True):
                state = initial_state.clone() if initial_state is not None else None
                return _vllm_recurrent(
                    q, k, v, g=g, beta=beta,
                    initial_state=state,
                    inplace_final_state=True,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )

            _chunk_rule._skycua_fused_gdn = True
            _recurrent_rule._skycua_fused_gdn = True
            return _chunk_rule, _recurrent_rule
        except (ImportError, OSError):
            pass
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    def reference(rule):
        # The installed kernel decorator wraps the original Python function
        # in a module. Unwrap locally, never patch Transformers process-wide.
        if isinstance(rule, torch.nn.Module):
            rule = inspect.getclosurevars(rule.forward).nonlocals.get("func", rule)
        return inspect.unwrap(rule)

    return reference(hf.torch_chunk_gated_delta_rule), reference(hf.torch_recurrent_gated_delta_rule)


def bind_gdn(layers, device):
    ops = conv_kernels(device)
    rules = delta_rules(device)
    for layer in layers:
        if hasattr(layer, "linear_attn"):
            gdn = layer.linear_attn
            gdn.original_forward = gdn.forward
            gdn.conv_ops = ops
            gdn.delta_rules = rules
            gdn.forward = MethodType(_gdn, gdn)
    return ops is not None
