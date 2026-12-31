"""Agent-Venus backbone loading and prefix attention. No policy parameters."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import MethodType

import torch
from safetensors import safe_open
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.modeling_outputs import MoeModelOutputWithPast
from torch.nn import functional as F
from transformers import GenerationConfig, Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer, Qwen4MoeTextGatedDeltaNet, apply_rotary_pos_emb, select_topk_indices, causal_conv1d_forward, torch_recurrent_gated_delta_rule,
)


@contextmanager
def stable_gdn_reductions():
    """Fix the Q/K reduction order across fresh torchrun workers and resumes.

    FLA 0.6.2 autotunes the number of warps per row independently per process.
    Even a single BF16 rounding change can alter later expert selection. Keep
    this process-wide setting scoped to the standalone Agent-Venus trainer.
    """
    from fla.modules.norm.l2norm import l2norm_fwd_kernel, l2norm_bwd_kernel

    original = []
    try:
        for kernel in (l2norm_fwd_kernel, l2norm_bwd_kernel):
            configs = [c for c in kernel.configs if c.kwargs.get("BT") == 8 and c.num_warps == 1]
            if len(configs) != 1:
                raise RuntimeError("Expected FLA 0.6.2 L2 normalization kernel")
            original.append((kernel, kernel.configs))
            kernel.configs = configs
        yield
    finally:
        for kernel, configs in original:
            kernel.configs = configs


class _CpuTable(nn.Module):
    """Numerical shard order is HF's dim-0 concatenate. Avoid materializing a copy on each rank."""

    def __init__(self, parts):
        super().__init__()
        if not parts or any(x.shape != parts[0].shape or x.dtype != parts[0].dtype for x in parts):
            raise ValueError("Expected equal N-gram shards")
        self.lookup_dtype = parts[0].dtype
        self.parts = nn.ParameterList(nn.Parameter(x.detach().cpu(), requires_grad=False) for x in parts)

    @property
    def weight(self):
        # HF uses this solely to choose the lookup device.
        return self.parts[0]

    def _apply(self, fn, recurse=True):
        # Probe the requested dtype without moving the table. Only cast gathered rows.
        self.lookup_dtype = fn(torch.empty(0, dtype=self.lookup_dtype)).dtype
        return self

    def forward(self, ids):
        if len(self.parts) == 1:
            return F.embedding(ids, self.weight).to(self.lookup_dtype)
        rows, width = self.weight.shape
        flat = ids.flatten()
        shard, order = (flat // rows).sort()
        local = flat[order] % rows
        result = self.weight.new_empty(flat.numel(), width)
        start = 0
        for table, count in zip(self.parts, shard.bincount(minlength=len(self.parts)).tolist(), strict=True):
            if count:
                stop = start + count
                result.index_copy_(0, order[start:stop], table.index_select(0, local[start:stop]))
                start = stop
        return result.view(*ids.shape, width).to(self.lookup_dtype)


def load_backbone(path, offload, attention):
    """Map the local indexed BF16 checkpoint read-only in practice. Never materialize MTP."""
    from accelerate import init_empty_weights

    path = Path(path)
    cfg = Qwen4MoeConfig.from_pretrained(path, local_files_only=True)
    cfg._attn_implementation = attention
    with init_empty_weights(include_buffers=False):
        model = Qwen4MoeForConditionalGeneration(cfg)
    files = defaultdict(list)
    for key, file in json.loads((path / "model.safetensors.index.json").read_text())["weight_map"].items():
        if not key.startswith("mtp."):
            files[file].append(key)
    weights, tables = {}, defaultdict(dict)
    for file, keys in files.items():
        with safe_open(path / file, framework="pt", device="cpu", backend="mmap") as handle:
            for key in keys:
                value = handle.get_tensor(key)
                if ".ngram_embedding.shard_" in key:
                    name, part = key.split(".shard_")
                    tables[name][int(part.removesuffix(".weight"))] = value
                else:
                    weights[key] = value
    for name, shards in tables.items():
        parts = [shards[i] for i in range(cfg.text_config.split_ngram_parts)]
        shape = model.get_submodule(name).weight.shape
        if len(parts) != len(shards) or (sum(x.size(0) for x in parts), parts[0].size(1)) != shape:
            raise ValueError(f"Inconsistent shard layout at {name}")
        if offload:
            model.set_submodule(name, _CpuTable(parts))
            weights.update({f"{name}.parts.{i}": x for i, x in enumerate(parts)})
        elif torch.distributed.is_initialized() and torch.cuda.is_available():
            # The launcher sets the local CUDA device before loading. Stream
            # mapped shards directly into the final resident allocation.
            table = torch.empty(shape, device=torch.cuda.current_device(), dtype=parts[0].dtype)
            offset = 0
            for part in parts:
                table.narrow(0, offset, len(part)).copy_(part)
                offset += len(part)
            weights[name + ".weight"] = table
        else:
            weights[name + ".weight"] = torch.cat(parts)
    model.load_state_dict(weights, assign=True, strict=True)
    if (path / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    return model


def install_prefix_indexers(language):
    for layer in language.layers:
        layer.teacher_step = MethodType(_teacher_layer, layer)
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.__class__ = _TeacherGDN
        if hasattr(layer, "self_attn"):
            attn = layer.self_attn
            if not isinstance(attn.indexer, _PrefixIndexer):
                attn.indexer = _PrefixIndexer(attn.indexer)


class _PrefixIndexer(nn.Module):
    """Single unpadded prefill. Only relax the complete-group cutoff for prefix queries."""

    def __init__(self, native):
        super().__init__()
        self.native = native

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None,
                cua_prefix_end=0, **kwargs):
        end = cua_prefix_end
        if not end:
            return self.native(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        if hidden_states.size(0) != 1 or not 0 < end <= hidden_states.size(1):
            raise ValueError("Prefix attention requires one unpadded sequence")
        if cache is not None:
            if end != hidden_states.size(1) or cache.get_compression_tail(self.native.layer_idx) is not None:
                raise ValueError("Only a fresh writer prefill can be bidirectional")
            # Populate HF's group-start RoPE, compressed K and unfinished tail.
            # Only the visibility indices change. GDN and all three PLE/GDN
            # convolution states are populated by the normal language forward.
            self.native(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        prefix = self._prefix(hidden_states[:, :end], position_embeddings)
        if end == hidden_states.size(1):
            return prefix
        suffix = self.native(hidden_states, position_embeddings, attention_mask, **kwargs)[:, end:]
        return torch.cat((F.pad(prefix, (0, suffix.size(-1) - prefix.size(-1)), value=-1), suffix), 1)

    @torch.no_grad()
    def _prefix(self, states, rope):
        idx = self.native
        size, budget = idx.compress_ratio, idx.token_budget
        end = states.size(1)
        complete = end // size * size
        positions = torch.arange(end, dtype=torch.int32, device=states.device)
        if complete <= budget:
            return positions.view(1, 1, -1).expand(1, end, -1).contiguous()
        # Same normalized Q, mean-pooled K and group-start M-RoPE as HF QSA.
        # The last incomplete group is visible outside the top-k budget.
        d = idx.index_head_dim
        q, k = idx.index_qk_proj(states).split([idx.index_n_heads * d, d], -1)
        cos, sin = (x[:, :end] for x in rope)
        q = apply_rotary_pos_emb(idx.q_layernorm(q.unflatten(-1, (-1, d))),
                                 cos=cos, sin=sin, unsqueeze_dim=2)
        pooled = k[:, :complete].reshape(1, -1, size, d).float().mean(2).to(k.dtype)
        keys = apply_rotary_pos_emb(idx.k_layernorm(pooled).unsqueeze(2),
                                    cos=cos[:, :complete:size], sin=sin[:, :complete:size],
                                    unsqueeze_dim=2).squeeze(2)
        scores = q.float() @ keys.float().transpose(-1, -2).unsqueeze(1)
        groups = select_topk_indices(scores.relu().sum(-2) / math.sqrt(d), budget // size)
        selected = (groups[..., None] * size + positions[:size]).flatten(-2).int()
        return torch.cat((selected, positions[complete:].expand(1, end, -1)), -1)


class _RecurrentStep(torch.autograd.Function):
    """FLA 0.6.2 implements fused recurrent forward only. Differentiate
    exactly one delta-rule update with the equivalent HF torch equations.
    """
    @staticmethod
    def forward(ctx, q, k, v, g, beta, state):
        ctx.save_for_backward(q, k, v, g, beta, state)
        return torch_recurrent_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
            use_qk_l2norm_in_kernel=True)

    @staticmethod
    def backward(ctx, dy, ds):
        with torch.enable_grad():
            q, k, v, g, beta, state = args = [x.detach().requires_grad_() for x in ctx.saved_tensors]
            def normalized(x):
                x = x[:, 0].float().repeat_interleave(v.size(2) // x.size(2), dim=1)
                return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

            key = normalized(k)
            prior = state * g[:, 0].float().exp()[..., None, None]
            delta = (v[:, 0].float() - (prior * key[..., None]).sum(-2)) * beta[:, 0].float().unsqueeze(-1)
            s = prior + key[..., None] * delta.unsqueeze(-2)
            y = (s * (normalized(q) * q.size(-1)**-.5).unsqueeze(-1)).sum(-2)[:, None].to(q)
            return torch.autograd.grad((y, s), args, (dy, ds))


class _TeacherGDN(Qwen4MoeTextGatedDeltaNet):
    def forward(self, hidden_states, *args, cua_teacher_token=False, **kwargs):
        if cua_teacher_token and torch.is_grad_enabled():
            return _teacher_gdn_step(self, hidden_states, kwargs["cache"])
        return super().forward(hidden_states, *args, **kwargs)


def _teacher_gdn_step(self, hidden_states, cache, **kwargs):
    """Single unpadded token. Keep the ordinary HF convolution and projections."""
    x = hidden_states
    i = self.layer_idx
    mixed = causal_conv1d_forward(self.conv1d, self.in_proj_qkv(x).transpose(1, 2),
                                 cache, i, activation=self.activation)
    q, k, v = mixed.transpose(1, 2).split([self.key_dim, self.key_dim, self.value_dim], -1)
    g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
    out, state = _RecurrentStep.apply(
        q.view(1, 1, -1, self.head_k_dim), k.view(1, 1, -1, self.head_k_dim),
        v.view(1, 1, -1, self.head_v_dim), g, self.in_proj_b(x).sigmoid(), cache.get_recurrent_state(i))
    cache.update_recurrent_state(state, i)
    z = self.in_proj_z(x).reshape(-1, self.head_v_dim)
    return self.out_proj(self.norm(out.reshape_as(z), z).reshape(1, 1, -1))


def teacher_suffix(language, prompt, embeddings, positions):
    """Teacher-force known suffix IDs, layer by layer. Independent caches
    allow activation replay and keep the same BF16 shapes as incremental decode.
    """
    end = prompt.action_pos + 1
    stop = end + prompt.writer_prefix_length
    length = embeddings.size(1)
    spans = [(0, end), (end, stop)] + [(i, i+1) for i in range(stop, length)]
    rope = language.rotary_emb(embeddings, positions)
    counts = torch.arange(length + 1, device=embeddings.device)[None]
    hidden = embeddings.repeat(1, 1, language.config.hc_count)

    for layer in language.layers:
        hidden = layer.teacher_step(hidden, language.config, spans, rope, counts, prompt.input_ids)
    return MoeModelOutputWithPast(last_hidden_state=torch.cat(
        [language.hyper_connection_mixer(hidden[:, a:b]) for a, b in spans], 1))


def _teacher_layer(layer, h, config, spans, rope, counts, ids):
    # One FSDP gather per layer regardless of the number of writer tokens.
    # The outer checkpoint owns replay. Each invocation has a fresh cache.
    args = (layer, h, config, spans, rope, counts, ids)
    if layer.gradient_checkpointing and layer.training and torch.is_grad_enabled():
        return checkpoint(_run_spans, *args, use_reentrant=False)
    return _run_spans(*args)


def _run_spans(layer, h, config, spans, rope, counts, ids):
    from .model import _WriterCache
    cache = _WriterCache(config=config)
    pieces = []
    for left, right in spans:
        # Bypass HF's per-call checkpoint decorator which otherwise strips
        # cache. The full sequence, including its cache, is replayed above.
        pieces.append(Qwen4MoeTextDecoderLayer.forward.__wrapped__(layer,
            h[:, left:right], position_embeddings=tuple(x[:, left:right] for x in rope),
            attention_mask=counts[:, :right+1], ple_input_ids=ids[:, left:right],
            cache=cache, cua_prefix_end=right if left == 0 else 0,
            cua_teacher_token=left > 0 and right - left == 1))
    return torch.cat(pieces, 1)
