"""Request-local Qwen3.5 prefill and writer over shared vLLM weight views."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import replace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from skycua.model import ActionAttention, PreparedInputs, pre_merger_rows
from skycua.native_protocol import action_support
from skycua.prompt_compiler import NON_PRECISION, cap_history, load_processor

from ...policy import Prediction, compile_prompt, gate_scores, route_profile, _FAST_HISTORY
from ...types import TimingMs, UsageInfo
from .heads import decode_unified, unified_forward
from .accel import FastVision, GraphPool, pad_tokens, _capture_stream
from .qwen35_adapters import load
from .qwen35_writer import WriterGraph
from .qwen35_gdn import FastWriterCache, bind_gdn, writer_cache


class DynamicTap(ActionAttention):
    """Use a one-element device index even for RoPE table gathers in logits()."""

    def __init__(self, layers, prompt):
        super().__init__(layers, prompt)
        self.action = prompt.slot_positions[-1:]

    def _query(self, module, args, output):
        self.queries.append(output[0].index_select(0, self.action)[0])

    def _key(self, module, args, output):
        self.keys.append(output)


class Qwen35Fast(GraphPool):
    """Serial execution under the policy lock. No references to vLLM attention or its cache."""

    def __init__(self, live, model_path, delta_path, *, max_graphs=12):
        self.agent = load(live, model_path, delta_path)
        self.cfg = self.agent.config
        self.processor = load_processor(str(model_path))
        self.device = self.agent.action_slots.weight.device
        super().__init__(max_graphs)
        model = self.agent.base.model
        self.vit = FastVision(self.processor, self.device, model.visual.dtype, self._encode, self._metadata,
                              processor_resize=True)
        self.conv_enabled = self.cfg.prefix_bidir and bind_gdn(model.language_model.layers, self.device)
        self.gdn_fused = self.cfg.prefix_bidir and any(
            (layer.linear_attn.delta_rules[0].__module__.startswith(("fla.", "vllm.third_party.flash_linear_attention"))
             or getattr(layer.linear_attn.delta_rules[0], "_skycua_fused_gdn", False))
            for layer in model.language_model.layers if hasattr(layer, "linear_attn")
        )
        if self.cfg.prefix_bidir and self.device.type == "cuda":
            from .qwen35_projection import bind_adapters

            bind_adapters(model.language_model.layers)
        self.writer = WriterGraph.create(self.agent) if self.cfg.prefix_bidir and max_graphs else None
        self._seen = OrderedDict()
        self.observer = None

    def _metadata(self, grid):
        from transformers.vision_utils import (
            get_vision_cu_seqlens,
            get_vision_interpolation_indices_and_weights,
            get_vision_position_ids,
        )

        grid = torch.tensor([grid])
        vision = self.agent.base.model.visual
        merge = vision.spatial_merge_size
        device = grid.to(self.device)
        indices, weights = get_vision_interpolation_indices_and_weights(
            device,
            vision.num_grid_per_side,
            vision.interpolation_mode,
            vision.interpolation_align_corners,
            merge,
        )
        # SDPA splits by lengths.tolist(). Keep only that static descriptor on CPU.
        return {
            "grid_thw": device,
            "interp_indices": indices,
            "interp_weights": weights,
            "position_ids": get_vision_position_ids(device, merge),
            "cu_seqlens": get_vision_cu_seqlens(grid),
        }

    def _encode(self, pixels, grid, meta):
        model = self.agent.base.model
        vision = model.visual(pixels.to(model.visual.dtype), return_dict=True, **meta)
        patches = vision.pooler_output
        return patches, pre_merger_rows(vision.last_hidden_state, len(patches), self.agent.heads.vision_width)

    def _run(self, prompt, positions, all_images, allowed, patches, pre, valid):
        model = self.agent.base.model
        emb = model.get_input_embeddings()(prompt.input_ids)
        patches = patches.to(emb)
        emb.index_copy_(1, all_images, patches[None])
        n = prompt.image_positions.numel()
        inputs = PreparedInputs(emb, positions, patches[-n:], pre)
        tap = DynamicTap(model.language_model.layers, prompt)
        with tap.capture():
            # Same is_causal=False prefix and causal GDN as training, with private FP32 recurrence.
            if self.cfg.prefix_bidir:
                slots = torch.cat(
                    (
                        self.agent.latent_slots.weight[: self.cfg.num_latent_slots],
                        self.agent.action_slots.weight,
                    )
                )
                emb.index_copy_(1, prompt.slot_positions, slots.to(emb)[None])
                cache = FastWriterCache(model.language_model.config, valid)
                cache.valid = None
                result = model.language_model(
                    inputs_embeds=emb,
                    position_ids=positions,
                    attention_mask={"full_attention": None, "linear_attention": None},
                    is_causal=False,
                    cache=cache,
                    use_cache=True,
                    return_dict=True,
                )
            else:
                result = self.agent._language_output(prompt, inputs, use_cache=True)
        states = result.last_hidden_state[0]
        out = unified_forward(
            self.agent.heads,
            states.index_select(0, prompt.slot_positions[-1:])[0],
            states.index_select(0, prompt.image_positions),
            prompt.grid_hw,
            tap.logits(),
            inputs.pre_merger,
            allowed,
        )
        return out, result.cache

    # vllm.platforms.cuda disables cuDNN SDPA globally on import. The HF
    # reference uses PyTorch's default selection, including for the ViT.
    # Restore it only for this serialized call, including warmup and capture.
    @torch.inference_mode()
    @sdpa_kernel(
        [
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
    )
    def step(self, request, image, *, graph=True):
        start = time.perf_counter()
        support = action_support(
            request.domain, self.cfg.action_version, request.context, request.capabilities
        )
        if not support:
            return Prediction(finish="unsupported_action")
        self.vit.capture = bool(graph and self.max_graphs)
        misses = self.vit.cache.misses
        # Keep the asynchronous ViT work off the stream used to stage the
        # decoder input. Small pageable transfers otherwise wait for the ViT.
        caller = torch.cuda.current_stream(self.device)
        vision = _capture_stream(self.device, FastVision, 0)
        vision.wait_stream(caller)
        with torch.cuda.stream(vision):
            cpu = compile_prompt(self.vit.processor, self.cfg, request, image, "fast")
        pos, _ = self.agent.base.model.get_rope_index(
            input_ids=cpu.input_ids,
            mm_token_type_ids=cpu.mm_token_type_ids,
            image_grid_thw=cpu.image_grid_thw,
            attention_mask=cpu.attention_mask,
        )
        allowed = torch.tensor([op in support for op in self.agent.heads.op_names]).to(self.device, non_blocking=True)
        all_images = cpu.mm_token_type_ids[0].nonzero().flatten().to(self.device, non_blocking=True)
        count = cpu.input_ids.size(1)
        bucket = self.decoder_size(count, graph and self.cfg.prefix_bidir)
        size = bucket or count
        ids, padded_pos, valid = pad_tokens(cpu.input_ids, pos, size)
        prompt = replace(cpu, input_ids=ids, attention_mask=valid[None]).to(self.device)
        # Bucket the input buffers, but run GEMMs on the real prefix. Padding
        # changes the reduction algorithm of narrow projections on this backbone.
        key = (tuple(map(tuple, cpu.image_grid_thw.tolist())), size, count) if bucket else None
        if key and key not in self.graphs and key not in self._seen:
            # Do not pay for graph capture on one-off history lengths.
            self._seen[key] = None
            if len(self._seen) > 4 * self.max_graphs:
                self._seen.popitem(last=False)
            key = None
        args = (prompt.input_ids, prompt.slot_positions, prompt.image_positions, padded_pos.to(self.device, non_blocking=True),
                all_images, allowed, *self.vit.features, prompt.attention_mask[0])

        def run(tokens, slots, image_positions, positions, images, support, patches, pre, mask):
            current = replace(prompt, input_ids=tokens[:, :count], slot_positions=slots,
                              image_positions=image_positions, attention_mask=mask[None, :count])
            return self._run(current, positions[..., :count].contiguous(), images, support, patches, pre,
                             mask[:count])

        caller.wait_stream(vision)
        preprocess = (time.perf_counter() - start) * 1000
        begin, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        begin.record()
        out, cache = self.execute(key, run, args)
        middle.record()
        # While the prefix runs, prepare the exact history resolution for
        # the next turn. Never retain a caller-owned image in the cache.
        if self.vit.cache.misses != misses and hasattr(image, "_cua_pixel_key"):
            profile = route_profile(request, "fast", self.cfg.max_images, self.cfg)
            if profile.max_images > 1 and profile.history_max_pixels:
                cap_history([image, image], profile.history_max_pixels, profile.max_pixels,
                            profile.min_pixels, cache=_FAST_HISTORY)
                # The text budget can shrink the far frames below the profile
                # cap. Warm the actual grid. A different size simply misses.
                if (profile.far_history_max_pixels is not None
                        and len(cpu.image_grid_thw) > profile.recent_history_frames + 1):
                    _, h, w = cpu.image_grid_thw[0].tolist()
                    patch = self.vit.original.patch_size
                    if w * h * patch * patch <= profile.far_history_max_pixels:
                        _FAST_HISTORY.resize(image, (w * patch, h * patch))
        if self.observer is not None:
            self.observer(out, self.vit.features, count, size)
        action = decode_unified(self.agent.heads, out, cpu.grid_hw, request.domain)
        patches = (
            []
            if action.kind in NON_PRECISION
            else [out[k] for k in ("coordinate", "drag_end")[: len(action.points)]]
        )
        entropy, score = gate_scores(out["op_logits"], patches)
        tokens, finish = [], None
        if action.kind in ("type", "open_app"):
            # Never let incremental decode rebind or extend the graph's static cache.
            decode_step = self.writer if bucket else None
            if self.cfg.prefix_bidir and decode_step is None and key:
                cache = writer_cache(cache, count)
            action, tokens, finish = self.agent._write(
                action,
                self.processor.tokenizer,
                cache,
                args[3][..., :count].max(),
                lambda scores, _: int(scores.argmax()),
                native=True,
                max_new_tokens=min(96, request.max_new_tokens) if request.max_new_tokens is not None else 96,
                decode_step=decode_step,
            )
        end.record()
        end.synchronize()
        vision_ms = self.vit.encoder_ms()
        timing = TimingMs(
            preprocess=preprocess,
            prefill=vision_ms + begin.elapsed_time(middle),
            decode=middle.elapsed_time(end) if tokens else None,
            model_total=vision_ms + begin.elapsed_time(end if tokens else middle),
        )
        return Prediction(
            plan_event_index=getattr(cpu, "plan_event_index", None),
            plan_visible=getattr(cpu, "plan_visible", False),
            retained_plan_tokens=getattr(cpu, "retained_plan_tokens", 0),
            action=action,
            raw=self.processor.tokenizer.decode(tokens, skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False) if tokens else None,
            finish=finish,
            generated_ids=tuple(tokens) if request.return_token_ids else None,
            h_action=out["h_action"], op_logits=out["op_logits"], spatial_logits=tuple(patches),
            entropy=entropy,
            uncertainty=score,
            usage=UsageInfo(count, len(tokens), 0, len(tokens)),
            timing=timing,
        )
