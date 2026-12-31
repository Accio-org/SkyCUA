"""One visual prefill and a factorized policy shared by all three platforms."""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from dataclasses import dataclass, replace

import torch
from torch import nn

from .model import writer_attention, ActionAttention, SkyCUAConfig, SkyCUAHeads, SkyCUAModel, PreparedInputs, _WriterCache, _fp32, pre_merger_rows
from .native_protocol import (FORMAT_VERSION, NATIVE_FORMATS, writer_prefix_ids, action_support, decode_writer_result,
                              encode_writer_target, fixed_argument, terminal_reason)
from .unified_actions import DIRECTIONS, FLAGS, HOTKEYS, KEYS, OP_NAMES, OP_NAMES_V4, SPATIAL_OPS, UnifiedAction, migrate_v3_to_v4

ACTION_TEMPLATE = """Choose the next GUI action. Coordinates range from 0 to 999 on each axis.
Return one call: click(x,y), double_click(x,y), right_click(x,y), long_press(x,y),
hover(x,y), drag(x,y,x2,y2), scroll(x,y,"up/down/left/right"), type(x,y,"text"),
type("text") for a focused field, key("key"), hotkey("combo"), navigate_back(),
navigate_home(), open_app("name"), wait() or done(). For dropdown selection use
type(x,y,"value",select=true).
{instruction}"""


@dataclass(frozen=True)
class UnifiedConfig(SkyCUAConfig):
    stage: str = "1b"
    order: str = "image_first"
    pointer_mode: str = "attn_fused_v2"
    offset_mode: str = "subpatch_local"

    format_version: str = "legacy"
    fast_system_prompt_variant: str = "compact"
    native_system_prompt_variant: str = "full"
    action_version: int = 3
    max_images: int = 3
    drag_end_condition: str = "legacy"
    variable_browser_scroll: bool = False
    fast_state_feedback: bool = False
    far_history_max_pixels: int | None = None
    recent_history_frames: int = 2
    fast_keep_last_think: bool = False
    fast_think_max_tokens: int = 384
    slow_plan_handoff: bool = False

    def __post_init__(self):
        if (self.drag_end_condition not in ("legacy", "start_conditioned")
                or type(self.fast_keep_last_think) is not bool or type(self.slow_plan_handoff) is not bool
                or type(self.fast_think_max_tokens) is not int or self.fast_think_max_tokens < 1
                or type(self.variable_browser_scroll) is not bool or type(self.fast_state_feedback) is not bool
                or self.format_version not in ("legacy", *NATIVE_FORMATS) or self.action_version not in (3, 4)
                or self.fast_system_prompt_variant not in ("full", "compact")
                or self.native_system_prompt_variant not in ("full", "compact")
                or self.format_version == "legacy" and self.far_history_max_pixels is None and self.max_images > 3
                or self.format_version == "legacy" and self.action_version != 3):
            raise ValueError("Invalid unified protocol")
        from .native_protocol import checkpoint_profile
        checkpoint_profile(self)
        super().__post_init__()
        if (self.key_source != "final" or self.pointer_mode != "attn_fused_v2"
                or self.offset_mode != "subpatch_local" or self.offset_decode != "argmax"
                or self.native_refusal_prior or self.refusal_spatial_features):
            raise ValueError("Unified actions require discrete local offsets and a signed final-key router")


class UnifiedHeads(SkyCUAHeads):
    def __init__(self, config, *args):
        super().__init__(config, *args)
        h = config.hidden_size
        self.op_names = OP_NAMES if config.action_version == 3 else OP_NAMES_V4
        self.refusal = None
        self.op_head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, len(self.op_names)))
        self.arguments = nn.ModuleDict({
            name + "_head": nn.Linear(h, count) for name, count in {
                "key": len(KEYS), "combo": len(HOTKEYS), "direction": len(DIRECTIONS),
                "amount": 8, "grounded": 2, **dict.fromkeys(FLAGS, 2),
            }.items()
        })
        # Both endpoints use the same pointer and conditional offset tower.
        self.point_embedding = nn.Embedding(len(self.op_names) + 1, h)
        nn.init.normal_(self.point_embedding.weight, std=.02)
        self.start_projection = None
        self.configure_fast_heads(config)
        self.float()

    def configure_fast_heads(self, config):
        # A legacy load must allocate no additional parameters or consume RNG.
        self.variable_browser_scroll = config.variable_browser_scroll
        if config.drag_end_condition == "start_conditioned" and self.start_projection is None:
            h = config.hidden_size
            self.start_projection = nn.Sequential(
                nn.LayerNorm(h), nn.Linear(h, config.width, bias=False),
                nn.Linear(config.width, h, bias=False)).to(self.point_embedding.weight)

    def point_scores(self, h, visual, grid, maps, pre, kind, endpoint, start_patch=None, **kwargs):
        """Share the conditional distribution across sampling, replay and auxiliary losses."""
        with _fp32(h.device):
            query = h.float() + self.point_embedding.weight[-1 if endpoint else self.op_names.index(kind)]
            conditioned = bool(endpoint and self.start_projection is not None)
            if conditioned:
                if start_patch is None:
                    raise ValueError("Missing drag start patch")
                query = query + self.start_projection(visual[start_patch].float())
            return super().forward(query, visual, grid, pre_merger=pre, pointer_only=conditioned,
                                   attention_logits=None if conditioned else maps, **kwargs)

    def forward(self, h, visual, grid, maps, pre, choose, target=None, grounding=False, *, domain=None, support=None):
        with _fp32(h.device):
            h = h.float()
            logits = self.op_head(h)
            if support is not None:
                allowed = h.new_tensor([k in support for k in self.op_names], dtype=torch.bool)
                if not allowed.any() or (target and target.kind not in support):
                    raise ValueError("Empty support or unsupported action")
                logits = logits.masked_fill(~allowed, -torch.inf)
            if grounding:
                allowed = h.new_tensor([k in ("click", "done") for k in self.op_names], dtype=torch.bool)
                logits = logits.masked_fill(~allowed, -torch.inf)
                if target and target.kind not in ("click", "done"):
                    raise ValueError("Grounding supports only click or refusal")
            def decide(name, scores, index):
                if hasattr(choose, "factor"):
                    return choose.factor(name, scores, index)
                return choose(scores, index)

            op = decide("op", logits, self.op_names.index(target.kind) if target else None)
            kind = self.op_names[op]
            kwargs = {}

            def argument(name, choices, truth=None):
                if target:
                    value = getattr(target, name) if truth is None else truth
                    index = choices.index(value)
                else:
                    index = None
                scores = self.arguments[name + "_head"](h)
                forced = (fixed_argument(domain, name, variable_browser_scroll=self.variable_browser_scroll)
                          if domain else None)
                if forced is not None:
                    if index is not None and choices[index] != forced:
                        raise ValueError(f"Unsupported {domain} {name}")
                    scores = scores.masked_fill(torch.arange(len(choices), device=h.device)
                                                != choices.index(forced), -torch.inf)
                return choices[decide(name, scores, index)]

            if kind == "type":
                for flag in FLAGS:
                    kwargs[flag] = argument(flag, (False, True))
                kwargs["text"] = target.text if target else ""
            elif kind == "open_app":
                kwargs["name"] = target.name if target else ""
            elif kind == "key":
                kwargs["key"] = argument("key", KEYS)
            elif kind == "hotkey":
                kwargs["combo"] = argument("combo", HOTKEYS)
            elif kind == "scroll":
                kwargs["direction"] = argument("direction", DIRECTIONS)
                kwargs["amount"] = argument("amount", range(1, 9))

            cells = []
            if (kind in SPATIAL_OPS and not (domain == "mobile" and kind == "scroll")) or (kind == "type" and argument(
                    "grounded", (False, True), bool(target.points) if target else None)):
                labels = target.cells(grid) if target else ()
                for i in range(2 if kind == "drag" else 1):
                    j, u = labels[i] if target else (None, None)
                    spatial = self.point_scores(
                        h, visual, grid, maps, pre, kind, i, cells[0][0] if i else None,
                        select_patch=lambda scores: scores.new_tensor(decide(f"patch_{i}", scores, j), dtype=torch.long))
                    cells.append((int(spatial["patch_idx"]), decide(f"offset_{i}", spatial["offset_logits"], u)))
            return UnifiedAction.from_cells(kind, cells, grid, **kwargs), logits


def _prefix(action):
    xy = f"{round(action.x)}, {round(action.y)}, " if action.points else ""
    return f'{action.kind}({xy}"'


def _encode(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if set(ids).intersection(tokenizer.all_special_ids):
        raise ValueError("Reserved token in writer input")
    return ids


def _read_value(tokenizer, tokens):
    raw = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    try:
        value, _ = json.JSONDecoder().raw_decode('"' + raw)
        return value, True
    except ValueError:
        return raw, False


class RolloutVisionCache:
    """Per-agent LRU for frozen image features. The CPU replay prompt always owns real pixels."""

    def __init__(self, capacity=32, max_bytes=256 << 20):
        self.entries = OrderedDict()
        self.capacity, self.max_bytes = capacity, max_bytes
        self.size = self.hits = self.misses = 0

    @staticmethod
    def keys(prompt):
        # Hash the canonical processor output, so resizing/cropping changes the identity too.
        grids = prompt.image_grid_thw.tolist()
        pixels = prompt.pixel_values.detach().cpu().split([t*h*w for t, h, w in grids])
        return tuple((hashlib.sha256(p.contiguous().view(torch.uint8).numpy()).digest(), tuple(g), p.dtype)
                     for p, g in zip(pixels, grids))

    def encode(self, model, prompt):
        params = tuple(model.visual.parameters())
        if model.visual.training or any(p.requires_grad for p in params):
            raise RuntimeError("Rollout cache requires a frozen evaluation-mode encoder")
        device = prompt.pixel_values.device
        version = (id(model.visual), tuple((p.data_ptr(), None if p.is_inference() else p._version) for p in params),
                   params[0].dtype, device, torch.is_autocast_enabled(device.type),
                   torch.get_autocast_dtype(device.type))
        frames = getattr(prompt, "_vision_keys", None) or self.keys(prompt)
        keys = [(version, frame) for frame in frames]
        found = [self.entries.get(k) for k in keys]
        for key, entry in zip(keys, found):
            if entry is not None:
                self.entries.move_to_end(key)
                self.hits += 1
        missing = [i for i, entry in enumerate(found) if entry is None]
        if missing:
            self.misses += len(missing)
            pixels, grid = prompt.pixel_values, prompt.image_grid_thw
            lengths = [t*h*w for _, (t, h, w), _ in frames]
            if len(missing) < len(frames):
                chunks = pixels.split(lengths)
                pixels = torch.cat([chunks[i] for i in missing])
                grid = grid[missing]
            out = model.get_image_features(pixel_values=pixels, image_grid_thw=grid, return_dict=True)
            raw = out.last_hidden_state
            if isinstance(raw, (tuple, list)):
                raw = torch.cat(raw)
            if raw.ndim == 3:
                raw = raw.squeeze(0)
            rows = raw.split([lengths[i] for i in missing])
            for i, merged, before in zip(missing, out.pooler_output, rows, strict=True):
                key = keys[i]
                pair = (merged.detach().clone(), before.detach().clone())
                found[i] = pair
                if key in self.entries:
                    continue
                self.entries[key] = pair
                self.size += sum(x.nbytes for x in pair)
                while self.size > self.max_bytes or len(self.entries) > self.capacity:
                    _, old = self.entries.popitem(last=False)
                    self.size -= sum(x.nbytes for x in old)
        merged, raw = zip(*found)
        return torch.cat(merged), torch.cat(raw)


class UnifiedAgent(SkyCUAModel):
    """Checkpoint v3. Replay uses actual sampled token IDs including the stop token."""
    config_cls = UnifiedConfig
    heads_cls = UnifiedHeads
    checkpoint_version = 3

    @torch.no_grad()
    def prepare_inputs(self, prompt, *, rollout=False):
        grid = prompt.image_grid_thw
        cache = getattr(self, "rollout_vision_cache", None) if rollout and not self.training else None
        if len(grid) == 1 and cache is None:
            return super().prepare_inputs(prompt)
        if (prompt.mode != "fast" or prompt.slot_positions.numel() != self.config.num_latent_slots + 1
                or prompt.action_pos is None or prompt.closing_think_pos is None):
            raise ValueError("Wrong fast prompt layout")
        model = self.base.model
        positions, _ = model.get_rope_index(
            input_ids=prompt.input_ids, mm_token_type_ids=prompt.mm_token_type_ids,
            image_grid_thw=grid, attention_mask=prompt.attention_mask)
        embeddings = model.get_input_embeddings()(prompt.input_ids)
        if cache is None:
            vision = model.get_image_features(pixel_values=prompt.pixel_values, image_grid_thw=grid,
                                              return_dict=True)
            merged = torch.cat(vision.pooler_output)
            raw = vision.last_hidden_state
            if isinstance(raw, (tuple, list)):
                raw = torch.cat(raw)
        else:
            merged, raw = cache.encode(model, prompt)
        merged = merged.to(embeddings)
        all_img = prompt.mm_token_type_ids[0].nonzero().flatten()
        current = prompt.grid_hw[0] * prompt.grid_hw[1]
        if (merged.shape != (all_img.numel(), embeddings.size(-1))
                or positions.shape != (3, 1, embeddings.size(1))
                or not torch.equal(prompt.image_positions, all_img[-current:])):
            raise ValueError("Misaligned visual context or current screenshot")
        # The decoder sees every frame. Pointer/offset supervision is local to the final one.
        embeddings.index_copy_(1, all_img, merged.unsqueeze(0))
        rows = pre_merger_rows(raw, all_img.numel(), self.heads.vision_width)
        return PreparedInputs(embeddings, positions, merged[-current:], rows[-current:])

    def _write(self, action, tokenizer, cache, last_pos, choose, limit=None, *, native=False,
               max_new_tokens=None, decode_step=None):
        if cache is None:
            raise ValueError("Missing request-local KV cache")
        if self.config.prefix_bidir and self.config.backbone_type == "qwen3_5" and not isinstance(cache, _WriterCache):
            raise ValueError("Bidirectional writer requires the FP32 recurrent prefill cache")
        opener = (writer_prefix_ids(tokenizer, action.kind, self.config.format_version) if native
                  else _encode(tokenizer, _prefix(action)))
        ids = self.action_slots.weight.new_tensor([opener], dtype=torch.long)
        eos = self.base.generation_config.eos_token_id
        stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
        stops.add(tokenizer.eos_token_id)
        # Only the prefill can be bidirectional. Even the multi-token
        # action opener must use bottom-right causal attention over cached K/V.
        continuation = {"is_causal": True} if self.config.prefix_bidir and self.config.backbone_type == "qwen3_5" else {}
        tokens, value = [], ""
        # The 32-token boundary is a soft limit. Keep the same cache and positions.
        # Older legacy-policy adapters supplied a positional soft boundary
        # of 32. Public callers pass a hard budget explicitly.
        if max_new_tokens is None and not (native and self.config.format_version == "legacy" and limit == 32):
            max_new_tokens = limit
        budget = (96 if native else 64) if max_new_tokens is None else max_new_tokens
        if type(budget) is not int or budget <= 0:
            raise ValueError("Invalid token budget")
        for _ in range(min(budget, 96) if native else budget):
            positions = last_pos + 1 + torch.arange(ids.size(1), device=ids.device)
            if decode_step is not None:
                # Keep the greedy choice, positions and delimiter parser common.
                scores = decode_step(ids, positions, cache, len(tokens))
            else:
                with writer_attention(self.config.format_version):
                    out = self.base.model(input_ids=ids, past_key_values=cache, use_cache=True,
                                          position_ids=positions.view(1, 1, -1).expand(3, 1, -1), return_dict=True,
                                          **continuation)
                cache = out.past_key_values
                scores = self.base.lm_head(out.last_hidden_state[0, -1]).float()
            last_pos = positions[-1]
            token = choose(scores, None)
            tokens.append(token)
            if native:
                decoded = decode_writer_result(tokenizer, tokens, eos_ids=stops, format_version=self.config.format_version)
                if decoded.finish_reason == "closed":
                    value = decoded.text
                    break
                if decoded.finish_reason != "unclosed_at_32":
                    return None, tokens, decoded.finish_reason
                ids = ids.new_tensor([[token]])
                continue
            if token in stops:
                break
            value, closed = _read_value(tokenizer, tokens)
            if closed:
                break
            ids = ids.new_tensor([[token]])
        else:
            if native:
                return None, tokens, "unclosed_at_96" if budget >= 96 else f"unclosed_at_{budget}"
        result = replace(action, **{"text" if action.kind == "type" else "name": value})
        return (result, tokens, "closed") if native else (result, tokens)

    def forward(self, prompt, tokenizer=None, *, target=None, token_ids=None, grounding=False,
                sample=False, max_new_tokens=None, on_prefill=None, return_h_action=False,
                format_version=None, domain=None, observable_state=None, executor_capabilities=None):
        """Generate greedily, sample at T=1, or teacher-force an exact trajectory."""
        if prompt.action_pos != prompt.input_ids.size(1) - 1 or (max_new_tokens is not None and max_new_tokens <= 0):
            raise ValueError("Expected an empty fast continuation and positive writer limit")
        if target is None and self.training:
            raise ValueError("Call eval() before generation")
        if format_version is None:
            format_version = self.config.format_version
        if self.config.format_version in NATIVE_FORMATS and format_version != self.config.format_version:
            raise ValueError("Cannot use legacy policy on a native checkpoint")
        if format_version not in ("legacy", *NATIVE_FORMATS):
            raise ValueError("Unknown format")
        native = format_version in NATIVE_FORMATS
        if native and grounding:
            domain = "grounding"
        support = action_support(domain, self.config.action_version, observable_state, executor_capabilities) if native else None
        finish_reason = None
        terms = []
        decisions = []

        def choose(logits, label):
            if native and not writer_started:
                decisions.append(logits)
            logp = logits.float().log_softmax(-1)
            if label is None:
                label = int(torch.multinomial(logp.exp(), 1) if sample else logits.argmax())
            terms.append(logp[label])
            return label

        writer_started = False
        tokens = []
        if target and target.kind in ("type", "open_app"):
            text = target.text if target.kind == "type" else target.name
            if native:
                if token_ids is None:
                    prefix, tokens = encode_writer_target(tokenizer, target.kind, text, format_version=format_version)
                else:
                    prefix = writer_prefix_ids(tokenizer, target.kind, format_version)
                    tokens = list(token_ids)
                    if decode_writer_result(tokenizer, tokens, format_version=format_version).text != text:
                        raise ValueError("Invalid sampled writer trajectory")
                finish_reason = "closed"
            else:
                prefix = _encode(tokenizer, _prefix(target))
                tokens = (_encode(tokenizer, json.dumps(text, ensure_ascii=False)[1:])
                          if token_ids is None else list(token_ids))
            if not tokens or min(tokens) < 0:
                raise ValueError("Invalid writer trajectory")
            suffix = prompt.input_ids.new_tensor([prefix + tokens[:-1]])
            prompt = replace(prompt, writer_prefix_length=len(prefix), input_ids=torch.cat((prompt.input_ids, suffix), 1),
                             attention_mask=torch.cat((prompt.attention_mask, torch.ones_like(suffix)), 1),
                             mm_token_type_ids=torch.cat((prompt.mm_token_type_ids, torch.zeros_like(suffix)), 1))
        elif token_ids:
            raise ValueError("Unexpected writer tokens")
        with self._route_lock:
            inputs = self.prepare_inputs(prompt)
            tap = ActionAttention(self.base.model.language_model.layers, prompt)
            with tap.capture():
                result = self._language_output(prompt, inputs, use_cache=target is None)
            states = result.last_hidden_state[0]
            action, logits = self.heads(states[prompt.action_pos], states.index_select(0, prompt.image_positions),
                                        prompt.grid_hw, tap.logits(), inputs.pre_merger, choose, target, grounding,
                                        **(dict(domain=domain, support=support) if native else {}))
            writer_started = True
            if on_prefill:
                on_prefill()
            if tokens:
                scores = self.base.lm_head(states[-len(tokens):]).float().log_softmax(-1)
                terms.append(scores.gather(1, prompt.input_ids.new_tensor(tokens)[:, None]).sum())
            elif action.kind in ("type", "open_app"):
                if tokenizer is None:
                    raise ValueError("Writer requires a tokenizer")
                decoded = self._write(action, tokenizer, result.past_key_values,
                                      inputs.positions.max(), choose, native=native, max_new_tokens=max_new_tokens)
                action, tokens = decoded[:2]
                if native:
                    finish_reason = decoded[2]
        logp = torch.stack(terms).sum()
        return dict(action=target or action, op_logits=logits, log_prob=logp, loss=-logp,
                    token_ids=tokens, decode_tokens=len(tokens),
                    **(dict(finish_reason=finish_reason, terminal_reason=terminal_reason(domain, target or action),
                            decision_logits=decisions) if native else {}),
                    **({"h_action": states[prompt.action_pos].detach().clone()} if return_h_action else {}))

    forward_fast = forward

    @torch.inference_mode()
    def forward_step(self, prompt, tokenizer=None, **kwargs):
        return self(prompt, tokenizer, **kwargs)

    def evaluate_action_logp(self, prompt, action, tokenizer=None, **kwargs):
        return self(prompt, tokenizer, target=action, **kwargs)["log_prob"]

    def expand_actions(self):
        if self.config.action_version != 3:
            raise ValueError("Expected v3 action table")
        op = self.heads.op_head[-1]
        point = self.heads.point_embedding
        layer = nn.Linear(op.in_features, len(OP_NAMES_V4)).to(op.weight)
        with torch.no_grad():
            layer.weight.copy_(migrate_v3_to_v4(op.weight))
            layer.bias.copy_(migrate_v3_to_v4(op.bias))
        self.heads.op_head[-1] = layer
        self.heads.point_embedding = nn.Embedding.from_pretrained(
            migrate_v3_to_v4(point.weight.detach(), point_embedding=True), freeze=False)
        self.heads.op_names = OP_NAMES_V4
        self.config = replace(self.config, action_version=4)

    def _sign_checkpoint(self, root, metadata):
        # Default fields must stay out of the unsigned payload used for legacy digests.
        if not self.config.fast_keep_last_think:
            for key in ("fast_keep_last_think", "fast_think_max_tokens"):
                metadata["model"].pop(key, None)
        if not self.config.slow_plan_handoff:
            metadata["model"].pop("slow_plan_handoff", None)
        if self.config.far_history_max_pixels is None:
            for key in ("far_history_max_pixels", "recent_history_frames"):
                metadata["model"].pop(key, None)
        for name in ("drag_end_condition", "variable_browser_scroll", "fast_state_feedback"):
            if metadata["model"][name] == getattr(UnifiedConfig, name):
                metadata["model"].pop(name)
        if self.config.format_version == "legacy":
            for key in ("format_version", "fast_system_prompt_variant", "native_system_prompt_variant", "action_version"):
                metadata["model"].pop(key)
            if self.config.far_history_max_pixels is None:
                metadata["model"].pop("max_images")
            return
        from .native_checkpoint import signatures
        signed = signatures(self.signature_base, root, metadata)
        metadata["format_signature"] = {k: v.to_dict() for k, v in signed.items()}

    @classmethod
    def load_checkpoint(cls, base_model_path, ckpt_dir, *, format_version=None,
                        system_prompt_variant="compact", native_system_prompt_variant="full", action_version=None, **kwargs):
        from .native_checkpoint import verify_checkpoint
        if format_version is None:
            metadata = json.loads((Path(ckpt_dir)/"config.json").read_text())
            format_version = metadata["model"].get("format_version", "legacy")
        signed = verify_checkpoint(base_model_path, ckpt_dir, format_version=format_version,
                                   system_prompt_variant=system_prompt_variant,
                                   native_system_prompt_variant=native_system_prompt_variant, action_version=action_version)
        agent = super().load_checkpoint(base_model_path, ckpt_dir, **kwargs)
        agent.signature_base = base_model_path
        agent.format_signatures = signed
        return agent

    def save_checkpoint(self, directory, training_state=None):
        if self._merged_fast_only:
            raise RuntimeError("Cannot save merged adapter deltas")
        super().save_checkpoint(directory, training_state)
