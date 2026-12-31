"""Single-node torchrun trainer. One unpadded request per rank and microstep."""
import argparse
import filecmp
import hashlib
import uuid
import io
import json
import math
import os
import random
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from itertools import groupby, islice
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint

from skycua import native_protocol as native
from skycua.geometry import build_spatial_target, encode_point
from skycua.model import ActionAttention
from skycua.prompt_compiler import (assistant_suffix, compile_multi_image_prompt, is_qwen4,
                                     load_processor, NATIVE_SUFFIX, THINK_SUFFIX)
from skycua.teacher_boundary import TeacherCoTPrompt, extract_teacher_boundary_state
from skycua.unified_actions import OP_NAMES, UnifiedAction
from skycua.unified_agent import UnifiedAgent, UnifiedConfig, ACTION_TEMPLATE, _encode, _prefix
from scripts.paper_data import dump, lines, sha, valid_text


def configure(agent, stage, start=None, checkpointing=True, lora_rank=None, lora_alpha=None,
              *, prefix_bidir=False, lora_all_full_attn=False):
    if stage == "stage1" and (prefix_bidir or lora_all_full_attn):
        raise ValueError("Prefix and extended LoRA options require stage2 or stage3")
    if agent.has_adapter and lora_all_full_attn and not agent.config.lora_all_full_attn:
        raise ValueError("Cannot change trained LoRA targets. Initialize from extended Stage 2 adapters.")
    if prefix_bidir:
        agent.config = replace(agent.config, prefix_bidir=True)
    if stage == "stage1":
        if agent.has_adapter:
            raise ValueError("Stage 1 requires frozen weights")
        # The original probe protocol freezes both slot tables as well.
        agent.latent_slots.requires_grad_(True)
        agent.action_slots.requires_grad_(True)
    elif stage == "stage2" and not agent.has_adapter:
        layer = len(agent.config.layer_types)//2 if start is None else start
        updates = dict(lora_start_layer=layer, lora_all_full_attn=lora_all_full_attn)
        if lora_rank is not None:
            updates["lora_rank"] = lora_rank
        if lora_alpha is not None:
            updates["lora_alpha"] = lora_alpha
        agent.config = replace(agent.config, **updates)
        agent.set_stage("1b")
    elif stage == "stage3":
        if not agent.has_adapter or agent.config.num_latent_slots not in (4, 8):
            raise ValueError("Expected Stage 2 adapters and 4 or 8 slots")
        # The checkpoint stores the entire table, including unused initial rows.
        agent.config = replace(agent.config, num_latent_slots=8)
    if agent.has_adapter and start is not None and start != agent.config.lora_start_layer:
        raise ValueError("Cannot relocate a trained adapter")
    language = agent.base.model.language_model
    if checkpointing:
        language.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        language.gradient_checkpointing_disable()
    agent.train()
    # Frozen weights still propagate derivatives to the slots.
    language.train()
    return agent


def add_handoff_options(parser):
    # None distinguishes inheritance from an explicit --no-* or a reset to 384.
    parser.add_argument("--fast-keep-last-think", action=argparse.BooleanOptionalAction, default=None,
                        help="Retain the latest slow plan (default off, inherited from checkpoint)")
    parser.add_argument("--fast-think-max-tokens", type=int, help="Plan budget including separator (default 384)")
    parser.add_argument("--slow-plan-handoff", action=argparse.BooleanOptionalAction, default=None,
                        help="Request a 3–6 step plan (default off, inherited from checkpoint)")


def validate_handoff(parser, args):
    if args.fast_think_max_tokens is not None and args.fast_think_max_tokens < 1:
        parser.error("--fast-think-max-tokens must be positive")
    if (args.fast_keep_last_think or args.slow_plan_handoff) and args.format_version not in native.NATIVE_FORMATS:
        parser.error("Plan handoff requires a native protocol")
    if not (args.init or args.resume):
        resolve_handoff(args, None)


def resolve_handoff(args, config):
    settings = native.handoff_options(config)
    for key, saved in settings.items():
        value = getattr(args, key, None)
        if value is not None:
            if args.resume and value != saved:
                raise ValueError(f"Cannot change {key} on resume")
            settings[key] = value
    if settings["fast_think_max_tokens"] < 1:
        raise ValueError("Expected a positive fast thought budget")
    if ((settings["fast_keep_last_think"] or settings["slow_plan_handoff"])
            and args.format_version not in native.NATIVE_FORMATS):
        raise ValueError("Plan handoff requires a native protocol")
    for key, value in settings.items():
        setattr(args, key, value)
    return settings


def enable_fast_options(agent, args):
    """Upgrade only after strict source loading. Resume inherits the saved fast policy."""
    handoff = resolve_handoff(args, agent.config)
    if handoff != native.handoff_options(agent.config):
        agent.config = replace(agent.config, **handoff)
    changes = {}
    for key in ("drag_end_condition", "variable_browser_scroll", "fast_state_feedback"):
        default = getattr(UnifiedConfig, key)
        value = getattr(args, key, default)
        if value != default and value != getattr(agent.config, key):
            if args.resume:
                raise ValueError(f"Cannot change {key} on resume")
            changes[key] = value
    if changes:
        agent.config = replace(agent.config, **changes)
        agent.heads.configure_fast_heads(agent.config)


def training_profile(args, saved):
    stage3 = args.stage == "stage3"
    default_images = max(3, saved.max_images) if stage3 else 1
    images = getattr(args, "max_images", None) or (saved.max_images if args.resume else default_images)
    far = getattr(args, "far_history_max_pixels", None)
    recent = getattr(args, "recent_history_frames", None)
    profile = native.VisualProfile(max_images=images,
                                   far_history_max_pixels=saved.far_history_max_pixels if far is None else far,
                                   recent_history_frames=saved.recent_history_frames if recent is None else recent)
    if args.resume and (native.checkpoint_profile(saved) != profile or saved.num_latent_slots != (8 if stage3 else 4)):
        raise ValueError("Stage layout mismatch")
    return profile


def build_agent(args):
    path = args.resume or args.init
    opts = dict(attn_implementation=args.attention, cpu_ngram_offload=getattr(args, "cpu_ngram_offload", True))
    use_native = getattr(args, "format_version", "legacy") in native.NATIVE_FORMATS
    if use_native and args.stage != "stage1":
        for key, value in dict(lora_start_layer=12, lora_rank=64, lora_alpha=128).items():
            if getattr(args, key, None) not in (None, value):
                raise ValueError(f"Native training requires {key}={value}")
            setattr(args, key, value)
        args.prefix_bidir = args.lora_all_full_attn = True
    if path:
        if (path / "latest.json").is_file():
            step = json.loads((path / "latest.json").read_text())["step"]
            path = path / f"step-{step}"
            if args.resume:
                args.resume = path
        if use_native:
            source = json.loads((path/"config.json").read_text())["model"]
            unsigned_probe = (args.init and args.stage == "stage2" and source["stage"] == "1a"
                              and source.get("format_version", "legacy") == "legacy")
            if not unsigned_probe:
                probe = args.init and args.stage == "stage2" and source["stage"] == "1a"
                opts.update(format_version=source["format_version"] if probe else args.format_version, system_prompt_variant=args.system_prompt_variant,
                            native_system_prompt_variant=args.native_system_prompt_variant,
                            action_version=args.action_version if args.resume else None)
        if not use_native:
            opts["format_version"] = "legacy"
        agent = UnifiedAgent.load_checkpoint(args.model_path, path, **opts)
        allowed_slots = (4, 8) if args.stage == "stage3" else (4,)
        if args.init and (agent.has_adapter != (args.stage == "stage3")
                          or agent.config.num_latent_slots not in allowed_slots):
            raise ValueError("Wrong initial stage")
    else:
        cfg = UnifiedConfig.for_backbone(args.model_path, stage="1a")
        agent = UnifiedAgent.from_pretrained(args.model_path, cfg, **opts)
    if use_native:
        agent.signature_base = args.model_path
        profile = training_profile(args, agent.config)
        if agent.has_adapter and (not agent.config.prefix_bidir or not agent.config.lora_all_full_attn
                or (agent.config.lora_start_layer, agent.config.lora_rank, agent.config.lora_alpha) != (12,64,128)):
            raise ValueError("Unexpected native adapter layout")
        agent.config = replace(agent.config, format_version=args.format_version,
                               fast_system_prompt_variant=args.system_prompt_variant, max_images=profile.max_images,
                               far_history_max_pixels=profile.far_history_max_pixels,
                               recent_history_frames=profile.recent_history_frames,
                               native_system_prompt_variant=args.native_system_prompt_variant)
        if args.action_version == 4 and agent.config.action_version == 3:
            agent.expand_actions()
        if args.action_version != agent.config.action_version:
            raise ValueError("Cannot downgrade action table")
    enable_fast_options(agent, args)
    return configure(agent, args.stage, args.lora_start_layer, args.gradient_checkpointing,
                     getattr(args, "lora_rank", None), getattr(args, "lora_alpha", None),
                     prefix_bidir=getattr(args, "prefix_bidir", False),
                     lora_all_full_attn=getattr(args, "lora_all_full_attn", False))


def resolve_row(row, directory):
    """Resolve packed manifests against their own directory, including history."""
    def path(raw):
        if "://" in raw:
            return raw
        p = Path(raw)
        if not p.is_absolute():
            return str(directory / p)
        return raw

    row = dict(row)
    if row.get("grounding"):
        row.setdefault("domain", "grounding")
        row.setdefault("history", [])
        if "image_sha256" in row:
            row.setdefault("image_sha256s", [row["image_sha256"]])
    if "image_path" in row:
        row["image_path"] = path(row["image_path"])
    for field in ("image_paths", "history_image_paths"):
        if row.get(field):
            row[field] = list(map(path, row[field]))
    if row.get("history"):
        row["history"] = [dict(e) if isinstance(e, dict) else e for e in row["history"]]
    for event in row.get("history") or ():
        if isinstance(event, dict):
            for field in ("observation_before", "observation_after"):
                obs = event.get(field)
                if isinstance(obs, dict) and obs.get("image_path"):
                    event[field] = dict(obs, image_path=path(obs["image_path"]))
    return row


def read_rows(path):
    directory = path.resolve().parent
    for row in lines(path):
        yield resolve_row(row, directory)


def image_paths(row):
    """image_paths includes the current frame, history_image_paths excludes it."""
    paths = row.get("image_paths")
    if paths is None:
        paths = [*(row.get("history_image_paths") or []), row["image_path"]]
    if (not isinstance(paths, list) or not paths or
            ("image_path" in row and paths[-1] != row["image_path"])):
        raise ValueError("Expected chronological screenshots ending in image_path")
    return paths[-10:]


def mixed_history(row, max_images, seed, exposure):
    # Stateless by exposure, so prefetch order and resume do not affect sampling.
    # Signed teacher boundaries require their original token and image identities.
    if row.get("grounding") or row.get("teacher") is not None:
        return row
    count = len(row.get("events", ())) + 1 if "screenshot" in row else len(image_paths(row))
    window = random.Random(f"{seed}:{exposure}").randint(1, min(count, max_images))
    return dict(row, _training_window=window)


def native_inputs(row, max_images):
    max_images = min(max_images, row.get("_training_window", max_images))
    if row.get("instruction_mode") == "low":
        row = dict(row, history=[], events=())
        max_images = 1
    if "screenshot" in row:
        inputs = dict(domain=row["domain"], task=row["instruction"], current_image=row["screenshot"],
                      events=row.get("events", ()), episode_date=row.get("episode_date"),
                      history_images=max_images-1)
    else:
        from scripts.training_data import compiler_inputs
        paths = image_paths(row)[-max_images:]
        inputs = compiler_inputs(dict(row, image_paths=paths))
        frames = [e.observation_before for e in inputs["events"] if e.observation_before is not None]
        hashes = [sha(data) for data in [*frames, inputs["current_image"]]]
        if (hashes != row["image_sha256s"][-len(paths):] or hashes[-1] != row["image_sha256"]):
            raise ValueError("Canonical screenshot mismatch")
    feedback = row.get("feedback", "")
    if not feedback and ("recovery" in row or "execution_feedback" in row):
        feedback = row.get("execution_feedback") or (inputs["events"][-1].execution_feedback if inputs["events"] else "")
    return dict(inputs, instruction_mode=row.get("instruction_mode"), feedback=feedback, notes=row.get("notes", ()))


def compile_native_row(row, processor, config, mode="fast"):
    if mode not in ("fast", "native_think", "native_no_think"):
        raise ValueError("Unknown native prompt mode")
    inputs = native_inputs(row, config.max_images)
    inputs["task"] = native.slow_task(inputs["task"], row, mode)
    if "screenshot" in row:
        inputs["feedback"] = native.execution_feedback(
            inputs["events"], inputs["current_image"], inputs["feedback"],
            receipts=getattr(config, "far_history_max_pixels", None) is not None)
    if mode == "fast" and getattr(config, "fast_state_feedback", False):
        inputs["feedback"] = native.fast_browser_feedback(
            inputs["domain"], inputs["events"], inputs["current_image"], inputs["feedback"])
    return native.compile_venus2_native_prompt(
        processor, **inputs, format_version=config.format_version, **native.handoff_options(config),
        visual_profile=None if inputs["domain"] == "grounding" else native.checkpoint_profile(config),
        state_feedback="recovery" in row or "execution_feedback" in row, route="fast" if mode == "fast" else "native",
        enable_thinking=mode == "native_think", num_latent_slots=config.num_latent_slots,
        system_prompt_variant=(config.fast_system_prompt_variant if mode == "fast" else config.native_system_prompt_variant))


def compile_row_cpu(row, processor, config, pixels):
    if getattr(config, "format_version", "legacy") in native.NATIVE_FORMATS:
        return compile_native_row(row, processor, config)
    paths = image_paths(row)[-3:]
    hashes = row.get("image_sha256s")
    if hashes is not None and (len(hashes) < len(paths) or hashes[-1] != row["image_sha256"]):
        raise ValueError("Misaligned screenshot hashes")
    images = []
    for i, path in enumerate(paths):
        data = Path(path).read_bytes()
        expected = hashes[i-len(paths)] if hashes else (row["image_sha256"] if i == len(paths)-1 else None)
        if expected is not None and sha(data) != expected:
            raise ValueError(f"Image changed since dataset construction: {path}")
        with Image.open(io.BytesIO(data)) as im:
            images.append(im.convert("RGB"))
    from skycua.prompt_compiler import row_history
    text = row["instruction"]
    if row.get("history"):
        text += "\nPrevious actions:\n" + row_history(row, getattr(processor, "state_receipts", False))
    opts = {} if row["grounding"] else dict(user_template=ACTION_TEMPLATE)
    return compile_multi_image_prompt(processor, images, text, order=config.order,
                                      num_latent_slots=config.num_latent_slots, max_pixels=pixels,
                                      history_max_pixels=getattr(processor, "history_max_pixels", None), **opts)


def compile_row(row, processor, config, pixels, device):
    return compile_row_cpu(row, processor, config, pixels).to(device)


def teacher_prompt(prompt, tokenizer, cot):
    if not valid_text(cot):
        raise ValueError("Invalid teacher rationale")
    # Prefix ends in <think> newline. No answer or action tokens in this pass.
    ids = prompt.input_ids[:, :int(prompt.slot_positions[0])]
    tail = _encode(tokenizer, cot.strip())[:512] + [198, 248069, 198]
    ids = torch.cat((ids, ids.new_tensor([tail])), 1)
    return TeacherCoTPrompt(ids, torch.ones_like(ids), ids.eq(248056).long(),
                            prompt.pixel_values, prompt.image_grid_thw, ids.size(1)-1)


def teacher_identity(row, inputs):
    events = inputs["events"] if row.get("instruction_mode") != "low" else ()
    history = [(native.project_history(row["domain"], e, "native"),
                sha(e.observation_before) if e.observation_before is not None else None) for e in events]
    task = [row.get(k) for k in ("id", "goal_id", "trajectory", "domain", "instruction", "instruction_mode")]
    return dict(image_sha256=sha(inputs["current_image"]),
                task_history_sha256=sha(json.dumps([task, history], ensure_ascii=False).encode()))


def verified_teacher_prompt(prompt, tokenizer, teacher, *, row=None, processor=None, config=None,
                            fast_processor=None):
    """Return the last teacher state before the first protocol-specific action token."""
    if teacher.get("verified") is not True:
        raise ValueError("Explicitly verified teacher required")
    if teacher.get("status", "ok") != "ok" or teacher.get("failure_kind"):
        return None
    version = getattr(config, "format_version", native.FORMAT_VERSION)
    if version in native.XML_FORMATS:
        if teacher.get("finish_reason", "completed") not in ("stop", "eos", "completed", "closed"):
            return None
        if (row is None or not valid_text(teacher.get("cot"))
                or teacher.get("verification") != native.TEACHER_VERIFICATION
                or not row.get("image_sha256") or teacher.get("image_sha256") != row["image_sha256"]):
            return None
        inputs = native_inputs(row, config.max_images)
        if any(teacher.get(k) != v for k, v in teacher_identity(row, inputs).items()):
            return None
        expected = compile_native_row(row, processor, config, "native_think")
        fast = compile_native_row(row, processor, config)
        if (not torch.equal(prompt.input_ids.cpu(), fast.input_ids)
                or not torch.equal(fast.image_grid_thw, prompt.image_grid_thw.cpu())
                or not torch.equal(fast.pixel_values, prompt.pixel_values.cpu())):
            return None
        domain = row["domain"]
        try:
            op = native.parse_native_action(domain, teacher["executed_action"])
            target = native.native_from_fast(domain, policy_target(row, version))
            cursor = native.desktop_cursor(inputs["events"]) if domain == "desktop" else None
            if not native.teacher_action_equivalent(domain, op, target, cursor=cursor):
                return None
            reasoning, call = native.xml_response(domain, op, teacher["cot"], version)
        except (ValueError, TypeError, KeyError):
            return None
        if version == native.AGENT_VENUS:
            # Qwen4's encoder treats the entire thought as ordinary data.
            thought = tokenizer.encode(teacher["cot"], allow_special_tokens=False) + [248069]
        else:
            thought = tokenizer.encode(reasoning, add_special_tokens=False)
        action = tokenizer.encode(call, add_special_tokens=False)
        if (action[0] != 248058 or 248058 in thought or thought.count(248069) != 1 or
                tokenizer.decode(thought, skip_special_tokens=False, clean_up_tokenization_spaces=False) != reasoning):
            return None
        prefix = expected.input_ids[0].tolist()
        # The portable dataset omits both token arrays. Retained offsets and response refer
        # to the source tokenizer and cannot be reused. Reject partial arrays.
        stored = "prompt_ids" in teacher or "generated_ids" in teacher
        if version == native.QWEN38_TOOL and stored and (
                teacher.get("format_version") != version or teacher.get("prompt_ids") != prefix
                or teacher.get("generated_ids") != thought + action + [tokenizer.eos_token_id]
                or teacher.get("action_start") != len(thought)):
            return None
        # The teacher receives no action tokens. Its last state predicts <tool_call>.
        ids = prompt.input_ids.new_tensor([prefix + thought])
        return TeacherCoTPrompt(ids, torch.ones_like(ids), ids.eq(248056).long(),
                                expected.pixel_values.to(ids.device), expected.image_grid_thw.to(ids.device),
                                ids.size(1)-1)
    prefix, generated = teacher.get("prompt_ids"), teacher.get("generated_ids")
    start = teacher.get("action_start")
    if (teacher.get("finish_reason") not in ("stop", "eos", "completed", "closed")
            or not isinstance(prefix, list) or not prefix or not isinstance(generated, list)
            or type(start) is not int or not 0 <= start < len(generated)
            or any(type(t) is not int or t < 0 for t in prefix + generated)
            or max(prefix + generated) >= len(tokenizer)
            or 248056 in generated):
        return None
    think, plain = assistant_suffix(processor, True), assistant_suffix(processor, False)
    thinking = tuple(prefix[-len(think):]) == think
    if not thinking and tuple(prefix[-len(plain):]) != plain:
        return None
    if any(t in (248053, 248054, 248057) for t in generated):
        return None
    if thinking and generated[:start].count(248069) != 1:
        return None
    runs = [len(list(group)) for token, group in groupby(prefix) if token == 248056]

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    raw = decode(generated)
    tail = decode(generated[start:])
    if (raw != decode(generated[:start]) + tail or raw.count("<action>") != 1
            or raw.count("</action>") != 1
            or not tail.startswith("<action>") or not tail.strip().removesuffix("<|im_end|>").removesuffix(
                "<|endoftext|>").strip().endswith("</action>")):
        return None
    if row is None or config is None or processor is None:
        return None
    inputs = native_inputs(row, config.max_images)
    if any(teacher.get(k) != v for k, v in teacher_identity(row, inputs).items()):
        return None
    # The fast visual budget can shrink or drop history independently of the loss flags.
    expected = compile_native_row(row, processor, config, "native_think" if thinking else "native_no_think")
    fast = compile_native_row(row, fast_processor if fast_processor is not None else processor, config)
    if (not torch.equal(fast.input_ids, prompt.input_ids.cpu())
            or expected.input_ids[0].tolist() != prefix
            or prefix.count(248056) != int(expected.mm_token_type_ids.sum())
            or runs != (expected.image_grid_thw.prod(dim=1)//4).tolist()
            or not torch.equal(fast.pixel_values, prompt.pixel_values.cpu())
            or not torch.equal(fast.image_grid_thw, prompt.image_grid_thw.cpu())):
        return None
    try:
        domain = row["domain"]
        op = native.parse_native_action(domain, tail.strip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>"))
        executed = native.parse_native_action(domain, teacher["executed_action"])
        target = native.native_from_fast(domain, policy_target(row, native.FORMAT_VERSION))
        cursor = native.desktop_cursor(inputs["events"]) if domain == "desktop" else None
        if op != executed or not native.teacher_action_equivalent(domain, op, target, cursor=cursor):
            return None
    except (KeyError, ValueError, TypeError, AttributeError):
        return None
    ids = prompt.input_ids.new_tensor([prefix + generated[:start]])
    assert len(prefix) + start - 1 == ids.size(1) - 1
    visual = expected.to(prompt.input_ids.device)
    return TeacherCoTPrompt(ids, torch.ones_like(ids), ids.eq(248056).long(),
                            visual.pixel_values, visual.image_grid_thw, ids.size(1)-1,
                            mode="native_think" if thinking else "native_no_think")


def writer(prompt, tokenizer, action, *, format_version="legacy"):
    if action.kind not in ("type", "open_app"):
        return prompt, None
    text = action.text if action.kind == "type" else action.name
    if format_version in native.NATIVE_FORMATS:
        prefix, labels = native.encode_writer_target(tokenizer, action.kind, text, format_version=format_version)
    else:
        labels = _encode(tokenizer, json.dumps(text, ensure_ascii=False)[1:])
        prefix = _encode(tokenizer, _prefix(action))
    suffix = prefix + labels[:-1]
    ids = torch.cat([prompt.input_ids, prompt.input_ids.new_tensor([suffix])], 1)
    return replace(prompt, input_ids=ids, writer_prefix_length=len(prefix), attention_mask=torch.ones_like(ids),
                   mm_token_type_ids=ids.eq(248056).long()), ids.new_tensor(labels)


def spatial(heads, features, kind, endpoint, indices, start_patch=None):
    out = heads.point_scores(*features, kind, endpoint, start_patch, target_indices=indices)
    return out["patch_logits"].log_softmax(0), out["target_offset_logits"].log_softmax(-1)


def offset_smooth_l1(offset_probs, target_probs):
    u = torch.arange(64, device=offset_probs.device)
    xy = (torch.stack((u % 8, u // 8), -1).float() + 0.5) / 8.0
    pred = offset_probs @ xy
    truth = target_probs @ xy
    return F.smooth_l1_loss(pred, truth, beta=0.1)


def grounding_loss(heads, features, action, box, offset_l1_weight=0.0):
    h, _, grid, _, _ = features
    if action.kind not in ("click", "done"):
        raise ValueError("Invalid grounding label")
    logits = heads.op_head(h.float())[[OP_NAMES.index(k) for k in ("click", "done")]]
    loss = -logits.log_softmax(0)[int(action.kind=="done")]
    if action.points:
        t = build_spatial_target(grid, action.points[0], box).to(h.device)
        patch, offset = spatial(heads, features, action.kind, 0, t.patch_indices)
        logp = patch[t.patch_indices] + (t.v.float()*offset).sum(-1)
        loss = loss - (t.t.float()*logp).sum()
        if offset_l1_weight > 0:
            loss = loss + offset_l1_weight * offset_smooth_l1(offset[0].exp(), t.v[0].float())
    return loss


def distill(heads, features, logits, teacher, skip_spatial=False, grounding=False, start_patch=None):
    # Keep the empirical distribution sparse until the resized grid is known.
    probs = logits.new_tensor([teacher["soft_op"].get(k, 0.) for k in heads.op_names])
    if grounding:
        # Exclude masked logits before KL to avoid 0 * (-inf).
        allowed = [OP_NAMES.index(k) for k in ("click", "done")]
        logits, probs = logits[allowed], probs[allowed]
    valid = logits.isfinite()
    logits, probs = logits[valid], probs[valid]
    if not torch.isclose(probs.sum(), probs.new_tensor(1.)) or (probs < 0).any():
        raise ValueError("Invalid op distribution")
    kl = F.kl_div(logits.log_softmax(0), probs, reduction="sum")
    if skip_spatial:
        return kl
    groups = defaultdict(Counter)
    for p in teacher.get("soft_spatial", ()):
        cell = encode_point(p["x"]/999, p["y"]/999, features[2])
        groups[p["kind"], p["endpoint"]][cell] += p["weight"]
    for (kind, endpoint), counts in groups.items():
        idx = logits.new_tensor(list(counts), dtype=torch.long)
        weights = logits.new_tensor(list(counts.values()))
        if endpoint and heads.start_projection is not None and start_patch is None:
            # A soft drag alternative to a non-drag label has only marginal targets.
            starts = groups.get((kind, 0))
            if not starts:
                raise ValueError("Missing soft drag start")
            start_patch = starts.most_common(1)[0][0][0]
        patch, offset = spatial(heads, features, kind, endpoint, idx[:, 0], start_patch)
        log_joint = patch[idx[:, 0]] + offset.gather(1, idx[:, 1:]).flatten()
        kl = kl + (weights * ((weights/weights.sum()).log() - log_joint)).sum()
    return kl


def writer_cross_entropy(lm_head, states, labels, chunk_size=256):
    """Mean over all target tokens, with at most one chunk of vocabulary activations."""
    if len(labels) <= chunk_size:
        return F.cross_entropy(lm_head(states).float(), labels)

    def chunk_sum(hidden, targets):
        return F.cross_entropy(lm_head(hidden).float(), targets, reduction="sum")

    # Simply summing chunk losses would keep every log-softmax until backward.
    # Recompute this deterministic projection and CE only, never the decoder.
    total = states.new_zeros((), dtype=torch.float32)
    for hidden, targets in zip(states.split(chunk_size), labels.split(chunk_size), strict=True):
        if torch.is_grad_enabled():
            total = total + checkpoint(chunk_sum, hidden, targets, use_reentrant=False,
                                       preserve_rng_state=False)
        else:
            total = total + chunk_sum(hidden, targets)
    return total / len(labels)


def policy_target(row, format_version, variable_browser_scroll=False):
    action = UnifiedAction(**row["action"])
    if format_version in native.NATIVE_FORMATS and row["domain"] in ("browser", "mobile") and action.kind == "scroll":
        fixed = native.fixed_argument(row["domain"], "amount", variable_browser_scroll=variable_browser_scroll)
        if fixed is not None:
            return replace(action, amount=fixed, **(dict(x=None, y=None) if row["domain"] == "mobile" else {}))
    return action


class Objective(nn.Module):
    def __init__(self, agent, stage, offset_l1_weight=0.0, anchor_kl_weight=0.0,
                 stage3_skip_unboxed_spatial=False, recovery_loss_weight=1.0):
        super().__init__()
        if not math.isfinite(recovery_loss_weight) or recovery_loss_weight <= 0:
            raise ValueError("Expected a positive finite recovery loss weight")
        self.recovery_loss_weight = recovery_loss_weight
        self.stage3_skip_unboxed_spatial = stage3_skip_unboxed_spatial
        self.agent, self.stage = agent, stage
        self.offset_l1_weight = float(offset_l1_weight)
        self.anchor_kl_weight = float(anchor_kl_weight)

    def forward(self, prompt, tokenizer, row, boundary=None, *, metrics=None):
        agent = self.agent
        a = policy_target(row, agent.config.format_version, agent.config.variable_browser_scroll)
        if self.stage == "stage1" and not row["grounding"]:
            raise ValueError("Expected grounding examples")
        # _language_output splits at action_pos + 1 for bidirectional prefixes.
        native_mode = agent.config.format_version in native.NATIVE_FORMATS
        opts = {}
        if native_mode:
            if row.get("dry_run") or (row.get("teacher") is not None
                                      and row["teacher"].get("verified") is not True):
                raise ValueError("Unverified teacher")
            domain = row["domain"]
            opts = dict(domain=domain, support=native.action_support(
                domain, agent.config.action_version, row.get("observable_state"), row.get("executor_capabilities")))
            if a.kind not in opts["support"]:
                raise ValueError("Unsupported action")
        try:
            prompt, labels = writer(prompt, tokenizer, a, format_version=agent.config.format_version)
        except native.SlowOnlyWriter:
            # Keep the exposure and structured supervision, never teach partial text.
            labels = None
        inputs = agent.prepare_inputs(prompt)
        base_anchor_logp = None
        if self.anchor_kl_weight > 0 and agent.has_adapter:
            with torch.no_grad(), validation_attention(agent):
                base_anchor_logp = agent.native_anchor_logits(prompt, prepared=inputs).log_softmax(-1)
        tap = ActionAttention(agent.base.model.language_model.layers, prompt)
        with tap.capture(), validation_attention(agent):
            states = agent._language_states(prompt, inputs)
        h = states[prompt.action_pos]
        features = (h, states.index_select(0, prompt.image_positions), prompt.grid_hw,
                    tap.logits(), inputs.pre_merger)
        heads = agent.heads
        if row["grounding"] and (native_mode or self.stage != "stage3"):
            loss = grounding_loss(heads, features, a, row.get("bbox_norm"), self.offset_l1_weight)
            if base_anchor_logp is not None:
                pos = prompt.action_pos
                student_anchor = agent.base.lm_head(states[pos-1:pos+1]).float().log_softmax(-1)
                loss = loss + self.anchor_kl_weight * F.kl_div(
                    student_anchor, base_anchor_logp.detach(), log_target=True, reduction="batchmean").clamp_min(0.)
            zero_touch = sum(p.float().sum() for p in agent.parameters() if p.requires_grad) * 0.0
            return loss + zero_touch
        terms = []
        # Legacy multistep runs skipped L1 on grids with exactly 64 patches.
        use_l1 = self.offset_l1_weight > 0 and (
            native_mode or row["grounding"] or math.prod(prompt.grid_hw) != 64)

        def choose(scores, index):
            return factor("", scores, index)

        def factor(name, scores, index):
            logp = scores.float().log_softmax(-1)
            terms.append(-logp[index])
            if use_l1 and name.startswith("offset_"):
                onehot = logp.new_zeros(64)
                onehot[index] = 1.0
                offset = offset_smooth_l1(logp.exp(), onehot)
                if metrics is not None:
                    metrics[name + "_l1"] = float(offset.detach())
                terms.append(self.offset_l1_weight * offset)
            return index

        choose.factor = factor
        _, logits = heads(*features, choose, a, grounding=row["grounding"], **opts)
        loss = torch.stack(terms).sum()
        if labels is not None:
            ce = writer_cross_entropy(agent.base.lm_head, states[-len(labels):], labels)
            if metrics is not None:
                metrics["writer_ce"] = float(ce.detach())
            loss = loss + ce
        if base_anchor_logp is not None:
            pos = prompt.action_pos
            student_anchor = agent.base.lm_head(states[pos-1:pos+1]).float().log_softmax(-1)
            kl = F.kl_div(student_anchor, base_anchor_logp.detach(), log_target=True, reduction="batchmean").clamp_min(0.)
            if metrics is not None:
                metrics["anchor_kl"] = float(kl.detach())
            loss = loss + self.anchor_kl_weight * kl
        if self.stage == "stage3" and row.get("teacher") is not None and (
                boundary is not None or native_mode) and "soft_op" in row["teacher"]:
            loss = loss + distill(heads, features, logits, row["teacher"], grounding=row["grounding"],
                                  start_patch=a.cells(features[2])[0][0] if a.kind == "drag" else None,
                                  skip_spatial=self.stage3_skip_unboxed_spatial and not row.get("bbox_norm"))
        if self.stage == "stage3" and boundary is not None and row.get("teacher") is not None:
            loss = loss + 1 - F.cosine_similarity(h.float(), boundary.detach().float(), dim=0)
        zero_touch = sum(p.float().sum() for p in agent.parameters() if p.requires_grad) * 0.0
        if (self.training and not torch.is_inference_mode_enabled() and row.get("recovery") is True
                and self.recovery_loss_weight != 1.0):
            loss = loss * self.recovery_loss_weight
        return loss + zero_touch


def manifest_rows(path, stage):
    from scripts.training_data import TARGET, bucket
    if path.name != f"{stage}_manifest.jsonl":
        raise ValueError("Wrong manifest for stage")
    pool = {}
    for r in read_rows(path.with_name(f"{stage}_pool.jsonl")):
        if r["id"] in pool or r["split"] != "train":
            raise ValueError("Duplicate or non-training pool row")
        pool[r["id"]] = r
    rows = []
    for ref in lines(path):
        row = pool[ref["id"]]
        if (row["platform"], row["grounding"]) != (ref["platform"], ref["grounding"]):
            raise ValueError("Manifest platform mismatch")
        rows.append(row)
    if Counter(map(bucket, rows)) != TARGET[int(stage[-1])]:
        raise ValueError("Invalid exposure quotas")
    return rows


def epoch_indices(rows, seed, balance):
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    if balance:
        groups = defaultdict(list)
        replay = []
        for i, r in enumerate(rows):
            (replay if r["grounding"] else groups[r["platform"]]).append(i)
        if set(groups) != {"web","mobile","desktop"}:
            raise ValueError("Stage 2 requires all three platforms")
        n = max(map(len, groups.values()))
        indices = replay
        for group in groups.values():
            indices.extend(group + rng.choices(group, k=n-len(group)))
    rng.shuffle(indices)
    return indices


def probe(agent, prompt):
    agent.eval()
    try:
        with torch.no_grad(), agent.native_route():
            end = int(prompt.slot_positions[0])
            # Replace the fast thinking block and learned slots with the
            # tokenizer's ordinary empty-thinking suffix.
            ids = torch.cat([prompt.input_ids[:, :end-1], prompt.input_ids.new_tensor([[271, 248069, 271]])], 1)
            result = agent.base.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                      mm_token_type_ids=ids.eq(248056).long(), use_cache=False,
                                      pixel_values=prompt.pixel_values, image_grid_thw=prompt.image_grid_thw)
            return agent.base.lm_head(result.last_hidden_state[0, -1]).float().cpu()
    finally:
        agent.train()
        agent.base.model.language_model.train()


def lr_scale(step: int, total: int, warmup: int, floor: float = 0.05) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    denom = max(1, total - warmup)
    prog = min(1.0, max(0.0, (step - warmup) / denom))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))


def resolve_lrs(args):
    stage = args.stage
    base_lr = args.lr
    router_lr = getattr(args, "router_lr", None)
    head_lr = getattr(args, "head_lr", None)
    slot_lr = getattr(args, "slot_lr", None)
    adapter_lr = getattr(args, "adapter_lr", None)
    if router_lr is None:
        router_lr = 0.01 if stage == "stage1" else 0.002
    if head_lr is None:
        head_lr = 5e-4 if stage == "stage1" else 1e-4
    if slot_lr is None:
        slot_lr = 5e-5
    if adapter_lr is None:
        adapter_lr = base_lr if base_lr is not None else 1e-4
    route_lr = getattr(args, "route_lr", None)
    if route_lr is None:
        route_lr = head_lr * 0.05
    return dict(router=router_lr, head=head_lr, route=route_lr, slot=slot_lr, adapter=adapter_lr)


def build_optimizer(agent, lrs, fused=False):
    groups = defaultdict(list)
    for name, param in agent.named_parameters():
        if not param.requires_grad:
            continue
        if ".lora_" in name:
            kind = "adapter"
            decay = 0.01 if param.ndim > 1 else 0.0
        elif "_slots." in name:
            kind = "slot"
            decay = 0.0
        elif name == "heads.router.prior":
            kind = "router"
            decay = 0.01
        elif name == "heads.router.route.weight":
            kind = "route" if param.shape[0] > 128 else "head"
            decay = 0.2 if param.shape[0] > 128 else 0.05
        else:
            kind = "head"
            decay = 0.01 if param.ndim > 1 else 0.0
        groups[(kind, decay)].append(param)
    param_groups = [
        dict(params=params, kind=kind, lr=lrs[kind], weight_decay=decay)
        for (kind, decay), params in sorted(groups.items())
    ]
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=fused)


def parse_res_caps(args):
    raw = getattr(args, "res_caps", None)
    if not raw:
        return (int(args.max_pixels),)
    caps = tuple(int(x.strip()) for x in str(raw).split(",") if x.strip())
    if not caps or any(c < 3136 for c in caps):
        raise ValueError(f"Invalid --res-caps: {raw!r}")
    return caps


def match_multistep_action(pred: UnifiedAction, a: UnifiedAction, row: dict) -> bool:
    if pred.kind != a.kind:
        return False
    if a.kind == "scroll" and pred.direction != a.direction:
        return False
    if a.kind == "key" and pred.key != a.key:
        return False
    if a.kind == "hotkey" and pred.combo != a.combo:
        return False
    if a.kind == "open_app" and (pred.name or "").strip().lower() != (a.name or "").strip().lower():
        return False
    if a.kind == "type" and (pred.select != a.select or pred.enter != a.enter or
                             (pred.text or "").strip().lower() != (a.text or "").strip().lower()):
        return False
    if a.points:
        if not pred.points:
            return False
        if row.get("bbox_norm"):
            x1, y1, x2, y2 = row["bbox_norm"]
            px, py = pred.points[0]
            if not (x1 <= px <= x2 and y1 <= py <= y2):
                return False
        elif math.dist(a.points[0], pred.points[0]) > (0.14 if row.get("platform") == "mobile" else 0.08):
            return False
    return True


def strict_match(pred, target, row):
    if pred is None or not match_multistep_action(pred, target, row):
        return False
    if len(pred.points) != len(target.points):
        return False
    if target.kind == "drag":
        return math.dist(pred.points[1], target.points[1]) <= (.14 if row["platform"] == "mobile" else .08)
    return all(getattr(pred, k) == getattr(target, k)
               for k in ("text", "name", "clear", "enter", "select", "amount"))


def validation_attention(agent):
    # Keep validation independent of cuDNN's workspace-dependent SDPA plan.
    # Native probes still use the unmodified pretrained backend.
    if getattr(agent.config, "format_version", None) == native.AGENT_VENUS:
        backend = torch.nn.attention.SDPBackend
        return torch.nn.attention.sdpa_kernel([backend.FLASH_ATTENTION, backend.MATH])
    return nullcontext()


def evaluate_val(agent, objective, val_rows, processor, pixels, device, rank, world):
    agent.eval()
    native_mode = getattr(agent.config, "format_version", "legacy") in native.NATIVE_FORMATS
    kinds = ("drag", "scroll", "type", "open_app")
    reasons = ("closed", "unclosed_at_32", "unclosed_at_96", "eos_unclosed", "invalid_escape", "reserved_control")
    totals = torch.zeros(16+2*len(kinds)+len(reasons), device=device, dtype=torch.float64)
    # [loss_sum, count, primary_hits, pos_total, ref_hits, ref_total, false_ref, op_hits]
    with torch.inference_mode(), validation_attention(agent):
        for row in val_rows[rank::world]:
            prompt = compile_row(row, processor, agent.config, pixels, device)
            a = UnifiedAction(**row["action"])
            loss = objective(prompt, processor.tokenizer, row, None)
            totals[0] += float(loss.detach())
            totals[1] += 1.0
            out = agent.forward_step(prompt, processor.tokenizer, grounding=bool(row.get("grounding")),
                                     max_new_tokens=None if native_mode else 32, **(dict(format_version=agent.config.format_version,
                                         domain=row["domain"], observable_state=row.get("observable_state"),
                                         executor_capabilities=row.get("executor_capabilities")) if native_mode else {}))
            pred = out["action"]
            if native_mode and a.kind in native.WRITER_PREFIXES:
                try:
                    native.encode_writer_target(processor.tokenizer, a.kind, a.text if a.kind == "type" else a.name,
                                                format_version=agent.config.format_version)
                except native.SlowOnlyWriter:
                    totals[-1] += 1
            reason = out.get("finish_reason")
            if reason in reasons:
                totals[14+2*len(kinds)+reasons.index(reason)] += 1
            if out.get("decode_tokens", 0) > 32:
                totals[13] += 1
            if not row.get("grounding"):
                strict = strict_match(pred, policy_target(row, agent.config.format_version,
                                      agent.config.variable_browser_scroll) if native_mode else a, row)
                totals[-2] += strict_match(pred, a, row)
                totals[8] += strict
                totals[9] += 1
                if a.kind in kinds:
                    i = 14+2*kinds.index(a.kind)
                    totals[i] += strict
                    totals[i+1] += 1
            elif a.kind != "done":
                totals[10] += 1
                totals[11] += strict_match(pred, a, row)
                totals[12] += pred is not None and pred.kind == "done"
            if row.get("grounding"):
                if a.kind == "done":
                    totals[5] += 1.0
                    if pred.kind == "done":
                        totals[4] += 1.0
                else:
                    totals[3] += 1.0
                    if pred.kind == "done":
                        totals[6] += 1.0
                    elif match_multistep_action(pred, a, row):
                        totals[2] += 1.0
            else:
                totals[3] += 1.0
                if pred is not None and pred.kind == a.kind:
                    totals[7] += 1.0
                    if match_multistep_action(pred, a, row):
                        totals[2] += 1.0
    if world > 1:
        dist.all_reduce(totals)
    agent.train()
    agent.base.model.language_model.train()
    loss_sum, count, hits, pos_total, ref_hits, ref_total, false_ref, op_hits = totals[:8].tolist()
    res = dict(val_loss=loss_sum / max(1.0, count), val_count=int(count))
    values = totals.tolist()
    if values[9]:
        res["val_strict_acc"] = values[8]/values[9]
        res["val_raw_annotation_strict_acc"] = values[-2]/values[9]
    if values[10]:
        res["val_grounding_positive_acc"] = values[11]/values[10]
        res["val_grounding_false_refusal_rate"] = values[12]/values[10]
    if ref_total:
        res["val_grounding_refusal_recall"] = ref_hits/ref_total
    for i, kind in enumerate(kinds):
        hit, n = values[14+2*i:16+2*i]
        if n:
            res[f"val_strict_{kind}_acc"] = hit/n
    if native_mode:
        res["val_writer_slow_only_targets"] = int(values[-1])
        res["val_writer_continued"] = int(values[13])
        res.update({f"val_writer_{k}": int(v) for k,v in zip(reasons, values[-len(reasons)-2:-2])})
    if pos_total > 0:
        res["val_primary_acc"] = hits / pos_total
        res["val_false_refusal"] = false_ref / pos_total
        if op_hits > 0:
            res["val_op_acc"] = op_hits / pos_total
    if ref_total > 0:
        res["val_refusal_recall"] = ref_hits / ref_total
    return res


@torch.inference_mode()
def evaluate_grounding(agent, rows, processor, pixels, device, rank, world):
    """One masked prediction per held-out example. Reduce counts, not rank averages."""
    agent.eval()
    positives = hits = refusals = correct_refusals = false_refusals = 0
    try:
        for row in rows[rank::world]:
            prompt = compile_row(row, processor, agent.config, pixels, device)
            pred = agent.forward_step(prompt, processor.tokenizer, grounding=True)["action"]
            target = UnifiedAction(**row["action"])
            if target.kind == "done":
                refusals += 1
                correct_refusals += int(pred.kind == "done")
            else:
                positives += 1
                hits += int(match_multistep_action(pred, target, row))
                false_refusals += int(pred.kind == "done")
        totals = torch.tensor([positives, hits, refusals, correct_refusals, false_refusals],
                              device=device, dtype=torch.long)
        if world > 1:
            dist.all_reduce(totals)
        positives, hits, refusals, correct_refusals, false_refusals = totals.tolist()
        count = positives + refusals
        return dict(count=count, positive_count=positives, refusal_count=refusals,
                    positive_acc=hits / max(1, positives), refusal_recall=correct_refusals / max(1, refusals),
                    false_refusal_rate=false_refusals / max(1, positives),
                    grounding_overall_acc=(hits + correct_refusals) / count)
    finally:
        agent.train()
        agent.base.model.language_model.train()


def grounding_metrics(val, grounding=None):
    keys = ("positive_acc", "refusal_recall", "false_refusal_rate")
    if grounding is not None:
        return {k: grounding[k] for k in keys if k in grounding}
    return {k: val["val_grounding_"+k] for k in keys if "val_grounding_"+k in val}


def selection_score(val, grounding=None, baseline=None):
    if "val_strict_acc" in val:
        metrics = grounding_metrics(val, grounding)
        # One percentage point of absolute tolerance on each held-out grounding metric.
        for k, reference in (baseline or {}).items():
            sign = -1 if k == "false_refusal_rate" else 1
            if k not in metrics or sign * (metrics[k] - reference) < -.0100000001:
                return -1.
        return val["val_strict_acc"]
    if grounding is None:
        return val["val_primary_acc"] if "val_primary_acc" in val else -val["val_loss"]
    return 0.5 * (val["val_primary_acc"] + grounding["grounding_overall_acc"])


def place_agent(agent, device, *, fsdp2=False, reshard_after_forward=True):
    if fsdp2:
        if agent.config.backbone_type != "qwen4_moe" or not dist.is_initialized():
            raise ValueError("--fsdp2 requires distributed Agent-Venus training")
        from torch.distributed.fsdp import fully_shard, register_fsdp_forward_method, share_comm_ctx
        from torch.distributed.device_mesh import init_device_mesh
        mesh = init_device_mesh(device.type, (dist.get_world_size(),))
        # Shard the large frozen expert tensors before materializing the rest.
        # Embeddings, PLE, LoRA and all heads stay outside FSDP collectives.
        for layer in agent.base.model.language_model.layers:
            ignored = set(layer.parameters()) - set(layer.mlp.experts.parameters())
            fully_shard(layer, mesh=mesh, ignored_params=ignored, reshard_after_forward=reshard_after_forward)
            register_fsdp_forward_method(layer, "teacher_step")
        share_comm_ctx(list(agent.base.model.language_model.layers))
    return agent.to(device)


def distributed_objective(objective, device):
    # DDP only owns the replicated FP32 delta. Never broadcast the mapped
    # checkpoint, CPU N-gram shards or FSDP DTensors through NCCL.
    frozen = [name for name, param in objective.named_parameters() if not param.requires_grad]
    DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(objective, frozen)
    return DistributedDataParallel(objective, device_ids=[device.index] if device.type == "cuda" else None,
                                   broadcast_buffers=False, gradient_as_bucket_view=True)


@torch.no_grad()
def native_probes(agent, processor, device):
    """Inspect unmodified native multimodal inputs, even during single-frame stages."""
    agent.eval()
    try:
        result = {}
        with agent.native_route():
            for n in (1, 2, 3):
                images = [Image.new("RGB", (96, 96), (64 + i, 128, 192)) for i in range(n)]
                if agent.config.format_version in native.XML_FORMATS:
                    prompt = native.compile_venus2_native_prompt(
                        processor, "desktop", "Describe the screen.", images[-1], route="native",
                        events=native.probe_history(images[:-1]), format_version=agent.config.format_version).to(device)
                else:
                    prompt = compile_multi_image_prompt(processor, images, "Describe the screen.",
                                                        mode="native_no_think").to(device)
                inputs = {k: getattr(prompt, k) for k in ("input_ids", "attention_mask", "pixel_values",
                                                          "image_grid_thw", "mm_token_type_ids")}
                logits = agent.base(**inputs, use_cache=False, logits_to_keep=1).logits.float().cpu()
                generated = agent.generate_on_native_route(prompt, 3).long().cpu()
                digest = hashlib.sha256()
                for key, tensor in sorted(inputs.items()):
                    digest.update(f"{key}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
                    digest.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
                if not logits.isfinite().all() or not generated.numel():
                    raise RuntimeError("Invalid native probe")
                result[n] = dict(logits=logits, token_ids=generated, input_sha256=digest.hexdigest())
        return result
    finally:
        agent.train()
        agent.base.model.language_model.train()


def native_reference(out, resume, agent, processor, device, rank):
    path = out / "native_baseline.pt"
    if resume:
        source = Path(resume).parent / path.name
        if source != path and not path.exists() and rank == 0:
            # Explicit branch into a different directory retains the original baseline.
            with path.open("xb") as stream:
                stream.write(source.read_bytes())
        return torch.load(source, map_location="cpu", weights_only=True)
    probes = native_probes(agent, processor, device)
    if rank == 0:
        if path.exists():
            raise FileExistsError(path)
        tmp = path.with_suffix(".tmp")
        torch.save(probes, tmp)
        tmp.replace(path)
    return probes


def compare_native(reference, actual):
    if set(reference) != {1, 2, 3} or set(actual) != set(reference):
        raise ValueError("Incomplete native probes")
    diffs = {}
    for n, ref in reference.items():
        probe = actual[n]
        if probe["input_sha256"] != ref["input_sha256"] or not torch.equal(probe["token_ids"], ref["token_ids"]):
            raise ValueError(f"Native inputs or tokens changed for {n} images")
        torch.testing.assert_close(probe["logits"], ref["logits"], rtol=0, atol=0)
        diffs[n] = (probe["logits"] - ref["logits"]).abs().max().item()
    return dict(max_abs_diff=max(diffs.values()), by_images=diffs)


def wandb_identity(out, resume):
    path = out / "wandb_run_id.txt"
    if resume:
        if not path.exists() and isinstance(resume, Path) and resume.parent != out:
            with path.open("x") as stream:
                stream.write((resume.parent / path.name).read_text())
        run_id = path.read_text().strip()
        if not run_id or not run_id.isalnum():
            raise ValueError("Invalid W&B run ID")
        return run_id, "must"
    run_id = uuid.uuid4().hex
    with path.open("x") as stream:
        stream.write(run_id + "\n")
    return run_id, "never"


def train(args, device, rank, world):
    torch.manual_seed(args.seed)
    native_mode = getattr(args, "format_version", "legacy") in native.NATIVE_FORMATS
    if native_mode:
        args.max_pixels = args.eval_max_pixels = 2073600
        args.history_max_pixels = 589824
        if args.res_caps or args.state_receipts:
            raise ValueError("Native profile is locked")
        if args.data.is_dir():
            args.data = args.data / f"{args.stage}_manifest.jsonl"
        elif args.data.name in ("stage2_pool.jsonl", "stage3_pool.jsonl"):
            args.data = args.data.with_name(args.data.name.replace("_pool", "_manifest"))
    manifest = native_mode and args.data.name.endswith("_manifest.jsonl")
    smoke = getattr(args, "smoke", False)
    if smoke:
        if not native_mode or manifest or args.resume or args.steps != 2 or args.grad_accum != 1:
            raise ValueError("Use tools/recipe.py --smoke for a two-step integration test")
        candidates = read_rows(args.data)
        if args.stage == "stage3" and not args.slow_plan_handoff:
            candidates = (r for r in candidates if r.get("teacher"))
        elif args.slow_plan_handoff:
            candidates = (r for r in candidates if any(
                e.get("native_response_optional") for e in r.get("history", ())))
        rows = list(islice(candidates, 2 * world))
        if len(rows) != 2 * world:
            raise ValueError("Not enough integration samples")
    else:
        rows = manifest_rows(args.data, args.stage) if manifest else list(read_rows(args.data))
    balanced = args.stage == "stage2" and not native_mode
    indices = epoch_indices(rows, args.seed, balanced)
    batch = world * args.grad_accum
    if min(args.grad_accum, args.save_every, args.lr) <= 0:
        raise ValueError("Expected positive accumulation, save interval and learning rate")
    total = math.ceil(len(indices) / batch) if args.steps is None else args.steps
    if manifest and total * batch != len(indices):
        raise ValueError("Schedule must consume exactly one complete exposure manifest")
    if any(r.get("dry_run") for r in rows):
        raise ValueError("Cannot train on dry-run output")
    if not rows or total < 1:
        raise ValueError("Empty dataset or invalid schedule")
    val_data = getattr(args, "val_data", None)
    eval_every = int(getattr(args, "eval_every", 0) or 0)
    if manifest and val_data is None:
        val_data = args.data.with_name("dev.jsonl")
    if manifest and not eval_every:
        eval_every = args.save_every
    if smoke:
        candidates = read_rows(val_data)
        if args.collaboration:
            candidates = (r for r in candidates if r.get("grounding"))
        val_rows = list(islice(candidates, world))
    else:
        val_rows = list(read_rows(val_data)) if val_data else []
    grounding_path = getattr(args, "grounding_val_data", None)
    grounding_rows = list(read_rows(grounding_path)) if grounding_path else []
    if grounding_path and (not val_rows or not grounding_rows or eval_every <= 0 or any(
            not r.get("grounding") or r["action"]["kind"] not in ("click", "done") for r in grounding_rows)):
        raise ValueError("Grounding validation needs click/done rows, --val-data and positive --eval-every")
    eval_max_pixels = int(getattr(args, "eval_max_pixels", None) or max(parse_res_caps(args)))
    res_caps = parse_res_caps(args)
    lrs = resolve_lrs(args)
    warmup_ratio = float(getattr(args, "warmup_ratio", 0.05))
    warmup_steps = int(total * warmup_ratio)
    offset_l1_weight = float(getattr(args, "offset_l1_weight", 0.0) or 0.0)
    anchor_kl_weight = float(getattr(args, "anchor_kl_weight", 0.0) or 0.0)
    processor = load_processor(args.model_path)
    processor.state_receipts = getattr(args, "state_receipts", False)
    processor.history_max_pixels = getattr(args, "history_max_pixels", None)
    sharded = getattr(args, "fsdp2", False)
    agent = place_agent(build_agent(args), device, fsdp2=sharded,
                        reshard_after_forward=getattr(args, "reshard_after_forward", True))
    # Every sharded rank must enter the same number of decoding forwards.
    # Use identical validation rows including variable-length writer tails.
    eval_rank, eval_world = (0, 1) if sharded else (rank, world)
    skip_unboxed = getattr(args, "stage3_skip_unboxed_spatial", False)
    objective = Objective(agent, args.stage, offset_l1_weight, anchor_kl_weight,
                          stage3_skip_unboxed_spatial=skip_unboxed,
                          recovery_loss_weight=getattr(args, "recovery_loss_weight", 1.0))
    net = distributed_objective(objective, device) if world > 1 else objective
    params = [p for p in agent.parameters() if p.requires_grad]
    optim = build_optimizer(agent, lrs, fused=args.collaboration)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optim, lr_lambda=lambda s: lr_scale(s, total, warmup_steps, floor=0.05))
    model_config = Path(args.model_path) / "config.json"
    identity = sha(model_config.read_bytes()) if model_config.exists() else agent.config.backbone_type
    signature = dict(stage=args.stage, model=identity, total=total,
                     seed=args.seed, batch=batch, world=world, lr=args.lr, lrs=lrs, warmup_steps=warmup_steps,
                     res_caps=list(res_caps), data=sha(args.data.read_bytes()), pixels=args.max_pixels)
    if manifest:
        signature["pool"] = sha(args.data.with_name(f"{args.stage}_pool.jsonl").read_bytes())
    for key in ("state_receipts", "history_max_pixels"):
        if getattr(args, key, None):
            signature[key] = getattr(args, key)
    if manifest:
        signature["dev_sha256"] = sha(args.data.with_name("dev.jsonl").read_bytes())
    if val_data:
        signature.update(val_data=sha(val_data.read_bytes()), eval_max_pixels=eval_max_pixels)
    if native_mode:
        signature.update(format_version=args.format_version, fast_system_prompt_variant=args.system_prompt_variant,
                         native_system_prompt_variant=args.native_system_prompt_variant)
    if agent.config.fast_keep_last_think:
        signature.update(fast_keep_last_think=True, fast_think_max_tokens=agent.config.fast_think_max_tokens)
    if agent.config.slow_plan_handoff:
        signature["slow_plan_handoff"] = True
    if grounding_rows:
        signature.update(grounding_val=sha(grounding_path.read_bytes()))
    for key in ("drag_end_condition", "variable_browser_scroll", "fast_state_feedback"):
        if getattr(agent.config, key) != getattr(UnifiedConfig, key):
            signature[key] = getattr(agent.config, key)
    for flag in ("prefix_bidir", "lora_all_full_attn"):
        if getattr(agent.config, flag):
            signature[flag] = True
    if offset_l1_weight > 0:
        signature["offset_l1"] = offset_l1_weight
    if anchor_kl_weight > 0:
        signature["anchor_kl"] = anchor_kl_weight
    if getattr(args, "mixed_history_dropout", False):
        signature["mixed_history_dropout"] = True
    if objective.recovery_loss_weight != 1.0:
        signature["recovery_loss_weight"] = objective.recovery_loss_weight
    if skip_unboxed:
        signature["stage3_skip_unboxed_spatial"] = True
    start = 0
    best_score = -1.0
    baseline = None
    if args.resume:
        state = agent.load_training_state(args.resume)
        saved_sig = dict(state["signature"])
        cur_sig = dict(signature)
        # Allow a different number of workers when global batch and all hyperparams match.
        saved_sig.pop("world", None)
        cur_sig.pop("world", None)
        if saved_sig != cur_sig:
            raise ValueError(f"Resume configuration or data mismatch: {saved_sig} != {cur_sig}")
        optim.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        start = state["step"]
        baseline = state.get("grounding_baseline")
        if native_mode and val_rows and baseline is None:
            raise ValueError("Missing step-zero grounding baseline")
        del state
        best_meta = args.output_dir / "best" / "training.pt"
        if best_meta.is_file():
            try:
                bm = torch.load(best_meta, map_location="cpu", weights_only=True)
                best_score = selection_score(bm["val"], bm["grounding_val"] if grounding_rows else None, baseline)
            except Exception:
                if grounding_rows:
                    raise  # Never silently reset a composite best on resume.
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    check_here = args.check_native and (rank == 0 or sharded)
    retry = getattr(args, "restart_before_save", False)
    if retry and (args.resume or (out / "latest.json").exists()):
        raise ValueError("Cannot restart a saved stage from step zero")
    if check_here:
        probes = native_reference(out, args.resume or (out / "step-0" if retry else None),
                                  agent, processor, device, rank)
    wb = None
    wandb_project = getattr(args, "wandb_project", None)
    if rank == 0 and wandb_project:
        import wandb
        run_id, resume_mode = wandb_identity(out, args.resume or (retry and (out / "wandb_run_id.txt").exists()))
        wb = wandb.init(id=run_id,
            settings=wandb.Settings(x_disable_meta=True, x_disable_stats=True, x_disable_machine_info=True,
                                    disable_code=True, disable_git=True, console="off"),
            project=wandb_project,
            name=getattr(args, "wandb_run_name", None) or f"{args.stage}-{out.name}",
            config=dict(signature, grad_accum=args.grad_accum, data_rows=len(rows),
                        trainable_params=sum(p.numel() for p in params)),
            resume=resume_mode,
        )
        if wb.url:
            (out / "wandb_url.txt").write_text(wb.url + "\n")
    if native_mode and val_rows and start == 0:
        initial_rows = [r for r in val_rows if r.get("grounding")] if args.collaboration else val_rows
        if args.collaboration and len(initial_rows) != (world if smoke else 974):
            raise ValueError("Wrong grounding validation set")
        initial = dict(step=0, val=evaluate_val(agent, objective, initial_rows, processor,
                                                eval_max_pixels, device, eval_rank, eval_world))
        if grounding_rows:
            initial["grounding_val"] = evaluate_grounding(
                agent, grounding_rows, processor, eval_max_pixels, device, eval_rank, eval_world)
        baseline = grounding_metrics(initial["val"], initial.get("grounding_val"))
        if manifest and (len(baseline) != 3 or "val_strict_acc" not in initial["val"]):
            raise ValueError("Clean dev must cover actions, grounding positives and refusals")
        initial["grounding_baseline"] = baseline
        if rank == 0:
            with (out / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(initial) + "\n")
            print(json.dumps(initial), flush=True)
            if wb is not None:
                wb.log(initial, step=0)
    stop_after = int(getattr(args, "stop_after", None) or total)
    stop_after = min(stop_after, total)
    prefetch_workers = int(getattr(args, "prefetch_workers", 2) or 0)
    prefetch_size = max(1, int(getattr(args, "prefetch_size", 8) or 8))

    def validate_step(record):
        nonlocal best_score
        number = record["step"]
        val_stats = evaluate_val(agent, objective, val_rows, processor, eval_max_pixels, device, eval_rank, eval_world)
        record["val"] = val_stats
        if grounding_rows:
            record["grounding_val"] = evaluate_grounding(
                agent, grounding_rows, processor, eval_max_pixels, device, eval_rank, eval_world)
        score_val = selection_score(val_stats, record.get("grounding_val"), baseline)
        if native_mode:
            record["grounding_gate_passed"] = score_val >= 0
        if grounding_rows or native_mode:
            record["selection_score"] = score_val
        if rank == 0:
            if score_val > best_score:
                best_score = score_val
                best_tmp = out / f"best-step-{number}"
                best_state = dict(step=number, signature=signature, val=val_stats,
                                  grounding_baseline=baseline, selection_score=score_val)
                if grounding_rows:
                    best_state.update(grounding_val=record["grounding_val"], selection_score=score_val)
                if best_tmp.exists():
                    # A crash can leave a complete best candidate without its
                    # symlink. Compare the immutable update, not BF16 val loss.
                    saved = agent.load_training_state(best_tmp)
                    step_dir = out / f"step-{number}"
                    if (saved.get("step") != number or saved.get("signature") != signature
                            or not filecmp.cmp(best_tmp / "delta.safetensors",
                                               step_dir / "delta.safetensors", shallow=False)):
                        raise FileExistsError(best_tmp)
                else:
                    agent.save_checkpoint(best_tmp, best_state)
                best_dst = out / "best"
                link = out / f".best-link-{number}"
                if not link.is_symlink():
                    link.symlink_to(best_tmp.name, target_is_directory=True)
                elif link.resolve() != best_tmp.resolve():
                    raise FileExistsError(link)
                link.replace(best_dst)
        if world > 1:
            dist.barrier()

    # Recovery after saving step-N but before completing validation. No
    # optimizer update may be repeated, even at the final step of a stage.
    if start and val_rows and eval_every and (out / "latest.json").is_file():
        previous = json.loads((out / "latest.json").read_text())
        if (previous["step"] == start and "val" not in previous
                and (start % eval_every == 0 or start == stop_after)):
            validate_step(previous)
            if rank == 0:
                dump(out / "latest.json", previous)

    slot_order = range(total * batch)
    if args.collaboration:
        # Each random block retains all 64 rows. Scatter similar-length turns in a
        # snake across ranks, keeping the original exposure index for history dropout.
        sizes = dict((x[0],x[1]) for x in map(json.loads, (args.data.parent/"compile.jsonl").open()))
        if smoke:
            sizes = {r["id"]: sizes[r["id"]] for r in rows}
        assert total*batch == len(rows) == len(sizes) == len(indices) == (2 * world if smoke else 9600)
        slot_order=[]
        for b in range(0,len(indices),batch):
            slots=sorted(range(b,b+batch),key=lambda i:sizes[rows[indices[i]]["id"]],reverse=True)
            for offset in range(0,batch,world):
                chunk=slots[offset:offset+world]
                slot_order.extend(chunk if (offset//world)%2==0 else chunk[::-1])
        assert sorted(slot_order)==list(range(len(indices)))
    def _schedule_items():
        ep = 0
        idx_list = indices
        for st in range(start, stop_after):
            for mc in range(args.grad_accum):
                gidx = slot_order[st * batch + mc * world + rank]
                cur, pos = divmod(gidx, len(idx_list))
                if cur != ep:
                    ep = cur
                    idx_list = epoch_indices(rows, args.seed + ep, balanced)
                row = rows[idx_list[pos]]
                if getattr(args, "mixed_history_dropout", False):
                    row = mixed_history(row, agent.config.max_images, args.seed, gidx)
                yield row, res_caps[gidx % len(res_caps)]

    item_iter = _schedule_items()
    pool = ThreadPoolExecutor(max_workers=prefetch_workers) if prefetch_workers > 0 else None
    pending = deque()
    try:
        if pool is not None:
            for _ in range(prefetch_size):
                try:
                    r_next, c_next = next(item_iter)
                except StopIteration:
                    break
                pending.append((r_next, pool.submit(compile_row_cpu, r_next, processor, agent.config, c_next)))
        for step in range(start, stop_after):
            optim.zero_grad(set_to_none=True)
            metrics = torch.zeros((), device=device)
            for micro in range(args.grad_accum):
                if pool is not None:
                    row, fut = pending.popleft()
                    try:
                        r_next, c_next = next(item_iter)
                    except StopIteration:
                        pass
                    else:
                        pending.append((r_next, pool.submit(compile_row_cpu, r_next, processor, agent.config, c_next)))
                    prompt = fut.result().to(device)
                else:
                    row, cap = next(item_iter)
                    prompt = compile_row(row, processor, agent.config, cap, device)
                boundary = None
                # GT-only anchors still run the complete supervised objective.
                if args.stage == "stage3" and row.get("teacher") is not None:
                    teacher = row["teacher"]
                    if teacher.get("verified") is not True or row.get("dry_run"):
                        raise ValueError("Stage 3 needs verified live teachers")
                    tp = (verified_teacher_prompt(prompt, processor.tokenizer, teacher, row=row,
                                                  processor=processor, config=agent.config) if native_mode
                          else teacher_prompt(prompt, processor.tokenizer, teacher["cot"]))
                    if tp is None and teacher.get("verification") == native.TEACHER_VERIFICATION:
                        raise ValueError(f"Stage 3 native teacher boundary mismatch for {row['id']}")
                    if tp is not None:
                        boundary = extract_teacher_boundary_state(agent, tp)
                if sharded and args.stage == "stage3" and boundary is None:
                    # Match the teacher's per-layer gathers on ranks with GT-only
                    # rows. This short pass contributes neither labels nor gradients.
                    with torch.no_grad(), agent._causal_base():
                        agent.base.model.language_model(input_ids=prompt.input_ids[:, :8], use_cache=False)
                sync = world == 1 or micro+1 == args.grad_accum
                with nullcontext() if sync else net.no_sync(), validation_attention(agent):
                    loss = net(prompt, processor.tokenizer, row, boundary) / args.grad_accum
                    loss.backward()
                    metrics += loss.detach()
            norm = nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            group_lrs = {g["kind"]: g["lr"] for g in optim.param_groups}
            optim.step()
            schedule.step()
            if world > 1:
                dist.all_reduce(metrics)
            record = dict(step=step+1, lr=group_lrs.get("head", next(iter(group_lrs.values()))),
                          lrs=group_lrs, loss=metrics.item()/world, grad_norm=norm.item())
            # Save periodic checkpoint BEFORE running validation so val can never risk losing training progress.
            if rank == 0 and ((step+1) % args.save_every == 0 or step+1 == stop_after):
                ckpt_dst = out / f"step-{step+1}"
                agent.save_checkpoint(ckpt_dst, dict(step=step+1, signature=signature,
                                      grounding_baseline=baseline, optimizer=optim.state_dict(), scheduler=schedule.state_dict()))
                # A validation OOM must not strand an immutable optimizer checkpoint.
                dump(out / "latest.json", record)
            if world > 1 and ((step+1) % args.save_every == 0 or step+1 == stop_after):
                dist.barrier()
            if val_rows and eval_every > 0 and ((step + 1) % eval_every == 0 or step + 1 == stop_after):
                validate_step(record)
            if rank == 0:
                with (out / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(record, ensure_ascii=False) + "\n")
                if wb is not None:
                    log_dict = {"train/loss": record["loss"], "train/grad_norm": record["grad_norm"],
                                "train/step": step + 1}
                    for k, v in group_lrs.items():
                        log_dict[f"lr/{k}"] = v
                    if "val" in record:
                        for k, v in record["val"].items():
                            log_dict[f"val/{k}"] = v
                    if "grounding_val" in record:
                        log_dict.update({f"grounding_val/{k}": v for k, v in record["grounding_val"].items()})
                        log_dict["val/selection_score"] = record["selection_score"]
                    wb.log(log_dict, step=step + 1)
                print(json.dumps(record), flush=True)
                if (step+1) % args.save_every == 0 or step+1 == stop_after:
                    dump(out / "latest.json", record)
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
    if check_here:
        report = compare_native(probes, native_probes(agent, processor, device))
        if rank == 0:
            dump(out / "native_check.json", report)
    if world > 1:
        dist.barrier()
    if wb is not None:
        wb.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format-version", choices=("legacy", *native.NATIVE_FORMATS), default="legacy")
    p.add_argument("--system-prompt-variant", choices=("full", "compact"), default="compact")
    p.add_argument("--native-system-prompt-variant", choices=("full", "compact"), default="full")
    p.add_argument("--action-version", choices=(3, 4), type=int, default=3)
    p.add_argument("--drag-end-condition", choices=("legacy", "start_conditioned"), default="legacy")
    p.add_argument("--variable-browser-scroll", action="store_true")
    add_handoff_options(p)
    p.add_argument("--fast-state-feedback", action="store_true")
    p.add_argument("--model-path", required=True)
    p.add_argument("--collaboration", action="store_true", help="Stage 4 final pass, length-balanced batches and fused optimizer")
    p.add_argument("--stage", choices=["stage1","stage2","stage3"], required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--init", type=Path)
    group.add_argument("--resume", type=Path)
    p.add_argument("--prefix-bidir", action="store_true")
    p.add_argument("--lora-all-full-attn", action="store_true")
    p.add_argument("--lora-start-layer", type=int)
    p.add_argument("--lora-rank", type=int)
    p.add_argument("--lora-alpha", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--router-lr", type=float)
    p.add_argument("--route-lr", type=float)
    p.add_argument("--head-lr", type=float)
    p.add_argument("--slot-lr", type=float)
    p.add_argument("--adapter-lr", type=float)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--offset-l1-weight", type=float, default=None)
    p.add_argument("--anchor-kl-weight", type=float, default=None)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--val-data", type=Path)
    p.add_argument("--grounding-val-data", type=Path, default=None,
                   help="Optional separate held-out click/refusal set for the grounding gate")
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--eval-max-pixels", type=int)
    p.add_argument("--state-receipts", action="store_true")
    p.add_argument("--history-max-pixels", type=int)
    p.add_argument("--max-images", type=int, choices=range(1, 11))
    p.add_argument("--far-history-max-pixels", type=int)
    p.add_argument("--recent-history-frames", type=int, choices=range(10), help="Default 2, inherited on resume")
    p.add_argument("--mixed-history-dropout", action="store_true", help="Sample a uniform 1..N visual window per exposure")
    p.add_argument("--recovery-loss-weight", type=float, default=1.0)
    p.add_argument("--max-pixels", type=int, default=1572864)
    p.add_argument("--res-caps", type=str, help="Comma-separated multi-res max_pixels caps, e.g. 2097152,4194304")
    p.add_argument("--attention", default="sdpa")
    p.add_argument("--prefetch-workers", type=int, default=2)
    p.add_argument("--prefetch-size", type=int, default=8)
    p.add_argument("--cpu-ngram-offload", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fsdp2", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--reshard-after-forward", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gradient-checkpointing", "--checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--stage3-skip-unboxed-spatial", action="store_true")
    p.add_argument("--check-native", action="store_true")
    p.add_argument("--restart-before-save", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--wandb-project", type=str)
    p.add_argument("--wandb-run-name", type=str)
    args = p.parse_args()
    validate_handoff(p, args)
    if (args.max_images or args.far_history_max_pixels is not None or args.recent_history_frames is not None
            or args.mixed_history_dropout) and args.format_version not in native.NATIVE_FORMATS:
        p.error("Visual history options require a native protocol")
    if args.offset_l1_weight is None:
        args.offset_l1_weight = 1. if args.format_version in native.NATIVE_FORMATS else 0.
    if args.anchor_kl_weight is None:
        args.anchor_kl_weight = .25 if args.format_version in native.NATIVE_FORMATS else 0.
    if (args.variable_browser_scroll or args.fast_state_feedback) and args.format_version not in native.NATIVE_FORMATS:
        p.error("Fast browser options require a native protocol")
    if args.format_version == "legacy" and args.action_version != 3:
        p.error("v4 requires a native protocol")
    if args.stage == "stage1" and (args.prefix_bidir or args.lora_all_full_attn):
        p.error("--prefix-bidir and --lora-all-full-attn require stage2 or stage3")
    if not args.resume and (args.init is not None) != (args.stage != "stage1"):
        p.error("Use --init only and always for Stage 2/3 transitions")
    local = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if not 1 <= world <= 8:
        p.error("Expected 1-8 processes")
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type=="cuda" else "gloo")
    try:
        guard = nullcontext()
        if args.format_version == native.AGENT_VENUS and device.type == "cuda":
            from skycua.qwen4_moe_backbone import stable_gdn_reductions
            guard = stable_gdn_reductions()
        with guard:
            train(args, device, int(os.environ.get("RANK", 0)), world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
