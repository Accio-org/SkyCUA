"""Compile one unpadded request with chronological screenshots. Slots never enter the tokenizer."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image
from torch import Tensor

from .benchmarks import DEFAULT_VENUS2_USER_PROMPT

BASE_MODEL = "models/UI-Venus-2-9B"
ORDERS = ("instruction_first", "image_first")
MODES = ("fast", "native_no_think", "native_think")
LATENT_COUNTS = (0, 4, 8, 16, 32)
NATIVE_SUFFIX = (248045, 74455, 198, 248068, 271, 248069, 271)
THINK_SUFFIX = (*NATIVE_SUFFIX[:4], 198)
RESERVED_CONTROL = ("<|", "<think>", "</think>", "<tool_call>", "</tool_call>",
                    "<tool_response>", "</tool_response>")


NON_PRECISION = frozenset(("scroll", "key", "hotkey", "wait", "done", "navigate_back",
                           "navigate_home", "open_app"))


def state_receipt(before, after):
    return "[screen_unchanged]" if before == after else "[page_changed]"


def format_history(history, receipts=(), enabled=False):
    """Right-align observed transitions. Never infer outcomes for unseen frames."""
    result = list(history)
    if enabled:
        for i, receipt in enumerate(reversed(receipts), 1):
            if i > len(result):
                break
            if receipt not in ("[screen_unchanged]", "[page_changed]"):
                raise ValueError("Unknown state receipt")
            result[-i] += " -> " + receipt
    return "\n".join(result)


def row_history(row, enabled):
    hashes = row.get("image_sha256s") or []
    receipts = row.get("receipts")
    if receipts is None:
        receipts = [state_receipt(a, b) for a, b in zip(hashes, hashes[1:])]
    return format_history(row["history"], receipts, enabled)


def cap_history(images, cap, max_pixels, min_pixels, *, cache=None):
    """Fit context to the Qwen merged patch grid, avoiding resize-rounding overshoot."""
    if cap is None:
        return images
    limit = min(cap, max_pixels)
    if limit < max(1024, min_pixels):
        raise ValueError("History cap below processor minimum")
    result = []
    for image in images[:-1]:
        w, h = image.size
        scale = min(1., (limit / (w*h)) ** .5)
        width, height = max(1, int(w*scale/32)), max(1, int(h*scale/32))
        width = min(width, limit//1024)
        height = min(height, limit//1024//width)
        if w*h > limit or round(w/32)*round(h/32)*1024 > limit:
            size = (width*32, height*32)
            image = (image.resize(size, Image.Resampling.LANCZOS) if cache is None
                     else cache.resize(image, size))
        result.append(image)
    return [*result, images[-1]]


def browser_history_action(command: str, receipt=None) -> str:
    """Quote reserved delimiters in generated JSON text only for the next prompt."""
    # Never change the browser command, the sampled writer IDs, or the task.
    for marker in RESERVED_CONTROL:
        command = command.replace(marker, r"\u003c" + marker[1:])
    return format_history([f"<action>{command}</action>"], [receipt], receipt is not None)


@dataclass(frozen=True)
class CompiledPrompt:
    input_ids: Tensor
    attention_mask: Tensor
    mm_token_type_ids: Tensor
    pixel_values: Tensor
    image_grid_thw: Tensor
    image_positions: Tensor
    slot_positions: Tensor  # active latent indices followed by action index
    grid_hw: tuple[int, int]
    closing_think_pos: int | None
    action_pos: int | None
    mode: str
    order: str
    plan_event_index: int | None = field(default=None, kw_only=True)
    plan_visible: bool = field(default=False, kw_only=True)
    retained_plan_tokens: int = field(default=0, kw_only=True)
    writer_prefix_length: int = field(default=0, kw_only=True)

    def to(self, device: torch.device | str) -> CompiledPrompt:
        return replace(self, **{
            f.name: x.to(device, non_blocking=True)
            for f in fields(self) if isinstance(x := getattr(self, f.name), Tensor)
        })


def load_processor(model_path: str = BASE_MODEL) -> Any:
    from transformers import AutoProcessor

    local_qwen4 = (Path(model_path) / "processing_qwen4.py").is_file()
    return AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=local_qwen4)


def is_qwen4(processor):
    return type(processor).__name__ == "Qwen4VLProcessor"


def assistant_suffix(processor, thinking):
    if is_qwen4(processor):
        return THINK_SUFFIX[:-1] if thinking else (*THINK_SUFFIX[:-1], 248069)
    return THINK_SUFFIX if thinking else NATIVE_SUFFIX


def compile_prompt(
    processor: Any, image: Image.Image, instruction: str, *,
    order: str = "instruction_first", mode: str = "fast", num_latent_slots: int = 4,
    min_pixels: int = 3136, max_pixels: int = 4_194_304,
    allow_empty_instruction: bool = False, user_template: str = DEFAULT_VENUS2_USER_PROMPT,
) -> CompiledPrompt:
    return compile_multi_image_prompt(
        processor, [image], instruction, order=order, mode=mode, num_latent_slots=num_latent_slots,
        min_pixels=min_pixels, max_pixels=max_pixels, allow_empty_instruction=allow_empty_instruction,
        user_template=user_template,
    )


def compile_multi_image_prompt(
    processor: Any, images: Sequence[Image.Image], instruction: str, *,
    order: str = "instruction_first", mode: str = "fast", num_latent_slots: int = 4,
    min_pixels: int = 3136, max_pixels: int = 4_194_304,
    allow_empty_instruction: bool = False, user_template: str = DEFAULT_VENUS2_USER_PROMPT,
    history_max_pixels: int | None = None, system_prompt: str | None = None,
    far_history_max_pixels: int | None = None, recent_history_frames: int | None = None,
) -> CompiledPrompt:
    """Encode chronological context, retaining only the current grid for action heads."""
    limit = 3 if far_history_max_pixels is None else 10
    if not 1 <= len(images) <= limit:
        raise ValueError(f"Expected one to {limit} screenshots")
    if order not in ORDERS or mode not in MODES or num_latent_slots not in LATENT_COUNTS:
        raise ValueError(f"Invalid protocol: {order=} {mode=} {num_latent_slots=}")
    if not 0 < min_pixels <= max_pixels:
        raise ValueError("Invalid pixel limits")
    if (not allow_empty_instruction and not instruction.strip()) or any(
            t in instruction for t in RESERVED_CONTROL):
        raise ValueError("Empty instruction or reserved control token")
    text = user_template.format(instruction=instruction.removesuffix(".") if user_template == DEFAULT_VENUS2_USER_PROMPT else instruction)
    content = [{"type": "image"} for _ in images]
    content.insert(0 if order == "instruction_first" else len(images), {"type": "text", "text": text})
    if far_history_max_pixels is not None:
        recent = 2 if recent_history_frames is None else recent_history_frames
        count = max(0, len(images) - 1 - recent)
        older = cap_history([*images[:count], images[-1]], far_history_max_pixels, max_pixels, min_pixels)
        images = older[:-1] + cap_history(images[count:], history_max_pixels, max_pixels, min_pixels)
    else:
        images = cap_history(images, history_max_pixels, max_pixels, min_pixels)
    messages = [{"role": "user", "content": content}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    return _compile_messages(processor, messages, images, mode, num_latent_slots, order,
                             min_pixels, max_pixels)


def _compile_messages(processor, messages, images, mode, num_latent_slots, order,
                      min_pixels, max_pixels, *, tools=None):
    qwen4 = is_qwen4(processor)
    rendered = processor.apply_chat_template(
        messages, tokenize=qwen4, **({"tools": tools} if tools else {}),
        add_generation_prompt=True, enable_thinking=mode == "native_think", **({} if qwen4 else {"add_vision_id": False}),
    )
    batch = processor(
        **({"input_ids": rendered} if qwen4 else {"text": [rendered]}),
        images=[image if image.mode == "RGB" else image.convert("RGB") for image in images],
        size={"shortest_edge": min_pixels, "longest_edge": max_pixels},
        add_special_tokens=False, truncation=False, return_tensors="pt",
        return_mm_token_type_ids=True,
    )
    ids = batch["input_ids"]
    grid = batch["image_grid_thw"]
    if ids.ndim != 2 or ids.shape[0] != 1 or grid.shape != (len(images), 3):
        raise ValueError("Expected one request with one grid per image")
    suffix = assistant_suffix(processor, mode == "native_think")
    tokens = ids[0].tolist()
    if tuple(tokens[-len(suffix):]) != suffix:
        raise ValueError(f"Unexpected assistant suffix {tokens[-len(suffix):]}")
    mm = ids.eq(248056)
    if not torch.equal(batch["mm_token_type_ids"], mm.long()) or not batch["attention_mask"].eq(1).all():
        raise ValueError("Image type mismatch or padding")
    positions = mm[0].nonzero().flatten()
    if any(tokens.count(marker) != len(images) for marker in (248053, 248054)):
        raise ValueError("Wrong number of vision boundaries")
    offset = 0
    for t, gh, gw in grid.tolist():
        if t != 1 or min(gh, gw) < 2 or gh % 2 or gw % 2:
            raise ValueError(f"Invalid grid {grid}")
        rows, cols = gh // 2, gw // 2
        pos = positions[offset:offset + rows * cols]
        offset += rows * cols
        if (pos.numel() != rows * cols or not torch.all(pos.diff() == 1)
                or int(pos[0]) < 1 or int(pos[-1]) + 1 >= len(tokens) - len(suffix)
                or tokens[int(pos[0])-1] != 248053 or tokens[int(pos[-1])+1] != 248054):
            raise ValueError("Invalid image pad run or boundary")
    if offset != positions.numel():
        raise ValueError("Extra image tokens")
    slots: list[int] = []
    action = None
    if mode == "fast":
        if num_latent_slots:
            prefix = tokens[:-1] if qwen4 else tokens[:-3] + [198]
            slots = list(range(len(prefix), len(prefix) + num_latent_slots))
            tokens = prefix + [198] * num_latent_slots + ([248069] if qwen4 else [198, 248069, 271])
        action = len(tokens)
        slots.append(action)
        tokens.append(198)
    close = None if mode == "native_think" else len(tokens) - (1 if qwen4 else 2) - int(mode == "fast")
    if close is not None and tokens[close] != 248069:
        raise ValueError("Invalid think boundary")
    ids = torch.tensor([tokens], dtype=torch.long)
    return CompiledPrompt(
        ids, torch.ones_like(ids), ids.eq(248056).long(), batch["pixel_values"], grid,
        pos, torch.tensor(slots, dtype=torch.long), (rows, cols), close, action, mode, order,
    )


def repeated_action(history, current):
    """AA or ABAB, including the proposed action."""
    return bool(history and (current == history[-1] or (
        len(history) >= 3 and current == history[-2] and history[-1] == history[-3])))


def compile_venus2_native_prompt(*args, **kwargs):
    """Shared dispatch for supervised, rollout, replay, gate and evaluation inputs."""
    from .native_protocol import compile_venus2_native_prompt as compile_native
    return compile_native(*args, **kwargs)
