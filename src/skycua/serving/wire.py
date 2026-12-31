"""V1 wire format. Paths are resolved only by the caller, never by the server."""

from __future__ import annotations

import base64
import hashlib
import io
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import get_args

from PIL import Image

from .images import PixelCache
from .types import (
    ActRequest,
    HistoryItem,
    InferenceMode,
    ObservationFrame,
    RoutingState,
    action_plan_from_dict,
)

MODES = get_args(InferenceMode)
DOMAINS = ("grounding", "desktop", "browser", "mobile")


def materialize(frame):
    if frame.path is None:
        return frame
    if frame.data is not None:
        raise ValueError("Specify one of path or data")
    return replace(frame, data=Path(frame.path).read_bytes(), path=None)


def _check_frame(frame):
    w, h = frame.width, frame.height
    if (
        type(w) is not int
        or type(h) is not int
        or min(w, h) < 1
        or w * h > 16777216
        or frame.channels != 3
        or frame.dtype != "uint8"
    ):
        raise ValueError("Expected positive dimensions and uint8 RGB (at most 16 MP)")
    data = frame.data
    if not isinstance(data, bytes) or not data:
        raise ValueError("Missing image bytes")
    if frame.encoding == "rgb":
        stride = 3 * w if frame.stride is None else frame.stride
        if type(stride) is not int or stride < 3 * w or len(data) != h * stride:
            raise ValueError("Invalid RGB stride or byte length")
        return
    if frame.encoding not in ("png", "jpeg") or frame.stride is not None:
        raise ValueError("Expected png, jpeg or rgb")
    if frame.encoding == "png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG signature")
    if frame.encoding == "jpeg" and not data.startswith(b"\xff\xd8"):
        raise ValueError("Invalid JPEG signature")


_DECODED = PixelCache(96, 768 << 20)


def decode_frame(frame: ObservationFrame, *, _history=False) -> Image.Image:
    frame = materialize(frame)
    _check_frame(frame)
    w, h, data = frame.width, frame.height, frame.data
    if frame.encoding == "rgb":
        return Image.frombytes("RGB", (w, h), data, "raw", "RGB", frame.stride or w * 3)
    key = (frame.encoding, w, h, hashlib.sha256(data).digest())
    return _DECODED.get(key, lambda: _decode_image(frame.encoding, w, h, data), read_only=_history)


def _decode_image(encoding, w, h, data):
    try:
        with Image.open(io.BytesIO(data), formats=[encoding.upper()]) as image:
            if image.size != (w, h):
                raise ValueError("Image dimensions disagree with metadata")
            if image.mode == "RGB":
                image.load()
                return image._new(image.im)
            return image.convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid encoded image") from exc


def validate(request):
    def count(n):
        return type(n) is int and n >= 0

    if (
        type(request.return_token_ids) is not bool
        or type(request.version) is not int
        or request.version != 1
        or request.mode not in MODES
        or request.domain not in DOMAINS
        or not all(
            isinstance(s, str)
            for s in (request.task, request.episode_id, request.request_id, request.profile)
        )
        or not request.task.strip()
        or not count(request.step)
        or not isinstance(request.context, dict)
        or request.max_new_tokens is not None
        and (not count(request.max_new_tokens) or not 1 <= request.max_new_tokens <= 16384)
    ):
        raise ValueError("Invalid v1 task, domain, mode, IDs, step, context or token limit")
    context = request.context
    sampling = context.get("sampling", {})
    if (not isinstance(sampling, dict)
            or any(type(sampling[k]) not in (float, int) or not math.isfinite(sampling[k])
                   for k in ("temperature", "top_p") if k in sampling)
            or sampling.get("temperature", 0) < 0 or not 0 < sampling.get("top_p", 1) <= 1
            or type(sampling.get("top_k", 0)) is not int or sampling.get("top_k", 0) < -1
            or type(sampling.get("seed", 0)) is not int or not 0 <= sampling.get("seed", 0) < 2**63):
        raise ValueError("Invalid sampling options")
    if any(type(context.get(k, False)) is not bool for k in ("preserve_thinking", "slow_plan_handoff", "screen_unchanged")):
        raise ValueError("Invalid thinking or observation flag")
    for key in ("variant", "system_prompt_variant", "fast_system_prompt_variant", "native_system_prompt_variant"):
        if key in context and context[key] not in ("compact", "full"):
            raise ValueError("Invalid prompt variant")
    if "expected_prompt_ids" in context:
        ids = context["expected_prompt_ids"]
        if not isinstance(ids, (list, tuple)) or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("Invalid expected_prompt_ids")
    profile = context.get("visual_profile", {})
    if (
        not isinstance(profile, dict)
        or not profile.keys() <= {"min_pixels", "max_pixels", "max_images", "fast_max_images", "history_max_pixels",
                                  "recent_history_frames", "far_history_max_pixels"}
        or any(type(v) is not int or not (0 <= v <= 9 if k == "recent_history_frames" else 0 < v <= 4194304)
               for k, v in profile.items())
    ):
        raise ValueError("Invalid visual profile")
    if max(profile.get("max_images", 1), profile.get("fast_max_images", 1)) > 10:
        raise ValueError("At most ten images are supported")
    if (
        not isinstance(context.get("notes", []), (tuple, list))
        or not all(isinstance(x, str) for x in context.get("notes", ()))
        or any(
            context.get(k) is not None and not isinstance(context[k], str)
            for k in ("episode_date", "feedback", "instruction_mode")
        )
    ):
        raise ValueError("Invalid text context")
    if request.capabilities is not None and not all(isinstance(c, str) for c in request.capabilities):
        raise ValueError("Invalid capabilities")
    for name, value in asdict(request.routing).items():
        valid = type(value) is bool if name in ("stall_detected", "verify_before_finish") else count(value)
        if not valid:
            raise ValueError(f"Invalid routing.{name}")
    if request.routing.max_slow_steps_per_ep and request.mode.startswith("native_"):
        raise ValueError("A dual slow-step cap cannot be enforced on a native-only request")
    if len(request.history_frames) > 9 or len(request.history_frames) > len(request.history):
        raise ValueError("Expected up to nine prior screenshots aligned to history")
    for event in request.history:
        if (
            not count(event.step)
            or event.accepted_route not in ("fast", "native")
            or not all(
                v is None or isinstance(v, str)
                for v in (event.native_response, event.feedback, event.frame_ref)
            )
        ):
            raise ValueError("Invalid history item")


def encode_request(request, multipart):
    parts = {}

    def encode(frame, name):
        meta = asdict(materialize(frame))
        data = meta.pop("data")
        meta.pop("path")
        if multipart:
            meta["image"] = name
            parts[name] = (name, data, "application/octet-stream")
        else:
            meta["data"] = base64.b64encode(data).decode("ascii")
        return meta

    body = asdict(request)
    if request.routing.max_slow_steps_per_ep == 0:
        body["routing"].pop("max_slow_steps_per_ep")  # legacy v1 servers
    if request.return_token_ids is False:
        body.pop("return_token_ids")
    body["observation"] = encode(request.observation, "current")
    body["history_frames"] = [encode(f, f"history_{i}") for i, f in enumerate(request.history_frames)]
    return body, parts


def decode_request(body, parts=None):
    def frame(meta):
        meta = dict(meta)
        if meta.pop("path", None) is not None:
            raise ValueError("Remote paths are forbidden")
        if parts is None:
            data = base64.b64decode(meta.pop("data"), validate=True)
        else:
            data = parts.pop(meta.pop("image"))
        observation = ObservationFrame(data=data, **meta)
        _check_frame(observation)
        return observation

    def event(item):
        plan = action_plan_from_dict(item["plan"])
        if plan.coordinate_protocol != "normalized_0_1":
            raise ValueError("History must use normalized coordinates")
        for action in plan.actions:
            for point in (action.point, action.end_point):
                if point and not all(0 <= x <= 1 for x in point):
                    raise ValueError("Invalid history point")
            if not all(isinstance(k, str) for k in action.keys):
                raise ValueError("Invalid history keys")
        return HistoryItem(**{**item, "plan": plan})

    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object")
    body = dict(body)
    body["observation"] = frame(body["observation"])
    body["history_frames"] = tuple(map(frame, body.get("history_frames", ())))
    body["history"] = tuple(map(event, body.get("history", ())))
    body["routing"] = RoutingState(**body.get("routing", {}))
    if body.get("capabilities") is not None:
        if not isinstance(body["capabilities"], list):
            raise ValueError("Expected an array of capabilities")
        body["capabilities"] = tuple(body["capabilities"])
    if parts:
        raise ValueError("Unreferenced image parts")
    request = ActRequest(**body)
    validate(request)
    return request
