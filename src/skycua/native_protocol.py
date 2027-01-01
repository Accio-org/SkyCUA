"""Versioned UI-Venus-2 event projections. No clock, environment or policy state."""
from __future__ import annotations

import ast
import base64
from dataclasses import asdict, dataclass, field, replace
from datetime import date
import io
import json
import math
import re
from typing import Any, NamedTuple

from PIL import Image

from ._venus_prompts import FULL, compact
from .benchmarks import build_venus2_user_prompt
from .prompt_compiler import CompiledPrompt, _compile_messages, cap_history, is_qwen4, state_receipt
from .unified_actions import HOTKEYS, KEYS, OP_NAMES_V3, OP_NAMES_V4, UnifiedAction, desktop_key_action

# Only these fixed strings may enter a retry prompt. Never interpolate model text.
RETRY_FEEDBACK = {
    "truncated_output": "Previous output was truncated. Return one short, complete action.",
    "invalid_model_output": "Previous output was invalid. Return one correctly formatted action.",
    "unsupported_action": "Previous action was unsupported. Return one supported action.",
}

FORMAT_VERSION = "venus2_native_v1"
AGENT_VENUS = "agent_venus_v1"
QWEN38_TOOL = "qwen38_tool_v1"
XML_FORMATS = (AGENT_VENUS, QWEN38_TOOL)
NATIVE_FORMATS = (FORMAT_VERSION, *XML_FORMATS)
XML_PREFIXES = {k: f"<tool_call>\n<function={fn}>\n<parameter={arg}>\n"
                for k, fn, arg in (("type", "Type", "content"), ("open_app", "LaunchApp", "app"))}
XML_STOP = "\n</parameter>"
TEACHER_VERIFICATION = "native_step_action_boundary"
OFFICIAL_COMMIT = "6d5f8baf3d28868b3e32fefa9da501e99964a8c5"
WRITER_PREFIXES = {"type": 'Type(content="', "open_app": 'LaunchApp(app="'}
DOMAINS = (*FULL, "grounding")
PLAN_HANDOFF = (
    "\n\nInside <think>, diagnose current progress or the blocker and outline a concise, "
    "actionable 3–6 step plan. End with explicit next steps for the fast executor. "
    "Execute only Step 1 now using the required action or tool call."
)


PLAN_HANDOFF_V2 = (
    "\n\nExecute only the first operation now. End your thinking immediately before its closing tag "
    "with this four-line checklist, at most 24 tokens per line:\n"
    "Remaining: unmet requirements\nSubgoal: current objective\nNext: concrete next action\n"
    "Finish only when: observable proof for all requirements"
)
FINISH_VERIFICATION = (
    "\n\nVerify the proposed completion or infeasibility against the visible evidence for every "
    "requirement. Finish only if verified. Otherwise perform a concrete corrective action."
)


def slow_task(task, row, mode):
    """Bind per-decision instructions identically at sampling, remote compilation and replay."""
    if mode != "fast" and row.get("verify_terminal"):
        task += FINISH_VERIFICATION
    if mode == "native_think" and row.get("structured_plan_handoff"):
        task += PLAN_HANDOFF_V2
    return task


def handoff_options(config):
    return dict(fast_keep_last_think=getattr(config, "fast_keep_last_think", False) is True,
                fast_think_max_tokens=getattr(config, "fast_think_max_tokens", 384),
                slow_plan_handoff=getattr(config, "slow_plan_handoff", False) is True)


def truncate_thought(tokenizer, text, max_tokens=384, head_tokens=96):
    """Budget the separator and re-tokenization at both cut points, favoring the plan."""
    if type(max_tokens) is not int or max_tokens < 1 or type(head_tokens) is not int or head_tokens < 0:
        raise ValueError("Invalid thought budget")

    def encode(value):
        return tokenizer.encode(value, add_special_tokens=False)

    ids = encode(text)
    if len(ids) <= max_tokens:
        return text
    checklist = re.search(r"(?m)^Remaining:[^\n]*\nSubgoal:[^\n]*\nNext:[^\n]*\nFinish only when:[^\n]*\s*\Z", text)
    if checklist and len(encode(checklist.group())) <= max_tokens:
        return checklist.group()
    head = head_tokens if head_tokens < max_tokens else max_tokens // 4
    tail = max_tokens - head
    # Byte-level tokens can straddle a Unicode character. Drop partial characters
    # at the two cuts, never the final steps. Tiny budgets keep only a suffix.
    while tail:
        end = tokenizer.decode(ids[-tail:], skip_special_tokens=False,
                               clean_up_tokenization_spaces=False).lstrip("\ufffd")
        if head:
            start = tokenizer.decode(ids[:head], skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False).rstrip("\ufffd")
            candidate = start + "\n...\n" + end
        else:
            candidate = end
        over = len(encode(candidate)) - max_tokens
        if over <= 0:
            return candidate
        if head:
            head = max(0, head - over)
        else:
            tail = max(0, tail - over)
    return ""


def _last_plan(events, tokenizer, budget, *, xml=False):
    for i in reversed(range(len(events))):
        event = events[i]
        if event.accepted_route == "native" and event.native_response_optional:
            raw = event.native_response_optional.strip()
            if raw.count("</think>") != 1:
                continue
            try:
                # XML generation can start after an opener supplied by the template.
                thought = _extract_xml_thought(raw) if xml else _split_thinking(raw)[0]
            except ValueError:
                continue
            if thought:
                if tokenizer is None:
                    raise ValueError("Fast plan retention requires a tokenizer")
                return i, truncate_thought(tokenizer, thought, budget)
    return None, None


@dataclass(frozen=True)
class EpisodeEvent:
    observation_before: Any
    accepted_route: str
    native_response_optional: str | None
    canonical_action: NativeAction | UnifiedAction | str
    executed_operations: tuple = ()
    execution_feedback: str = ""
    observation_after: Any = None
    terminal_reason: str | None = None
    sampled_by: str | None = None

    def __post_init__(self):
        if self.accepted_route not in ("fast", "native"):
            raise ValueError("Invalid accepted route")
        if self.sampled_by is None:
            object.__setattr__(self, "sampled_by", self.accepted_route)


@dataclass(frozen=True)
class VisualProfile:
    min_pixels: int = 65536
    max_pixels: int = 2073600
    history_max_pixels: int | None = 589824
    add_vision_id: bool = False
    max_images: int = 3
    color: str = "RGB"
    history_resize: str = "lanczos-grid32"
    far_history_max_pixels: int | None = None
    recent_history_frames: int = 2

    def __post_init__(self):
        if (not 0 < self.min_pixels <= self.max_pixels or type(self.max_images) is not int or not 1 <= self.max_images <= 10
                or type(self.recent_history_frames) is not int or not 0 <= self.recent_history_frames <= 9
                or self.far_history_max_pixels is not None and (
                    type(self.far_history_max_pixels) is not int or self.history_max_pixels is None
                    or not max(1024, self.min_pixels) <= self.far_history_max_pixels <= self.history_max_pixels)
                or self.add_vision_id or self.color != "RGB" or self.history_resize != "lanczos-grid32"):
            raise ValueError("Invalid visual profile")


def checkpoint_profile(config):
    values = config if isinstance(config, dict) else vars(config)
    return VisualProfile(max_images=values.get("max_images", 3),
                         far_history_max_pixels=values.get("far_history_max_pixels"),
                         recent_history_frames=values.get("recent_history_frames", 2))


DEFAULT_MULTISTEP_VISUAL_PROFILE = VisualProfile()
GROUNDING_VISUAL_PROFILE = VisualProfile(3136, 4194304, None, False, 1)


@dataclass(frozen=True)
class FormatSignature:
    domain: str
    base_model: str
    checkpoint: str
    chat_template_sha256: str
    tokenizer_sha256: str
    fast_system_prompt_sha256: str
    native_system_prompt_sha256: str
    format_version: str = FORMAT_VERSION
    official_commit: str = OFFICIAL_COMMIT
    fast_system_prompt_variant: str = "compact"
    native_system_prompt_variant: str = "full"
    action_version: int = 3
    action_table: tuple = OP_NAMES_V3
    visual_profile: VisualProfile = DEFAULT_MULTISTEP_VISUAL_PROFILE
    history_policy: str = "all-actions/fast-strip/native-accepted/current-feedback-only"
    coordinate_policy: str = "explicit-domain-v1"
    assistant_boundary: str = "qwen35/think-newline/close-double-newline"
    action_constraints: str = "domain-v1/no-select/focus-only-browser-mobile"
    image_order: str = "chronological/current-last"
    writer: tuple = (*WRITER_PREFIXES.values(), 32, 96, "json-separate-v1")
    num_latent_slots: int = 4
    prefix_bidir: bool = True
    enable_thinking: bool = True
    entropy_definition: str = "masked-nats-v1"
    gate_features: str = "runtime-8-v1"

    def to_dict(self):
        data = asdict(self)
        if self.visual_profile.far_history_max_pixels is None:
            for key in ("far_history_max_pixels", "recent_history_frames"):
                data["visual_profile"].pop(key)
        return json.loads(json.dumps(data))


@dataclass(frozen=True)
class DeploymentSignature(FormatSignature):
    slow_budget: tuple = ()


def browser_signature(signature, *, feedback=False, variable_scroll=False):
    """Keep pre-existing signatures unchanged unless a fast browser option is enabled."""
    if signature.domain != "browser":
        return signature
    changes = {}
    if feedback:
        changes["history_policy"] = signature.history_policy.removesuffix("/fast-state-receipt") + "/fast-state-receipt"
    if variable_scroll:
        changes["action_constraints"] = FormatSignature.action_constraints + "/browser-scroll-1-8"
    return replace(signature, **changes) if changes else signature


def deployment_signature(signature, args):
    baseline = getattr(args, "policy", "unified") == "native"
    if not baseline:
        signature = browser_signature(signature, feedback=getattr(args, "fast_state_feedback", False))
    prefix = "native_" if baseline else "slow_"
    sample = getattr(args, prefix+"sample", False)
    sampling = tuple(getattr(args, prefix+k, default) for k, default in
                     (("temperature", 1.), ("top_p", .95), ("top_k", 20))) if sample else ()
    return DeploymentSignature(**vars(signature), slow_budget=(
        args.max_new_tokens, args.max_escalations_per_ep, sample, sampling,
        int(signature.domain == "desktop"), getattr(args, "native_mode", "native_think"),
        *(flag for flag in ("preserve_thinking", "slow_first_step") if getattr(args, flag, False))))


def require_format_signature(expected: FormatSignature, actual):
    if isinstance(actual, FormatSignature):
        actual = actual.to_dict()
    if (expected.format_version not in NATIVE_FORMATS or
            json.dumps(expected.to_dict(), sort_keys=True) != json.dumps(actual, sort_keys=True)):
        raise ValueError("Incompatible or incomplete format signature")


def _safe(text):
    if not isinstance(text, str) or re.search(
            r"<\||<\s*(?:/\s*)?(?:think|action|tool_call|tool_response)\b|</?(?:image|video|vision)(?:\s|>)",
            text, re.I):
        raise ValueError("Reserved control or invalid text")
    text.encode("utf-8")
    return text


def system_prompt(domain, task, *, system_prompt_variant="full", episode_date=None):
    if domain not in FULL or system_prompt_variant not in ("full", "compact") or not _safe(task).strip():
        raise ValueError("Invalid system prompt")
    if domain == "browser":
        if not episode_date or date.fromisoformat(episode_date).isoformat() != episode_date:
            raise ValueError("Supply recorded ISO episode_date")
    template = FULL[domain] if system_prompt_variant == "full" else compact(domain)
    return template.format(user_task=task, task=task, current_date=episode_date, sudo_password="password")


def convert_point(domain, point, *, coordinate_space, to, size=None):
    """Continuous is the model's unit square. Official coordinates may be fractional."""
    spaces = ("continuous", "unified_0_999", "official", "pixels")
    if domain not in DOMAINS or coordinate_space not in spaces or to not in spaces:
        raise ValueError("Unknown domain or coordinate space")
    if (not isinstance(point, (tuple, list)) or len(point) != 2 or
            any(type(x) not in (int, float) or not -1 <= x <= 2**53 for x in point)):
        raise ValueError("Expected finite pair")
    if domain == "grounding" and coordinate_space == "official" and tuple(point) == (-1, -1):
        return "localization_refusal"
    if "pixels" in (coordinate_space, to) and (
            not size or len(size) != 2 or any(type(n) is not int or n <= 0 for n in size)):
        raise ValueError("Expected image dimensions")
    scale = 999 if domain == "desktop" else 1000

    def axis(x, n):
        if coordinate_space == "pixels":
            if type(x) is not int or not 0 <= x < n:
                raise ValueError("Pixel out of bounds")
            if to == "pixels":
                return x
            # Use an interior point of the bin for floor-based executors.
            x = (x if domain == "browser" else x + .5) / n * scale
        elif coordinate_space in ("continuous", "unified_0_999"):
            if coordinate_space == "unified_0_999":
                x /= 999
            if not 0 <= x <= 1:
                raise ValueError("Continuous point out of bounds")
            x *= scale
            if domain == "mobile":
                x = min(x, math.nextafter(1000., 0.))
        if not 0 <= x <= scale or domain == "mobile" and x >= 1000:
            raise ValueError("Official coordinate out of bounds")
        if to == "official":
            return x
        if to == "unified_0_999":
            return x / scale * 999
        if to == "continuous":
            return x / scale
        if domain == "desktop":
            return min(n-1, int(x*n/999))
        return min(n-1, round(x/1000*n) if domain == "browser" else int(x/1000*n))

    return tuple(axis(x, n) for x, n in zip(point, size or (None, None)))


def to_pixels(domain, point, size, *, coordinate_space):
    return convert_point(domain, point, coordinate_space=coordinate_space, to="pixels", size=size)


@dataclass(frozen=True)
class NativeAction:
    name: str
    kwargs: dict = field(default_factory=dict)
    actions: tuple[NativeAction, ...] = ()

    def __str__(self):
        if self.name == "Sequence":
            return "Sequence(actions=[" + ", ".join(map(str, self.actions)) + "])"
        return self.name + "(" + ", ".join(f"{k}={v!r}" for k, v in self.kwargs.items()) + ")"


# '?' denotes an optional keyword. Keep upstream names as well as explicit executor aliases.
_COMMON = {"Wait": "", "Type": "content?", "CallUser": "content?", "Finished": "content?"}
_TOUCH = {**_COMMON, "Click": "point", "DoubleClick": "point", "Drag": "start end",
          "PressBack": "", "PressHome": "", "PressEnter": ""}
SCHEMAS = {
    "desktop": {**_COMMON, **dict.fromkeys(("Click", "DoubleClick", "TripleClick", "RightClick",
                                            "MiddleClick", "MouseDown", "MouseUp"), "box?"),
                "Hover": "box", "MoveTo": "box", "Drag": "end start?", "Swipe": "amount axis",
                "Hotkey": "keys repeat?", "PressKey": "key", "PressEnter": "",
                "KeyDown": "keys", "KeyUp": "keys"},
    "browser": {**_TOUCH, "RightClick": "point", "Hover": "point", "Scroll": "point direction", "Launch": "url",
                "Goto": "url", "GoBack": "", "GoHome": "", "Hotkey": "keys",
                "SelectOption": "index", "TakeNote": "content", "GetUrl": "",
                "LongPress": "point duration?"},
    "mobile": {**_TOUCH, "Scroll": "direction", "Swipe": "start end", "LaunchApp": "app", "GetScreenshot": "",
               "PressRecent": "", "Answer": "content", "LongPress": "point"},
}


def validate_native_action(domain, action):
    if not isinstance(action, NativeAction) or domain not in SCHEMAS:
        raise ValueError("Invalid action or domain")
    if action.name == "Sequence":
        if domain != "desktop" or action.kwargs or not 2 <= len(action.actions) <= 32:
            raise ValueError("Expected 2..32 desktop operations")
        for i, op in enumerate(action.actions):
            if op.name == "Sequence" or (i+1 < len(action.actions) and op.name in ("CallUser", "Finished")):
                raise ValueError("Nested sequence or premature terminal")
            validate_native_action(domain, op)
        return action
    schema = SCHEMAS[domain].get(action.name)
    if schema is None or action.actions:
        raise ValueError("Unsupported action")
    fields = schema.split()
    required = {k for k in fields if not k.endswith("?")}
    if not required <= action.kwargs.keys() <= {k.rstrip("?") for k in fields}:
        raise ValueError("Missing or unexpected arguments")
    for k, value in action.kwargs.items():
        if k in ("box", "point", "start", "end"):
            if domain == "desktop" and not isinstance(value, tuple):
                raise ValueError("Expected desktop tuple")
            convert_point(domain, value, coordinate_space="official", to="official")
        elif k == "keys":
            if (not isinstance(value, list if domain == "desktop" else (tuple, list))
                    or not 1 <= len(value) <= (128 if domain == "desktop" else 3)
                    or any(not _safe(key).strip() or len(key) > 1024 for key in value)):
                raise ValueError("Invalid key list")
        elif k in ("amount", "repeat", "index"):
            lo, hi = {"amount": (-4096, 4096), "repeat": (1, 128), "index": (0, 2**31-1)}[k]
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError("Invalid integer argument")
        elif k == "duration":
            if type(value) not in (int, float) or not 0 < value < math.inf:
                raise ValueError("Invalid duration")
        else:
            _safe(value)
            if (k == "axis" and value not in ("vertical", "horizontal")
                    or k == "direction" and value not in ("up", "down", "right", "left")
                    or k == "url" and not re.fullmatch(r"https?://[^/\s]+[^\s]*", value)
                    or k in ("key", "app") and not value.strip()):
                raise ValueError("Invalid action argument")
    return action


def _call(node, nested=False):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
        raise ValueError("Expected named action with keyword arguments")
    name = node.func.id
    args = {kw.arg: kw.value for kw in node.keywords}
    if None in args or len(node.keywords) != len(args):
        raise ValueError("Duplicate or unpacked keyword")
    if name == "Sequence":
        if nested or set(args) != {"actions"} or not isinstance(args["actions"], ast.List):
            raise ValueError("Invalid Sequence")
        return NativeAction(name, actions=tuple(_call(op, True) for op in args["actions"].elts))
    if any(isinstance(n, (ast.Call, ast.BinOp, ast.Name)) for arg in args.values() for n in ast.walk(arg)):
        raise ValueError("Expected literal")
    return NativeAction(name, {k: ast.literal_eval(v) for k, v in args.items()})


def _split_thinking(text):
    """Keep the complete visible answer, including any prose before the action."""
    if not text.startswith("<think>"):
        return None, text
    thought, close, answer = text[len("<think>"):].partition("</think>")
    if not close:
        raise ValueError("Expected a complete thought")
    return _safe(thought.strip()), answer.lstrip("\n")


def _response(raw, *, allow_tool_call=False):
    thought, text = _split_thinking(raw.strip())
    # One unambiguous tagged call may be surrounded by explanatory text.
    tags = list(re.finditer(r"<(/?)action>", text, re.I))
    if tags:
        if len(tags) != 2 or tags[0][1] or not tags[1][1]:
            raise ValueError("Expected one complete action")
        opening, closing = tags
        _safe(text[:opening.start()])
        _safe(text[closing.end():])
        body = text[opening.end():closing.start()]
    elif allow_tool_call and thought is not None and "<tool_call>" in text:
        # Qwen3.8 sometimes omits the '>' after a single native call. Only
        # unwrap on the path that checks the AST and domain schema (never Fail()).
        before, _, tool = text.partition("<tool_call>")
        _safe(before)
        match = re.fullmatch(r"\s*<function=([A-Za-z_]\w*\([^<>#\r\n]*\))>?\s*</function>\s*</tool_call>", tool)
        if not match:
            raise ValueError("Expected one wrapped native action")
        body = match[1]
    else:
        body = text
    return thought or "", _safe(body.strip())


def parse_native_action(domain, raw):
    _, body = _response(raw, allow_tool_call=True)
    try:
        return validate_native_action(domain, _call(ast.parse(body, mode="eval").body))
    except (SyntaxError, TypeError, RecursionError) as exc:
        raise ValueError("Malformed action") from exc


def serialize_native_action(domain, action):
    return f"<action>{validate_native_action(domain, action)}</action>"


def terminal_reason(domain, action):
    if isinstance(action, NativeAction) and action.actions:
        action = action.actions[-1]
    name = action.kind if isinstance(action, UnifiedAction) else getattr(action, "name", action)
    if name == "done":
        return "localization_refusal" if domain == "grounding" else "task_success"
    if name == "CallUser":
        return "needs_user"
    return {"fail": "task_infeasible", "Fail": "task_infeasible", "Finished": "task_success",
            "Answer": "task_success"}.get(name)


_SUPPORT = {
    "desktop": "click double_click triple_click right_click hover drag scroll type key hotkey wait done fail",
    "browser": "click double_click long_press hover drag scroll type key hotkey navigate_back navigate_home wait done fail",
    "mobile": "click double_click long_press drag scroll type key navigate_back navigate_home open_app wait done fail",
    "grounding": "click done",
}


FAST_CAPABILITY_VERSION = 1
FAST_EXECUTOR_CAPABILITIES = {
    "web": tuple(sorted("click double_click right_click scroll key hotkey navigate_back type done".split())),
    "game": ("click", "double_click", "hover", "long_press", "drag", "scroll", "wait", "done"),
    "mobile": tuple(sorted(set(_SUPPORT["mobile"].split()) - {"open_app"})),
    "desktop": tuple(_SUPPORT["desktop"].split()),
}


def action_support(domain, action_version, observable_state=None, executor_capabilities=None):
    if domain not in _SUPPORT or action_version not in (3, 4):
        raise ValueError("Invalid domain/version")
    allowed = set(_SUPPORT[domain].split()).intersection(OP_NAMES_V3 if action_version == 3 else OP_NAMES_V4)
    if executor_capabilities is None and observable_state:
        executor_capabilities = FAST_EXECUTOR_CAPABILITIES.get(observable_state.get("platform"))
    if executor_capabilities is not None:
        caps = executor_capabilities
        allowed.intersection_update([k for k in caps if caps[k]] if isinstance(caps, dict) else caps)
    state = observable_state or {}
    if state.get("terminal"):
        return frozenset()
    if state.get("can_go_back") is False:
        allowed.discard("navigate_back")
    if state.get("can_type") is False:
        allowed.discard("type")
    return frozenset(allowed)


def fixed_argument(domain, name, *, variable_browser_scroll=False):
    """Forced v3 factors for actions with a single lossless native interpretation."""
    if name == "select" or domain != "desktop" and name in ("clear", "enter", "grounded"):
        return False
    if name == "key" and domain == "mobile":
        return "Enter"
    if name == "amount" and (domain == "mobile" or domain == "browser" and not variable_browser_scroll):
        return 3  # default sentinel for a viewport scroll
    return None


def sequence_supervision(event, intermediate_frames=()):
    """Require actual per-step observations before expanding open-loop commands."""
    ops = validate_native_action("desktop", event.canonical_action).actions
    frames = (event.observation_before, *intermediate_frames, event.observation_after)
    def frame_identity(frame):
        if isinstance(frame, Image.Image):
            return frame.mode, frame.size, frame.tobytes()
        if isinstance(frame, dict):
            return frame.get("image_sha256") or json.dumps(frame, sort_keys=True)
        return frame

    if (not ops or len(frames) != len(ops)+1 or any(x is None for x in frames)
            or len({frame_identity(x) for x in frames}) != len(frames)):
        raise ValueError("Missing or reused observation")
    return tuple(zip(frames, ops, frames[1:]))


class WriterTarget(NamedTuple):
    prefix_ids: list[int]
    target_ids: list[int]


class WriterResult(NamedTuple):
    text: str | None
    finish_reason: str


class SlowOnlyWriter(ValueError):
    """The entire text must be delegated to the native route."""


def writer_prefix_ids(tokenizer, kind, format_version):
    if format_version not in XML_FORMATS:
        return tokenizer.encode(WRITER_PREFIXES[kind], add_special_tokens=False)
    text = XML_PREFIXES[kind]
    prefix = tokenizer.encode(text, add_special_tokens=False)
    if prefix[0] != 248058 or tokenizer.decode(prefix) != text:
        raise ValueError("Expected a native tool_call opener")
    return prefix


def encode_writer_target(tokenizer, kind, text, *, format_version=FORMAT_VERSION):
    if format_version in XML_FORMATS:
        prefix = writer_prefix_ids(tokenizer, kind, format_version)
        # The prefilled newline is fixed even if a leading data newline
        # would merge with it. Tokenize the value and delimiter together.
        value = _safe(text)
        if re.search(r"</?(?:parameter|function)\b", value, re.I):
            raise ValueError("Reserved XML writer delimiter")
        target = tokenizer.encode(value + XML_STOP, add_special_tokens=False)
        if len(target) > 96:
            raise SlowOnlyWriter("Writer target exceeds 96 tokens")
        result = decode_writer_result(tokenizer, target, format_version=format_version)
        if result.text != value:
            raise ValueError("Non-reversible XML writer value")
        return WriterTarget(prefix, target)
    prefix = tokenizer.encode(WRITER_PREFIXES[kind], add_special_tokens=False)
    target = tokenizer.encode(json.dumps(_safe(text), ensure_ascii=False)[1:], add_special_tokens=False)
    if set(prefix + target).intersection(tokenizer.all_special_ids):
        raise ValueError("Reserved writer target")
    if len(target) > 96:
        raise SlowOnlyWriter("Writer target exceeds 96 tokens")
    return WriterTarget(prefix, target)


def decode_writer_result(tokenizer, token_ids, *, eos_ids=(), format_version=FORMAT_VERSION):
    tokens = list(map(int, token_ids))
    eos = {tokenizer.eos_token_id, *eos_ids}
    if tokens and tokens[-1] in eos:
        return WriterResult(None, "eos_unclosed")
    if set(tokens).intersection(eos.union(tokenizer.all_special_ids)):
        return WriterResult(None, "reserved_control")
    if len(tokens) > 96:
        return WriterResult(None, "unclosed_at_96")
    raw = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if format_version in XML_FORMATS:
        if XML_STOP not in raw:
            return WriterResult(None, "unclosed_at_96" if len(tokens) >= 96 else "unclosed_at_32")
        value, _, tail = raw.partition(XML_STOP)
        if tail or re.search(r"</?(?:parameter|function)\b", value, re.I):
            return WriterResult(None, "invalid_escape")
        try:
            return WriterResult(_safe(value), "closed")
        except ValueError:
            return WriterResult(None, "reserved_control")
    try:
        value, end = json.JSONDecoder().raw_decode('"' + raw)
        # Agent-Venus may emit the closing quote and call delimiters in
        # one indivisible token. Never accept arbitrary trailing content.
        suffix = raw[end - 1:]
        if suffix and not (type(tokenizer).__name__ == "Qwen4Tokenizer" and suffix in (")", ")]")):
            return WriterResult(None, "invalid_escape")
    except json.JSONDecodeError as exc:
        if exc.msg.startswith("Unterminated") or (exc.msg.startswith("Invalid \\u")
                and re.search(r"\\u[0-9a-fA-F]{0,4}$", raw)):
            return WriterResult(None, "unclosed_at_96" if len(tokens) >= 96 else "unclosed_at_32")
        return WriterResult(None, "invalid_escape")
    try:
        _safe(value)
    except UnicodeError:
        return WriterResult(None, "invalid_escape")
    except ValueError:
        return WriterResult(None, "reserved_control")
    return WriterResult(value, "closed")


def native_from_fast(domain, action):
    """Convert only representable fast actions. Composite desktop turns remain one event."""
    kind = action.kind
    if kind not in action_support(domain, 4) or domain == "grounding":
        raise ValueError("Unsupported fast agent action")
    desktop = domain == "desktop"
    points = [tuple(min(999 if domain == "mobile" else 1000, round(x)) for x in
                    convert_point(domain, p, coordinate_space="continuous", to="official"))
              for p in action.points]
    loc = {("box" if desktop else "point"): points[0]} if points else {}
    ops = []

    def emit(name, **kwargs):
        ops.append(NativeAction(name, kwargs))

    if kind == "drag":
        emit("Drag", start=points[0], end=points[1])
    elif kind == "scroll" and domain == "mobile":
        emit("Scroll", direction=action.direction)
    elif kind == "scroll" and desktop:
        emit("Hover", **loc)
        emit("Swipe", amount=action.amount * (1 if action.direction in ("up", "right") else -1),
             axis="vertical" if action.direction in ("up", "down") else "horizontal")
    elif kind == "scroll":
        # The pinned browser template has no step keyword. Magnitude travels
        # separately to the executor, never into official assistant history.
        emit("Scroll", **loc, direction=action.direction)
    elif kind == "type":
        if action.select or (not desktop and (loc or action.clear)) or (domain == "mobile" and action.enter):
            raise ValueError("Requires separate native action")
        if loc:
            emit("Click", **loc)
        if action.clear:
            emit("Hotkey", keys=["ctrl", "a"])
        submit = action.enter and (domain == "browser" or not action.text.endswith("\n"))
        emit("Type", content=action.text + ("\n" if submit else ""))
    elif kind in ("key", "hotkey"):
        keys = [action.key] if kind == "key" else action.combo.split("+")
        if desktop:
            canonical = desktop_key_action(keys)
            keys = [canonical.key] if canonical.key else canonical.combo.split("+")
        if not desktop and keys == ["Enter"]:
            emit("PressEnter")
        else:
            emit("Hotkey", keys=keys)
    elif kind == "open_app":
        emit("LaunchApp", app=action.name)
    elif kind == "fail":
        return NativeAction("Fail")  # Typed executor terminal, never a CallUser training label.
    else:
        name = {"done": "Finished", "navigate_back": "PressBack", "navigate_home": "PressHome"}.get(
            kind, "".join(part.title() for part in kind.split("_")))
        emit(name, **loc)
    return validate_native_action(domain, ops[0] if len(ops) == 1 else NativeAction("Sequence", actions=tuple(ops)))


def desktop_cursor(events):
    """Last observed pointer destination in official coordinates, if known."""
    for event in reversed(events):
        action = event.canonical_action
        if isinstance(action, UnifiedAction):
            if not action.points:
                continue
            action = native_from_fast("desktop", action)
        elif isinstance(action, str):
            action = parse_native_action("desktop", action)
        for op in reversed(action.actions or (action,)):
            point = op.kwargs.get("end", op.kwargs.get("box", op.kwargs.get("point")))
            if point is not None:
                return point
    return None


def _resolve_desktop(op, cursor):
    """Supply only known implicit coordinates. Retain every executor primitive."""
    kw = op.kwargs
    if op.name == "MoveTo":
        return NativeAction("Hover", kw)
    if op.name == "Sequence":
        return NativeAction("Sequence", actions=tuple(
            NativeAction("Hover", a.kwargs) if a.name == "MoveTo" else a for a in op.actions))
    if cursor is None:
        return op
    if op.name == "Drag" and "start" not in kw:
        return NativeAction("Drag", dict(kw, start=tuple(cursor)))
    if op.name in ("Click", "DoubleClick", "RightClick", "TripleClick") and "box" not in kw:
        return NativeAction(op.name, dict(box=tuple(cursor)))
    if op.name == "Swipe":
        return NativeAction("Sequence", actions=(NativeAction("Hover", dict(box=tuple(cursor))), op))
    return op


def unified_from_native(domain, op, *, cursor=None, allow_call_user_as_fail=False, browser_amount=3):
    """Project one representable turn. Callers apply action_support for their version."""
    validate_native_action(domain, op)
    if domain == "desktop":
        op = validate_native_action(domain, _resolve_desktop(op, cursor))
        if op.name == "Sequence" and [a.name for a in op.actions] == ["Hover", "Swipe"]:
            hover, swipe = op.actions
            amount = swipe.kwargs["amount"]
            directions = ("down", "up") if swipe.kwargs["axis"] == "vertical" else ("left", "right")
            return UnifiedAction("scroll", *hover.kwargs["box"], direction=directions[amount > 0],
                                 amount=abs(amount))
        if op.name == "CallUser" and allow_call_user_as_fail:
            return UnifiedAction("fail")
    name, kw = op.name, op.kwargs
    if name == "Swipe" and domain == "mobile":
        dx, dy = (end-start for start, end in zip(kw["start"], kw["end"]))
        if not (dx or dy):
            raise ValueError("Empty swipe")
        # Android scroll direction denotes viewport travel, opposite the finger.
        direction = ("left" if dx > 0 else "right") if abs(dx) > abs(dy) else ("up" if dy > 0 else "down")
        return UnifiedAction("scroll", direction=direction)
    if name == "Scroll" and domain == "mobile":
        return UnifiedAction("scroll", direction=kw["direction"])
    if name in ("Click", "DoubleClick", "TripleClick", "RightClick", "Hover", "LongPress", "Scroll", "Drag"):
        kind = {"DoubleClick": "double_click", "RightClick": "right_click", "TripleClick": "triple_click",
                "LongPress": "long_press"}.get(name, name.lower())
        points = [kw.get("start"), kw["end"]] if name == "Drag" else [kw.get("point", kw.get("box"))]
        if None in points:
            raise ValueError("No known pointer position")
        coords = [x for p in points for x in (p if domain == "desktop" else convert_point(
            domain, p, coordinate_space="official", to="unified_0_999"))]
        return UnifiedAction(kind, *coords, direction=kw.get("direction"),
                             amount=browser_amount if domain == "browser" and kind == "scroll" else 3)
    if name == "Type":
        text = kw.get("content", "")
        enter = domain in ("desktop", "browser") and text.endswith("\n")
        return UnifiedAction("type", text=text[:-1] if enter else text, enter=enter)
    if name == "LaunchApp":
        return UnifiedAction("open_app", name=kw["app"])
    if name in ("Hotkey", "PressEnter", "PressKey") and kw.get("repeat", 1) == 1:
        keys = kw.get("keys", [kw.get("key", "Enter")])
        if domain == "desktop":
            return desktop_key_action(keys)
        # Browser keys go through Playwright, which has different alias semantics.
        if len(keys) == 1 and keys[0] in KEYS:
            return UnifiedAction("key", key=keys[0])
        if "+".join(keys) in HOTKEYS:
            return UnifiedAction("hotkey", combo="+".join(keys))
    kind = {"GoBack": "navigate_back", "PressBack": "navigate_back", "GoHome": "navigate_home",
            "PressHome": "navigate_home", "Wait": "wait", "Finished": "done"}.get(name)
    if kind is None:
        raise ValueError("No single fast action for this native turn")
    return UnifiedAction(kind)


def teacher_action_equivalent(domain, actual, target, *, cursor=None):
    """Compare native calls without quantizing coordinates or losing optional payloads."""
    def canonical(op, position=None):
        validate_native_action(domain, op)
        if domain == "desktop":
            op = validate_native_action(domain, _resolve_desktop(op, position))
        if op.actions:
            return tuple(canonical(a) for a in op.actions)
        if domain == "desktop" and op.name in ("PressKey", "Hotkey", "PressEnter"):
            return unified_from_native(domain, op)
        if op.name in ("GoBack", "GoHome"):
            return op.name.replace("Go", "Press"), {}
        if op.name == "Finished" and not op.kwargs.get("content"):
            return "Finished", {}
        return op.name, {k: tuple(v) if isinstance(v, list) else v for k, v in op.kwargs.items()}

    try:
        return canonical(actual, cursor) == canonical(target, cursor)
    except ValueError:
        return False


def project_history(domain, event, route, *, fast_thought=None):
    action = event.canonical_action
    if isinstance(action, UnifiedAction):
        action = native_from_fast(domain, action)
    elif isinstance(action, str):
        action = parse_native_action(domain, action)
    if action == NativeAction("Fail") and event.accepted_route == "fast" and route == "fast":
        return "Fail()"
    rendered = serialize_native_action(domain, action)
    if route not in ("fast", "native"):
        raise ValueError("Invalid history view")
    if event.accepted_route == "native" and event.native_response_optional:
        raw = event.native_response_optional.strip()
        if parse_native_action(domain, raw) != action:
            raise ValueError("Accepted response differs from canonical action")
        if route == "native":
            return raw
        if fast_thought:
            return f"<think>\n{fast_thought}\n</think>\n\n{rendered}"
    return rendered


def _image_part(image):
    if isinstance(image, Image.Image):
        buf = io.BytesIO()
        image.save(buf, "PNG")
        image = buf.getvalue()
    if not isinstance(image, bytes):
        raise ValueError("Expected a real screenshot")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," +
                                              base64.b64encode(image).decode("ascii")}}


def _text(text):
    return {"type": "text", "text": text}


def execution_feedback(events, image, feedback="", *, receipts=False):
    """Keep explicit feedback. Empty transitions still allow an observable state receipt."""
    if feedback or not events:
        return feedback or ""
    event = events[-1]
    previous = getattr(event, "execution_feedback", getattr(event, "feedback", ""))
    if previous in RETRY_FEEDBACK.values() or previous == "[action_error]":
        return previous
    if receipts:
        if previous in ("[screen_unchanged]", "[page_changed]"):
            return previous
        if getattr(event, "observation_before", None) is not None:
            return state_receipt(event.observation_before, image)
    return ""


def fast_browser_feedback(domain, events, current_image, feedback=""):
    """Use only the last observable transition. Preserve explicit executor messages."""
    if feedback in RETRY_FEEDBACK.values() or domain != "browser" or not events or events[-1].observation_before is None:
        return feedback
    receipt = state_receipt(events[-1].observation_before, current_image)
    return feedback if receipt in feedback else "\n".join(filter(None, (feedback, receipt)))


def render_messages(domain, task, current_image, events=(), *, route="fast", system_prompt_variant=None,
                    episode_date=None, history_images=2, feedback="", notes=(), _image=_image_part,
                    instruction_mode=None, state_feedback=False, tokenizer=None, fast_keep_last_think=False,
                    fast_think_max_tokens=384, slow_plan_handoff=False):
    if instruction_mode not in (None, "high", "low"):
        raise ValueError("Unknown instruction mode")
    if instruction_mode == "low":
        events = ()
    if route not in ("fast", "native") or not 0 <= history_images <= 9 or not _safe(task).strip():
        raise ValueError("Invalid route, window or task")
    if domain == "grounding":
        text = build_venus2_user_prompt(task)
        return [{"role": "user", "content": [_image(current_image), _text(text)]}]
    if system_prompt_variant is None:
        system_prompt_variant = "compact" if route == "fast" else "full"
    prompt = system_prompt(domain, task, system_prompt_variant=system_prompt_variant, episode_date=episode_date)
    if route == "native" and slow_plan_handoff:
        prompt += PLAN_HANDOFF
    plan_index, plan = (_last_plan(events, tokenizer, fast_think_max_tokens)
                        if route == "fast" and fast_keep_last_think else (None, None))
    browser = domain == "browser"
    messages = [{"role": "system", "content": [_text(prompt)] if browser else prompt}]
    for i, event in enumerate(events):
        content = []
        if i >= len(events)-history_images and event.observation_before is not None:
            if not browser:
                content.append(_text("History Screenshot:" + ("\n" if domain == "desktop" else "")))
            content.append(_image(event.observation_before))
        messages.append({"role": "user", "content": content or ""})
        messages.append({"role": "assistant", "content": project_history(
            domain, event, route, fast_thought=plan if i == plan_index else None)})
    content = []
    receipt = feedback in ("[screen_unchanged]", "[page_changed]", "[action_error]", "[invalid_output]")
    if feedback and (browser or feedback in RETRY_FEEDBACK.values() or state_feedback and receipt):
        content.append(_text(_safe(feedback)))
    if browser:
        if notes:
            content.append(_text("Notes from earlier steps:\n- " + "\n- ".join(map(_safe, notes))))
    else:
        content.append(_text("Current Screenshot:\n"))
    messages.append({"role": "user", "content": [*content, _image(current_image)]})
    return messages


def compile_venus2_native_prompt(processor, domain, task, current_image, events=(), *, route="fast",
                                 enable_thinking=False, num_latent_slots=4, visual_profile=None,
                                 system_prompt_variant=None, episode_date=None, feedback="", notes=(),
                                 history_images=9, instruction_mode=None, preserve_thinking=False,
                                 format_version=FORMAT_VERSION, history_cache=None, state_feedback=False,
                                 fast_keep_last_think=False, fast_think_max_tokens=384,
                                 slow_plan_handoff=False) -> CompiledPrompt:
    profile = visual_profile or (GROUNDING_VISUAL_PROFILE if domain == "grounding"
                                 else DEFAULT_MULTISTEP_VISUAL_PROFILE)
    if route == "fast" and num_latent_slots not in (4, 8):
        raise ValueError("Expected 4 or 8 active slots")
    if type(enable_thinking) is not bool:
        raise ValueError("Expected explicit thinking mode")
    messages, images = prepare_native_messages(
        domain, task, current_image, events, route=route, profile=profile,
        history_images=history_images, system_prompt_variant=system_prompt_variant,
        episode_date=episode_date, feedback=feedback, notes=notes, instruction_mode=instruction_mode,
        preserve_thinking=preserve_thinking, format_version=format_version, history_cache=history_cache,
        state_feedback=state_feedback, processor=processor, num_latent_slots=num_latent_slots,
        fast_keep_last_think=fast_keep_last_think, fast_think_max_tokens=fast_think_max_tokens,
        slow_plan_handoff=slow_plan_handoff and enable_thinking)
    tools = xml_tools(domain) if format_version in XML_FORMATS and route == "native" else None
    mode = "fast" if route == "fast" else ("native_think" if enable_thinking else "native_no_think")
    return compile_native_window(processor, messages, images, mode, num_latent_slots, profile,
                                 tools=tools, fast_keep_last_think=fast_keep_last_think)


def compile_native_window(processor, messages, images, mode, num_latent_slots, profile, *,
                          tools=None, fast_keep_last_think=False):
    """Trim the projected window in place so the accelerated writer can replay it too."""
    def compile_window():
        return _compile_messages(processor, messages, images, mode, num_latent_slots, "image_first",
                                 profile.min_pixels, profile.max_pixels, tools=tools)

    # Each projected assistant corresponds to one completed event, including XML multi-calls.
    # Track the actual message through image eviction, text trimming and deletion.
    plan_index = plan_message = None
    if mode == "fast" and fast_keep_last_think:
        for index, msg in enumerate(m for m in messages if m["role"] == "assistant"):
            if msg.get("reasoning_content") or msg["content"].startswith("<think>"):
                plan_index, plan_message = index, msg
    prompt = compile_window()
    if mode == "fast" and (profile.far_history_max_pixels is not None or
                           (fast_keep_last_think and len(messages) > 2)):
        # Even the recent frames alone can overflow with long instructions or action histories.
        # Preserve all text while any older screenshot can still be removed.
        while prompt.input_ids.size(1) > 4096:
            if len(images) > 1:
                excess = prompt.input_ids.size(1) - 4096
                costs = iter((prompt.image_grid_thw[:-1].prod(1) // 4).tolist())
                for message in messages[1:-1]:
                    if message["role"] == "user" and any(part["type"] == "image" for part in message["content"]):
                        images.pop(0)
                        message["content"] = ""
                        excess -= next(costs)
                        if excess <= 0:
                            break
            elif len(messages) > 2:
                # Keep the plan turn until every other action has been exhausted.
                # XML may omit a historical user message and have multiple tool results.
                start = 1
                while start < len(messages) - 1:
                    assistant = start + int(messages[start]["role"] == "user")
                    item = messages[assistant]
                    end = assistant + 1
                    while end < len(messages) - 1 and messages[end]["role"] == "tool":
                        end += 1
                    if not (item.get("reasoning_content") or item["content"].startswith("<think>")):
                        del messages[start:end]
                        break
                    start = end
                else:
                    # Even the plan alone cannot fit with the task and current image.
                    # Reduce its budget before sacrificing the entire turn.
                    thought, answer = ((item["reasoning_content"], "") if "reasoning_content" in item
                                       else _split_thinking(item["content"]))
                    size = len(processor.tokenizer.encode(thought, add_special_tokens=False))
                    remaining = size - (prompt.input_ids.size(1) - 4096)
                    if remaining <= 0:
                        del messages[1:-1]
                    else:
                        short = truncate_thought(processor.tokenizer, thought, remaining)
                        if "reasoning_content" in item:
                            item["reasoning_content"] = short
                        else:
                            item["content"] = f"<think>\n{short}\n</think>\n\n{answer}"
            else:
                raise ValueError("Task and current observation exceed the 4096-token fast prompt budget")
            prompt = compile_window()
    if plan_message is not None and any(m is plan_message for m in messages):
        text = plan_message.get("reasoning_content") or _split_thinking(plan_message["content"])[0]
        size = len(processor.tokenizer.encode(text, add_special_tokens=False))
        prompt = replace(prompt, plan_event_index=plan_index, plan_visible=size > 0, retained_plan_tokens=size)
    return prompt


def _far_budget(processor, messages, near, count, profile, slots):
    """Account for actual template/action tokens before allocating the remaining 32px patches."""
    vision = getattr(processor, "image_processor", None)
    if not hasattr(vision, "get_number_of_image_patches") or vision.patch_size * vision.merge_size != 32:
        return profile.far_history_max_pixels or profile.history_max_pixels, None
    if is_qwen4(processor):
        ids = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        suffix = slots + 1
    else:
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False, add_vision_id=False)
        ids = processor.tokenizer.encode(text, add_special_tokens=False)
        suffix = slots + 2
    # Each image already has one placeholder in the unexpanded template.
    fixed = len(ids) - len(near) - count + suffix
    size = dict(shortest_edge=profile.min_pixels, longest_edge=profile.max_pixels)
    for image in near:
        fixed += vision.get_number_of_image_patches(image.height, image.width, {"size": size}) // 4
    budget = (4096 - fixed) // count
    cap = profile.far_history_max_pixels or profile.history_max_pixels
    return min(cap, max(profile.min_pixels, 1024, budget * 1024)), 4096 - fixed


def prepare_native_messages(domain, task, current_image, events, *, route, profile,
                            system_prompt_variant, episode_date, feedback, notes,
                            history_images=9, instruction_mode=None, preserve_thinking=False, format_version=FORMAT_VERSION,
                            history_cache=None, state_feedback=False, processor=None, num_latent_slots=4,
                            fast_keep_last_think=False, fast_think_max_tokens=384, slow_plan_handoff=False):
    """Common HF and chat API projection before processor-specific vision padding."""
    images = []

    def collect(image):
        if isinstance(image, bytes):
            with Image.open(io.BytesIO(image)) as im:
                image = im.convert("RGB")
        if not isinstance(image, Image.Image):
            raise ValueError("Missing observation")
        images.append(image if image.mode == "RGB" else image.convert("RGB"))
        return {"type": "image"}

    if format_version not in NATIVE_FORMATS:
        raise ValueError("Unknown native format")
    render = xml_messages if format_version in XML_FORMATS else render_messages
    messages = render(domain, task, current_image, events,
                      **({"format_version": format_version, "preserve_thinking": preserve_thinking}
                         if format_version in XML_FORMATS else {
                             "state_feedback": state_feedback or profile.far_history_max_pixels is not None}),
                      route=route, _image=collect, instruction_mode=instruction_mode,
                      tokenizer=getattr(processor, "tokenizer", None), fast_keep_last_think=fast_keep_last_think,
                      fast_think_max_tokens=fast_think_max_tokens, slow_plan_handoff=slow_plan_handoff,
                      history_images=min(history_images, profile.max_images-1),
                      system_prompt_variant=system_prompt_variant, episode_date=episode_date,
                      feedback=feedback, notes=notes)
    far = profile.far_history_max_pixels
    count = max(0, len(images)-1-profile.recent_history_frames) if far is not None else 0
    budgeting = route == "fast" and fast_keep_last_think and processor is not None
    if budgeting and not count and profile.history_max_pixels is not None:
        # Without a separate far profile share the remaining budget across all prior frames.
        count = len(images) - 1
        far = profile.history_max_pixels
    cache = history_cache
    near = cap_history(images[count:], profile.history_max_pixels, profile.max_pixels, profile.min_pixels, cache=cache)
    if count:
        available = None
        if route == "fast" and processor is not None and (format_version == FORMAT_VERSION or fast_keep_last_think):
            far, available = _far_budget(processor, messages, near, count, profile, num_latent_slots)
        # cap_history leaves its last image untouched.
        older = cap_history([*images[:count], near[-1]], far, profile.max_pixels, profile.min_pixels, cache=cache)[:-1]
        if available is not None:
            # Processor minimums can expand a small grid. If even those cannot fit, omit the
            # oldest screenshot only, preserving every action and the current observation.
            size = dict(shortest_edge=profile.min_pixels, longest_edge=profile.max_pixels)
            patches = processor.image_processor.get_number_of_image_patches

            def cost(im):
                return patches(im.height, im.width, {"size": size}) // 4

            costs = list(map(cost, older))
            if budgeting and sum(costs) > available and len(near) > 1:
                # A plan or XML calls can crowd out far frames even at the processor
                # minimum. First shrink recent history, leaving the current frame intact.
                recent = sum(map(cost, near[:-1]))
                per_frame = (recent + available - sum(costs)) // (len(near) - 1)
                cap = min(profile.history_max_pixels, max(profile.min_pixels, 1024, per_frame * 1024))
                near = cap_history(images[count:], cap, profile.max_pixels, profile.min_pixels, cache=cache)
                available += recent - sum(map(cost, near[:-1]))
            for message in messages[1:-1]:
                if not costs or sum(costs) <= available:
                    break
                if message["role"] == "user" and any(part["type"] == "image" for part in message["content"]):
                    message["content"] = ""
                    costs.pop(0)
                    older.pop(0)
        images = older + near
    else:
        images = near
    if preserve_thinking and route == "native":
        # Qwen3.8 reads a dedicated field. Inline tags would follow an extra empty thought.
        for message in messages:
            if message["role"] == "assistant":
                thought, answer = _split_thinking(message["content"])
                if thought is not None:
                    message["reasoning_content"] = thought
                    message["content"] = answer
    return messages, images


# The hash-pinned Agent-Venus schema is also the frozen Qwen3.8 computer-use
# codebook v1. Mobile-only actions are explicitly versioned extensions.
MOBILE_EXTENSION = "mobile-tools-v1/LaunchApp(app),PressBack,PressHome,LongPress(point)"


def xml_tools(domain):
    from .agent_venus_protocol import TOOLS
    if domain != "mobile":
        return TOOLS
    tools = list(TOOLS)
    for name, props in (("LaunchApp", {"app": {"type": "string"}}), ("PressBack", {}), ("PressHome", {}),
                        ("LongPress", {"point": {"type": "array", "items": {"type": "integer"},
                                                 "minItems": 2, "maxItems": 2}})):
        tools.append(dict(type="function", function=dict(name=name, parameters=dict(
            type="object", properties=props, required=list(props), additionalProperties=False))))
    return tools


def xml_system(domain, task, route, format_version=AGENT_VENUS, *, slow_plan_handoff=False):
    from .agent_venus_protocol import SYSTEM
    text = SYSTEM.format(user_task=_safe(task), sudo_password="password" if domain == "desktop" else "unavailable")
    if route == "native" and slow_plan_handoff:
        text += PLAN_HANDOFF
    if route == "fast" and format_version == QWEN38_TOOL:
        text += f"\n\n{domain} controls: " + {
            "grounding": "Click(point) or CallUser if absent.",
            "desktop": "Pointer, keyboard, Type(content), Swipe, Wait, Finished, CallUser.",
            "browser": "Pointer, keyboard, Type(content), Swipe, Wait, Finished, CallUser.",
            "mobile": "Touch, Swipe, Type(content), LaunchApp(app), PressBack, PressHome, Wait, Finished.",
        }[domain]
    return text


def xml_calls(domain, action):
    """Convert a validated canonical operation to structured native template inputs."""
    scroll_amount = 3 if domain == "browser" else 1
    if isinstance(action, UnifiedAction):
        if domain == "browser" and action.kind == "scroll":
            scroll_amount = action.amount
        action = native_from_fast(domain, action)
    elif isinstance(action, str):
        action = parse_native_action(domain, action)
    calls = []
    def add(name, **arguments):
        # XML parameters have no escaping, so a value containing the
        # parameter/function delimiters would silently corrupt the call
        # when rendered into history. Reject it like the writer path does.
        for value in arguments.values():
            for item in value if isinstance(value, list) else (value,):
                if isinstance(item, str) and re.search(r"</?(?:parameter|function)\b", item, re.I):
                    raise ValueError("Reserved XML delimiter in argument")
        calls.append(dict(type="function", function=dict(name=name, arguments=arguments)))
    for op in action.actions or (action,):
        args = dict(op.kwargs)
        name = op.name
        for k in ("point", "box", "start", "end"):
            if k in args:
                args["point" if k == "box" else k] = [min(999, round(x)) for x in args.pop(k)]
        if name == "Scroll":
            direction = args["direction"]
            if "point" in args:
                add("Hover", point=args["point"])
            add("Swipe", amount=(1 if direction in ("right", "up") else -1) * scroll_amount,
                axis="vertical" if direction in ("up", "down") else "horizontal")
        elif domain == "browser" and name in ("PressBack", "GoBack", "PressHome", "GoHome"):
            add("Hotkey", keys=["alt", "left" if name.endswith("Back") else "home"])
        elif name in ("PressEnter", "PressKey"):
            add("Hotkey", keys=[args.get("key", "Enter")])
        else:
            add("Hover" if name == "MoveTo" else name, **args)
    return calls


def _extract_xml_thought(raw):
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if "</think>" not in text:
        return None
    head = text.split("</think>", 1)[0]
    if head.startswith("<think>"):
        head = head[len("<think>"):]
    head = head.strip()
    return _safe(head) if head else None


def xml_messages(domain, task, current_image, events, *, route, history_images, feedback="", notes=(),
                 instruction_mode=None, _image=lambda _: {"type": "image"}, format_version=AGENT_VENUS,
                 preserve_thinking=False, tokenizer=None, fast_keep_last_think=False, fast_think_max_tokens=384,
                 slow_plan_handoff=False, **unused):
    messages = [dict(role="system", content=xml_system(domain, task, route, format_version,
                                                       slow_plan_handoff=slow_plan_handoff))]
    if instruction_mode == "low":
        events = ()
    plan_index, plan = (_last_plan(events, tokenizer, fast_think_max_tokens, xml=True)
                        if route == "fast" and fast_keep_last_think else (None, None))
    for i, event in enumerate(events):
        if i >= len(events)-history_images and event.observation_before is not None:
            messages.append(dict(role="user", content=[_text("Current Screenshot:\n"), _image(event.observation_before)]))
        calls = xml_calls(domain, event.canonical_action)
        for j, call in enumerate(calls):
            call["id"] = f"call_{i}_{j}"
        assistant = dict(role="assistant", content="", tool_calls=calls)
        if route == "native" and preserve_thinking and event.accepted_route == "native" and event.native_response_optional:
            thought = _extract_xml_thought(event.native_response_optional)
            if thought:
                assistant["reasoning_content"] = thought
        if i == plan_index and plan:
            assistant["reasoning_content"] = plan
        messages.append(assistant)
        messages.extend(dict(role="tool", tool_call_id=c["id"], content="") for c in calls)
    content = [_text(_safe(x)) for x in [feedback, *notes] if x]
    messages.append(dict(role="user", content=[*content, _text("Current Screenshot:\n"), _image(current_image)]))
    return messages


def xml_response(domain, executed, cot, version):
    """Match the respective template's assistant framing without trimming the verified thought."""
    joiner = "" if version == AGENT_VENUS else "\n"
    blocks = []
    for c in xml_calls(domain, executed):
        fn = c["function"]
        body = "<tool_call>\n<function=" + fn["name"] + ">\n"
        for k, value in fn["arguments"].items():
            value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            body += f"<parameter={k}>\n{value}\n</parameter>\n"
        blocks.append(body + "</function>\n</tool_call>")
    return cot + ("</think>" if version == AGENT_VENUS else "\n</think>\n\n"), joiner.join(blocks)


def probe_history(images):
    return [EpisodeEvent(image, "fast", None, UnifiedAction("wait")) for image in images]
