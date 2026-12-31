"""Frozen public inference contract shared by LocalPolicy, HttpPolicy, serve, and eval.

Lossless by design: native multi-action turns, clipboard ops, sustained key/mouse holds,
and browser helpers are represented directly in ActionPlan without downcasting to UnifiedAction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

InferenceMode = Literal["skycua_fast", "skycua_dual", "native_think", "native_no_think"]
TerminalKind = Literal["finished", "infeasible", "needs_user", "grounding_refusal"]
FailureKind = Literal[
    "invalid_model_output",
    "unsupported_action",
    "truncated_output",
    "execution_error",
    "environment_error",
    "model_error",
    "server_error",
    "infra_error",
    "timeout",
]
ImageEncoding = Literal["png", "jpeg", "rgb"]
RouteName = Literal["fast", "native"]


INFRA_FAILURES = frozenset({"model_error", "environment_error", "timeout", "execution_error",
                            "infra_error", "server_error"})
OUTPUT_FAILURES = frozenset({"truncated_output", "unsupported_action", "invalid_model_output"})


def finish_failure(reason):
    """Map generation stop markers before considering any parseable partial text."""
    if reason in ("error", "abort", "aborted", "cancelled", "canceled", "failed"):
        return "model_error"
    if reason in OUTPUT_FAILURES or reason in INFRA_FAILURES:
        return reason
    if reason and reason.startswith(("length", "unclosed_at_", "max_tokens", "eos_unclosed", "truncated")):
        return "truncated_output"
    return None


@dataclass(frozen=True)
class ObservationFrame:
    """One visual observation frame with raw bytes (or path for local-only calls)."""
    width: int
    height: int
    encoding: ImageEncoding = "png"
    data: bytes | None = None
    path: str | None = None
    channels: int = 3
    dtype: str = "uint8"
    stride: int | None = None
    pixel_sha256: str | None = None


@dataclass(frozen=True)
class AtomicAction:
    """Lossless atomic GUI action using normalized [0, 1] coordinates."""
    kind: str
    point: tuple[float, float] | None = None
    end_point: tuple[float, float] | None = None
    text: str | None = None
    key: str | None = None
    keys: tuple[str, ...] = ()
    direction: str | None = None
    amount: int | None = None
    repeat: int = 1
    duration_ms: int | None = None
    enter: bool = False
    clear: bool = False
    select: bool = False
    app: str | None = None
    url: str | None = None
    index: int | None = None
    button: str | None = None
    raw_args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.point is not None:
            d["point"] = list(self.point)
        if self.end_point is not None:
            d["end_point"] = list(self.end_point)
        if self.keys:
            d["keys"] = list(self.keys)
        return {
            k: v
            for k, v in d.items()
            if k == "kind" or (v is not False and v not in (None, (), [], {}))
        }


@dataclass(frozen=True)
class ActionPlan:
    """Lossless ordered action sequence plus explicit terminal semantics."""
    actions: tuple[AtomicAction, ...] = ()
    terminal: TerminalKind | None = None
    terminal_message: str = ""
    raw_text: str | None = None
    coordinate_protocol: str = "normalized_0_1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": [a.to_dict() for a in self.actions],
            "terminal": self.terminal,
            "terminal_message": self.terminal_message,
            "raw_text": self.raw_text,
            "coordinate_protocol": self.coordinate_protocol,
        }


@dataclass(frozen=True)
class HistoryItem:
    step: int
    accepted_route: RouteName
    plan: ActionPlan
    feedback: str = ""
    native_response: str | None = None
    frame_ref: str | None = None


@dataclass(frozen=True)
class RoutingState:
    escalations_used: int = 0
    sticky_remaining: int = 0
    stall_detected: bool = False
    stall_count: int = 0
    repeat_action_count: int = 0
    same_frame_count: int = 0
    verify_before_finish: bool = False
    # Count slow turns, including sticky, fallback and failed verification. A
    # truncation retry stays within that turn. Zero means unlimited. In dual
    # mode with verification enabled the last capped turn is reserved.
    max_slow_steps_per_ep: int = 0


@dataclass(frozen=True)
class ActRequest:
    task: str
    domain: str
    observation: ObservationFrame
    mode: InferenceMode = "skycua_dual"
    request_id: str = ""
    episode_id: str = ""
    step: int = 0
    history: tuple[HistoryItem, ...] = ()
    history_frames: tuple[ObservationFrame, ...] = ()
    context: dict[str, Any] = field(default_factory=dict)
    routing: RoutingState = field(default_factory=RoutingState)
    capabilities: tuple[str, ...] | None = None
    profile: str = "default"
    max_new_tokens: int | None = None
    version: int = 1
    return_token_ids: bool = False


@dataclass(frozen=True)
class RouteInfo:
    attempted: tuple[RouteName, ...] = ("fast",)
    accepted: RouteName = "fast"
    reason: str = "fast_default"
    fallback: bool = False  # Slow attempt failed and the fast proposal was used.
    entropy: float | None = None
    uncertainty: float | None = None


@dataclass(frozen=True)
class UsageInfo:
    input_tokens: int | None = None
    writer_tokens: int = 0
    native_tokens: int = 0
    decode_tokens: int = 0
    thinking_tokens: int = 0
    prompt_tokens: int | None = None

    def __post_init__(self):
        # Keep input_tokens as a v1 wire/positional alias.
        if self.prompt_tokens is None:
            object.__setattr__(self, "prompt_tokens", self.input_tokens)
        elif self.input_tokens is None:
            object.__setattr__(self, "input_tokens", self.prompt_tokens)


@dataclass(frozen=True)
class TimingMs:
    queue: float | None = None
    preprocess: float | None = None
    vision: float | None = None
    prefill: float | None = None
    head: float | None = None
    decode: float | None = None
    model_total: float | None = None
    server_total: float | None = None


@dataclass(frozen=True)
class ActResult:
    status: Literal["ok", "error"]
    plan: ActionPlan
    route: RouteInfo
    usage: UsageInfo = field(default_factory=UsageInfo)
    timing_ms: TimingMs = field(default_factory=TimingMs)
    request_id: str = ""
    profile_id: str = "default"
    # On a successful fallback this describes only the rejected slow attempt.
    failure_kind: FailureKind | None = None
    error_message: str | None = None
    version: int = 1
    raw_model_output: str | None = None
    finish_reason: str | None = None
    generated_ids: tuple[int, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "request_id": self.request_id,
            "status": self.status,
            "plan": self.plan.to_dict(),
            "route": asdict(self.route),
            "usage": asdict(self.usage),
            "timing_ms": asdict(self.timing_ms),
            "profile_id": self.profile_id,
            "failure_kind": self.failure_kind,
            "error_message": self.error_message,
            "raw_model_output": self.raw_model_output,
            "finish_reason": self.finish_reason,
            **({"metadata": self.metadata} if self.metadata else {}),
            **({"generated_ids": list(self.generated_ids)} if self.generated_ids is not None else {}),
        }


@runtime_checkable
class Policy(Protocol):
    """Single core policy contract shared by LocalPolicy and HttpPolicy."""

    def act(self, request: ActRequest) -> ActResult:
        ...


def action_plan_from_dict(data: dict[str, Any]) -> ActionPlan:
    actions = []
    for item in data.get("actions") or ():
        pt = tuple(item["point"]) if item.get("point") is not None else None
        ep = tuple(item["end_point"]) if item.get("end_point") is not None else None
        keys = tuple(item.get("keys") or ())
        actions.append(
            AtomicAction(
                kind=str(item["kind"]),
                point=(float(pt[0]), float(pt[1])) if pt is not None else None,
                end_point=(float(ep[0]), float(ep[1])) if ep is not None else None,
                text=item.get("text"),
                key=item.get("key"),
                keys=keys,
                direction=item.get("direction"),
                amount=item.get("amount"),
                repeat=int(item.get("repeat", 1)),
                duration_ms=item.get("duration_ms"),
                enter=bool(item.get("enter", False)),
                clear=bool(item.get("clear", False)),
                select=bool(item.get("select", False)),
                app=item.get("app"),
                url=item.get("url"),
                index=item.get("index"),
                button=item.get("button"),
                raw_args=dict(item.get("raw_args") or {}),
            )
        )
    return ActionPlan(
        actions=tuple(actions),
        terminal=data.get("terminal"),
        terminal_message=str(data.get("terminal_message") or ""),
        raw_text=data.get("raw_text"),
        coordinate_protocol=str(data.get("coordinate_protocol") or "normalized_0_1"),
    )


def act_result_from_dict(data: dict[str, Any]) -> ActResult:
    route_d = data.get("route") or {}
    usage_d = data.get("usage") or {}
    timing_d = data.get("timing_ms") or {}
    return ActResult(
        version=int(data.get("version", 1)),
        request_id=str(data.get("request_id") or ""),
        status=data["status"],
        plan=action_plan_from_dict(data.get("plan") or {}),
        route=RouteInfo(
            attempted=tuple(route_d.get("attempted") or ("fast",)),
            accepted=route_d.get("accepted", "fast"),
            reason=str(route_d.get("reason") or "fast_default"),
            fallback=bool(route_d.get("fallback", False)),
            entropy=route_d.get("entropy"),
            uncertainty=route_d.get("uncertainty"),
        ),
        usage=UsageInfo(
            input_tokens=usage_d.get("input_tokens"),
            prompt_tokens=usage_d.get("prompt_tokens"),
            thinking_tokens=int(usage_d.get("thinking_tokens", 0)),
            writer_tokens=int(usage_d.get("writer_tokens", 0)),
            native_tokens=int(usage_d.get("native_tokens", 0)),
            decode_tokens=int(usage_d.get("decode_tokens", 0)),
        ),
        timing_ms=TimingMs(
            queue=timing_d.get("queue"),
            preprocess=timing_d.get("preprocess"),
            vision=timing_d.get("vision"),
            prefill=timing_d.get("prefill"),
            head=timing_d.get("head"),
            decode=timing_d.get("decode"),
            model_total=timing_d.get("model_total"),
            server_total=timing_d.get("server_total"),
        ),
        profile_id=str(data.get("profile_id") or "default"),
        failure_kind=data.get("failure_kind"),
        error_message=data.get("error_message"),
        raw_model_output=data.get("raw_model_output"),
        finish_reason=data.get("finish_reason"),
        metadata=dict(data.get("metadata") or {}),
        generated_ids=tuple(data["generated_ids"]) if data.get("generated_ids") is not None else None,
    )
