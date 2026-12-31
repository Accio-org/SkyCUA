"""Request-local routing shared by the Transformers and vLLM backends."""

from __future__ import annotations

import math
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields, replace

from .actions import fast_plan, history_events, parse_native
from .types import (INFRA_FAILURES, OUTPUT_FAILURES, ActionPlan, ActRequest, ActResult, RouteInfo,
                    TimingMs, UsageInfo, finish_failure)
from .images import HistoryResizeCache
from .wire import decode_frame, validate


@dataclass(frozen=True)
class Prediction:
    action: object = None
    raw: str | None = None
    finish: str | None = None
    entropy: float | None = None
    uncertainty: float | None = None
    usage: UsageInfo = UsageInfo()
    timing: TimingMs = TimingMs()
    agent_venus: bool = False
    generated_ids: tuple[int, ...] | None = None
    # Replica-local tensors. Never included in ActResult or the wire schema.
    h_action: object = None
    op_logits: object = None
    spatial_logits: tuple = ()
    plan_event_index: int | None = None
    plan_visible: bool = False
    retained_plan_tokens: int = 0

    @property
    def raw_model_output(self):
        return self.raw

    @property
    def finish_reason(self):
        return self.finish


def native_usage(tokenizer, count, ids, mode):
    """Only generated content preceding the first close counts as reasoning."""
    n = len(ids)
    thinking = 0
    if mode != "native_no_think":
        tokens = list(ids)
        opening = list(tokenizer.encode("<think>", add_special_tokens=False))
        closing = list(tokenizer.encode("</think>", add_special_tokens=False))
        end = next((i for i in range(n) if tokens[i:i+len(closing)] == closing), n)
        start = next((i+len(opening) for i in range(end) if tokens[i:i+len(opening)] == opening), 0)
        if end == n and n and tokens[-1] == getattr(tokenizer, "eos_token_id", None):
            end -= 1
        thinking = max(0, end - start)
    return UsageInfo(count, 0, n, n, thinking)


_FAST_HISTORY = HistoryResizeCache()


def route_profile(request, route, max_images, config=None):
    """The fast writer and decision heads share the trained window in dual mode."""
    from ..native_protocol import GROUNDING_VISUAL_PROFILE, VisualProfile, checkpoint_profile

    if request.domain == "grounding":
        profile = GROUNDING_VISUAL_PROFILE
    else:
        profile = checkpoint_profile(config) if config is not None else VisualProfile(max_images=max_images)
    options = dict(request.context.get("visual_profile", {}))
    override = options.pop("fast_max_images", None)
    if route == "fast" and (request.mode == "skycua_dual" or override is not None):
        options["max_images"] = override or min(options.get("max_images", profile.max_images), max_images)
    return replace(profile, **options)


def prompt_inputs(request, image, route, version, profile, config=None, *, variant="full"):
    """Resolve history and prompt options identically for HF and unexpanded vLLM prompts."""
    from ..native_protocol import XML_FORMATS, EpisodeEvent, fast_browser_feedback, handoff_options, parse_native_action

    context = request.context
    if "teacher_format" in context:
        if context["teacher_format"] != version or route != "native":
            raise ValueError("Frozen teacher format mismatch")
        frames = {f"history_{i}": decode_frame(f, _history=True) for i, f in enumerate(request.history_frames)}
        events = [EpisodeEvent(frames.get(h.frame_ref), h.accepted_route, h.native_response,
                               parse_native_action(request.domain, h.plan.raw_text),
                               execution_feedback=h.feedback) for h in request.history]
    else:
        events = history_events(request, tools=version in XML_FORMATS,
                                image_limit=profile.max_images - 1 if route == "fast" else None)
    if (route == "native" and context.get("actions_only_slow_history")
          and version not in XML_FORMATS and not context.get("preserve_thinking")):
        # Venus2 replays the entire raw response, even when preserve_thinking=False.
        # Project accepted actions only after parsing. Keep the original fast history intact.
        events = [replace(e, native_response_optional=None) for e in events]
    from ..native_protocol import execution_feedback
    feedback = execution_feedback(events, image, context.get("feedback", events[-1].execution_feedback if events else ""),
                                  receipts=profile.far_history_max_pixels is not None)
    if route == "fast":
        variant = context.get("fast_system_prompt_variant", context.get("system_prompt_variant",
                              getattr(config, "fast_system_prompt_variant", "compact")))
        if getattr(config, "fast_state_feedback", False):
            feedback = fast_browser_feedback(request.domain, events, image, feedback)
    else:
        variant = context.get("native_system_prompt_variant", context.get("variant",
                              getattr(config, "native_system_prompt_variant", variant)))
    handoff = handoff_options(config)
    handoff["slow_plan_handoff"] = (route == "native" and request.mode != "native_no_think"
                                    and context.get("slow_plan_handoff", handoff["slow_plan_handoff"]))
    return events, dict(route=route, history_cache=_FAST_HISTORY, format_version=version, **handoff,
                        system_prompt_variant=variant, episode_date=context.get("episode_date"),
                        notes=context.get("notes", ()), feedback=feedback,
                        instruction_mode=context.get("instruction_mode"),
                        preserve_thinking=route == "native" and context.get("preserve_thinking", False))


def compile_prompt(processor, config, request, image, route):
    from ..native_protocol import compile_venus2_native_prompt

    profile = route_profile(request, route, config.max_images, config)
    events, options = prompt_inputs(request, image, route, config.format_version, profile, config)
    return compile_venus2_native_prompt(
        processor, request.domain, request.task, image, events,
        enable_thinking=route == "native" and request.mode != "native_no_think",
        num_latent_slots=config.num_latent_slots, visual_profile=profile, **options,
    )


def verify_prompt_ids(request, actual):
    expected = request.context.get("expected_prompt_ids")
    if expected is not None and (actual is None or list(actual) != list(expected)):
        raise ValueError("Frozen teacher prompt mismatch: expanded token IDs differ from expected_prompt_ids")


def gate_scores(logits, patches=()):
    """Normalized worst endpoint entropy, operator entropy and top-two margin."""
    import torch

    p = logits.float().softmax(-1)
    entropy = -torch.special.xlogy(p, p).sum()
    best, runner_up = p.topk(2).values
    score = torch.maximum(1 - (best - runner_up), entropy / logits.isfinite().sum().clamp_min(2).log())
    for patch in patches:
        q = patch.float().softmax(-1)
        score = torch.maximum(score, -torch.special.xlogy(q, q).sum() / math.log(max(2, q.numel())))
    return torch.stack((entropy, score.clamp(0, 1))).tolist()


@contextmanager
def hf_sampling(request, version, device):
    """Isolate seeded generation from other calls on this replica."""
    import torch
    from .sampling import generation_options

    settings = generation_options(request, version)
    seed = settings.pop("seed", None)
    sample = settings["temperature"] > 0
    if settings.get("top_k") == -1:
        settings["top_k"] = 0
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices, enabled=sample and seed is not None):
        if sample and seed is not None:
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
        yield dict(do_sample=sample, **settings)


class HFBackend:
    def __init__(self, model, delta, device, teacher_format=None, max_model_len=131072):
        import torch

        from ..prompt_compiler import load_processor
        from ..unified_agent import UnifiedAgent

        self.device = torch.device(device)
        self.max_model_len = max_model_len
        self.processor = load_processor(str(model))
        self.native_only = not delta
        if delta:
            import json
            from pathlib import Path

            cfg = json.loads((Path(delta) / "config.json").read_text())["model"]
            self.agent = UnifiedAgent.load_checkpoint(
                str(model), delta, system_prompt_variant=cfg.get("fast_system_prompt_variant", "compact"),
                native_system_prompt_variant=cfg.get("native_system_prompt_variant", "full"),
            ).to(self.device).eval()
        else:
            raise ValueError("Supply a SkyCUA delta alongside the base model")

    def predict(self, request, image, route):
        import torch

        from ..native_policy import generation_finish_reason
        from ..native_protocol import XML_FORMATS, action_support
        from ..prompt_compiler import NON_PRECISION

        with torch.inference_mode(), ExitStack() as hooks:
            if route == "fast" and not action_support(
                request.domain, self.agent.config.action_version, request.context, request.capabilities
            ):
                return Prediction(finish="unsupported_action")
            start = time.perf_counter()
            from .sampling import default_budget
            prompt = compile_prompt(self.processor, self.agent.config, request, image, route)
            if route == "native" and "expected_prompt_ids" in request.context:
                verify_prompt_ids(request, prompt.input_ids[0].tolist())
            prompt = prompt.to(self.device)
            tok = self.processor.tokenizer
            count = prompt.input_ids.shape[1]
            preprocess = (time.perf_counter() - start) * 1000
            cuda = self.device.type == "cuda"
            if cuda:
                begin, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                stream = torch.cuda.current_stream(self.device)
                spans = {}

                def trace(name, module):
                    first, last = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

                    def before(*args):
                        if name not in spans:
                            first.record(stream)

                    def after(*args):
                        if name not in spans:
                            last.record(stream)
                            spans[name] = (first, last)

                    hooks.enter_context(module.register_forward_pre_hook(before))
                    hooks.enter_context(module.register_forward_hook(after))

                base = self.agent.base.model
                trace("vision", base.visual)
                trace("prefill", base.language_model)
                trace("head", self.agent.heads)
                begin.record(stream)
            wall = time.perf_counter()
            if route == "fast":
                out = self.agent.forward_step(
                    prompt,
                    tok,
                    domain=request.domain,
                    observable_state=request.context,
                    executor_capabilities=request.capabilities,
                    return_h_action=request.context.get("routing_policy") == "learned_gate",
                    max_new_tokens=request.max_new_tokens or 96,
                    on_prefill=(lambda: middle.record(stream)) if cuda else None,
                )
                n = out["decode_tokens"]
            else:
                budget = min(request.max_new_tokens or default_budget(request.mode),
                             getattr(self, "max_model_len", 131072) - count)
                if budget <= 0:
                    return Prediction(finish="length")
                with hf_sampling(request, self.agent.config.format_version, self.device) as settings:
                    ids = self.agent.generate_native(prompt, max_new_tokens=budget, **settings)
                n = ids.numel()
            if cuda:
                end.record(stream)
                end.synchronize()
            timing = TimingMs(
                **({key: a.elapsed_time(b) for key, (a, b) in spans.items()} if cuda else {}),
                preprocess=preprocess,
                model_total=begin.elapsed_time(end) if cuda else (time.perf_counter() - wall) * 1000,
                decode=middle.elapsed_time(end) if cuda and route == "fast" and n else None,
            )
            if route == "fast":
                action = out["action"]
                points = len(action.points) if action and action.kind not in NON_PRECISION else 0
                patches = out.get("decision_logits", ())[-2 * points :: 2] if points else ()
                entropy, score = gate_scores(out["op_logits"], patches)
                return Prediction(
                    action=out["action"],
                    plan_event_index=getattr(prompt, "plan_event_index", None),
                    plan_visible=getattr(prompt, "plan_visible", False),
                    retained_plan_tokens=getattr(prompt, "retained_plan_tokens", 0),
                    raw=tok.decode(out["token_ids"], skip_special_tokens=False,
                                   clean_up_tokenization_spaces=False) if n and "token_ids" in out else None,
                    finish=out.get("finish_reason"),
                    generated_ids=tuple(out.get("token_ids", ())) if request.return_token_ids else None,
                    h_action=out.get("h_action"), op_logits=out["op_logits"], spatial_logits=tuple(patches),
                    entropy=entropy,
                    uncertainty=score,
                    usage=UsageInfo(count, n, 0, n),
                    timing=timing,
                )
            ids = ids.cpu().tolist()
            raw = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            return Prediction(
                raw=raw,
                agent_venus=self.agent.config.format_version in XML_FORMATS,
                finish=generation_finish_reason(tok, ids),
                generated_ids=tuple(ids) if request.return_token_ids else None,
                usage=native_usage(tok, count, ids, request.mode),
                timing=timing,
            )


def _sum_measured(a, b):
    return None if a is None or b is None else a + b


def _combine(previous: ActResult, latest: ActResult) -> ActResult:
    """Keep only the latest payload, charging all measured work, including retries."""
    def summed(a, b):
        return replace(b, **{f.name: _sum_measured(getattr(a, f.name), getattr(b, f.name))
                             for f in fields(b)})
    return replace(latest, usage=summed(previous.usage, latest.usage),
                   timing_ms=summed(previous.timing_ms, latest.timing_ms))


def _plan(prediction, request, route):
    reason = prediction.finish or ""
    if failure := finish_failure(reason):
        return ActionPlan(raw_text=prediction.raw), failure, reason
    try:
        if route == "fast":
            if prediction.action is None:
                raise ValueError(reason or "No fast action")
            plan = fast_plan(prediction.action, request.domain)
        else:
            plan = parse_native(
                prediction.raw or "", request.domain, agent_venus=prediction.agent_venus,
                thinking=request.mode in ("native_think", "skycua_dual"),
            )
    except (ValueError, SyntaxError, TypeError) as exc:
        kind = "unsupported_action" if "unsupported" in str(exc).lower() else "invalid_model_output"
        return ActionPlan(raw_text=prediction.raw), kind, str(exc)
    if request.capabilities is not None:
        unsupported = [a.kind for a in plan.actions if a.kind not in request.capabilities]
        if unsupported:
            return ActionPlan(raw_text=plan.raw_text), "unsupported_action", ", ".join(unsupported)
    return plan, None, None


def _budget(request, max_escalations):
    state = request.routing
    cap = min((n for n in (max_escalations, state.max_slow_steps_per_ep) if n), default=0)
    remaining = cap - state.escalations_used if cap else math.inf
    verify = request.mode == "skycua_dual" and state.verify_before_finish
    # Reserve the final capped slow turn for verification, including its retry.
    return remaining, verify, request.mode == "skycua_dual" and remaining > int(verify)


@dataclass(frozen=True)
class SlowTurn:
    """Serializable continuation. Keep frames in the caller and tensors on the fast replica."""
    reason: str
    fast: ActResult | None = None
    gate_options: dict | None = None

    def request(self, original):
        request = replace(original, **self.gate_options) if self.gate_options else original
        if (original.mode == "skycua_dual" and original.domain == "desktop"
                and original.context.get("slow_plan_handoff")
                and not original.context.get("repeat_stall_native")
                and not original.context.get("preserve_thinking")
                and original.context.get("routing_policy") != "learned_gate"
                and self.gate_options is None):
            # Mark before conversion to native_think and before the verifier disables handoff.
            request = replace(request, context=dict(request.context, actions_only_slow_history=True))
        # Desktop completion checks must verify evidence, not plan another handoff.
        if (self.reason == "verify_finish" and self.gate_options is None
                and original.mode == "skycua_dual" and original.domain == "desktop"
                and original.context.get("slow_plan_handoff")
                and original.context.get("routing_policy") != "learned_gate"):
            from ..native_protocol import FINISH_VERIFICATION

            task = request.task.removesuffix(FINISH_VERIFICATION) + FINISH_VERIFICATION
            return replace(request, task=task, context=dict(request.context, slow_plan_handoff=False))
        return request

    def retry(self, request, slow):
        from .sampling import default_budget

        if self.reason.startswith("native_") or slow.failure_kind != "truncated_output":
            return None
        limit = request.max_new_tokens or default_budget(request.mode)
        if self.reason == "verify_finish":
            return replace(request, max_new_tokens=min(8192, max(4096, 2 * limit)))
        if limit < 4096:
            return replace(request, max_new_tokens=4096)
        return None

    def finish(self, request, slow, retry=None, retried=None):
        fast = self.fast
        attempted = ("fast", "native") if fast else ("native",)
        metadata = dict(fast.metadata) if fast else {}
        if retry is not None:
            slow = _combine(slow, retried)
            attempted += ("native",)
            metadata["slow_retry_max_new_tokens"] = retry.max_new_tokens
        route = replace(fast.route if fast else RouteInfo(), attempted=attempted,
                        accepted="native", reason=self.reason)
        measured = _combine(fast, slow) if fast else slow
        # Grounding scores the answer boundary itself. An unchecked terminal
        # must never be executed, even after a second truncated verification.
        if (fast and fast.status == "ok" and self.reason != "verify_finish"
                and request.domain != "grounding" and slow.failure_kind in OUTPUT_FAILURES):
            return replace(fast, route=replace(route, accepted="fast", fallback=True),
                           usage=measured.usage, timing_ms=measured.timing_ms,
                           failure_kind=slow.failure_kind, metadata=metadata)
        return replace(measured, route=route, metadata=metadata)


def direct_slow(request, max_escalations):
    """Only a learned gate needs replica-local validation before forced routing."""
    if request.context.get("routing_policy") == "learned_gate":
        return None
    if request.mode.startswith("native_"):
        return SlowTurn(request.mode)
    if request.routing.sticky_remaining and _budget(request, max_escalations)[2]:
        return SlowTurn("sticky")
    return None


class LocalPolicy:
    """One resident, unmerged model. A backend implements predict(request, image, route)."""

    @classmethod
    def from_pretrained(cls, directory, **kwargs):
        """Load both paths from a complete local SkyCUA model."""
        from ..bundle import resolve_model
        base, policy = resolve_model(directory)
        return cls(str(base), policy, **kwargs)

    def __init__(
        self,
        model=None,
        delta=None,
        *,
        device="cuda",
        backend=None,
        think_gate=None,
        think_gate_threshold=None,
        gate_feature_schema=None,
        gate_eval_mode="calibrated_deterministic_gate",
        teacher_format=None,
        max_model_len=131072,
        entropy_threshold=0.8,
        max_escalations=None,
    ):
        self._lock = threading.Lock()
        self.entropy_threshold = entropy_threshold
        self.max_escalations = max_escalations
        if backend is None:
            if not model:
                raise ValueError("Supply a model path")
            try:
                backend = HFBackend(model, delta, device, teacher_format, max_model_len)
            except ImportError as exc:
                raise ImportError(f"Install skycua[inference] to load the HF backend ({exc})") from exc
        self.backend = backend
        self.gate_eval_mode = gate_eval_mode
        self.gates = {}
        if think_gate is not None or think_gate_threshold is not None:
            raise ValueError("Learned gates are outside the SkyCUA recipe")

    def capabilities(self):
        backend = self.backend
        fast = getattr(backend, "fast", None)
        cfg = getattr(fast, "cfg", None) or getattr(getattr(backend, "agent", None), "config", None)
        version = getattr(backend, "format_version", None) or getattr(cfg, "format_version", None)
        cache = getattr(backend, "prefix_cache_enabled", False) or getattr(backend, "options", {}).get(
            "enable_prefix_caching", False)
        supports_teacher = bool(version and version != "legacy")
        info = dict(supports_return_token_ids=supports_teacher, supports_expected_prompt_ids=supports_teacher,
                    prefix_cache_enabled=bool(cache), teacher_formats=[version] if supports_teacher else [],
                    think_gate_domains=sorted(self.gates),
                    think_gates={d: dict(sha256=g.sha256, threshold=g.threshold, max_steps=g.horizon,
                                         gate_feature_schema=g.head.gate_feature_schema, gate_temperature=g.temperature,
                                         gate_eval_mode=self.gate_eval_mode)
                                 for d, g in self.gates.items()})
        if supports_teacher:
            from ..native_protocol import handoff_options
            info.update(format_version=version, teacher_format=version, supports_slow_plan_handoff=True,
                        **handoff_options(cfg))
        if cfg and not getattr(backend, "native_only", False):
            from dataclasses import asdict
            from ..native_protocol import checkpoint_profile
            info["visual_profile"] = asdict(checkpoint_profile(cfg))
            info["native_system_prompt_variant"] = getattr(cfg, "native_system_prompt_variant", "full")
        return info

    def act(self, request: ActRequest) -> ActResult:
        return self._run(request, self._act)

    def probe(self, request: ActRequest) -> ActResult | SlowTurn:
        return self._run(request, self._probe)

    def _run(self, request, step):
        validate(request)
        if getattr(self.backend, "native_only", False) is True and not request.mode.startswith("native_"):
            raise ValueError("Raw base models support only native_think and native_no_think")
        start = time.perf_counter()
        image = decode_frame(request.observation)
        decoded = (time.perf_counter() - start) * 1000
        with self._lock:
            result = step(request, image)
        fast_or_final = result.fast if isinstance(result, SlowTurn) else result
        if fast_or_final is None or fast_or_final.timing_ms.preprocess is None:
            return result
        timing = fast_or_final.timing_ms
        updated = replace(fast_or_final, timing_ms=replace(timing, preprocess=timing.preprocess + decoded))
        return replace(result, fast=updated) if isinstance(result, SlowTurn) else updated

    def _act(self, request, image):
        turn = self._probe(request, image)
        if isinstance(turn, ActResult):
            return turn

        def generate(req):
            prediction = self.backend.predict(req, image, "native")
            return self._result(req, prediction, RouteInfo(("native",), "native", req.mode),
                                *_plan(prediction, req, "native"), {})

        slow_request = turn.request(request)
        slow = generate(slow_request)
        retry = turn.retry(slow_request, slow)
        return turn.finish(request, slow, retry, generate(retry) if retry else None)

    def _probe(self, request, image):
        if direct := direct_slow(request, self.max_escalations):
            return direct
        gate = None
        metadata = {}
        if request.context.get("routing_policy") == "learned_gate":
            gate = self.gates.get(request.domain)
            if gate is None:
                raise ValueError(f"No learned gate loaded for {request.domain}")
            if request.mode != "skycua_dual":
                raise ValueError("Learned gate requires skycua_dual")
            request = gate.prepare(request, self.max_escalations)
            mode = request.context.get("gate_eval_mode", self.gate_eval_mode)
            metadata = dict(gate_executed=False, gate_voluntary=False, gate_domain=request.domain,
                            gate_feature_schema=gate.head.gate_feature_schema, gate_temperature=gate.temperature,
                            gate_sha256=gate.sha256, gate_threshold=gate.effective_threshold(request), gate_eval_mode=mode)
        state = request.routing
        remaining, verify, dual = _budget(request, self.max_escalations)
        reason = "fast_default"
        uncertainty = None
        prediction = self.backend.predict(request, image, "fast")
        metadata.update(plan_visible=prediction.plan_visible, plan_event_index=prediction.plan_event_index,
                        retained_plan_tokens=prediction.retained_plan_tokens)
        plan, failure, message = _plan(prediction, request, "fast")
        entropy = prediction.entropy
        if entropy is not None and not math.isfinite(entropy):
            entropy = None
            plan, failure, message = ActionPlan(), "invalid_model_output", "Nonfinite action distribution"
        score = prediction.uncertainty if prediction.uncertainty is not None else entropy
        if prediction.uncertainty is not None and math.isfinite(prediction.uncertainty):
            uncertainty = prediction.uncertainty
        if failure:
            reason = failure
        elif verify and plan.terminal == "finished":
            # A previous native action, stall, or sticky trigger cannot
            # certify completion on the current screen. Never execute an
            # unchecked 'finished' terminal. Do NOT intercept 'infeasible':
            # Fast's infeasible detector has 92-100% precision, whereas frozen
            # native slow models (including XML schemas lacking Fail) score 0/14.
            dual = remaining > 0
            if dual:
                reason = "verify_finish"
            else:
                reason = "budget_exhausted"
                plan, failure, message = ActionPlan(), "unsupported_action", "Finish verification budget exhausted"
        elif not dual:
            reason = "budget_exhausted"
        elif gate and state.sticky_remaining:
            reason = "sticky"
        elif gate and request.context.get("slow_first_step") and not request.history:
            reason = "slow_first_step"
        elif state.stall_detected:
            reason = "stall"
        elif gate is not None:
            from ..routing_features import gate_trigger
            metadata.update(gate.score(request, prediction), gate_voluntary=True)
            if gate_trigger(metadata["gate_score"], metadata["gate_threshold"], mode,
                            request.context.get("gate_seed", 42), request.task, request.step):
                reason = "learned_gate"
        elif score is not None and (not math.isfinite(score) or score > self.entropy_threshold):
            reason = "uncertainty"
        if gate and not metadata["gate_voluntary"]:
            metadata["gate_skip_reason"] = "budget_exhausted" if not dual else ("invalid_fast" if failure else reason)
        route = RouteInfo(reason=reason if dual or failure else "fast_default",
                          entropy=entropy, uncertainty=uncertainty)
        fast = self._result(request, prediction, route, plan, failure, message, metadata)
        if not dual or reason == "fast_default" or failure in INFRA_FAILURES:
            return fast
        options = None
        if gate:
            mode = "native_no_think" if request.context.get("native_mode") == "native_no_think" else request.mode
            options = dict(mode=mode, context=request.context, routing=request.routing,
                           max_new_tokens=request.max_new_tokens)
        return SlowTurn(reason, fast, options)

    @staticmethod
    def _result(request, prediction, route, plan, failure, message, metadata):
        return ActResult(
            "error" if failure else "ok",
            plan,
            route,
            prediction.usage,
            prediction.timing,
            request.request_id,
            request.profile,
            failure,
            message,
            raw_model_output=prediction.raw_model_output,
            finish_reason=prediction.finish_reason or ("error" if failure else "completed"),
            metadata=metadata,
            generated_ids=prediction.generated_ids if request.return_token_ids else None,
        )
