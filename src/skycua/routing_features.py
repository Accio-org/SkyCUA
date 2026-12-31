"""Shared routing features for native evaluators and WebArena training."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor


GATE_FEATURE_NAMES = (
    "op_prob",
    "op_entropy",
    "patch_prob",
    "patch_entropy",
    "is_loop",
    "loop_count_norm",
    "step_ratio",
    "screen_unchanged",
)
GATE_FEATURE_NAMES_V2 = GATE_FEATURE_NAMES + ("has_visible_plan", "plan_age_norm", "slow_budget_used_ratio")
GATE_FEATURE_NAMES_V3 = GATE_FEATURE_NAMES_V2 + (
    "proposes_terminal", "recent_slow_failure_rate", "steps_since_last_progress",
)
GATE_SCHEMAS = {"runtime-8-v1": GATE_FEATURE_NAMES, "runtime-11-v2": GATE_FEATURE_NAMES_V2,
                "runtime-14-v3": GATE_FEATURE_NAMES_V3}


def calibrated_threshold(scores, target_rate):
    """Top-k decision boundary for >=. Equal scores stay together, never split by jitter."""
    if not 0 < target_rate < 1:
        raise ValueError("Expected a voluntary rate strictly between zero and one")
    values = sorted(map(float, scores), reverse=True)
    if not values or not all(0 <= p <= 1 for p in values):
        raise ValueError("Expected nonempty finite gate probabilities")
    k = max(1, round(target_rate * len(values)))
    # Use the nearest achievable positive count at a tie.
    count = min((i for i in range(1, len(values)+1)
                 if i == len(values) or values[i] != values[i-1]), key=lambda i: abs(i-k))
    if count == len(values):
        return values[-1]
    return (values[count-1] + values[count]) / 2


def intervention_features(terminal, failures, fast_steps):
    """Fraction of last five attempts rejected and fast steps since verified progress or a plan."""
    recent = failures[-5:]
    return (float(terminal), sum(recent) / max(1, len(recent)), min(max(fast_steps, 0), 10) / 10.)


def gate_trigger(probability, threshold, mode, seed, task, step):
    if mode == "sampled_gate":
        import random
        return random.Random(f"{seed}:{task}:{step}").random() < probability
    if mode not in ("deterministic_gate", "calibrated_deterministic_gate"):
        raise ValueError("Unknown gate evaluation mode")
    return probability >= threshold


def normalized_spatial_entropy(patches):
    """Maximum endpoint patch entropy as a fraction of the grid maximum."""
    entropy = -(patches * patches.clamp_min(torch.finfo(patches.dtype).tiny).log()).sum(-1)
    return (entropy.max() / math.log(max(2, patches.shape[-1]))).clamp(0., 1.)


def canonical_action_key(domain, action):
    from .native_protocol import native_from_fast, parse_native_action
    from .unified_actions import UnifiedAction
    if isinstance(action, UnifiedAction):
        action = native_from_fast(domain, action)
    elif isinstance(action, str):
        action = parse_native_action(domain, action)
    args = tuple(sorted((k, tuple(round(c) for c in v) if k in ("point", "box", "start", "end")
                         else tuple(v) if isinstance(v, list) else v) for k, v in action.kwargs.items()))
    return action.name, args, tuple(canonical_action_key(domain, a) for a in action.actions)


def runtime_features(domain, action, events, stats, max_steps, unchanged, device=None, *,
                     schema="runtime-8-v1", prompt=None, slow_attempts=0, effective_cap=0,
                     recent_slow_failures=None, steps_since_last_progress=None):
    from .prompt_compiler import repeated_action
    history = [canonical_action_key(domain, e.canonical_action) for e in events]
    key = canonical_action_key(domain, action)
    base = extract_gate_features(stats["op_prob"], stats["op_entropy"], stats["patch_prob"],
                                 stats["spatial_entropy"], repeated_action(history, key),
                                 loop_count=history.count(key), step_idx=len(history)+1,
                                 max_steps=max_steps, screen_unchanged=unchanged, device=device)
    if schema == "runtime-8-v1":
        return base
    if schema not in GATE_SCHEMAS:
        raise ValueError("Unknown gate feature schema")
    visible = bool(getattr(prompt, "plan_visible", False))
    age = len(events) - 1 - prompt.plan_event_index if visible else 0
    used = min(slow_attempts / effective_cap, 1.) if effective_cap > 0 else 0.
    extra = [float(visible), min(max(age, 0), 5) / 5., used]
    if schema == "runtime-14-v3":
        terminal = key[0] in ("Finished", "Fail") or getattr(action, "kind", None) in ("done", "fail")
        if steps_since_last_progress is None:
            steps_since_last_progress = 0
            for event in reversed(events):
                if event.accepted_route == "native" or getattr(event, "verified_progress", False):
                    break
                steps_since_last_progress += 1
        if recent_slow_failures is None:
            # Older request histories omit rejected proposals and their ordering.
            # Their attempt and acceptance totals still determine the episode rate.
            accepted = sum(e.accepted_route == "native" for e in events)
            rate = max(0, slow_attempts - accepted) / max(slow_attempts, 1)
            recent_slow_failures = (rate,)
        extra.extend(intervention_features(terminal, recent_slow_failures, steps_since_last_progress))
    return torch.cat((base, base.new_tensor(extra)))


def extract_gate_features(
    op_prob: float = 0.0,
    op_entropy: float = 0.0,
    patch_prob: float = 1.0,
    patch_entropy: float = 0.0,
    is_loop: float | bool = 0.0,
    loop_count_norm: float = 0.0,
    step_ratio: float = 0.0,
    screen_unchanged: float | bool = 0.0,
    *,
    loop_count: float | None = None,
    step_idx: float | None = None,
    max_steps: float = 25.0,
    loop_count_scale: float = 5.0,
    device: Any = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build the normalized 8-d runtime feature vector for the think gate.

    Raw ``loop_count`` / ``step_idx`` may be passed as keyword arguments to
    derive the two normalized fields automatically; otherwise the canonical
    ``[op_prob, op_entropy, patch_prob, patch_entropy, is_loop,
    loop_count_norm, step_ratio, screen_unchanged]`` order is accepted directly.
    """
    def _finite(x: float, default: float = 0.0) -> float:
        x = float(x)
        return x if math.isfinite(x) else default

    def _prob(x: float) -> float:
        return max(0.0, min(1.0, _finite(x)))

    if loop_count is not None:
        scale = max(float(loop_count_scale), 1e-6)
        loop_count_norm = _finite(loop_count) / scale
    if step_idx is not None:
        denom = max(_finite(max_steps), 1e-6)
        step_ratio = _finite(step_idx) / denom
    values = [
        _prob(op_prob),
        max(0.0, _finite(op_entropy)),
        _prob(patch_prob),
        max(0.0, _finite(patch_entropy)),
        1.0 if bool(is_loop) else 0.0,
        max(0.0, min(1.0, _finite(loop_count_norm))),
        max(0.0, min(1.0, _finite(step_ratio))),
        1.0 if bool(screen_unchanged) else 0.0,
    ]
    return torch.tensor(values, dtype=dtype, device=device)
