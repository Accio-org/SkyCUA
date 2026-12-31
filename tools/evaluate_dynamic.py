"""Run a SkyCUA HTTP policy against locally installed interactive benchmarks."""
import argparse
from collections import deque
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from skycua.serving import HistoryItem, HttpPolicy, RoutingState
from skycua.serving.types import ActionPlan, AtomicAction
from examples.decide import request
from tools.dynamic.environments import DEFAULTS, DOMAINS, environment, episode, load_tasks


def equivalent(left, right):
    if len(left.actions) == len(right.actions) == 1:
        a, b = left.actions[0], right.actions[0]
        if a.kind == b.kind and a.kind.endswith("click") and a.point and b.point:
            return a.button == b.button and max(abs(x-y) for x,y in zip(a.point, b.point)) <= .025
    return tuple(replace(a, raw_args={}) for a in left.actions) == tuple(
        replace(a, raw_args={}) for a in right.actions)


def routing(history, unchanged, slow):
    recent = []
    for event in reversed(history):
        if event.accepted_route != "fast":
            break
        recent.append(event.plan)
    repeats = 0
    for left, right in zip(recent, recent[1:]):
        if not equivalent(left, right):
            break
        repeats += 1
    if len(recent) >= 4 and equivalent(recent[0], recent[2]) and equivalent(recent[1], recent[3]):
        repeats = max(1, repeats)
    count = max(unchanged, repeats)
    return RoutingState(escalations_used=slow, verify_before_finish=True, stall_detected=count > 0,
                        stall_count=count, same_frame_count=unchanged, repeat_action_count=repeats)


def run_episode(name, task, ops, policy, budget, *, mode="dual"):
    observe, execute, grade = ops
    history, frames, turns = [], deque(maxlen=9), []
    episode_id = uuid4().hex
    slow = unchanged = operations = 0
    started = time.perf_counter()
    reason = "step_limit"
    for step in range(budget):
        png = observe()
        if png is None:
            reason = "environment_complete"
            break
        if policy is None:
            # Smoke test an actual operation and the verifier without calling a model.
            execute(ActionPlan((AtomicAction("click", point=(.5, .5)),)))
            observe()
            reason = "environment_check"
            break
        same = bool(frames and frames[-1].data == png)
        unchanged = unchanged + 1 if same and history[-1].accepted_route == "fast" else 0
        req = request(task["instruction"], png, DOMAINS[name], history=history, frames=frames)
        context = dict(req.context, screen_unchanged=same, fast_system_prompt_variant="compact",
                       native_system_prompt_variant="full", visual_profile=dict(
                           max_images=10, min_pixels=65536, max_pixels=2073600, history_max_pixels=589824,
                           far_history_max_pixels=131072, recent_history_frames=1))
        if name == "webgames":
            context.update(platform="game", benchmark="webgames")
        req = replace(req, request_id=uuid4().hex, episode_id=episode_id, context=context,
                      mode={"dual": "skycua_dual", "fast": "skycua_fast", "native": "native_think"}[mode],
                      routing=routing(history, unchanged, slow) if mode == "dual" else RoutingState())
        result = policy.act(req)
        if result.status != "ok":
            raise RuntimeError(result.failure_kind or "Policy request failed")
        plan, route = result.plan, result.route
        if not plan.actions and not plan.terminal:
            raise ValueError("Empty action plan")
        slow += int("native" in route.attempted)
        count = sum(a.repeat for a in plan.actions)
        turns.append(dict(route=route.accepted, reason=route.reason, actions=[a.kind for a in plan.actions],
                          model_ms=result.timing_ms.model_total))
        if operations + count > budget * 4:
            reason = "operation_limit"
            break
        done = execute(plan)
        operations += count
        if done or plan.terminal:
            reason = plan.terminal or "environment_complete"
            break
        frames.append(req.observation)
        history.append(HistoryItem(step, route.accepted, plan,
                                   native_response=plan.raw_text if route.accepted == "native" else None))
    score = float(grade())
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Grader must return a finite score between zero and one")
    return dict(id=task["id"], score=score, reason=reason, steps=len(turns), slow_turns=slow,
                operations=operations, turns=turns, seconds=time.perf_counter()-started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", choices=DEFAULTS)
    p.add_argument("root", type=Path)
    p.add_argument("--endpoint", default="http://127.0.0.1:8000")
    p.add_argument("--mode", choices=("fast", "dual", "native"), default="dual")
    p.add_argument("--limit", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--output", type=Path)
    p.add_argument("--provider", default="vmware")
    p.add_argument("--vm")
    p.add_argument("--pause", type=float, default=5.0)
    checks = p.add_mutually_exclusive_group()
    checks.add_argument("--check", action="store_true", help="Validate task IDs and local files only")
    checks.add_argument("--check-env", action="store_true", help="Run a center click and grade the first task")
    args = p.parse_args()
    if any(v is not None and v <= 0 for v in (args.steps, args.limit)) or not 0 <= args.pause <= 60:
        p.error("Steps and limit must be positive. Pause must be between 0 and 60 seconds.")
    name = args.benchmark
    tasks = load_tasks(name, args.root.resolve())
    if args.check:
        print(json.dumps(dict(benchmark=name, distinct_tasks=len(tasks))))
        return
    from contextlib import nullcontext
    if not args.check_env and args.output is None:
        p.error("Specify a new --output JSONL file")
    subset = tasks[:1 if args.check_env else args.limit]
    budget = args.steps or DEFAULTS[name][1]
    scores = {}
    with (nullcontext() if args.check_env else HttpPolicy(args.endpoint)) as policy:
        if policy is not None and not policy.ready().get("ready"):
            raise RuntimeError("SkyCUA service is not ready")
        with environment(args) as env, (nullcontext() if args.check_env else args.output.open("x")) as out:
            for task in subset:
                with episode(args, env, task) as ops:
                    row = run_episode(name, task, ops, policy, budget, mode=args.mode)
                if args.check_env:
                    print(json.dumps(dict(benchmark=name, environment_check="passed")))
                    return
                scores[row["id"]] = row["score"]
                print(json.dumps(dict(benchmark=name, mode=args.mode, max_steps=budget, **row)),
                      file=out, flush=True)
    if set(scores) != {t["id"] for t in subset}:
        raise RuntimeError("Incomplete run")
    print(json.dumps(dict(benchmark=name, mode=args.mode, tasks=len(scores),
                          full_split=len(scores)==len(tasks), mean_score=sum(scores.values())/len(scores))))


if __name__ == "__main__":
    main()
