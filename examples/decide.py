"""Predict a GUI action from one local PNG. Never execute the prediction."""
from pathlib import Path
import argparse
import json
import struct
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skycua.serving import ActRequest, LocalPolicy, ObservationFrame, RoutingState


def request(task, png, domain="desktop", *, history=(), frames=(), stall=False):
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Expected a PNG screenshot")
    if len(frames) != min(9, len(history)):
        raise ValueError("Supply the last nine pre-action frames, or all frames if fewer")
    width, height = struct.unpack(">II", png[16:24])
    return ActRequest(task, domain, ObservationFrame(width, height, data=png),
                      history=tuple(history), history_frames=tuple(frames), step=len(history),
                      context={"slow_plan_handoff":True, "preserve_thinking":False},
                      routing=RoutingState(stall_detected=stall, verify_before_finish=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("task")
    parser.add_argument("--domain", choices=["desktop","browser","mobile"], default="desktop")
    args = parser.parse_args()
    req = request(args.task, args.image.read_bytes(), args.domain)
    policy = LocalPolicy.from_pretrained(args.model, device="cuda", entropy_threshold=.8)
    result = policy.act(req)
    if result.status != "ok":
        raise SystemExit(result.failure_kind or "Inference failed")
    print(json.dumps(dict(route=result.route.accepted, reason=result.route.reason,
                          terminal=result.plan.terminal, actions=[a.to_dict() for a in result.plan.actions]),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
