"""Ask a local SkyCUA server for one action at a time."""
import argparse
from collections import deque
from dataclasses import replace
import json
from pathlib import Path
from uuid import uuid4

from skycua.serving import HistoryItem, HttpPolicy
if __package__:
    from .decide import request
else:
    from decide import request


class Session:
    """Record a turn only after the application has executed it."""

    def __init__(self, policy, task, domain="desktop"):
        self.policy = policy
        self.task = task
        self.domain = domain
        self.episode = uuid4().hex
        self.frames = deque(maxlen=9)
        self.history = []
        self.pending = None

    def predict(self, png, *, stall=False):
        req = request(self.task, png, self.domain, history=self.history, frames=self.frames, stall=stall)
        self.pending = None
        result = self.policy.act(replace(req, episode_id=self.episode, request_id=uuid4().hex))
        if result.status != "ok":
            raise RuntimeError(result.failure_kind or "Prediction failed")
        if result.plan.actions and not result.plan.terminal:
            self.pending = (req.observation, result)
        return result

    def record_execution(self, feedback=""):
        if self.pending is None:
            raise RuntimeError("No pending operation")
        frame, result = self.pending
        self.frames.append(frame)
        self.history.append(HistoryItem(len(self.history), result.route.accepted,
                                        result.plan, feedback=feedback,
                                        native_response=result.plan.raw_text if result.route.accepted=="native" else None))
        self.pending = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("task")
    parser.add_argument("--domain", choices=("desktop", "browser", "mobile"), default="desktop")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    with HttpPolicy(args.endpoint) as client:
        session = Session(client, args.task, args.domain)
        result = session.predict(args.image.read_bytes())
    print(json.dumps(dict(route=result.route.accepted, reason=result.route.reason,
                          terminal=result.plan.terminal, actions=[a.to_dict() for a in result.plan.actions]),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
