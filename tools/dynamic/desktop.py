"""Translate policy operations to OSWorld computer_13 actions."""
import base64
import struct
import time

from skycua.serving.actions import typing_events
from skycua.unified_actions import desktop_key
from .actions import as_plan, operations


def normalize_key(raw):
    return "delete" if raw.casefold() == "forwarddelete" else desktop_key(raw)


def _desktop_type(send, action):
    if action.clear:
        send("HOTKEY", keys=["ctrl", "a"])
    if not action.text and not action.enter:
        send("WAIT")
    for text in typing_events(action, desktop=True):
        if text is None:
            send("PRESS", key="enter")
        else:
            send("TYPING" if text.isascii() else "TYPING_UNICODE", text=text)


def translate_plan_to_osworld_steps(plan, width=1920, height=1080):
    """Translate a complete turn before dispatch. Never project to a smaller action vocabulary."""
    plan = as_plan(plan, "desktop")
    steps = []

    def send(op, **parameters):
        steps.append(dict(action_type=op, parameters=parameters))

    def position(pt):
        if pt is None:
            raise ValueError("Missing desktop point")
        return dict(x=min(width-1, int(pt[0]*width)), y=min(height-1, int(pt[1]*height)))

    for a in operations(plan):
        k = a.kind
        pos = position(a.point) if a.point is not None else {}
        button = a.button or {"right_click": "right", "middle_click": "middle"}.get(k, "left")
        if k in ("click", "right_click", "middle_click", "double_click", "triple_click"):
            send("CLICK", **pos, button=button, num_clicks={"double_click": 2, "triple_click": 3}.get(k, 1))
        elif k == "hover":
            send("MOVE_TO", **position(a.point))
        elif k in ("drag", "mouse_down", "mouse_up", "long_press", "scroll", "swipe"):
            if pos:
                send("MOVE_TO", **pos)
            if k == "drag":
                send("DRAG_TO", **position(a.end_point))
            elif k == "long_press":
                send("MOUSE_DOWN", button=button)
                send("SLEEP", seconds=(a.duration_ms if a.duration_ms is not None else 600)/1000)
                send("MOUSE_UP", button=button)
            elif k in ("scroll", "swipe"):
                if a.direction not in ("up", "down", "left", "right"):
                    raise ValueError("Missing scroll direction")
                axis = "dy" if a.direction in ("up", "down") else "dx"
                send("SCROLL", **{axis: (3 if a.amount is None else a.amount) * (1 if a.direction in ("up", "right") else -1)})
            else:
                send(k.upper(), button=button)
        elif k in ("key", "hotkey", "key_down", "key_up"):
            keys = a.keys or tuple((a.key or "").split("+"))
            keys = [normalize_key(key) for key in keys]
            if k == "hotkey":
                send("HOTKEY", keys=keys)
            else:
                for key in keys:
                    send("PRESS" if k == "key" else k.upper(), key=key)
        elif k == "type" and not a.select:
            if pos:
                send("CLICK", **pos, button="left", num_clicks=1)
            _desktop_type(send, a)
        elif k == "copy":
            send("SET_CLIPBOARD", text=a.text or "")
        elif k == "wait" and a.duration_ms is not None:
            send("SLEEP", seconds=a.duration_ms/1000)
        elif k in ("wait", "screenshot"):
            send("WAIT")
        elif k in ("navigate_back", "navigate_home", "open_app"):
            if k == "open_app":
                send("HOTKEY", keys=["alt", "f2"])
                send("SLEEP", seconds=.4)
                send("TYPING" if a.app.isascii() else "TYPING_UNICODE", text=a.app)
                send("PRESS", key="enter")
            elif k == "navigate_home":
                send("PRESS", key="win")
            else:
                send("HOTKEY", keys=["alt", "left"])
        else:
            raise ValueError(f"Unsupported desktop operation {k}")
    if plan.terminal:
        send({"finished": "DONE", "infeasible": "FAIL",
              "needs_user": "NEEDS_USER"}[plan.terminal])
    if not steps:
        raise ValueError("Empty desktop plan")
    return steps


class Desktop:
    """Use only the benchmark VM controller for desktop interaction."""
    def __init__(self, env, config, pause):
        self.env, self.pause = env, pause
        self.png = env.reset(task_config=config)["screenshot"]

    def observe(self):
        return self.png

    def step(self, plan):
        width, height = struct.unpack(">II", self.png[16:24])
        steps = translate_plan_to_osworld_steps(plan, width, height)
        for index, step in enumerate(steps):
            kind = step["action_type"]
            if kind == "NEEDS_USER":
                return True
            if kind in ("TYPING_UNICODE", "SET_CLIPBOARD"):
                # Only a fixed clipboard operation runs in the guest. Text is opaque data.
                payload = base64.b64encode(step["parameters"]["text"].encode())
                command = (
                    "import base64, subprocess\n"
                    "subprocess.run(['xclip', '-selection', 'clipboard', '-target', 'UTF8_STRING'], "
                    f"input=base64.b64decode({payload!r}), stdout=subprocess.DEVNULL, "
                    "stderr=subprocess.DEVNULL, check=True, timeout=5)\n"
                )
                self.env.controller.execute_python_command(command)
                if kind == "SET_CLIPBOARD":
                    continue
                step = dict(action_type="HOTKEY", parameters={"keys": ["ctrl", "v"]})
            if kind == "SLEEP":
                time.sleep(min(30, step["parameters"]["seconds"]))
                continue
            obs, _, done, _ = self.env.step(step, pause=self.pause if index == len(steps) - 1 else 0)
            self.png = obs["screenshot"]
            if done:
                return True
        return False

    def grade(self):
        return float(self.env.evaluate())
