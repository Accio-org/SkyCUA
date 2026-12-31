"""Agent-Venus desktop codebook and screenshot-only benchmark adapters.

No network, model or executor state. A turn is validated in full before dispatch.
"""
from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re

from jsonschema import Draft202012Validator
from PIL import Image

ASSETS = Path(__file__).with_name("agent_venus_assets")
HASHES = {
    "system.txt": "1f3fe5fffc80cbd9555b3d1ab63a7f2463aa5587c6b1e154d0983fb4d46e4f50",
    "tools.json": "4896452186e7d89d842e9f2eb79d3a86b367b55d1db29b645dc1e89194c57280",
    "settings.json": "c3f272ca0d8ff0909f8e21b49c411f828867173381a6228f6b267942164fd808",
}


def asset(name):
    data = (ASSETS / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError("Changed Agent-Venus asset " + name)
    return data.decode()


SYSTEM = asset("system.txt")
TOOLS = json.loads(asset("tools.json"))
SETTINGS = json.loads(asset("settings.json"))
SCHEMAS = {t["function"]["name"]: Draft202012Validator(t["function"]["parameters"]) for t in TOOLS}
TERMINAL = {"Finished", "CallUser"}
COMMON = TERMINAL | {"Click", "DoubleClick", "Drag", "Swipe", "Wait", "Screenshot", "Hover"}
ALLOWED = {"desktop": set(SCHEMAS), "browser": set(SCHEMAS),
           "mobile": COMMON | {"Type", "Hotkey", "TripleClick"},
           "game": COMMON | {"Type", "Hotkey", "KeyDown", "KeyUp", "Copy", "RightClick", "MouseDown", "MouseUp", "TripleClick"}}
MODEL = "inclusionAI/Agent-Venus-35BA3B"


@dataclass(frozen=True)
class Call:
    id: str
    name: str
    args: dict
    arguments: str

    def wire(self):
        return dict(id=self.id, type="function", function=dict(name=self.name, arguments=self.arguments))


@dataclass(frozen=True)
class Turn:
    png: bytes | None
    assistant: dict
    results: tuple[str, ...]


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return dict(pairs)


def _loads(text):
    return json.loads(text, object_pairs_hook=_unique)


_XML = re.compile(r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM = re.compile(r"\s*<parameter=(\w+)>(.*?)</parameter>", re.S)


def _xml(text):
    calls = []
    prefix, sep, rest = text.partition("<tool_call>")
    tail = sep + rest
    while tail:
        match = _XML.match(tail)
        if not match or match[1] not in SCHEMAS:
            raise ValueError("Invalid tool block")
        name, body = match.groups()
        props = SCHEMAS[name].schema["properties"]
        args = {}
        while body.strip():
            item = _PARAM.match(body)
            if not item or item[1] not in props or item[1] in args:
                raise ValueError("Invalid parameter")
            key, value = item.groups()
            # Remove only the delimiter newlines. Spaces and typed newlines are data.
            value = value.removeprefix("\n").removesuffix("\n")
            if props[key]["type"] != "string":
                value = _loads(value)
            args[key] = value
            body = body[item.end():]
        calls.append(dict(function=dict(name=name, arguments=args)))
        tail = tail[match.end():].strip()
    return prefix, calls


def pixels(point, size=(1920, 1080)):
    """Pinned desktop executor's floor bins, clamped at the inclusive far edge."""
    if (len(size) != 2 or any(type(n) is not int or n < 1 for n in size)
            or not isinstance(point, (list, tuple)) or len(point) != 2
            or any(type(x) not in (int, float) or not 0 <= x <= 999 for x in point)):
        raise ValueError("Invalid screen or coordinate")
    return tuple(min(n - 1, int(v * n / 999)) for v, n in zip(point, size))


def parse_turn(message, domain="desktop", turn=0):
    """Return a replayable assistant message and an ordered, nonempty batch."""
    if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
        raise ValueError("Expected assistant")
    content = message.get("content")
    raw = message.get("tool_calls")
    if raw is None or raw == []:
        if not isinstance(content, str):
            raise ValueError("Missing tool calls")
        content, raw = _xml(content)
    if not isinstance(raw, list) or not raw:
        raise ValueError("Expected a nonempty batch")
    calls, ids = [], set()
    for i, obj in enumerate(raw):
        if not isinstance(obj, dict) or obj.get("type", "function") != "function":
            raise ValueError("Expected function")
        fn = obj.get("function")
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise ValueError("Invalid function")
        name = fn["name"]
        cid = obj.get("id", f"call_{turn}_{i}")
        if not isinstance(cid, str) or not cid.strip() or cid in ids:
            raise ValueError("Invalid or duplicate call ID")
        ids.add(cid)
        if name not in ALLOWED[domain] or name in TERMINAL and i != len(raw) - 1:
            raise ValueError("Unsupported or misplaced tool")
        value = fn.get("arguments")
        args = _loads(value) if isinstance(value, str) else deepcopy(value)
        if not SCHEMAS[name].is_valid(args):
            raise ValueError("Invalid " + name + " arguments")
        for field in ("repeat", "amount"):
            if field in args and type(args[field]) is not int:
                raise ValueError("Expected integer")
        for field in ("point", "start", "end"):
            if field in args:
                pixels(args[field])
        if name == "Type" and normalized_text(args).count("\n") > 512:
            raise ValueError("Too many newlines")
        wire = value if isinstance(value, str) else json.dumps(args, ensure_ascii=False, allow_nan=False)
        calls.append(Call(cid, name, args, wire))
    assistant = dict(role="assistant", content=content, tool_calls=[c.wire() for c in calls])
    reasoning = message.get("reasoning_content")
    if reasoning is None:
        reasoning = message.get("reasoning")
    if reasoning is not None:
        assistant["reasoning_content"] = deepcopy(reasoning)
    return assistant, tuple(calls)


def normalized_text(args):
    return args.get("content", "").replace("\r\n", "\n").replace("\r", "\n")


def image_part(png, max_pixels=None):
    if max_pixels is not None:
        if type(max_pixels) is not int or max_pixels < 1:
            raise ValueError("Invalid pixel budget")
        with Image.open(io.BytesIO(png)) as im:
            if im.width * im.height > max_pixels:
                ratio = math.sqrt(max_pixels / (im.width * im.height))
                w = min(max_pixels, max(1, int(im.width * ratio)))
                h = min(max_pixels // w, max(1, int(im.height * ratio)))
                buf = io.BytesIO()
                im.resize((w, h), Image.Resampling.LANCZOS).save(buf, "PNG")
                png = buf.getvalue()
    return dict(type="image_url", image_url={"url": "data:image/png;base64," + base64.b64encode(png).decode()})


def build_messages(task, current, history=(), *, history_n=10, max_pixels=None,
                   sudo_password="password", domain="desktop"):
    if type(history_n) is not int or history_n < 0:
        raise ValueError("Invalid history length")
    system = SYSTEM.format(user_task=task, sudo_password=sudo_password if domain == "desktop" else "unavailable")
    messages = [dict(role="system", content=system)]

    def screenshot(png):
        return dict(role="user", content=[dict(type="text", text="Current Screenshot:\n"),
                                          image_part(png, max_pixels)])

    for i, event in enumerate(history):
        if i >= len(history) - history_n:
            messages.append(screenshot(event.png))
        messages.append(deepcopy(event.assistant))
        for call, result in zip(event.assistant["tool_calls"], event.results, strict=True):
            messages.append(dict(role="tool", tool_call_id=call["id"], content=result))
    messages.append(screenshot(current))
    return messages


def request(task, png, history=(), *, domain="desktop", reasoning_effort=None,
            max_tokens=16384, **options):
    template = dict(enable_thinking=reasoning_effort != "off")
    if reasoning_effort not in (None, "off", "low", "high", "xhigh"):
        raise ValueError("Invalid effort")
    if reasoning_effort:
        template["reasoning_effort"] = reasoning_effort
    return dict(model=MODEL, messages=build_messages(task, png, history, domain=domain, **options),
                tools=[deepcopy(t) for t in TOOLS if t["function"]["name"] in ALLOWED[domain]],
                temperature=SETTINGS["temperature"], top_p=SETTINGS["top_p"], max_tokens=max_tokens,
                stream=SETTINGS["enable_streaming"], chat_template_kwargs=template)


def osworld_steps(calls, size=(1920, 1080), normalize_key=None):
    from .unified_actions import desktop_key
    key = normalize_key or desktop_key
    steps = []

    def add(kind, **params):
        steps.append(dict(action_type=kind, parameters=params))

    def pos(point):
        return dict(zip(("x", "y"), pixels(point, size)))

    for c in calls:
        k, a = c.name, c.args
        point = pos(a["point"]) if "point" in a else {}
        if k.endswith("Click"):
            add("CLICK", **point, button={"RightClick": "right", "MiddleClick": "middle"}.get(k, "left"),
                num_clicks={"DoubleClick": 2, "TripleClick": 3}.get(k, 1))
        elif k == "Hover":
            add("MOVE_TO", **point)
        elif k == "Drag":
            if "start" in a:
                add("MOVE_TO", **pos(a["start"]))
            add("DRAG_TO", **pos(a["end"]))
        elif k == "Swipe":
            add("SCROLL", **{"dy" if a["axis"] == "vertical" else "dx": a["amount"]})
        elif k == "Type":
            for i, text in enumerate(normalized_text(a).split("\n")):
                if i:
                    add("PRESS", key="enter")
                if text:
                    add("TYPING" if text.isascii() else "TYPING_UNICODE", text=text)
        elif k == "Copy":
            add("SET_CLIPBOARD", text=a["content"])
        elif k == "Hotkey":
            keys = list(map(key, a["keys"]))
            for _ in range(a.get("repeat", 1)):
                add("HOTKEY", keys=keys.copy())
        elif k in ("KeyDown", "KeyUp"):
            for name in a["keys"]:
                add("KEY_DOWN" if k == "KeyDown" else "KEY_UP", key=key(name))
        elif k in ("MouseDown", "MouseUp"):
            if point:
                add("MOVE_TO", **point)
            add("MOUSE_DOWN" if k == "MouseDown" else "MOUSE_UP")
        elif k != "Screenshot":
            add({"Finished": "DONE", "CallUser": "FAIL", "Wait": "WAIT"}[k])
    return steps or [dict(action_type="WAIT", parameters={})]


def browser_key(key):
    return {"ctrl": "Control", "shift": "Shift", "alt": "Alt", "win": "Meta", "meta": "Meta",
            "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
            "pageup": "PageUp", "pagedown": "PageDown", "esc": "Escape"}.get(
                key, key.capitalize() if len(key) > 1 else key)


def browser_steps(calls, size, cursor=(0, 0)):
    """Playwright commands in CSS pixels. No DOM selectors or observation text."""
    commands = []
    for step in osworld_steps(calls, size):
        k, a = step["action_type"], step["parameters"]
        if "x" in a:
            cursor = a["x"], a["y"]
        if k == "CLICK":
            commands.append(("click", *cursor, a["button"], a["num_clicks"]))
        elif k in ("MOVE_TO", "DRAG_TO"):
            commands.append(("move" if k == "MOVE_TO" else "drag", *cursor))
        elif k == "SCROLL":
            commands.append(("wheel", a.get("dx", 0) * 100, -a.get("dy", 0) * 100))
        elif k in ("TYPING", "TYPING_UNICODE"):
            commands.append(("insert_text", a["text"]))
        elif k == "SET_CLIPBOARD":
            commands.append(("set_clipboard", a["text"]))
        elif k in ("HOTKEY", "PRESS"):
            commands.append(("press", "+".join(map(browser_key, a["keys"] if k == "HOTKEY" else [a["key"]]))))
        elif k in ("KEY_DOWN", "KEY_UP"):
            commands.append((k.lower(), browser_key(a["key"])))
        else:
            commands.append((k.lower(),))
    return commands, cursor


def bridge_steps(calls, domain, cursor=(500, 500)):
    """ScaleWoB / WebGames bridges take normalized coordinates, including on 2x mobile displays."""
    from .unified_actions import UnifiedAction, desktop_key
    ops = []
    for c in calls:
        k, a = c.name, c.args
        if k not in ALLOWED[domain]:
            raise ValueError("Unsupported bridge action")
        cursor = tuple(a.get("point", cursor))
        if k.endswith("Click"):
            kind = {"DoubleClick": "double_click", "RightClick": "right_click"}.get(k, "click")
            ops.extend([UnifiedAction(kind, *cursor)] * (3 if k == "TripleClick" else 1))
        elif k == "Hover":
            if domain == "game":
                ops.append(UnifiedAction("hover", *cursor))
        elif k == "Drag":
            ops.append(UnifiedAction("drag", *a.get("start", cursor), *a["end"]))
            cursor = tuple(a["end"])
        elif k == "Swipe":
            d = a["amount"]
            direction = ("up" if d > 0 else "down") if a["axis"] == "vertical" else ("right" if d > 0 else "left")
            for i in range(0, abs(d), 8):
                ops.append(UnifiedAction("scroll", *cursor, direction=direction, amount=min(8, abs(d)-i)))
        elif k == "Type":
            for i, text in enumerate(normalized_text(a).split("\n")):
                if i:
                    ops.append(UnifiedAction("key", key="Enter"))
                if text:
                    ops.append(UnifiedAction("type", text=text))
        elif k == "Hotkey":
            chord = "+".join(browser_key(desktop_key(x)) for x in a["keys"])
            ops.extend([UnifiedAction("key", key=chord)] * a.get("repeat", 1))
        elif k in ("KeyDown", "KeyUp", "Copy"):
            # Preserve the arguments for stateful game executors.
            ops.append(c)
        elif k in ("MouseDown", "MouseUp"):
            ops.append(UnifiedAction("hover", *cursor))
            ops.append(k)
        elif k != "Screenshot":
            ops.append(UnifiedAction({"Wait": "wait", "Finished": "done", "CallUser": "fail"}[k]))
    return ops, cursor


def grounding_request(instruction, png, benchmark):
    if benchmark not in ("osworld_g", "screenspot_pro"):
        raise ValueError("Invalid benchmark")
    prompt = ("Return only the center [x,y] on a 0..999 screenshot grid, or [-1,-1] if absent.\n"
              + instruction)
    image = image_part(png, 4_000_000 if benchmark == "screenspot_pro" else None)
    return dict(model=MODEL, messages=[dict(role="user", content=[image, dict(type="text", text=prompt)])],
                temperature=0.0, max_tokens=256, stream=False,
                chat_template_kwargs=dict(reasoning_effort="off", enable_thinking=False))


def parse_grounding(message):
    if message.get("tool_calls") or "<tool_call>" in (message.get("content") or ""):
        _, batch = parse_turn(message)
        if len(batch) != 1 or batch[0].name != "Click" or "point" not in batch[0].args:
            raise ValueError("Expected one grounding click")
        point = batch[0].args["point"]
    else:
        point = _loads(message.get("content") or "")
    if point == [-1, -1]:
        return None
    pixels(point)
    return tuple(v / 999 for v in point)
