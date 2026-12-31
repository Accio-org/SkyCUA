"""One action per step. Coordinates use the WebArena [0, 999] frame.

Continuous values retain exact patch-cell centers for policy replay. Only
platform adapters that require integer pixels/coordinates round them.
"""
from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass, replace

from .geometry import decode_point, encode_point

OP_NAMES = ("click", "double_click", "right_click", "long_press", "hover", "drag",
            "scroll", "type", "key", "hotkey", "navigate_back", "navigate_home",
            "open_app", "wait", "done")
OP_NAMES_V3 = OP_NAMES
OP_NAMES_V4 = (*OP_NAMES, "fail", "triple_click")
SPATIAL_OPS = frozenset({"click", "double_click", "right_click", "long_press",
                         "hover", "drag", "scroll", "triple_click"})


def migrate_v3_to_v4(weight, *, point_embedding=False):
    """Expand one operator head weight/bias or the point embedding, never in place."""
    if weight.shape[0] != len(OP_NAMES_V3) + int(point_embedding):
        raise ValueError("Expected v3 rows")
    expanded = weight.new_zeros((weight.shape[0]+2, *weight.shape[1:]))
    expanded[:15] = weight[:15]
    if point_embedding:
        expanded[17] = weight[15]
    return expanded


def migrate_point_embedding(weight):
    return migrate_v3_to_v4(weight, point_embedding=True)



DIRECTIONS = ("up", "down", "left", "right")
KEYS = ("Enter", "Tab", "Escape", "Backspace", "Delete", "Meta", "Space",
        "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End",
        "PageUp", "PageDown", *"abcdefghijklmnopqrstuvwxyz0123456789",
        *(f"F{i}" for i in range(1, 13)))
HOTKEYS = (*(f"Control+{k}" for k in "abcdefghijklmnopqrstuvwxyz"),
           "Control+Shift+t", "Control+Shift+s", "Alt+Tab", "Alt+F4",
           "Control+Enter", "Shift+Tab", "Meta+c", "Meta+v", "Meta+a")
PAYLOAD = {"key": "key", "hotkey": "combo", "open_app": "name",
           "type": "text", "scroll": "direction"}
FLAGS = ("clear", "enter", "select")


@dataclass(frozen=True)
class UnifiedAction:
    kind: str
    x: float | None = None
    y: float | None = None
    x2: float | None = None
    y2: float | None = None
    direction: str | None = None
    text: str | None = None
    key: str | None = None
    combo: str | None = None
    name: str | None = None
    clear: bool = False
    enter: bool = False
    select: bool = False
    amount: int = 3

    def __post_init__(self):
        if self.kind not in OP_NAMES_V4:
            raise ValueError(f"Unknown action {self.kind!r}")
        spatial = (self.kind in SPATIAL_OPS and not (self.kind == "scroll" and self.x is None)) or (self.kind == "type" and self.x is not None)
        for coord, required in ((self.x, spatial), (self.y, spatial),
                                (self.x2, self.kind == "drag"), (self.y2, self.kind == "drag")):
            if required != (coord is not None) or required and (
                    type(coord) not in (float, int) or not 0 <= coord <= 999):
                raise ValueError("Missing, extraneous or invalid coordinate")
        for kind, field in PAYLOAD.items():
            value = getattr(self, field)
            if self.kind == kind:
                if not isinstance(value, str) or (kind in ("key", "hotkey") and not value.strip()):
                    raise ValueError(f"Missing {field}")
            elif value is not None:
                raise ValueError(f"Unexpected {field}")
        if self.kind == "scroll" and self.direction not in DIRECTIONS:
            raise ValueError("Invalid scroll direction")
        if type(self.amount) is not int or not 1 <= self.amount <= 8 or (
                self.kind != "scroll" and self.amount != 3):
            raise ValueError("Invalid scroll amount")
        for k in FLAGS:
            flag = getattr(self, k)
            if type(flag) is not bool or (flag and self.kind != "type"):
                raise ValueError("Invalid typing flag")

    @property
    def points(self):
        if self.x is None:
            return ()
        first = ((self.x / 999, self.y / 999),)
        return first if self.x2 is None else first + ((self.x2 / 999, self.y2 / 999),)

    def cells(self, grid_hw):
        return tuple(encode_point(*pt, grid_hw) for pt in self.points)

    @classmethod
    def from_cells(cls, kind, cells, grid_hw, **kwargs):
        coords = [v * 999 for j, u in cells for v in decode_point(j, u, grid_hw)]
        return cls(kind, *coords, **kwargs)

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None
                and (k != "amount" or v != 3) and (k not in FLAGS or v)}

    def __str__(self):
        args = [v for v in (self.x, self.y, self.x2, self.y2) if v is not None]
        if self.kind in PAYLOAD:
            args.append(getattr(self, PAYLOAD[self.kind]))
        if self.amount != 3:
            args.append(self.amount)
        encoded = [json.dumps(v, ensure_ascii=False) for v in args]
        encoded.extend(k + "=true" for k in FLAGS if getattr(self, k))
        return f"{self.kind}({', '.join(encoded)})"


def parse_action(raw: str | dict) -> UnifiedAction:
    """Parse literal calls or canonical JSON without executing any model code."""
    if isinstance(raw, dict):
        return UnifiedAction(**raw)
    text = raw.strip()
    if text.startswith("{"):
        return parse_action(json.loads(text))
    try:
        node = ast.parse(text, mode="eval").body
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            raise ValueError("Expected an action call")
        kind = {"go_back": "navigate_back", "select": "type"}.get(node.func.id, node.func.id)
        args = [ast.literal_eval(a) for a in node.args]
        fields = []
        if (kind in SPATIAL_OPS and not (kind == "scroll" and len(args) == 1)) or (kind == "type" and len(args) >= 3):
            fields.extend(("x", "y"))
        if kind == "drag":
            fields.extend(("x2", "y2"))
        if kind in PAYLOAD:
            fields.append(PAYLOAD[kind])
        if kind == "scroll" and len(args) == 4:
            fields.append("amount")
        kwargs = dict(zip(fields, args, strict=True))
        if node.func.id == "select":
            kwargs["select"] = True
        for kw in node.keywords:
            if kw.arg not in FLAGS or kw.arg in kwargs or kind != "type":
                raise ValueError("Invalid action keyword")
            kwargs[kw.arg] = (kw.value.id == "true" if isinstance(kw.value, ast.Name)
                              and kw.value.id in ("true", "false") else ast.literal_eval(kw.value))
        return UnifiedAction(kind, **kwargs)
    except (SyntaxError, TypeError, ValueError) as exc:
        raise ValueError("Malformed unified action") from exc


def _coord(value):
    scaled = value * 999
    return round(scaled) if abs(scaled - round(scaled)) < 1e-12 else scaled


def from_platform(platform, data, *, image_size=None):
    """Adapt pixel Android/OSWorld dictionaries, normalized clicks or web steps."""
    if platform in ("screenspot_pro", "screenspot_v2", "osworld_g"):
        x, y = data
        if platform == "osworld_g" and x == y == -1:
            return UnifiedAction("done")
        return UnifiedAction("click", _coord(x), _coord(y))
    if platform == "webarena":
        if not isinstance(data, (str, dict)):
            fields = {"type": ("x", "y", "text", "clear", "enter"),
                      "type_focused": ("text", "clear", "enter"), "key": ("key",),
                      "scroll": ("x", "y", "direction", "amount"),
                      "go_back": (), "done": ()}
            data = dict(kind=data.kind, **{k: getattr(data, k)
                                           for k in fields.get(data.kind, ("x", "y"))})
        if isinstance(data, dict) and data.get("kind") in ("type_focused", "go_back"):
            data = {**data, "kind": "type" if data["kind"] == "type_focused" else "navigate_back"}
        if isinstance(data, str) and data.lstrip().startswith("type_focused("):
            try:
                call = ast.parse(data.strip(), mode="eval").body
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                    raise ValueError("Expected a literal typing call")
                names = ("text", "clear", "enter")
                if len(call.args) > len(names):
                    raise ValueError("Too many typing arguments")
                values = dict(zip(names, call.args))
                for kw in call.keywords:
                    if kw.arg not in names or kw.arg in values:
                        raise ValueError("Invalid typing keyword")
                    values[kw.arg] = kw.value
                args = {k: (v.id == "true" if isinstance(v, ast.Name) and v.id in ("true", "false")
                            else ast.literal_eval(v)) for k, v in values.items()}
                return UnifiedAction("type", **args)
            except (SyntaxError, TypeError, ValueError) as exc:
                raise ValueError("Malformed focused typing action") from exc
        action = parse_action(data)
        if action.kind == "key" and "+" in action.key:
            return UnifiedAction("hotkey", combo=action.key)
        return action
    if platform == "mm_mind2web":
        op = data["op"].upper()
        if op not in ("CLICK", "TYPE", "SELECT"):
            raise ValueError(op)
        x, y = data["point"]
        kwargs = {} if op == "CLICK" else dict(text=data["value"], select=op == "SELECT")
        return UnifiedAction("click" if op == "CLICK" else "type", _coord(x), _coord(y), **kwargs)
    if platform not in ("androidcontrol", "osworld"):
        raise ValueError(platform)
    kind = data.get("action_type", data.get("kind", "")).lower()
    kind = {"input_text": "type", "write": "type", "typing": "type", "press": "key", "move_to": "hover",
            "drag_to": "drag", "long_click": "long_press", "go_back": "navigate_back",
            "go_home": "navigate_home", "keyboard_enter": "enter", "status": "done"}.get(kind, kind)
    if kind == "enter":
        return UnifiedAction("key", key="Enter")
    args = {k: v for k, v in data.get("parameters", data).items() if v is not None}
    kwargs = {}
    if kind == "click" and args.get("button") == "right":
        kind = "right_click"
    if kind == "scroll" and platform == "androidcontrol":
        args.pop("x", None)
        args.pop("y", None)
        args.pop("amount", None)
    if kind == "scroll" and "direction" not in args:
        dx, dy = args.get("dx", 0), args.get("dy", 0)
        if bool(dx) == bool(dy):
            raise ValueError("Expected one nonzero scroll axis")
        args["direction"] = ("right" if dx > 0 else "left") if dx else ("up" if dy > 0 else "down")
        args["amount"] = abs(dx or dy)
    if kind == "scroll" and platform != "androidcontrol" and "x" not in args:
        kwargs.update(x=500, y=500)
    for field in ("x", "y", "x2", "y2"):
        if field in args:
            scale = image_size[int(field.startswith("y"))] if image_size else 999
            kwargs[field] = args[field] * 999 / scale
    if kind in PAYLOAD:
        field = PAYLOAD[kind]
        value = args.get(field, args.get("app_name" if kind == "open_app" else "keys"))
        kwargs[field] = "+".join(value) if kind == "hotkey" and isinstance(value, list) else value
    for field in (*FLAGS, "amount"):
        if field in args:
            kwargs[field] = args[field]
    if platform == "osworld" and kind in ("key", "hotkey"):
        # Restore the policy vocabulary when reading back executor keys.
        field = PAYLOAD[kind]
        if isinstance(kwargs[field], str):
            canonical = _KEY_ACTIONS.get(_chord(kwargs[field].split("+")))
            if canonical is not None and canonical.kind == kind:
                kwargs[field] = getattr(canonical, field)
    return UnifiedAction(kind, **kwargs)


DESKTOP_KEY_ALIASES = {
    **dict.fromkeys("super super_l super_r meta meta_l meta_r cmd command win_l win_r windows".split(), "win"),
    **dict.fromkeys("control control_l control_r ctrl_l ctrl_r".split(), "ctrl"),
    **dict.fromkeys("alt_l alt_r option".split(), "alt"),
    "shift_l": "shift", "shift_r": "shift", "back_space": "backspace",
    "return": "enter", "kp_enter": "enter", "escape": "esc", "space": " ",
    "prior": "pageup", "page_up": "pageup", "next": "pagedown", "page_down": "pagedown",
    "caps_lock": "capslock", "num_lock": "numlock", "scroll_lock": "scrolllock",
    "print": "printscreen", "print_screen": "printscreen", "menu": "apps",
    "iso_left_tab": "tab", "minus": "-", "equal": "=", "plus": "+", "comma": ",",
    "period": ".", "slash": "/", "backslash": "\\", "semicolon": ";", "apostrophe": "'",
    "grave": "`", "bracketleft": "[", "bracketright": "]",
    **{"arrow"+key: key for key in DIRECTIONS},
    **{"kp_"+str(i): "num"+str(i) for i in range(10)},
    **{"kp_"+key: key for key in ("add", "subtract", "multiply", "divide", "decimal",
                                   "home", "end", "insert", "delete", *DIRECTIONS)},
}


def desktop_key(raw):
    key = raw if raw in (" ", "\t", "\r", "\n") else raw.strip().casefold()
    return DESKTOP_KEY_ALIASES.get(key, key)


def _chord(keys):
    # Only modifiers preceding the primary key commute. Never drop duplicates.
    *modifiers, primary = map(desktop_key, keys)
    return (*sorted(modifiers), primary)


_KEY_ACTIONS = {_chord([k]): UnifiedAction("key", key=k) for k in KEYS}
_KEY_ACTIONS.update({_chord(c.split("+")): UnifiedAction("hotkey", combo=c) for c in HOTKEYS})


def desktop_key_action(keys):
    """Resolve executor aliases to the exact, frozen policy table spelling."""
    try:
        return _KEY_ACTIONS[_chord(keys)]
    except KeyError as exc:
        raise ValueError("Key or chord outside the policy table") from exc


def to_platform(platform, action, *, image_size=None):
    a = action
    if platform in ("screenspot_pro", "screenspot_v2", "osworld_g"):
        if platform == "osworld_g" and a.kind == "done":
            return (-1, -1)
        if a.kind != "click":
            raise ValueError("Expected a grounding click")
        return a.points[0]
    if platform == "mm_mind2web":
        if a.kind not in ("click", "type") or not a.points:
            raise ValueError("Expected a grounded web action")
        return dict(op="SELECT" if a.select else a.kind.upper(), value=a.text or "", point=a.points[0])
    args = a.to_dict()
    kind = args.pop("kind")
    if platform == "webarena":
        coords = f"{round(a.x)}, {round(a.y)}" if a.points else "500, 500"
        if kind in ("click", "double_click", "right_click"):
            return f"{kind}({coords})"
        if kind in ("hotkey", "key"):
            return f"key({json.dumps(a.combo or a.key, ensure_ascii=False)})"
        if kind == "type":
            if a.select:
                raise ValueError("WebArena cannot select an option by text")
            prefix = f"type({coords}, " if a.points else "type_focused("
            return (f"{prefix}{json.dumps(a.text, ensure_ascii=False)}, "
                    f"clear={json.dumps(a.clear)}, enter={json.dumps(a.enter)})")
        if kind == "scroll":
            return f"scroll({coords}, {json.dumps(a.direction)}, {a.amount})"
        if kind in ("navigate_back", "done"):
            return "go_back()" if kind == "navigate_back" else "done()"
        raise ValueError(f"Unsupported WebArena action: {kind}")
    if image_size:
        for field in ("x", "y", "x2", "y2"):
            if field in args:
                side = image_size[int(field.startswith("y"))]
                args[field] = min(side - 1, round(args[field] * side / 999))
    if platform == "androidcontrol":
        if kind == "open_app":
            args["app_name"] = args.pop("name")
        if kind == "key" and a.key == "Enter":
            return dict(action_type="keyboard_enter")
        return dict(action_type="input_text" if kind == "type" else kind, **args)
    if platform == "osworld":
        if kind == "scroll":
            direction = args.pop("direction")
            amount = args.pop("amount", 3)
            axis = "dy" if direction in ("up", "down") else "dx"
            args[axis] = amount if direction in ("up", "right") else -amount
        kind = {"type": "typing", "key": "press", "hover": "move_to", "drag": "drag_to"}.get(kind, kind)
        if kind == "hotkey":
            args["keys"] = list(map(desktop_key, args.pop("combo").split("+")))
        elif kind == "press":
            args["key"] = desktop_key(args["key"])
        return dict(action_type=kind.upper(), parameters=args)
    raise ValueError(platform)


def translate_webarena_action(action, last_point=None):
    """WebArena command and any approximation. Prior clicks never imply focus."""

    reason = None
    kind = action.kind
    if kind in ("hover", "drag", "long_press"):
        target = "right_click" if kind == "long_press" else "click"
        reason = f"{kind} -> {target} at first point"
        action = UnifiedAction(target, action.x, action.y)
    elif kind == "type" and action.select:
        reason = "select -> type"
        action = replace(action, select=False)
    elif kind in ("navigate_home", "open_app", "wait"):
        reason = f"{kind} -> Shift"
        action = UnifiedAction("key", key="Shift")
    return to_platform("webarena", action), reason


def osworld_steps(action, image_size):
    """Expand a unified step into cursor moves and OSWorld keyboard/mouse primitives."""
    step = to_platform("osworld", action, image_size=image_size)
    args = step["parameters"]
    steps = []
    if action.points and action.kind in ("drag", "type", "scroll"):
        move = "CLICK" if action.kind == "type" else "MOVE_TO"
        steps.append(dict(action_type=move, parameters=dict(x=args.pop("x"), y=args.pop("y"))))
    if action.kind == "drag":
        args.update(x=args.pop("x2"), y=args.pop("y2"))
    if action.kind == "type":
        if action.select:
            raise ValueError("SELECT requires a web element")
        if args.pop("clear", False):
            steps.append(dict(action_type="HOTKEY", parameters={"keys": ["ctrl", "a"]}))
        args.pop("enter", None)
    steps.append(step)
    if action.enter:
        steps.append(dict(action_type="PRESS", parameters={"key": "enter"}))
    return steps
