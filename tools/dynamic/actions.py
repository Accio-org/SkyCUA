"""Execute structured SkyCUA operations on an isolated browser page."""
from dataclasses import asdict, replace
from urllib.parse import urlsplit

from skycua.serving.actions import typing_events
from skycua.serving.types import ActionPlan, AtomicAction


def as_plan(value, domain=None):
    if isinstance(value, AtomicAction):
        return ActionPlan((value,))
    if isinstance(value, ActionPlan):
        return value
    raise TypeError("Expected a SkyCUA plan")


class UnsupportedAction(ValueError):
    pass


class UnsupportedEnvironmentAction(UnsupportedAction):
    pass


def check_keyboard_support(plan):
    """Reject a bad chord before any earlier operation in the plan can run."""
    for op in plan.actions:
        if op.kind in ("key", "hotkey", "key_down", "key_up"):
            normalize_hotkey(op.keys or op.key)


def operations(plan):
    for a in plan.actions:
        for _ in range(a.repeat):
            yield replace(a, repeat=1)


_KEYS = {key.lower(): key for key in (
    "Control Shift Alt Meta Enter Tab Escape Backspace Delete Home End ArrowUp ArrowDown ArrowLeft "
    "ArrowRight PageUp PageDown Insert CapsLock ControlOrMeta ShiftLeft ShiftRight ControlLeft ControlRight "
    "AltLeft AltRight MetaLeft MetaRight AltGraph ContextMenu PrintScreen ScrollLock Pause NumLock "
    "NumpadDivide NumpadMultiply NumpadSubtract NumpadAdd NumpadDecimal NumpadEnter AudioVolumeMute "
    "AudioVolumeDown AudioVolumeUp MediaTrackNext MediaTrackPrevious MediaPlayPause").split()}
_KEYS.update({f"f{i}": f"F{i}" for i in range(1, 13)})
_KEYS.update({f"numpad{i}": f"Numpad{i}" for i in range(10)})
_KEYS.update({f"digit{i}": f"Digit{i}" for i in range(10)})
_KEYS.update({f"key{letter}": f"Key{letter.upper()}" for letter in "abcdefghijklmnopqrstuvwxyz"})
_KEYS.update(ctrl="Control", cmd="Meta", command="Meta", win="Meta", super="Meta",
             option="Alt", esc="Escape", forwarddelete="Delete", ins="Insert", bksp="Backspace",
             pgdn="PageDown", pgup="PageUp", space=" ", spacebar=" ",
             minus="-", subtract="-", dash="-", hyphen="-", equal="=", equals="=", plus="+",
             period=".", dot=".", comma=",", slash="/", backslash="\\", semicolon=";",
             quote="'", bracketleft="[", bracketright="]", backquote="`",
             up="ArrowUp", down="ArrowDown", left="ArrowLeft", right="ArrowRight")
_KEYS.update({"return": "Enter", "del": "Delete"})


def _key_parts(keys):
    if isinstance(keys, str):
        keys = [keys]
    if not isinstance(keys, (tuple, list)) or not keys:
        raise UnsupportedAction("unsupported_action: missing key")
    tokens = []
    for chord in keys:
        if not isinstance(chord, str):
            raise UnsupportedAction("unsupported_action: invalid key")
        # Playwright spells a literal plus at the end of a chord as Control++.
        if chord.endswith("++"):
            chord = chord[:-1] + "plus"
        for part in (chord.split("+") if chord != "+" else ["+"]):
            key = " " if part == " " else part.strip().lower()
            tokens.append(re.sub(r"(?<=\w)[\s_-]+(?=\w)", "", key))
    parts = []
    i = 0
    while i < len(tokens):
        key = tokens[i]
        i += 1
        if key in ("page", "arrow") and i < len(tokens):
            key += tokens[i]
            i += 1
        if len(key) == 1 and " " <= key <= "~":
            parts.append(key)
        elif key in _KEYS:
            parts.append(_KEYS[key])
        else:
            raise UnsupportedAction(f"unsupported_action: unknown keyboard key {key!r}")
    return parts


def normalize_hotkey(keys):
    return "+".join(_key_parts(keys))


def origin(url):
    parsed = urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
            or "\\" in url or any(c.isspace() for c in url)):
        raise UnsupportedAction("Expected an HTTP(S) origin")
    return f"{parsed.scheme}://{parsed.netloc.lower()}"


_SELECT = """([x,y]) => {
    const s = document.elementFromPoint(x,y)?.closest('select');
    if (!s) return null;
    s.dataset.venusMiniId = crypto.randomUUID();
    return {id:s.dataset.venusMiniId, options:Array.from(s.options, o=>({text:o.text,value:o.value}))};
}"""
_CHOOSE = """([id,i]) => {
    const s = Array.from(document.querySelectorAll('select')).find(el=>el.dataset.venusMiniId===id);
    if (!s || !s.options[i] || s.disabled || s.options[i].disabled) throw Error('Unavailable option');
    s.selectedIndex = i;
    for (const t of ['input','change']) s.dispatchEvent(new Event(t,{bubbles:true}));
    return s.options[i].text;
}"""
_CLIPBOARD = """async ([text,ms]) => {
    let timer;
    try {
        await Promise.race([navigator.clipboard.writeText(text),
            new Promise((_, reject)=>{timer=setTimeout(()=>reject(Error('Clipboard timeout')),ms)})]);
    } finally { clearTimeout(timer); }
}"""


class BrowserExecutor:
    """A single episode. The page receives operations in plan order."""
    def __init__(self, page, *, allow_select=False, allow_get_url=False, allowed_origins=(),
                 state=None, settle_ms=150, timeout_ms=10000, nav_timeout_ms=30000,
                 scroll_unit=100, wait_ms=1000, hold_ms=1500, legacy_viewport=None):
        self.page = page
        self.state = {} if state is None else state
        self.notes = self.state.setdefault("notes", [])
        self.allowed_origins = {origin(url) for url in allowed_origins}
        self.allow_select, self.allow_get_url = allow_select, allow_get_url
        self.timeout_ms, self.nav_timeout_ms = timeout_ms, nav_timeout_ms
        self.settle_ms, self.scroll_unit = settle_ms, scroll_unit
        self.legacy_viewport = legacy_viewport
        self.wait_ms, self.hold_ms = wait_ms, hold_ms
        self.executed = []
        self.feedback = ""
        self.current = None

    def _commands(self, plan):
        self.feedback, self.executed, self.current = "", [], None
        plan = as_plan(plan)
        check_keyboard_support(plan)
        for a in operations(plan):
            self.current = a
            p, k = self.page, a.kind
            if hasattr(p, "set_default_timeout"):
                p.set_default_timeout(self.timeout_ms)
                p.set_default_navigation_timeout(self.nav_timeout_ms)
            size = getattr(p, "viewport_size", None) or {"width": 1280, "height": 720}
            w, h = size["width"], size["height"]
            def pixels(point):
                if point is None:
                    raise ValueError(f"Missing point for {k}")
                if self.legacy_viewport:
                    return tuple(min(n-1, round(v*999*n/1000, 1)) for v, n in zip(point, self.legacy_viewport))
                return tuple(min(n-1, round(v*n)) for v, n in zip(point, (w, h)))
            pos = pixels(a.point) if a.point is not None else None
            # Meta actions do not touch the page, so they must not discard a
            # pending select element clicked earlier in the episode.
            selected = None if k in ("screenshot", "wait", "take_note", "get_url") \
                else self.state.pop("select", None)
            button = a.button or {"middle_click": "middle", "right_click": "right"}.get(k, "left")
            if k in ("click", "double_click", "triple_click", "right_click", "middle_click"):
                xy = pos or self.state.get("cursor", (0, 0))
                if self.allow_select and k == "click":
                    info = yield p.evaluate(_SELECT, list(xy))
                    if info:
                        self.state["select"] = info
                        self.feedback = "Available options for the select element:\n" + "\n".join(
                            f"{i}. text={o['text']!r}, value={o['value']!r}" for i, o in enumerate(info["options"]))
                yield p.mouse.click(*xy, button=button, click_count={"double_click": 2, "triple_click": 3}.get(k, 1))
            elif k == "hover":
                yield p.mouse.move(*pixels(a.point))
            elif k in ("mouse_down", "mouse_up"):
                if pos:
                    yield p.mouse.move(*pos)
                yield (p.mouse.down if k == "mouse_down" else p.mouse.up)(button=button)
            elif k in ("drag", "long_press", "swipe") and (k != "swipe" or a.end_point):
                end = None if k == "long_press" else pixels(a.end_point)
                if pos:
                    yield p.mouse.move(*pos)
                yield p.mouse.down(button=button)
                try:
                    if end:
                        yield p.mouse.move(*end, steps=16)
                    else:
                        yield p.wait_for_timeout(self.hold_ms if a.duration_ms is None else a.duration_ms)
                finally:
                    yield p.mouse.up(button=button)
            elif k in ("scroll", "swipe"):
                xy = pos or self.state.get("cursor", (w//2, h//2))
                yield p.mouse.move(*xy)
                n = a.amount if a.amount is not None else 3
                dx, dy = (n*self.scroll_unit,)*2 if self.scroll_unit is not None else ((2*w//3, 2*h//3) if n else (0, 0))
                delta = {"up": (0,-dy), "down": (0,dy), "left": (-dx,0), "right": (dx,0)}
                if a.direction not in delta:
                    raise ValueError("Missing scroll direction")
                yield p.mouse.wheel(*delta[a.direction])
            elif k == "type":
                if a.select:
                    raise UnsupportedAction("Use SelectOption with the DOM capability")
                if pos:
                    yield p.mouse.click(*pos)
                if a.clear:
                    yield p.keyboard.press("Control+a")
                    yield p.keyboard.press("Backspace")
                for chunk in typing_events(a):
                    yield p.keyboard.press("Enter") if chunk is None else p.keyboard.insert_text(chunk)
            elif k in ("key", "hotkey"):
                chord = normalize_hotkey(a.keys or a.key or ())
                if chord == "F5":
                    # Headless Chromium delivers key events to the page but
                    # does not implement browser-chrome refresh shortcuts.
                    yield p.reload(wait_until="domcontentloaded", timeout=self.nav_timeout_ms)
                else:
                    yield p.keyboard.press(chord)
            elif k in ("key_down", "key_up"):
                for key in _key_parts(a.keys or a.key):
                    yield (p.keyboard.down if k == "key_down" else p.keyboard.up)(key)
            elif k == "copy":
                site = origin(p.url)
                if self.allowed_origins and site not in self.allowed_origins:
                    raise UnsupportedEnvironmentAction("Clipboard outside benchmark origin")
                yield p.context.grant_permissions(["clipboard-write"], origin=site)
                yield p.evaluate(_CLIPBOARD, [a.text or "", self.timeout_ms])
            elif k == "navigate_back":
                yield p.go_back(wait_until="domcontentloaded", timeout=self.nav_timeout_ms)
            elif k == "navigate_home":
                yield p.keyboard.press("Home")
            elif k == "launch":
                if origin(a.url or "") not in self.allowed_origins:
                    raise UnsupportedEnvironmentAction("Launch outside benchmark origin")
                yield p.goto(a.url, wait_until="domcontentloaded", timeout=self.nav_timeout_ms)
            elif k == "select_option":
                if not self.allow_select or not selected:
                    raise UnsupportedAction("SelectOption requires DOM permission and a preceding select click")
                label = yield p.evaluate(_CHOOSE, [selected["id"], a.index])
                self.feedback = f"Selected option: {label}"
            elif k == "get_url":
                if not self.allow_get_url:
                    raise UnsupportedAction("GetUrl capability disabled")
                self.feedback = f"Current URL: {p.url}"
            elif k == "take_note":
                self.notes.append(a.text or "")
            elif k == "wait":
                yield p.wait_for_timeout(self.wait_ms if a.duration_ms is None else a.duration_ms)
            elif k != "screenshot":
                raise UnsupportedAction(f"Unsupported browser action {a.kind}")
            if pos or a.end_point:
                self.state["cursor"] = pixels(a.end_point) if a.end_point else pos
            self.executed.append(asdict(a))
        if self.executed and self.settle_ms:
            yield self.page.wait_for_timeout(self.settle_ms)
        return plan.terminal

    def execute(self, plan):
        # Sync Playwright calls return their result directly to the generator.
        commands = self._commands(plan)
        result = None
        while True:
            try:
                result = commands.send(result)
            except StopIteration as end:
                return end.value
