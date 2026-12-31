"""ScaleWoB validation split and local execution against the app SDK."""
import copy
import hashlib
import json
import mimetypes
import re
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .actions import BrowserExecutor, UnsupportedAction, UnsupportedEnvironmentAction, as_plan, operations


def task_key(task):
    return str(task["env_id"]), str(task["task_id"])


def load_splits(root):
    import pyarrow.parquet as pq

    splits = {}
    for split, label in (("train", "train"), ("validation", "val")):
        tasks = {}
        for row in pq.read_table(root / f"{split}.parquet", columns=["extra_info"]).to_pylist():
            info = row["extra_info"]
            task = info["scalewob"]
            key = task_key(task)
            if info["split"] != label or key in tasks or not task["description"].strip():
                raise ValueError(f"Invalid or duplicate {split} task {key}")
            tasks[key] = dict(task, env_id=key[0], task_id=key[1], split=split)
        splits[split] = tasks
    overlap = splits["train"].keys() & splits["validation"].keys()
    if overlap:
        raise ValueError(f"ScaleWoB train/validation overlap: {sorted(overlap)[:5]}")
    return splits

def evaluation_params(schema, supplied=None):
    """Collect SDK const paths, preserve user answers, reject overrides."""
    params = copy.deepcopy(supplied or {})
    if not schema:
        return params
    constants = {}

    def collect(node, path):
        if not isinstance(node, dict):
            return
        if "const" in node:
            constants[path] = node["const"]
        for name, prop in node.get("properties", {}).items():
            collect(prop, (*path, name))
        for keyword in ("oneOf", "anyOf", "allOf"):
            for sub in node.get(keyword, []):
                collect(sub, path)
        if isinstance(node.get("items"), dict):
            collect(node["items"], path)

    collect(schema, ())
    for path, value in constants.items():
        if not path:
            continue
        obj = params
        for key in path[:-1]:
            obj = obj.setdefault(key, {})
        if obj.get(path[-1]) is not None and obj[path[-1]] != value:
            raise ValueError(f"Cannot override const {path}")
        obj[path[-1]] = copy.deepcopy(value)
    import jsonschema
    jsonschema.validate(params, schema)
    return params


class ScaleWoB:
    def __init__(self, root, browser):
        self.browser = browser
        self.origin = "http://127.0.0.1:8765"
        self.root = root.resolve()
        self.settle_ms = 250
        self.timeout_ms = 15000
        self.context = None
        meta = self.root / "environments.json"
        self.desktop = {i["id"] for i in json.loads(meta.read_text())
                        if "desktop" in i["platform"].lower()} if meta.exists() else set()
        self.cdn = self.root / "_cdn"
        self.fonts = {p.name.split(".")[0]: p for p in (self.cdn / "googlefonts").glob("*.css*")}
    def _cached(self, url):
        parsed = urlsplit(url)
        host, name = parsed.hostname, Path(parsed.path).name
        if host == "cdn.tailwindcss.com":
            return self.cdn / "tailwind.js"
        if host == "cdnjs.cloudflare.com":
            if "font-awesome/" in parsed.path:
                return self.cdn / "webfonts" / name if "/webfonts/" in parsed.path else self.cdn / "fontawesome.min.css"
            if name == "animate.min.css":
                return self.cdn / name
        if host == "unpkg.com" and "@phosphor-icons/web" in parsed.path:
            return self.cdn / "phosphor-web.js"
        if host == "fonts.googleapis.com":
            if "/googlefonts/" in parsed.path:
                return self.cdn / "googlefonts" / name
            return self.fonts.get(hashlib.sha256(url.encode()).hexdigest()[:16])
        if host == "images.unsplash.com" and re.fullmatch(r"photo-[\w-]+", name):
            return next(iter(sorted((self.cdn / "unsplash" / name).glob("*.jpg"))), None)

    def _route(self, route):
        url = route.request.url
        if url.startswith(self.origin + "/"):
            path = (self.root / unquote(urlsplit(url).path).lstrip("/")).resolve()
            if path.is_relative_to(self.root) and path.is_file():
                return route.fulfill(body=path.read_bytes(), content_type=mimetypes.guess_type(path)[0])
            return route.fulfill(status=404)
        asset = self._cached(url)
        if asset and asset.is_file():
            return route.fulfill(body=asset.read_bytes(), headers={"Access-Control-Allow-Origin": "*"},
                                 content_type="text/css" if route.request.resource_type == "stylesheet" else mimetypes.guess_type(asset)[0])
        return route.abort("blockedbyclient")

    def reset(self, env_id):
        if not re.fullmatch(r"[\w-]+", env_id) or not (self.root / env_id / "index.html").is_file():
            raise ValueError(f"Unknown ScaleWoB app {env_id}")
        if self.context:
            self.context.close()
        self.env_id = env_id
        self.url = f"{self.origin}/{env_id}/index.html"
        self.mobile = not (env_id.startswith("car_") or env_id.endswith("_D") or env_id in self.desktop)
        self.width, self.height = (390, 844) if self.mobile else (1280, 800)
        self.context = self.browser.new_context(
            viewport=dict(width=self.width, height=self.height), device_scale_factor=2 if self.mobile else 1,
            has_touch=self.mobile, is_mobile=self.mobile, service_workers="block")
        self.context.route("**/*", self._route)
        self.context.route_web_socket("**/*", lambda ws: ws.close())
        self.page = self.context.new_page()
        self.page.set_default_timeout(self.timeout_ms)
        self.cdp = self.context.new_cdp_session(self.page)
        self.page.goto(self.url, timeout=self.timeout_ms)
        self.page.wait_for_function("() => typeof getTasks === 'function' && typeof evaluateTask === 'function'")
        self.tasks = self.page.evaluate("() => window.getTasks()")
        self.by_id = {str(t["taskId"]): t for t in self.tasks}
        if not self.tasks or len(self.by_id) != len(self.tasks):
            raise ValueError(f"Empty or ambiguous task list in {env_id}")
        self.trajectory = []
        self.executor = BrowserExecutor(self.page, allowed_origins=[self.origin], settle_ms=0, timeout_ms=self.timeout_ms)
        self.cursor = None
        self.page.wait_for_timeout(self.settle_ms)
        return self.tasks

    def screenshot(self):
        return self.page.screenshot(type="png", animations="disabled")

    def evaluate(self, task_id, params=None):
        task = self.by_id[str(task_id)]
        payload = evaluation_params(task.get("params"), params)
        payload.update(taskId=task["taskId"], trajectory=self.trajectory)
        result = self.page.evaluate("""async ([params, timeout]) => {
            let timer;
            try {
                return await Promise.race([window.evaluateTask(params), new Promise((_, reject) => {
                    timer = setTimeout(() => reject(Error('Evaluation timeout')), timeout);
                })]);
            } catch (error) {
                return {success: false, error: error.message};
            } finally { clearTimeout(timer); }
        }""", [payload, self.timeout_ms])
        if isinstance(result, dict) and result.get("error"):
            raise RuntimeError("ScaleWoB grading failed")
        if not isinstance(result, dict) or type(result.get("success")) is not bool:
            raise ValueError(f"Invalid ScaleWoB evaluation result {result!r}")
        return result

    def _record(self, kind, **data):
        self.trajectory.append(dict(timestamp=time.time_ns() // 1_000_000, type=kind, data=data))

    def _gesture(self, x, y, end=None, duration=800):
        page = self.page
        if not self.mobile:
            page.mouse.move(x, y)
            page.mouse.down()
            try:
                if end:
                    page.mouse.move(*end, steps=16)
                else:
                    page.wait_for_timeout(duration)
            finally:
                page.mouse.up()
            return

        def touch(event, points):
            self.cdp.send("Input.dispatchTouchEvent", dict(type=event, touchPoints=points))

        touch("touchStart", [dict(x=x, y=y)])
        try:
            page.wait_for_timeout(100 if end else duration)
            if end:
                for i in range(1, 13):
                    touch("touchMove", [dict(x=x+(end[0]-x)*i/12, y=y+(end[1]-y)*i/12)])
                    page.wait_for_timeout(16)
        finally:
            touch("touchEnd", [])

    def _click(self, x, y):
        if self.mobile:
            self.page.touchscreen.tap(x, y)
        else:
            self.page.mouse.click(x, y)
        self._record("click", x=x, y=y)

    def step(self, action):
        plan = as_plan(action, "mobile")
        self.terminal_message = plan.terminal_message
        self.executed = []
        for op in operations(plan):
            self.current = op
            self._operate(op)
            self.executed.append(op)
        if plan.actions:
            self.page.wait_for_timeout(self.settle_ms)
        return bool(plan.terminal)

    def _operate(self, action):
        page, kind = self.page, action.kind
        w, h = self.width, self.height

        def pixels(point):
            if point is None:
                raise ValueError("Missing gesture endpoint")
            return min(w-1, int(point[0]*w)), min(h-1, int(point[1]*h))

        if action.point is not None:
            self.cursor = pixels(action.point)
        x, y = getattr(self, "cursor", None) or (w//2, h//2)
        if kind == "scroll" and action.point is None and "axis" not in action.raw_args:
            x, y = w//2, h//2
        if kind == "click":
            self._click(x, y)
        elif kind in ("double_click", "triple_click"):
            count = 3 if kind == "triple_click" else 2
            if self.mobile:
                for _ in range(count):
                    self._click(x, y)
            else:
                page.mouse.click(x, y, click_count=count)
                for _ in range(count):
                    self._record("click", x=x, y=y)
        elif kind == "long_press":
            duration = 800 if action.duration_ms is None else action.duration_ms
            self._gesture(x, y, duration=duration)
            self._record("touch", x=x, y=y, duration=duration, touchType="long_press")
        elif kind in ("drag", "swipe"):
            end = pixels(action.end_point)
            self._gesture(x, y, end)
            self.cursor = end
            self._record(kind, x=x, y=y, end_x=end[0], end_y=end[1], touchType=kind)
        elif kind == "scroll":
            d = (action.amount if action.amount is not None else 3) * 100
            dx, dy = {"up": (0, -d), "down": (0, d), "left": (-d, 0), "right": (d, 0)}[action.direction]
            if self.mobile:
                # Scroll denotes viewport travel. A finger moves oppositely on BOTH axes.
                self._gesture(x, y, (max(0, min(w-1, x-dx)), max(0, min(h-1, y-dy))))
            else:
                page.mouse.move(x, y)
                page.mouse.wheel(dx, dy)
            self._record("scroll", x=x, y=y, direction=action.direction, distance=d)
        elif kind == "type":
            if action.point is not None:
                self._click(x, y)
            if action.clear or action.select:
                page.keyboard.press("Control+a")
            if action.clear:
                page.keyboard.press("Backspace")
            from skycua.serving.actions import typing_events
            for chunk in typing_events(action):
                if chunk is None:
                    page.keyboard.press("Enter")
                    self._record("press_enter")
                else:
                    page.keyboard.insert_text(chunk)
                    self._record("input", text=chunk)
        elif kind == "key":
            page.keyboard.press(action.key)
            if action.key == "Enter":
                self._record("press_enter")
            else:
                self._record("key", key=action.key)
        elif kind == "navigate_back":
            page.go_back(timeout=self.timeout_ms)
            self._record("back")
        elif kind in ("navigate_home", "open_app"):
            # A benchmark episode is sandboxed to one application.
            if kind == "open_app" and (action.app or "").casefold() != self.env_id.casefold():
                raise UnsupportedEnvironmentAction("Cannot switch apps in a ScaleWoB episode")
            page.goto(self.url, timeout=self.timeout_ms)
            self._record("home" if kind == "navigate_home" else "open_app")
        elif kind == "press_recent":
            raise UnsupportedEnvironmentAction("Cannot switch apps in a ScaleWoB episode")
        elif kind == "wait":
            page.wait_for_timeout(1000 if action.duration_ms is None else action.duration_ms)
            self._record("wait")
        elif kind == "screenshot":
            self._record("screenshot")
        elif kind in ("hotkey", "key_up", "key_down", "copy", "hover", "mouse_down", "mouse_up", "right_click"):
            self.executor.execute(action)
            self._record(kind, **{k: v for k, v in action.to_dict().items() if k != "kind"})
        else:
            raise UnsupportedAction(f"Unsupported action {kind}")
