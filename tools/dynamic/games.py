"""Resolve WebGames base tasks from the local benchmark checkout."""
import ast
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .actions import BrowserExecutor, as_plan

VALIDATION = frozenset("""
bullseye canvas-catch brick-buster block-stack click-cubed click-pixel pixel-copy popup-chaos
towers-of-hanoi wolf-goat-cabbage slider-symphony right-click menu-navigator map-panner
scroll-horizontal emoji-remember combination-lock herding button-hold color-harmony chart-read
shopping-challenge
""".split())
EXCLUDE = frozenset("""
robo-check verify-challenge frog-crossing key-combo file-upload file-credentials print-reveal
webs-assemble resume-challenge iframe-content/:depth ad-clicked
""".split())


def build_manifest(root):
    """Resolve the literal RouteConfig subset without executing TypeScript or importing pages."""
    src = Path(root) / "src"
    pages = {p.stem: p.read_text() for p in (src / "pages").glob("*.tsx")}
    constants = {}
    for page in pages.values():
        for key, value in re.findall(r'export const ((?:TASK_ID|PASSWORD)_\w+)\s*=\s*(".*?");', page):
            constants[key] = json.loads(value)

    def resolve(expr):
        if expr.startswith("'"):
            return ast.literal_eval(expr)
        if expr.startswith("`"):
            return re.sub(r"\$\{(\w+)\}", lambda m: constants[m[1]], expr[1:-1])
        if expr.startswith(('"', '[')) or expr == "true":
            return json.loads(expr)
        return constants[expr]

    source = (src / "router/routes.ts").read_text().split("export const routes:", 1)[1]
    blocks = re.findall(r"^  \{\n(.*?)^  \},", source, re.M | re.S)
    if not blocks or len(blocks) != len(re.findall(r"^\s*path:", source, re.M)):
        raise ValueError("Unrecognized route structure")
    tasks, excluded, helpers = {}, set(), 0
    for block in blocks:
        fields = dict(re.findall(r"^    (\w+):\s*(.+?),\s*(?://[^\n]*)?$", block, re.M))
        if "path" not in fields or "component" not in fields:
            raise ValueError("Malformed route")
        path = resolve(fields["path"])
        tid = path.removesuffix("/*")
        base = resolve(fields.get("base_task", fields["path"]))
        if fields.get("hidden") == "true" or not fields.get("password"):
            helpers += 1
            continue
        page = pages[fields["component"]]
        tags = resolve(fields["tags"])
        ref = fields["password"]
        password = constants.get(ref) if ref.startswith("PASSWORD_") else None
        if (base in EXCLUDE or tid in EXCLUDE or "captcha" in map(str.lower, tags)
                or "recaptcha" in page.lower() or not password or not re.fullmatch(r"[A-Za-z0-9_]+", password)):
            excluded.add(base)
            continue
        variant = resolve(fields.get("variant", '"base"'))
        if (tid in tasks or variant not in ("base", "easy", "hard")
                or (tid != base if variant == "base" else tid not in {base + variant, f"{base}-{variant}"})):
            raise ValueError(f"Inconsistent family for {tid} / {base} / {variant}")
        tasks[tid] = dict(path=path, task_id=tid, base_task=base, env_id=base,
                          title=resolve(fields["title"]), description=resolve(fields["description"]),
                          tags=tags, variant=variant, difficulty=resolve(fields.get("difficulty", '"unknown"')),
                          password=password, split="validation" if base in VALIDATION else "train")
    families = {t["base_task"] for t in tasks.values()}
    if not VALIDATION <= families or not families <= tasks.keys() or len({
            (t["base_task"], t["variant"]) for t in tasks.values()}) != len(tasks):
        raise ValueError("Missing base routes")
    for task in tasks.values():
        if any(t["password"] in task["description"] + task["title"] for t in tasks.values()):
            raise ValueError("Unsafe task instruction")
    return dict(routes=len(blocks), excluded_routes=len(blocks)-len(tasks), helper_routes=helpers,
                excluded_families=len(excluded - families), train_families=sorted(families - VALIDATION),
                validation_families=sorted(VALIDATION), tasks=list(tasks.values()))


def _asset(root, url):
    path = (root / unquote(urlsplit(url).path).lstrip("/")).resolve()
    if not path.is_relative_to(root):
        return root / ".missing"
    return path if path.is_file() or path.suffix else root / "index.html"



# innerText alone includes transparent banners and the offscreen diagonal-scroll target.
_VISIBLE = r"""([password, requireViewport]) => {
    if (!document.body?.innerText.includes(password)) return false;
    const exact = new RegExp("\\b" + password + "\\b");
    const it = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (it.nextNode()) {
        const node = it.currentNode, el = node.parentElement;
        const i = node.data.search(exact);
        if (i < 0 || el.closest('textarea,input,[contenteditable],script,style')) continue;
        if (!el.checkVisibility({opacityProperty:true, visibilityProperty:true})) continue;
        // Dynamically mounted completion banners may extend below the fold.
        if (!requireViewport) return true;
        const range = document.createRange();
        range.setStart(node, i);
        range.setEnd(node, i + password.length);
        for (const r of range.getClientRects()) {
            const hit = document.elementFromPoint(r.x + r.width/2, r.y + r.height/2);
            if (hit && (el.contains(hit) || (getComputedStyle(el).pointerEvents === 'none'
                    && hit.contains(el)))) return true;
        }
    }
    return false;
}"""



class WebGames:
    width, height = 1280, 800

    def __init__(self, root, browser):
        self.root = root.resolve()
        self.origin = "http://127.0.0.1:8765"
        self.settle_ms = 100
        self.timeout_ms = 15000
        self.browser = browser
        self.context = None


    def _allowed(self, url):
        if not url.startswith(self.origin + "/"):
            return False
        first = urlsplit(url).path.split("/")[1]
        return (first == self.task["task_id"] or
                (self.task["base_task"], first) in {("recipe-calculator", "recipes"),
                                                     ("iframe-nest", "iframe-content")})

    def _route(self, route):
        req = route.request
        if (not req.url.startswith(self.origin + "/") or req.method != "GET"
                or (req.is_navigation_request() and not self._allowed(req.url))):
            return route.abort("blockedbyclient")
        path = _asset(self.root, req.url)
        return route.fulfill(path=path) if path.is_file() else route.fulfill(status=404)

    def reset(self, task):
        self.task = task
        if self.context:
            self.context.close()
        self.context = self.browser.new_context(viewport=dict(width=self.width, height=self.height),
            device_scale_factor=1, service_workers="block", accept_downloads=False, timezone_id="UTC")
        self.context.route("**/*", self._route)
        self.context.route_web_socket("**/*", lambda ws: ws.close())
        self.context.set_default_timeout(self.timeout_ms)
        self.page = self.context.new_page()
        self.page.goto(self.origin + "/" + self.task["path"].removesuffix("*"))
        self.page.wait_for_selector("#root > *", state="attached")
        self.page.wait_for_timeout(self.settle_ms)
        self.executor = BrowserExecutor(self.page, allowed_origins=[self.origin], settle_ms=self.settle_ms,
                                        timeout_ms=self.timeout_ms, scroll_unit=200)
        self.solved = False
        self._terminal_png = None
        self.pre_rendered = self.page.evaluate("p => document.body.innerText.includes(p)", self.task["password"])
        self.episode_date = self.page.evaluate("new Date().toISOString().slice(0,10)")
        return self.task["description"]

    def evaluate(self):
        for page in self.context.pages:
            if not self._allowed(page.url):
                raise ValueError("Left active task")
            if page.evaluate(_VISIBLE, [self.task["password"], self.pre_rendered]):
                self.solved = True
        return {"success": self.solved}

    def screenshot(self):
        return self.page.screenshot(type="png")

    def check_history(self, text):
        if self.task["password"] in text:
            raise ValueError("Unsafe history")

    def observe(self):
        # Do not send a terminal frame, even when completion happened during capture.
        png = self.screenshot()
        if self.evaluate()["success"]:
            self._terminal_png = png
            return None
        return png

    def step(self, action):
        plan = as_plan(action)
        self.executor.executed = []
        if self.evaluate()["success"]:
            return True
        terminal = self.executor.execute(plan)
        self.page = self.executor.page
        return bool(terminal or self.evaluate()["success"])
