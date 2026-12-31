"""Load and validate benchmark inventories before starting a model or environment."""
from contextlib import contextmanager, closing
import json
from pathlib import Path

from . import arena, games, scale
from .desktop import Desktop

DEFAULTS = {"osworld": (50, 100), "webarena": (282, 50), "scalewob": (162, 25), "webgames": (22, 25)}
DOMAINS = {"osworld": "desktop", "webarena": "browser", "scalewob": "mobile", "webgames": "browser"}


def inventory(name, root):
    if name == "osworld":
        manifest = Path(__file__).resolve().parents[2] / "configs/osworld50.json"
        for domain, ids in json.loads(manifest.read_text()).items():
            for tid in ids:
                config = json.loads((root / domain / (tid + ".json")).read_text())
                if config["id"] != tid:
                    raise ValueError("Mismatched desktop task ID")
                yield dict(id=tid, instruction=config["instruction"], config=config)
    elif name == "webarena":
        yield from arena.tasks(root / "apps")
    elif name == "scalewob":
        for (env, tid), row in scale.load_splits(root)["validation"].items():
            arena.inside(root / "env_root/scalewob-env", Path(env) / "index.html")
            yield dict(id=env + "/" + tid, instruction=row["description"], task_id=tid, env=env)
    elif name == "webgames":
        arena.inside(root, "dist/index.html")
        for row in games.build_manifest(root)["tasks"]:
            if row["split"] == "validation" and row["variant"] == "base":
                yield dict(id=row["task_id"], instruction=row["description"], game=row)


def load_tasks(name, root):
    tasks = list(inventory(name, root))
    ids = {task["id"] for task in tasks}
    if len(ids) != len(tasks) or len(ids) != DEFAULTS[name][0] or any(
            not task["instruction"].strip() or not task["id"].strip() for task in tasks):
        raise ValueError(f"Invalid {name} inventory: {len(ids)} distinct IDs in {len(tasks)} rows")
    return tasks


@contextmanager
def environment(args):
    if args.benchmark == "osworld":
        from desktop_env.desktop_env import DesktopEnv
        with closing(DesktopEnv(provider_name=args.provider, path_to_vm=args.vm,
                                action_space="computer_13", headless=True, require_a11y_tree=False)) as vm:
            yield vm
    else:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw, pw.chromium.launch() as browser:
            if args.benchmark == "scalewob":
                yield scale.ScaleWoB(args.root / "env_root/scalewob-env", browser)
            elif args.benchmark == "webgames":
                yield games.WebGames(args.root / "dist", browser)
            else:
                yield browser


@contextmanager
def episode(args, env, task):
    if args.benchmark == "osworld":
        desktop = Desktop(env, task["config"], args.pause)
        yield desktop.observe, desktop.step, desktop.grade
    elif args.benchmark == "webarena":
        with arena.episode(env, task) as ops:
            yield ops
    elif args.benchmark == "scalewob":
        env.reset(task["env"])
        tid = task["task_id"]
        if tid not in env.by_id:
            raise ValueError("Task missing from ScaleWoB SDK")
        yield env.screenshot, env.step, lambda: float(env.evaluate(tid)["success"])
    else:
        env.reset(task["game"])

        def step(plan):
            env.check_history(str(plan))
            return env.step(plan)

        yield env.observe, step, lambda: float(env.evaluate()["success"])
