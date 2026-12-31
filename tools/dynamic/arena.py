"""Run one trusted WebArena-Infinity app and its verifier on loopback."""
from contextlib import contextmanager
import json
from pathlib import Path
import runpy
import select
import subprocess
import sys

import httpx

from .actions import BrowserExecutor


def inside(parent, name):
    path = (parent / name).resolve()
    if not path.is_relative_to(parent.resolve()) or not path.is_file():
        raise ValueError("Expected a file inside the supplied benchmark")
    return path


def tasks(apps):
    manifest = Path(__file__).resolve().parents[2] / "configs/webarena282.json"
    labels = {}
    for spec in json.loads(manifest.read_text()):
        name = spec["app"]
        key = f"task_{spec['difficulty'][0]}{spec['number']}"
        goal = name + ":" + key
        app = inside(apps, Path(name) / "server.py").parent
        if name not in labels:
            rows = json.loads(inside(app, "real-tasks.json").read_text())
            labels[name] = {item["id"]: item for item in rows}
            if len(labels[name]) != len(rows):
                raise ValueError("Duplicate WebArena task ID")
        row = labels[name][key]
        yield dict(id=goal, instruction=row["instruction"], app=app, verify=inside(app, row["verify"]))


@contextmanager
def episode(browser, task):
    # AppHandler uses paths relative to its working directory. Keep each app isolated.
    script = ("from server import AppHandler, ThreadedHTTPServer\n"
              "with ThreadedHTTPServer(('127.0.0.1', 0), AppHandler) as server:\n"
              "    print(server.server_port, flush=True)\n"
              "    server.serve_forever()")
    with subprocess.Popen([sys.executable, "-c", script], cwd=task["app"], env={},
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as proc:
        try:
            if not select.select([proc.stdout], [], [], 15)[0]:
                raise TimeoutError("App failed to start")
            url = "http://127.0.0.1:" + str(int(proc.stdout.readline()))
            with httpx.Client(trust_env=False) as client:
                client.post(url + "/api/reset").raise_for_status()
            with browser.new_context(viewport=dict(width=1024, height=576),
                                     service_workers="block", accept_downloads=False) as ctx:
                ctx.route("**/*", lambda r: r.continue_() if r.request.url.startswith(url + "/")
                          else r.abort("blockedbyclient"))
                ctx.route_web_socket("**/*", lambda ws: ws.close())
                page = ctx.new_page()
                page.goto(url)
                page.wait_for_timeout(500)
                executor = BrowserExecutor(page, allowed_origins=[url])
                verify = runpy.run_path(str(task["verify"]))["verify"]

                def grade():
                    passed, _ = verify(url)
                    if type(passed) is not bool:
                        raise ValueError("Invalid app verifier result")
                    return float(passed)

                yield lambda: page.screenshot(type="png"), executor.execute, grade
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
