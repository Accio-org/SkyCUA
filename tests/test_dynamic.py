from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from skycua.serving.types import ActionPlan, AtomicAction, ActResult, RouteInfo
from skycua.serving.wire import encode_request
from tools.evaluate_dynamic import run_episode
from tools.dynamic import environments
from tools.dynamic.actions import BrowserExecutor
from tools.dynamic.desktop import Desktop
from tools.dynamic.scale import evaluation_params


def frame():
    data = BytesIO()
    Image.new("RGB", (160, 90)).save(data, format="PNG")
    return data.getvalue()


def test_single_step_handoff():
    requests, actions = [], []
    def act(req):
        encode_request(req, False)
        requests.append(req)
        route = "native" if len(requests) == 2 else "fast"
        plan = ActionPlan(terminal="finished") if len(requests) == 12 else ActionPlan(
            (AtomicAction("click", point=(.2,.4)),), raw_text="open menu")
        return ActResult("ok", plan, RouteInfo((route,), route))
    row = run_episode("webgames", dict(id="sample", instruction="Open the menu"),
                      (frame, actions.append, lambda: 1), SimpleNamespace(act=act), 15)
    assert row["score"] == 1 and row["slow_turns"] == 1
    assert requests[1].routing.stall_detected and not requests[2].routing.stall_detected
    assert requests[2].history[-1].native_response == "open menu"
    assert len(requests[-1].history_frames) == 9
    assert requests[-1].routing.sticky_remaining == 0
    assert len(actions) == 12


def test_click_uses_cursor_after_initial_scroll():
    mouse = Mock()
    page = SimpleNamespace(mouse=mouse, viewport_size={"width": 800, "height": 600})
    executor = BrowserExecutor(page, settle_ms=0)
    executor.execute(AtomicAction("scroll", direction="down"))
    executor.execute(AtomicAction("click"))
    mouse.move.assert_called_once_with(400, 300)
    mouse.click.assert_called_once_with(400, 300, button="left", click_count=1)


def test_desktop_dispatch():
    sent = []
    def step(op, pause):
        sent.append(op)
        return {"screenshot": frame()}, 0, False, {}
    vm = SimpleNamespace(reset=lambda task_config: {"screenshot": frame()}, step=step, evaluate=lambda: .5)
    env = Desktop(vm, {}, 0)
    assert not env.step(ActionPlan((AtomicAction("click", point=(.5,.5)),)))
    assert sent[0]["parameters"]["x"] == 80
    assert env.step(ActionPlan(terminal="needs_user"))
    assert len(sent) == 1 and env.grade() == .5
    env.step(ActionPlan(terminal="infeasible"))
    assert sent[-1]["action_type"] == "FAIL"


def test_mobile_constant():
    schema = {"properties": {"chosen": {"const": 2}}}
    assert evaluation_params(schema) == {"chosen": 2}
    with pytest.raises(ValueError):
        evaluation_params(schema, {"chosen": 1})


def test_inventory_rejects_duplicates(monkeypatch):
    monkeypatch.setattr(environments, "inventory", lambda *a: [dict(id="same", instruction="task")] * 50)
    with pytest.raises(ValueError):
        environments.load_tasks("osworld", None)


def test_grading_error_is_not_a_score():
    with pytest.raises(ValueError):
        run_episode("webarena", dict(id="a", instruction="check"),
                    (frame, lambda _: None, lambda: float("nan")), None, 1)
