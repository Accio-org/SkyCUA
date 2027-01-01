from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from skycua.serving.types import AtomicAction
from skycua.unified_actions import UnifiedAction, from_platform, to_platform, translate_webarena_action
from tools.dynamic.actions import BrowserExecutor, UnsupportedAction


@pytest.mark.parametrize("command", [
    "click(0, 999)", "double_click(2, 3)", "right_click(90, 1)", "done()", "go_back()",
    'key("Control+a")', 'scroll(20, 10, "down", 3)',
    'type(4, 7, "hello", clear=true, enter=false)',
    'type_focused("世界", clear=false, enter=true)',
])
def test_browser_roundtrip(command):
    action = from_platform("webarena", command)
    assert to_platform("webarena", action) == command
    assert translate_webarena_action(action) == (command, None)


def test_browser_literals():
    action = UnifiedAction("type", text='first "quoted"\nsecond')
    assert from_platform("webarena", to_platform("webarena", action)) == action
    with pytest.raises(ValueError):
        from_platform("webarena", 'type_focused(2, 4, "text")')
    with pytest.raises(ValueError):
        from_platform("webarena", 'type_focused(print("x"))')


def test_focused_typing_flags():
    expected = UnifiedAction("type", text="value", enter=True)
    assert from_platform("webarena", 'type_focused("value", false, true)') == expected
    assert from_platform("webarena", 'type_focused(text="value", enter=true)') == expected
    with pytest.raises(ValueError):
        from_platform("webarena", 'type_focused("value", text="duplicate")')


def _select_executor():
    def evaluate(script, arg=None):
        if "selectedIndex" not in script:
            return {"id": "sel-1", "options": [{"text": "A", "value": "a"},
                                               {"text": "B", "value": "b"}]}
        return "B"
    page = SimpleNamespace(mouse=Mock(), keyboard=Mock(), evaluate=Mock(side_effect=evaluate),
                           wait_for_timeout=Mock(), viewport_size={"width": 800, "height": 600},
                           url="https://example.com/")
    return BrowserExecutor(page, allow_select=True, allow_get_url=True, settle_ms=0)


@pytest.mark.parametrize("meta", ["screenshot", "wait", "take_note", "get_url"])
def test_meta_action_keeps_pending_select(meta):
    executor = _select_executor()
    executor.execute(AtomicAction("click", point=(0.5, 0.5)))
    executor.execute(AtomicAction(meta, text="note"))
    executor.execute(AtomicAction("select_option", index=1))
    assert executor.feedback == "Selected option: B"


def test_page_action_discards_pending_select():
    executor = _select_executor()
    executor.execute(AtomicAction("click", point=(0.5, 0.5)))
    executor.execute(AtomicAction("hover", point=(0.1, 0.1)))
    with pytest.raises(UnsupportedAction):
        executor.execute(AtomicAction("select_option", index=1))
