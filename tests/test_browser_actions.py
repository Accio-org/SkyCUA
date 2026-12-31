import pytest

from skycua.unified_actions import UnifiedAction, from_platform, to_platform, translate_webarena_action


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
