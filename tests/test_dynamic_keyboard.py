import pytest

from skycua.serving.types import ActionPlan, AtomicAction
from tools.dynamic.actions import check_keyboard_support, normalize_hotkey


@pytest.mark.parametrize("action, expected", [
    (AtomicAction("key", key="Enter"), "Enter"),
    (AtomicAction("hotkey", keys=("ctrl", "a")), "Control+a"),
    (AtomicAction("key_down", keys=("shift",)), "Shift"),
    (AtomicAction("key_up", keys=("shift",)), "Shift"),
])
def test_keyboard_plan_validation(action, expected):
    check_keyboard_support(ActionPlan((action,)))
    assert normalize_hotkey(action.keys or action.key) == expected


def test_pointer_plan_validation():
    check_keyboard_support(ActionPlan((AtomicAction("click", point=(.5, .5)),)))
