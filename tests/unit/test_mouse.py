"""Unit tests for executor.mouse (fake backend: no real cursor movement)."""

import pytest

import executor.mouse as mouse_mod
from core.events import MouseAction, MouseCommand
from executor.mouse import FailSafeError, MouseController


class FakeBackend:
    name = "fake"

    def __init__(self, size=(1440, 900)) -> None:
        self.size = size
        self.real_pos = (700.0, 400.0)
        self.calls: list[tuple] = []

    def screen_size(self):
        return self.size

    def position(self):
        return self.real_pos

    def move(self, x, y, dragging):
        self.real_pos = (x, y)
        self.calls.append(("move", x, y, dragging))

    def button(self, down, x, y):
        self.calls.append(("down" if down else "up", x, y))

    def click(self, x, y):
        self.calls.append(("click", x, y))

    def scroll(self, lines):
        self.calls.append(("scroll", lines))


@pytest.fixture()
def fake() -> FakeBackend:
    return FakeBackend()


@pytest.fixture()
def mc(fake: FakeBackend) -> MouseController:
    return MouseController(fake, failsafe_margin_px=4)


def test_targets_are_clamped_out_of_corner_zones(mc: MouseController) -> None:
    for x, y in [(-50, -50), (0, 0), (5000, 5000), (1439, 0), (0, 899)]:
        cx, cy = mc.clamp(x, y)
        assert not mc.in_failsafe_corner(cx, cy)
        assert 0 <= cx < 1440 and 0 <= cy < 900


def test_head_cursor_can_never_trigger_failsafe(mc: MouseController, fake: FakeBackend) -> None:
    for x, y in [(0, 0), (1440, 900), (0, 900), (1440, 0)]:
        mc.move_to(x, y)  # must not raise
    assert len([c for c in fake.calls if c[0] == "move"]) == 4


@pytest.mark.parametrize("corner", [(0, 0), (1439, 0), (0, 899), (1439, 899), (3, 2)])
def test_physical_cursor_in_corner_raises_failsafe(
    mc: MouseController, fake: FakeBackend, corner: tuple[int, int]
) -> None:
    fake.real_pos = corner
    with pytest.raises(FailSafeError):
        mc.move_to(700, 400)
    with pytest.raises(FailSafeError):
        mc.click()


def test_failsafe_releases_held_button(mc: MouseController, fake: FakeBackend) -> None:
    mc.press()
    fake.real_pos = (0, 0)
    with pytest.raises(FailSafeError):
        mc.move_to(100, 100)
    assert not mc.pressed
    assert fake.calls[-1][0] == "up"


def test_edge_but_not_corner_is_allowed(mc: MouseController, fake: FakeBackend) -> None:
    fake.real_pos = (0, 450)
    mc.move_to(10, 450)


def test_drag_sends_dragged_moves_and_single_press(mc: MouseController, fake: FakeBackend) -> None:
    mc.press()
    mc.press()  # idempotent
    mc.move_to(800, 500)
    mc.release()
    mc.release()  # idempotent
    kinds = [c[0] for c in fake.calls]
    assert kinds == ["down", "move", "up"]
    assert fake.calls[1][3] is True  # dragging flag


def test_execute_dispatches_commands(mc: MouseController, fake: FakeBackend) -> None:
    mc.execute(MouseCommand(MouseAction.MOVE, 100, 200))
    mc.execute(MouseCommand(MouseAction.CLICK))
    mc.execute(MouseCommand(MouseAction.SCROLL, scroll_lines=3))
    mc.execute(MouseCommand(MouseAction.SCROLL, scroll_lines=0))  # no-op
    assert [c[0] for c in fake.calls] == ["move", "click", "scroll"]
    assert fake.calls[1][1:] == (100, 200)


def test_falls_back_to_pyautogui_when_quartz_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    class Boom:
        def __init__(self) -> None:
            raise ImportError("no Quartz")

    sentinel = FakeBackend()
    monkeypatch.setattr(mouse_mod, "QuartzBackend", Boom)
    monkeypatch.setattr(mouse_mod, "PyAutoGUIBackend", lambda: sentinel)
    assert mouse_mod.create_backend() is sentinel


def test_pyautogui_backend_keeps_failsafe_enabled() -> None:
    pyautogui = pytest.importorskip("pyautogui")
    mouse_mod.PyAutoGUIBackend()
    assert pyautogui.FAILSAFE is True
