"""Unit tests for core.controller: mode handling and gesture -> mouse mapping."""

import pytest

from core.config import load_config
from core.controller import Controller
from core.events import (
    ControlMode,
    FaceObservation,
    GestureType,
    HandObservation,
    HeadPose,
    LightingStatus,
)
from executor.mouse import MouseController
from perception.cursor import CursorMapper
from perception.face import DoubleBlinkDetector
from perception.hand import GestureRecognizer
from tests.unit.test_mouse import FakeBackend

OK_LIGHT = LightingStatus(120, False)
DARK = LightingStatus(10, True, "cahaya terlalu gelap")


@pytest.fixture()
def setup():
    cfg = load_config(None, environ={"GESTRA_CALIBRATION_FRAMES": "1"})
    backend = FakeBackend()
    ctrl = Controller(
        cfg,
        CursorMapper.from_config(cfg, (1440, 900)),
        DoubleBlinkDetector.from_config(cfg),
        GestureRecognizer.from_config(cfg),
        MouseController(backend, cfg.failsafe_margin_px),
    )
    return ctrl, backend


def face(t: float, yaw: float = 0.0, closed: bool = False) -> FaceObservation:
    return FaceObservation(True, t, HeadPose(yaw, 0, 0, t), eyes_closed=closed)


def hand(t: float, g: GestureType = GestureType.NONE, y: float = 0.5) -> HandObservation:
    return HandObservation(g is not GestureType.NONE, t, g, position=(0.5, y))


def run(ctrl, start, end, g=GestureType.NONE, light=OK_LIGHT, y=0.5, closed=False):
    t = start
    status = None
    while t <= end:
        status = ctrl.step(face(t, closed=closed), hand(t, g, y), light, t)
        t += 33.0
    return status


def kinds(backend: FakeBackend) -> list[str]:
    return [c[0] for c in backend.calls if c[0] != "move"]


def test_head_moves_cursor_when_active(setup) -> None:
    ctrl, backend = setup
    run(ctrl, 0, 200)
    assert ctrl.mode is ControlMode.ACTIVE
    assert any(c[0] == "move" for c in backend.calls)


def test_pinch_clicks_once(setup) -> None:
    ctrl, backend = setup
    run(ctrl, 0, 1000, GestureType.PINCH)
    run(ctrl, 1033, 1500)
    assert kinds(backend) == ["click"]


def test_fist_drag_press_and_release(setup) -> None:
    ctrl, backend = setup
    run(ctrl, 0, 600, GestureType.FIST)
    assert ctrl.dragging
    run(ctrl, 633, 1200)
    assert not ctrl.dragging
    assert kinds(backend) == ["down", "up"]


def test_two_finger_scroll_up(setup) -> None:
    ctrl, backend = setup
    run(ctrl, 0, 300, GestureType.TWO_FINGER, y=0.5)
    run(ctrl, 333, 1500, GestureType.TWO_FINGER, y=0.3)  # hand moved up
    scrolls = [c[1] for c in backend.calls if c[0] == "scroll"]
    assert scrolls and all(s > 0 for s in scrolls)


def test_open_palm_pauses_and_blocks_clicks(setup) -> None:
    ctrl, backend = setup
    run(ctrl, 0, 1300, GestureType.OPEN_PALM)
    assert ctrl.mode is ControlMode.PAUSED
    run(ctrl, 1333, 2000)
    n_moves = len(backend.calls)
    run(ctrl, 2033, 3000, GestureType.PINCH)
    assert len(backend.calls) == n_moves  # frozen, no click


def test_low_light_freezes_and_releases_drag(setup) -> None:
    ctrl, backend = setup
    run(ctrl, 0, 600, GestureType.FIST)
    assert ctrl.dragging
    status = run(ctrl, 633, 700, GestureType.FIST, light=DARK)
    assert status.mode is ControlMode.LOW_LIGHT
    assert not ctrl.dragging and backend.calls[-1][0] == "up"
    n = len(backend.calls)
    run(ctrl, 733, 1500, light=DARK)
    assert len(backend.calls) == n
    assert run(ctrl, 1533, 1600).mode is ControlMode.ACTIVE


def test_failsafe_enters_emergency_until_keyboard_reset(setup) -> None:
    ctrl, backend = setup
    run(ctrl, 0, 100)
    backend.real_pos = (0, 0)
    status = run(ctrl, 133, 200)
    assert status.mode is ControlMode.EMERGENCY
    backend.real_pos = (700, 400)
    run(ctrl, 233, 1500, GestureType.OPEN_PALM)  # gestures cannot leave emergency
    assert ctrl.mode is ControlMode.EMERGENCY
    ctrl.resume_from_emergency(1600)
    assert ctrl.mode is ControlMode.PAUSED


def test_view_only_never_touches_mouse() -> None:
    cfg = load_config(None, environ={"GESTRA_CALIBRATION_FRAMES": "1"})
    ctrl = Controller(
        cfg,
        CursorMapper.from_config(cfg, (1440, 900)),
        DoubleBlinkDetector.from_config(cfg),
        GestureRecognizer.from_config(cfg),
        None,
    )
    status = run(ctrl, 0, 1000, GestureType.PINCH)
    assert status.mode is ControlMode.VIEW_ONLY
    assert "simulasi" in status.last_action


def test_scroll_clutch_does_not_trigger_drag(setup) -> None:
    ctrl, backend = setup
    run(ctrl, 0, 300, GestureType.TWO_FINGER, y=0.5)
    run(ctrl, 333, 900, GestureType.TWO_FINGER, y=0.3)  # scroll up
    run(ctrl, 933, 2500, GestureType.FIST, y=0.6)  # fold fingers, move hand back down
    assert not ctrl.dragging
    assert "down" not in kinds(backend)
