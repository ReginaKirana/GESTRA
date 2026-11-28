"""Dwell click: fires once after the hold time, never repeats in place, respects modes."""

from __future__ import annotations

import pytest

from core.config import load_config
from core.controller import ConfirmationHooks, Controller
from core.dwell import DwellClicker
from core.events import ControlMode, GestureType
from executor.mouse import MouseController
from perception.cursor import CursorMapper
from perception.face import DoubleBlinkDetector
from perception.hand import GestureRecognizer
from tests.unit.test_controller import OK_LIGHT, face, hand
from tests.unit.test_mouse import FakeBackend

# ------------------------------------------------------------- DwellClicker


def _feed(d: DwellClicker, pos, start: float, end: float, step: float = 33.0) -> list[float]:
    """Feed a fixed position from start..end ms; return the times a click fired."""
    fired, t = [], start
    while t <= end:
        if d.update(pos, t):
            fired.append(t)
        t += step
    return fired


def _armed(time_ms: float = 1000, radius: float = 25) -> DwellClicker:
    d = DwellClicker(time_ms, radius)
    d.update((0, 0), 0)
    d.update((200, 200), 1)  # moved out of the radius: armed
    return d


def test_starts_latched_so_a_resting_cursor_never_clicks() -> None:
    d = DwellClicker(1000, 25)
    assert _feed(d, (100, 100), 0, 5000) == []


def test_fires_once_after_dwell_time() -> None:
    d = _armed()
    fired = _feed(d, (200, 200), 34, 4000)
    assert len(fired) == 1
    assert 1000 <= fired[0] < 1100  # just after the hold time, not before


def test_no_click_before_dwell_time() -> None:
    d = _armed()
    assert _feed(d, (200, 200), 34, 950) == []
    assert 0.9 < d.progress(950) < 1.0


def test_jitter_inside_radius_still_dwells_and_does_not_repeat() -> None:
    d = _armed(radius=25)
    fired, t = [], 34.0
    while t <= 4000:
        jitter = 15 if int(t / 33) % 2 else -15  # +-15 px tremor, inside 25 px
        if d.update((200 + jitter, 200), t):
            fired.append(t)
        t += 33
    assert len(fired) == 1


def test_must_leave_radius_before_next_click() -> None:
    d = _armed()
    assert len(_feed(d, (200, 200), 34, 2000)) == 1
    assert _feed(d, (210, 205), 2033, 5000) == []  # small move inside radius: still latched
    assert d.progress(5000) == 0.0
    assert len(_feed(d, (400, 200), 5033, 7000)) == 1  # moved out, dwelled again: click


def test_suspend_requires_movement() -> None:
    d = _armed()
    _feed(d, (200, 200), 34, 500)
    d.suspend()
    assert _feed(d, (200, 200), 533, 4000) == []
    assert len(_feed(d, (300, 300), 4033, 6000)) == 1


def test_hold_freezes_timer_without_reset() -> None:
    d = _armed()
    _feed(d, (200, 200), 34, 600)
    d.hold(633)  # eyes closed for 2 s
    assert d.progress(2633) == pytest.approx(d.progress(633))
    fired = _feed(d, (200, 200), 2633, 4000)
    assert len(fired) == 1
    assert 2950 <= fired[0] <= 3100  # ~600 ms done before, ~400 ms after the hold


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        DwellClicker(0, 25)


# ------------------------------------------------------- controller wiring


def _controller(pending=lambda: False, **env: str):
    cfg = load_config(None, environ={"GESTRA_CALIBRATION_FRAMES": "1", **env})
    backend = FakeBackend()
    ctrl = Controller(
        cfg,
        CursorMapper.from_config(cfg, (1440, 900)),
        DoubleBlinkDetector.from_config(cfg),
        GestureRecognizer.from_config(cfg),
        MouseController(backend, cfg.failsafe_margin_px),
        ConfirmationHooks(pending=pending, respond=lambda ok: None),
    )
    return ctrl, backend


def _drive(ctrl, start, end, yaw=0.0, g=GestureType.NONE, closed=False):
    t, status = start, None
    while t <= end:
        status = ctrl.step(face(t, yaw, closed), hand(t, g), OK_LIGHT, t)
        t += 33.0
    return status


def clicks(backend: FakeBackend) -> int:
    return sum(1 for c in backend.calls if c[0] == "click")


def test_controller_dwell_clicks_once_then_waits_for_movement() -> None:
    ctrl, backend = _controller()
    _drive(ctrl, 0, 1500, yaw=0)  # calibrate + rest at centre: latched, no click
    assert clicks(backend) == 0
    status = _drive(ctrl, 1533, 5000, yaw=10)  # turn head, then hold still
    assert clicks(backend) == 1
    assert status.dwell_enabled and status.dwell_progress == 0.0  # latched after the click
    _drive(ctrl, 5033, 8000, yaw=10)
    assert clicks(backend) == 1  # no repeat in the same place
    status = _drive(ctrl, 8033, 11000, yaw=-10)
    assert clicks(backend) == 2  # moved out of the radius, dwelled again
    assert status.dwell_clicks == 2  # display counter mirrors the real clicks


def test_progress_is_reported_while_dwelling() -> None:
    ctrl, _ = _controller()
    _drive(ctrl, 0, 1000, yaw=0)
    status = _drive(ctrl, 1033, 1700, yaw=10)  # moved, now holding: ring is filling
    assert 0.0 < status.dwell_progress < 1.0
    assert status.last_action != "klik (dwell)"


def test_no_dwell_click_while_paused() -> None:
    ctrl, backend = _controller()
    _drive(ctrl, 0, 1000)
    ctrl.toggle_pause(1000)
    assert ctrl.mode is ControlMode.PAUSED
    _drive(ctrl, 1033, 5000, yaw=10)
    assert clicks(backend) == 0


def test_no_dwell_click_while_dragging() -> None:
    ctrl, backend = _controller()
    _drive(ctrl, 0, 1000)
    _drive(ctrl, 1033, 5000, yaw=10, g=GestureType.FIST)
    assert ctrl.dragging and clicks(backend) == 0


def test_dwell_disabled_by_config() -> None:
    ctrl, backend = _controller(GESTRA_DWELL_ENABLED="false")
    _drive(ctrl, 0, 1000)
    status = _drive(ctrl, 1033, 5000, yaw=10)
    assert clicks(backend) == 0 and not status.dwell_enabled


def test_safety_gate_prompt_under_resting_cursor_is_not_dwell_clicked() -> None:
    pending = [False]
    ctrl, backend = _controller(pending=lambda: pending[0])
    _drive(ctrl, 0, 1000)
    _drive(ctrl, 1033, 1600, yaw=10)  # moved and dwelling (~0.5 s in)
    pending[0] = True  # confirmation dialog appears
    _drive(ctrl, 1633, 5000, yaw=10)
    assert clicks(backend) == 0  # resting cursor never confirms by itself
    _drive(ctrl, 5033, 8000, yaw=-10)  # user deliberately moves and holds
    assert clicks(backend) == 1


# ----------------------------------------------------------- blink / voice


def _double_blink(ctrl, start: float, yaw: float = 10.0) -> None:
    for closed, dur in ((True, 150), (False, 150), (True, 150), (False, 300)):
        _drive(ctrl, start, start + dur, yaw=yaw, closed=closed)
        start += dur + 33


def test_double_blink_does_not_click_by_default() -> None:
    ctrl, backend = _controller(GESTRA_DWELL_ENABLED="false")
    assert ctrl.cfg.blink_click_enabled is False
    _drive(ctrl, 0, 1000)
    _double_blink(ctrl, 1033)
    assert clicks(backend) == 0


def test_double_blink_clicks_when_enabled() -> None:
    ctrl, backend = _controller(GESTRA_DWELL_ENABLED="false", GESTRA_BLINK_CLICK_ENABLED="true")
    _drive(ctrl, 0, 1000)
    _double_blink(ctrl, 1033)
    assert clicks(backend) == 1


def test_natural_blink_does_not_reset_dwell() -> None:
    ctrl, backend = _controller()
    _drive(ctrl, 0, 1000)
    _drive(ctrl, 1033, 1900, yaw=10)
    _drive(ctrl, 1933, 2050, yaw=10, closed=True)  # ~120 ms blink mid-dwell
    _drive(ctrl, 2083, 4000, yaw=10)
    assert clicks(backend) == 1


def test_voice_click_clicks_and_blocks_immediate_dwell() -> None:
    ctrl, backend = _controller()
    _drive(ctrl, 0, 1000)
    _drive(ctrl, 1033, 1500, yaw=10)
    ctrl.click_now(1500)
    assert clicks(backend) == 1
    _drive(ctrl, 1533, 4000, yaw=10)
    assert clicks(backend) == 1  # no second (dwell) click at the same spot
