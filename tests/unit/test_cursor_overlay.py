"""Cursor dwell ring: coordinate conversion and state -> colour/visibility (no NSWindow)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from core.controller import ControllerStatus
from core.events import ControlMode, GestureType
from core.state_machine import IntentState
from tests.conftest import make_config
from utils.cursor_overlay import (
    HIDDEN,
    RGBA,
    CursorOverlay,
    DwellRingModel,
    RingColor,
    ring_frame,
)

BASE = ControllerStatus(
    mode=ControlMode.ACTIVE,
    cursor=(700.0, 400.0),
    calibrating=False,
    calibration_progress=1.0,
    blink_state="IDLE",
    gesture_state=IntentState.IDLE,
    gesture_label=GestureType.NONE,
    gesture_progress=0.0,
    dragging=False,
    scrolling=False,
    notification=None,
    last_action="",
    dwell_progress=0.0,
    dwell_enabled=True,
)


def st(**changes: Any) -> ControllerStatus:
    return replace(BASE, **changes)


# ------------------------------------------------------------------ coordinates
def test_ring_frame_converts_quartz_top_left_to_cocoa_bottom_left() -> None:
    # cursor at the top-left corner of a 900 pt tall primary display, no offset
    assert ring_frame((0, 0), 48, (0, 0), 900) == (-24, 876, 48, 48)
    # cursor at the bottom-left corner
    assert ring_frame((0, 900), 48, (0, 0), 900) == (-24, -24, 48, 48)


def test_ring_sits_up_right_of_the_cursor_and_does_not_cover_it() -> None:
    x, y, w, h = ring_frame((700, 400), 48, (30, 30), 900)
    cursor_cocoa = (700, 900 - 400)
    assert (x + w / 2, y + h / 2) == (730, 530)  # centre: right and UP (Cocoa y grows up)
    inside = x <= cursor_cocoa[0] <= x + w and y <= cursor_cocoa[1] <= y + h
    assert not inside  # the click target under the cursor stays visible


def test_ring_frame_on_secondary_display_above_primary() -> None:
    # Quartz y is negative above the primary display; Cocoa y is then > primary height
    x, y, _, _ = ring_frame((100, -300), 48, (0, 0), 900)
    assert (x, y) == (76, 1176)


# ------------------------------------------------------------------ state model
def test_hidden_when_idle() -> None:
    assert DwellRingModel(300).update(0, st(), gate_pending=False) == HIDDEN


def test_amber_fills_with_progress() -> None:
    view = DwellRingModel(300).update(0, st(dwell_progress=0.4), False)
    assert (view.visible, view.color, view.progress, view.cursor) == (
        True,
        RingColor.AMBER,
        0.4,
        (700.0, 400.0),
    )


def test_green_flash_after_click_then_hidden() -> None:
    model = DwellRingModel(300)
    model.update(0, st(dwell_progress=0.97), False)
    flash = model.update(33, st(dwell_clicks=1, cursor=(705.0, 402.0)), False)
    assert (flash.visible, flash.color, flash.progress) == (True, RingColor.GREEN, 1.0)
    moved = model.update(200, st(dwell_clicks=1, cursor=(900.0, 100.0)), False)
    assert moved.color is RingColor.GREEN and moved.cursor == (705.0, 402.0)  # stays put
    assert model.update(340, st(dwell_clicks=1), False) == HIDDEN


def test_no_flash_on_first_frame_with_existing_count() -> None:
    assert DwellRingModel(300).update(0, st(dwell_clicks=5), False) == HIDDEN


def test_grey_while_gate_waits_and_dwell_is_latched() -> None:
    view = DwellRingModel(300).update(0, st(dwell_progress=0.0), gate_pending=True)
    assert (view.visible, view.color) == (True, RingColor.GREY)


def test_deliberate_dwell_on_dialog_shows_amber_progress() -> None:
    view = DwellRingModel(300).update(0, st(dwell_progress=0.5), gate_pending=True)
    assert view.color is RingColor.AMBER and view.progress == 0.5


@pytest.mark.parametrize(
    "mode",
    [ControlMode.PAUSED, ControlMode.LOW_LIGHT, ControlMode.EMERGENCY, ControlMode.VIEW_ONLY],
)
def test_hidden_when_not_active(mode: ControlMode) -> None:
    model = DwellRingModel(300)
    assert model.update(0, st(mode=mode, dwell_progress=0.5), gate_pending=True) == HIDDEN


def test_hidden_when_dwell_disabled() -> None:
    status = st(dwell_enabled=False, dwell_progress=0.5)
    assert DwellRingModel(300).update(0, status, gate_pending=True) == HIDDEN


def test_pause_cancels_flash() -> None:
    model = DwellRingModel(300)
    model.update(0, st(), False)
    model.update(10, st(dwell_clicks=1), False)
    assert model.update(20, st(dwell_clicks=1, mode=ControlMode.PAUSED), False) == HIDDEN
    assert model.update(30, st(dwell_clicks=1), False) == HIDDEN


def test_hidden_without_cursor() -> None:
    assert DwellRingModel(300).update(0, st(cursor=None, dwell_progress=0.5), False) == HIDDEN


# ------------------------------------------------------------- overlay wrapper
class FakeBackend:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.fail = fail

    def primary_height(self) -> float:
        return 900.0

    def move(self, x: float, y: float) -> None:
        if self.fail:
            raise RuntimeError("AppKit rusak")
        self.calls.append(("move", x, y))

    def set_ring(self, rgba: Any, progress: float) -> None:
        self.calls.append(("ring", rgba, progress))

    def show(self) -> None:
        self.calls.append(("show",))

    def hide(self) -> None:
        self.calls.append(("hide",))

    def close(self) -> None:
        self.calls.append(("close",))

    def count(self, name: str) -> int:
        return sum(1 for c in self.calls if c[0] == name)


def _overlay(backend: FakeBackend) -> CursorOverlay:
    return CursorOverlay(True, 48, (30, 30), 300, backend=backend)


def test_overlay_drives_backend_show_and_hide() -> None:
    backend = FakeBackend()
    overlay = _overlay(backend)
    overlay.update(0, st(dwell_progress=0.5), False)
    overlay.update(33, st(), False)
    overlay.update(66, st(), False)  # already hidden: nothing sent at all
    overlay.update(99, st(), False)
    assert backend.calls == [
        ("move", 706.0, 506.0),
        ("ring", RGBA[RingColor.AMBER], 0.5),
        ("show",),
        ("hide",),
    ]


def test_window_moves_only_when_ring_moved_more_than_1px() -> None:
    backend = FakeBackend()
    overlay = _overlay(backend)
    overlay.update(0, st(dwell_progress=0.5), False)
    for i, dx in enumerate((0.4, 0.9, -0.8, 1.0)):  # jitter within 1 px of the first spot
        overlay.update(33 * (i + 1), st(dwell_progress=0.5, cursor=(700 + dx, 400.0)), False)
    assert backend.count("move") == 1
    overlay.update(200, st(dwell_progress=0.5, cursor=(702.0, 400.0)), False)
    assert backend.count("move") == 2


def test_arc_updates_only_on_1_percent_or_colour_change() -> None:
    backend = FakeBackend()
    overlay = _overlay(backend)
    for i, p in enumerate((0.500, 0.503, 0.508, 0.509)):
        overlay.update(33 * i, st(dwell_progress=p), False)
    assert backend.count("ring") == 1  # all within 1 % of 0.500
    overlay.update(200, st(dwell_progress=0.511), False)
    assert backend.count("ring") == 2
    overlay.update(233, st(dwell_progress=0.0), gate_pending=True)  # grey, latched
    assert backend.calls[-1] == ("ring", RGBA[RingColor.GREY], 1.0)
    assert backend.count("show") == 1  # stayed visible: no re-show


def test_click_flash_is_sent_even_from_high_progress() -> None:
    backend = FakeBackend()
    overlay = _overlay(backend)
    overlay.update(0, st(dwell_progress=0.995), False)
    overlay.update(33, st(dwell_clicks=1), False)
    assert backend.calls[-1] == ("ring", RGBA[RingColor.GREEN], 1.0)


def test_backend_error_disables_overlay_without_raising() -> None:
    backend = FakeBackend(fail=True)
    overlay = _overlay(backend)
    overlay.update(0, st(dwell_progress=0.5), False)  # must not raise
    assert not overlay.enabled and ("close",) in backend.calls
    overlay.update(33, st(dwell_progress=0.6), False)  # still safe


def test_missing_appkit_turns_overlay_off(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_appkit(size: float) -> None:
        raise ImportError("No module named 'AppKit'")

    monkeypatch.setattr("utils.cursor_overlay._CocoaRing", no_appkit)
    overlay = CursorOverlay(True, 48, (30, 30), 300)
    assert not overlay.enabled
    assert overlay.update(0, st(dwell_progress=0.5), False).visible  # model still works


def test_disabled_overlay_never_creates_a_window(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(size: float) -> None:
        raise AssertionError("window created")

    monkeypatch.setattr("utils.cursor_overlay._CocoaRing", boom)
    cfg = make_config(GESTRA_DWELL_OVERLAY_ENABLED="false")
    assert not CursorOverlay.from_config(cfg).enabled
    cfg = make_config(GESTRA_DWELL_ENABLED="false")  # dwell off -> no overlay either
    assert not CursorOverlay.from_config(cfg).enabled


def test_config_defaults_and_validation() -> None:
    cfg = make_config()
    assert cfg.dwell_overlay_enabled and cfg.dwell_overlay_size_px == 48
    assert (cfg.dwell_overlay_offset_x_px, cfg.dwell_overlay_offset_y_px) == (30, 30)
    from core.config import ConfigError

    with pytest.raises(ConfigError, match="GESTRA_DWELL_OVERLAY_SIZE_PX"):
        make_config(GESTRA_DWELL_OVERLAY_SIZE_PX="4")
