"""Dwell-click progress ring that follows the real cursor (display only).

A small, borderless, transparent, click-through NSWindow sits slightly up-right of the
cursor so it never hides the click target:
- amber arc: dwell progress (`ControllerStatus.dwell_progress`)
- short green flash: a dwell click just happened (`ControllerStatus.dwell_clicks` grew)
- grey ring: dwell is latched because the safety gate is waiting
- hidden: idle, paused / any non-active mode, or dwell disabled

The window ignores mouse events, so the dwell click (a Quartz event at the cursor)
always lands on the app underneath, never on the ring. If AppKit is missing or anything
fails, the overlay turns itself off and the app keeps running.

Coordinates: Quartz (cursor) has its origin top-left of the primary display with y going
down; Cocoa windows use bottom-left with y going up.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from core.config import Config
from core.controller import ControllerStatus
from core.events import ControlMode

log = logging.getLogger(__name__)


class RingColor(StrEnum):
    """Colour of the ring (mapped to RGBA by the backend)."""

    AMBER = "amber"  # filling
    GREEN = "green"  # click flash
    GREY = "grey"  # latched while the safety gate waits


RGBA: dict[RingColor, tuple[float, float, float, float]] = {
    RingColor.AMBER: (1.0, 0.71, 0.28, 0.95),  # #FFB547
    RingColor.GREEN: (0.47, 0.86, 0.47, 0.95),
    RingColor.GREY: (0.62, 0.62, 0.66, 0.85),
}
TRACK_RGBA = (0.05, 0.07, 0.13, 0.45)  # navy track behind the arc


@dataclass(frozen=True, slots=True)
class RingView:
    """What to draw this frame."""

    visible: bool
    color: RingColor = RingColor.AMBER
    progress: float = 0.0  # 0..1 arc length
    cursor: tuple[float, float] | None = None  # Quartz coordinates


HIDDEN = RingView(False)


class DwellRingModel:
    """Maps controller/gate state to a `RingView` (pure logic, no AppKit)."""

    def __init__(self, flash_ms: float) -> None:
        self.flash_ms = flash_ms
        self._clicks: int | None = None
        self._flash_until = -1.0
        self._flash_at: tuple[float, float] | None = None

    def update(self, now_ms: float, status: ControllerStatus, gate_pending: bool) -> RingView:
        """One frame of overlay state."""
        clicked = self._clicks is not None and status.dwell_clicks > self._clicks
        self._clicks = status.dwell_clicks
        if not status.dwell_enabled or status.mode is not ControlMode.ACTIVE:
            self._flash_until = -1.0
            return HIDDEN
        if clicked:
            self._flash_until = now_ms + self.flash_ms
            self._flash_at = status.cursor
        if now_ms < self._flash_until:
            # stays where the click happened, even if the head already moves on
            return RingView(True, RingColor.GREEN, 1.0, self._flash_at or status.cursor)
        if status.cursor is None:
            return HIDDEN
        if status.dwell_progress > 0.0:
            return RingView(True, RingColor.AMBER, min(1.0, status.dwell_progress), status.cursor)
        if gate_pending:
            return RingView(True, RingColor.GREY, 1.0, status.cursor)
        return HIDDEN


def ring_frame(
    cursor: tuple[float, float],
    size: float,
    offset: tuple[float, float],
    primary_height: float,
) -> tuple[float, float, float, float]:
    """Cocoa window frame (x, y, w, h) for a ring of `size` whose centre is `offset`
    (right, up) from the Quartz `cursor` position."""
    cx = cursor[0] + offset[0]
    cy_quartz = cursor[1] - offset[1]  # "up" is smaller y in Quartz
    cy_cocoa = primary_height - cy_quartz
    return (cx - size / 2.0, cy_cocoa - size / 2.0, size, size)


# ----------------------------------------------------------------- Cocoa backend
_VIEW_CLASS: Any = None


def _view_class() -> Any:
    """NSView subclass drawing the ring (defined once; needs AppKit)."""
    global _VIEW_CLASS
    if _VIEW_CLASS is not None:
        return _VIEW_CLASS
    import AppKit  # noqa: PLC0415 - optional dependency, macOS only
    import objc  # noqa: PLC0415

    class GestraDwellRingView(AppKit.NSView):  # type: ignore[misc]
        def initWithFrame_(self, frame: Any) -> Any:
            self = objc.super(GestraDwellRingView, self).initWithFrame_(frame)
            if self is None:
                return None
            self.ring_progress = 0.0
            self.ring_rgba = RGBA[RingColor.AMBER]
            return self

        def isOpaque(self) -> bool:
            return False

        def drawRect_(self, rect: Any) -> None:
            AppKit.NSColor.clearColor().set()
            AppKit.NSRectFillUsingOperation(rect, AppKit.NSCompositingOperationCopy)
            bounds = self.bounds()
            line = max(3.0, bounds.size.width / 9.0)
            radius = bounds.size.width / 2.0 - line / 2.0 - 1.0
            center = AppKit.NSMakePoint(bounds.size.width / 2.0, bounds.size.height / 2.0)

            track = AppKit.NSBezierPath.bezierPath()
            track.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_(
                center, radius, 0.0, 360.0
            )
            track.setLineWidth_(line)
            AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(*TRACK_RGBA).set()
            track.stroke()

            progress = max(0.0, min(1.0, float(self.ring_progress)))
            if progress <= 0.0:
                return
            arc = AppKit.NSBezierPath.bezierPath()
            # clockwise from 12 o'clock (Cocoa angles are counter-clockwise from 3 o'clock)
            arc.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_clockwise_(
                center, radius, 90.0, 90.0 - 360.0 * progress, True
            )
            arc.setLineWidth_(line)
            arc.setLineCapStyle_(AppKit.NSLineCapStyleRound)
            AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(*self.ring_rgba).set()
            arc.stroke()

    _VIEW_CLASS = GestraDwellRingView
    return _VIEW_CLASS


class _CocoaRing:
    """The actual click-through overlay window (main thread only)."""

    def __init__(self, size: float) -> None:
        import AppKit  # noqa: PLC0415

        self._appkit = AppKit
        AppKit.NSApplication.sharedApplication()  # same NSApp the OpenCV HUD uses
        rect = AppKit.NSMakeRect(0, 0, size, size)
        window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            rect, AppKit.NSWindowStyleMaskBorderless, AppKit.NSBackingStoreBuffered, False
        )
        window.setOpaque_(False)
        window.setBackgroundColor_(AppKit.NSColor.clearColor())
        window.setIgnoresMouseEvents_(True)  # click-through: dwell never clicks the ring
        window.setHasShadow_(False)
        window.setLevel_(AppKit.NSStatusWindowLevel)
        window.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle
        )
        window.setHidesOnDeactivate_(False)
        window.setReleasedWhenClosed_(False)
        view = _view_class().alloc().initWithFrame_(rect)
        window.setContentView_(view)
        self._window = window
        self._view = view
        self._shown = False

    @staticmethod
    def primary_height() -> float:
        import AppKit  # noqa: PLC0415

        screens = AppKit.NSScreen.screens()
        return float(screens[0].frame().size.height) if screens else 0.0

    def show(self, frame: tuple[float, float, float, float], rgba: Any, progress: float) -> None:
        self._window.setFrame_display_(self._appkit.NSMakeRect(*frame), False)
        self._view.ring_rgba = rgba
        self._view.ring_progress = progress
        self._view.setNeedsDisplay_(True)
        self._view.displayIfNeeded()
        if not self._shown:
            self._window.orderFrontRegardless()  # shown without taking focus
            self._shown = True

    def hide(self) -> None:
        if self._shown:
            self._window.orderOut_(None)
            self._shown = False

    def close(self) -> None:
        self.hide()
        self._window.close()


class CursorOverlay:
    """Updates the cursor ring from the main loop; a no-op when disabled or unavailable."""

    def __init__(
        self,
        enabled: bool,
        size_px: float,
        offset_px: tuple[float, float],
        flash_ms: float,
        backend: Any = None,
    ) -> None:
        self.model = DwellRingModel(flash_ms)
        self.size = size_px
        self.offset = offset_px
        self._backend = backend
        self._primary_height = 0.0
        self.enabled = enabled
        self._last: RingView = HIDDEN
        if enabled and backend is None:
            try:
                self._backend = _CocoaRing(size_px)
                self._primary_height = _CocoaRing.primary_height()
            except Exception as exc:  # noqa: BLE001 - AppKit missing / no GUI session
                log.warning("Overlay dwell di kursor nonaktif: %s", exc)
                self.enabled = False
        elif backend is not None:
            self._primary_height = float(getattr(backend, "primary_height", lambda: 0.0)())

    @classmethod
    def from_config(cls, cfg: Config) -> CursorOverlay:
        """Overlay settings from `.env` (`GESTRA_DWELL_OVERLAY_*`)."""
        return cls(
            cfg.dwell_overlay_enabled and cfg.dwell_enabled,
            cfg.dwell_overlay_size_px,
            (cfg.dwell_overlay_offset_x_px, cfg.dwell_overlay_offset_y_px),
            cfg.dwell_overlay_flash_ms,
        )

    def update(self, now_ms: float, status: ControllerStatus, gate_pending: bool) -> RingView:
        """Call once per frame on the main thread. Never raises."""
        view = self.model.update(now_ms, status, gate_pending)
        if not self.enabled or self._backend is None:
            return view
        try:
            if view.visible and view.cursor is not None:
                frame = ring_frame(view.cursor, self.size, self.offset, self._primary_height)
                self._backend.show(frame, RGBA[view.color], view.progress)
            elif self._last.visible:
                self._backend.hide()
        except Exception as exc:  # noqa: BLE001 - display only: never break the loop
            log.warning("Overlay dwell di kursor dimatikan karena galat: %s", exc)
            self.close()
            self.enabled = False
        self._last = view
        return view

    def close(self) -> None:
        """Remove the overlay window."""
        backend, self._backend = self._backend, None
        if backend is not None:
            with contextlib.suppress(Exception):  # display only: never fail on shutdown
                backend.close()
