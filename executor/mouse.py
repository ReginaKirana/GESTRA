"""Mouse executor: Quartz Event Services (primary) with PyAutoGUI fallback.

Safety: the screen corners are an emergency stop (like PyAutoGUI FAILSAFE). The head
cursor is clamped `margin` px away from every edge, so only a physical mouse/trackpad
can reach a corner; when it does, buttons are released and `FailSafeError` is raised.
"""

from __future__ import annotations

import logging
from typing import Protocol

from core.events import MouseAction, MouseCommand

log = logging.getLogger(__name__)


class FailSafeError(RuntimeError):
    """The cursor was moved into a screen corner: stop all automated input."""


class MouseBackend(Protocol):
    """Low-level OS mouse driver."""

    name: str

    def screen_size(self) -> tuple[int, int]: ...
    def position(self) -> tuple[float, float]: ...
    def move(self, x: float, y: float, dragging: bool) -> None: ...
    def button(self, down: bool, x: float, y: float) -> None: ...
    def click(self, x: float, y: float) -> None: ...
    def scroll(self, lines: int) -> None: ...


class QuartzBackend:
    """Posts CGEvents directly (lowest latency). Needs the Accessibility permission."""

    name = "quartz"

    def __init__(self) -> None:
        import Quartz  # noqa: N813 - pyobjc framework module

        self._q = Quartz

    def screen_size(self) -> tuple[int, int]:
        q = self._q
        bounds = q.CGDisplayBounds(q.CGMainDisplayID())
        return int(bounds.size.width), int(bounds.size.height)

    def position(self) -> tuple[float, float]:
        q = self._q
        loc = q.CGEventGetLocation(q.CGEventCreate(None))
        return float(loc.x), float(loc.y)

    def _post(self, event_type: int, x: float, y: float, click_state: int = 0) -> None:
        q = self._q
        event = q.CGEventCreateMouseEvent(None, event_type, (x, y), q.kCGMouseButtonLeft)
        if click_state:
            q.CGEventSetIntegerValueField(event, q.kCGMouseEventClickState, click_state)
        q.CGEventPost(q.kCGHIDEventTap, event)

    def move(self, x: float, y: float, dragging: bool) -> None:
        q = self._q
        self._post(q.kCGEventLeftMouseDragged if dragging else q.kCGEventMouseMoved, x, y)

    def button(self, down: bool, x: float, y: float) -> None:
        q = self._q
        self._post(q.kCGEventLeftMouseDown if down else q.kCGEventLeftMouseUp, x, y, 1)

    def click(self, x: float, y: float) -> None:
        self.button(True, x, y)
        self.button(False, x, y)

    def scroll(self, lines: int) -> None:
        q = self._q
        event = q.CGEventCreateScrollWheelEvent(None, q.kCGScrollEventUnitLine, 1, lines)
        q.CGEventPost(q.kCGHIDEventTap, event)


class PyAutoGUIBackend:
    """Fallback driver. FAILSAFE stays enabled; PAUSE is 0 to keep cursor latency low."""

    name = "pyautogui"

    def __init__(self) -> None:
        import pyautogui

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0
        self._p = pyautogui

    def _guard(self, fn, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        try:
            fn(*args, **kwargs)
        except self._p.FailSafeException as exc:
            raise FailSafeError("PyAutoGUI failsafe: kursor di pojok layar") from exc

    def screen_size(self) -> tuple[int, int]:
        w, h = self._p.size()
        return int(w), int(h)

    def position(self) -> tuple[float, float]:
        x, y = self._p.position()
        return float(x), float(y)

    def move(self, x: float, y: float, dragging: bool) -> None:
        self._guard(self._p.moveTo, x, y, _pause=False)

    def button(self, down: bool, x: float, y: float) -> None:
        fn = self._p.mouseDown if down else self._p.mouseUp
        self._guard(fn, x, y, _pause=False)

    def click(self, x: float, y: float) -> None:
        self._guard(self._p.click, x, y, _pause=False)

    def scroll(self, lines: int) -> None:
        self._guard(self._p.scroll, lines, _pause=False)


class MouseController:
    """Safe, stateful mouse API used by the understanding layer."""

    def __init__(self, backend: MouseBackend, failsafe_margin_px: int) -> None:
        self.backend = backend
        self.margin = failsafe_margin_px
        self.screen_w, self.screen_h = backend.screen_size()
        self.pressed = False
        self.position = (self.screen_w / 2.0, self.screen_h / 2.0)

    @property
    def screen_size(self) -> tuple[int, int]:
        """Main display size in points."""
        return self.screen_w, self.screen_h

    def clamp(self, x: float, y: float) -> tuple[float, float]:
        """Keep a target `margin` px away from every edge (corners stay an emergency zone)."""
        m = self.margin + 1
        return (
            min(max(x, m), self.screen_w - 1 - m),
            min(max(y, m), self.screen_h - 1 - m),
        )

    def in_failsafe_corner(self, x: float, y: float) -> bool:
        """True if (x, y) lies inside a corner emergency zone."""
        m = self.margin
        near_x = x <= m or x >= self.screen_w - 1 - m
        near_y = y <= m or y >= self.screen_h - 1 - m
        return near_x and near_y

    def check_failsafe(self) -> None:
        """Raise `FailSafeError` (after releasing buttons) if the real cursor is in a corner."""
        x, y = self.backend.position()
        if self.in_failsafe_corner(x, y):
            self.release_all()
            raise FailSafeError("Kursor di pojok layar: kendali otomatis dihentikan (failsafe).")

    def move_to(self, x: float, y: float) -> None:
        """Move (or drag, while pressed) the cursor to a clamped target."""
        self.check_failsafe()
        cx, cy = self.clamp(x, y)
        self.backend.move(cx, cy, dragging=self.pressed)
        self.position = (cx, cy)

    def click(self) -> None:
        """Left click at the current position."""
        self.check_failsafe()
        self.backend.click(*self.position)

    def press(self) -> None:
        """Press and hold the left button (start drag)."""
        self.check_failsafe()
        if not self.pressed:
            self.backend.button(True, *self.position)
            self.pressed = True

    def release(self) -> None:
        """Release the left button (end drag)."""
        if self.pressed:
            self.pressed = False
            self.backend.button(False, *self.position)

    def release_all(self) -> None:
        """Release any held button; never raises."""
        try:
            self.release()
        except Exception:  # noqa: BLE001 - best effort during emergency/shutdown
            log.exception("Gagal melepas tombol mouse")

    def scroll(self, lines: int) -> None:
        """Scroll by `lines` (positive = up)."""
        if lines == 0:
            return
        self.check_failsafe()
        self.backend.scroll(lines)

    def execute(self, command: MouseCommand) -> None:
        """Run a `MouseCommand` from the understanding layer."""
        action = command.action
        if action is MouseAction.MOVE:
            assert command.x is not None and command.y is not None
            self.move_to(command.x, command.y)
        elif action is MouseAction.CLICK:
            self.click()
        elif action is MouseAction.PRESS:
            self.press()
        elif action is MouseAction.RELEASE:
            self.release()
        elif action is MouseAction.SCROLL:
            self.scroll(command.scroll_lines)


def create_backend(prefer_quartz: bool = True) -> MouseBackend:
    """Return the Quartz backend, or PyAutoGUI if Quartz is unavailable."""
    if prefer_quartz:
        try:
            return QuartzBackend()
        except Exception as exc:  # noqa: BLE001 - any import/runtime failure -> fallback
            log.warning("Quartz tidak tersedia (%s); memakai PyAutoGUI", exc)
    return PyAutoGUIBackend()


def create_mouse(failsafe_margin_px: int, prefer_quartz: bool = True) -> MouseController:
    """Build a `MouseController` with the best available backend."""
    return MouseController(create_backend(prefer_quartz), failsafe_margin_px)


def main_screen_size() -> tuple[int, int]:
    """Main display size in points (falls back to 1440x900 if Quartz is unavailable)."""
    try:
        return QuartzBackend().screen_size()
    except Exception:  # noqa: BLE001
        return 1440, 900
