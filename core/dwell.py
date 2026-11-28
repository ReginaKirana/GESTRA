"""Dwell click: hold the cursor still to click (anti Midas Touch, no eye strain).

Rules:
- The cursor must stay within `radius_px` of the point where it settled (the anchor)
  for `time_ms`; then exactly ONE click fires.
- After a click the detector is LATCHED: it fires again only after the cursor has left
  the radius (a new anchor is set) and dwelled again.
- `suspend()` (pause, drag, scroll, face lost, low light, new safety-gate prompt, ...)
  also latches, so the cursor has to move before the next click. A click therefore
  never happens just because the cursor was resting when the situation changed.
- `hold()` freezes the timer without latching (e.g. while the eyes are closed), so a
  natural blink neither resets nor completes a dwell.
"""

from __future__ import annotations

import math


class DwellClicker:
    """Dwell-to-click state machine on screen coordinates (pixels)."""

    def __init__(self, time_ms: float, radius_px: float) -> None:
        if time_ms <= 0 or radius_px <= 0:
            raise ValueError("time_ms and radius_px must be > 0")
        self.time_ms = time_ms
        self.radius_px = radius_px
        self._anchor: tuple[float, float] | None = None
        self._start_ms = 0.0
        self._hold_since: float | None = None
        self.latched = True  # start latched: move once before the first dwell click

    @property
    def anchor(self) -> tuple[float, float] | None:
        """Point the cursor is dwelling around."""
        return self._anchor

    def _resume(self, now_ms: float) -> None:
        if self._hold_since is not None:
            self._start_ms += now_ms - self._hold_since  # time on hold does not count
            self._hold_since = None

    def update(self, pos: tuple[float, float], now_ms: float) -> bool:
        """Feed the cursor position; True exactly when a click should fire."""
        self._resume(now_ms)
        if self._anchor is None:
            self._anchor, self._start_ms = pos, now_ms
            return False
        if math.dist(pos, self._anchor) > self.radius_px:
            self._anchor, self._start_ms = pos, now_ms
            self.latched = False  # moved out: armed for a new dwell
            return False
        if self.latched or now_ms - self._start_ms < self.time_ms:
            return False
        self.latched = True
        return True

    def hold(self, now_ms: float) -> None:
        """Freeze the timer (no click, no reset) until the next `update`."""
        if self._hold_since is None:
            self._hold_since = now_ms

    def suspend(self) -> None:
        """Cancel the current dwell; the cursor must move out of the radius first."""
        self.latched = True
        self._hold_since = None

    def progress(self, now_ms: float) -> float:
        """0..1 progress of the current dwell (0 when latched or idle)."""
        if self.latched or self._anchor is None:
            return 0.0
        now = self._hold_since if self._hold_since is not None else now_ms
        return max(0.0, min(1.0, (now - self._start_ms) / self.time_ms))
