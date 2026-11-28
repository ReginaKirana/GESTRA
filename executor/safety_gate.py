"""Safety Confirmation Gate: risky actions block here until the USER says yes.

Only user-controlled channels (`ConfirmSource`: voice, gesture, keyboard, button) can
answer. There is no API that takes LLM output as an answer, and a timeout means cancel.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from core.events import ConfirmSource


@dataclass(frozen=True, slots=True)
class PendingConfirmation:
    """A confirmation the user is being asked for."""

    id: int
    tool: str
    summary: str
    details: tuple[str, ...]
    deadline: float  # clock() value
    timeout_s: float

    def remaining_s(self, now: float) -> float:
        """Seconds left before the automatic cancel."""
        return max(0.0, self.deadline - now)


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Outcome of a confirmation."""

    approved: bool
    reason: str  # "ya" | "batal" | "timeout" | "dibatalkan"
    source: ConfirmSource | None = None


class SafetyGate:
    """Blocks the calling (agent) thread until a user answer or timeout (= cancel)."""

    def __init__(self, timeout_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        self.timeout_s = timeout_s
        self._clock = clock
        self._cond = threading.Condition()
        self._serial = threading.Lock()  # one confirmation at a time
        self._ids = itertools.count(1)
        self._pending: PendingConfirmation | None = None
        self._decision: GateDecision | None = None

    @property
    def pending(self) -> PendingConfirmation | None:
        """The confirmation currently shown to the user, if any."""
        with self._cond:
            return self._pending

    @property
    def clock(self) -> Callable[[], float]:
        """Clock used for deadlines (for HUD countdowns)."""
        return self._clock

    def confirm(self, tool: str, summary: str, details: tuple[str, ...] = ()) -> GateDecision:
        """Ask the user; blocks until answered, cancelled, or timed out (= cancel)."""
        with self._serial, self._cond:
            pending = PendingConfirmation(
                id=next(self._ids),
                tool=tool,
                summary=summary,
                details=tuple(details),
                deadline=self._clock() + self.timeout_s,
                timeout_s=self.timeout_s,
            )
            self._pending, self._decision = pending, None
            try:
                while self._decision is None:
                    remaining = pending.deadline - self._clock()
                    if remaining <= 0:
                        self._decision = GateDecision(False, "timeout")
                        break
                    self._cond.wait(timeout=min(remaining, 0.1))
                return self._decision
            finally:
                self._pending = None
                self._cond.notify_all()

    def respond(
        self, approved: bool, source: ConfirmSource, confirmation_id: int | None = None
    ) -> bool:
        """Answer the pending confirmation from a user channel; False if nothing pending.

        With `confirmation_id` (UI bridge) the answer only applies to that exact
        confirmation, so a late click can never approve a newer, different action.
        """
        if not isinstance(source, ConfirmSource):
            raise TypeError("source must be a ConfirmSource (user channel)")
        with self._cond:
            if self._pending is None or self._decision is not None:
                return False
            if confirmation_id is not None and confirmation_id != self._pending.id:
                return False
            self._decision = GateDecision(bool(approved), "ya" if approved else "batal", source)
            self._cond.notify_all()
            return True

    def cancel(self, reason: str = "dibatalkan") -> bool:
        """Cancel the pending confirmation (e.g. on shutdown)."""
        with self._cond:
            if self._pending is None or self._decision is not None:
                return False
            self._decision = GateDecision(False, reason)
            self._cond.notify_all()
            return True
