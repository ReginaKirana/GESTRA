"""Generic anti Midas Touch state machine: IDLE -> CANDIDATE -> CONFIRMED -> COOLDOWN.

A boolean signal (e.g. "eyes closed", "pinch detected") must stay active for
`hold_ms` before it is CONFIRMED. After it is released the machine stays in
COOLDOWN for `cooldown_ms` and only returns to IDLE once the signal is inactive,
so a gesture that is held continuously never re-triggers.
"""

from __future__ import annotations

from enum import StrEnum


class IntentState(StrEnum):
    """States of the anti Midas Touch state machine."""

    IDLE = "IDLE"
    CANDIDATE = "CANDIDATE"
    CONFIRMED = "CONFIRMED"
    COOLDOWN = "COOLDOWN"


class Transition(StrEnum):
    """What happened during one `update()` call."""

    NONE = "none"
    CANDIDATE_STARTED = "candidate_started"
    REJECTED = "rejected"  # released before hold_ms (e.g. natural blink)
    CONFIRMED = "confirmed"
    RELEASED = "released"  # confirmed signal ended; cooldown starts
    READY = "ready"  # cooldown over, back to IDLE


class IntentStateMachine:
    """Debounces a boolean signal with minimum hold, release grace, and cooldown."""

    def __init__(self, hold_ms: float, cooldown_ms: float, release_ms: float = 0.0) -> None:
        if hold_ms < 0 or cooldown_ms < 0 or release_ms < 0:
            raise ValueError("hold_ms, cooldown_ms, release_ms must be >= 0")
        self.hold_ms = hold_ms
        self.cooldown_ms = cooldown_ms
        self.release_ms = release_ms
        self.reset()

    def reset(self) -> None:
        """Return to IDLE immediately."""
        self._state = IntentState.IDLE
        self._since_ms = 0.0
        self._active_hold_ms = self.hold_ms
        self._inactive_since_ms: float | None = None
        self.candidate_started_ms: float | None = None

    @property
    def state(self) -> IntentState:
        """Current state."""
        return self._state

    def progress(self, now_ms: float) -> float:
        """Fraction (0-1) of the hold time elapsed while in CANDIDATE."""
        if self._state is not IntentState.CANDIDATE or self._active_hold_ms <= 0:
            return 1.0 if self._state is IntentState.CONFIRMED else 0.0
        return min(1.0, (now_ms - self._since_ms) / self._active_hold_ms)

    def update(self, active: bool, now_ms: float, hold_ms: float | None = None) -> Transition:
        """Feed the current signal value; `hold_ms` overrides the hold for a new candidate."""
        state = self._state

        if state is IntentState.IDLE:
            if not active:
                return Transition.NONE
            self._state = IntentState.CANDIDATE
            self._since_ms = now_ms
            self.candidate_started_ms = now_ms
            self._active_hold_ms = self.hold_ms if hold_ms is None else hold_ms
            if self._active_hold_ms <= 0:
                return self._confirm(now_ms)
            return Transition.CANDIDATE_STARTED

        if state is IntentState.CANDIDATE:
            if not active:
                self._state = IntentState.IDLE
                return Transition.REJECTED
            if now_ms - self._since_ms >= self._active_hold_ms:
                return self._confirm(now_ms)
            return Transition.NONE

        if state is IntentState.CONFIRMED:
            if active:
                self._inactive_since_ms = None
                return Transition.NONE
            if self._inactive_since_ms is None:
                self._inactive_since_ms = now_ms
            if now_ms - self._inactive_since_ms >= self.release_ms:
                self._state = IntentState.COOLDOWN
                self._since_ms = now_ms
                return Transition.RELEASED
            return Transition.NONE

        # COOLDOWN: wait for the cooldown AND for the signal to be released.
        if now_ms - self._since_ms >= self.cooldown_ms and not active:
            self._state = IntentState.IDLE
            return Transition.READY
        return Transition.NONE

    def _confirm(self, now_ms: float) -> Transition:
        self._state = IntentState.CONFIRMED
        self._since_ms = now_ms
        self._inactive_since_ms = None
        return Transition.CONFIRMED
