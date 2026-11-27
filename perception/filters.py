"""One Euro Filter (Casiez et al., CHI 2012): adaptive low-pass for jittery tracking signals.

Low speed -> low cutoff (less jitter); high speed -> higher cutoff (less lag).
"""

from __future__ import annotations

import math


def _smoothing_factor(cutoff_hz: float, dt_s: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt_s)


class OneEuroFilter:
    """Scalar One Euro Filter. Call with `(value, timestamp_seconds)`."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("min_cutoff and d_cutoff must be > 0")
        if beta < 0:
            raise ValueError("beta must be >= 0")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        """Forget history; the next sample passes through unfiltered."""
        self._x_prev: float | None = None
        self._dx_prev = 0.0
        self._t_prev = 0.0

    @property
    def value(self) -> float | None:
        """Last filtered value, or None before the first sample."""
        return self._x_prev

    def __call__(self, x: float, t_s: float) -> float:
        """Filter sample `x` taken at time `t_s` (seconds, monotonic)."""
        if self._x_prev is None:
            self._x_prev, self._t_prev = x, t_s
            return x
        dt = t_s - self._t_prev
        if dt <= 0:
            return self._x_prev

        a_d = _smoothing_factor(self.d_cutoff, dt)
        dx = (x - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev, self._dx_prev, self._t_prev = x_hat, dx_hat, t_s
        return x_hat
