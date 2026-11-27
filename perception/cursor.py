"""Head pose -> screen cursor mapping with neutral-pose calibration, deadzone, and smoothing."""

from __future__ import annotations

from core.config import Config
from core.events import HeadPose
from perception.filters import OneEuroFilter


def apply_deadzone(value: float, deadzone: float) -> float:
    """Zero values inside +-deadzone and rescale the rest so the output stays continuous."""
    magnitude = abs(value)
    if magnitude <= deadzone:
        return 0.0
    scaled = (magnitude - deadzone) / (1.0 - deadzone)
    return scaled if value > 0 else -scaled


class CursorMapper:
    """Absolute mapping: neutral pose = screen centre, +-range degrees = screen edge."""

    def __init__(
        self,
        screen_size: tuple[int, int],
        *,
        sensitivity: float,
        deadzone: float,
        yaw_range_deg: float,
        pitch_range_deg: float,
        calibration_frames: int,
        min_cutoff: float,
        beta: float,
        d_cutoff: float,
    ) -> None:
        self.screen_w, self.screen_h = screen_size
        self.sensitivity = sensitivity
        self.deadzone = deadzone
        self.yaw_range = yaw_range_deg
        self.pitch_range = pitch_range_deg
        self.calibration_frames = calibration_frames
        self._fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.recalibrate()

    @classmethod
    def from_config(cls, cfg: Config, screen_size: tuple[int, int]) -> CursorMapper:
        """Build a mapper from configuration."""
        return cls(
            screen_size,
            sensitivity=cfg.cursor_sensitivity,
            deadzone=cfg.cursor_deadzone,
            yaw_range_deg=cfg.cursor_yaw_range_deg,
            pitch_range_deg=cfg.cursor_pitch_range_deg,
            calibration_frames=cfg.calibration_frames,
            min_cutoff=cfg.one_euro_min_cutoff,
            beta=cfg.one_euro_beta,
            d_cutoff=cfg.one_euro_d_cutoff,
        )

    def recalibrate(self) -> None:
        """Capture a new neutral pose from the next `calibration_frames` poses."""
        self._samples: list[tuple[float, float]] = []
        self.neutral: tuple[float, float] | None = None
        self._fx.reset()
        self._fy.reset()

    @property
    def calibrating(self) -> bool:
        """True until the neutral pose is known."""
        return self.neutral is None

    @property
    def calibration_progress(self) -> float:
        """Fraction (0-1) of calibration samples collected."""
        if self.neutral is not None:
            return 1.0
        return len(self._samples) / self.calibration_frames

    def reset_smoothing(self) -> None:
        """Drop filter history (use after the cursor was frozen)."""
        self._fx.reset()
        self._fy.reset()

    def update(self, pose: HeadPose) -> tuple[float, float] | None:
        """Return the smoothed screen point for `pose`, or None while calibrating."""
        if self.neutral is None:
            self._samples.append((pose.yaw, pose.pitch))
            if len(self._samples) < self.calibration_frames:
                return None
            n = len(self._samples)
            self.neutral = (
                sum(s[0] for s in self._samples) / n,
                sum(s[1] for s in self._samples) / n,
            )

        yaw0, pitch0 = self.neutral
        nx = (pose.yaw - yaw0) / self.yaw_range * self.sensitivity
        ny = (pose.pitch - pitch0) / self.pitch_range * self.sensitivity
        nx = max(-1.0, min(1.0, apply_deadzone(nx, self.deadzone)))
        ny = max(-1.0, min(1.0, apply_deadzone(ny, self.deadzone)))

        x = self.screen_w / 2.0 * (1.0 + nx)
        y = self.screen_h / 2.0 * (1.0 - ny)  # look up -> cursor up
        t = pose.timestamp_ms / 1000.0
        return self._fx(x, t), self._fy(y, t)
