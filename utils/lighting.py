"""Low-light / low-confidence fallback detector with time hysteresis."""

from __future__ import annotations

from core.config import Config
from core.events import LightingStatus


class LowLightMonitor:
    """Flags a low condition after it persists `grace_ms`; recovers after `grace_ms` of normal."""

    def __init__(self, threshold: float, grace_ms: float) -> None:
        self.threshold = threshold
        self.grace_ms = grace_ms
        self.is_low = False
        self._bad_since: float | None = None
        self._good_since: float | None = None
        self.reason = ""

    @classmethod
    def from_config(cls, cfg: Config) -> LowLightMonitor:
        """Build a monitor from configuration."""
        return cls(cfg.low_light_threshold, cfg.low_light_grace_ms)

    def update(self, luminance: float, tracking_ok: bool, now_ms: float) -> LightingStatus:
        """Feed frame luminance and whether face landmarks passed the confidence threshold."""
        dark = luminance < self.threshold
        bad = dark or not tracking_ok
        if bad:
            self._good_since = None
            if self._bad_since is None:
                self._bad_since = now_ms
            if not self.is_low and now_ms - self._bad_since >= self.grace_ms:
                self.is_low = True
            if self.is_low:
                self.reason = (
                    "cahaya terlalu gelap" if dark else "wajah tidak terdeteksi / confidence rendah"
                )
        else:
            self._bad_since = None
            if self._good_since is None:
                self._good_since = now_ms
            if self.is_low and now_ms - self._good_since >= self.grace_ms:
                self.is_low = False
                self.reason = ""
        return LightingStatus(luminance=luminance, is_low=self.is_low, reason=self.reason)
