"""Typed dataclasses exchanged between layers (input -> perception -> understanding -> OS)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np


@dataclass(frozen=True, slots=True)
class CameraFrame:
    """One mirrored RGB frame. Lives in memory only: never logged, saved, or sent."""

    image_rgb: np.ndarray = field(repr=False)
    timestamp_s: float  # time.perf_counter() right after capture
    index: int
    luminance: float  # mean luma 0-255

    @property
    def width(self) -> int:
        return int(self.image_rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.image_rgb.shape[0])


@dataclass(frozen=True, slots=True)
class HeadPose:
    """Head orientation in degrees. Positive yaw = turn right, positive pitch = look up."""

    yaw: float
    pitch: float
    roll: float
    timestamp_ms: float


@dataclass(frozen=True, slots=True)
class FaceObservation:
    """Output of the face landmarker for one frame."""

    detected: bool
    timestamp_ms: float
    pose: HeadPose | None = None
    blink_left: float = 0.0
    blink_right: float = 0.0
    eyes_closed: bool = False
    landmarks: np.ndarray | None = field(default=None, repr=False)  # (478, 2) normalized


class GestureType(StrEnum):
    """Static hand gestures recognised by the classifier."""

    NONE = "none"
    PINCH = "cubit"  # left click
    TWO_FINGER = "dua_jari"  # scroll
    FIST = "kepal"  # drag
    OPEN_PALM = "telapak"  # toggle "jeda kendali"


class GesturePhase(StrEnum):
    """Lifecycle phase of a debounced gesture."""

    START = "start"
    HOLD = "hold"
    END = "end"


@dataclass(frozen=True, slots=True)
class HandObservation:
    """Output of the hand landmarker + raw (un-debounced) classifier for one frame."""

    detected: bool
    timestamp_ms: float
    raw_gesture: GestureType = GestureType.NONE
    score: float = 0.0
    handedness: str = ""
    position: tuple[float, float] | None = None  # palm centre, normalized
    landmarks: np.ndarray | None = field(default=None, repr=False)  # (21, 3) normalized


@dataclass(frozen=True, slots=True)
class GestureEvent:
    """A debounced gesture that passed the anti Midas Touch state machine."""

    gesture: GestureType
    phase: GesturePhase
    timestamp_ms: float
    position: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class BlinkEvent:
    """A confirmed intentional double blink."""

    timestamp_ms: float


class ControlMode(StrEnum):
    """Top-level control mode shown on the HUD."""

    ACTIVE = "AKTIF"
    PAUSED = "JEDA"
    LOW_LIGHT = "CAHAYA RENDAH -> MODE SUARA"
    EMERGENCY = "DARURAT (failsafe)"
    VIEW_ONLY = "HANYA PANTAU"


class MouseAction(StrEnum):
    """Mouse operations the executor can perform."""

    MOVE = "move"
    CLICK = "click"
    PRESS = "press"
    RELEASE = "release"
    SCROLL = "scroll"


@dataclass(frozen=True, slots=True)
class MouseCommand:
    """A request from the understanding layer to the mouse executor."""

    action: MouseAction
    x: float | None = None
    y: float | None = None
    scroll_lines: int = 0


@dataclass(frozen=True, slots=True)
class LightingStatus:
    """Result of the low-light / low-confidence fallback check."""

    luminance: float
    is_low: bool
    reason: str = ""
