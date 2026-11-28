"""Hand Landmarker wrapper (21 landmarks) + static gesture classifier + debounced recognizer.

Gestures: pinch = left click, two fingers = scroll, fist = drag, open palm (held) = toggle
"jeda kendali". Raw per-frame labels pass through the anti Midas Touch state machine.
"""

from __future__ import annotations

import math
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from core.config import Config
from core.events import GestureEvent, GesturePhase, GestureType, HandObservation
from core.state_machine import IntentState, IntentStateMachine, Transition
from perception.face import require_model

WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
MIDDLE_MCP = 9
INDEX_MCP = 5
# (mcp, pip, tip) per long finger
FINGERS: dict[str, tuple[int, int, int]] = {
    "index": (5, 6, 8),
    "middle": (9, 10, 12),
    "ring": (13, 14, 16),
    "pinky": (17, 18, 20),
}
PALM_POINTS = (0, 5, 9, 13, 17)

# Geometry ratios of the classifier (algorithm constants, not user tunables).
_EXTENDED_RATIO = 1.1  # |wrist->tip| > ratio * |wrist->pip|
_THUMB_EXTENDED_RATIO = 1.2  # |tip->index_mcp| > ratio * |ip->index_mcp|
_PINCH_INDEX_REACH = 1.3  # index tip must be away from the palm to count as a pinch
_PINCH_RELEASE_FACTOR = 1.5  # hysteresis: pinch releases at threshold * factor
_THUMB_UP_RISE = 0.5  # thumb tip above index MCP by >= 0.5 * palm length


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


class GestureClassifier:
    """Per-frame classifier on aspect-corrected 2D landmarks (units of frame height)."""

    def __init__(self, pinch_threshold: float) -> None:
        self.pinch_threshold = pinch_threshold
        self._pinching = False

    def reset(self) -> None:
        """Forget pinch hysteresis."""
        self._pinching = False

    def classify(self, landmarks: np.ndarray, aspect: float = 1.0) -> GestureType:
        """Classify `(21, >=2)` normalized landmarks; `aspect` = frame width / height."""
        pts = np.asarray(landmarks, dtype=np.float64)[:, :2].copy()
        pts[:, 0] *= aspect
        wrist = pts[WRIST]

        def extended(name: str) -> bool:
            _, pip, tip = FINGERS[name]
            return _dist(wrist, pts[tip]) > _EXTENDED_RATIO * _dist(wrist, pts[pip])

        ext = {name: extended(name) for name in FINGERS}
        thumb_ext = _dist(pts[THUMB_TIP], pts[INDEX_MCP]) > _THUMB_EXTENDED_RATIO * _dist(
            pts[THUMB_IP], pts[INDEX_MCP]
        )

        pinch_dist = _dist(pts[THUMB_TIP], pts[FINGERS["index"][2]])
        limit = self.pinch_threshold * (_PINCH_RELEASE_FACTOR if self._pinching else 1.0)
        index_reach = _dist(wrist, pts[8]) > _PINCH_INDEX_REACH * _dist(wrist, pts[INDEX_MCP])
        self._pinching = pinch_dist < limit and index_reach

        if self._pinching:
            return GestureType.PINCH
        if ext["index"] and ext["middle"] and not ext["ring"] and not ext["pinky"]:
            return GestureType.TWO_FINGER
        if not any(ext.values()):
            palm = _dist(wrist, pts[MIDDLE_MCP])
            thumb_up = (
                thumb_ext
                and pts[THUMB_TIP][1] < pts[THUMB_IP][1] < pts[THUMB_MCP][1]
                and pts[INDEX_MCP][1] - pts[THUMB_TIP][1] > _THUMB_UP_RISE * palm
            )
            if thumb_up:
                return GestureType.THUMBS_UP
            return GestureType.FIST
        if all(ext.values()) and thumb_ext:
            return GestureType.OPEN_PALM
        return GestureType.NONE


class GestureRecognizer:
    """Debounces raw gesture labels into START / HOLD / END events via `IntentStateMachine`."""

    def __init__(
        self,
        hold_ms: float,
        cooldown_ms: float,
        release_ms: float,
        pause_hold_ms: float,
        scroll_exit_ms: float = 0.0,
    ) -> None:
        self.pause_hold_ms = pause_hold_ms
        self.scroll_exit_ms = scroll_exit_ms
        self._sm = IntentStateMachine(hold_ms, cooldown_ms, release_ms)
        self.label = GestureType.NONE
        self._scroll_exit_until = -math.inf
        self._fist_suppressed = False

    @classmethod
    def from_config(cls, cfg: Config) -> GestureRecognizer:
        """Build a recognizer from configuration."""
        return cls(
            cfg.gesture_hold_ms,
            cfg.gesture_cooldown_ms,
            cfg.gesture_release_ms,
            cfg.pause_hold_ms,
            cfg.scroll_exit_cooldown_ms,
        )

    @property
    def fist_suppressed(self) -> bool:
        """True while a fist is ignored as part of the post-scroll clutch."""
        return self._fist_suppressed

    def _filter_scroll_exit(self, raw: GestureType, now_ms: float) -> GestureType:
        """Ignore a fist that starts within `scroll_exit_ms` after scrolling stops.

        A fist that began in that window stays ignored until the hand leaves the fist
        pose, so the clutch motion (fold fingers, move hand back) can never start a drag.
        """
        if raw is GestureType.FIST:
            if now_ms < self._scroll_exit_until:
                self._fist_suppressed = True
            return GestureType.NONE if self._fist_suppressed else raw
        if now_ms >= self._scroll_exit_until:
            self._fist_suppressed = False
        return raw

    @property
    def state(self) -> IntentState:
        """State of the underlying state machine."""
        return self._sm.state

    def progress(self, now_ms: float) -> float:
        """Hold progress (0-1) of the current candidate."""
        return self._sm.progress(now_ms)

    def reset(self) -> None:
        """Return to IDLE without emitting events."""
        self._sm.reset()
        self.label = GestureType.NONE
        self._scroll_exit_until = -math.inf
        self._fist_suppressed = False

    def _hold_for(self, gesture: GestureType) -> float | None:
        return self.pause_hold_ms if gesture is GestureType.OPEN_PALM else None

    def _start(self, raw: GestureType, now_ms: float, pos: tuple[float, float] | None):
        self.label = raw
        tr = self._sm.update(True, now_ms, hold_ms=self._hold_for(raw))
        if tr is Transition.CONFIRMED:
            return [GestureEvent(raw, GesturePhase.START, now_ms, pos)]
        return []

    def update(
        self, raw: GestureType, now_ms: float, position: tuple[float, float] | None = None
    ) -> list[GestureEvent]:
        """Feed one raw label; returns the debounced events for this frame."""
        raw = self._filter_scroll_exit(raw, now_ms)
        if self._sm.state is IntentState.IDLE:
            return self._start(raw, now_ms, position) if raw is not GestureType.NONE else []

        label = self.label
        active = raw is label
        tr = self._sm.update(active, now_ms, hold_ms=self._hold_for(label))

        if tr is Transition.CONFIRMED:
            return [GestureEvent(label, GesturePhase.START, now_ms, position)]
        if tr is Transition.RELEASED:
            if label is GestureType.TWO_FINGER:
                self._scroll_exit_until = now_ms + self.scroll_exit_ms
                if raw is GestureType.FIST:  # clutch already started
                    self._fist_suppressed = True
            return [GestureEvent(label, GesturePhase.END, now_ms, position)]
        if tr in (Transition.REJECTED, Transition.READY):
            self.label = GestureType.NONE
            if raw is not GestureType.NONE:
                return self._start(raw, now_ms, position)
            return []
        if self._sm.state is IntentState.CONFIRMED and active:
            return [GestureEvent(label, GesturePhase.HOLD, now_ms, position)]
        return []


class HandTracker:
    """Runs the MediaPipe Hand Landmarker (1 hand) in VIDEO mode and classifies the pose."""

    def __init__(self, model_path: Path, min_confidence: float, pinch_threshold: float) -> None:
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(require_model(model_path))),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self.classifier = GestureClassifier(pinch_threshold)
        self._last_ts = -1

    @classmethod
    def from_config(cls, cfg: Config) -> HandTracker:
        """Build a tracker from configuration."""
        return cls(cfg.hand_model_path, cfg.min_landmark_confidence, cfg.pinch_threshold)

    def process(self, image_rgb: np.ndarray, timestamp_ms: float) -> HandObservation:
        """Detect one hand and classify its raw gesture."""
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        result = self._landmarker.detect_for_video(image, ts)

        if not result.hand_landmarks:
            self.classifier.reset()
            return HandObservation(detected=False, timestamp_ms=timestamp_ms)

        lms = np.array([(p.x, p.y, p.z) for p in result.hand_landmarks[0]], dtype=np.float32)
        h, w = image_rgb.shape[:2]
        gesture = self.classifier.classify(lms, aspect=w / h)
        category = result.handedness[0][0] if result.handedness else None
        palm = lms[list(PALM_POINTS), :2].mean(axis=0)
        return HandObservation(
            detected=True,
            timestamp_ms=timestamp_ms,
            raw_gesture=gesture,
            score=float(category.score) if category else 0.0,
            handedness=category.category_name if category else "",
            position=(float(palm[0]), float(palm[1])),
            landmarks=lms,
        )

    def close(self) -> None:
        """Release the landmarker."""
        self._landmarker.close()
