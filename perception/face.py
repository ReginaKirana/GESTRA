"""Face Landmarker wrapper (478 landmarks + 52 blendshapes) -> head pose + double-blink click."""

from __future__ import annotations

import math
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from core.config import Config
from core.events import BlinkEvent, FaceObservation, HeadPose
from core.state_machine import IntentState, IntentStateMachine, Transition


class ModelNotFoundError(FileNotFoundError):
    """A MediaPipe .task model is missing."""


def require_model(path: Path) -> Path:
    """Return `path` if it exists, otherwise raise a friendly `ModelNotFoundError`."""
    if not path.is_file():
        raise ModelNotFoundError(
            f"Model tidak ditemukan: {path}. Jalankan ./scripts/download_models.sh terlebih dahulu."
        )
    return path


def head_pose_from_matrix(matrix: np.ndarray, timestamp_ms: float = 0.0) -> HeadPose:
    """Extract yaw/pitch/roll (degrees) from MediaPipe's 4x4 facial transformation matrix.

    The canonical face looks along +Z; the matrix maps it into camera space
    (x right, y up). The rotated +Z axis is the face's forward direction.
    """
    r = np.asarray(matrix, dtype=np.float64)[:3, :3]
    # Remove any scale component so the axes are unit length.
    r = r / np.linalg.norm(r, axis=0, keepdims=True)
    fx, fy, fz = r[:, 2]
    yaw = math.degrees(math.atan2(fx, fz))
    pitch = math.degrees(math.atan2(fy, math.hypot(fx, fz)))
    rx, ry = r[0, 0], r[1, 0]
    roll = math.degrees(math.atan2(ry, rx))
    return HeadPose(yaw=yaw, pitch=pitch, roll=roll, timestamp_ms=timestamp_ms)


def eyes_closed(blink_left: float, blink_right: float, threshold: float) -> bool:
    """Eyes count as closed when the mean blink score reaches `threshold`.

    The mean (not min) tolerates asymmetric scores caused by a low webcam angle.
    """
    return (blink_left + blink_right) / 2.0 >= threshold


class DoubleBlinkDetector:
    """Click on a deliberate double blink; natural blinks and long eye closures are ignored.

    Each blink goes through IDLE -> CANDIDATE -> CONFIRMED -> COOLDOWN: closures shorter
    than `blink_min_ms` are REJECTED. Two confirmed blinks, the second starting within
    `window_ms` after the first ended, emit one click, followed by `cooldown_ms`.
    """

    def __init__(self, blink_min_ms: float, window_ms: float, cooldown_ms: float) -> None:
        self.window_ms = window_ms
        self.cooldown_ms = cooldown_ms
        self._blink = IntentStateMachine(hold_ms=blink_min_ms, cooldown_ms=0.0)
        self.reset()

    @classmethod
    def from_config(cls, cfg: Config) -> DoubleBlinkDetector:
        """Build a detector from configuration."""
        return cls(cfg.blink_min_ms, cfg.double_blink_window_ms, cfg.gesture_cooldown_ms)

    def reset(self) -> None:
        """Forget pending blinks and cooldown."""
        self._blink.reset()
        self._first_end_ms: float | None = None
        self._cooldown_until_ms = -math.inf
        self.last_blink_ms: float | None = None

    def state(self, now_ms: float) -> str:
        """Human-readable state for the HUD."""
        if now_ms < self._cooldown_until_ms:
            return IntentState.COOLDOWN.value
        if self._first_end_ms is not None and self._blink.state is IntentState.IDLE:
            return "MENUNGGU KEDIP-2"
        return self._blink.state.value

    def update(self, eyes_closed: bool, now_ms: float) -> BlinkEvent | None:
        """Feed the eye state; returns a `BlinkEvent` when a double blink is confirmed."""
        transition = self._blink.update(eyes_closed, now_ms)
        event: BlinkEvent | None = None

        if transition is Transition.RELEASED:
            started = self._blink.candidate_started_ms or now_ms
            duration = now_ms - started
            if duration > self.window_ms or now_ms < self._cooldown_until_ms:
                self._first_end_ms = None  # resting eyes / still cooling down
            elif self._first_end_ms is not None and started - self._first_end_ms <= self.window_ms:
                event = BlinkEvent(timestamp_ms=now_ms)
                self._first_end_ms = None
                self._cooldown_until_ms = now_ms + self.cooldown_ms
            else:
                self._first_end_ms = now_ms
            self.last_blink_ms = now_ms

        if (
            self._first_end_ms is not None
            and self._blink.state is IntentState.IDLE
            and now_ms - self._first_end_ms > self.window_ms
        ):
            self._first_end_ms = None
        return event


class FaceTracker:
    """Runs the MediaPipe Face Landmarker in VIDEO mode on RGB frames."""

    def __init__(self, model_path: Path, min_confidence: float, blink_threshold: float) -> None:
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(require_model(model_path))),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self.blink_threshold = blink_threshold
        self._last_ts = -1

    @classmethod
    def from_config(cls, cfg: Config) -> FaceTracker:
        """Build a tracker from configuration."""
        return cls(cfg.face_model_path, cfg.min_landmark_confidence, cfg.blink_threshold)

    def process(self, image_rgb: np.ndarray, timestamp_ms: float) -> FaceObservation:
        """Detect the face in one frame and derive head pose and eye state."""
        ts = max(int(timestamp_ms), self._last_ts + 1)  # MediaPipe needs strictly increasing ts
        self._last_ts = ts
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        result = self._landmarker.detect_for_video(image, ts)

        if not result.face_landmarks:
            return FaceObservation(detected=False, timestamp_ms=timestamp_ms)

        landmarks = np.array([(p.x, p.y) for p in result.face_landmarks[0]], dtype=np.float32)
        pose = None
        if result.facial_transformation_matrixes:
            pose = head_pose_from_matrix(result.facial_transformation_matrixes[0], timestamp_ms)

        scores = {c.category_name: c.score for c in (result.face_blendshapes or [[]])[0]}
        left = float(scores.get("eyeBlinkLeft", 0.0))
        right = float(scores.get("eyeBlinkRight", 0.0))
        return FaceObservation(
            detected=True,
            timestamp_ms=timestamp_ms,
            pose=pose,
            blink_left=left,
            blink_right=right,
            eyes_closed=eyes_closed(left, right, self.blink_threshold),
            landmarks=landmarks,
        )

    def close(self) -> None:
        """Release the landmarker."""
        self._landmarker.close()
