"""OpenCV HUD telemetry window: landmarks, state machines, FPS, latency, CPU, lighting.

By default only landmarks are drawn on a dark canvas (no camera video). Press V to show
the mirrored video underneath; it is only displayed, never stored.
"""

from __future__ import annotations

import cv2
import numpy as np

from core.controller import ControllerStatus
from core.events import CameraFrame, ControlMode, FaceObservation, HandObservation, LightingStatus
from core.state_machine import IntentState
from utils.telemetry import TelemetrySnapshot

WINDOW = "GESTRA HUD"

# BGR colours from the design system
NAVY = (32, 18, 14)  # #0E1220
CYAN = (196, 214, 61)  # #3DD6C4
AMBER = (71, 181, 255)  # #FFB547
RED = (80, 80, 240)
GREEN = (120, 220, 120)
WHITE = (240, 240, 240)
GREY = (150, 150, 150)

_MODE_COLOR = {
    ControlMode.ACTIVE: CYAN,
    ControlMode.PAUSED: AMBER,
    ControlMode.LOW_LIGHT: RED,
    ControlMode.EMERGENCY: RED,
    ControlMode.VIEW_ONLY: GREY,
}
_STATE_COLOR = {
    IntentState.IDLE: GREY,
    IntentState.CANDIDATE: AMBER,
    IntentState.CONFIRMED: GREEN,
    IntentState.COOLDOWN: CYAN,
}

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)  # fmt: skip

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img: np.ndarray, text: str, org: tuple[int, int], color=WHITE, scale=0.42) -> None:  # type: ignore[no-untyped-def]
    cv2.putText(img, text, (org[0] + 1, org[1] + 1), _FONT, scale, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, text, org, _FONT, scale, color, 1, cv2.LINE_AA)


def _fmt_stage(snap: TelemetrySnapshot, name: str) -> str:
    s = snap.stages.get(name)
    return "-" if s is None else f"{s.mean_ms:.1f}/{s.p95_ms:.0f}"


class Hud:
    """Renders the HUD and returns pressed keys."""

    def __init__(
        self,
        width: int,
        screen_size: tuple[int, int],
        low_light_threshold: float,
        show_video: bool = False,
    ) -> None:
        self.width = width
        self.screen_size = screen_size
        self.low_light_threshold = low_light_threshold
        self.show_video = show_video
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    def _canvas(self, frame: CameraFrame) -> np.ndarray:
        h = int(round(self.width * frame.height / frame.width))
        if self.show_video:
            small = cv2.resize(frame.image_rgb, (self.width, h), interpolation=cv2.INTER_AREA)
            return (cv2.cvtColor(small, cv2.COLOR_RGB2BGR) * 0.55).astype(np.uint8)
        canvas = np.empty((h, self.width, 3), dtype=np.uint8)
        canvas[:] = NAVY
        return canvas

    @staticmethod
    def _draw_face(img: np.ndarray, face: FaceObservation) -> None:
        if face.landmarks is None:
            return
        h, w = img.shape[:2]
        xs = np.clip((face.landmarks[:, 0] * w).astype(int), 0, w - 1)
        ys = np.clip((face.landmarks[:, 1] * h).astype(int), 0, h - 1)
        img[ys, xs] = AMBER if face.eyes_closed else CYAN

    @staticmethod
    def _draw_hand(img: np.ndarray, hand: HandObservation) -> None:
        if hand.landmarks is None:
            return
        h, w = img.shape[:2]
        pts = [(int(p[0] * w), int(p[1] * h)) for p in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, pts[a], pts[b], AMBER, 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 2, WHITE, -1, cv2.LINE_AA)

    def _draw_minimap(self, img: np.ndarray, cursor: tuple[float, float] | None) -> None:
        h, w = img.shape[:2]
        sw, sh = self.screen_size
        mw = 120
        mh = int(mw * sh / sw)
        x0, y0 = w - mw - 10, h - mh - 34
        cv2.rectangle(img, (x0, y0), (x0 + mw, y0 + mh), GREY, 1)
        if cursor is not None:
            cx = x0 + int(cursor[0] / sw * mw)
            cy = y0 + int(cursor[1] / sh * mh)
            cv2.circle(img, (cx, cy), 3, CYAN, -1, cv2.LINE_AA)

    def render(
        self,
        frame: CameraFrame,
        face: FaceObservation,
        hand: HandObservation,
        lighting: LightingStatus,
        status: ControllerStatus,
        snap: TelemetrySnapshot,
    ) -> int:
        """Draw one HUD frame; returns the key code pressed (or -1)."""
        img = self._canvas(frame)
        self._draw_face(img, face)
        self._draw_hand(img, hand)
        h, w = img.shape[:2]

        # Mode banner
        mode_color = _MODE_COLOR[status.mode]
        cv2.rectangle(img, (0, 0), (w, 24), (0, 0, 0), -1)
        _text(img, f"GESTRA M1  |  MODE: {status.mode.value}", (8, 17), mode_color, 0.5)

        # Telemetry panel
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 26), (300, 26 + 18 * 12 + 6), (0, 0, 0), -1)
        img[:] = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)

        light_ok = not lighting.is_low
        pose = face.pose
        lines: list[tuple[str, tuple[int, int, int]]] = [
            (
                f"FPS {snap.fps:5.1f}   CPU {snap.cpu_process:4.0f}% "
                f"({snap.cpu_total:.1f}% total)",
                WHITE,
            ),
            (f"Latensi frame->aksi (rata/p95): {_fmt_stage(snap, 'e2e')} ms", WHITE),
            (
                f" wajah {_fmt_stage(snap, 'face')}  tangan {_fmt_stage(snap, 'hand')}"
                f"  ktrl {_fmt_stage(snap, 'control')}",
                GREY,
            ),
            (f" tunggu kamera {_fmt_stage(snap, 'wait')}  hud {_fmt_stage(snap, 'hud')}", GREY),
            (
                f"Cahaya {lighting.luminance:5.1f} (ambang {self.low_light_threshold:.0f}) "
                + ("OK" if light_ok else f"RENDAH: {lighting.reason}"),
                GREEN if light_ok else RED,
            ),
            (
                f"Wajah: {'ya' if face.detected else 'tidak'}"
                + (f"  yaw {pose.yaw:+5.1f}  pitch {pose.pitch:+5.1f}" if pose else ""),
                WHITE if face.detected else RED,
            ),
            (
                f"Mata L{face.blink_left:.2f} R{face.blink_right:.2f} "
                f"rata {(face.blink_left + face.blink_right) / 2:.2f}  Kedip: {status.blink_state}",
                AMBER if face.eyes_closed else WHITE,
            ),
            (
                f"Tangan: {'ya' if hand.detected else 'tidak'}"
                + (f" ({hand.score:.2f} {hand.handedness})  raw: {hand.raw_gesture.value}"
                   if hand.detected else ""),
                WHITE,
            ),
            (
                f"Gestur: {status.gesture_state.value} {status.gesture_label.value}",
                _STATE_COLOR[status.gesture_state],
            ),
            (
                f"Drag: {'ya' if status.dragging else '-'}  Scroll: "
                f"{'ya' if status.scrolling else '-'}",
                WHITE,
            ),
            (f"Aksi terakhir: {status.last_action}", CYAN),
            (
                "Kursor: "
                + (f"({status.cursor[0]:.0f}, {status.cursor[1]:.0f})" if status.cursor else "-"),
                WHITE,
            ),
        ]  # fmt: skip
        for i, (line, color) in enumerate(lines):
            _text(img, line, (8, 44 + i * 18), color)

        # Gesture hold progress bar
        if status.gesture_state is IntentState.CANDIDATE:
            y = 44 + 8 * 18 + 4
            cv2.rectangle(img, (230, y - 10), (290, y - 2), GREY, 1)
            cv2.rectangle(img, (230, y - 10), (230 + int(60 * status.gesture_progress), y - 2),
                          AMBER, -1)  # fmt: skip

        if status.calibrating and face.detected:
            msg = f"KALIBRASI: lihat ke tengah layar  {status.calibration_progress * 100:.0f}%"
            _text(img, msg, (w // 2 - 170, h // 2), AMBER, 0.55)

        self._draw_minimap(img, status.cursor)

        if status.notification:
            cv2.rectangle(img, (0, h - 50), (w, h - 26), (0, 0, 0), -1)
            _text(img, status.notification, (8, h - 33), AMBER, 0.45)
        cv2.rectangle(img, (0, h - 22), (w, h), (0, 0, 0), -1)
        _text(img, "Q keluar  P jeda  C kalibrasi  V video  R lepas darurat", (8, h - 7), GREY)

        cv2.imshow(WINDOW, img)
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        """Destroy the HUD window."""
        cv2.destroyWindow(WINDOW)
        cv2.waitKey(1)
