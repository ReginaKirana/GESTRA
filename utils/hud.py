"""OpenCV HUD telemetry window: landmarks, state machines, FPS, latency, CPU, lighting.

By default only landmarks are drawn on a dark canvas (no camera video). Press V to show
the mirrored video underneath; it is only displayed, never stored.

The assistant panel has clickable buttons (push-to-talk, and YA / BATAL while the safety
gate waits). They are >= 52 px tall so the head cursor can hit them, and a click only
counts when the button is pressed AND released on the same button.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core.assistant import AssistantStatus
from core.controller import ControllerStatus
from core.events import (
    ActionStatus,
    CameraFrame,
    ControlMode,
    FaceObservation,
    HandObservation,
    LightingStatus,
    VoiceState,
)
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

PANEL_WIDTH = 340
_VOICE_COLOR = {
    VoiceState.IDLE: CYAN,
    VoiceState.RECORDING: RED,
    VoiceState.CONFIRMING: AMBER,
    VoiceState.UNAVAILABLE: GREY,
    VoiceState.LOADING: GREY,
}
_STEP_STYLE = {
    ActionStatus.PLANNED: ("[ ]", GREY),
    ActionStatus.RUNNING: ("[>]", CYAN),
    ActionStatus.AWAITING_CONFIRMATION: ("[?]", AMBER),
    ActionStatus.DONE: ("[v]", GREEN),
    ActionStatus.CANCELLED: ("[x]", AMBER),
    ActionStatus.FAILED: ("[!]", RED),
    ActionStatus.SKIPPED: ("[-]", GREY),
}


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for word in words:
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    return lines or [""]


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


BUTTON_HEIGHT = 52  # primary action size from the design system (52-56 px)
CONFIRM_BUTTON_HEIGHT = 56


@dataclass(frozen=True, slots=True)
class Button:
    """A clickable HUD area (image pixel coordinates)."""

    id: str  # "ptt" | "ya" | "batal"
    x0: int
    y0: int
    x1: int
    y1: int

    def contains(self, x: int, y: int) -> bool:
        """True if (x, y) lies inside the button."""
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def shifted(self, dx: int) -> Button:
        """The same button moved `dx` pixels to the right."""
        return Button(self.id, self.x0 + dx, self.y0, self.x1 + dx, self.y1)

    @property
    def height(self) -> int:
        """Height in pixels."""
        return self.y1 - self.y0


class ClickTargets:
    """Turns OpenCV mouse events into queued button ids (runs on the HUD thread)."""

    def __init__(self) -> None:
        self._buttons: list[Button] = []
        self._pressed: str | None = None
        self._clicks: list[str] = []

    def set(self, buttons: list[Button]) -> None:
        """Buttons drawn in the current frame."""
        self._buttons = buttons

    def _hit(self, x: int, y: int) -> str | None:
        return next((b.id for b in self._buttons if b.contains(x, y)), None)

    def on_mouse(self, event: int, x: int, y: int, flags: int = 0, param: object = None) -> None:
        """`cv2.setMouseCallback` handler: press + release on the same button = click."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self._pressed = self._hit(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            hit = self._hit(x, y)
            if hit is not None and hit == self._pressed:
                self._clicks.append(hit)
            self._pressed = None

    def pop(self) -> list[str]:
        """Clicks since the last call."""
        clicks, self._clicks = self._clicks, []
        return clicks


def _draw_button(
    img: np.ndarray, b: Button, label: str, color: tuple[int, int, int], filled: bool
) -> None:
    if filled:
        cv2.rectangle(img, (b.x0, b.y0), (b.x1, b.y1), color, -1)
    cv2.rectangle(img, (b.x0, b.y0), (b.x1, b.y1), color, 2)
    scale = 0.6
    (tw, th), _ = cv2.getTextSize(label, _FONT, scale, 2)
    org = ((b.x0 + b.x1 - tw) // 2, (b.y0 + b.y1 + th) // 2)
    cv2.putText(img, label, org, _FONT, scale, NAVY if filled else color, 2, cv2.LINE_AA)


def _buffer(out: np.ndarray | None, shape: tuple[int, int, int]) -> np.ndarray:
    """Reuse `out` when it has the right shape, otherwise allocate once."""
    if out is not None and out.shape == shape:
        return out
    return np.empty(shape, dtype=np.uint8)


def draw_assistant_panel(
    h: int, a: AssistantStatus, out: np.ndarray | None = None
) -> tuple[np.ndarray, list[Button]]:
    """Right-hand voice/agent panel; returns the image and its buttons (panel coords)."""
    panel = _buffer(out, (h, PANEL_WIDTH, 3))
    panel[:] = (24, 14, 10)
    cv2.line(panel, (0, 0), (0, h), GREY, 1)
    color = _VOICE_COLOR.get(a.state, WHITE)
    cv2.rectangle(panel, (0, 0), (PANEL_WIDTH, 24), (0, 0, 0), -1)
    _text(panel, f"SUARA: {a.state.value}", (8, 17), color, 0.5)

    ptt = Button("ptt", 8, 32, PANEL_WIDTH - 8, 32 + BUTTON_HEIGHT)
    recording = a.state is VoiceState.RECORDING
    unavailable = a.state in (VoiceState.UNAVAILABLE, VoiceState.LOADING)
    if recording:
        _draw_button(panel, ptt, "STOP  (SPASI)", RED, True)
    elif unavailable:
        _draw_button(panel, ptt, "MIK BELUM SIAP", GREY, False)
    else:
        _draw_button(panel, ptt, "BICARA  (SPASI)", CYAN, True)

    y = ptt.y1 + 20
    if recording:
        _text(panel, f"Merekam {a.recording_s:4.1f} s", (8, y), RED)
        bar = int(min(1.0, a.level * 8) * (PANEL_WIDTH - 120))
        cv2.rectangle(panel, (110, y - 10), (110 + bar, y - 2), RED, -1)
    elif a.speaking:
        _text(panel, "GESTRA berbicara... (klik untuk menyela)", (8, y), CYAN)
    else:
        _text(panel, f"Atau {a.ptt_hint}", (8, y), GREY)
    y += 24
    for label, value, col in (
        ("Anda", a.transcript or "-", WHITE),
        ("Rute", (f"{a.origin} ({a.score:.2f})" if a.origin == "offline" else a.origin) or "-",
         CYAN),
    ):  # fmt: skip
        for line in _wrap(f"{label}: {value}", 40)[:3]:
            _text(panel, line, (8, y), col)
            y += 17
        y += 4

    _text(panel, "Rencana langkah:", (8, y), GREY)
    y += 18
    limit = h - 80
    for i, step in enumerate(a.steps, 1):
        if y > limit:
            _text(panel, f"... +{len(a.steps) - i + 1} langkah", (8, y), GREY)
            y += 17
            break
        icon, col = _STEP_STYLE.get(step.status, ("[ ]", GREY))
        _text(panel, f"{icon} {i}. {step.label}"[:44], (8, y), col)
        y += 17
        if step.message and step.status is not ActionStatus.PLANNED:
            _text(panel, f"     {step.message}"[:46], (8, y), GREY, 0.38)
            y += 15
    if not a.steps:
        _text(panel, "-", (8, y), GREY)
        y += 17

    if a.message:
        y = max(y + 6, h - 70)
        for line in _wrap(a.message, 42)[:3]:
            _text(panel, line, (8, y), AMBER)
            y += 17
    _text(panel, "SPASI/klik bicara   Y ya   N batal", (8, h - 7), GREY)
    return panel, [ptt]


def draw_confirmation(img: np.ndarray, a: AssistantStatus) -> list[Button]:
    """Safety-gate overlay with YA / BATAL buttons; returns the buttons."""
    assert a.pending is not None
    h, w = img.shape[:2]
    x0, y0, x1, y1 = 20, 30, w - 20, h - 30
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 20), -1)
    img[:] = cv2.addWeighted(overlay, 0.85, img, 0.15, 0)
    cv2.rectangle(img, (x0, y0), (x1, y1), AMBER, 2)
    _text(img, "KONFIRMASI DIPERLUKAN", (x0 + 12, y0 + 24), AMBER, 0.6)

    btn_top = y1 - 10 - CONFIRM_BUTTON_HEIGHT
    mid = (x0 + x1) // 2
    ya = Button("ya", x0 + 12, btn_top, mid - 8, y1 - 10)
    batal = Button("batal", mid + 8, btn_top, x1 - 12, y1 - 10)

    y = y0 + 50
    for line in _wrap(a.pending.summary, 60)[:2]:
        _text(img, line, (x0 + 12, y), WHITE, 0.5)
        y += 20
    room = max(0, (btn_top - 26 - y) // 16)
    details = list(a.pending.details)
    if len(details) > room > 0:  # keep a visible "more" line instead of silently cutting
        details = details[: room - 1] + [f"... (+{len(a.pending.details) - room + 1} lainnya)"]
    for d in details[:room]:
        _text(img, f"- {d}"[:70], (x0 + 18, y), GREY)
        y += 16
    _text(
        img,
        f"Ucapkan YA / BATAL, jempol / telapak, Y / N, atau klik   ({a.pending_remaining_s:.0f} s)",
        (x0 + 12, btn_top - 10),
        CYAN,
        0.42,
    )
    _draw_button(img, ya, "YA (Y)", GREEN, True)
    _draw_button(img, batal, "BATAL (N)", AMBER, False)
    return [ya, batal]


def draw_dwell_ring(img: np.ndarray, center: tuple[int, int], progress: float) -> None:
    """Dwell-click progress: a ring that fills clockwise; full ring = click."""
    if progress <= 0.0:
        return
    cv2.circle(img, center, 11, GREY, 1, cv2.LINE_AA)
    end = int(360 * min(1.0, progress))
    color = GREEN if progress >= 1.0 else AMBER
    cv2.ellipse(img, center, (11, 11), -90, 0, end, color, 3, cv2.LINE_AA)


TELEMETRY_COMPACT = "ringkas"
TELEMETRY_FULL = "lengkap"
TELEMETRY_MODES = (TELEMETRY_COMPACT, TELEMETRY_FULL)
KEY_HINT = "Q keluar  P jeda  C kalibrasi  V video  T telemetri  R lepas darurat"
MINIMAP_WIDTH = 120
LINE_HEIGHT = 18
_BANNER_H = 24
_STATUS_ROW_H = 24  # calibration / notification (always reserved: no window jumps)
_HINT_H = 22
_GESTURE_LINE = 8  # index of the "Gestur" line in the full telemetry
Line = tuple[str, tuple[int, int, int]]


def _dwell_text(status: ControllerStatus) -> str:
    return f"dwell {status.dwell_progress * 100:3.0f}%" if status.dwell_enabled else "dwell mati"


def telemetry_lines(
    mode: str,
    status: ControllerStatus,
    snap: TelemetrySnapshot,
    face: FaceObservation,
    hand: HandObservation,
    lighting: LightingStatus,
    low_light_threshold: float,
) -> list[Line]:
    """Telemetry text rows: compact (FPS, latency, CPU, mode, dwell) or full."""
    if mode == TELEMETRY_COMPACT:
        return [
            (
                f"FPS {snap.fps:4.1f}   Latensi {_fmt_stage(snap, 'e2e')} ms (rata/p95)"
                f"   CPU {snap.cpu_total:.1f}% total",
                WHITE,
            ),
            (
                f"Mode: {status.mode.value}   {_dwell_text(status).capitalize()}",
                AMBER if status.dwell_progress > 0 else _MODE_COLOR[status.mode],
            ),
        ]
    light_ok = not lighting.is_low
    pose = face.pose
    return [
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
        (
            f" tunggu kamera {_fmt_stage(snap, 'wait')}  hud {_fmt_stage(snap, 'hud')}"
            f"  event {_fmt_stage(snap, 'event')}  overlay {_fmt_stage(snap, 'overlay')}",
            GREY,
        ),
        (
            f"Cahaya {lighting.luminance:5.1f} (ambang {low_light_threshold:.0f}) "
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
            + (f"({status.cursor[0]:.0f}, {status.cursor[1]:.0f})" if status.cursor else "-")
            + f"  {_dwell_text(status)}"
            + ("" if status.blink_click_enabled else "  kedip-klik mati"),
            AMBER if status.dwell_progress > 0 else WHITE,
        ),
    ]  # fmt: skip


def strip_height(line_count: int) -> int:
    """Height of the telemetry strip below the video for `line_count` text rows."""
    return _BANNER_H + line_count * LINE_HEIGHT + 8 + _STATUS_ROW_H + _HINT_H


def draw_telemetry_strip(
    width: int,
    mode: str,
    status: ControllerStatus,
    face: FaceObservation,
    lines: list[Line],
    out: np.ndarray | None = None,
) -> np.ndarray:
    """The strip under the video: mode banner, telemetry rows, status row, key hints."""
    h = strip_height(len(lines))
    strip = _buffer(out, (h, width, 3))
    strip[:] = (24, 14, 10)
    cv2.line(strip, (0, 0), (width, 0), GREY, 1)
    cv2.rectangle(strip, (0, 1), (width, _BANNER_H), (0, 0, 0), -1)
    _text(strip, f"GESTRA M2  |  MODE: {status.mode.value}", (8, 17), _MODE_COLOR[status.mode], 0.5)
    _text(strip, f"telemetri {mode} (T)", (width - 150, 17), GREY)

    y0 = _BANNER_H + LINE_HEIGHT
    for i, (line, color) in enumerate(lines):
        _text(strip, line, (8, y0 + i * LINE_HEIGHT), color)

    if mode == TELEMETRY_FULL and status.gesture_state is IntentState.CANDIDATE:
        y = y0 + _GESTURE_LINE * LINE_HEIGHT + 4
        cv2.rectangle(strip, (230, y - 10), (290, y - 2), GREY, 1)
        cv2.rectangle(strip, (230, y - 10), (230 + int(60 * status.gesture_progress), y - 2),
                      AMBER, -1)  # fmt: skip

    row_y = h - _HINT_H - _STATUS_ROW_H
    message = None
    if status.calibrating and face.detected:
        message = f"KALIBRASI: lihat ke tengah layar  {status.calibration_progress * 100:.0f}%"
    elif status.notification:
        message = status.notification
    if message:
        cv2.rectangle(strip, (0, row_y), (width, row_y + _STATUS_ROW_H), (0, 0, 0), -1)
        _text(strip, message, (8, row_y + 17), AMBER, 0.45)

    cv2.rectangle(strip, (0, h - _HINT_H), (width, h), (0, 0, 0), -1)
    _text(strip, KEY_HINT, (8, h - 7), GREY)
    return strip


class Hud:
    """Renders the HUD and returns pressed keys; clicks are read with `pop_clicks`."""

    def __init__(
        self,
        width: int,
        screen_size: tuple[int, int],
        low_light_threshold: float,
        show_video: bool = False,
        telemetry_mode: str = "ringkas",
        max_fps: float = 15.0,
    ) -> None:
        if telemetry_mode not in TELEMETRY_MODES:
            raise ValueError(f"telemetry_mode harus salah satu {TELEMETRY_MODES}")
        if max_fps <= 0:
            raise ValueError("max_fps harus > 0")
        self.min_interval_s = 1.0 / max_fps
        self._next_draw_s = 0.0
        # Reused pixel buffers (allocated once per size, not every frame).
        self._small: np.ndarray | None = None
        self._video: np.ndarray | None = None
        self._strip: np.ndarray | None = None
        self._panel: np.ndarray | None = None
        self._image: np.ndarray | None = None
        self.width = width
        self.telemetry_mode = telemetry_mode
        self.screen_size = screen_size
        self.low_light_threshold = low_light_threshold
        self.show_video = show_video
        self.clicks = ClickTargets()
        self._window = False  # created on the first render (compose() needs no window)

    def pop_clicks(self) -> list[str]:
        """HUD buttons clicked since the last call ("ptt", "ya", "batal")."""
        return self.clicks.pop()

    def _canvas(self, frame: CameraFrame) -> np.ndarray:
        """Video area, downscaled once and written into a reused buffer."""
        h = int(round(self.width * frame.height / frame.width))
        shape = (h, self.width, 3)
        video = self._video = _buffer(self._video, shape)
        if self.show_video:
            small = self._small = _buffer(self._small, shape)
            cv2.resize(frame.image_rgb, (self.width, h), dst=small, interpolation=cv2.INTER_AREA)
            cv2.cvtColor(small, cv2.COLOR_RGB2BGR, dst=small)
            cv2.convertScaleAbs(small, dst=video, alpha=0.55)  # dimmed, uint8, no temporaries
        else:
            video[:] = NAVY
        return video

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

    def _draw_minimap(
        self, img: np.ndarray, cursor: tuple[float, float] | None, dwell: float = 0.0
    ) -> None:
        """Small screen map in the bottom-right corner of the video (away from the face)."""
        h, w = img.shape[:2]
        sw, sh = self.screen_size
        mw = MINIMAP_WIDTH
        mh = int(mw * sh / sw)
        x0, y0 = w - mw - 8, h - mh - 8
        cv2.rectangle(img, (x0, y0), (x0 + mw, y0 + mh), GREY, 1)
        if cursor is not None:
            cx = x0 + int(cursor[0] / sw * mw)
            cy = y0 + int(cursor[1] / sh * mh)
            cv2.circle(img, (cx, cy), 3, CYAN, -1, cv2.LINE_AA)
            draw_dwell_ring(img, (cx, cy), dwell)

    def toggle_telemetry(self) -> str:
        """T key: switch between compact and full telemetry; returns the new mode."""
        self.telemetry_mode = (
            TELEMETRY_FULL if self.telemetry_mode == TELEMETRY_COMPACT else TELEMETRY_COMPACT
        )
        return self.telemetry_mode

    def compose(
        self,
        frame: CameraFrame,
        face: FaceObservation,
        hand: HandObservation,
        lighting: LightingStatus,
        status: ControllerStatus,
        snap: TelemetrySnapshot,
        assistant: AssistantStatus | None = None,
    ) -> tuple[np.ndarray, list[Button]]:
        """Build one HUD image (no window): video on top, telemetry strip below, panel right.

        Nothing but landmarks, the cursor minimap, and (while the gate waits) the
        confirmation dialog is drawn over the video, so the face stays visible.
        """
        video = self._canvas(frame)
        self._draw_face(video, face)
        self._draw_hand(video, hand)
        self._draw_minimap(video, status.cursor, status.dwell_progress)

        buttons: list[Button] = []
        if assistant is not None and assistant.pending is not None:
            buttons += draw_confirmation(video, assistant)  # same coords: video is at (0, 0)

        lines = telemetry_lines(
            self.telemetry_mode, status, snap, face, hand, lighting, self.low_light_threshold
        )
        strip = self._strip = draw_telemetry_strip(
            video.shape[1], self.telemetry_mode, status, face, lines, self._strip
        )
        vh, w = video.shape[:2]
        h = vh + strip.shape[0]
        panel = None
        if assistant is not None:
            panel, panel_buttons = draw_assistant_panel(h, assistant, self._panel)
            self._panel = panel
            buttons += [b.shifted(w) for b in panel_buttons]
        img = self._image = _buffer(
            self._image, (h, w + (PANEL_WIDTH if panel is not None else 0), 3)
        )
        img[:vh, :w] = video
        img[vh:, :w] = strip
        if panel is not None:
            img[:, w:] = panel
        return img, buttons

    def due(self, now_s: float) -> bool:
        """True when a new HUD image should be drawn (at most `max_fps` per second)."""
        return now_s >= self._next_draw_s

    def draw(
        self,
        now_s: float,
        frame: CameraFrame,
        face: FaceObservation,
        hand: HandObservation,
        lighting: LightingStatus,
        status: ControllerStatus,
        snap: TelemetrySnapshot,
        assistant: AssistantStatus | None = None,
    ) -> None:
        """Compose and show one HUD image (no key polling)."""
        self._next_draw_s = max(self._next_draw_s + self.min_interval_s, now_s)
        img, buttons = self.compose(frame, face, hand, lighting, status, snap, assistant)
        self.clicks.set(buttons)
        self._ensure_window()
        cv2.imshow(WINDOW, img)

    def poll_key(self) -> int:
        """Process window events (keys, HUD clicks); call every frame. Returns key or -1."""
        if not self._window:
            return -1
        return cv2.waitKey(1) & 0xFF

    def _ensure_window(self) -> None:
        if not self._window:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(WINDOW, self.clicks.on_mouse)
            self._window = True

    def render(
        self,
        frame: CameraFrame,
        face: FaceObservation,
        hand: HandObservation,
        lighting: LightingStatus,
        status: ControllerStatus,
        snap: TelemetrySnapshot,
        assistant: AssistantStatus | None = None,
    ) -> int:
        """Draw one HUD frame; returns the key code pressed (or -1)."""
        img, buttons = self.compose(frame, face, hand, lighting, status, snap, assistant)
        self.clicks.set(buttons)
        self._ensure_window()
        cv2.imshow(WINDOW, img)
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        """Destroy the HUD window."""
        if not self._window:
            return
        cv2.destroyWindow(WINDOW)
        cv2.waitKey(1)
