"""Understanding layer for M1: turns face/hand observations into mouse commands.

Owns the control mode (active / paused / low-light / emergency / view-only) and the
"jeda kendali" toggle. Mouse output only happens in ACTIVE mode.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from core.config import Config
from core.dwell import DwellClicker
from core.events import (
    ControlMode,
    FaceObservation,
    GestureEvent,
    GesturePhase,
    GestureType,
    HandObservation,
    LightingStatus,
    MouseAction,
    MouseCommand,
)
from core.state_machine import IntentState
from executor.mouse import FailSafeError, MouseController
from perception.cursor import CursorMapper
from perception.face import DoubleBlinkDetector
from perception.hand import GestureRecognizer

log = logging.getLogger(__name__)

_NOTIFY_MS = 3000.0
# Scroll joystick: hand displacement (normalized frame height) from where the gesture started.
_SCROLL_DEADZONE = 0.02
_SCROLL_FULL_SPEED_AT = 0.15


@dataclass(frozen=True, slots=True)
class ConfirmationHooks:
    """Lets gestures answer the safety gate: thumbs up = yes, open palm = cancel."""

    pending: Callable[[], bool]
    respond: Callable[[bool], object]


@dataclass(frozen=True, slots=True)
class ControllerStatus:
    """Snapshot of the controller for the HUD."""

    mode: ControlMode
    cursor: tuple[float, float] | None
    calibrating: bool
    calibration_progress: float
    blink_state: str
    gesture_state: IntentState
    gesture_label: GestureType
    gesture_progress: float
    dragging: bool
    scrolling: bool
    notification: str | None
    last_action: str
    dwell_progress: float = 0.0  # 0..1, shown as a filling ring on the HUD
    dwell_clicks: int = 0  # dwell clicks so far (display only: the cursor ring flashes green)
    dwell_enabled: bool = False
    blink_click_enabled: bool = False


class Controller:
    """Maps perception output to `MouseCommand`s under the anti Midas Touch rules."""

    def __init__(
        self,
        cfg: Config,
        mapper: CursorMapper,
        blink: DoubleBlinkDetector,
        gestures: GestureRecognizer,
        mouse: MouseController | None,
        confirmation: ConfirmationHooks | None = None,
    ) -> None:
        self.cfg = cfg
        self.confirmation = confirmation
        self.mapper = mapper
        self.blink = blink
        self.gestures = gestures
        self.mouse = mouse
        self.control_enabled = mouse is not None
        self.user_paused = False
        self.emergency = False
        self.low_light = False
        self.cursor: tuple[float, float] | None = None
        self.dragging = False
        self._scroll_ref_y: float | None = None
        self._scroll_accum = 0.0
        self._last_ms: float | None = None
        self._notification: tuple[str, float] | None = None
        self.last_action = "-"
        self.dwell = (
            DwellClicker(cfg.dwell_time_ms, cfg.dwell_radius_px) if cfg.dwell_enabled else None
        )
        self._was_pending = False
        self._dwell_clicks = 0

    # ----------------------------------------------------------------- mode
    @property
    def mode(self) -> ControlMode:
        """Effective control mode (highest priority first)."""
        if self.emergency:
            return ControlMode.EMERGENCY
        if self.low_light:
            return ControlMode.LOW_LIGHT
        if self.user_paused:
            return ControlMode.PAUSED
        return ControlMode.ACTIVE if self.control_enabled else ControlMode.VIEW_ONLY

    @property
    def _can_act(self) -> bool:
        return self.mode in (ControlMode.ACTIVE, ControlMode.VIEW_ONLY)

    def notify(self, text: str, now_ms: float) -> None:
        """Show `text` on the HUD for a few seconds (and log it)."""
        log.info(text)
        self._notification = (text, now_ms + _NOTIFY_MS)

    def toggle_pause(self, now_ms: float) -> None:
        """Toggle "jeda kendali" (freezes cursor, ignores clicks/gestures)."""
        if self.emergency:
            return
        self.user_paused = not self.user_paused
        if self.user_paused:
            self._stop_motion()
            self.notify("Jeda kendali: kursor dibekukan", now_ms)
        else:
            self.mapper.reset_smoothing()
            self.notify("Kendali dilanjutkan", now_ms)

    def resume_from_emergency(self, now_ms: float) -> None:
        """Leave EMERGENCY (keyboard only, never by gesture)."""
        if self.emergency:
            self.emergency = False
            self.user_paused = True
            self.notify("Darurat dilepas. Kendali masih JEDA, tekan P untuk lanjut.", now_ms)

    def recalibrate(self, now_ms: float) -> None:
        """Capture a new neutral head pose."""
        self.mapper.recalibrate()
        self.notify("Kalibrasi ulang: lihat ke tengah layar", now_ms)

    def click_now(self, now_ms: float) -> None:
        """Click at the cursor (voice command "klik")."""
        self._exec(MouseCommand(MouseAction.CLICK), "klik (suara)", now_ms)
        if self.dwell is not None:
            self.dwell.suspend()  # no extra dwell click at the same spot

    def shutdown(self) -> None:
        """Release held buttons."""
        self._stop_motion()

    def _stop_motion(self) -> None:
        if self.dragging and self.mouse is not None:
            self.mouse.release_all()
        self.dragging = False
        self._scroll_ref_y = None
        self._scroll_accum = 0.0

    # -------------------------------------------------------------- output
    def _exec(self, command: MouseCommand, label: str, now_ms: float) -> None:
        if not self._can_act:
            return
        if command.action is not MouseAction.MOVE:
            self.last_action = label if self.control_enabled else f"{label} (simulasi)"
        if self.mouse is None or self.mode is not ControlMode.ACTIVE:
            return
        try:
            self.mouse.execute(command)
        except FailSafeError as exc:
            self.emergency = True
            self._stop_motion()
            self.notify(f"{exc} Tekan R untuk melepas.", now_ms)

    # ---------------------------------------------------------------- step
    def step(
        self,
        face: FaceObservation,
        hand: HandObservation,
        lighting: LightingStatus,
        now_ms: float,
    ) -> ControllerStatus:
        """Process one frame and return the HUD status."""
        dt_s = 0.0 if self._last_ms is None else max(0.0, (now_ms - self._last_ms) / 1000.0)
        self._last_ms = now_ms

        self._update_lighting(lighting, now_ms)

        for event in self.gestures.update(hand.raw_gesture, now_ms, hand.position):
            self._handle_gesture(event, dt_s, now_ms)

        eyes_closed = face.detected and face.eyes_closed
        double_blink = self.blink.update(eyes_closed, now_ms) is not None
        if double_blink and self.cfg.blink_click_enabled:
            self._exec(MouseCommand(MouseAction.CLICK), "klik (kedip ganda)", now_ms)

        # Cursor follows the head, frozen while the eyes are closed so blink-clicks land.
        if face.detected and face.pose is not None and not eyes_closed and self._can_act:
            target = self.mapper.update(face.pose)
            if target is not None:
                self.cursor = target
                self._exec(MouseCommand(MouseAction.MOVE, *target), "gerak", now_ms)
                if self.mouse is not None and self.mode is ControlMode.ACTIVE:
                    self.cursor = self.mouse.position

        self._update_dwell(face.detected and face.pose is not None, eyes_closed, now_ms)

        note = None
        if self._notification is not None:
            text, until = self._notification
            note = text if now_ms < until else None
            if note is None:
                self._notification = None

        return ControllerStatus(
            mode=self.mode,
            cursor=self.cursor,
            calibrating=self.mapper.calibrating,
            calibration_progress=self.mapper.calibration_progress,
            blink_state=self.blink.state(now_ms),
            gesture_state=self.gestures.state,
            gesture_label=self.gestures.label,
            gesture_progress=self.gestures.progress(now_ms),
            dragging=self.dragging,
            scrolling=self._scroll_ref_y is not None,
            notification=note,
            last_action=self.last_action,
            dwell_progress=self.dwell.progress(now_ms) if self.dwell is not None else 0.0,
            dwell_enabled=self.dwell is not None,
            dwell_clicks=self._dwell_clicks,
            blink_click_enabled=self.cfg.blink_click_enabled,
        )

    def _update_dwell(self, face_ok: bool, eyes_closed: bool, now_ms: float) -> None:
        """Dwell click: only in a clickable mode, never while dragging/scrolling/gesturing."""
        dwell = self.dwell
        if dwell is None:
            return
        pending = self.confirmation is not None and bool(self.confirmation.pending())
        new_prompt = pending and not self._was_pending
        self._was_pending = pending
        busy = (
            self.dragging
            or self._scroll_ref_y is not None
            or self.gestures.state is not IntentState.IDLE
            or self.mapper.calibrating
        )
        if new_prompt or busy or not face_ok or not self._can_act or self.cursor is None:
            # A safety-gate dialog that pops up under a resting cursor must never be
            # "clicked" by dwell: the user has to move the cursor there on purpose.
            dwell.suspend()
            return
        if eyes_closed:
            dwell.hold(now_ms)  # a natural blink neither resets nor completes the dwell
            return
        if dwell.update(self.cursor, now_ms):
            self._exec(MouseCommand(MouseAction.CLICK), "klik (dwell)", now_ms)
            self._dwell_clicks += 1

    def _update_lighting(self, lighting: LightingStatus, now_ms: float) -> None:
        if lighting.is_low and not self.low_light:
            self.low_light = True
            self._stop_motion()
            self.notify(
                f"Kondisi buruk ({lighting.reason}): kursor dibekukan, beralih ke mode suara",
                now_ms,
            )
        elif not lighting.is_low and self.low_light:
            self.low_light = False
            self.mapper.reset_smoothing()
            self.notify("Kondisi normal kembali: kendali kepala & gestur dipulihkan", now_ms)

    def _handle_gesture(self, event: GestureEvent, dt_s: float, now_ms: float) -> None:
        gesture, phase = event.gesture, event.phase

        hooks = self.confirmation
        if hooks is not None and phase is GesturePhase.START and hooks.pending():
            if gesture is GestureType.THUMBS_UP:
                hooks.respond(True)
                self.last_action = "konfirmasi: ya (jempol)"
                return
            if gesture is GestureType.OPEN_PALM:
                hooks.respond(False)
                self.last_action = "konfirmasi: batal (telapak)"
                return
        if gesture is GestureType.THUMBS_UP:
            return  # only meaningful while a confirmation is pending

        if gesture is GestureType.OPEN_PALM:
            if phase is GesturePhase.START and not self.low_light:
                self.toggle_pause(now_ms)
            return

        if gesture is GestureType.FIST and phase is GesturePhase.END:
            if self.dragging:  # always release, even if the mode changed meanwhile
                self.dragging = False
                if self.mouse is not None:
                    self.mouse.release_all()
                self.last_action = "drag selesai"
            return

        if gesture is GestureType.TWO_FINGER and phase is GesturePhase.END:
            self._scroll_ref_y = None
            self._scroll_accum = 0.0
            return

        if not self._can_act:
            return

        if gesture is GestureType.PINCH and phase is GesturePhase.START:
            self._exec(MouseCommand(MouseAction.CLICK), "klik (cubit)", now_ms)
        elif gesture is GestureType.FIST and phase is GesturePhase.START:
            self._exec(MouseCommand(MouseAction.PRESS), "drag mulai (kepal)", now_ms)
            self.dragging = self._can_act  # False if the press hit the failsafe
        elif gesture is GestureType.TWO_FINGER and event.position is not None:
            if phase is GesturePhase.START:
                self._scroll_ref_y = event.position[1]
                self._scroll_accum = 0.0
            elif phase is GesturePhase.HOLD and self._scroll_ref_y is not None:
                self._scroll(self._scroll_ref_y - event.position[1], dt_s, now_ms)

    def _scroll(self, displacement: float, dt_s: float, now_ms: float) -> None:
        magnitude = abs(displacement)
        if magnitude <= _SCROLL_DEADZONE:
            return
        speed = min(
            1.0, (magnitude - _SCROLL_DEADZONE) / (_SCROLL_FULL_SPEED_AT - _SCROLL_DEADZONE)
        )
        velocity = speed * self.cfg.scroll_speed * (1 if displacement > 0 else -1)
        self._scroll_accum += velocity * dt_s
        lines = int(self._scroll_accum)
        if lines:
            self._scroll_accum -= lines
            direction = "atas" if lines > 0 else "bawah"
            self._exec(
                MouseCommand(MouseAction.SCROLL, scroll_lines=lines), f"scroll {direction}", now_ms
            )
