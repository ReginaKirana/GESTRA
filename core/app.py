"""Application lifecycle for M1: wire camera -> landmarkers -> controller -> mouse + HUD."""

from __future__ import annotations

import logging
import time

from core.config import Config
from core.controller import Controller
from executor.mouse import MouseController, create_mouse, main_screen_size
from perception.camera import Camera, CameraError
from perception.cursor import CursorMapper
from perception.face import DoubleBlinkDetector, FaceTracker, ModelNotFoundError
from perception.hand import GestureRecognizer, HandTracker
from utils.hud import Hud
from utils.lighting import LowLightMonitor
from utils.permissions import PermissionStatus, check_permissions
from utils.telemetry import Telemetry

log = logging.getLogger(__name__)

_KEY_QUIT = {ord("q"), ord("Q"), 27}


def _setup_mouse(cfg: Config, control: bool) -> MouseController | None:
    """Check permissions and build the mouse driver; None means view-only (never crashes)."""
    perms = check_permissions(prompt_accessibility=control)
    for message in perms.messages():
        log.warning(message)
    if not control:
        log.info("Mode HANYA PANTAU (--no-control): kursor tidak digerakkan.")
        return None
    if perms.accessibility is PermissionStatus.DENIED:
        log.warning("Tanpa izin Aksesibilitas, kursor tidak bisa digerakkan: mode HANYA PANTAU.")
        return None
    try:
        mouse = create_mouse(cfg.failsafe_margin_px)
    except Exception as exc:  # noqa: BLE001
        log.error("Driver mouse gagal dibuat (%s): mode HANYA PANTAU.", exc)
        return None
    log.info("Driver mouse: %s (layar %dx%d)", mouse.backend.name, *mouse.screen_size)
    return mouse


def run(cfg: Config, *, control: bool = True, show_video: bool = False) -> int:
    """Run the HUD tracking loop until Q/ESC; returns a process exit code."""
    mouse = _setup_mouse(cfg, control)
    screen = mouse.screen_size if mouse is not None else main_screen_size()

    try:
        face_tracker = FaceTracker.from_config(cfg)
        hand_tracker = HandTracker.from_config(cfg)
    except ModelNotFoundError as exc:
        log.error("%s", exc)
        return 2

    camera = Camera.from_config(cfg)
    try:
        camera.start()
    except CameraError as exc:
        log.error("%s", exc)
        face_tracker.close()
        hand_tracker.close()
        return 3

    controller = Controller(
        cfg,
        CursorMapper.from_config(cfg, screen),
        DoubleBlinkDetector.from_config(cfg),
        GestureRecognizer.from_config(cfg),
        mouse,
    )
    lighting = LowLightMonitor.from_config(cfg)
    telemetry = Telemetry()
    hud = Hud(cfg.hud_width, screen, cfg.low_light_threshold, show_video=show_video)
    log.info("GESTRA berjalan. Lihat ke tengah layar untuk kalibrasi. Q/ESC untuk keluar.")

    exit_code = 0
    try:
        while True:
            t_wait = time.perf_counter()
            frame = camera.read(timeout_s=2.0)
            if frame is None:
                if not camera.running:
                    log.error(camera.error or "Kamera berhenti.")
                    exit_code = 3
                    break
                continue
            telemetry.record("wait", (time.perf_counter() - t_wait) * 1000.0)
            now_ms = frame.timestamp_s * 1000.0

            with telemetry.stage("face"):
                face = face_tracker.process(frame.image_rgb, now_ms)
            with telemetry.stage("hand"):
                hand = hand_tracker.process(frame.image_rgb, now_ms)

            light = lighting.update(frame.luminance, face.detected, now_ms)
            with telemetry.stage("control"):
                status = controller.step(face, hand, light, now_ms)
            telemetry.record("e2e", (time.perf_counter() - frame.timestamp_s) * 1000.0)
            telemetry.tick_frame()

            with telemetry.stage("hud"):
                key = hud.render(frame, face, hand, light, status, telemetry.snapshot())

            hud_now = time.perf_counter() * 1000.0
            if key in _KEY_QUIT:
                break
            if key in (ord("p"), ord("P")):
                controller.toggle_pause(hud_now)
            elif key in (ord("c"), ord("C")):
                controller.recalibrate(hud_now)
            elif key in (ord("v"), ord("V")):
                hud.show_video = not hud.show_video
            elif key in (ord("r"), ord("R")):
                controller.resume_from_emergency(hud_now)
    except KeyboardInterrupt:
        pass
    finally:
        controller.shutdown()
        camera.stop()
        face_tracker.close()
        hand_tracker.close()
        hud.close()
        print(telemetry.summary())
    return exit_code
