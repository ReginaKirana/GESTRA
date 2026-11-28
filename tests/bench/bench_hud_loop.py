"""Benchmark of the per-frame display work (HUD + cursor overlay), without camera/models.

Runs the real `Hud.render` (OpenCV window) and, when available, the real cursor overlay
(NSWindow) on synthetic 1280x720 frames with 478 face landmarks, and prints mean/p95 per
stage. Perception cost is identical on every branch, so the display stages are what
decide whether the main loop still keeps up with a 30 fps camera.

Usage:  python -m tests.bench.bench_hud_loop [--frames 300] [--show-video]
Nothing is written to disk; the windows close at the end.
"""

from __future__ import annotations

import argparse
import inspect
import time
from dataclasses import fields

import numpy as np

from core.assistant import AssistantStatus
from core.controller import ControllerStatus
from core.events import (
    CameraFrame,
    ControlMode,
    FaceObservation,
    GestureType,
    HandObservation,
    HeadPose,
    LightingStatus,
)
from core.state_machine import IntentState
from utils.hud import Hud
from utils.telemetry import Telemetry


def _status(i: int) -> ControllerStatus:
    base = {
        "mode": ControlMode.ACTIVE,
        "cursor": (600.0 + 40 * np.sin(i / 15), 400.0 + 25 * np.cos(i / 20)),
        "calibrating": False,
        "calibration_progress": 1.0,
        "blink_state": "IDLE",
        "gesture_state": IntentState.IDLE,
        "gesture_label": GestureType.NONE,
        "gesture_progress": 0.0,
        "dragging": False,
        "scrolling": False,
        "notification": None,
        "last_action": "gerak",
        "dwell_progress": (i % 40) / 40,
        "dwell_enabled": True,
    }
    names = {f.name for f in fields(ControllerStatus)}
    if "dwell_clicks" in names:
        base["dwell_clicks"] = i // 40
    return ControllerStatus(**base)


def main() -> None:
    """Run the benchmark and print a per-stage table."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--show-video", action="store_true")
    parser.add_argument("--no-overlay", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    t = rng.random(478) * 2 * np.pi
    r = rng.random(478) ** 0.5
    lm = np.stack([0.5 + 0.13 * r * np.cos(t), 0.48 + 0.2 * r * np.sin(t)], 1)
    face = FaceObservation(True, 0.0, HeadPose(3, -2, 0, 0), landmarks=lm.astype(np.float32))
    hand = HandObservation(False, 0.0)
    light = LightingStatus(120.0, False)

    hud_kwargs = {"show_video": args.show_video}
    if "telemetry_mode" in inspect.signature(Hud.__init__).parameters:
        hud_kwargs["telemetry_mode"] = "ringkas"
    hud = Hud(640, (1440, 900), 60.0, **hud_kwargs)

    overlay = None
    if not args.no_overlay:
        try:
            from utils.cursor_overlay import CursorOverlay

            overlay = CursorOverlay(True, 48, (30, 30), 300)
        except ImportError:
            overlay = None

    tel = Telemetry()
    assistant = AssistantStatus()
    period = 1.0 / 30.0
    for i in range(args.frames):
        start = time.perf_counter()
        frame = CameraFrame(image, start, i, 120.0)
        status = _status(i)
        now_ms = start * 1000.0
        if overlay is not None:
            with tel.stage("overlay"):
                overlay.update(now_ms, status, False)
        if hasattr(hud, "due"):  # rate-capped HUD: draw when due, poll events every frame
            now_s = time.monotonic()
            if hud.due(now_s):
                with tel.stage("hud"):
                    hud.draw(now_s, frame, face, hand, light, status, tel.snapshot(), assistant)
            with tel.stage("event"):
                hud.poll_key()
        else:
            with tel.stage("hud"):
                hud.render(frame, face, hand, light, status, tel.snapshot(), assistant)
        busy = time.perf_counter() - start
        tel.record("display", busy * 1000.0)
        time.sleep(max(0.0, period - busy))  # pace like a 30 fps camera

    if overlay is not None:
        overlay.close()
    hud.close()
    snap = tel.snapshot()
    for name in ("overlay", "hud", "event", "display"):
        s = snap.stages.get(name)
        if s:
            print(
                f"{name:<8} mean {s.mean_ms:6.2f} ms  p95 {s.p95_ms:6.2f} ms  max(win) n={s.count}"
            )


if __name__ == "__main__":
    main()
