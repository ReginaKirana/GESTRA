"""HUD layout: telemetry lives in its own strip below the video (face stays visible)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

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
    VoiceState,
)
from core.state_machine import IntentState
from executor.safety_gate import PendingConfirmation
from tests.conftest import make_config
from utils.hud import (
    KEY_HINT,
    MINIMAP_WIDTH,
    NAVY,
    PANEL_WIDTH,
    TELEMETRY_COMPACT,
    TELEMETRY_FULL,
    Hud,
    draw_confirmation,
    strip_height,
    telemetry_lines,
)
from utils.telemetry import StageStats, TelemetrySnapshot

W, VH = 640, 360
SCREEN = (1440, 900)
FRAME = CameraFrame(np.zeros((VH, W, 3), np.uint8), 0.0, 0, 120.0)
SNAP = TelemetrySnapshot(
    29.7, {"e2e": StageStats(40.0, 42.5, 61.0, 100), "face": StageStats(9, 9, 12, 100)}, 35, 4.4
)
LIGHT = LightingStatus(120.0, False)
FACE = FaceObservation(True, 0.0, HeadPose(3.0, -2.0, 0.0, 0.0))
HAND = HandObservation(False, 0.0)


BASE = ControllerStatus(
    mode=ControlMode.ACTIVE,
    cursor=(100.0, 200.0),
    calibrating=False,
    calibration_progress=1.0,
    blink_state="IDLE",
    gesture_state=IntentState.IDLE,
    gesture_label=GestureType.NONE,
    gesture_progress=0.0,
    dragging=False,
    scrolling=False,
    notification=None,
    last_action="",
    dwell_progress=0.4,
    dwell_enabled=True,
)


def _controller(**changes) -> ControllerStatus:
    return replace(BASE, **changes)


def _hud(mode: str = TELEMETRY_COMPACT) -> Hud:
    return Hud(W, SCREEN, 60.0, show_video=False, telemetry_mode=mode)


def test_default_mode_is_compact_and_t_toggles() -> None:
    hud = Hud(W, SCREEN, 60.0)
    assert hud.telemetry_mode == TELEMETRY_COMPACT
    assert hud.toggle_telemetry() == TELEMETRY_FULL
    assert hud.toggle_telemetry() == TELEMETRY_COMPACT
    with pytest.raises(ValueError):
        Hud(W, SCREEN, 60.0, telemetry_mode="semua")


def test_key_hint_mentions_t() -> None:
    assert "T telemetri" in KEY_HINT


def test_compact_lines_have_the_essentials() -> None:
    lines = telemetry_lines(TELEMETRY_COMPACT, _controller(), SNAP, FACE, HAND, LIGHT, 60)
    text = " ".join(t for t, _ in lines)
    for part in ("FPS 29.7", "42.5/61 ms", "CPU 4.4% total", "Mode: AKTIF", "Dwell  40%"):
        assert part in text, part
    assert len(lines) == 2


def test_compact_shows_dwell_off() -> None:
    lines = telemetry_lines(
        TELEMETRY_COMPACT, _controller(dwell_enabled=False), SNAP, FACE, HAND, LIGHT, 60
    )
    assert "Dwell mati" in lines[1][0]


def test_full_lines_keep_every_row() -> None:
    lines = telemetry_lines(TELEMETRY_FULL, _controller(), SNAP, FACE, HAND, LIGHT, 60)
    assert len(lines) == 12
    text = " ".join(t for t, _ in lines)
    for part in ("Cahaya", "Wajah: ya", "Mata", "Tangan", "Gestur", "Drag", "Aksi terakhir"):
        assert part in text, part


@pytest.mark.parametrize("mode", [TELEMETRY_COMPACT, TELEMETRY_FULL])
@pytest.mark.parametrize("control", list(ControlMode))
def test_compose_renders_every_mode(mode: str, control: ControlMode) -> None:
    hud = _hud(mode)
    status = _controller(
        mode=control,
        notification="Cahaya rendah",
        gesture_state=IntentState.CANDIDATE,
        gesture_progress=0.5,
    )
    img, buttons = hud.compose(FRAME, FACE, HAND, LIGHT, status, SNAP, AssistantStatus())
    n = 2 if mode == TELEMETRY_COMPACT else 12
    assert img.shape == (VH + strip_height(n), W + PANEL_WIDTH, 3)
    assert [b.id for b in buttons] == ["ptt"]


@pytest.mark.parametrize("mode", [TELEMETRY_COMPACT, TELEMETRY_FULL])
@pytest.mark.parametrize("state", list(VoiceState))
def test_compose_renders_every_voice_state(mode: str, state: VoiceState) -> None:
    img, _ = _hud(mode).compose(
        FRAME, FACE, HAND, LIGHT, _controller(), SNAP, AssistantStatus(state=state)
    )
    assert img.shape[1] == W + PANEL_WIDTH


@pytest.mark.parametrize("mode", [TELEMETRY_COMPACT, TELEMETRY_FULL])
def test_no_text_over_the_video(mode: str) -> None:
    """Without landmarks the video area is untouched except the corner minimap."""
    hud = _hud(mode)
    status = _controller(
        notification="Jeda kendali", calibrating=True, calibration_progress=0.5, cursor=None
    )
    img, _ = hud.compose(
        FRAME, FaceObservation(True, 0.0), HAND, LIGHT, status, SNAP, AssistantStatus()
    )
    video = img[:VH, :W]
    mh = int(MINIMAP_WIDTH * SCREEN[1] / SCREEN[0])
    mask = np.ones((VH, W), bool)
    mask[VH - mh - 8 - 1 : VH - 8 + 2, W - MINIMAP_WIDTH - 8 - 1 : W - 8 + 2] = False
    assert (video[mask] == NAVY).all()


def test_minimap_stays_out_of_the_face_area() -> None:
    mh = int(MINIMAP_WIDTH * SCREEN[1] / SCREEN[0])
    x0, y0 = W - MINIMAP_WIDTH - 8, VH - mh - 8
    # entirely in the bottom-right quadrant, clear of the central face region
    assert x0 > W * 0.7 and y0 > VH * 0.5


def test_window_height_only_depends_on_mode() -> None:
    """A notification appearing must not resize the window."""
    hud = _hud()
    quiet, _ = hud.compose(FRAME, FACE, HAND, LIGHT, _controller(), SNAP, AssistantStatus())
    noisy, _ = hud.compose(
        FRAME, FACE, HAND, LIGHT, _controller(notification="x"), SNAP, AssistantStatus()
    )
    assert quiet.shape == noisy.shape


def test_confirmation_buttons_keep_their_position() -> None:
    pending = PendingConfirmation(1, "trash_files", "Pindahkan 3 file", ("a.tmp",), 0, 10)
    assistant = AssistantStatus(pending=pending)
    _, buttons = _hud().compose(FRAME, FACE, HAND, LIGHT, _controller(), SNAP, assistant)
    expected = draw_confirmation(np.zeros((VH, W, 3), np.uint8), assistant)
    assert buttons[:2] == expected
    assert all(b.height >= 52 for b in buttons)


def test_compose_opens_no_window(monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2

    def boom(*args, **kwargs):
        raise AssertionError("window opened")

    monkeypatch.setattr(cv2, "namedWindow", boom)
    monkeypatch.setattr(cv2, "imshow", boom)
    hud = _hud()
    hud.compose(FRAME, FACE, HAND, LIGHT, _controller(), SNAP, AssistantStatus())
    hud.close()  # never opened: nothing to destroy


@pytest.mark.parametrize("value,expected", [("ringkas", "ringkas"), ("LENGKAP", "lengkap")])
def test_config_telemetry_mode(value: str, expected: str) -> None:
    assert make_config(GESTRA_HUD_TELEMETRY=value).hud_telemetry == expected


def test_config_default_is_compact() -> None:
    assert make_config().hud_telemetry == "ringkas"


# ------------------------------------------------------------- rate cap / buffers
def test_hud_redraws_at_most_max_fps(monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2

    shown: list[int] = []
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "imshow", lambda name, img: shown.append(1))
    hud = Hud(W, SCREEN, 60.0, max_fps=15)
    drawn = 0
    for i in range(30):  # one second of 30 fps camera frames
        now = i / 30
        if hud.due(now):
            hud.draw(now, FRAME, FACE, HAND, LIGHT, _controller(), SNAP, AssistantStatus())
            drawn += 1
    assert drawn == 15 and len(shown) == 15


def test_poll_key_runs_without_drawing(monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2

    polls: list[int] = []
    monkeypatch.setattr(cv2, "waitKey", lambda ms: polls.append(ms) or -1)
    hud = _hud()
    assert hud.poll_key() == -1 and polls == []  # no window yet: nothing to poll
    hud._window = True
    for _ in range(3):
        hud.poll_key()
    assert polls == [1, 1, 1]


def test_buffers_are_reused_between_frames() -> None:
    hud = Hud(W, SCREEN, 60.0, show_video=True)
    a, _ = hud.compose(FRAME, FACE, HAND, LIGHT, _controller(), SNAP, AssistantStatus())
    video, strip, panel = hud._video, hud._strip, hud._panel
    b, _ = hud.compose(FRAME, FACE, HAND, LIGHT, _controller(), SNAP, AssistantStatus())
    assert b is a and hud._video is video and hud._strip is strip and hud._panel is panel
    hud.toggle_telemetry()  # new strip height -> new image size, then reused again
    c, _ = hud.compose(FRAME, FACE, HAND, LIGHT, _controller(), SNAP, AssistantStatus())
    assert c.shape[0] > a.shape[0]


def test_video_is_dimmed_and_mirrors_the_frame_colours() -> None:
    import numpy as np

    rgb = np.zeros((VH * 2, W * 2, 3), np.uint8)
    rgb[..., 0] = 200  # pure red in RGB
    hud = Hud(W, SCREEN, 60.0, show_video=True)
    img, _ = hud.compose(
        CameraFrame(rgb, 0.0, 0, 50.0),
        FaceObservation(False, 0.0),
        HAND,
        LIGHT,
        _controller(cursor=None),
        SNAP,
        None,
    )
    assert tuple(img[10, 10]) == (0, 0, 110)  # BGR, 200 * 0.55


def test_config_hud_max_fps() -> None:
    assert make_config().hud_max_fps == 15
    with pytest.raises(Exception, match="GESTRA_HUD_MAX_FPS"):
        make_config(GESTRA_HUD_MAX_FPS="0")
