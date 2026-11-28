"""Unit tests for core.config."""

from pathlib import Path

import pytest

from core.config import PROJECT_ROOT, ConfigError, load_config
from tests.conftest import make_config

EXAMPLE = PROJECT_ROOT / ".env.example"


def test_env_example_is_valid_and_inline_comments_are_stripped() -> None:
    cfg = load_config(EXAMPLE, environ={})
    assert cfg.offline_mode is False
    assert cfg.send_audio is False
    assert cfg.camera_fps == 30
    assert cfg.low_light_threshold == 40
    assert cfg.face_model_path == PROJECT_ROOT / "models/face_landmarker.task"
    assert cfg.blink_threshold == 0.32
    assert cfg.blink_min_ms == 60
    assert cfg.double_blink_window_ms == 800
    assert cfg.scroll_exit_cooldown_ms == 300


def test_defaults_when_env_file_missing(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "missing.env", environ={})
    assert cfg.gesture_hold_ms == 150
    assert cfg.ws_host == "127.0.0.1"
    assert (cfg.blink_threshold, cfg.blink_min_ms, cfg.double_blink_window_ms) == (0.32, 60, 800)


def test_environment_overrides_file() -> None:
    cfg = load_config(EXAMPLE, environ={"GESTRA_CAMERA_FPS": "60"})
    assert cfg.camera_fps == 60


def test_all_errors_are_reported_together() -> None:
    env = {"GESTRA_CAMERA_FPS": "abc", "GESTRA_BLINK_THRESHOLD": "2", "GESTRA_SEND_AUDIO": "maybe"}
    with pytest.raises(ConfigError) as info:
        load_config(None, environ=env)
    msg = str(info.value)
    for key in env:
        assert key in msg


def test_bridge_host_must_be_local() -> None:
    with pytest.raises(ConfigError):
        load_config(None, environ={"GESTRA_WS_HOST": "0.0.0.0"})


def test_double_blink_window_must_exceed_blink_min() -> None:
    env = {"GESTRA_BLINK_MIN_MS": "700", "GESTRA_DOUBLE_BLINK_WINDOW_MS": "600"}
    with pytest.raises(ConfigError):
        load_config(None, environ=env)


def test_api_key_never_in_repr() -> None:
    secret = "AIza-test-not-a-real-key"
    cfg = load_config(None, environ={"GEMINI_API_KEY": secret})
    assert cfg.gemini_api_key == secret
    assert secret not in repr(cfg)


def test_bridge_defaults() -> None:
    cfg = make_config()
    assert cfg.bridge_enabled and cfg.ws_host == "127.0.0.1"
    assert "tauri://localhost" in cfg.bridge_origins
    assert cfg.bridge_auth_timeout_ms == 3000 and cfg.bridge_face_stride == 2


@pytest.mark.parametrize(
    "key,value",
    [
        ("GESTRA_BRIDGE_ORIGINS", "*"),
        ("GESTRA_BRIDGE_ORIGINS", "tauri://localhost,https://*.example"),
        ("GESTRA_BRIDGE_ORIGINS", " , "),
        ("GESTRA_BRIDGE_AUTH_TIMEOUT_MS", "50"),
        ("GESTRA_BRIDGE_TELEMETRY_HZ", "0"),
        ("GESTRA_BRIDGE_FACE_STRIDE", "0"),
    ],
)
def test_bridge_invalid_values(key: str, value: str) -> None:
    with pytest.raises(ConfigError, match=key):
        make_config(**{key: value})
