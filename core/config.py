"""Validated configuration loader: `.env` (+ environment overrides) -> immutable `Config`.

All tunable parameters of GESTRA are read here. Other modules receive a `Config`
instance instead of reading environment variables or defining their own constants.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
_PREFIXES = ("GESTRA_", "GEMINI_", "LLM_", "OPENROUTER_")
_SECRET_KEYS = frozenset({"GEMINI_API_KEY", "OPENROUTER_API_KEY"})
LLM_PROVIDERS = ("openrouter", "google")


class ConfigError(ValueError):
    """Raised when one or more configuration values are invalid."""


@dataclass(frozen=True)
class Config:
    """Immutable, validated application configuration."""

    # LLM agent (Milestone 2). Keys are never part of repr/logs.
    # `llm_provider` is resolved: "openrouter" or "google" (see `_resolve_provider`).
    llm_provider: str
    gemini_api_key: str = field(repr=False)
    openrouter_api_key: str = field(repr=False)
    openrouter_base_url: str
    gemini_model: str  # for OpenRouter always "<vendor>/<model>", e.g. google/gemini-2.5-flash
    gemini_timeout_s: float
    gemini_max_retries: int

    # Privacy & mode
    offline_mode: bool
    send_audio: bool
    audit_log: bool
    log_level: str

    # Camera
    camera_index: int
    camera_width: int
    camera_height: int
    camera_fps: int
    low_light_threshold: float
    min_landmark_confidence: float
    low_light_grace_ms: float

    # Models
    face_model_path: Path
    hand_model_path: Path

    # Head cursor & One Euro Filter
    cursor_sensitivity: float
    cursor_deadzone: float
    cursor_yaw_range_deg: float
    cursor_pitch_range_deg: float
    calibration_frames: int
    one_euro_min_cutoff: float
    one_euro_beta: float
    one_euro_d_cutoff: float

    # Blink & gesture (anti Midas Touch)
    blink_threshold: float
    blink_min_ms: float
    double_blink_window_ms: float
    blink_click_enabled: bool
    dwell_enabled: bool
    dwell_time_ms: float
    dwell_radius_px: float
    pinch_threshold: float
    gesture_hold_ms: float
    gesture_cooldown_ms: float
    gesture_release_ms: float
    pause_hold_ms: float
    scroll_speed: float
    scroll_exit_cooldown_ms: float

    # Executor
    failsafe_margin_px: int

    # HUD
    hud_width: int
    dwell_overlay_enabled: bool
    dwell_overlay_size_px: float
    dwell_overlay_offset_x_px: float
    dwell_overlay_offset_y_px: float
    dwell_overlay_flash_ms: float
    hud_telemetry: str
    hud_max_fps: float  # "ringkas" | "lengkap" (T toggles at runtime)

    # Voice (Milestone 2)
    ptt_key: str
    audio_sample_rate: int
    language: str
    offline_match_threshold: float

    # Local STT (Milestone 2)
    stt_model: str
    stt_model_dir: Path
    stt_compute_type: str
    stt_beam_size: int
    ptt_max_seconds: float

    # Voice activity detection (Milestone 2)
    vad_energy_threshold: float
    vad_min_speech_ms: float
    vad_silence_ms: float

    # Safety gate & executor (Milestone 2)
    confirm_timeout_s: float
    max_files_per_action: int
    dnd_on_shortcut: str
    dnd_off_shortcut: str

    # Text-to-speech feedback (macOS `say`, local)
    tts_enabled: bool
    tts_voice: str
    tts_rate: int

    # Bridge (Milestone 3)
    ws_host: str
    ws_port: int

    @property
    def llm_api_key(self) -> str:
        """API key of the selected provider ("" if missing)."""
        return self.openrouter_api_key if self.llm_provider == "openrouter" else self.gemini_api_key


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

_TRUE = {"1", "true", "yes", "y", "on", "ya"}
_FALSE = {"0", "false", "no", "n", "off", "tidak"}


def _parse_bool(raw: str) -> bool:
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError("harus boolean (true/false)")


def _parse_int(raw: str) -> int:
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError("harus bilangan bulat") from exc


def _parse_float(raw: str) -> float:
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError("harus angka") from exc


def _parse_str(raw: str) -> str:
    return raw.strip()


def _parse_path(raw: str) -> Path:
    path = Path(raw.strip()).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True, slots=True)
class _Spec:
    key: str
    attr: str
    parse: Callable[[str], Any]
    default: str
    check: Callable[[Any], bool] | None = None
    rule: str = ""


def _between(lo: float, hi: float) -> Callable[[float], bool]:
    return lambda v: lo <= v <= hi


def _positive(v: float) -> bool:
    return v > 0


def _non_negative(v: float) -> bool:
    return v >= 0


_SPECS: tuple[_Spec, ...] = (
    _Spec(
        "LLM_PROVIDER",
        "llm_provider",
        lambda s: s.strip().lower(),
        "auto",
        lambda v: v in {"auto", *LLM_PROVIDERS},
        "auto/openrouter/google",
    ),
    _Spec("GEMINI_API_KEY", "gemini_api_key", _parse_str, ""),
    _Spec("OPENROUTER_API_KEY", "openrouter_api_key", _parse_str, ""),
    _Spec(
        "OPENROUTER_BASE_URL",
        "openrouter_base_url",
        lambda s: s.strip().rstrip("/"),
        "https://openrouter.ai/api/v1",
        lambda v: v.startswith("https://"),
        "URL https://",
    ),
    _Spec("GEMINI_MODEL", "gemini_model", _parse_str, ""),
    _Spec("GEMINI_TIMEOUT_S", "gemini_timeout_s", _parse_float, "15", _positive, "> 0"),
    _Spec("GEMINI_MAX_RETRIES", "gemini_max_retries", _parse_int, "2", _between(0, 10), "0-10"),
    _Spec("GESTRA_OFFLINE_MODE", "offline_mode", _parse_bool, "false"),
    _Spec("GESTRA_SEND_AUDIO", "send_audio", _parse_bool, "false"),
    _Spec("GESTRA_AUDIT_LOG", "audit_log", _parse_bool, "true"),
    _Spec(
        "GESTRA_LOG_LEVEL",
        "log_level",
        lambda s: s.strip().upper(),
        "INFO",
        lambda v: v in {"DEBUG", "INFO", "WARNING", "ERROR"},
        "DEBUG/INFO/WARNING/ERROR",
    ),
    _Spec("GESTRA_CAMERA_INDEX", "camera_index", _parse_int, "0", _non_negative, ">= 0"),
    _Spec(
        "GESTRA_CAMERA_WIDTH", "camera_width", _parse_int, "1280", _between(160, 3840), "160-3840"
    ),
    _Spec(
        "GESTRA_CAMERA_HEIGHT", "camera_height", _parse_int, "720", _between(120, 2160), "120-2160"
    ),
    _Spec("GESTRA_CAMERA_FPS", "camera_fps", _parse_int, "30", _between(1, 120), "1-120"),
    _Spec(
        "GESTRA_LOW_LIGHT_THRESHOLD",
        "low_light_threshold",
        _parse_float,
        "40",
        _between(0, 255),
        "0-255",
    ),
    _Spec(
        "GESTRA_MIN_LANDMARK_CONFIDENCE",
        "min_landmark_confidence",
        _parse_float,
        "0.5",
        _between(0, 1),
        "0-1",
    ),
    _Spec(
        "GESTRA_LOW_LIGHT_GRACE_MS",
        "low_light_grace_ms",
        _parse_float,
        "1000",
        _non_negative,
        ">= 0",
    ),
    _Spec("GESTRA_FACE_MODEL_PATH", "face_model_path", _parse_path, "models/face_landmarker.task"),
    _Spec("GESTRA_HAND_MODEL_PATH", "hand_model_path", _parse_path, "models/hand_landmarker.task"),
    _Spec(
        "GESTRA_CURSOR_SENSITIVITY",
        "cursor_sensitivity",
        _parse_float,
        "1.0",
        lambda v: 0 < v <= 10,
        "> 0 dan <= 10",
    ),
    _Spec(
        "GESTRA_CURSOR_DEADZONE",
        "cursor_deadzone",
        _parse_float,
        "0.02",
        lambda v: 0 <= v < 0.5,
        ">= 0 dan < 0.5",
    ),
    _Spec(
        "GESTRA_CURSOR_YAW_RANGE_DEG",
        "cursor_yaw_range_deg",
        _parse_float,
        "18",
        lambda v: 0 < v <= 90,
        "> 0 dan <= 90",
    ),
    _Spec(
        "GESTRA_CURSOR_PITCH_RANGE_DEG",
        "cursor_pitch_range_deg",
        _parse_float,
        "12",
        lambda v: 0 < v <= 90,
        "> 0 dan <= 90",
    ),
    _Spec(
        "GESTRA_CALIBRATION_FRAMES",
        "calibration_frames",
        _parse_int,
        "20",
        _between(1, 300),
        "1-300",
    ),
    _Spec(
        "GESTRA_ONE_EURO_MIN_CUTOFF", "one_euro_min_cutoff", _parse_float, "1.0", _positive, "> 0"
    ),
    _Spec("GESTRA_ONE_EURO_BETA", "one_euro_beta", _parse_float, "0.007", _non_negative, ">= 0"),
    _Spec("GESTRA_ONE_EURO_D_CUTOFF", "one_euro_d_cutoff", _parse_float, "1.0", _positive, "> 0"),
    _Spec(
        "GESTRA_BLINK_THRESHOLD",
        "blink_threshold",
        _parse_float,
        "0.32",
        lambda v: 0 < v < 1,
        "> 0 dan < 1",
    ),
    _Spec("GESTRA_BLINK_MIN_MS", "blink_min_ms", _parse_float, "60", _non_negative, ">= 0"),
    _Spec(
        "GESTRA_DOUBLE_BLINK_WINDOW_MS",
        "double_blink_window_ms",
        _parse_float,
        "800",
        _positive,
        "> 0",
    ),
    _Spec("GESTRA_BLINK_CLICK_ENABLED", "blink_click_enabled", _parse_bool, "false"),
    _Spec("GESTRA_DWELL_ENABLED", "dwell_enabled", _parse_bool, "true"),
    _Spec(
        "GESTRA_DWELL_TIME_MS",
        "dwell_time_ms",
        _parse_float,
        "1000",
        _between(200, 5000),
        "200-5000",
    ),
    _Spec(
        "GESTRA_DWELL_RADIUS_PX", "dwell_radius_px", _parse_float, "25", _between(3, 200), "3-200"
    ),
    _Spec(
        "GESTRA_PINCH_THRESHOLD",
        "pinch_threshold",
        _parse_float,
        "0.05",
        lambda v: 0 < v < 1,
        "> 0 dan < 1",
    ),
    _Spec("GESTRA_GESTURE_HOLD_MS", "gesture_hold_ms", _parse_float, "150", _non_negative, ">= 0"),
    _Spec(
        "GESTRA_GESTURE_COOLDOWN_MS",
        "gesture_cooldown_ms",
        _parse_float,
        "400",
        _non_negative,
        ">= 0",
    ),
    _Spec(
        "GESTRA_GESTURE_RELEASE_MS",
        "gesture_release_ms",
        _parse_float,
        "120",
        _non_negative,
        ">= 0",
    ),
    _Spec("GESTRA_PAUSE_HOLD_MS", "pause_hold_ms", _parse_float, "1000", _non_negative, ">= 0"),
    _Spec("GESTRA_SCROLL_SPEED", "scroll_speed", _parse_float, "30", _positive, "> 0"),
    _Spec(
        "GESTRA_SCROLL_EXIT_COOLDOWN_MS",
        "scroll_exit_cooldown_ms",
        _parse_float,
        "300",
        _non_negative,
        ">= 0",
    ),
    _Spec(
        "GESTRA_FAILSAFE_MARGIN_PX", "failsafe_margin_px", _parse_int, "4", _between(1, 50), "1-50"
    ),
    _Spec("GESTRA_HUD_WIDTH", "hud_width", _parse_int, "640", _between(320, 1920), "320-1920"),
    _Spec("GESTRA_DWELL_OVERLAY_ENABLED", "dwell_overlay_enabled", _parse_bool, "true"),
    _Spec(
        "GESTRA_DWELL_OVERLAY_SIZE_PX",
        "dwell_overlay_size_px",
        _parse_float,
        "48",
        _between(16, 200),
        "16-200",
    ),
    _Spec(
        "GESTRA_DWELL_OVERLAY_OFFSET_X_PX",
        "dwell_overlay_offset_x_px",
        _parse_float,
        "30",
        _between(-200, 200),
        "-200..200",
    ),
    _Spec(
        "GESTRA_DWELL_OVERLAY_OFFSET_Y_PX",
        "dwell_overlay_offset_y_px",
        _parse_float,
        "30",
        _between(-200, 200),
        "-200..200",
    ),
    _Spec(
        "GESTRA_DWELL_OVERLAY_FLASH_MS",
        "dwell_overlay_flash_ms",
        _parse_float,
        "300",
        _between(50, 2000),
        "50-2000",
    ),
    _Spec("GESTRA_HUD_MAX_FPS", "hud_max_fps", _parse_float, "15", _between(1, 60), "1-60"),
    _Spec(
        "GESTRA_HUD_TELEMETRY",
        "hud_telemetry",
        lambda raw: raw.strip().lower(),
        "ringkas",
        lambda v: v in ("ringkas", "lengkap"),
        "ringkas atau lengkap",
    ),
    _Spec("GESTRA_PTT_KEY", "ptt_key", _parse_str, "f13", bool, "tidak boleh kosong"),
    _Spec(
        "GESTRA_AUDIO_SAMPLE_RATE",
        "audio_sample_rate",
        _parse_int,
        "16000",
        lambda v: v in {8000, 16000, 22050, 44100, 48000},
        "8000/16000/22050/44100/48000",
    ),
    _Spec("GESTRA_LANGUAGE", "language", _parse_str, "id-ID", bool, "tidak boleh kosong"),
    _Spec(
        "GESTRA_OFFLINE_MATCH_THRESHOLD",
        "offline_match_threshold",
        _parse_float,
        "0.85",
        _between(0, 1),
        "0-1",
    ),
    _Spec("GESTRA_CONFIRM_TIMEOUT_S", "confirm_timeout_s", _parse_float, "10", _positive, "> 0"),
    _Spec(
        "GESTRA_STT_MODEL",
        "stt_model",
        lambda s: s.strip().lower(),
        "small",
        lambda v: v in {"tiny", "base", "small", "medium"},
        "tiny/base/small/medium",
    ),
    _Spec("GESTRA_STT_MODEL_DIR", "stt_model_dir", _parse_path, "models/stt"),
    _Spec(
        "GESTRA_STT_COMPUTE_TYPE",
        "stt_compute_type",
        lambda s: s.strip().lower(),
        "int8",
        lambda v: v in {"int8", "int8_float32", "float32"},
        "int8/int8_float32/float32",
    ),
    _Spec("GESTRA_STT_BEAM_SIZE", "stt_beam_size", _parse_int, "1", _between(1, 10), "1-10"),
    _Spec("GESTRA_PTT_MAX_SECONDS", "ptt_max_seconds", _parse_float, "10", _between(1, 60), "1-60"),
    _Spec(
        "GESTRA_VAD_ENERGY_THRESHOLD",
        "vad_energy_threshold",
        _parse_float,
        "0.01",
        lambda v: 0 < v < 1,
        "> 0 dan < 1",
    ),
    _Spec(
        "GESTRA_VAD_MIN_SPEECH_MS", "vad_min_speech_ms", _parse_float, "200", _non_negative, ">= 0"
    ),
    _Spec("GESTRA_VAD_SILENCE_MS", "vad_silence_ms", _parse_float, "1200", _positive, "> 0"),
    _Spec(
        "GESTRA_MAX_FILES_PER_ACTION",
        "max_files_per_action",
        _parse_int,
        "200",
        _between(1, 10000),
        "1-10000",
    ),
    _Spec(
        "GESTRA_DND_ON_SHORTCUT",
        "dnd_on_shortcut",
        _parse_str,
        "GESTRA Fokus Nyala",
        bool,
        "tidak boleh kosong",
    ),
    _Spec(
        "GESTRA_DND_OFF_SHORTCUT",
        "dnd_off_shortcut",
        _parse_str,
        "GESTRA Fokus Mati",
        bool,
        "tidak boleh kosong",
    ),
    _Spec("GESTRA_TTS_ENABLED", "tts_enabled", _parse_bool, "true"),
    _Spec("GESTRA_TTS_VOICE", "tts_voice", _parse_str, "Damayanti", bool, "tidak boleh kosong"),
    _Spec("GESTRA_TTS_RATE", "tts_rate", _parse_int, "185", _between(90, 360), "90-360"),
    _Spec(
        "GESTRA_WS_HOST",
        "ws_host",
        _parse_str,
        "127.0.0.1",
        lambda v: v in {"127.0.0.1", "localhost", "::1"},
        "hanya alamat lokal (127.0.0.1/localhost/::1)",
    ),
    _Spec("GESTRA_WS_PORT", "ws_port", _parse_int, "8765", _between(1024, 65535), "1024-65535"),
)


def _collect_raw(env_file: Path | None, environ: Mapping[str, str] | None) -> dict[str, str]:
    raw: dict[str, str] = {}
    if env_file is not None and env_file.is_file():
        raw.update({k: v for k, v in dotenv_values(env_file).items() if v is not None})
    env = os.environ if environ is None else environ
    raw.update({k: v for k, v in env.items() if k.startswith(_PREFIXES)})
    return raw


def load_config(
    env_file: Path | None = DEFAULT_ENV_FILE,
    environ: Mapping[str, str] | None = None,
) -> Config:
    """Load and validate configuration; raises `ConfigError` listing every problem."""
    raw = _collect_raw(env_file, environ)
    values: dict[str, Any] = {}
    errors: list[str] = []

    for spec in _SPECS:
        text = raw.get(spec.key, "")
        if text.strip() == "":
            text = spec.default
        shown = "<rahasia>" if spec.key in _SECRET_KEYS else repr(text)
        try:
            value = spec.parse(text)
        except ValueError as exc:
            errors.append(f"{spec.key}: {exc} (nilai: {shown})")
            continue
        if spec.check is not None and not spec.check(value):
            errors.append(f"{spec.key}: harus {spec.rule} (nilai: {shown})")
            continue
        values[spec.attr] = value

    if not errors and values["double_blink_window_ms"] <= values["blink_min_ms"]:
        errors.append("GESTRA_DOUBLE_BLINK_WINDOW_MS harus lebih besar dari GESTRA_BLINK_MIN_MS")

    if errors:
        raise ConfigError("Konfigurasi .env tidak valid:\n  - " + "\n  - ".join(errors))
    _resolve_provider(values)
    return Config(**values)


def _resolve_provider(values: dict[str, Any]) -> None:
    """Resolve LLM_PROVIDER=auto and normalise keys/model for the chosen provider.

    auto -> "google" only for a Google AI key ("AIza...") without an OpenRouter key;
    otherwise OpenRouter (the default). An OpenRouter key ("sk-or-...") placed in
    GEMINI_API_KEY is used as OPENROUTER_API_KEY. For OpenRouter a bare model name
    ("gemini-2.5-flash") gets the "google/" vendor prefix.
    """
    gemini_key: str = values["gemini_api_key"]
    if gemini_key.startswith("sk-or-") and not values["openrouter_api_key"]:
        values["openrouter_api_key"] = gemini_key
        values["gemini_api_key"] = ""
    if values["llm_provider"] == "auto":
        google_only = (
            values["gemini_api_key"].startswith("AIza") and not values["openrouter_api_key"]
        )
        values["llm_provider"] = "google" if google_only else "openrouter"
    model: str = values["gemini_model"]
    if values["llm_provider"] == "openrouter" and model and "/" not in model:
        values["gemini_model"] = f"google/{model}"


def stt_model_path(cfg: Config) -> Path:
    """Local directory of the faster-whisper model selected by `GESTRA_STT_MODEL`."""
    return cfg.stt_model_dir / f"faster-whisper-{cfg.stt_model}"


def whisper_language(cfg: Config) -> str:
    """Whisper language code from `GESTRA_LANGUAGE` (e.g. 'id-ID' -> 'id')."""
    return cfg.language.split("-")[0].lower()
