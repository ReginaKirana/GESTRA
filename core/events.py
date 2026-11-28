"""Typed dataclasses exchanged between layers (input -> perception -> understanding -> OS)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class CameraFrame:
    """One mirrored RGB frame. Lives in memory only: never logged, saved, or sent."""

    image_rgb: np.ndarray = field(repr=False)
    timestamp_s: float  # time.perf_counter() right after capture
    index: int
    luminance: float  # mean luma 0-255

    @property
    def width(self) -> int:
        return int(self.image_rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.image_rgb.shape[0])


@dataclass(frozen=True, slots=True)
class HeadPose:
    """Head orientation in degrees. Positive yaw = turn right, positive pitch = look up."""

    yaw: float
    pitch: float
    roll: float
    timestamp_ms: float


@dataclass(frozen=True, slots=True)
class FaceObservation:
    """Output of the face landmarker for one frame."""

    detected: bool
    timestamp_ms: float
    pose: HeadPose | None = None
    blink_left: float = 0.0
    blink_right: float = 0.0
    eyes_closed: bool = False
    landmarks: np.ndarray | None = field(default=None, repr=False)  # (478, 2) normalized


class GestureType(StrEnum):
    """Static hand gestures recognised by the classifier."""

    NONE = "none"
    PINCH = "cubit"  # left click
    TWO_FINGER = "dua_jari"  # scroll
    FIST = "kepal"  # drag
    OPEN_PALM = "telapak"  # toggle "jeda kendali" / "batal" while a confirmation is pending
    THUMBS_UP = "jempol"  # "ya" for the safety confirmation gate


class GesturePhase(StrEnum):
    """Lifecycle phase of a debounced gesture."""

    START = "start"
    HOLD = "hold"
    END = "end"


@dataclass(frozen=True, slots=True)
class HandObservation:
    """Output of the hand landmarker + raw (un-debounced) classifier for one frame."""

    detected: bool
    timestamp_ms: float
    raw_gesture: GestureType = GestureType.NONE
    score: float = 0.0
    handedness: str = ""
    position: tuple[float, float] | None = None  # palm centre, normalized
    landmarks: np.ndarray | None = field(default=None, repr=False)  # (21, 3) normalized


@dataclass(frozen=True, slots=True)
class GestureEvent:
    """A debounced gesture that passed the anti Midas Touch state machine."""

    gesture: GestureType
    phase: GesturePhase
    timestamp_ms: float
    position: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class BlinkEvent:
    """A confirmed intentional double blink."""

    timestamp_ms: float


class ControlMode(StrEnum):
    """Top-level control mode shown on the HUD."""

    ACTIVE = "AKTIF"
    PAUSED = "JEDA"
    LOW_LIGHT = "CAHAYA RENDAH -> MODE SUARA"
    EMERGENCY = "DARURAT (failsafe)"
    VIEW_ONLY = "HANYA PANTAU"


class MouseAction(StrEnum):
    """Mouse operations the executor can perform."""

    MOVE = "move"
    CLICK = "click"
    PRESS = "press"
    RELEASE = "release"
    SCROLL = "scroll"


@dataclass(frozen=True, slots=True)
class MouseCommand:
    """A request from the understanding layer to the mouse executor."""

    action: MouseAction
    x: float | None = None
    y: float | None = None
    scroll_lines: int = 0


@dataclass(frozen=True, slots=True)
class LightingStatus:
    """Result of the low-light / low-confidence fallback check."""

    luminance: float
    is_low: bool
    reason: str = ""


# ---------------------------------------------------------------------------
# Milestone 2: voice, agent, executor
# ---------------------------------------------------------------------------


class PermissionCategory(StrEnum):
    """Permission category of an executor tool."""

    APP = "app"
    FILE = "file"
    WEB = "web"
    SYSTEM = "system"
    MESSAGE = "message"
    MACRO = "macro"  # fixed sequence of other tools; every step is gated on its own


class VoiceState(StrEnum):
    """Push-to-talk / assistant pipeline state shown on the HUD."""

    IDLE = "SIAP"
    RECORDING = "MEREKAM"
    TRANSCRIBING = "MENTRANSKRIPSI"
    ROUTING = "MEMAHAMI"
    EXECUTING = "MENJALANKAN"
    CONFIRMING = "MENUNGGU KONFIRMASI"
    LOADING = "MEMUAT STT"
    UNAVAILABLE = "TIDAK TERSEDIA"


@dataclass(frozen=True, slots=True)
class CommandIntent:
    """A user command as text (from local STT or typed). Contains no audio."""

    text: str
    source: str = "suara"  # "suara" | "teks"
    timestamp_s: float = 0.0


@dataclass(frozen=True, slots=True)
class ActionRequest:
    """One step the agent wants to run.

    Deliberately has NO `risky`/`confirmed` field: whether an action needs the safety
    gate is decided only by the executor from the tool name and validated arguments.
    """

    tool: str
    args: Mapping[str, Any] = field(default_factory=dict)
    origin: str = "offline"  # "offline" | "gemini" | "user"
    utterance: str = ""
    # Set only by the executor when it expands a fixed macro (never from LLM output):
    # a failed, non-risky macro step is skipped with a warning instead of ending the plan.
    macro: str = ""


class ActionStatus(StrEnum):
    """Lifecycle of one plan step."""

    PLANNED = "rencana"
    RUNNING = "berjalan"
    AWAITING_CONFIRMATION = "menunggu konfirmasi"
    DONE = "selesai"
    CANCELLED = "dibatalkan"
    FAILED = "gagal"
    SKIPPED = "dilewati"


@dataclass(frozen=True, slots=True)
class ActionResult:
    """Outcome of executing one `ActionRequest`."""

    status: ActionStatus
    message: str
    undo_available: bool = False

    @property
    def ok(self) -> bool:
        """True if the action completed."""
        return self.status is ActionStatus.DONE


class ConfirmSource(StrEnum):
    """User-controlled channels that may answer the safety gate (never the LLM)."""

    VOICE = "suara"
    GESTURE = "gestur"
    KEYBOARD = "keyboard"
    BUTTON = "tombol"


# ---------------------------------------------------------------------------
# Milestone 3: WebSocket bridge protocol (Python <-> Tauri UI)
# ---------------------------------------------------------------------------

BRIDGE_PROTOCOL_VERSION = 1


class BridgeOutbound(StrEnum):
    """Message types sent from GESTRA to the UI. Payloads never contain frames or audio."""

    HELLO = "hello"  # after successful auth
    ACK = "ack"  # an inbound request was accepted (validated and queued)
    ERROR = "error"
    PONG = "pong"
    STATUS = "status"  # control mode, voice/agent state, plan steps, pending confirmation
    TELEMETRY = "telemetry"  # FPS, stage latency, CPU
    LANDMARKS = "landmarks"  # normalized face/hand points only (camera preview)
    GATE_PENDING = "gate.pending"  # a new safety confirmation is waiting
    GATE_RESOLVED = "gate.resolved"  # it was answered, timed out, or cancelled


class BridgeInbound(StrEnum):
    """Requests the UI may send. Each has a strict schema (see `core/protocol.py`)."""

    AUTH = "auth"
    PING = "ping"
    GATE_RESPOND = "gate.respond"
    CONTROL_PAUSE = "control.pause"
    CONTROL_RESUME = "control.resume"
    CONTROL_RECALIBRATE = "control.recalibrate"
    ASSISTANT_PTT = "assistant.ptt"
    ASSISTANT_TEXT = "assistant.text"
    MACRO_RUN = "macro.run"


@dataclass(frozen=True, slots=True)
class BridgeMessage:
    """Versioned JSON envelope `{"v", "type", "id", "ts", "data"}`."""

    type: str
    data: Mapping[str, Any] = field(default_factory=dict)
    id: str = ""
    ts: float = 0.0  # unix seconds; set on send when 0
    v: int = BRIDGE_PROTOCOL_VERSION


@dataclass(frozen=True, slots=True)
class BridgeCommand:
    """A validated UI request handed to the main thread.

    Like `ActionRequest` it has NO `risky`/`confirmed` field: UI requests go through the
    same executor and safety gate as voice commands.
    """

    type: BridgeInbound
    data: Mapping[str, Any]
    client_id: int
    msg_id: str
