"""Bridge protocol: strict JSON codec + payload builders (no frames, no audio, no secrets).

Inbound messages are validated against a closed schema per type: unknown types, unknown
fields (e.g. `"confirmed": true`), wrong types, or a different protocol version are
rejected. Outbound payloads may only contain JSON primitives, so a numpy frame or an
audio buffer cannot be serialised by accident.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.events import (
    BRIDGE_PROTOCOL_VERSION,
    BridgeInbound,
    BridgeMessage,
    FaceObservation,
    HandObservation,
)
from executor.macros import MACROS

MAX_MESSAGE_BYTES = 64 * 1024
MAX_TEXT_CHARS = 500
MAX_ID_CHARS = 64
MAX_TOKEN_CHARS = 256
_MAX_DEPTH = 8
_ENVELOPE_KEYS = frozenset({"v", "type", "id", "ts", "data"})


class ProtocolError(ValueError):
    """An inbound message violates the protocol, or an outbound payload is not JSON-safe."""


# ----------------------------------------------------------------- inbound schema
@dataclass(frozen=True, slots=True)
class _Field:
    check: Callable[[Any], bool]
    rule: str


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _text(max_chars: int) -> Callable[[Any], bool]:
    return lambda v: isinstance(v, str) and len(v.strip()) > 0 and len(v) <= max_chars


_SCHEMAS: Mapping[BridgeInbound, Mapping[str, _Field]] = {
    BridgeInbound.AUTH: {"token": _Field(_text(MAX_TOKEN_CHARS), "string token")},
    BridgeInbound.PING: {},
    BridgeInbound.GATE_RESPOND: {
        "id": _Field(lambda v: _is_int(v) and v >= 1, "id konfirmasi (int >= 1)"),
        "approved": _Field(lambda v: isinstance(v, bool), "boolean"),
    },
    BridgeInbound.CONTROL_PAUSE: {},
    BridgeInbound.CONTROL_RESUME: {},
    BridgeInbound.CONTROL_RECALIBRATE: {},
    BridgeInbound.ASSISTANT_PTT: {},
    BridgeInbound.ASSISTANT_TEXT: {
        "text": _Field(_text(MAX_TEXT_CHARS), f"teks 1-{MAX_TEXT_CHARS} karakter")
    },
    BridgeInbound.MACRO_RUN: {
        "name": _Field(lambda v: isinstance(v, str) and v in MACROS, f"salah satu {list(MACROS)}")
    },
}


def decode_inbound(raw: str | bytes) -> BridgeMessage:
    """Parse and validate one UI message; raises `ProtocolError` with a short reason."""
    if not isinstance(raw, str):
        raise ProtocolError("hanya pesan teks JSON yang diterima")
    if len(raw.encode("utf-8")) > MAX_MESSAGE_BYTES:
        raise ProtocolError("pesan terlalu besar")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProtocolError("JSON tidak valid") from exc
    if not isinstance(obj, dict):
        raise ProtocolError("pesan harus objek JSON")
    extra = set(obj) - _ENVELOPE_KEYS
    if extra:
        raise ProtocolError(f"field amplop tidak dikenal: {sorted(extra)}")
    if obj.get("v") != BRIDGE_PROTOCOL_VERSION or isinstance(obj.get("v"), bool):
        raise ProtocolError(f"versi protokol harus {BRIDGE_PROTOCOL_VERSION}")
    try:
        kind = BridgeInbound(obj.get("type"))
    except ValueError as exc:
        raise ProtocolError(f"tipe pesan tidak dikenal: {obj.get('type')!r}") from exc
    msg_id = obj.get("id", "")
    if not isinstance(msg_id, str) or len(msg_id) > MAX_ID_CHARS:
        raise ProtocolError(f"id harus string <= {MAX_ID_CHARS} karakter")
    ts = obj.get("ts", 0.0)
    if isinstance(ts, bool) or not isinstance(ts, int | float) or not math.isfinite(ts):
        raise ProtocolError("ts harus angka")
    data = obj.get("data", {})
    if not isinstance(data, dict):
        raise ProtocolError("data harus objek")

    schema = _SCHEMAS[kind]
    unknown = set(data) - set(schema)
    if unknown:
        raise ProtocolError(f"field tidak dikenal untuk {kind.value}: {sorted(unknown)}")
    for name, spec in schema.items():
        if name not in data:
            raise ProtocolError(f"{kind.value}: field '{name}' wajib ada")
        if not spec.check(data[name]):
            raise ProtocolError(f"{kind.value}: '{name}' harus {spec.rule}")
    return BridgeMessage(kind.value, data, msg_id, float(ts))


# ------------------------------------------------------------------- outbound
def _check_json_safe(value: Any, depth: int = 0) -> None:
    if depth > _MAX_DEPTH:
        raise ProtocolError("payload terlalu dalam")
    if value is None or isinstance(value, bool | int | str):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProtocolError("angka tidak hingga tidak boleh dikirim")
        return
    if isinstance(value, list | tuple):
        for item in value:
            _check_json_safe(item, depth + 1)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ProtocolError("kunci objek harus string")
            _check_json_safe(item, depth + 1)
        return
    # numpy arrays (frames/audio), bytes, dataclasses, ... are never serialised.
    raise ProtocolError(f"tipe {type(value).__name__} tidak boleh dikirim lewat bridge")


def encode_outbound(msg: BridgeMessage, now: Callable[[], float] = time.time) -> str:
    """Serialise an outbound message; raises `ProtocolError` for non-JSON-safe payloads."""
    _check_json_safe(msg.data)
    envelope = {
        "v": msg.v,
        "type": msg.type,
        "id": msg.id,
        "ts": msg.ts or round(now(), 3),
        "data": msg.data,
    }
    return json.dumps(envelope, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


# ------------------------------------------------------------- payload builders
def _r(value: float, digits: int = 1) -> float:
    return round(float(value), digits) if math.isfinite(value) else 0.0


def _points(arr: np.ndarray | None, stride: int = 1) -> list[list[float]]:
    """Normalized x/y only (z dropped), rounded: a few KB, and no image content."""
    if arr is None or arr.size == 0:
        return []
    xy = np.asarray(arr, dtype=np.float64)[::stride, :2]  # float32 would print 0.637000024...
    return np.round(xy, 3).tolist()


def landmarks_payload(
    face: FaceObservation, hand: HandObservation, face_stride: int = 1
) -> dict[str, Any]:
    """Points for the landmark-only camera preview (never pixels)."""
    pose = face.pose
    return {
        "face": _points(face.landmarks, face_stride) if face.detected else [],
        "face_stride": face_stride,
        "hand": _points(hand.landmarks) if hand.detected else [],
        "pose": {"yaw": _r(pose.yaw), "pitch": _r(pose.pitch), "roll": _r(pose.roll)}
        if pose is not None
        else None,
        "gesture": hand.raw_gesture.value,
    }


def telemetry_payload(snapshot: Any) -> dict[str, Any]:
    """FPS, per-stage latency (last/mean/p95 ms), and CPU of a `TelemetrySnapshot`."""
    return {
        "fps": _r(snapshot.fps),
        "cpu_process": _r(snapshot.cpu_process),
        "cpu_total": _r(snapshot.cpu_total),
        "stages": {
            name: {
                "last_ms": _r(s.last_ms),
                "mean_ms": _r(s.mean_ms),
                "p95_ms": _r(s.p95_ms),
                "count": int(s.count),
            }
            for name, s in snapshot.stages.items()
        },
    }


def gate_payload(pending: Any, remaining_s: float) -> dict[str, Any]:
    """A pending safety confirmation as shown in the UI dialog."""
    return {
        "id": int(pending.id),
        "tool": str(pending.tool),
        "summary": str(pending.summary),
        "details": [str(d) for d in pending.details],
        "timeout_s": _r(pending.timeout_s),
        "remaining_s": _r(remaining_s),
    }


def status_payload(
    controller: Any, assistant: Any, *, offline_mode: bool, send_audio: bool
) -> dict[str, Any]:
    """Control mode, voice/agent pipeline, and plan steps for the UI."""
    cursor = controller.cursor
    return {
        "offline_mode": offline_mode,
        "send_audio": send_audio,
        "control": {
            "mode": controller.mode.name.lower(),
            "mode_label": controller.mode.value,
            "cursor": [_r(cursor[0]), _r(cursor[1])] if cursor is not None else None,
            "calibrating": bool(controller.calibrating),
            "calibration_progress": _r(controller.calibration_progress, 2),
            "gesture": controller.gesture_label.value,
            "gesture_state": str(controller.gesture_state),
            "gesture_progress": _r(controller.gesture_progress, 2),
            "dragging": bool(controller.dragging),
            "scrolling": bool(controller.scrolling),
            "dwell_enabled": bool(controller.dwell_enabled),
            "dwell_progress": _r(controller.dwell_progress, 2),
            "blink_click_enabled": bool(controller.blink_click_enabled),
            "notification": controller.notification,
            "last_action": controller.last_action,
        },
        "assistant": {
            "state": assistant.state.name.lower(),
            "state_label": assistant.state.value,
            "ptt_hint": assistant.ptt_hint,
            "recording_s": _r(assistant.recording_s),
            "level": _r(assistant.level, 3),
            "transcript": assistant.transcript,
            "origin": assistant.origin,
            "score": _r(assistant.score, 2),
            "message": assistant.message,
            "speaking": bool(assistant.speaking),
            "steps": [
                {"label": s.label, "status": s.status.value, "message": s.message}
                for s in assistant.steps
            ],
            "pending": gate_payload(assistant.pending, assistant.pending_remaining_s)
            if assistant.pending is not None
            else None,
        },
    }
