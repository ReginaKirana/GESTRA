"""Bridge protocol: strict inbound schema, JSON-safe outbound, payloads without frames."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from core.assistant import AssistantStatus, PlanStep
from core.events import (
    ActionStatus,
    BridgeMessage,
    BridgeOutbound,
    FaceObservation,
    GestureType,
    HandObservation,
    HeadPose,
    VoiceState,
)
from core.protocol import (
    MAX_MESSAGE_BYTES,
    ProtocolError,
    decode_inbound,
    encode_outbound,
    landmarks_payload,
    status_payload,
)
from executor.macros import MACROS
from executor.safety_gate import PendingConfirmation
from tests.conftest import controller_status


def _msg(**fields: Any) -> str:
    return json.dumps({"v": 1, "type": "ping", "id": "1", "data": {}, **fields})


@pytest.mark.parametrize(
    "kind,data",
    [
        ("auth", {"token": "abc"}),
        ("ping", {}),
        ("gate.respond", {"id": 3, "approved": True}),
        ("control.pause", {}),
        ("control.resume", {}),
        ("control.recalibrate", {}),
        ("assistant.ptt", {}),
        ("assistant.text", {"text": "buka safari"}),
        *[("macro.run", {"name": name}) for name in MACROS],
    ],
)
def test_valid_messages_decode(kind: str, data: dict[str, Any]) -> None:
    msg = decode_inbound(_msg(type=kind, data=data))
    assert (msg.type, dict(msg.data), msg.v) == (kind, data, 1)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"v":1,"type":"ping","data":{}}',
        "not json",
        "[1, 2]",
        _msg(v=2),
        _msg(v=True),
        json.dumps({"type": "ping", "data": {}}),  # no version
        _msg(type="exec_tool"),
        _msg(risky=False),  # unknown envelope field
        _msg(id=5),
        _msg(id="x" * 65),
        _msg(ts="kemarin"),
        _msg(data=[]),
        _msg(data={"extra": 1}),
        _msg(type="gate.respond", data={"id": 1}),
        _msg(type="gate.respond", data={"id": 0, "approved": True}),
        _msg(type="gate.respond", data={"id": 1.0, "approved": True}),
        _msg(type="gate.respond", data={"id": 1, "approved": 1}),
        _msg(type="gate.respond", data={"id": 1, "approved": True, "source": "suara"}),
        _msg(type="macro.run", data={"name": "MODE_KERJA"}),
        _msg(type="assistant.text", data={"text": "   "}),
        _msg(type="assistant.text", data={"text": ["ya"]}),
        "x" * (MAX_MESSAGE_BYTES + 1),
    ],
)
def test_invalid_messages_raise(raw: str | bytes) -> None:
    with pytest.raises(ProtocolError):
        decode_inbound(raw)


@pytest.mark.parametrize(
    "data",
    [
        {"frame": np.zeros((4, 4, 3), np.uint8)},
        {"audio": b"\x00\x01"},
        {"nested": [{"pcm": bytearray(4)}]},
        {"x": float("nan")},
        {1: "non-string key"},
        {"obj": object()},
    ],
)
def test_outbound_rejects_non_json_safe(data: dict[Any, Any]) -> None:
    with pytest.raises(ProtocolError):
        encode_outbound(BridgeMessage(BridgeOutbound.STATUS, data))


def test_outbound_envelope_is_versioned() -> None:
    text = encode_outbound(BridgeMessage(BridgeOutbound.PONG, {}, "p"), now=lambda: 12.5)
    assert json.loads(text) == {"v": 1, "type": "pong", "id": "p", "ts": 12.5, "data": {}}


def test_landmarks_payload_has_points_only() -> None:
    face = FaceObservation(
        True,
        0.0,
        HeadPose(10.123, -4.0, 1.0, 0.0),
        landmarks=np.random.default_rng(0).random((478, 3)).astype(np.float32),
    )
    hand = HandObservation(
        True, 0.0, GestureType.PINCH, landmarks=np.random.default_rng(1).random((21, 3))
    )
    payload = landmarks_payload(face, hand, face_stride=2)
    assert len(payload["face"]) == 239 and all(len(p) == 2 for p in payload["face"])
    assert len(payload["hand"]) == 21
    assert payload["pose"] == {"yaw": 10.1, "pitch": -4.0, "roll": 1.0}
    assert payload["gesture"] == "cubit"
    text = encode_outbound(BridgeMessage(BridgeOutbound.LANDMARKS, payload))
    assert len(text) < 6 * 1024  # small: points, not pixels
    assert all(len(repr(v)) <= 5 for p in payload["face"] for v in p)  # 3 decimals


def test_landmarks_payload_when_nothing_detected() -> None:
    payload = landmarks_payload(FaceObservation(False, 0.0), HandObservation(False, 0.0))
    assert payload["face"] == [] and payload["hand"] == [] and payload["pose"] is None


def test_status_payload_is_json_safe_with_pending_gate() -> None:
    pending = PendingConfirmation(7, "trash_files", "Pindahkan 3 file", ("a.tmp",), 10.0, 15.0)
    assistant = AssistantStatus(
        state=VoiceState.CONFIRMING,
        transcript="hapus file tmp",
        steps=(PlanStep("trash_files(tmp)", ActionStatus.AWAITING_CONFIRMATION),),
        pending=pending,
        pending_remaining_s=9.04,
    )
    payload = status_payload(controller_status(), assistant, offline_mode=False, send_audio=False)
    decoded = json.loads(encode_outbound(BridgeMessage(BridgeOutbound.STATUS, payload)))["data"]
    assert decoded["control"]["mode"] == "active"
    assert decoded["assistant"]["state"] == "confirming"
    assert decoded["assistant"]["pending"] == {
        "id": 7,
        "tool": "trash_files",
        "summary": "Pindahkan 3 file",
        "details": ["a.tmp"],
        "timeout_s": 15.0,
        "remaining_s": 9.0,
    }
    assert decoded["assistant"]["steps"][0]["status"] == "menunggu konfirmasi"
