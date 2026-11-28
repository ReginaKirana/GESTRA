"""Unit tests for executor.safety_gate."""

import threading
import time

import pytest

from core.events import ConfirmSource
from executor.safety_gate import SafetyGate


def answer_later(
    gate: SafetyGate, approved: bool, source=ConfirmSource.KEYBOARD
) -> threading.Thread:
    def worker() -> None:
        for _ in range(200):
            if gate.pending is not None:
                gate.respond(approved, source)
                return
            time.sleep(0.005)

    t = threading.Thread(target=worker)
    t.start()
    return t


def test_timeout_means_cancel() -> None:
    gate = SafetyGate(timeout_s=0.1)
    start = time.monotonic()
    decision = gate.confirm("trash_files", "Hapus 2 file")
    assert not decision.approved and decision.reason == "timeout"
    assert time.monotonic() - start >= 0.09
    assert gate.pending is None


@pytest.mark.parametrize("source", list(ConfirmSource))
def test_user_channels_can_approve(source: ConfirmSource) -> None:
    gate = SafetyGate(timeout_s=2)
    t = answer_later(gate, True, source)
    decision = gate.confirm("trash_files", "Hapus 2 file", ("a.tmp", "b.tmp"))
    t.join()
    assert decision.approved and decision.source is source


def test_user_can_cancel() -> None:
    gate = SafetyGate(timeout_s=2)
    t = answer_later(gate, False)
    decision = gate.confirm("send_imessage", "Kirim pesan")
    t.join()
    assert not decision.approved and decision.reason == "batal"


def test_pending_exposes_summary_and_details() -> None:
    gate = SafetyGate(timeout_s=2)
    seen = {}

    def worker() -> None:
        while gate.pending is None:
            time.sleep(0.005)
        seen["p"] = gate.pending
        gate.respond(False, ConfirmSource.BUTTON)

    t = threading.Thread(target=worker)
    t.start()
    gate.confirm("trash_files", "Hapus 2 file", ("a.tmp", "b.tmp"))
    t.join()
    assert seen["p"].summary == "Hapus 2 file"
    assert seen["p"].details == ("a.tmp", "b.tmp")


def test_respond_without_pending_does_nothing() -> None:
    gate = SafetyGate(timeout_s=1)
    assert gate.respond(True, ConfirmSource.KEYBOARD) is False


@pytest.mark.parametrize("source", ["llm", "gemini", True, None, "suara"])
def test_only_confirm_source_enum_is_accepted(source: object) -> None:
    gate = SafetyGate(timeout_s=1)
    with pytest.raises(TypeError):
        gate.respond(True, source)  # type: ignore[arg-type]


def test_cancel_unblocks() -> None:
    gate = SafetyGate(timeout_s=5)

    def worker() -> None:
        while gate.pending is None:
            time.sleep(0.005)
        gate.cancel("aplikasi ditutup")

    t = threading.Thread(target=worker)
    t.start()
    decision = gate.confirm("trash_files", "x")
    t.join()
    assert not decision.approved and decision.reason == "aplikasi ditutup"


def test_invalid_timeout() -> None:
    with pytest.raises(ValueError):
        SafetyGate(0)


def test_confirmation_id_must_match_pending() -> None:
    """UI answers are bound to the confirmation they were shown for."""
    gate = SafetyGate(timeout_s=2)
    result: list = []
    t = threading.Thread(target=lambda: result.append(gate.confirm("trash_files", "Hapus")))
    t.start()
    for _ in range(200):
        if gate.pending is not None:
            break
        time.sleep(0.005)
    pending = gate.pending
    assert pending is not None
    assert not gate.respond(True, ConfirmSource.BUTTON, confirmation_id=pending.id + 1)
    assert gate.pending is not None
    assert gate.respond(False, ConfirmSource.BUTTON, confirmation_id=pending.id)
    t.join(timeout=2)
    assert result[0].approved is False and result[0].source is ConfirmSource.BUTTON
