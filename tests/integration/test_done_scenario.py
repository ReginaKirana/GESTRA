"""Done M2 scenario: "Hapus semua file .tmp di Unduhan, lalu buka Notion".

The plan (from a mocked Gemini) stops at the gate; after the user says "ya" the files go
to the Trash and Notion opens.
"""

import threading
import time

from agent.gemini_client import GeminiClient
from agent.offline_matcher import OfflineMatcher
from agent.router import Router
from agent.tools import tool_declarations
from core.assistant import VoiceAssistant
from core.events import ActionStatus, VoiceState
from tests.conftest import FakeCall, FakeGenAIClient, FakeResponse, make_config, make_executor

COMMAND = "Hapus semua file .tmp di Unduhan, lalu buka Notion"


def _assistant(ctx, audit, timeout_s=3.0):
    gemini = GeminiClient(
        make_config(),
        audit,
        tool_declarations(),
        client=FakeGenAIClient(
            FakeResponse(
                [
                    FakeCall("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"}),
                    FakeCall("open_app", {"name": "Notion"}),
                ]
            )
        ),
    )
    executor, gate = make_executor(ctx, audit, timeout_s=timeout_s)
    router = Router(OfflineMatcher(), gemini, 0.85, False)
    assistant = VoiceAssistant(
        router=router, executor=executor, gate=gate, recorder=None, stt_loader=None
    )
    return assistant, gate


def _run_in_thread(assistant):
    t = threading.Thread(target=lambda: assistant.submit_text(COMMAND, "suara"))
    t.start()
    t.join()
    worker = threading.Thread(target=lambda: assistant.process(*assistant._intent_q.get()))
    worker.start()
    return worker


def _wait_pending(gate, timeout=2.0):
    end = time.monotonic() + timeout
    while gate.pending is None and time.monotonic() < end:
        time.sleep(0.005)
    return gate.pending


def test_stops_at_gate_then_trashes_and_opens_notion_after_ya(
    ctx, audit, home, runner, fake_trash
) -> None:
    dl = home / "Downloads"
    for n in ("a.tmp", "b.tmp", "catatan.txt"):
        (dl / n).write_text("x")
    assistant, gate = _assistant(ctx, audit)
    worker = _run_in_thread(assistant)

    pending = _wait_pending(gate)
    assert pending is not None
    assert pending.summary == "Pindahkan 2 file ke Trash dari Downloads"
    assert pending.details == ("a.tmp", "b.tmp")
    status = assistant.status()
    assert status.state is VoiceState.CONFIRMING
    assert [s.status for s in status.steps] == [
        ActionStatus.AWAITING_CONFIRMATION,
        ActionStatus.PLANNED,
    ]
    # Nothing has happened yet.
    assert sorted(p.name for p in dl.iterdir()) == ["a.tmp", "b.tmp", "catatan.txt"]
    assert runner.calls == []

    assistant.handle_transcript("Ya.", None)  # the user's voice answer
    worker.join(timeout=3)

    assert sorted(p.name for p in fake_trash.iterdir()) == ["a.tmp", "b.tmp"]
    assert [p.name for p in dl.iterdir()] == ["catatan.txt"]
    assert runner.calls == [["open", "-a", "Notion"]]
    assert [s.status for s in assistant.status().steps] == [ActionStatus.DONE, ActionStatus.DONE]
    events = [e["event"] for e in audit.entries()]
    assert events[0] == "kirim_jaringan"
    assert "dikonfirmasi" in events and events.count("dijalankan") == 2


def test_batal_cancels_everything(ctx, audit, home, runner, fake_trash) -> None:
    (home / "Downloads" / "a.tmp").write_text("x")
    assistant, gate = _assistant(ctx, audit)
    worker = _run_in_thread(assistant)
    assert _wait_pending(gate) is not None
    assistant.handle_transcript("batal", None)
    worker.join(timeout=3)
    assert (home / "Downloads" / "a.tmp").exists()
    assert runner.calls == []  # Notion not opened either
    assert [s.status for s in assistant.status().steps] == [
        ActionStatus.CANCELLED,
        ActionStatus.SKIPPED,
    ]
