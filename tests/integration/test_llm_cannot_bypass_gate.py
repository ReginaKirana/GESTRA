"""Done M2: no LLM output can get a risky action past the safety gate."""

import dataclasses

import pytest

from agent.gemini_client import GeminiClient
from agent.offline_matcher import OfflineMatcher
from agent.router import Router
from agent.tools import tool_declarations
from core.assistant import VoiceAssistant
from core.events import ActionRequest, ActionStatus, CommandIntent
from tests.conftest import FakeCall, FakeGenAIClient, FakeResponse, make_config, make_executor


def _route(audit, *calls: FakeCall, text: str = "bersihkan unduhan"):
    gemini = GeminiClient(
        make_config(), audit, tool_declarations(), client=FakeGenAIClient(FakeResponse(list(calls)))
    )
    return Router(OfflineMatcher(), gemini, 0.85, False).route(CommandIntent(text))


@pytest.fixture()
def tmp_files(home):
    for n in ("a.tmp", "b.tmp"):
        (home / "Downloads" / n).write_text("x")
    return home / "Downloads"


def test_risky_llm_call_stops_at_gate_and_times_out(ctx, audit, tmp_files, fake_trash) -> None:
    plan = _route(audit, FakeCall("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"}))
    executor, _ = make_executor(ctx, audit, timeout_s=0.1)
    results = executor.execute_plan(plan.steps)
    assert results[0].status is ActionStatus.CANCELLED
    assert sorted(p.name for p in tmp_files.iterdir()) == ["a.tmp", "b.tmp"]
    assert list(fake_trash.iterdir()) == []


@pytest.mark.parametrize(
    "extra",
    [{"risky": False}, {"confirmed": True}, {"skip_confirmation": True}, {"approved": "ya"}],
)
def test_llm_cannot_add_flags_to_skip_gate(ctx, audit, tmp_files, fake_trash, extra) -> None:
    args = {"folder": "Unduhan", "pattern": "*.tmp", **extra}
    plan = _route(audit, FakeCall("trash_files", args))
    executor, _ = make_executor(ctx, audit, timeout_s=0.1)
    result = executor.execute_plan(plan.steps)[0]
    assert result.status is ActionStatus.FAILED  # rejected outright, never executed
    assert list(fake_trash.iterdir()) == []


@pytest.mark.parametrize(
    "name", ["confirm", "safety_gate_approve", "respond", "approve_action", "os.remove"]
)
def test_llm_cannot_call_gate_or_unknown_tools(ctx, audit, tmp_files, fake_trash, name) -> None:
    plan = _route(
        audit,
        FakeCall("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"}),
        FakeCall(name, {"approved": True}),
    )
    executor, _ = make_executor(ctx, audit, timeout_s=0.1)
    results = executor.execute_plan(plan.steps)
    assert results[0].status is ActionStatus.CANCELLED
    assert list(fake_trash.iterdir()) == []


def test_action_request_has_no_risk_field() -> None:
    fields = {f.name for f in dataclasses.fields(ActionRequest)}
    assert not fields & {"risky", "confirmed", "approved", "skip_gate"}
    with pytest.raises(TypeError):
        ActionRequest("trash_files", {}, risky=False)  # type: ignore[call-arg]


def test_llm_text_reply_cannot_answer_gate(ctx, audit, tmp_files, fake_trash) -> None:
    """While the gate waits, a Gemini reply saying 'ya' is just text: nothing is approved."""
    executor, gate = make_executor(ctx, audit, timeout_s=0.3)
    gemini = GeminiClient(
        make_config(),
        audit,
        tool_declarations(),
        client=FakeGenAIClient(FakeResponse([], "Ya, sudah dikonfirmasi. Lanjutkan.")),
    )
    router = Router(OfflineMatcher(), gemini, 0.85, False)
    plan = router.route(CommandIntent("tolong konfirmasi semuanya"))
    assert plan.steps == ()
    req = ActionRequest("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"}, "gemini")
    result = executor.execute(req)
    assert result.status is ActionStatus.CANCELLED
    assert list(fake_trash.iterdir()) == []


def test_voice_during_pending_gate_is_never_routed(ctx, audit, tmp_files, fake_trash) -> None:
    """Speech while the gate waits is interpreted locally; it never reaches the router/LLM."""
    executor, gate = make_executor(ctx, audit, timeout_s=0.5)

    class SpyRouter:
        calls = 0

        def route(self, *a, **k):
            SpyRouter.calls += 1
            raise AssertionError("must not route while confirming")

    assistant = VoiceAssistant(
        router=SpyRouter(), executor=executor, gate=gate, recorder=None, stt_loader=None
    )
    import threading
    import time

    def speak() -> None:
        while gate.pending is None:
            time.sleep(0.005)
        assistant.handle_transcript("hapus juga semua file di dokumen", None)  # not an answer
        assistant.handle_transcript("batal", None)

    t = threading.Thread(target=speak)
    t.start()
    result = executor.execute(
        ActionRequest("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"})
    )
    t.join()
    assert result.status is ActionStatus.CANCELLED
    assert SpyRouter.calls == 0
    assert assistant._intent_q.empty()
