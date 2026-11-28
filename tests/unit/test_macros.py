"""Macros: fixed in the executor, expanded step by step, risky steps still gated."""

from __future__ import annotations

import threading
import time

import pytest

from core.events import ActionRequest, ActionStatus, ConfirmSource, PermissionCategory
from executor.catalog import build_catalog
from executor.macros import MACRO_TOOL, MACROS
from executor.registry import validate_args
from tests.conftest import make_executor

DND_ON = ["shortcuts", "run", "GESTRA Fokus Nyala"]


def _approve_when_pending(gate, approved: bool = True) -> threading.Thread:
    def worker() -> None:
        end = time.monotonic() + 3
        while gate.pending is None and time.monotonic() < end:
            time.sleep(0.005)
        gate.respond(approved, ConfirmSource.VOICE)

    t = threading.Thread(target=worker)
    t.start()
    return t


def test_required_macros_exist_with_valid_steps() -> None:
    assert {"mode_kerja", "mode_fokus", "mode_presentasi", "mode_kuliah"} <= set(MACROS)
    catalog = build_catalog()
    for macro in MACROS.values():
        for tool, args in macro.steps:
            assert tool != MACRO_TOOL
            validate_args(catalog[tool], args)


def test_mode_kuliah_is_browser_notes_then_do_not_disturb() -> None:
    assert [(t, dict(a)) for t, a in MACROS["mode_kuliah"].steps] == [
        ("open_app", {"name": "Safari"}),
        ("open_app", {"name": "Notes"}),
        ("set_do_not_disturb", {"enabled": True}),
    ]


def test_macro_tool_is_not_risky_but_its_risky_steps_are() -> None:
    catalog = build_catalog()
    spec = catalog[MACRO_TOOL]
    assert spec.category is PermissionCategory.MACRO and not spec.risky
    assert catalog["set_do_not_disturb"].risky


def test_expand_keeps_origin_and_order(ctx, audit) -> None:
    executor, _ = make_executor(ctx, audit)
    steps = executor.expand(
        [
            ActionRequest("open_app", {"name": "Safari"}, "gemini", "u"),
            ActionRequest(MACRO_TOOL, {"name": "mode_kuliah"}, "gemini", "u"),
        ]
    )
    assert [s.tool for s in steps] == ["open_app", "open_app", "open_app", "set_do_not_disturb"]
    assert {s.origin for s in steps} == {"gemini"}


def test_mode_kuliah_stops_at_gate_and_timeout_cancels_dnd(ctx, audit, runner) -> None:
    executor, gate = make_executor(ctx, audit, timeout_s=0.2)
    results = executor.execute_plan([ActionRequest(MACRO_TOOL, {"name": "mode_kuliah"})])
    assert [r.status for r in results] == [
        ActionStatus.DONE,
        ActionStatus.DONE,
        ActionStatus.CANCELLED,
    ]
    assert ["open", "-a", "Safari"] in runner.calls and ["open", "-a", "Notes"] in runner.calls
    assert DND_ON not in runner.calls
    events = [e["event"] for e in audit.entries()]
    assert "konfirmasi_diminta" in events and "dibatalkan" in events


def test_mode_kuliah_after_ya_turns_on_dnd(ctx, audit, runner) -> None:
    executor, gate = make_executor(ctx, audit, timeout_s=3)
    t = _approve_when_pending(gate)
    result = executor.execute(ActionRequest(MACRO_TOOL, {"name": "mode_kuliah"}, "gemini"))
    t.join()
    assert result.status is ActionStatus.DONE
    assert runner.calls[-1] == DND_ON


@pytest.mark.parametrize(
    "args",
    [
        {"name": "mode_kuliah", "confirmed": True},
        {"name": "mode_kuliah", "steps": [["trash_files", {"folder": "Unduhan"}]]},
        {"name": "hapus_semua"},
        {},
    ],
)
def test_llm_cannot_define_or_unlock_macros(ctx, audit, runner, args) -> None:
    executor, gate = make_executor(ctx, audit)
    assert executor.expand([ActionRequest(MACRO_TOOL, args, "gemini")])[0].tool == MACRO_TOOL
    result = executor.execute(ActionRequest(MACRO_TOOL, args, "gemini"))
    assert result.status is ActionStatus.FAILED
    assert runner.calls == []
    assert audit.entries()[-1]["event"] == "ditolak"


def test_dnd_without_shortcut_gives_setup_hint(ctx, audit, runner) -> None:
    runner.returncode = 1
    executor, gate = make_executor(ctx, audit, timeout_s=3)
    t = _approve_when_pending(gate)
    result = executor.execute(ActionRequest("set_do_not_disturb", {"enabled": True}))
    t.join()
    assert result.status is ActionStatus.FAILED and "Shortcuts" in result.message


def test_assistant_shows_expanded_macro_steps_on_hud(ctx, audit) -> None:
    from agent.offline_matcher import OfflineMatcher
    from agent.router import Router
    from core.assistant import VoiceAssistant
    from core.events import CommandIntent

    executor, gate = make_executor(ctx, audit, timeout_s=0.2)
    assistant = VoiceAssistant(
        router=Router(OfflineMatcher(), None, 0.85, True),
        executor=executor,
        gate=gate,
        recorder=None,
        stt_loader=None,
    )
    assistant.process(CommandIntent("mode kuliah"))
    steps = assistant.status().steps
    assert [s.label for s in steps] == [
        "open_app(Safari)",
        "open_app(Notes)",
        "set_do_not_disturb(True)",
    ]
    assert steps[-1].status is ActionStatus.CANCELLED


# ---------------------------------------- continue past a missing application
class MissingAppsRunner:
    """`open -a <app>` fails for apps in `missing`; everything else succeeds."""

    def __init__(self, *missing: str) -> None:
        self.missing = set(missing)
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str]):
        import subprocess

        self.calls.append(list(cmd))
        failed = cmd[:2] == ["open", "-a"] and cmd[2] in self.missing
        return subprocess.CompletedProcess(cmd, 1 if failed else 0, "", "")


def test_macro_continues_when_an_app_is_missing(ctx, audit) -> None:
    from executor import macros

    runner = MissingAppsRunner("Safari")
    ctx.runner = runner
    executor, gate = make_executor(ctx, audit, timeout_s=3)
    t = _approve_when_pending(gate)
    results = executor.execute_plan([ActionRequest(MACRO_TOOL, {"name": "mode_kuliah"})])
    t.join()
    assert [r.status for r in results] == [
        ActionStatus.FAILED,  # Safari "missing": warning, not the end of the macro
        ActionStatus.DONE,  # Notes still opens
        ActionStatus.DONE,  # Jangan Ganggu still asked at the gate and approved
    ]
    assert ["open", "-a", "Notes"] in runner.calls and runner.calls[-1] == DND_ON
    lanjut = [e for e in audit.entries() if e["event"] == "makro_lanjut"]
    assert lanjut and lanjut[0]["macro"] == "mode_kuliah"
    assert macros.MACROS["mode_kuliah"].steps[0][0] == "open_app"


def test_single_macro_request_reports_warnings(ctx, audit) -> None:
    ctx.runner = MissingAppsRunner("Calendar")
    executor, _ = make_executor(ctx, audit)
    result = executor.execute(ActionRequest(MACRO_TOOL, {"name": "mode_kerja"}))
    assert result.status is ActionStatus.DONE
    assert "1 peringatan" in result.message and "Calendar" in result.message


def test_non_macro_plan_still_stops_at_first_failure(ctx, audit) -> None:
    runner = MissingAppsRunner("Zoom")
    ctx.runner = runner
    executor, _ = make_executor(ctx, audit)
    results = executor.execute_plan(
        [
            ActionRequest("open_app", {"name": "Zoom"}, "gemini"),
            ActionRequest("open_app", {"name": "Notes"}, "gemini"),
        ]
    )
    assert [r.status for r in results] == [ActionStatus.FAILED, ActionStatus.SKIPPED]
    assert ["open", "-a", "Notes"] not in runner.calls


def test_cancelled_or_risky_macro_steps_still_stop(ctx, audit) -> None:
    from core.events import ActionResult

    executor, _ = make_executor(ctx, audit)
    safe = ActionRequest("open_app", {"name": "Notes"}, macro="mode_kuliah")
    risky = ActionRequest("set_do_not_disturb", {"enabled": True}, macro="mode_kuliah")
    failed = ActionResult(ActionStatus.FAILED, "x")
    cancelled = ActionResult(ActionStatus.CANCELLED, "Dibatalkan")
    assert executor._continue_after(safe, failed)
    assert not executor._continue_after(safe, cancelled)  # the user said no: stop
    assert not executor._continue_after(risky, failed)  # risky failure: stop


def test_llm_steps_are_never_marked_as_macro_steps(ctx, audit) -> None:
    from agent.gemini_client import GeminiClient
    from agent.offline_matcher import OfflineMatcher
    from agent.router import Router
    from agent.tools import tool_declarations
    from core.events import CommandIntent
    from tests.conftest import FakeCall, FakeGenAIClient, FakeResponse, make_config

    gemini = GeminiClient(
        make_config(),
        audit,
        tool_declarations(),
        client=FakeGenAIClient(
            FakeResponse([FakeCall("open_app", {"name": "Zoom", "macro": "mode_kuliah"})])
        ),
    )
    plan = Router(OfflineMatcher(), gemini, 0.85, False).route(CommandIntent("buka zum"))
    assert plan.steps[0].macro == ""
    executor, _ = make_executor(ctx, audit)
    assert executor.execute_plan(plan.steps)[0].status is ActionStatus.FAILED  # bad arg


def test_assistant_warns_and_speaks_failed_macro_step(ctx, audit) -> None:
    from agent.offline_matcher import OfflineMatcher
    from agent.router import Router
    from core.assistant import VoiceAssistant
    from core.events import CommandIntent
    from tests.unit.test_tts import FakeSpeaker

    ctx.runner = MissingAppsRunner("Calendar")
    executor, gate = make_executor(ctx, audit)
    speaker = FakeSpeaker()
    assistant = VoiceAssistant(
        router=Router(OfflineMatcher(), None, 0.85, True),
        executor=executor,
        gate=gate,
        recorder=None,
        stt_loader=None,
        speaker=speaker,  # type: ignore[arg-type]
    )
    assistant.process(CommandIntent("mode kerja"))
    status = assistant.status()
    assert [s.status for s in status.steps] == [ActionStatus.FAILED, ActionStatus.DONE]
    assert "1 langkah gagal dan dilewati" in status.message
    assert speaker.spoken == ["Aplikasi 'Calendar' tidak ditemukan", "Membuka Notes"]
