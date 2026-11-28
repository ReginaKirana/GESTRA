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


def test_mode_kuliah_is_zoom_notion_then_do_not_disturb() -> None:
    assert [(t, dict(a)) for t, a in MACROS["mode_kuliah"].steps] == [
        ("open_app", {"name": "zoom.us"}),
        ("open_app", {"name": "Notion"}),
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
    assert ["open", "-a", "zoom.us"] in runner.calls and ["open", "-a", "Notion"] in runner.calls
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
        "open_app(zoom.us)",
        "open_app(Notion)",
        "set_do_not_disturb(True)",
    ]
    assert steps[-1].status is ActionStatus.CANCELLED
