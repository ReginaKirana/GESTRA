"""The real app wiring (core.app.build_agent) in offline mode: no Gemini, no sockets."""

from __future__ import annotations

import pytest

import core.app
from core.app import build_agent
from core.events import ActionStatus, CommandIntent
from executor.safety_gate import SafetyGate
from tests.conftest import make_config
from tests.unit.test_offline_matcher import CASES

_RISKY = {"trash_files", "move_files", "undo_last", "set_dark_mode", "set_do_not_disturb"}


def test_offline_wiring_never_creates_gemini_client(
    block_network, ctx, audit, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("GeminiClient must not be created in offline mode")

    monkeypatch.setattr(core.app, "GeminiClient", boom)
    cfg = make_config(GESTRA_OFFLINE_MODE="true")
    router, executor = build_agent(cfg, audit, SafetyGate(0.2), ctx=ctx, apps={})
    assert router.gemini is None and router.offline_mode

    for text, tool, _ in CASES:
        plan = router.route(CommandIntent(text))
        assert plan.origin == "offline", text
        if tool not in _RISKY:
            executor.execute_plan(plan.steps)

    # A free-form command is refused locally instead of going to the network.
    plan = router.route(CommandIntent("kirim email ke dosen bilang saya izin"))
    assert plan.origin == "none" and plan.steps == ()
    assert block_network == []
    assert not any(e["event"] == "kirim_jaringan" for e in audit.entries())


def test_hybrid_wiring_opens_no_connection_until_gemini_is_needed(
    block_network, ctx, audit
) -> None:
    router, executor = build_agent(make_config(), audit, SafetyGate(0.2), ctx=ctx, apps={})
    assert router.gemini is not None
    results = executor.execute_plan(router.route(CommandIntent("buka notion")).steps)
    assert [r.status for r in results] == [ActionStatus.DONE]
    assert block_network == []


def test_send_audio_is_off_by_default() -> None:
    # Privacy default from CLAUDE.md: audio is never sent unless explicitly enabled.
    cfg = make_config()
    assert cfg.send_audio is False
