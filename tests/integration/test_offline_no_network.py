"""Done M2: offline mode makes no outbound connection (sockets mocked to fail)."""

from agent.gemini_client import GeminiClient
from agent.offline_matcher import OfflineMatcher
from agent.router import Router
from agent.tools import tool_declarations
from core.events import ActionStatus, CommandIntent
from tests.conftest import make_config, make_executor
from tests.unit.test_offline_matcher import CASES


def _offline_router(audit) -> Router:
    cfg = make_config(GESTRA_OFFLINE_MODE="true")
    gemini = GeminiClient(cfg, audit, tool_declarations())  # real client class, no fake
    return Router(OfflineMatcher(), gemini, cfg.offline_match_threshold, cfg.offline_mode)


def test_offline_mode_routes_and_executes_without_network(block_network, ctx, audit) -> None:
    router = _offline_router(audit)
    executor, _ = make_executor(ctx, audit)
    for text, tool, _args in CASES:
        plan = router.route(CommandIntent(text))
        assert plan.origin == "offline", text
        assert plan.steps[0].tool == tool
        if tool not in {
            "trash_files",
            "move_files",
            "undo_last",
            "set_dark_mode",
            "set_do_not_disturb",
        }:
            executor.execute_plan(plan.steps)
    assert block_network == []


def test_offline_mode_unknown_command_does_not_reach_network(block_network, audit) -> None:
    router = _offline_router(audit)
    plan = router.route(CommandIntent("hapus semua file tmp di unduhan lalu buka notion"))
    assert plan.origin == "none" and plan.steps == ()
    assert block_network == []
    assert not any(e["event"] == "kirim_jaringan" for e in audit.entries())


def test_offline_commands_dont_use_network_even_in_hybrid_mode(block_network, ctx, audit) -> None:
    cfg = make_config()  # online mode, but command is known offline
    gemini = GeminiClient(cfg, audit, tool_declarations())
    router = Router(OfflineMatcher(), gemini, cfg.offline_match_threshold, False)
    executor, _ = make_executor(ctx, audit)
    plan = router.route(CommandIntent("buka safari lalu naikkan volume"))
    results = executor.execute_plan(plan.steps)
    assert all(r.status is ActionStatus.DONE for r in results)
    assert block_network == []
