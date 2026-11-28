"""Unit tests for the executor: registry, risk, file tools (send2trash/undo), system tools."""

import ast
import threading
import time
from pathlib import Path

import pytest

from core.events import ActionRequest, ActionStatus, ConfirmSource, PermissionCategory
from executor.catalog import build_catalog
from executor.registry import ToolContext, ToolError, validate_args
from tests.conftest import FakeRunner, make_executor

EXECUTOR_DIR = Path(__file__).resolve().parents[2] / "executor"


def approve_when_pending(gate, approved=True, source=ConfirmSource.VOICE) -> threading.Thread:
    def worker() -> None:
        for _ in range(400):
            if gate.pending is not None:
                gate.respond(approved, source)
                return
            time.sleep(0.005)

    t = threading.Thread(target=worker)
    t.start()
    return t


# ------------------------------------------------------------------ catalogue


def test_categories_and_risk_flags() -> None:
    cat = build_catalog()
    assert {s.category for s in cat.values()} == set(PermissionCategory)
    risky = {name for name, s in cat.items() if s.risky}
    assert risky == {
        "force_quit_app", "trash_files", "move_files", "undo_last", "set_dark_mode",
        "set_do_not_disturb", "send_imessage",
    }  # fmt: skip


def test_payment_urls_are_risky() -> None:
    spec = build_catalog()["open_url"]
    assert spec.is_risky({"url": "https://shop.example.com/checkout"})
    assert spec.is_risky({"url": "https://bank.example/bayar"})
    assert not spec.is_risky({"url": "https://www.youtube.com"})


def test_validate_rejects_unknown_and_missing_args() -> None:
    spec = build_catalog()["trash_files"]
    with pytest.raises(ToolError, match="tidak dikenal"):
        validate_args(spec, {"folder": "Unduhan", "pattern": "*.tmp", "confirmed": True})
    with pytest.raises(ToolError, match="wajib"):
        validate_args(spec, {"folder": "Unduhan"})


def test_validate_coerces_and_bounds() -> None:
    spec = build_catalog()["volume_set"]
    assert validate_args(spec, {"level": "40"}) == {"level": 40}
    with pytest.raises(ToolError):
        validate_args(spec, {"level": 150})
    with pytest.raises(ToolError):
        validate_args(build_catalog()["media_control"], {"action": "rm -rf"})


# ------------------------------------------------------------------ forbidden


FORBIDDEN_CALLS = {
    ("os", "remove"), ("os", "unlink"), ("os", "rmdir"), ("os", "removedirs"),
    ("shutil", "rmtree"), (None, "rmtree"), (None, "unlink"), (None, "rmdir"),
}  # fmt: skip


def test_no_permanent_deletion_in_executor() -> None:
    offenders = []
    for path in EXECUTOR_DIR.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else None
                if (owner, node.func.attr) in FORBIDDEN_CALLS or (
                    None,
                    node.func.attr,
                ) in FORBIDDEN_CALLS:
                    offenders.append(f"{path.name}:{node.lineno} {owner}.{node.func.attr}")
            if isinstance(node, ast.Constant) and node.value in ("rm", "/bin/rm", "rmdir"):
                offenders.append(f"{path.name}:{node.lineno} '{node.value}'")
            if isinstance(node, ast.ImportFrom) and node.module in ("os", "shutil"):
                names = {a.name for a in node.names}
                if names & {"remove", "unlink", "rmtree", "rmdir"}:
                    offenders.append(f"{path.name}:{node.lineno} from {node.module} import")
    assert offenders == []


# ----------------------------------------------------------------- file tools


def _touch(folder: Path, *names: str) -> None:
    for n in names:
        (folder / n).write_text("x")


def test_trash_waits_for_gate_then_uses_send2trash(ctx, audit, home, fake_trash) -> None:
    dl = home / "Downloads"
    _touch(dl, "a.tmp", "b.tmp", "keep.txt")
    executor, gate = make_executor(ctx, audit, timeout_s=3)
    t = approve_when_pending(gate)
    result = executor.execute(
        ActionRequest("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"})
    )
    t.join()
    assert result.status is ActionStatus.DONE
    assert sorted(p.name for p in fake_trash.iterdir()) == ["a.tmp", "b.tmp"]
    assert (dl / "keep.txt").exists()
    events = [e["event"] for e in audit.entries()]
    assert events == ["diminta", "konfirmasi_diminta", "dikonfirmasi", "dijalankan"]


def test_trash_timeout_cancels_and_keeps_files(ctx, audit, home, fake_trash) -> None:
    _touch(home / "Downloads", "a.tmp")
    executor, _ = make_executor(ctx, audit, timeout_s=0.1)
    result = executor.execute(ActionRequest("trash_files", {"folder": "Unduhan", "pattern": "tmp"}))
    assert result.status is ActionStatus.CANCELLED
    assert (home / "Downloads" / "a.tmp").exists()
    assert list(fake_trash.iterdir()) == []


def test_gate_list_is_exactly_what_runs(ctx, audit, home, fake_trash) -> None:
    dl = home / "Downloads"
    _touch(dl, "a.tmp")
    executor, gate = make_executor(ctx, audit, timeout_s=3)

    def worker() -> None:
        while gate.pending is None:
            time.sleep(0.005)
        _touch(dl, "late.tmp")  # appears after the user saw the list
        gate.respond(True, ConfirmSource.KEYBOARD)

    t = threading.Thread(target=worker)
    t.start()
    executor.execute(ActionRequest("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"}))
    t.join()
    assert [p.name for p in fake_trash.iterdir()] == ["a.tmp"]
    assert (dl / "late.tmp").exists()


def test_no_matching_files_skips_gate(ctx, audit, home) -> None:
    executor, gate = make_executor(ctx, audit, timeout_s=5)
    start = time.monotonic()
    result = executor.execute(ActionRequest("trash_files", {"folder": "Unduhan", "pattern": "*.x"}))
    assert result.ok and "Tidak ada" in result.message
    assert time.monotonic() - start < 1


def test_move_and_undo(ctx, audit, home) -> None:
    dl, docs = home / "Downloads", home / "Documents"
    _touch(dl, "lap1.pdf", "lap2.pdf")
    executor, gate = make_executor(ctx, audit, timeout_s=3)
    t = approve_when_pending(gate)
    r = executor.execute(
        ActionRequest(
            "move_files", {"folder": "Unduhan", "pattern": "*.pdf", "destination": "Dokumen"}
        )
    )
    t.join()
    assert r.ok and r.undo_available
    assert sorted(p.name for p in docs.iterdir()) == ["lap1.pdf", "lap2.pdf"]
    assert len(ctx.undo) == 1

    t = approve_when_pending(gate)
    r = executor.execute(ActionRequest("undo_last", {}))
    t.join()
    assert r.ok
    assert sorted(p.name for p in dl.iterdir()) == ["lap1.pdf", "lap2.pdf"]
    assert list(docs.iterdir()) == []


def test_undo_with_empty_history(ctx, audit) -> None:
    executor, _ = make_executor(ctx, audit)
    r = executor.execute(ActionRequest("undo_last", {}))
    assert r.ok and "Tidak ada" in r.message


@pytest.mark.parametrize(
    "args",
    [
        {"folder": "/etc", "pattern": "*"},
        {"folder": "../../", "pattern": "*"},
        {"folder": "Unduhan", "pattern": "../*.tmp"},
        {"folder": "TidakAda", "pattern": "*"},
    ],
)
def test_paths_outside_home_or_traversal_rejected(ctx, audit, args, fake_trash) -> None:
    executor, _ = make_executor(ctx, audit, timeout_s=0.1)
    r = executor.execute(ActionRequest("trash_files", args))
    assert r.status is ActionStatus.FAILED
    assert list(fake_trash.iterdir()) == []
    assert audit.entries()[-1]["event"] == "ditolak"


def test_max_files_limit(home, audit, runner) -> None:
    dl = home / "Downloads"
    _touch(dl, *[f"f{i}.tmp" for i in range(6)])
    ctx = ToolContext(home=home, runner=runner, max_files=5)
    executor, _ = make_executor(ctx, audit)
    r = executor.execute(ActionRequest("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"}))
    assert r.status is ActionStatus.FAILED and "batas" in r.message


# --------------------------------------------------------------- system tools


def test_open_app_runs_without_shell(ctx, audit, runner: FakeRunner) -> None:
    executor, _ = make_executor(ctx, audit)
    assert executor.execute(ActionRequest("open_app", {"name": "Notion"})).ok
    assert runner.calls == [["open", "-a", "Notion"]]


def test_applescript_receives_user_text_only_as_argv(ctx, audit, runner: FakeRunner) -> None:
    evil = 'Safari" to quit\ndo shell script "rm -rf ~'
    executor, _ = make_executor(ctx, audit)
    executor.execute(ActionRequest("quit_app", {"name": evil}))
    cmd = runner.calls[0]
    assert cmd[0] == "osascript"
    scripts = [cmd[i + 1] for i, part in enumerate(cmd) if part == "-e"]
    assert all(evil not in s for s in scripts)
    assert cmd[-2:] == ["--", evil]


def test_non_http_urls_rejected(ctx, audit, runner: FakeRunner) -> None:
    executor, _ = make_executor(ctx, audit)
    r = executor.execute(ActionRequest("open_url", {"url": "file:///etc/passwd"}))
    assert r.status is ActionStatus.FAILED and runner.calls == []


def test_media_and_shortcut_keys(ctx, audit, keys) -> None:
    executor, _ = make_executor(ctx, audit)
    executor.execute(ActionRequest("media_control", {"action": "next"}))
    executor.execute(ActionRequest("press_shortcut", {"shortcut": "new_tab"}))
    executor.execute(ActionRequest("brightness_change", {"direction": "up", "steps": 3}))
    assert keys == [("media", "next"), ("shortcut", "new_tab")] + [("media", "brightness_up")] * 3


def test_cursor_control_uses_host_handler(ctx, audit) -> None:
    calls = []

    def handler(action: str):
        calls.append(action)
        from core.events import ActionResult

        return ActionResult(ActionStatus.DONE, "ok")

    ctx.host_handlers["cursor_control"] = handler
    executor, _ = make_executor(ctx, audit)
    assert executor.execute(ActionRequest("cursor_control", {"action": "pause"})).ok
    assert calls == ["pause"]


def test_plan_stops_after_cancel(ctx, audit, home, runner, fake_trash) -> None:
    _touch(home / "Downloads", "a.tmp")
    executor, _ = make_executor(ctx, audit, timeout_s=0.1)
    results = executor.execute_plan(
        [
            ActionRequest("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"}),
            ActionRequest("open_app", {"name": "Notion"}),
        ]
    )
    assert [r.status for r in results] == [ActionStatus.CANCELLED, ActionStatus.SKIPPED]
    assert runner.calls == []


def test_audit_never_contains_binary(audit) -> None:
    import numpy as np

    entry = audit.record("uji", audio=b"\x00\x01", frame=np.zeros((2, 2)), api_key="secret")
    assert "dihapus" in entry["audio"] and entry["frame"] == "<array dihapus>"
    assert entry["api_key"] == "<rahasia>" or "secret" not in str(audit.entries())
