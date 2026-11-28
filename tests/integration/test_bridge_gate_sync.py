"""M3 Done: the UI confirmation dialog and the Python safety gate stay in sync.

Full stack: real executor + gate + VoiceAssistant + Bridge + BridgePublisher, with the
app's `handle_bridge_command` running on a pumped "main thread". The UI can only answer
the exact confirmation it was shown, and any answer (UI, voice, timeout) closes the
dialog on the UI.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from websockets.sync.client import ClientConnection, connect

from agent.offline_matcher import OfflineMatcher
from agent.router import Router
from core.app import _start_bridge, effective_send_audio, handle_bridge_command
from core.assistant import VoiceAssistant
from core.bridge import Bridge, BridgePublisher, BridgeSettings
from core.events import BridgeCommand, ConfirmSource
from tests.conftest import controller_status, make_config, make_executor
from utils.telemetry import Telemetry

ORIGIN = "tauri://localhost"

pytestmark = pytest.mark.filterwarnings("ignore:connect\\(\\) must be used as a context manager")

CONTROLLER = controller_status()


class Stack:
    def __init__(self, ctx, audit, tmp_path: Path, gate_timeout_s: float) -> None:
        executor, gate = make_executor(ctx, audit, timeout_s=gate_timeout_s)
        self.gate = gate
        self.audit = audit
        self.assistant = VoiceAssistant(
            router=Router(OfflineMatcher(), None, 0.85, True),
            executor=executor,
            gate=gate,
            recorder=None,
            stt_loader=None,
        )
        self.cursor_calls: list[str] = []
        self.cursor_actions: dict[str, Callable[[], None]] = {
            name: (lambda n=name: self.cursor_calls.append(n))
            for name in ("pause", "resume", "recalibrate")
        }
        self.main_q: queue.Queue[Callable[[], None]] = queue.Queue()

        def on_command(cmd: BridgeCommand) -> None:
            self.main_q.put(
                lambda: handle_bridge_command(
                    cmd, self.assistant, self.cursor_actions, self.bridge.send_to
                )
            )

        self.bridge = Bridge(
            BridgeSettings("127.0.0.1", 0, (ORIGIN,), 1.0, tmp_path / "bridge.token"),
            on_command,
            audit,
        )
        self.publisher = BridgePublisher(
            self.bridge,
            telemetry_hz=20,
            landmarks_hz=0,
            face_stride=2,
            offline_mode=True,
            send_audio=False,
        )
        self.telemetry = Telemetry()
        self._running = False
        self._pump = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.bridge.start()
        self.assistant.start()
        self._running = True
        self._pump.start()

    def stop(self) -> None:
        self._running = False
        self._pump.join(timeout=2)
        self.assistant.stop()
        self.bridge.stop()

    def _loop(self) -> None:  # stands in for the camera/HUD main loop
        while self._running:
            while not self.main_q.empty():
                self.main_q.get_nowait()()
            self.publisher.update(
                time.monotonic(), CONTROLLER, self.assistant.status(), self.telemetry.snapshot
            )
            time.sleep(0.01)

    def ui(self) -> ClientConnection:
        ws = connect(f"ws://127.0.0.1:{self.bridge.port}", origin=ORIGIN, open_timeout=2)
        token = self.bridge.settings.token_path.read_text(encoding="utf-8")
        ws.send(json.dumps({"v": 1, "type": "auth", "id": "a", "data": {"token": token}}))
        assert wait_for(ws, "hello")
        return ws


def wait_for(
    ws: ClientConnection,
    kind: str,
    timeout: float = 3.0,
    where: Callable[[dict], bool] | None = None,
) -> dict[str, Any]:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            msg = json.loads(ws.recv(max(0.01, end - time.monotonic())))
        except TimeoutError:
            break
        if msg["type"] == kind and (where is None or where(msg)):
            return msg
    raise AssertionError(f"no {kind} message within {timeout}s")


def send(ws: ClientConnection, kind: str, data: dict[str, Any], msg_id: str = "u1") -> None:
    ws.send(json.dumps({"v": 1, "type": kind, "id": msg_id, "data": data}))


@pytest.fixture()
def make_stack(ctx, audit, tmp_path: Path) -> Iterator[Callable[..., Stack]]:
    stacks: list[Stack] = []

    def factory(gate_timeout_s: float = 5.0) -> Stack:
        stack = Stack(ctx, audit, tmp_path, gate_timeout_s)
        stack.start()
        stacks.append(stack)
        return stack

    yield factory
    for stack in stacks:
        stack.stop()


def _start_risky_macro(stack: Stack, ws: ClientConnection) -> dict[str, Any]:
    """mode_fokus ends with set_do_not_disturb (risky): it must stop at the gate."""
    send(ws, "macro.run", {"name": "mode_fokus"})
    pending = wait_for(ws, "gate.pending")
    assert pending["data"]["tool"] == "set_do_not_disturb"
    assert stack.gate.pending is not None and stack.gate.pending.id == pending["data"]["id"]
    return pending["data"]


def test_status_carries_dialog_and_dwell(make_stack, runner) -> None:
    stack = make_stack()
    with stack.ui() as ws:
        status = wait_for(ws, "status")["data"]
        assert status["control"]["dwell_progress"] == 0.4
        assert status["offline_mode"] is True and status["send_audio"] is False
        assert wait_for(ws, "telemetry")["data"]["fps"] >= 0
        gate = _start_risky_macro(stack, ws)
        shown = wait_for(
            ws, "status", where=lambda m: m["data"]["assistant"]["pending"] is not None
        )
        assert shown["data"]["assistant"]["pending"]["id"] == gate["id"]
        assert 0 < shown["data"]["assistant"]["pending"]["remaining_s"] <= 5.0
        send(ws, "gate.respond", {"id": gate["id"], "approved": False})
        wait_for(ws, "gate.resolved")


def test_ui_yes_approves_only_the_shown_confirmation(make_stack, runner) -> None:
    stack = make_stack()
    with stack.ui() as ws:
        gate = _start_risky_macro(stack, ws)
        send(ws, "gate.respond", {"id": gate["id"] + 1, "approved": True}, "stale")
        error = wait_for(ws, "error")
        assert error["data"]["ref"] == "stale"
        assert stack.gate.pending is not None  # still waiting: nothing approved
        send(ws, "gate.respond", {"id": gate["id"], "approved": True}, "ok")
        resolved = wait_for(ws, "gate.resolved")
        assert resolved["data"]["id"] == gate["id"]
    approved = [e for e in stack.audit.entries() if e["event"] == "dikonfirmasi"]
    assert [(e["tool"], e["source"]) for e in approved] == [("set_do_not_disturb", "tombol")]
    assert ["shortcuts", "run", "GESTRA Fokus Nyala"] in runner.calls


def test_ui_cancel_cancels(make_stack, runner) -> None:
    stack = make_stack()
    with stack.ui() as ws:
        gate = _start_risky_macro(stack, ws)
        send(ws, "gate.respond", {"id": gate["id"], "approved": False})
        wait_for(ws, "gate.resolved")
        status = wait_for(ws, "status", where=lambda m: m["data"]["assistant"]["state"] == "idle")
        assert status["data"]["assistant"]["steps"][-1]["status"] == "dibatalkan"
    assert ["shortcuts", "run", "GESTRA Fokus Nyala"] not in runner.calls


def test_timeout_closes_ui_dialog_as_cancel(make_stack, runner) -> None:
    stack = make_stack(gate_timeout_s=0.4)
    with stack.ui() as ws:
        gate = _start_risky_macro(stack, ws)
        resolved = wait_for(ws, "gate.resolved", timeout=3.0)
        assert resolved["data"]["id"] == gate["id"]
        # a late click after the timeout approves nothing
        send(ws, "gate.respond", {"id": gate["id"], "approved": True}, "late")
        assert wait_for(ws, "error")["data"]["ref"] == "late"
    assert ["shortcuts", "run", "GESTRA Fokus Nyala"] not in runner.calls


def test_voice_answer_closes_ui_dialog(make_stack, runner) -> None:
    stack = make_stack()
    with stack.ui() as ws:
        gate = _start_risky_macro(stack, ws)
        assert stack.assistant.respond(False, ConfirmSource.VOICE)
        assert wait_for(ws, "gate.resolved")["data"]["id"] == gate["id"]


def test_typed_command_while_pending_cannot_answer_gate(make_stack, runner) -> None:
    stack = make_stack()
    with stack.ui() as ws:
        _start_risky_macro(stack, ws)
        send(ws, "assistant.text", {"text": "ya"}, "typed")
        assert wait_for(ws, "error")["data"]["ref"] == "typed"
        assert stack.gate.pending is not None


def test_every_ui_client_sees_the_dialog(make_stack, runner) -> None:
    stack = make_stack()
    with stack.ui() as a, stack.ui() as b:
        gate = _start_risky_macro(stack, a)
        assert wait_for(b, "gate.pending")["data"]["id"] == gate["id"]
        send(b, "gate.respond", {"id": gate["id"], "approved": False})
        wait_for(a, "gate.resolved")
        wait_for(b, "gate.resolved")


def test_cursor_commands_run_on_main_thread(make_stack) -> None:
    stack = make_stack()
    with stack.ui() as ws:
        for kind in ("control.pause", "control.resume", "control.recalibrate"):
            send(ws, kind, {}, kind)
            assert wait_for(ws, "ack")["data"]["ref"] == kind
    end = time.monotonic() + 2
    while len(stack.cursor_calls) < 3 and time.monotonic() < end:
        time.sleep(0.01)
    assert stack.cursor_calls == ["pause", "resume", "recalibrate"]


def test_start_bridge_from_config_and_failure_is_not_fatal(
    make_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("core.bridge.DEFAULT_TOKEN_PATH", tmp_path / "app.token")
    stack = make_stack()
    assert _start_bridge(
        make_config(GESTRA_BRIDGE_ENABLED="false"), stack.main_q, stack.assistant, {}
    ) == (None, None)
    busy = make_config(GESTRA_WS_PORT=str(stack.bridge.port))  # port already in use
    assert _start_bridge(busy, stack.main_q, stack.assistant, {}) == (None, None)
    assert not (tmp_path / "app.token").exists()


@pytest.mark.parametrize(
    "env,expected",
    [
        ({"GESTRA_SEND_AUDIO": "true"}, True),
        ({"GESTRA_SEND_AUDIO": "false"}, False),
        ({"GESTRA_SEND_AUDIO": "true", "GESTRA_OFFLINE_MODE": "true"}, False),
        ({"GESTRA_SEND_AUDIO": "true", "LLM_PROVIDER": "openrouter"}, False),
    ],
)
def test_ui_sees_effective_send_audio(env: dict[str, str], expected: bool) -> None:
    assert effective_send_audio(make_config(**env)) is expected
