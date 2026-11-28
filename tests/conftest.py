"""Shared fixtures: network blocking, test config, fake subprocess runner, fake Gemini."""

from __future__ import annotations

import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from core.config import Config, load_config
from core.controller import ControllerStatus
from core.events import ControlMode, GestureType
from core.state_machine import IntentState
from executor.audit import AuditLog
from executor.catalog import build_catalog
from executor.registry import ToolContext
from executor.safety_gate import SafetyGate
from executor.tool_executor import ToolExecutor


class NetworkAttempt(AssertionError):
    """Raised when code under test tries to open a network connection."""


@pytest.fixture()
def block_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make every outbound socket operation fail and record the attempt."""
    attempts: list[str] = []

    def deny(name: str):
        def _deny(*args: Any, **kwargs: Any) -> Any:
            attempts.append(name)
            raise NetworkAttempt(f"network call blocked: {name}{args[:2]}")

        return _deny

    monkeypatch.setattr(socket.socket, "connect", deny("socket.connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", deny("socket.connect_ex"))
    monkeypatch.setattr(socket, "create_connection", deny("socket.create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", deny("socket.getaddrinfo"))
    return attempts


def make_config(**env: str) -> Config:
    """Config from defaults + overrides (never reads the developer's .env)."""
    base = {
        "LLM_PROVIDER": "google",
        "GEMINI_MODEL": "gemini-test-model",
        "GEMINI_API_KEY": "test-key-not-real",
    }
    base.update(env)
    return load_config(None, environ=base)


@dataclass
class FakeRunner:
    """Records subprocess commands instead of running them."""

    calls: list[list[str]] = field(default_factory=list)
    returncode: int = 0

    def __call__(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, self.returncode, "", "")


@dataclass
class FakeCall:
    name: str
    args: dict[str, Any]


@dataclass
class FakeResponse:
    function_calls: list[FakeCall] | None = None
    text: str | None = None


class FakeModels:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeGenAIClient:
    """Stands in for `google.genai.Client` (no network)."""

    def __init__(self, *responses: Any) -> None:
        self.models = FakeModels(list(responses))


@pytest.fixture()
def home(tmp_path: Path) -> Path:
    """A fake home folder with Downloads/Documents/Desktop."""
    h = tmp_path / "home"
    for d in ("Downloads", "Documents", "Desktop", "Pictures"):
        (h / d).mkdir(parents=True)
    return h


@pytest.fixture()
def fake_trash(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Redirect send2trash into a temp 'Trash' folder (never the real Trash)."""
    trash = tmp_path / "Trash"
    trash.mkdir()

    def _send2trash(path: str) -> None:
        p = Path(path)
        p.rename(trash / p.name)

    monkeypatch.setattr("executor.files.send2trash", _send2trash)
    return trash


@pytest.fixture()
def audit(tmp_path: Path) -> AuditLog:
    return AuditLog(tmp_path / "audit" / "audit.log")


@pytest.fixture()
def runner() -> FakeRunner:
    return FakeRunner()


@pytest.fixture()
def keys() -> list[tuple[str, str]]:
    return []


@pytest.fixture()
def ctx(home: Path, runner: FakeRunner, keys: list[tuple[str, str]]) -> ToolContext:
    return ToolContext(
        home=home, runner=runner, max_files=50, key_poster=lambda k, v: keys.append((k, v))
    )


def make_executor(
    ctx: ToolContext, audit: AuditLog, timeout_s: float = 0.3
) -> tuple[ToolExecutor, SafetyGate]:
    gate = SafetyGate(timeout_s)
    return ToolExecutor(build_catalog(), gate, audit, ctx), gate


def controller_status() -> ControllerStatus:
    """A typical controller snapshot (cursor active, dwell 40%)."""
    return ControllerStatus(
        mode=ControlMode.ACTIVE,
        cursor=(100.0, 200.0),
        calibrating=False,
        calibration_progress=1.0,
        blink_state="IDLE",
        gesture_state=IntentState.IDLE,
        gesture_label=GestureType.NONE,
        gesture_progress=0.0,
        dragging=False,
        scrolling=False,
        notification=None,
        last_action="",
        dwell_progress=0.4,
        dwell_enabled=True,
    )
