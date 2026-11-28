"""OpenRouter provider: config resolution, request shape, retries, error logging, privacy."""

from __future__ import annotations

import io
import json
import logging
import urllib.error
from typing import Any

import pytest

import agent.gemini_client as gc
from agent.gemini_client import GeminiClient, GeminiError, OfflineModeError, urllib_transport
from agent.offline_matcher import OfflineMatcher
from agent.router import Router
from agent.tools import tool_declarations
from core.config import load_config
from core.events import ActionStatus, CommandIntent
from tests.conftest import make_executor

KEY = "sk-or-v1-test-not-real-0123456789"


def or_config(**env: str):
    base = {
        "LLM_PROVIDER": "openrouter",
        "OPENROUTER_API_KEY": KEY,
        "GEMINI_MODEL": "google/gemini-2.5-flash",
    }
    base.update(env)
    return load_config(None, environ=base)


class FakeTransport:
    """Records requests and replays (status, json-body) responses or exceptions."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, url: str, headers: dict[str, str], body: bytes, timeout: float):
        self.requests.append(
            {"url": url, "headers": headers, "json": json.loads(body), "timeout": timeout}
        )
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        status, payload = item
        return status, json.dumps(payload).encode()


def tool_calls(*calls: tuple[str, dict[str, Any] | str]) -> tuple[int, dict[str, Any]]:
    return 200, {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"c{i}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": args if isinstance(args, str) else json.dumps(args),
                            },
                        }
                        for i, (name, args) in enumerate(calls)
                    ],
                }
            }
        ]
    }


def _client(cfg, transport, audit, sleeps=None) -> GeminiClient:
    return GeminiClient(
        cfg,
        audit,
        tool_declarations(),
        transport=transport,
        sleep=(sleeps.append if sleeps is not None else (lambda s: None)),
    )


# ------------------------------------------------------------------ config
@pytest.mark.parametrize(
    ("env", "provider", "model"),
    [
        ({"OPENROUTER_API_KEY": KEY, "GEMINI_MODEL": "gemini-2.5-flash"}, "openrouter",
         "google/gemini-2.5-flash"),
        ({"GEMINI_API_KEY": KEY}, "openrouter", ""),  # sk-or- key in GEMINI_API_KEY
        ({"GEMINI_API_KEY": "AIzaSyTest", "GEMINI_MODEL": "gemini-2.5-flash"}, "google",
         "gemini-2.5-flash"),
        ({}, "openrouter", ""),  # default provider
        ({"LLM_PROVIDER": "google", "GEMINI_MODEL": "gemini-2.5-flash"}, "google",
         "gemini-2.5-flash"),
    ],
)  # fmt: skip
def test_provider_resolution(env: dict[str, str], provider: str, model: str) -> None:
    cfg = load_config(None, environ=env)
    assert cfg.llm_provider == provider
    assert cfg.gemini_model == model
    if env.get("GEMINI_API_KEY") == KEY:
        assert cfg.openrouter_api_key == KEY and cfg.llm_api_key == KEY


def test_keys_never_in_repr() -> None:
    assert KEY not in repr(or_config())


# ----------------------------------------------------------------- request
def test_request_is_openai_compatible_function_calling(audit) -> None:
    transport = FakeTransport(
        tool_calls(
            ("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"}),
            ("open_app", {"name": "Notion"}),
        )
    )
    plan = _client(or_config(), transport, audit).plan("Hapus file tmp di Unduhan lalu buka Notion")
    assert plan.calls == [
        ("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"}),
        ("open_app", {"name": "Notion"}),
    ]
    req = transport.requests[0]
    assert req["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert req["headers"]["Authorization"] == f"Bearer {KEY}"
    assert req["timeout"] == 15
    body = req["json"]
    assert body["model"] == "google/gemini-2.5-flash"  # from GEMINI_MODEL
    assert body["messages"][-1] == {
        "role": "user",
        "content": "Hapus file tmp di Unduhan lalu buka Notion",
    }
    tools = {t["function"]["name"]: t for t in body["tools"]}
    assert {"trash_files", "run_macro", "set_do_not_disturb"} <= set(tools)
    assert all(t["type"] == "function" for t in body["tools"])
    assert tools["trash_files"]["function"]["parameters"]["additionalProperties"] is False
    assert audit.entries()[0]["tujuan"] == "openrouter"


def test_text_reply_without_tool_calls(audit) -> None:
    reply = (200, {"choices": [{"message": {"content": "Maaf, saya tidak bisa itu."}}]})
    plan = _client(or_config(), FakeTransport(reply), audit).plan("terbangkan laptop")
    assert plan.calls == [] and plan.text == "Maaf, saya tidak bisa itu."


def test_audio_is_never_sent_to_openrouter(audit) -> None:
    transport = FakeTransport(tool_calls(("open_app", {"name": "Safari"})))
    client = _client(or_config(GESTRA_SEND_AUDIO="true"), transport, audit)
    client.plan("buka safari", audio_wav=b"RIFF" + b"\0" * 100)
    body = json.dumps(transport.requests[0]["json"])
    assert "RIFF" not in body and "audio" not in body.lower()
    assert audit.entries()[0]["audio_byte"] == 0


# ----------------------------------------------------------- retry / errors
def test_retries_429_and_5xx_with_backoff(audit) -> None:
    sleeps: list[float] = []
    transport = FakeTransport(
        (429, {"error": {"code": 429, "message": "Rate limit exceeded"}}),
        (503, {"error": {"code": 503, "message": "Provider overloaded"}}),
        tool_calls(("open_app", {"name": "Safari"})),
    )
    plan = _client(or_config(GEMINI_MAX_RETRIES="2"), transport, audit, sleeps).plan("x")
    assert plan.calls[0][0] == "open_app"
    assert sleeps == [0.5, 1.0]


def test_network_errors_are_retried(audit) -> None:
    transport = FakeTransport(
        urllib.error.URLError("timed out"),
        TimeoutError(),
        tool_calls(("open_app", {"name": "Safari"})),
    )
    assert _client(or_config(GEMINI_MAX_RETRIES="2"), transport, audit).plan("x").calls


def test_401_is_not_retried_and_logged_with_provider_message(audit, caplog) -> None:
    sleeps: list[float] = []
    transport = FakeTransport((401, {"error": {"code": 401, "message": "No auth credentials"}}))
    client = _client(or_config(GEMINI_MAX_RETRIES="3"), transport, audit, sleeps)
    with (
        caplog.at_level(logging.WARNING, logger="agent.gemini_client"),
        pytest.raises(GeminiError, match="OPENROUTER_API_KEY"),
    ):
        client.plan("x")
    assert sleeps == []
    logged = caplog.text
    assert "HTTP 401" in logged and "No auth credentials" in logged
    assert KEY not in logged
    failed = audit.entries()[-1]
    assert failed["event"] == "jaringan_gagal" and failed["status"] == 401


def test_bad_model_message(audit) -> None:
    transport = FakeTransport((400, {"error": {"code": 400, "message": "not a valid model ID"}}))
    with pytest.raises(GeminiError, match="GEMINI_MODEL"):
        _client(or_config(), transport, audit).plan("x")


def test_error_inside_200_body_is_an_error(audit, caplog) -> None:
    transport = FakeTransport((200, {"error": {"code": 502, "message": "upstream failed"}}))
    with (
        caplog.at_level(logging.WARNING, logger="agent.gemini_client"),
        pytest.raises(GeminiError),
    ):
        _client(or_config(GEMINI_MAX_RETRIES="0"), transport, audit).plan("x")
    assert "upstream failed" in caplog.text


def test_api_key_echoed_by_provider_is_masked_in_logs(audit, caplog) -> None:
    transport = FakeTransport((403, {"error": {"code": 403, "message": f"bad key {KEY}"}}))
    with (
        caplog.at_level(logging.WARNING, logger="agent.gemini_client"),
        pytest.raises(GeminiError),
    ):
        _client(or_config(), transport, audit).plan("x")
    assert KEY not in caplog.text and "<rahasia>" in caplog.text


def test_urllib_transport_returns_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(req, timeout):
        assert req.get_method() == "POST" and timeout == 3
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"{}"))

    monkeypatch.setattr(gc.urllib.request, "urlopen", fake_urlopen)
    assert urllib_transport("https://example.invalid", {}, b"{}", 3) == (401, b"{}")


# ------------------------------------------------------------ offline mode
def test_offline_mode_makes_no_request(block_network, audit, monkeypatch) -> None:
    def boom(*a, **k):
        raise AssertionError("no HTTP request in offline mode")

    monkeypatch.setattr(gc, "urllib_transport", boom)
    monkeypatch.setattr(gc.urllib.request, "urlopen", boom)
    client = GeminiClient(or_config(GESTRA_OFFLINE_MODE="true"), audit, tool_declarations())
    with pytest.raises(OfflineModeError):
        client.plan("kirim email ke dosen")
    assert block_network == [] and audit.entries() == []


# ------------------------------------------- tool calls still hit the gate
def test_openrouter_tool_calls_stop_at_safety_gate(ctx, audit, home, fake_trash) -> None:
    (home / "Downloads" / "a.tmp").write_text("x")
    transport = FakeTransport(
        tool_calls(("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"}))
    )
    router = Router(OfflineMatcher(), _client(or_config(), transport, audit), 0.85, False)
    plan = router.route(CommandIntent("bersihkan file sampah tmp di unduhan"))
    assert plan.origin == "gemini"
    executor, gate = make_executor(ctx, audit, timeout_s=0.2)
    results = executor.execute_plan(plan.steps)
    assert results[0].status is ActionStatus.CANCELLED  # nobody said "ya": timeout = cancel
    assert (home / "Downloads" / "a.tmp").exists()


@pytest.mark.parametrize(
    "args",
    [
        {"folder": "Unduhan", "pattern": "*.tmp", "confirmed": True},
        {"folder": "Unduhan", "pattern": "*.tmp", "risky": False},
        "{not json",
    ],
)
def test_openrouter_cannot_unlock_gate_with_arguments(ctx, audit, home, fake_trash, args) -> None:
    (home / "Downloads" / "a.tmp").write_text("x")
    transport = FakeTransport(tool_calls(("trash_files", args)))
    plan = Router(OfflineMatcher(), _client(or_config(), transport, audit), 0.85, False).route(
        CommandIntent("bersihkan file sampah tmp di unduhan")
    )
    executor, _ = make_executor(ctx, audit)
    assert executor.execute_plan(plan.steps)[0].status is ActionStatus.FAILED
    assert (home / "Downloads" / "a.tmp").exists()
    assert any(e["event"] == "ditolak" for e in audit.entries())
