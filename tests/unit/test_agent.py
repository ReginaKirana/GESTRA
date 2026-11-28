"""Unit tests for agent.tools, agent.gemini_client, and agent.router."""

import pytest
from google.genai import errors

from agent.gemini_client import (
    FALLBACK_MESSAGE,
    GeminiClient,
    GeminiError,
    OfflineModeError,
    _is_retriable,
    _transport_modules,
)
from agent.offline_matcher import OfflineMatcher
from agent.router import Router, split_steps
from agent.tools import DESCRIPTIONS, gemini_tools, tool_declarations
from core.events import CommandIntent
from executor.catalog import build_catalog
from tests.conftest import FakeCall, FakeGenAIClient, FakeResponse, make_config

# ------------------------------------------------------------------- tools


def test_every_tool_has_description_and_strict_schema() -> None:
    cat = build_catalog()
    assert set(DESCRIPTIONS) == set(cat)
    for d in tool_declarations(cat):
        assert d.parameters["additionalProperties"] is False
        assert d.risky == cat[d.name].risky
        assert d.category == cat[d.name].category


def test_gemini_tool_conversion() -> None:
    tools = gemini_tools(tool_declarations())
    names = {f.name for f in tools[0].function_declarations}
    assert {"trash_files", "open_app", "send_imessage"} <= names


# ------------------------------------------------------------------ gemini

# The HTTP transport google-genai actually uses here (httpx or its fork httpx2).
TRANSPORTS = _transport_modules()
assert TRANSPORTS, "google-genai needs httpx or httpx2"
http = TRANSPORTS[-1]


def _client(cfg=None, *responses, sleeps=None):
    cfg = cfg or make_config()
    return GeminiClient(
        cfg,
        audit=_Audit(),
        declarations=tool_declarations(),
        client=FakeGenAIClient(*responses),
        sleep=(sleeps.append if sleeps is not None else (lambda s: None)),
    )


class _Audit:
    def __init__(self) -> None:
        self.events = []

    def record(self, event, **fields):
        self.events.append((event, fields))
        return fields


def test_parses_ordered_function_calls() -> None:
    resp = FakeResponse(
        [FakeCall("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"}),
         FakeCall("open_app", {"name": "Notion"})]
    )  # fmt: skip
    client = _client(None, resp)
    plan = client.plan("Hapus semua file .tmp di Unduhan, lalu buka Notion")
    assert [c[0] for c in plan.calls] == ["trash_files", "open_app"]
    req = client._client.models.requests[0]
    assert req["model"] == "gemini-test-model"  # from GEMINI_MODEL, not hardcoded
    assert req["contents"] == "Hapus semua file .tmp di Unduhan, lalu buka Notion"


def test_text_only_by_default_audio_never_sent() -> None:
    client = _client(None, FakeResponse([], "ok"))
    client.plan("halo", audio_wav=b"RIFF....")
    assert isinstance(client._client.models.requests[0]["contents"], str)
    event, fields = client.audit.events[0]
    assert event == "kirim_jaringan" and fields["audio_byte"] == 0 and fields["teks"] == "halo"


def test_audio_sent_only_when_opted_in() -> None:
    cfg = make_config(GESTRA_SEND_AUDIO="true")
    client = _client(cfg, FakeResponse([], "ok"))
    client.plan("halo", audio_wav=b"RIFF....")
    assert isinstance(client._client.models.requests[0]["contents"], list)
    assert client.audit.events[0][1]["audio_byte"] == 8


def test_retries_transient_errors_with_backoff() -> None:
    sleeps: list[float] = []
    client = _client(
        make_config(GEMINI_MAX_RETRIES="2"),
        errors.ServerError(503, {"error": {"message": "x"}}),
        http.ReadTimeout("timeout"),
        FakeResponse([FakeCall("open_app", {"name": "Safari"})]),
        sleeps=sleeps,
    )
    plan = client.plan("buka sesuatu")
    assert plan.calls[0][0] == "open_app"
    assert sleeps == [0.5, 1.0]


def test_gives_up_after_max_retries() -> None:
    client = _client(
        make_config(GEMINI_MAX_RETRIES="1"),
        http.ConnectError("down"),
        http.ConnectError("down"),
    )
    with pytest.raises(GeminiError, match="belum dipahami"):
        client.plan("x")


@pytest.mark.parametrize("module", TRANSPORTS, ids=lambda m: m.__name__)
def test_transport_errors_of_every_installed_http_stack_are_retriable(module) -> None:
    assert _is_retriable(module.ReadTimeout("t"))
    assert _is_retriable(module.ConnectError("c"))
    assert _is_retriable(TimeoutError()) and _is_retriable(ConnectionError())
    assert not _is_retriable(ValueError("bug"))


def test_non_retriable_error_fails_fast() -> None:
    sleeps: list[float] = []
    client = _client(
        make_config(GEMINI_MAX_RETRIES="3"),
        errors.ClientError(400, {"error": {"message": "bad"}}),
        sleeps=sleeps,
    )
    with pytest.raises(GeminiError):
        client.plan("x")
    assert sleeps == []


def test_offline_mode_never_builds_client(monkeypatch: pytest.MonkeyPatch) -> None:
    import google.genai

    def boom(*a, **k):
        raise AssertionError("genai.Client must not be created in offline mode")

    monkeypatch.setattr(google.genai, "Client", boom)
    client = GeminiClient(make_config(GESTRA_OFFLINE_MODE="true"), _Audit(), tool_declarations())
    with pytest.raises(OfflineModeError):
        client.plan("apa saja")
    assert client.audit.events == []


def test_missing_api_key() -> None:
    client = GeminiClient(make_config(GEMINI_API_KEY=""), _Audit(), tool_declarations())
    assert not client.available
    with pytest.raises(GeminiError, match="GEMINI_API_KEY"):
        client.plan("x")


# ------------------------------------------------------------------ router


def test_split_steps() -> None:
    assert split_steps("buka safari, lalu naikkan volume") == ["buka safari", "naikkan volume"]
    assert split_steps("buka safari kemudian salin") == ["buka safari", "salin"]
    assert split_steps("buka safari") == ["buka safari"]


def _router(gemini=None, offline=False) -> Router:
    return Router(OfflineMatcher(), gemini, 0.85, offline)


def test_offline_first_does_not_call_gemini() -> None:
    gemini = _client(None)  # no responses: any call would fail
    plan = _router(gemini).route(CommandIntent("buka safari lalu naikkan volume"))
    assert plan.origin == "offline"
    assert [s.tool for s in plan.steps] == ["open_app", "volume_change"]
    assert gemini._client.models.requests == []


def test_unmatched_goes_to_gemini() -> None:
    gemini = _client(
        None, FakeResponse([FakeCall("send_imessage", {"recipient": "Ibu", "text": "Telat"})])
    )
    plan = _router(gemini).route(CommandIntent("kirim pesan ke ibu bilang telat"))
    assert plan.origin == "gemini"
    assert plan.steps[0].tool == "send_imessage" and plan.steps[0].origin == "gemini"


def test_partially_offline_sentence_goes_to_gemini_whole() -> None:
    gemini = _client(None, FakeResponse([FakeCall("open_app", {"name": "Notion"})]))
    _router(gemini).route(CommandIntent("hapus semua file tmp di unduhan lalu buka notion"))
    assert "hapus semua file tmp" in gemini._client.models.requests[0]["contents"]


def test_gemini_without_calls_returns_fallback() -> None:
    gemini = _client(None, FakeResponse([], None))
    plan = _router(gemini).route(CommandIntent("blablabla"))
    assert plan.steps == () and plan.message == FALLBACK_MESSAGE


def test_offline_mode_router_never_uses_gemini() -> None:
    gemini = _client(make_config(GESTRA_OFFLINE_MODE="true"))
    plan = _router(gemini, offline=True).route(CommandIntent("kirim pesan ke ibu"))
    assert plan.origin == "none" and "offline" in plan.message.lower()
    assert gemini._client.models.requests == []


def test_empty_transcript() -> None:
    assert _router().route(CommandIntent("  ")).origin == "none"
