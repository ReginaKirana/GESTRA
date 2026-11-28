"""LLM function-calling client with timeout, retry, and offline guard.

Providers (LLM_PROVIDER):
- "openrouter": OpenAI-compatible `POST {OPENROUTER_BASE_URL}/chat/completions` with
  `tools`, sent with the standard library (urllib), so no extra dependency.
- "google": the google-genai SDK (`from google import genai`).
The model name always comes from GEMINI_MODEL (e.g. "google/gemini-2.5-flash").

Privacy: by default only the transcribed TEXT is sent. Audio is attached only when
`GESTRA_SEND_AUDIO=true` and only with the google provider. Every network send is
written to the local audit log first. In offline mode no client is created and no
request is made. Tool calls returned by any provider are only *requests*: they go
through the executor, which validates them and stops risky ones at the safety gate.
"""

from __future__ import annotations

import importlib
import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agent.tools import ToolDeclaration, gemini_tools, openai_tools
from core.config import Config
from executor.audit import AuditLog

log = logging.getLogger(__name__)

FALLBACK_MESSAGE = "Perintah belum dipahami."

SYSTEM_INSTRUCTION = """Kamu adalah GESTRA, asisten yang mengendalikan laptop macOS pengguna.
Ubah perintah Bahasa Indonesia pengguna menjadi pemanggilan tool (function call).
Aturan:
- Hanya gunakan tool yang tersedia. Untuk perintah bertahap, kembalikan beberapa function call
  sesuai urutan langkah.
- Untuk folder gunakan nama: Unduhan, Dokumen, Desktop, Gambar, Musik, Film.
- Untuk pola file gunakan wildcard, mis. "*.tmp".
- Untuk "mode kerja/fokus/presentasi/kuliah" gunakan tool run_macro.
- Kamu TIDAK bisa mengonfirmasi aksi atas nama pengguna. Konfirmasi selalu ditangani sistem.
- Jika perintah tidak jelas atau tidak bisa dilakukan, jawab singkat dalam Bahasa Indonesia
  tanpa memanggil tool."""

# (url, headers, body, timeout_s) -> (HTTP status, response body)
Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


class OfflineModeError(RuntimeError):
    """Raised when a network call is attempted while GESTRA_OFFLINE_MODE=true."""


class GeminiError(RuntimeError):
    """Gemini request failed after retries (message is user-facing Indonesian)."""


@dataclass(frozen=True, slots=True)
class GeminiPlan:
    """Function calls (in order) and/or a text reply returned by the model."""

    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    text: str = ""


class ProviderHTTPError(RuntimeError):
    """The provider answered with an HTTP error (status + provider message)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


def urllib_transport(
    url: str, headers: dict[str, str], body: bytes, timeout_s: float
) -> tuple[int, bytes]:
    """POST with the standard library; HTTP errors are returned, not raised."""
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - https only
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _status_of(exc: BaseException) -> int | None:
    if isinstance(exc, ProviderHTTPError):
        return exc.status
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


def _is_retriable(exc: BaseException) -> bool:
    status = _status_of(exc)
    if isinstance(exc, ProviderHTTPError):
        return status in (408, 429) or (status is not None and status >= 500)
    try:
        from google.genai import errors
    except ImportError:  # pragma: no cover
        errors = None  # type: ignore[assignment]
    if errors is not None:
        if isinstance(exc, errors.ServerError):
            return True
        if isinstance(exc, errors.ClientError):
            return status in (408, 429)
    # google-genai uses `httpx` or its drop-in fork `httpx2`, depending on the version.
    for transport in _transport_modules():
        if isinstance(exc, transport.TimeoutException | transport.TransportError):
            return True
    return isinstance(exc, TimeoutError | ConnectionError | urllib.error.URLError)


def _transport_modules() -> list[Any]:
    """HTTP transport modules that google-genai may use (whichever are installed)."""
    modules = []
    for name in ("httpx", "httpx2"):
        try:
            modules.append(importlib.import_module(name))
        except ImportError:
            continue
    return modules


def describe_error(exc: BaseException, secret: str = "") -> str:
    """'HTTP 401: <provider message>' or 'TypeName: text', with the API key masked."""
    status = _status_of(exc)
    message = getattr(exc, "message", None) or str(exc) or type(exc).__name__
    text = f"HTTP {status}: {message}" if status is not None else f"{type(exc).__name__}: {message}"
    if secret:
        text = text.replace(secret, "<rahasia>")
    return " ".join(text.split())[:300]


def _user_message(exc: BaseException | None, cfg: Config) -> str:
    """User-facing (Indonesian) reason for a failed request."""
    status = _status_of(exc) if exc is not None else None
    key_name = "OPENROUTER_API_KEY" if cfg.llm_provider == "openrouter" else "GEMINI_API_KEY"
    if status in (401, 403):
        return f"API key ditolak (HTTP {status}). Periksa {key_name} di .env."
    if status == 402:
        return "Kredit OpenRouter tidak cukup (HTTP 402)."
    if status in (400, 404):
        return f"Model '{cfg.gemini_model}' ditolak (HTTP {status}). Periksa GEMINI_MODEL di .env."
    return "Asisten AI tidak bisa dihubungi. " + FALLBACK_MESSAGE


class GeminiClient:
    """Plans actions with LLM function calling (OpenRouter or Google Gemini).

    The class keeps its historical name; the provider comes from LLM_PROVIDER and the
    model from GEMINI_MODEL.
    """

    def __init__(
        self,
        cfg: Config,
        audit: AuditLog,
        declarations: list[ToolDeclaration],
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        transport: Transport | None = None,
    ) -> None:
        self.cfg = cfg
        self.audit = audit
        self.declarations = declarations
        self._client = client  # google-genai client (google provider)
        self._transport = transport  # HTTP transport (openrouter provider)
        self._sleep = sleep

    @property
    def provider(self) -> str:
        """Resolved provider name: "openrouter" or "google"."""
        return self.cfg.llm_provider

    @property
    def available(self) -> bool:
        """True if requests are allowed and configured."""
        return not self.cfg.offline_mode and bool(self.cfg.llm_api_key and self.cfg.gemini_model)

    def unavailable_reason(self) -> str:
        """User-facing reason why the AI agent cannot be used."""
        if self.cfg.offline_mode:
            return "Mode offline aktif: perintah ini hanya bisa dijalankan dengan koneksi."
        if not self.cfg.llm_api_key:
            key = "OPENROUTER_API_KEY" if self.provider == "openrouter" else "GEMINI_API_KEY"
            return f"{key} belum diatur di .env."
        if not self.cfg.gemini_model:
            return "GEMINI_MODEL belum diatur di .env."
        return ""

    # ----------------------------------------------------------------- google
    def _get_client(self) -> Any:
        if self.cfg.offline_mode:  # defence in depth: never construct a client offline
            raise OfflineModeError("Mode offline aktif")
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self.cfg.gemini_api_key,
                http_options=types.HttpOptions(timeout=int(self.cfg.gemini_timeout_s * 1000)),
            )
        return self._client

    def _config(self) -> Any:
        from google.genai import types

        return types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=gemini_tools(self.declarations),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.0,
        )

    def _contents(self, text: str, audio_wav: bytes | None) -> Any:
        if audio_wav is None:
            return text
        from google.genai import types

        return [
            types.Part.from_text(text=f"Transkripsi lokal: {text}"),
            types.Part.from_bytes(data=audio_wav, mime_type="audio/wav"),
        ]

    def _request_google(self, text: str, audio_wav: bytes | None) -> GeminiPlan:
        response = self._get_client().models.generate_content(
            model=self.cfg.gemini_model,
            contents=self._contents(text, audio_wav),
            config=self._config(),
        )
        return self._parse(response)

    # ------------------------------------------------------------- openrouter
    def _openrouter_body(self, text: str) -> dict[str, Any]:
        return {
            "model": self.cfg.gemini_model,
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": text},
            ],
            "tools": openai_tools(self.declarations),
            "tool_choice": "auto",
            "temperature": 0,
        }

    def _request_openrouter(self, text: str) -> GeminiPlan:
        if self.cfg.offline_mode:  # defence in depth
            raise OfflineModeError("Mode offline aktif")
        transport = self._transport or urllib_transport
        headers = {
            "Authorization": f"Bearer {self.cfg.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        body = json.dumps(self._openrouter_body(text)).encode("utf-8")
        url = f"{self.cfg.openrouter_base_url}/chat/completions"
        status, raw = transport(url, headers, body, self.cfg.gemini_timeout_s)
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            data = {}
        error = data.get("error") if isinstance(data, dict) else None
        if status >= 400 or error:
            err = error if isinstance(error, dict) else {}
            code = err.get("code")
            code = code if isinstance(code, int) else (status if status >= 400 else 502)
            message = str(err.get("message") or raw[:300].decode("utf-8", "replace"))
            raise ProviderHTTPError(code, message)
        return self._parse_openai(data)

    @staticmethod
    def _parse_openai(data: dict[str, Any]) -> GeminiPlan:
        try:
            message = data["choices"][0]["message"] or {}
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderHTTPError(502, "respons tanpa 'choices'") from exc
        calls: list[tuple[str, dict[str, Any]]] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except (json.JSONDecodeError, TypeError, ValueError):
                args = None
            if not isinstance(args, dict):
                # Keep the call so the executor rejects and audits it (unknown argument).
                args = {"argumen_tidak_valid": str(raw_args)[:200]}
            calls.append((str(fn.get("name", "")), args))
        text = "" if calls else str(message.get("content") or "").strip()
        return GeminiPlan(calls=calls, text=text)

    # ------------------------------------------------------------------ plan
    def plan(self, text: str, audio_wav: bytes | None = None) -> GeminiPlan:
        """Ask the LLM for function calls. Raises OfflineModeError / GeminiError."""
        if self.cfg.offline_mode:
            raise OfflineModeError("Mode offline aktif")
        if not self.available:
            raise GeminiError(self.unavailable_reason())

        openrouter = self.provider == "openrouter"
        send_audio = self.cfg.send_audio and audio_wav is not None and not openrouter
        if self.cfg.send_audio and audio_wav is not None and openrouter:
            log.warning("GESTRA_SEND_AUDIO diabaikan untuk OpenRouter: hanya teks yang dikirim.")
        payload_audio = audio_wav if send_audio else None
        destination = "openrouter" if openrouter else "gemini"
        self.audit.record(
            "kirim_jaringan",
            tujuan=destination,
            model=self.cfg.gemini_model,
            teks=text,
            audio_byte=len(payload_audio) if payload_audio else 0,
            konteks=None,
        )

        attempts = 1 + self.cfg.gemini_max_retries
        last_exc: BaseException | None = None
        for attempt in range(attempts):
            try:
                if openrouter:
                    return self._request_openrouter(text)
                return self._request_google(text, payload_audio)
            except OfflineModeError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                retry = attempt + 1 < attempts and _is_retriable(exc)
                log.warning(
                    "%s gagal (percobaan %d/%d): %s%s",
                    destination,
                    attempt + 1,
                    attempts,
                    describe_error(exc, self.cfg.llm_api_key),
                    f"; coba lagi dalam {0.5 * (2**attempt):.1f} s" if retry else "",
                )
                if not retry:
                    break
                self._sleep(0.5 * (2**attempt))
        self.audit.record(
            "jaringan_gagal",
            tujuan=destination,
            error=type(last_exc).__name__,
            status=_status_of(last_exc) if last_exc else None,
        )
        raise GeminiError(_user_message(last_exc, self.cfg)) from last_exc

    @staticmethod
    def _parse(response: Any) -> GeminiPlan:
        calls = []
        for fc in getattr(response, "function_calls", None) or []:
            args = dict(fc.args or {})
            calls.append((str(fc.name), args))
        text = ""
        if not calls:
            try:
                text = (response.text or "").strip()
            except (ValueError, AttributeError):
                text = ""
        return GeminiPlan(calls=calls, text=text)
