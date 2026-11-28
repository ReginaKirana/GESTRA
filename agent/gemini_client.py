"""Gemini function-calling client (google-genai) with timeout, retry, and offline guard.

Privacy: by default only the transcribed TEXT is sent. Audio is attached only when
`GESTRA_SEND_AUDIO=true`. Every network send is written to the local audit log first.
In offline mode no client is ever created and no request is made.
"""

from __future__ import annotations

import importlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agent.tools import ToolDeclaration, gemini_tools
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


class OfflineModeError(RuntimeError):
    """Raised when a network call is attempted while GESTRA_OFFLINE_MODE=true."""


class GeminiError(RuntimeError):
    """Gemini request failed after retries (message is user-facing Indonesian)."""


@dataclass(frozen=True, slots=True)
class GeminiPlan:
    """Function calls (in order) and/or a text reply returned by the model."""

    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    text: str = ""


def _is_retriable(exc: BaseException) -> bool:
    try:
        from google.genai import errors
    except ImportError:  # pragma: no cover
        errors = None  # type: ignore[assignment]
    if errors is not None:
        if isinstance(exc, errors.ServerError):
            return True
        if isinstance(exc, errors.ClientError):
            return getattr(exc, "code", None) in (408, 429)
    # google-genai uses `httpx` or its drop-in fork `httpx2`, depending on the version.
    for transport in _transport_modules():
        if isinstance(exc, transport.TimeoutException | transport.TransportError):
            return True
    return isinstance(exc, TimeoutError | ConnectionError)


def _transport_modules() -> list[Any]:
    """HTTP transport modules that google-genai may use (whichever are installed)."""
    modules = []
    for name in ("httpx", "httpx2"):
        try:
            modules.append(importlib.import_module(name))
        except ImportError:
            continue
    return modules


class GeminiClient:
    """Plans actions with Gemini function calling. The model name comes from GEMINI_MODEL."""

    def __init__(
        self,
        cfg: Config,
        audit: AuditLog,
        declarations: list[ToolDeclaration],
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cfg = cfg
        self.audit = audit
        self.declarations = declarations
        self._client = client
        self._sleep = sleep

    @property
    def available(self) -> bool:
        """True if requests are allowed and configured."""
        return not self.cfg.offline_mode and bool(self.cfg.gemini_api_key and self.cfg.gemini_model)

    def unavailable_reason(self) -> str:
        """User-facing reason why Gemini cannot be used."""
        if self.cfg.offline_mode:
            return "Mode offline aktif: perintah ini hanya bisa dijalankan dengan koneksi."
        if not self.cfg.gemini_api_key:
            return "GEMINI_API_KEY belum diatur di .env."
        if not self.cfg.gemini_model:
            return "GEMINI_MODEL belum diatur di .env."
        return ""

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

    def plan(self, text: str, audio_wav: bytes | None = None) -> GeminiPlan:
        """Ask Gemini for function calls. Raises OfflineModeError / GeminiError."""
        if self.cfg.offline_mode:
            raise OfflineModeError("Mode offline aktif")
        if not self.available:
            raise GeminiError(self.unavailable_reason())

        send_audio = self.cfg.send_audio and audio_wav is not None
        payload_audio = audio_wav if send_audio else None
        self.audit.record(
            "kirim_jaringan",
            tujuan="gemini",
            model=self.cfg.gemini_model,
            teks=text,
            audio_byte=len(payload_audio) if payload_audio else 0,
            konteks=None,
        )

        client = self._get_client()
        attempts = 1 + self.cfg.gemini_max_retries
        last_exc: BaseException | None = None
        for attempt in range(attempts):
            try:
                response = client.models.generate_content(
                    model=self.cfg.gemini_model,
                    contents=self._contents(text, payload_audio),
                    config=self._config(),
                )
                return self._parse(response)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt + 1 >= attempts or not _is_retriable(exc):
                    break
                delay = 0.5 * (2**attempt)
                log.warning("Gemini gagal (%s), coba lagi dalam %.1f s", type(exc).__name__, delay)
                self._sleep(delay)
        log.error("Gemini gagal: %s", last_exc)
        self.audit.record("jaringan_gagal", tujuan="gemini", error=type(last_exc).__name__)
        raise GeminiError("Asisten AI tidak bisa dihubungi. " + FALLBACK_MESSAGE) from last_exc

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
