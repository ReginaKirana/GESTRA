"""Local spoken feedback with the macOS `say` command (no network, no API cost).

- Non-blocking: `say()` only enqueues text; one worker thread speaks the queue in order,
  so utterances never overlap and the camera loop never waits.
- Voice: `GESTRA_TTS_VOICE` (default Damayanti, Indonesian). `say -v <missing>` still
  exits 0, so installed voices are listed once (`say -v ?`) and, if the voice is missing,
  the system default voice is used.
- `is_speaking` is True while text is queued, playing, or for a short echo tail after
  playback. The microphone pipeline drops audio while it is True (no feedback loop).
- `stop()` (barge-in) clears the queue and kills the current utterance immediately.
- Text goes to `say` as one argv element after `--` (no shell, never parsed as options).
"""

from __future__ import annotations

import contextlib
import logging
import re
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

Popen = Callable[[list[str]], Any]  # -> process with wait() / terminate()
Run = Callable[[list[str]], "subprocess.CompletedProcess[str]"]

_VOICE_LINE = re.compile(r"^(.+?)\s{2,}[a-z]{2,3}_[A-Za-z0-9]+")
_PARENS = re.compile(r"\s*\([^)]*\)")


def _popen(argv: list[str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, timeout=5, check=False)


def parse_voices(listing: str) -> set[str]:
    """Voice names (lowercase) from `say -v ?` output."""
    names = set()
    for line in listing.splitlines():
        m = _VOICE_LINE.match(line.strip())
        if m:
            names.add(m.group(1).strip().lower())
    return names


def short_speech(text: str, cut_detail: bool = False, limit: int = 140) -> str:
    """Make a HUD message speakable: no parentheses/underscores, optional detail cut.

    With `cut_detail`, a list or path after ':' is dropped ("3 file di Downloads: a, b"
    -> "3 file di Downloads"), but short details are kept ("Mencari: resep rendang").
    """
    text = _PARENS.sub("", text).replace("_", " ").strip()
    if cut_detail and ":" in text:
        head, _, detail = text.partition(":")
        if "/" in detail or "," in detail or len(detail.strip()) > 40:
            text = head.strip()
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0]
    return text


class Speaker:
    """Queued, non-blocking text-to-speech via `say`."""

    def __init__(
        self,
        enabled: bool = True,
        voice: str = "Damayanti",
        rate: int = 185,
        popen: Popen = _popen,
        run: Run = _run,
        tail_s: float = 0.25,
        max_pending: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.enabled = enabled
        self.requested_voice = voice
        self.rate = rate
        self._popen = popen
        self._run = run
        self.tail_s = tail_s
        self.max_pending = max_pending
        self._clock = clock
        self._cond = threading.Condition()
        self._queue: deque[str] = deque()
        self._proc: Any = None
        self._playing = False
        self._generation = 0  # bumped by stop(): stale utterances are killed
        self._tail_until = 0.0
        self._running = False
        self._thread: threading.Thread | None = None
        self.voice: str | None = None  # resolved voice (None = system default)
        self._resolved = False

    @classmethod
    def from_config(cls, cfg: Any) -> Speaker:
        """Build from `Config` (GESTRA_TTS_ENABLED / _VOICE / _RATE)."""
        return cls(cfg.tts_enabled, cfg.tts_voice, cfg.tts_rate)

    # ------------------------------------------------------------ status
    @property
    def is_speaking(self) -> bool:
        """True while text is queued or playing, plus a short echo tail."""
        with self._cond:
            return bool(self._queue) or self._playing or self._clock() < self._tail_until

    # ------------------------------------------------------------ control
    def start(self) -> None:
        """Start the worker thread (also done lazily by `say`)."""
        with self._cond:
            if self._running or not self.enabled:
                return
            self._running = True
        self._thread = threading.Thread(target=self._worker, name="gestra-tts", daemon=True)
        self._thread.start()

    def say(self, text: str, cut_detail: bool = False) -> None:
        """Enqueue `text` (returns immediately). Oldest pending text is dropped if full."""
        if not self.enabled:
            return
        text = short_speech(text, cut_detail)
        if not text:
            return
        self.start()
        with self._cond:
            while len(self._queue) >= self.max_pending:
                self._queue.popleft()
            self._queue.append(text)
            self._cond.notify_all()

    def stop(self) -> None:
        """Barge-in: drop queued text and kill the current utterance now (no echo tail)."""
        with self._cond:
            self._queue.clear()
            self._generation += 1
            self._tail_until = 0.0
            proc = self._proc
        if proc is not None:
            self._terminate(proc)

    def close(self) -> None:
        """Stop speaking and end the worker thread."""
        with self._cond:
            self._running = False
            self._cond.notify_all()
        self.stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # ------------------------------------------------------------- worker
    def _resolve_voice(self) -> None:
        self._resolved = True
        try:
            listing = self._run(["say", "-v", "?"]).stdout or ""
        except FileNotFoundError:
            log.warning("Perintah 'say' tidak ditemukan: umpan balik suara dimatikan.")
            self.enabled = False
            return
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("Daftar suara TTS tidak bisa dibaca (%s): pakai suara default.", exc)
            return
        if self.requested_voice.lower() in parse_voices(listing):
            self.voice = self.requested_voice
        else:
            log.info(
                "Suara TTS '%s' tidak terpasang: pakai suara default sistem.", self.requested_voice
            )

    def argv(self, text: str) -> list[str]:
        """The `say` command line for `text` (no shell; text after `--`)."""
        cmd = ["say"]
        if self.voice:
            cmd += ["-v", self.voice]
        return [*cmd, "-r", str(self.rate), "--", text]

    def _worker(self) -> None:
        while True:
            with self._cond:
                while self._running and not self._queue:
                    self._cond.wait()
                if not self._running:
                    return
                text = self._queue.popleft()
                generation = self._generation
                self._playing = True
            try:
                if not self._resolved:
                    self._resolve_voice()
                if self.enabled:
                    self._speak(text, generation)
            except Exception:  # noqa: BLE001 - feedback must never crash the app
                log.exception("TTS gagal")
            finally:
                with self._cond:
                    self._playing = False
                    self._proc = None
                    if generation == self._generation:  # finished naturally: echo tail
                        self._tail_until = self._clock() + self.tail_s

    def _speak(self, text: str, generation: int) -> None:
        try:
            proc = self._popen(self.argv(text))
        except FileNotFoundError:
            log.warning("Perintah 'say' tidak ditemukan: umpan balik suara dimatikan.")
            self.enabled = False
            return
        with self._cond:
            self._proc = proc
            stale = generation != self._generation
        if stale:  # stop() happened between dequeue and launch
            self._terminate(proc)
        proc.wait()

    @staticmethod
    def _terminate(proc: Any) -> None:
        with contextlib.suppress(OSError, ProcessLookupError):
            proc.terminate()
