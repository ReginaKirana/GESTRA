"""Push-to-talk audio capture + local speech-to-text (faster-whisper, CPU int8).

Privacy: audio lives only in memory (numpy arrays). Nothing is written to disk; the
model is loaded from `models/stt/` with `local_files_only=True` and HF Hub offline mode,
so transcription never touches the network.
"""

from __future__ import annotations

import io
import logging
import os
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download models at runtime

log = logging.getLogger(__name__)

# macOS virtual key codes for keys usable as a global push-to-talk key.
KEYCODES: dict[str, int] = {
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100,
    "f9": 101, "f10": 109, "f11": 103, "f12": 111, "f13": 105, "f14": 107, "f15": 113,
    "f16": 106, "f17": 64, "f18": 79, "f19": 80, "f20": 90,
    "home": 115, "end": 119, "pageup": 116, "pagedown": 121, "help": 114,
}  # fmt: skip


class MicrophoneError(RuntimeError):
    """The microphone could not be opened."""


class SttUnavailableError(RuntimeError):
    """The local STT model is missing or could not be loaded."""


def keycode_for(name: str) -> int:
    """Virtual key code for a key name from GESTRA_PTT_KEY (e.g. 'f13')."""
    try:
        return KEYCODES[name.strip().lower()]
    except KeyError as exc:
        raise ValueError(
            f"GESTRA_PTT_KEY '{name}' tidak didukung. Pilihan: {', '.join(KEYCODES)}"
        ) from exc


# ----------------------------------------------------------------- hotkey
class GlobalHotkey:
    """Listen-only Quartz event tap for one key (needs the Input Monitoring permission)."""

    def __init__(
        self, key: str, on_press: Callable[[], None], on_release: Callable[[], None]
    ) -> None:
        self.keycode = keycode_for(key)
        self.key = key
        self.on_press = on_press
        self.on_release = on_release
        self._thread: threading.Thread | None = None
        self._loop: Any = None
        self._down = False

    def start(self, timeout_s: float = 2.0) -> bool:
        """Start listening; False if the tap could not be created (no permission)."""
        ready = threading.Event()
        result: dict[str, bool] = {"ok": False}
        self._thread = threading.Thread(
            target=self._run, args=(ready, result), name="gestra-ptt", daemon=True
        )
        self._thread.start()
        ready.wait(timeout_s)
        return result["ok"]

    def _run(self, ready: threading.Event, result: dict[str, bool]) -> None:
        try:
            import Quartz

            mask = Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown) | Quartz.CGEventMaskBit(
                Quartz.kCGEventKeyUp
            )
            tap_holder: dict[str, Any] = {}

            def callback(proxy: Any, etype: int, event: Any, refcon: Any) -> Any:
                if etype in (
                    Quartz.kCGEventTapDisabledByTimeout,
                    Quartz.kCGEventTapDisabledByUserInput,
                ):
                    Quartz.CGEventTapEnable(tap_holder["tap"], True)
                    return event
                code = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
                if code == self.keycode:
                    if etype == Quartz.kCGEventKeyDown and not self._down:
                        self._down = True
                        self._safe(self.on_press)
                    elif etype == Quartz.kCGEventKeyUp and self._down:
                        self._down = False
                        self._safe(self.on_release)
                return event

            tap = Quartz.CGEventTapCreate(
                Quartz.kCGSessionEventTap,
                Quartz.kCGHeadInsertEventTap,
                Quartz.kCGEventTapOptionListenOnly,
                mask,
                callback,
                None,
            )
            if tap is None:
                ready.set()
                return
            tap_holder["tap"] = tap
            source = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
            self._loop = Quartz.CFRunLoopGetCurrent()
            Quartz.CFRunLoopAddSource(self._loop, source, Quartz.kCFRunLoopCommonModes)
            Quartz.CGEventTapEnable(tap, True)
            result["ok"] = True
            ready.set()
            Quartz.CFRunLoopRun()
        except Exception as exc:  # noqa: BLE001
            log.warning("Hotkey global tidak tersedia: %s", exc)
            ready.set()

    @staticmethod
    def _safe(fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception:  # noqa: BLE001
            log.exception("Handler push-to-talk gagal")

    def stop(self) -> None:
        """Stop the event tap run loop."""
        if self._loop is not None:
            import Quartz

            Quartz.CFRunLoopStop(self._loop)
            self._loop = None


# --------------------------------------------------------------- recorder
StreamFactory = Callable[..., Any]


def _sounddevice_stream(**kwargs: Any) -> Any:
    import sounddevice as sd

    return sd.InputStream(**kwargs)


class AudioRecorder:
    """Records mono float32 audio into memory between start() and stop()."""

    def __init__(
        self,
        sample_rate: int,
        max_seconds: float,
        stream_factory: StreamFactory = _sounddevice_stream,
        energy_threshold: float = 0.01,
        suppress: Callable[[], bool] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        # While this returns True (GESTRA's own TTS is playing) audio is dropped, so the
        # speaker output never reaches the VAD or STT (no feedback loop).
        self.suppress = suppress
        self.energy_threshold = energy_threshold
        self._voiced = 0  # samples in blocks louder than the threshold
        self._trailing_silence = 0  # samples since the last loud block
        self.max_samples = int(sample_rate * max_seconds)
        self._factory = stream_factory
        self._stream: Any = None
        self._chunks: list[np.ndarray] = []
        self._samples = 0
        self._lock = threading.Lock()
        self._started = 0.0
        self.level = 0.0

    @property
    def recording(self) -> bool:
        """True between start() and stop()."""
        return self._stream is not None

    @property
    def elapsed_s(self) -> float:
        """Seconds since recording started."""
        return time.monotonic() - self._started if self.recording else 0.0

    @property
    def full(self) -> bool:
        """True once the max duration is reached."""
        return self._samples >= self.max_samples

    @property
    def voiced_ms(self) -> float:
        """Milliseconds of audio above the VAD energy threshold so far."""
        return self._voiced * 1000.0 / self.sample_rate

    @property
    def trailing_silence_ms(self) -> float:
        """Milliseconds of quiet audio since the last loud block."""
        return self._trailing_silence * 1000.0 / self.sample_rate

    def _callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        if self.suppress is not None and self.suppress():
            self.level = 0.0
            return
        mono = np.asarray(indata, dtype=np.float32).reshape(-1)
        level = float(np.sqrt(np.mean(mono**2))) if mono.size else 0.0
        with self._lock:
            room = self.max_samples - self._samples
            if room > 0:
                chunk = mono[:room].copy()
                self._chunks.append(chunk)
                self._samples += chunk.size
                if level >= self.energy_threshold:
                    self._voiced += chunk.size
                    self._trailing_silence = 0
                else:
                    self._trailing_silence += chunk.size
        self.level = level

    def start(self) -> None:
        """Open the microphone and start buffering."""
        if self.recording:
            return
        with self._lock:
            self._chunks, self._samples = [], 0
            self._voiced = self._trailing_silence = 0
        try:
            stream = self._factory(
                samplerate=self.sample_rate, channels=1, dtype="float32", callback=self._callback
            )
            stream.start()
        except Exception as exc:  # noqa: BLE001
            raise MicrophoneError(
                "Mikrofon tidak bisa dibuka. Izinkan Mikrofon untuk aplikasi terminal di "
                "Pengaturan Sistem > Privasi & Keamanan > Mikrofon."
            ) from exc
        self._stream = stream
        self._started = time.monotonic()

    def stop(self) -> np.ndarray:
        """Stop recording and return the audio (the internal buffer is cleared)."""
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001
                log.exception("Gagal menutup stream mikrofon")
        with self._lock:
            audio = np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)
            self._chunks, self._samples = [], 0
            self._voiced = self._trailing_silence = 0
        self.level = 0.0
        return audio


# --------------------------------------------------------------------- VAD
class EnergyVAD:
    """Simple frame-energy voice activity detector (pure numpy, in memory).

    Runs before Whisper: clips without speech are dropped (Whisper tends to hallucinate
    phrases such as "Terima kasih." on silence) and leading/trailing silence is trimmed,
    which also shortens transcription time. Silero VAD inside faster-whisper still runs
    afterwards as a second filter.
    """

    def __init__(
        self,
        sample_rate: int,
        energy_threshold: float,
        min_speech_ms: float,
        frame_ms: float = 30.0,
        pad_ms: float = 200.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.energy_threshold = energy_threshold
        self.min_speech_ms = min_speech_ms
        self.frame = max(1, int(sample_rate * frame_ms / 1000.0))
        self.pad = int(sample_rate * pad_ms / 1000.0)

    def voiced_frames(self, audio: np.ndarray) -> np.ndarray:
        """Boolean mask: which `frame_ms` frames are louder than the threshold."""
        n = audio.size // self.frame
        if n == 0:
            return np.zeros(0, dtype=bool)
        frames = audio[: n * self.frame].astype(np.float32).reshape(n, self.frame)
        rms = np.sqrt(np.mean(frames**2, axis=1))
        return rms >= self.energy_threshold

    def speech_ms(self, audio: np.ndarray) -> float:
        """Total milliseconds of voiced frames."""
        return float(self.voiced_frames(audio).sum()) * self.frame * 1000.0 / self.sample_rate

    def trim(self, audio: np.ndarray) -> np.ndarray | None:
        """Audio from first to last voiced frame (+ padding), or None if no speech."""
        mask = self.voiced_frames(audio)
        voiced = np.flatnonzero(mask)
        if voiced.size == 0 or self.speech_ms(audio) < self.min_speech_ms:
            return None
        start = max(0, int(voiced[0]) * self.frame - self.pad)
        end = min(audio.size, (int(voiced[-1]) + 1) * self.frame + self.pad)
        return audio[start:end]


def encode_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    """Encode float32 mono audio as 16-bit WAV bytes in memory (for GESTRA_SEND_AUDIO)."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()


# --------------------------------------------------------------------- STT
@dataclass(frozen=True, slots=True)
class Transcript:
    """Result of transcribing one push-to-talk clip."""

    text: str
    audio_s: float
    latency_ms: float


class LocalSTT:
    """faster-whisper on CPU (int8) with Silero VAD; loads only local model files."""

    def __init__(
        self,
        model_path: Path,
        language: str = "id",
        compute_type: str = "int8",
        beam_size: int = 1,
        sample_rate: int = 16000,
        prompt: str | None = None,
    ) -> None:
        if not (model_path / "model.bin").is_file():
            raise SttUnavailableError(
                f"Model STT tidak ditemukan di {model_path}. "
                "Jalankan ./scripts/download_models.sh terlebih dahulu."
            )
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise SttUnavailableError("Paket faster-whisper belum terpasang") from exc
        self._model = WhisperModel(
            str(model_path), device="cpu", compute_type=compute_type, local_files_only=True
        )
        self.language = language
        self.beam_size = beam_size
        self.sample_rate = sample_rate
        self.prompt = prompt  # vocabulary hint, e.g. command words

    def transcribe(self, audio: np.ndarray) -> Transcript:
        """Transcribe 16 kHz mono float32 audio held in memory."""
        start = time.perf_counter()
        audio_s = audio.size / self.sample_rate
        if audio.size < self.sample_rate * 0.2:
            return Transcript("", audio_s, 0.0)
        segments, _info = self._model.transcribe(
            audio.astype(np.float32),
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=True,
            condition_on_previous_text=False,
            without_timestamps=True,
            initial_prompt=self.prompt,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return Transcript(text, audio_s, (time.perf_counter() - start) * 1000.0)
