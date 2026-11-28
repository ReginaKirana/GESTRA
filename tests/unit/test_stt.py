"""Unit tests for agent.stt (no microphone, no model download)."""

import builtins
import io
import wave
from pathlib import Path

import numpy as np
import pytest

from agent.stt import (
    AudioRecorder,
    EnergyVAD,
    LocalSTT,
    SttUnavailableError,
    encode_wav,
    keycode_for,
)


class FakeStream:
    def __init__(self, callback, **kwargs) -> None:
        self.callback = callback
        self.kwargs = kwargs
        self.started = self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def feed(self, seconds: float, value: float = 0.1) -> None:
        n = int(self.kwargs["samplerate"] * seconds)
        self.callback(np.full((n, 1), value, np.float32), n, None, None)


@pytest.fixture()
def recorder():
    streams = []

    def factory(**kwargs):
        s = FakeStream(**kwargs)
        streams.append(s)
        return s

    return AudioRecorder(16000, max_seconds=1.0, stream_factory=factory), streams


def test_keycodes() -> None:
    assert keycode_for("F13") == 105
    with pytest.raises(ValueError, match="GESTRA_PTT_KEY"):
        keycode_for("hyper")


def test_recorder_buffers_in_memory_and_clears(recorder) -> None:
    rec, streams = recorder
    rec.start()
    assert rec.recording and streams[0].kwargs["channels"] == 1
    streams[0].feed(0.5)
    audio = rec.stop()
    assert audio.dtype == np.float32 and audio.size == 8000
    assert streams[0].closed and not rec.recording
    assert rec.stop().size == 0  # buffer cleared


def test_recorder_caps_duration(recorder) -> None:
    rec, streams = recorder
    rec.start()
    streams[0].feed(0.8)
    streams[0].feed(0.8)
    assert rec.full
    assert rec.stop().size == 16000


def test_audio_never_written_to_disk(recorder, monkeypatch: pytest.MonkeyPatch) -> None:
    real_open = builtins.open
    writes = []

    def guarded_open(file, mode="r", *args, **kwargs):
        if any(c in mode for c in "wax+"):
            writes.append(str(file))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    rec, streams = recorder
    rec.start()
    streams[0].feed(0.3)
    audio = rec.stop()
    encode_wav(audio, 16000)
    assert writes == []


def test_encode_wav_roundtrip() -> None:
    audio = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    data = encode_wav(audio, 16000)
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (16000, 1, 1600)


def test_missing_model_gives_friendly_error(tmp_path: Path) -> None:
    with pytest.raises(SttUnavailableError, match="download_models"):
        LocalSTT(tmp_path / "nope")


# --------------------------------------------------------------------- VAD
SR = 16000


def _clip(*parts: tuple[float, float]) -> np.ndarray:
    """Concatenate (seconds, amplitude) segments of a 220 Hz tone (0 = silence)."""
    out = []
    for seconds, amp in parts:
        t = np.arange(int(SR * seconds)) / SR
        out.append((amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
    return np.concatenate(out)


def _vad(min_speech_ms: float = 200) -> EnergyVAD:
    return EnergyVAD(SR, energy_threshold=0.01, min_speech_ms=min_speech_ms, pad_ms=100)


def test_vad_rejects_silence_and_low_noise() -> None:
    vad = _vad()
    assert vad.trim(np.zeros(SR, np.float32)) is None
    assert vad.trim(_clip((1.0, 0.005))) is None  # room noise below threshold
    assert vad.trim(np.zeros(10, np.float32)) is None  # shorter than one frame


def test_vad_rejects_clicks_shorter_than_min_speech() -> None:
    assert _vad(min_speech_ms=200).trim(_clip((0.5, 0), (0.1, 0.2), (0.5, 0))) is None


def test_vad_trims_leading_and_trailing_silence() -> None:
    audio = _clip((1.0, 0), (0.6, 0.2), (1.0, 0))
    trimmed = _vad().trim(audio)
    assert trimmed is not None
    # 0.6 s speech + 2 x 0.1 s padding, frame-rounded
    assert 0.7 * SR <= trimmed.size <= 0.9 * SR
    assert _vad().speech_ms(audio) == pytest.approx(600, abs=40)


def test_recorder_tracks_voice_and_trailing_silence(recorder) -> None:
    rec, streams = recorder
    rec.start()
    streams[0].feed(0.3, value=0.2)
    assert rec.voiced_ms == pytest.approx(300) and rec.trailing_silence_ms == 0
    streams[0].feed(0.4, value=0.0)
    assert rec.trailing_silence_ms == pytest.approx(400)
    rec.stop()
    assert rec.voiced_ms == 0 and rec.trailing_silence_ms == 0
