"""Unit tests for agent.stt (no microphone, no model download)."""

import builtins
import io
import wave
from pathlib import Path

import numpy as np
import pytest

from agent.stt import AudioRecorder, LocalSTT, SttUnavailableError, encode_wav, keycode_for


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
