"""VoiceAssistant + VAD: auto-stop in toggle mode, silent clips never reach STT."""

from __future__ import annotations

import time

import numpy as np

from agent.offline_matcher import OfflineMatcher
from agent.router import Router
from agent.stt import AudioRecorder, EnergyVAD, Transcript
from core.assistant import VoiceAssistant
from core.events import VoiceState
from tests.conftest import make_executor
from tests.unit.test_stt import FakeStream

SR = 16000


class FakeSTT:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def transcribe(self, audio: np.ndarray) -> Transcript:
        self.calls.append(audio.size)
        return Transcript("", audio.size / SR, 1.0)


def _assistant(ctx, audit, stt: FakeSTT | None = None):
    streams: list[FakeStream] = []

    def factory(**kwargs):
        s = FakeStream(**kwargs)
        streams.append(s)
        return s

    executor, gate = make_executor(ctx, audit)
    assistant = VoiceAssistant(
        router=Router(OfflineMatcher(), None, 0.85, True),
        executor=executor,
        gate=gate,
        recorder=AudioRecorder(SR, 10.0, factory, energy_threshold=0.01),
        stt_loader=(lambda: stt) if stt is not None else None,
        vad=EnergyVAD(SR, 0.01, 200),
        auto_stop_silence_ms=800,
    )
    return assistant, streams


def _wait(cond, timeout: float = 2.0) -> bool:
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.005)
    return cond()


def test_toggle_recording_auto_stops_after_speech_then_silence(ctx, audit) -> None:
    assistant, streams = _assistant(ctx, audit)
    assistant._stt = FakeSTT()  # mark STT ready without starting threads
    assistant.toggle_recording()
    assert assistant.recorder.recording
    streams[0].feed(0.5, value=0.2)
    streams[0].feed(0.5, value=0.0)
    assistant.poll()
    assert assistant.recorder.recording  # 500 ms silence < 800 ms
    streams[0].feed(0.4, value=0.0)
    assistant.poll()
    assert not assistant.recorder.recording
    assert assistant._audio_q.qsize() == 1


def test_toggle_recording_waits_while_user_has_not_spoken(ctx, audit) -> None:
    assistant, streams = _assistant(ctx, audit)
    assistant._stt = FakeSTT()
    assistant.toggle_recording()
    streams[0].feed(2.0, value=0.0)
    assistant.poll()
    assert assistant.recorder.recording  # silence only: keep listening until max duration


def test_held_push_to_talk_never_auto_stops(ctx, audit) -> None:
    assistant, streams = _assistant(ctx, audit)
    assistant._stt = FakeSTT()
    assistant.start_recording()  # global hotkey path: stops on key release
    streams[0].feed(0.5, value=0.2)
    streams[0].feed(2.0, value=0.0)
    assistant.poll()
    assert assistant.recorder.recording
    assistant.stop_recording()


def test_silent_clip_is_not_transcribed(ctx, audit) -> None:
    stt = FakeSTT()
    assistant, streams = _assistant(ctx, audit, stt)
    assistant.start()
    try:
        assert _wait(lambda: assistant.ready)
        assistant.start_recording()
        streams[0].feed(1.0, value=0.001)
        assistant.stop_recording()
        assert _wait(lambda: "Tidak ada suara" in assistant.status().message)
        assert stt.calls == []
        assert assistant.status().state is VoiceState.IDLE
    finally:
        assistant.stop()


def test_speech_is_trimmed_before_transcription(ctx, audit) -> None:
    stt = FakeSTT()
    assistant, streams = _assistant(ctx, audit, stt)
    assistant.start()
    try:
        assert _wait(lambda: assistant.ready)
        assistant.start_recording()
        streams[0].feed(1.0, value=0.0)
        streams[0].feed(0.5, value=0.2)
        streams[0].feed(1.0, value=0.0)
        assistant.stop_recording()
        assert _wait(lambda: bool(stt.calls))
        assert stt.calls[0] < 1.0 * SR  # 2.5 s clip trimmed to ~0.9 s
    finally:
        assistant.stop()
