"""executor.tts (subprocess mocked) and its wiring: queue, fallback, barge-in, mic mute."""

from __future__ import annotations

import subprocess
import threading
import time

import numpy as np
import pytest

from agent.offline_matcher import OfflineMatcher
from agent.router import Router
from agent.stt import AudioRecorder
from core.assistant import GATE_PROMPT, VoiceAssistant
from core.events import ActionStatus, CommandIntent
from executor.tts import Speaker, parse_voices, short_speech
from tests.conftest import make_executor
from tests.unit.test_stt import FakeStream

VOICES = """Alice               it_IT    # Ciao! Mi chiamo Alice.
Bad News            en_US    # The light you see at the end of the tunnel.
Damayanti           id_ID    # Halo! Nama saya Damayanti.
Samantha            en_US    # Hello! My name is Samantha.
"""


class FakeProc:
    def __init__(self, argv: list[str], hold: bool) -> None:
        self.argv = argv
        self.done = threading.Event()
        self.terminated = False
        if not hold:
            self.done.set()

    def wait(self) -> int:
        self.done.wait(5)
        return 0

    def terminate(self) -> None:
        self.terminated = True
        self.done.set()


class FakeSay:
    """Stands in for subprocess.Popen / subprocess.run of `say`."""

    def __init__(self, voices: str = VOICES, hold: bool = False) -> None:
        self.voices = voices
        self.hold = hold
        self.procs: list[FakeProc] = []
        self.started = threading.Event()

    def popen(self, argv: list[str]) -> FakeProc:
        proc = FakeProc(argv, self.hold)
        self.procs.append(proc)
        self.started.set()
        return proc

    def run(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        assert argv == ["say", "-v", "?"]
        return subprocess.CompletedProcess(argv, 0, self.voices, "")


def _wait(cond, timeout: float = 2.0) -> bool:
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.002)
    return cond()


def _speaker(fake: FakeSay, **kw) -> Speaker:
    kw.setdefault("tail_s", 0.0)
    return Speaker(True, "Damayanti", 185, popen=fake.popen, run=fake.run, **kw)


# ------------------------------------------------------------------ pure
def test_parse_voices_handles_names_with_spaces() -> None:
    assert parse_voices(VOICES) == {"alice", "bad news", "damayanti", "samantha"}


@pytest.mark.parametrize(
    ("text", "cut", "expected"),
    [
        ("Membuka Safari", True, "Membuka Safari"),
        ("Tangkapan layar disimpan: Desktop/GESTRA-1.png", True, "Tangkapan layar disimpan"),
        ("3 file di Downloads: a.tmp, b.tmp", True, "3 file di Downloads"),
        ("Mencari: resep rendang", True, "Mencari: resep rendang"),
        ("2 file dipindahkan ke Trash (pulihkan lewat Finder)", False,
         "2 file dipindahkan ke Trash"),
        ("Pintasan new_tab", True, "Pintasan new tab"),
        ("  ", False, ""),
    ],
)  # fmt: skip
def test_short_speech(text: str, cut: bool, expected: str) -> None:
    assert short_speech(text, cut) == expected


# --------------------------------------------------------------- speaker
def test_speaks_with_damayanti_without_shell(block_network) -> None:
    fake = FakeSay()
    sp = _speaker(fake)
    sp.say("Membuka Safari")
    assert _wait(lambda: fake.procs and not sp.is_speaking)
    assert fake.procs[0].argv == ["say", "-v", "Damayanti", "-r", "185", "--", "Membuka Safari"]
    sp.close()
    assert block_network == []  # TTS is local only


def test_falls_back_to_system_voice_when_damayanti_missing() -> None:
    fake = FakeSay(voices="Samantha            en_US    # Hello!\n")
    sp = _speaker(fake)
    sp.say("Halo")
    assert _wait(lambda: bool(fake.procs))
    assert fake.procs[0].argv == ["say", "-r", "185", "--", "Halo"]
    sp.close()


def test_option_like_text_is_never_parsed_as_option() -> None:
    fake = FakeSay()
    sp = _speaker(fake)
    sp.say("-o /tmp/x halo")
    assert _wait(lambda: bool(fake.procs))
    argv = fake.procs[0].argv
    assert argv[-2:] == ["--", "-o /tmp/x halo"]
    sp.close()


def test_missing_say_binary_disables_tts() -> None:
    def no_say(argv):
        raise FileNotFoundError("say")

    fake = FakeSay()
    sp = Speaker(True, popen=fake.popen, run=no_say, tail_s=0)
    sp.say("Halo")
    assert _wait(lambda: not sp.enabled)
    assert fake.procs == []
    sp.close()


def test_disabled_does_nothing() -> None:
    fake = FakeSay()
    sp = Speaker(False, popen=fake.popen, run=fake.run)
    sp.say("Halo")
    assert not sp.is_speaking and sp._thread is None and fake.procs == []


def test_say_is_non_blocking_and_queue_is_sequential() -> None:
    fake = FakeSay(hold=True)
    sp = _speaker(fake)
    t0 = time.perf_counter()
    sp.say("satu")
    sp.say("dua")
    assert time.perf_counter() - t0 < 0.05  # never blocks the camera loop
    assert _wait(lambda: len(fake.procs) == 1)
    time.sleep(0.05)
    assert len(fake.procs) == 1 and sp.is_speaking  # "dua" waits: no overlap
    fake.procs[0].done.set()
    assert _wait(lambda: len(fake.procs) == 2)
    assert fake.procs[1].argv[-1] == "dua"
    fake.procs[1].done.set()
    assert _wait(lambda: not sp.is_speaking)
    sp.close()


def test_backlog_drops_oldest() -> None:
    fake = FakeSay(hold=True)
    sp = _speaker(fake, max_pending=2)
    sp.say("pertama")
    assert _wait(lambda: len(fake.procs) == 1)
    for word in ("a", "b", "c"):
        sp.say(word)
    assert list(sp._queue) == ["b", "c"]
    sp.close()


def test_stop_kills_current_and_clears_queue() -> None:
    fake = FakeSay(hold=True)
    sp = _speaker(fake, tail_s=5.0)
    sp.say("kalimat panjang")
    sp.say("berikutnya")
    assert _wait(lambda: bool(fake.procs))
    sp.stop()
    assert fake.procs[0].terminated
    assert _wait(lambda: not sp.is_speaking)  # no echo tail after barge-in
    time.sleep(0.05)
    assert len(fake.procs) == 1  # queued text was dropped
    sp.close()


def test_echo_tail_after_natural_end() -> None:
    now = [100.0]
    fake = FakeSay()
    sp = _speaker(fake, tail_s=0.25, clock=lambda: now[0])
    sp.say("Halo")
    assert _wait(lambda: fake.procs and not sp._playing)
    assert sp.is_speaking  # still within the echo tail
    now[0] += 0.3
    assert not sp.is_speaking
    sp.close()


# -------------------------------------------------------- mic suppression
def test_recorder_drops_audio_while_gestra_speaks() -> None:
    speaking = [False]
    streams: list[FakeStream] = []

    def factory(**kw):
        streams.append(FakeStream(**kw))
        return streams[-1]

    rec = AudioRecorder(16000, 5.0, factory, energy_threshold=0.01, suppress=lambda: speaking[0])
    rec.start()
    speaking[0] = True
    streams[0].feed(0.5, value=0.3)  # GESTRA's own voice through the speakers
    assert rec.voiced_ms == 0 and rec.level == 0.0
    speaking[0] = False
    streams[0].feed(0.2, value=0.3)  # the user
    audio = rec.stop()
    assert audio.size == 3200 and np.allclose(audio, 0.3)


# ------------------------------------------------------- assistant wiring
class FakeSpeaker:
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stops = 0
        self.is_speaking = False

    def say(self, text: str, cut_detail: bool = False) -> None:
        self.spoken.append(short_speech(text, cut_detail))

    def stop(self) -> None:
        self.stops += 1

    def close(self) -> None:
        pass


def _assistant(ctx, audit, timeout_s: float = 0.2, recorder=None):
    executor, gate = make_executor(ctx, audit, timeout_s=timeout_s)
    speaker = FakeSpeaker()
    assistant = VoiceAssistant(
        router=Router(OfflineMatcher(), None, 0.85, True),
        executor=executor,
        gate=gate,
        recorder=recorder,
        stt_loader=None,
        speaker=speaker,  # type: ignore[arg-type]
    )
    return assistant, speaker


def test_speaks_result_of_executed_command(ctx, audit) -> None:
    assistant, speaker = _assistant(ctx, audit)
    assistant.process(CommandIntent("buka safari"))
    assert speaker.spoken == ["Membuka Safari"]


def test_speaks_gate_prompt_then_cancellation(ctx, audit, home, fake_trash) -> None:
    (home / "Downloads" / "a.tmp").write_text("x")
    assistant, speaker = _assistant(ctx, audit)
    assistant.process(CommandIntent("aktifkan jangan ganggu"))
    assert speaker.spoken[0] == GATE_PROMPT == "Butuh konfirmasi, katakan ya atau batal."
    assert "dibatalkan" in speaker.spoken[-1]
    assert assistant.status().steps[0].status is ActionStatus.CANCELLED


def test_speaks_when_command_not_understood(ctx, audit) -> None:
    assistant, speaker = _assistant(ctx, audit)
    assistant.process(CommandIntent("tolong pesankan tiket pesawat ke bali"))
    assert speaker.spoken and "offline" in speaker.spoken[0].lower()


def test_unclear_gate_answer_is_prompted_by_voice(ctx, audit) -> None:
    assistant, speaker = _assistant(ctx, audit, timeout_s=3)
    t = threading.Thread(target=lambda: assistant.process(CommandIntent("mode senyap")))
    t.start()
    assert _wait(lambda: assistant.has_pending())
    assistant.handle_transcript("hmm mungkin", None)
    assert speaker.spoken[-1] == "Katakan ya atau batal."
    assistant.handle_transcript("batal", None)
    t.join()


def test_push_to_talk_interrupts_speech_and_mutes_feedback(ctx, audit) -> None:
    streams: list[FakeStream] = []

    def factory(**kw):
        streams.append(FakeStream(**kw))
        return streams[-1]

    rec = AudioRecorder(16000, 5.0, factory)
    assistant, speaker = _assistant(ctx, audit, recorder=rec)
    assistant._stt = object()  # type: ignore[assignment]  # mark STT ready
    assistant.start_recording()
    assert speaker.stops == 1  # barge-in
    assistant.say("Membuka Safari")
    assert speaker.spoken == []  # never talks over the user
    rec.stop()
