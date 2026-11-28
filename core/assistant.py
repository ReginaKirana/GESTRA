"""Voice assistant orchestration: push-to-talk -> local STT -> router -> executor (+ gate).

Threads:
- STT worker: transcribes clips. While the safety gate is waiting, an utterance is
  interpreted LOCALLY as yes/no and never routed (so it never reaches the LLM).
- Agent worker: routes intents and executes plans (may block at the gate).
The HUD reads a thread-safe `AssistantStatus` snapshot.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from agent.gemini_client import FALLBACK_MESSAGE
from agent.offline_matcher import interpret_confirmation
from agent.router import RoutePlan, Router
from agent.stt import AudioRecorder, EnergyVAD, LocalSTT, MicrophoneError, encode_wav
from core.events import ActionRequest, ActionStatus, CommandIntent, ConfirmSource, VoiceState
from executor.macros import MACRO_TOOL
from executor.safety_gate import PendingConfirmation, SafetyGate
from executor.tool_executor import ToolExecutor
from executor.tts import Speaker

GATE_PROMPT = "Butuh konfirmasi, katakan ya atau batal."

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PlanStep:
    """One step of the current plan, for the HUD."""

    label: str
    status: ActionStatus = ActionStatus.PLANNED
    message: str = ""


@dataclass(frozen=True, slots=True)
class AssistantStatus:
    """Snapshot of the voice/agent pipeline for the HUD."""

    state: VoiceState = VoiceState.LOADING
    ptt_hint: str = "SPASI"
    recording_s: float = 0.0
    level: float = 0.0
    transcript: str = ""
    origin: str = ""
    score: float = 0.0
    steps: tuple[PlanStep, ...] = field(default_factory=tuple)
    message: str = ""
    pending: PendingConfirmation | None = None
    pending_remaining_s: float = 0.0
    speaking: bool = False


def step_label(req: ActionRequest) -> str:
    """Short human-readable label of a request."""
    args = ", ".join(f"{v}" for v in req.args.values())
    return f"{req.tool}({args})" if args else req.tool


class VoiceAssistant:
    """Owns the recorder, STT, router, and executor; safe to call from the HUD thread."""

    def __init__(
        self,
        *,
        router: Router,
        executor: ToolExecutor,
        gate: SafetyGate,
        recorder: AudioRecorder | None,
        stt_loader: Callable[[], LocalSTT] | None,
        send_audio: bool = False,
        sample_rate: int = 16000,
        vad: EnergyVAD | None = None,
        auto_stop_silence_ms: float = 1200.0,
        speaker: Speaker | None = None,
    ) -> None:
        self.router = router
        self.executor = executor
        self.gate = gate
        self.recorder = recorder
        self._stt_loader = stt_loader
        self._stt: LocalSTT | None = None
        self.send_audio = send_audio
        self.sample_rate = sample_rate
        self.vad = vad
        self.speaker = speaker
        self.auto_stop_silence_ms = auto_stop_silence_ms
        self._toggle_mode = False  # recording started by HUD button/SPASI (not held key)
        self._lock = threading.Lock()
        self._status = AssistantStatus()
        self._audio_q: queue.Queue[np.ndarray | None] = queue.Queue()
        self._intent_q: queue.Queue[tuple[CommandIntent | RoutePlan, bytes | None] | None] = (
            queue.Queue()
        )
        self._threads: list[threading.Thread] = []
        self._running = False

    # ------------------------------------------------------------ lifecycle
    def start(self, ptt_hint: str = "SPASI") -> None:
        """Start worker threads (STT model loads in the background)."""
        self._running = True
        self._update(ptt_hint=ptt_hint)
        workers = ((self._stt_worker, "gestra-stt"), (self._agent_worker, "gestra-agent"))
        for target, name in workers:
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        """Stop workers, cancel any pending confirmation, close the microphone."""
        self._running = False
        self.gate.cancel("aplikasi ditutup")
        if self.recorder is not None and self.recorder.recording:
            self.recorder.stop()
        self._audio_q.put(None)
        self._intent_q.put(None)
        for t in self._threads:
            t.join(timeout=2.0)
        if self.speaker is not None:
            self.speaker.close()

    # --------------------------------------------------------------- speech
    def say(self, text: str, cut_detail: bool = False) -> None:
        """Speak short feedback (non-blocking). Skipped while the user is recording."""
        if self.speaker is None or not text:
            return
        if self.recorder is not None and self.recorder.recording:
            return  # never talk over the user (the mic would drop their audio)
        self.speaker.say(text, cut_detail)

    # --------------------------------------------------------------- status
    def _update(self, **changes: object) -> None:
        with self._lock:
            self._status = replace(self._status, **changes)  # type: ignore[arg-type]

    def _set_step(self, index: int, status: ActionStatus, message: str) -> None:
        with self._lock:
            steps = list(self._status.steps)
            if 0 <= index < len(steps):
                steps[index] = replace(steps[index], status=status, message=message)
                self._status = replace(self._status, steps=tuple(steps))
        if status is ActionStatus.AWAITING_CONFIRMATION:
            self.say(GATE_PROMPT)
        elif status is ActionStatus.DONE:
            self.say(message, cut_detail=True)
        elif status in (ActionStatus.FAILED, ActionStatus.CANCELLED):
            self.say(message)

    def status(self) -> AssistantStatus:
        """Thread-safe snapshot including live recording level and gate countdown."""
        with self._lock:
            st = self._status
        pending = self.gate.pending
        rec = self.recorder
        state = st.state
        if pending is not None:
            state = VoiceState.CONFIRMING
        if rec is not None and rec.recording:
            state = VoiceState.RECORDING
        return replace(
            st,
            state=state,
            recording_s=rec.elapsed_s if rec is not None and rec.recording else 0.0,
            level=rec.level if rec is not None else 0.0,
            pending=pending,
            pending_remaining_s=pending.remaining_s(self.gate.clock()) if pending else 0.0,
            speaking=self.speaker is not None and self.speaker.is_speaking,
        )

    # ------------------------------------------------------------- controls
    @property
    def ready(self) -> bool:
        """True once STT is loaded."""
        return self._stt is not None

    def start_recording(self, toggle: bool = False) -> None:
        """Push-to-talk pressed (`toggle`: started by HUD button/SPASI, auto-stops)."""
        if self.recorder is None or self.recorder.recording:
            return
        self._toggle_mode = toggle
        if not self.ready:
            self._update(message="STT belum siap.")
            return
        if self.speaker is not None:
            self.speaker.stop()  # barge-in: the user talks, GESTRA stops talking
        try:
            self.recorder.start()
        except MicrophoneError as exc:
            self._update(message=str(exc))

    def stop_recording(self) -> None:
        """Push-to-talk released: hand the in-memory clip to the STT worker."""
        if self.recorder is None or not self.recorder.recording:
            return
        audio = self.recorder.stop()
        self._update(state=VoiceState.TRANSCRIBING)
        self._audio_q.put(audio)

    def toggle_recording(self) -> None:
        """HUD fallback (no global hotkey needed): press once to start, again to stop."""
        if self.recorder is not None and self.recorder.recording:
            self.stop_recording()
        else:
            self.start_recording(toggle=True)

    def poll(self) -> None:
        """Call every frame: auto-stops at the max duration, or (toggle mode) after
        the user spoke and then stayed silent for `auto_stop_silence_ms`."""
        rec = self.recorder
        if rec is None or not rec.recording:
            return
        spoke_then_silent = (
            self._toggle_mode
            and self.vad is not None
            and rec.voiced_ms >= self.vad.min_speech_ms
            and rec.trailing_silence_ms >= self.auto_stop_silence_ms
        )
        if rec.full or spoke_then_silent:
            self.stop_recording()

    def respond(
        self, approved: bool, source: ConfirmSource, confirmation_id: int | None = None
    ) -> bool:
        """Answer the safety gate from a user channel (keyboard/gesture/button/UI)."""
        return self.gate.respond(approved, source, confirmation_id)

    def run_macro(self, name: str) -> None:
        """Queue a fixed macro chosen by the user (UI quick button).

        It runs on the agent thread like any plan: the executor expands it and every
        step is assessed and gated on its own.
        """
        request = ActionRequest(MACRO_TOOL, {"name": name}, origin="user", utterance=name)
        self._intent_q.put((RoutePlan("user", (request,), f"makro {name}", 1.0), None))

    def has_pending(self) -> bool:
        """True while the safety gate waits for the user."""
        return self.gate.pending is not None

    def submit_text(self, text: str, source: str = "teks") -> None:
        """Handle a command as if it had been transcribed (also used by tests)."""
        self.handle_transcript(text, None, source)

    # -------------------------------------------------------------- workers
    def handle_transcript(self, text: str, audio: np.ndarray | None, source: str = "suara") -> None:
        """Route a transcript: gate answer while pending, otherwise a new command."""
        text = text.strip()
        self._update(transcript=text)
        if self.gate.pending is not None:
            answer = interpret_confirmation(text)
            if answer is None:
                self._update(message="Ucapkan 'ya' atau 'batal'.")
                self.say("Katakan ya atau batal.")
            else:
                self.gate.respond(answer, ConfirmSource.VOICE)
            return
        if not text:
            self._update(state=VoiceState.IDLE, message="Tidak ada suara yang terdengar.")
            return
        wav = encode_wav(audio, self.sample_rate) if self.send_audio and audio is not None else None
        self._intent_q.put((CommandIntent(text, source, time.time()), wav))

    def _stt_worker(self) -> None:
        if self._stt_loader is None:
            self._update(state=VoiceState.UNAVAILABLE, message="STT lokal tidak tersedia.")
        else:
            try:
                self._stt = self._stt_loader()
                self._update(state=VoiceState.IDLE, message="STT lokal siap.")
            except Exception as exc:  # noqa: BLE001
                log.error("STT gagal dimuat: %s", exc)
                self._update(state=VoiceState.UNAVAILABLE, message=str(exc))
        while self._running:
            audio = self._audio_q.get()
            if audio is None:
                break
            if self._stt is None:
                continue
            if self.vad is not None:
                trimmed = self.vad.trim(audio)
                if trimmed is None:
                    del audio
                    self._update(state=VoiceState.IDLE, message="Tidak ada suara terdeteksi.")
                    continue
                audio = trimmed
            try:
                transcript = self._stt.transcribe(audio)
            except Exception as exc:  # noqa: BLE001
                log.exception("Transkripsi gagal")
                self._update(state=VoiceState.IDLE, message=f"Transkripsi gagal: {exc}")
                continue
            log.info("Transkripsi (%.0f ms): %s", transcript.latency_ms, transcript.text)
            self._update(state=VoiceState.IDLE)
            self.handle_transcript(transcript.text, audio)
            del audio  # drop the clip as soon as it has been used

    def _agent_worker(self) -> None:
        while self._running:
            item = self._intent_q.get()
            if item is None:
                break
            intent, wav = item
            if isinstance(intent, RoutePlan):
                self._run_plan(intent)
            else:
                self.process(intent, wav)

    def process(self, intent: CommandIntent, wav: bytes | None = None) -> None:
        """Route and execute one intent (blocking; runs on the agent thread)."""
        self._update(state=VoiceState.ROUTING, steps=(), message="", origin="", score=0.0)
        self._run_plan(self.router.route(intent, wav))

    def _run_plan(self, plan: RoutePlan) -> None:
        self._update(state=VoiceState.ROUTING, steps=(), message="", origin="", score=0.0)
        requests = self.executor.expand(plan.steps)  # macros -> their fixed steps
        steps = tuple(PlanStep(step_label(s)) for s in requests)
        self._update(origin=plan.origin, score=plan.score, steps=steps, message=plan.message)
        if not requests:
            self._update(state=VoiceState.IDLE)
            self.say(plan.message or FALLBACK_MESSAGE)  # not understood / text reply
            return
        self._update(state=VoiceState.EXECUTING)
        results = self.executor.execute_plan(requests, on_step=self._set_step)
        last = next((r for r in reversed(results) if r.status is not ActionStatus.SKIPPED), None)
        message = last.message if last else ""
        failed = [r for r in results if r.status is ActionStatus.FAILED]
        if failed and last is not None and last.ok:  # macro continued past failed steps
            message = f"{message}. Peringatan: {len(failed)} langkah gagal dan dilewati."
        self._update(state=VoiceState.IDLE, message=message)
