"""Application lifecycle: camera -> landmarkers -> controller -> mouse, voice agent, HUD."""

from __future__ import annotations

import logging
import queue
import time
from collections.abc import Callable, Mapping

from agent.gemini_client import GeminiClient
from agent.offline_matcher import OfflineMatcher, command_vocabulary, installed_apps
from agent.router import Router
from agent.stt import AudioRecorder, EnergyVAD, GlobalHotkey, LocalSTT
from agent.tools import tool_declarations
from core.assistant import VoiceAssistant
from core.bridge import Bridge, BridgeError, BridgePublisher, BridgeSettings
from core.config import Config, stt_model_path, whisper_language
from core.controller import ConfirmationHooks, Controller
from core.events import (
    ActionResult,
    ActionStatus,
    BridgeCommand,
    BridgeInbound,
    BridgeMessage,
    BridgeOutbound,
    ConfirmSource,
)
from executor.audit import AuditLog
from executor.catalog import build_catalog
from executor.mouse import MouseController, create_mouse, main_screen_size
from executor.registry import ToolContext
from executor.safety_gate import SafetyGate
from executor.tool_executor import ToolExecutor
from executor.tts import Speaker
from perception.camera import Camera, CameraError
from perception.cursor import CursorMapper
from perception.face import DoubleBlinkDetector, FaceTracker, ModelNotFoundError
from perception.hand import GestureRecognizer, HandTracker
from utils.hud import Hud
from utils.lighting import LowLightMonitor
from utils.permissions import PermissionStatus, check_permissions
from utils.telemetry import Telemetry

log = logging.getLogger(__name__)

_KEY_QUIT = {ord("q"), ord("Q"), 27}
_KEY_SPACE = 32

MainThreadQueue = queue.Queue[Callable[[], None]]


def handle_hud_click(assistant: VoiceAssistant, button: str) -> None:
    """Act on a clicked HUD button. YA/BATAL answer the gate as `ConfirmSource.BUTTON`."""
    if button == "ptt":
        assistant.toggle_recording()
    elif button in ("ya", "batal"):
        assistant.respond(button == "ya", ConfirmSource.BUTTON)
    else:
        log.warning("Tombol HUD tidak dikenal: %s", button)


def handle_bridge_command(
    cmd: BridgeCommand,
    assistant: VoiceAssistant,
    cursor_actions: Mapping[str, Callable[[], None]],
    reply: Callable[[int, BridgeMessage], None],
) -> None:
    """Act on a validated UI request (main thread). UI answers count as `BUTTON` and are
    bound to the confirmation id they were shown for; actions still go through the
    executor and the safety gate."""

    def fail(message: str) -> None:
        reply(
            cmd.client_id,
            BridgeMessage(BridgeOutbound.ERROR, {"ref": cmd.msg_id, "message": message}),
        )

    kind = cmd.type
    if kind is BridgeInbound.GATE_RESPOND:
        if not assistant.respond(
            bool(cmd.data["approved"]), ConfirmSource.BUTTON, int(cmd.data["id"])
        ):
            fail("Konfirmasi ini sudah tidak berlaku.")
    elif kind is BridgeInbound.ASSISTANT_TEXT:
        if assistant.has_pending():
            fail("Jawab konfirmasi dulu lewat tombol YA atau BATAL.")
        else:
            assistant.submit_text(str(cmd.data["text"]), "teks")
    elif kind is BridgeInbound.ASSISTANT_PTT:
        assistant.toggle_recording()
    elif kind is BridgeInbound.MACRO_RUN:
        assistant.run_macro(str(cmd.data["name"]))
    elif kind in _CURSOR_COMMANDS:
        action = cursor_actions.get(_CURSOR_COMMANDS[kind])
        if action is None:
            fail("Kendali kursor belum siap.")
        else:
            action()
    else:
        fail(f"Perintah tidak didukung: {kind.value}")


_CURSOR_COMMANDS: Mapping[BridgeInbound, str] = {
    BridgeInbound.CONTROL_PAUSE: "pause",
    BridgeInbound.CONTROL_RESUME: "resume",
    BridgeInbound.CONTROL_RECALIBRATE: "recalibrate",
}


def effective_send_audio(cfg: Config) -> bool:
    """True only if audio clips may actually leave the device (google provider, online)."""
    return cfg.send_audio and cfg.llm_provider == "google" and not cfg.offline_mode


def _start_bridge(
    cfg: Config,
    main_q: MainThreadQueue,
    assistant: VoiceAssistant,
    cursor_actions: Mapping[str, Callable[[], None]],
) -> tuple[Bridge | None, BridgePublisher | None]:
    """Start the loopback UI bridge; failure only disables the UI, never the app."""
    if not cfg.bridge_enabled:
        return None, None
    holder: list[Bridge] = []

    def on_command(cmd: BridgeCommand) -> None:  # bridge thread -> main thread
        main_q.put(lambda: handle_bridge_command(cmd, assistant, cursor_actions, holder[0].send_to))

    bridge = Bridge(BridgeSettings.from_config(cfg), on_command, assistant.executor.audit)
    holder.append(bridge)
    try:
        bridge.start()
    except BridgeError as exc:
        log.warning("%s. UI Tauri tidak tersedia; HUD tetap jalan.", exc)
        return None, None
    publisher = BridgePublisher(
        bridge,
        telemetry_hz=cfg.bridge_telemetry_hz,
        landmarks_hz=cfg.bridge_landmarks_hz,
        face_stride=cfg.bridge_face_stride,
        offline_mode=cfg.offline_mode,
        send_audio=effective_send_audio(cfg),
    )
    return bridge, publisher


def build_agent(
    cfg: Config,
    audit: AuditLog,
    gate: SafetyGate,
    host_handlers: dict[str, Callable[..., ActionResult]] | None = None,
    ctx: ToolContext | None = None,
    apps: dict[str, str] | None = None,
) -> tuple[Router, ToolExecutor]:
    """Wire executor (catalogue + gate + audit) and router (offline matcher + Gemini).

    In offline mode no `GeminiClient` is created at all. In hybrid mode the client is
    created, but the google-genai connection is only opened on the first Gemini request.
    """
    catalog = build_catalog()
    if ctx is None:
        ctx = ToolContext(
            max_files=cfg.max_files_per_action,
            dnd_shortcuts=(cfg.dnd_on_shortcut, cfg.dnd_off_shortcut),
        )
    ctx.host_handlers.update(host_handlers or {})
    executor = ToolExecutor(catalog, gate, audit, ctx)

    matcher = OfflineMatcher(extra_apps=installed_apps() if apps is None else apps)
    gemini = None if cfg.offline_mode else GeminiClient(cfg, audit, tool_declarations(catalog))
    router = Router(matcher, gemini, cfg.offline_match_threshold, cfg.offline_mode)
    return router, executor


def _build_assistant(
    cfg: Config,
    main_q: MainThreadQueue,
    cursor_actions: dict[str, Callable[[], None]],
    hotkeys: list[GlobalHotkey],
) -> tuple[VoiceAssistant, str]:
    """Wire audit log, gate, executor, router, STT, and push-to-talk.

    `cursor_actions` is filled by the caller once the controller exists; cursor tools
    only enqueue work so the controller is always touched on the main thread.
    """
    if not cfg.audit_log:
        log.warning("GESTRA_AUDIT_LOG=false diabaikan: audit log wajib untuk setiap aksi.")
    audit = AuditLog()
    gate = SafetyGate(cfg.confirm_timeout_s)

    def cursor_control(action: str) -> ActionResult:
        main_q.put(lambda: cursor_actions[action]())
        labels = {
            "pause": "Kursor dijeda",
            "resume": "Kursor dilanjutkan",
            "recalibrate": "Kalibrasi ulang kursor",
            "click": "Klik",
        }
        return ActionResult(ActionStatus.DONE, labels[action])

    router, executor = build_agent(cfg, audit, gate, {"cursor_control": cursor_control})

    prompt = "Perintah komputer: " + command_vocabulary() + ", ya, batal."

    def load_stt() -> LocalSTT:
        return LocalSTT(
            stt_model_path(cfg),
            whisper_language(cfg),
            cfg.stt_compute_type,
            cfg.stt_beam_size,
            cfg.audio_sample_rate,
            prompt=prompt,
        )

    speaker = Speaker.from_config(cfg)
    assistant = VoiceAssistant(
        router=router,
        executor=executor,
        gate=gate,
        recorder=AudioRecorder(
            cfg.audio_sample_rate,
            cfg.ptt_max_seconds,
            energy_threshold=cfg.vad_energy_threshold,
            suppress=lambda: speaker.is_speaking,
        ),
        stt_loader=load_stt,
        send_audio=cfg.send_audio,
        sample_rate=cfg.audio_sample_rate,
        vad=EnergyVAD(cfg.audio_sample_rate, cfg.vad_energy_threshold, cfg.vad_min_speech_ms),
        auto_stop_silence_ms=cfg.vad_silence_ms,
        speaker=speaker,
    )

    hint = "SPASI / klik BICARA di HUD"
    try:
        hotkey = GlobalHotkey(cfg.ptt_key, assistant.start_recording, assistant.stop_recording)
        if hotkey.start():
            hint = f"tahan {cfg.ptt_key.upper()} (global)"
            hotkeys.append(hotkey)
        else:
            log.warning(
                "Hotkey global %s tidak aktif (izin Input Monitoring belum ada). "
                "Pakai SPASI atau tombol BICARA di jendela HUD.",
                cfg.ptt_key,
            )
    except ValueError as exc:
        log.warning("%s", exc)
    mode = "OFFLINE" if cfg.offline_mode else "hybrid (offline + LLM)"
    audio_note = "teks + audio" if cfg.send_audio else "hanya teks"
    if cfg.llm_provider == "openrouter":
        audio_note = "hanya teks"
    provider = "-" if cfg.offline_mode else f"{cfg.llm_provider} ({cfg.gemini_model})"
    log.info("Asisten suara: mode %s, LLM: %s, data terkirim: %s", mode, provider, audio_note)
    log.info("Umpan balik suara: %s", f"aktif ({cfg.tts_voice})" if cfg.tts_enabled else "mati")
    return assistant, hint


def _setup_mouse(cfg: Config, control: bool) -> MouseController | None:
    """Check permissions and build the mouse driver; None means view-only (never crashes)."""
    perms = check_permissions(prompt_accessibility=control)
    for message in perms.messages(include_microphone=True):
        log.warning(message)
    if not control:
        log.info("Mode HANYA PANTAU (--no-control): kursor tidak digerakkan.")
        return None
    if perms.accessibility is PermissionStatus.DENIED:
        log.warning("Tanpa izin Aksesibilitas, kursor tidak bisa digerakkan: mode HANYA PANTAU.")
        return None
    try:
        mouse = create_mouse(cfg.failsafe_margin_px)
    except Exception as exc:  # noqa: BLE001
        log.error("Driver mouse gagal dibuat (%s): mode HANYA PANTAU.", exc)
        return None
    log.info("Driver mouse: %s (layar %dx%d)", mouse.backend.name, *mouse.screen_size)
    return mouse


def run(cfg: Config, *, control: bool = True, show_video: bool = False) -> int:
    """Run the HUD tracking loop until Q/ESC; returns a process exit code."""
    mouse = _setup_mouse(cfg, control)
    screen = mouse.screen_size if mouse is not None else main_screen_size()

    try:
        face_tracker = FaceTracker.from_config(cfg)
        hand_tracker = HandTracker.from_config(cfg)
    except ModelNotFoundError as exc:
        log.error("%s", exc)
        return 2

    camera = Camera.from_config(cfg)
    try:
        camera.start()
    except CameraError as exc:
        log.error("%s", exc)
        face_tracker.close()
        hand_tracker.close()
        return 3

    main_q: MainThreadQueue = queue.Queue()
    cursor_actions: dict[str, Callable[[], None]] = {}
    hotkeys: list[GlobalHotkey] = []
    assistant, ptt_hint = _build_assistant(cfg, main_q, cursor_actions, hotkeys)
    controller = Controller(
        cfg,
        CursorMapper.from_config(cfg, screen),
        DoubleBlinkDetector.from_config(cfg),
        GestureRecognizer.from_config(cfg),
        mouse,
        ConfirmationHooks(
            pending=assistant.has_pending,
            respond=lambda ok: assistant.respond(ok, ConfirmSource.GESTURE),
        ),
    )

    def _now() -> float:
        return time.perf_counter() * 1000.0

    def _pause() -> None:
        if not controller.user_paused:
            controller.toggle_pause(_now())

    def _resume() -> None:
        if controller.user_paused:
            controller.toggle_pause(_now())

    cursor_actions.update(
        pause=_pause,
        resume=_resume,
        recalibrate=lambda: controller.recalibrate(_now()),
        click=lambda: controller.click_now(_now()),
    )
    assistant.start(ptt_hint)
    lighting = LowLightMonitor.from_config(cfg)
    telemetry = Telemetry()
    hud = Hud(cfg.hud_width, screen, cfg.low_light_threshold, show_video=show_video)
    log.info("GESTRA berjalan. Lihat ke tengah layar untuk kalibrasi. Q/ESC untuk keluar.")
    bridge, publisher = _start_bridge(cfg, main_q, assistant, cursor_actions)

    exit_code = 0
    try:
        while True:
            t_wait = time.perf_counter()
            frame = camera.read(timeout_s=2.0)
            if frame is None:
                if not camera.running:
                    log.error(camera.error or "Kamera berhenti.")
                    exit_code = 3
                    break
                continue
            telemetry.record("wait", (time.perf_counter() - t_wait) * 1000.0)
            now_ms = frame.timestamp_s * 1000.0

            with telemetry.stage("face"):
                face = face_tracker.process(frame.image_rgb, now_ms)
            with telemetry.stage("hand"):
                hand = hand_tracker.process(frame.image_rgb, now_ms)

            light = lighting.update(frame.luminance, face.detected, now_ms)
            with telemetry.stage("control"):
                status = controller.step(face, hand, light, now_ms)
            telemetry.record("e2e", (time.perf_counter() - frame.timestamp_s) * 1000.0)
            telemetry.tick_frame()

            assistant.poll()
            while not main_q.empty():
                main_q.get_nowait()()

            voice = assistant.status()
            if publisher is not None:
                publisher.update(time.monotonic(), status, voice, telemetry.snapshot, face, hand)
            with telemetry.stage("hud"):
                key = hud.render(frame, face, hand, light, status, telemetry.snapshot(), voice)

            for button in hud.pop_clicks():
                handle_hud_click(assistant, button)

            hud_now = time.perf_counter() * 1000.0
            if key in _KEY_QUIT:
                break
            if key == _KEY_SPACE:
                assistant.toggle_recording()
            elif key in (ord("y"), ord("Y")):
                assistant.respond(True, ConfirmSource.KEYBOARD)
            elif key in (ord("n"), ord("N")):
                assistant.respond(False, ConfirmSource.KEYBOARD)
            if key in (ord("p"), ord("P")):
                controller.toggle_pause(hud_now)
            elif key in (ord("c"), ord("C")):
                controller.recalibrate(hud_now)
            elif key in (ord("v"), ord("V")):
                hud.show_video = not hud.show_video
            elif key in (ord("r"), ord("R")):
                controller.resume_from_emergency(hud_now)
    except KeyboardInterrupt:
        pass
    finally:
        for hotkey in hotkeys:
            hotkey.stop()
        if bridge is not None:
            bridge.stop()
        assistant.stop()
        controller.shutdown()
        camera.stop()
        face_tracker.close()
        hand_tracker.close()
        hud.close()
        print(telemetry.summary())
    return exit_code
