"""HUD buttons: size (head-cursor friendly), hit-testing, and wiring to the safety gate."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import pytest

from core.app import handle_hud_click
from core.assistant import AssistantStatus
from core.events import ActionRequest, ActionStatus, ConfirmSource, VoiceState
from executor.safety_gate import PendingConfirmation
from utils.hud import (
    BUTTON_HEIGHT,
    PANEL_WIDTH,
    Button,
    ClickTargets,
    draw_assistant_panel,
    draw_confirmation,
)

DOWN, UP = cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP


def _pending() -> PendingConfirmation:
    return PendingConfirmation(1, "trash_files", "Pindahkan 3 file ke Trash", ("a.tmp",), 0, 10)


def test_panel_has_large_ptt_button() -> None:
    panel, buttons = draw_assistant_panel(360, AssistantStatus(state=VoiceState.IDLE))
    assert panel.shape == (360, PANEL_WIDTH, 3)
    (ptt,) = buttons
    assert ptt.id == "ptt" and ptt.height >= BUTTON_HEIGHT >= 52
    assert ptt.x1 - ptt.x0 >= 44


@pytest.mark.parametrize("state", list(VoiceState))
def test_panel_renders_in_every_state(state: VoiceState) -> None:
    status = AssistantStatus(state=state, transcript="buka safari " * 10, message="x " * 80)
    draw_assistant_panel(360, status)


def test_confirmation_has_ya_and_batal_buttons() -> None:
    img = np.zeros((360, 640, 3), np.uint8)
    buttons = draw_confirmation(img, AssistantStatus(pending=_pending()))
    assert [b.id for b in buttons] == ["ya", "batal"]
    assert all(b.height >= 52 and b.x1 - b.x0 >= 44 for b in buttons)
    ya, batal = buttons
    assert ya.x1 < batal.x0  # separated, no overlap


def test_click_needs_press_and_release_on_same_button() -> None:
    targets = ClickTargets()
    targets.set([Button("ya", 0, 0, 100, 60), Button("batal", 120, 0, 220, 60)])
    targets.on_mouse(DOWN, 50, 30)
    targets.on_mouse(UP, 50, 30)
    assert targets.pop() == ["ya"]
    targets.on_mouse(DOWN, 50, 30)  # press on YA, release on BATAL: no click
    targets.on_mouse(UP, 150, 30)
    targets.on_mouse(DOWN, 300, 30)  # outside every button
    targets.on_mouse(UP, 300, 30)
    assert targets.pop() == []


def test_shifted_button_follows_panel_offset() -> None:
    b = Button("ptt", 8, 32, 332, 84).shifted(640)
    assert b.contains(700, 50) and not b.contains(100, 50)


class _FakeAssistant:
    def __init__(self) -> None:
        self.toggles = 0
        self.answers: list[tuple[bool, ConfirmSource]] = []

    def toggle_recording(self) -> None:
        self.toggles += 1

    def respond(self, approved: bool, source: ConfirmSource) -> bool:
        self.answers.append((approved, source))
        return True


def test_handle_hud_click_routes_buttons() -> None:
    a = _FakeAssistant()
    for button in ("ptt", "ya", "batal", "lainnya"):
        handle_hud_click(a, button)  # type: ignore[arg-type]
    assert a.toggles == 1
    assert a.answers == [(True, ConfirmSource.BUTTON), (False, ConfirmSource.BUTTON)]


def test_ya_button_approves_pending_gate(ctx, audit, home, fake_trash) -> None:
    from agent.offline_matcher import OfflineMatcher
    from agent.router import Router
    from core.assistant import VoiceAssistant
    from tests.conftest import make_executor

    (home / "Downloads" / "a.tmp").write_text("x")
    executor, gate = make_executor(ctx, audit, timeout_s=3)
    assistant = VoiceAssistant(
        router=Router(OfflineMatcher(), None, 0.85, True),
        executor=executor,
        gate=gate,
        recorder=None,
        stt_loader=None,
    )
    result: list = []
    t = threading.Thread(
        target=lambda: result.append(
            executor.execute(
                ActionRequest("trash_files", {"folder": "Unduhan", "pattern": "*.tmp"})
            )
        )
    )
    t.start()
    end = time.monotonic() + 2
    while gate.pending is None and time.monotonic() < end:
        time.sleep(0.005)
    handle_hud_click(assistant, "ya")
    t.join()
    assert result[0].status is ActionStatus.DONE
    assert (fake_trash / "a.tmp").exists()
    assert any(e.get("source") == "tombol" for e in audit.entries())
