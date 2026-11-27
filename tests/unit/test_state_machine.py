"""Unit tests: anti Midas Touch state machine (IDLE -> CANDIDATE -> CONFIRMED -> COOLDOWN)."""

import pytest

from core.events import GesturePhase, GestureType
from core.state_machine import IntentState, IntentStateMachine, Transition
from perception.face import DoubleBlinkDetector, eyes_closed
from perception.hand import GestureRecognizer

S = IntentState
T = Transition


def feed(sm: IntentStateMachine, active: bool, start: float, end: float, step: float = 10.0):
    """Feed a constant signal from start..end (inclusive) and return transitions seen."""
    seen = []
    t = start
    while t <= end:
        tr = sm.update(active, t)
        if tr is not T.NONE:
            seen.append((t, tr))
        t += step
    return seen


# ------------------------------------------------------------- IntentStateMachine


def test_full_cycle_idle_candidate_confirmed_cooldown_idle() -> None:
    sm = IntentStateMachine(hold_ms=150, cooldown_ms=400)
    assert sm.state is S.IDLE
    assert sm.update(True, 0) is T.CANDIDATE_STARTED
    assert sm.state is S.CANDIDATE
    assert sm.update(True, 100) is T.NONE
    assert sm.state is S.CANDIDATE
    assert sm.update(True, 150) is T.CONFIRMED
    assert sm.state is S.CONFIRMED
    assert sm.update(True, 500) is T.NONE  # still held: stays CONFIRMED
    assert sm.update(False, 510) is T.RELEASED
    assert sm.state is S.COOLDOWN
    assert sm.update(False, 800) is T.NONE
    assert sm.update(False, 910) is T.READY
    assert sm.state is S.IDLE


def test_short_pulse_is_rejected() -> None:
    sm = IntentStateMachine(hold_ms=150, cooldown_ms=400)
    sm.update(True, 0)
    sm.update(True, 100)
    assert sm.update(False, 140) is T.REJECTED
    assert sm.state is S.IDLE


def test_flicker_never_confirms() -> None:
    sm = IntentStateMachine(hold_ms=150, cooldown_ms=0)
    transitions = [sm.update(i % 2 == 0, i * 33.0) for i in range(100)]
    assert T.CONFIRMED not in transitions


def test_cooldown_blocks_retrigger() -> None:
    sm = IntentStateMachine(hold_ms=50, cooldown_ms=400)
    feed(sm, True, 0, 60)
    sm.update(False, 70)
    assert sm.state is S.COOLDOWN
    seen = feed(sm, True, 80, 400)  # re-activated during cooldown
    assert all(tr is not T.CONFIRMED for _, tr in seen)
    assert sm.state is S.COOLDOWN


def test_held_signal_does_not_retrigger_after_cooldown() -> None:
    sm = IntentStateMachine(hold_ms=50, cooldown_ms=100)
    feed(sm, True, 0, 60)
    sm.update(False, 70)  # released -> cooldown
    seen = feed(sm, True, 80, 2000)  # held again for a long time
    assert seen == []
    assert sm.state is S.COOLDOWN  # must be released before IDLE
    assert sm.update(False, 2010) is T.READY
    assert sm.update(True, 2020) is T.CANDIDATE_STARTED


def test_release_grace_tolerates_brief_dropout() -> None:
    sm = IntentStateMachine(hold_ms=0, cooldown_ms=0, release_ms=100)
    assert sm.update(True, 0) is T.CONFIRMED
    assert sm.update(False, 10) is T.NONE  # dropout begins
    assert sm.update(False, 60) is T.NONE
    assert sm.update(True, 70) is T.NONE  # back before grace expired
    assert sm.state is S.CONFIRMED
    sm.update(False, 80)
    assert sm.update(False, 180) is T.RELEASED


def test_hold_override_per_candidate() -> None:
    sm = IntentStateMachine(hold_ms=50, cooldown_ms=0)
    sm.update(True, 0, hold_ms=1000)
    assert sm.update(True, 500) is T.NONE
    assert sm.progress(500) == pytest.approx(0.5)
    assert sm.update(True, 1000) is T.CONFIRMED


def test_zero_hold_confirms_immediately() -> None:
    sm = IntentStateMachine(hold_ms=0, cooldown_ms=0)
    assert sm.update(True, 0) is T.CONFIRMED


def test_negative_parameters_raise() -> None:
    with pytest.raises(ValueError):
        IntentStateMachine(hold_ms=-1, cooldown_ms=0)


# ------------------------------------------------------------- DoubleBlinkDetector


def blink(det: DoubleBlinkDetector, start: float, duration: float, step: float = 10.0):
    """Close eyes for `duration` ms starting at `start`, then open once; return events."""
    events = []
    t = start
    while t < start + duration:
        events.append(det.update(True, t))
        t += step
    events.append(det.update(False, start + duration))
    events.append(det.update(False, start + duration + step))  # next frame: eyes still open
    return [e for e in events if e is not None]


def make_detector() -> DoubleBlinkDetector:
    return DoubleBlinkDetector(blink_min_ms=120, window_ms=600, cooldown_ms=400)


def test_natural_blinks_are_ignored() -> None:
    det = make_detector()
    assert blink(det, 0, 80) == []
    assert blink(det, 200, 80) == []
    assert blink(det, 400, 90) == []


def test_single_intentional_blink_does_not_click() -> None:
    det = make_detector()
    assert blink(det, 0, 200) == []
    assert det.update(False, 2000) is None


def test_double_intentional_blink_clicks_once() -> None:
    det = make_detector()
    assert blink(det, 0, 200) == []
    events = blink(det, 400, 200)
    assert len(events) == 1


def test_second_blink_outside_window_does_not_click() -> None:
    det = make_detector()
    blink(det, 0, 200)
    det.update(False, 500)
    assert blink(det, 900, 200) == []  # started 700 ms after first ended


def test_long_eye_closure_is_not_a_blink() -> None:
    det = make_detector()
    blink(det, 0, 200)
    assert blink(det, 300, 2000) == []  # resting eyes


def test_cooldown_after_double_blink() -> None:
    det = make_detector()
    blink(det, 0, 200)
    assert len(blink(det, 400, 200)) == 1  # click at t=600
    assert det.state(700) == "COOLDOWN"
    blink(det, 650, 150)  # ends at 800, still in cooldown
    assert blink(det, 900, 150) == []


# ------------------------------------------------------------- GestureRecognizer


def make_recognizer() -> GestureRecognizer:
    return GestureRecognizer(
        hold_ms=150, cooldown_ms=400, release_ms=100, pause_hold_ms=1000, scroll_exit_ms=300
    )


def run_gesture(rec: GestureRecognizer, raw: GestureType, start: float, end: float):
    out = []
    t = start
    while t <= end:
        out.extend(rec.update(raw, t, (0.5, 0.5)))
        t += 10.0
    return out


def test_pinch_must_be_held_before_click() -> None:
    rec = make_recognizer()
    assert run_gesture(rec, GestureType.PINCH, 0, 100) == []
    assert rec.state is S.CANDIDATE
    events = run_gesture(rec, GestureType.PINCH, 110, 160)
    assert [(e.gesture, e.phase) for e in events][0] == (GestureType.PINCH, GesturePhase.START)


def test_brief_pinch_is_rejected() -> None:
    rec = make_recognizer()
    run_gesture(rec, GestureType.PINCH, 0, 80)
    assert run_gesture(rec, GestureType.NONE, 90, 300) == []
    assert rec.state is S.IDLE


def test_held_fist_emits_start_hold_end_once() -> None:
    rec = make_recognizer()
    events = run_gesture(rec, GestureType.FIST, 0, 1000)
    events += run_gesture(rec, GestureType.NONE, 1010, 1500)
    phases = [e.phase for e in events]
    assert phases.count(GesturePhase.START) == 1
    assert phases.count(GesturePhase.END) == 1
    assert GesturePhase.HOLD in phases
    assert rec.state in (S.COOLDOWN, S.IDLE)


def test_open_palm_needs_pause_hold() -> None:
    rec = make_recognizer()
    assert run_gesture(rec, GestureType.OPEN_PALM, 0, 900) == []
    events = run_gesture(rec, GestureType.OPEN_PALM, 910, 1010)
    assert events[0].gesture is GestureType.OPEN_PALM
    assert events[0].phase is GesturePhase.START


def test_switching_gesture_during_candidate_restarts() -> None:
    rec = make_recognizer()
    run_gesture(rec, GestureType.PINCH, 0, 100)
    events = run_gesture(rec, GestureType.TWO_FINGER, 110, 300)
    starts = [e for e in events if e.phase is GesturePhase.START]
    assert len(starts) == 1 and starts[0].gesture is GestureType.TWO_FINGER


def test_eyes_closed_uses_mean_of_both_eyes() -> None:
    assert eyes_closed(0.52, 0.24, 0.32)  # asymmetric scores from a low webcam angle
    assert not eyes_closed(0.30, 0.20, 0.32)
    assert eyes_closed(0.32, 0.32, 0.32)


def test_double_blink_with_short_blinks_and_wide_window() -> None:
    det = DoubleBlinkDetector(blink_min_ms=60, window_ms=800, cooldown_ms=400)
    assert blink(det, 0, 50) == []  # shorter than 60 ms: ignored
    assert blink(det, 200, 80) == []
    assert len(blink(det, 900, 80)) == 1  # second blink starts 620 ms after the first ended


def _phases(events, gesture: GestureType) -> list[GesturePhase]:
    return [e.phase for e in events if e.gesture is gesture]


def test_clutch_fist_after_scroll_does_not_start_drag() -> None:
    rec = make_recognizer()
    run_gesture(rec, GestureType.TWO_FINGER, 0, 500)
    # Fold fingers and bring the hand back down, holding the fist for a long time.
    events = run_gesture(rec, GestureType.FIST, 510, 2500)
    assert GesturePhase.START not in _phases(events, GestureType.FIST)
    assert rec.fist_suppressed


def test_fist_inside_exit_window_after_relaxed_hand_is_ignored() -> None:
    rec = make_recognizer()
    run_gesture(rec, GestureType.TWO_FINGER, 0, 500)
    run_gesture(rec, GestureType.NONE, 510, 620)  # END at ~610, window until ~910
    events = run_gesture(rec, GestureType.FIST, 630, 2000)
    assert GesturePhase.START not in _phases(events, GestureType.FIST)


def test_fresh_fist_after_clutch_still_drags() -> None:
    rec = make_recognizer()
    run_gesture(rec, GestureType.TWO_FINGER, 0, 500)
    run_gesture(rec, GestureType.FIST, 510, 900)  # clutch (suppressed)
    run_gesture(rec, GestureType.NONE, 910, 1500)  # open hand, window and cooldown over
    events = run_gesture(rec, GestureType.FIST, 1510, 1800)
    assert _phases(events, GestureType.FIST)[0] is GesturePhase.START
    assert not rec.fist_suppressed


def test_fist_without_prior_scroll_is_unaffected() -> None:
    rec = make_recognizer()
    events = run_gesture(rec, GestureType.FIST, 0, 300)
    assert _phases(events, GestureType.FIST)[0] is GesturePhase.START
