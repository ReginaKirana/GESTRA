"""Unit tests for head pose, cursor mapping, gesture classifier, and low-light monitor."""

import math

import numpy as np
import pytest

from core.events import GestureType, HeadPose
from perception.cursor import CursorMapper, apply_deadzone
from perception.face import head_pose_from_matrix
from perception.hand import GestureClassifier
from utils.lighting import LowLightMonitor

# ------------------------------------------------------------------- head pose


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    m = np.eye(4)
    m[:3, :3] = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    return m


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    m = np.eye(4)
    m[:3, :3] = [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    return m


def test_identity_matrix_is_frontal() -> None:
    pose = head_pose_from_matrix(np.eye(4))
    assert pose.yaw == pytest.approx(0) and pose.pitch == pytest.approx(0)


def test_yaw_from_rotation_about_y() -> None:
    assert head_pose_from_matrix(_rot_y(20)).yaw == pytest.approx(20)
    assert head_pose_from_matrix(_rot_y(-15)).yaw == pytest.approx(-15)


def test_pitch_from_rotation_about_x() -> None:
    # Rotating +Z toward +Y (looking up) is a negative rotation about X.
    assert head_pose_from_matrix(_rot_x(-10)).pitch == pytest.approx(10)


def test_scale_in_matrix_is_ignored() -> None:
    m = _rot_y(10)
    m[:3, :3] *= 3.0
    assert head_pose_from_matrix(m).yaw == pytest.approx(10)


# ------------------------------------------------------------------ cursor map


def _mapper(**kw) -> CursorMapper:
    params = dict(
        sensitivity=1.0,
        deadzone=0.02,
        yaw_range_deg=20,
        pitch_range_deg=10,
        calibration_frames=3,
        min_cutoff=1000.0,  # effectively no smoothing for deterministic tests
        beta=0.0,
        d_cutoff=1.0,
    )
    params.update(kw)
    return CursorMapper((1000, 800), **params)


def _pose(yaw: float, pitch: float, t: float) -> HeadPose:
    return HeadPose(yaw, pitch, 0.0, t)


def test_deadzone() -> None:
    assert apply_deadzone(0.01, 0.02) == 0
    assert apply_deadzone(1.0, 0.02) == pytest.approx(1.0)
    assert apply_deadzone(-0.51, 0.02) == pytest.approx(-0.5)


def test_mapper_calibrates_then_centers() -> None:
    m = _mapper()
    assert m.update(_pose(5, 2, 0)) is None
    assert m.update(_pose(5, 2, 33)) is None
    assert m.calibrating
    x, y = m.update(_pose(5, 2, 66))
    assert not m.calibrating
    assert (x, y) == pytest.approx((500, 400))


def test_mapper_directions_and_clamping() -> None:
    m = _mapper()
    for i in range(3):
        m.update(_pose(0, 0, i * 33))
    m.reset_smoothing()
    x, _ = m.update(_pose(10, 0, 200))
    assert x > 500  # turn right -> cursor right
    m.reset_smoothing()
    _, y = m.update(_pose(0, 5, 300))
    assert y < 400  # look up -> cursor up
    m.reset_smoothing()
    x, y = m.update(_pose(-90, -90, 400))
    assert (x, y) == pytest.approx((0, 800))


# ------------------------------------------------------------ gesture classify

WRIST = (0.5, 0.9)
COLUMNS = {"index": 0.45, "middle": 0.5, "ring": 0.55, "pinky": 0.6}
EXTENDED_Y = (0.7, 0.62, 0.57, 0.52)  # mcp, pip, dip, tip
FOLDED_Y = (0.7, 0.65, 0.70, 0.74)
THUMB_EXT = [(0.42, 0.85), (0.38, 0.8), (0.35, 0.75), (0.28, 0.68)]
THUMB_FOLD = [(0.42, 0.85), (0.40, 0.8), (0.42, 0.77), (0.45, 0.75)]


def make_hand(extended: set[str], thumb_extended: bool, pinch: bool = False) -> np.ndarray:
    pts = [WRIST, *(THUMB_EXT if thumb_extended else THUMB_FOLD)]
    for name, x in COLUMNS.items():
        ys = EXTENDED_Y if name in extended else FOLDED_Y
        pts.extend((x, y) for y in ys)
    arr = np.array([(x, y, 0.0) for x, y in pts], dtype=np.float32)
    if pinch:
        arr[4, :2] = arr[8, :2] + 0.01
    return arr


ALL = {"index", "middle", "ring", "pinky"}


@pytest.mark.parametrize(
    ("hand", "expected"),
    [
        (make_hand(ALL, True), GestureType.OPEN_PALM),
        (make_hand(set(), False), GestureType.FIST),
        (make_hand({"index", "middle"}, False), GestureType.TWO_FINGER),
        (make_hand(ALL, True, pinch=True), GestureType.PINCH),
        (make_hand({"index"}, False, pinch=True), GestureType.PINCH),
        (make_hand({"index"}, False), GestureType.NONE),
    ],
)
def test_classifier(hand: np.ndarray, expected: GestureType) -> None:
    assert GestureClassifier(pinch_threshold=0.05).classify(hand) is expected


def test_pinch_hysteresis() -> None:
    clf = GestureClassifier(pinch_threshold=0.05)
    hand = make_hand(ALL, True)
    hand[4, :2] = hand[8, :2] + (0.04, 0.0)
    assert clf.classify(hand) is GestureType.PINCH
    hand[4, :2] = hand[8, :2] + (0.06, 0.0)  # between threshold and release limit
    assert clf.classify(hand) is GestureType.PINCH
    hand[4, :2] = hand[8, :2] + (0.09, 0.0)
    assert clf.classify(hand) is not GestureType.PINCH


# ------------------------------------------------------------------ low light


def test_low_light_requires_grace_and_recovers() -> None:
    mon = LowLightMonitor(threshold=40, grace_ms=1000)
    assert not mon.update(20, True, 0).is_low
    assert not mon.update(20, True, 900).is_low
    status = mon.update(20, True, 1000)
    assert status.is_low and "gelap" in status.reason
    assert mon.update(120, True, 1100).is_low  # must stay good for grace_ms
    assert not mon.update(120, True, 2100).is_low


def test_lost_tracking_triggers_fallback() -> None:
    mon = LowLightMonitor(threshold=40, grace_ms=1000)
    mon.update(150, False, 0)
    status = mon.update(150, False, 1200)
    assert status.is_low and "wajah" in status.reason


def test_brief_dark_frames_do_not_trigger() -> None:
    mon = LowLightMonitor(threshold=40, grace_ms=1000)
    for t in range(0, 3000, 100):
        lum = 10 if (t // 100) % 3 == 0 else 120
        assert not mon.update(lum, True, t).is_low
