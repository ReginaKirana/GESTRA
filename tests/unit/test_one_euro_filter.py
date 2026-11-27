"""Unit tests for perception.filters.OneEuroFilter."""

import math
import random

import pytest

from perception.filters import OneEuroFilter

FPS = 30.0
DT = 1.0 / FPS


def _run(f: OneEuroFilter, values: list[float]) -> list[float]:
    return [f(v, i * DT) for i, v in enumerate(values)]


def test_first_sample_passes_through() -> None:
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    assert f(42.0, 0.0) == 42.0
    assert f.value == 42.0


def test_constant_signal_stays_constant() -> None:
    out = _run(OneEuroFilter(1.0, 0.007), [5.0] * 50)
    assert all(v == pytest.approx(5.0) for v in out)


def test_reduces_jitter_on_noisy_static_signal() -> None:
    rng = random.Random(0)
    noisy = [100.0 + rng.gauss(0, 3.0) for _ in range(300)]
    out = _run(OneEuroFilter(min_cutoff=1.0, beta=0.0), noisy)

    def std(xs: list[float]) -> float:
        m = sum(xs) / len(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))

    assert std(out[30:]) < 0.5 * std(noisy[30:])


def test_converges_after_step() -> None:
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    out = _run(f, [0.0] + [10.0] * 90)  # 3 s at 30 fps
    assert 0.0 < out[1] < 10.0  # smoothed, not a jump
    assert out[-1] == pytest.approx(10.0, abs=0.01)


def test_higher_beta_reduces_lag_on_fast_motion() -> None:
    ramp = [i * 20.0 for i in range(30)]  # 600 units/s
    slow = _run(OneEuroFilter(min_cutoff=1.0, beta=0.0), ramp)[-1]
    fast = _run(OneEuroFilter(min_cutoff=1.0, beta=0.05), ramp)[-1]
    assert abs(ramp[-1] - fast) < abs(ramp[-1] - slow)


def test_non_increasing_timestamp_returns_previous_value() -> None:
    f = OneEuroFilter(1.0, 0.0)
    f(1.0, 1.0)
    second = f(5.0, 1.1)
    assert f(999.0, 1.1) == second
    assert f(999.0, 1.0) == second


def test_reset_forgets_history() -> None:
    f = OneEuroFilter(1.0, 0.0)
    _run(f, [0.0] * 10)
    f.reset()
    assert f.value is None
    assert f(50.0, 10.0) == 50.0


@pytest.mark.parametrize(
    "kwargs", [{"min_cutoff": 0}, {"d_cutoff": -1}, {"beta": -0.1}, {"min_cutoff": -2}]
)
def test_invalid_parameters_raise(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        OneEuroFilter(**kwargs)
