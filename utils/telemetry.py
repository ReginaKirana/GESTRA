"""Runtime telemetry: FPS, per-stage latency (ms, mean/p95), and process CPU%."""

from __future__ import annotations

import os
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import psutil


@dataclass(frozen=True, slots=True)
class StageStats:
    """Latency statistics of one stage over the rolling window."""

    last_ms: float
    mean_ms: float
    p95_ms: float
    count: int


@dataclass(frozen=True, slots=True)
class TelemetrySnapshot:
    """Point-in-time telemetry for the HUD."""

    fps: float
    stages: dict[str, StageStats]
    cpu_process: float  # % of one core (Activity Monitor style, can exceed 100)
    cpu_total: float  # % of the whole machine (cpu_process / logical cores)


class Telemetry:
    """Collects rolling latency samples and FPS; CPU is sampled at most once per second."""

    def __init__(self, window: int = 300, cpu_interval_s: float = 1.0) -> None:
        self.window = window
        self.cpu_interval_s = cpu_interval_s
        self._samples: dict[str, deque[float]] = {}
        self._all: dict[str, list[float]] = {}
        self._frame_times: deque[float] = deque(maxlen=60)
        self._proc = psutil.Process(os.getpid())
        self._proc.cpu_percent(None)  # prime
        self._cores = psutil.cpu_count(logical=True) or 1
        self._cpu_last_t = time.perf_counter()
        self._cpu = 0.0
        self._cpu_samples: list[float] = []

    def record(self, stage: str, ms: float) -> None:
        """Record one latency sample (milliseconds) for `stage`."""
        self._samples.setdefault(stage, deque(maxlen=self.window)).append(ms)
        self._all.setdefault(stage, []).append(ms)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time the enclosed block as stage `name`."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, (time.perf_counter() - start) * 1000.0)

    def tick_frame(self, t_s: float | None = None) -> None:
        """Mark one processed frame (for FPS) and refresh CPU if due."""
        now = time.perf_counter() if t_s is None else t_s
        self._frame_times.append(now)
        if now - self._cpu_last_t >= self.cpu_interval_s:
            self._cpu = self._proc.cpu_percent(None)
            self._cpu_samples.append(self._cpu)
            self._cpu_last_t = now

    @property
    def fps(self) -> float:
        """Frames per second over the last ~60 frames."""
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        return (len(self._frame_times) - 1) / span if span > 0 else 0.0

    @staticmethod
    def _stats(values: deque[float] | list[float]) -> StageStats:
        arr = np.fromiter(values, dtype=np.float64)
        return StageStats(
            last_ms=float(arr[-1]),
            mean_ms=float(arr.mean()),
            p95_ms=float(np.percentile(arr, 95)),
            count=int(arr.size),
        )

    def snapshot(self) -> TelemetrySnapshot:
        """Current FPS, rolling stage stats, and CPU."""
        stages = {k: self._stats(v) for k, v in self._samples.items() if v}
        return TelemetrySnapshot(self.fps, stages, self._cpu, self._cpu / self._cores)

    def summary(self) -> str:
        """Whole-session summary (all samples), e.g. for docs/benchmarks.md."""
        lines = ["Ringkasan telemetry sesi:"]
        for name, values in self._all.items():
            if values:
                s = self._stats(values)
                lines.append(
                    f"  {name:<8} mean {s.mean_ms:6.1f} ms | p95 {s.p95_ms:6.1f} ms | n={s.count}"
                )
        if self._cpu_samples:
            mean_cpu = float(np.mean(self._cpu_samples))
            lines.append(
                f"  CPU proses rata-rata {mean_cpu:.1f}% (1 core) = "
                f"{mean_cpu / self._cores:.1f}% dari {self._cores} core"
            )
        return "\n".join(lines)
