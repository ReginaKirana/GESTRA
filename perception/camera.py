"""OpenCV webcam capture on a background thread (latest-frame only) + luminance check.

Frames stay in memory: they are never written to disk, logged, or sent anywhere.
"""

from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

from core.config import Config
from core.events import CameraFrame

log = logging.getLogger(__name__)

_LUMA_SAMPLE_SIZE = (64, 36)


class CameraError(RuntimeError):
    """Camera could not be opened or stopped delivering frames."""


def mean_luminance(image: np.ndarray) -> float:
    """Mean luma (0-255) of an RGB/BGR/gray image, computed on a tiny downsample."""
    small = cv2.resize(image, _LUMA_SAMPLE_SIZE, interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    return float(small.mean())


class Camera:
    """Threaded capture that always exposes only the most recent frame (low latency)."""

    def __init__(self, index: int, width: int, height: int, fps: int, mirror: bool = True) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.mirror = mirror
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._cond = threading.Condition()
        self._latest: CameraFrame | None = None
        self._count = 0
        self._last_returned = -1
        self._error: str | None = None

    @classmethod
    def from_config(cls, cfg: Config) -> Camera:
        """Build a camera from configuration."""
        return cls(cfg.camera_index, cfg.camera_width, cfg.camera_height, cfg.camera_fps)

    def start(self, first_frame_timeout_s: float = 5.0) -> None:
        """Open the device and start the capture thread; raises `CameraError`."""
        cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            raise CameraError(
                f"Kamera #{self.index} tidak bisa dibuka. Pastikan izin Kamera sudah diberikan "
                "untuk aplikasi terminal ini (Pengaturan Sistem > Privasi & Keamanan > Kamera), "
                "lalu jalankan ulang."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="gestra-camera", daemon=True)
        self._thread.start()

        if self.read(timeout_s=first_frame_timeout_s, newer_than=-1) is None:
            self.stop()
            raise CameraError(
                self._error
                or "Kamera terbuka tetapi tidak mengirim frame. Tutup aplikasi lain yang memakai "
                "kamera, periksa izin Kamera, lalu coba lagi."
            )
        log.info(
            "Kamera aktif: %dx%d @ %.0f fps (diminta %dx%d @ %d)",
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            cap.get(cv2.CAP_PROP_FPS),
            self.width,
            self.height,
            self.fps,
        )

    def _loop(self) -> None:
        assert self._cap is not None
        failures = 0
        while self._running:
            ok, bgr = self._cap.read()
            ts = time.perf_counter()
            if not ok or bgr is None:
                failures += 1
                if failures > 50:
                    self._error = "Kamera berhenti mengirim frame."
                    break
                time.sleep(0.01)
                continue
            failures = 0
            if self.mirror:
                bgr = cv2.flip(bgr, 1)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frame = CameraFrame(
                image_rgb=rgb, timestamp_s=ts, index=self._count, luminance=mean_luminance(rgb)
            )
            with self._cond:
                self._latest = frame
                self._count += 1
                self._cond.notify_all()
        with self._cond:
            self._running = False
            self._cond.notify_all()

    def read(self, timeout_s: float = 1.0, newer_than: int | None = None) -> CameraFrame | None:
        """Block until a frame with index > `newer_than` exists (default: last returned)."""
        deadline = time.monotonic() + timeout_s
        with self._cond:
            last = self._last_returned if newer_than is None else newer_than
            while self._latest is None or self._latest.index <= last:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._running:
                    return None
                self._cond.wait(remaining)
            self._last_returned = self._latest.index
            return self._latest

    @property
    def error(self) -> str | None:
        """Last fatal capture error, if any."""
        return self._error

    @property
    def running(self) -> bool:
        """True while the capture thread is delivering frames."""
        return self._running

    def stop(self) -> None:
        """Stop the capture thread and release the device."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
