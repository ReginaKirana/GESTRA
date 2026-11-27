"""macOS privacy permission checks (Camera, Microphone, Accessibility). Never raises.

Note: when launched from a terminal, macOS grants permissions to the terminal app
(Terminal, iTerm, VS Code), not to Python itself.
"""

from __future__ import annotations

import ctypes
import logging
import sys
from dataclasses import dataclass
from enum import StrEnum

log = logging.getLogger(__name__)

_AVFOUNDATION = "/System/Library/Frameworks/AVFoundation.framework"
_APP_SERVICES = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
_MEDIA_VIDEO = "vide"  # AVMediaTypeVideo
_MEDIA_AUDIO = "soun"  # AVMediaTypeAudio


class PermissionStatus(StrEnum):
    """Authorization state of one permission."""

    GRANTED = "diizinkan"
    DENIED = "ditolak"
    NOT_DETERMINED = "belum ditanyakan"
    RESTRICTED = "dibatasi"
    UNKNOWN = "tidak diketahui"


_AV_STATUS = {
    0: PermissionStatus.NOT_DETERMINED,
    1: PermissionStatus.RESTRICTED,
    2: PermissionStatus.DENIED,
    3: PermissionStatus.GRANTED,
}

_GUIDE = {
    "Kamera": "Pengaturan Sistem > Privasi & Keamanan > Kamera",
    "Mikrofon": "Pengaturan Sistem > Privasi & Keamanan > Mikrofon",
    "Aksesibilitas": "Pengaturan Sistem > Privasi & Keamanan > Aksesibilitas",
}


@dataclass(frozen=True, slots=True)
class PermissionReport:
    """Result of all permission checks."""

    camera: PermissionStatus
    microphone: PermissionStatus
    accessibility: PermissionStatus

    def messages(self, include_microphone: bool = False) -> list[str]:
        """Indonesian guidance for every needed permission that is not granted."""
        checks = [("Kamera", self.camera), ("Aksesibilitas", self.accessibility)]
        if include_microphone:
            checks.append(("Mikrofon", self.microphone))
        out = []
        for label, status in checks:
            if status is PermissionStatus.GRANTED:
                continue
            hint = _GUIDE[label]
            if status is PermissionStatus.NOT_DETERMINED:
                out.append(f"Izin {label} {status.value}: macOS akan meminta izin, pilih Izinkan.")
            else:
                out.append(
                    f"Izin {label} {status.value}. Aktifkan untuk aplikasi terminal Anda "
                    f"di {hint}, lalu jalankan ulang."
                )
        return out


def _av_authorization(media_type: str) -> PermissionStatus:
    try:
        import objc

        objc.loadBundle("AVFoundation", {}, bundle_path=_AVFOUNDATION)
        device = objc.lookUpClass("AVCaptureDevice")
        return _AV_STATUS.get(
            int(device.authorizationStatusForMediaType_(media_type)), PermissionStatus.UNKNOWN
        )
    except Exception as exc:  # noqa: BLE001
        log.debug("Cek izin AVFoundation gagal: %s", exc)
        return PermissionStatus.UNKNOWN


def camera_status() -> PermissionStatus:
    """Camera authorization for this process (or its host terminal)."""
    return _av_authorization(_MEDIA_VIDEO)


def microphone_status() -> PermissionStatus:
    """Microphone authorization for this process (or its host terminal)."""
    return _av_authorization(_MEDIA_AUDIO)


def accessibility_status(prompt: bool = False) -> PermissionStatus:
    """Accessibility (input control) trust; `prompt=True` opens the macOS request dialog."""
    try:
        lib = ctypes.cdll.LoadLibrary(_APP_SERVICES)
        if prompt:
            import objc
            from Foundation import NSDictionary

            options = NSDictionary.dictionaryWithObject_forKey_(True, "AXTrustedCheckOptionPrompt")
            fn = lib.AXIsProcessTrustedWithOptions
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_bool
            trusted = bool(fn(objc.pyobjc_id(options)))
        else:
            fn = lib.AXIsProcessTrusted
            fn.restype = ctypes.c_bool
            trusted = bool(fn())
        return PermissionStatus.GRANTED if trusted else PermissionStatus.DENIED
    except Exception as exc:  # noqa: BLE001
        log.debug("Cek izin Aksesibilitas gagal: %s", exc)
        return PermissionStatus.UNKNOWN


def check_permissions(prompt_accessibility: bool = False) -> PermissionReport:
    """Check every permission GESTRA needs; safe on non-macOS (returns UNKNOWN)."""
    if sys.platform != "darwin":
        unknown = PermissionStatus.UNKNOWN
        return PermissionReport(unknown, unknown, unknown)
    return PermissionReport(
        camera=camera_status(),
        microphone=microphone_status(),
        accessibility=accessibility_status(prompt=prompt_accessibility),
    )
