"""App, web, system, media, and message tools for macOS.

Every subprocess runs without a shell; user/LLM text reaches AppleScript only through
`argv` (never interpolated into script source), so it cannot inject code.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any
from urllib.parse import quote, quote_plus, urlparse

from core.events import ActionResult, ActionStatus
from executor.registry import Prepared, ToolContext, ToolError

log = logging.getLogger(__name__)

_CMD, _SHIFT, _CTRL, _ALT = 1 << 20, 1 << 17, 1 << 18, 1 << 19

# shortcut name -> (macOS virtual keycode, modifier flags)
SHORTCUTS: dict[str, tuple[int, int]] = {
    "new_tab": (17, _CMD),  # T
    "close_tab": (13, _CMD),  # W
    "copy": (8, _CMD),  # C
    "paste": (9, _CMD),  # V
    "select_all": (0, _CMD),  # A
    "reload": (15, _CMD),  # R
    "minimize": (46, _CMD),  # M
    "fullscreen": (3, _CMD | _CTRL),  # F
    "spotlight": (49, _CMD),  # Space
    "mission_control": (126, _CTRL),  # Up arrow
}
# NX_KEYTYPE_* auxiliary keys
MEDIA_KEYS: dict[str, int] = {
    "brightness_up": 2,
    "brightness_down": 3,
    "play_pause": 16,
    "next": 17,
    "previous": 18,
}
_PAYMENT_HINTS = re.compile(
    r"checkout|payment|pay\b|bayar|pembayaran|transfer|billing|purchase|beli|order", re.I
)
_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
_BULAN = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]  # fmt: skip


def _done(message: str) -> ActionResult:
    return ActionResult(ActionStatus.DONE, message)


def _failed(message: str) -> ActionResult:
    return ActionResult(ActionStatus.FAILED, message)


def _osascript(ctx: ToolContext, lines: list[str], *argv: str) -> bool:
    cmd = ["osascript"]
    for line in lines:
        cmd += ["-e", line]
    if argv:
        cmd += ["--", *argv]  # "--": arguments starting with "-" are not options
    result = ctx.runner(cmd)
    if result.returncode != 0:
        log.warning("osascript gagal: %s", (result.stderr or "").strip()[:200])
    return result.returncode == 0


class QuartzKeyPoster:
    """Posts keyboard shortcuts, media/brightness keys, and scroll via Quartz (needs AX)."""

    def __call__(self, kind: str, value: str) -> None:
        import Quartz

        if kind == "shortcut":
            keycode, flags = SHORTCUTS[value]
            for down in (True, False):
                ev = Quartz.CGEventCreateKeyboardEvent(None, keycode, down)
                Quartz.CGEventSetFlags(ev, flags)
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
        elif kind == "media":
            from AppKit import NSEvent

            key = MEDIA_KEYS[value]
            for down in (True, False):
                state = 0xA if down else 0xB
                ev = NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(  # noqa: E501
                    14, (0, 0), state << 8, 0, 0, None, 8, (key << 16) | (state << 8), -1
                )
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev.CGEvent())
        elif kind == "scroll":
            lines = 10 if value == "up" else -10
            ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 1, lines)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
        else:
            raise ToolError(f"jenis tombol tidak dikenal: {kind}")


def _post_keys(ctx: ToolContext, kind: str, value: str, times: int = 1) -> None:
    poster = ctx.key_poster or QuartzKeyPoster()
    for _ in range(times):
        poster(kind, value)


# ---------------------------------------------------------------------- app
def prepare_open_app(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Open or focus an application."""
    name = args["name"]

    def run() -> ActionResult:
        if ctx.runner(["open", "-a", name]).returncode != 0:
            return _failed(f"Aplikasi '{name}' tidak ditemukan")
        return _done(f"Membuka {name}")

    return Prepared(f"Buka aplikasi {name}", run)


def prepare_quit_app(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Quit an app gracefully (macOS still asks to save unsaved documents)."""
    name = args["name"]
    script = [
        "on run argv",
        "if application (item 1 of argv) is running then tell application (item 1 of argv) to quit",
        "end run",
    ]

    def run() -> ActionResult:
        if not _osascript(ctx, script, name):
            return _failed(f"Gagal menutup {name}")
        return _done(f"Menutup {name}")

    return Prepared(f"Tutup aplikasi {name}", run)


def prepare_force_quit_app(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Force quit (unsaved data is lost): risky."""
    name = args["name"]

    def run() -> ActionResult:
        if ctx.runner(["pkill", "-x", name]).returncode != 0:
            return _failed(f"Proses '{name}' tidak ditemukan")
        return _done(f"{name} dihentikan paksa")

    return Prepared(
        f"Paksa keluar {name}", run, ("Data yang belum disimpan di aplikasi ini akan hilang",)
    )


# ---------------------------------------------------------------------- web
def url_is_payment(args: dict[str, Any]) -> bool:
    """Dynamic risk: URLs that look like payments/transactions need confirmation."""
    return bool(_PAYMENT_HINTS.search(str(args.get("url", ""))))


def prepare_open_url(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Open an http(s) URL in the default browser."""
    url = args["url"]
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ToolError("Hanya URL http/https yang diizinkan")

    def run() -> ActionResult:
        ctx.runner(["open", url])
        return _done(f"Membuka {parsed.netloc}")

    return Prepared(f"Buka {url}", run)


def prepare_web_search(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Search the web (Google) in the default browser."""
    query = args["query"]
    url = "https://www.google.com/search?q=" + quote_plus(query)

    def run() -> ActionResult:
        ctx.runner(["open", url])
        return _done(f"Mencari: {query}")

    return Prepared(f"Cari '{query}' di web", run)


# ------------------------------------------------------------------- system
def prepare_volume_set(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Set output volume (0-100)."""
    level = int(args["level"])

    def run() -> ActionResult:
        _osascript(ctx, [f"set volume output volume {level}"])
        return _done(f"Volume {level}%")

    return Prepared(f"Atur volume ke {level}%", run)


def prepare_volume_change(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Change output volume by a relative amount."""
    delta = int(args["delta"])
    script = [
        "set v to output volume of (get volume settings)",
        f"set volume output volume (v + ({delta}))",
    ]

    def run() -> ActionResult:
        _osascript(ctx, script)
        return _done("Volume " + ("dinaikkan" if delta > 0 else "diturunkan"))

    return Prepared(f"Ubah volume {delta:+d}", run)


def prepare_volume_mute(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Mute or unmute output."""
    muted = bool(args["muted"])

    def run() -> ActionResult:
        _osascript(ctx, [f"set volume output muted {'true' if muted else 'false'}"])
        return _done("Suara dibisukan" if muted else "Suara dinyalakan")

    return Prepared("Bisukan suara" if muted else "Nyalakan suara", run)


def prepare_brightness_change(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Raise or lower display brightness with the brightness keys."""
    direction, steps = args["direction"], int(args.get("steps", 2))

    def run() -> ActionResult:
        _post_keys(ctx, "media", f"brightness_{direction}", steps)
        return _done("Kecerahan " + ("dinaikkan" if direction == "up" else "diturunkan"))

    return Prepared(f"Kecerahan {direction}", run)


def prepare_media_control(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Play/pause, next, previous via media keys."""
    action = args["action"]
    labels = {"play_pause": "Putar/jeda", "next": "Lagu berikutnya", "previous": "Lagu sebelumnya"}

    def run() -> ActionResult:
        _post_keys(ctx, "media", action)
        return _done(labels[action])

    return Prepared(labels[action], run)


def prepare_press_shortcut(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Press a whitelisted keyboard shortcut."""
    shortcut = args["shortcut"]

    def run() -> ActionResult:
        _post_keys(ctx, "shortcut", shortcut)
        return _done(f"Pintasan {shortcut}")

    return Prepared(f"Tekan pintasan {shortcut}", run)


def prepare_scroll_page(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Scroll the window under the cursor."""
    direction = args["direction"]

    def run() -> ActionResult:
        _post_keys(ctx, "scroll", direction)
        return _done("Gulir " + ("ke atas" if direction == "up" else "ke bawah"))

    return Prepared(f"Gulir {direction}", run)


def prepare_screenshot(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Save a screenshot of the screen to the Desktop (user-requested)."""

    def run() -> ActionResult:
        path = ctx.home / "Desktop" / f"GESTRA-{datetime.now():%Y%m%d-%H%M%S}.png"
        if ctx.runner(["screencapture", "-x", str(path)]).returncode != 0:
            return _failed("Tangkapan layar gagal (periksa izin Perekaman Layar)")
        return _done(f"Tangkapan layar disimpan: Desktop/{path.name}")

    return Prepared("Ambil tangkapan layar", run)


def prepare_sleep_display(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Put the display to sleep (locks if a password is required)."""

    def run() -> ActionResult:
        ctx.runner(["pmset", "displaysleepnow"])
        return _done("Layar dimatikan")

    return Prepared("Matikan layar", run)


def prepare_set_dark_mode(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Change the system appearance (a system setting: risky)."""
    enabled = bool(args["enabled"])
    script = [
        'tell application "System Events" to tell appearance preferences '
        f"to set dark mode to {'true' if enabled else 'false'}"
    ]

    def run() -> ActionResult:
        if not _osascript(ctx, script):
            return _failed("Gagal mengubah tampilan (periksa izin Otomatisasi)")
        return _done("Mode gelap aktif" if enabled else "Mode terang aktif")

    return Prepared("Ubah pengaturan sistem: " + ("mode gelap" if enabled else "mode terang"), run)


def prepare_set_do_not_disturb(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Turn Do Not Disturb on/off via a user-made Shortcuts.app shortcut (risky)."""
    enabled = bool(args["enabled"])
    name = ctx.dnd_shortcuts[0 if enabled else 1]

    def run() -> ActionResult:
        if ctx.runner(["shortcuts", "run", name]).returncode != 0:
            return _failed(
                f"Pintasan '{name}' tidak ditemukan. Buat di app Shortcuts: "
                "Atur Fokus > Jangan Ganggu > " + ("Nyala" if enabled else "Mati")
            )
        return _done("Jangan Ganggu " + ("aktif" if enabled else "dimatikan"))

    return Prepared(
        "Ubah pengaturan sistem: Jangan Ganggu " + ("nyala" if enabled else "mati"),
        run,
        (f"Menjalankan pintasan Shortcuts '{name}'",),
    )


def prepare_tell_time(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Answer with the current time (local, no action)."""
    return Prepared("Jam sekarang", lambda: _done(f"Sekarang pukul {datetime.now():%H.%M}"))


def prepare_tell_date(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Answer with today's date (local, no action)."""

    def run() -> ActionResult:
        now = datetime.now()
        return _done(
            f"Hari ini {_HARI[now.weekday()]}, {now.day} {_BULAN[now.month - 1]} {now.year}"
        )

    return Prepared("Tanggal hari ini", run)


def prepare_cursor_control(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Pause / resume / recalibrate / click at the head cursor (handled by the host app)."""
    action = args["action"]
    handler = ctx.host_handlers.get("cursor_control")

    def run() -> ActionResult:
        if handler is None:
            return _failed("Kendali kursor tidak tersedia")
        return handler(action)

    labels = {
        "pause": "Jeda kursor",
        "resume": "Lanjutkan kursor",
        "recalibrate": "Kalibrasi",
        "click": "Klik di posisi kursor",
    }
    return Prepared(labels[action], run)


# ------------------------------------------------------------------ message
def prepare_compose_email(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Open a new email DRAFT (nothing is sent)."""
    to = args.get("to", "")
    query = "&".join(f"{k}={quote(v)}" for k in ("subject", "body") if (v := args.get(k, "")))
    url = f"mailto:{quote(to, safe='@.+')}" + (f"?{query}" if query else "")

    def run() -> ActionResult:
        ctx.runner(["open", url])
        return _done("Draf email dibuka (belum dikirim)")

    return Prepared("Buat draf email" + (f" ke {to}" if to else ""), run)


def prepare_send_imessage(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Send an iMessage (risky: always gated)."""
    recipient, text = args["recipient"], args["text"]
    script = [
        "on run argv",
        'tell application "Messages"',
        "set svc to 1st account whose service type = iMessage",
        "send (item 2 of argv) to participant (item 1 of argv) of svc",
        "end tell",
        "end run",
    ]

    def run() -> ActionResult:
        if not _osascript(ctx, script, recipient, text):
            return _failed("Pesan gagal dikirim")
        return _done(f"Pesan terkirim ke {recipient}")

    return Prepared(f"Kirim iMessage ke {recipient}", run, (f"Isi: {text}",))
