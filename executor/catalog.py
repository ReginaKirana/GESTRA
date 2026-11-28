"""The tool catalogue: name -> category, `risky`, argument schema, implementation.

This is the single source of truth for risk. Risky = deleting/moving files, sending
messages, payments/transactions, changing system settings, force-quitting apps.
Macros are never risky themselves: the executor expands them and gates each step.
"""

from __future__ import annotations

from core.events import PermissionCategory as Cat
from executor import files, macros, system
from executor.registry import ParamSpec as P
from executor.registry import ToolSpec

_APP = {"name": P("string", "Nama aplikasi macOS, mis. 'Safari', 'Notion'")}
_FOLDER = P("string", "Nama folder: Unduhan, Dokumen, Desktop, Gambar, Musik, Film, atau path")
_PATTERN = P("string", "Pola nama file, mis. '*.tmp' atau 'laporan*.pdf'")


def build_catalog() -> dict[str, ToolSpec]:
    """Return all tools keyed by name."""
    specs = [
        # app
        ToolSpec("open_app", Cat.APP, False, _APP, system.prepare_open_app),
        ToolSpec("quit_app", Cat.APP, False, _APP, system.prepare_quit_app),
        ToolSpec("force_quit_app", Cat.APP, True, _APP, system.prepare_force_quit_app),
        # web
        ToolSpec(
            "open_url",
            Cat.WEB,
            False,
            {"url": P("string", "URL http/https")},
            system.prepare_open_url,
            risk_check=system.url_is_payment,
        ),
        ToolSpec(
            "web_search",
            Cat.WEB,
            False,
            {"query": P("string", "Kata kunci")},
            system.prepare_web_search,
        ),  # fmt: skip
        # file
        ToolSpec("open_folder", Cat.FILE, False, {"folder": _FOLDER}, files.prepare_open_folder),
        ToolSpec(
            "list_files",
            Cat.FILE,
            False,
            {"folder": _FOLDER, "pattern": P("string", _PATTERN.description, False, default="*")},
            files.prepare_list_files,
        ),
        ToolSpec(
            "trash_files",
            Cat.FILE,
            True,
            {"folder": _FOLDER, "pattern": _PATTERN},
            files.prepare_trash_files,
        ),
        ToolSpec(
            "move_files",
            Cat.FILE,
            True,
            {
                "folder": _FOLDER,
                "pattern": _PATTERN,
                "destination": P("string", "Folder tujuan (di dalam folder pengguna)"),
            },
            files.prepare_move_files,
        ),
        ToolSpec("undo_last", Cat.FILE, True, {}, files.prepare_undo),
        # system
        ToolSpec(
            "volume_set",
            Cat.SYSTEM,
            False,
            {"level": P("integer", "Volume 0-100", minimum=0, maximum=100)},
            system.prepare_volume_set,
        ),
        ToolSpec(
            "volume_change",
            Cat.SYSTEM,
            False,
            {"delta": P("integer", "Perubahan volume, -100..100", minimum=-100, maximum=100)},
            system.prepare_volume_change,
        ),
        ToolSpec(
            "volume_mute",
            Cat.SYSTEM,
            False,
            {"muted": P("boolean", "true = bisukan")},
            system.prepare_volume_mute,
        ),
        ToolSpec(
            "brightness_change",
            Cat.SYSTEM,
            False,
            {
                "direction": P("string", "Arah", enum=("up", "down")),
                "steps": P(
                    "integer", "Jumlah langkah 1-16", False, minimum=1, maximum=16, default=2
                ),
            },
            system.prepare_brightness_change,
        ),
        ToolSpec(
            "media_control",
            Cat.SYSTEM,
            False,
            {"action": P("string", "Aksi media", enum=("play_pause", "next", "previous"))},
            system.prepare_media_control,
        ),
        ToolSpec(
            "press_shortcut",
            Cat.SYSTEM,
            False,
            {"shortcut": P("string", "Pintasan keyboard", enum=tuple(system.SHORTCUTS))},
            system.prepare_press_shortcut,
        ),
        ToolSpec(
            "scroll_page",
            Cat.SYSTEM,
            False,
            {"direction": P("string", "Arah gulir", enum=("up", "down"))},
            system.prepare_scroll_page,
        ),
        ToolSpec("screenshot", Cat.SYSTEM, False, {}, system.prepare_screenshot),
        ToolSpec("sleep_display", Cat.SYSTEM, False, {}, system.prepare_sleep_display),
        ToolSpec(
            "set_dark_mode",
            Cat.SYSTEM,
            True,
            {"enabled": P("boolean", "true = mode gelap")},
            system.prepare_set_dark_mode,
        ),
        ToolSpec(
            "set_do_not_disturb",
            Cat.SYSTEM,
            True,
            {"enabled": P("boolean", "true = aktifkan Jangan Ganggu")},
            system.prepare_set_do_not_disturb,
        ),
        ToolSpec("tell_time", Cat.SYSTEM, False, {}, system.prepare_tell_time),
        ToolSpec("tell_date", Cat.SYSTEM, False, {}, system.prepare_tell_date),
        ToolSpec(
            "cursor_control",
            Cat.SYSTEM,
            False,
            {
                "action": P(
                    "string", "Kursor kepala", enum=("pause", "resume", "recalibrate", "click")
                )
            },
            system.prepare_cursor_control,
        ),
        # macro (not risky itself: every expanded step is assessed and gated on its own)
        ToolSpec(
            macros.MACRO_TOOL,
            Cat.MACRO,
            False,
            {"name": P("string", "Nama makro", enum=tuple(macros.MACROS))},
            macros.prepare_run_macro,
        ),
        # message
        ToolSpec(
            "compose_email",
            Cat.MESSAGE,
            False,
            {
                "to": P("string", "Alamat email penerima", False),
                "subject": P("string", "Subjek", False),
                "body": P("string", "Isi", False),
            },
            system.prepare_compose_email,
        ),
        ToolSpec(
            "send_imessage",
            Cat.MESSAGE,
            True,
            {
                "recipient": P("string", "Nomor telepon/email/nama kontak"),
                "text": P("string", "Isi pesan"),
            },
            system.prepare_send_imessage,
        ),
    ]
    return {s.name: s for s in specs}
