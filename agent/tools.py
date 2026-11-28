"""Tool declarations for the agent / Gemini function calling.

Each declaration exposes name, description, JSON schema, permission category, and the
`risky` flag. Category, risk, and schema are taken from the executor catalogue (the
single source of truth): the agent can describe tools, but cannot change their risk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.events import PermissionCategory
from executor.catalog import build_catalog
from executor.registry import ToolSpec

DESCRIPTIONS: dict[str, str] = {
    "open_app": "Membuka atau memfokuskan aplikasi macOS.",
    "quit_app": "Menutup aplikasi secara normal (macOS tetap menanyakan dokumen belum disimpan).",
    "force_quit_app": "Memaksa keluar aplikasi; data yang belum disimpan hilang.",
    "open_url": "Membuka alamat web http/https di browser.",
    "web_search": "Mencari di web dengan Google.",
    "open_folder": "Membuka folder di Finder.",
    "list_files": "Menampilkan file di sebuah folder yang cocok dengan pola.",
    "trash_files": "Memindahkan file yang cocok dengan pola ke Trash (bukan hapus permanen).",
    "move_files": "Memindahkan file yang cocok dengan pola ke folder lain.",
    "undo_last": "Mengurungkan aksi file terakhir yang bisa dibalik.",
    "volume_set": "Mengatur volume suara ke nilai tertentu.",
    "volume_change": "Menaikkan atau menurunkan volume suara.",
    "volume_mute": "Membisukan atau menyalakan suara.",
    "brightness_change": "Menaikkan atau menurunkan kecerahan layar.",
    "media_control": "Mengontrol pemutar media: putar/jeda, berikutnya, sebelumnya.",
    "press_shortcut": "Menekan pintasan keyboard yang diizinkan (tab baru, salin, tempel, dll.).",
    "scroll_page": "Menggulir halaman ke atas atau ke bawah.",
    "screenshot": "Mengambil tangkapan layar ke Desktop.",
    "sleep_display": "Mematikan/menidurkan layar.",
    "set_dark_mode": "Mengubah tampilan sistem ke mode gelap atau terang.",
    "set_do_not_disturb": "Menyalakan atau mematikan mode Jangan Ganggu (Fokus) macOS.",
    "tell_time": "Memberi tahu jam sekarang.",
    "tell_date": "Memberi tahu tanggal hari ini.",
    "cursor_control": (
        "Menjeda, melanjutkan, mengkalibrasi ulang kursor kepala GESTRA, atau klik kiri di "
        "posisi kursor."
    ),
    "compose_email": "Membuka draf email baru (tidak mengirim).",
    "send_imessage": "Mengirim pesan iMessage ke kontak.",
    "run_macro": (
        "Menjalankan makro tetap: mode_kerja (Kalender + Catatan), mode_fokus (tutup Pesan & "
        "Slack, Jangan Ganggu), mode_presentasi (Keynote layar penuh, Jangan Ganggu), "
        "mode_kuliah (Zoom + Notion, Jangan Ganggu)."
    ),
}


@dataclass(frozen=True, slots=True)
class ToolDeclaration:
    """Agent-facing description of one executor tool."""

    name: str
    description: str
    category: PermissionCategory
    risky: bool
    parameters: dict[str, Any]  # JSON schema


def json_schema(spec: ToolSpec) -> dict[str, Any]:
    """JSON schema for a tool's arguments (no additional properties allowed)."""
    props: dict[str, Any] = {}
    for name, p in spec.params.items():
        prop: dict[str, Any] = {"type": p.type, "description": p.description}
        if p.enum:
            prop["enum"] = list(p.enum)
        if p.minimum is not None:
            prop["minimum"] = p.minimum
        if p.maximum is not None:
            prop["maximum"] = p.maximum
        props[name] = prop
    return {
        "type": "object",
        "properties": props,
        "required": [n for n, p in spec.params.items() if p.required],
        "additionalProperties": False,
    }


def tool_declarations(catalog: dict[str, ToolSpec] | None = None) -> list[ToolDeclaration]:
    """All declarations, built from the executor catalogue."""
    catalog = catalog or build_catalog()
    return [
        ToolDeclaration(name, DESCRIPTIONS[name], spec.category, spec.risky, json_schema(spec))
        for name, spec in catalog.items()
    ]


def gemini_tools(declarations: list[ToolDeclaration]) -> list[Any]:
    """Convert declarations to `google.genai` `types.Tool` objects."""
    from google.genai import types

    funcs = []
    for d in declarations:
        params = d.parameters if d.parameters["properties"] else None
        funcs.append(
            types.FunctionDeclaration(
                name=d.name,
                description=f"[{d.category.value}] {d.description}",
                parameters_json_schema=params,
            )
        )
    return [types.Tool(function_declarations=funcs)]


def openai_tools(declarations: list[ToolDeclaration]) -> list[dict[str, Any]]:
    """OpenAI-compatible `tools` list (used for OpenRouter function calling)."""
    return [
        {
            "type": "function",
            "function": {
                "name": d.name,
                "description": f"[{d.category.value}] {d.description}",
                "parameters": d.parameters,
            },
        }
        for d in declarations
    ]
