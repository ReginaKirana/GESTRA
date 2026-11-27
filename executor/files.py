"""File tools. Deletion ALWAYS goes to the Trash via send2trash (never permanent).

All paths must resolve inside the user's home folder. Matching files are resolved once
in `prepare_*`, shown at the safety gate, and exactly that list is acted on.
"""

from __future__ import annotations

import fnmatch
import shutil
from pathlib import Path
from typing import Any

from send2trash import send2trash

from core.events import ActionResult, ActionStatus
from executor.registry import Prepared, ToolContext, ToolError
from executor.undo import UndoEntry

# Indonesian / English folder names -> path relative to home
FOLDER_ALIASES: dict[str, str] = {
    "unduhan": "Downloads",
    "downloads": "Downloads",
    "download": "Downloads",
    "dokumen": "Documents",
    "documents": "Documents",
    "desktop": "Desktop",
    "destop": "Desktop",
    "gambar": "Pictures",
    "foto": "Pictures",
    "pictures": "Pictures",
    "musik": "Music",
    "music": "Music",
    "film": "Movies",
    "video": "Movies",
    "movies": "Movies",
    "home": ".",
    "rumah": ".",
}

_PREVIEW = 8


def _done(message: str, undo: bool = False) -> ActionResult:
    return ActionResult(ActionStatus.DONE, message, undo_available=undo)


def resolve_folder(name: str, home: Path) -> Path:
    """Resolve an alias ("Unduhan") or a path to an existing folder inside `home`."""
    raw = name.strip()
    alias = FOLDER_ALIASES.get(raw.lower().removeprefix("folder ").strip())
    if alias is not None:
        candidate = home / alias
    else:
        p = Path(raw).expanduser()
        candidate = p if p.is_absolute() else home / p
    home_resolved = home.resolve()
    resolved = candidate.resolve()
    if resolved != home_resolved and home_resolved not in resolved.parents:
        raise ToolError(f"Folder di luar folder pengguna tidak diizinkan: {raw}")
    if not resolved.is_dir():
        raise ToolError(f"Folder tidak ditemukan: {raw}")
    return resolved


def _validate_pattern(pattern: str) -> str:
    pattern = pattern.strip() or "*"
    if "/" in pattern or "\\" in pattern or ".." in pattern:
        raise ToolError("Pola file tidak boleh berisi path")
    if not any(ch in pattern for ch in "*?[") and "." not in pattern:
        # "tmp" -> "*.tmp" (spoken commands often omit the wildcard)
        pattern = f"*.{pattern}"
    elif pattern.startswith(".") and not any(ch in pattern for ch in "*?["):
        pattern = f"*{pattern}"  # ".tmp" -> "*.tmp"
    return pattern


def match_files(folder: Path, pattern: str, limit: int) -> list[Path]:
    """Non-recursive files in `folder` matching `pattern` (hidden files only if asked)."""
    pattern = _validate_pattern(pattern)
    include_hidden = pattern.startswith(".")
    files = sorted(
        p
        for p in folder.iterdir()
        if p.is_file()
        and not p.is_symlink()
        and (include_hidden or not p.name.startswith("."))
        and fnmatch.fnmatch(p.name.lower(), pattern.lower())
    )
    if len(files) > limit:
        raise ToolError(
            f"{len(files)} file cocok, melebihi batas {limit}. Persempit pola file-nya."
        )
    return files


def _preview(files: list[Path]) -> tuple[str, ...]:
    names = [f.name for f in files[:_PREVIEW]]
    if len(files) > _PREVIEW:
        names.append(f"... dan {len(files) - _PREVIEW} file lainnya")
    return tuple(names)


def prepare_open_folder(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Open a folder in Finder."""
    folder = resolve_folder(args["folder"], ctx.home)

    def run() -> ActionResult:
        ctx.runner(["open", str(folder)])
        return _done(f"Membuka folder {folder.name or folder}")

    return Prepared(f"Buka folder {folder.name}", run)


def prepare_list_files(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Count/list matching files (read-only)."""
    folder = resolve_folder(args["folder"], ctx.home)
    files = match_files(folder, args.get("pattern", "*"), ctx.max_files)

    def run() -> ActionResult:
        if not files:
            return _done(f"Tidak ada file yang cocok di {folder.name}")
        return _done(f"{len(files)} file di {folder.name}: " + ", ".join(_preview(files)))

    return Prepared(f"Daftar file di {folder.name}", run)


def prepare_trash_files(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Move matching files to the Trash (risky: always gated)."""
    folder = resolve_folder(args["folder"], ctx.home)
    files = match_files(folder, args["pattern"], ctx.max_files)
    summary = f"Pindahkan {len(files)} file ke Trash dari {folder.name}"

    def run() -> ActionResult:
        moved = 0
        for f in files:
            if f.exists():
                send2trash(str(f))
                moved += 1
        return _done(
            f"{moved} file dipindahkan ke Trash (pulihkan lewat Finder > Trash > Kembalikan)"
        )

    noop = None if files else _done(f"Tidak ada file yang cocok di {folder.name}")
    return Prepared(summary, run, _preview(files), noop)


def _move_back(pairs: list[tuple[Path, Path]]) -> ActionResult:
    restored, skipped = 0, 0
    for src, dst in reversed(pairs):
        if dst.exists() and not src.exists():
            shutil.move(str(dst), str(src))
            restored += 1
        else:
            skipped += 1
    note = f", {skipped} dilewati" if skipped else ""
    return _done(f"{restored} file dikembalikan{note}")


def prepare_move_files(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Move matching files to another folder inside home (risky; undoable)."""
    folder = resolve_folder(args["folder"], ctx.home)
    dest = resolve_folder(args["destination"], ctx.home)
    if dest == folder:
        raise ToolError("Folder tujuan sama dengan folder asal")
    files = match_files(folder, args["pattern"], ctx.max_files)
    summary = f"Pindahkan {len(files)} file dari {folder.name} ke {dest.name}"

    def run() -> ActionResult:
        pairs: list[tuple[Path, Path]] = []
        skipped = 0
        for f in files:
            target = dest / f.name
            if not f.exists() or target.exists():
                skipped += 1
                continue
            shutil.move(str(f), str(target))
            pairs.append((f, target))
        if pairs:
            ctx.undo.push(
                UndoEntry(
                    f"kembalikan {len(pairs)} file dari {dest.name} ke {folder.name}",
                    lambda: _move_back(pairs),
                )
            )
        note = f", {skipped} dilewati (sudah ada di tujuan)" if skipped else ""
        return _done(f"{len(pairs)} file dipindahkan ke {dest.name}{note}", undo=bool(pairs))

    noop = None if files else _done(f"Tidak ada file yang cocok di {folder.name}")
    return Prepared(summary, run, _preview(files), noop)


def prepare_undo(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Undo the most recent reversible action (risky: it moves files again)."""
    entry = ctx.undo.peek()
    if entry is None:
        return Prepared(
            "Urungkan aksi terakhir",
            lambda: _done("Tidak ada aksi"),
            noop=_done("Tidak ada aksi yang bisa diurungkan"),
        )

    def run() -> ActionResult:
        if ctx.undo.peek() is not entry:  # history changed after the user confirmed
            return ActionResult(ActionStatus.FAILED, "Riwayat aksi berubah; urungkan dibatalkan")
        ctx.undo.pop()
        return entry.revert()

    return Prepared(f"Urungkan: {entry.description}", run)
