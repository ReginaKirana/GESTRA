"""Local audit log (JSON Lines). Records every action and every network send.

Never contains camera frames, audio, or secrets: binary values are dropped and keys that
look like credentials are masked.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_AUDIT_PATH = Path.home() / "Library" / "Application Support" / "GESTRA" / "audit.log"
_SECRET_HINTS = ("api_key", "apikey", "token", "secret", "password")


def _sanitize(value: Any) -> Any:
    if isinstance(value, bytes | bytearray | memoryview):
        return f"<biner {len(value)} byte dihapus>"
    if hasattr(value, "shape") and hasattr(value, "dtype"):  # numpy arrays (frames/audio)
        return "<array dihapus>"
    if isinstance(value, Mapping):
        return {
            str(k): "<rahasia>" if any(h in str(k).lower() for h in _SECRET_HINTS) else _sanitize(v)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple | set):
        return [_sanitize(v) for v in value]
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


class AuditLog:
    """Thread-safe append-only JSONL audit log."""

    def __init__(self, path: Path = DEFAULT_AUDIT_PATH) -> None:
        self.path = path
        self._lock = threading.Lock()

    def record(self, event: str, **fields: Any) -> dict[str, Any]:
        """Append one entry; failures are logged but never raised."""
        entry = {"ts": datetime.now().astimezone().isoformat(timespec="milliseconds")}
        entry["event"] = event
        entry.update(_sanitize(fields))
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError as exc:
                log.error("Gagal menulis audit log %s: %s", self.path, exc)
        return entry

    def entries(self) -> list[dict[str, Any]]:
        """Read all entries (for tests and diagnostics)."""
        if not self.path.is_file():
            return []
        with self.path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
