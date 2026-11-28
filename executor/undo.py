"""In-memory undo stack for reversible actions (e.g. file moves)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

from core.events import ActionResult


@dataclass(frozen=True, slots=True)
class UndoEntry:
    """A reversible action: `revert()` restores the previous state."""

    description: str
    revert: Callable[[], ActionResult]


class UndoStack:
    """Bounded LIFO of `UndoEntry`."""

    def __init__(self, limit: int = 20) -> None:
        self.limit = limit
        self._items: list[UndoEntry] = []
        self._lock = threading.Lock()

    def push(self, entry: UndoEntry) -> None:
        """Add an entry, dropping the oldest beyond `limit`."""
        with self._lock:
            self._items.append(entry)
            del self._items[: -self.limit]

    def peek(self) -> UndoEntry | None:
        """Most recent entry without removing it."""
        with self._lock:
            return self._items[-1] if self._items else None

    def pop(self) -> UndoEntry | None:
        """Remove and return the most recent entry."""
        with self._lock:
            return self._items.pop() if self._items else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
