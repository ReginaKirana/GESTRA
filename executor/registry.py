"""Authoritative tool registry: argument schema, permission category, and `risky` flag.

The executor (not the LLM, not the router) decides whether a tool is risky. Arguments
are validated strictly: unknown keys (e.g. an LLM adding `"confirmed": true`) are rejected.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from core.events import ActionResult, PermissionCategory
from executor.undo import UndoStack

ParamType = Literal["string", "integer", "number", "boolean"]


class ToolError(ValueError):
    """Invalid tool name or arguments (the action is rejected, never executed)."""


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """One argument of a tool."""

    type: ParamType
    description: str
    required: bool = True
    enum: tuple[str, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None
    default: Any = None


@dataclass(frozen=True, slots=True)
class Prepared:
    """A fully resolved action: what the user confirms is exactly what `run` does."""

    summary: str
    run: Callable[[], ActionResult]
    details: tuple[str, ...] = ()
    noop: ActionResult | None = None  # set when there is nothing to do (skip the gate)


Runner = Callable[[list[str]], "subprocess.CompletedProcess[str]"]


def default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a command without a shell (no injection), with a timeout."""
    return subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)


@dataclass
class ToolContext:
    """Dependencies shared by tool implementations (swappable in tests)."""

    home: Path = field(default_factory=Path.home)
    runner: Runner = default_runner
    undo: UndoStack = field(default_factory=UndoStack)
    max_files: int = 200
    host_handlers: dict[str, Callable[..., ActionResult]] = field(default_factory=dict)
    key_poster: Callable[..., None] | None = None  # Quartz keyboard/media events
    # Shortcuts.app shortcut names that turn Do Not Disturb on / off.
    dnd_shortcuts: tuple[str, str] = ("GESTRA Fokus Nyala", "GESTRA Fokus Mati")


PrepareFn = Callable[[dict[str, Any], ToolContext], Prepared]


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Definition of one executor tool."""

    name: str
    category: PermissionCategory
    risky: bool
    params: Mapping[str, ParamSpec]
    prepare: PrepareFn
    risk_check: Callable[[dict[str, Any]], bool] | None = None  # extra dynamic risk

    def is_risky(self, args: dict[str, Any]) -> bool:
        """Static risk OR dynamic risk for these (validated) arguments."""
        return self.risky or (self.risk_check is not None and self.risk_check(args))


def _coerce(name: str, spec: ParamSpec, value: Any) -> Any:
    if spec.type == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in {"true", "false"}:
            return value.lower() == "true"
        raise ToolError(f"argumen '{name}' harus boolean")
    if spec.type in ("integer", "number"):
        if isinstance(value, bool):
            raise ToolError(f"argumen '{name}' harus angka")
        try:
            num = float(value)
        except (TypeError, ValueError) as exc:
            raise ToolError(f"argumen '{name}' harus angka") from exc
        if spec.type == "integer":
            if num != int(num):
                raise ToolError(f"argumen '{name}' harus bilangan bulat")
            num = int(num)
        if spec.minimum is not None and num < spec.minimum:
            raise ToolError(f"argumen '{name}' minimal {spec.minimum:g}")
        if spec.maximum is not None and num > spec.maximum:
            raise ToolError(f"argumen '{name}' maksimal {spec.maximum:g}")
        return num
    if not isinstance(value, str):
        raise ToolError(f"argumen '{name}' harus teks")
    value = value.strip()
    if spec.enum is not None and value not in spec.enum:
        raise ToolError(f"argumen '{name}' harus salah satu dari {', '.join(spec.enum)}")
    if len(value) > 2000:
        raise ToolError(f"argumen '{name}' terlalu panjang")
    return value


def validate_args(spec: ToolSpec, args: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate and coerce arguments; raises `ToolError`."""
    unknown = sorted(set(args) - set(spec.params))
    if unknown:
        raise ToolError(f"argumen tidak dikenal untuk {spec.name}: {', '.join(unknown)}")
    out: dict[str, Any] = {}
    for name, pspec in spec.params.items():
        if name not in args or args[name] is None or args[name] == "":
            if pspec.required:
                raise ToolError(f"argumen '{name}' wajib untuk {spec.name}")
            if pspec.default is not None:
                out[name] = pspec.default
            continue
        out[name] = _coerce(name, pspec, args[name])
    return out
