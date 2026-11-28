"""Fixed macros: named sequences of other executor tools.

Macros are defined HERE (executor side) and nowhere else. The agent / LLM can only pick
a macro by name; it cannot define or change the steps. The executor expands a macro into
its steps before running, and every step is validated, risk-assessed, and (if risky)
stopped at the safety gate on its own, exactly like a step the user asked for directly.
Steps that change system settings (Do Not Disturb) come last so that a cancelled or
failed confirmation does not skip the harmless steps. If a harmless step FAILS (e.g. an
app is not installed) the executor warns and continues with the next macro step; a
cancelled confirmation or a failed risky step still stops the rest.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from core.events import ActionResult, ActionStatus
from executor.registry import Prepared, ToolContext

MACRO_TOOL = "run_macro"

Step = tuple[str, Mapping[str, Any]]


@dataclass(frozen=True, slots=True)
class Macro:
    """A named, fixed sequence of tool calls."""

    name: str
    label: str
    steps: tuple[Step, ...]


def _m(name: str, label: str, *steps: tuple[str, dict[str, Any]]) -> Macro:
    return Macro(name, label, tuple((tool, MappingProxyType(dict(a))) for tool, a in steps))


_DND_ON = ("set_do_not_disturb", {"enabled": True})

MACROS: Mapping[str, Macro] = MappingProxyType(
    {
        m.name: m
        for m in (
            _m(
                "mode_kerja",
                "Mode kerja",
                ("open_app", {"name": "Calendar"}),
                ("open_app", {"name": "Notes"}),
            ),
            _m(
                "mode_fokus",
                "Mode fokus",
                ("quit_app", {"name": "Messages"}),
                ("quit_app", {"name": "Slack"}),
                _DND_ON,
            ),
            _m(
                "mode_presentasi",
                "Mode presentasi",
                ("open_app", {"name": "Keynote"}),
                ("press_shortcut", {"shortcut": "fullscreen"}),
                _DND_ON,
            ),
            _m(
                "mode_kuliah",
                "Mode kuliah",
                ("open_app", {"name": "Safari"}),  # built into macOS: always available
                ("open_app", {"name": "Notes"}),
                _DND_ON,
            ),
        )
    }
)

if any(tool == MACRO_TOOL for m in MACROS.values() for tool, _ in m.steps):  # pragma: no cover
    raise RuntimeError("Macros must not contain other macros")


def prepare_run_macro(args: dict[str, Any], ctx: ToolContext) -> Prepared:
    """Describe a macro. The executor expands macros into steps; this never runs them."""
    macro = MACROS[args["name"]]

    def run() -> ActionResult:
        return ActionResult(ActionStatus.FAILED, "Makro harus dijalankan lewat executor")

    steps = tuple(f"{tool}({', '.join(map(str, a.values()))})" for tool, a in macro.steps)
    return Prepared(f"Makro {macro.label}", run, steps)
