"""Hybrid router: offline matcher first, Gemini second (never in offline mode).

Multi-step commands ("... lalu ...") are split; if every part matches offline, the
whole plan runs offline. Otherwise the full sentence goes to Gemini, whose function
calls become an ordered list of `ActionRequest`s.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from agent.gemini_client import (
    FALLBACK_MESSAGE,
    GeminiClient,
    GeminiError,
    OfflineModeError,
)
from agent.offline_matcher import OfflineMatcher
from core.events import ActionRequest, CommandIntent

log = logging.getLogger(__name__)

_SPLIT = re.compile(
    r"\s*(?:,\s*)?\b(?:lalu|kemudian|terus|setelah itu|habis itu|dan juga)\b\s*", re.I
)


@dataclass(frozen=True, slots=True)
class RoutePlan:
    """Result of routing one command."""

    origin: str  # "offline" | "gemini" | "none"
    steps: tuple[ActionRequest, ...] = field(default_factory=tuple)
    message: str = ""
    score: float = 0.0


def split_steps(text: str) -> list[str]:
    """Split a multi-step command on Indonesian sequence words."""
    return [p.strip(" ,.") for p in _SPLIT.split(text) if p.strip(" ,.")]


class Router:
    """Routes a `CommandIntent` to an executable plan."""

    def __init__(
        self,
        matcher: OfflineMatcher,
        gemini: GeminiClient | None,
        threshold: float,
        offline_mode: bool,
    ) -> None:
        self.matcher = matcher
        self.gemini = gemini
        self.threshold = threshold
        self.offline_mode = offline_mode

    def route_offline(self, text: str) -> RoutePlan | None:
        """Plan entirely offline, or None if any part is not recognised."""
        steps: list[ActionRequest] = []
        scores: list[float] = []
        for part in split_steps(text) or [text]:
            match = self.matcher.match(part)
            if match is None or match.score < self.threshold:
                return None
            scores.append(match.score)
            steps += [ActionRequest(t, a, "offline", part) for t, a in match.actions]
        if not steps:
            return None
        return RoutePlan("offline", tuple(steps), score=min(scores))

    def route(self, intent: CommandIntent, audio_wav: bytes | None = None) -> RoutePlan:
        """Offline first; then Gemini unless offline mode is on."""
        text = intent.text.strip()
        if not text:
            return RoutePlan("none", message="Tidak ada suara yang terdengar.")

        plan = self.route_offline(text)
        if plan is not None:
            return plan

        if self.offline_mode or self.gemini is None:
            return RoutePlan(
                "none", message="Mode offline: perintah tidak ada di daftar perintah offline."
            )

        try:
            result = self.gemini.plan(text, audio_wav)
        except OfflineModeError:
            return RoutePlan("none", message="Mode offline aktif.")
        except GeminiError as exc:
            return RoutePlan("none", message=str(exc))

        if not result.calls:
            return RoutePlan("gemini", message=result.text or FALLBACK_MESSAGE)
        steps = tuple(ActionRequest(name, args, "gemini", text) for name, args in result.calls)
        return RoutePlan("gemini", steps, message=result.text)
