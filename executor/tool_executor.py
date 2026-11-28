"""Tool executor: validate -> assess risk -> (safety gate) -> run -> audit (+ undo).

The gate decision is taken here, from the catalogue. Nothing inside an `ActionRequest`
(which may come from an LLM) can mark an action as safe or pre-confirmed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from core.events import ActionRequest, ActionResult, ActionStatus, PermissionCategory
from executor.audit import AuditLog
from executor.macros import MACRO_TOOL, MACROS
from executor.registry import Prepared, ToolContext, ToolError, ToolSpec, validate_args
from executor.safety_gate import SafetyGate

log = logging.getLogger(__name__)

StepCallback = Callable[[int, ActionStatus, str], None]


@dataclass(frozen=True, slots=True)
class Assessment:
    """Executor-side risk decision for one request."""

    spec: ToolSpec
    args: dict
    category: PermissionCategory
    risky: bool


class ToolExecutor:
    """Runs `ActionRequest`s safely."""

    def __init__(
        self,
        catalog: dict[str, ToolSpec],
        gate: SafetyGate,
        audit: AuditLog,
        ctx: ToolContext | None = None,
    ) -> None:
        self.catalog = catalog
        self.gate = gate
        self.audit = audit
        self.ctx = ctx or ToolContext()

    def assess(self, request: ActionRequest) -> Assessment:
        """Validate the request and decide risk; raises `ToolError` for unknown/invalid."""
        spec = self.catalog.get(request.tool)
        if spec is None:
            raise ToolError(f"Tool tidak dikenal: {request.tool}")
        args = validate_args(spec, request.args)
        return Assessment(spec, args, spec.category, spec.is_risky(args))

    def expand(self, steps: Sequence[ActionRequest]) -> list[ActionRequest]:
        """Replace valid `run_macro` steps with the macro's fixed steps (executor-defined).

        Invalid macro requests are kept as-is so that `execute` rejects and audits them.
        """
        out: list[ActionRequest] = []
        for step in steps:
            if step.tool != MACRO_TOOL or MACRO_TOOL not in self.catalog:
                out.append(step)
                continue
            try:
                args = validate_args(self.catalog[MACRO_TOOL], step.args)
            except ToolError:
                out.append(step)
                continue
            out += [
                ActionRequest(tool, dict(a), step.origin, step.utterance, macro=args["name"])
                for tool, a in MACROS[args["name"]].steps
            ]
        return out

    def _execute_macro(self, request: ActionRequest) -> ActionResult:
        steps = self.expand([request])
        if len(steps) == 1 and steps[0] is request:  # invalid macro name/arguments
            return self._reject(request)
        self.audit.record(
            "makro_diurai",
            tool=request.tool,
            origin=request.origin,
            args=dict(request.args),
            steps=[s.tool for s in steps],
        )
        results = self.execute_plan(steps)
        if any(r.status is ActionStatus.SKIPPED for r in results):  # stopped early
            return next(r for r in results if not r.ok)
        failed = [r for r in results if r.status is ActionStatus.FAILED]
        if failed:
            return ActionResult(
                ActionStatus.DONE,
                f"Makro selesai dengan {len(failed)} peringatan: "
                + "; ".join(r.message for r in failed),
            )
        return ActionResult(ActionStatus.DONE, f"Makro selesai ({len(results)} langkah)")

    def _continue_after(self, step: ActionRequest, result: ActionResult) -> bool:
        """True if a failed macro step may be skipped (failed, not cancelled, not risky)."""
        if not step.macro or result.status is not ActionStatus.FAILED:
            return False
        try:
            risky = self.assess(step).risky
        except ToolError:
            return False
        if not risky:
            self.audit.record(
                "makro_lanjut", tool=step.tool, macro=step.macro, reason=result.message
            )
        return not risky

    def _reject(self, request: ActionRequest) -> ActionResult:
        base = {"tool": request.tool, "origin": request.origin, "utterance": request.utterance}
        try:
            self.assess(request)
            reason = "makro tidak valid"
        except ToolError as exc:
            reason = str(exc)
        self.audit.record("ditolak", **base, args=dict(request.args), reason=reason)
        return ActionResult(ActionStatus.FAILED, reason)

    def execute(
        self, request: ActionRequest, on_status: Callable[[ActionStatus, str], None] | None = None
    ) -> ActionResult:
        """Execute one request (blocking at the gate if risky). Macros run step by step."""
        if request.tool == MACRO_TOOL:
            return self._execute_macro(request)

        def report(status: ActionStatus, msg: str) -> None:
            if on_status is not None:
                on_status(status, msg)

        base = {"tool": request.tool, "origin": request.origin, "utterance": request.utterance}
        try:
            a = self.assess(request)
            prepared: Prepared = a.spec.prepare(a.args, self.ctx)
        except ToolError as exc:
            self.audit.record("ditolak", **base, args=dict(request.args), reason=str(exc))
            return ActionResult(ActionStatus.FAILED, str(exc))

        fields = {**base, "args": a.args, "category": a.category.value, "risky": a.risky}
        self.audit.record("diminta", **fields, summary=prepared.summary)

        if prepared.noop is not None:
            self.audit.record("tidak_ada_aksi", **fields, message=prepared.noop.message)
            return prepared.noop

        if a.risky:
            report(ActionStatus.AWAITING_CONFIRMATION, prepared.summary)
            self.audit.record("konfirmasi_diminta", **fields, details=list(prepared.details))
            decision = self.gate.confirm(request.tool, prepared.summary, prepared.details)
            self.audit.record(
                "dikonfirmasi" if decision.approved else "dibatalkan",
                **fields,
                reason=decision.reason,
                source=decision.source.value if decision.source else None,
            )
            if not decision.approved:
                msg = (
                    "Waktu konfirmasi habis: dibatalkan"
                    if decision.reason == "timeout"
                    else ("Dibatalkan")
                )
                return ActionResult(ActionStatus.CANCELLED, msg)

        report(ActionStatus.RUNNING, prepared.summary)
        try:
            result = prepared.run()
        except Exception as exc:  # noqa: BLE001 - tool failures must not crash the agent
            log.exception("Tool %s gagal", request.tool)
            result = ActionResult(ActionStatus.FAILED, f"Gagal: {exc}")
        self.audit.record(
            "dijalankan" if result.ok else "gagal",
            **fields,
            message=result.message,
            undo_available=result.undo_available,
        )
        return result

    def execute_plan(
        self, steps: Sequence[ActionRequest], on_step: StepCallback | None = None
    ) -> list[ActionResult]:
        """Run steps in order; stop at the first cancelled/failed step (rest = skipped).

        Macros are expanded first, so `on_step` indices refer to `expand(steps)`.
        Exception: a non-risky macro step that FAILED (e.g. app not installed) is skipped
        with a warning and the macro continues. A cancellation always stops the plan.
        """
        steps = self.expand(steps)
        results: list[ActionResult] = []
        for i, step in enumerate(steps):

            def status_cb(status: ActionStatus, msg: str, i: int = i) -> None:
                if on_step is not None:
                    on_step(i, status, msg)

            result = self.execute(step, status_cb)
            status_cb(result.status, result.message)
            results.append(result)
            if not result.ok and not self._continue_after(step, result):
                for j in range(i + 1, len(steps)):
                    skipped = ActionResult(ActionStatus.SKIPPED, "Dilewati")
                    results.append(skipped)
                    if on_step is not None:
                        on_step(j, ActionStatus.SKIPPED, "Dilewati")
                break
        return results
