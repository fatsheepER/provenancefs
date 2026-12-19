"""Shared step lifecycle closure arbitration and official Harbor progression semantics.

Part of the A0/A1 shared step-lifecycle architecture (`TB4-R3-7.1`):
- `StepClosureArbiter`: single-commit thread-safe arbiter resolving concurrent step
  termination signals (`FINALIZED` vs `STEP_TIMEOUT` vs operator `SEGMENT_WALL_TIMEOUT`
  vs `HOLD` / `OPERATOR_STOP` / `TOKEN_FUSE` / `WORKER_ISOLATED` / `FAILED`).
  Guarantees at most ONE closure decision per step so a racing `board finalize` and
  step/segment deadline can never produce split-brain state.
- `evaluate_harbor_step_progression`: codifies the official `harbor-framework/harbor@3e5af0b`
  multi-step closure, grading, `min_reward`, and progression rules:
  - `src/harbor/models/trial/error_policy.py:92-104`:
    `AgentTimeoutError -> ErrorPolicy(should_retry=False, should_grade=True, has_valid_reward=True)`
  - `src/harbor/trial/trial.py:900-949` (`_run_step_verifier`):
    grades after `AgentTimeoutError` because `policy.should_grade` is `True`
  - `src/harbor/trial/multi_step.py:193-233` (`_should_stop_after_step`):
    stops early if verifier produced no result after an exception, or if `min_reward` is
    configured and failed; otherwise advances to Step `k+1` with a fresh step budget.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pf_runner.contracts import PauseReason, utc_now_iso

# Step statuses representing an officially closed step (never re-run on `--resume`).
OFFICIAL_CLOSED_STEP_STATUSES: frozenset[str] = frozenset(
    {"completed", "min_reward_failed", "step_timeout"}
)
# Step statuses where agent execution is closed (including pending/quarantined verification).
CLOSED_AGENT_STEP_STATUSES: frozenset[str] = OFFICIAL_CLOSED_STEP_STATUSES | frozenset(
    {"verification_pending"}
)


class StepClosureKind(StrEnum):
    """Canonical single-commit closure classification for an active step."""

    FINALIZED = "finalized"
    STEP_TIMEOUT = "step_timeout"
    SEGMENT_WALL_TIMEOUT = "wall_timeout"
    HOLD = "hold"
    OPERATOR_STOP = "operator_stop"
    TOKEN_FUSE = "token_fuse"
    WORKER_ISOLATED = "worker_isolated"
    FAILED = "failed"

    @property
    def is_official_step_closure(self) -> bool:
        """Return True iff this closure ends Step `k` officially (eligible for grading & progression)."""
        return self in (StepClosureKind.FINALIZED, StepClosureKind.STEP_TIMEOUT)

    @property
    def pauses_run_segment(self) -> bool:
        """Return True iff this closure stops the current run segment instead of advancing to Step `k+1`."""
        return not self.is_official_step_closure


@dataclass(frozen=True, slots=True)
class StepClosureDecision:
    """Immutable winning closure decision committed by `StepClosureArbiter`."""

    step_index: int
    step_name: str
    kind: StepClosureKind
    reason: str
    detail: str = ""
    trunk_version: str = ""
    acceptance_epoch: int | None = None
    finalized_by: str | None = None
    committed_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": int(self.step_index),
            "step_name": self.step_name,
            "kind": str(self.kind),
            "reason": self.reason,
            "detail": self.detail,
            "trunk_version": self.trunk_version or None,
            "acceptance_epoch": self.acceptance_epoch,
            "finalized_by": self.finalized_by,
            "committed_at": self.committed_at,
        }


class StepClosureArbiter:
    """Single-commit atomic arbiter for concurrent termination signals on one step.

    Uses a pure in-memory leaf lock (never performs disk I/O or acquires external locks),
    making it safe to invoke from inside `FreeCollabBoardService.finalize()` before SQLite
    `COMMIT` as well as from host watchdogs, worker threads, and signal handlers.
    """

    def __init__(self, *, step_index: int, step_name: str) -> None:
        self.step_index = int(step_index)
        self.step_name = str(step_name)
        self._lock = threading.Lock()
        self._decision: StepClosureDecision | None = None

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._decision is not None

    @property
    def decision(self) -> StepClosureDecision | None:
        with self._lock:
            return self._decision

    def try_commit(
        self,
        kind: StepClosureKind,
        *,
        reason: str | None = None,
        detail: str = "",
        trunk_version: str = "",
        acceptance_epoch: int | None = None,
        finalized_by: str | None = None,
        committed_at: str | None = None,
    ) -> tuple[bool, StepClosureDecision]:
        """Atomically claim step closure. Returns `(won, winning_decision)`."""
        resolved_reason = str(reason) if reason is not None else str(kind)
        with self._lock:
            if self._decision is not None:
                return False, self._decision
            self._decision = StepClosureDecision(
                step_index=self.step_index,
                step_name=self.step_name,
                kind=kind,
                reason=resolved_reason,
                detail=str(detail or ""),
                trunk_version=str(trunk_version or ""),
                acceptance_epoch=acceptance_epoch,
                finalized_by=finalized_by,
                committed_at=committed_at or utc_now_iso(),
            )
            return True, self._decision


def closure_kind_for_pause_reason(reason: PauseReason | str | None) -> StepClosureKind:
    """Map a `PauseReason` onto its canonical `StepClosureKind`."""
    raw = str(reason or "").strip().lower()
    if raw == str(PauseReason.STEP_TIMEOUT):
        return StepClosureKind.STEP_TIMEOUT
    if raw == str(PauseReason.WALL_TIMEOUT):
        return StepClosureKind.SEGMENT_WALL_TIMEOUT
    if raw in (str(PauseReason.USAGE_LIMIT), str(PauseReason.ALL_WAITING_DEADLOCK)):
        return StepClosureKind.HOLD
    if raw == str(PauseReason.TOKEN_FUSE):
        return StepClosureKind.TOKEN_FUSE
    if raw == str(PauseReason.WORKER_ISOLATED):
        return StepClosureKind.WORKER_ISOLATED
    if raw in (str(PauseReason.CONFIGURATION), str(PauseReason.WORKSPACE_ERROR)):
        return StepClosureKind.FAILED
    return StepClosureKind.OPERATOR_STOP


@dataclass(frozen=True, slots=True)
class HarborStepProgressionDecision:
    """Official Harbor post-verification progression outcome for a closed step."""

    step_status: str
    closure_reason: str
    step_timeout_reached: bool
    cap_reached: bool
    min_reward_failed: bool
    should_advance: bool
    stop_reason: str | None


def evaluate_harbor_step_progression(
    *,
    closure_kind: StepClosureKind,
    step_index: int,
    step_name: str,
    min_reward: float | None,
    skip_verifier: bool,
    verified: bool,
    reward: float | None,
    has_next_step: bool,
    pause_reason: str | None = None,
) -> HarborStepProgressionDecision:
    """Evaluate official Harbor step status, `min_reward` gate, and step advancement.

    Follows `harbor-framework/harbor@3e5af0b`:
    - `AgentTimeoutError` (`STEP_TIMEOUT`): `should_grade=True`, `has_valid_reward=True`.
      If verification is enabled and produced no valid result, abort remaining steps
      (`exception_info and not verifier_result` in `MultiStepTrial._should_stop_after_step`).
      Otherwise evaluate `min_reward` (when configured) and advance to the next step if passed.
    - Operator segment wall timeout (`SEGMENT_WALL_TIMEOUT`): provisional segment stop
      (`cap_reached=True`), never advances to the next step so `--resume` continues this step.
    """
    if closure_kind == StepClosureKind.SEGMENT_WALL_TIMEOUT:
        return HarborStepProgressionDecision(
            step_status="cap_reached",
            closure_reason=str(pause_reason or PauseReason.WALL_TIMEOUT),
            step_timeout_reached=False,
            cap_reached=True,
            min_reward_failed=False,
            should_advance=False,
            stop_reason=str(pause_reason or PauseReason.WALL_TIMEOUT),
        )

    is_step_timeout = closure_kind == StepClosureKind.STEP_TIMEOUT
    closure_reason = (
        str(PauseReason.STEP_TIMEOUT) if is_step_timeout else str(StepClosureKind.FINALIZED)
    )

    if is_step_timeout and (not skip_verifier) and (not verified or reward is None):
        return HarborStepProgressionDecision(
            step_status="step_timeout",
            closure_reason=closure_reason,
            step_timeout_reached=True,
            cap_reached=False,
            min_reward_failed=False,
            should_advance=False,
            stop_reason=f"step_timeout_unverified:{step_name}",
        )

    min_reward_failed = bool(
        min_reward is not None
        and (not skip_verifier)
        and ((not verified) or reward is None or float(reward) < float(min_reward))
    )
    if min_reward_failed:
        return HarborStepProgressionDecision(
            step_status="min_reward_failed",
            closure_reason=closure_reason,
            step_timeout_reached=is_step_timeout,
            cap_reached=False,
            min_reward_failed=True,
            should_advance=False,
            stop_reason=(
                f"min_reward_failed:{step_name}:reward={reward}<min_reward={min_reward}"
            ),
        )

    step_status = "step_timeout" if is_step_timeout else "completed"
    return HarborStepProgressionDecision(
        step_status=step_status,
        closure_reason=closure_reason,
        step_timeout_reached=is_step_timeout,
        cap_reached=False,
        min_reward_failed=False,
        should_advance=bool(has_next_step),
        stop_reason=None,
    )


__all__ = [
    "CLOSED_AGENT_STEP_STATUSES",
    "HarborStepProgressionDecision",
    "OFFICIAL_CLOSED_STEP_STATUSES",
    "StepClosureArbiter",
    "StepClosureDecision",
    "StepClosureKind",
    "closure_kind_for_pause_reason",
    "evaluate_harbor_step_progression",
]
