"""Shared per-step & operator-segment monotonic timing, budget resolution, and persistence.

Part of the A0/A1 shared step-lifecycle architecture (`TB4-R3-7.1`):
- Resolves official per-step `agent_timeout_sec` (falling back to task-level
  `spec.agent.timeout_sec`, matching `harbor-framework/harbor@3e5af0b`
  `MultiStepTrial._step_agent_timeout_sec` in `src/harbor/trial/multi_step.py:415-427`).
- Tracks active step elapsed time on a monotonic clock (injectable for deterministic tests):
  - N=3 shares ONE `StepBudgetTracker` per step (team elapsed time counted once).
  - Counts model requests, tool execution, normal retries, waiting, compaction, and review.
  - Excludes environment preparation, step workdir injection, official verification,
    and operator HOLD / pause downtime.
  - Resets to 0 on every step boundary (no carry-over across steps).
- Persists step budget state, active segment id, consumed/remaining ms, heartbeat,
  stop reason, and crash uncertainty ranges inside `ChainStateStore`
  (`steps/chain_state.json`), settling segments idempotently across `--resume` and
  surfacing crash gaps as warn-only `IntegrityWarning` (Operator Sovereignty).
- Caps LLM request timeouts and tool timeouts to `min(step_remaining, segment_remaining)`.
"""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pf_runner.contracts import IntegrityWarning, PauseReason, utc_now_iso

if TYPE_CHECKING:
    from pf_runner.run_lock import ChainStateStore

logger = logging.getLogger(__name__)

ClockFn = Callable[[], float]
UtcNowFn = Callable[[], str]

MIN_EFFECTIVE_TIMEOUT_SEC = 0.001


class BudgetExpiryKind(StrEnum):
    """Which active budget deadline has expired, if any."""

    NONE = "none"
    STEP_TIMEOUT = "step_timeout"
    SEGMENT_WALL_TIMEOUT = "wall_timeout"


@dataclass(frozen=True, slots=True)
class StepTimeoutResolution:
    """Resolved official per-step agent timeout and its provenance source."""

    timeout_sec: float | None
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "timeout_sec": self.timeout_sec,
            "source": self.source,
        }


def resolve_step_agent_timeout(
    spec: Any,
    step: Any | None = None,
) -> StepTimeoutResolution:
    """Resolve Harbor per-step `agent_timeout_sec`, falling back to task-level `[agent].timeout_sec`.

    Matches `harbor-framework/harbor@3e5af0b`:
    - `src/harbor/trial/multi_step.py:415-427` (`_step_agent_timeout_sec`)
    - `src/harbor/models/task/config.py:343-344, 812-815` (`AgentConfig`, `StepConfig`)
    """
    if step is not None:
        raw_step_timeout = getattr(step, "agent_timeout_sec", None)
        if raw_step_timeout is not None and not isinstance(raw_step_timeout, bool):
            val = float(raw_step_timeout)
            if math.isfinite(val):
                return StepTimeoutResolution(
                    timeout_sec=max(0.0, val),
                    source="step.agent.timeout_sec",
                )

    agent_cfg = getattr(spec, "agent", None)
    raw_task_timeout = getattr(agent_cfg, "timeout_sec", None) if agent_cfg is not None else None
    if raw_task_timeout is not None and not isinstance(raw_task_timeout, bool):
        val = float(raw_task_timeout)
        if math.isfinite(val):
            return StepTimeoutResolution(
                timeout_sec=max(0.0, val),
                source="task.agent.timeout_sec",
            )

    return StepTimeoutResolution(timeout_sec=None, source="unset")


def resolve_step_agent_timeout_sec(spec: Any, step: Any | None = None) -> float | None:
    """Convenience wrapper returning only the numeric timeout in seconds (or `None`)."""
    return resolve_step_agent_timeout(spec, step=step).timeout_sec


def cap_tool_timeout(
    base_timeout_sec: float,
    remaining_sec: float | None,
) -> float | None:
    """Cap a tool timeout against the active budget remainder.

    Returns `None` when the budget is already exhausted (`remaining_sec <= 0.0`),
    signaling the caller to abort before launching the tool.
    """
    base = max(MIN_EFFECTIVE_TIMEOUT_SEC, float(base_timeout_sec))
    if remaining_sec is None:
        return base
    rem = float(remaining_sec)
    if rem <= 0.0:
        return None
    return min(base, max(MIN_EFFECTIVE_TIMEOUT_SEC, rem))


def cap_provider_timeouts(
    provider: Any,
    remaining_sec: float | None,
) -> Any:
    """Return a provider copy whose request timeouts are capped to `remaining_sec`.

    Caps `connect_timeout_seconds`, `timeout_seconds`, and `max_request_seconds`
    whenever present on `provider`. Never mutates the original provider.
    """
    if remaining_sec is None:
        return provider
    bounded = max(MIN_EFFECTIVE_TIMEOUT_SEC, float(remaining_sec))
    updates: dict[str, float] = {}
    for field_name in ("connect_timeout_seconds", "timeout_seconds", "max_request_seconds"):
        cur = getattr(provider, field_name, None)
        if isinstance(cur, (int, float)) and not isinstance(cur, bool):
            capped = min(float(cur), bounded)
            if capped < float(cur):
                updates[field_name] = capped
    if not updates:
        return provider
    try:
        return replace(provider, **updates)
    except TypeError:
        return provider


def _parse_iso_epoch_sec(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _coerce_nonneg_int(raw: Any, default: int = 0) -> int:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return max(0, int(round(float(raw))))
    return default


def _ms_from_sec(sec: float) -> int:
    if sec <= 0.0:
        return 0
    return max(0, int(round(float(sec) * 1000.0)))


def _remaining_ms(timeout_sec: float | None, consumed_ms: int) -> int | None:
    if timeout_sec is None:
        return None
    limit_ms = _ms_from_sec(timeout_sec)
    return max(0, limit_ms - max(0, int(consumed_ms)))


class StepBudgetTracker:
    """Thread-safe dual-budget tracker for one step (official step budget + operator segment cap).

    Persists authoritative step timing state inside `ChainStateStore` under
    `steps[str(step_index)]["budget"]` and keeps `steps[str(step_index)]["agent_wall_clock_ms"]`
    strictly synchronized with `consumed_ms`.
    """

    def __init__(
        self,
        *,
        step_index: int,
        step_name: str,
        step_timeout_sec: float | None,
        timeout_source: str = "step.agent.timeout_sec",
        segment_wall_timeout_sec: float | None = None,
        chain_state: ChainStateStore | None = None,
        segment_id: str | None = None,
        clock: ClockFn = time.monotonic,
        utc_now_fn: UtcNowFn = utc_now_iso,
    ) -> None:
        self.step_index = int(step_index)
        self.step_name = str(step_name)
        self.step_timeout_sec = (
            max(0.0, float(step_timeout_sec)) if step_timeout_sec is not None else None
        )
        self.timeout_source = str(timeout_source or "unset")
        self.segment_wall_timeout_sec = (
            max(0.0, float(segment_wall_timeout_sec))
            if segment_wall_timeout_sec is not None
            else None
        )
        self._chain_state = chain_state
        self.segment_id = str(segment_id or f"seg-{uuid.uuid4().hex[:12]}")
        self._clock = clock
        self._utc_now_fn = utc_now_fn
        self._lock = threading.RLock()

        self._active: bool = False
        self._settled: bool = False
        self._active_start_mono: float | None = None
        self._base_consumed_ms: int = 0
        self._last_heartbeat_delta_ms: int = 0
        self._stop_reason: str | None = None
        self._warnings: list[IntegrityWarning] = []

        self._budget_doc: dict[str, Any] = self._load_or_init_budget_doc()

    # ------------------------------------------------------------------
    # State loading & crash-gap recovery
    # ------------------------------------------------------------------

    def _load_or_init_budget_doc(self) -> dict[str, Any]:
        existing_step: dict[str, Any] = {}
        if self._chain_state is not None:
            existing_step = dict(self._chain_state.get_step(self.step_index))
        raw_budget = existing_step.get("budget")
        doc: dict[str, Any] = dict(raw_budget) if isinstance(raw_budget, dict) else {}

        legacy_wall_ms = _coerce_nonneg_int(existing_step.get("agent_wall_clock_ms"), 0)
        consumed_ms = max(_coerce_nonneg_int(doc.get("consumed_ms"), 0), legacy_wall_ms)

        raw_segments = doc.get("segments")
        segments: list[dict[str, Any]] = (
            [dict(s) for s in raw_segments if isinstance(s, dict)]
            if isinstance(raw_segments, list)
            else []
        )
        raw_windows = doc.get("crash_uncertainty_windows")
        crash_windows: list[dict[str, Any]] = (
            [dict(w) for w in raw_windows if isinstance(w, dict)]
            if isinstance(raw_windows, list)
            else []
        )

        unrecovered_max = _coerce_nonneg_int(doc.get("unrecovered_crash_ms_max"), 0)
        has_crash_uncertainty = bool(doc.get("has_crash_uncertainty")) or bool(crash_windows)
        active_seg = dict(doc["active_segment"]) if isinstance(doc.get("active_segment"), dict) else None

        # Recover an unsettled segment left behind by a hard crash (e.g. SIGKILL).
        if active_seg is not None and not bool(active_seg.get("settled")):
            crashed_seg_id = str(active_seg.get("segment_id") or "unknown")
            hb_consumed = _coerce_nonneg_int(
                active_seg.get("last_heartbeat_consumed_ms"),
                _coerce_nonneg_int(active_seg.get("base_consumed_ms"), 0),
            )
            base_ms = _coerce_nonneg_int(active_seg.get("base_consumed_ms"), 0)
            recovered_consumed = max(consumed_ms, hb_consumed)
            delta_ms = max(0, recovered_consumed - base_ms)
            last_hb_at = active_seg.get("last_heartbeat_at") or active_seg.get("started_at")
            recovered_at = self._utc_now_fn()

            hb_epoch = _parse_iso_epoch_sec(last_hb_at)
            rec_epoch = _parse_iso_epoch_sec(recovered_at)
            if hb_epoch is not None and rec_epoch is not None:
                max_unaccounted_ms: int | None = max(0, int(round((rec_epoch - hb_epoch) * 1000.0)))
            else:
                max_unaccounted_ms = None

            window_entry: dict[str, Any] = {
                "segment_id": crashed_seg_id,
                "last_heartbeat_at": last_hb_at,
                "recovered_at": recovered_at,
                "recovered_consumed_ms": recovered_consumed,
                "min_unaccounted_ms": 0,
                "max_unaccounted_ms": max_unaccounted_ms,
                "reason": "unsettled_segment_crash",
            }
            if not any(w.get("segment_id") == crashed_seg_id for w in crash_windows):
                crash_windows.append(window_entry)
                if max_unaccounted_ms is not None:
                    unrecovered_max += max_unaccounted_ms
            has_crash_uncertainty = True

            settled_seg = {
                "segment_id": crashed_seg_id,
                "started_at": active_seg.get("started_at"),
                "ended_at": recovered_at,
                "last_heartbeat_at": last_hb_at,
                "base_consumed_ms": base_ms,
                "delta_ms": delta_ms,
                "consumed_ms_after": recovered_consumed,
                "stop_reason": "crash_recovered",
                "settled": True,
                "crash_recovered": True,
                "unaccounted_range_ms": [0, max_unaccounted_ms],
            }
            if not any(s.get("segment_id") == crashed_seg_id for s in segments):
                segments.append(settled_seg)
            active_seg["settled"] = True
            active_seg["stop_reason"] = "crash_recovered"
            active_seg["ended_at"] = recovered_at
            consumed_ms = recovered_consumed

            warn = IntegrityWarning(
                code="step_budget_crash_gap_detected",
                message=(
                    f"Recovered unsettled step budget segment {crashed_seg_id} for step "
                    f"{self.step_index} ({self.step_name}): restored consumed_ms={recovered_consumed} "
                    f"from heartbeat; unrecoverable crash gap range=[0, {max_unaccounted_ms}] ms."
                ),
                expected="settled_segment",
                actual=f"unsettled:{crashed_seg_id}:gap_max_ms={max_unaccounted_ms}",
            )
            self._warnings.append(warn)
            logger.warning("[%s] %s", warn.code, warn.message)

        self._base_consumed_ms = consumed_ms
        self._stop_reason = (
            str(doc["stop_reason"])
            if isinstance(doc.get("stop_reason"), str) and doc["stop_reason"].strip()
            else None
        )

        normalized: dict[str, Any] = {
            "step_index": self.step_index,
            "step_name": self.step_name,
            "timeout_sec": self.step_timeout_sec,
            "timeout_source": self.timeout_source,
            "consumed_ms": consumed_ms,
            "remaining_ms": _remaining_ms(self.step_timeout_sec, consumed_ms),
            "last_heartbeat_at": doc.get("last_heartbeat_at"),
            "stop_reason": self._stop_reason,
            "has_crash_uncertainty": has_crash_uncertainty,
            "unrecovered_crash_ms_min": 0,
            "unrecovered_crash_ms_max": unrecovered_max,
            "crash_uncertainty_windows": crash_windows,
            "active_segment": active_seg,
            "segments": segments,
        }
        return normalized

    def _persist_locked(self) -> None:
        if self._chain_state is None:
            return
        self._chain_state.update_step(
            self.step_index,
            step_name=self.step_name,
            agent_wall_clock_ms=int(self._budget_doc["consumed_ms"]),
            budget=self._snapshot_doc_locked(),
        )

    def _snapshot_doc_locked(self) -> dict[str, Any]:
        snap = dict(self._budget_doc)
        if isinstance(snap.get("active_segment"), dict):
            snap["active_segment"] = dict(snap["active_segment"])
        snap["segments"] = [dict(s) for s in (snap.get("segments") or ())]
        snap["crash_uncertainty_windows"] = [
            dict(w) for w in (snap.get("crash_uncertainty_windows") or ())
        ]
        return snap

    # ------------------------------------------------------------------
    # Active segment lifecycle (idempotent start, heartbeat, settle)
    # ------------------------------------------------------------------

    @property
    def warnings(self) -> tuple[IntegrityWarning, ...]:
        with self._lock:
            return tuple(self._warnings)

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def is_settled(self) -> bool:
        with self._lock:
            return self._settled

    def begin_segment(self) -> dict[str, Any]:
        """Start active timing for this segment (idempotent if already active)."""
        with self._lock:
            if self._active:
                return self._snapshot_doc_locked()
            now_mono = float(self._clock())
            now_iso = self._utc_now_fn()
            self._active = True
            self._settled = False
            self._active_start_mono = now_mono
            self._last_heartbeat_delta_ms = 0
            self._base_consumed_ms = _coerce_nonneg_int(self._budget_doc.get("consumed_ms"), 0)
            self._budget_doc["active_segment"] = {
                "segment_id": self.segment_id,
                "started_at": now_iso,
                "last_heartbeat_at": now_iso,
                "base_consumed_ms": self._base_consumed_ms,
                "last_heartbeat_consumed_ms": self._base_consumed_ms,
                "segment_wall_timeout_sec": self.segment_wall_timeout_sec,
                "settled": False,
            }
            self._budget_doc["last_heartbeat_at"] = now_iso
            self._budget_doc["stop_reason"] = None
            self._budget_doc["remaining_ms"] = _remaining_ms(
                self.step_timeout_sec, self._base_consumed_ms
            )
            self._persist_locked()
            return self._snapshot_doc_locked()

    def _active_elapsed_sec_locked(self, now_mono: float | None = None) -> float:
        if not self._active or self._active_start_mono is None:
            return 0.0
        now = float(self._clock()) if now_mono is None else float(now_mono)
        return max(0.0, now - self._active_start_mono)

    def _active_delta_ms_locked(self, now_mono: float | None = None) -> int:
        elapsed_ms = _ms_from_sec(self._active_elapsed_sec_locked(now_mono))
        return max(self._last_heartbeat_delta_ms, elapsed_ms)

    def heartbeat(self, *, persist: bool = True) -> dict[str, Any]:
        """Record a monotonic heartbeat of consumed step time."""
        with self._lock:
            if not self._active:
                return self._snapshot_doc_locked()
            now_mono = float(self._clock())
            now_iso = self._utc_now_fn()
            delta_ms = self._active_delta_ms_locked(now_mono)
            self._last_heartbeat_delta_ms = delta_ms
            consumed_ms = self._base_consumed_ms + delta_ms
            self._budget_doc["consumed_ms"] = consumed_ms
            self._budget_doc["remaining_ms"] = _remaining_ms(self.step_timeout_sec, consumed_ms)
            self._budget_doc["last_heartbeat_at"] = now_iso
            active_seg = self._budget_doc.get("active_segment")
            if isinstance(active_seg, dict):
                active_seg["last_heartbeat_at"] = now_iso
                active_seg["last_heartbeat_consumed_ms"] = consumed_ms
            if persist:
                self._persist_locked()
            return self._snapshot_doc_locked()

    def settle_segment(self, *, stop_reason: str | None = None) -> tuple[int, int]:
        """Idempotently settle this active segment and persist final consumed time.

        Returns `(delta_ms, total_consumed_ms)`.
        """
        with self._lock:
            if self._settled:
                cur_total = _coerce_nonneg_int(self._budget_doc.get("consumed_ms"), 0)
                if stop_reason and not self._stop_reason:
                    self._stop_reason = str(stop_reason)
                    self._budget_doc["stop_reason"] = self._stop_reason
                    self._persist_locked()
                return 0, cur_total

            now_mono = float(self._clock())
            now_iso = self._utc_now_fn()
            delta_ms = self._active_delta_ms_locked(now_mono) if self._active else 0
            total_consumed_ms = self._base_consumed_ms + delta_ms
            self._active = False
            self._settled = True
            self._active_start_mono = None
            self._last_heartbeat_delta_ms = delta_ms
            self._base_consumed_ms = total_consumed_ms
            if stop_reason is not None:
                self._stop_reason = str(stop_reason)

            self._budget_doc["consumed_ms"] = total_consumed_ms
            self._budget_doc["remaining_ms"] = _remaining_ms(
                self.step_timeout_sec, total_consumed_ms
            )
            self._budget_doc["last_heartbeat_at"] = now_iso
            self._budget_doc["stop_reason"] = self._stop_reason

            active_seg = self._budget_doc.get("active_segment")
            started_at = active_seg.get("started_at") if isinstance(active_seg, dict) else now_iso
            base_ms = (
                _coerce_nonneg_int(active_seg.get("base_consumed_ms"), total_consumed_ms - delta_ms)
                if isinstance(active_seg, dict)
                else max(0, total_consumed_ms - delta_ms)
            )
            if isinstance(active_seg, dict):
                active_seg["last_heartbeat_at"] = now_iso
                active_seg["last_heartbeat_consumed_ms"] = total_consumed_ms
                active_seg["ended_at"] = now_iso
                active_seg["delta_ms"] = delta_ms
                active_seg["stop_reason"] = self._stop_reason
                active_seg["settled"] = True

            seg_record = {
                "segment_id": self.segment_id,
                "started_at": started_at,
                "ended_at": now_iso,
                "last_heartbeat_at": now_iso,
                "base_consumed_ms": base_ms,
                "delta_ms": delta_ms,
                "consumed_ms_after": total_consumed_ms,
                "stop_reason": self._stop_reason,
                "settled": True,
            }
            segments = self._budget_doc.setdefault("segments", [])
            replaced = False
            for idx, existing in enumerate(segments):
                if isinstance(existing, dict) and existing.get("segment_id") == self.segment_id:
                    segments[idx] = seg_record
                    replaced = True
                    break
            if not replaced:
                segments.append(seg_record)

            self._persist_locked()
            return delta_ms, total_consumed_ms

    # ------------------------------------------------------------------
    # Live budget queries & deadline arithmetic
    # ------------------------------------------------------------------

    def step_elapsed_sec(self, *, now_mono: float | None = None) -> float:
        with self._lock:
            base_sec = self._base_consumed_ms / 1000.0
            if not self._active:
                return base_sec
            return base_sec + self._active_elapsed_sec_locked(now_mono)

    def consumed_ms(self, *, now_mono: float | None = None) -> int:
        with self._lock:
            if not self._active:
                return self._base_consumed_ms
            return self._base_consumed_ms + self._active_delta_ms_locked(now_mono)

    def step_remaining_sec(self, *, now_mono: float | None = None) -> float | None:
        with self._lock:
            if self.step_timeout_sec is None:
                return None
            rem = self.step_timeout_sec - self.step_elapsed_sec(now_mono=now_mono)
            return 0.0 if rem <= 1e-9 else rem

    def segment_remaining_sec(self, *, now_mono: float | None = None) -> float | None:
        with self._lock:
            if self.segment_wall_timeout_sec is None:
                return None
            if not self._active:
                rem = self.segment_wall_timeout_sec
            else:
                rem = self.segment_wall_timeout_sec - self._active_elapsed_sec_locked(now_mono)
            return 0.0 if rem <= 1e-9 else rem

    def effective_remaining_sec(self, *, now_mono: float | None = None) -> float | None:
        with self._lock:
            now = float(self._clock()) if now_mono is None else float(now_mono)
            candidates: list[float] = []
            step_rem = self.step_remaining_sec(now_mono=now)
            if step_rem is not None:
                candidates.append(step_rem)
            seg_rem = self.segment_remaining_sec(now_mono=now)
            if seg_rem is not None:
                candidates.append(seg_rem)
            return min(candidates) if candidates else None

    def effective_deadline_mono(self) -> float | None:
        """Return monotonic deadline `min(step_deadline, segment_deadline)` while active."""
        with self._lock:
            now = float(self._clock())
            rem = self.effective_remaining_sec(now_mono=now)
            if rem is None:
                return None
            return now + rem

    def check_deadline(self, *, now_mono: float | None = None) -> BudgetExpiryKind:
        """Return which budget has expired, giving official `STEP_TIMEOUT` precedence on ties."""
        with self._lock:
            now = float(self._clock()) if now_mono is None else float(now_mono)
            step_rem = self.step_remaining_sec(now_mono=now)
            if step_rem is not None and step_rem <= 0.0:
                return BudgetExpiryKind.STEP_TIMEOUT
            seg_rem = self.segment_remaining_sec(now_mono=now)
            if seg_rem is not None and seg_rem <= 0.0:
                return BudgetExpiryKind.SEGMENT_WALL_TIMEOUT
            return BudgetExpiryKind.NONE

    def pause_reason_if_expired(self, *, now_mono: float | None = None) -> PauseReason | None:
        expiry = self.check_deadline(now_mono=now_mono)
        if expiry == BudgetExpiryKind.STEP_TIMEOUT:
            return PauseReason.STEP_TIMEOUT
        if expiry == BudgetExpiryKind.SEGMENT_WALL_TIMEOUT:
            return PauseReason.WALL_TIMEOUT
        return None

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the persisted step budget state."""
        with self._lock:
            snap = self._snapshot_doc_locked()
            live_consumed = self.consumed_ms()
            snap["consumed_ms"] = live_consumed
            snap["remaining_ms"] = _remaining_ms(self.step_timeout_sec, live_consumed)
            return snap


__all__ = [
    "BudgetExpiryKind",
    "ClockFn",
    "MIN_EFFECTIVE_TIMEOUT_SEC",
    "StepBudgetTracker",
    "StepTimeoutResolution",
    "UtcNowFn",
    "cap_provider_timeouts",
    "cap_tool_timeout",
    "resolve_step_agent_timeout",
    "resolve_step_agent_timeout_sec",
]
