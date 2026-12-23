"""Symmetric multi-worker orchestrator with wall-timeout, HOLD, non-blocking resume, and worker isolation.

Coordinates N peer workers across either the Git (`GitRuntime`) or ProvenanceFS v2
(`PFRuntime`) arm over a shared attachment-free task board (`board.sqlite3` +
`BoardRpcServer`):
- Cold-start event wakeup: Worker 1 receives the 2-sentence kickoff prompt; Workers
  2..N block on `BoardService.wait_for_open_task()` until the first subtasks land.
- Wall-clock deadline (`--wall-timeout-sec`), global token fuse (`--max-total-tokens`),
  and `GoUsageLimitError` team-wide `HOLD`: cleanly flushes all SQLite databases
  (`board.sqlite3`, `store.sqlite3`, `workers/*/session.sqlite3`) + CAS + workspaces.
- Wall-timeout fallback verification: on `CAP_REACHED`, exports the authoritative
  trunk (`bare.git:main` or PF latest publication) and runs separate Harbor verification
  with `cap_reached=True`.
- Operator Sovereignty (`--resume`): checks checkpoint checksum, git commit short hash,
  config drift, and SQLite schemas, emitting clear `IntegrityWarning` logs and metadata
  without EVER hard-blocking launch or resume.
- Single-worker fault isolation: detects killed/dead containers or non-transient worker
  failures, marks only that worker `ISOLATED`, releases its in-progress board tasks back
  to `open`, and lets healthy peers converge to `[INTEGRATION]` and `board finalize`.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pf_core.checkpoints import Features as CheckpointFeatures
from pf_core.contracts import (
    STORE_DB_FILENAME,
    STORE_REQUIRED_TABLES,
)
from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.results import CtrfTestCase, VerificationResult
from pf_plugins.harbor.spec import HarborTaskSpec, MultiStepSpec
from pf_runner.board import (
    INTEGRATION_TOPOLOGY_HINT,
    BoardEventAction,
    BoardRpcServer,
    BoardService,
    BoardTask,
    BoardTaskStatus,
    FreeCollabBoardService,
    FreeShutdownSignal,
    FreeWakeupResult,
    IntegrationState,
    PerWorkerBoardRpcPool,
    ShutdownSignal,
    build_worker1_kickoff_prompt,
    dispatch_board_cli,
    open_board_service,
    resolve_board_protocol_for_resume,
)
from pf_runner.compaction import truncate_head_tail
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    CLI_MEASUREMENT_SCHEMA_VERSION,
    CLI_MEASUREMENT_SOURCE_HOST_RPC,
    DEFAULT_COMPACT_TAIL_TOKENS,
    DEFAULT_MAX_ALL_WAITING_NUDGES,
    DEFAULT_MAX_TOTAL_TOKENS,
    DEFAULT_RUNNER_NETWORK_POLICY,
    DEFAULT_WALL_TIMEOUT_SEC,
    INTEGRATION_TASK_TAG,
    PF_STATE_DIRNAME,
    RUN_CONFIG_FILENAME,
    RUN_CONFIG_SCHEMA_VERSION,
    RUN_STATE_FILENAME,
    RUNNER_REQUIRED_TABLES,
    SESSION_DB_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    BoardProtocol,
    IntegrityWarning,
    MemberLogicalState,
    PauseReason,
    ResolvedNetworkConfig,
    RunMode,
    RunState,
    RunStatus,
    StepPhase,
    SummaryMetrics,
    WorkerStateSnapshot,
    WorkerStatus,
    build_multi_step_summary,
    chain_cost,
    chain_outcome,
    chain_progress,
    check_network_resume_drift,
    is_standard_run_id,
    normalize_step_result,
    resolve_runner_network,
    utc_now_iso,
    write_run_config,
)
from pf_runner.delivery_checkpoints import resolve_checkpoint_features
from pf_runner.free_board import (
    FreeBoardSummary,
    _format_event_oneliner,
    _format_status_text,
    render_team_updates,
)
from pf_runner.git_runtime import GitRuntime, _clean_git_env
from pf_runner.host_archive import (
    CliExecRecorderHub,
    has_saved_session_checkpoint,
    last_turn_delivery,
    summarize_session_usage,
)
from pf_runner.host_loop import (
    DEFAULT_BASH_TIMEOUT_SEC,
    DEFAULT_FSOP_TIMEOUT_SEC,
    DEFAULT_HOST_NATIVE_BIN_DIR,
    SYSTEM,
    ToolCancelled,
    close_pending_step_tools,
    run_session,
)
from pf_runner.host_provider import Provider, send
from pf_runner.ledger import (
    collect_host_load_snapshot,
    host_process_cpu_ms,
    init_segment_tracking,
    normalize_run_kind,
)
from pf_runner.level1_prompts import (
    TEAM_DELIVERY_VERSION,
    build_free_collab_all_waiting_nudge_prompt,
    build_free_collab_empty_reply_prompt,
    build_free_collab_review_prompt,
    build_free_collab_step_prompt,
    build_free_collab_task_prompt,
    build_free_collab_wakeup_prompt,
    build_level1_system_prompt,
    build_persistent_task_context,
)
from pf_runner.metrics import collect_step_accounting, write_summary_metrics
from pf_runner.pf_runtime import PFRuntime
from pf_runner.run_lock import (
    ChainStateStore,
    RunDirLock,
    cleanup_stale_export_staging,
    upsert_step_result,
)
from pf_runner.step_budget import (
    BudgetExpiryKind,
    StepBudgetTracker,
    resolve_step_agent_timeout,
)
from pf_runner.step_lifecycle import (
    CLOSED_AGENT_STEP_STATUSES,
    OFFICIAL_CLOSED_STEP_STATUSES,
    StepClosureArbiter,
    StepClosureDecision,
    StepClosureKind,
    closure_kind_for_pause_reason,
    evaluate_harbor_step_progression,
)
from pf_runner.step_verification import (
    VERIFICATION_PENDING_STATUS,
    audited_step_result,
    compute_verifier_identity,
    load_saved_chain_step_results,
    resolve_or_verify_step_submission,
    resolve_submission_type,
    rmtree_force,
)
from pf_runner.step_workspace import (
    StepWorkspacePrepResult,
    has_worker_received_step_reveal,
    prepare_step_workspace,
    record_step_reveal,
)
from pf_runner.trunk_gate import RuntimeStepOverlayResult

_HOST_LOOP_RUN_SESSION = run_session

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS_ROOT = Path.home() / "codes" / "terminal-bench" / "tasks"

# ---------------------------------------------------------------------------
# TB4-R2 cross-task frozen orchestration constants (100% symmetric across arms)
# Do NOT tune per-task; any adjustment requires a new experiment round freeze.
# ---------------------------------------------------------------------------
DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC = 300.0
DEFAULT_COLD_START_STALL_TIMEOUT_SEC = 120.0
DEFAULT_COLD_START_SETTLE_SEC = 30.0
DEFAULT_COLD_START_PLANNING_MAX_TURNS = 8
DEFAULT_SHUTDOWN_GRACE_SEC = 20.0
DEFAULT_MIDRUN_IDLE_WAKE_SEC = 240.0
DEFAULT_MAX_MIDRUN_IDLE_PROBES = 1
DEFAULT_HOLD_REMINDER_AGE_SEC = 1500.0
DEFAULT_HOLD_REMINDER_COOLDOWN_SEC = 900.0
DEFAULT_OFFBOARD_BASH_THRESHOLD = 3
DEFAULT_OFFBOARD_REMINDER_COOLDOWN_SEC = 300.0

FROZEN_ORCHESTRATION_CONSTANTS: dict[str, float | int] = {
    "cold_start_barrier_timeout_sec": DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC,
    "cold_start_stall_timeout_sec": DEFAULT_COLD_START_STALL_TIMEOUT_SEC,
    "cold_start_settle_sec": DEFAULT_COLD_START_SETTLE_SEC,
    "cold_start_planning_max_turns": DEFAULT_COLD_START_PLANNING_MAX_TURNS,
    "shutdown_grace_sec": DEFAULT_SHUTDOWN_GRACE_SEC,
    "idle_wake_sec": DEFAULT_MIDRUN_IDLE_WAKE_SEC,
    "max_idle_probes": DEFAULT_MAX_MIDRUN_IDLE_PROBES,
    "hold_reminder_age_sec": DEFAULT_HOLD_REMINDER_AGE_SEC,
    "hold_reminder_cooldown_sec": DEFAULT_HOLD_REMINDER_COOLDOWN_SEC,
    "offboard_bash_threshold": DEFAULT_OFFBOARD_BASH_THRESHOLD,
    "offboard_reminder_cooldown_sec": DEFAULT_OFFBOARD_REMINDER_COOLDOWN_SEC,
}
_AMBIENT_BOARD_SNAPSHOT_MAX_CHARS = 4_000


def _format_compact_duration(age_sec: float) -> str:
    secs = max(0, int(age_sec))
    if secs < 60:
        return f"{secs}s"
    mins = secs // 60
    if mins < 60:
        return f"{mins}m"
    hours = mins // 60
    rem_mins = mins % 60
    if rem_mins == 0:
        return f"{hours}h"
    return f"{hours}h{rem_mins}m"


def _latest_task_post_age_sec(tasks: Sequence[Any]) -> float | None:
    """Return seconds elapsed since the latest `created_at` timestamp among `tasks`."""
    latest_dt: datetime | None = None
    for task in tasks:
        raw = getattr(task, "created_at", None)
        if not isinstance(raw, str) or not raw:
            continue
        with contextlib.suppress(ValueError):
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            if latest_dt is None or parsed > latest_dt:
                latest_dt = parsed
    if latest_dt is None:
        return None
    return max(0.0, (datetime.now(UTC) - latest_dt).total_seconds())


def _compute_cold_start_barrier_hard_cap(barrier_soft_sec: float, wall_timeout_sec: float) -> float:
    """Compute the hard cap (in seconds) for dynamically extending the cold-start barrier.

    Formula: `min(barrier_soft * 2.0, max(barrier_soft, wall_timeout_sec * 0.4))`,
    clamped so it never exceeds 50% of the available wall budget from start.
    """
    soft = max(0.0, float(barrier_soft_sec))
    wall = max(0.0, float(wall_timeout_sec))
    if soft <= 0.0:
        return 0.0
    raw_cap = min(soft * 2.0, max(soft, wall * 0.4))
    return min(raw_cap, wall * 0.5)


class _WorkerContainerDeadError(RuntimeError):
    """Internal signal raised when a worker's Docker container is no longer running."""


@dataclass(frozen=True, slots=True)
class RepoMetadata:
    """Startup repository provenance snapshot (best-effort, never raises or blocks)."""

    repo_root: str
    git_commit_short: str
    git_dirty: bool


def current_git_commit_short(repo_root: Path = REPO_ROOT) -> str:
    """Return the 7-char HEAD commit hash of `repo_root` (or `'unknown'` if unavailable)."""
    try:
        proc = subprocess.run(
            ["git", "-c", "safe.directory=*", "rev-parse", "--short=7", "HEAD"],
            cwd=str(repo_root),
            env=_clean_git_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if proc.returncode == 0:
        val = proc.stdout.strip()
        if val:
            return val[:7]
    return "unknown"


def current_git_dirty(repo_root: Path = REPO_ROOT) -> bool:
    """Return True if `repo_root` has uncommitted or untracked changes (False if clean or unavailable)."""
    try:
        proc = subprocess.run(
            ["git", "-c", "safe.directory=*", "status", "--porcelain"],
            cwd=str(repo_root),
            env=_clean_git_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    return bool(proc.stdout.strip())


def collect_repo_metadata(repo_root: Path = REPO_ROOT) -> RepoMetadata:
    """Collect `(repo_root, git_commit_short, git_dirty)` with graceful fallback outside Git."""
    resolved = Path(repo_root).expanduser().resolve()
    effective_root = str(resolved)
    try:
        top = subprocess.run(
            ["git", "-c", "safe.directory=*", "rev-parse", "--show-toplevel"],
            cwd=str(resolved),
            env=_clean_git_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if top.returncode == 0 and top.stdout.strip():
            effective_root = str(Path(top.stdout.strip()).resolve())
    except (OSError, subprocess.SubprocessError):
        pass
    return RepoMetadata(
        repo_root=effective_root,
        git_commit_short=current_git_commit_short(resolved),
        git_dirty=current_git_dirty(resolved),
    )


def resolve_task_dir(task_ref: str | Path, *, tasks_root: Path = DEFAULT_TASKS_ROOT) -> Path:
    """Resolve a `--task` CLI value (either a directory path or a Terminal-Bench slug)."""
    candidate = Path(task_ref).expanduser()
    if candidate.is_dir() and (candidate / "task.toml").is_file():
        return candidate.resolve()
    slug_dir = Path(tasks_root).expanduser() / str(task_ref)
    if slug_dir.is_dir() and (slug_dir / "task.toml").is_file():
        return slug_dir.resolve()
    raise FileNotFoundError(
        f"Cannot resolve Harbor task {task_ref!r} (checked {candidate} and {slug_dir})"
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _normalize_step_name(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _resolve_step_name_from_spec(spec: Any, step_index: int | None) -> str | None:
    if step_index is None:
        return None
    multi_step = getattr(spec, "multi_step", None)
    if multi_step is None:
        return None
    for step in getattr(multi_step, "steps", ()):
        if getattr(step, "index", None) == int(step_index):
            resolved = _normalize_step_name(getattr(step, "name", None))
            if resolved is not None:
                return resolved
    return None


def _load_saved_verification(
    path: Path,
    *,
    expected_epoch: int | None = None,
    expected_step_index: int | None = None,
    expected_step_name: str | None = None,
    expected_trunk_version: str | None = None,
    expected_export_digest: str | None = None,
    require_meta: bool = False,
) -> VerificationResult | None:
    """Reconstruct a persisted `VerificationResult` from `verifier/verification.json` if intact and matching."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        meta = raw.get("finalized_meta")
        if require_meta and not isinstance(meta, dict):
            return None
        if isinstance(meta, dict):
            if expected_epoch is not None and int(meta.get("epoch") or 0) != int(expected_epoch):
                return None
            if expected_step_index is not None and int(meta.get("step_index") or 0) != int(expected_step_index):
                return None
            if (
                expected_trunk_version
                and str(meta.get("bound_trunk_version") or "") != str(expected_trunk_version)
            ):
                return None
            if (
                expected_export_digest
                and str(meta.get("export_manifest_digest") or "") != str(expected_export_digest)
            ):
                return None
        norm_expected_step_name = _normalize_step_name(expected_step_name)
        if norm_expected_step_name is not None:
            saved_step_name = (
                (_normalize_step_name(meta.get("step_name")) if isinstance(meta, dict) else None)
                or _normalize_step_name(raw.get("step_name"))
            )
            if saved_step_name is not None and saved_step_name != norm_expected_step_name:
                return None
        v = raw.get("verification")
        if not isinstance(v, dict):
            return None
        ctrf_tests_raw = v.get("ctrf_tests") or ()
        ctrf_tests = tuple(
            CtrfTestCase(
                name=str(tc.get("name") or ""),
                status=str(tc.get("status") or ""),
                duration_ms=float(tc["duration_ms"]) if tc.get("duration_ms") is not None else None,
                message=str(tc.get("message") or ""),
            )
            for tc in ctrf_tests_raw
            if isinstance(tc, dict)
        )
        return VerificationResult(
            reward=float(v["reward"]) if v.get("reward") is not None else None,
            verified=bool(v.get("verified")),
            exit_code=int(v.get("exit_code") or 0),
            timed_out=bool(v.get("timed_out")),
            ctrf_passed=int(v.get("ctrf_passed") or 0),
            ctrf_failed=int(v.get("ctrf_failed") or 0),
            ctrf_skipped=int(v.get("ctrf_skipped") or 0),
            ctrf_pending=int(v.get("ctrf_pending") or 0),
            ctrf_other=int(v.get("ctrf_other") or 0),
            ctrf_total=int(v.get("ctrf_total") or 0),
            ctrf_tests=ctrf_tests,
            reward_details=dict(v.get("reward_details") or {}),
            reward_source=str(v["reward_source"]) if v.get("reward_source") is not None else None,
            duration_ms=int(v.get("duration_ms") or 0),
            artifacts_extracted=tuple(v.get("artifacts_extracted") or ()),
            log_dir=Path(str(v["log_dir"])) if v.get("log_dir") else None,
        )
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _checkpoint_sqlite_wal(db_path: Path) -> None:
    if not db_path.is_file():
        return
    with contextlib.suppress(sqlite3.Error):
        conn = sqlite3.connect(str(db_path), timeout=15.0)
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            conn.close()


def _check_sqlite_required_tables(
    db_path: Path,
    required: dict[str, frozenset[str]],
    *,
    label: str,
) -> list[IntegrityWarning]:
    warnings: list[IntegrityWarning] = []
    if not db_path.is_file():
        return warnings
    try:
        conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.Error as exc:
        warnings.append(
            IntegrityWarning(
                code="sqlite_unreadable",
                message=f"Could not open {label} SQLite database ({exc}); continuing under operator sovereignty.",
                expected=str(db_path),
                actual="unreadable",
            )
        )
        return warnings
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        for tname, req_cols in required.items():
            if tname not in tables:
                warnings.append(
                    IntegrityWarning(
                        code="schema_missing_table",
                        message=f"{label} missing table '{tname}'; continuing under operator sovereignty.",
                        expected=tname,
                        actual="missing",
                    )
                )
                continue
            actual_cols = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({tname})").fetchall()}
            missing = sorted(req_cols - actual_cols)
            if missing:
                warnings.append(
                    IntegrityWarning(
                        code="schema_missing_columns",
                        message=f"{label}.{tname} missing columns {missing}; continuing under operator sovereignty.",
                        expected=",".join(sorted(req_cols)),
                        actual=",".join(sorted(actual_cols)),
                    )
                )
    except sqlite3.Error as exc:
        warnings.append(
            IntegrityWarning(
                code="sqlite_schema_check_error",
                message=f"Schema check failed for {label} ({exc}); continuing under operator sovereignty.",
                expected="valid_schema",
                actual=str(exc),
            )
        )
    finally:
        conn.close()
    return warnings


def _read_saved_session_phase(session_db: Path) -> str | None:
    """Read-only lookup of a worker's saved `session.sqlite3` checkpoint `phase`.

    Returns the checkpoint `phase` string when present and readable, or `None`
    when the DB, table, checkpoint row, or JSON payload is missing/unreadable
    (so callers conservatively treat the session as unfinished without blocking
    operator `--resume`).
    """
    if not session_db.is_file():
        return None
    try:
        conn = sqlite3.connect(f"{session_db.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
    except (sqlite3.Error, OSError):
        return None
    try:
        row = conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
        if not row or not row[0]:
            return None
        state = json.loads(str(row[0]))
        if not isinstance(state, dict):
            return None
        phase = state.get("phase")
        if isinstance(phase, str) and phase:
            return phase
        return None
    except (sqlite3.Error, ValueError, TypeError):
        return None
    finally:
        conn.close()


def _read_saved_session_task_id(session_db: Path) -> str | None:
    """Read-only lookup of a worker's saved `session.sqlite3` checkpoint `task_id`."""
    if not session_db.is_file():
        return None
    try:
        conn = sqlite3.connect(f"{session_db.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
    except (sqlite3.Error, OSError):
        return None
    try:
        row = conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
        if not row or not row[0]:
            return None
        state = json.loads(str(row[0]))
        if not isinstance(state, dict):
            return None
        task_id = state.get("task_id")
        if isinstance(task_id, str) and task_id:
            return task_id
        return None
    except (sqlite3.Error, ValueError, TypeError):
        return None
    finally:
        conn.close()


def _emit_warnings(warnings: list[IntegrityWarning]) -> None:
    for w in warnings:
        logger.warning("[%s] %s (expected=%s actual=%s)", w.code, w.message, w.expected, w.actual)
        print(
            f"[WARNING] [{w.code}] {w.message} (expected={w.expected} actual={w.actual})",
            file=sys.stderr,
        )


def _callable_accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _bind_cancellable_transport(
    base_transport: Callable[..., dict[str, Any]],
    cancel_pred: Callable[[], bool],
) -> Callable[..., dict[str, Any]]:
    """Wrap `base_transport` to inject `should_cancel` when supported."""
    if not _callable_accepts_kwarg(base_transport, "should_cancel"):
        return base_transport

    def _wrapped(
        provider: Provider,
        session_id: str,
        body: str,
        observed: dict[str, Any],
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        if should_cancel is None:
            effective = cancel_pred
        else:
            def _combined() -> bool:
                return bool(should_cancel() or cancel_pred())

            effective = _combined
        return base_transport(provider, session_id, body, observed, should_cancel=effective)

    return _wrapped


def _build_peer_kickoff_prompt(
    *,
    worker_index: int,
    workers_count: int,
    barrier_timed_out: bool = False,
) -> str:
    single_claim_rule = (
        "Each worker may hold at most 1 `in_progress` task at a time "
        '(finish with `board done <id> -m "<summary>"` or release with `board release <id>` before claiming the next). '
        "Never chain multiple `board claim` commands or claim/announce ownership of tasks you have not successfully claimed; "
        "if you want to broadcast a note after claiming, chain with `&&` (not `;`) and only announce the task actually claimed. "
    )
    if barrier_timed_out:
        return (
            f"You are Worker {worker_index} of {workers_count} peer workers sharing a decentralized task board. "
            "No open tasks were posted before the cold-start wait elapsed; you MUST run `board list` immediately "
            "before posting anything, claim an open subtask if any exist, and ONLY if no open subtask exists post "
            "and claim a small, independent, non-overlapping subtask atomically with "
            '`board post "<title>" --claim` (optionally adding `--desc "<scope & acceptance>"`) without duplicating Worker 1\'s work. '
            "Even if you ran `board list` earlier (e.g. on turn 1 or before a long/retried request), you MUST "
            "re-run `board list` again immediately before calling `board post` so you never create a duplicate "
            "subtask after a peer posts in the meantime. "
            "Do NOT post a monolithic ticket covering the whole task. "
            f"{single_claim_rule}"
            'Use `board note "<short broadcast>"` (never `board post`) for announcements or status notes, '
            'and `board cancel <id> -m "<reason>"` to withdraw any duplicate or mistaken task. '
            'Complete each claimed task with `board done <id> -m "<summary>"` and converge through the automatic '
            "`[INTEGRATION]` task and `board finalize`."
        )
    return (
        f"You are Worker {worker_index} of {workers_count} peer workers sharing a decentralized task board; "
        "inspect `board list --status open`, claim ONE open task with `board claim <id>` "
        "(or if all posted tasks are already claimed, run `board list` and atomically post and claim a distinct "
        'non-overlapping subtask with `board post "<title>" --claim`), and coordinate cleanly without duplicating peers\' work. '
        f"{single_claim_rule}"
        'Use `board note "<short broadcast>"` (never `board post`) for announcements or status notes, '
        'and `board cancel <id> -m "<reason>"` to withdraw any duplicate or mistaken task. '
        'Complete each claimed task with `board done <id> -m "<summary>"` and converge through the automatic '
        "`[INTEGRATION]` task and `board finalize`."
    )


def _build_worker_initial_prompt(
    spec: HarborTaskSpec,
    *,
    worker_index: int,
    workers_count: int,
    workspace_prompt: str,
    barrier_timed_out: bool = False,
    board_snapshot: str = "",
) -> str:
    if worker_index == 1:
        role_prompt = build_worker1_kickoff_prompt(workers_count=workers_count)
    else:
        role_prompt = _build_peer_kickoff_prompt(
            worker_index=worker_index,
            workers_count=workers_count,
            barrier_timed_out=barrier_timed_out,
        )

    artifacts_block = ", ".join(a.source for a in spec.artifacts) if spec.artifacts else spec.workdir
    prompt = (
        f"# Task: {spec.slug}\n\n"
        f"{spec.instruction_text.strip()}\n\n"
        f"## Expected Deliverables\n"
        f"Artifacts verified from trunk after completion: `{artifacts_block}` (workspace root: `{spec.workdir}`). "
        f"Each worker runs in an isolated container with its own workspace copy of {spec.workdir}; "
        "local edits to any file remain private to that worker until synchronized via trunk. "
        f"Keep persistent source code, helper scripts, and intermediate artifacts inside `{spec.workdir}` (NOT `/tmp`), "
        f"as ephemeral paths outside `{spec.workdir}` are lost if the container is recreated on resume; "
        f"place throwaway high-churn test/soak scratch directories under `/tmp`.\n\n"
        f"## Multi-Worker Coordination\n"
        f"{role_prompt}\n"
        "When you have no active task and are waiting for peers or `[INTEGRATION]`, "
        "reply briefly with no tool calls to wait idle (the harness wakes you automatically)—"
        "avoid running `sleep` polling loops (which appear as active off-board work to peers).\n\n"
        f"## {workspace_prompt}\n"
    )
    if board_snapshot:
        prompt += f"\n## Current Board Snapshot (`board list`)\n```text\n{board_snapshot}\n```\n"
    return prompt


def _build_midrun_idle_wake_prompt(board_snapshot: str = "") -> str:
    """Build bounded mid-run idle wake prompt with silent-wait as primary option and live board snapshot."""
    snapshot_block = (
        f"\n\nCurrent board snapshot (`board list`):\n```text\n{board_snapshot}\n```"
        if board_snapshot
        else ""
    )
    return (
        "There are currently 0 open tasks while one or more peers are working on `in_progress` tasks "
        f"and at least one normal task is already `done`. {INTEGRATION_TOPOLOGY_HINT}. Choose ONE option:\n"
        "1. Stay silent / wait (reply briefly with no tool calls; avoid `sleep` polling loops) "
        "if all core deliverables are already covered by tasks — "
        "do not invent non-essential polish or busywork.\n"
        '2. Post and claim 1 concrete task atomically via `board post "<title>" --claim` ONLY for a missing core deliverable '
        "or a real blocking defect on a `done` module (NEVER duplicate or overlap with an `in_progress` peer's task).\n"
        "3. Post a brief `board note` if you have a concrete finding or coordination tip for peers."
        f"{snapshot_block}"
    )


def _format_wakeup_events_block(wake: FreeWakeupResult) -> str:
    """Format every event in `wake.events` in full plus unread backlog hint when `has_more`."""
    parts: list[str] = []
    if wake.events:
        ev_lines = [f"- {_format_event_oneliner(ev)}" for ev in wake.events]
        parts.append("New board events:\n" + "\n".join(ev_lines))
    if wake.has_more and wake.next_unread_seq is not None:
        parts.append(
            f"Additional unread events remain starting at seq #{wake.next_unread_seq} "
            "(inspect with `board status --since <seq> --full` or `board wait`)."
        )
    return "\n\n".join(parts)


def _rendered_wakeup_ack_seqs(wake: FreeWakeupResult) -> tuple[int, ...]:
    """Return strictly the `delivered_event_seqs` whose full event payload was rendered in `wake.events`."""
    rendered_seqs = {
        int(ev.get("seq") or ev.get("id") or 0)
        for ev in wake.events
        if isinstance(ev, dict)
    }
    return tuple(int(s) for s in wake.delivered_event_seqs if int(s) > 0 and int(s) in rendered_seqs)


def _build_free_collab_wakeup_prompt(
    wake: FreeWakeupResult,
    *,
    worker_id: str,
    board_snapshot: str,
    max_all_waiting_nudges: int,
) -> str:
    """Build neutral event-driven wakeup prompt for a `free-collab` member."""
    del worker_id
    notice_texts = [
        str(item.get("message") or "").strip()
        for item in wake.notices
        if isinstance(item, dict) and str(item.get("message") or "").strip()
    ]
    notice_block = ("\n".join(f"[BOARD NOTICE] {line}" for line in notice_texts) + "\n\n") if notice_texts else ""
    events_block = _format_wakeup_events_block(wake)
    events_prefix = f"{events_block}\n\n" if events_block else ""

    if wake.reason == "all_waiting_break":
        return (
            notice_block
            + events_prefix
            + build_free_collab_all_waiting_nudge_prompt(
                nudge_count=wake.all_waiting_nudges,
                max_nudges=max_all_waiting_nudges,
                board_snapshot=board_snapshot,
            )
        )

    if wake.reason == "verifier_assigned":
        return (
            notice_block
            + events_prefix
            + build_free_collab_review_prompt(
                epoch=wake.acceptance_epoch or 0,
                bound_trunk=wake.bound_trunk_version,
                review_dir=wake.review_dir,
                board_snapshot=board_snapshot,
            )
        )

    base = build_free_collab_wakeup_prompt(
        reason=wake.reason,
        events=wake.events,
        notices=notice_texts,
        board_snapshot=board_snapshot,
    )
    if wake.has_more and wake.next_unread_seq is not None:
        more_hint = (
            f"\n\nAdditional unread events remain starting at seq #{wake.next_unread_seq} "
            "(inspect with `board status --since <seq> --full` or `board wait`)."
        )
        return base + more_hint
    return base


def _build_free_collab_empty_reply_prompt(
    *,
    worker_id: str,
    member_state: MemberLogicalState,
    summary: FreeBoardSummary,
    notices: Sequence[dict[str, Any]],
    board_snapshot: str,
    review_dir: str | None = None,
) -> str:
    """Build neutral continuation prompt after a plain-text / empty reply (anti-implicit-ready)."""
    notice_lines = [
        f"[BOARD NOTICE] {str(item.get('message') or '').strip()}"
        for item in notices
        if isinstance(item, dict) and str(item.get("message") or "").strip()
    ]
    notice_block = ("\n".join(notice_lines) + "\n\n") if notice_lines else ""

    if member_state == MemberLogicalState.VERIFYING:
        review_prompt = build_free_collab_review_prompt(
            epoch=summary.acceptance_epoch,
            bound_trunk=summary.bound_trunk_version,
            review_dir=review_dir,
            board_snapshot=board_snapshot,
        )
        return (
            f"{notice_block}"
            f"Member `{worker_id}` still holds acceptance authority (`verifying`, epoch `{summary.acceptance_epoch}`). "
            "Ending a turn without calling `board finalize` or `board wake` does not finalize or clear readiness.\n\n"
            f"{review_prompt}"
        )

    return notice_block + build_free_collab_empty_reply_prompt(
        worker_id=worker_id,
        board_snapshot=board_snapshot,
    )


class _SignalSafeEvent(threading.Event):
    """`threading.Event` backed by an `RLock` so `.set()` is reentrant from main-thread signal handlers."""

    def __init__(self) -> None:
        super().__init__()
        self._cond = threading.Condition(threading.RLock())


class _TeamDelivery:
    """Bind one worker and step to the host loop without giving it board access."""

    def __init__(
        self,
        board: FreeCollabBoardService,
        run_id: str,
        worker: str,
        step: int,
        workspace: _LivenessGuardedWorkspace | None = None,
    ):
        self.board = board
        self.worker = worker
        self.step = step
        self.scope = dict(run_id=run_id, worker_id=worker, step_index=step, version=TEAM_DELIVERY_VERSION)
        self.workspace = workspace
        self.task_seqs: tuple[int, ...] = ()
        self.snapshot_rows: dict[int, str] = {}
        self.automatic_updates = True
        self.follow_board_step = False

    def refresh_scope(self, state: dict) -> None:
        # Standalone free boards can advance live. A chain worker stays pinned to
        # the adapter-revealed step until the next session is opened.
        if self.follow_board_step:
            self.step = self.board.current_step_index()
            self.scope = {**self.scope, "step_index": self.step}
        if state.get("delivery_scope") != self.scope:
            state["delivery_scope"] = self.scope
            for key in ("delivery_staged", "delivery_oversize", "turn_request"):
                state.pop(key, None)

    def stage(self, state: dict, message: dict, source: str) -> None:
        # Persist references BEFORE the ordinary CLI / wake acknowledgement. A
        # folded, redirected or clipped receipt must remain eligible via recheck.
        content = message["content"]
        visible: set[int] = set()
        pending: set[int] = set()
        if source == "task":
            pending.update(self.task_seqs)
            visible.update(self.task_seqs)
            lines = set(content.split("\n"))
            visible.update(seq for seq, row in self.snapshot_rows.items() if row in lines)
        else:
            if source == "tool":
                frames = self.workspace.pending_cli_frames() if self.workspace else []
                if not frames:
                    return
                result = json.loads(content)
                output = result.get("output") or result.get("stdout") or ""
                if result.get("tier1_truncated") or result.get("truncated"):
                    output = ""
            else:
                frames = self.board.drain_staged_cli_deliveries(self.worker)
                output = content
            lines = set(output.split("\n"))
            for frame in frames:
                seqs = frame.get("delivered_event_seqs", ())
                if source == "tool":
                    pending.update(seqs)
                if frame.get("stdout") and frame["stdout"] in output:
                    visible.update(seqs)
                elif output:
                    visible.update(seq for seq in seqs if frame.get("rows", {}).get(seq) in lines)
        if not pending and not visible:
            return
        staged = state.setdefault("delivery_staged", {})
        digest = _sha256_bytes(content.encode())
        for seq in self.board.team_event_seqs(self.worker, self.step, pending | visible):
            key = str(seq)
            if seq in visible:
                staged[key] = [source, digest, message.get("tool_call_id")]
            else:
                staged.setdefault(key, None)

    def review_reference(self) -> dict | None:
        return self.board.review_reference(self.worker, self.step, self.scope["run_id"])

    def prepare(self, state: dict, limit: int) -> tuple[str, dict]:
        staged = state.get("delivery_staged", {})
        sources = {}
        if staged:
            # Both provider formats preserve tool content and user text verbatim.
            retained = {
                (_sha256_bytes(m["content"].encode()), m.get("tool_call_id"))
                for m in state["messages"]
                if m.get("role") in ("user", "tool")
            }
            sources = {seq: proof[0] for seq, proof in staged.items() if proof and tuple(proof[1:]) in retained}
        batch = self.board.peek_team_updates(
            self.worker,
            self.step,
            expected_run=self.scope["run_id"],
            pending=[int(seq) for seq in staged if seq not in sources],
            exclude=[*map(int, sources), *state.get("delivery_oversize", ())],
        ) if self.automatic_updates else None
        block = ""
        truncated = []
        if batch:
            if len(batch.items) > limit:
                batch = replace(batch, items=batch.items[:limit], has_more=True)
            block = render_team_updates(batch)
            for item in batch.items:
                if item.truncated:
                    truncated.append(item.seq)
                else:
                    sources[str(item.seq)] = "team_updates"
        return block, dict(
            **self.scope,
            sources=sources,
            truncated=truncated,
            bytes=len(block.encode()),
            count=len(batch.items) if batch else 0,
            has_more=bool(batch and batch.has_more),
        )

    def reconcile_before_wakeup(self, session_db: Path) -> None:
        """Wake prompts may select unread events before run_session starts."""
        try:
            with contextlib.closing(sqlite3.connect(f"{session_db.resolve().as_uri()}?mode=ro", uri=True)) as db:
                row = db.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
                state = json.loads(row[0]) if row else None
                receipt = last_turn_delivery(db, state) if isinstance(state, dict) else None
        except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
            logger.warning("Unable to reconcile prior delivery for %s: %s", self.worker, exc)
            return
        if receipt:
            self.acknowledge(receipt)

    def acknowledge(self, receipt: dict) -> None:
        if any(receipt.get(k) != v for k, v in self.scope.items()):
            return
        review = receipt.get("review")
        if review and review.get("verifier") == self.worker and review.get("step") == self.step:
            self.board.mark_review_prompt_persisted(
                review["epoch"], reference=review,
                request_id=f"{receipt['logical_id']}/{receipt['attempt_id']}",
            )
        pending = self.board.team_event_seqs(
            self.worker, self.step, [int(seq) for seq in receipt["sources"]], unread_only=True
        )
        if not pending:
            return
        self.board.acknowledge_events(
            self.worker,
            sorted(pending),
            request_id=receipt["logical_id"],
            message_id=f"attempt:{receipt['attempt_id']}",
            expected_step=self.step,
            expected_run=self.scope["run_id"],
        )


class _LivenessGuardedWorkspace:
    """Wrap a worker tool workspace to detect killed containers, track tool activity, and deliver board notices."""

    def __init__(
        self,
        inner: Any,
        is_alive: Callable[[], bool],
        *,
        is_stopping: Callable[[], bool] | None = None,
        board: BoardService | FreeCollabBoardService | None = None,
        worker_id: str | None = None,
        offboard_bash_threshold: int = DEFAULT_OFFBOARD_BASH_THRESHOLD,
        offboard_reminder_cooldown_sec: float = DEFAULT_OFFBOARD_REMINDER_COOLDOWN_SEC,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self._is_alive = is_alive
        self._is_stopping = is_stopping
        self._board = board
        self._is_free_board = isinstance(board, FreeCollabBoardService)
        self._worker_id = worker_id
        self._offboard_bash_threshold = int(offboard_bash_threshold)
        self._offboard_reminder_cooldown_sec = max(0.0, float(offboard_reminder_cooldown_sec))
        self._monotonic = monotonic_fn
        self._state_lock = threading.Lock()
        self.in_flight_tool_name: str | None = None
        self.in_flight_tool_started_mono: float | None = None
        self.last_tool_finished_mono: float | None = None
        self._last_observed_board_event_id: int = 0
        self._pending_free_acks: dict[str, Any] | None = None
        self._offboard_bash_streak = 0
        self._last_offboard_reminder_mono: float | None = None
        self.identity = getattr(inner, "identity", {"kind": type(inner).__name__})

    def last_observed_board_event_id(self) -> int:
        with self._state_lock:
            return self._last_observed_board_event_id

    def pending_cli_frames(self) -> list[dict]:
        with self._state_lock:
            return (self._pending_free_acks or {}).get("cli_frames", [])

    def pop_pending_free_board_acks(self) -> dict[str, Any] | None:
        with self._state_lock:
            bundle = self._pending_free_acks
            self._pending_free_acks = None
            return bundle

    def _stopping(self) -> bool:
        return bool(self._is_stopping is not None and self._is_stopping())

    def compaction_status(self) -> str:
        return str(self._inner.compaction_status())

    def bind_notice_delivery(self, pending: list[dict[str, Any]]) -> Callable | None:
        bind = getattr(self._inner, "bind_notice_delivery", None)
        return bind(pending) if bind else None

    def mark_notices_selected(
        self,
        pending: list[dict[str, Any]],
        *,
        logical_id: str | None = None,
        attempt_id: int | None = None,
    ) -> None:
        marker = getattr(self._inner, "mark_notices_selected", None)
        if callable(marker):
            marker(pending, logical_id=logical_id, attempt_id=attempt_id)

    def set_call_context(self, *, logical_id: str | None = None, call_id: str | None = None) -> None:
        setter = getattr(self._inner, "set_call_context", None)
        if callable(setter):
            setter(logical_id=logical_id, call_id=call_id)

    def activity_snapshot(self) -> dict[str, Any]:
        """Return thread-safe read-only snapshot of current in-flight / last tool timestamps."""
        with self._state_lock:
            return {
                "in_flight_tool_name": self.in_flight_tool_name,
                "in_flight_tool_started_mono": self.in_flight_tool_started_mono,
                "last_tool_finished_mono": self.last_tool_finished_mono,
            }

    def reset_offboard_tracking(self) -> None:
        """Reset consecutive off-board bash counter (e.g. when `run_session()` ends)."""
        with self._state_lock:
            self._offboard_bash_streak = 0

    def _maybe_enqueue_offboard_work_reminder(self, tool_name: str, before_event_id: int) -> None:
        """Channel A: zero-heuristic off-board work reminder based strictly on board event_id & tool name."""
        if self._board is None or self._is_free_board or not self._worker_id:
            return
        assert isinstance(self._board, BoardService)
        after_event_id = self._board.max_event_id(self._worker_id)
        bstatus = self._board.worker_board_status(self._worker_id)

        if bstatus["active_task_id"] is not None:
            with self._state_lock:
                self._offboard_bash_streak = 0
            return
        if bstatus["finalized"] or int(bstatus["non_cancelled_tasks"]) < 1:
            with self._state_lock:
                self._offboard_bash_streak = 0
            return
        if after_event_id > before_event_id:
            with self._state_lock:
                self._offboard_bash_streak = 0
            return

        should_remind = False
        now_mono = self._monotonic()
        with self._state_lock:
            if tool_name in ("edit_file", "write_file"):
                should_remind = True
                self._offboard_bash_streak = 0
            elif tool_name == "bash" and self._offboard_bash_threshold > 0:
                self._offboard_bash_streak += 1
                if self._offboard_bash_streak >= self._offboard_bash_threshold:
                    should_remind = True
                    self._offboard_bash_streak = 0
            if not should_remind:
                return
            if (
                self._last_offboard_reminder_mono is not None
                and (now_mono - self._last_offboard_reminder_mono) < self._offboard_reminder_cooldown_sec
            ):
                return
            self._last_offboard_reminder_mono = now_mono

        if bstatus["integration_active"]:
            integ_id = bstatus["integration_task_id"] or INTEGRATION_TASK_TAG
            msg = (
                f"You have no claimed task while {INTEGRATION_TASK_TAG} ({integ_id}) is active; "
                "if your edits/tests must land before finalize, cleanly pause integration via "
                '`board post "<title>" --claim`.'
            )
        else:
            msg = (
                "You have no claimed task on the board; before continuing follow-up edits or tests, "
                'claim an open task (`board claim --next`) or register atomically via `board post "<title>" --claim` '
                "so peers see you are active."
            )
        self._board.enqueue_worker_notice(self._worker_id, "offboard_work_reminder", msg)

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self._is_alive():
            if self._stopping():
                raise ToolCancelled("Worker container stopped during shutdown")
            raise _WorkerContainerDeadError("Worker container is no longer running before tool execution")
        before_event_id = 0
        before_global_event_id = 0
        if self._board is not None and self._worker_id:
            if self._is_free_board:
                assert isinstance(self._board, FreeCollabBoardService)
                with contextlib.suppress(Exception):
                    self._board.clear_staged_cli_deliveries(self._worker_id)
                with self._state_lock:
                    self._pending_free_acks = None
            else:
                assert isinstance(self._board, BoardService)
                with contextlib.suppress(Exception):
                    before_event_id = self._board.max_event_id(self._worker_id)
                    if name == "bash":
                        before_global_event_id = self._board.max_event_id()
        with self._state_lock:
            self.in_flight_tool_name = name
            self.in_flight_tool_started_mono = self._monotonic()
        try:
            res = self._inner.call(name, arguments)
        except ToolCancelled:
            if self._board is not None and self._worker_id and self._is_free_board:
                assert isinstance(self._board, FreeCollabBoardService)
                with contextlib.suppress(Exception):
                    self._board.clear_staged_cli_deliveries(self._worker_id)
            raise
        except Exception as exc:
            if self._board is not None and self._worker_id and self._is_free_board:
                assert isinstance(self._board, FreeCollabBoardService)
                with contextlib.suppress(Exception):
                    self._board.clear_staged_cli_deliveries(self._worker_id)
            if not self._is_alive():
                if self._stopping():
                    raise ToolCancelled(f"Worker container stopped during {name}") from exc
                raise _WorkerContainerDeadError(f"Worker container died during {name}: {exc}") from exc
            if self._stopping() and isinstance(exc, (OSError, RuntimeError, subprocess.SubprocessError)):
                raise ToolCancelled(f"Tool {name} interrupted during shutdown: {exc}") from exc
            raise
        finally:
            with self._state_lock:
                self.in_flight_tool_name = None
                self.in_flight_tool_started_mono = None
                self.last_tool_finished_mono = self._monotonic()
        if not self._is_alive():
            if self._stopping():
                raise ToolCancelled(f"Worker container stopped during {name}")
            raise _WorkerContainerDeadError(f"Worker container died during {name}")
        out = dict(res)
        if self._board is not None and self._worker_id:
            if self._is_free_board:
                assert isinstance(self._board, FreeCollabBoardService)
                staged: list[dict[str, Any]] = []
                with contextlib.suppress(Exception):
                    staged = self._board.drain_staged_cli_deliveries(self._worker_id)
                delivered_seqs: list[int] = []
                truncated_seqs: list[int] = []
                stdout_notice_ids: list[int] = []
                bash_output = out.get("output")
                if bash_output is None:
                    bash_output = out.get("stdout")
                bash_timed_out = bool(out.get("timeout")) or bool(out.get("timed_out"))
                bash_stdout_ok = (
                    name == "bash"
                    and int(out.get("exit_code", -1)) == 0
                    and not bash_timed_out
                    and bool(str(bash_output or "").strip())
                )
                if bash_stdout_ok and staged:
                    for item in staged:
                        if item.get("stdout") and item["stdout"] not in bash_output:
                            # Redirected notices still need the normal board_notice attachment.
                            continue
                        delivered_seqs.extend(int(s) for s in item.get("delivered_event_seqs") or () if int(s) > 0)
                        truncated_seqs.extend(int(s) for s in item.get("truncated_seqs") or () if int(s) > 0)
                        stdout_notice_ids.extend(int(n) for n in item.get("stdout_notice_ids") or () if int(n) > 0)
                stdout_notice_set = set(stdout_notice_ids)
                attached_notice_ids: list[int] = []
                with contextlib.suppress(Exception):
                    pending_notices = self._board.peek_worker_notices(self._worker_id)
                    extra_notices = [
                        n for n in pending_notices if int(n.get("id") or 0) not in stdout_notice_set
                    ]
                    notice_lines = [
                        str(item.get("message") or "").strip()
                        for item in extra_notices
                        if str(item.get("message") or "").strip()
                    ]
                    if notice_lines:
                        out["board_notice"] = "\n".join(notice_lines)
                        attached_notice_ids = [
                            int(item["id"]) for item in extra_notices if int(item.get("id") or 0) > 0
                        ]
                if (
                    delivered_seqs
                    or truncated_seqs
                    or stdout_notice_ids
                    or attached_notice_ids
                    or staged
                ):
                    with self._state_lock:
                        self._pending_free_acks = {
                            "cli_frames": staged if bash_stdout_ok else [],
                            "delivered_event_seqs": tuple(sorted(set(delivered_seqs))),
                            "truncated_seqs": tuple(sorted(set(truncated_seqs))),
                            "stdout_notice_ids": tuple(sorted(stdout_notice_set)),
                            "attached_notice_ids": tuple(sorted(set(attached_notice_ids))),
                        }
            else:
                assert isinstance(self._board, BoardService)
                with contextlib.suppress(Exception):
                    worker_after_event_id = self._board.max_event_id(self._worker_id)
                    obs_ev = 0
                    if name == "bash":
                        obs_ev = max(before_global_event_id, worker_after_event_id)
                    elif worker_after_event_id > before_event_id:
                        obs_ev = worker_after_event_id
                    if obs_ev > 0:
                        with self._state_lock:
                            if obs_ev > self._last_observed_board_event_id:
                                self._last_observed_board_event_id = obs_ev
                with contextlib.suppress(Exception):
                    self._maybe_enqueue_offboard_work_reminder(name, before_event_id)
                with contextlib.suppress(Exception):
                    notices = self._board.consume_worker_notices(self._worker_id)
                    notice_lines = [
                        str(item.get("message") or "").strip()
                        for item in notices
                        if str(item.get("message") or "").strip()
                    ]
                    if notice_lines:
                        out["board_notice"] = "\n".join(notice_lines)
        return out


@dataclass
class RunConfig:
    """Input configuration for starting or resuming a Track A multi-worker run."""

    task_dir: Path
    arm: Arm
    run_dir: Path
    run_id: str
    provider: Provider
    mode: RunMode = RunMode.TRACK_A
    workers_count: int = 3
    wall_timeout_sec: int = DEFAULT_WALL_TIMEOUT_SEC
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS
    network_policy: str = DEFAULT_RUNNER_NETWORK_POLICY
    allow_internet: bool | None = None
    verifier_allow_internet: bool | None = None
    host_user_fallback: bool | None = None
    host_task_policy_path: Path | None = None
    compact_threshold_tokens: int | None = None
    compact_tail_tokens: int = DEFAULT_COMPACT_TAIL_TOKENS
    native_bin_dir: Path = DEFAULT_HOST_NATIVE_BIN_DIR
    bash_timeout_sec: float = DEFAULT_BASH_TIMEOUT_SEC
    fsop_timeout_sec: float = DEFAULT_FSOP_TIMEOUT_SEC
    resume: bool = False
    skip_verifier: bool = False
    max_idle_completions: int = 4
    max_all_waiting_nudges: int = DEFAULT_MAX_ALL_WAITING_NUDGES
    empty_reply_backoff_sec: float = 0.05
    watchdog_interval_sec: float = 0.25
    container_liveness_interval_sec: float = 5.0
    cold_start_barrier_timeout_sec: float = DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC
    cold_start_stall_timeout_sec: float = DEFAULT_COLD_START_STALL_TIMEOUT_SEC
    cold_start_settle_sec: float = DEFAULT_COLD_START_SETTLE_SEC
    shutdown_grace_sec: float = DEFAULT_SHUTDOWN_GRACE_SEC
    midrun_idle_wake_sec: float = DEFAULT_MIDRUN_IDLE_WAKE_SEC
    max_midrun_idle_probes: int = DEFAULT_MAX_MIDRUN_IDLE_PROBES
    hold_reminder_age_sec: float = DEFAULT_HOLD_REMINDER_AGE_SEC
    hold_reminder_cooldown_sec: float = DEFAULT_HOLD_REMINDER_COOLDOWN_SEC
    hold_wait_max_sec: float = 120.0
    offboard_bash_threshold: int = DEFAULT_OFFBOARD_BASH_THRESHOLD
    offboard_reminder_cooldown_sec: float = DEFAULT_OFFBOARD_REMINDER_COOLDOWN_SEC
    repo_root: str | Path | None = None
    git_commit_short: str | None = None
    git_dirty: bool | None = None
    comparison_unit_id: str | None = None
    model_batch_id: str | None = None
    order_seed: str | None = None
    order_slot: int | None = None
    run_kind: str = "primary"
    repeat_idx: int = 1
    parent_unit_id: str | None = None
    step_index: int | None = None
    step_name: str | None = None
    max_steps: int | None = None
    pass_threshold: float = 1.0
    # Injectable hooks for deterministic unit & Mock Provider E2E testing.
    transport: Callable[..., dict[str, Any]] = send
    transport_factory: Callable[[str], Callable[..., dict[str, Any]]] | None = None
    wait: Callable[[float], None] = time.sleep
    on_workers_ready: Callable[[dict[str, Any]], None] | None = None
    clock: Callable[[], float] = time.monotonic
    utc_now_fn: Callable[[], str] = utc_now_iso

    def __post_init__(self) -> None:
        if self.max_total_tokens < 0:
            raise ValueError(f"max_total_tokens must be >= 0: {self.max_total_tokens}")
        if self.container_liveness_interval_sec < 0:
            raise ValueError(
                f"container_liveness_interval_sec must be >= 0: {self.container_liveness_interval_sec}"
            )
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1: {self.max_steps}")


@dataclass(frozen=True, slots=True)
class RunResult:
    """Final outcome returned by `run_multi_worker`."""

    run_dir: Path
    run_state: RunState
    summary: SummaryMetrics
    summary_path: Path
    verification: VerificationResult | None = None
    warnings: tuple[IntegrityWarning, ...] = field(default_factory=tuple)
    step_results: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    multi_step_summary: dict[str, Any] | None = None


class MultiWorkerOrchestrator:
    """Drives symmetric N-worker Git/PF runs with fault isolation, HOLD, and non-blocking resume."""

    def __init__(self, config: RunConfig, *, adapter: HarborAdapter | None = None) -> None:
        self.config = config
        self.run_dir = Path(config.run_dir).resolve()
        self.adapter = adapter or HarborAdapter()
        self.spec: HarborTaskSpec = self.adapter.load_task(config.task_dir)
        self._network: ResolvedNetworkConfig = resolve_runner_network(
            self.spec,
            network_policy=config.network_policy,
            allow_internet=config.allow_internet,
            verifier_allow_internet=config.verifier_allow_internet,
            include_verifier=True,
        )
        self.worker_ids: tuple[str, ...] = tuple(f"w{i}" for i in range(1, config.workers_count + 1))
        needs_meta = (
            config.repo_root is None
            or config.git_commit_short is None
            or config.git_dirty is None
        )
        repo_meta: RepoMetadata | None = None
        if needs_meta:
            probe_root = Path(config.repo_root) if config.repo_root is not None else REPO_ROOT
            repo_meta = collect_repo_metadata(probe_root)
        self.repo_root: str = (
            str(Path(config.repo_root).expanduser().resolve())
            if config.repo_root is not None
            else (repo_meta.repo_root if repo_meta is not None else str(REPO_ROOT.resolve()))
        )
        self.git_commit_short: str = (
            config.git_commit_short
            if config.git_commit_short is not None
            else (repo_meta.git_commit_short if repo_meta is not None else "unknown")
        )
        self.git_dirty: bool = (
            bool(config.git_dirty)
            if config.git_dirty is not None
            else (repo_meta.git_dirty if repo_meta is not None else False)
        )

        self._lock = threading.RLock()
        self._liveness_lock = threading.Lock()
        self._worker_liveness_cache: dict[str, tuple[bool, float]] = {}
        self._stop_event: threading.Event = _SignalSafeEvent()
        self._step_finalized_event: threading.Event = _SignalSafeEvent()
        self._step_timeout_event: threading.Event = _SignalSafeEvent()
        self._teardown_started = threading.Event()
        self._clock: Callable[[], float] = config.clock
        self._utc_now_fn: Callable[[], str] = config.utc_now_fn
        self._active_budget: StepBudgetTracker | None = None
        self._active_arbiter: StepClosureArbiter | None = None
        self._active_freeze_trunk_fn: Callable[[str, str], None] | None = None
        self._signal_stop_requested = False
        self._stop_reason: PauseReason | None = None
        self._warnings: list[IntegrityWarning] = []
        self._worker_snapshots: dict[str, WorkerStateSnapshot] = {}
        self._worker_isolated_events: dict[str, threading.Event] = {wid: threading.Event() for wid in self.worker_ids}
        self._worker_cancel_events: dict[str, threading.Event] = {
            wid: _SignalSafeEvent() for wid in self.worker_ids
        }
        self._worker_last_progress_mono: dict[str, float] = {}
        self._worker_completed_sessions: set[str] = set()
        self._idle_parked_workers: set[str] = set()
        self._idle_parked_since: dict[str, float] = {}
        self._hold_waiting_workers: set[str] = set()
        self._parked_in_wakeup: set[str] = set()
        self._exited_workers: set[str] = set()
        self._midrun_probe_count: dict[str, int] = {wid: 0 for wid in self.worker_ids}
        self._last_hold_reminder_mono: dict[str, float] = {}
        self._cold_start_barrier_released = threading.Event()
        self._cold_start_barrier_timed_out = False
        self._handles: dict[str, Any] = {}
        self._guarded_workspaces: dict[str, _LivenessGuardedWorkspace] = {}
        self._runtime: GitRuntime | PFRuntime | None = None
        self._effective_protocol: BoardProtocol = (
            BoardProtocol.FREE_COLLAB
            if config.mode == RunMode.FREE_COLLAB
            else BoardProtocol.CLAIM_BOARD
        )
        self._team_delivery = config.mode == RunMode.FREE_COLLAB and config.workers_count == 3
        self._effective_mode: RunMode = (
            RunMode.FREE_COLLAB
            if self._effective_protocol == BoardProtocol.FREE_COLLAB
            else RunMode.TRACK_A
        )
        self._board: BoardService | FreeCollabBoardService | None = None
        self._board_rpc: BoardRpcServer | PerWorkerBoardRpcPool | None = None
        self._cli_recorder: CliExecRecorderHub | None = None
        self._cached_free_board_meta: dict[str, Any] | None = None
        self._cached_free_board_step_name: str | None = None
        self._resumed_step_index: int | None = None
        self._resumed_step_name: str | None = None
        self._resumed_total_steps: int | None = None
        self._resumed_completed_steps: int | None = None
        self._resumed_max_steps: int | None = None
        self._resumed_multi_step_chain: bool = False
        self._resume_saved_state: RunState | None = None
        self._multi_step_chain_mode: bool = False
        self._multi_step_all_steps: tuple[MultiStepSpec, ...] = ()
        self._multi_step_selected_steps: tuple[MultiStepSpec, ...] = ()
        self._multi_step_reward_strategy: str = "mean"
        self._multi_step_active_step: MultiStepSpec | None = None
        self._multi_step_completed_steps: int | None = None
        self._chain_progress: dict[str, Any] | None = None
        self._step_phase: str | None = None
        self._step_phase_started_at: str | None = None
        self._chain_state: ChainStateStore | None = None
        self._pinned_single_step: MultiStepSpec | None = None
        self._started_at: str = self._utc_now_fn()
        self._accumulated_wall_ms: int = 0
        self._segment_start_mono: float = float(self._clock())
        self._wall_clock_paused: bool = False
        self._run_start_mono: float | None = None
        self._original_wall_timeout_sec: int | None = None
        self._last_resume_wall_timeout_sec: int | None = None
        self._segment_commits: list[str] = [self.git_commit_short] if self.git_commit_short else []
        self._resume_count: int = 0
        self._hold_count: int = 0
        self._version_drift: bool = bool(self.git_dirty)
        self._host_load_start: dict[str, Any] | None = None
        self._host_load_end: dict[str, Any] | None = None
        self._prev_container_cpu_ms_by_worker: dict[str, int] = {}
        self._prev_host_runner_cpu_ms: int = 0
        self._segment_host_cpu_baseline_ms: int = host_process_cpu_ms()
        self._resume_segments: list[dict[str, Any]] = []
        self._checkpoint_features = CheckpointFeatures()
        self._hold_counted_this_segment: bool = False

    def _merge_warnings(self, raw_warnings: Iterable[IntegrityWarning | dict[str, Any]]) -> None:
        parsed: list[IntegrityWarning] = []
        for item in raw_warnings:
            if isinstance(item, IntegrityWarning):
                parsed.append(item)
            elif isinstance(item, dict) and "code" in item and "message" in item:
                with contextlib.suppress(Exception):
                    parsed.append(IntegrityWarning.from_dict(item))
        if not parsed:
            return
        with self._lock:
            seen = {(w.code, w.message, w.expected, w.actual) for w in self._warnings}
            for w in parsed:
                key = (w.code, w.message, w.expected, w.actual)
                if key not in seen:
                    self._warnings.append(w)
                    seen.add(key)

    # ------------------------------------------------------------------
    # Operator Sovereignty audit on launch / `--resume` (NEVER blocks!)
    # ------------------------------------------------------------------

    def _audit_launch_and_resume(self) -> None:
        warnings: list[IntegrityWarning] = []

        if not is_standard_run_id(self.config.run_id):
            warnings.append(
                IntegrityWarning(
                    code="non_standard_run_id",
                    message=(
                        f"run_id {self.config.run_id!r} does not match "
                        "TB4-R<N>-x.y-[<task>-]{Git,PF,Prefix}-NNN convention; proceeding."
                    ),
                    expected="TB4-R<N>-x.y-[<task>-]{Git,PF,Prefix}-NNN",
                    actual=self.config.run_id,
                )
            )
        if self.git_dirty:
            warnings.append(
                IntegrityWarning(
                    code="git_dirty",
                    message=(
                        f"Repository {self.repo_root} has uncommitted changes (git_dirty=true); "
                        "proceeding under operator sovereignty."
                    ),
                    expected="clean",
                    actual="dirty",
                )
            )

        saved_state: RunState | None = None
        saved_cfg: dict[str, Any] | None = None
        if self.config.resume:
            state_path = self.run_dir / RUN_STATE_FILENAME
            cfg_path = self.run_dir / RUN_CONFIG_FILENAME
            saved_state_raw: bytes | None = None

            if state_path.is_file():
                saved_state_raw = state_path.read_bytes()
                try:
                    saved_state = RunState.from_json(saved_state_raw.decode("utf-8"))
                except Exception as exc:
                    warnings.append(
                        IntegrityWarning(
                            code="run_state_corrupted",
                            message=f"Saved {RUN_STATE_FILENAME} could not be parsed ({exc}); resuming under operator sovereignty.",
                            expected="valid_run_state_json",
                            actual=str(exc),
                        )
                    )
            else:
                warnings.append(
                    IntegrityWarning(
                        code="run_state_missing",
                        message=f"{RUN_STATE_FILENAME} missing on --resume; reconstructing state under operator sovereignty.",
                        expected=str(state_path),
                        actual="missing",
                    )
                )

            if cfg_path.is_file():
                try:
                    parsed_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(parsed_cfg, dict):
                        saved_cfg = parsed_cfg
                except Exception as exc:
                    warnings.append(
                        IntegrityWarning(
                            code="run_config_corrupted",
                            message=f"Saved {RUN_CONFIG_FILENAME} could not be parsed ({exc}); continuing under operator sovereignty.",
                            expected="valid_run_config_json",
                            actual=str(exc),
                        )
                    )

            # Preserve original wall_timeout_sec across `--resume` runs (do not clobber with short smoke timeout).
            self._last_resume_wall_timeout_sec = int(self.config.wall_timeout_sec)
            if saved_cfg is not None:
                raw_orig_wall = saved_cfg.get("wall_timeout_sec")
                if isinstance(raw_orig_wall, int) and not isinstance(raw_orig_wall, bool) and raw_orig_wall > 0:
                    self._original_wall_timeout_sec = raw_orig_wall
                raw_saved_step_name = _normalize_step_name(saved_cfg.get("step_name"))
                if raw_saved_step_name is not None:
                    self._resumed_step_name = raw_saved_step_name
                raw_saved_step_index = saved_cfg.get("step_index")
                if (
                    isinstance(raw_saved_step_index, int)
                    and not isinstance(raw_saved_step_index, bool)
                    and raw_saved_step_index > 0
                ):
                    self._resumed_step_index = raw_saved_step_index
                raw_saved_total_steps = saved_cfg.get("total_steps")
                if (
                    isinstance(raw_saved_total_steps, int)
                    and not isinstance(raw_saved_total_steps, bool)
                    and raw_saved_total_steps > 0
                ):
                    self._resumed_total_steps = raw_saved_total_steps
                raw_saved_completed_steps = saved_cfg.get("completed_steps")
                if (
                    isinstance(raw_saved_completed_steps, int)
                    and not isinstance(raw_saved_completed_steps, bool)
                    and raw_saved_completed_steps >= 0
                ):
                    self._resumed_completed_steps = raw_saved_completed_steps
                raw_saved_max_steps = saved_cfg.get("max_steps")
                if (
                    isinstance(raw_saved_max_steps, int)
                    and not isinstance(raw_saved_max_steps, bool)
                    and raw_saved_max_steps >= 1
                ):
                    self._resumed_max_steps = raw_saved_max_steps
                if bool(saved_cfg.get("multi_step_chain")) or self._resumed_total_steps is not None:
                    self._resumed_multi_step_chain = True
                if isinstance(saved_cfg.get("accumulated_wall_ms"), (int, float)):
                    self._accumulated_wall_ms = max(0, int(saved_cfg["accumulated_wall_ms"]))
                saved_repo_root = saved_cfg.get("repo_root")
                if isinstance(saved_repo_root, str) and saved_repo_root and saved_repo_root != self.repo_root:
                    warnings.append(
                        IntegrityWarning(
                            code="repo_root_drift",
                            message=(
                                "Repository root changed since saved run_config.json; "
                                "allowing --resume under operator sovereignty."
                            ),
                            expected=saved_repo_root,
                            actual=self.repo_root,
                        )
                    )
                warnings.extend(check_network_resume_drift(saved_cfg, self._network))

            # Checksum verification on run_state.json (warn-only!).
            if saved_cfg is not None and saved_state_raw is not None:
                expected_cs = saved_cfg.get("state_checksum")
                actual_cs = _sha256_bytes(saved_state_raw)
                if isinstance(expected_cs, str) and expected_cs and expected_cs != actual_cs:
                    warnings.append(
                        IntegrityWarning(
                            code="checkpoint_checksum_drift",
                            message="run_state.json checksum differs from recorded run_config.json; allowing --resume under operator sovereignty.",
                            expected=expected_cs[:12],
                            actual=actual_cs[:12],
                        )
                    )

            if saved_state is not None:
                self._started_at = saved_state.started_at
                if self._original_wall_timeout_sec is None and saved_state.wall_timeout_sec > 0:
                    self._original_wall_timeout_sec = int(saved_state.wall_timeout_sec)
                if self._resumed_step_name is None:
                    self._resumed_step_name = _normalize_step_name(saved_state.step_name)
                if (
                    self._resumed_step_index is None
                    and saved_state.step_index is not None
                    and int(saved_state.step_index) > 0
                ):
                    self._resumed_step_index = int(saved_state.step_index)
                if (
                    self._resumed_total_steps is None
                    and saved_state.total_steps is not None
                    and int(saved_state.total_steps) > 0
                ):
                    self._resumed_total_steps = int(saved_state.total_steps)
                    self._resumed_multi_step_chain = True
                if (
                    self._resumed_completed_steps is None
                    and saved_state.completed_steps is not None
                    and int(saved_state.completed_steps) >= 0
                ):
                    self._resumed_completed_steps = int(saved_state.completed_steps)
                # Preserve prior integrity warnings too.
                self._merge_warnings(saved_state.warnings)
                if saved_state.git_commit_short and saved_state.git_commit_short != self.git_commit_short:
                    warnings.append(
                        IntegrityWarning(
                            code="git_commit_drift",
                            message="Repository git commit changed since saved run_state.json; allowing --resume under operator sovereignty.",
                            expected=saved_state.git_commit_short,
                            actual=self.git_commit_short,
                        )
                    )
                if saved_state.model != self.config.provider.model:
                    warnings.append(
                        IntegrityWarning(
                            code="model_config_drift",
                            message="Model differs from saved run_state.json; allowing --resume under operator sovereignty.",
                            expected=saved_state.model,
                            actual=self.config.provider.model,
                        )
                    )
                if saved_state.provider != self.config.provider.provider:
                    warnings.append(
                        IntegrityWarning(
                            code="provider_config_drift",
                            message="Provider differs from saved run_state.json; allowing --resume under operator sovereignty.",
                            expected=saved_state.provider,
                            actual=self.config.provider.provider,
                        )
                    )
                if saved_state.workers_count != self.config.workers_count:
                    warnings.append(
                        IntegrityWarning(
                            code="workers_count_drift",
                            message="Worker count differs from saved run_state.json; allowing --resume under operator sovereignty.",
                            expected=str(saved_state.workers_count),
                            actual=str(self.config.workers_count),
                        )
                    )
                if saved_state.arm != self.config.arm:
                    warnings.append(
                        IntegrityWarning(
                            code="arm_drift",
                            message="Arm differs from saved run_state.json; allowing --resume under operator sovereignty.",
                            expected=str(saved_state.arm),
                            actual=str(self.config.arm),
                        )
                    )

            # Resolve board protocol for `--resume` (strictly warn-only, never blocks!).
            resolved_proto, proto_warnings = resolve_board_protocol_for_resume(
                self.run_dir / BOARD_DB_FILENAME,
                explicit_mode=self.config.mode,
                run_config=saved_cfg,
                run_state=saved_state.to_dict() if saved_state is not None else None,
                default_protocol=self._effective_protocol,
            )
            warnings.extend(proto_warnings)
            self._effective_protocol = resolved_proto
            self._effective_mode = (
                RunMode.FREE_COLLAB
                if resolved_proto == BoardProtocol.FREE_COLLAB
                else RunMode.TRACK_A
            )

            # Audit SQLite schemas (board, store, worker sessions) — strictly warn-only!
            board_tables_key = (
                "board_v2" if self._effective_protocol == BoardProtocol.FREE_COLLAB else "board"
            )
            warnings.extend(
                _check_sqlite_required_tables(
                    self.run_dir / BOARD_DB_FILENAME,
                    RUNNER_REQUIRED_TABLES[board_tables_key],
                    label="board.sqlite3",
                )
            )
            if self.config.arm == Arm.PF:
                warnings.extend(
                    _check_sqlite_required_tables(
                        self.run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME,
                        STORE_REQUIRED_TABLES,
                        label="store.sqlite3",
                    )
                )
            for wid in self.worker_ids:
                warnings.extend(
                    _check_sqlite_required_tables(
                        self.run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME,
                        RUNNER_REQUIRED_TABLES["session"],
                        label=f"workers/{wid}/session.sqlite3",
                    )
                )

            version = (saved_cfg or {}).get("team_delivery_version")
            eligible = self._effective_protocol == BoardProtocol.FREE_COLLAB and len(self.worker_ids) == 3
            self._team_delivery = eligible and version == TEAM_DELIVERY_VERSION
            if eligible and not self._team_delivery:
                warnings.append(
                    IntegrityWarning(
                        code="team_delivery_legacy",
                        message="Resuming without automatic team updates. Saved delivery version missing or unsupported.",
                        expected=TEAM_DELIVERY_VERSION,
                        actual=str(version),
                    )
                )
        self._resume_saved_state = saved_state
        if self.config.arm == Arm.PF:
            self._checkpoint_features = resolve_checkpoint_features(
                (saved_cfg or {}) if self.config.resume else None, warnings
            )

        seg_info = init_segment_tracking(
            resume=self.config.resume,
            saved_cfg=saved_cfg,
            saved_state=saved_state,
            git_commit_short=self.git_commit_short,
            git_dirty=self.git_dirty,
        )
        self._segment_commits = list(seg_info["segment_commits"])
        self._resume_count = int(seg_info["resume_count"])
        self._hold_count = int(seg_info["hold_count"])
        self._version_drift = bool(seg_info["version_drift"])
        self._host_load_start = seg_info["host_load_start"]
        self._prev_container_cpu_ms_by_worker = dict(seg_info["prev_container_cpu_ms_by_worker"])
        self._prev_host_runner_cpu_ms = int(seg_info["prev_host_runner_cpu_ms"])
        self._segment_host_cpu_baseline_ms = int(seg_info["segment_host_cpu_baseline_ms"])
        self._resume_segments = list(seg_info["resume_segments"])
        if self._team_delivery and self._resume_segments:
            self._resume_segments[-1]["team_delivery_version"] = TEAM_DELIVERY_VERSION

        if warnings:
            _emit_warnings(warnings)
            self._merge_warnings(warnings)

    def _resolve_multi_step_plan(
        self,
    ) -> tuple[bool, tuple[MultiStepSpec, ...], tuple[MultiStepSpec, ...], str, MultiStepSpec | None]:
        """Resolve multi-step chain execution vs 100%-compatible single-step mode.

        Returns `(is_chain_mode, all_steps, selected_steps, reward_strategy, pinned_single_step)`.
        """
        multi_step = getattr(self.spec, "multi_step", None)
        all_steps = tuple(getattr(multi_step, "steps", ())) if multi_step is not None else ()
        reward_strategy = (
            str(getattr(multi_step, "reward_strategy", "mean") or "mean")
            if multi_step is not None
            else "mean"
        )
        if not all_steps:
            return False, (), (), reward_strategy, None

        cfg_step_name = _normalize_step_name(self.config.step_name)
        cfg_step_index = self.config.step_index
        pinned_by_config = (cfg_step_index is not None) or (cfg_step_name is not None)
        pinned_by_resume = (
            self.config.resume
            and (not self._resumed_multi_step_chain)
            and (self._resumed_step_index is not None or self._resumed_step_name is not None)
        )

        if pinned_by_config or pinned_by_resume or self._effective_mode != RunMode.FREE_COLLAB:
            pinned_step: MultiStepSpec | None = None
            target_name = cfg_step_name or self._resumed_step_name
            target_index = cfg_step_index if cfg_step_index is not None else self._resumed_step_index
            if target_name is not None:
                for st in all_steps:
                    if _normalize_step_name(getattr(st, "name", None)) == target_name:
                        pinned_step = st
                        break
            if pinned_step is None and target_index is not None:
                for st in all_steps:
                    if getattr(st, "index", None) == int(target_index):
                        pinned_step = st
                        break
            return False, all_steps, (), reward_strategy, pinned_step

        effective_max_steps = (
            self.config.max_steps
            if self.config.max_steps is not None
            else (self._resumed_max_steps if self.config.resume else None)
        )
        selected_steps = (
            all_steps[:effective_max_steps]
            if effective_max_steps is not None
            else all_steps
        )
        return True, all_steps, selected_steps, reward_strategy, None

    # ------------------------------------------------------------------
    # State persistence (`run_state.json` & `run_config.json`)
    # ------------------------------------------------------------------

    def _current_wall_ms(self) -> int:
        if self._wall_clock_paused:
            return self._accumulated_wall_ms
        return self._accumulated_wall_ms + max(
            0, round((float(self._clock()) - self._segment_start_mono) * 1000.0)
        )

    def _persisted_wall_timeout_sec(self) -> int:
        if self.config.resume and self._original_wall_timeout_sec is not None:
            return self._original_wall_timeout_sec
        return self.config.wall_timeout_sec

    def _merged_container_cpu_ms_by_worker(self) -> dict[str, int]:
        merged = dict(self._prev_container_cpu_ms_by_worker)
        if self._runtime is not None and callable(getattr(self._runtime, "collected_container_cpu_ms", None)):
            for wid, ms in self._runtime.collected_container_cpu_ms().items():
                merged[wid] = merged.get(wid, 0) + int(ms)
        return merged

    def _current_host_runner_cpu_ms(self) -> int:
        return self._prev_host_runner_cpu_ms + max(0, host_process_cpu_ms() - self._segment_host_cpu_baseline_ms)

    def _capture_free_board_meta(self) -> dict[str, Any] | None:
        if isinstance(self._board, FreeCollabBoardService):
            with contextlib.suppress(Exception):
                bs = self._board.summary()
                iso = tuple(
                    m.worker_id
                    for m in self._board.list_members()
                    if m.state == MemberLogicalState.ISOLATED
                )
                meta = {
                    "board_protocol": str(BoardProtocol.FREE_COLLAB),
                    "board_phase": str(bs.global_phase),
                    "verifier_id": bs.verifier_id,
                    "acceptance_epoch": bs.acceptance_epoch,
                    "bound_trunk_version": bs.bound_trunk_version,
                    "degraded": bs.degraded,
                    "available_workers_count": bs.members_available,
                    "isolated_workers": iso,
                    "step_index": bs.step_index,
                }
                with self._lock:
                    self._cached_free_board_meta = meta
                    self._cached_free_board_step_name = _normalize_step_name(bs.step_name)
                return meta
        with self._lock:
            return dict(self._cached_free_board_meta) if self._cached_free_board_meta is not None else None

    def _resolve_active_step_name(
        self,
        *,
        board_step_name: str | None = None,
        step_index: int | None = None,
    ) -> str | None:
        from_arg = _normalize_step_name(board_step_name)
        if from_arg is not None:
            return from_arg
        if isinstance(self._board, FreeCollabBoardService):
            with contextlib.suppress(Exception):
                bs = self._board.summary()
                live_step_name = _normalize_step_name(bs.step_name)
                if live_step_name is not None:
                    return live_step_name
        with self._lock:
            cached_step_name = self._cached_free_board_step_name
        if cached_step_name is not None:
            return cached_step_name
        if self._multi_step_active_step is not None:
            active_step_name = _normalize_step_name(self._multi_step_active_step.name)
            if active_step_name is not None:
                return active_step_name
        from_cfg = _normalize_step_name(self.config.step_name)
        if from_cfg is not None:
            return from_cfg
        if self._resumed_step_name is not None:
            return self._resumed_step_name
        if getattr(self.spec, "multi_step", None) is not None:
            eff_index: int | None = None
            if step_index is not None and (
                int(step_index) > 1
                or self.config.step_index is not None
                or self._resumed_step_index is not None
            ):
                eff_index = int(step_index)
            elif self.config.step_index is not None:
                eff_index = int(self.config.step_index)
            elif self._resumed_step_index is not None:
                eff_index = int(self._resumed_step_index)
            return _resolve_step_name_from_spec(self.spec, eff_index)
        return None

    def _call_verify_workspace(
        self,
        workspace_dir: Path,
        *,
        log_dir: Path,
        step_name: str | None,
    ) -> VerificationResult:
        verify_kwargs: dict[str, Any] = {
            "log_dir": log_dir,
            "allow_internet": bool(self._network.verifier_allow_internet),
            "run_id": self.config.run_id,
            "arm": self.config.arm,
        }
        if _callable_accepts_kwarg(self.adapter.verify_workspace, "network_policy"):
            verify_kwargs["network_policy"] = self._network.network_policy
        if step_name is not None or _callable_accepts_kwarg(self.adapter.verify_workspace, "step_name"):
            verify_kwargs["step_name"] = step_name
        return self.adapter.verify_workspace(
            self.spec,
            workspace_dir,
            **verify_kwargs,
        )

    def _snapshot_run_state(
        self,
        *,
        status: RunStatus,
        pause_reason: PauseReason | None = None,
        ended_at: str | None = None,
    ) -> RunState:
        free_meta = (
            self._capture_free_board_meta()
            if self._effective_protocol == BoardProtocol.FREE_COLLAB
            else None
        )
        with self._lock:
            workers = tuple(self._worker_snapshots[wid] for wid in self.worker_ids if wid in self._worker_snapshots)
            warnings = tuple(self._warnings)
        isolated_from_workers = tuple(sorted(w.worker_id for w in workers if w.status == WorkerStatus.ISOLATED))
        eff_step_index = (
            self._multi_step_active_step.index
            if self._multi_step_active_step is not None
            else (self.config.step_index if self.config.step_index is not None else self._resumed_step_index)
        )
        extra_kwargs: dict[str, Any] = {
            "degraded": bool(isolated_from_workers),
            "available_workers_count": max(0, self.config.workers_count - len(isolated_from_workers)),
            "isolated_workers": isolated_from_workers,
            "step_index": eff_step_index,
        }
        if self._multi_step_chain_mode:
            extra_kwargs["total_steps"] = len(self._multi_step_all_steps)
            extra_kwargs["selected_steps"] = len(self._multi_step_selected_steps)
            extra_kwargs["chain_progress"] = self._chain_progress
            extra_kwargs["completed_steps"] = (
                self._multi_step_completed_steps if self._multi_step_completed_steps is not None else 0
            )
            if self._step_phase is not None:
                extra_kwargs["step_phase"] = self._step_phase
                extra_kwargs["step_phase_started_at"] = self._step_phase_started_at
        if self._effective_protocol == BoardProtocol.FREE_COLLAB:
            extra_kwargs["board_protocol"] = str(BoardProtocol.FREE_COLLAB)
            if free_meta is not None:
                merged_iso = tuple(
                    sorted(set(isolated_from_workers) | set(free_meta.get("isolated_workers") or ()))
                )
                extra_kwargs.update(free_meta)
                extra_kwargs["isolated_workers"] = merged_iso
                extra_kwargs["degraded"] = bool(free_meta.get("degraded")) or bool(merged_iso)
                extra_kwargs["available_workers_count"] = min(
                    int(free_meta.get("available_workers_count", self.config.workers_count)),
                    max(0, self.config.workers_count - len(merged_iso)),
                )
                if extra_kwargs.get("step_index") is None and eff_step_index is not None:
                    extra_kwargs["step_index"] = eff_step_index
        cli_archive_integrity = (
            self._cli_recorder.integrity_summary() if self._cli_recorder is not None else None
        )
        if self._cli_recorder is not None:
            rec_warns = self._cli_recorder.integrity_warnings()
            if rec_warns:
                self._merge_warnings(rec_warns)
                with self._lock:
                    warnings = tuple(self._warnings)
        return RunState(
            run_id=self.config.run_id,
            task_slug=self.spec.slug,
            arm=self.config.arm,
            mode=self._effective_mode,
            status=status,
            workers_count=self.config.workers_count,
            model=self.config.provider.model,
            provider=self.config.provider.provider,
            git_commit_short=self.git_commit_short,
            wall_timeout_sec=self._persisted_wall_timeout_sec(),
            max_total_tokens=self.config.max_total_tokens,
            pause_reason=pause_reason,
            started_at=self._started_at,
            updated_at=utc_now_iso(),
            ended_at=ended_at,
            workers=workers,
            warnings=warnings,
            step_name=self._resolve_active_step_name(),
            comparison_unit_id=self.config.comparison_unit_id,
            model_batch_id=self.config.model_batch_id,
            order_seed=self.config.order_seed,
            order_slot=self.config.order_slot,
            run_kind=normalize_run_kind(self.config.run_kind),
            repeat_idx=self.config.repeat_idx,
            parent_unit_id=self.config.parent_unit_id,
            git_dirty=self.git_dirty,
            segment_commits=tuple(self._segment_commits),
            version_drift=self._version_drift,
            resumed=self._resume_count > 0,
            resume_count=self._resume_count,
            hold_count=self._hold_count,
            cli_archive_integrity=cli_archive_integrity,
            **extra_kwargs,
        )

    def _persist_run_config(
        self,
        *,
        state_checksum: str | None = None,
        accumulated_wall_ms: int | None = None,
    ) -> None:
        if state_checksum is None:
            state_path = self.run_dir / RUN_STATE_FILENAME
            if state_path.is_file():
                state_checksum = _sha256_bytes(state_path.read_bytes())
        persisted_wall_timeout = self._persisted_wall_timeout_sec()
        eff_wall_ms = accumulated_wall_ms if accumulated_wall_ms is not None else self._current_wall_ms()
        ctr_cpu_map = self._merged_container_cpu_ms_by_worker()
        cfg_payload: dict[str, Any] = {
            "schema_version": RUN_CONFIG_SCHEMA_VERSION,
            "mode": self._effective_mode.value,
            "run_id": self.config.run_id,
            "task_dir": str(self.config.task_dir.resolve()),
            "task_slug": self.spec.slug,
            "arm": str(self.config.arm),
            "workers_count": self.config.workers_count,
            "comparison_unit_id": self.config.comparison_unit_id,
            "model_batch_id": self.config.model_batch_id,
            "order_seed": self.config.order_seed,
            "order_slot": self.config.order_slot,
            "run_kind": normalize_run_kind(self.config.run_kind),
            "repeat_idx": self.config.repeat_idx,
            "parent_unit_id": self.config.parent_unit_id,
            "step_index": (
                self._multi_step_active_step.index
                if self._multi_step_active_step is not None
                else (self.config.step_index if self.config.step_index is not None else self._resumed_step_index)
            ),
            "step_name": self._resolve_active_step_name(),
            **self._network.to_run_config_fields(),
            "host_user_fallback": self.config.host_user_fallback,
            "policy_path": str(self.config.host_task_policy_path.resolve())
            if self.config.host_task_policy_path
            else None,
            "checkpoint_dir": None,
            "fork_at_turns": None,
            "fork_at_tokens": None,
            "model": self.config.provider.model,
            "provider": self.config.provider.provider,
            "endpoint": self.config.provider.endpoint,
            "protocol": self.config.provider.protocol,
            "reasoning_effort": self.config.provider.reasoning_effort,
            "reasoning_summary": self.config.provider.reasoning_summary,
            "api_key_env": self.config.provider.api_key_env,
            "max_request_seconds": self.config.provider.max_request_seconds,
            "repo_root": self.repo_root,
            "git_commit_short": self.git_commit_short,
            "git_dirty": self.git_dirty,
            "segment_commits": list(self._segment_commits),
            "version_drift": self._version_drift,
            "resumed": self._resume_count > 0,
            "resume_count": self._resume_count,
            "hold_count": self._hold_count,
            "resume_segments": list(self._resume_segments),
            "host_load_start": self._host_load_start,
            "host_load_end": self._host_load_end,
            "container_cpu_ms_by_worker": ctr_cpu_map,
            "container_cpu_ms_total": sum(ctr_cpu_map.values()) if ctr_cpu_map else None,
            "host_runner_cpu_ms": self._current_host_runner_cpu_ms(),
            "wall_timeout_sec": persisted_wall_timeout,
            "max_total_tokens": self.config.max_total_tokens,
            "compact_threshold_tokens": self.config.compact_threshold_tokens,
            "compact_tail_tokens": self.config.compact_tail_tokens,
            "accumulated_wall_ms": eff_wall_ms,
            "state_checksum": state_checksum,
            "updated_at": utc_now_iso(),
        }
        if self._effective_protocol == BoardProtocol.FREE_COLLAB:
            cfg_payload["board_protocol"] = str(BoardProtocol.FREE_COLLAB)
            if self._team_delivery:
                cfg_payload["team_delivery_version"] = TEAM_DELIVERY_VERSION
            cfg_payload["max_all_waiting_nudges"] = int(self.config.max_all_waiting_nudges)
        if self._multi_step_chain_mode:
            cfg_payload["multi_step_chain"] = True
            cfg_payload["total_steps"] = len(self._multi_step_all_steps)
            cfg_payload["selected_steps"] = len(self._multi_step_selected_steps)
            cfg_payload["completed_steps"] = (
                self._multi_step_completed_steps if self._multi_step_completed_steps is not None else 0
            )
            if self._step_phase is not None:
                cfg_payload["step_phase"] = self._step_phase
                cfg_payload["step_phase_started_at"] = self._step_phase_started_at
            cfg_payload["max_steps"] = (
                self.config.max_steps
                if self.config.max_steps is not None
                else (self._resumed_max_steps if self.config.resume else None)
            )
            cfg_payload["pass_threshold"] = float(self.config.pass_threshold)
        if self.config.resume:
            cfg_payload["last_resume_wall_timeout_sec"] = (
                self._last_resume_wall_timeout_sec
                if self._last_resume_wall_timeout_sec is not None
                else self.config.wall_timeout_sec
            )
        if self._cli_recorder is not None:
            cfg_payload["cli_measurement_source"] = CLI_MEASUREMENT_SOURCE_HOST_RPC
            cfg_payload["cli_measurement_version"] = CLI_MEASUREMENT_SCHEMA_VERSION
            cfg_payload["cli_exec_coverage"] = self._cli_recorder.coverage_snapshot()
        if self.config.arm == Arm.PF:
            cfg_payload["workspace_checkpoints"] = asdict(self._checkpoint_features)
        write_run_config(self.run_dir, cfg_payload)

    def _persist_run_state_snapshot(
        self,
        state: RunState,
        *,
        accumulated_wall_ms: int | None = None,
    ) -> RunState:
        raw_state = state.to_json()
        _atomic_write_text(self.run_dir / RUN_STATE_FILENAME, raw_state)
        self._persist_run_config(
            state_checksum=_sha256_bytes(raw_state.encode("utf-8")),
            accumulated_wall_ms=accumulated_wall_ms,
        )
        return state

    def _persist_state(
        self,
        *,
        status: RunStatus,
        pause_reason: PauseReason | None = None,
        ended_at: str | None = None,
    ) -> RunState:
        state = self._snapshot_run_state(status=status, pause_reason=pause_reason, ended_at=ended_at)
        return self._persist_run_state_snapshot(state)

    def _record_worker_progress(self, worker_id: str, *, now_mono: float | None = None) -> None:
        ts = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            prev = self._worker_last_progress_mono.get(worker_id)
            if prev is None or ts > prev:
                self._worker_last_progress_mono[worker_id] = ts

    def _inspect_worker_session_progress(self, worker_id: str) -> tuple[bool, int, bool]:
        """Read-only probe of `session.sqlite3` for cold-start barrier progress gating.

        Returns `(has_inflight_llm, checkpoint_turns, has_draft_paths)`.
        """
        sdb = self.run_dir / WORKERS_DIRNAME / worker_id / SESSION_DB_FILENAME
        if not sdb.is_file():
            return False, 0, False
        has_inflight = False
        turns = 0
        has_draft_paths = False
        with contextlib.suppress(Exception):
            conn = sqlite3.connect(f"file:{sdb.resolve()}?mode=ro", uri=True, timeout=1.0)
            try:
                row = conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
                if row and row[0]:
                    st = json.loads(str(row[0]))
                    if isinstance(st, dict):
                        turns = int(st.get("turns") or 0)
                        drafts = st.get("draft_paths")
                        if isinstance(drafts, list) and len(drafts) > 0:
                            has_draft_paths = True
                att_row = conn.execute(
                    "SELECT started FROM attempts WHERE status = 'in_flight' ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if att_row is not None:
                    started_ts = att_row[0]
                    if isinstance(started_ts, (int, float)):
                        if (time.time() - float(started_ts)) < (float(self.config.provider.max_request_seconds) + 30.0):
                            has_inflight = True
                    else:
                        has_inflight = True
            finally:
                conn.close()
        return has_inflight, turns, has_draft_paths

    def _should_extend_cold_start_barrier(
        self,
        leader_id: str,
        *,
        now_mono: float,
    ) -> tuple[bool, str]:
        """Decide whether peer workers should dynamically wait past soft cold-start timeout."""
        with self._lock:
            snap = self._worker_snapshots.get(leader_id)
            last_prog = self._worker_last_progress_mono.get(leader_id)
            iso_ev = self._worker_isolated_events.get(leader_id)
            is_isolated_ev = iso_ev.is_set() if iso_ev is not None else False
            is_exited = leader_id in self._exited_workers
        if (
            snap is None
            or is_isolated_ev
            or is_exited
            or snap.status in (WorkerStatus.ISOLATED, WorkerStatus.FAILED)
        ):
            return False, "leader_unhealthy"

        has_inflight_llm, ckpt_turns, has_draft_paths = self._inspect_worker_session_progress(leader_id)
        if has_inflight_llm:
            self._record_worker_progress(leader_id, now_mono=now_mono)
        effective_turns = max(int(snap.turns), ckpt_turns)

        if has_draft_paths:
            return False, "leader_has_drafts"
        if effective_turns > DEFAULT_COLD_START_PLANNING_MAX_TURNS:
            return False, "leader_exceeded_planning_turns"

        stall_timeout = max(0.0, float(self.config.cold_start_stall_timeout_sec))
        recent_progress = last_prog is not None and (now_mono - last_prog) < stall_timeout
        if has_inflight_llm or recent_progress:
            return True, ("inflight_llm" if has_inflight_llm else "recent_progress")
        return False, "leader_stalled"

    def _evaluate_cold_start_barrier(
        self,
        *,
        leader_id: str,
        open_tasks: Sequence[Any],
        all_tasks: Sequence[Any],
        quorum: int,
        now_mono: float,
        soft_deadline: float,
        hard_deadline: float,
    ) -> tuple[bool, bool, bool, str, float | None]:
        """Evaluate quorum + settle-aware cold-start barrier for a waiting peer worker.

        Returns `(should_wait, barrier_timed_out, barrier_extended, reason, next_settle_wait_sec)`.
        """
        non_cancelled = [t for t in all_tasks if t.status != BoardTaskStatus.CANCELLED]
        open_count = len(open_tasks)
        non_cancelled_count = len(non_cancelled)

        if self._cold_start_barrier_released.is_set():
            with self._lock:
                timed_out = self._cold_start_barrier_timed_out
            return False, (timed_out and non_cancelled_count == 0), False, "already_released", None

        # 1. Target open-task quorum met: every waiting peer has a task ready immediately.
        if open_count >= quorum:
            with self._lock:
                self._cold_start_barrier_timed_out = False
                self._cold_start_barrier_released.set()
            return False, False, False, "quorum_met", None

        # 2. Post-first-task bounded settle window (>= 1 real task exists, below quorum).
        if non_cancelled_count >= 1:
            if any(t.claimed_by == leader_id for t in non_cancelled):
                with self._lock:
                    self._cold_start_barrier_timed_out = False
                    self._cold_start_barrier_released.set()
                return False, False, False, "leader_claimed_task", None

            with self._lock:
                leader_snap = self._worker_snapshots.get(leader_id)
                leader_iso_ev = self._worker_isolated_events.get(leader_id)
                leader_isolated = leader_iso_ev.is_set() if leader_iso_ev is not None else False
                leader_exited = leader_id in self._exited_workers
                leader_completed = leader_id in self._worker_completed_sessions

            if (
                leader_snap is None
                or leader_isolated
                or leader_exited
                or leader_snap.status
                in (WorkerStatus.ISOLATED, WorkerStatus.FAILED, WorkerStatus.DONE, WorkerStatus.HOLD)
            ):
                with self._lock:
                    self._cold_start_barrier_timed_out = False
                    self._cold_start_barrier_released.set()
                return False, False, False, "leader_inactive", None

            if leader_completed:
                with self._lock:
                    self._cold_start_barrier_timed_out = False
                    self._cold_start_barrier_released.set()
                return False, False, False, "leader_session_complete", None

            has_inflight_llm, ckpt_turns, has_draft_paths = self._inspect_worker_session_progress(leader_id)
            if has_inflight_llm:
                self._record_worker_progress(leader_id, now_mono=now_mono)
            effective_turns = max(int(leader_snap.turns), ckpt_turns)
            if has_draft_paths:
                with self._lock:
                    self._cold_start_barrier_timed_out = False
                    self._cold_start_barrier_released.set()
                return False, False, False, "leader_has_drafts", None
            if effective_turns > DEFAULT_COLD_START_PLANNING_MAX_TURNS:
                with self._lock:
                    self._cold_start_barrier_timed_out = False
                    self._cold_start_barrier_released.set()
                return False, False, False, "leader_exceeded_planning_turns", None

            settle_sec = max(0.0, float(self.config.cold_start_settle_sec))
            latest_age = _latest_task_post_age_sec(non_cancelled)
            if latest_age is not None and latest_age >= settle_sec:
                with self._lock:
                    self._cold_start_barrier_timed_out = False
                    self._cold_start_barrier_released.set()
                return False, False, False, "settle_window_elapsed", None
            remaining_settle = max(0.01, settle_sec - latest_age) if latest_age is not None else settle_sec

            if now_mono >= hard_deadline:
                with self._lock:
                    self._cold_start_barrier_timed_out = False
                    self._cold_start_barrier_released.set()
                return False, False, False, "hard_cap", None
            if now_mono >= soft_deadline:
                can_extend, ext_reason = self._should_extend_cold_start_barrier(leader_id, now_mono=now_mono)
                if not can_extend:
                    with self._lock:
                        self._cold_start_barrier_timed_out = False
                        self._cold_start_barrier_released.set()
                    return False, False, False, f"soft_timeout:{ext_reason}", None
                return True, False, True, f"settle_extended:{ext_reason}", remaining_settle
            return True, False, False, "waiting_quorum_or_settle", remaining_settle

        # 3. Pre-first-task cold-start wait (0 non-cancelled tasks): progress-aware soft/hard cap.
        if now_mono < soft_deadline:
            return True, False, False, "waiting_first_task", None
        if now_mono >= hard_deadline:
            with self._lock:
                self._cold_start_barrier_timed_out = True
                self._cold_start_barrier_released.set()
            return False, True, False, "hard_cap", None

        can_extend, ext_reason = self._should_extend_cold_start_barrier(leader_id, now_mono=now_mono)
        if can_extend:
            return True, False, True, f"extended:{ext_reason}", None
        with self._lock:
            self._cold_start_barrier_timed_out = True
            self._cold_start_barrier_released.set()
        return False, True, False, f"soft_timeout:{ext_reason}", None

    def _refresh_worker_snapshots_from_db(self) -> None:
        """Best-effort read-only refresh of worker turns/tokens from session.sqlite3."""
        for wid in self.worker_ids:
            sdb = self.run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME
            if not sdb.is_file():
                continue
            with contextlib.suppress(Exception):
                conn = sqlite3.connect(f"file:{sdb.resolve()}?mode=ro", uri=True, timeout=2.0)
                conn.row_factory = sqlite3.Row
                try:
                    usage = summarize_session_usage(conn)
                    turns = 0
                    row = conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
                    if row and row[0]:
                        st = json.loads(str(row[0]))
                        turns = int(st.get("turns") or 0)
                    has_inflight = (
                        conn.execute("SELECT 1 FROM attempts WHERE status = 'in_flight' LIMIT 1").fetchone() is not None
                    )
                finally:
                    conn.close()
                with self._lock:
                    prev = self._worker_snapshots.get(wid)
                    if prev is None:
                        continue
                    next_turns = max(prev.turns, turns)
                    next_tokens = max(prev.total_tokens, usage.total_tokens)
                if next_turns != prev.turns or next_tokens != prev.total_tokens:
                    self._record_worker_progress(wid)
                    self._update_worker_snapshot(wid, turns=next_turns, total_tokens=next_tokens)
                elif has_inflight:
                    self._record_worker_progress(wid)

    def _update_worker_snapshot(
        self,
        worker_id: str,
        *,
        status: WorkerStatus | None = None,
        container_name: str | None = None,
        pause_reason: PauseReason | None = None,
        clear_pause: bool = False,
        turns: int | None = None,
        total_tokens: int | None = None,
    ) -> None:
        active_task_id: str | None = None
        logical_state: str | None = None
        ready_trunk_version: str | None = None
        if isinstance(self._board, FreeCollabBoardService):
            with contextlib.suppress(Exception):
                member = self._board.get_member(worker_id)
                if member is not None:
                    logical_state = str(member.state)
                    ready_trunk_version = member.ready_trunk_version or None
        elif isinstance(self._board, BoardService):
            with contextlib.suppress(Exception):
                for t in self._board.list_tasks(status=BoardTaskStatus.IN_PROGRESS):
                    if t.claimed_by == worker_id:
                        active_task_id = t.id
                        break

        with self._lock:
            prev = self._worker_snapshots[worker_id]
            new_pause = None if clear_pause else (pause_reason if pause_reason is not None else prev.pause_reason)
            self._worker_snapshots[worker_id] = WorkerStateSnapshot(
                worker_id=worker_id,
                session_id=prev.session_id,
                status=status if status is not None else prev.status,
                container_name=container_name if container_name is not None else prev.container_name,
                pause_reason=new_pause,
                active_task_id=active_task_id,
                logical_state=logical_state if logical_state is not None else prev.logical_state,
                ready_trunk_version=(
                    ready_trunk_version if ready_trunk_version is not None else prev.ready_trunk_version
                ),
                turns=turns if turns is not None else prev.turns,
                total_tokens=total_tokens if total_tokens is not None else prev.total_tokens,
                updated_at=utc_now_iso(),
            )

    # ------------------------------------------------------------------
    # Coordination controls: team stop, worker isolation, watchdog
    # ------------------------------------------------------------------

    def _is_stopping(self) -> bool:
        return (
            self._signal_stop_requested
            or self._stop_event.is_set()
            or self._step_finalized_event.is_set()
            or self._step_timeout_event.is_set()
            or self._teardown_started.is_set()
            or (self._board is not None and self._board.is_finalized())
        )

    def _set_all_worker_cancel_events(self, *, exclude_worker: str | None = None) -> None:
        for wid, ev in self._worker_cancel_events.items():
            if exclude_worker is not None and wid == exclude_worker:
                continue
            ev.set()

    def _render_compact_board_snapshot(
        self,
        *,
        max_chars: int = _AMBIENT_BOARD_SNAPSHOT_MAX_CHARS,
        notes_limit: int = 10,
        delivery: _TeamDelivery | None = None,
    ) -> str:
        if self._board is None:
            return ""
        with contextlib.suppress(Exception):
            if isinstance(self._board, FreeCollabBoardService):
                snap = self._board.status_snapshot(
                    worker_id=None,
                    notes_limit=notes_limit,
                    current_step_only=True,
                    record_call=False,
                )
                rows: dict[int, str] = {}
                raw = _format_status_text(snap, rows=rows).strip()
                if delivery:
                    delivery.snapshot_rows = {
                        seq: line for seq, line in rows.items() if not self._board.has_acked_event(delivery.worker, seq)
                    }
            else:
                resp = dispatch_board_cli(self._board, ["list"])
                raw = resp.stdout.strip()
            if not raw:
                return ""
            bounded, _ = truncate_head_tail(raw, max_chars=max_chars)
            return bounded
        return ""

    def _sync_runtime_idle(self, worker_id: str) -> None:
        """Synchronize runtime idle flag outside `self._lock`."""
        with self._lock:
            is_parked = (worker_id in self._idle_parked_workers) or (worker_id in self._hold_waiting_workers)
        if callable(getattr(self._runtime, "set_worker_idle", None)):
            self._runtime.set_worker_idle(worker_id, is_parked)

    def _enter_idle_parked(self, worker_id: str, now_mono: float) -> None:
        became_idle = False
        with self._lock:
            if worker_id not in self._idle_parked_workers:
                self._idle_parked_workers.add(worker_id)
                self._idle_parked_since[worker_id] = now_mono
                became_idle = True
        if became_idle:
            self._sync_runtime_idle(worker_id)

    def _clear_idle_parked(self, worker_id: str) -> None:
        was_idle = False
        with self._lock:
            if worker_id in self._idle_parked_workers:
                self._idle_parked_workers.discard(worker_id)
                was_idle = True
            self._idle_parked_since.pop(worker_id, None)
        if was_idle:
            self._sync_runtime_idle(worker_id)

    def _is_worker_healthy_locked(self, worker_id: str) -> bool:
        """Return True iff `worker_id` is alive/non-isolated (caller must hold `self._lock`)."""
        if worker_id in self._exited_workers:
            return False
        iso_ev = self._worker_isolated_events.get(worker_id)
        if iso_ev is not None and iso_ev.is_set():
            return False
        snap = self._worker_snapshots.get(worker_id)
        if snap is None:
            return False
        return snap.status not in (WorkerStatus.ISOLATED, WorkerStatus.FAILED)

    def _has_active_peer_progress_candidate_locked(
        self,
        worker_id: str,
        all_tasks: Sequence[Any],
    ) -> bool:
        """Return True iff another healthy peer is actively working or free to claim open work.

        Caller must hold `self._lock`. Used to prevent mutual-wait deadlocks when a worker
        holding an `in_progress` task pauses waiting on a peer dependency: waiting is allowed
        ONLY when at least one other healthy peer is actively working on an `in_progress` task
        (not idle-parked, not hold-waiting, not isolated/exited), OR an `open` task exists and
        at least one other healthy peer holds no `in_progress` task and is not in
        `_hold_waiting_workers`.
        """
        other_healthy = [w for w in self.worker_ids if w != worker_id and self._is_worker_healthy_locked(w)]
        if not other_healthy:
            return False
        other_healthy_set = set(other_healthy)
        in_progress_owners: set[str] = set()
        has_open = False
        for task in all_tasks:
            if task.status == BoardTaskStatus.IN_PROGRESS:
                owner = task.claimed_by
                if owner:
                    in_progress_owners.add(owner)
                if (
                    owner
                    and owner != worker_id
                    and owner in other_healthy_set
                    and owner not in self._idle_parked_workers
                    and owner not in self._hold_waiting_workers
                ):
                    return True
            elif task.status == BoardTaskStatus.OPEN:
                has_open = True
        if has_open:
            return any(w not in in_progress_owners and w not in self._hold_waiting_workers for w in other_healthy)
        return False

    def _try_enter_hold_wait(self, worker_id: str, all_tasks: Sequence[Any]) -> bool:
        """Atomically enter hold-wait ONLY if another healthy peer can still make progress."""
        with self._lock:
            if not self._has_active_peer_progress_candidate_locked(worker_id, all_tasks):
                return False
            self._hold_waiting_workers.add(worker_id)
        self._sync_runtime_idle(worker_id)
        return True

    def _clear_hold_wait(self, worker_id: str) -> None:
        was_waiting = False
        with self._lock:
            if worker_id in self._hold_waiting_workers:
                self._hold_waiting_workers.discard(worker_id)
                was_waiting = True
        if was_waiting:
            self._sync_runtime_idle(worker_id)

    def _maybe_enqueue_hold_reminders(self, now_mono: float) -> None:
        """Enqueue soft ghost-lock reminders when a normal task is long-held while peers sit idle."""
        if self._board is None or self._is_stopping():
            return
        with self._lock:
            idle_peers = sorted(self._idle_parked_workers)
        if not idle_peers:
            return
        with contextlib.suppress(Exception):
            integ_state, _ = self._board.integration_state()
            if integ_state != IntegrationState.PENDING:
                return
            if self._board.list_tasks(status=BoardTaskStatus.OPEN, limit=1):
                return
            min_age_sec = max(0.0, float(self.config.hold_reminder_age_sec))
            cooldown_sec = max(0.0, float(self.config.hold_reminder_cooldown_sec))
            long_held = self._board.list_long_held_normal_tasks(min_age_sec=min_age_sec)
            for item in long_held:
                holder = item.get("claimed_by")
                task_id = item.get("task_id")
                if not holder or not task_id:
                    continue
                peer_list = [p for p in idle_peers if p != holder]
                if not peer_list:
                    continue
                with self._lock:
                    last_sent = self._last_hold_reminder_mono.get(str(holder))
                    if last_sent is not None and (now_mono - last_sent) < cooldown_sec:
                        continue
                    self._last_hold_reminder_mono[str(holder)] = now_mono
                age_str = _format_compact_duration(float(item.get("age_sec") or 0.0))
                peers_str = ", ".join(peer_list)
                msg = (
                    f"You have held {task_id} for {age_str} while 0 open tasks remain and peer(s) "
                    f"[{peers_str}] are idle; run `board done {task_id} -m \"<summary>\"` if finished "
                    '(or register genuinely missing follow-up work atomically via `board post "<title>" --claim` once done). '
                    f"{INTEGRATION_TOPOLOGY_HINT}."
                )
                self._board.enqueue_worker_notice(str(holder), "hold_reminder", msg)

    def _on_integration_unlocked(self, integ_task: BoardTask, triggered_by_worker: str) -> None:
        """Channel B: immediately enqueue `integration_unlocked` notice to active off-board peers."""
        if self._board is None or self._is_stopping():
            return
        with self._lock:
            running_peers = [
                wid
                for wid in self.worker_ids
                if wid != triggered_by_worker
                and wid in self._worker_snapshots
                and self._worker_snapshots[wid].status == WorkerStatus.RUNNING
                and wid not in self._idle_parked_workers
                and wid not in self._hold_waiting_workers
                and wid not in self._exited_workers
                and not self._worker_isolated_events[wid].is_set()
            ]
        if not running_peers:
            return
        claimed_workers: set[str] = set()
        with contextlib.suppress(Exception):
            for t in self._board.list_tasks(status=BoardTaskStatus.IN_PROGRESS):
                if t.claimed_by:
                    claimed_workers.add(t.claimed_by)
        msg = (
            f"{INTEGRATION_TASK_TAG} ({integ_task.id}) unlocked after {triggered_by_worker} completed the last task; "
            "if you have unfinished off-board edits/tests that must land before finalize, "
            'cleanly pause integration via `board post "<title>" --claim`.'
        )
        for wid in running_peers:
            if wid in claimed_workers:
                continue
            with contextlib.suppress(Exception):
                self._board.enqueue_worker_notice(wid, "integration_unlocked", msg)

    def _active_offboard_peers(self, exclude_worker: str | None = None) -> list[dict[str, Any]]:
        """Channel C: read-only snapshot of RUNNING peers with no claimed task and their tool activity."""
        with self._lock:
            candidates: list[tuple[str, _LivenessGuardedWorkspace | None]] = [
                (wid, self._guarded_workspaces.get(wid))
                for wid in self.worker_ids
                if wid != exclude_worker
                and wid in self._worker_snapshots
                and self._worker_snapshots[wid].status == WorkerStatus.RUNNING
                and wid not in self._idle_parked_workers
                and wid not in self._hold_waiting_workers
                and wid not in self._exited_workers
                and not self._worker_isolated_events[wid].is_set()
            ]
        if not candidates:
            return []
        claimed_workers: set[str] = set()
        if self._board is not None:
            with contextlib.suppress(Exception):
                for t in self._board.list_tasks(status=BoardTaskStatus.IN_PROGRESS):
                    if t.claimed_by:
                        claimed_workers.add(t.claimed_by)
        results: list[dict[str, Any]] = []
        for wid, guarded_ws in candidates:
            if wid in claimed_workers:
                continue
            now_mono = guarded_ws._monotonic() if guarded_ws is not None else time.monotonic()
            act = guarded_ws.activity_snapshot() if guarded_ws is not None else {}
            in_flight_name = act.get("in_flight_tool_name")
            in_flight_started = act.get("in_flight_tool_started_mono")
            last_finished = act.get("last_tool_finished_mono")
            if isinstance(in_flight_name, str) and in_flight_started is not None:
                results.append(
                    {
                        "worker_id": wid,
                        "in_flight_tool": in_flight_name,
                        "in_flight_sec": round(max(0.0, now_mono - float(in_flight_started)), 3),
                        "last_tool_ago_sec": None,
                    }
                )
            elif last_finished is not None:
                results.append(
                    {
                        "worker_id": wid,
                        "in_flight_tool": None,
                        "in_flight_sec": None,
                        "last_tool_ago_sec": round(max(0.0, now_mono - float(last_finished)), 3),
                    }
                )
            else:
                results.append(
                    {
                        "worker_id": wid,
                        "in_flight_tool": None,
                        "in_flight_sec": None,
                        "last_tool_ago_sec": None,
                    }
                )
        return results

    def _try_claim_midrun_idle_wake(
        self,
        worker_id: str,
        *,
        all_tasks: Sequence[Any],
        now_mono: float,
    ) -> bool:
        """Atomically grant a bounded mid-run idle wake to the longest-idle eligible peer."""
        if self._board is None or self._is_stopping():
            return False
        max_probes = int(self.config.max_midrun_idle_probes)
        if max_probes <= 0:
            return False

        # Strictly separate integration finale from mid-run starvation.
        integ_state, _ = self._board.integration_state()
        if integ_state != IntegrationState.PENDING:
            return False
        open_tasks = [t for t in all_tasks if t.status == BoardTaskStatus.OPEN]
        if open_tasks:
            return False
        in_progress_normal = sum(
            1 for t in all_tasks if (not t.is_integration) and t.status == BoardTaskStatus.IN_PROGRESS
        )
        done_normal = sum(1 for t in all_tasks if (not t.is_integration) and t.status == BoardTaskStatus.DONE)
        if in_progress_normal < 1 or done_normal < 1:
            return False

        wake_sec = max(0.0, float(self.config.midrun_idle_wake_sec))

        with self._lock:
            if worker_id not in self._idle_parked_workers:
                return False

            eligible: list[tuple[float, str]] = []
            for wid in self._idle_parked_workers:
                probes = self._midrun_probe_count.get(wid, 0)
                if probes >= max_probes:
                    continue
                parked_at = self._idle_parked_since.get(wid)
                if parked_at is None:
                    continue
                threshold = wake_sec * (2**probes)
                if (now_mono - parked_at) >= threshold:
                    eligible.append((parked_at, wid))

            if not eligible:
                return False
            eligible.sort(key=lambda item: (item[0], item[1]))
            chosen_wid = eligible[0][1]
            if chosen_wid != worker_id:
                return False

            self._midrun_probe_count[worker_id] = self._midrun_probe_count.get(worker_id, 0) + 1
            self._idle_parked_workers.discard(worker_id)
            self._idle_parked_since.pop(worker_id, None)
        self._sync_runtime_idle(worker_id)
        return True

    def _trigger_step_timeout(self, *, summary: str = "Official step agent timeout reached") -> tuple[bool, StepClosureDecision | None]:
        """Atomically close the active step due to official per-step `agent_timeout_sec` expiry.

        Arbitrates via `StepClosureArbiter` against concurrent `board finalize` or operator stop.
        NEVER marks `board.finalized=1`, NEVER marks members READY, and NEVER merges drafts.
        """
        arb = self._active_arbiter
        if arb is not None:
            won, dec = arb.try_commit(
                StepClosureKind.STEP_TIMEOUT,
                reason=str(PauseReason.STEP_TIMEOUT),
                detail=summary,
            )
            if not won:
                return False, dec
        else:
            dec = None

        self._step_timeout_event.set()
        if not self._multi_step_chain_mode:
            with self._lock:
                if self._stop_reason is None:
                    self._stop_reason = PauseReason.STEP_TIMEOUT
                self._stop_event.set()
        self._set_all_worker_cancel_events()

        freeze_fn = self._active_freeze_trunk_fn
        if freeze_fn is not None:
            with contextlib.suppress(Exception):
                freeze_fn(str(PauseReason.STEP_TIMEOUT), "")
        elif self._runtime is not None and callable(getattr(self._runtime, "freeze_trunk", None)):
            with contextlib.suppress(Exception):
                self._runtime.freeze_trunk(str(PauseReason.STEP_TIMEOUT))

        if self._board is not None:
            with contextlib.suppress(Exception):
                self._board.request_shutdown(
                    reason=str(PauseReason.STEP_TIMEOUT),
                    triggered_by="host",
                    summary=summary,
                )

        if self._multi_step_chain_mode and self._chain_state is not None and self._multi_step_active_step is not None:
            with contextlib.suppress(Exception):
                self._chain_state.update_step(
                    self._multi_step_active_step.index,
                    step_name=self._multi_step_active_step.name,
                    lifecycle="closing_timeout",
                    closure_reason=str(PauseReason.STEP_TIMEOUT),
                )
        return True, dec

    def _trigger_team_stop(self, reason: PauseReason, *, summary: str = "") -> None:
        if reason == PauseReason.STEP_TIMEOUT:
            self._trigger_step_timeout(summary=summary or "Official step agent timeout reached")
            return
        arb = self._active_arbiter
        if arb is not None:
            won, dec = arb.try_commit(
                closure_kind_for_pause_reason(reason),
                reason=str(reason),
                detail=summary,
            )
            if not won and dec.kind == StepClosureKind.FINALIZED and reason == PauseReason.WALL_TIMEOUT:
                return
            if not won and dec.kind == StepClosureKind.STEP_TIMEOUT and reason == PauseReason.WALL_TIMEOUT:
                return
        with self._lock:
            if self._stop_reason is None:
                self._stop_reason = reason
            self._stop_event.set()
        self._set_all_worker_cancel_events()
        if self._board is not None:
            with contextlib.suppress(Exception):
                self._board.request_shutdown(reason=str(reason), triggered_by="host", summary=summary)

    def _collect_worker_unpublished_drafts(self, worker_id: str) -> tuple[int, tuple[str, ...]]:
        """Read-only metadata collection of unpublished draft paths before isolating `worker_id`."""
        with self._lock:
            handle = self._handles.get(worker_id)
        if handle is None:
            return 0, ()
        rpc_store = getattr(handle, "rpc_store", None)
        rpc_lock = getattr(handle, "rpc_lock", None)
        if rpc_store is not None and callable(getattr(rpc_store, "drafts", None)):
            with contextlib.suppress(Exception):
                lock_ctx: Any = rpc_lock if rpc_lock is not None else contextlib.nullcontext()
                with lock_ctx:
                    drafts = rpc_store.drafts(worker_id)
                paths = tuple(
                    str(d["path"]) if isinstance(d, Mapping) else str(getattr(d, "path", d))
                    for d in drafts
                    if (isinstance(d, Mapping) and d.get("path")) or (not isinstance(d, Mapping) and getattr(d, "path", d))
                )
                return len(paths), paths[:10]
        tool_store = getattr(handle, "tool_store", None)
        if tool_store is not None and callable(getattr(tool_store, "drafts", None)):
            with contextlib.suppress(Exception):
                drafts = tool_store.drafts(worker_id)
                paths = tuple(
                    str(d["path"]) if isinstance(d, Mapping) else str(getattr(d, "path", d))
                    for d in drafts
                    if (isinstance(d, Mapping) and d.get("path")) or (not isinstance(d, Mapping) and getattr(d, "path", d))
                )
                return len(paths), paths[:10]
        wt_dir = getattr(handle, "worktree_dir", None)
        if isinstance(wt_dir, Path) and wt_dir.is_dir():
            unpublished: set[str] = set()
            with contextlib.suppress(Exception):
                proc = subprocess.run(
                    ["git", "-c", "safe.directory=*", "status", "--porcelain"],
                    cwd=str(wt_dir),
                    env=_clean_git_env(),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                if proc.returncode == 0:
                    for ln in proc.stdout.splitlines():
                        if len(ln) > 3:
                            unpublished.add(ln[3:].strip())
            with contextlib.suppress(Exception):
                diff_proc = subprocess.run(
                    ["git", "-c", "safe.directory=*", "diff", "--name-only", "origin/main..HEAD"],
                    cwd=str(wt_dir),
                    env=_clean_git_env(),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                if diff_proc.returncode == 0:
                    for ln in diff_proc.stdout.splitlines():
                        p = ln.strip()
                        if p:
                            unpublished.add(p)
            if unpublished:
                ordered = tuple(sorted(unpublished))
                return len(ordered), ordered[:10]
        return 0, ()

    def _isolate_worker(self, worker_id: str, *, reason_detail: str) -> None:
        """Isolate a single failed/killed worker cleanly in either free-collab or legacy mode."""
        with self._lock:
            snap = self._worker_snapshots.get(worker_id)
            if (
                self._worker_isolated_events[worker_id].is_set()
                or (snap is not None and snap.status == WorkerStatus.ISOLATED)
            ):
                return
            self._worker_isolated_events[worker_id].set()
            self._worker_cancel_events[worker_id].set()
            self._idle_parked_workers.discard(worker_id)
            self._idle_parked_since.pop(worker_id, None)
            self._hold_waiting_workers.discard(worker_id)
            self._parked_in_wakeup.discard(worker_id)
            self._exited_workers.add(worker_id)

        if isinstance(self._board, FreeCollabBoardService):
            draft_count, draft_preview = self._collect_worker_unpublished_drafts(worker_id)
            iso_res: dict[str, Any] = {}
            with contextlib.suppress(Exception):
                iso_res = self._board.isolate_member(
                    worker_id,
                    reason_detail,
                    unpublished_draft_count=draft_count,
                    unpublished_draft_preview=draft_preview,
                )
            warn_msg = (
                f"Worker '{worker_id}' isolated ({reason_detail}); "
                f"unpublished drafts={draft_count}; "
                f"revoked_epoch={iso_res.get('revoked_epoch')}; "
                f"reassigned_verifier={iso_res.get('reassigned_verifier')}."
            )
            warn = IntegrityWarning(
                code="worker_isolated",
                message=warn_msg,
                expected="working",
                actual=f"isolated:{worker_id}",
            )
            _emit_warnings([warn])
            with self._lock:
                self._warnings.append(warn)
                self._handles.pop(worker_id, None)

            self._update_worker_snapshot(
                worker_id,
                status=WorkerStatus.ISOLATED,
                pause_reason=PauseReason.WORKER_ISOLATED,
            )

            if self._runtime is not None:
                with contextlib.suppress(Exception):
                    self._runtime.stop_worker(worker_id, isolated=True)

            with self._lock:
                all_isolated = bool(iso_res.get("all_isolated")) or all(
                    self._worker_snapshots[w].status in (WorkerStatus.ISOLATED, WorkerStatus.FAILED)
                    for w in self.worker_ids
                )
            if all_isolated:
                if self._runtime is not None and callable(getattr(self._runtime, "freeze_trunk", None)):
                    with contextlib.suppress(Exception):
                        self._runtime.freeze_trunk("worker_isolated")
                self._trigger_team_stop(PauseReason.WORKER_ISOLATED, summary="All workers isolated")
            return

        released: list[str] = []
        if self._board is not None:
            with contextlib.suppress(Exception):
                released = self._board.release_worker_tasks(worker_id, reason=f"worker_isolated:{reason_detail}")
            with contextlib.suppress(Exception):
                self._board.notify_waiters()

        warn = IntegrityWarning(
            code="worker_isolated",
            message=(
                f"Worker '{worker_id}' isolated ({reason_detail}); "
                f"released {len(released)} task(s) {released} back to open for healthy peers."
            ),
            expected="running",
            actual=f"isolated:{worker_id}",
        )
        _emit_warnings([warn])
        with self._lock:
            self._warnings.append(warn)
            self._handles.pop(worker_id, None)

        self._update_worker_snapshot(
            worker_id,
            status=WorkerStatus.ISOLATED,
            pause_reason=PauseReason.WORKER_ISOLATED,
        )

        if self._runtime is not None:
            with contextlib.suppress(Exception):
                self._runtime.stop_worker(worker_id, isolated=True)

        # If ALL workers are now isolated, terminate the run cleanly.
        with self._lock:
            all_isolated = all(
                self._worker_snapshots[w].status in (WorkerStatus.ISOLATED, WorkerStatus.FAILED)
                for w in self.worker_ids
            )
        if all_isolated:
            self._trigger_team_stop(PauseReason.WORKER_ISOLATED, summary="All workers isolated")

    def _finalize_worker_exit_snapshot(self, worker_id: str, iso_event: threading.Event) -> None:
        if iso_event.is_set():
            return
        with self._lock:
            snap = self._worker_snapshots.get(worker_id)
        if snap is not None and snap.status in (WorkerStatus.ISOLATED, WorkerStatus.FAILED):
            return
        if self._step_finalized_event.is_set() or (self._board is not None and self._board.is_finalized()):
            self._update_worker_snapshot(worker_id, status=WorkerStatus.DONE, clear_pause=True)
        elif self._stop_reason in (PauseReason.USAGE_LIMIT, PauseReason.ALL_WAITING_DEADLOCK):
            self._update_worker_snapshot(
                worker_id,
                status=WorkerStatus.HOLD,
                pause_reason=self._stop_reason,
            )
        elif self._stop_reason is not None:
            self._update_worker_snapshot(
                worker_id,
                status=WorkerStatus.PAUSED,
                pause_reason=self._stop_reason,
            )
        elif self._signal_stop_requested:
            self._update_worker_snapshot(
                worker_id,
                status=WorkerStatus.PAUSED,
                pause_reason=PauseReason.OPERATOR_STOP,
            )

    def _active_total_tokens(self) -> int:
        with self._lock:
            return sum(s.total_tokens for s in self._worker_snapshots.values())

    def _is_global_token_fuse_tripped(self) -> bool:
        limit = int(self.config.max_total_tokens)
        return limit > 0 and self._active_total_tokens() >= limit

    def _is_worker_container_alive(
        self,
        worker_id: str,
        handle: Any,
        *,
        force: bool = False,
    ) -> bool:
        """Check worker container liveness with per-worker monotonic TTL caching.

        Shared across watchdog and worker threads to avoid `docker inspect` polling storms
        in 0.25s loops. Always probes immediately when `force=True`, when no cached result
        exists yet, when the last cached result was `False`, or when the TTL has expired.
        """
        interval = float(self.config.container_liveness_interval_sec)
        now_mono = time.monotonic()
        if not force and interval > 0.0:
            with self._liveness_lock:
                cached = self._worker_liveness_cache.get(worker_id)
                if cached is not None:
                    cached_alive, cached_mono = cached
                    if cached_alive and (now_mono - cached_mono) < interval:
                        return True
        probe_started_mono = time.monotonic()
        alive = bool(handle.is_container_alive())
        with self._liveness_lock:
            prev = self._worker_liveness_cache.get(worker_id)
            if prev is None or not alive or (prev[0] and probe_started_mono >= prev[1]):
                self._worker_liveness_cache[worker_id] = (alive, probe_started_mono)
        return alive

    def _get_worker_active_task(self, worker_id: str) -> Any | None:
        assert self._board is not None
        for t in self._board.list_tasks(status=BoardTaskStatus.IN_PROGRESS):
            if t.claimed_by == worker_id:
                return t
        return None

    # ------------------------------------------------------------------
    # Per-worker execution thread
    # ------------------------------------------------------------------

    def _trigger_all_waiting_deadlock_hold(self, *, nudges: int) -> None:
        warn = IntegrityWarning(
            code="all_waiting_deadlock",
            message=(
                f"All available members repeatedly returned to mutual wait with no progress after "
                f"{nudges} single-member wakeup(s) (limit={self.config.max_all_waiting_nudges}); "
                "entering HOLD without marking finalized."
            ),
            expected="member_progress",
            actual=f"all_waiting_nudges={nudges}",
        )
        _emit_warnings([warn])
        self._merge_warnings([warn])
        self._trigger_team_stop(
            PauseReason.ALL_WAITING_DEADLOCK,
            summary=f"All-waiting deadlock persisted after {nudges} single-member wakeup(s)",
        )

    def _run_worker_free_collab(
        self,
        worker_index: int,
        worker_id: str,
        wall_deadline: float,
        *,
        step_spec: MultiStepSpec | None = None,
        is_continuation_step: bool = False,
        resuming_active_step: bool = False,
        step_opened_seq: int = 0,
        prior_revealed_steps: Sequence[tuple[int, str]] = (),
        workdir_updated: bool = False,
        unsynced_trunk_notice: bool = False,
    ) -> None:
        """Free-collaboration worker loop: simultaneous start, zero-poll event parking, and anti-implicit-ready."""
        assert isinstance(self._board, FreeCollabBoardService)
        assert self._runtime is not None
        board = self._board
        iso_event = self._worker_isolated_events[worker_id]
        if iso_event.is_set():
            with self._lock:
                self._exited_workers.add(worker_id)
            self._update_worker_snapshot(
                worker_id,
                status=WorkerStatus.ISOLATED,
                pause_reason=PauseReason.WORKER_ISOLATED,
            )
            return
        session_dir = self.run_dir / WORKERS_DIRNAME / worker_id
        session_dir.mkdir(parents=True, exist_ok=True)
        session_db = session_dir / SESSION_DB_FILENAME

        member_init = board.ensure_member(worker_id)
        if member_init.state == MemberLogicalState.ISOLATED or iso_event.is_set():
            iso_event.set()
            with self._lock:
                self._exited_workers.add(worker_id)
            self._update_worker_snapshot(
                worker_id,
                status=WorkerStatus.ISOLATED,
                pause_reason=PauseReason.WORKER_ISOLATED,
            )
            return

        try:
            handle = self._handles[worker_id]
        except KeyError:
            self._isolate_worker(worker_id, reason_detail="startup_missing_handle")
            return

        if callable(getattr(handle.workspace, "configure_cancellation", None)):
            handle.workspace.configure_cancellation(
                cancel_event=self._worker_cancel_events[worker_id],
                wall_deadline=wall_deadline,
            )

        raw_transport = (
            self.config.transport_factory(worker_id)
            if self.config.transport_factory is not None
            else self.config.transport
        )
        guarded_ws = _LivenessGuardedWorkspace(
            handle.workspace,
            lambda: self._is_worker_container_alive(worker_id, handle, force=True),
            is_stopping=self._is_stopping,
            board=board,
            worker_id=worker_id,
        )
        with self._lock:
            self._guarded_workspaces[worker_id] = guarded_ws

        if is_continuation_step:
            already_received_step_prompt = False
            if step_spec is not None and has_saved_session_checkpoint(session_db):
                already_received_step_prompt = has_worker_received_step_reveal(
                    session_db,
                    step_index=step_spec.index,
                    step_name=step_spec.name,
                    is_first_step=False,
                    board=board,
                    worker_id=worker_id,
                    step_opened_seq=step_opened_seq,
                )
                if already_received_step_prompt and step_opened_seq > 0 and not board.has_acked_event(
                    worker_id, step_opened_seq
                ):
                    with contextlib.suppress(Exception):
                        board.acknowledge_events(worker_id, (int(step_opened_seq),))
            if already_received_step_prompt:
                has_saved_session = True
                saved_session_phase = _read_saved_session_phase(session_db)
                has_unfinished_saved_session = saved_session_phase != "complete"
                prompt_sent = True
                step_prompt_pending = False
            else:
                has_saved_session = False
                saved_session_phase = None
                has_unfinished_saved_session = False
                prompt_sent = True
                step_prompt_pending = True
        else:
            if step_spec is not None:
                has_saved_session = has_worker_received_step_reveal(
                    session_db,
                    step_index=step_spec.index,
                    step_name=step_spec.name,
                    is_first_step=True,
                )
            else:
                has_saved_session = self.config.resume and has_saved_session_checkpoint(session_db)
            saved_session_phase = _read_saved_session_phase(session_db) if has_saved_session else None
            has_unfinished_saved_session = has_saved_session and saved_session_phase != "complete"
            prompt_sent = has_saved_session
            step_prompt_pending = False
        pending_wakeup: FreeWakeupResult | None = None
        consecutive_empty_replies = 0

        def _should_pause() -> bool:
            bud = self._active_budget
            budget_expired = bud is not None and bud.check_deadline() != BudgetExpiryKind.NONE
            return (
                self._signal_stop_requested
                or self._stop_event.is_set()
                or self._step_finalized_event.is_set()
                or self._step_timeout_event.is_set()
                or board.is_finalized()
                or iso_event.is_set()
                or budget_expired
                or float(self._clock()) >= wall_deadline
            )

        def _pause_reason() -> str | None:
            arb = self._active_arbiter
            if arb is not None and arb.decision is not None:
                return str(arb.decision.reason)
            with self._lock:
                if self._stop_reason is not None:
                    return str(self._stop_reason)
            if self._step_timeout_event.is_set():
                return str(PauseReason.STEP_TIMEOUT)
            bud = self._active_budget
            if bud is not None:
                bud_reason = bud.pause_reason_if_expired()
                if bud_reason is not None:
                    return str(bud_reason)
            if float(self._clock()) >= wall_deadline:
                return str(PauseReason.WALL_TIMEOUT)
            if self._signal_stop_requested:
                return str(PauseReason.OPERATOR_STOP)
            if iso_event.is_set():
                return str(PauseReason.WORKER_ISOLATED)
            return None

        worker_transport = _bind_cancellable_transport(raw_transport, _should_pause)

        def _finish_after_tool(_result: dict[str, Any]) -> bool:
            if self._step_finalized_event.is_set() or board.is_finalized():
                return True
            cur_member = board.get_member(worker_id)
            if cur_member is None:
                return False
            # The watchdog can wake a parked member before its wait receipt
            # commits. Return to the wake prompt before requesting another turn.
            if (
                self._team_delivery
                and cur_member.state == MemberLogicalState.WORKING
                and cur_member.last_deadlock_nudge_seq > member.last_deadlock_nudge_seq
            ):
                return True
            return cur_member.state in (
                MemberLogicalState.WAITING,
                MemberLogicalState.READY,
                MemberLogicalState.ISOLATED,
            )

        def _finish_after_tool_cancel_message(_result: dict[str, Any]) -> str:
            if self._step_finalized_event.is_set() or board.is_finalized():
                return "Tool call skipped because the board was finalized."
            cur_member = board.get_member(worker_id)
            if cur_member is not None and cur_member.state == MemberLogicalState.WAITING:
                return "Tool call skipped because worker entered WAITING state via board wait."
            if cur_member is not None and cur_member.state == MemberLogicalState.READY:
                return "Tool call skipped because worker entered READY state via board ready."
            return "Tool call skipped because worker entered waiting/ready state."

        def _on_progress(turns_now: int, tokens_now: int) -> None:
            self._record_worker_progress(worker_id)
            self._update_worker_snapshot(worker_id, turns=int(turns_now), total_tokens=int(tokens_now))
            if self._is_global_token_fuse_tripped() and not self._stop_event.is_set():
                self._trigger_team_stop(PauseReason.TOKEN_FUSE, summary="Global token fuse reached")

        try:
            delivery = None
            if self._team_delivery or board.require_review_ready:
                delivery = _TeamDelivery(
                    board,
                    self.config.run_id,
                    worker_id,
                    step_spec.index if step_spec else board.current_step_index(),
                    guarded_ws,
                )
                delivery.automatic_updates = self._team_delivery
                delivery.follow_board_step = step_spec is None
                if has_saved_session:
                    delivery.reconcile_before_wakeup(session_db)
            while (
                not self._signal_stop_requested
                and not self._stop_event.is_set()
                and not self._step_finalized_event.is_set()
                and not self._step_timeout_event.is_set()
                and not board.is_finalized()
                and not iso_event.is_set()
            ):
                bud_now = self._active_budget
                expiry_now = bud_now.check_deadline() if bud_now is not None else BudgetExpiryKind.NONE
                if expiry_now == BudgetExpiryKind.STEP_TIMEOUT:
                    self._trigger_step_timeout(summary="Official step agent timeout reached")
                    break
                if expiry_now == BudgetExpiryKind.SEGMENT_WALL_TIMEOUT or float(self._clock()) >= wall_deadline:
                    self._trigger_team_stop(PauseReason.WALL_TIMEOUT, summary="Wall-clock timeout reached")
                    break

                if not self._is_worker_container_alive(worker_id, handle):
                    if self._is_stopping():
                        break
                    self._isolate_worker(worker_id, reason_detail="container_not_running")
                    return

                member = board.get_member(worker_id) or board.ensure_member(worker_id)
                if member.state == MemberLogicalState.ISOLATED:
                    iso_event.set()
                    self._update_worker_snapshot(
                        worker_id,
                        status=WorkerStatus.ISOLATED,
                        pause_reason=PauseReason.WORKER_ISOLATED,
                    )
                    return

                # 1. Explicit WAITING or READY event-driven parking (0 LLM polling, 0 busy-spin).
                # Authoritative board logical state wins on `--resume` even if the prior process died
                # before writing `checkpoint.phase="complete"` after `board wait`/`board ready`.
                if (
                    (prompt_sent or self.config.resume)
                    and member.state in (MemberLogicalState.WAITING, MemberLogicalState.READY)
                ):
                    has_unfinished_saved_session = False
                    park_status = (
                        WorkerStatus.READY
                        if member.state == MemberLogicalState.READY
                        else WorkerStatus.WAITING
                    )
                    self._update_worker_snapshot(worker_id, status=park_status, clear_pause=True)
                    self._enter_idle_parked(worker_id, time.monotonic())
                    with self._lock:
                        self._parked_in_wakeup.add(worker_id)
                    try:
                        while (
                            not self._is_stopping()
                            and not iso_event.is_set()
                        ):
                            now_mono = float(self._clock())
                            bud_park = self._active_budget
                            park_exp = (
                                bud_park.check_deadline(now_mono=now_mono)
                                if bud_park is not None
                                else BudgetExpiryKind.NONE
                            )
                            if park_exp == BudgetExpiryKind.STEP_TIMEOUT:
                                self._trigger_step_timeout(summary="Official step agent timeout reached")
                                break
                            if park_exp == BudgetExpiryKind.SEGMENT_WALL_TIMEOUT or now_mono >= wall_deadline:
                                self._trigger_team_stop(
                                    PauseReason.WALL_TIMEOUT,
                                    summary="Wall-clock timeout reached",
                                )
                                break
                            if not self._is_worker_container_alive(worker_id, handle):
                                if self._is_stopping():
                                    break
                                self._isolate_worker(worker_id, reason_detail="container_not_running")
                                return
                            rem_park = (
                                bud_park.effective_remaining_sec(now_mono=now_mono)
                                if bud_park is not None
                                else (wall_deadline - now_mono)
                            )
                            slice_rem = max(0.01, min(0.25, rem_park if rem_park is not None else 0.25))
                            wake = board.wait_for_member_wakeup(
                                worker_id,
                                timeout=slice_rem,
                                stop_event=self._stop_event,
                                poll_interval=min(0.05, slice_rem),
                            )
                            if wake.reason in ("finalized", "shutdown", "stopped", "closed"):
                                break
                            if wake.reason == "isolated":
                                iso_event.set()
                                return
                            if wake.reason == "all_waiting_deadlock":
                                self._trigger_all_waiting_deadlock_hold(nudges=wake.all_waiting_nudges)
                                break
                            if wake.woken:
                                pending_wakeup = wake
                                consecutive_empty_replies = 0
                                break
                    finally:
                        with self._lock:
                            self._parked_in_wakeup.discard(worker_id)
                        self._clear_idle_parked(worker_id)

                    if self._is_stopping() or iso_event.is_set():
                        break
                    member = board.get_member(worker_id) or member
                    if member.state == MemberLogicalState.ISOLATED:
                        return
                    if pending_wakeup is None and member.state in (
                        MemberLogicalState.WAITING,
                        MemberLogicalState.READY,
                    ):
                        continue

                # 2. Construct prompt (simultaneous kickoff, step continuation, unfinished resume, event wakeup, or neutral continuation).
                if (
                    (prompt_sent or self.config.resume)
                    and not has_unfinished_saved_session
                    and not step_prompt_pending
                    and pending_wakeup is None
                    and member.state in (MemberLogicalState.WORKING, MemberLogicalState.VERIFYING)
                ):
                    probe_wake = board.wait_for_member_wakeup(
                        worker_id,
                        timeout=0.0,
                        stop_event=self._stop_event,
                    )
                    if probe_wake.reason in ("finalized", "shutdown", "stopped", "closed"):
                        break
                    if probe_wake.reason == "isolated":
                        iso_event.set()
                        return
                    if probe_wake.woken and (
                        probe_wake.delivered_event_seqs
                        or probe_wake.notices
                        or probe_wake.reason == "all_waiting_break"
                        or (
                            probe_wake.reason == "verifier_assigned"
                            and consecutive_empty_replies == 0
                        )
                    ):
                        pending_wakeup = probe_wake
                        if probe_wake.delivered_event_seqs or probe_wake.notices:
                            consecutive_empty_replies = 0

                if delivery:
                    delivery.snapshot_rows.clear()
                ack_event_seqs: tuple[int, ...] = ()
                ack_notice_ids: tuple[int, ...] = ()
                task_prompt: str | None
                # Always construct the persistent `[Original Task Requirements]` block purely
                # from structured revealed task inputs (never from rendered board snapshots or
                # one-shot transition messages), so both fresh steps and legacy resumes stay clean.
                if step_spec is not None:
                    raw_step_instr = step_spec.read_instruction()
                    eff_step_instr = raw_step_instr if (raw_step_instr.strip() or step_spec.index > 1) else None
                    pinned_ctx: str | None = build_persistent_task_context(
                        self.spec,
                        workers_count=self.config.workers_count,
                        step_index=step_spec.index,
                        step_name=step_spec.name,
                        instruction_text=eff_step_instr,
                        prior_steps=prior_revealed_steps,
                    )
                elif (
                    self._pinned_single_step is not None
                    and not (getattr(self.spec, "instruction_text", "") or "").strip()
                ):
                    pinned_ctx = build_persistent_task_context(
                        self.spec,
                        workers_count=self.config.workers_count,
                        step_index=self._pinned_single_step.index,
                        step_name=self._pinned_single_step.name,
                        instruction_text=self._pinned_single_step.read_instruction(),
                        prior_steps=(),
                    )
                else:
                    pinned_ctx = build_persistent_task_context(
                        self.spec,
                        workers_count=self.config.workers_count,
                    )

                if step_prompt_pending:
                    assert step_spec is not None
                    step_prompt_pending = False
                    step_instr = step_spec.read_instruction()
                    task_prompt = build_free_collab_step_prompt(
                        step_index=step_spec.index,
                        step_name=step_spec.name,
                        instruction_text=step_instr,
                        board_snapshot=self._render_compact_board_snapshot(delivery=delivery),
                        workdir_updated=workdir_updated,
                        unsynced_trunk_notice=unsynced_trunk_notice,
                    )
                    if step_opened_seq > 0:
                        ack_event_seqs = (int(step_opened_seq),)
                elif not prompt_sent:
                    if step_spec is not None:
                        raw_step_instr = step_spec.read_instruction()
                        eff_instr = raw_step_instr if raw_step_instr.strip() else None
                        base_initial = build_free_collab_task_prompt(
                            self.spec,
                            workers_count=self.config.workers_count,
                            max_note_chars=board.max_note_chars,
                            step_index=step_spec.index,
                            step_name=step_spec.name,
                            instruction_text=eff_instr,
                        )
                    elif (
                        self._pinned_single_step is not None
                        and not (getattr(self.spec, "instruction_text", "") or "").strip()
                    ):
                        base_initial = build_free_collab_task_prompt(
                            self.spec,
                            workers_count=self.config.workers_count,
                            max_note_chars=board.max_note_chars,
                            step_index=self._pinned_single_step.index,
                            step_name=self._pinned_single_step.name,
                            instruction_text=self._pinned_single_step.read_instruction(),
                        )
                    else:
                        base_initial = build_free_collab_task_prompt(
                            self.spec,
                            workers_count=self.config.workers_count,
                            max_note_chars=board.max_note_chars,
                        )
                    if pending_wakeup is not None:
                        wake_obj = pending_wakeup
                        pending_wakeup = None
                        if wake_obj.reason == "verifier_assigned" and int(wake_obj.acceptance_epoch or 0) > 0:
                            ensured_ep = board.ensure_review_view_ready(int(wake_obj.acceptance_epoch or 0))
                            if ensured_ep and ensured_ep.review_dir and ensured_ep.review_dir != wake_obj.review_dir:
                                wake_obj = replace(wake_obj, review_dir=ensured_ep.review_dir)
                        ack_event_seqs = _rendered_wakeup_ack_seqs(wake_obj)
                        ack_notice_ids = tuple(
                            int(n["id"])
                            for n in wake_obj.notices
                            if isinstance(n, dict) and int(n.get("id") or 0) > 0
                        )
                        snap_notes = 3 if wake_obj.reason == "all_waiting_break" else 10
                        wake_text = _build_free_collab_wakeup_prompt(
                            wake_obj,
                            worker_id=worker_id,
                            board_snapshot=self._render_compact_board_snapshot(notes_limit=snap_notes, delivery=delivery),
                            max_all_waiting_nudges=self.config.max_all_waiting_nudges,
                        )
                        task_prompt = f"{base_initial.rstrip()}\n\n## Resumed Wakeup Context\n{wake_text}"
                    else:
                        task_prompt = base_initial
                    prompt_sent = True
                elif has_unfinished_saved_session:
                    logger.info(
                        "Resuming unfinished free-collab session for %s (phase=%s, logical_state=%s)",
                        worker_id,
                        saved_session_phase or "unknown",
                        str(member.state),
                    )
                    task_prompt = None
                    has_unfinished_saved_session = False
                elif pending_wakeup is not None:
                    wake_obj = pending_wakeup
                    pending_wakeup = None
                    if wake_obj.reason == "verifier_assigned" and int(wake_obj.acceptance_epoch or 0) > 0:
                        ensured_ep = board.ensure_review_view_ready(int(wake_obj.acceptance_epoch or 0))
                        if ensured_ep and ensured_ep.review_dir and ensured_ep.review_dir != wake_obj.review_dir:
                            wake_obj = replace(wake_obj, review_dir=ensured_ep.review_dir)
                    ack_event_seqs = _rendered_wakeup_ack_seqs(wake_obj)
                    ack_notice_ids = tuple(
                        int(n["id"])
                        for n in wake_obj.notices
                        if isinstance(n, dict) and int(n.get("id") or 0) > 0
                    )
                    snap_notes = 3 if wake_obj.reason == "all_waiting_break" else 10
                    task_prompt = _build_free_collab_wakeup_prompt(
                        wake_obj,
                        worker_id=worker_id,
                        board_snapshot=self._render_compact_board_snapshot(notes_limit=snap_notes, delivery=delivery),
                        max_all_waiting_nudges=self.config.max_all_waiting_nudges,
                    )
                else:
                    pending_notices = board.peek_worker_notices(worker_id)
                    ack_notice_ids = tuple(
                        int(n["id"])
                        for n in pending_notices
                        if isinstance(n, dict) and int(n.get("id") or 0) > 0
                    )
                    bs_now = board.summary()
                    active_ep = None
                    if bs_now.acceptance_epoch > 0:
                        if member.state == MemberLogicalState.VERIFYING and bs_now.verifier_id == worker_id:
                            active_ep = board.ensure_review_view_ready(bs_now.acceptance_epoch)
                        if active_ep is None:
                            active_ep = board.get_acceptance_epoch(bs_now.acceptance_epoch)
                    review_dir = (active_ep.review_dir or None) if active_ep is not None else None
                    task_prompt = _build_free_collab_empty_reply_prompt(
                        worker_id=worker_id,
                        member_state=member.state,
                        summary=bs_now,
                        notices=pending_notices,
                        board_snapshot=self._render_compact_board_snapshot(delivery=delivery),
                        review_dir=review_dir,
                    )

                bud_turn = self._active_budget
                turn_exp = bud_turn.check_deadline() if bud_turn is not None else BudgetExpiryKind.NONE
                if turn_exp == BudgetExpiryKind.STEP_TIMEOUT:
                    self._trigger_step_timeout(summary="Official step agent timeout reached")
                    break
                if turn_exp == BudgetExpiryKind.SEGMENT_WALL_TIMEOUT:
                    self._trigger_team_stop(PauseReason.WALL_TIMEOUT, summary="Wall-clock timeout reached")
                    break
                rem_turn = (
                    bud_turn.effective_remaining_sec()
                    if bud_turn is not None
                    else max(0.0, wall_deadline - float(self._clock()))
                )
                remaining_wall = max(0.0, rem_turn if rem_turn is not None else (wall_deadline - float(self._clock())))
                if remaining_wall <= 0.0:
                    if bud_turn is not None and bud_turn.check_deadline() == BudgetExpiryKind.STEP_TIMEOUT:
                        self._trigger_step_timeout(summary="Official step agent timeout reached")
                    else:
                        self._trigger_team_stop(PauseReason.WALL_TIMEOUT, summary="Wall-clock timeout reached")
                    break
                if self._is_stopping() or iso_event.is_set():
                    break

                active_status = (
                    WorkerStatus.VERIFYING
                    if member.state == MemberLogicalState.VERIFYING
                    else WorkerStatus.RUNNING
                )
                self._record_worker_progress(worker_id)
                self._update_worker_snapshot(worker_id, status=active_status, clear_pause=True)

                last_tool_before = guarded_ws.activity_snapshot().get("last_tool_finished_mono")
                board_event_before = board.max_event_id(worker_id)
                task_persisted_fired = False
                tools_recorded_in_session = 0

                def _on_task_persisted(
                    meta: dict[str, Any],
                    *,
                    _ev_seqs: tuple[int, ...] = ack_event_seqs,
                    _notice_ids: tuple[int, ...] = ack_notice_ids,
                ) -> None:
                    nonlocal task_persisted_fired
                    task_persisted_fired = True
                    msg_id = str(meta.get("message_id") or "")
                    req_id = str(meta.get("logical_id") or "")
                    if delivery:
                        peers = board.team_event_seqs(worker_id, delivery.step, _ev_seqs)
                        _ev_seqs = tuple(seq for seq in _ev_seqs if seq not in peers)
                    if _ev_seqs:
                        board.acknowledge_events(
                            worker_id,
                            _ev_seqs,
                            message_id=msg_id,
                            request_id=req_id,
                        )
                    if _notice_ids:
                        board.acknowledge_notices(worker_id, _notice_ids)
                    if step_spec is not None and self._chain_state is not None:
                        with contextlib.suppress(Exception):
                            record_step_reveal(
                                self._chain_state,
                                step_index=step_spec.index,
                                step_name=step_spec.name,
                                step_opened_seq=step_opened_seq,
                                worker_id=worker_id,
                            )

                def _on_tool_recorded(call_meta: dict[str, Any], _result: dict[str, Any]) -> None:
                    nonlocal tools_recorded_in_session
                    tools_recorded_in_session += 1
                    bundle = guarded_ws.pop_pending_free_board_acks()
                    if not bundle:
                        return
                    call_id = str(call_meta.get("call_id") or "")
                    logical_id = str(call_meta.get("logical_id") or "")
                    stdout_truncated = bool(call_meta.get("tier1_truncated")) or bool(
                        isinstance(_result, dict) and _result.get("truncated")
                    )
                    ev_seqs = tuple(bundle.get("delivered_event_seqs") or ())
                    trunc_seqs = tuple(bundle.get("truncated_seqs") or ())
                    stdout_notice_ids = tuple(bundle.get("stdout_notice_ids") or ())
                    attached_notice_ids = tuple(bundle.get("attached_notice_ids") or ())
                    if delivery:
                        peers = board.team_event_seqs(worker_id, delivery.step, ev_seqs)
                        ev_seqs = tuple(seq for seq in ev_seqs if seq not in peers)
                    if stdout_truncated:
                        all_trunc = tuple(sorted({*ev_seqs, *trunc_seqs}))
                        if all_trunc:
                            board.acknowledge_events(
                                worker_id,
                                (),
                                message_id=call_id,
                                request_id=logical_id,
                                truncated_seqs=all_trunc,
                            )
                    else:
                        if ev_seqs or trunc_seqs:
                            board.acknowledge_events(
                                worker_id,
                                ev_seqs,
                                message_id=call_id,
                                request_id=logical_id,
                                truncated_seqs=trunc_seqs,
                            )
                        if stdout_notice_ids:
                            board.acknowledge_notices(worker_id, stdout_notice_ids)
                    if attached_notice_ids:
                        board.acknowledge_notices(worker_id, attached_notice_ids)

                free_system_prompt = build_level1_system_prompt(
                    self.config.arm,
                    workers_count=self.config.workers_count,
                    base_system=SYSTEM,
                    team_delivery=self._team_delivery,
                    checkpoint_features=self._checkpoint_features,
                )
                session_kwargs: dict[str, Any] = {
                    "task": task_prompt,
                    "transport": worker_transport,
                    "wait": self.config.wait,
                    "finish_after_tool": _finish_after_tool,
                    "system": free_system_prompt,
                    "snapshot_callback": handle.compaction_snapshot,
                    "compact_threshold_tokens": self.config.compact_threshold_tokens,
                    "compact_tail_tokens": self.config.compact_tail_tokens,
                    "wall_timeout_sec": remaining_wall,
                    "acknowledge_uncertain": bool(
                        self.config.resume and ((not is_continuation_step) or resuming_active_step)
                    ),
                    "pause_requested": _should_pause,
                    "git_commit_short": self.git_commit_short,
                }
                if self.config.resume and self.config.arm == Arm.PF and _callable_accepts_kwarg(
                    run_session, "refresh_system"
                ):
                    session_kwargs["refresh_system"] = True
                if step_spec is not None and _callable_accepts_kwarg(run_session, "task_id"):
                    session_kwargs["task_id"] = f"step:{step_spec.index}:{step_spec.name}"
                if step_spec is not None and _callable_accepts_kwarg(run_session, "step_index"):
                    session_kwargs["step_index"] = int(step_spec.index)
                if step_spec is not None and bud_turn is not None and _callable_accepts_kwarg(
                    run_session, "step_remaining_sec"
                ):
                    session_kwargs["step_remaining_sec"] = bud_turn.step_remaining_sec
                if pinned_ctx is not None and _callable_accepts_kwarg(run_session, "pinned_task_context"):
                    session_kwargs["pinned_task_context"] = pinned_ctx
                if _callable_accepts_kwarg(run_session, "on_progress"):
                    session_kwargs["on_progress"] = _on_progress
                if _callable_accepts_kwarg(run_session, "pause_reason_fn"):
                    session_kwargs["pause_reason_fn"] = _pause_reason
                if _callable_accepts_kwarg(run_session, "finish_after_tool_cancel_message"):
                    session_kwargs["finish_after_tool_cancel_message"] = _finish_after_tool_cancel_message
                if _callable_accepts_kwarg(run_session, "on_task_persisted"):
                    session_kwargs["on_task_persisted"] = _on_task_persisted
                if _callable_accepts_kwarg(run_session, "on_tool_recorded"):
                    session_kwargs["on_tool_recorded"] = _on_tool_recorded
                if _callable_accepts_kwarg(run_session, "clock"):
                    session_kwargs["clock"] = self._clock

                if delivery and _callable_accepts_kwarg(run_session, "turn_delivery"):
                    delivery.task_seqs = ack_event_seqs
                    session_kwargs["turn_delivery"] = delivery

                state = run_session(
                    session_dir,
                    self.config.provider,
                    guarded_ws,
                    **session_kwargs,
                )

                # Fallback acknowledgement ONLY for monkeypatched unit-test `run_session` fakes
                # that never invoke `on_task_persisted`; real `run_session` strictly acks inside
                # `on_task_persisted` right after SQLite commit!
                if (
                    run_session is not _HOST_LOOP_RUN_SESSION
                    and not task_persisted_fired
                    and state.get("phase") == "complete"
                    and (ack_event_seqs or ack_notice_ids)
                ):
                    if ack_event_seqs:
                        board.acknowledge_events(worker_id, ack_event_seqs)
                    if ack_notice_ids:
                        board.acknowledge_notices(worker_id, ack_notice_ids)

                self._merge_warnings(state.get("warnings") or ())
                turns = int(state.get("turns") or 0)
                tokens = int(state.get("total_tokens") or 0)
                pause = state.get("pause")
                self._record_worker_progress(worker_id)
                self._update_worker_snapshot(worker_id, turns=turns, total_tokens=tokens)

                if self._is_global_token_fuse_tripped():
                    self._trigger_team_stop(PauseReason.TOKEN_FUSE, summary="Global token fuse reached")
                    break

                if pause == str(PauseReason.USAGE_LIMIT):
                    self._update_worker_snapshot(
                        worker_id,
                        status=WorkerStatus.HOLD,
                        pause_reason=PauseReason.USAGE_LIMIT,
                    )
                    self._trigger_team_stop(PauseReason.USAGE_LIMIT, summary=f"Usage limit hit on {worker_id}")
                    break

                if pause == str(PauseReason.STEP_TIMEOUT):
                    self._trigger_step_timeout(summary="Official step agent timeout reached")
                    break

                if pause == str(PauseReason.WALL_TIMEOUT):
                    bud_after = self._active_budget
                    if bud_after is not None and bud_after.check_deadline() == BudgetExpiryKind.STEP_TIMEOUT:
                        self._trigger_step_timeout(summary="Official step agent timeout reached")
                    else:
                        self._trigger_team_stop(PauseReason.WALL_TIMEOUT, summary="Wall-clock timeout reached")
                    break

                if self._is_stopping():
                    break

                if pause == str(PauseReason.CONFIGURATION):
                    self._update_worker_snapshot(
                        worker_id,
                        status=WorkerStatus.FAILED,
                        pause_reason=PauseReason.CONFIGURATION,
                    )
                    self._trigger_team_stop(
                        PauseReason.CONFIGURATION,
                        summary=f"Configuration error on {worker_id}",
                    )
                    break

                if pause == str(PauseReason.TOKEN_FUSE):
                    self._trigger_team_stop(
                        PauseReason.TOKEN_FUSE,
                        summary=f"Worker {worker_id} token fuse reached",
                    )
                    break

                if (
                    pause == str(PauseReason.WORKSPACE_ERROR)
                    or iso_event.is_set()
                    or (not self._is_worker_container_alive(worker_id, handle, force=bool(pause)))
                ):
                    if self._is_stopping():
                        break
                    self._isolate_worker(worker_id, reason_detail=str(pause or "container_dead"))
                    return

                if state.get("phase") == "complete":
                    if self._step_finalized_event.is_set() or board.is_finalized():
                        break
                    member_after = board.get_member(worker_id)
                    if member_after is not None and member_after.state == MemberLogicalState.ISOLATED:
                        return
                    if member_after is not None and member_after.state in (
                        MemberLogicalState.WAITING,
                        MemberLogicalState.READY,
                    ):
                        # Explicit park via `board wait` or `board ready` -> loop back to park with 0 LLM polling.
                        consecutive_empty_replies = 0
                        continue

                    # Anti-implicit-ready: worker remained WORKING / VERIFYING after a plain-text / empty reply.
                    # NEVER mark READY and NEVER silently exit the worker thread due to empty-reply count!
                    made_progress = (
                        tools_recorded_in_session > 0
                        or guarded_ws.activity_snapshot().get("last_tool_finished_mono") != last_tool_before
                        or board.max_event_id(worker_id) > board_event_before
                    )
                    if made_progress:
                        consecutive_empty_replies = 0
                    else:
                        consecutive_empty_replies += 1
                        base_backoff = max(0.0, float(self.config.empty_reply_backoff_sec))
                        if base_backoff > 0.0:
                            delay = min(2.0, base_backoff * (2 ** min(consecutive_empty_replies - 1, 5)))
                            rem_wall = max(0.0, wall_deadline - time.monotonic())
                            delay = min(delay, rem_wall)
                            if delay > 0.0:
                                wait_end = time.monotonic() + delay
                                while (
                                    not self._is_stopping()
                                    and not iso_event.is_set()
                                    and time.monotonic() < wait_end
                                ):
                                    self._stop_event.wait(timeout=min(0.05, max(0.0, wait_end - time.monotonic())))
                    continue

                if self._is_stopping():
                    break
                self._isolate_worker(
                    worker_id,
                    reason_detail=f"session_paused:{pause or state.get('phase') or 'unknown'}",
                )
                return

            self._finalize_worker_exit_snapshot(worker_id, iso_event)
        except _WorkerContainerDeadError as exc:
            if self._is_stopping():
                self._finalize_worker_exit_snapshot(worker_id, iso_event)
            else:
                self._isolate_worker(worker_id, reason_detail=str(exc))
        except Exception as exc:
            if self._is_stopping():
                logger.warning("Ignoring worker %s error during shutdown: %s", worker_id, exc)
                self._finalize_worker_exit_snapshot(worker_id, iso_event)
            else:
                logger.exception("Unhandled exception in free-collab worker %s", worker_id)
                self._isolate_worker(worker_id, reason_detail=f"exception:{type(exc).__name__}:{exc}")
        finally:
            self._clear_idle_parked(worker_id)
            with self._lock:
                self._parked_in_wakeup.discard(worker_id)
                self._exited_workers.add(worker_id)
            if (
                not self._is_stopping()
                and not self._step_finalized_event.is_set()
                and not board.is_finalized()
                and not iso_event.is_set()
            ):
                cur_m = board.get_member(worker_id)
                if cur_m is not None and cur_m.state != MemberLogicalState.ISOLATED:
                    self._isolate_worker(worker_id, reason_detail="worker_thread_exited")
            with contextlib.suppress(Exception):
                board.notify_waiters()

    def _run_worker(self, worker_index: int, worker_id: str, wall_deadline: float) -> None:
        assert self._board is not None
        assert self._runtime is not None
        if isinstance(self._board, FreeCollabBoardService):
            self._run_worker_free_collab(worker_index, worker_id, wall_deadline)
            return
        iso_event = self._worker_isolated_events[worker_id]
        if iso_event.is_set():
            with self._lock:
                self._exited_workers.add(worker_id)
            self._update_worker_snapshot(
                worker_id,
                status=WorkerStatus.ISOLATED,
                pause_reason=PauseReason.WORKER_ISOLATED,
            )
            return
        session_dir = self.run_dir / WORKERS_DIRNAME / worker_id
        session_dir.mkdir(parents=True, exist_ok=True)
        session_db = session_dir / SESSION_DB_FILENAME

        try:
            handle = self._handles[worker_id]
        except KeyError:
            self._isolate_worker(worker_id, reason_detail="startup_missing_handle")
            return

        if callable(getattr(handle.workspace, "configure_cancellation", None)):
            handle.workspace.configure_cancellation(
                cancel_event=self._worker_cancel_events[worker_id],
                wall_deadline=wall_deadline,
            )

        raw_transport = (
            self.config.transport_factory(worker_id)
            if self.config.transport_factory is not None
            else self.config.transport
        )
        guarded_ws = _LivenessGuardedWorkspace(
            handle.workspace,
            lambda: self._is_worker_container_alive(worker_id, handle, force=True),
            is_stopping=self._is_stopping,
            board=self._board,
            worker_id=worker_id,
            offboard_bash_threshold=self.config.offboard_bash_threshold,
            offboard_reminder_cooldown_sec=self.config.offboard_reminder_cooldown_sec,
        )
        with self._lock:
            self._guarded_workspaces[worker_id] = guarded_ws

        has_saved_session = self.config.resume and has_saved_session_checkpoint(session_db)
        saved_session_phase = _read_saved_session_phase(session_db) if has_saved_session else None
        has_unfinished_saved_session = has_saved_session and saved_session_phase != "complete"
        prompt_sent = has_saved_session
        idle_completions = 0
        auto_release_count = 0
        woke_from_peer_activity = False
        barrier_start = self._run_start_mono if self._run_start_mono is not None else time.monotonic()
        wall_budget_from_start = max(0.0, wall_deadline - barrier_start)
        barrier_soft_sec = max(0.0, float(self.config.cold_start_barrier_timeout_sec))
        barrier_hard_cap_sec = _compute_cold_start_barrier_hard_cap(barrier_soft_sec, wall_budget_from_start)
        soft_deadline = barrier_start + barrier_soft_sec
        hard_deadline = barrier_start + barrier_hard_cap_sec
        barrier_extended_logged = False

        def _should_pause() -> bool:
            return (
                self._signal_stop_requested
                or self._stop_event.is_set()
                or self._board.is_finalized()
                or iso_event.is_set()
                or time.monotonic() >= wall_deadline
            )

        def _pause_reason() -> str | None:
            with self._lock:
                if self._stop_reason is not None:
                    return str(self._stop_reason)
            if time.monotonic() >= wall_deadline:
                return str(PauseReason.WALL_TIMEOUT)
            if self._signal_stop_requested:
                return str(PauseReason.OPERATOR_STOP)
            if iso_event.is_set():
                return str(PauseReason.WORKER_ISOLATED)
            return None

        worker_transport = _bind_cancellable_transport(raw_transport, _should_pause)

        def _finish_after_tool(_result: dict[str, Any]) -> bool:
            return self._board is not None and self._board.is_finalized()

        def _on_progress(turns_now: int, tokens_now: int) -> None:
            self._record_worker_progress(worker_id)
            self._update_worker_snapshot(worker_id, turns=int(turns_now), total_tokens=int(tokens_now))
            if self._is_global_token_fuse_tripped() and not self._stop_event.is_set():
                self._trigger_team_stop(PauseReason.TOKEN_FUSE, summary="Global token fuse reached")

        try:
            while (
                not self._signal_stop_requested
                and not self._stop_event.is_set()
                and not self._board.is_finalized()
                and not iso_event.is_set()
            ):
                if time.monotonic() >= wall_deadline:
                    self._trigger_team_stop(PauseReason.WALL_TIMEOUT, summary="Wall-clock timeout reached")
                    break

                if not self._is_worker_container_alive(worker_id, handle):
                    if self._is_stopping():
                        break
                    self._isolate_worker(worker_id, reason_detail="container_not_running")
                    return

                # Cold-start / idle waiting for Workers 2..N (or any worker with no available open task).
                # If Worker 1 was isolated before posting any tasks, promote the lowest-ID healthy worker to kick off!
                active_task = self._get_worker_active_task(worker_id)
                all_tasks = self._board.list_tasks(limit=1000)
                open_tasks = [t for t in all_tasks if t.status == BoardTaskStatus.OPEN]
                non_cancelled_tasks = [t for t in all_tasks if t.status != BoardTaskStatus.CANCELLED]
                with self._lock:
                    healthy_workers = [
                        w
                        for w in self.worker_ids
                        if self._is_worker_healthy_locked(w)
                    ]
                    first_healthy = healthy_workers[0] if healthy_workers else "w1"
                is_kickoff_leader = worker_id == first_healthy
                healthy_peer_count = sum(1 for w in healthy_workers if w != first_healthy)
                quorum = max(1, min(self.config.workers_count - 1, healthy_peer_count))
                now_mono = time.monotonic()

                must_wait_cold_start = False
                barrier_timed_out_now = False
                barrier_extended = False
                next_settle_wait_sec: float | None = None
                if (not prompt_sent) and (not is_kickoff_leader) and active_task is None:
                    (
                        must_wait_cold_start,
                        barrier_timed_out_now,
                        barrier_extended,
                        barrier_reason,
                        next_settle_wait_sec,
                    ) = self._evaluate_cold_start_barrier(
                        leader_id=first_healthy,
                        open_tasks=open_tasks,
                        all_tasks=all_tasks,
                        quorum=quorum,
                        now_mono=now_mono,
                        soft_deadline=soft_deadline,
                        hard_deadline=hard_deadline,
                    )
                    if barrier_extended and not barrier_extended_logged:
                        barrier_extended_logged = True
                        logger.info(
                            "Extending cold-start barrier for %s past soft timeout (%.1fs -> hard cap %.1fs) "
                            "while leader %s is actively planning (%s)",
                            worker_id,
                            barrier_soft_sec,
                            barrier_hard_cap_sec,
                            first_healthy,
                            barrier_reason,
                        )
                    elif not must_wait_cold_start:
                        logger.info(
                            "Cold-start barrier released %s (reason=%s, open=%d, quorum=%d, timed_out=%s, leader=%s)",
                            worker_id,
                            barrier_reason,
                            len(open_tasks),
                            quorum,
                            barrier_timed_out_now,
                            first_healthy,
                        )

                must_wait_idle = (
                    prompt_sent
                    and (not has_unfinished_saved_session)
                    and active_task is None
                    and len(open_tasks) == 0
                    and ((not is_kickoff_leader) or len(non_cancelled_tasks) > 0)
                )

                is_midrun_probe = False
                if must_wait_idle:
                    self._enter_idle_parked(worker_id, now_mono)
                    if self._try_claim_midrun_idle_wake(worker_id, all_tasks=all_tasks, now_mono=now_mono):
                        self._clear_idle_parked(worker_id)
                        is_midrun_probe = True
                        must_wait_idle = False
                else:
                    self._clear_idle_parked(worker_id)
                    if len(open_tasks) > 0 or active_task is not None:
                        with self._lock:
                            self._midrun_probe_count[worker_id] = 0

                if must_wait_cold_start or must_wait_idle:
                    self._update_worker_snapshot(worker_id, status=WorkerStatus.WAITING, clear_pause=True)
                    rem = max(0.01, min(0.25, wall_deadline - now_mono))
                    wait_min_open = 1
                    if must_wait_cold_start:
                        next_barrier_deadline = hard_deadline if barrier_extended else soft_deadline
                        rem = max(0.01, min(rem, max(0.01, next_barrier_deadline - now_mono)))
                        if next_settle_wait_sec is not None:
                            rem = max(0.01, min(rem, max(0.01, next_settle_wait_sec)))
                        wait_min_open = quorum
                    wake = self._board.wait_for_open_task(
                        timeout=rem,
                        min_open_tasks=wait_min_open,
                        poll_fallback_sec=min(0.05, rem),
                    )
                    if wake.reason in ("finalized", "shutdown"):
                        break
                    continue

                # Capture global board watermark before rendering prompt snapshots so any peer
                # board mutation arriving after the snapshot is never swallowed by hold-wait.
                global_event_before = self._board.max_event_id()
                board_event_before = self._board.max_event_id(worker_id)
                active_before_id = active_task.id if active_task is not None else None

                # Determine the prompt to send (initial task, resume, or continuation).
                was_peer_wake = woke_from_peer_activity
                woke_from_peer_activity = False
                task_prompt: str | None
                probe_claims_before = 0
                probe_posts_before = 0
                if not prompt_sent:
                    barrier_timed_out = (not is_kickoff_leader) and barrier_timed_out_now
                    peer_snapshot = self._render_compact_board_snapshot() if not is_kickoff_leader else ""
                    task_prompt = _build_worker_initial_prompt(
                        self.spec,
                        worker_index=worker_index,
                        workers_count=self.config.workers_count,
                        workspace_prompt=self._runtime.workspace_prompt(),
                        barrier_timed_out=barrier_timed_out,
                        board_snapshot=peer_snapshot,
                    )
                    prompt_sent = True
                elif has_unfinished_saved_session:
                    # First pass of a resumed unfinished worker continues directly from saved checkpoint
                    # without injecting a duplicate prompt.
                    logger.info(
                        "Resuming unfinished saved session for %s (phase=%s, active_task=%s, open_tasks=%d)",
                        worker_id,
                        saved_session_phase or "unknown",
                        active_task.id if active_task is not None else None,
                        len(open_tasks),
                    )
                    task_prompt = None
                    has_unfinished_saved_session = False
                elif is_midrun_probe:
                    probe_claims_before = len(
                        self._board.list_events(action=BoardEventAction.CLAIM, worker_id=worker_id)
                    )
                    probe_posts_before = len(
                        self._board.list_events(action=BoardEventAction.POST, worker_id=worker_id)
                    )
                    task_prompt = _build_midrun_idle_wake_prompt(self._render_compact_board_snapshot())
                elif active_task is not None:
                    board_snap = self._render_compact_board_snapshot()
                    snap_block = (
                        f"\n\nCurrent board snapshot (`board list`):\n```text\n{board_snap}\n```"
                        if board_snap
                        else ""
                    )
                    notice_block = ""
                    with contextlib.suppress(Exception):
                        pending_notices = self._board.consume_worker_notices(worker_id)
                        notice_lines = [
                            str(item.get("message") or "").strip()
                            for item in pending_notices
                            if str(item.get("message") or "").strip()
                        ]
                        if notice_lines:
                            notice_block = "\n".join(f"[BOARD NOTICE] {ln}" for ln in notice_lines) + "\n\n"
                    if active_task.is_integration:
                        task_prompt = (
                            f"{notice_block}"
                            f"You still hold `{active_task.id}` ({active_task.title}). "
                            "Sync trunk, verify deliverables, and run `board finalize -m \"<summary>\"` "
                            'or `board post "<title>" --desc "<scope>"` if a gap remains.'
                            f"{snap_block}"
                        )
                    elif was_peer_wake:
                        task_prompt = (
                            f"{notice_block}"
                            f"Peer board activity occurred while you were waiting on active task `{active_task.id}` "
                            f"({active_task.title}). Sync trunk and inspect peer updates, then finish it with "
                            f'`board done {active_task.id} -m "<summary>"` or release it with '
                            f"`board release {active_task.id}`."
                            f"{snap_block}"
                        )
                    else:
                        with self._lock:
                            has_active_peer = self._has_active_peer_progress_candidate_locked(worker_id, all_tasks)
                        peer_hint = (
                            ""
                            if has_active_peer
                            else " No peer worker is currently active to unblock you (peers are idle/waiting)."
                        )
                        task_prompt = (
                            f"{notice_block}"
                            f"You still hold active task `{active_task.id}` ({active_task.title}).{peer_hint} "
                            f'Finish it with `board done {active_task.id} -m "<summary>"` or release it with '
                            f"`board release {active_task.id}`."
                            f"{snap_block}"
                        )
                elif open_tasks:
                    board_snap = self._render_compact_board_snapshot()
                    snap_block = (
                        f"\n\nCurrent board snapshot (`board list`):\n```text\n{board_snap}\n```"
                        if board_snap
                        else ""
                    )
                    task_prompt = (
                        "There are open tasks on the board. Claim ONE available task with `board claim --next` "
                        "or `board claim <id>` (or `[INTEGRATION]` if unlocked; max 1 `in_progress` task per worker—never "
                        "chain multiple `board claim` commands or announce unclaimed tasks), and complete it."
                        f"{snap_block}"
                    )
                else:
                    # Worker 1 returned without posting any tasks yet.
                    task_prompt = (
                        "The board has no tasks yet. Post concrete subtasks with "
                        '`board post "<title>" --desc "<scope & acceptance>"` and claim one to start.'
                    )

                bud_turn = self._active_budget
                turn_exp = bud_turn.check_deadline() if bud_turn is not None else BudgetExpiryKind.NONE
                if turn_exp == BudgetExpiryKind.STEP_TIMEOUT:
                    self._trigger_step_timeout(summary="Official step agent timeout reached")
                    break
                if turn_exp == BudgetExpiryKind.SEGMENT_WALL_TIMEOUT:
                    self._trigger_team_stop(PauseReason.WALL_TIMEOUT, summary="Wall-clock timeout reached")
                    break
                rem_turn = (
                    bud_turn.effective_remaining_sec()
                    if bud_turn is not None
                    else max(0.0, wall_deadline - float(self._clock()))
                )
                remaining_wall = max(0.0, rem_turn if rem_turn is not None else (wall_deadline - float(self._clock())))
                if remaining_wall <= 0.0:
                    if bud_turn is not None and bud_turn.check_deadline() == BudgetExpiryKind.STEP_TIMEOUT:
                        self._trigger_step_timeout(summary="Official step agent timeout reached")
                    else:
                        self._trigger_team_stop(PauseReason.WALL_TIMEOUT, summary="Wall-clock timeout reached")
                    break

                if self._is_stopping() or iso_event.is_set():
                    break

                self._record_worker_progress(worker_id)
                self._update_worker_snapshot(worker_id, status=WorkerStatus.RUNNING, clear_pause=True)

                session_kwargs: dict[str, Any] = {
                    "task": task_prompt,
                    "transport": worker_transport,
                    "wait": self.config.wait,
                    "finish_after_tool": _finish_after_tool,
                    "system": SYSTEM,
                    "snapshot_callback": handle.compaction_snapshot,
                    "compact_threshold_tokens": self.config.compact_threshold_tokens,
                    "compact_tail_tokens": self.config.compact_tail_tokens,
                    "wall_timeout_sec": remaining_wall,
                    "acknowledge_uncertain": self.config.resume,
                    "pause_requested": _should_pause,
                    "git_commit_short": self.git_commit_short,
                }
                if _callable_accepts_kwarg(run_session, "on_progress"):
                    session_kwargs["on_progress"] = _on_progress
                if _callable_accepts_kwarg(run_session, "pause_reason_fn"):
                    session_kwargs["pause_reason_fn"] = _pause_reason

                try:
                    state = run_session(
                        session_dir,
                        self.config.provider,
                        guarded_ws,
                        **session_kwargs,
                    )
                finally:
                    guarded_ws.reset_offboard_tracking()

                self._merge_warnings(state.get("warnings") or ())
                turns = int(state.get("turns") or 0)
                tokens = int(state.get("total_tokens") or 0)
                pause = state.get("pause")
                self._record_worker_progress(worker_id)
                self._update_worker_snapshot(worker_id, turns=turns, total_tokens=tokens)

                if self._is_global_token_fuse_tripped():
                    self._trigger_team_stop(PauseReason.TOKEN_FUSE, summary="Global token fuse reached")
                    break

                if pause == str(PauseReason.USAGE_LIMIT):
                    self._update_worker_snapshot(
                        worker_id,
                        status=WorkerStatus.HOLD,
                        pause_reason=PauseReason.USAGE_LIMIT,
                    )
                    self._trigger_team_stop(PauseReason.USAGE_LIMIT, summary=f"Usage limit hit on {worker_id}")
                    break

                if pause == str(PauseReason.STEP_TIMEOUT):
                    self._trigger_step_timeout(summary="Official step agent timeout reached")
                    break

                if pause == str(PauseReason.WALL_TIMEOUT):
                    bud_after = self._active_budget
                    if bud_after is not None and bud_after.check_deadline() == BudgetExpiryKind.STEP_TIMEOUT:
                        self._trigger_step_timeout(summary="Official step agent timeout reached")
                    else:
                        self._trigger_team_stop(PauseReason.WALL_TIMEOUT, summary="Wall-clock timeout reached")
                    break

                if self._is_stopping():
                    break

                if pause == str(PauseReason.CONFIGURATION):
                    self._update_worker_snapshot(
                        worker_id,
                        status=WorkerStatus.FAILED,
                        pause_reason=PauseReason.CONFIGURATION,
                    )
                    self._trigger_team_stop(
                        PauseReason.CONFIGURATION,
                        summary=f"Configuration error on {worker_id}",
                    )
                    break

                if pause == str(PauseReason.TOKEN_FUSE):
                    self._trigger_team_stop(
                        PauseReason.TOKEN_FUSE,
                        summary=f"Worker {worker_id} token fuse reached",
                    )
                    break

                if (
                    pause == str(PauseReason.WORKSPACE_ERROR)
                    or iso_event.is_set()
                    or (not self._is_worker_container_alive(worker_id, handle, force=bool(pause)))
                ):
                    if self._is_stopping():
                        break
                    self._isolate_worker(worker_id, reason_detail=str(pause or "container_dead"))
                    return

                if state.get("phase") == "complete":
                    with self._lock:
                        self._worker_completed_sessions.add(worker_id)
                    if is_midrun_probe:
                        claims_after = len(
                            self._board.list_events(action=BoardEventAction.CLAIM, worker_id=worker_id)
                        )
                        posts_after = len(
                            self._board.list_events(action=BoardEventAction.POST, worker_id=worker_id)
                        )
                        if (
                            claims_after > probe_claims_before
                            or posts_after > probe_posts_before
                            or self._get_worker_active_task(worker_id) is not None
                        ):
                            with self._lock:
                                self._midrun_probe_count[worker_id] = 0
                            idle_completions = 0
                        # Rational pass during mid-run probe: never count against max_idle_completions
                        # or kill the worker thread; return cleanly to must_wait_idle.
                    else:
                        if self.config.max_idle_completions <= 0:
                            self._update_worker_snapshot(worker_id, status=WorkerStatus.WAITING)
                            break

                        cur_active = self._get_worker_active_task(worker_id)
                        all_tasks_after = self._board.list_tasks(limit=1000)
                        open_after = [t for t in all_tasks_after if t.status == BoardTaskStatus.OPEN]
                        non_cancelled_after = [t for t in all_tasks_after if t.status != BoardTaskStatus.CANCELLED]
                        board_event_after = self._board.max_event_id(worker_id)
                        made_board_progress = (board_event_after > board_event_before) or (
                            (cur_active.id if cur_active is not None else None) != active_before_id
                        )
                        if (active_before_id is not None and (cur_active is None or cur_active.id != active_before_id)) or (
                            cur_active is None and board_event_after > board_event_before
                        ):
                            auto_release_count = 0
                        with self._lock:
                            healthy_after = [w for w in self.worker_ids if self._is_worker_healthy_locked(w)]
                            first_healthy_after = healthy_after[0] if healthy_after else "w1"
                            other_healthy_exist = any(w != worker_id for w in healthy_after)
                        is_leader_after = worker_id == first_healthy_after

                        # 1. Worker holds no task and no open tasks remain -> politely wait idle;
                        #    reset `idle_completions` so healthy multi-task workers never die.
                        if (
                            cur_active is None
                            and len(open_after) == 0
                            and ((not is_leader_after) or len(non_cancelled_after) > 0)
                        ):
                            idle_completions = 0
                            continue

                        # 2. Worker holds a normal task and paused while at least one peer is actively
                        #    making progress (e.g., waiting on a peer dependency). Park cleanly on board
                        #    events instead of tight-spinning or killing the thread! Mutual-wait deadlocks
                        #    are prevented atomically inside `_try_enter_hold_wait()`.
                        if (
                            cur_active is not None
                            and (not cur_active.is_integration)
                            and self.config.hold_wait_max_sec > 0
                            and self._try_enter_hold_wait(worker_id, all_tasks_after)
                        ):
                            idle_completions = 0
                            wait_since_event = max(
                                global_event_before,
                                guarded_ws.last_observed_board_event_id(),
                                board_event_after,
                            )
                            hold_wait_ceiling = max(0.0, float(self.config.hold_wait_max_sec))
                            hold_wait_deadline = min(wall_deadline, time.monotonic() + hold_wait_ceiling)
                            self._update_worker_snapshot(worker_id, status=WorkerStatus.WAITING, clear_pause=True)
                            try:
                                while (
                                    not self._is_stopping()
                                    and not iso_event.is_set()
                                    and time.monotonic() < hold_wait_deadline
                                ):
                                    if not self._is_worker_container_alive(worker_id, handle):
                                        if self._is_stopping():
                                            break
                                        self._isolate_worker(worker_id, reason_detail="container_not_running")
                                        return
                                    latest_tasks = self._board.list_tasks(limit=1000)
                                    with self._lock:
                                        peer_still_active = self._has_active_peer_progress_candidate_locked(
                                            worker_id, latest_tasks
                                        )
                                    if not peer_still_active:
                                        break
                                    slice_rem = max(0.01, min(0.25, hold_wait_deadline - time.monotonic()))
                                    wake = self._board.wait_for_board_change(
                                        since_event_id=wait_since_event,
                                        timeout=slice_rem,
                                        worker_id=worker_id,
                                        poll_fallback_sec=min(0.05, slice_rem),
                                    )
                                    if wake.reason == "board_event":
                                        woke_from_peer_activity = True
                                        break
                                    if wake.reason != "timeout":
                                        break
                            finally:
                                self._clear_hold_wait(worker_id)
                            if self._is_stopping() or iso_event.is_set():
                                break
                            continue

                        # 3. Actionable work exists with no active peer to wait on (sole task holder,
                        #    `[INTEGRATION]` holder, open tasks, or empty board). Reset on board progress;
                        #    if unresponsive past `max_idle_completions`, NEVER kill thread while holding a task!
                        if made_board_progress:
                            idle_completions = 0
                        else:
                            idle_completions += 1
                            if idle_completions > self.config.max_idle_completions:
                                if cur_active is not None:
                                    released = self._board.release_worker_tasks(
                                        worker_id,
                                        reason="worker_unresponsive_hold",
                                    )
                                    if released:
                                        warn = IntegrityWarning(
                                            code="worker_task_auto_released",
                                            message=(
                                                f"Worker '{worker_id}' returned {idle_completions} consecutive "
                                                f"no-progress completions while holding {released} with no active "
                                                "peers; auto-released task(s) back to open to prevent deadlock."
                                            ),
                                            expected="board_progress",
                                            actual=f"auto_released:{','.join(released)}",
                                        )
                                        _emit_warnings([warn])
                                        self._merge_warnings([warn])
                                    idle_completions = 0
                                    auto_release_count += 1
                                    if auto_release_count >= 2 and self._get_worker_active_task(worker_id) is None:
                                        self._update_worker_snapshot(worker_id, status=WorkerStatus.WAITING)
                                        break
                                    if other_healthy_exist and released:
                                        # Give idle healthy peers a head start to claim the released task.
                                        yield_since = self._board.max_event_id(worker_id)
                                        yield_sec = min(2.0, max(0.2, float(self.config.watchdog_interval_sec) * 8.0))
                                        self._update_worker_snapshot(
                                            worker_id, status=WorkerStatus.WAITING, clear_pause=True
                                        )
                                        self._board.wait_for_board_change(
                                            since_event_id=yield_since,
                                            timeout=min(yield_sec, max(0.01, wall_deadline - time.monotonic())),
                                            poll_fallback_sec=0.05,
                                        )
                                    continue
                                self._update_worker_snapshot(worker_id, status=WorkerStatus.WAITING)
                                break
                else:
                    if self._is_stopping():
                        break
                    self._isolate_worker(
                        worker_id,
                        reason_detail=f"session_paused:{pause or state.get('phase') or 'unknown'}",
                    )
                    return

            # Normal exit path for this worker.
            self._finalize_worker_exit_snapshot(worker_id, iso_event)
        except _WorkerContainerDeadError as exc:
            if self._is_stopping():
                self._finalize_worker_exit_snapshot(worker_id, iso_event)
            else:
                self._isolate_worker(worker_id, reason_detail=str(exc))
        except Exception as exc:
            if self._is_stopping():
                logger.warning("Ignoring worker %s error during shutdown: %s", worker_id, exc)
                self._finalize_worker_exit_snapshot(worker_id, iso_event)
            else:
                logger.exception("Unhandled exception in worker %s", worker_id)
                self._isolate_worker(worker_id, reason_detail=f"exception:{type(exc).__name__}:{exc}")
        finally:
            self._clear_idle_parked(worker_id)
            self._clear_hold_wait(worker_id)
            with self._lock:
                self._exited_workers.add(worker_id)
            if (
                self.config.max_idle_completions > 0
                and self._board is not None
                and not self._is_stopping()
                and not self._board.is_finalized()
            ):
                released_on_exit: list[str] = []
                with contextlib.suppress(Exception):
                    released_on_exit = self._board.release_worker_tasks(
                        worker_id, reason="worker_thread_exited"
                    )
                if released_on_exit:
                    warn = IntegrityWarning(
                        code="worker_exit_task_released",
                        message=(
                            f"Worker '{worker_id}' thread exited while still holding {released_on_exit}; "
                            "released task(s) back to open to prevent deadlock."
                        ),
                        expected="no_held_tasks_on_exit",
                        actual=f"released:{','.join(released_on_exit)}",
                    )
                    _emit_warnings([warn])
                    self._merge_warnings([warn])
            if self._board is not None:
                with contextlib.suppress(Exception):
                    self._board.notify_waiters()

    # ------------------------------------------------------------------
    # Multi-step chain helpers (N=3 free-collab sequential progression)
    # ------------------------------------------------------------------

    def _checkpoint_live_sqlite_wals_passive(self) -> None:
        """Passively checkpoint SQLite WALs between steps without closing live DB handles."""
        db_paths: list[Path] = [self.run_dir / BOARD_DB_FILENAME]
        if self.config.arm == Arm.PF:
            db_paths.append(self.run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
        for wid in self.worker_ids:
            db_paths.append(self.run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME)
        for db_path in db_paths:
            if not db_path.is_file():
                continue
            with contextlib.suppress(sqlite3.Error):
                conn = sqlite3.connect(str(db_path), timeout=5.0)
                try:
                    conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
                finally:
                    conn.close()

    def _hard_quiescence_barrier(
        self,
        *,
        freeze_reason: str,
        freeze_runtime_trunk: Callable[[str, str], None],
    ) -> None:
        """Freeze trunk, close board RPC, close runtime, and checkpoint SQLite WALs."""
        with contextlib.suppress(Exception):
            freeze_runtime_trunk(freeze_reason, "")
        if self._board_rpc is not None:
            with contextlib.suppress(Exception):
                self._board_rpc.close()
            self._board_rpc = None
        if self._runtime is not None:
            with contextlib.suppress(Exception):
                self._runtime.close()
            with contextlib.suppress(Exception):
                self._runtime.checkpoint_state()
        if self._cli_recorder is not None:
            with contextlib.suppress(Exception):
                self._cli_recorder.close(reason=freeze_reason)
            self._merge_warnings(self._cli_recorder.integrity_warnings())
        if self.config.arm == Arm.PF:
            _checkpoint_sqlite_wal(self.run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
        for wid in self.worker_ids:
            _checkpoint_sqlite_wal(self.run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME)

    def _set_step_phase(
        self,
        phase: StepPhase | str,
        *,
        step: MultiStepSpec | None = None,
        persist_run_state: bool = True,
        run_status: RunStatus = RunStatus.RUNNING,
        reset_timestamp: bool = True,
    ) -> None:
        if not self._multi_step_chain_mode:
            return
        active_step = step if step is not None else self._multi_step_active_step
        if self._chain_state is not None:
            phase_str, phase_ts = self._chain_state.set_phase(
                phase,
                step_index=(active_step.index if active_step is not None else None),
                step_name=(active_step.name if active_step is not None else None),
                reset_timestamp=reset_timestamp,
            )
        else:
            phase_str = str(phase)
            phase_ts = utc_now_iso()
        self._step_phase = phase_str
        self._step_phase_started_at = phase_ts
        if persist_run_state:
            self._persist_state(status=run_status)

    def _write_chain_report(
        self,
        step_results: Sequence[Mapping[str, Any]],
        *,
        total_steps: int,
        selected_steps: int,
        reward_strategy: str,
        stopped_early: bool,
        stopped_by_min_reward: bool,
        stop_reason: str | None,
    ) -> dict[str, Any]:
        summary = build_multi_step_summary(
            step_results,
            total_steps=total_steps,
            selected_steps=selected_steps,
            reward_strategy=reward_strategy,
            pass_threshold=self.config.pass_threshold,
            stopped_early=stopped_early,
            stopped_by_min_reward=stopped_by_min_reward,
            stop_reason=stop_reason,
        )
        self._chain_progress = chain_progress(summary)
        self._multi_step_completed_steps = summary["completed_steps"]
        chain_report_path = self.run_dir / "steps" / "chain_report.json"
        _atomic_write_text(
            chain_report_path,
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        )
        return summary

    def _export_and_verify_step(
        self,
        step: MultiStepSpec,
        *,
        step_agent_wall_ms: int,
        cap_reached: bool = False,
        step_timeout_reached: bool = False,
        closure_reason: str | None = None,
        step_budget_snapshot: dict[str, Any] | None = None,
        workdir_overlay: dict[str, Any] | None = None,
        is_finalized_normally: bool = True,
    ) -> tuple[dict[str, Any], VerificationResult | None, bool, Path | None, dict[str, Any] | None]:
        """Export and verify a single step while runtime may remain open and trunk stays frozen.

        Crash-resilient across all 5 post-work boundaries:
        - Window 1 (before export): stages fresh export, swaps atomically, grades.
        - Window 2 (dirty/partial export): cleans `.workspace.tmp.*`, re-exports cleanly.
        - Window 3 (after export, before grading): verifies manifest digest & reuses snapshot.
        - Window 4 (during grading): cleans partial logs, re-runs verifier on verified snapshot.
        - Window 5 (after `verification.json`, before `chain_report.json`): loads saved verdict
          without re-exporting or re-running the verifier.
        """
        assert isinstance(self._board, FreeCollabBoardService)
        assert self._runtime is not None

        if is_finalized_normally:
            self._checkpoint_live_sqlite_wals_passive()

        step_root = self.run_dir / "steps" / step.name
        step_export_dir = step_root / "workspace"
        step_verifier_root = step_root / VERIFIER_DIRNAME
        step_export_dir.parent.mkdir(parents=True, exist_ok=True)
        step_verifier_root.mkdir(parents=True, exist_ok=True)
        cleanup_stale_export_staging(step_root)

        bs_fin = self._board.summary()
        fin_ep = (
            self._board.get_acceptance_epoch(bs_fin.finalized_epoch)
            if (is_finalized_normally and bs_fin.finalized_epoch > 0)
            else None
        )
        cs_entry = self._chain_state.get_step(step.index) if self._chain_state is not None else {}
        expected_ver = (
            (fin_ep.bound_trunk_version if fin_ep is not None else "")
            or (bs_fin.finalized_trunk_version if is_finalized_normally else "")
            or (str(cs_entry.get("trunk_version") or "") if not cap_reached else "")
            or (
                str(self._runtime.current_trunk_version() or "")
                if callable(getattr(self._runtime, "current_trunk_version", None))
                else ""
            )
        )
        acceptance_epoch = (
            fin_ep.epoch
            if fin_ep is not None
            else (bs_fin.finalized_epoch if (is_finalized_normally and bs_fin.finalized_epoch > 0) else None)
        )
        finalized_by = (
            ((fin_ep.verifier_id if fin_ep is not None else None) or (bs_fin.finalized_by or None))
            if is_finalized_normally
            else None
        )

        saved_lifecycle = str(cs_entry.get("lifecycle") or "")
        saved_export_digest = str(cs_entry.get("export_manifest_digest") or "")
        saved_manifest_alg = str(cs_entry.get("export_manifest_algorithm") or "") or None
        if workdir_overlay is None and isinstance(cs_entry.get("workdir_overlay"), dict):
            workdir_overlay = dict(cs_entry["workdir_overlay"])

        review_digest = fin_ep.review_manifest_digest if fin_ep is not None else ""
        host_review_dir: Path | None = None
        if fin_ep is not None and callable(getattr(self._runtime, "host_review_dir_for_epoch", None)):
            cand_rev = self._runtime.host_review_dir_for_epoch(fin_ep.epoch)
            if isinstance(cand_rev, Path) and cand_rev.is_dir():
                host_review_dir = cand_rev

        # Never reuse a provisional cap_reached export/verdict when resuming into a freshly finalized step.
        allow_saved_reuse = bool(
            self.config.resume and not cap_reached and saved_lifecycle != "cap_reached_reported"
        )
        eff_closure_reason = closure_reason or (
            str(PauseReason.STEP_TIMEOUT)
            if step_timeout_reached
            else (str(PauseReason.WALL_TIMEOUT) if cap_reached else str(StepClosureKind.FINALIZED))
        )

        delivery = getattr(self._runtime, "delivery", None) if self.config.arm == Arm.PF else None

        confirmed_source = (
            ((fin_ep.bound_trunk_version if fin_ep is not None else None) or bs_fin.finalized_trunk_version)
            if is_finalized_normally
            else None
        )
        capture_delivery = (
            delivery
            and delivery.features.capture
            and not cap_reached
            and expected_ver
            and (step_timeout_reached or confirmed_source == expected_ver)
        )

        def _n3_export_fn(dst_ws: Path) -> None:
            if (
                expected_ver
                and _callable_accepts_kwarg(self._runtime.export_trunk, "expected_version")
            ):
                self._runtime.export_trunk(dst_ws, expected_version=expected_ver)
            else:
                self._runtime.export_trunk(dst_ws)

        def _n3_rebuild_source_fn(dst_ws: Path) -> tuple[str, str] | None:
            ver_ref = expected_ver or str(cs_entry.get("trunk_version") or "")
            if not ver_ref:
                return None
            mat_fn = getattr(self._runtime, "materialize_version", None)
            if not callable(mat_fn):
                return None
            mat_fn(ver_ref, dst_ws)
            src_kind = "git_commit" if self.config.arm == Arm.GIT else "pf_publication"
            return (src_kind, ver_ref)

        def _n3_verify_fn(iso_ws: Path, attempt_logs: Path) -> VerificationResult | None:
            return self._call_verify_workspace(
                iso_ws,
                log_dir=attempt_logs,
                step_name=step.name,
            )

        def _on_n3_lc(lc_state: str, lc_fields: dict[str, Any]) -> None:
            if self._chain_state is not None:
                self._chain_state.update_step(
                    step.index,
                    step_name=step.name,
                    lifecycle=lc_state,
                    trunk_version=expected_ver or None,
                    acceptance_epoch=acceptance_epoch,
                    finalized_by=finalized_by,
                    **lc_fields,
                )
            if fin_ep is not None and lc_state in ("exporting", "exported", "verified", "manifest_mismatch"):
                self._board.record_export_state(
                    fin_ep.epoch,
                    export_state=lc_state,
                    export_manifest_digest=str(lc_fields.get("export_manifest_digest") or ""),
                )

        step_ver_identity = compute_verifier_identity(
            self.spec,
            step=step,
            step_name=step.name,
            adapter=self.adapter,
            verifier_allow_internet=bool(self._network.verifier_allow_internet),
            network_policy=self._network.network_policy,
        )
        ver_outcome = resolve_or_verify_step_submission(
            chain_step=True,
            step_root=step_root,
            verifier_root=step_verifier_root,
            compat_workspace_path=step_export_dir,
            run_id=self.config.run_id,
            task_slug=self.spec.slug,
            step_index=step.index,
            step_name=step.name,
            submission_type=resolve_submission_type(
                cap_reached=cap_reached,
                step_timeout_reached=step_timeout_reached,
                is_finalized=is_finalized_normally,
            ),
            verifier_identity=step_ver_identity,
            export_fn=_n3_export_fn,
            delivery_checkpoint=delivery.begin if capture_delivery else None,
            verify_fn=_n3_verify_fn,
            rebuild_source_fn=_n3_rebuild_source_fn,
            allow_saved_reuse=allow_saved_reuse,
            skip_verifier=bool(self.config.skip_verifier),
            saved_lifecycle=saved_lifecycle,
            saved_export_digest=saved_export_digest,
            saved_manifest_algorithm=saved_manifest_alg,
            require_trunk_binding=True,
            bound_trunk_version=expected_ver or None,
            acceptance_epoch=acceptance_epoch,
            finalized_by=finalized_by,
            review_manifest_digest=(review_digest if is_finalized_normally else ""),
            host_review_dir=host_review_dir,
            closure_reason=eff_closure_reason,
            cap_reached=cap_reached,
            step_timeout_reached=step_timeout_reached,
            on_lifecycle=_on_n3_lc,
            extra_mismatch_paths=(self.run_dir / VERIFIER_DIRNAME / "export_manifest_mismatch.json",),
        )
        if delivery and not cap_reached:
            delivery.confirm(step_root, step.index, step.name)
        if ver_outcome.warnings:
            _emit_warnings(list(ver_outcome.warnings))
            self._merge_warnings(ver_outcome.warnings)

        export_digest = ver_outcome.manifest_digest or ""
        if ver_outcome.manifest_mismatch:
            wm_start = cs_entry.get("watermarks_start") if isinstance(cs_entry, dict) else None
            wm_end = cs_entry.get("watermarks_end") if isinstance(cs_entry, dict) else None
            if self._cli_recorder is not None:
                with contextlib.suppress(Exception):
                    self._cli_recorder.close_window(reason="step_manifest_mismatch")
                self._merge_warnings(self._cli_recorder.integrity_warnings())
            acc = collect_step_accounting(
                self.run_dir,
                arm=self.config.arm,
                workers_count=self.config.workers_count,
                expected_worker_ids=self.worker_ids,
                step_index=step.index,
                step_name=step.name,
                agent_wall_clock_ms=step_agent_wall_ms,
                verifier_duration_ms=0,
                watermarks_start=wm_start,
                watermarks_end=wm_end,
            )
            step_record = {
                "step_index": step.index,
                "step_name": step.name,
                "status": "failed",
                "reward": None,
                "verified": False,
                "passed": False,
                "cap_reached": bool(cap_reached),
                "min_reward": step.min_reward,
                "min_reward_failed": False,
                "manifest_digest": export_digest,
                "manifest_algorithm": ver_outcome.manifest_algorithm,
                "export_dir": str(ver_outcome.export_dir or step_export_dir),
                "verification_path": None,
                "verification_provenance": ver_outcome.to_provenance_dict(),
                "duration_ms": 0,
                "agent_wall_clock_ms": int(step_agent_wall_ms),
                "trunk_version": expected_ver or None,
                "acceptance_epoch": acceptance_epoch,
                "finalized_by": finalized_by,
                "workdir_overlay": workdir_overlay,
                "reward_details": {},
                "ctrf_passed": 0,
                "ctrf_failed": 0,
                "ctrf_skipped": 0,
                "ctrf_total": 0,
                "cost_timing": acc["cost_timing"],
                "collaboration": acc["collaboration"],
                "per_worker": acc["per_worker"],
            }
            return step_record, None, True, step_export_dir, None

        verification: VerificationResult | None = ver_outcome.verification
        finalized_meta: dict[str, Any] | None = None
        if fin_ep is not None:
            finalized_meta = {
                "epoch": fin_ep.epoch,
                "step_index": fin_ep.step_index,
                "step_name": step.name,
                "bound_trunk_version": fin_ep.bound_trunk_version or expected_ver,
                "export_manifest_digest": export_digest,
                "manifest_algorithm": ver_outcome.manifest_algorithm,
            }

        reward = verification.reward if verification is not None else None
        verified = bool(verification.verified) if verification is not None else False
        passed = bool(
            verified
            and reward is not None
            and float(reward) >= float(self.config.pass_threshold)
        )
        closure_kind = (
            StepClosureKind.SEGMENT_WALL_TIMEOUT
            if cap_reached
            else (StepClosureKind.STEP_TIMEOUT if step_timeout_reached else StepClosureKind.FINALIZED)
        )
        prog = evaluate_harbor_step_progression(
            closure_kind=closure_kind,
            step_index=step.index,
            step_name=step.name,
            min_reward=step.min_reward,
            skip_verifier=self.config.skip_verifier,
            verified=verified,
            reward=reward,
            has_next_step=False,
            pause_reason=closure_reason,
        )
        min_reward_failed = prog.min_reward_failed
        step_status = (
            VERIFICATION_PENDING_STATUS
            if (ver_outcome.verification_pending and not min_reward_failed and not prog.cap_reached)
            else prog.step_status
        )

        cs_latest = self._chain_state.get_step(step.index) if self._chain_state is not None else {}
        wm_start = cs_latest.get("watermarks_start") if isinstance(cs_latest, dict) else None
        wm_end = cs_latest.get("watermarks_end") if isinstance(cs_latest, dict) else None
        verifier_dur_ms = int(verification.duration_ms) if verification is not None else 0
        if self._cli_recorder is not None:
            with contextlib.suppress(Exception):
                self._cli_recorder.close_window(reason="step_complete")
            self._merge_warnings(self._cli_recorder.integrity_warnings())
        acc = collect_step_accounting(
            self.run_dir,
            arm=self.config.arm,
            workers_count=self.config.workers_count,
            expected_worker_ids=self.worker_ids,
            step_index=step.index,
            step_name=step.name,
            agent_wall_clock_ms=step_agent_wall_ms,
            verifier_duration_ms=verifier_dur_ms,
            watermarks_start=wm_start,
            watermarks_end=wm_end,
        )
        if self._chain_state is not None and isinstance(acc.get("cost_timing"), dict):
            step_cov = acc["cost_timing"].get("cli_coverage")
            if isinstance(step_cov, dict):
                self._chain_state.record_step_cli_archive_integrity(
                    step.index,
                    {
                        "integrity_status": step_cov.get("integrity_status"),
                        "archive_protocol": step_cov.get("archive_protocol"),
                        "legacy_pre_7_6": bool(step_cov.get("legacy_pre_7_6", False)),
                        "observed_count": step_cov.get("observed_count"),
                        "trusted_total": step_cov.get("trusted_total"),
                        "gaps_count": int(step_cov.get("gaps_count") or 0),
                    },
                    step_name=step.name,
                )

        step_record: dict[str, Any] = {
            "step_index": step.index,
            "step_name": step.name,
            "status": step_status,
            "closure_reason": prog.closure_reason,
            "step_timeout_reached": prog.step_timeout_reached,
            "reward": reward,
            "verified": verified,
            "passed": passed,
            "cap_reached": bool(prog.cap_reached),
            "min_reward": step.min_reward,
            "min_reward_failed": min_reward_failed,
            "manifest_digest": export_digest,
            "manifest_algorithm": ver_outcome.manifest_algorithm,
            "identity_digest": (
                ver_outcome.identity.identity_digest if ver_outcome.identity is not None else None
            ),
            "submission_generation": ver_outcome.submission_generation,
            "attempt_id": ver_outcome.attempt_id,
            "score_quarantined": bool(ver_outcome.score_quarantined),
            "quarantine_path": (
                str(ver_outcome.quarantine_path) if ver_outcome.quarantine_path is not None else None
            ),
            "verification_provenance": ver_outcome.to_provenance_dict(),
            "export_dir": str(ver_outcome.export_dir or step_export_dir),
            "verification_path": (
                str(ver_outcome.verification_path)
                if ver_outcome.verification_path is not None and verification is not None
                else None
            ),
            "duration_ms": verifier_dur_ms,
            "agent_wall_clock_ms": int(step_agent_wall_ms),
            "trunk_version": expected_ver or None,
            "acceptance_epoch": acceptance_epoch,
            "finalized_by": finalized_by,
            "workdir_overlay": workdir_overlay,
            "reward_details": dict(verification.reward_details) if verification is not None else {},
            "ctrf_passed": int(verification.ctrf_passed) if verification is not None else 0,
            "ctrf_failed": int(verification.ctrf_failed) if verification is not None else 0,
            "ctrf_skipped": int(verification.ctrf_skipped) if verification is not None else 0,
            "ctrf_total": int(verification.ctrf_total) if verification is not None else 0,
            "cost_timing": acc["cost_timing"],
            "collaboration": acc["collaboration"],
            "per_worker": acc["per_worker"],
        }
        cs_prep = cs_entry.get("workspace_prep")
        if isinstance(cs_prep, Mapping):
            step_record["workspace_prep"] = {
                "status": cs_prep.get("status"),
                "generation": cs_prep.get("generation"),
                "input_digest": cs_prep.get("input_digest"),
                "target_baseline": cs_prep.get("target_baseline"),
                "trunk_target_version": cs_prep.get("trunk_target_version"),
                "trunk_committed": cs_prep.get("trunk_committed"),
                "trunk_adopted": cs_prep.get("trunk_adopted"),
                "trunk_advanced": cs_prep.get("trunk_advanced"),
                "members": dict(cs_prep.get("members") or {}),
            }
            if isinstance(cs_prep.get("system_injection"), Mapping):
                step_record["system_workspace_injection"] = dict(cs_prep["system_injection"])
        if step_budget_snapshot is not None:
            step_record["step_budget"] = step_budget_snapshot
        if "breakdown" in acc:
            step_record["breakdown"] = acc["breakdown"]
        elif verification is not None and isinstance(verification.reward_details.get("breakdown"), Mapping):
            step_record["breakdown"] = dict(verification.reward_details["breakdown"])
        return normalize_step_result(step_record, self.config.pass_threshold), verification, False, step_export_dir, finalized_meta

    def _prepare_step_workspace(self, step: MultiStepSpec) -> StepWorkspacePrepResult:
        """Single idempotent workspace-preparation entrypoint for Step 1 & Step k+1 (fresh & resume)."""
        assert self._chain_state is not None
        assert self._runtime is not None

        def _get_baseline() -> str | None:
            fn = getattr(self._runtime, "current_trunk_version", None)
            if callable(fn):
                with contextlib.suppress(Exception):
                    val = str(fn() or "")
                    return val or None
            return None

        isolated_now = [
            wid for wid in self.worker_ids if self._worker_isolated_events[wid].is_set()
        ]
        apply_fn = getattr(self._runtime, "apply_step_workdir", None)

        def _invoke_apply(
            st: MultiStepSpec,
            *,
            manifest: Any = None,
            target_baseline: str | None = None,
            worker_ids: Sequence[str] = (),
            isolated_workers: Sequence[str] = (),
            on_trunk_landed: Callable[..., None] | None = None,
            on_member_synced: Callable[[str, Mapping[str, Any]], None] | None = None,
        ) -> RuntimeStepOverlayResult:
            if not callable(apply_fn):
                base_ver = _get_baseline()
                return RuntimeStepOverlayResult(
                    step_index=st.index,
                    step_name=st.name,
                    applied=False,
                    trunk_version_before=target_baseline or base_ver,
                    trunk_version_after=base_ver or target_baseline,
                    trunk_advanced=False,
                )
            kwargs: dict[str, Any] = {}
            if _callable_accepts_kwarg(apply_fn, "manifest"):
                kwargs["manifest"] = manifest
            if _callable_accepts_kwarg(apply_fn, "target_baseline"):
                kwargs["target_baseline"] = target_baseline
            if _callable_accepts_kwarg(apply_fn, "worker_ids"):
                kwargs["worker_ids"] = worker_ids
            if _callable_accepts_kwarg(apply_fn, "isolated_workers"):
                kwargs["isolated_workers"] = isolated_workers
            if _callable_accepts_kwarg(apply_fn, "on_trunk_landed"):
                kwargs["on_trunk_landed"] = on_trunk_landed
            if _callable_accepts_kwarg(apply_fn, "on_member_synced"):
                kwargs["on_member_synced"] = on_member_synced
            res = apply_fn(st, **kwargs)
            if isinstance(res, RuntimeStepOverlayResult):
                return res
            return RuntimeStepOverlayResult(
                step_index=st.index,
                step_name=st.name,
                applied=bool(getattr(res, "applied", False)),
                applied_files=tuple(getattr(res, "applied_files", ()) or ()),
                overwritten_files=tuple(getattr(res, "overwritten_files", ()) or ()),
                skipped_files=tuple(getattr(res, "skipped_files", ()) or ()),
                trunk_version_before=getattr(res, "trunk_version_before", target_baseline),
                trunk_version_after=getattr(res, "trunk_version_after", _get_baseline()),
                trunk_advanced=bool(getattr(res, "trunk_advanced", False)),
                synced_workers=tuple(getattr(res, "synced_workers", ()) or ()),
                unsynced_workers=tuple(getattr(res, "unsynced_workers", ()) or ()),
            )

        prep_res = prepare_step_workspace(
            chain_state=self._chain_state,
            step=step,
            arm=self.config.arm,
            worker_ids=self.worker_ids,
            isolated_workers=isolated_now,
            get_baseline_version=_get_baseline,
            apply_overlay_fn=_invoke_apply,
        )
        if prep_res.warnings:
            self._merge_warnings(prep_res.warnings)
        if isinstance(self._board, FreeCollabBoardService) and (prep_res.trunk_advanced or prep_res.trunk_adopted):
            with contextlib.suppress(Exception):
                self._board.status_snapshot(worker_id=None, notes_limit=0, record_call=False)
        return prep_res

    def _run_multi_step_chain(
        self,
        *,
        already_finalized_on_resume: bool,
        all_isolated_on_resume: bool,
        freeze_runtime_trunk: Callable[[str, str], None],
    ) -> tuple[
        list[dict[str, Any]],
        dict[str, Any],
        VerificationResult | None,
        RunStatus,
        PauseReason | None,
        str,
        int,
    ]:
        """Run N=3 free-collab sequential multi-step chain keeping runtime/containers/sessions alive."""
        assert isinstance(self._board, FreeCollabBoardService)
        assert self._runtime is not None

        all_steps = self._multi_step_all_steps
        selected_steps = self._multi_step_selected_steps
        reward_strategy = self._multi_step_reward_strategy

        self._chain_state = ChainStateStore(
            self.run_dir,
            total_steps=len(all_steps),
            selected_steps=len(selected_steps),
            resume=self.config.resume,
        )

        step_results: list[dict[str, Any]] = (
            load_saved_chain_step_results(self.run_dir) if self.config.resume else []
        )
        completed_step_indices: set[int] = set()
        for rec in step_results:
            raw_idx = rec.get("step_index")
            if type(raw_idx) is int and raw_idx >= 1 and rec.get("status") in CLOSED_AGENT_STEP_STATUSES:
                completed_step_indices.add(raw_idx)

        # Audit already-reported steps on --resume (catches retroactive W6+ tampering;
        # rebuilds ONLY from that step's immutable Git commit / PF publication, NEVER a later trunk!).
        if self.config.resume and step_results:
            steps_by_idx = {st.index: st for st in selected_steps}
            for rec_idx, rec in enumerate(list(step_results)):
                r_sidx = rec.get("step_index")
                r_sname = str(rec.get("step_name") or "")
                r_dig = str(rec.get("manifest_digest") or "")
                r_ed = rec.get("export_dir")
                if not (isinstance(r_sidx, int) and not isinstance(r_sidx, bool) and r_sname and r_dig and isinstance(r_ed, str)):
                    continue
                if rec.get("status") not in CLOSED_AGENT_STEP_STATUSES or rec.get("cap_reached"):
                    continue
                st_obj = steps_by_idx.get(r_sidx)
                if st_obj is None:
                    continue
                st_root = self.run_dir / "steps" / st_obj.name
                st_ver_root = st_root / VERIFIER_DIRNAME
                st_ws_compat = st_root / "workspace"
                r_trunk = str(rec.get("trunk_version") or self._chain_state.get_step(st_obj.index).get("trunk_version") or "")
                r_ep = rec.get("acceptance_epoch")
                st_ver_id = compute_verifier_identity(
                    self.spec,
                    step=st_obj,
                    step_name=st_obj.name,
                    adapter=self.adapter,
                    verifier_allow_internet=bool(self._network.verifier_allow_internet),
                    network_policy=self._network.network_policy,
                )

                def _audit_n3_rebuild(dst_ws: Path, _tv: str = r_trunk) -> tuple[str, str] | None:
                    if not _tv:
                        return None
                    mat_fn = getattr(self._runtime, "materialize_version", None)
                    if not callable(mat_fn):
                        return None
                    mat_fn(_tv, dst_ws)
                    return ("git_commit" if self.config.arm == Arm.GIT else "pf_publication", _tv)

                def _audit_n3_verify(
                    iso_ws: Path,
                    attempt_logs: Path,
                    _sn: str = st_obj.name,
                ) -> VerificationResult | None:
                    return self._call_verify_workspace(iso_ws, log_dir=attempt_logs, step_name=_sn)

                audit_out = resolve_or_verify_step_submission(
                    step_root=st_root,
                    verifier_root=st_ver_root,
                    compat_workspace_path=st_ws_compat,
                    run_id=self.config.run_id,
                    task_slug=self.spec.slug,
                    step_index=st_obj.index,
                    step_name=st_obj.name,
                    submission_type=resolve_submission_type(
                        cap_reached=bool(rec.get("cap_reached")),
                        step_timeout_reached=bool(rec.get("step_timeout_reached")),
                        is_finalized=not bool(rec.get("cap_reached") or rec.get("step_timeout_reached")),
                    ),
                    verifier_identity=st_ver_id,
                    export_fn=None,
                    verify_fn=_audit_n3_verify,
                    rebuild_source_fn=_audit_n3_rebuild,
                    allow_saved_reuse=True,
                    allow_fresh_export=False,
                    skip_verifier=bool(self.config.skip_verifier),
                    saved_lifecycle=str(self._chain_state.get_step(st_obj.index).get("lifecycle") or "reported"),
                    saved_export_digest=r_dig,
                    saved_manifest_algorithm=rec.get("manifest_algorithm"),
                    require_trunk_binding=True,
                    bound_trunk_version=r_trunk or None,
                    acceptance_epoch=(int(r_ep) if isinstance(r_ep, int) and not isinstance(r_ep, bool) else None),
                    closure_reason=str(rec.get("closure_reason") or "finalized"),
                    cap_reached=bool(rec.get("cap_reached")),
                    step_timeout_reached=bool(rec.get("step_timeout_reached")),
                )
                if audit_out.warnings:
                    _emit_warnings(list(audit_out.warnings))
                    self._merge_warnings(audit_out.warnings)
                upd = audited_step_result(rec, audit_out, st_obj, self.config.pass_threshold)
                step_results[rec_idx] = upd

        revealed_steps: list[tuple[int, str]] = [
            (st.index, st.name) for st in selected_steps if st.index in completed_step_indices
        ]
        self._multi_step_completed_steps = sum(bool(r.get("score_eligible")) for r in step_results)
        stopped_early = False
        stopped_by_min_reward = False
        stop_reason_str: str | None = None
        manifest_mismatch_failed = False
        last_step_closed_officially = False
        self._active_freeze_trunk_fn = freeze_runtime_trunk
        last_verification: VerificationResult | None = None
        last_export_dir: Path | None = None
        last_finalized_meta: dict[str, Any] | None = None
        last_step_name: str | None = None
        official = [r for r in step_results if r.get("score_eligible")]
        if official:
            last_saved = official[-1]
            raw_last_name = _normalize_step_name(last_saved.get("step_name"))
            if raw_last_name is not None:
                last_step_name = raw_last_name
            raw_last_export = last_saved.get("export_dir")
            if isinstance(raw_last_export, str) and raw_last_export:
                cand_export = Path(raw_last_export)
                if cand_export.is_dir():
                    last_export_dir = cand_export
            raw_last_ver = last_saved.get("verification_path")
            if isinstance(raw_last_ver, str) and raw_last_ver:
                last_verification = _load_saved_verification(
                    Path(raw_last_ver),
                    expected_step_name=last_step_name,
                    require_meta=False,
                )
        quiescence_done = False

        supports_on_progress = _callable_accepts_kwarg(run_session, "on_progress")
        shutdown_grace_sec = max(1.0, float(self.config.shutdown_grace_sec))
        coop_grace_sec = min(4.0, max(0.25, shutdown_grace_sec * 0.25))
        wall_budget_remaining_sec = float(self.config.wall_timeout_sec)

        bs_initial = self._board.summary()
        resumed_board_step_index = int(bs_initial.step_index or 1)
        resumed_board_step_start_seq = int(self._board.get_step_start_seq() or 0)

        current_step_overlay_dict: dict[str, Any] | None = None
        current_step_workdir_updated = False
        current_step_unsynced_workers: set[str] = set()
        current_step_opened_seq = 0

        # A missing historical score cannot revoke an already-open board step.
        blocked = next((
            r for r in step_results if r.get("step_index") == resumed_board_step_index
            and (r.get("status") == VERIFICATION_PENDING_STATUS or r.get("min_reward_failed"))
        ), None)
        if blocked:
            stopped_early = True
            last_step_closed_officially = True
            stopped_by_min_reward = bool(blocked.get("min_reward_failed"))
            stop_reason_str = f"{blocked['status']}:{blocked.get('step_name')}"
        elif all_isolated_on_resume and not already_finalized_on_resume:
            freeze_runtime_trunk("worker_isolated", "")
            self._stop_reason = PauseReason.WORKER_ISOLATED
            self._stop_event.set()
            stopped_early = True
            stop_reason_str = str(PauseReason.WORKER_ISOLATED)
            self._wall_clock_paused = True
        else:
            # Start non-isolated worker containers ONCE before Step 1.
            if not already_finalized_on_resume or len(selected_steps) > 1:
                for wid in self.worker_ids:
                    if self._worker_isolated_events[wid].is_set():
                        continue
                    handle = self._runtime.start_worker(wid)
                    self._handles[wid] = handle
                    self._update_worker_snapshot(wid, container_name=handle.container_name)

            # Unified idempotent workspace preparation for the active entry step (Step 1 on fresh
            # launch, or `resumed_board_step_index` on resume) — NO first-start flag branch!
            # Runs BEFORE `on_workers_ready` so callbacks/workers always observe committed inputs.
            entry_step: MultiStepSpec | None = None
            if not already_finalized_on_resume:
                for cand in selected_steps:
                    if cand.index == resumed_board_step_index and cand.index not in completed_step_indices:
                        entry_step = cand
                        break
            if entry_step is not None:
                entry_prep = self._prepare_step_workspace(entry_step)
                current_step_overlay_dict = entry_prep.to_overlay_dict()
                current_step_workdir_updated = entry_prep.workdir_updated
                current_step_unsynced_workers = set(entry_prep.unsynced_workers)

            if (not already_finalized_on_resume or len(selected_steps) > 1) and self.config.on_workers_ready is not None:
                self.config.on_workers_ready(dict(self._handles))

            for step_pos, step in enumerate(selected_steps):
                if self.config.resume and step.index < resumed_board_step_index:
                    if (step.index, step.name) not in revealed_steps:
                        revealed_steps.append((step.index, step.name))
                    continue

                delivery = getattr(self._runtime, "delivery", None) if self.config.arm == Arm.PF else None
                if delivery:
                    delivery.activate(self.run_dir / "steps", selected_steps[:step_pos], self.worker_ids)
                self._multi_step_active_step = step
                if self._cli_recorder is not None:
                    self._cli_recorder.set_step_index(step.index)
                is_continuation_step = step_pos > 0
                has_potential_next_step = (step_pos + 1) < len(selected_steps)
                prior_revealed = tuple(
                    item for item in revealed_steps if item[0] < step.index
                )
                is_resuming_board_step = bool(
                    self.config.resume and step.index == resumed_board_step_index
                )
                is_resumed_finalized_step = bool(
                    already_finalized_on_resume and step.index == resumed_board_step_index
                )
                saved_cs_entry = self._chain_state.get_step(step.index)
                saved_step_lifecycle = str(saved_cs_entry.get("lifecycle") or "")
                saved_step_closure_reason = str(saved_cs_entry.get("closure_reason") or "")
                is_resumed_timeout_closed_step = bool(
                    self.config.resume
                    and saved_step_closure_reason == str(PauseReason.STEP_TIMEOUT)
                    and saved_step_lifecycle
                    in ("closing_timeout", "exporting", "exported", "verifying", "verified", VERIFICATION_PENDING_STATUS)
                )
                already_verified_on_resume = bool(
                    (is_resumed_finalized_step or is_resumed_timeout_closed_step)
                    and step.index in completed_step_indices
                )
                if not (is_resumed_finalized_step or is_resumed_timeout_closed_step):
                    prep_res = self._prepare_step_workspace(step)
                    if not prep_res.is_ready:
                        raise RuntimeError(
                            f"Step {step.index} ({step.name}) workspace preparation not committed: {prep_res.status}"
                        )
                    current_step_overlay_dict = prep_res.to_overlay_dict()
                    current_step_workdir_updated = prep_res.workdir_updated
                    current_step_unsynced_workers = set(prep_res.unsynced_workers)
                elif current_step_overlay_dict is None:
                    saved_ov = saved_cs_entry.get("workdir_overlay")
                    if isinstance(saved_ov, dict):
                        current_step_overlay_dict = dict(saved_ov)
                        current_step_workdir_updated = bool(saved_ov.get("applied", False))
                        current_step_unsynced_workers = set(saved_ov.get("unsynced_workers") or ())
                if is_resuming_board_step and is_continuation_step and current_step_opened_seq == 0:
                    current_step_opened_seq = resumed_board_step_start_seq

                self._chain_state.ensure_watermarks_start(
                    step.index,
                    step_name=step.name,
                    arm=self.config.arm,
                )

                self._chain_state.update_step(step.index, step_name=step.name, min_reward=step.min_reward)
                step_timeout_res = resolve_step_agent_timeout(self.spec, step=step)
                step_budget = StepBudgetTracker(
                    step_index=step.index,
                    step_name=step.name,
                    step_timeout_sec=step_timeout_res.timeout_sec,
                    timeout_source=step_timeout_res.source,
                    segment_wall_timeout_sec=wall_budget_remaining_sec,
                    chain_state=self._chain_state,
                    segment_id=f"seg-{self._resume_count + 1}-s{step.index}-{uuid.uuid4().hex[:8]}",
                    clock=self._clock,
                    utc_now_fn=self._utc_now_fn,
                )
                self._merge_warnings(step_budget.warnings)
                step_arbiter = StepClosureArbiter(step_index=step.index, step_name=step.name)
                step_agent_wall_ms = step_budget.consumed_ms()

                if is_resumed_finalized_step:
                    _, step_decision = step_arbiter.try_commit(
                        StepClosureKind.FINALIZED,
                        reason=str(StepClosureKind.FINALIZED),
                    )
                    self._wall_clock_paused = True
                elif is_resumed_timeout_closed_step:
                    _, step_decision = step_arbiter.try_commit(
                        StepClosureKind.STEP_TIMEOUT,
                        reason=str(PauseReason.STEP_TIMEOUT),
                    )
                    self._wall_clock_paused = True
                else:
                    self._step_timeout_event.clear()
                    self._active_budget = step_budget
                    self._active_arbiter = step_arbiter

                    pre_expiry = step_budget.check_deadline()
                    if pre_expiry == BudgetExpiryKind.STEP_TIMEOUT:
                        step_budget.begin_segment()
                        self._trigger_step_timeout(summary="Official step agent timeout already exhausted")
                        _, step_decision = step_arbiter.try_commit(
                            StepClosureKind.STEP_TIMEOUT,
                            reason=str(PauseReason.STEP_TIMEOUT),
                        )
                        delta_step_wall_ms, step_agent_wall_ms = step_budget.settle_segment(
                            stop_reason=step_decision.reason
                        )
                        self._accumulated_wall_ms += delta_step_wall_ms
                        self._wall_clock_paused = True
                        self._active_budget = None
                        self._active_arbiter = None
                    elif pre_expiry == BudgetExpiryKind.SEGMENT_WALL_TIMEOUT or wall_budget_remaining_sec <= 0.0:
                        self._trigger_team_stop(
                            PauseReason.WALL_TIMEOUT,
                            summary="Wall-clock timeout reached",
                        )
                        self._active_budget = None
                        self._active_arbiter = None
                        stopped_early = True
                        stop_reason_str = str(PauseReason.WALL_TIMEOUT)
                        self._wall_clock_paused = True
                        break
                    else:
                        step_budget.begin_segment()
                        step_wall_start = float(self._clock())
                        self._run_start_mono = step_wall_start
                        self._segment_start_mono = step_wall_start
                        self._wall_clock_paused = False
                        eff_deadline = step_budget.effective_deadline_mono()
                        step_wall_deadline = (
                            eff_deadline
                            if eff_deadline is not None
                            else (step_wall_start + wall_budget_remaining_sec)
                        )

                        with self._lock:
                            for wid, handle in self._handles.items():
                                if self._worker_isolated_events[wid].is_set():
                                    continue
                                cfg_fn = getattr(handle.workspace, "configure_cancellation", None)
                                if callable(cfg_fn):
                                    cfg_kwargs: dict[str, Any] = {
                                        "cancel_event": self._worker_cancel_events[wid],
                                        "wall_deadline": step_wall_deadline,
                                    }
                                    if _callable_accepts_kwarg(cfg_fn, "clock"):
                                        cfg_kwargs["clock"] = self._clock
                                    cfg_fn(**cfg_kwargs)

                        self._chain_state.update_step(
                            step.index,
                            step_name=step.name,
                            lifecycle="running",
                            closure_reason=None,
                        )
                        self._set_step_phase(
                            StepPhase.RUNNING,
                            step=step,
                            persist_run_state=True,
                            reset_timestamp=(not is_resuming_board_step),
                        )

                        worker_threads: dict[str, threading.Thread] = {}
                        for idx, wid in enumerate(self.worker_ids, start=1):
                            if self._worker_isolated_events[wid].is_set():
                                continue
                            t = threading.Thread(
                                target=self._run_worker_free_collab,
                                args=(idx, wid, step_wall_deadline),
                                kwargs={
                                    "step_spec": step,
                                    "is_continuation_step": is_continuation_step,
                                    "resuming_active_step": is_resuming_board_step,
                                    "step_opened_seq": current_step_opened_seq,
                                    "prior_revealed_steps": prior_revealed,
                                    "workdir_updated": current_step_workdir_updated,
                                    "unsynced_trunk_notice": wid in current_step_unsynced_workers,
                                },
                                name=f"pf-worker-{wid}-s{step.index}",
                                daemon=True,
                            )
                            worker_threads[wid] = t
                            t.start()

                        stop_triggered_at: float | None = None
                        signal_stop_propagated = False
                        containers_stopped_for_teardown = False
                        last_state_flush = float(self._clock())

                        while any(t.is_alive() for t in worker_threads.values()):
                            now = float(self._clock())
                            if self._signal_stop_requested and not signal_stop_propagated:
                                signal_stop_propagated = True
                                self._trigger_team_stop(
                                    PauseReason.OPERATOR_STOP,
                                    summary="Received termination signal",
                                )
                            wd_expiry = step_budget.check_deadline(now_mono=now)
                            if (
                                wd_expiry == BudgetExpiryKind.STEP_TIMEOUT
                                and not self._stop_event.is_set()
                                and not self._step_finalized_event.is_set()
                                and not self._step_timeout_event.is_set()
                            ):
                                step_budget.heartbeat(persist=True)
                                self._trigger_step_timeout(summary="Official step agent timeout reached")
                            elif (
                                (wd_expiry == BudgetExpiryKind.SEGMENT_WALL_TIMEOUT or now >= step_wall_deadline)
                                and not self._stop_event.is_set()
                                and not self._step_finalized_event.is_set()
                                and not self._step_timeout_event.is_set()
                            ):
                                step_budget.heartbeat(persist=True)
                                self._trigger_team_stop(
                                    PauseReason.WALL_TIMEOUT,
                                    summary="Wall-clock timeout reached",
                                )
                            if self._is_global_token_fuse_tripped() and not self._stop_event.is_set():
                                self._trigger_team_stop(
                                    PauseReason.TOKEN_FUSE,
                                    summary="Global token fuse reached",
                                )

                            if not self._is_stopping():
                                with self._lock:
                                    active_handles = list(self._handles.items())
                                for wid, handle in active_handles:
                                    if self._is_stopping():
                                        break
                                    if (
                                        not self._worker_isolated_events[wid].is_set()
                                        and not self._is_worker_container_alive(wid, handle)
                                        and not self._is_stopping()
                                    ):
                                        self._isolate_worker(
                                            wid,
                                            reason_detail="container_killed_detected_by_watchdog",
                                        )
                                if (
                                    not self._board.is_finalized()
                                    and not self._step_finalized_event.is_set()
                                    and not self._step_timeout_event.is_set()
                                ):
                                    for wid, wthread in worker_threads.items():
                                        if (
                                            not wthread.is_alive()
                                            and not self._worker_isolated_events[wid].is_set()
                                            and not self._is_stopping()
                                        ):
                                            cur_m = self._board.get_member(wid)
                                            if cur_m is not None and cur_m.state != MemberLogicalState.ISOLATED:
                                                self._isolate_worker(
                                                    wid,
                                                    reason_detail="watchdog_worker_thread_exited",
                                                )
                                    with self._lock:
                                        alive_avail = [
                                            w
                                            for w in self.worker_ids
                                            if self._is_worker_healthy_locked(w)
                                            and w in worker_threads
                                            and worker_threads[w].is_alive()
                                        ]
                                        all_avail_parked = bool(alive_avail) and all(
                                            w in self._parked_in_wakeup for w in alive_avail
                                        )
                                    if all_avail_parked:
                                        with contextlib.suppress(Exception):
                                            brk = self._board.check_and_break_all_waiting()
                                            if brk.get("deadlock_exceeded"):
                                                self._trigger_all_waiting_deadlock_hold(
                                                    nudges=int(brk.get("all_waiting_nudges") or 0)
                                                )

                            if now - last_state_flush >= 1.0:
                                step_budget.heartbeat(persist=True)
                                if not supports_on_progress:
                                    self._refresh_worker_snapshots_from_db()
                                    if self._is_global_token_fuse_tripped() and not self._stop_event.is_set():
                                        self._trigger_team_stop(
                                            PauseReason.TOKEN_FUSE,
                                            summary="Global token fuse reached",
                                        )
                                self._persist_state(status=RunStatus.RUNNING)
                                last_state_flush = now

                            if (
                                self._stop_event.is_set()
                                or self._step_finalized_event.is_set()
                                or self._step_timeout_event.is_set()
                            ):
                                real_now = time.monotonic()
                                if stop_triggered_at is None:
                                    stop_triggered_at = real_now
                                elapsed_stop = real_now - stop_triggered_at
                                if elapsed_stop >= min(1.0, coop_grace_sec):
                                    self._set_all_worker_cancel_events()
                                keep_containers_alive = (
                                    has_potential_next_step
                                    and (self._step_finalized_event.is_set() or self._step_timeout_event.is_set())
                                    and not self._stop_event.is_set()
                                )
                                if (
                                    (not keep_containers_alive)
                                    and (not containers_stopped_for_teardown)
                                    and elapsed_stop >= coop_grace_sec
                                ):
                                    alive_wids = [wid for wid, t in worker_threads.items() if t.is_alive()]
                                    if alive_wids:
                                        self._teardown_started.set()
                                        containers_stopped_for_teardown = True
                                        self._set_all_worker_cancel_events()
                                        if callable(getattr(self._runtime, "stop_worker_containers", None)):
                                            with contextlib.suppress(Exception):
                                                self._runtime.stop_worker_containers(alive_wids)
                                if elapsed_stop >= shutdown_grace_sec:
                                    alive_names = [t.name for t in worker_threads.values() if t.is_alive()]
                                    logger.warning(
                                        "Step %s shutdown budget (%.1fs) elapsed with worker thread(s) still active: %s.",
                                        step.name,
                                        shutdown_grace_sec,
                                        alive_names,
                                    )
                                    break

                            time.sleep(self.config.watchdog_interval_sec)

                        # Join step worker threads cleanly; NEVER stop healthy containers between steps!
                        keep_containers_alive = (
                            has_potential_next_step
                            and (self._step_finalized_event.is_set() or self._step_timeout_event.is_set())
                            and not self._stop_event.is_set()
                        )
                        alive_wids = [wid for wid, t in worker_threads.items() if t.is_alive()]
                        if alive_wids and not keep_containers_alive and not containers_stopped_for_teardown:
                            self._teardown_started.set()
                            containers_stopped_for_teardown = True
                            self._set_all_worker_cancel_events()
                            if callable(getattr(self._runtime, "stop_worker_containers", None)):
                                with contextlib.suppress(Exception):
                                    self._runtime.stop_worker_containers(alive_wids)

                        join_deadline = (
                            (stop_triggered_at + shutdown_grace_sec + 1.0)
                            if stop_triggered_at is not None
                            else (time.monotonic() + min(30.0, shutdown_grace_sec))
                        )
                        for t in worker_threads.values():
                            rem_join = max(0.1, join_deadline - time.monotonic())
                            t.join(timeout=rem_join)

                        if keep_containers_alive:
                            for wid, t in worker_threads.items():
                                if t.is_alive():
                                    self._isolate_worker(
                                        wid,
                                        reason_detail=f"step_shutdown_grace_exceeded:{step.name}",
                                    )
                                    t.join(timeout=2.0)

                        # Ensure any already-admitted in-flight trunk writes drain cleanly before sealing.
                        if callable(getattr(self._runtime, "wait_in_flight_writes_drained", None)):
                            with contextlib.suppress(Exception):
                                self._runtime.wait_in_flight_writes_drained(min(5.0, shutdown_grace_sec))

                        # Resolve single-commit winning closure decision.
                        if step_arbiter.decision is not None:
                            step_decision = step_arbiter.decision
                        elif self._board.is_finalized():
                            _, step_decision = step_arbiter.try_commit(
                                StepClosureKind.FINALIZED,
                                reason=str(StepClosureKind.FINALIZED),
                            )
                        elif self._step_timeout_event.is_set():
                            _, step_decision = step_arbiter.try_commit(
                                StepClosureKind.STEP_TIMEOUT,
                                reason=str(PauseReason.STEP_TIMEOUT),
                            )
                        else:
                            fb_reason = str(self._stop_reason or PauseReason.OPERATOR_STOP)
                            _, step_decision = step_arbiter.try_commit(
                                closure_kind_for_pause_reason(fb_reason),
                                reason=fb_reason,
                            )

                        # Exclude verifier duration from active wall budget & agent_wall_clock_ms.
                        delta_step_wall_ms, step_agent_wall_ms = step_budget.settle_segment(
                            stop_reason=step_decision.reason
                        )
                        self._accumulated_wall_ms += delta_step_wall_ms
                        self._wall_clock_paused = True
                        wall_budget_remaining_sec = max(
                            0.0, wall_budget_remaining_sec - (delta_step_wall_ms / 1000.0)
                        )
                        self._active_budget = None
                        self._active_arbiter = None

                if (step.index, step.name) not in revealed_steps:
                    revealed_steps.append((step.index, step.name))

                # Evaluate step outcome and run per-step export & verification.
                if already_verified_on_resume and not self._stop_event.is_set():
                    last_step_closed_officially = True
                elif step_decision.kind == StepClosureKind.FINALIZED and self._board.is_finalized() and not self._stop_event.is_set():
                    last_step_closed_officially = True
                    self._chain_state.record_watermarks_end(
                        step.index,
                        step_name=step.name,
                        arm=self.config.arm,
                        overwrite=(not is_resumed_finalized_step),
                    )
                    self._set_step_phase(
                        StepPhase.VERIFYING,
                        step=step,
                        persist_run_state=True,
                        reset_timestamp=True,
                    )
                    (
                        step_rec,
                        step_ver,
                        manifest_mismatch,
                        step_export_dir,
                        step_fin_meta,
                    ) = self._export_and_verify_step(
                        step,
                        step_agent_wall_ms=step_agent_wall_ms,
                        cap_reached=False,
                        step_timeout_reached=False,
                        closure_reason=str(StepClosureKind.FINALIZED),
                        step_budget_snapshot=step_budget.snapshot(),
                        workdir_overlay=current_step_overlay_dict,
                        is_finalized_normally=True,
                    )
                    upsert_step_result(step_results, step_rec)
                    self._multi_step_completed_steps = sum(bool(r.get("score_eligible")) for r in step_results)
                    if step_ver is not None:
                        last_verification = step_ver
                    if step_export_dir is not None and step_export_dir.is_dir():
                        last_export_dir = step_export_dir
                    if step_fin_meta is not None:
                        last_finalized_meta = step_fin_meta
                    last_step_name = step.name

                    if manifest_mismatch:
                        manifest_mismatch_failed = True
                        stopped_early = True
                        stop_reason_str = "export_manifest_mismatch"
                        self._stop_reason = PauseReason.WORKSPACE_ERROR
                        self._stop_event.set()
                        self._write_chain_report(
                            step_results,
                            total_steps=len(all_steps),
                            selected_steps=len(selected_steps),
                            reward_strategy=reward_strategy,
                            stopped_early=stopped_early,
                            stopped_by_min_reward=stopped_by_min_reward,
                            stop_reason=stop_reason_str,
                        )
                        break

                    if not step_rec["score_eligible"]:
                        stopped_early = True
                        stop_reason_str = f"verification_pending:{step.name}"
                        self._chain_state.update_step(step.index, step_name=step.name, lifecycle=VERIFICATION_PENDING_STATUS)
                        break
                    if step_rec["min_reward_failed"]:
                        stopped_by_min_reward = True
                        stopped_early = True
                        stop_reason_str = (
                            f"min_reward_failed:{step.name}:"
                            f"reward={step_rec['reward']}<min_reward={step.min_reward}"
                        )
                        self._write_chain_report(
                            step_results,
                            total_steps=len(all_steps),
                            selected_steps=len(selected_steps),
                            reward_strategy=reward_strategy,
                            stopped_early=stopped_early,
                            stopped_by_min_reward=stopped_by_min_reward,
                            stop_reason=stop_reason_str,
                        )
                        self._chain_state.update_step(
                            step.index,
                            step_name=step.name,
                            lifecycle="reported",
                            closure_reason=str(StepClosureKind.FINALIZED),
                        )
                        break

                    self._write_chain_report(
                        step_results,
                        total_steps=len(all_steps),
                        selected_steps=len(selected_steps),
                        reward_strategy=reward_strategy,
                        stopped_early=stopped_early,
                        stopped_by_min_reward=stopped_by_min_reward,
                        stop_reason=stop_reason_str,
                    )
                    self._chain_state.update_step(
                        step.index,
                        step_name=step.name,
                        lifecycle=(
                            VERIFICATION_PENDING_STATUS
                            if step_rec.get("status") == VERIFICATION_PENDING_STATUS
                            else "reported"
                        ),
                        closure_reason=str(StepClosureKind.FINALIZED),
                    )
                elif step_decision.kind == StepClosureKind.STEP_TIMEOUT and not self._stop_event.is_set():
                    last_step_closed_officially = True
                    # Official Harbor step timeout: seal last confirmed shared trunk (NO auto-finalize,
                    # NO auto-ready, NO private drafts), run official verifier, evaluate min_reward,
                    # and advance to Step k+1 with a fresh step budget if permitted.
                    freeze_runtime_trunk(str(PauseReason.STEP_TIMEOUT), "")
                    if callable(getattr(self._runtime, "wait_in_flight_writes_drained", None)):
                        with contextlib.suppress(Exception):
                            self._runtime.wait_in_flight_writes_drained(min(5.0, shutdown_grace_sec))
                    self._chain_state.record_watermarks_end(
                        step.index,
                        step_name=step.name,
                        arm=self.config.arm,
                        overwrite=(not is_resumed_timeout_closed_step),
                    )
                    self._set_step_phase(
                        StepPhase.VERIFYING,
                        step=step,
                        persist_run_state=True,
                        reset_timestamp=True,
                    )
                    (
                        step_rec,
                        step_ver,
                        _mm,
                        step_export_dir,
                        _fm,
                    ) = self._export_and_verify_step(
                        step,
                        step_agent_wall_ms=step_agent_wall_ms,
                        cap_reached=False,
                        step_timeout_reached=True,
                        closure_reason=str(PauseReason.STEP_TIMEOUT),
                        step_budget_snapshot=step_budget.snapshot(),
                        workdir_overlay=current_step_overlay_dict,
                        is_finalized_normally=False,
                    )
                    upsert_step_result(step_results, step_rec)
                    self._multi_step_completed_steps = sum(bool(r.get("score_eligible")) for r in step_results)
                    if step_ver is not None:
                        last_verification = step_ver
                    if step_export_dir is not None and step_export_dir.is_dir():
                        last_export_dir = step_export_dir
                    last_step_name = step.name

                    prog_to = evaluate_harbor_step_progression(
                        closure_kind=StepClosureKind.STEP_TIMEOUT,
                        step_index=step.index,
                        step_name=step.name,
                        min_reward=step.min_reward,
                        skip_verifier=self.config.skip_verifier,
                        verified=bool(step_rec.get("verified")),
                        reward=step_rec.get("reward"),
                        has_next_step=has_potential_next_step,
                        pause_reason=str(PauseReason.STEP_TIMEOUT),
                    )
                    if prog_to.min_reward_failed:
                        stopped_by_min_reward = True
                        stopped_early = True
                        stop_reason_str = prog_to.stop_reason
                    elif prog_to.stop_reason is not None:
                        stopped_early = self._multi_step_completed_steps < len(all_steps)
                        stop_reason_str = prog_to.stop_reason

                    self._write_chain_report(
                        step_results,
                        total_steps=len(all_steps),
                        selected_steps=len(selected_steps),
                        reward_strategy=reward_strategy,
                        stopped_early=stopped_early,
                        stopped_by_min_reward=stopped_by_min_reward,
                        stop_reason=stop_reason_str,
                    )
                    self._chain_state.update_step(
                        step.index,
                        step_name=step.name,
                        lifecycle=(
                            VERIFICATION_PENDING_STATUS
                            if step_rec.get("status") == VERIFICATION_PENDING_STATUS
                            else "reported"
                        ),
                        closure_reason=str(PauseReason.STEP_TIMEOUT),
                    )
                    if not prog_to.should_advance:
                        break
                    # Close any interrupted tool calls cleanly on healthy workers before Step k+1.
                    for wid in self.worker_ids:
                        if self._worker_isolated_events[wid].is_set():
                            continue
                        with contextlib.suppress(Exception):
                            close_pending_step_tools(
                                self.run_dir / WORKERS_DIRNAME / wid,
                                reason=str(PauseReason.STEP_TIMEOUT),
                                step_index=step.index,
                            )
                elif self._stop_event.is_set():
                    stopped_early = True
                    stop_reason_str = (
                        str(self._stop_reason) if self._stop_reason is not None else "stopped"
                    )
                    if self._stop_reason == PauseReason.WALL_TIMEOUT and not self._board.is_finalized():
                        self._chain_state.record_watermarks_end(
                            step.index,
                            step_name=step.name,
                            arm=self.config.arm,
                            overwrite=True,
                        )
                        self._set_step_phase(
                            StepPhase.VERIFYING,
                            step=step,
                            persist_run_state=True,
                            reset_timestamp=True,
                        )
                        self._hard_quiescence_barrier(
                            freeze_reason=str(PauseReason.WALL_TIMEOUT),
                            freeze_runtime_trunk=freeze_runtime_trunk,
                        )
                        quiescence_done = True
                        (
                            step_rec,
                            step_ver,
                            _mm,
                            step_export_dir,
                            _fm,
                        ) = self._export_and_verify_step(
                            step,
                            step_agent_wall_ms=step_agent_wall_ms,
                            cap_reached=True,
                            step_timeout_reached=False,
                            closure_reason=str(PauseReason.WALL_TIMEOUT),
                            step_budget_snapshot=step_budget.snapshot(),
                            workdir_overlay=current_step_overlay_dict,
                            is_finalized_normally=False,
                        )
                        upsert_step_result(step_results, step_rec)
                        self._multi_step_completed_steps = sum(bool(r.get("score_eligible")) for r in step_results)
                        self._write_chain_report(
                            step_results,
                            total_steps=len(all_steps),
                            selected_steps=len(selected_steps),
                            reward_strategy=reward_strategy,
                            stopped_early=stopped_early,
                            stopped_by_min_reward=stopped_by_min_reward,
                            stop_reason=stop_reason_str,
                        )
                        self._chain_state.update_step(
                            step.index,
                            step_name=step.name,
                            lifecycle="cap_reached_reported",
                            closure_reason=str(PauseReason.WALL_TIMEOUT),
                        )
                    elif self._board.is_finalized():
                        last_step_closed_officially = True
                        self._chain_state.record_watermarks_end(
                            step.index,
                            step_name=step.name,
                            arm=self.config.arm,
                            overwrite=True,
                        )
                        self._set_step_phase(
                            StepPhase.VERIFYING,
                            step=step,
                            persist_run_state=True,
                            reset_timestamp=True,
                        )
                        (
                            step_rec,
                            step_ver,
                            manifest_mismatch,
                            step_export_dir,
                            step_fin_meta,
                        ) = self._export_and_verify_step(
                            step,
                            step_agent_wall_ms=step_agent_wall_ms,
                            cap_reached=False,
                            step_timeout_reached=False,
                            closure_reason=str(StepClosureKind.FINALIZED),
                            step_budget_snapshot=step_budget.snapshot(),
                            workdir_overlay=current_step_overlay_dict,
                            is_finalized_normally=True,
                        )
                        upsert_step_result(step_results, step_rec)
                        self._multi_step_completed_steps = sum(bool(r.get("score_eligible")) for r in step_results)
                        if step_ver is not None:
                            last_verification = step_ver
                        if step_export_dir is not None and step_export_dir.is_dir():
                            last_export_dir = step_export_dir
                        if step_fin_meta is not None:
                            last_finalized_meta = step_fin_meta
                        last_step_name = step.name
                        if step_rec.get("min_reward_failed"):
                            stopped_by_min_reward = True
                            stop_reason_str = f"min_reward_failed:{step.name}"
                        if manifest_mismatch:
                            manifest_mismatch_failed = True
                            stop_reason_str = "export_manifest_mismatch"
                            self._stop_reason = PauseReason.WORKSPACE_ERROR
                        self._write_chain_report(
                            step_results,
                            total_steps=len(all_steps),
                            selected_steps=len(selected_steps),
                            reward_strategy=reward_strategy,
                            stopped_early=stopped_early,
                            stopped_by_min_reward=stopped_by_min_reward,
                            stop_reason=stop_reason_str,
                        )
                        if not manifest_mismatch:
                            self._chain_state.update_step(
                                step.index,
                                step_name=step.name,
                                lifecycle="reported" if step_rec["score_eligible"] else VERIFICATION_PENDING_STATUS,
                                closure_reason=str(StepClosureKind.FINALIZED),
                            )
                    break
                else:
                    # Neither finalized nor stop_event set (unexpected exit): stop safely.
                    stopped_early = True
                    stop_reason_str = str(self._stop_reason) if self._stop_reason is not None else "stopped"
                    break

                # Step continuation gate before opening Step k+1.
                if not has_potential_next_step:
                    break

                if wall_budget_remaining_sec <= 0.0:
                    self._trigger_team_stop(
                        PauseReason.WALL_TIMEOUT,
                        summary="Wall-clock timeout reached between steps",
                    )
                    stopped_early = True
                    stop_reason_str = str(PauseReason.WALL_TIMEOUT)
                    break

                if self._is_global_token_fuse_tripped():
                    self._trigger_team_stop(
                        PauseReason.TOKEN_FUSE,
                        summary="Global token fuse reached between steps",
                    )
                    stopped_early = True
                    stop_reason_str = str(PauseReason.TOKEN_FUSE)
                    break

                with self._lock:
                    active_handles = list(self._handles.items())
                for wid, handle in active_handles:
                    if not self._worker_isolated_events[wid].is_set() and not self._is_worker_container_alive(
                        wid, handle, force=True
                    ):
                        self._isolate_worker(wid, reason_detail="container_dead_between_steps")

                available_workers = [
                    wid
                    for wid in self.worker_ids
                    if not self._worker_isolated_events[wid].is_set() and wid in self._handles
                ]
                if not available_workers:
                    self._trigger_team_stop(
                        PauseReason.WORKER_ISOLATED,
                        summary="All workers isolated between steps",
                    )
                    stopped_early = True
                    stop_reason_str = str(PauseReason.WORKER_ISOLATED)
                    break

                # Advance to Step k+1 while trunk is STILL frozen & workers quiesced!
                next_step = selected_steps[step_pos + 1]
                self._set_step_phase(
                    StepPhase.ADVANCING,
                    step=step,
                    persist_run_state=True,
                    reset_timestamp=True,
                )
                next_prep = self._prepare_step_workspace(next_step)
                if not next_prep.is_ready:
                    raise RuntimeError(
                        f"Step {next_step.index} ({next_step.name}) workspace preparation not committed: {next_prep.status}"
                    )
                current_step_overlay_dict = next_prep.to_overlay_dict()
                current_step_workdir_updated = next_prep.workdir_updated
                current_step_unsynced_workers = set(next_prep.unsynced_workers)

                new_trunk_ver = ""
                if callable(getattr(self._runtime, "current_trunk_version", None)):
                    with contextlib.suppress(Exception):
                        new_trunk_ver = str(self._runtime.current_trunk_version() or "")

                open_res = self._board.open_next_step(
                    next_step.index,
                    step_name=next_step.name,
                    trunk_version=new_trunk_ver,
                    advance_cursors=True,
                )
                current_step_opened_seq = int(open_res.get("step_start_seq") or 0)
                record_step_reveal(
                    self._chain_state,
                    step_index=next_step.index,
                    step_name=next_step.name,
                    step_opened_seq=current_step_opened_seq,
                )
                self._chain_state.ensure_watermarks_start(
                    next_step.index,
                    step_name=next_step.name,
                    arm=self.config.arm,
                )

                # Reset orchestrator per-step state ONLY (preserve cumulative turns, tokens, container_name, isolated workers).
                self._step_finalized_event.clear()
                self._step_timeout_event.clear()
                with self._lock:
                    self._idle_parked_workers.clear()
                    self._idle_parked_since.clear()
                    self._parked_in_wakeup.clear()
                    self._worker_completed_sessions.clear()
                for wid in self.worker_ids:
                    if self._worker_isolated_events[wid].is_set():
                        continue
                    self._worker_cancel_events[wid].clear()
                    with self._lock:
                        self._exited_workers.discard(wid)
                    self._update_worker_snapshot(wid, status=WorkerStatus.RUNNING, clear_pause=True)
                    self._sync_runtime_idle(wid)

                self._multi_step_active_step = next_step
                if self._cli_recorder is not None:
                    self._cli_recorder.set_step_index(next_step.index)
                self._segment_start_mono = float(self._clock())
                self._set_step_phase(
                    StepPhase.RUNNING,
                    step=next_step,
                    persist_run_state=True,
                    reset_timestamp=True,
                )

        # Final chain teardown: hard quiescence barrier (idempotent if already done on CAP_REACHED).
        freeze_reason = (
            "board_finalized"
            if (self._board.is_finalized() and not self._stop_event.is_set())
            else (
                str(PauseReason.STEP_TIMEOUT)
                if (self._step_timeout_event.is_set() and not self._stop_event.is_set())
                else (str(self._stop_reason) if self._stop_reason is not None else "run_teardown")
            )
        )
        if not quiescence_done:
            self._hard_quiescence_barrier(
                freeze_reason=freeze_reason,
                freeze_runtime_trunk=freeze_runtime_trunk,
            )

        ended_at = self._utc_now_fn()
        agent_wall_clock_ms = self._current_wall_ms()

        if manifest_mismatch_failed:
            run_status = RunStatus.FAILED
            pause_reason: PauseReason | None = PauseReason.WORKSPACE_ERROR
        elif (not self._stop_event.is_set()) and (
            stopped_by_min_reward or self._board.is_finalized() or last_step_closed_officially
        ):
            run_status = RunStatus.COMPLETED
            pause_reason = None
            self._set_step_phase(
                StepPhase.COMPLETED,
                persist_run_state=False,
                reset_timestamp=True,
            )
        elif self._stop_reason == PauseReason.WALL_TIMEOUT:
            run_status = RunStatus.CAP_REACHED
            pause_reason = PauseReason.WALL_TIMEOUT
        elif self._stop_reason in (PauseReason.USAGE_LIMIT, PauseReason.ALL_WAITING_DEADLOCK):
            run_status = RunStatus.HOLD
            pause_reason = self._stop_reason
        elif self._stop_reason == PauseReason.CONFIGURATION:
            run_status = RunStatus.FAILED
            pause_reason = PauseReason.CONFIGURATION
        elif self._stop_reason in (PauseReason.TOKEN_FUSE, PauseReason.OPERATOR_STOP):
            run_status = RunStatus.PAUSED
            pause_reason = self._stop_reason
        elif all(
            self._worker_snapshots[w].status in (WorkerStatus.ISOLATED, WorkerStatus.FAILED)
            for w in self.worker_ids
        ):
            run_status = RunStatus.FAILED
            pause_reason = PauseReason.WORKER_ISOLATED
        else:
            run_status = RunStatus.PAUSED
            pause_reason = self._stop_reason

        # Normalize worker snapshots (never leave "running" or "verifying").
        for wid in self.worker_ids:
            with self._lock:
                snap = self._worker_snapshots.get(wid)
            if snap is None or snap.status in (WorkerStatus.ISOLATED, WorkerStatus.FAILED):
                continue
            if run_status == RunStatus.COMPLETED:
                if snap.status != WorkerStatus.DONE or snap.pause_reason is not None:
                    self._update_worker_snapshot(wid, status=WorkerStatus.DONE, clear_pause=True)
            elif self._stop_reason in (PauseReason.USAGE_LIMIT, PauseReason.ALL_WAITING_DEADLOCK):
                if snap.status != WorkerStatus.HOLD or snap.pause_reason != self._stop_reason:
                    self._update_worker_snapshot(
                        wid,
                        status=WorkerStatus.HOLD,
                        pause_reason=self._stop_reason,
                    )
            elif run_status in (RunStatus.PAUSED, RunStatus.CAP_REACHED) or snap.status in (
                WorkerStatus.RUNNING,
                WorkerStatus.VERIFYING,
            ):
                self._update_worker_snapshot(
                    wid,
                    status=WorkerStatus.PAUSED,
                    pause_reason=self._stop_reason or pause_reason,
                )
            elif self._stop_reason is not None and snap.pause_reason is None:
                self._update_worker_snapshot(wid, pause_reason=self._stop_reason)

        # Copy last exported step snapshot into `<run_dir>/verifier/trunk-export/` for legacy readers & ledger.
        verifier_root = self.run_dir / VERIFIER_DIRNAME
        trunk_export_dir = verifier_root / "trunk-export"
        if last_export_dir is not None and last_export_dir.is_dir():
            if trunk_export_dir.exists() or trunk_export_dir.is_symlink():
                rmtree_force(trunk_export_dir)
            trunk_export_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(last_export_dir.resolve(), trunk_export_dir, symlinks=True)

        multi_step_summary = self._write_chain_report(
            step_results,
            total_steps=len(all_steps),
            selected_steps=len(selected_steps),
            reward_strategy=reward_strategy,
            stopped_early=stopped_early,
            stopped_by_min_reward=stopped_by_min_reward,
            stop_reason=stop_reason_str,
        )

        # Write top-level `<run_dir>/verifier/verification.json` with `multi_step` + last step details.
        ver_json_path = verifier_root / "verification.json"
        top_ver_payload: dict[str, Any] = {
            **chain_progress(multi_step_summary),
            "stopped_early": multi_step_summary["stopped_early"],
            "multi_step": multi_step_summary,
            "outcome_metrics": chain_outcome(
                multi_step_summary, cap_reached=run_status == RunStatus.CAP_REACHED,
            ).to_dict(),
        }
        if last_step_name is not None:
            top_ver_payload["step_name"] = last_step_name
        if last_verification is not None:
            top_ver_payload["verification"] = last_verification.to_dict()
        if last_finalized_meta is not None:
            top_ver_payload["finalized_meta"] = last_finalized_meta
        _atomic_write_text(
            ver_json_path,
            json.dumps(top_ver_payload, indent=2, ensure_ascii=False) + "\n",
        )

        return (
            step_results,
            multi_step_summary,
            last_verification,
            run_status,
            pause_reason,
            ended_at,
            agent_wall_clock_ms,
        )

    def _finalize_and_persist_run_outcome(
        self,
        *,
        board_db_path: Path,
        run_status: RunStatus,
        pause_reason: PauseReason | None,
        ended_at: str,
        agent_wall_clock_ms: int,
        verification: VerificationResult | None,
        multi_step_summary: dict[str, Any] | None = None,
    ) -> tuple[RunState, SummaryMetrics, Path]:
        """Close board, checkpoint WAL, write summary.json, and persist final run_state/run_config."""
        # Capture final free-collab board metadata BEFORE closing `self._board`.
        if isinstance(self._board, FreeCollabBoardService):
            self._capture_free_board_meta()

        # Close host BoardService before truncating board.sqlite3 WAL so no active handle blocks TRUNCATE.
        if self._board is not None:
            with contextlib.suppress(Exception):
                self._board.close()
            self._board = None

        _checkpoint_sqlite_wal(board_db_path)

        if run_status == RunStatus.HOLD and not self._hold_counted_this_segment:
            self._hold_count += 1
            self._hold_counted_this_segment = True
        self._host_load_end = collect_host_load_snapshot(
            docker_bin=getattr(getattr(self, "adapter", None), "docker_bin", "docker")
        )
        wall_clock_ms = agent_wall_clock_ms
        self._resume_segments.append(
            {
                "segment_index": self._resume_count + 1,
                **({"workspace_checkpoints": asdict(self._checkpoint_features)} if self.config.arm == Arm.PF else {}),
                "ended_at": ended_at,
                "git_commit_short": self.git_commit_short,
                "git_dirty": self.git_dirty,
                "model": self.config.provider.model,
                "provider": self.config.provider.provider,
                "accumulated_wall_ms": wall_clock_ms,
                "end_status": str(run_status),
                "pause_reason": str(pause_reason) if pause_reason is not None else None,
            }
        )
        pending_final_state = self._snapshot_run_state(
            status=run_status,
            pause_reason=pause_reason,
            ended_at=ended_at,
        )

        self._persist_run_config(accumulated_wall_ms=wall_clock_ms)
        summary, summary_path = write_summary_metrics(
            self.run_dir,
            run_state=pending_final_state,
            verification=verification,
            wall_clock_ms=wall_clock_ms,
            multi_step_summary=multi_step_summary,
        )
        if pending_final_state.chain_progress is not None:
            pending_final_state = replace(pending_final_state, chain_cost=chain_cost(summary.cost_timing))
        final_state = self._persist_run_state_snapshot(
            pending_final_state,
            accumulated_wall_ms=wall_clock_ms,
        )
        return final_state, summary, summary_path

    # ------------------------------------------------------------------
    # Main run orchestration
    # ------------------------------------------------------------------

    def run(self) -> RunResult:
        """Execute (or resume) the complete symmetric multi-worker run under `<run_dir>/.runner.lock`."""
        run_lock = RunDirLock(
            self.run_dir,
            run_id=self.config.run_id,
            mode=str(self._effective_mode),
            arm=str(self.config.arm),
        )
        lock_warnings = run_lock.acquire()
        if lock_warnings:
            _emit_warnings(lock_warnings)
            self._merge_warnings(lock_warnings)
        try:
            return self._run_unlocked()
        finally:
            run_lock.release()

    def _run_unlocked(self) -> RunResult:
        """Internal orchestration body executed while holding `<run_dir>/.runner.lock`."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with self._liveness_lock:
            self._worker_liveness_cache.clear()
        self._segment_start_mono = time.monotonic()
        self._wall_clock_paused = False

        # 1. Audit launch / resume integrity (strictly warn-only, NEVER hard-blocks!).
        self._audit_launch_and_resume()

        (
            is_chain_mode,
            all_steps,
            selected_steps,
            reward_strategy,
            pinned_single_step,
        ) = self._resolve_multi_step_plan()
        self._multi_step_chain_mode = is_chain_mode
        self._multi_step_all_steps = all_steps
        self._multi_step_selected_steps = selected_steps
        self._multi_step_reward_strategy = reward_strategy
        self._pinned_single_step = pinned_single_step
        if is_chain_mode:
            if self.config.resume:
                saved_chain_steps = load_saved_chain_step_results(self.run_dir)
                self._multi_step_completed_steps = sum(bool(r.get("score_eligible")) for r in saved_chain_steps)
                resumed_active: MultiStepSpec | None = None
                if self._resumed_step_index is not None:
                    for st in selected_steps:
                        if st.index == self._resumed_step_index:
                            resumed_active = st
                            break
                if resumed_active is None and self._resumed_step_name is not None:
                    for st in selected_steps:
                        if _normalize_step_name(st.name) == self._resumed_step_name:
                            resumed_active = st
                            break
                if resumed_active is None:
                    saved_done_indices = {
                        int(r["step_index"])
                        for r in saved_chain_steps
                        if isinstance(r.get("step_index"), int)
                        and not isinstance(r.get("step_index"), bool)
                        and r.get("status") in OFFICIAL_CLOSED_STEP_STATUSES
                    }
                    for st in selected_steps:
                        if st.index not in saved_done_indices:
                            resumed_active = st
                            break
                self._multi_step_active_step = resumed_active or selected_steps[-1]
            else:
                self._multi_step_active_step = selected_steps[0]
                self._multi_step_completed_steps = 0
        else:
            self._multi_step_active_step = None
            self._multi_step_completed_steps = None

        saved_workers_by_id = (
            {w.worker_id: w for w in self._resume_saved_state.workers}
            if (self.config.resume and self._resume_saved_state is not None)
            else {}
        )
        for wid in self.worker_ids:
            saved_w = saved_workers_by_id.get(wid)
            init_status = WorkerStatus.WAITING
            init_pause: PauseReason | None = None
            init_logical: str | None = None
            init_ready_trunk: str | None = None
            init_turns = 0
            init_tokens = 0
            if saved_w is not None:
                init_logical = saved_w.logical_state
                init_ready_trunk = saved_w.ready_trunk_version
                init_turns = int(saved_w.turns or 0)
                init_tokens = int(saved_w.total_tokens or 0)
                if saved_w.status == WorkerStatus.ISOLATED or saved_w.logical_state == str(MemberLogicalState.ISOLATED):
                    init_status = WorkerStatus.ISOLATED
                    init_pause = saved_w.pause_reason or PauseReason.WORKER_ISOLATED
                    self._worker_isolated_events[wid].set()
                elif saved_w.status == WorkerStatus.READY or saved_w.logical_state == str(MemberLogicalState.READY):
                    init_status = WorkerStatus.READY
                elif saved_w.status == WorkerStatus.VERIFYING or saved_w.logical_state == str(MemberLogicalState.VERIFYING):
                    init_status = WorkerStatus.VERIFYING
            self._worker_snapshots[wid] = WorkerStateSnapshot(
                worker_id=wid,
                session_id=wid,
                status=init_status,
                pause_reason=init_pause,
                logical_state=init_logical,
                ready_trunk_version=init_ready_trunk,
                turns=init_turns,
                total_tokens=init_tokens,
            )
            # Pre-populate turns/tokens on resume if session.sqlite3 exists.
            sdb = self.run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME
            if self.config.resume and sdb.is_file():
                with contextlib.suppress(Exception):
                    conn = sqlite3.connect(f"file:{sdb.resolve()}?mode=ro", uri=True, timeout=5.0)
                    conn.row_factory = sqlite3.Row
                    try:
                        usage = summarize_session_usage(conn)
                        turns = 0
                        row = conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
                        if row and row[0]:
                            st = json.loads(str(row[0]))
                            turns = int(st.get("turns") or 0)
                        self._worker_snapshots[wid] = replace(
                            self._worker_snapshots[wid],
                            turns=turns,
                            total_tokens=usage.total_tokens,
                        )
                    finally:
                        conn.close()

        self._persist_state(status=RunStatus.INITIALIZING)

        board_db_path = self.run_dir / BOARD_DB_FILENAME
        board_rpc_dir = self.run_dir / "runtime" / "board-rpc"
        board_rpc_sock = board_rpc_dir / "board.sock"

        # Install clean SIGINT/SIGTERM handler if on main thread.
        in_main = threading.current_thread() is threading.main_thread()
        prev_int = signal.getsignal(signal.SIGINT) if in_main else None
        prev_term = signal.getsignal(signal.SIGTERM) if in_main else None

        def _on_signal(_signum: int, _frame: Any) -> None:
            self._signal_stop_requested = True
            if self._stop_reason is None:
                self._stop_reason = PauseReason.OPERATOR_STOP
            self._stop_event.set()
            for ev in self._worker_cancel_events.values():
                ev.set()

        if in_main:
            signal.signal(signal.SIGINT, _on_signal)
            signal.signal(signal.SIGTERM, _on_signal)

        verification: VerificationResult | None = None
        step_results_out: list[dict[str, Any]] = []
        multi_step_summary_out: dict[str, Any] | None = None
        summary: SummaryMetrics | None = None
        summary_path: Path | None = None
        final_state: RunState | None = None
        fatal_error = False

        try:
            # 2. Start BoardService (`pf.board.v1`) or FreeCollabBoardService (`pf.board.v2`) + RPC server(s).
            def _get_runtime_trunk_version() -> str:
                rt = self._runtime
                if rt is not None and callable(getattr(rt, "current_trunk_version", None)):
                    with contextlib.suppress(Exception):
                        return str(rt.current_trunk_version() or "")
                return ""

            board_open_kwargs: dict[str, Any] = {}
            if self._effective_protocol == BoardProtocol.FREE_COLLAB:
                init_step_name = self._resolve_active_step_name()
                init_step_index = (
                    self._multi_step_active_step.index
                    if self._multi_step_active_step is not None
                    else (
                        self.config.step_index
                        if self.config.step_index is not None
                        else self._resumed_step_index
                    )
                )
                board_open_kwargs.update(
                    worker_ids=self.worker_ids,
                    run_id=self.config.run_id,
                    max_all_waiting_nudges=self.config.max_all_waiting_nudges,
                    get_trunk_version_fn=_get_runtime_trunk_version,
                )
                if init_step_name is not None:
                    board_open_kwargs["step_name"] = init_step_name
                if init_step_index is not None and init_step_index >= 1:
                    board_open_kwargs["step_index"] = int(init_step_index)
            else:
                board_open_kwargs["active_offboard_peers_fn"] = self._active_offboard_peers

            self._board = open_board_service(
                board_db_path,
                protocol=self._effective_protocol,
                **board_open_kwargs,
            )

            cli_init_step = (
                self._multi_step_active_step.index
                if self._multi_step_active_step is not None
                else (
                    self.config.step_index
                    if self.config.step_index is not None
                    else self._resumed_step_index
                )
            )
            self._cli_recorder = CliExecRecorderHub(
                run_dir=self.run_dir,
                run_id=self.config.run_id,
                worker_ids=self.worker_ids,
                step_index=cli_init_step,
            )
            self._merge_warnings(self._cli_recorder.resume_warnings())

            if isinstance(self._board, FreeCollabBoardService):
                self._effective_protocol = BoardProtocol.FREE_COLLAB
                self._effective_mode = RunMode.FREE_COLLAB
                self._board_rpc = PerWorkerBoardRpcPool(
                    self._board,
                    board_rpc_dir,
                    self.worker_ids,
                    socket_mode=0o666,
                    cli_recorder=self._cli_recorder,
                ).start()
                # Restore persisted member logical states on `--resume` (never blindly overwrite READY/ISOLATED).
                for wid in self.worker_ids:
                    member = self._board.ensure_member(wid)
                    if member.state == MemberLogicalState.ISOLATED:
                        self._worker_isolated_events[wid].set()
                        self._update_worker_snapshot(
                            wid,
                            status=WorkerStatus.ISOLATED,
                            pause_reason=PauseReason.WORKER_ISOLATED,
                        )
                    elif member.state == MemberLogicalState.READY:
                        self._update_worker_snapshot(wid, status=WorkerStatus.READY, clear_pause=True)
                    elif member.state == MemberLogicalState.VERIFYING:
                        self._update_worker_snapshot(wid, status=WorkerStatus.VERIFYING, clear_pause=True)
                    elif member.state == MemberLogicalState.WAITING:
                        self._update_worker_snapshot(wid, status=WorkerStatus.WAITING, clear_pause=True)
                    else:
                        self._update_worker_snapshot(wid, status=WorkerStatus.RUNNING, clear_pause=True)
            else:
                self._effective_protocol = BoardProtocol.CLAIM_BOARD
                self._effective_mode = RunMode.TRACK_A
                self._board.register_integration_unlock_listener(self._on_integration_unlocked)
                self._board_rpc = BoardRpcServer(
                    self._board,
                    board_rpc_sock,
                    socket_mode=0o666,
                    cli_recorder=self._cli_recorder,
                ).start()

                # Recover any orphan `in_progress` tasks (e.g. `--resume` with fewer workers or prior
                # ungraceful crash) and ensure `[INTEGRATION]` is unlocked if all normal tasks are closed.
                orphan_released = self._board.release_unowned_in_progress_tasks(
                    valid_workers=self.worker_ids,
                    reason="resume_orphan_owner",
                )
                if orphan_released:
                    desc = ", ".join(f"{tid}(was:{owner or 'none'})" for tid, owner in orphan_released)
                    warn = IntegrityWarning(
                        code="orphan_task_released_on_resume",
                        message=(
                            f"Released {len(orphan_released)} orphaned in_progress task(s) [{desc}] "
                            f"not owned by active worker set {list(self.worker_ids)} back to open."
                        ),
                        expected="active_worker_owner",
                        actual=desc,
                    )
                    _emit_warnings([warn])
                    self._merge_warnings([warn])
                self._board.ensure_integration_unlocked(triggered_by_worker="host")

            def _freeze_runtime_trunk(reason: str, pinned_version: str = "") -> None:
                rt = self._runtime
                if rt is None or not callable(getattr(rt, "freeze_trunk", None)):
                    return
                if pinned_version and _callable_accepts_kwarg(rt.freeze_trunk, "pinned_version"):
                    rt.freeze_trunk(reason, pinned_version=pinned_version)
                else:
                    rt.freeze_trunk(reason)

            def _on_board_shutdown(sig: ShutdownSignal | FreeShutdownSignal) -> None:
                if sig.reason == "finalized":
                    with contextlib.suppress(Exception):
                        _freeze_runtime_trunk("board_finalized", str(getattr(sig, "trunk_version", "") or ""))
                    self._step_finalized_event.set()
                    if not self._multi_step_chain_mode:
                        self._stop_event.set()
                    # Cancel peer workers immediately; let the finalizing worker's `board finalize`
                    # command exit cleanly (watchdog cancels all workers shortly if it lingers).
                    self._set_all_worker_cancel_events(exclude_worker=sig.triggered_by or None)

            self._board.register_shutdown_listener(_on_board_shutdown)

            # 3. Start arm runtime (`GitRuntime` or `PFRuntime`).
            if self.config.arm == Arm.GIT:
                git_rt_kwargs: dict[str, Any] = {
                    "run_dir": self.run_dir,
                    "run_id": self.config.run_id,
                    "spec": self.spec,
                    "adapter": self.adapter,
                    "board": self._board,
                    "board_rpc_dir": board_rpc_dir,
                    "allow_internet": self._network.agent_allow_internet,
                    "host_user_fallback": self.config.host_user_fallback,
                    "native_bin_dir": self.config.native_bin_dir,
                    "bash_timeout_sec": self.config.bash_timeout_sec,
                    "fsop_timeout_sec": self.config.fsop_timeout_sec,
                }
                if _callable_accepts_kwarg(GitRuntime.__init__, "cli_recorder"):
                    git_rt_kwargs["cli_recorder"] = self._cli_recorder
                self._runtime = GitRuntime(**git_rt_kwargs)
            else:
                pf_rt_kwargs: dict[str, Any] = {
                    "run_dir": self.run_dir,
                    "run_id": self.config.run_id,
                    "spec": self.spec,
                    "adapter": self.adapter,
                    "board": self._board,
                    "board_rpc_dir": board_rpc_dir,
                    "allow_internet": self._network.agent_allow_internet,
                    "host_user_fallback": self.config.host_user_fallback,
                    "host_task_policy_path": self.config.host_task_policy_path,
                    "native_bin_dir": self.config.native_bin_dir,
                    "bash_timeout_sec": self.config.bash_timeout_sec,
                    "fsop_timeout_sec": self.config.fsop_timeout_sec,
                }
                if _callable_accepts_kwarg(PFRuntime.__init__, "cli_recorder"):
                    pf_rt_kwargs["cli_recorder"] = self._cli_recorder
                if _callable_accepts_kwarg(PFRuntime.__init__, "checkpoint_features"):
                    pf_rt_kwargs["checkpoint_features"] = self._checkpoint_features
                self._runtime = PFRuntime(**pf_rt_kwargs)

            if isinstance(self._board, FreeCollabBoardService):
                rt = self._runtime
                has_prepare_review = callable(getattr(rt, "prepare_review_view", None))
                def _before_finalize_commit(meta: dict[str, Any]) -> tuple[bool, str]:
                    arb = self._active_arbiter
                    if arb is None:
                        return True, ""
                    won, dec = arb.try_commit(
                        StepClosureKind.FINALIZED,
                        reason=str(StepClosureKind.FINALIZED),
                        trunk_version=str(meta.get("trunk_version") or ""),
                        acceptance_epoch=(
                            int(meta["acceptance_epoch"])
                            if meta.get("acceptance_epoch") is not None
                            else None
                        ),
                        finalized_by=str(meta.get("worker_id") or "") or None,
                    )
                    if won or dec.kind == StepClosureKind.FINALIZED:
                        return True, ""
                    return False, dec.reason

                self._board.configure_runtime_hooks(
                    get_trunk_version_fn=_get_runtime_trunk_version,
                    get_in_flight_writes_fn=(
                        rt.in_flight_trunk_writes
                        if callable(getattr(rt, "in_flight_trunk_writes", None))
                        else None
                    ),
                    acquire_finalize_gate_fn=(
                        rt.acquire_finalize_gate
                        if callable(getattr(rt, "acquire_finalize_gate", None))
                        else None
                    ),
                    release_finalize_gate_fn=(
                        rt.release_finalize_gate
                        if callable(getattr(rt, "release_finalize_gate", None))
                        else None
                    ),
                    freeze_trunk_fn=_freeze_runtime_trunk,
                    unfreeze_trunk_fn=(
                        rt.unfreeze_trunk
                        if callable(getattr(rt, "unfreeze_trunk", None))
                        else None
                    ),
                    prepare_review_view_fn=(
                        rt.prepare_review_view if has_prepare_review else None
                    ),
                    discard_review_view_fn=(
                        rt.discard_review_view
                        if callable(getattr(rt, "discard_review_view", None))
                        else None
                    ),
                    verify_review_view_fn=(
                        rt.verify_review_view
                        if callable(getattr(rt, "verify_review_view", None))
                        else None
                    ),
                    require_review_ready=has_prepare_review,
                    before_finalize_commit_fn=_before_finalize_commit,
                )

            def _sync_free_member_snapshots() -> None:
                assert isinstance(self._board, FreeCollabBoardService)
                for wid in self.worker_ids:
                    member = self._board.ensure_member(wid)
                    if member.state == MemberLogicalState.ISOLATED:
                        self._worker_isolated_events[wid].set()
                        self._update_worker_snapshot(
                            wid,
                            status=WorkerStatus.ISOLATED,
                            pause_reason=PauseReason.WORKER_ISOLATED,
                        )
                    elif member.state == MemberLogicalState.READY:
                        self._update_worker_snapshot(wid, status=WorkerStatus.READY, clear_pause=True)
                    elif member.state == MemberLogicalState.VERIFYING:
                        self._update_worker_snapshot(wid, status=WorkerStatus.VERIFYING, clear_pause=True)
                    elif member.state == MemberLogicalState.WAITING:
                        self._update_worker_snapshot(wid, status=WorkerStatus.WAITING, clear_pause=True)
                    else:
                        self._update_worker_snapshot(wid, status=WorkerStatus.RUNNING, clear_pause=True)

            already_finalized_on_resume = (
                isinstance(self._board, FreeCollabBoardService) and self._board.is_finalized()
            )
            all_isolated_on_resume = False
            if already_finalized_on_resume and not self._multi_step_chain_mode:
                assert isinstance(self._board, FreeCollabBoardService)
                reconcile = self._board.reconcile_on_resume(
                    self.worker_ids,
                    actual_trunk_version=_get_runtime_trunk_version(),
                    expected_step_index=self.config.step_index,
                )
                if reconcile.get("warnings"):
                    rec_warns = [
                        IntegrityWarning(
                            code=str(w["code"]),
                            message=str(w["message"]),
                            expected=str(w.get("expected", "")),
                            actual=str(w.get("actual", "")),
                        )
                        for w in reconcile["warnings"]
                    ]
                    _emit_warnings(rec_warns)
                    self._merge_warnings(rec_warns)
                bs_existing = self._board.summary()
                _freeze_runtime_trunk("board_finalized", bs_existing.finalized_trunk_version or "")
                self._run_start_mono = time.monotonic()
                worker_threads: dict[str, threading.Thread] = {}
                stop_triggered_at: float | None = None
                containers_stopped_for_teardown = True
                shutdown_grace_sec = max(1.0, float(self.config.shutdown_grace_sec))
            else:
                self._runtime.prepare(self.worker_ids)
                self._merge_warnings(getattr(self._runtime, "policy_warnings", ()))
                if isinstance(self._board, FreeCollabBoardService):
                    if self.config.resume or already_finalized_on_resume:
                        reconcile = self._board.reconcile_on_resume(
                            self.worker_ids,
                            actual_trunk_version=_get_runtime_trunk_version(),
                            expected_step_index=self.config.step_index,
                        )
                        if reconcile.get("warnings"):
                            rec_warns = [
                                IntegrityWarning(
                                    code=str(w["code"]),
                                    message=str(w["message"]),
                                    expected=str(w.get("expected", "")),
                                    actual=str(w.get("actual", "")),
                                )
                                for w in reconcile["warnings"]
                            ]
                            _emit_warnings(rec_warns)
                            self._merge_warnings(rec_warns)
                        _sync_free_member_snapshots()
                        all_isolated_on_resume = bool(reconcile.get("all_isolated"))
                    if already_finalized_on_resume:
                        bs_existing = self._board.summary()
                        _freeze_runtime_trunk("board_finalized", bs_existing.finalized_trunk_version or "")
                    with contextlib.suppress(Exception):
                        # Populate initial trunk version metadata once runtime is prepared.
                        self._board.status_snapshot(worker_id=None, notes_limit=0, record_call=False)
                elif self.config.resume and all(self._worker_isolated_events[w].is_set() for w in self.worker_ids):
                    all_isolated_on_resume = True

            if self._multi_step_chain_mode:
                (
                    step_results_out,
                    multi_step_summary_out,
                    verification,
                    run_status,
                    pause_reason,
                    ended_at,
                    agent_wall_clock_ms,
                ) = self._run_multi_step_chain(
                    already_finalized_on_resume=already_finalized_on_resume,
                    all_isolated_on_resume=all_isolated_on_resume,
                    freeze_runtime_trunk=_freeze_runtime_trunk,
                )
                final_state, summary, summary_path = self._finalize_and_persist_run_outcome(
                    board_db_path=board_db_path,
                    run_status=run_status,
                    pause_reason=pause_reason,
                    ended_at=ended_at,
                    agent_wall_clock_ms=agent_wall_clock_ms,
                    verification=verification,
                    multi_step_summary=multi_step_summary_out,
                )
                return RunResult(
                    run_dir=self.run_dir,
                    run_state=final_state,
                    summary=summary,
                    summary_path=summary_path,
                    verification=verification,
                    warnings=final_state.warnings,
                    step_results=tuple(step_results_out),
                    multi_step_summary=multi_step_summary_out,
                )

            if (not already_finalized_on_resume) and all_isolated_on_resume:
                _freeze_runtime_trunk("worker_isolated")
                self._stop_reason = PauseReason.WORKER_ISOLATED
                self._stop_event.set()
                self._run_start_mono = time.monotonic()
                worker_threads = {}
                stop_triggered_at = None
                containers_stopped_for_teardown = True
                shutdown_grace_sec = max(1.0, float(self.config.shutdown_grace_sec))
            elif not already_finalized_on_resume:
                for wid in self.worker_ids:
                    if self._worker_isolated_events[wid].is_set():
                        continue
                    handle = self._runtime.start_worker(wid)
                    self._handles[wid] = handle
                    self._update_worker_snapshot(wid, container_name=handle.container_name)

                if self.config.on_workers_ready is not None:
                    self.config.on_workers_ready(dict(self._handles))

                self._active_freeze_trunk_fn = _freeze_runtime_trunk
                single_step_timeout_res = resolve_step_agent_timeout(
                    self.spec, step=self._pinned_single_step
                )
                single_step_idx = int(
                    self._pinned_single_step.index
                    if self._pinned_single_step is not None
                    else (self.config.step_index or self._resumed_step_index or 1)
                )
                single_step_name = str(
                    self._pinned_single_step.name
                    if self._pinned_single_step is not None
                    else (self.config.step_name or self._resumed_step_name or self.spec.slug)
                )
                single_budget = StepBudgetTracker(
                    step_index=single_step_idx,
                    step_name=single_step_name,
                    step_timeout_sec=single_step_timeout_res.timeout_sec,
                    timeout_source=single_step_timeout_res.source,
                    segment_wall_timeout_sec=float(self.config.wall_timeout_sec),
                    chain_state=None,
                    segment_id=f"seg-{self._resume_count + 1}-{uuid.uuid4().hex[:8]}",
                    clock=self._clock,
                    utc_now_fn=self._utc_now_fn,
                )
                if self.config.resume and self._accumulated_wall_ms > 0:
                    single_budget._base_consumed_ms = int(self._accumulated_wall_ms)
                    single_budget._budget_doc["consumed_ms"] = int(self._accumulated_wall_ms)
                single_arbiter = StepClosureArbiter(
                    step_index=single_step_idx,
                    step_name=single_step_name,
                )
                self._active_budget = single_budget
                self._active_arbiter = single_arbiter
                single_budget.begin_segment()

                self._run_start_mono = float(self._clock())
                self._segment_start_mono = self._run_start_mono
                self._wall_clock_paused = False
                eff_single_deadline = single_budget.effective_deadline_mono()
                wall_deadline = (
                    eff_single_deadline
                    if eff_single_deadline is not None
                    else (self._run_start_mono + float(self.config.wall_timeout_sec))
                )
                with self._lock:
                    for wid, handle in self._handles.items():
                        if self._worker_isolated_events[wid].is_set():
                            continue
                        cfg_fn = getattr(handle.workspace, "configure_cancellation", None)
                        if callable(cfg_fn):
                            cfg_kwargs: dict[str, Any] = {
                                "cancel_event": self._worker_cancel_events[wid],
                                "wall_deadline": wall_deadline,
                            }
                            if _callable_accepts_kwarg(cfg_fn, "clock"):
                                cfg_kwargs["clock"] = self._clock
                            cfg_fn(**cfg_kwargs)
                self._persist_state(status=RunStatus.RUNNING)

                # 4. Launch N worker threads + supervise via host watchdog loop.
                worker_threads = {}
                for idx, wid in enumerate(self.worker_ids, start=1):
                    t = threading.Thread(
                        target=self._run_worker,
                        args=(idx, wid, wall_deadline),
                        name=f"pf-worker-{wid}",
                        daemon=True,
                    )
                    worker_threads[wid] = t
                    t.start()

                supports_on_progress = _callable_accepts_kwarg(run_session, "on_progress")
                shutdown_grace_sec = max(1.0, float(self.config.shutdown_grace_sec))
                coop_grace_sec = min(4.0, max(0.25, shutdown_grace_sec * 0.25))
                stop_triggered_at = None
                signal_stop_propagated = False
                containers_stopped_for_teardown = False
                last_state_flush = float(self._clock())

                while any(t.is_alive() for t in worker_threads.values()):
                    now = float(self._clock())
                    if self._signal_stop_requested and not signal_stop_propagated:
                        signal_stop_propagated = True
                        self._trigger_team_stop(PauseReason.OPERATOR_STOP, summary="Received termination signal")
                    single_exp = single_budget.check_deadline(now_mono=now)
                    if single_exp == BudgetExpiryKind.STEP_TIMEOUT and not self._stop_event.is_set():
                        self._trigger_step_timeout(summary="Official step agent timeout reached")
                    elif (single_exp == BudgetExpiryKind.SEGMENT_WALL_TIMEOUT or now >= wall_deadline) and not self._stop_event.is_set():
                        self._trigger_team_stop(PauseReason.WALL_TIMEOUT, summary="Wall-clock timeout reached")
                    if self._is_global_token_fuse_tripped() and not self._stop_event.is_set():
                        self._trigger_team_stop(PauseReason.TOKEN_FUSE, summary="Global token fuse reached")

                    # Proactively detect externally killed worker containers (skip once stopping!).
                    if not self._is_stopping():
                        with self._lock:
                            active_handles = list(self._handles.items())
                        for wid, handle in active_handles:
                            if self._is_stopping():
                                break
                            if (
                                not self._worker_isolated_events[wid].is_set()
                                and not self._is_worker_container_alive(wid, handle)
                                and not self._is_stopping()
                            ):
                                self._isolate_worker(wid, reason_detail="container_killed_detected_by_watchdog")
                        if isinstance(self._board, FreeCollabBoardService):
                            if not self._board.is_finalized():
                                # Dead-thread safety net: never leave a dead thread marked WORKING/VERIFYING.
                                for wid, wthread in worker_threads.items():
                                    if (
                                        not wthread.is_alive()
                                        and not self._worker_isolated_events[wid].is_set()
                                        and not self._is_stopping()
                                    ):
                                        cur_m = self._board.get_member(wid)
                                        if cur_m is not None and cur_m.state != MemberLogicalState.ISOLATED:
                                            self._isolate_worker(wid, reason_detail="watchdog_worker_thread_exited")
                                # All-waiting deadlock safety net (host watchdog + board condition double-check).
                                with self._lock:
                                    alive_avail = [
                                        w
                                        for w in self.worker_ids
                                        if self._is_worker_healthy_locked(w)
                                        and w in worker_threads
                                        and worker_threads[w].is_alive()
                                    ]
                                    all_avail_parked = bool(alive_avail) and all(
                                        w in self._parked_in_wakeup for w in alive_avail
                                    )
                                if all_avail_parked:
                                    with contextlib.suppress(Exception):
                                        brk = self._board.check_and_break_all_waiting()
                                        if brk.get("deadlock_exceeded"):
                                            self._trigger_all_waiting_deadlock_hold(
                                                nudges=int(brk.get("all_waiting_nudges") or 0)
                                            )
                        else:
                            self._maybe_enqueue_hold_reminders(now)
                            # Watchdog deadlock safety net: never allow a dead worker thread to hold an
                            # `in_progress` task, and ensure `[INTEGRATION]` unlocks if all tasks closed.
                            if self.config.max_idle_completions > 0 and not self._board.is_finalized():
                                with contextlib.suppress(Exception):
                                    for in_prog in self._board.list_tasks(status=BoardTaskStatus.IN_PROGRESS):
                                        holder = in_prog.claimed_by
                                        if holder is None:
                                            self._board.release_unowned_in_progress_tasks(
                                                valid_workers=self.worker_ids,
                                                reason="watchdog_unowned_task",
                                            )
                                            break
                                        holder_thread = worker_threads.get(holder)
                                        if holder_thread is None or not holder_thread.is_alive():
                                            released = self._board.release_worker_tasks(
                                                holder,
                                                reason="watchdog_dead_holder",
                                            )
                                            if released:
                                                warn = IntegrityWarning(
                                                    code="watchdog_dead_holder_released",
                                                    message=(
                                                        f"Watchdog detected dead worker '{holder}' holding "
                                                        f"{released}; released back to open to prevent deadlock."
                                                    ),
                                                    expected="alive_worker_thread",
                                                    actual=f"dead_holder:{holder}",
                                                )
                                                _emit_warnings([warn])
                                                self._merge_warnings([warn])
                                with self._lock:
                                    alive_healthy = [
                                        w
                                        for w in self.worker_ids
                                        if self._is_worker_healthy_locked(w)
                                        and w in worker_threads
                                        and worker_threads[w].is_alive()
                                    ]
                                    all_idle_parked = (
                                        bool(alive_healthy)
                                        and all(w in self._idle_parked_workers for w in alive_healthy)
                                        and not self._hold_waiting_workers
                                    )
                                if all_idle_parked:
                                    with contextlib.suppress(Exception):
                                        unlocked = self._board.ensure_integration_unlocked(triggered_by_worker="host")
                                        if unlocked is not None:
                                            logger.warning(
                                                "Watchdog repaired missing [INTEGRATION] unlock (%s) while all workers were parked.",
                                                unlocked.id,
                                            )

                    if now - last_state_flush >= 1.0:
                        if not supports_on_progress:
                            self._refresh_worker_snapshots_from_db()
                            if self._is_global_token_fuse_tripped() and not self._stop_event.is_set():
                                self._trigger_team_stop(PauseReason.TOKEN_FUSE, summary="Global token fuse reached")
                        self._persist_state(status=RunStatus.RUNNING)
                        last_state_flush = now

                    if self._stop_event.is_set():
                        real_now = time.monotonic()
                        if stop_triggered_at is None:
                            stop_triggered_at = real_now
                        elapsed_stop = real_now - stop_triggered_at
                        if elapsed_stop >= min(1.0, coop_grace_sec):
                            self._set_all_worker_cancel_events()
                        if (not containers_stopped_for_teardown) and elapsed_stop >= coop_grace_sec:
                            alive_wids = [wid for wid, t in worker_threads.items() if t.is_alive()]
                            if alive_wids:
                                self._teardown_started.set()
                                containers_stopped_for_teardown = True
                                self._set_all_worker_cancel_events()
                                if callable(getattr(self._runtime, "stop_worker_containers", None)):
                                    with contextlib.suppress(Exception):
                                        self._runtime.stop_worker_containers(alive_wids)
                        if elapsed_stop >= shutdown_grace_sec:
                            alive_names = [t.name for t in worker_threads.values() if t.is_alive()]
                            logger.warning(
                                "Graceful shutdown budget (%.1fs) elapsed with worker thread(s) still active: %s; proceeding to checkpoint & teardown.",
                                shutdown_grace_sec,
                                alive_names,
                            )
                            break

                    time.sleep(self.config.watchdog_interval_sec)

            # If any threads are still alive when exiting watchdog, force-stop only their containers
            # (leaving FUSE mounts & Stores intact) so threads finish cleanly before join().
            alive_wids = [wid for wid, t in worker_threads.items() if t.is_alive()]
            if alive_wids and not containers_stopped_for_teardown:
                self._teardown_started.set()
                containers_stopped_for_teardown = True
                self._set_all_worker_cancel_events()
                if callable(getattr(self._runtime, "stop_worker_containers", None)):
                    with contextlib.suppress(Exception):
                        self._runtime.stop_worker_containers(alive_wids)

            join_deadline = (
                (stop_triggered_at + shutdown_grace_sec + 1.0)
                if stop_triggered_at is not None
                else (time.monotonic() + min(30.0, shutdown_grace_sec))
            )
            for t in worker_threads.values():
                rem_join = max(0.1, join_deadline - time.monotonic())
                t.join(timeout=rem_join)

            if self._active_budget is not None:
                stop_r = (
                    "finalized"
                    if self._board.is_finalized()
                    else str(self._stop_reason or PauseReason.OPERATOR_STOP)
                )
                delta_s_ms, _ = self._active_budget.settle_segment(stop_reason=stop_r)
                self._accumulated_wall_ms += delta_s_ms
                self._wall_clock_paused = True
                self._active_budget = None
                self._active_arbiter = None

            # 5. Hard quiescence barrier: freeze trunk, close board RPC, and idempotently close runtime
            # (stopping RPC servers + draining in-flight connections, force-removing all worker containers,
            # unmounting FUSE, closing stores) unconditionally for ALL terminal states BEFORE status
            # finalization, WAL checkpoint, trunk export, verification, or summary metrics.
            freeze_reason = (
                "board_finalized"
                if self._board.is_finalized()
                else (str(self._stop_reason) if self._stop_reason is not None else "run_teardown")
            )
            if callable(getattr(self._runtime, "freeze_trunk", None)):
                with contextlib.suppress(Exception):
                    self._runtime.freeze_trunk(freeze_reason)
            if self._board_rpc is not None:
                with contextlib.suppress(Exception):
                    self._board_rpc.close()
                self._board_rpc = None
            with contextlib.suppress(Exception):
                self._runtime.close()
            if self._cli_recorder is not None:
                with contextlib.suppress(Exception):
                    self._cli_recorder.close(reason=freeze_reason)
                self._merge_warnings(self._cli_recorder.integrity_warnings())

            # 6. Determine terminal/paused RunStatus and normalize worker snapshots (never leave "running").
            # Capture `agent_wall_clock_ms` right alongside `ended_at` BEFORE Harbor verifier runs
            # so active wall clock excludes verifier time (recorded separately in `verification.duration_ms`).
            ended_at = utc_now_iso()
            agent_wall_clock_ms = self._current_wall_ms()
            if self._board.is_finalized():
                run_status = RunStatus.COMPLETED
                pause_reason = None
            elif self._stop_reason == PauseReason.STEP_TIMEOUT or self._step_timeout_event.is_set():
                run_status = RunStatus.CAP_REACHED
                pause_reason = PauseReason.STEP_TIMEOUT
            elif self._stop_reason == PauseReason.WALL_TIMEOUT:
                run_status = RunStatus.CAP_REACHED
                pause_reason = PauseReason.WALL_TIMEOUT
            elif self._stop_reason in (PauseReason.USAGE_LIMIT, PauseReason.ALL_WAITING_DEADLOCK):
                run_status = RunStatus.HOLD
                pause_reason = self._stop_reason
            elif self._stop_reason == PauseReason.CONFIGURATION:
                run_status = RunStatus.FAILED
                pause_reason = PauseReason.CONFIGURATION
            elif self._stop_reason in (PauseReason.TOKEN_FUSE, PauseReason.OPERATOR_STOP):
                run_status = RunStatus.PAUSED
                pause_reason = self._stop_reason
            elif all(
                self._worker_snapshots[w].status in (WorkerStatus.ISOLATED, WorkerStatus.FAILED)
                for w in self.worker_ids
            ):
                run_status = RunStatus.FAILED
                pause_reason = PauseReason.WORKER_ISOLATED
            else:
                run_status = RunStatus.PAUSED
                pause_reason = self._stop_reason

            for wid in self.worker_ids:
                with self._lock:
                    snap = self._worker_snapshots.get(wid)
                if snap is None or snap.status in (WorkerStatus.ISOLATED, WorkerStatus.FAILED):
                    continue
                if self._board.is_finalized():
                    if snap.status != WorkerStatus.DONE or snap.pause_reason is not None:
                        self._update_worker_snapshot(wid, status=WorkerStatus.DONE, clear_pause=True)
                elif self._stop_reason in (PauseReason.USAGE_LIMIT, PauseReason.ALL_WAITING_DEADLOCK):
                    if snap.status != WorkerStatus.HOLD or snap.pause_reason != self._stop_reason:
                        self._update_worker_snapshot(
                            wid,
                            status=WorkerStatus.HOLD,
                            pause_reason=self._stop_reason,
                        )
                elif run_status in (RunStatus.PAUSED, RunStatus.CAP_REACHED) or snap.status in (
                    WorkerStatus.RUNNING,
                    WorkerStatus.VERIFYING,
                ):
                    self._update_worker_snapshot(
                        wid,
                        status=WorkerStatus.PAUSED,
                        pause_reason=self._stop_reason or pause_reason,
                    )
                elif self._stop_reason is not None and snap.pause_reason is None:
                    self._update_worker_snapshot(wid, pause_reason=self._stop_reason)

            # 7. ONLY AFTER hard quiescence barrier: checkpoint DBs -> same-version export &
            # manifest verification -> verifier -> close board & WAL checkpoint -> summary & run_state.
            self._runtime.checkpoint_state()
            if self.config.arm == Arm.PF:
                _checkpoint_sqlite_wal(self.run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
            for wid in self.worker_ids:
                _checkpoint_sqlite_wal(self.run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME)

            if (not self.config.skip_verifier) and run_status in (RunStatus.COMPLETED, RunStatus.CAP_REACHED):
                verifier_root = self.run_dir / VERIFIER_DIRNAME
                trunk_export_dir = verifier_root / "trunk-export"

                if isinstance(self._board, FreeCollabBoardService) and run_status == RunStatus.COMPLETED:
                    bs_fin = self._board.summary()
                    fin_ep = (
                        self._board.get_acceptance_epoch(bs_fin.finalized_epoch)
                        if bs_fin.finalized_epoch > 0
                        else None
                    )
                    resolved_step_idx = int(
                        fin_ep.step_index if fin_ep is not None else (bs_fin.step_index or self.config.step_index or 1)
                    )
                    active_step_name = self._resolve_active_step_name(
                        board_step_name=bs_fin.step_name,
                        step_index=resolved_step_idx,
                    )
                    expected_ver = (
                        (fin_ep.bound_trunk_version if fin_ep is not None else "")
                        or bs_fin.finalized_trunk_version
                        or ""
                    )
                    review_digest = fin_ep.review_manifest_digest if fin_ep is not None else ""
                    host_review_dir_s: Path | None = None
                    if fin_ep is not None and callable(getattr(self._runtime, "host_review_dir_for_epoch", None)):
                        cand_r = self._runtime.host_review_dir_for_epoch(fin_ep.epoch)
                        if isinstance(cand_r, Path) and cand_r.is_dir():
                            host_review_dir_s = cand_r

                    def _s_export_fn(dst_ws: Path) -> None:
                        if expected_ver and _callable_accepts_kwarg(self._runtime.export_trunk, "expected_version"):
                            self._runtime.export_trunk(dst_ws, expected_version=expected_ver)
                        else:
                            self._runtime.export_trunk(dst_ws)

                    def _s_rebuild_fn(dst_ws: Path) -> tuple[str, str] | None:
                        if not expected_ver:
                            return None
                        mat_fn = getattr(self._runtime, "materialize_version", None)
                        if not callable(mat_fn):
                            return None
                        mat_fn(expected_ver, dst_ws)
                        return ("git_commit" if self.config.arm == Arm.GIT else "pf_publication", expected_ver)

                    def _s_verify_fn(iso_ws: Path, attempt_logs: Path) -> VerificationResult | None:
                        return self._call_verify_workspace(
                            iso_ws,
                            log_dir=attempt_logs,
                            step_name=active_step_name,
                        )

                    def _on_s_lc(lc_state: str, lc_fields: dict[str, Any]) -> None:
                        if fin_ep is not None and lc_state in ("exporting", "exported", "verified", "manifest_mismatch"):
                            self._board.record_export_state(
                                fin_ep.epoch,
                                export_state=lc_state,
                                export_manifest_digest=str(lc_fields.get("export_manifest_digest") or ""),
                            )

                    s_ver_id = compute_verifier_identity(
                        self.spec,
                        step_name=active_step_name,
                        adapter=self.adapter,
                        verifier_allow_internet=bool(self._network.verifier_allow_internet),
                        network_policy=self._network.network_policy,
                    )
                    s_outcome = resolve_or_verify_step_submission(
                        step_root=verifier_root,
                        verifier_root=verifier_root,
                        compat_workspace_path=trunk_export_dir,
                        run_id=self.config.run_id,
                        task_slug=self.spec.slug,
                        step_index=resolved_step_idx,
                        step_name=active_step_name or "single",
                        submission_type=resolve_submission_type(
                            cap_reached=False,
                            step_timeout_reached=bool(self._step_timeout_event.is_set()),
                            is_finalized=True,
                        ),
                        verifier_identity=s_ver_id,
                        export_fn=_s_export_fn,
                        verify_fn=_s_verify_fn,
                        rebuild_source_fn=_s_rebuild_fn,
                        allow_saved_reuse=bool(
                            fin_ep is not None and fin_ep.export_state in ("exported", "verified")
                        ),
                        skip_verifier=False,
                        saved_lifecycle=(fin_ep.export_state if fin_ep is not None else ""),
                        saved_export_digest=(fin_ep.export_manifest_digest if fin_ep is not None else ""),
                        require_trunk_binding=True,
                        bound_trunk_version=expected_ver or None,
                        acceptance_epoch=(fin_ep.epoch if fin_ep is not None else None),
                        finalized_by=(fin_ep.verifier_id if fin_ep is not None else (bs_fin.finalized_by or None)),
                        review_manifest_digest=review_digest,
                        host_review_dir=host_review_dir_s,
                        closure_reason=str(StepClosureKind.FINALIZED),
                        cap_reached=False,
                        step_timeout_reached=bool(self._step_timeout_event.is_set()),
                        on_lifecycle=_on_s_lc,
                        emit_step_name_in_verification_json=(active_step_name is not None),
                    )
                    if s_outcome.warnings:
                        _emit_warnings(list(s_outcome.warnings))
                        self._merge_warnings(s_outcome.warnings)
                    if s_outcome.manifest_mismatch:
                        run_status = RunStatus.FAILED
                        pause_reason = PauseReason.WORKSPACE_ERROR
                        verification = None
                    else:
                        verification = s_outcome.verification
                else:
                    active_step_name = self._resolve_active_step_name()
                    is_cap_s = run_status == RunStatus.CAP_REACHED
                    is_to_s = bool(self._step_timeout_event.is_set())
                    cur_tv = (
                        str(self._runtime.current_trunk_version() or "")
                        if callable(getattr(self._runtime, "current_trunk_version", None))
                        else ""
                    )

                    def _nf_export_fn(dst_ws: Path) -> None:
                        self._runtime.export_trunk(dst_ws)

                    def _nf_verify_fn(iso_ws: Path, attempt_logs: Path) -> VerificationResult | None:
                        return self._call_verify_workspace(
                            iso_ws,
                            log_dir=attempt_logs,
                            step_name=active_step_name,
                        )

                    nf_ver_id = compute_verifier_identity(
                        self.spec,
                        step_name=active_step_name,
                        adapter=self.adapter,
                        verifier_allow_internet=bool(self._network.verifier_allow_internet),
                        network_policy=self._network.network_policy,
                    )
                    nf_outcome = resolve_or_verify_step_submission(
                        step_root=verifier_root,
                        verifier_root=verifier_root,
                        compat_workspace_path=trunk_export_dir,
                        run_id=self.config.run_id,
                        task_slug=self.spec.slug,
                        step_index=int(self.config.step_index or 1),
                        step_name=active_step_name or "single",
                        submission_type=resolve_submission_type(
                            cap_reached=is_cap_s,
                            step_timeout_reached=is_to_s,
                            is_finalized=(not is_cap_s and not is_to_s),
                        ),
                        verifier_identity=nf_ver_id,
                        export_fn=_nf_export_fn,
                        verify_fn=_nf_verify_fn,
                        allow_saved_reuse=False,
                        skip_verifier=False,
                        require_trunk_binding=True,
                        bound_trunk_version=cur_tv or None,
                        acceptance_epoch=None,
                        closure_reason=str(
                            PauseReason.WALL_TIMEOUT
                            if is_cap_s
                            else (PauseReason.STEP_TIMEOUT if is_to_s else run_status)
                        ),
                        cap_reached=is_cap_s,
                        step_timeout_reached=is_to_s,
                        emit_step_name_in_verification_json=(active_step_name is not None),
                    )
                    if nf_outcome.warnings:
                        _emit_warnings(list(nf_outcome.warnings))
                        self._merge_warnings(nf_outcome.warnings)
                    verification = nf_outcome.verification

            final_state, summary, summary_path = self._finalize_and_persist_run_outcome(
                board_db_path=board_db_path,
                run_status=run_status,
                pause_reason=pause_reason,
                ended_at=ended_at,
                agent_wall_clock_ms=agent_wall_clock_ms,
                verification=verification,
                multi_step_summary=multi_step_summary_out,
            )
        except BaseException:
            fatal_error = True
            raise
        finally:
            # 8. Fallback idempotent teardown (for early exceptions) and final WAL checkpoint.
            if in_main:
                if prev_int is not None:
                    signal.signal(signal.SIGINT, prev_int)
                if prev_term is not None:
                    signal.signal(signal.SIGTERM, prev_term)
            if self._runtime is not None:
                if callable(getattr(self._runtime, "freeze_trunk", None)):
                    with contextlib.suppress(Exception):
                        self._runtime.freeze_trunk("run_finally")
                with contextlib.suppress(Exception):
                    self._runtime.close()
            if self._board_rpc is not None:
                with contextlib.suppress(Exception):
                    self._board_rpc.close()
                self._board_rpc = None
            if self._cli_recorder is not None:
                with contextlib.suppress(Exception):
                    self._cli_recorder.close()
            if self._board is not None:
                with contextlib.suppress(Exception):
                    self._board.close()
                self._board = None
            _checkpoint_sqlite_wal(board_db_path)
            if self.config.arm == Arm.PF:
                _checkpoint_sqlite_wal(self.run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
            for wid in self.worker_ids:
                _checkpoint_sqlite_wal(self.run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME)
            if fatal_error and final_state is None:
                with contextlib.suppress(Exception):
                    self._persist_state(
                        status=RunStatus.FAILED,
                        pause_reason=self._stop_reason or PauseReason.WORKSPACE_ERROR,
                        ended_at=utc_now_iso(),
                    )

        assert final_state is not None
        assert summary is not None
        assert summary_path is not None
        return RunResult(
            run_dir=self.run_dir,
            run_state=final_state,
            summary=summary,
            summary_path=summary_path,
            verification=verification,
            warnings=final_state.warnings,
            step_results=tuple(step_results_out),
            multi_step_summary=multi_step_summary_out,
        )


def load_saved_run_metadata(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Best-effort loader for `run_config.json` and `run_state.json` (never raises on corruption)."""
    cfg_data: dict[str, Any] = {}
    state_data: dict[str, Any] = {}
    cfg_path = run_dir / RUN_CONFIG_FILENAME
    state_path = run_dir / RUN_STATE_FILENAME
    if cfg_path.is_file():
        with contextlib.suppress(Exception):
            parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                cfg_data = parsed
    if state_path.is_file():
        with contextlib.suppress(Exception):
            parsed = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                state_data = parsed
    return cfg_data, state_data


def default_run_id(arm: Arm, *, prefix: str = "TB4-R1-3.3") -> str:
    arm_tag = "PF" if arm == Arm.PF else "Git"
    return f"{prefix}-{arm_tag}-{uuid.uuid4().hex[:6]}"


def run_multi_worker(config: RunConfig, *, adapter: HarborAdapter | None = None) -> RunResult:
    """Convenience entrypoint creating and executing a `MultiWorkerOrchestrator`."""
    return MultiWorkerOrchestrator(config, adapter=adapter).run()


__all__ = [
    "DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC",
    "DEFAULT_COLD_START_PLANNING_MAX_TURNS",
    "DEFAULT_COLD_START_SETTLE_SEC",
    "DEFAULT_COLD_START_STALL_TIMEOUT_SEC",
    "DEFAULT_HOLD_REMINDER_AGE_SEC",
    "DEFAULT_HOLD_REMINDER_COOLDOWN_SEC",
    "DEFAULT_MAX_MIDRUN_IDLE_PROBES",
    "DEFAULT_MIDRUN_IDLE_WAKE_SEC",
    "DEFAULT_OFFBOARD_BASH_THRESHOLD",
    "DEFAULT_OFFBOARD_REMINDER_COOLDOWN_SEC",
    "DEFAULT_SHUTDOWN_GRACE_SEC",
    "DEFAULT_TASKS_ROOT",
    "FROZEN_ORCHESTRATION_CONSTANTS",
    "RUN_CONFIG_FILENAME",
    "MultiWorkerOrchestrator",
    "RepoMetadata",
    "RunConfig",
    "RunResult",
    "collect_repo_metadata",
    "current_git_commit_short",
    "current_git_dirty",
    "default_run_id",
    "load_saved_run_metadata",
    "resolve_task_dir",
    "run_multi_worker",
]
