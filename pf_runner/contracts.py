"""Cross-module runner, coordination board, monitoring, and metrics contracts.

This module defines the persisted run layout, status enums, operator-sovereignty
warning records, decentralized board actions, and the 5-group symmetric evaluation
metrics schema (`summary.json`).

Any modification to persisted filenames, enums, Docker labels, or systemd prefixes
here MUST be synchronized with `~/codes/swe-milestone-watch/contracts.py`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pf_core.contracts import PassiveNoticeKind, validate_identifier, validate_sha256

logger = logging.getLogger(__name__)
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Schema versions & on-disk run layout constants
# ---------------------------------------------------------------------------

RUN_STATE_SCHEMA_VERSION = "pf.run_state.v1"
RUN_CONFIG_SCHEMA_VERSION = "pf.run_config.v1"
SUMMARY_SCHEMA_VERSION = "pf.summary.v1"
BOARD_SCHEMA_VERSION = "pf.board.v1"
BOARD_SCHEMA_VERSION_V2 = "pf.board.v2"
BOARD_PROTOCOL_ENV = "PF_BOARD_PROTOCOL"
RECOVERY_TAX_SCHEMA_VERSION = "pf.recovery_tax.v1"

RUN_STATE_FILENAME = "run_state.json"
RUN_CONFIG_FILENAME = "run_config.json"
SUMMARY_FILENAME = "summary.json"
RECOVERY_TAX_FILENAME = "recovery_tax.json"
BOARD_DB_FILENAME = "board.sqlite3"
PF_STATE_DIRNAME = "pf-state"
WORKERS_DIRNAME = "workers"
SESSION_DB_FILENAME = "session.sqlite3"
VERIFIER_DIRNAME = "verifier"
CHECKPOINTS_DIRNAME = "checkpoints"

RUN_CONFIG_WP6_FIELDS: tuple[str, ...] = (
    "mode",
    "run_id",
    "task_slug",
    "task_dir",
    "arm",
    "workers_count",
    "model",
    "provider",
    "reasoning_effort",
    "reasoning_summary",
    "compact_threshold_tokens",
    "compact_tail_tokens",
    "wall_timeout_sec",
    "max_total_tokens",
    "allow_internet",
    "host_user_fallback",
    "checkpoint_dir",
    "fork_at_turns",
    "fork_at_tokens",
    "repo_root",
    "git_commit_short",
    "git_dirty",
)

# Runtime process / container / systemd conventions (monitored by swe-watch)
SYSTEMD_UNIT_PREFIX = "tb4-r1-"
SYSTEMD_UNIT_PREFIXES: tuple[str, ...] = ("tb4-r1-", "tb4-r2-", "tb4-r3-")
DOCKER_LABEL_RUN_ID = "org.provenancefs.run-id"
DOCKER_LABEL_ARM = "org.provenancefs.arm"
DOCKER_LABEL_WORKER_ID = "org.provenancefs.worker-id"
DOCKER_LABEL_SESSION_ID = "org.provenancefs.session-id"

# Operational defaults (Section 5 & 6 of TB4 Round 1 Plan)
DEFAULT_WALL_TIMEOUT_SEC = 3600
DEFAULT_MAX_TOTAL_TOKENS = 300_000_000
DEFAULT_COMPACT_TAIL_TOKENS = 16_000
DEFAULT_BOARD_NOTE_MAX_CHARS = 1200
DEFAULT_MAX_ALL_WAITING_NUDGES = 3
INTEGRATION_TASK_TAG = "[INTEGRATION]"

STANDARD_RUN_ID_RE = re.compile(
    r"^TB4-R[1-9][0-9]*-[0-9]+\.[0-9]+[a-z]?-(?:[a-z0-9]+(?:-[a-z0-9]+)*-)?(?:(?:Git|PF|Prefix)-)?[0-9]{3}$"
)

# Required SQLite tables for read-only monitor schema_drift verification.
RUNNER_REQUIRED_TABLES: dict[str, dict[str, frozenset[str]]] = {
    "board": {
        "tasks": frozenset({"id", "title", "status", "claimed_by", "created_at", "updated_at"}),
        "events": frozenset({"id", "ts", "worker_id", "action", "task_id"}),
    },
    "board_v2": {
        "meta": frozenset({"key", "value"}),
        "members": frozenset({"worker_id", "state", "wait_since_seq", "last_acked_seq", "updated_at"}),
        "notes": frozenset({"id", "event_seq", "ts", "worker_id", "step_index", "body"}),
        "events": frozenset({"id", "ts", "step_index", "worker_id", "action"}),
    },
    "session": {
        "attempts": frozenset({"id", "logical_id", "started", "status", "charge_for_fuse"}),
        "events": frozenset({"id", "kind", "detail"}),
        "receipts": frozenset({"id", "logical_id", "name", "result"}),
        "checkpoint": frozenset({"id", "state"}),
    },
}


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Arm(StrEnum):
    """Symmetric evaluation arm."""

    GIT = "git"
    PF = "pf"


class RunMode(StrEnum):
    """Execution mode covering free-collab, legacy Track A, single-agent, and Track B fork interfaces."""

    FREE_COLLAB = "free-collab"
    TRACK_A = "track-a"
    SINGLE = "single"
    SILENT_PREFIX = "silent-prefix"
    RESUME_FORK = "resume-fork"


class BoardProtocol(StrEnum):
    """Coordination board protocol version persisted in `board.sqlite3` and run metadata."""

    FREE_COLLAB = "free-collab"
    CLAIM_BOARD = "claim-board"


class RunStatus(StrEnum):
    """Top-level run lifecycle status persisted in `run_state.json`."""

    INITIALIZING = "initializing"
    RUNNING = "running"
    HOLD = "hold"
    CAP_REACHED = "cap_reached"
    COMPLETED = "completed"
    PAUSED = "paused"
    FAILED = "failed"


class WorkerStatus(StrEnum):
    """Per-worker lifecycle status inside a multi-worker run."""

    WAITING = "waiting"
    RUNNING = "running"
    READY = "ready"
    VERIFYING = "verifying"
    PAUSED = "paused"
    HOLD = "hold"
    ISOLATED = "isolated"
    DONE = "done"
    FAILED = "failed"


class MemberLogicalState(StrEnum):
    """Explicit collaborative member state persisted in `board.sqlite3:members.state` (`pf.board.v2`)."""

    WORKING = "working"
    WAITING = "waiting"
    READY = "ready"
    VERIFYING = "verifying"
    ISOLATED = "isolated"


class BoardGlobalPhase(StrEnum):
    """Global coordination phase persisted in `board.sqlite3:meta.global_phase` (`pf.board.v2`)."""

    RUNNING = "running"
    VERIFYING = "verifying"
    FINALIZED = "finalized"


class PauseReason(StrEnum):
    """Canonical pause/hold reasons consumed by both runner and swe-watch."""

    WALL_TIMEOUT = "wall_timeout"
    TOKEN_FUSE = "token_fuse"
    USAGE_LIMIT = "usage_limit"
    TRANSIENT = "transient"
    CONTEXT_LENGTH = "context_length"
    WORKSPACE_ERROR = "workspace_error"
    WORKER_ISOLATED = "worker_isolated"
    ALL_WAITING_DEADLOCK = "all_waiting_deadlock"
    OPERATOR_STOP = "operator_stop"
    CONFIGURATION = "configuration"


class BoardAction(StrEnum):
    """Legacy deterministic attachment-free claim-board actions (`pf.board.v1`)."""

    LIST = "list"
    POST = "post"
    CLAIM = "claim"
    DONE = "done"
    CANCEL = "cancel"
    NOTE = "note"
    RELEASE = "release"
    FINALIZE = "finalize"


class FreeBoardAction(StrEnum):
    """Free-collaboration attachment-free communication board actions (`pf.board.v2`)."""

    STATUS = "status"
    NOTE = "note"
    WAIT = "wait"
    READY = "ready"
    WAKE = "wake"
    FINALIZE = "finalize"


class BoardTaskStatus(StrEnum):
    """Task lifecycle on `board.sqlite3`."""

    OPEN = "open"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    CANCELLED = "cancelled"


# ---------------------------------------------------------------------------
# Helpers & Operator Sovereignty warnings (warn-only, never hard-block!)
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def is_standard_run_id(run_id: str) -> bool:
    """Check whether `run_id` matches the TB4-R<N> naming convention (advisory only)."""
    return bool(STANDARD_RUN_ID_RE.match(run_id))


def collect_repo_git_metadata(repo_root: Path = _DEFAULT_REPO_ROOT) -> tuple[str, bool]:
    """Return `(git_commit_short, git_dirty)` for `repo_root` with safe non-Git fallback.

    `git_commit_short` is the 7-character HEAD commit hash (or `"unknown"` if unavailable),
    and `git_dirty` is True when `git status --porcelain` reports uncommitted/untracked changes.
    """
    resolved = Path(repo_root).expanduser().resolve()
    commit_short = "unknown"
    dirty = False

    try:
        head_proc = subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            cwd=str(resolved),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if head_proc.returncode == 0:
            val = head_proc.stdout.strip()
            if val:
                commit_short = val[:7]
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(resolved),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if status_proc.returncode == 0:
            dirty = bool(status_proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass

    return commit_short, dirty


def _normalize_run_config_value(value: Any) -> Any:
    """Recursively normalize `Path` and `StrEnum` values for clean UTF-8 JSON persistence."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, StrEnum):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _normalize_run_config_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_run_config_value(v) for v in value]
    return value


def write_run_config(run_dir: Path, config: dict[str, Any]) -> Path:
    """Atomically write `<run_dir>/run_config.json` as UTF-8 JSON (indent=2).

    Preserves all caller-provided keys (including all WP-6 fields such as `mode`, `run_id`,
    `task_slug`, `task_dir`, `arm`, `workers_count`, `model`, `provider`, `reasoning_effort`,
    `reasoning_summary`, `compact_threshold_tokens`, `compact_tail_tokens`, `wall_timeout_sec`,
    `max_total_tokens`, `allow_internet`, `host_user_fallback`, `checkpoint_dir`,
    `fork_at_turns`, `fork_at_tokens`, `repo_root`, `git_commit_short`, and `git_dirty`),
    injecting `schema_version` if absent.
    """
    target_dir = Path(run_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / RUN_CONFIG_FILENAME

    payload = _normalize_run_config_value(dict(config))
    if "schema_version" not in payload or not payload["schema_version"]:
        payload["schema_version"] = RUN_CONFIG_SCHEMA_VERSION

    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path = target_dir / f".{RUN_CONFIG_FILENAME}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        tmp_path.replace(target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def load_run_config(run_dir: Path) -> dict[str, Any] | None:
    """Read and parse `<run_dir>/run_config.json`, returning `None` if missing or invalid."""
    cfg_path = Path(run_dir) / RUN_CONFIG_FILENAME
    if not cfg_path.is_file():
        return None
    try:
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Failed to load %s (%s); returning None.", cfg_path, exc)
        return None
    if not isinstance(parsed, dict):
        logger.warning("Expected JSON object in %s, got %s; returning None.", cfg_path, type(parsed).__name__)
        return None
    return parsed


@dataclass(frozen=True, slots=True)
class IntegrityWarning:
    """Structured warning recorded on drift/mismatch without ever blocking launch or resume."""

    code: str
    message: str
    expected: str | None = None
    actual: str | None = None
    recorded_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "expected": self.expected,
            "actual": self.actual,
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IntegrityWarning:
        return cls(
            code=str(data["code"]),
            message=str(data["message"]),
            expected=data.get("expected"),
            actual=data.get("actual"),
            recorded_at=str(data.get("recorded_at") or utc_now_iso()),
        )


# ---------------------------------------------------------------------------
# Run state contract (`run_state.json`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WorkerStateSnapshot:
    """Per-worker runtime state written into `run_state.json`."""

    worker_id: str
    session_id: str
    status: WorkerStatus
    container_name: str | None = None
    pause_reason: PauseReason | None = None
    active_task_id: str | None = None
    logical_state: str | None = None
    ready_trunk_version: str | None = None
    turns: int = 0
    total_tokens: int = 0
    updated_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        validate_identifier(self.worker_id, field_name="worker_id")
        validate_identifier(self.session_id, field_name="session_id")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "worker_id": self.worker_id,
            "session_id": self.session_id,
            "status": str(self.status),
            "container_name": self.container_name,
            "pause_reason": str(self.pause_reason) if self.pause_reason is not None else None,
            "active_task_id": self.active_task_id,
            "turns": self.turns,
            "total_tokens": self.total_tokens,
            "updated_at": self.updated_at,
        }
        if self.logical_state is not None:
            payload["logical_state"] = self.logical_state
        if self.ready_trunk_version is not None:
            payload["ready_trunk_version"] = self.ready_trunk_version
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkerStateSnapshot:
        raw_pause = data.get("pause_reason")
        return cls(
            worker_id=str(data["worker_id"]),
            session_id=str(data["session_id"]),
            status=WorkerStatus(data["status"]),
            container_name=data.get("container_name"),
            pause_reason=PauseReason(raw_pause) if raw_pause else None,
            active_task_id=data.get("active_task_id"),
            logical_state=data.get("logical_state"),
            ready_trunk_version=data.get("ready_trunk_version"),
            turns=int(data.get("turns", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            updated_at=str(data.get("updated_at") or utc_now_iso()),
        )


@dataclass(frozen=True, slots=True)
class RunState:
    """Top-level persisted run state consumed by `--resume` and `swe-watch`."""

    run_id: str
    task_slug: str
    arm: Arm
    mode: RunMode
    status: RunStatus
    workers_count: int
    model: str
    provider: str
    git_commit_short: str
    wall_timeout_sec: int = DEFAULT_WALL_TIMEOUT_SEC
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS
    pause_reason: PauseReason | None = None
    started_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    ended_at: str | None = None
    workers: tuple[WorkerStateSnapshot, ...] = ()
    warnings: tuple[IntegrityWarning, ...] = ()
    board_protocol: str | None = None
    board_phase: str | None = None
    verifier_id: str | None = None
    acceptance_epoch: int | None = None
    bound_trunk_version: str | None = None
    degraded: bool = False
    available_workers_count: int | None = None
    isolated_workers: tuple[str, ...] = ()
    step_index: int | None = None
    schema_version: str = RUN_STATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_identifier(self.run_id, field_name="run_id")
        validate_identifier(self.task_slug, field_name="task_slug")
        if self.workers_count < 1:
            raise ValueError(f"workers_count must be >= 1: {self.workers_count}")
        if self.wall_timeout_sec <= 0:
            raise ValueError(f"wall_timeout_sec must be > 0: {self.wall_timeout_sec}")
        if self.max_total_tokens <= 0:
            raise ValueError(f"max_total_tokens must be > 0: {self.max_total_tokens}")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "task_slug": self.task_slug,
            "arm": str(self.arm),
            "mode": str(self.mode),
            "status": str(self.status),
            "pause_reason": str(self.pause_reason) if self.pause_reason is not None else None,
            "workers_count": self.workers_count,
            "model": self.model,
            "provider": self.provider,
            "git_commit_short": self.git_commit_short,
            "wall_timeout_sec": self.wall_timeout_sec,
            "max_total_tokens": self.max_total_tokens,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "ended_at": self.ended_at,
            "workers": [w.to_dict() for w in self.workers],
            "warnings": [w.to_dict() for w in self.warnings],
        }
        if self.board_protocol is not None:
            payload["board_protocol"] = self.board_protocol
        if self.board_phase is not None:
            payload["board_phase"] = self.board_phase
        if self.verifier_id is not None:
            payload["verifier_id"] = self.verifier_id
        if self.acceptance_epoch is not None:
            payload["acceptance_epoch"] = self.acceptance_epoch
        if self.bound_trunk_version is not None:
            payload["bound_trunk_version"] = self.bound_trunk_version
        if self.degraded:
            payload["degraded"] = True
        if self.available_workers_count is not None:
            payload["available_workers_count"] = self.available_workers_count
        if self.isolated_workers:
            payload["isolated_workers"] = list(self.isolated_workers)
        if self.step_index is not None:
            payload["step_index"] = self.step_index
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunState:
        raw_pause = data.get("pause_reason")
        raw_epoch = data.get("acceptance_epoch")
        raw_avail = data.get("available_workers_count")
        raw_step = data.get("step_index")
        return cls(
            schema_version=str(data.get("schema_version", RUN_STATE_SCHEMA_VERSION)),
            run_id=str(data["run_id"]),
            task_slug=str(data["task_slug"]),
            arm=Arm(data["arm"]),
            mode=RunMode(data["mode"]),
            status=RunStatus(data["status"]),
            pause_reason=PauseReason(raw_pause) if raw_pause else None,
            workers_count=int(data["workers_count"]),
            model=str(data["model"]),
            provider=str(data["provider"]),
            git_commit_short=str(data["git_commit_short"]),
            wall_timeout_sec=int(data.get("wall_timeout_sec", DEFAULT_WALL_TIMEOUT_SEC)),
            max_total_tokens=int(data.get("max_total_tokens", DEFAULT_MAX_TOTAL_TOKENS)),
            started_at=str(data.get("started_at") or utc_now_iso()),
            updated_at=str(data.get("updated_at") or utc_now_iso()),
            ended_at=data.get("ended_at"),
            workers=tuple(WorkerStateSnapshot.from_dict(w) for w in data.get("workers", ())),
            warnings=tuple(IntegrityWarning.from_dict(w) for w in data.get("warnings", ())),
            board_protocol=data.get("board_protocol"),
            board_phase=data.get("board_phase"),
            verifier_id=data.get("verifier_id"),
            acceptance_epoch=int(raw_epoch) if raw_epoch is not None else None,
            bound_trunk_version=data.get("bound_trunk_version"),
            degraded=bool(data.get("degraded", False)),
            available_workers_count=int(raw_avail) if raw_avail is not None else None,
            isolated_workers=tuple(str(w) for w in data.get("isolated_workers", ())),
            step_index=int(raw_step) if raw_step is not None else None,
        )

    @classmethod
    def from_json(cls, raw: str) -> RunState:
        return cls.from_dict(json.loads(raw))


# ---------------------------------------------------------------------------
# 5-Group Symmetric Evaluation Metrics (`summary.json`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OutcomeMetrics:
    """Group 1: Official verifier reward and fine-grained CTRF/reward-details breakdown."""

    reward: float | None = None
    verified: bool = False
    cap_reached: bool = False
    ctrf_passed: int = 0
    ctrf_failed: int = 0
    ctrf_skipped: int = 0
    ctrf_total: int = 0
    reward_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward": self.reward,
            "verified": self.verified,
            "cap_reached": self.cap_reached,
            "ctrf_passed": self.ctrf_passed,
            "ctrf_failed": self.ctrf_failed,
            "ctrf_skipped": self.ctrf_skipped,
            "ctrf_total": self.ctrf_total,
            "reward_details": dict(self.reward_details),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OutcomeMetrics:
        raw_reward = data.get("reward")
        return cls(
            reward=float(raw_reward) if raw_reward is not None else None,
            verified=bool(data.get("verified", False)),
            cap_reached=bool(data.get("cap_reached", False)),
            ctrf_passed=int(data.get("ctrf_passed", 0)),
            ctrf_failed=int(data.get("ctrf_failed", 0)),
            ctrf_skipped=int(data.get("ctrf_skipped", 0)),
            ctrf_total=int(data.get("ctrf_total", 0)),
            reward_details=dict(data.get("reward_details") or {}),
        )


@dataclass(frozen=True, slots=True)
class CostTimingMetrics:
    """Group 2: Retained/waste tokens (including compaction), logical LLM time, and wall time."""

    retained_input_tokens: int = 0
    retained_output_tokens: int = 0
    retained_cached_tokens: int = 0
    retained_reasoning_tokens: int = 0
    compaction_tokens: int = 0
    waste_tokens: int = 0
    total_tokens: int = 0
    logical_llm_ms: int = 0
    wall_clock_ms: int = 0
    avg_task_duration_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "retained_input_tokens": self.retained_input_tokens,
            "retained_output_tokens": self.retained_output_tokens,
            "retained_cached_tokens": self.retained_cached_tokens,
            "retained_reasoning_tokens": self.retained_reasoning_tokens,
            "compaction_tokens": self.compaction_tokens,
            "waste_tokens": self.waste_tokens,
            "total_tokens": self.total_tokens,
            "logical_llm_ms": self.logical_llm_ms,
            "wall_clock_ms": self.wall_clock_ms,
            "avg_task_duration_ms": self.avg_task_duration_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CostTimingMetrics:
        avg_ms = data.get("avg_task_duration_ms")
        return cls(
            retained_input_tokens=int(data.get("retained_input_tokens", 0)),
            retained_output_tokens=int(data.get("retained_output_tokens", 0)),
            retained_cached_tokens=int(data.get("retained_cached_tokens", 0)),
            retained_reasoning_tokens=int(data.get("retained_reasoning_tokens", 0)),
            compaction_tokens=int(data.get("compaction_tokens", 0)),
            waste_tokens=int(data.get("waste_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            logical_llm_ms=int(data.get("logical_llm_ms", 0)),
            wall_clock_ms=int(data.get("wall_clock_ms", 0)),
            avg_task_duration_ms=float(avg_ms) if avg_ms is not None else None,
        )


@dataclass(frozen=True, slots=True)
class CollaborationMetrics:
    """Group 3: Board actions (legacy & free-collab), trunk sync/publish counts, and merge conflicts."""

    board_posts: int = 0
    board_claims: int = 0
    board_dones: int = 0
    board_releases: int = 0
    board_notes: int = 0
    board_status_calls: int = 0
    board_waits: int = 0
    board_readies: int = 0
    board_wakes: int = 0
    board_finalize_attempts: int = 0
    board_finalize_success: int = 0
    verifier_assignments: int = 0
    verifier_revocations: int = 0
    all_waiting_breaks: int = 0
    trunk_syncs: int = 0
    trunk_publishes: int = 0
    merge_conflicts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "board_posts": self.board_posts,
            "board_claims": self.board_claims,
            "board_dones": self.board_dones,
            "board_releases": self.board_releases,
            "board_notes": self.board_notes,
            "board_status_calls": self.board_status_calls,
            "board_waits": self.board_waits,
            "board_readies": self.board_readies,
            "board_wakes": self.board_wakes,
            "board_finalize_attempts": self.board_finalize_attempts,
            "board_finalize_success": self.board_finalize_success,
            "verifier_assignments": self.verifier_assignments,
            "verifier_revocations": self.verifier_revocations,
            "all_waiting_breaks": self.all_waiting_breaks,
            "trunk_syncs": self.trunk_syncs,
            "trunk_publishes": self.trunk_publishes,
            "merge_conflicts": self.merge_conflicts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CollaborationMetrics:
        return cls(
            board_posts=int(data.get("board_posts", 0)),
            board_claims=int(data.get("board_claims", 0)),
            board_dones=int(data.get("board_dones", 0)),
            board_releases=int(data.get("board_releases", 0)),
            board_notes=int(data.get("board_notes", 0)),
            board_status_calls=int(data.get("board_status_calls", 0)),
            board_waits=int(data.get("board_waits", 0)),
            board_readies=int(data.get("board_readies", 0)),
            board_wakes=int(data.get("board_wakes", 0)),
            board_finalize_attempts=int(data.get("board_finalize_attempts", 0)),
            board_finalize_success=int(data.get("board_finalize_success", 0)),
            verifier_assignments=int(data.get("verifier_assignments", 0)),
            verifier_revocations=int(data.get("verifier_revocations", 0)),
            all_waiting_breaks=int(data.get("all_waiting_breaks", 0)),
            trunk_syncs=int(data.get("trunk_syncs", 0)),
            trunk_publishes=int(data.get("trunk_publishes", 0)),
            merge_conflicts=int(data.get("merge_conflicts", 0)),
        )


@dataclass(frozen=True, slots=True)
class ArtifactFreshnessMetrics:
    """Group 4: Stale artifact and stale test notice counts (`stale_commands_notices` kept for legacy `summary.json`)."""

    stale_artifacts_notices: int = 0
    stale_commands_notices: int = 0
    stale_tests_notices: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stale_artifacts_notices": self.stale_artifacts_notices,
            "stale_commands_notices": self.stale_commands_notices,
            "stale_tests_notices": self.stale_tests_notices,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArtifactFreshnessMetrics:
        return cls(
            stale_artifacts_notices=int(data.get("stale_artifacts_notices", 0)),
            stale_commands_notices=int(data.get("stale_commands_notices", 0)),
            stale_tests_notices=int(data.get("stale_tests_notices", 0)),
        )


@dataclass(frozen=True, slots=True)
class NegativeExpCompactionMetrics:
    """Group 5: Dead-end discards, passive notice deliveries, and compaction counts."""

    discard_total: int = 0
    discard_with_note: int = 0
    passive_notices_by_kind: dict[str, int] = field(
        default_factory=lambda: {str(k): 0 for k in PassiveNoticeKind}
    )
    compaction_tier1_count: int = 0
    compaction_tier2_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "discard_total": self.discard_total,
            "discard_with_note": self.discard_with_note,
            "passive_notices_by_kind": dict(self.passive_notices_by_kind),
            "compaction_tier1_count": self.compaction_tier1_count,
            "compaction_tier2_count": self.compaction_tier2_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NegativeExpCompactionMetrics:
        raw_notices = data.get("passive_notices_by_kind") or {}
        notices = {str(k): int(raw_notices.get(str(k), 0)) for k in PassiveNoticeKind}
        return cls(
            discard_total=int(data.get("discard_total", 0)),
            discard_with_note=int(data.get("discard_with_note", 0)),
            passive_notices_by_kind=notices,
            compaction_tier1_count=int(data.get("compaction_tier1_count", 0)),
            compaction_tier2_count=int(data.get("compaction_tier2_count", 0)),
        )


@dataclass(frozen=True, slots=True)
class SummaryMetrics:
    """Canonical `summary.json` ledger uniting run identity with all 5 symmetric metric groups."""

    run_id: str
    task_slug: str
    arm: Arm
    mode: RunMode
    status: RunStatus
    workers_count: int
    model: str
    provider: str
    git_commit_short: str
    started_at: str
    ended_at: str | None = None
    outcome: OutcomeMetrics = field(default_factory=OutcomeMetrics)
    cost_timing: CostTimingMetrics = field(default_factory=CostTimingMetrics)
    collaboration: CollaborationMetrics = field(default_factory=CollaborationMetrics)
    artifact_freshness: ArtifactFreshnessMetrics = field(default_factory=ArtifactFreshnessMetrics)
    negative_exp_compaction: NegativeExpCompactionMetrics = field(default_factory=NegativeExpCompactionMetrics)
    integrity_warnings: tuple[IntegrityWarning, ...] = ()
    schema_version: str = SUMMARY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_identifier(self.run_id, field_name="run_id")
        validate_identifier(self.task_slug, field_name="task_slug")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "task_slug": self.task_slug,
            "arm": str(self.arm),
            "mode": str(self.mode),
            "status": str(self.status),
            "workers_count": self.workers_count,
            "model": self.model,
            "provider": self.provider,
            "git_commit_short": self.git_commit_short,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "outcome": self.outcome.to_dict(),
            "cost_timing": self.cost_timing.to_dict(),
            "collaboration": self.collaboration.to_dict(),
            "artifact_freshness": self.artifact_freshness.to_dict(),
            "negative_exp_compaction": self.negative_exp_compaction.to_dict(),
            "integrity_warnings": [w.to_dict() for w in self.integrity_warnings],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SummaryMetrics:
        return cls(
            schema_version=str(data.get("schema_version", SUMMARY_SCHEMA_VERSION)),
            run_id=str(data["run_id"]),
            task_slug=str(data["task_slug"]),
            arm=Arm(data["arm"]),
            mode=RunMode(data["mode"]),
            status=RunStatus(data["status"]),
            workers_count=int(data["workers_count"]),
            model=str(data["model"]),
            provider=str(data["provider"]),
            git_commit_short=str(data["git_commit_short"]),
            started_at=str(data["started_at"]),
            ended_at=data.get("ended_at"),
            outcome=OutcomeMetrics.from_dict(data.get("outcome") or {}),
            cost_timing=CostTimingMetrics.from_dict(data.get("cost_timing") or {}),
            collaboration=CollaborationMetrics.from_dict(data.get("collaboration") or {}),
            artifact_freshness=ArtifactFreshnessMetrics.from_dict(data.get("artifact_freshness") or {}),
            negative_exp_compaction=NegativeExpCompactionMetrics.from_dict(
                data.get("negative_exp_compaction") or {}
            ),
            integrity_warnings=tuple(IntegrityWarning.from_dict(w) for w in data.get("integrity_warnings", ())),
        )

    @classmethod
    def from_json(cls, raw: str) -> SummaryMetrics:
        return cls.from_dict(json.loads(raw))


# ---------------------------------------------------------------------------
# Track B Deterministic Recovery Tax Ledger (`recovery_tax.json`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RecoveryTaxLedger:
    """Deterministic objective Recovery Tax ledger for Track B fork runs (zero heuristics)."""

    run_id: str
    task_slug: str
    arm: Arm
    checkpoint_id: str
    fork_checkpoint_sha256: str
    post_fork_turns: int = 0
    post_fork_total_tokens: int = 0
    post_fork_wall_ms: int = 0
    reward: float | None = None
    schema_version: str = RECOVERY_TAX_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_identifier(self.run_id, field_name="run_id")
        validate_identifier(self.task_slug, field_name="task_slug")
        validate_identifier(self.checkpoint_id, field_name="checkpoint_id")
        validate_sha256(self.fork_checkpoint_sha256)
        if self.post_fork_turns < 0:
            raise ValueError(f"post_fork_turns must be >= 0: {self.post_fork_turns}")
        if self.post_fork_total_tokens < 0:
            raise ValueError(f"post_fork_total_tokens must be >= 0: {self.post_fork_total_tokens}")
        if self.post_fork_wall_ms < 0:
            raise ValueError(f"post_fork_wall_ms must be >= 0: {self.post_fork_wall_ms}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "task_slug": self.task_slug,
            "arm": str(self.arm),
            "checkpoint_id": self.checkpoint_id,
            "fork_checkpoint_sha256": self.fork_checkpoint_sha256,
            "post_fork_turns": self.post_fork_turns,
            "post_fork_total_tokens": self.post_fork_total_tokens,
            "post_fork_wall_ms": self.post_fork_wall_ms,
            "reward": self.reward,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecoveryTaxLedger:
        raw_reward = data.get("reward")
        return cls(
            schema_version=str(data.get("schema_version", RECOVERY_TAX_SCHEMA_VERSION)),
            run_id=str(data["run_id"]),
            task_slug=str(data["task_slug"]),
            arm=Arm(data["arm"]),
            checkpoint_id=str(data["checkpoint_id"]),
            fork_checkpoint_sha256=str(data["fork_checkpoint_sha256"]),
            post_fork_turns=int(data.get("post_fork_turns", 0)),
            post_fork_total_tokens=int(data.get("post_fork_total_tokens", 0)),
            post_fork_wall_ms=int(data.get("post_fork_wall_ms", 0)),
            reward=float(raw_reward) if raw_reward is not None else None,
        )

    @classmethod
    def from_json(cls, raw: str) -> RecoveryTaxLedger:
        return cls.from_dict(json.loads(raw))
