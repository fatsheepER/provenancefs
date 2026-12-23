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
import math
import os
import re
import subprocess
import uuid
from collections.abc import Mapping, Sequence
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

CHECKPOINT_INTENTS_DIRNAME = "pf-checkpoints"
RUN_STATE_SCHEMA_VERSION = "pf.run_state.v1"
# Optional PF-only workspace_checkpoints in run_config and closed resume_segments:
# capture/read/manual/execute are booleans. Missing legacy flags default to off.
RUN_CONFIG_SCHEMA_VERSION = "pf.run_config.v1"
SUMMARY_SCHEMA_VERSION = "pf.summary.v1"
BOARD_SCHEMA_VERSION = "pf.board.v1"
BOARD_SCHEMA_VERSION_V2 = "pf.board.v2"
BOARD_PROTOCOL_ENV = "PF_BOARD_PROTOCOL"
RECOVERY_TAX_SCHEMA_VERSION = "pf.recovery_tax.v1"
CHAIN_STATE_SCHEMA_VERSION = "pf.chain_state.v1"
CLI_MEASUREMENT_SCHEMA_VERSION = "pf.cli_exec.v1"
CLI_MEASUREMENT_LEGACY_VERSION = "legacy.v0"
CLI_MEASUREMENT_SOURCE_HOST_RPC = "host_rpc_evidence"
CLI_MEASUREMENT_SOURCE_LEGACY = "legacy_shell_receipt_heuristic"
CLI_EXEC_EVENT_KIND = "cli_rpc_exec"
CLI_EXEC_META_EVENT_KIND = "cli_exec_meta"
CLI_EXEC_WINDOW_EVENT_KIND = "cli_exec_window"
CLI_EXEC_GAP_EVENT_KIND = "cli_exec_gap"
CLI_ARCHIVE_STATE_FILENAME = "cli_archive_state.json"
CLI_ARCHIVE_SCHEMA_VERSION = "pf.cli_archive.v1"
CLI_ARCHIVE_PROTOCOL_WINDOWED = "windowed.v1"
CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED = "legacy_pre_7_6"
CLI_ARCHIVE_PROTOCOL_LEGACY_HEURISTIC = "legacy_heuristic"
CLI_EXEC_UNCOVERED_SCOPE: tuple[str, ...] = (
    "native_binary_bypassing_shim",
    "client_local_fast_path",
    "pre_rpc_connect_failure",
    "host_internal_dispatch",
)
CLI_LEGACY_HEURISTIC_FIELDS: tuple[str, ...] = (
    "cli_error",
    "exit_code_masked",
    "duration_attributed",
)

RUN_STATE_FILENAME = "run_state.json"
RUN_CONFIG_FILENAME = "run_config.json"
SUMMARY_FILENAME = "summary.json"
RECOVERY_TAX_FILENAME = "recovery_tax.json"
RUNNER_LOCK_FILENAME = ".runner.lock"
BOARD_DB_FILENAME = "board.sqlite3"
PF_STATE_DIRNAME = "pf-state"
WORKERS_DIRNAME = "workers"
SESSION_DB_FILENAME = "session.sqlite3"
VERIFIER_DIRNAME = "verifier"
STEPS_DIRNAME = "steps"
CHAIN_REPORT_FILENAME = "chain_report.json"
CHAIN_STATE_FILENAME = "chain_state.json"
BREAKDOWN_FILENAME = "breakdown.json"
CHECKPOINTS_DIRNAME = "checkpoints"
CONTAINER_REVIEW_DIR = "/e2e_workspace/review"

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

DEFAULT_RUNNER_NETWORK_POLICY = "task"
VALID_RUNNER_NETWORK_POLICIES: tuple[str, ...] = ("none", "task", "public")

RUN_CONFIG_NETWORK_FIELDS: tuple[str, ...] = (
    "network_policy",
    "allow_internet_override",
    "verifier_allow_internet_override",
    "agent_network_mode",
    "verifier_network_mode",
    "agent_allow_internet",
    "verifier_allow_internet",
)

# Runtime process / container / systemd conventions (monitored by swe-watch)
SYSTEMD_UNIT_PREFIX = "tb4-r1-"
SYSTEMD_UNIT_PREFIXES: tuple[str, ...] = ("tb4-r1-", "tb4-r2-", "tb4-r3-", "tb4-r4-")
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
_RUN_ROUND_PREFIX_RE = re.compile(r"^tb4-r([1-9][0-9]*)-", re.IGNORECASE)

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


class CliExecFamily(StrEnum):
    """Managed host RPC CLI families covered by execution evidence."""

    BOARD = "board"
    GIT = "git"
    PF = "pf"


class CliExecResult(StrEnum):
    """Objective completion classification for a host-received managed CLI RPC."""

    OK = "ok"
    NONZERO = "nonzero"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    ERROR = "error"
    NO_RESPONSE = "no_response"


class CliArchiveIntegrityStatus(StrEnum):
    """Integrity status for host RPC CLI execution archives (TB4-R3-7.6)."""

    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    UNKNOWN = "unknown"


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


class StepPhase(StrEnum):
    """Multi-step chain lifecycle phase persisted in `run_state.json:step_phase`."""

    RUNNING = "running"
    VERIFYING = "verifying"
    ADVANCING = "advancing"
    COMPLETED = "completed"


class DuplicateRunnerError(RuntimeError):
    """Raised when an active runner process already holds `<run_dir>/.runner.lock`."""

    def __init__(
        self,
        message: str,
        *,
        run_dir: Path | str,
        lock_path: Path | str,
        holder: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.run_dir = Path(run_dir)
        self.lock_path = Path(lock_path)
        self.holder: dict[str, Any] = dict(holder) if isinstance(holder, Mapping) else {}


class PauseReason(StrEnum):
    """Canonical pause/hold reasons consumed by both runner and swe-watch."""

    STEP_TIMEOUT = "step_timeout"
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


class RunKind(StrEnum):
    """Experimental provenance classification for a run inside a comparison unit."""

    PRIMARY = "primary"
    RERUN_AFTER_FIX = "rerun_after_fix"
    INDEPENDENT_REPEAT = "independent_repeat"


# ---------------------------------------------------------------------------
# Helpers & Operator Sovereignty warnings (warn-only, never hard-block!)
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def is_standard_run_id(run_id: str) -> bool:
    """Check whether `run_id` matches the TB4-R<N> naming convention (advisory only)."""
    return bool(STANDARD_RUN_ID_RE.match(run_id))


def container_prefix_for_run_id(run_id: str, *, default: str = SYSTEMD_UNIT_PREFIX) -> str:
    """Derive the round-scoped container/systemd prefix (`tb4-r<N>-`) from `run_id`."""
    match = _RUN_ROUND_PREFIX_RE.match((run_id or "").strip())
    if match is not None:
        return f"tb4-r{match.group(1)}-"
    return default


def collect_repo_git_metadata(repo_root: Path = _DEFAULT_REPO_ROOT) -> tuple[str, bool]:
    """Return `(git_commit_short, git_dirty)` for `repo_root` with safe non-Git fallback.

    `git_commit_short` is the 7-character HEAD commit hash (or `"unknown"` if unavailable),
    and `git_dirty` is True when `git status --porcelain` reports uncommitted/untracked changes.
    """
    resolved = Path(repo_root).expanduser().resolve()
    commit_short = "unknown"
    dirty = False

    sealed_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GIT_CONFIG", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT")
        and not k.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    }
    sealed_env.update(
        {
            "LC_ALL": "C",
            "LANG": "C",
            "LANGUAGE": "C",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_EDITOR": "true",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ATTR_NOSYSTEM": "1",
            "XDG_CONFIG_HOME": "/dev/null",
        }
    )

    try:
        head_proc = subprocess.run(
            ["git", "-c", "safe.directory=*", "rev-parse", "--short=7", "HEAD"],
            cwd=str(resolved),
            env=sealed_env,
            stdin=subprocess.DEVNULL,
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
            ["git", "-c", "safe.directory=*", "status", "--porcelain"],
            cwd=str(resolved),
            env=sealed_env,
            stdin=subprocess.DEVNULL,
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


@dataclass(frozen=True, slots=True)
class ResolvedNetworkConfig:
    """Role-aware resolved container network policy persisted in `run_config.json` & `summary.json`."""

    network_policy: str
    allow_internet_override: bool | None
    verifier_allow_internet_override: bool | None
    agent_network_mode: str | None
    verifier_network_mode: str | None
    agent_allow_internet: bool
    verifier_allow_internet: bool | None

    def to_run_config_fields(self) -> dict[str, Any]:
        return {
            "allow_internet": self.agent_allow_internet,
            "network_policy": self.network_policy,
            "allow_internet_override": self.allow_internet_override,
            "verifier_allow_internet_override": self.verifier_allow_internet_override,
            "agent_network_mode": self.agent_network_mode,
            "verifier_network_mode": self.verifier_network_mode,
            "agent_allow_internet": self.agent_allow_internet,
            "verifier_allow_internet": self.verifier_allow_internet,
        }


def resolve_runner_network(
    spec: Any | None,
    *,
    network_policy: str = DEFAULT_RUNNER_NETWORK_POLICY,
    allow_internet: bool | None = None,
    verifier_allow_internet: bool | None = None,
    include_verifier: bool = True,
) -> ResolvedNetworkConfig:
    """Resolve symmetric agent & verifier network booleans from `network_policy`, overrides, and `spec`.

    Delegates role-aware Harbor task resolution to `pf_plugins.harbor.spec.resolve_spec_allow_internet`.
    When `spec is None` (non-Harbor `--docker-image` Track B runs), fails closed (`False`) unless
    explicitly overridden or `network_policy == "public"`.
    """
    from pf_plugins.harbor.spec import (
        VALID_NETWORK_POLICIES,
        resolve_spec_allow_internet,
        resolve_spec_network_mode,
    )

    norm_policy = str(network_policy).strip().lower()
    if norm_policy not in VALID_NETWORK_POLICIES:
        raise ValueError(
            f"unsupported network_policy: {network_policy!r} (expected one of {VALID_NETWORK_POLICIES})"
        )

    agent_override = bool(allow_internet) if allow_internet is not None else None
    ver_override = bool(verifier_allow_internet) if verifier_allow_internet is not None else None

    if spec is None:
        agent_mode: str | None = None
        verifier_mode: str | None = None
        agent_allow = agent_override if agent_override is not None else (norm_policy == "public")
        verifier_allow: bool | None = (
            (ver_override if ver_override is not None else (norm_policy == "public"))
            if include_verifier
            else None
        )
    else:
        agent_mode = resolve_spec_network_mode(spec, "agent")
        verifier_mode = resolve_spec_network_mode(spec, "verifier") if include_verifier else None
        agent_allow = bool(
            resolve_spec_allow_internet(
                spec,
                "agent",
                network_policy=norm_policy,
                allow_internet=agent_override,
            )
        )
        verifier_allow = (
            bool(
                resolve_spec_allow_internet(
                    spec,
                    "verifier",
                    network_policy=norm_policy,
                    allow_internet=ver_override,
                )
            )
            if include_verifier
            else None
        )

    return ResolvedNetworkConfig(
        network_policy=norm_policy,
        allow_internet_override=agent_override,
        verifier_allow_internet_override=ver_override,
        agent_network_mode=agent_mode,
        verifier_network_mode=verifier_mode,
        agent_allow_internet=agent_allow,
        verifier_allow_internet=verifier_allow,
    )


def check_network_resume_drift(
    saved_cfg: Mapping[str, Any] | None,
    resolved: ResolvedNetworkConfig,
) -> list[IntegrityWarning]:
    """Return warn-only `IntegrityWarning` items when `--resume` changes persisted network settings."""
    if not isinstance(saved_cfg, Mapping) or not saved_cfg:
        return []
    warnings: list[IntegrityWarning] = []
    raw_saved_policy = saved_cfg.get("network_policy")
    saved_policy = (
        str(raw_saved_policy).strip().lower()
        if isinstance(raw_saved_policy, str) and raw_saved_policy.strip()
        else None
    )
    if saved_policy is not None and saved_policy != resolved.network_policy:
        warnings.append(
            IntegrityWarning(
                code="network_policy_drift",
                message=(
                    "network_policy differs from saved run_config.json; "
                    "allowing --resume under operator sovereignty."
                ),
                expected=saved_policy,
                actual=resolved.network_policy,
            )
        )
    elif saved_policy is None and "allow_internet" in saved_cfg and resolved.network_policy != "none":
        warnings.append(
            IntegrityWarning(
                code="network_policy_drift",
                message=(
                    "Resuming legacy pre-policy run with explicit network_policy; "
                    "allowing --resume under operator sovereignty."
                ),
                expected="none",
                actual=resolved.network_policy,
            )
        )

    saved_agent_allow = saved_cfg.get("agent_allow_internet")
    if not isinstance(saved_agent_allow, bool):
        raw_legacy_allow = saved_cfg.get("allow_internet")
        saved_agent_allow = raw_legacy_allow if isinstance(raw_legacy_allow, bool) else None
    if saved_agent_allow is not None and saved_agent_allow != resolved.agent_allow_internet:
        warnings.append(
            IntegrityWarning(
                code="network_override_drift",
                message=(
                    "Resolved agent_allow_internet differs from saved run_config.json; "
                    "allowing --resume under operator sovereignty."
                ),
                expected=str(saved_agent_allow).lower(),
                actual=str(resolved.agent_allow_internet).lower(),
            )
        )

    saved_ver_allow = saved_cfg.get("verifier_allow_internet")
    if (
        resolved.verifier_allow_internet is not None
        and isinstance(saved_ver_allow, bool)
        and saved_ver_allow != resolved.verifier_allow_internet
    ):
        warnings.append(
            IntegrityWarning(
                code="network_override_drift",
                message=(
                    "Resolved verifier_allow_internet differs from saved run_config.json; "
                    "allowing --resume under operator sovereignty."
                ),
                expected=str(saved_ver_allow).lower(),
                actual=str(resolved.verifier_allow_internet).lower(),
            )
        )
    return warnings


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
    step_name: str | None = None
    total_steps: int | None = None
    selected_steps: int | None = None
    completed_steps: int | None = None
    chain_progress: dict[str, Any] | None = None
    chain_cost: dict[str, Any] | None = None
    step_phase: str | None = None
    step_phase_started_at: str | None = None
    comparison_unit_id: str | None = None
    model_batch_id: str | None = None
    order_seed: str | None = None
    order_slot: int | None = None
    run_kind: str | None = None
    repeat_idx: int | None = None
    parent_unit_id: str | None = None
    git_dirty: bool = False
    segment_commits: tuple[str, ...] = ()
    version_drift: bool = False
    resumed: bool = False
    resume_count: int = 0
    hold_count: int = 0
    cli_archive_integrity: dict[str, Any] | None = None
    schema_version: str = RUN_STATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_identifier(self.run_id, field_name="run_id")
        validate_identifier(self.task_slug, field_name="task_slug")
        if self.workers_count < 1:
            raise ValueError(f"workers_count must be >= 1: {self.workers_count}")
        if self.wall_timeout_sec <= 0:
            raise ValueError(f"wall_timeout_sec must be > 0: {self.wall_timeout_sec}")
        if self.max_total_tokens < 0:
            raise ValueError(f"max_total_tokens must be >= 0: {self.max_total_tokens}")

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
        if self.step_name is not None:
            payload["step_name"] = self.step_name
        if self.total_steps is not None:
            payload["total_steps"] = self.total_steps
        if self.selected_steps is not None:
            payload["selected_steps"] = self.selected_steps
        if self.chain_cost is not None:
            payload["chain_cost"] = dict(self.chain_cost)
        if self.chain_progress is not None:
            payload["chain_progress"] = dict(self.chain_progress)
        if self.completed_steps is not None:
            payload["completed_steps"] = self.completed_steps
        if self.step_phase is not None:
            payload["step_phase"] = self.step_phase
        if self.step_phase_started_at is not None:
            payload["step_phase_started_at"] = self.step_phase_started_at
        if self.comparison_unit_id is not None:
            payload["comparison_unit_id"] = self.comparison_unit_id
        if self.model_batch_id is not None:
            payload["model_batch_id"] = self.model_batch_id
        if self.order_seed is not None:
            payload["order_seed"] = self.order_seed
        if self.order_slot is not None:
            payload["order_slot"] = self.order_slot
        if self.run_kind is not None:
            payload["run_kind"] = self.run_kind
        if self.repeat_idx is not None:
            payload["repeat_idx"] = self.repeat_idx
        if self.parent_unit_id is not None:
            payload["parent_unit_id"] = self.parent_unit_id
        if self.git_dirty:
            payload["git_dirty"] = True
        if self.segment_commits:
            payload["segment_commits"] = list(self.segment_commits)
        if self.version_drift:
            payload["version_drift"] = True
        if self.resumed:
            payload["resumed"] = True
        if self.resume_count > 0:
            payload["resume_count"] = self.resume_count
        if self.hold_count > 0:
            payload["hold_count"] = self.hold_count
        if isinstance(self.cli_archive_integrity, dict) and self.cli_archive_integrity:
            payload["cli_archive_integrity"] = dict(self.cli_archive_integrity)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunState:
        raw_pause = data.get("pause_reason")
        raw_epoch = data.get("acceptance_epoch")
        raw_avail = data.get("available_workers_count")
        raw_step = data.get("step_index")
        raw_order_slot = data.get("order_slot")
        raw_repeat_idx = data.get("repeat_idx")
        raw_max_tokens = data.get("max_total_tokens")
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
            max_total_tokens=DEFAULT_MAX_TOTAL_TOKENS if raw_max_tokens is None else int(raw_max_tokens),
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
            step_name=data.get("step_name"),
            total_steps=_opt_int(data.get("total_steps")),
            selected_steps=_opt_int(data.get("selected_steps")),
            completed_steps=_opt_int(data.get("completed_steps")),
            chain_cost=dict(data["chain_cost"]) if isinstance(data.get("chain_cost"), dict) else None,
            chain_progress=dict(data["chain_progress"]) if isinstance(data.get("chain_progress"), dict) else None,
            step_phase=data.get("step_phase"),
            step_phase_started_at=data.get("step_phase_started_at"),
            comparison_unit_id=data.get("comparison_unit_id"),
            model_batch_id=data.get("model_batch_id"),
            order_seed=data.get("order_seed"),
            order_slot=int(raw_order_slot) if raw_order_slot is not None else None,
            run_kind=data.get("run_kind"),
            repeat_idx=int(raw_repeat_idx) if raw_repeat_idx is not None else None,
            parent_unit_id=data.get("parent_unit_id"),
            git_dirty=bool(data.get("git_dirty", False)),
            segment_commits=tuple(str(c) for c in data.get("segment_commits", ())),
            version_drift=bool(data.get("version_drift", False)),
            resumed=bool(data.get("resumed", False)),
            resume_count=int(data.get("resume_count", 0)),
            hold_count=int(data.get("hold_count", 0)),
            cli_archive_integrity=(
                dict(data["cli_archive_integrity"])
                if isinstance(data.get("cli_archive_integrity"), dict)
                else None
            ),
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


def _opt_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    return int(value)


def _opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    return float(value)


def _opt_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


@dataclass(frozen=True, slots=True)
class CostTimingMetrics:
    """Group 2: Deduplicated token/cost accounting, timing, concurrency, CPU, tool, and storage metrics."""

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
    # Deduplicated input/output & cache-write sub-breakdowns (TB4-R3-1.1 §2.2)
    retained_cache_write_tokens: int = 0
    retained_cache_write_ttl_30m_tokens: int = 0
    retained_cache_write_ttl_12h_tokens: int = 0
    retained_uncached_input_tokens: int = 0
    retained_regular_uncached_input_tokens: int = 0
    retained_visible_output_tokens: int = 0
    compaction_input_tokens: int = 0
    compaction_output_tokens: int = 0
    compaction_cached_tokens: int = 0
    compaction_cache_write_tokens: int = 0
    compaction_reasoning_tokens: int = 0
    failed_exact_input_tokens: int = 0
    failed_exact_output_tokens: int = 0
    failed_exact_cached_tokens: int = 0
    failed_exact_reasoning_tokens: int = 0
    failed_estimated_input_tokens: int = 0
    failed_estimated_output_tokens: int = 0
    total_tokens_exact: int | None = None
    total_tokens_with_estimated: int | None = None
    total_tokens_complete: int | None = None
    total_fuse_charge: int = 0
    # Attempt classification & completeness flags (TB4-R3-1.1 §2.2–2.3)
    turn_attempts_ok: int = 0
    compaction_attempts_ok: int = 0
    failed_attempts: int = 0
    failed_exact_attempts: int = 0
    usage_estimated_attempts: int = 0
    failed_no_usage_attempts: int = 0
    unknown_usage_attempts: int = 0
    confirmed_zero_attempts: int = 0
    missing_ok_usage_attempts: int = 0
    usage_complete: bool = False
    cost_complete: bool = False
    billed_cost_usd: float | None = None
    estimated_cost_usd: float | None = None
    subscription_billed_usd: float | None = None
    pricing_source: str | None = None
    opencode_list_cost_usd: float | None = None
    opencode_allowance_usd: float | None = None
    # Timing, concurrency, CPU, tool, retry, and storage overhead (TB4-R3-1.1 §2.4)
    active_wall_clock_ms: int = 0
    calendar_span_ms: int | None = None
    turn_llm_ms: int = 0
    compaction_llm_ms: int = 0
    failed_request_ms: int = 0
    cancelled_request_ms: int = 0
    retry_wait_ms: int | None = None
    llm_concurrency: float | None = None
    effective_worker_concurrency: float | None = None
    container_cpu_ms_total: int | None = None
    host_runner_cpu_ms: int | None = None
    total_cpu_ms: int | None = None
    tool_calls_total: int = 0
    tool_exec_ms_total: int = 0
    tool_calls_by_name: dict[str, int] = field(default_factory=dict)
    tool_exec_ms_by_name: dict[str, int] = field(default_factory=dict)
    cli_calls_by_family: dict[str, int] | None = field(default_factory=dict)
    cli_exec_ms_by_family: dict[str, int] | None = field(default_factory=dict)
    cli_measurement_source: str | None = None
    cli_measurement_version: str | None = None
    cli_measurement_legacy: bool = False
    cli_coverage: dict[str, Any] = field(default_factory=dict)
    pf_trace_overhead_ms: int | None = None
    retry_counts_by_code: dict[str, int] = field(default_factory=dict)
    rate_limit_429_count: int = 0
    storage_bytes: dict[str, int | None] = field(default_factory=dict)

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
            "retained_cache_write_tokens": self.retained_cache_write_tokens,
            "retained_cache_write_ttl_30m_tokens": self.retained_cache_write_ttl_30m_tokens,
            "retained_cache_write_ttl_12h_tokens": self.retained_cache_write_ttl_12h_tokens,
            "retained_uncached_input_tokens": self.retained_uncached_input_tokens,
            "retained_regular_uncached_input_tokens": self.retained_regular_uncached_input_tokens,
            "retained_visible_output_tokens": self.retained_visible_output_tokens,
            "compaction_input_tokens": self.compaction_input_tokens,
            "compaction_output_tokens": self.compaction_output_tokens,
            "compaction_cached_tokens": self.compaction_cached_tokens,
            "compaction_cache_write_tokens": self.compaction_cache_write_tokens,
            "compaction_reasoning_tokens": self.compaction_reasoning_tokens,
            "failed_exact_input_tokens": self.failed_exact_input_tokens,
            "failed_exact_output_tokens": self.failed_exact_output_tokens,
            "failed_exact_cached_tokens": self.failed_exact_cached_tokens,
            "failed_exact_reasoning_tokens": self.failed_exact_reasoning_tokens,
            "failed_estimated_input_tokens": self.failed_estimated_input_tokens,
            "failed_estimated_output_tokens": self.failed_estimated_output_tokens,
            "total_tokens_exact": self.total_tokens_exact,
            "total_tokens_with_estimated": self.total_tokens_with_estimated,
            "total_tokens_complete": self.total_tokens_complete,
            "total_fuse_charge": self.total_fuse_charge,
            "turn_attempts_ok": self.turn_attempts_ok,
            "compaction_attempts_ok": self.compaction_attempts_ok,
            "failed_attempts": self.failed_attempts,
            "failed_exact_attempts": self.failed_exact_attempts,
            "usage_estimated_attempts": self.usage_estimated_attempts,
            "failed_no_usage_attempts": self.failed_no_usage_attempts,
            "unknown_usage_attempts": self.unknown_usage_attempts,
            "confirmed_zero_attempts": self.confirmed_zero_attempts,
            "missing_ok_usage_attempts": self.missing_ok_usage_attempts,
            "usage_complete": self.usage_complete,
            "cost_complete": self.cost_complete,
            "billed_cost_usd": self.billed_cost_usd,
            "estimated_cost_usd": self.estimated_cost_usd,
            "subscription_billed_usd": self.subscription_billed_usd,
            "pricing_source": self.pricing_source,
            "opencode_list_cost_usd": self.opencode_list_cost_usd,
            "opencode_allowance_usd": self.opencode_allowance_usd,
            "active_wall_clock_ms": self.active_wall_clock_ms,
            "calendar_span_ms": self.calendar_span_ms,
            "turn_llm_ms": self.turn_llm_ms,
            "compaction_llm_ms": self.compaction_llm_ms,
            "failed_request_ms": self.failed_request_ms,
            "cancelled_request_ms": self.cancelled_request_ms,
            "retry_wait_ms": self.retry_wait_ms,
            "llm_concurrency": self.llm_concurrency,
            "effective_worker_concurrency": self.effective_worker_concurrency,
            "container_cpu_ms_total": self.container_cpu_ms_total,
            "host_runner_cpu_ms": self.host_runner_cpu_ms,
            "total_cpu_ms": self.total_cpu_ms,
            "tool_calls_total": self.tool_calls_total,
            "tool_exec_ms_total": self.tool_exec_ms_total,
            "tool_calls_by_name": dict(self.tool_calls_by_name),
            "tool_exec_ms_by_name": dict(self.tool_exec_ms_by_name),
            "cli_calls_by_family": (
                dict(self.cli_calls_by_family) if self.cli_calls_by_family is not None else None
            ),
            "cli_exec_ms_by_family": (
                dict(self.cli_exec_ms_by_family) if self.cli_exec_ms_by_family is not None else None
            ),
            "cli_measurement_source": self.cli_measurement_source,
            "cli_measurement_version": self.cli_measurement_version,
            "cli_measurement_legacy": self.cli_measurement_legacy,
            "cli_coverage": dict(self.cli_coverage),
            "pf_trace_overhead_ms": self.pf_trace_overhead_ms,
            "retry_counts_by_code": dict(self.retry_counts_by_code),
            "rate_limit_429_count": self.rate_limit_429_count,
            "storage_bytes": dict(self.storage_bytes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CostTimingMetrics:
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
            avg_task_duration_ms=_opt_float(data.get("avg_task_duration_ms")),
            retained_cache_write_tokens=int(data.get("retained_cache_write_tokens", 0)),
            retained_cache_write_ttl_30m_tokens=int(data.get("retained_cache_write_ttl_30m_tokens", 0)),
            retained_cache_write_ttl_12h_tokens=int(data.get("retained_cache_write_ttl_12h_tokens", 0)),
            retained_uncached_input_tokens=int(data.get("retained_uncached_input_tokens", 0)),
            retained_regular_uncached_input_tokens=int(data.get("retained_regular_uncached_input_tokens", 0)),
            retained_visible_output_tokens=int(data.get("retained_visible_output_tokens", 0)),
            compaction_input_tokens=int(data.get("compaction_input_tokens", 0)),
            compaction_output_tokens=int(data.get("compaction_output_tokens", 0)),
            compaction_cached_tokens=int(data.get("compaction_cached_tokens", 0)),
            compaction_cache_write_tokens=int(data.get("compaction_cache_write_tokens", 0)),
            compaction_reasoning_tokens=int(data.get("compaction_reasoning_tokens", 0)),
            failed_exact_input_tokens=int(data.get("failed_exact_input_tokens", 0)),
            failed_exact_output_tokens=int(data.get("failed_exact_output_tokens", 0)),
            failed_exact_cached_tokens=int(data.get("failed_exact_cached_tokens", 0)),
            failed_exact_reasoning_tokens=int(data.get("failed_exact_reasoning_tokens", 0)),
            failed_estimated_input_tokens=int(data.get("failed_estimated_input_tokens", 0)),
            failed_estimated_output_tokens=int(data.get("failed_estimated_output_tokens", 0)),
            total_tokens_exact=_opt_int(data.get("total_tokens_exact")),
            total_tokens_with_estimated=_opt_int(data.get("total_tokens_with_estimated")),
            total_tokens_complete=_opt_int(data.get("total_tokens_complete")),
            total_fuse_charge=int(data.get("total_fuse_charge", 0)),
            turn_attempts_ok=int(data.get("turn_attempts_ok", 0)),
            compaction_attempts_ok=int(data.get("compaction_attempts_ok", 0)),
            failed_attempts=int(data.get("failed_attempts", 0)),
            failed_exact_attempts=int(data.get("failed_exact_attempts", 0)),
            usage_estimated_attempts=int(data.get("usage_estimated_attempts", 0)),
            failed_no_usage_attempts=int(data.get("failed_no_usage_attempts", 0)),
            unknown_usage_attempts=int(data.get("unknown_usage_attempts", 0)),
            confirmed_zero_attempts=int(data.get("confirmed_zero_attempts", 0)),
            missing_ok_usage_attempts=int(data.get("missing_ok_usage_attempts", 0)),
            usage_complete=bool(data.get("usage_complete", False)),
            cost_complete=bool(data.get("cost_complete", False)),
            billed_cost_usd=_opt_float(data.get("billed_cost_usd")),
            estimated_cost_usd=_opt_float(data.get("estimated_cost_usd")),
            subscription_billed_usd=_opt_float(data.get("subscription_billed_usd")),
            pricing_source=data.get("pricing_source"),
            opencode_list_cost_usd=_opt_float(data.get("opencode_list_cost_usd")),
            opencode_allowance_usd=_opt_float(data.get("opencode_allowance_usd")),
            active_wall_clock_ms=int(data.get("active_wall_clock_ms", 0)),
            calendar_span_ms=_opt_int(data.get("calendar_span_ms")),
            turn_llm_ms=int(data.get("turn_llm_ms", 0)),
            compaction_llm_ms=int(data.get("compaction_llm_ms", 0)),
            failed_request_ms=int(data.get("failed_request_ms", 0)),
            cancelled_request_ms=int(data.get("cancelled_request_ms", 0)),
            retry_wait_ms=_opt_int(data.get("retry_wait_ms")),
            llm_concurrency=_opt_float(data.get("llm_concurrency")),
            effective_worker_concurrency=_opt_float(data.get("effective_worker_concurrency")),
            container_cpu_ms_total=_opt_int(data.get("container_cpu_ms_total")),
            host_runner_cpu_ms=_opt_int(data.get("host_runner_cpu_ms")),
            total_cpu_ms=_opt_int(data.get("total_cpu_ms")),
            tool_calls_total=int(data.get("tool_calls_total", 0)),
            tool_exec_ms_total=int(data.get("tool_exec_ms_total", 0)),
            tool_calls_by_name={str(k): int(v) for k, v in (data.get("tool_calls_by_name") or {}).items()},
            tool_exec_ms_by_name={str(k): int(v) for k, v in (data.get("tool_exec_ms_by_name") or {}).items()},
            cli_calls_by_family=(
                None
                if ("cli_calls_by_family" in data and data["cli_calls_by_family"] is None)
                else {str(k): int(v) for k, v in (data.get("cli_calls_by_family") or {}).items()}
            ),
            cli_exec_ms_by_family=(
                None
                if ("cli_exec_ms_by_family" in data and data["cli_exec_ms_by_family"] is None)
                else {str(k): int(v) for k, v in (data.get("cli_exec_ms_by_family") or {}).items()}
            ),
            cli_measurement_source=data.get("cli_measurement_source"),
            cli_measurement_version=data.get("cli_measurement_version"),
            cli_measurement_legacy=bool(data.get("cli_measurement_legacy", False)),
            cli_coverage=dict(data.get("cli_coverage") or {}),
            pf_trace_overhead_ms=_opt_int(data.get("pf_trace_overhead_ms")),
            retry_counts_by_code={str(k): int(v) for k, v in (data.get("retry_counts_by_code") or {}).items()},
            rate_limit_429_count=int(data.get("rate_limit_429_count", 0)),
            storage_bytes={
                str(k): _opt_int(v) for k, v in (data.get("storage_bytes") or {}).items()
            },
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
    """Canonical `summary.json` ledger uniting 4-group shared objective facts and PF-only side-channel evidence."""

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
    # Shared cross-arm pairing, protocol, batch, lifecycle, and traceability metadata (TB4-R3-1.1 §6.2 A)
    comparison_unit_id: str | None = None
    model_batch_id: str | None = None
    order_seed: str | None = None
    order_slot: int | None = None
    run_kind: str = str(RunKind.PRIMARY)
    repeat_idx: int = 1
    parent_unit_id: str | None = None
    board_protocol: str | None = None
    step_index: int | None = None
    step_name: str | None = None
    git_dirty: bool = False
    segment_commits: tuple[str, ...] = ()
    version_drift: bool = False
    resumed: bool = False
    resume_count: int = 0
    hold_count: int = 0
    degraded: bool = False
    available_workers_count: int | None = None
    isolated_workers: tuple[str, ...] = ()
    isolation_reasons: dict[str, str] = field(default_factory=dict)
    endpoint: str | None = None
    protocol: str | None = None
    reasoning_effort: str | None = None
    reasoning_summary: str | None = None
    network_policy: str | None = None
    agent_network_mode: str | None = None
    verifier_network_mode: str | None = None
    agent_allow_internet: bool | None = None
    verifier_allow_internet: bool | None = None
    observed_models: tuple[str, ...] = ()
    observed_system_fingerprints: tuple[str, ...] = ()
    observed_service_tiers: tuple[str, ...] = ()
    host_load_start: dict[str, Any] | None = None
    host_load_end: dict[str, Any] | None = None
    per_worker: tuple[dict[str, Any], ...] = ()
    trunk_provenance: dict[str, Any] = field(default_factory=dict)
    traceability: dict[str, Any] = field(default_factory=dict)
    # PF-only objective side-channel evidence (strictly None for Git arm)
    pf_evidence: dict[str, Any] | None = None
    # Multi-step chain summary (omitted from JSON when None to preserve single-step schema)
    multi_step: dict[str, Any] | None = None
    schema_version: str = SUMMARY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_identifier(self.run_id, field_name="run_id")
        validate_identifier(self.task_slug, field_name="task_slug")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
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
            "comparison_unit_id": self.comparison_unit_id,
            "model_batch_id": self.model_batch_id,
            "order_seed": self.order_seed,
            "order_slot": self.order_slot,
            "run_kind": self.run_kind,
            "repeat_idx": self.repeat_idx,
            "parent_unit_id": self.parent_unit_id,
            "board_protocol": self.board_protocol,
            "step_index": self.step_index,
            "step_name": self.step_name,
            "git_dirty": self.git_dirty,
            "segment_commits": list(self.segment_commits),
            "version_drift": self.version_drift,
            "resumed": self.resumed,
            "resume_count": self.resume_count,
            "hold_count": self.hold_count,
            "degraded": self.degraded,
            "available_workers_count": self.available_workers_count,
            "isolated_workers": list(self.isolated_workers),
            "isolation_reasons": dict(self.isolation_reasons),
            "endpoint": self.endpoint,
            "protocol": self.protocol,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_summary": self.reasoning_summary,
            "network_policy": self.network_policy,
            "agent_network_mode": self.agent_network_mode,
            "verifier_network_mode": self.verifier_network_mode,
            "agent_allow_internet": self.agent_allow_internet,
            "verifier_allow_internet": self.verifier_allow_internet,
            "observed_models": list(self.observed_models),
            "observed_system_fingerprints": list(self.observed_system_fingerprints),
            "observed_service_tiers": list(self.observed_service_tiers),
            "host_load_start": dict(self.host_load_start) if isinstance(self.host_load_start, dict) else None,
            "host_load_end": dict(self.host_load_end) if isinstance(self.host_load_end, dict) else None,
            "outcome": self.outcome.to_dict(),
            "cost_timing": self.cost_timing.to_dict(),
            "collaboration": self.collaboration.to_dict(),
            "artifact_freshness": self.artifact_freshness.to_dict(),
            "negative_exp_compaction": self.negative_exp_compaction.to_dict(),
            "per_worker": [dict(w) for w in self.per_worker],
            "trunk_provenance": dict(self.trunk_provenance),
            "traceability": dict(self.traceability),
            "pf_evidence": dict(self.pf_evidence) if isinstance(self.pf_evidence, dict) else None,
            "integrity_warnings": [w.to_dict() for w in self.integrity_warnings],
        }
        if isinstance(self.multi_step, dict):
            payload["multi_step"] = dict(self.multi_step)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SummaryMetrics:
        raw_pf_ev = data.get("pf_evidence")
        raw_multi_step = data.get("multi_step")
        raw_host_start = data.get("host_load_start")
        raw_host_end = data.get("host_load_end")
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
            comparison_unit_id=data.get("comparison_unit_id"),
            model_batch_id=data.get("model_batch_id"),
            order_seed=data.get("order_seed"),
            order_slot=_opt_int(data.get("order_slot")),
            run_kind=str(data.get("run_kind") or RunKind.PRIMARY),
            repeat_idx=int(data.get("repeat_idx", 1)),
            parent_unit_id=data.get("parent_unit_id"),
            board_protocol=data.get("board_protocol"),
            step_index=_opt_int(data.get("step_index")),
            step_name=data.get("step_name"),
            git_dirty=bool(data.get("git_dirty", False)),
            segment_commits=tuple(str(c) for c in data.get("segment_commits", ())),
            version_drift=bool(data.get("version_drift", False)),
            resumed=bool(data.get("resumed", False)),
            resume_count=int(data.get("resume_count", 0)),
            hold_count=int(data.get("hold_count", 0)),
            degraded=bool(data.get("degraded", False)),
            available_workers_count=_opt_int(data.get("available_workers_count")),
            isolated_workers=tuple(str(w) for w in data.get("isolated_workers", ())),
            isolation_reasons={str(k): str(v) for k, v in (data.get("isolation_reasons") or {}).items()},
            endpoint=data.get("endpoint"),
            protocol=data.get("protocol"),
            reasoning_effort=data.get("reasoning_effort"),
            reasoning_summary=data.get("reasoning_summary"),
            network_policy=data.get("network_policy"),
            agent_network_mode=data.get("agent_network_mode"),
            verifier_network_mode=data.get("verifier_network_mode"),
            agent_allow_internet=_opt_bool(data.get("agent_allow_internet")),
            verifier_allow_internet=_opt_bool(data.get("verifier_allow_internet")),
            observed_models=tuple(str(m) for m in data.get("observed_models", ())),
            observed_system_fingerprints=tuple(str(f) for f in data.get("observed_system_fingerprints", ())),
            observed_service_tiers=tuple(str(t) for t in data.get("observed_service_tiers", ())),
            host_load_start=dict(raw_host_start) if isinstance(raw_host_start, dict) else None,
            host_load_end=dict(raw_host_end) if isinstance(raw_host_end, dict) else None,
            per_worker=tuple(dict(w) for w in data.get("per_worker", ()) if isinstance(w, dict)),
            trunk_provenance=dict(data.get("trunk_provenance") or {}),
            traceability=dict(data.get("traceability") or {}),
            pf_evidence=dict(raw_pf_ev) if isinstance(raw_pf_ev, dict) else None,
            multi_step=dict(raw_multi_step) if isinstance(raw_multi_step, dict) else None,
        )

    @classmethod
    def from_json(cls, raw: str) -> SummaryMetrics:
        return cls.from_dict(json.loads(raw))


class SubmissionType(StrEnum):
    """Canonical classification of why a submission snapshot was sealed."""

    OFFICIAL_FINALIZED = "official_finalized"
    OFFICIAL_STEP_TIMEOUT = "official_step_timeout"
    PROVISIONAL_CAP = "provisional_cap"
    LEGACY_UNKNOWN = "legacy_unknown"


def resolve_submission_type(
    *,
    cap_reached: bool = False,
    step_timeout_reached: bool = False,
    is_finalized: bool = True,
) -> SubmissionType:
    if cap_reached:
        return SubmissionType.PROVISIONAL_CAP
    if step_timeout_reached:
        return SubmissionType.OFFICIAL_STEP_TIMEOUT
    if is_finalized:
        return SubmissionType.OFFICIAL_FINALIZED
    return SubmissionType.LEGACY_UNKNOWN


def valid_step_reward(verified: object, reward: object) -> bool:
    return verified is True and type(reward) in (int, float) and math.isfinite(reward)


def step_submission_type(rec: Mapping[str, Any]) -> SubmissionType:
    """Explicit cap evidence takes precedence even on older, contradictory reports."""
    kind = rec.get("submission_type")
    reason = rec.get("closure_reason")
    status = rec.get("status")
    if rec.get("cap_reached") or status == "cap_reached" or reason == "wall_timeout":
        return SubmissionType.PROVISIONAL_CAP
    if reason and reason not in ("step_timeout", "finalized"):
        return SubmissionType.LEGACY_UNKNOWN
    if kind is not None:
        try:
            return SubmissionType(kind)
        except ValueError:
            return SubmissionType.LEGACY_UNKNOWN
    if reason == "step_timeout" or rec.get("step_timeout_reached") or status == "step_timeout":
        return SubmissionType.OFFICIAL_STEP_TIMEOUT
    if reason == "finalized" or (not reason and status in ("completed", "min_reward_failed")):
        return SubmissionType.OFFICIAL_FINALIZED
    return SubmissionType.LEGACY_UNKNOWN


def normalize_step_result(record: Mapping[str, Any], pass_threshold: float) -> dict[str, Any]:
    """Keep accounting on every attempt, expose score fields only for settled official steps."""
    rec = dict(record)
    kind = step_submission_type(rec)
    rec["submission_type"] = str(kind)
    cap = kind == SubmissionType.PROVISIONAL_CAP
    unknown = kind == SubmissionType.LEGACY_UNKNOWN
    rec["execution_status"] = "paused" if cap else ("unknown" if unknown else "closed")
    valid = (
        not (cap or unknown)
        and rec.get("status") in (None, "completed", "step_timeout", "min_reward_failed")
        and rec.get("verification_status") in (None, "verified")
        and rec.get("score_integrity") in (None, "valid")
        and valid_step_reward(rec.get("verified"), rec.get("reward"))
    )
    rec["score_eligible"] = valid
    if valid:
        floor = rec.get("min_reward")
        failed = valid_step_reward(True, floor) and rec["reward"] < floor
        rec.update(
            verification_status="verified",
            score_integrity="valid",
            passed=rec["reward"] >= pass_threshold,
            min_reward_failed=failed,
        )
        rec["status"] = (
            "min_reward_failed"
            if failed
            else ("step_timeout" if kind == SubmissionType.OFFICIAL_STEP_TIMEOUT else "completed")
        )
    else:
        if cap:
            if valid_step_reward(rec.get("verified"), rec.get("reward")):
                rec["diagnostic_reward"] = rec["reward"]
            rec.update(
                status="cap_reached",
                cap_reached=True,
                verification_status="not_requested",
                score_integrity="not_applicable",
            )
            if "diagnostic_reward" in rec:
                rec["verification_status"] = "diagnostic"
        elif unknown:
            rec.update(verification_status="unknown", score_integrity="legacy_unknown")
        else:
            rec.update(status="verification_pending", verification_status="pending", score_integrity="unverified")
        rec.update(reward=None, verified=False, passed=False, min_reward_failed=False)
    return rec


def chain_outcome(summary: Mapping[str, Any], *, cap_reached: bool) -> OutcomeMetrics:
    """The full-chain reward is never inferred from a prefix or the last attempt."""
    reward = summary.get("chain_mean_reward")
    settled = [r for r in summary.get("steps", []) if r.get("score_eligible")]
    return OutcomeMetrics(
        reward=reward,
        verified=reward is not None,
        cap_reached=cap_reached,
        **{
            key: sum(int(r.get(key) or 0) for r in settled)
            for key in ("ctrf_passed", "ctrf_failed", "ctrf_skipped", "ctrf_total")
        },
    )


def chain_cost(cost: CostTimingMetrics) -> dict[str, Any]:
    return {
        key: getattr(cost, key)
        for key in (
            "total_tokens",
            "total_tokens_complete",
            "billed_cost_usd",
            "estimated_cost_usd",
            "usage_complete",
            "cost_complete",
        )
    }


def chain_progress(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Bounded, identical score projection for run_state and both CLI modes."""
    return {
        key: summary.get(key)
        for key in (
            "total_steps",
            "selected_steps",
            "completed_steps",
            "verified_steps",
            "passed_steps",
            "chain_mean_reward",
            "partial_mean_reward",
            "full_chain_pass",
            "stopped_by_min_reward",
            "stop_reason",
            "score_integrity",
            "provisional_steps",
            "pending_steps",
        )
    }


def build_multi_step_summary(
    step_results: Sequence[Mapping[str, Any]],
    *,
    total_steps: int,
    selected_steps: int | None = None,
    reward_strategy: str = "mean",
    pass_threshold: float = 1.0,
    stopped_early: bool = False,
    stopped_by_min_reward: bool = False,
    stop_reason: str | None = None,
) -> dict[str, Any]:
    """Build the canonical Multi-step-SWE chain summary shared across N=1 and N=3 (TB4-R3-4.1 §5.2)."""
    steps_list = [normalize_step_result(r, pass_threshold) for r in step_results]
    total = max(0, int(total_steps))
    selected = max(0, int(selected_steps)) if selected_steps is not None else total
    by_index = {}
    for pos, rec in enumerate(steps_list, 1):
        index = rec.get("step_index", pos)
        if type(index) is int and 1 <= index <= total:
            by_index[index] = rec
    settled = [r for r in by_index.values() if r["score_eligible"]]
    completed_steps = verified_steps = len(settled)
    verified_rewards = [float(r["reward"]) for r in settled]
    passed_steps = sum(r["passed"] for r in settled)
    stopped_by_min_reward = any(r["min_reward_failed"] for r in settled)
    provisional = sum(r["submission_type"] == SubmissionType.PROVISIONAL_CAP for r in by_index.values())
    pending = len(by_index) - completed_steps - provisional
    unknown = any(r["submission_type"] == SubmissionType.LEGACY_UNKNOWN for r in steps_list)
    complete = total > 0 and completed_steps == total
    full_chain_pass = False if stopped_by_min_reward else (passed_steps == total if complete else None)
    chain_mean_reward = sum(verified_rewards) / total if complete else None
    if not stopped_by_min_reward and stop_reason and "min_reward" in stop_reason:
        stop_reason = None

    partial_mean_reward: float | None = (sum(verified_rewards) / verified_steps) if verified_steps > 0 else None

    return {
        "score_integrity": "legacy_unknown" if unknown else ("unverified" if pending else "valid"),
        "provisional_steps": provisional,
        "pending_steps": pending,
        "reward_strategy": str(reward_strategy or "mean"),
        "pass_threshold": float(pass_threshold),
        "total_steps": total,
        "selected_steps": selected,
        "completed_steps": completed_steps,
        "verified_steps": verified_steps,
        "passed_steps": passed_steps,
        "full_chain_pass": full_chain_pass,
        "chain_mean_reward": chain_mean_reward,
        "partial_mean_reward": partial_mean_reward,
        "stopped_early": bool(stopped_early or stopped_by_min_reward or provisional or pending),
        "stopped_by_min_reward": bool(stopped_by_min_reward),
        "stop_reason": stop_reason,
        "steps": steps_list,
    }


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


# Optional session extension. Never part of the resume integrity gate.
CACHE_OBSERVATION_VERSION = 1
