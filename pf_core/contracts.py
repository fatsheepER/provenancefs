"""Cross-module core contracts for ProvenanceFS v2.

This module is the single source of truth for:
- 3-tier storage classification (Tier 1 Source, Tier 2 Artifact, Tier 3 Scratch)
- Container mount paths, environment variables, and limits shared with C11 `native/`
- Line-delimited JSON UDS RPC wire frames (request, cancel, response)
- `pf-trace` JSONL syscall/command observation event frames
- Core lineage, staleness, dead-end, and passive-notice value types

Any change to persisted schema constants or wire frames here MUST be checked
against `native/`, `pf_runner/contracts.py`, and `~/codes/swe-milestone-watch/contracts.py`.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from pathlib import PurePosixPath
from typing import Any

# ---------------------------------------------------------------------------
# Schema & wire protocol versions
# ---------------------------------------------------------------------------

CHECKPOINT_SCHEMA_VERSION = "pf.tree.v1"
STORE_SCHEMA_VERSION = "pf.store.v2"
RPC_SCHEMA_VERSION = "pf.rpc.v2"
PF_TRACE_SCHEMA_VERSION = "pf.trace.v4"
PF_TRACE_LEGACY_SCHEMA_VERSION = "pf.trace.v2"
PF_TRACE_SUPPORTED_SCHEMA_VERSIONS = frozenset({PF_TRACE_SCHEMA_VERSION, "pf.trace.v3", PF_TRACE_LEGACY_SCHEMA_VERSION})

HANDLE_NUMBERING_MODE_META_KEY = "handle_numbering_mode"
HANDLE_NUMBERING_MODE_SPLIT_V1 = "split_v1"
HANDLE_NUMBERING_MODE_LEGACY = "legacy"

# ---------------------------------------------------------------------------
# Container paths, environment variables, and limits (shared with native/)
# ---------------------------------------------------------------------------

CONTAINER_BIN_DIR = "/e2e_workspace/bin"
CONTAINER_PF_BIN = f"{CONTAINER_BIN_DIR}/pf"
CONTAINER_BOARD_BIN = f"{CONTAINER_BIN_DIR}/board"
CONTAINER_FSOP_BIN = f"{CONTAINER_BIN_DIR}/pf-fsop"
CONTAINER_TRACE_BIN = f"{CONTAINER_BIN_DIR}/pf-trace"

PF_RPC_DIR = "/e2e_workspace/pf-rpc"
PF_RPC_SOCK = f"{PF_RPC_DIR}/pf.sock"
BOARD_RPC_DIR = "/e2e_workspace/board-rpc"
BOARD_RPC_SOCK = f"{BOARD_RPC_DIR}/board.sock"
PF_TRACE_DIR = "/e2e_workspace/pf-trace"
PF_SHARED_DIR = "/e2e_workspace/pf-shared"

PF_RPC_SOCK_ENV = "PF_RPC_SOCK"
BOARD_RPC_SOCK_ENV = "PF_BOARD_SOCK"
PF_ATTEMPT_ENV = "PF_ATTEMPT_ID"
PF_SESSION_ENV = "PF_SESSION_ID"
PF_EXEC_TOKEN_ENV = "PF_EXEC_TOKEN"
PF_TRACE_ACTIVE_ENV = "PF_TRACE_ACTIVE"
PF_WORKSPACE_ROOT_ENV = "PF_WORKSPACE_ROOT"
PF_SHARED_DIR_ENV = "PF_SHARED_DIR"

DEFAULT_MAX_TEXT_BYTES = 2 * 1024 * 1024  # 2 MiB Tier 1 vs Tier 2 boundary
MAX_AT_BASE_STDIN_BYTES = 512 * 1024  # 512 KiB bounded stdin for `pf run --at-base`
MAX_RPC_REQUEST_BYTES = 1024 * 1024  # 1 MiB hard cap on a single RPC line
RPC_CANCEL_GRACE_SECONDS = 2.0
DEAD_END_AUTOSILENCE_TRUNK_ADVANCES = 2

STORE_DB_FILENAME = "store.sqlite3"
CAS_ROOT_RELPATH = "cas/sha256"
SHARED_DIRNAME = "shared"

# Required store.sqlite3 tables verified by read-only monitors (swe-watch).
STORE_REQUIRED_TABLES: dict[str, frozenset[str]] = {
    "events": frozenset({"id", "session", "op", "path"}),
    "versions": frozenset({"path", "version", "tier", "sha256"}),
    "activities": frozenset({"act_id", "session_id", "cmd", "cwd", "exit_code", "duration_ms"}),
    "pf_dead_ends": frozenset({"dead_end_id", "session_id", "base_pub", "note", "created_at"}),
}

# Incremental v2 satellite tables (not in STORE_REQUIRED_TABLES to keep older stores and
# swe-milestone-watch backward-compatible):
# - pf_sync_events(id, session_id, from_basis, to_basis, pulled_count, merged_count,
#   conflict_count, state, created_at)
# - pf_conflict_events(id, session_id, op, from_basis, head_pub, conflict_count,
#   paths_json, kinds_json, created_at)
# - pf_artifact_inputs(act_id, artifact_path, artifact_version, input_path, input_version) [legacy read-compat]
# - pf_artifact_input_groups(act_id, input_group, input_path, input_version)
# - pf_test_inputs(act_id, test_group, input_path, input_version)
# - pf_activity_read_observations(act_id, path, kind, version, first_ts_ns) [TB4-R3-7.7]
# - activities.read_evidence: `ReadEvidence` value; NULL on rows recorded before TB4-R3-7.7
#   (those rows used legacy open-implies-read semantics and are never re-tagged).
# - activities.input_completeness: `InputCompleteness` value (`observed` | `confirmed_empty` |
#   `partial` | `unobserved`); NULL on rows recorded before TB4-R4-2.1 (never backfilled).
# - activities.workspace_scope: `WorkspaceScope` value (`in_tree` | `foreign_tree` |
#   `snapshot_isolated` | `unknown`); NULL on rows recorded before TB4-R4-2.1 (never backfilled).
# - pf_activity_test_cases.scope includes build (not a test execution). verification is
#   nullable JSON (conditions, checks, inputs, execution). NULL means no stage proof.
#   reported_nodeid preserves the logical target on repeated same-command storage keys.
# - pf_activity_test_cases.input_completeness: per-test-case `InputCompleteness` value; NULL on
#   rows recorded before TB4-R4-2.1 (never backfilled).
# - pf_activity_test_cases.definition_resolution: `DefinitionResolution` value (`framework_direct` |
#   `unique_build_resolved` | `unknown`); NULL on rows recorded before TB4-R4-2.2 (never backfilled).
# - pf_activity_test_cases.workspace_scope: per-test-case `WorkspaceScope` value (`in_tree` |
#   `foreign_tree` | `snapshot_isolated` | `unknown`); NULL on rows recorded before TB4-R4-2.2.
# - pf_stale_notice_events.(event_id, delivery_state, target_fingerprint, delivered_at_ns,
#   channel, suppressed_count, ignored_count, logical_id, call_id): additive 3-stage notice
#   delivery and suppression accounting columns (TB4-R4-4.1); NULL on pre-R4 rows.
# - pf_notice_deliveries.(event_id, delivery_state, delivered_at_ns): additive 3-stage passive
#   notice delivery tracking (TB4-R4-4.1); NULL on pre-R4 rows.
# - pf_stale_notice_targets(session_id, target_key, basis_act_id, drift_fingerprint, event_id,
#   delivery_state, drifts_json, attempt_id, logical_id, call_id, created_at_ns, delivered_at_ns):
#   per-recipient stale-risk deduplication ledger (TB4-R4-4.1).

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DEAD_END_ID_RE = re.compile(r"^d[1-9][0-9]*$")


# ---------------------------------------------------------------------------
# Validation and normalization helpers
# ---------------------------------------------------------------------------


def validate_identifier(value: str, *, field_name: str = "id") -> str:
    """Validate a cross-module identifier (run_id, session_id, attempt_id, worker_id)."""
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ValueError(f"invalid {field_name}: {value!r}")
    return value


def validate_sha256(digest: str) -> str:
    """Validate a lowercase 64-hex SHA-256 digest."""
    if not isinstance(digest, str) or not _SHA256_RE.match(digest):
        raise ValueError(f"invalid sha256 digest: {digest!r}")
    return digest


def cas_relpath_for_sha256(digest: str) -> str:
    """Return the canonical two-level sharded CAS relative path for a SHA-256 digest."""
    clean = validate_sha256(digest)
    return f"{CAS_ROOT_RELPATH}/{clean[:2]}/{clean[2:4]}/{clean}"


def normalize_relpath(path: str, *, allow_root: bool = False) -> str:
    """Normalize without '..' escape. Scopes may opt into the workspace root key '/'."""
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError(f"invalid relative path: {path!r}")
    stripped = path.lstrip("/")
    if not stripped and not allow_root:
        raise ValueError(f"path resolves to workspace root, not a file: {path!r}")
    parts: list[str] = []
    for part in PurePosixPath(stripped).parts:
        if part in ("", "."):
            continue
        if part == "..":
            if not parts:
                raise ValueError(f"path escapes workspace root: {path!r}")
            parts.pop()
        else:
            parts.append(part)
    if not parts:
        if allow_root:
            return "/"
        raise ValueError(f"path resolves to workspace root: {path!r}")
    return "/".join(parts)


# ---------------------------------------------------------------------------
# 3-Tier storage and policy contracts
# ---------------------------------------------------------------------------


class Tier(IntEnum):
    """Three-tier ProvenanceFS v2 file classification."""

    SOURCE = 1  # UTF-8 text <= 2 MiB; chunk-deduped + AST symbol deltas
    ARTIFACT = 2  # Binary / derived outputs / > 2 MiB; Btrfs reflink CAS + first-class lineage
    SCRATCH = 3  # Ephemeral caches/build junk; local pass-through, excluded from lineage

    @property
    def label(self) -> str:
        return self.name.lower()


class PolicySource(StrEnum):
    """Precedence layers for pf.toml classification (BUILTIN < HOST_TASK < REPO_PF_TOML)."""

    BUILTIN = "builtin"
    HOST_TASK = "host_task"
    REPO_PF_TOML = "repo_pf_toml"


class PassiveNoticeKind(StrEnum):
    """Four bounded, high-SNR passive pf_context reminder channels."""

    PEER_UPDATE = "peer_update"
    FILE_NOTE = "file_note"
    DEAD_END = "dead_end"
    IN_FLIGHT = "in_flight"


class NoticeDeliveryState(StrEnum):
    """Three-stage delivery lifecycle and suppression accounting for notices (TB4-R4-1.3 / 4.1).

    - `GENERATED`: CLI or `FileQueries` created the notice and persisted a stable `event_id`.
    - `SELECTED_FOR_REQUEST`: Host runner attached the receipt / `pf_context` carrying `event_id`
      into an outbound LLM request payload.
    - `DELIVERED`: Outbound LLM request returned `status='ok'` and host atomically confirmed
      receipt (reusing the same `event_id` across crash/retry).
    - `SUPPRESSED_DEDUP`: Candidate automatic reminder was suppressed because the exact
      `(recipient, target, basis, drift_fingerprint)` was already surfaced in the active cycle.
    - `IGNORED_NOT_ELIGIBLE`: Candidate was ineligible for proactive delivery (e.g., silent
      discard without `-m`, or Tier B local-only outside trunk dirs on automatic mutation).
    - `UNKNOWN`: Delivery into an accepted LLM turn could not be verified (e.g., legacy row
      without `event_id`/`delivery_state`). Never counted as delivered.
    """

    GENERATED = "generated"
    SELECTED_FOR_REQUEST = "selected_for_request"
    DELIVERED = "delivered"
    SUPPRESSED_DEDUP = "suppressed_dedup"
    IGNORED_NOT_ELIGIBLE = "ignored_not_eligible"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class CasObjectRef:
    """Metadata pointer stored in SQLite for a Tier 2 CAS artifact."""

    path: str
    sha256: str
    size: int
    mtime_ns: int

    def __post_init__(self) -> None:
        normalize_relpath(self.path)
        validate_sha256(self.sha256)
        if self.size < 0:
            raise ValueError(f"size must be non-negative: {self.size}")
        if self.mtime_ns < 0:
            raise ValueError(f"mtime_ns must be non-negative: {self.mtime_ns}")

    @property
    def cas_relpath(self) -> str:
        return cas_relpath_for_sha256(self.sha256)


def format_version_tag(version: int, *, is_draft: bool = False) -> str:
    """Format a version tag suffix (`@vN` for trunk/legacy, `@~N` for private drafts)."""
    return f"@~{int(version)}" if is_draft else f"@v{int(version)}"


def format_version_handle(path: str, version: int, *, is_draft: bool = False) -> str:
    """Format a canonical version handle (`path@vN` for trunk/legacy, `path@~N` for private drafts)."""
    return f"{path}{format_version_tag(version, is_draft=is_draft)}"


@dataclass(frozen=True, slots=True)
class VersionedPathRef:
    """First-class version handle for Tier 1 source or Tier 2 artifact."""

    path: str
    version: int
    tier: Tier
    sha256: str | None = None
    is_draft: bool = False

    def __post_init__(self) -> None:
        normalize_relpath(self.path)
        if self.version < 0:
            raise ValueError(f"version must be >= 0: {self.version}")
        if self.tier == Tier.SCRATCH:
            raise ValueError("Tier.SCRATCH objects cannot have version handles")
        if self.sha256 is not None:
            validate_sha256(self.sha256)

    @property
    def handle(self) -> str:
        return format_version_handle(self.path, self.version, is_draft=self.is_draft)


@dataclass(frozen=True, slots=True)
class StaleArtifactRecord:
    """Non-blocking staleness derivation for a Tier 2 derived artifact."""

    artifact_path: str
    artifact_version: int
    producer_act_id: str
    input_path: str
    built_from_version: int
    current_version: int
    is_draft: bool = False
    built_from_is_draft: bool = False
    current_is_draft: bool = False

    def format_compact(self) -> str:
        art_handle = format_version_handle(self.artifact_path, self.artifact_version, is_draft=self.is_draft)
        built_handle = format_version_handle(
            self.input_path, self.built_from_version, is_draft=self.built_from_is_draft
        )
        cur_tag = format_version_tag(self.current_version, is_draft=self.current_is_draft)
        return f"{art_handle} (from {built_handle}, now {cur_tag})"


@dataclass(frozen=True, slots=True)
class DeadEndRecord:
    """Persisted `pf discard` dead-end branch record (`pf_dead_ends` table)."""

    dead_end_id: str
    session_id: str
    base_pub: int
    target_paths: tuple[str, ...]
    touched_symbols: tuple[str, ...]
    last_failed_act_id: str | None
    last_exit_code: int | None
    diff_blob_sha256: str | None
    note: str
    created_at: str

    def __post_init__(self) -> None:
        if not _DEAD_END_ID_RE.match(self.dead_end_id):
            raise ValueError(f"invalid dead_end_id: {self.dead_end_id!r}")
        validate_identifier(self.session_id, field_name="session_id")
        if self.base_pub < 0:
            raise ValueError(f"base_pub must be >= 0: {self.base_pub}")
        for rel in self.target_paths:
            normalize_relpath(rel)
        if self.diff_blob_sha256 is not None:
            validate_sha256(self.diff_blob_sha256)

    @property
    def eligible_for_passive_notice(self) -> bool:
        """Only explicit `-m` notes enter passive reminders; silent discards remain query-only."""
        return bool(self.note.strip())


# ---------------------------------------------------------------------------
# UDS RPC wire frames (C11 pf/board <-> Python host servers)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RpcRequestFrame:
    """Line-delimited JSON request sent by C11 `pf` or `board` over AF_UNIX."""

    argv: tuple[str, ...]
    cwd: str
    attempt_id: str | None = None
    session_id: str | None = None
    worker_id: str | None = None
    stdin_b64: str | None = None
    schema_version: str = RPC_SCHEMA_VERSION
    request_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.argv, tuple) or not all(isinstance(a, str) for a in self.argv):
            raise ValueError("argv must be a tuple of strings")
        if not isinstance(self.cwd, str):
            raise ValueError("cwd must be a string")
        if self.request_id is not None:
            validate_identifier(self.request_id, field_name="request_id")
        if self.attempt_id is not None:
            validate_identifier(self.attempt_id, field_name="attempt_id")
        if self.session_id is not None:
            validate_identifier(self.session_id, field_name="session_id")
        if self.worker_id is not None:
            validate_identifier(self.worker_id, field_name="worker_id")
        if self.stdin_b64 is not None:
            raw = base64.b64decode(self.stdin_b64.encode("ascii"), validate=True)
            if len(raw) > MAX_AT_BASE_STDIN_BYTES:
                raise ValueError(f"stdin payload exceeds {MAX_AT_BASE_STDIN_BYTES} bytes")

    def decode_stdin(self) -> bytes | None:
        if self.stdin_b64 is None:
            return None
        return base64.b64decode(self.stdin_b64.encode("ascii"), validate=True)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "argv": list(self.argv),
            "cwd": self.cwd,
        }
        if self.attempt_id is not None:
            payload["attempt_id"] = self.attempt_id
        if self.request_id is not None:
            payload["request_id"] = self.request_id
        if self.session_id is not None:
            payload["session_id"] = self.session_id
        if self.worker_id is not None:
            payload["worker_id"] = self.worker_id
        if self.stdin_b64 is not None:
            payload["stdin_b64"] = self.stdin_b64
        return payload

    def to_jsonl(self) -> bytes:
        line = (json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        if len(line) > MAX_RPC_REQUEST_BYTES:
            raise ValueError(f"RPC request frame exceeds {MAX_RPC_REQUEST_BYTES} bytes")
        return line

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RpcRequestFrame:
        raw_argv = data.get("argv")
        if not isinstance(raw_argv, list) or not all(isinstance(x, str) for x in raw_argv):
            raise ValueError("RPC request requires string list 'argv'")
        # Accept legacy 'attempt' key alongside canonical 'attempt_id'.
        attempt_id = data.get("attempt_id", data.get("attempt"))
        return cls(
            argv=tuple(raw_argv),
            cwd=str(data.get("cwd", "")),
            attempt_id=attempt_id if attempt_id else None,
            request_id=data.get("request_id"),
            session_id=data.get("session_id") or None,
            worker_id=data.get("worker_id") or None,
            stdin_b64=data.get("stdin_b64") or None,
            schema_version=str(data.get("schema_version", RPC_SCHEMA_VERSION)),
        )


@dataclass(frozen=True, slots=True)
class RpcCancelFrame:
    """Explicit cancel frame sent by C11 `pf` on SIGTERM/SIGINT while socket stays open."""

    cancel: bool = True
    signal: int | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if not self.cancel:
            raise ValueError("RpcCancelFrame.cancel must be True")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"cancel": True}
        if self.signal is not None:
            payload["signal"] = self.signal
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    def to_jsonl(self) -> bytes:
        return (json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RpcCancelFrame:
        if data.get("cancel") is not True:
            raise ValueError("not a cancel frame")
        sig = data.get("signal")
        if sig is not None and not isinstance(sig, int):
            raise ValueError(f"invalid signal: {sig!r}")
        reason = data.get("reason")
        return cls(cancel=True, signal=sig, reason=str(reason) if reason is not None else None)


def _encode_rpc_stream_bytes(raw: bytes) -> tuple[str, str | None]:
    """Encode raw stdout/stderr bytes for JSONL RPC without corrupting binary payloads.

    Valid UTF-8 text without NUL bytes stays in the plain `stdout`/`stderr` JSON field
    for zero overhead and full wire compatibility. Binary payloads (containing NUL bytes
    or invalid UTF-8 sequences, e.g. `git show <ref>:data/erp.db`) use lossless base64
    in `stdout_b64`/`stderr_b64`.
    """
    if not raw:
        return "", None
    if b"\x00" not in raw:
        try:
            return raw.decode("utf-8"), None
        except UnicodeDecodeError:
            pass
    return "", base64.b64encode(raw).decode("ascii")


@dataclass(frozen=True, slots=True)
class RpcResponseFrame:
    """Line-delimited JSON response returned by host UDS RPC server."""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    cancelled: bool = False
    schema_version: str = RPC_SCHEMA_VERSION
    stdout_b64: str | None = None
    stderr_b64: str | None = None

    def __post_init__(self) -> None:
        if self.stdout_b64 is not None:
            base64.b64decode(self.stdout_b64.encode("ascii"), validate=True)
        if self.stderr_b64 is not None:
            base64.b64decode(self.stderr_b64.encode("ascii"), validate=True)

    @classmethod
    def from_raw_bytes(
        cls,
        *,
        exit_code: int,
        stdout: bytes = b"",
        stderr: bytes = b"",
        cancelled: bool = False,
        schema_version: str = RPC_SCHEMA_VERSION,
    ) -> RpcResponseFrame:
        out_str, out_b64 = _encode_rpc_stream_bytes(stdout)
        err_str, err_b64 = _encode_rpc_stream_bytes(stderr)
        return cls(
            exit_code=exit_code,
            stdout=out_str,
            stderr=err_str,
            cancelled=cancelled,
            schema_version=schema_version,
            stdout_b64=out_b64,
            stderr_b64=err_b64,
        )

    def stdout_bytes(self) -> bytes:
        if self.stdout_b64 is not None:
            return base64.b64decode(self.stdout_b64.encode("ascii"), validate=True)
        return self.stdout.encode("utf-8")

    def stderr_bytes(self) -> bytes:
        if self.stderr_b64 is not None:
            return base64.b64decode(self.stderr_b64.encode("ascii"), validate=True)
        return self.stderr.encode("utf-8")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "cancelled": self.cancelled,
        }
        if self.stdout_b64 is not None:
            payload["stdout_b64"] = self.stdout_b64
        if self.stderr_b64 is not None:
            payload["stderr_b64"] = self.stderr_b64
        return payload

    def to_jsonl(self) -> bytes:
        return (json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")

    @classmethod
    def from_jsonl(cls, raw: bytes | str) -> RpcResponseFrame:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        data = json.loads(text)
        if not isinstance(data, dict) or "exit_code" not in data:
            raise ValueError("invalid RPC response frame")
        raw_out_b64 = data.get("stdout_b64")
        raw_err_b64 = data.get("stderr_b64")
        if raw_out_b64 is not None and not isinstance(raw_out_b64, str):
            raise ValueError("invalid stdout_b64 in RPC response frame")
        if raw_err_b64 is not None and not isinstance(raw_err_b64, str):
            raise ValueError("invalid stderr_b64 in RPC response frame")
        return cls(
            exit_code=int(data["exit_code"]),
            stdout=str(data.get("stdout", "")),
            stderr=str(data.get("stderr", "")),
            cancelled=bool(data.get("cancelled", False)),
            schema_version=str(data.get("schema_version", RPC_SCHEMA_VERSION)),
            stdout_b64=raw_out_b64,
            stderr_b64=raw_err_b64,
        )


def parse_rpc_client_frame(raw: bytes | str) -> RpcRequestFrame | RpcCancelFrame:
    """Parse a single line-delimited JSON frame sent by a container RPC client."""
    raw_bytes = raw.encode("utf-8") if isinstance(raw, str) else raw
    if len(raw_bytes) > MAX_RPC_REQUEST_BYTES:
        raise ValueError(f"RPC client frame exceeds {MAX_RPC_REQUEST_BYTES} bytes")
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("RPC frame must be a JSON object")
    if data.get("cancel") is True:
        return RpcCancelFrame.from_dict(data)
    return RpcRequestFrame.from_dict(data)


# ---------------------------------------------------------------------------
# pf-trace JSONL event frame contract (native/pf-trace -> pf_core/observer.py)
# ---------------------------------------------------------------------------


class TraceEventKind(StrEnum):
    """Structured event kinds emitted by C11 `pf-trace`.

    `pf.trace.v3` adds `read` (a read syscall on a traced descriptor; `extra.result` is
    `data` only when the syscall returned more than 0 bytes) and `map` (mmap of a traced
    descriptor, an observation that never implies content was read).
    """

    PIPE = "pipe"
    CMD_START = "cmd_start"
    OPEN = "open"
    READ = "read"
    MAP = "map"
    RENAME = "rename"
    UNLINK = "unlink"
    EXEC = "exec"
    PROC_EXIT = "proc_exit"
    CMD_END = "cmd_end"
    TRUNCATED = "truncated"


class ReadEvidence(StrEnum):
    """How a command's read edges were established (persisted in `activities.read_evidence`).

    - `SYSCALL`: `pf.trace.v3`; a read edge requires a read syscall that returned > 0 bytes
      (or an `exec`), attributed to the reading process through tracer-side fd identity.
    - `LEGACY_OPEN`: `pf.trace.v2` (or a synthetic observation without a v3 trace); every
      `O_RDONLY` / `O_RDWR` open counted as a read. Kept verbatim and never upgraded.
    """

    SYSCALL = "syscall"
    LEGACY_OPEN = "legacy_open"


class InputCompleteness(StrEnum):
    """Four-state input observation completeness for an activity or test unit.

    - `OBSERVED`: >= 1 proven workspace causal read recorded with no truncation, malformed
      trace lines, `MAP`/`UNPROVEN` read observation, or unseparated compound-command
      sub-operation pollution.
    - `CONFIRMED_EMPTY`: Complete untruncated `pf.trace.v3` / `pf.trace.v4` lifecycle
      (`CMD_START` + `CMD_END`, `malformed_lines == 0`, no `TRUNCATED`, no `MAP`/`UNPROVEN`,
      `read_evidence == "syscall"`) proving 0 workspace input reads.
    - `PARTIAL`: Observation present but incomplete — truncated/malformed trace, `MAP`/
      `UNPROVEN` read observation, uncertain artifact lineage, incomplete trace lifecycle,
      or unseparated compound shell command whose reads remain at the activity layer.
    - `UNOBSERVED`: No valid `pf-trace` stream (untraced command, synthetic 0-read
      observation without trace, or legacy SQLite row with NULL evidence).
    """

    OBSERVED = "observed"
    CONFIRMED_EMPTY = "confirmed_empty"
    PARTIAL = "partial"
    UNOBSERVED = "unobserved"


class WorkspaceScope(StrEnum):
    """Execution tree scope for an activity or test record.

    - `IN_TREE`: Executed against the session's active workspace tree.
    - `FOREIGN_TREE`: Executed against an external directory/copy outside the session's
      active workspace tree.
    - `SNAPSHOT_ISOLATED`: Executed via isolated snapshot (`pf run --at-base`, `--at PUB`,
      `--at cp:prev`); never overwrites active-tree conclusions.
    - `UNKNOWN`: Legacy row or incomplete provenance where tree scope cannot be established.
    """

    IN_TREE = "in_tree"
    FOREIGN_TREE = "foreign_tree"
    SNAPSHOT_ISOLATED = "snapshot_isolated"
    UNKNOWN = "unknown"


class DefinitionResolution(StrEnum):
    """How a test case's definition `file_path` was established (`pf_activity_test_cases.definition_resolution`).

    - `FRAMEWORK_DIRECT`: Test framework natively emitted the definition file path
      (e.g. `pytest`, `vitest`, `jest`, `cargo test` crate/integration/doctest target,
      explicit `standalone_script`, or explicit `.py` target to `unittest`).
    - `UNIQUE_BUILD_RESOLVED`: Test parser plugin uniquely resolved the definition file
      from the actual observed read/build file set of that execution (e.g. `go_test`
      uniquely matching a test function across observed `*_test.go` files in the package).
    - `UNKNOWN`: Definition file could not be uniquely resolved (multi-match ambiguity,
      same-name package ambiguity, dynamic/generated test name, uncertain build condition,
      external copy outside workspace, suite-level aggregate, or legacy NULL `file_path`).
    """

    FRAMEWORK_DIRECT = "framework_direct"
    UNIQUE_BUILD_RESOLVED = "unique_build_resolved"
    UNKNOWN = "unknown"


class CoverageStatus(StrEnum):
    """Seven-state orthogonal current-target verification status (TB4-R4-1.3 / TB4-R4-3.1).

    - `VERIFIED_CLEAN`: Live target has a valid in-tree (or shareable peer) trusted passing
      record whose proven causal inputs match current live versions (content + exec bit)
      with no superseding failure.
    - `STALE`: Live target has a valid historical record and >= 1 proven direct or transitive
      causal input changed or was deleted. Non-blocking; does not imply failure.
    - `FAILED`: Live target's latest covering in-tree execution on current non-drifted inputs
      exited with `fail` or `error`. Higher priority than `verified_clean`; never masked by
      foreign-tree passes.
    - `UNVERIFIED`: Live target has no recorded test or artifact verification covering it.
      Explicitly distinct from `verified_clean`.
    - `UNKNOWN`: Coverage cannot be established due to unknown definition location,
      unobserved/legacy NULL evidence, or ambiguous scope. Never masquerades as `verified_clean`.
    - `PARTIAL`: Only a subset of targets or inputs was observed with full causality, or
      producer ambiguity remains alongside verified items.
    - `RETIRED`: Proven-deleted test definition or deleted/renamed artifact. Exits active
      reminders and live impact while historical `aN` records remain queryable.
    """

    VERIFIED_CLEAN = "verified_clean"
    STALE = "stale"
    FAILED = "failed"
    UNVERIFIED = "unverified"
    UNKNOWN = "unknown"
    PARTIAL = "partial"
    RETIRED = "retired"


class ReadObservationKind(StrEnum):
    """Per-path evidence that did not produce an exact read edge (`pf_activity_read_observations`).

    `OPEN`, `EOF` and `ERROR` prove no byte was consumed. `MAP` and `UNPROVEN` are partial:
    content may have been consumed but neither the bytes nor the file identity at read time
    can be proven, so artifacts of that command are marked incomplete (`exact_causal=0`).
    """

    OPEN = "open"
    EOF = "eof"
    ERROR = "error"
    MAP = "map"
    UNPROVEN = "unproven"


PARTIAL_READ_OBSERVATION_KINDS = frozenset({ReadObservationKind.MAP, ReadObservationKind.UNPROVEN})


class AccessMode(StrEnum):
    """Normalized file access modes decoded from Linux open/openat/openat2 flags."""

    READ = "r"
    WRITE = "w"
    READ_WRITE = "rw"
    TRUNCATE = "w_trunc"
    EXEC = "x"


@dataclass(frozen=True, slots=True)
class TraceEventFrame:
    """Single JSONL event emitted by `pf-trace` to the host-mounted event stream."""

    kind: TraceEventKind
    ts_ns: int
    pid: int
    ppid: int | None = None
    tgid: int | None = None
    attempt_id: str | None = None
    syscall: str | None = None
    path: str | None = None
    dst_path: str | None = None
    mode: AccessMode | None = None
    flags: int | None = None
    exit_code: int | None = None
    signal: int | None = None
    duration_ms: int | None = None
    cmd: str | None = None
    cwd: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    # Frames built in Python without an explicit schema are legacy open-semantics frames;
    # the C11 producer always stamps `PF_TRACE_SCHEMA_VERSION` on every line.
    schema_version: str = PF_TRACE_LEGACY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.ts_ns < 0:
            raise ValueError(f"ts_ns must be >= 0: {self.ts_ns}")
        if self.pid <= 0:
            raise ValueError(f"pid must be > 0: {self.pid}")
        if self.attempt_id is not None:
            validate_identifier(self.attempt_id, field_name="attempt_id")
        if self.kind in (
            TraceEventKind.OPEN,
            TraceEventKind.READ,
            TraceEventKind.MAP,
            TraceEventKind.UNLINK,
            TraceEventKind.EXEC,
        ) and not self.path:
            raise ValueError(f"{self.kind} event requires 'path'")
        if self.kind == TraceEventKind.PIPE and (
            self.schema_version != PF_TRACE_SCHEMA_VERSION
            or self.extra.get("direction") not in ("read", "write", "create")
            or any(type(self.extra.get(k)) is not int for k in ("count", "start", "pipe_id"))
            or self.extra["pipe_id"] <= 0
            or self.extra["start"] < 0
        ):
            raise ValueError("invalid pipe evidence")
        if self.kind == TraceEventKind.RENAME and (not self.path or not self.dst_path):
            raise ValueError("rename event requires both 'path' and 'dst_path'")
        if self.kind == TraceEventKind.CMD_START and not self.cmd:
            raise ValueError("cmd_start event requires 'cmd'")
        if self.kind == TraceEventKind.CMD_END and self.exit_code is None and self.signal is None:
            raise ValueError("cmd_end event requires 'exit_code' or 'signal'")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "kind": str(self.kind),
            "ts_ns": self.ts_ns,
            "pid": self.pid,
        }
        optional_fields: dict[str, Any] = {
            "ppid": self.ppid,
            "tgid": self.tgid,
            "attempt_id": self.attempt_id,
            "syscall": self.syscall,
            "path": self.path,
            "dst_path": self.dst_path,
            "mode": str(self.mode) if self.mode is not None else None,
            "flags": self.flags,
            "exit_code": self.exit_code,
            "signal": self.signal,
            "duration_ms": self.duration_ms,
            "cmd": self.cmd,
            "cwd": self.cwd,
        }
        for key, value in optional_fields.items():
            if value is not None:
                payload[key] = value
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload

    def to_jsonl(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=False) + "\n"

    @classmethod
    def from_jsonl(cls, raw: bytes | str) -> TraceEventFrame:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("trace event must be a JSON object")
        kind = TraceEventKind(data["kind"])
        raw_mode = data.get("mode")
        mode = AccessMode(raw_mode) if raw_mode is not None else None
        extra = data.get("extra") or {}
        if not isinstance(extra, dict):
            raise ValueError("trace event 'extra' must be an object")
        return cls(
            kind=kind,
            ts_ns=int(data["ts_ns"]),
            pid=int(data["pid"]),
            ppid=int(data["ppid"]) if data.get("ppid") is not None else None,
            tgid=int(data["tgid"]) if data.get("tgid") is not None else None,
            attempt_id=data.get("attempt_id") or None,
            syscall=data.get("syscall") or None,
            path=data.get("path") or None,
            dst_path=data.get("dst_path") or None,
            mode=mode,
            flags=int(data["flags"]) if data.get("flags") is not None else None,
            exit_code=int(data["exit_code"]) if data.get("exit_code") is not None else None,
            signal=int(data["signal"]) if data.get("signal") is not None else None,
            duration_ms=int(data["duration_ms"]) if data.get("duration_ms") is not None else None,
            cmd=data.get("cmd") or None,
            cwd=data.get("cwd") or None,
            extra=extra,
            schema_version=str(data.get("schema_version", PF_TRACE_LEGACY_SCHEMA_VERSION)),
        )
