"""First-class universal command activity lineage and LogGC Rule 1 for ProvenanceFS v2.

Responsibilities:
- Manage the command execution lifecycle across in-process `View`, subprocess
  `MountedSession`, or raw FUSE control sockets (`begin_command` / `end_command`).
- Consume `pf-trace` `CommandObservation` / `TraceEventFrame` streams together with
  CPR `CommandFreezeResult` to persist first-class activity records in SQLite:
  `(act_id, session_id, cmd, cwd, exit_code, duration_ms, read_set@versions, write_set@versions)`.
- Enforce LogGC Rule 1:
  Ephemeral create+unlink / `.tmp -> rename` files within a single command are
  pruned completely (0 read/write lineage edges).
- Preserve `Tier` as an immutable storage axis (determined solely at creation/freeze by
  policy + content safety valve, with zero cross-command Tier 1 -> Tier 2 promotion).
- Exclude all Tier 3 (Scratch / Ignored) paths from `pf_activity_reads` and
  `pf_activity_writes`.
"""

from __future__ import annotations

import inspect
import os
import posixpath
import re
import sqlite3
import stat
import time
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, runtime_checkable

from .contracts import (
    DEFAULT_MAX_TEXT_BYTES,
    PARTIAL_READ_OBSERVATION_KINDS,
    AccessMode,
    DefinitionResolution,
    InputCompleteness,
    ReadEvidence,
    ReadObservationKind,
    Tier,
    TraceEventFrame,
    TraceEventKind,
    WorkspaceScope,
    format_version_handle,
    normalize_relpath,
    validate_identifier,
)
from .mount import MountedSession, send_control_request
from .observer import (
    CommandObservation,
    ExecutionUnitSummary,
    InternalCausalInputEvidence,
    StdioWriteFrame,
    summarize_trace,
)
from .plugin_api import (
    PluginRegistry,
    TestCaseOutcome,
    TestParseContext,
    TestParseResult,
    extract_explicit_check_unit_ids,
)
from .read_evidence import RW_OPEN_MARKER, normalize_read_evidence
from .shell_syntax import (
    extract_cd_target,
    is_snapshot_isolated_pf_command,
    is_unseparated_compound_command,
)
from .store import Store
from .timing import mark
from .view import CommandFreezeResult, View

_ACT_ID_NUM_RE = re.compile(r"^a([1-9][0-9]*)$")
_SQLITE_IN_CHUNK = 500
_SUMMARIZE_SUPPORTS_COMPUTE_CAUSAL = "compute_causal" in inspect.signature(summarize_trace).parameters


@runtime_checkable
class CommandBoundary(Protocol):
    """Abstract CPR command boundary controller for a live session view."""

    def begin_command(self, command_id: str | None = None) -> str: ...

    def end_command(self, command_id: str | None = None) -> dict[str, Any]: ...


class ViewBoundary:
    """In-process `View` adapter implementing `CommandBoundary`."""

    def __init__(self, view: View) -> None:
        self._view = view

    def capture_checkpoint(self, **options: Any) -> str | list[dict]:
        return self._view.capture_checkpoint(**options)

    def begin_command(self, command_id: str | None = None) -> str:
        return self._view.begin_command(command_id)

    def end_command(self, command_id: str | None = None) -> dict[str, Any]:
        res: CommandFreezeResult = self._view.end_command(command_id)
        return res.to_dict()


class MountedSessionBoundary:
    """Subprocess `MountedSession` adapter implementing `CommandBoundary`."""

    def __init__(self, mounted: MountedSession) -> None:
        self._mounted = mounted

    def capture_checkpoint(self, **options: Any) -> str | list[dict]:
        return self._mounted.capture_checkpoint(**options)

    def begin_command(self, command_id: str | None = None) -> str:
        return self._mounted.begin_command(command_id)

    def end_command(self, command_id: str | None = None) -> dict[str, Any]:
        return self._mounted.end_command(command_id)


class ControlSockBoundary:
    """Raw AF_UNIX mount control socket adapter implementing `CommandBoundary`."""

    def __init__(self, sock_path: str | Path, *, timeout: float = 120.0) -> None:
        self._sock_path = Path(sock_path)
        self._timeout = timeout

    def capture_checkpoint(self, **options: Any) -> str | list[dict]:
        from .mount import capture_via_control

        return capture_via_control(self._sock_path, options)

    def begin_command(self, command_id: str | None = None) -> str:
        resp = send_control_request(
            self._sock_path,
            {"op": "begin_command", "command_id": command_id},
            timeout=self._timeout,
        )
        if not resp.get("ok"):
            raise RuntimeError(f"begin_command failed: {resp.get('error')}")
        return str(resp["command_id"])

    def end_command(self, command_id: str | None = None) -> dict[str, Any]:
        resp = send_control_request(
            self._sock_path,
            {"op": "end_command", "command_id": command_id},
            timeout=self._timeout,
        )
        if not resp.get("ok"):
            raise RuntimeError(f"end_command failed: {resp.get('error')}")
        return dict(resp["result"])


def coerce_boundary(
    boundary: CommandBoundary | View | MountedSession | str | Path | None,
) -> CommandBoundary | None:
    """Normalize a boundary specification into a `CommandBoundary` or `None`."""
    if boundary is None:
        return None
    if isinstance(boundary, View):
        return ViewBoundary(boundary)
    if isinstance(boundary, MountedSession):
        return MountedSessionBoundary(boundary)
    if isinstance(boundary, (str, Path)):
        return ControlSockBoundary(boundary)
    if isinstance(boundary, CommandBoundary):
        return boundary
    raise TypeError(f"unsupported command boundary: {type(boundary).__name__}")


@dataclass(frozen=True, slots=True)
class ActivityFileRef:
    """A versioned Tier 1 or Tier 2 file edge attached to an activity."""

    path: str
    version_id: int
    version: int
    tier: Tier
    sha256: str | None = None
    causal_ts_ns: int | None = None
    is_draft: bool = False

    @property
    def handle(self) -> str:
        return format_version_handle(self.path, self.version, is_draft=self.is_draft)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "version_id": self.version_id,
            "version": self.version,
            "is_draft": self.is_draft,
            "handle": self.handle,
            "tier": int(self.tier),
            "tier_label": self.tier.label,
            "sha256": self.sha256,
            "causal_ts_ns": self.causal_ts_ns,
        }


@dataclass(slots=True)
class ActivityScope:
    """Open activity execution window captured before a command starts."""

    act_id: str
    session_id: str
    cmd: str
    cwd: str
    started_ns: int
    pre_snapshot: dict[str, dict[str, Any]]
    boundary_opened: bool = False
    finished: bool = False
    pre_basis: int | None = None
    pre_max_event_id: int = 0
    pre_max_sync_id: int = 0
    pre_max_pub_id: int = 0
    pre_max_conflict_event_id: int = 0
    pre_max_version_id: int = 0


@dataclass(frozen=True, slots=True)
class _ReconcilePoint:
    """Mid-command trunk reconciliation point (`pf sync` or `pf publish`) for a session."""

    ts_ns: int | None
    from_basis: int
    to_basis: int
    kind: str  # "sync" | "publish" | "publish_conflict" | "basis_advance"
    pub_id: int | None = None


@dataclass(frozen=True, slots=True)
class _PathTransition:
    """A discrete mid-command change to a session's visible version of a path."""

    ts_ns: int | None
    node: dict[str, Any] | None
    source: str  # "sync" | "publish" | "publish_conflict" | "basis_advance" | "discard" | "self_write" | "external"
    basis_after: int | None = None
    event_id: int | None = None


@dataclass(frozen=True, slots=True)
class _CmdWriteAnchor:
    """A flushed FUSE write event emitted by this command, used for causal ordering without trace timestamps."""

    path: str
    ts_ns: int
    basis: int | None
    event_id: int


@dataclass(frozen=True, slots=True)
class _Top2ByPath:
    """Top-2 maximum integer values across distinct paths for O(1) max-excluding-path queries."""

    first: tuple[int, str] | None = None
    second: tuple[int, str] | None = None

    @classmethod
    def from_best_by_path(cls, best_by_path: Mapping[str, int]) -> _Top2ByPath:
        first: tuple[int, str] | None = None
        second: tuple[int, str] | None = None
        for path, val in best_by_path.items():
            cand = (val, path)
            if first is None or val > first[0]:
                second = first
                first = cand
            elif second is None or val > second[0]:
                second = cand
        return cls(first=first, second=second)

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[str, int | None]]) -> _Top2ByPath:
        best_by_path: dict[str, int] = {}
        for path, val in pairs:
            if val is None:
                continue
            prev = best_by_path.get(path)
            if prev is None or val > prev:
                best_by_path[path] = val
        return cls.from_best_by_path(best_by_path)

    def max_excluding(self, exclude_path: str) -> int | None:
        if self.first is None:
            return None
        if self.first[1] != exclude_path:
            return self.first[0]
        if self.second is not None:
            return self.second[0]
        return None


@dataclass(frozen=True, slots=True)
class _WriteAnchorSummary:
    """O(E)-precomputed top-2 distinct-path summaries of `cmd_write_anchors` for O(1) lookup."""

    basis_top2: _Top2ByPath
    ts_top2: _Top2ByPath
    event_id_top2: _Top2ByPath

    @classmethod
    def from_anchors(cls, anchors: Sequence[_CmdWriteAnchor]) -> _WriteAnchorSummary:
        best_basis: dict[str, int] = {}
        best_ts: dict[str, int] = {}
        best_eid: dict[str, int] = {}
        for a in anchors:
            p = a.path
            if a.basis is not None:
                prev_b = best_basis.get(p)
                if prev_b is None or a.basis > prev_b:
                    best_basis[p] = a.basis
            prev_t = best_ts.get(p)
            if prev_t is None or a.ts_ns > prev_t:
                best_ts[p] = a.ts_ns
            prev_e = best_eid.get(p)
            if prev_e is None or a.event_id > prev_e:
                best_eid[p] = a.event_id
        return cls(
            basis_top2=_Top2ByPath.from_best_by_path(best_basis),
            ts_top2=_Top2ByPath.from_best_by_path(best_ts),
            event_id_top2=_Top2ByPath.from_best_by_path(best_eid),
        )


@dataclass(frozen=True, slots=True)
class _PreparedRawGroup:
    """Pre-filtered resolved input group before per-artifact self-exclusion or dynamic timestamp overrides."""

    base_set: frozenset[str]
    base_pairs: tuple[tuple[str, int], ...]
    dynamic_inputs: tuple[tuple[str, Sequence[int]], ...]


_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)


def _parse_iso_to_ns(iso_str: str | None) -> int | None:
    """Convert an ISO-8601 UTC timestamp string to exact integer nanoseconds since Unix epoch."""
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    delta = dt.astimezone(UTC) - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


@dataclass(frozen=True, slots=True)
class ActivityReadObservation:
    """Workspace path touched without an exact read edge (see `ReadObservationKind`)."""

    path: str
    kind: str
    version_id: int | None = None
    handle: str | None = None
    first_ts_ns: int | None = None

    @property
    def is_partial(self) -> bool:
        return self.kind in PARTIAL_READ_OBSERVATION_KINDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind,
            "handle": self.handle,
            "partial": self.is_partial,
            "first_ts_ns": self.first_ts_ns,
        }


@dataclass(frozen=True, slots=True)
class ActivityRecord:
    """Persisted first-class command activity with read/write version edges and LogGC stats."""

    act_id: str
    session_id: str
    cmd: str
    cwd: str
    exit_code: int | None
    duration_ms: int | None
    started_ns: int
    ended_ns: int | None
    reads: tuple[ActivityFileRef, ...] = ()
    writes: tuple[ActivityFileRef, ...] = ()
    pruned_ephemeral_paths: tuple[str, ...] = ()
    promoted_to_tier2: tuple[str, ...] = ()
    linked_cross_command_artifacts: tuple[str, ...] = ()
    excluded_scratch_paths: tuple[str, ...] = ()
    freeze_result: dict[str, Any] | None = None
    truncated: bool = False
    warnings: tuple[str, ...] = ()
    test_result: TestParseResult | None = None
    resolved_read_paths: tuple[str, ...] = ()
    read_evidence: str | None = None
    read_observations: tuple[ActivityReadObservation, ...] = ()
    input_completeness: str = str(InputCompleteness.UNOBSERVED)
    workspace_scope: str = str(WorkspaceScope.UNKNOWN)

    @property
    def read_handles(self) -> tuple[str, ...]:
        return tuple(ref.handle for ref in self.reads)

    @property
    def write_handles(self) -> tuple[str, ...]:
        return tuple(ref.handle for ref in self.writes)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "act_id": self.act_id,
            "session_id": self.session_id,
            "cmd": self.cmd,
            "cwd": self.cwd,
            "exit_code": self.exit_code,
            "duration_ms": self.duration_ms,
            "started_ns": self.started_ns,
            "ended_ns": self.ended_ns,
            "reads": [r.to_dict() for r in self.reads],
            "writes": [w.to_dict() for w in self.writes],
            "pruned_ephemeral_paths": list(self.pruned_ephemeral_paths),
            "promoted_to_tier2": list(self.promoted_to_tier2),
            "linked_cross_command_artifacts": list(self.linked_cross_command_artifacts),
            "excluded_scratch_paths": list(self.excluded_scratch_paths),
            "resolved_read_paths": list(self.resolved_read_paths),
            "read_evidence": self.read_evidence,
            "input_completeness": self.input_completeness,
            "workspace_scope": self.workspace_scope,
            "read_observations": [o.to_dict() for o in self.read_observations],
            "freeze_result": self.freeze_result,
            "truncated": self.truncated,
            "warnings": list(self.warnings),
            "test_result": self.test_result.to_dict() if self.test_result is not None else None,
        }
        return payload


def classify_activity_completeness(
    *,
    has_trace_stream: bool,
    has_cmd_start: bool,
    has_cmd_end: bool,
    read_evidence: str | None,
    has_proven_reads: bool,
    has_partial_trace: bool,
    unseparated_compound: bool,
) -> InputCompleteness:
    """Classify an activity's four-state `InputCompleteness` from objective observation facts."""
    if has_partial_trace or unseparated_compound:
        return InputCompleteness.PARTIAL
    if has_proven_reads:
        if has_trace_stream and read_evidence == str(ReadEvidence.SYSCALL) and has_cmd_start and not has_cmd_end:
            return InputCompleteness.PARTIAL
        return InputCompleteness.OBSERVED
    if (
        has_trace_stream
        and read_evidence == str(ReadEvidence.SYSCALL)
        and has_cmd_start
        and has_cmd_end
    ):
        return InputCompleteness.CONFIRMED_EMPTY
    if has_trace_stream and has_cmd_start and not has_cmd_end:
        return InputCompleteness.PARTIAL
    return InputCompleteness.UNOBSERVED


def classify_workspace_scope(
    *,
    cmd: str,
    cwd: str,
    workspace_root: str | Path | None,
    exec_units: Sequence[ExecutionUnitSummary],
    has_workspace_io: bool,
    explicit_scope: str | None = None,
) -> WorkspaceScope:
    """Classify whether an activity ran `in_tree`, `foreign_tree`, or `snapshot_isolated`."""
    if explicit_scope:
        try:
            return WorkspaceScope(str(explicit_scope))
        except ValueError:
            pass
    if is_snapshot_isolated_pf_command(cmd):
        return WorkspaceScope.SNAPSHOT_ISOLATED

    root_posix = (
        PurePosixPath(posixpath.normpath(os.fspath(workspace_root)))
        if workspace_root is not None and os.fspath(workspace_root)
        else None
    )

    def _is_outside_root(raw_dir: str) -> bool:
        norm = posixpath.normpath(raw_dir)
        if not norm.startswith("/"):
            return False
        if root_posix is None:
            return True
        cand = PurePosixPath(norm)
        return cand != root_posix and not cand.is_relative_to(root_posix)

    if exec_units and root_posix is not None:
        unit_cwds = [u.cwd for u in exec_units if u.cwd]
        if unit_cwds and all(_is_outside_root(c) for c in unit_cwds) and not has_workspace_io:
            return WorkspaceScope.FOREIGN_TREE
        return WorkspaceScope.IN_TREE

    if has_workspace_io:
        return WorkspaceScope.IN_TREE

    if cwd and cwd.startswith("/") and _is_outside_root(cwd):
        return WorkspaceScope.FOREIGN_TREE

    cd_target = extract_cd_target(cmd)
    if cd_target and cd_target.startswith("/") and _is_outside_root(cd_target):
        return WorkspaceScope.FOREIGN_TREE

    return WorkspaceScope.IN_TREE


def resolve_persisted_activity_completeness(
    raw_completeness: str | None,
    raw_read_evidence: str | None,
    *,
    has_reads: bool,
    has_partial_observations: bool = False,
) -> str:
    """Resolve `InputCompleteness` for a persisted row without backfilling legacy NULLs."""
    if raw_completeness is not None:
        if raw_read_evidence is None and not has_reads:
            return str(InputCompleteness.UNOBSERVED)
        try:
            return str(InputCompleteness(str(raw_completeness)))
        except ValueError:
            return str(InputCompleteness.UNOBSERVED)
    if not has_reads:
        return str(InputCompleteness.UNOBSERVED)
    if has_partial_observations:
        return str(InputCompleteness.PARTIAL)
    if raw_read_evidence is None:
        return str(InputCompleteness.PARTIAL)
    return str(InputCompleteness.OBSERVED)


def resolve_persisted_workspace_scope(raw_scope: str | None) -> str:
    """Resolve `WorkspaceScope` for a persisted row; legacy NULL stays `unknown`."""
    if raw_scope is None:
        return str(WorkspaceScope.UNKNOWN)
    try:
        return str(WorkspaceScope(str(raw_scope)))
    except ValueError:
        return str(WorkspaceScope.UNKNOWN)


def _normalize_cwd(cwd: str | Path | None) -> str:
    if cwd is None:
        return "."
    raw = os.fspath(cwd).strip()
    if not raw or raw == ".":
        return "."
    norm = posixpath.normpath(raw)
    return norm if norm else "."


def _safe_relpath(raw: str) -> str | None:
    if not raw or raw == "/":
        return None
    try:
        return normalize_relpath(raw)
    except ValueError:
        return None


def _is_file_mode(mode: int) -> bool:
    return bool(mode) and (stat.S_ISREG(mode) or stat.S_ISLNK(mode))


def _extract_event_access_sets(
    events: Sequence[TraceEventFrame],
    workspace_root: str | Path | None,
) -> tuple[set[str], set[str], set[str], dict[str, list[int]]]:
    """Return `(explicit_writes, rw_only, execs, read_ts_by_path)` normalized to workspace-relative paths."""
    root_path: PurePosixPath | None = None
    if workspace_root is not None:
        raw_root = os.fspath(workspace_root)
        if raw_root:
            root_path = PurePosixPath(posixpath.normpath(raw_root))

    def _scope(raw: str | None) -> str | None:
        if not raw:
            return None
        norm = posixpath.normpath(raw)
        if root_path is not None:
            if not norm.startswith("/"):
                return None
            cand = PurePosixPath(norm)
            if cand == root_path or not cand.is_relative_to(root_path):
                return None
            return _safe_relpath(cand.relative_to(root_path).as_posix())
        return _safe_relpath(norm)

    explicit_writes: set[str] = set()
    rw_seen: set[str] = set()
    execs: set[str] = set()
    read_ts_by_path: dict[str, list[int]] = {}

    for ev in events:
        if ev.kind == TraceEventKind.OPEN:
            rel = _scope(ev.path)
            if rel is None:
                continue
            if ev.mode == AccessMode.WRITE and ev.extra.get(RW_OPEN_MARKER) is True:
                # v3 O_RDWR open normalized to its write side; reads come from read frames.
                rw_seen.add(rel)
            elif ev.mode in (AccessMode.WRITE, AccessMode.TRUNCATE):
                explicit_writes.add(rel)
            elif ev.mode == AccessMode.READ_WRITE:
                rw_seen.add(rel)
                read_ts_by_path.setdefault(rel, []).append(int(ev.ts_ns))
            elif ev.mode == AccessMode.EXEC:
                execs.add(rel)
                read_ts_by_path.setdefault(rel, []).append(int(ev.ts_ns))
            elif ev.mode == AccessMode.READ:
                read_ts_by_path.setdefault(rel, []).append(int(ev.ts_ns))
        elif ev.kind == TraceEventKind.RENAME:
            dst = _scope(ev.dst_path)
            if dst is not None:
                explicit_writes.add(dst)
        elif ev.kind == TraceEventKind.EXEC:
            rel = _scope(ev.path)
            if rel is not None:
                execs.add(rel)
                read_ts_by_path.setdefault(rel, []).append(int(ev.ts_ns))

    rw_only = rw_seen - explicit_writes
    return explicit_writes, rw_only, execs, read_ts_by_path


class ActivityRecorder:
    """Manages first-class command activity recording, CPR folding, and LogGC."""

    def __init__(
        self,
        store: Store,
        session: str,
        *,
        boundary: CommandBoundary | View | MountedSession | str | Path | None = None,
        prefer_reflink: bool = True,
        plugins: PluginRegistry | None = None,
    ) -> None:
        self.store = store
        self.session = validate_identifier(session, field_name="session")
        self.store.session(self.session)
        self.boundary = coerce_boundary(boundary)
        self.prefer_reflink = prefer_reflink
        self._plugins = plugins

    @property
    def plugins(self) -> PluginRegistry:
        return self._plugins if self._plugins is not None else self.store.plugins

    def _snapshot_map(self) -> dict[str, dict[str, Any]]:
        rows = self.store.snapshot(self.session)
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            path = str(row["path"])
            if path == "/":
                continue
            result[path] = row
        return result

    def _allocate_act_id_in_tx(self) -> str:
        rows = self.store.db.execute("SELECT act_id FROM activities WHERE act_id LIKE 'a%'").fetchall()
        max_num = 0
        for row in rows:
            m = _ACT_ID_NUM_RE.match(str(row[0]))
            if m:
                max_num = max(max_num, int(m.group(1)))
        return f"a{max_num + 1}"

    def _max_session_row_id_in_tx(
        self,
        table: str,
        session_col: str,
        *,
        optional: bool = False,
    ) -> int:
        try:
            row = self.store.db.execute(
                f"SELECT COALESCE(MAX(id), 0) FROM {table} WHERE {session_col} = ?",
                (self.session,),
            ).fetchone()
        except sqlite3.OperationalError:
            if optional:
                return 0
            raise
        return int(row[0]) if row is not None and row[0] is not None else 0

    def _max_version_id_in_tx(self) -> int:
        row = self.store.db.execute("SELECT COALESCE(MAX(id), 0) FROM versions").fetchone()
        return int(row[0]) if row is not None and row[0] is not None else 0

    def _version_snapshot_in_tx(
        self,
        version_id: int | None,
        cache: dict[int, dict[str, Any] | None],
    ) -> dict[str, Any] | None:
        if version_id is None:
            return None
        ivid = int(version_id)
        if ivid in cache:
            return cache[ivid]
        v_cols = self.store.version_handle_cols("v")
        row = self.store.db.execute(
            f"""
            SELECT v.path, v.id AS version_id, v.version, {v_cols}, v.tier, v.mode, v.sha256, v.size, v.mtime_ns, v.previous
            FROM versions v
            WHERE v.id = ?
            """,
            (ivid,),
        ).fetchone()
        if row is None or int(row["mode"]) == 0:
            cache[ivid] = None
            return None
        snap = dict(row)
        cache[ivid] = snap
        return snap

    def _collect_reconcile_points_in_tx(
        self,
        scope: ActivityScope,
        post_basis: int,
    ) -> list[_ReconcilePoint]:
        """Collect chronological trunk reconciliation points (`pf sync` / `pf publish`) during `scope`."""
        if scope.pre_basis is None:
            return []

        raw_entries: list[tuple[int, int, int, int, str, dict[str, Any]]] = []
        try:
            sync_rows = self.store.db.execute(
                """
                SELECT id, from_basis, to_basis, created_at
                FROM pf_sync_events
                WHERE session_id = ? AND id > ?
                ORDER BY id ASC
                """,
                (self.session, int(scope.pre_max_sync_id)),
            ).fetchall()
        except sqlite3.OperationalError:
            sync_rows = []
        for r in sync_rows:
            ts = _parse_iso_to_ns(r["created_at"])
            fb = int(r["from_basis"])
            tb = int(r["to_basis"])
            raw_entries.append(
                (
                    ts if ts is not None else 0,
                    fb,
                    tb,
                    0,
                    "sync",
                    {
                        "ts_ns": ts,
                        "from_basis": fb,
                        "to_basis": tb,
                    },
                )
            )

        pub_rows = self.store.db.execute(
            """
            SELECT id, parent_pub, created_at
            FROM publications
            WHERE session = ? AND id > ?
            ORDER BY id ASC
            """,
            (self.session, int(scope.pre_max_pub_id)),
        ).fetchall()
        for r in pub_rows:
            ts = _parse_iso_to_ns(r["created_at"])
            pid = int(r["id"])
            parent_pub = int(r["parent_pub"]) if r["parent_pub"] is not None else pid
            raw_entries.append(
                (
                    ts if ts is not None else 0,
                    parent_pub,
                    pid,
                    1,
                    "publish",
                    {
                        "ts_ns": ts,
                        "pub_id": pid,
                        "parent_pub": parent_pub,
                    },
                )
            )

        try:
            conf_rows = self.store.db.execute(
                """
                SELECT id, from_basis, head_pub, created_at
                FROM pf_conflict_events
                WHERE session_id = ? AND op = 'publish' AND id > ?
                ORDER BY id ASC
                """,
                (self.session, int(scope.pre_max_conflict_event_id)),
            ).fetchall()
        except sqlite3.OperationalError:
            conf_rows = []
        for r in conf_rows:
            ts = _parse_iso_to_ns(r["created_at"])
            fb = int(r["from_basis"])
            hp = int(r["head_pub"])
            raw_entries.append(
                (
                    ts if ts is not None else 0,
                    fb,
                    hp,
                    2,
                    "publish_conflict",
                    {
                        "ts_ns": ts,
                        "from_basis": fb,
                        "to_basis": hp,
                    },
                )
            )

        raw_entries.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

        points: list[_ReconcilePoint] = []
        running_basis = int(scope.pre_basis)
        for _, _, _, _, kind, data in raw_entries:
            if kind == "sync":
                fb = int(data["from_basis"])
                tb = int(data["to_basis"])
                points.append(_ReconcilePoint(ts_ns=data["ts_ns"], from_basis=fb, to_basis=tb, kind="sync"))
                running_basis = max(running_basis, tb)
            elif kind == "publish":
                pub_id = int(data["pub_id"])
                parent_pub = int(data["parent_pub"])
                points.append(
                    _ReconcilePoint(
                        ts_ns=data["ts_ns"],
                        from_basis=running_basis,
                        to_basis=parent_pub,
                        kind="publish",
                        pub_id=pub_id,
                    )
                )
                running_basis = max(running_basis, pub_id)
            else:
                fb = int(data["from_basis"])
                tb = int(data["to_basis"])
                points.append(
                    _ReconcilePoint(ts_ns=data["ts_ns"], from_basis=fb, to_basis=tb, kind="publish_conflict")
                )
                running_basis = max(running_basis, tb)

        # Fallback if basis advanced without a logged sync/publish/conflict row (e.g. `pf publish` no_changes after pull).
        if post_basis > running_basis:
            points.append(
                _ReconcilePoint(
                    ts_ns=None,
                    from_basis=running_basis,
                    to_basis=post_basis,
                    kind="basis_advance",
                )
            )
        return points

    def _collect_mid_command_state_in_tx(
        self,
        scope: ActivityScope,
        post_snapshot: dict[str, dict[str, Any]],
        *,
        self_written_paths: set[str],
    ) -> tuple[
        dict[str, list[_PathTransition]],
        list[_CmdWriteAnchor],
        set[str],
        dict[str, set[int]],
    ]:
        """Reconstruct chronological per-path version transitions that occurred during `scope`."""
        post_basis = int(self.store.session(self.session)["basis"])
        ver_cache: dict[int, dict[str, Any] | None] = {}
        transitions_by_path: dict[str, list[_PathTransition]] = {}
        events_by_path: set[str] = set()
        cmd_write_anchors: list[_CmdWriteAnchor] = []
        external_vids_by_path: dict[str, set[int]] = {}

        if scope.pre_basis is not None:
            ev_rows = self.store.db.execute(
                """
                SELECT id, op, path, version, basis, command_id, ts_ns
                FROM events
                WHERE session = ? AND id > ?
                ORDER BY ts_ns ASC, id ASC
                """,
                (self.session, int(scope.pre_max_event_id)),
            ).fetchall()
        else:
            ev_rows = self.store.db.execute(
                """
                SELECT id, op, path, version, basis, command_id, ts_ns
                FROM events
                WHERE session = ? AND ts_ns >= ?
                ORDER BY ts_ns ASC, id ASC
                """,
                (self.session, int(scope.started_ns)),
            ).fetchall()

        for ev in ev_rows:
            path = str(ev["path"])
            if path == "/":
                continue
            op = str(ev["op"])
            ev_id = int(ev["id"])
            ev_ts = int(ev["ts_ns"])
            ev_basis = int(ev["basis"]) if ev["basis"] is not None else None
            cmd_id = str(ev["command_id"]) if ev["command_id"] is not None else None
            ev_vid = int(ev["version"]) if ev["version"] is not None else None
            events_by_path.add(path)

            is_cmd_write = cmd_id == scope.act_id or (
                not scope.boundary_opened and cmd_id is None and path in self_written_paths
            )
            if is_cmd_write and op in ("create", "write", "rewrite", "rename_to"):
                cmd_write_anchors.append(
                    _CmdWriteAnchor(path=path, ts_ns=ev_ts, basis=ev_basis, event_id=ev_id)
                )

            if op == "discard":
                eff_basis = ev_basis if ev_basis is not None else post_basis
                hist_row = self.store.db.execute(
                    """
                    SELECT h.version, v.mode
                    FROM history h
                    JOIN versions v ON v.id = h.version
                    WHERE h.path = ? AND h.publication <= ?
                    ORDER BY h.publication DESC
                    LIMIT 1
                    """,
                    (path, eff_basis),
                ).fetchone()
                reverted_node: dict[str, Any] | None = None
                if (
                    ev_vid is not None
                    and hist_row is not None
                    and int(hist_row["version"]) == ev_vid
                    and int(hist_row["mode"]) != 0
                ):
                    reverted_node = self._version_snapshot_in_tx(ev_vid, ver_cache)
                if reverted_node is not None:
                    external_vids_by_path.setdefault(path, set()).add(int(reverted_node["version_id"]))
                transitions_by_path.setdefault(path, []).append(
                    _PathTransition(
                        ts_ns=ev_ts,
                        node=reverted_node,
                        source="discard",
                        basis_after=ev_basis,
                        event_id=ev_id,
                    )
                )
            elif op in ("create", "write", "rename_to"):
                if ev_vid is not None:
                    node = self._version_snapshot_in_tx(ev_vid, ver_cache)
                    src = "self_write" if is_cmd_write else "external"
                    if src != "self_write" and node is not None:
                        external_vids_by_path.setdefault(path, set()).add(int(node["version_id"]))
                    transitions_by_path.setdefault(path, []).append(
                        _PathTransition(
                            ts_ns=ev_ts,
                            node=node,
                            source=src,
                            basis_after=ev_basis,
                            event_id=ev_id,
                        )
                    )
            elif op in ("unlink", "rmdir", "rename_from"):
                is_cmd_delete = is_cmd_write or (not scope.boundary_opened and cmd_id is None)
                src = "self_write" if is_cmd_delete else "external"
                transitions_by_path.setdefault(path, []).append(
                    _PathTransition(
                        ts_ns=ev_ts,
                        node=None,
                        source=src,
                        basis_after=ev_basis,
                        event_id=ev_id,
                    )
                )

        # Detect any dual-parent merge versions created by `reconcile` in this session during `scope`.
        merge_by_path_peer: dict[tuple[str, int], dict[str, Any]] = {}
        all_mid_merges: list[dict[str, Any]] = []
        v_cols = self.store.version_handle_cols("v")
        try:
            merge_rows = self.store.db.execute(
                f"""
                SELECT v.path, v.id AS version_id, v.version, {v_cols}, v.tier, v.mode,
                       v.sha256, v.size, v.mtime_ns, v.previous, m.parent AS peer_vid
                FROM pf_merge_parents m
                JOIN versions v ON v.id = m.version
                WHERE m.role = 'public' AND v.author = ? AND v.id > ?
                ORDER BY v.id ASC
                """,
                (self.session, int(scope.pre_max_version_id)),
            ).fetchall()
        except sqlite3.OperationalError:
            merge_rows = []
        for mr in merge_rows:
            mpath = str(mr["path"])
            peer_vid = int(mr["peer_vid"])
            msnap = {
                "path": mpath,
                "version_id": int(mr["version_id"]),
                "version": int(mr["version"]),
                "trunk_version": mr["trunk_version"],
                "draft_seq": mr["draft_seq"],
                "tier": int(mr["tier"]),
                "mode": int(mr["mode"]),
                "sha256": mr["sha256"],
                "size": int(mr["size"]),
                "mtime_ns": int(mr["mtime_ns"]),
                "previous": mr["previous"],
            }
            merge_by_path_peer[(mpath, peer_vid)] = msnap
            all_mid_merges.append(msnap)

        conflicts_by_path_peer: dict[tuple[str, int], int | None] = {}
        try:
            conf_state_rows = self.store.db.execute(
                "SELECT path, work, peer FROM pf_conflicts WHERE session = ?",
                (self.session,),
            ).fetchall()
        except sqlite3.OperationalError:
            conf_state_rows = []
        for cr in conf_state_rows:
            if cr["peer"] is not None:
                conflicts_by_path_peer[(str(cr["path"]), int(cr["peer"]))] = (
                    int(cr["work"]) if cr["work"] is not None else None
                )

        consumed_merge_vids: set[int] = set()
        reconcile_points = self._collect_reconcile_points_in_tx(scope, post_basis)
        for rp in reconcile_points:
            if rp.to_basis <= rp.from_basis:
                continue
            hist_rows = self.store.db.execute(
                f"""
                SELECT h.path, v.id AS version_id, v.version, {v_cols}, v.tier, v.mode,
                       v.sha256, v.size, v.mtime_ns, v.previous
                FROM (
                    SELECT path, MAX(publication) AS pub
                    FROM history
                    WHERE publication > ? AND publication <= ?
                    GROUP BY path
                ) latest
                JOIN history h ON h.path = latest.path AND h.publication = latest.pub
                JOIN versions v ON v.id = h.version
                """,
                (rp.from_basis, rp.to_basis),
            ).fetchall()
            for hr in hist_rows:
                hpath = str(hr["path"])
                if hpath == "/":
                    continue
                peer_vid = int(hr["version_id"])
                peer_mode = int(hr["mode"])
                merged_snap = merge_by_path_peer.get((hpath, peer_vid))
                if merged_snap is not None:
                    installed: dict[str, Any] | None = merged_snap if int(merged_snap["mode"]) != 0 else None
                    consumed_merge_vids.add(int(merged_snap["version_id"]))
                else:
                    # If reconcile kept `ours` untouched (e.g. Tier-2/binary or structural conflict), skip transition.
                    if (hpath, peer_vid) in conflicts_by_path_peer:
                        work_vid = conflicts_by_path_peer[(hpath, peer_vid)]
                        if work_vid != peer_vid:
                            continue
                    pre_n = scope.pre_snapshot.get(hpath)
                    post_n = post_snapshot.get(hpath)
                    if (
                        pre_n is not None
                        and post_n is not None
                        and int(pre_n["version_id"]) == int(post_n["version_id"])
                        and int(pre_n["version_id"]) != peer_vid
                        and hpath not in events_by_path
                    ):
                        continue
                    installed = dict(hr) if peer_mode != 0 else None

                if installed is not None:
                    external_vids_by_path.setdefault(hpath, set()).add(int(installed["version_id"]))
                transitions_by_path.setdefault(hpath, []).append(
                    _PathTransition(
                        ts_ns=rp.ts_ns,
                        node=installed,
                        source=rp.kind,
                        basis_after=rp.to_basis,
                    )
                )

        # Include merge versions created when resolving a pre-existing conflict (`from_basis == to_basis`).
        for msnap in all_mid_merges:
            mvid = int(msnap["version_id"])
            if mvid in consumed_merge_vids:
                continue
            mpath = str(msnap["path"])
            installed = msnap if int(msnap["mode"]) != 0 else None
            if installed is not None:
                external_vids_by_path.setdefault(mpath, set()).add(mvid)
            transitions_by_path.setdefault(mpath, []).append(
                _PathTransition(
                    ts_ns=int(msnap["mtime_ns"]),
                    node=installed,
                    source="sync",
                    basis_after=post_basis,
                )
            )

        for trs in transitions_by_path.values():
            trs.sort(
                key=lambda tr: (
                    tr.ts_ns is None,
                    tr.ts_ns if tr.ts_ns is not None else 0,
                    tr.event_id if tr.event_id is not None else 0,
                    tr.basis_after if tr.basis_after is not None else 0,
                )
            )

        externally_introduced: set[str] = set()
        for path, trs in transitions_by_path.items():
            if path in scope.pre_snapshot:
                continue
            if any(
                tr.source != "self_write" and tr.node is not None and _is_file_mode(int(tr.node["mode"]))
                for tr in trs
            ):
                externally_introduced.add(path)
        if scope.pre_basis is None:
            for path, pnode in post_snapshot.items():
                if (
                    path not in scope.pre_snapshot
                    and path not in self_written_paths
                    and _is_file_mode(int(pnode["mode"]))
                ):
                    externally_introduced.add(path)

        return transitions_by_path, cmd_write_anchors, externally_introduced, external_vids_by_path

    @staticmethod
    def _resolve_read_node_and_ts(
        *,
        rel: str,
        pre_node: dict[str, Any] | None,
        post_node: dict[str, Any] | None,
        transitions: Sequence[_PathTransition],
        read_ts_list: Sequence[int],
        raw_first_read_ns: int | None,
        cmd_write_anchors: Sequence[_CmdWriteAnchor],
        effective_write_done_ns: Mapping[str, int | None],
        pre_basis: int | None,
        externally_introduced: bool,
        anchor_summary: _WriteAnchorSummary | None = None,
        write_done_top2: _Top2ByPath | None = None,
    ) -> tuple[dict[str, Any] | None, int | None]:
        """Resolve which file version of `rel` was actually live when this command read it."""
        if not transitions:
            if pre_node is not None:
                return pre_node, raw_first_read_ns
            if externally_introduced and post_node is not None:
                return post_node, raw_first_read_ns
            return None, raw_first_read_ns

        summary = anchor_summary if anchor_summary is not None else _WriteAnchorSummary.from_anchors(cmd_write_anchors)
        max_write_basis = summary.basis_top2.max_excluding(rel)

        # Path 1: Wall-clock trace read timestamp(s) available -> exact happens-before replay.
        if read_ts_list:
            if len(read_ts_list) == 1:
                eff_read_ts = read_ts_list[0]
            else:
                wd_top2 = (
                    write_done_top2
                    if write_done_top2 is not None
                    else _Top2ByPath.from_pairs(effective_write_done_ns.items())
                )
                upper_bound = wd_top2.max_excluding(rel)
                if upper_bound is None:
                    upper_bound = summary.ts_top2.max_excluding(rel)
                if upper_bound is not None:
                    idx = bisect_right(read_ts_list, upper_bound)
                    eff_read_ts = read_ts_list[idx - 1] if idx > 0 else read_ts_list[0]
                else:
                    eff_read_ts = read_ts_list[0]

            active = pre_node
            for tr in transitions:
                if tr.ts_ns is not None:
                    if tr.ts_ns <= eff_read_ts:
                        active = tr.node
                elif tr.source != "self_write" and (
                    active is None
                    or (
                        max_write_basis is not None
                        and tr.basis_after is not None
                        and max_write_basis >= tr.basis_after
                    )
                ):
                    active = tr.node

            if active is None and pre_node is None and externally_introduced:
                for tr in transitions:
                    if tr.source != "self_write" and tr.node is not None:
                        active = tr.node
                        break
            return active, eff_read_ts

        # Path 2: No wall-clock trace read timestamp -> only consider external transitions
        # ordered strictly against this command's flushed output write anchors.
        ext_trs = [tr for tr in transitions if tr.source != "self_write"]
        if not ext_trs:
            return pre_node, raw_first_read_ns

        max_w_ts = summary.ts_top2.max_excluding(rel)
        max_w_id = summary.event_id_top2.max_excluding(rel)
        if max_w_ts is not None and max_w_id is not None:
            active = pre_node
            for tr in ext_trs:
                if tr.source == "discard" and tr.event_id is not None:
                    before_write = tr.event_id < max_w_id
                elif (
                    tr.basis_after is not None
                    and pre_basis is not None
                    and tr.basis_after > pre_basis
                    and max_write_basis is not None
                ):
                    before_write = max_write_basis >= tr.basis_after
                elif tr.ts_ns is not None:
                    before_write = tr.ts_ns <= max_w_ts
                else:
                    before_write = active is None
                if before_write:
                    active = tr.node
            if active is None and pre_node is None and externally_introduced:
                for tr in ext_trs:
                    if tr.node is not None:
                        active = tr.node
                        break
            return active, raw_first_read_ns

        if pre_node is None and externally_introduced:
            for tr in reversed(ext_trs):
                if tr.node is not None:
                    return tr.node, raw_first_read_ns
            return post_node, raw_first_read_ns

        return pre_node, raw_first_read_ns

    def begin_activity(
        self,
        cmd: str,
        cwd: str | Path = ".",
        *,
        act_id: str | None = None,
    ) -> ActivityScope:
        """Open a command activity window and trigger CPR `begin_command` on the view."""
        if not isinstance(cmd, str) or not cmd.strip():
            raise ValueError("activity cmd must be a non-empty string")
        norm_cwd = _normalize_cwd(cwd)
        if act_id is not None:
            validate_identifier(act_id, field_name="act_id")

        started_ns = time.time_ns()

        # Allocate & persist opening activity row first so act_id is globally reserved.
        with self.store.transaction():
            chosen_id = act_id if act_id is not None else self._allocate_act_id_in_tx()
            self.store.db.execute(
                """
                INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns)
                VALUES(?, ?, ?, ?, NULL, NULL, ?, NULL)
                """,
                (chosen_id, self.session, cmd.strip(), norm_cwd, started_ns),
            )

        boundary_opened = False
        try:
            if self.boundary is not None:
                self.boundary.begin_command(chosen_id)
                boundary_opened = True
            # Capture pre-snapshot & baseline watermarks AFTER begin_command() (which freezes prior dirty edits).
            with self.store.read_transaction():
                pre_snapshot = self._snapshot_map()
                pre_basis = int(self.store.session(self.session)["basis"])
                pre_max_event_id = self._max_session_row_id_in_tx("events", "session")
                pre_max_sync_id = self._max_session_row_id_in_tx("pf_sync_events", "session_id", optional=True)
                pre_max_pub_id = self._max_session_row_id_in_tx("publications", "session")
                pre_max_conflict_event_id = self._max_session_row_id_in_tx(
                    "pf_conflict_events", "session_id", optional=True
                )
                pre_max_version_id = self._max_version_id_in_tx()
        except BaseException:
            if boundary_opened and self.boundary is not None:
                with suppress(Exception):
                    self.boundary.end_command(chosen_id)
            with self.store.transaction():
                self.store.db.execute("DELETE FROM activities WHERE act_id=?", (chosen_id,))
            raise

        return ActivityScope(
            act_id=chosen_id,
            session_id=self.session,
            cmd=cmd.strip(),
            cwd=norm_cwd,
            started_ns=started_ns,
            pre_snapshot=pre_snapshot,
            boundary_opened=boundary_opened,
            pre_basis=pre_basis,
            pre_max_event_id=pre_max_event_id,
            pre_max_sync_id=pre_max_sync_id,
            pre_max_pub_id=pre_max_pub_id,
            pre_max_conflict_event_id=pre_max_conflict_event_id,
            pre_max_version_id=pre_max_version_id,
        )

    def _find_prior_producer_act(self, path: str, version_id: int, current_act_id: str) -> str | None:
        row = self.store.db.execute(
            """
            SELECT w.act_id
            FROM pf_activity_writes w
            JOIN activities a ON a.act_id = w.act_id
            WHERE w.path = ? AND w.version = ? AND w.act_id != ?
            ORDER BY COALESCE(a.ended_ns, a.started_ns) DESC, a.rowid DESC
            LIMIT 1
            """,
            (path, int(version_id), current_act_id),
        ).fetchone()
        if row is not None:
            return str(row["act_id"])

        # Fallback: check FUSE events linked to an earlier command_id that wrote this version.
        ev_row = self.store.db.execute(
            """
            SELECT e.command_id
            FROM events e
            JOIN activities a ON a.act_id = e.command_id
            WHERE e.path = ? AND e.version = ? AND e.command_id IS NOT NULL AND e.command_id != ?
            ORDER BY e.id DESC
            LIMIT 1
            """,
            (path, int(version_id), current_act_id),
        ).fetchone()
        if ev_row is not None and ev_row["command_id"]:
            return str(ev_row["command_id"])
        return None

    def _find_prior_producer_acts_batch(
        self,
        pairs: Sequence[tuple[str, int]],
        current_act_id: str,
    ) -> dict[tuple[str, int], str]:
        """Batch lookup of prior producer activities inside a read transaction (zero write lock)."""
        if not pairs:
            return {}
        found: dict[tuple[str, int], str] = {}
        missing: set[tuple[str, int]] = set()
        for path, version_id in pairs:
            vid = int(version_id)
            row = self.store.db.execute(
                """
                SELECT w.act_id
                FROM pf_activity_writes w
                JOIN activities a ON a.act_id = w.act_id
                WHERE w.path = ? AND w.version = ? AND w.act_id != ?
                ORDER BY COALESCE(a.ended_ns, a.started_ns) DESC, a.rowid DESC
                LIMIT 1
                """,
                (path, vid, current_act_id),
            ).fetchone()
            if row is not None:
                found[(path, vid)] = str(row["act_id"])
            else:
                missing.add((path, vid))

        if missing:
            missing_vids = sorted({vid for _, vid in missing})
            for idx in range(0, len(missing_vids), _SQLITE_IN_CHUNK):
                chunk = missing_vids[idx : idx + _SQLITE_IN_CHUNK]
                placeholders = ",".join("?" for _ in chunk)
                ev_rows = self.store.db.execute(
                    f"""
                    SELECT e.path, e.version, e.command_id
                    FROM events e
                    JOIN activities a ON a.act_id = e.command_id
                    WHERE e.command_id IS NOT NULL AND e.command_id != ?
                      AND e.version IN ({placeholders})
                    ORDER BY e.id DESC
                    """,
                    (current_act_id, *chunk),
                ).fetchall()
                for ev_row in ev_rows:
                    key = (str(ev_row["path"]), int(ev_row["version"]))
                    if key in missing and key not in found and ev_row["command_id"]:
                        found[key] = str(ev_row["command_id"])
        return found

    def _find_renamed_artifact_inputs_in_tx(
        self,
        renames: Sequence[tuple[str, str, int]],
        current_act_id: str,
        *,
        policy: Any,
    ) -> dict[str, dict[str, int]]:
        """Carry forward visible prior producer causal inputs across cross-command artifact renames.

        For each `(dst_rel, orig_src_rel, pre_src_vid)`, finds visible prior producer activities
        whose written version is in `pre_src_vid`'s consecutive content+exec-equivalent lineage,
        and returns `dst_rel -> {input_path: input_version_id}` preserving exact built-from versions.
        Never leaks foreign unpublished private draft inputs.
        """
        if not renames:
            return {}

        sess_row = self.store.session(self.session)
        max_pub = max(int(sess_row["basis"]), int(sess_row["dispatch"]))
        pub_min_cache: dict[int, int | None] = {}

        def _min_pub(vid: int) -> int | None:
            if vid in pub_min_cache:
                return pub_min_cache[vid]
            row = self.store.db.execute(
                "SELECT MIN(publication) AS mp FROM history WHERE version = ?",
                (int(vid),),
            ).fetchone()
            val = int(row["mp"]) if (row is not None and row["mp"] is not None) else None
            pub_min_cache[vid] = val
            return val

        def _same_content_lineage(root_vid: int) -> set[int]:
            row = self.store.db.execute(
                "SELECT sha256, mode, previous FROM versions WHERE id = ?",
                (int(root_vid),),
            ).fetchone()
            if row is None or not row["sha256"]:
                return {int(root_vid)}
            root_sha = str(row["sha256"])
            root_mode = int(row["mode"])
            root_ifmt = stat.S_IFMT(root_mode)
            root_exec = root_mode & 0o111

            lineage: set[int] = {int(root_vid)}
            stack: list[int] = [int(root_vid)]
            while stack:
                cur = stack.pop()
                cand_parents: list[int] = []
                v_row = self.store.db.execute(
                    "SELECT previous FROM versions WHERE id = ?",
                    (cur,),
                ).fetchone()
                if v_row is not None and v_row["previous"] is not None:
                    cand_parents.append(int(v_row["previous"]))
                try:
                    for mp in self.store.db.execute(
                        "SELECT parent FROM pf_merge_parents WHERE version = ?",
                        (cur,),
                    ).fetchall():
                        cand_parents.append(int(mp["parent"]))
                except sqlite3.OperationalError:
                    pass
                for pvid in cand_parents:
                    if pvid in lineage:
                        continue
                    prow = self.store.db.execute(
                        "SELECT sha256, mode FROM versions WHERE id = ?",
                        (pvid,),
                    ).fetchone()
                    if prow is None or not prow["sha256"]:
                        continue
                    pmode = int(prow["mode"])
                    if (
                        str(prow["sha256"]) == root_sha
                        and stat.S_IFMT(pmode) == root_ifmt
                        and (pmode & 0o111) == root_exec
                    ):
                        lineage.add(pvid)
                        stack.append(pvid)
            return lineage

        write_cols = {
            str(r["name"])
            for r in self.store.db.execute("PRAGMA table_info(pf_activity_writes)").fetchall()
        }
        w_ts_sel = "w.write_done_ns" if "write_done_ns" in write_cols else "NULL AS write_done_ns"
        w_ex_sel = "w.exact_causal" if "exact_causal" in write_cols else "NULL AS exact_causal"
        w_grp_sel = "w.input_group" if "input_group" in write_cols else "NULL AS input_group"
        read_cols = {
            str(r["name"])
            for r in self.store.db.execute("PRAGMA table_info(pf_activity_reads)").fetchall()
        }
        r_ts_sel = "r.first_read_ns" if "first_read_ns" in read_cols else "NULL AS first_read_ns"

        inherited_by_dst: dict[str, dict[str, int]] = {}
        for dst_rel, orig_src, pre_src_vid in renames:
            lineage_vids = sorted(_same_content_lineage(pre_src_vid))
            placeholders = ",".join("?" for _ in lineage_vids)
            w_rows = self.store.db.execute(
                f"""
                SELECT w.act_id, w.version, {w_ts_sel}, {w_ex_sel}, {w_grp_sel}, a.session_id
                FROM pf_activity_writes w
                JOIN activities a ON a.act_id = w.act_id
                WHERE w.path = ? AND w.version IN ({placeholders}) AND w.act_id != ?
                  AND a.ended_ns IS NOT NULL
                ORDER BY CASE WHEN a.session_id = ? THEN 0 ELSE 1 END ASC,
                         COALESCE(a.ended_ns, a.started_ns) DESC, a.rowid DESC
                """,
                (orig_src, *lineage_vids, current_act_id, self.session),
            ).fetchall()
            if not w_rows:
                continue

            merged_inputs: dict[str, int] = {}
            for wr in w_rows:
                aid = str(wr["act_id"])
                wvid = int(wr["version"])
                act_sess = str(wr["session_id"])
                raw_grp = wr["input_group"]
                exact_causal = bool(wr["exact_causal"]) if wr["exact_causal"] is not None else False
                w_done_ns = int(wr["write_done_ns"]) if wr["write_done_ns"] is not None else None

                cand_inputs: list[tuple[str, int]] = []
                used_exact = False
                if raw_grp is not None:
                    used_exact = True
                    if raw_grp:
                        try:
                            for gr in self.store.db.execute(
                                """
                                SELECT input_path, input_version
                                FROM pf_artifact_input_groups
                                WHERE act_id = ? AND input_group = ?
                                """,
                                (aid, str(raw_grp)),
                            ).fetchall():
                                cand_inputs.append((str(gr["input_path"]), int(gr["input_version"])))
                        except sqlite3.OperationalError:
                            pass
                if not used_exact:
                    try:
                        ai_rows = self.store.db.execute(
                            """
                            SELECT input_path, input_version
                            FROM pf_artifact_inputs
                            WHERE act_id = ? AND artifact_path = ? AND artifact_version = ?
                            """,
                            (aid, orig_src, wvid),
                        ).fetchall()
                        if ai_rows or exact_causal:
                            used_exact = True
                            for air in ai_rows:
                                cand_inputs.append((str(air["input_path"]), int(air["input_version"])))
                    except sqlite3.OperationalError:
                        pass
                if not used_exact:
                    for rr in self.store.db.execute(
                        f"""
                        SELECT r.path, r.version, {r_ts_sel}
                        FROM pf_activity_reads r
                        WHERE r.act_id = ?
                        """,
                        (aid,),
                    ).fetchall():
                        r_ns = int(rr["first_read_ns"]) if rr["first_read_ns"] is not None else None
                        if r_ns is not None and w_done_ns is not None and r_ns > w_done_ns:
                            continue
                        cand_inputs.append((str(rr["path"]), int(rr["version"])))

                filtered: list[tuple[str, int]] = []
                foreign_private = False
                for in_p, in_vid in cand_inputs:
                    if in_p in (orig_src, dst_rel):
                        continue
                    if policy.is_untracked(in_p) or policy.is_shared(in_p):
                        continue
                    if act_sess != self.session:
                        mp = _min_pub(in_vid)
                        if mp is None or mp > max_pub:
                            foreign_private = True
                            break
                    filtered.append((in_p, in_vid))
                if foreign_private:
                    continue
                for in_p, in_vid in filtered:
                    merged_inputs.setdefault(in_p, in_vid)

            if merged_inputs:
                inherited_by_dst[dst_rel] = merged_inputs

        return inherited_by_dst

    def finish_activity(
        self,
        scope: ActivityScope,
        *,
        observation: CommandObservation | None = None,
        events: Sequence[TraceEventFrame] = (),
        exit_code: int | None = None,
        duration_ms: int | None = None,
        trace_overhead_ms: int | None = None,
        workspace_root: str | Path | None = None,
        stdout: str = "",
        stderr: str = "",
        extra: Mapping[str, Any] | None = None,
        stdio_frames: Sequence[StdioWriteFrame] | None = None,
    ) -> ActivityRecord:
        """Freeze CPR view, consume `pf-trace` events, apply LogGC, and persist lineage edges."""
        if scope.finished:
            raise RuntimeError(f"activity scope {scope.act_id!r} already finished")
        scope.finished = True

        ended_ns = time.time_ns()
        freeze_result: dict[str, Any] | None = None
        if scope.boundary_opened and self.boundary is not None:
            freeze_result = self.boundary.end_command(scope.act_id)

        # Normalize read evidence exactly once: every downstream consumer sees read frames only for
        # positive-byte reads (v3) or the verbatim legacy open frames (v2).
        normalized_trace = normalize_read_evidence(events)
        events = normalized_trace.events

        derived_observation = False
        if observation is None and events:
            if _SUMMARIZE_SUPPORTS_COMPUTE_CAUSAL:
                observation = summarize_trace(
                    normalized_trace,
                    workspace_root=workspace_root,
                    stdio_frames=stdio_frames,
                    compute_causal=False,
                )
            else:
                observation = summarize_trace(normalized_trace, workspace_root=workspace_root, stdio_frames=stdio_frames)
            derived_observation = True

        eff_exit_code = exit_code
        if eff_exit_code is None and observation is not None:
            eff_exit_code = observation.effective_exit_code
        eff_duration_ms = duration_ms
        if eff_duration_ms is None:
            if observation is not None and observation.duration_ms is not None:
                eff_duration_ms = int(observation.duration_ms)
            else:
                eff_duration_ms = max(0, (ended_ns - scope.started_ns) // 1_000_000)

        policy = self.store.resolve_policy(self.session)

        # Collect paths reported by CPR freeze and by pf-trace.
        cpr_created = dict(freeze_result.get("created_versions") or {}) if freeze_result else {}
        cpr_modified = dict(freeze_result.get("modified_versions") or {}) if freeze_result else {}
        cpr_rewritten = dict(freeze_result.get("rewritten_versions") or {}) if freeze_result else {}
        cpr_ephemeral = set(freeze_result.get("ephemeral_pruned_paths") or ()) if freeze_result else set()

        obs_reads: set[str] = set()
        obs_writes: set[str] = set()
        obs_execs: set[str] = set()
        obs_unlinks: set[str] = set()
        obs_rename_srcs: set[str] = set()
        obs_rename_dsts: set[str] = set()
        rename_pairs: list[tuple[str, str]] = []
        read_first_ns_by_path: dict[str, int] = {}
        write_done_ns_by_path: dict[str, int] = {}

        def _merge_obs_timestamps(src_obs: CommandObservation) -> None:
            for raw_p, ts in src_obs.read_first_ns:
                rel = _safe_relpath(raw_p)
                if rel:
                    prev = read_first_ns_by_path.get(rel)
                    if prev is None or ts < prev:
                        read_first_ns_by_path[rel] = int(ts)
            for raw_p, ts in src_obs.write_done_ns:
                rel = _safe_relpath(raw_p)
                if rel:
                    prev = write_done_ns_by_path.get(rel)
                    if prev is None or ts > prev:
                        write_done_ns_by_path[rel] = int(ts)

        if observation is not None:
            for p in observation.read_paths:
                rel = _safe_relpath(p)
                if rel:
                    obs_reads.add(rel)
            for p in observation.write_paths:
                rel = _safe_relpath(p)
                if rel:
                    obs_writes.add(rel)
            for p in observation.exec_paths:
                rel = _safe_relpath(p)
                if rel:
                    obs_execs.add(rel)
            for p in observation.unlinked_paths:
                rel = _safe_relpath(p)
                if rel:
                    obs_unlinks.add(rel)
            for rec in observation.renamed_paths:
                src_rel = _safe_relpath(rec.src)
                dst_rel = _safe_relpath(rec.dst)
                if src_rel:
                    obs_rename_srcs.add(src_rel)
                if dst_rel:
                    obs_rename_dsts.add(dst_rel)
                if src_rel and dst_rel:
                    rename_pairs.append((src_rel, dst_rel))
            _merge_obs_timestamps(observation)

        if events and not derived_observation:
            if _SUMMARIZE_SUPPORTS_COMPUTE_CAUSAL:
                _merge_obs_timestamps(
                    summarize_trace(normalized_trace, workspace_root=workspace_root, compute_causal=False)
                )
            else:
                _merge_obs_timestamps(summarize_trace(normalized_trace, workspace_root=workspace_root))

        explicit_event_writes, rw_only_paths, event_execs, read_ts_by_path = _extract_event_access_sets(
            events, workspace_root
        )
        obs_execs |= event_execs

        self_written_paths = (
            set(cpr_created) | set(cpr_modified) | set(cpr_rewritten) | obs_writes | obs_rename_dsts
        )
        with self.store.read_transaction():
            post_snapshot = self._snapshot_map()
            (
                transitions_by_path,
                cmd_write_anchors,
                externally_introduced_paths,
                external_vids_by_path,
            ) = self._collect_mid_command_state_in_tx(
                scope,
                post_snapshot,
                self_written_paths=self_written_paths,
            )

        all_observed = (
            obs_reads
            | obs_writes
            | obs_execs
            | obs_unlinks
            | obs_rename_srcs
            | obs_rename_dsts
            | set(cpr_created)
            | set(cpr_modified)
            | set(cpr_rewritten)
            | cpr_ephemeral
        )

        excluded_scratch: set[str] = set()
        pruned_ephemeral: set[str] = set(cpr_ephemeral)

        # LogGC Rule 1 & Tier 3 / `[shared]` untracked filter.
        for rel in all_observed:
            post_node = post_snapshot.get(rel)
            pre_node = scope.pre_snapshot.get(rel)
            mode = int(post_node["mode"]) if post_node else (int(pre_node["mode"]) if pre_node else stat.S_IFREG | 0o644)
            if policy.is_untracked(rel, mode=mode):
                excluded_scratch.add(rel)
                pruned_ephemeral.discard(rel)
                continue
            # Ephemeral inside single command: absent before AND absent after (e.g. mktemp + rm or .tmp -> rename),
            # excluding files externally pulled into the session during this command (e.g. `pf sync && cmd && rm`).
            if pre_node is None and post_node is None and rel not in externally_introduced_paths:
                pruned_ephemeral.add(rel)

        # Resolve write set (surviving non-dir, non-Tier-3, non-ephemeral files).
        write_candidates: set[str] = set()
        for rel in set(cpr_created) | set(cpr_modified) | set(cpr_rewritten):
            if rel in excluded_scratch or rel in pruned_ephemeral:
                continue
            post_node = post_snapshot.get(rel)
            if post_node is not None and _is_file_mode(int(post_node["mode"])):
                write_candidates.add(rel)

        for rel in obs_writes | obs_rename_dsts:
            if rel in excluded_scratch or rel in pruned_ephemeral or rel in write_candidates:
                continue
            post_node = post_snapshot.get(rel)
            if post_node is None or not _is_file_mode(int(post_node["mode"])):
                continue
            pre_node = scope.pre_snapshot.get(rel)
            post_vid = int(post_node["version_id"])
            ext_vids = external_vids_by_path.get(rel, ())
            if freeze_result is not None and post_vid in ext_vids:
                # Version moved because of an external sync/publish/discard, not a FUSE write by this command.
                version_changed = False
            else:
                version_changed = pre_node is None or int(pre_node["version_id"]) != post_vid
            # Include byte-identical explicit writes (O_WRONLY / O_TRUNC / rename target) so
            # deterministic rebuilds update the latest producer and clear STALE ARTIFACTS!
            # Avoid turning an unchanged O_RDWR read-only probe into a spurious write edge.
            if (
                version_changed
                or freeze_result is None
                or rel in explicit_event_writes
                or rel in obs_rename_dsts
                or (rel not in rw_only_paths and rel not in obs_reads)
            ):
                write_candidates.add(rel)

        # Resolve read set (inputs that existed before the command or were externally pulled/restored during it).
        # Before discarding Tier 3 / compiled artifact reads (e.g. `.pyc`, Cython `.so`), give optional
        # TestParserPlugin read-path resolvers a chance to map them back to managed workspace sources,
        # including new sources pulled mid-command by `pf sync`.
        known_read_paths = set(scope.pre_snapshot) | externally_introduced_paths
        resolved_read_map = self.plugins.resolve_read_paths(obs_reads | obs_execs, known_read_paths)
        resolved_read_targets: set[str] = set()
        for raw_obs_path, targets in resolved_read_map.items():
            resolved_read_targets.update(targets)
            raw_ts = read_first_ns_by_path.get(raw_obs_path)
            raw_ts_list = read_ts_by_path.get(raw_obs_path)
            for target in targets:
                if raw_ts is not None:
                    prev = read_first_ns_by_path.get(target)
                    if prev is None or raw_ts < prev:
                        read_first_ns_by_path[target] = raw_ts
                if raw_ts_list:
                    read_ts_by_path.setdefault(target, []).extend(raw_ts_list)

        for rel, first_ts in read_first_ns_by_path.items():
            ts_list = read_ts_by_path.setdefault(rel, [])
            if first_ts not in ts_list:
                ts_list.append(first_ts)
        for rel in list(read_ts_by_path):
            read_ts_by_path[rel] = sorted(set(read_ts_by_path[rel]))

        # Real `pf-trace` and host FUSE `View` both read Linux CLOCK_REALTIME (`time.time_ns()`).
        # Incorporate FUSE `versions.mtime_ns` (the actual last `write()` completion time) into
        # `write_done_ns` only when trace timestamps share the host wall-clock domain (protecting
        # synthetic unit tests using small logical `ts_ns` and guarding against backdated utimes).
        all_trace_ts: list[int] = [
            *read_first_ns_by_path.values(),
            *write_done_ns_by_path.values(),
            *(ev.ts_ns for ev in events),
        ]
        clock_slack_ns = 60_000_000_000  # 60 s slack
        trace_uses_wall_clock = bool(all_trace_ts) and (
            (scope.started_ns - clock_slack_ns) <= min(all_trace_ts)
            and max(all_trace_ts) <= (ended_ns + clock_slack_ns)
        )

        anchor_max_ts_by_path: dict[str, int] = {}
        if trace_uses_wall_clock:
            for anchor in cmd_write_anchors:
                prev_a = anchor_max_ts_by_path.get(anchor.path)
                if prev_a is None or anchor.ts_ns > prev_a:
                    anchor_max_ts_by_path[anchor.path] = anchor.ts_ns

        effective_write_done_ns: dict[str, int | None] = {}
        write_mtime_ns_map: dict[str, int] = {}
        for rel in sorted(write_candidates):
            post_node = post_snapshot[rel]
            w_done_ns = write_done_ns_by_path.get(rel)
            if trace_uses_wall_clock and (rel in cpr_created or rel in cpr_modified or rel in cpr_rewritten):
                cand_ts = anchor_max_ts_by_path.get(rel)
                if cand_ts is None:
                    post_mtime = post_node.get("mtime_ns")
                    if post_mtime is not None:
                        cand_ts = int(post_mtime)
                if cand_ts is not None and scope.started_ns <= cand_ts <= ended_ns:
                    w_done_ns = cand_ts if w_done_ns is None else max(w_done_ns, cand_ts)
                    write_mtime_ns_map[rel] = cand_ts
            effective_write_done_ns[rel] = w_done_ns

        # Reconstruct exact per-artifact causal inputs using this session's resolved Tier-3 scratch policy.
        # Only mark exact causal when `events` is a complete trace covering `observation`'s reads/execs
        # (guarding against synthetic tests that attach a partial 1-event fragment alongside manual
        # `CommandObservation(read_paths=..., exec_paths=...)`).
        exact_source_obs: CommandObservation | None = None
        evidence_obs: CommandObservation | None = observation
        exec_units: tuple[ExecutionUnitSummary, ...] = ()
        uncertain_artifacts: set[str] = set()
        has_stdio_capture = bool(observation.has_stdio_capture) if observation is not None else False
        if events:
            mark("lineage")
            exact_obs = summarize_trace(
                normalized_trace,
                uncertain_artifacts=uncertain_artifacts,
                workspace_root=workspace_root,
                is_scratch=policy.is_untracked,
                is_shared=policy.is_shared,
                write_mtime_ns=write_mtime_ns_map if write_mtime_ns_map else None,
                stdio_frames=stdio_frames,
            )
            mark("attribution")
            evidence_obs = exact_obs
            ev_inputs = {
                rel
                for raw_p in (*exact_obs.read_paths, *exact_obs.exec_paths)
                if (rel := _safe_relpath(raw_p)) is not None
            }
            if not (((obs_reads | obs_execs) - excluded_scratch) - ev_inputs):
                exact_source_obs = exact_obs
            exec_units = exact_obs.exec_units
            if stdio_frames is not None:
                has_stdio_capture = exact_obs.has_stdio_capture
            elif observation is not None and observation.exec_units:
                obs_by_seq = {u.unit_seq: u for u in observation.exec_units if u.unit_seq is not None}
                obs_by_id = {u.unit_id: u for u in observation.exec_units}
                merged_units: list[ExecutionUnitSummary] = []
                for u in exec_units:
                    src_u = obs_by_seq.get(u.unit_seq) if u.unit_seq is not None else None
                    if src_u is None:
                        src_u = obs_by_id.get(u.unit_id)
                    if src_u is not None and (src_u.stdio_stdout or src_u.stdio_stderr or src_u.stdio_combined):
                        merged_units.append(
                            replace(
                                u,
                                stdio_stdout=src_u.stdio_stdout,
                                stdio_stderr=src_u.stdio_stderr,
                                stdio_combined=src_u.stdio_combined,
                            )
                        )
                    else:
                        merged_units.append(u)
                exec_units = tuple(merged_units)
        elif observation is not None:
            if getattr(observation, "artifact_to_input_group", ()) or observation.artifact_causal_inputs:
                exact_source_obs = observation
            exec_units = observation.exec_units

        # Normalize raw exact causal mappings into deduplicated raw groups without re-iterating W x R.
        art_to_raw_gid: dict[str, str] = {}
        raw_group_inputs_raw: dict[str, tuple[str, ...]] = {}
        art_internal_ev_by_path: dict[str, tuple[InternalCausalInputEvidence, ...]] = {}
        if exact_source_obs is not None:
            for raw_art, ev_tuple in getattr(exact_source_obs, "artifact_internal_evidence", ()):
                if not ev_tuple:
                    continue
                art_rel = _safe_relpath(raw_art)
                if art_rel:
                    art_internal_ev_by_path[art_rel] = ev_tuple
            obs_art_to_group = getattr(exact_source_obs, "artifact_to_input_group", ())
            if obs_art_to_group:
                for raw_gid, raw_inputs in getattr(exact_source_obs, "artifact_input_groups", ()):
                    raw_group_inputs_raw[str(raw_gid)] = tuple(raw_inputs)
                for raw_art, raw_gid in obs_art_to_group:
                    art_rel = _safe_relpath(raw_art)
                    if art_rel:
                        art_to_raw_gid[art_rel] = str(raw_gid)
            elif exact_source_obs.artifact_causal_inputs:
                by_obj_id: dict[int, str] = {}
                by_tuple: dict[tuple[str, ...], str] = {}
                for raw_art, raw_inputs in exact_source_obs.artifact_causal_inputs:
                    art_rel = _safe_relpath(raw_art)
                    if not art_rel:
                        continue
                    if not raw_inputs:
                        art_to_raw_gid[art_rel] = ""
                        continue
                    obj_id = id(raw_inputs)
                    raw_gid = by_obj_id.get(obj_id)
                    if raw_gid is None:
                        key_tuple = raw_inputs if isinstance(raw_inputs, tuple) else tuple(raw_inputs)
                        raw_gid = by_tuple.get(key_tuple)
                        if raw_gid is None:
                            raw_gid = f"_r{len(by_tuple) + 1}"
                            by_tuple[key_tuple] = raw_gid
                            raw_group_inputs_raw[raw_gid] = key_tuple
                        by_obj_id[obj_id] = raw_gid
                    art_to_raw_gid[art_rel] = raw_gid

        # Precompute O(E) top-2 write-anchor summaries once so every read resolution is O(1).
        anchor_summary = _WriteAnchorSummary.from_anchors(cmd_write_anchors)
        write_done_top2 = (
            _Top2ByPath.from_pairs(effective_write_done_ns.items()) if trace_uses_wall_clock else _Top2ByPath()
        )

        resolved_reads: dict[str, tuple[dict[str, Any], int | None]] = {}
        for rel in obs_reads | obs_execs | resolved_read_targets:
            if rel in excluded_scratch or rel in pruned_ephemeral or policy.is_untracked(rel):
                continue
            pre_node = scope.pre_snapshot.get(rel)
            if pre_node is None and rel not in externally_introduced_paths:
                # Created inside this same command (self-read), not an external input dependency.
                continue
            read_node, recorded_read_ns = self._resolve_read_node_and_ts(
                rel=rel,
                pre_node=pre_node,
                post_node=post_snapshot.get(rel),
                transitions=transitions_by_path.get(rel, ()),
                read_ts_list=read_ts_by_path.get(rel, ()) if trace_uses_wall_clock else (),
                raw_first_read_ns=read_first_ns_by_path.get(rel),
                cmd_write_anchors=cmd_write_anchors,
                effective_write_done_ns=effective_write_done_ns if trace_uses_wall_clock else {},
                pre_basis=scope.pre_basis,
                externally_introduced=(rel in externally_introduced_paths),
                anchor_summary=anchor_summary,
                write_done_top2=write_done_top2,
            )
            if read_node is None or not _is_file_mode(int(read_node["mode"])):
                continue
            resolved_reads[rel] = (read_node, recorded_read_ns)

        # Prepare ALL write/read rows, prior-producer lookups, exact input groups, and test parsing
        # OUTSIDE `self.store.transaction()` so SQLite `BEGIN IMMEDIATE` holds the lock only for pure writes.
        write_rows: list[tuple[str, int, int, bool, Tier, str | None, int | None]] = []
        for rel in sorted(write_candidates):
            post_node = post_snapshot[rel]
            vid = int(post_node["version_id"])
            vnum, is_draft = self.store.resolve_row_display_version(post_node)
            tier = Tier(int(post_node["tier"]))
            sha = post_node["sha256"]
            write_rows.append((rel, vid, vnum, is_draft, tier, sha, effective_write_done_ns.get(rel)))

        sorted_read_items: list[tuple[str, int, int, bool, Tier, str | None, int | None]] = []
        for rel in sorted(resolved_reads):
            read_node, recorded_read_ns = resolved_reads[rel]
            r_vnum, r_is_draft = self.store.resolve_row_display_version(read_node)
            sorted_read_items.append(
                (
                    rel,
                    int(read_node["version_id"]),
                    r_vnum,
                    r_is_draft,
                    Tier(int(read_node["tier"])),
                    read_node["sha256"],
                    recorded_read_ns,
                )
            )

        if not rename_pairs and events:
            ws_root_p = (
                PurePosixPath(posixpath.normpath(os.fspath(workspace_root)))
                if workspace_root is not None and os.fspath(workspace_root)
                else None
            )
            for ev in events:
                if ev.kind != TraceEventKind.RENAME or not ev.path or not ev.dst_path:
                    continue
                raw_s = posixpath.normpath(ev.path)
                raw_d = posixpath.normpath(ev.dst_path)
                if ws_root_p is not None:
                    sp = PurePosixPath(raw_s)
                    dp = PurePosixPath(raw_d)
                    s_rel = (
                        _safe_relpath(sp.relative_to(ws_root_p).as_posix())
                        if raw_s.startswith("/") and sp != ws_root_p and sp.is_relative_to(ws_root_p)
                        else None
                    )
                    d_rel = (
                        _safe_relpath(dp.relative_to(ws_root_p).as_posix())
                        if raw_d.startswith("/") and dp != ws_root_p and dp.is_relative_to(ws_root_p)
                        else None
                    )
                else:
                    s_rel = _safe_relpath(raw_s)
                    d_rel = _safe_relpath(raw_d)
                if s_rel and d_rel:
                    rename_pairs.append((s_rel, d_rel))
                    obs_rename_srcs.add(s_rel)
                    obs_rename_dsts.add(d_rel)

        # Follow same-command rename chains (`A -> B -> C`) to detect cross-command renames of
        # pre-existing managed files whose prior producer inputs should be carried forward.
        rename_origin_by_dst: dict[str, str] = {}
        for s_rel, d_rel in rename_pairs:
            if s_rel == d_rel:
                continue
            origin = rename_origin_by_dst.get(s_rel, s_rel)
            rename_origin_by_dst[d_rel] = origin
        cross_cmd_renames: list[tuple[str, str, int]] = []
        rename_moved_srcs: dict[str, str] = {}
        for d_rel in sorted(write_candidates):
            orig_src = rename_origin_by_dst.get(d_rel)
            if not orig_src or orig_src == d_rel:
                continue
            if orig_src in cpr_modified or orig_src in obs_writes or orig_src in explicit_event_writes:
                continue
            pre_src = scope.pre_snapshot.get(orig_src)
            if pre_src is None or not _is_file_mode(int(pre_src["mode"])):
                continue
            if policy.is_untracked(orig_src, mode=int(pre_src["mode"])):
                continue
            cross_cmd_renames.append((d_rel, orig_src, int(pre_src["version_id"])))
            if orig_src not in post_snapshot:
                rename_moved_srcs[d_rel] = orig_src

        with self.store.read_transaction():
            prior_producers = self._find_prior_producer_acts_batch(
                [(rel, vid) for rel, vid, _, _, _, _, _ in sorted_read_items],
                scope.act_id,
            )
            rename_inherited_inputs = self._find_renamed_artifact_inputs_in_tx(
                cross_cmd_renames,
                scope.act_id,
                policy=policy,
            )
            promoted_trunk_by_vid: dict[int, int] = {}
            if self.store.is_split_handle_mode:
                draft_read_vids = sorted({vid for _, vid, _, is_draft, _, _, _ in sorted_read_items if is_draft})
                for idx in range(0, len(draft_read_vids), _SQLITE_IN_CHUNK):
                    chunk = draft_read_vids[idx : idx + _SQLITE_IN_CHUNK]
                    placeholders = ",".join("?" for _ in chunk)
                    for row in self.store.db.execute(
                        f"SELECT id, trunk_version FROM versions WHERE id IN ({placeholders}) AND trunk_version IS NOT NULL",
                        chunk,
                    ).fetchall():
                        promoted_trunk_by_vid[int(row["id"])] = int(row["trunk_version"])

        linked_cross_command: list[str] = []
        read_rows: list[tuple[str, int, int, bool, Tier, str | None, int | None]] = []
        backfill_writes: list[tuple[str, str, int]] = []
        for rel, vid, vnum, is_draft, tier, sha, recorded_read_ns in sorted_read_items:
            if is_draft and vid in promoted_trunk_by_vid:
                vnum = promoted_trunk_by_vid[vid]
                is_draft = False
            prior_act = prior_producers.get((rel, vid))
            if prior_act is not None:
                backfill_writes.append((prior_act, rel, vid))
                if tier == Tier.ARTIFACT and rel not in linked_cross_command:
                    linked_cross_command.append(rel)
            read_rows.append((rel, vid, vnum, is_draft, tier, sha, recorded_read_ns))

        read_vid_by_path = {rel: vid for rel, vid, _, _, _, _, _ in read_rows}
        resolved_dyn_cache: dict[tuple[str, int], int] = {}

        def _resolve_in_vid_at_ts(in_rel: str, eff_ts: int) -> int:
            cache_key = (in_rel, eff_ts)
            cached = resolved_dyn_cache.get(cache_key)
            if cached is not None:
                return cached
            default_vid = read_vid_by_path[in_rel]
            in_trs = transitions_by_path.get(in_rel)
            if not in_trs:
                resolved_dyn_cache[cache_key] = default_vid
                return default_vid
            node, _ = self._resolve_read_node_and_ts(
                rel=in_rel,
                pre_node=scope.pre_snapshot.get(in_rel),
                post_node=post_snapshot.get(in_rel),
                transitions=in_trs,
                read_ts_list=(eff_ts,),
                raw_first_read_ns=eff_ts,
                cmd_write_anchors=cmd_write_anchors,
                effective_write_done_ns={},
                pre_basis=scope.pre_basis,
                externally_introduced=(in_rel in externally_introduced_paths),
                anchor_summary=anchor_summary,
                write_done_top2=write_done_top2,
            )
            res_vid = int(node["version_id"]) if (node is not None and _is_file_mode(int(node["mode"]))) else default_vid
            resolved_dyn_cache[cache_key] = res_vid
            return res_vid

        prepared_raw_groups: dict[str, _PreparedRawGroup] = {}
        for raw_gid, raw_inputs in raw_group_inputs_raw.items():
            expanded: set[str] = set()
            for raw_in in raw_inputs:
                in_rel = _safe_relpath(raw_in)
                if not in_rel:
                    continue
                if in_rel in read_vid_by_path:
                    expanded.add(in_rel)
                for mapped_target in resolved_read_map.get(in_rel, ()):
                    if mapped_target in read_vid_by_path:
                        expanded.add(mapped_target)
            sorted_inputs = sorted(expanded)
            base_pairs = tuple((p, read_vid_by_path[p]) for p in sorted_inputs)
            dyn_inputs: list[tuple[str, Sequence[int]]] = []
            if trace_uses_wall_clock:
                for p in sorted_inputs:
                    if transitions_by_path.get(p):
                        in_ts_list = read_ts_by_path.get(p)
                        if in_ts_list:
                            dyn_inputs.append((p, in_ts_list))
            prepared_raw_groups[raw_gid] = _PreparedRawGroup(
                base_set=frozenset(expanded),
                base_pairs=base_pairs,
                dynamic_inputs=tuple(dyn_inputs),
            )

        group_key_to_id: dict[tuple[tuple[str, int], ...], str] = {}
        group_id_to_pairs: dict[str, tuple[tuple[str, int], ...]] = {}
        variant_cache: dict[tuple[str, tuple[tuple[str, int], ...]], str | None] = {}
        # Cache cross-exec internal input resolution per shared evidence tuple so multi-output loads stay O(1).
        internal_ev_meta_cache: dict[int, tuple[frozenset[str], frozenset[str]]] = {}
        internal_ev_resolved_cache: dict[
            tuple[int, str],
            tuple[dict[str, int], frozenset[str], bool],
        ] = {}
        internal_variant_cache: dict[
            tuple[str, int, str, tuple[tuple[str, int], ...]],
            tuple[int, str | None],
        ] = {}
        write_db_rows: list[tuple[str, str, int, int | None, int, str | None]] = []

        def _ev_needs_art_key(art_rel: str, ev_tuple: tuple[InternalCausalInputEvidence, ...]) -> bool:
            ev_id = id(ev_tuple)
            meta = internal_ev_meta_cache.get(ev_id)
            if meta is None:
                ev_paths = frozenset(ev.path for ev in ev_tuple)
                ev_renames = frozenset(dst for ev in ev_tuple for dst in ev.renamed_to_paths)
                meta = (ev_paths, ev_renames)
                internal_ev_meta_cache[ev_id] = meta
            ev_paths, ev_renames = meta
            return art_rel in ev_paths or art_rel in ev_renames

        def _resolve_internal_evidence(
            art_rel: str,
            ev_tuple: tuple[InternalCausalInputEvidence, ...],
            *,
            art_key: str,
        ) -> tuple[dict[str, int], frozenset[str], bool]:
            ckey = (id(ev_tuple), art_key)
            cached = internal_ev_resolved_cache.get(ckey)
            if cached is not None:
                return cached

            internal_vids: dict[str, int] = {}
            drop_paths: set[str] = set()
            is_incomplete = False

            for ev in ev_tuple:
                in_rel = _safe_relpath(ev.path)
                if not in_rel or in_rel == art_rel:
                    continue
                if in_rel in excluded_scratch or policy.is_untracked(in_rel):
                    drop_paths.add(in_rel)
                    continue
                if ev.status == "excluded":
                    drop_paths.add(in_rel)
                    continue

                pre_n = scope.pre_snapshot.get(in_rel)
                post_n = post_snapshot.get(in_rel)
                trs = transitions_by_path.get(in_rel, ())
                has_persisted_tr = any(
                    tr.node is not None and _is_file_mode(int(tr.node["mode"]))
                    for tr in trs
                )
                renamed_to_surviving_other = any(
                    (dst_rel := _safe_relpath(dst)) is not None
                    and dst_rel != art_rel
                    and dst_rel in post_snapshot
                    and _is_file_mode(int(post_snapshot[dst_rel]["mode"]))
                    for dst in ev.renamed_to_paths
                )
                if (
                    pre_n is None
                    and post_n is None
                    and in_rel not in externally_introduced_paths
                    and not has_persisted_tr
                    and not renamed_to_surviving_other
                ):
                    # Pure ephemeral temp file (LogGC Rule 1): exclude without marking incomplete.
                    drop_paths.add(in_rel)
                    continue

                # Attempt exact mid-command persisted version resolution (e.g. flushed via `pf publish`).
                mid_vid: int | None = None
                if trace_uses_wall_clock and trs and not any(tr.ts_ns is None for tr in trs):
                    tr_before = None
                    for tr in trs:
                        if tr.ts_ns is not None and tr.ts_ns <= ev.read_ts_ns:
                            tr_before = tr
                    if (
                        tr_before is not None
                        and tr_before.node is not None
                        and _is_file_mode(int(tr_before.node["mode"]))
                        and tr_before.ts_ns is not None
                        and ev.latest_prior_write_open_ns <= tr_before.ts_ns < ev.read_ts_ns
                    ):
                        mid_vid = int(tr_before.node["version_id"])

                if ev.status == "ambiguous":
                    if ev.has_post_read_mutation and mid_vid is not None:
                        internal_vids[in_rel] = mid_vid
                    else:
                        drop_paths.add(in_rel)
                        is_incomplete = True
                    continue

                has_post_read_tr = trace_uses_wall_clock and any(
                    tr.ts_ns is not None and tr.ts_ns > ev.read_ts_ns for tr in trs
                )
                has_untimed_ext_tr = any(tr.ts_ns is None and tr.source != "self_write" for tr in trs)
                if (
                    not ev.has_post_read_mutation
                    and not has_post_read_tr
                    and not has_untimed_ext_tr
                    and post_n is not None
                    and _is_file_mode(int(post_n["mode"]))
                ):
                    internal_vids[in_rel] = int(post_n["version_id"])
                elif mid_vid is not None:
                    internal_vids[in_rel] = mid_vid
                else:
                    # CPR-collapsed overwrite, post-read delete, or post-read rename:
                    # keep known dependencies and mark incomplete; never backfill final version.
                    drop_paths.add(in_rel)
                    is_incomplete = True

            result = (internal_vids, frozenset(drop_paths), is_incomplete)
            internal_ev_resolved_cache[ckey] = result
            return result

        for art_rel, art_vid, _, _, _, _, art_w_ns in write_rows:
            raw_gid = art_to_raw_gid.get(art_rel)
            inherited_for_art = rename_inherited_inputs.get(art_rel)
            moved_src_for_art = rename_moved_srcs.get(art_rel)
            if raw_gid is None and not inherited_for_art and moved_src_for_art is None:
                write_db_rows.append((scope.act_id, art_rel, art_vid, art_w_ns, 0, None))
                continue

            raw_info = prepared_raw_groups.get(raw_gid) if raw_gid else None
            ev_tuple = art_internal_ev_by_path.get(art_rel)

            # Fast path when no cross-exec internal evidence or cross-command rename applies (0% overhead).
            if ev_tuple is None and not inherited_for_art and moved_src_for_art is None:
                if (
                    raw_info is None
                    or not raw_info.base_pairs
                    or (len(raw_info.base_pairs) == 1 and art_rel in raw_info.base_set)
                ):
                    write_db_rows.append((scope.act_id, art_rel, art_vid, art_w_ns, 1, None))
                    continue

                overrides_list: list[tuple[str, int]] = []
                if art_w_ns is not None and raw_info.dynamic_inputs:
                    for in_rel, in_ts_list in raw_info.dynamic_inputs:
                        if in_rel == art_rel:
                            continue
                        idx = bisect_right(in_ts_list, art_w_ns)
                        if idx > 0:
                            eff_ts = in_ts_list[idx - 1]
                            in_vid = _resolve_in_vid_at_ts(in_rel, eff_ts)
                            if in_vid != read_vid_by_path[in_rel]:
                                overrides_list.append((in_rel, in_vid))
                overrides = tuple(overrides_list)

                # Share the group intact across all artifacts with identical resolved pairs; readers
                # (`staleness.py`, `reconcile.py`) project out `input_path == artifact_path`, preventing
                # O(W^2) group shattering when one unit reads & rewrites W pre-existing files.
                vkey = (raw_gid, overrides)
                if vkey in variant_cache:
                    assigned_group = variant_cache[vkey]
                else:
                    if not overrides:
                        resolved_pairs = raw_info.base_pairs
                    else:
                        ovr_map = dict(overrides)
                        resolved_pairs = tuple((p, ovr_map.get(p, v)) for p, v in raw_info.base_pairs)
                    assigned_group = group_key_to_id.get(resolved_pairs)
                    if assigned_group is None:
                        assigned_group = f"g{len(group_key_to_id) + 1}"
                        group_key_to_id[resolved_pairs] = assigned_group
                        group_id_to_pairs[assigned_group] = resolved_pairs
                    variant_cache[vkey] = assigned_group

                write_db_rows.append((scope.act_id, art_rel, art_vid, art_w_ns, 1, assigned_group))
                continue

            if ev_tuple is not None:
                art_key = art_rel if _ev_needs_art_key(art_rel, ev_tuple) else ""
                internal_vids, drop_paths, is_incomplete = _resolve_internal_evidence(
                    art_rel, ev_tuple, art_key=art_key
                )
            else:
                art_key = ""
                internal_vids, drop_paths, is_incomplete = {}, frozenset(), False

            overrides_list = []
            if raw_info is not None and art_w_ns is not None and raw_info.dynamic_inputs:
                for in_rel, in_ts_list in raw_info.dynamic_inputs:
                    if in_rel == art_rel or in_rel in drop_paths or in_rel in internal_vids:
                        continue
                    idx = bisect_right(in_ts_list, art_w_ns)
                    if idx > 0:
                        eff_ts = in_ts_list[idx - 1]
                        in_vid = _resolve_in_vid_at_ts(in_rel, eff_ts)
                        if in_vid != read_vid_by_path[in_rel]:
                            overrides_list.append((in_rel, in_vid))
            overrides_t = tuple(overrides_list)

            # Avoid O(W * R log R) when W outputs share the same (raw_gid, ev_tuple, overrides).
            # Specialize key if `art_rel` itself is the sole entry in base_set/internal_vids.
            if ev_tuple is not None and not inherited_for_art and moved_src_for_art is None:
                ivkey = (
                    raw_gid or "",
                    id(ev_tuple),
                    art_key or (art_rel if (raw_info is not None and art_rel in raw_info.base_set and len(raw_info.base_set) <= 1) else ""),
                    overrides_t,
                )
                cached_iv = internal_variant_cache.get(ivkey)
                if cached_iv is not None:
                    exact_flag, assigned_group = cached_iv
                    write_db_rows.append((scope.act_id, art_rel, art_vid, art_w_ns, exact_flag, assigned_group))
                    continue
            else:
                ivkey = None

            merged_map: dict[str, int] = {}
            if raw_info is not None:
                for p, v in raw_info.base_pairs:
                    if p not in drop_paths:
                        merged_map[p] = v
            for p, v in overrides_t:
                merged_map[p] = v
            for p, v in internal_vids.items():
                merged_map[p] = v
            if moved_src_for_art is not None:
                merged_map.pop(moved_src_for_art, None)
            if inherited_for_art:
                for p, v in inherited_for_art.items():
                    if p != art_rel and p not in drop_paths:
                        merged_map.setdefault(p, v)

            exact_flag = 0 if is_incomplete else 1
            if not merged_map or (len(merged_map) == 1 and art_rel in merged_map):
                # Empty known set: when incomplete, store input_group="" (non-NULL) so staleness
                # and reconcile do not fall back to unrelated `pf_activity_reads` and report unknown.
                assigned_group_out: str | None = "" if is_incomplete else None
                if ivkey is not None:
                    internal_variant_cache[ivkey] = (exact_flag, assigned_group_out)
                write_db_rows.append((scope.act_id, art_rel, art_vid, art_w_ns, exact_flag, assigned_group_out))
                continue

            resolved_pairs = tuple(sorted(merged_map.items()))
            assigned_group = group_key_to_id.get(resolved_pairs)
            if assigned_group is None:
                assigned_group = f"g{len(group_key_to_id) + 1}"
                group_key_to_id[resolved_pairs] = assigned_group
                group_id_to_pairs[assigned_group] = resolved_pairs
            if ivkey is not None:
                internal_variant_cache[ivkey] = (exact_flag, assigned_group)

            write_db_rows.append((scope.act_id, art_rel, art_vid, art_w_ns, exact_flag, assigned_group))

        # Read evidence that produced no exact edge: open-only / EOF / failed reads are kept as
        # observations; mmap-only or identity-unproven reads are partial evidence, so this
        # command's artifacts are marked incomplete (known inputs kept, never fabricated).
        if normalized_trace.read_evidence is not None:
            act_read_evidence: str | None = str(normalized_trace.read_evidence)
        elif evidence_obs is not None and getattr(evidence_obs, "read_evidence", None) is not None:
            act_read_evidence = str(evidence_obs.read_evidence)
        else:
            act_read_evidence = None
        read_paths_final = {rel for rel, *_ in read_rows}
        observation_refs: list[ActivityReadObservation] = []
        for raw_obs_path, obs_kind, obs_ts in getattr(evidence_obs, "read_observations", ()):
            obs_rel = _safe_relpath(raw_obs_path)
            if (
                not obs_rel
                or obs_rel in read_paths_final
                or obs_rel in excluded_scratch
                or obs_rel in pruned_ephemeral
                or policy.is_untracked(obs_rel)
                or policy.is_shared(obs_rel)
            ):
                continue
            obs_pre = scope.pre_snapshot.get(obs_rel)
            if obs_pre is None and obs_rel not in externally_introduced_paths:
                # Created by this same command: not an input observation.
                continue
            obs_vid: int | None = None
            obs_handle: str | None = None
            if obs_pre is not None and _is_file_mode(int(obs_pre["mode"])):
                obs_vid = int(obs_pre["version_id"])
                o_vnum, o_draft = self.store.resolve_row_display_version(obs_pre)
                obs_handle = format_version_handle(obs_rel, o_vnum, is_draft=o_draft)
            observation_refs.append(
                ActivityReadObservation(
                    path=obs_rel,
                    kind=str(ReadObservationKind(obs_kind)),
                    version_id=obs_vid,
                    handle=obs_handle,
                    first_ts_ns=int(obs_ts),
                )
            )
        observation_refs.sort(key=lambda o: (o.path, o.kind))
        partial = (
            any(o.is_partial for o in observation_refs)
            or getattr(observation, "truncated", False)
            or getattr(observation, "malformed_lines", 0)
        )
        if partial or uncertain_artifacts:
            write_db_rows = [
                (a_id, a_rel, a_vid, a_ns, 0, "" if a_grp is None else a_grp)
                if partial or a_rel in uncertain_artifacts
                else (a_id, a_rel, a_vid, a_ns, flag, a_grp)
                for a_id, a_rel, a_vid, a_ns, flag, a_grp in write_db_rows
            ]
        observation_db_rows = [
            (scope.act_id, o.path, o.kind, o.version_id, o.first_ts_ns) for o in observation_refs
        ]

        artifact_group_rows: list[tuple[str, str, str, int]] = [
            (scope.act_id, gid, in_rel, in_vid)
            for gid, pairs in group_id_to_pairs.items()
            for in_rel, in_vid in pairs
        ]
        read_db_rows: list[tuple[str, str, int, int | None]] = [
            (scope.act_id, rel, vid, r_ns) for rel, vid, _, _, _, _, r_ns in read_rows
        ]

        read_refs: list[ActivityFileRef] = [
            ActivityFileRef(
                path=rel, version_id=vid, version=vnum, tier=tier, sha256=sha, causal_ts_ns=r_ns, is_draft=is_draft
            )
            for rel, vid, vnum, is_draft, tier, sha, r_ns in read_rows
        ]
        write_refs: list[ActivityFileRef] = [
            ActivityFileRef(
                path=rel, version_id=vid, version=vnum, tier=tier, sha256=sha, causal_ts_ns=w_ns, is_draft=is_draft
            )
            for rel, vid, vnum, is_draft, tier, sha, w_ns in write_rows
        ]

        # Optional TestParserPlugin refinement & test_input_rows preparation (pure Python, outside write lock).
        parse_extra: dict[str, Any] = dict(extra) if extra else {}
        act_workspace_scope = classify_workspace_scope(
            cmd=scope.cmd,
            cwd=scope.cwd,
            workspace_root=workspace_root,
            exec_units=exec_units,
            has_workspace_io=bool(read_rows or write_rows),
            explicit_scope=str(parse_extra["workspace_scope"]) if parse_extra.get("workspace_scope") else None,
        )
        observed_text_vids: dict[str, int] = {}
        for ref in read_refs:
            if ref.tier == Tier.SOURCE:
                observed_text_vids[ref.path] = ref.version_id
        for ref in write_refs:
            if ref.tier == Tier.SOURCE and ref.path not in observed_text_vids:
                observed_text_vids[ref.path] = ref.version_id
        observed_text_cache: dict[str, str | None] = {}

        def _read_observed_file(raw_path: str) -> str | None:
            rel = _safe_relpath(raw_path)
            if rel is None or rel not in observed_text_vids:
                return None
            if rel in observed_text_cache:
                return observed_text_cache[rel]
            text: str | None = None
            try:
                raw_bytes = self.store.read_version_bytes(observed_text_vids[rel])
                if len(raw_bytes) <= DEFAULT_MAX_TEXT_BYTES and b"\x00" not in raw_bytes:
                    text = raw_bytes.decode("utf-8")
            except Exception:
                text = None
            observed_text_cache[rel] = text
            return text

        parse_extra.setdefault("policy", policy)
        parse_extra.setdefault("is_derived_path", policy.is_derived)
        parse_extra.setdefault("is_policy_test_path", policy.is_test_script)
        parse_extra["explicit_check"] = bool(parse_extra.get("explicit_check"))
        parse_extra.setdefault(
            "explicit_check_unit_ids",
            extract_explicit_check_unit_ids(exec_units),
        )
        parse_extra.setdefault("workspace_root", workspace_root)
        parse_extra.setdefault("workspace_scope", str(act_workspace_scope))
        # Membership is scoped to this session. Unread candidates never become input edges.
        parse_extra["workspace_has_path"] = known_read_paths.__contains__
        parse_extra.setdefault("resolved_read_map", resolved_read_map)
        parse_extra.setdefault("read_observed_file", _read_observed_file)
        parse_ctx = TestParseContext(
            act_id=scope.act_id,
            cmd=scope.cmd,
            cwd=scope.cwd,
            exit_code=eff_exit_code,
            stdout=stdout,
            stderr=stderr,
            read_paths=tuple(r.path for r in read_refs),
            write_paths=tuple(w.path for w in write_refs),
            exec_paths=tuple(sorted(p for p in obs_execs if not policy.is_shared(p))),
            extra=parse_extra,
            exec_units=exec_units,
            has_stdio_capture=has_stdio_capture,
        )
        # Partial command output can include successful subtests before an interruption.
        # Keep the raw evidence and file edges, but never promote a partial capture.
        incomplete = parse_extra.get("cancelled") or (
            getattr(observation, "truncated", False) or getattr(observation, "malformed_lines", 0)
        )
        parsed_test = None if incomplete else self.plugins.parse_test_activity(parse_ctx)
        test_input_rows: list[tuple[str, str, str, int]] = []
        test_input_counts_by_group: dict[str, int] = {}
        unit_by_group = {f"u{u.unit_id}": u for u in exec_units}
        if parsed_test is not None and parsed_test.cases:
            seen_groups: dict[str, None] = {}
            for case in parsed_test.cases:
                if case.test_group and case.test_group in unit_by_group:
                    seen_groups.setdefault(case.test_group, None)

            completed_writes = {
                path: (vid, write_mtime_ns_map[path]) for path, vid, *_ in write_rows if path in write_mtime_ns_map
            }
            for group in seen_groups:
                unit = unit_by_group[group]
                unit_end_ns = unit.ended_ns if unit.ended_ns > 0 else None
                unit_written = {_safe_relpath(p) for p in unit.written_paths if _safe_relpath(p)}
                unit_explicit_written = {
                    _safe_relpath(p) for p in unit.explicit_written_paths if _safe_relpath(p)
                }
                unit_inputs: set[str] = set()
                for raw_in in unit.causal_read_paths:
                    in_rel = _safe_relpath(raw_in)
                    if not in_rel:
                        continue
                    unit_inputs.add(in_rel)
                    for mapped_target in resolved_read_map.get(in_rel, ()):
                        unit_inputs.add(mapped_target)

                group_count = 0
                for in_rel in sorted(unit_inputs):
                    if in_rel in excluded_scratch or in_rel in pruned_ephemeral or policy.is_untracked(in_rel):
                        continue
                    if in_rel in unit_explicit_written or (
                        in_rel in unit_written
                        and (
                            in_rel in write_candidates
                            or in_rel in pruned_ephemeral
                            or in_rel not in rw_only_paths
                        )
                    ):
                        continue
                    # A source created by an earlier process is not an external
                    # activity input, but a later test can consume its frozen version.
                    prior_write = completed_writes.get(in_rel)
                    if prior_write and prior_write[1] <= unit.started_ns and in_rel in (unit.subtree_read_paths or ()):
                        in_vid = prior_write[0]
                    else:
                        in_vid = read_vid_by_path.get(in_rel)
                        if in_vid is None:
                            continue
                    in_trs = transitions_by_path.get(in_rel)
                    if in_trs and trace_uses_wall_clock and unit_end_ns is not None and in_rel in read_vid_by_path:
                        in_ts_list = read_ts_by_path.get(in_rel, ())
                        idx = bisect_right(in_ts_list, unit_end_ns)
                        eff_ts = in_ts_list[idx - 1] if idx > 0 else unit_end_ns
                        in_vid = _resolve_in_vid_at_ts(in_rel, eff_ts)
                    test_input_rows.append((scope.act_id, group, in_rel, in_vid))
                    group_count += 1
                test_input_counts_by_group[group] = group_count

        has_trace_stream = bool(events) or bool(getattr(observation, "has_trace_stream", False))
        if events:
            has_cmd_start = any(ev.kind == TraceEventKind.CMD_START for ev in events)
            has_cmd_end = any(ev.kind == TraceEventKind.CMD_END for ev in events)
        else:
            has_cmd_start = bool(getattr(observation, "has_cmd_start", False))
            has_cmd_end = bool(getattr(observation, "has_cmd_end", False))

        has_partial_trace = bool(partial) or bool(uncertain_artifacts) or bool(parse_extra.get("cancelled"))
        compound_cmd = is_unseparated_compound_command(scope.cmd)
        unseparated_test_compound = bool(
            compound_cmd
            and parsed_test is not None
            and any(case.test_group is None or case.test_group not in unit_by_group for case in parsed_test.cases)
        )
        unseparated_artifact_compound = bool(compound_cmd and write_rows and exact_source_obs is None)
        unseparated_read_compound = bool(compound_cmd and read_rows and not exec_units and exact_source_obs is None)
        unseparated_compound = (
            unseparated_test_compound or unseparated_artifact_compound or unseparated_read_compound
        )

        # Distinguish genuine untraced 0-read synthetic observations from real syscall/legacy traces.
        if (
            not has_trace_stream
            and not read_rows
            and not test_input_rows
            and not artifact_group_rows
            and (
                observation is None
                or (
                    getattr(observation, "event_count", 0) == 0
                    and not getattr(observation, "has_trace_stream", False)
                )
            )
        ):
            act_read_evidence = None

        act_completeness = classify_activity_completeness(
            has_trace_stream=has_trace_stream,
            has_cmd_start=has_cmd_start,
            has_cmd_end=has_cmd_end,
            read_evidence=act_read_evidence,
            has_proven_reads=bool(read_rows or test_input_rows or artifact_group_rows),
            has_partial_trace=has_partial_trace,
            unseparated_compound=unseparated_compound,
        )

        if parsed_test is not None and parsed_test.cases:
            clean_v3_lifecycle = bool(
                has_trace_stream
                and act_read_evidence == str(ReadEvidence.SYSCALL)
                and has_cmd_start
                and has_cmd_end
                and not has_partial_trace
            )
            tagged_cases: list[TestCaseOutcome] = []
            for case in parsed_test.cases:
                if case.test_group is not None and case.test_group in unit_by_group:
                    unit = unit_by_group[case.test_group]
                    if has_partial_trace:
                        c_comp = InputCompleteness.PARTIAL
                    elif test_input_counts_by_group.get(case.test_group, 0) > 0:
                        c_comp = InputCompleteness.OBSERVED
                    elif clean_v3_lifecycle:
                        c_comp = InputCompleteness.CONFIRMED_EMPTY
                    else:
                        c_comp = InputCompleteness.UNOBSERVED
                    c_scope = (
                        case.workspace_scope
                        if case.workspace_scope is not None
                        else str(
                            classify_workspace_scope(
                                cmd=scope.cmd,
                                cwd=scope.cwd,
                                workspace_root=workspace_root,
                                exec_units=(unit,),
                                has_workspace_io=bool(unit.subtree_read_paths),
                                explicit_scope=(
                                    str(parse_extra["workspace_scope"])
                                    if extra and extra.get("workspace_scope")
                                    else None
                                ),
                            )
                        )
                    )
                else:
                    if has_partial_trace or compound_cmd:
                        c_comp = InputCompleteness.PARTIAL
                    elif read_rows:
                        c_comp = InputCompleteness.OBSERVED
                    elif act_completeness == InputCompleteness.CONFIRMED_EMPTY:
                        c_comp = InputCompleteness.CONFIRMED_EMPTY
                    else:
                        c_comp = InputCompleteness.UNOBSERVED
                    c_scope = case.workspace_scope or str(act_workspace_scope)

                if c_scope in (WorkspaceScope.FOREIGN_TREE, WorkspaceScope.UNKNOWN):
                    eff_file_path: str | None = None
                    eff_def_res = str(DefinitionResolution.UNKNOWN)
                else:
                    eff_file_path = case.file_path
                    if eff_file_path is None:
                        eff_def_res = str(DefinitionResolution.UNKNOWN)
                    elif case.definition_resolution is not None:
                        eff_def_res = str(case.definition_resolution)
                    else:
                        eff_def_res = str(DefinitionResolution.FRAMEWORK_DIRECT)

                tagged_cases.append(
                    replace(
                        case,
                        file_path=eff_file_path,
                        input_completeness=str(c_comp),
                        definition_resolution=eff_def_res,
                        workspace_scope=c_scope,
                    )
                )
            parsed_test = TestParseResult(
                framework=parsed_test.framework,
                act_id=parsed_test.act_id,
                cases=tuple(tagged_cases),
                resolved_reads=(
                    parsed_test.resolved_reads
                    if parsed_test.resolved_reads
                    else tuple(sorted(resolved_read_targets))
                ),
            )

        eff_overhead_ms = max(0, int(trace_overhead_ms)) if trace_overhead_ms is not None else None
        # Persist atomically: ONLY pure SQL writes inside BEGIN IMMEDIATE.
        mark("activity_persist")
        with self.store.transaction():
            self.store.db.execute(
                """
                UPDATE activities
                SET exit_code = ?, duration_ms = ?, trace_overhead_ms = ?, ended_ns = ?,
                    read_evidence = ?, input_completeness = ?, workspace_scope = ?
                WHERE act_id = ?
                """,
                (
                    eff_exit_code,
                    eff_duration_ms,
                    eff_overhead_ms,
                    ended_ns,
                    act_read_evidence,
                    str(act_completeness),
                    str(act_workspace_scope),
                    scope.act_id,
                ),
            )
            if observation_db_rows:
                self.store.db.executemany(
                    """
                    INSERT OR IGNORE INTO pf_activity_read_observations(
                        act_id, path, kind, version, first_ts_ns
                    ) VALUES(?, ?, ?, ?, ?)
                    """,
                    observation_db_rows,
                )
            if backfill_writes:
                self.store.db.executemany(
                    "INSERT OR IGNORE INTO pf_activity_writes(act_id, path, version) VALUES(?, ?, ?)",
                    backfill_writes,
                )
            if read_db_rows:
                self.store.db.executemany(
                    "INSERT OR IGNORE INTO pf_activity_reads(act_id, path, version, first_read_ns) VALUES(?, ?, ?, ?)",
                    read_db_rows,
                )
            if write_db_rows:
                self.store.db.executemany(
                    """
                    INSERT OR IGNORE INTO pf_activity_writes(
                        act_id, path, version, write_done_ns, exact_causal, input_group
                    ) VALUES(?, ?, ?, ?, ?, ?)
                    """,
                    write_db_rows,
                )
            if artifact_group_rows:
                self.store.db.executemany(
                    """
                    INSERT OR IGNORE INTO pf_artifact_input_groups(
                        act_id, input_group, input_path, input_version
                    ) VALUES(?, ?, ?, ?)
                    """,
                    artifact_group_rows,
                )
            if stdout or stderr:
                self.store.record_activity_output(scope.act_id, stdout, stderr)
            if parsed_test is not None and parsed_test.cases:
                self.store.record_activity_test_cases(scope.act_id, parsed_test)
            if test_input_rows:
                self.store.record_test_inputs(test_input_rows)

        mark("remaining")
        return ActivityRecord(
            act_id=scope.act_id,
            session_id=self.session,
            cmd=scope.cmd,
            cwd=scope.cwd,
            exit_code=eff_exit_code,
            duration_ms=eff_duration_ms,
            started_ns=scope.started_ns,
            ended_ns=ended_ns,
            reads=tuple(read_refs),
            writes=tuple(write_refs),
            pruned_ephemeral_paths=tuple(sorted(pruned_ephemeral)),
            promoted_to_tier2=(),
            linked_cross_command_artifacts=tuple(sorted(linked_cross_command)),
            excluded_scratch_paths=tuple(sorted(excluded_scratch)),
            freeze_result=freeze_result,
            truncated=bool(observation.truncated) if observation is not None else False,
            warnings=tuple(
                dict.fromkeys((*getattr(observation, "warnings", ()), *getattr(evidence_obs, "warnings", ())))
            ),
            test_result=parsed_test,
            resolved_read_paths=tuple(sorted(resolved_read_targets)),
            read_evidence=act_read_evidence,
            read_observations=tuple(observation_refs),
            input_completeness=str(act_completeness),
            workspace_scope=str(act_workspace_scope),
        )

    @contextmanager
    def activity_window(
        self,
        cmd: str,
        cwd: str | Path = ".",
        *,
        act_id: str | None = None,
    ):
        """Context manager ensuring CPR `end_command` is always invoked even on error."""
        scope = self.begin_activity(cmd, cwd, act_id=act_id)
        try:
            yield scope
        finally:
            if not scope.finished:
                self.finish_activity(scope, exit_code=-1)


# ---------------------------------------------------------------------------
# Read-only query helpers over persisted activity lineage
# ---------------------------------------------------------------------------


def _load_activity_edges(store: Store, table: str, act_id: str) -> tuple[ActivityFileRef, ...]:
    if table == "pf_activity_reads":
        ts_col = "first_read_ns"
    elif table == "pf_activity_writes":
        ts_col = "write_done_ns"
    else:
        raise ValueError(f"invalid activity edge table: {table!r}")
    cols = {str(r["name"]) for r in store.db.execute(f"PRAGMA table_info({table})").fetchall()}
    ts_select = f"e.{ts_col} AS causal_ts_ns" if ts_col in cols else "NULL AS causal_ts_ns"
    v_cols = store.version_handle_cols("v")
    rows = store.db.execute(
        f"""
        SELECT e.path, v.id AS version_id, v.version, {v_cols}, v.tier, v.sha256, {ts_select}
        FROM {table} e
        JOIN versions v ON v.id = e.version
        WHERE e.act_id = ?
        ORDER BY e.path ASC, v.version ASC
        """,
        (act_id,),
    ).fetchall()
    refs: list[ActivityFileRef] = []
    for r in rows:
        disp_ver, is_draft = store.resolve_row_display_version(r)
        refs.append(
            ActivityFileRef(
                path=str(r["path"]),
                version_id=int(r["version_id"]),
                version=disp_ver,
                tier=Tier(int(r["tier"])),
                sha256=r["sha256"],
                causal_ts_ns=int(r["causal_ts_ns"]) if r["causal_ts_ns"] is not None else None,
                is_draft=is_draft,
            )
        )
    return tuple(refs)


def _load_read_observations(store: Store, act_id: str) -> tuple[ActivityReadObservation, ...]:
    exists = store.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'pf_activity_read_observations'"
    ).fetchone()
    if exists is None:
        return ()
    v_cols = store.version_handle_cols("v")
    rows = store.db.execute(
        f"""
        SELECT o.path, o.kind, o.version AS version_id, o.first_ts_ns, v.version, {v_cols}
        FROM pf_activity_read_observations o
        LEFT JOIN versions v ON v.id = o.version
        WHERE o.act_id = ?
        ORDER BY o.path ASC, o.kind ASC
        """,
        (act_id,),
    ).fetchall()
    out: list[ActivityReadObservation] = []
    for r in rows:
        handle: str | None = None
        if r["version_id"] is not None and r["version"] is not None:
            disp_ver, is_draft = store.resolve_row_display_version(r)
            handle = format_version_handle(str(r["path"]), disp_ver, is_draft=is_draft)
        out.append(
            ActivityReadObservation(
                path=str(r["path"]),
                kind=str(r["kind"]),
                version_id=int(r["version_id"]) if r["version_id"] is not None else None,
                handle=handle,
                first_ts_ns=int(r["first_ts_ns"]) if r["first_ts_ns"] is not None else None,
            )
        )
    return tuple(out)


def _row_read_evidence(row: sqlite3.Row, reads: tuple[ActivityFileRef, ...]) -> str | None:
    """Persisted tag; NULL rows that carry reads predate TB4-R3-7.7 and used legacy open semantics."""
    keys = row.keys()
    raw = row["read_evidence"] if "read_evidence" in keys else None
    if raw is not None:
        return str(raw)
    return str(ReadEvidence.LEGACY_OPEN) if reads else None


def _row_input_completeness(
    row: sqlite3.Row,
    reads: tuple[ActivityFileRef, ...],
    read_obs: tuple[ActivityReadObservation, ...],
) -> str:
    keys = row.keys()
    raw_comp = row["input_completeness"] if "input_completeness" in keys else None
    raw_ev = row["read_evidence"] if "read_evidence" in keys else None
    return resolve_persisted_activity_completeness(
        str(raw_comp) if raw_comp is not None else None,
        str(raw_ev) if raw_ev is not None else None,
        has_reads=bool(reads),
        has_partial_observations=any(o.is_partial for o in read_obs),
    )


def _row_workspace_scope(row: sqlite3.Row) -> str:
    keys = row.keys()
    raw_scope = row["workspace_scope"] if "workspace_scope" in keys else None
    return resolve_persisted_workspace_scope(str(raw_scope) if raw_scope is not None else None)


def get_activity(store: Store, act_id: str) -> ActivityRecord | None:
    """Load a single persisted `ActivityRecord` with its read/write version edges."""
    with store.read_transaction():
        row = store.db.execute("SELECT * FROM activities WHERE act_id = ?", (act_id,)).fetchone()
        if row is None:
            return None
        reads = _load_activity_edges(store, "pf_activity_reads", act_id)
        writes = _load_activity_edges(store, "pf_activity_writes", act_id)
        test_res = store.get_activity_test_cases(act_id)
        read_obs = _load_read_observations(store, act_id)
    return ActivityRecord(
        act_id=str(row["act_id"]),
        session_id=str(row["session_id"]),
        cmd=str(row["cmd"]),
        cwd=str(row["cwd"]),
        exit_code=int(row["exit_code"]) if row["exit_code"] is not None else None,
        duration_ms=int(row["duration_ms"]) if row["duration_ms"] is not None else None,
        started_ns=int(row["started_ns"]),
        ended_ns=int(row["ended_ns"]) if row["ended_ns"] is not None else None,
        reads=reads,
        writes=writes,
        test_result=test_res,
        read_evidence=_row_read_evidence(row, reads),
        read_observations=read_obs,
        input_completeness=_row_input_completeness(row, reads, read_obs),
        workspace_scope=_row_workspace_scope(row),
    )


def list_activities(
    store: Store,
    session_id: str | None = None,
    *,
    limit: int = 50,
) -> list[ActivityRecord]:
    """List persisted command activities in reverse chronological order."""
    with store.read_transaction():
        if session_id is not None:
            rows = store.db.execute(
                """
                SELECT * FROM activities
                WHERE session_id = ?
                ORDER BY COALESCE(ended_ns, started_ns) DESC, rowid DESC
                LIMIT ?
                """,
                (session_id, int(limit)),
            ).fetchall()
        else:
            rows = store.db.execute(
                """
                SELECT * FROM activities
                ORDER BY COALESCE(ended_ns, started_ns) DESC, rowid DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        result: list[ActivityRecord] = []
        for row in rows:
            aid = str(row["act_id"])
            reads = _load_activity_edges(store, "pf_activity_reads", aid)
            writes = _load_activity_edges(store, "pf_activity_writes", aid)
            test_res = store.get_activity_test_cases(aid)
            read_obs = _load_read_observations(store, aid)
            result.append(
                ActivityRecord(
                    act_id=aid,
                    session_id=str(row["session_id"]),
                    cmd=str(row["cmd"]),
                    cwd=str(row["cwd"]),
                    exit_code=int(row["exit_code"]) if row["exit_code"] is not None else None,
                    duration_ms=int(row["duration_ms"]) if row["duration_ms"] is not None else None,
                    started_ns=int(row["started_ns"]),
                    ended_ns=int(row["ended_ns"]) if row["ended_ns"] is not None else None,
                    reads=reads,
                    writes=writes,
                    test_result=test_res,
                    read_evidence=_row_read_evidence(row, reads),
                    read_observations=read_obs,
                    input_completeness=_row_input_completeness(row, reads, read_obs),
                    workspace_scope=_row_workspace_scope(row),
                )
            )
    return result
