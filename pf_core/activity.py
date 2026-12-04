"""First-class universal command activity lineage and LogGC rules for ProvenanceFS v2.

Responsibilities:
- Manage the command execution lifecycle across in-process `View`, subprocess
  `MountedSession`, or raw FUSE control sockets (`begin_command` / `end_command`).
- Consume `pf-trace` `CommandObservation` / `TraceEventFrame` streams together with
  CPR `CommandFreezeResult` to persist first-class activity records in SQLite:
  `(act_id, session_id, cmd, cwd, exit_code, duration_ms, read_set@versions, write_set@versions)`.
- Enforce the two LogGC rules:
  1. Ephemeral create+unlink / `.tmp -> rename` files within a single command are
     pruned completely (0 read/write lineage edges).
  2. Newly created non-Tier-3 intermediate files produced by one command and read or
     executed by a subsequent independent command are automatically promoted to
     first-class Tier 2 Artifacts (ingested into host CAS if still Tier 1) with
     complete producer -> artifact -> consumer lineage edges.
- Exclude all Tier 3 (Scratch / Ignored) paths from `pf_activity_reads` and
  `pf_activity_writes`.
"""

from __future__ import annotations

import os
import posixpath
import re
import stat
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, runtime_checkable

from .contracts import (
    AccessMode,
    PolicySource,
    Tier,
    TraceEventFrame,
    TraceEventKind,
    normalize_relpath,
    validate_identifier,
)
from .mount import MountedSession, send_control_request
from .observer import CommandObservation, summarize_trace
from .plugin_api import PluginRegistry, TestParseContext, TestParseResult
from .policy import PolicyEngine
from .store import Store
from .view import CommandFreezeResult, View

_ACT_ID_NUM_RE = re.compile(r"^a([1-9][0-9]*)$")

# Recognized human-authored source/config/doc extensions that should stay Tier 1
# even when created via a shell command (e.g. `cat > solve.py <<EOF`) and later read
# by another command (e.g. `python3 solve.py`), unless executed directly as a binary
# or already classified as Tier 2 by policy/content safety valve.
_RECOGNIZED_SOURCE_EXTENSIONS = frozenset(
    {
        ".py",
        ".pyi",
        ".pyx",
        ".pxd",
        ".c",
        ".h",
        ".cc",
        ".cpp",
        ".cxx",
        ".hh",
        ".hpp",
        ".hxx",
        ".rs",
        ".go",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".mts",
        ".cts",
        ".java",
        ".kt",
        ".kts",
        ".scala",
        ".rb",
        ".php",
        ".lua",
        ".pl",
        ".r",
        ".jl",
        ".m",
        ".mm",
        ".swift",
        ".cs",
        ".fs",
        ".hs",
        ".ml",
        ".mli",
        ".ex",
        ".exs",
        ".erl",
        ".zig",
        ".nim",
        ".sh",
        ".bash",
        ".zsh",
        ".fish",
        ".ps1",
        ".bat",
        ".cmd",
        ".md",
        ".markdown",
        ".rst",
        ".txt",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".jsonc",
        ".jsonl",
        ".ini",
        ".cfg",
        ".conf",
        ".env",
        ".xml",
        ".html",
        ".htm",
        ".css",
        ".scss",
        ".sass",
        ".less",
        ".sql",
        ".graphql",
        ".proto",
        ".cmake",
        ".mk",
        ".tex",
        ".bib",
    }
)

_RECOGNIZED_SOURCE_BASENAMES = frozenset(
    {
        "makefile",
        "gnumakefile",
        "dockerfile",
        "containerfile",
        "cmakelists.txt",
        "pf.toml",
        "readme",
        "license",
        "notice",
        "authors",
        "justfile",
        "rakefile",
        "gemfile",
        "procfile",
        "vagrantfile",
        "pipfile",
    }
)


@runtime_checkable
class CommandBoundary(Protocol):
    """Abstract CPR command boundary controller for a live session view."""

    def begin_command(self, command_id: str | None = None) -> str: ...

    def end_command(self, command_id: str | None = None) -> dict[str, Any]: ...


class ViewBoundary:
    """In-process `View` adapter implementing `CommandBoundary`."""

    def __init__(self, view: View) -> None:
        self._view = view

    def begin_command(self, command_id: str | None = None) -> str:
        return self._view.begin_command(command_id)

    def end_command(self, command_id: str | None = None) -> dict[str, Any]:
        res: CommandFreezeResult = self._view.end_command(command_id)
        return res.to_dict()


class MountedSessionBoundary:
    """Subprocess `MountedSession` adapter implementing `CommandBoundary`."""

    def __init__(self, mounted: MountedSession) -> None:
        self._mounted = mounted

    def begin_command(self, command_id: str | None = None) -> str:
        return self._mounted.begin_command(command_id)

    def end_command(self, command_id: str | None = None) -> dict[str, Any]:
        return self._mounted.end_command(command_id)


class ControlSockBoundary:
    """Raw AF_UNIX mount control socket adapter implementing `CommandBoundary`."""

    def __init__(self, sock_path: str | Path, *, timeout: float = 30.0) -> None:
        self._sock_path = Path(sock_path)
        self._timeout = timeout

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

    @property
    def handle(self) -> str:
        return f"{self.path}@v{self.version}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "version_id": self.version_id,
            "version": self.version,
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
            "freeze_result": self.freeze_result,
            "truncated": self.truncated,
            "warnings": list(self.warnings),
            "test_result": self.test_result.to_dict() if self.test_result is not None else None,
        }
        return payload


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


def _is_recognized_source_path(relpath: str) -> bool:
    p = PurePosixPath(relpath)
    name_lower = p.name.lower()
    if name_lower in _RECOGNIZED_SOURCE_BASENAMES:
        return True
    suffix_lower = p.suffix.lower()
    return bool(suffix_lower and suffix_lower in _RECOGNIZED_SOURCE_EXTENSIONS)


def _should_promote_tier1_intermediate(
    relpath: str,
    *,
    mode: int,
    was_executed: bool,
    policy: PolicyEngine,
) -> bool:
    """Decide whether a command-generated newly created Tier 1 file should promote to Tier 2.

    Guardrails:
    - Never promote Tier 3 scratch files or files explicitly pinned to `[tier1] include`.
    - Promote when:
      1. The file is executed directly (`execve`) and is extensionless or non-source (e.g. `./solver`), OR
      2. The file has no recognized human source/config extension (e.g. extensionless `./solver`,
         `stage1.out`, `results/table.dat`, `build/intermediate.raw`).
    """
    dec = policy.classify_path(relpath, mode=mode)
    if dec.tier == Tier.SCRATCH:
        return False
    if dec.tier == Tier.SOURCE and not dec.needs_content_check and dec.source != PolicySource.BUILTIN:
        # Explicitly pinned to Tier 1 by host/repo pf.toml `[tier1] include`.
        return False
    if dec.tier == Tier.ARTIFACT:
        return True
    if not _is_recognized_source_path(relpath):
        return True
    return bool(was_executed and not PurePosixPath(relpath).suffix)


def _extract_event_access_sets(
    events: Sequence[TraceEventFrame],
    workspace_root: str | Path | None,
) -> tuple[set[str], set[str], set[str]]:
    """Return `(explicit_writes, rw_only, execs)` normalized to workspace-relative paths."""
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

    for ev in events:
        if ev.kind == TraceEventKind.OPEN:
            rel = _scope(ev.path)
            if rel is None:
                continue
            if ev.mode in (AccessMode.WRITE, AccessMode.TRUNCATE):
                explicit_writes.add(rel)
            elif ev.mode == AccessMode.READ_WRITE:
                rw_seen.add(rel)
            elif ev.mode == AccessMode.EXEC:
                execs.add(rel)
        elif ev.kind == TraceEventKind.RENAME:
            dst = _scope(ev.dst_path)
            if dst is not None:
                explicit_writes.add(dst)
        elif ev.kind == TraceEventKind.EXEC:
            rel = _scope(ev.path)
            if rel is not None:
                execs.add(rel)

    rw_only = rw_seen - explicit_writes
    return explicit_writes, rw_only, execs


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

    def _dispatch_paths(self) -> set[str]:
        dispatch_pub = int(self.store.session(self.session)["dispatch"])
        rows = self.store.publication_snapshot(dispatch_pub)
        return {str(r["path"]) for r in rows if r["path"] != "/"}

    def _allocate_act_id_in_tx(self) -> str:
        rows = self.store.db.execute("SELECT act_id FROM activities WHERE act_id LIKE 'a%'").fetchall()
        max_num = 0
        for row in rows:
            m = _ACT_ID_NUM_RE.match(str(row[0]))
            if m:
                max_num = max(max_num, int(m.group(1)))
        return f"a{max_num + 1}"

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
            # Capture pre-snapshot AFTER begin_command() (which freezes any prior out-of-band dirty edits).
            pre_snapshot = self._snapshot_map()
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

    def _promote_version_to_tier2_in_tx(self, version_id: int) -> dict[str, Any]:
        """Promote a Tier 1 regular file version row to Tier 2 CAS in-place (preserving version id/num)."""
        row = self.store.db.execute(
            "SELECT id, path, version, tier, mode, sha256, size FROM versions WHERE id=?",
            (int(version_id),),
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown version id for promotion: {version_id}")
        if int(row["tier"]) == int(Tier.ARTIFACT):
            return dict(row)
        if not stat.S_ISREG(int(row["mode"])):
            return dict(row)

        raw = self.store.read_version_bytes(int(version_id))
        put = self.store.ingest_tier2_bytes(raw)
        self.store.db.execute(
            "UPDATE versions SET tier = ?, sha256 = ?, size = ? WHERE id = ?",
            (int(Tier.ARTIFACT), put.sha256, int(put.size), int(version_id)),
        )
        return {
            "id": int(row["id"]),
            "path": str(row["path"]),
            "version": int(row["version"]),
            "tier": int(Tier.ARTIFACT),
            "mode": int(row["mode"]),
            "sha256": put.sha256,
            "size": int(put.size),
        }

    def _previous_version_was_artifact(self, version_id: int) -> bool:
        row = self.store.db.execute(
            """
            SELECT p.tier
            FROM versions c
            JOIN versions p ON p.id = c.previous
            WHERE c.id = ?
            """,
            (int(version_id),),
        ).fetchone()
        return row is not None and int(row["tier"]) == int(Tier.ARTIFACT)

    def finish_activity(
        self,
        scope: ActivityScope,
        *,
        observation: CommandObservation | None = None,
        events: Sequence[TraceEventFrame] = (),
        exit_code: int | None = None,
        duration_ms: int | None = None,
        workspace_root: str | Path | None = None,
        stdout: str = "",
        stderr: str = "",
        extra: Mapping[str, Any] | None = None,
    ) -> ActivityRecord:
        """Freeze CPR view, consume `pf-trace` events, apply LogGC, and persist lineage edges."""
        if scope.finished:
            raise RuntimeError(f"activity scope {scope.act_id!r} already finished")
        scope.finished = True

        ended_ns = time.time_ns()
        freeze_result: dict[str, Any] | None = None
        if scope.boundary_opened and self.boundary is not None:
            freeze_result = self.boundary.end_command(scope.act_id)

        derived_observation = False
        if observation is None and events:
            observation = summarize_trace(events, workspace_root=workspace_root)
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

        post_snapshot = self._snapshot_map()
        policy = self.store.resolve_policy(self.session)
        dispatch_paths = self._dispatch_paths()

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
            _merge_obs_timestamps(observation)

        if events and not derived_observation:
            _merge_obs_timestamps(summarize_trace(events, workspace_root=workspace_root))

        explicit_event_writes, rw_only_paths, event_execs = _extract_event_access_sets(events, workspace_root)
        obs_execs |= event_execs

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

        # LogGC Rule 1 & Tier 3 filter.
        for rel in all_observed:
            post_node = post_snapshot.get(rel)
            pre_node = scope.pre_snapshot.get(rel)
            mode = int(post_node["mode"]) if post_node else (int(pre_node["mode"]) if pre_node else stat.S_IFREG | 0o644)
            if policy.is_scratch(rel, mode=mode):
                excluded_scratch.add(rel)
                pruned_ephemeral.discard(rel)
                continue
            # Ephemeral inside single command: absent before AND absent after (e.g. mktemp + rm or .tmp -> rename).
            if pre_node is None and post_node is None:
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
            version_changed = pre_node is None or int(pre_node["version_id"]) != int(post_node["version_id"])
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

        # Resolve read set (inputs that existed BEFORE the command started, non-dir, non-Tier-3, non-ephemeral).
        # Before discarding Tier 3 / compiled artifact reads (e.g. `.pyc`, Cython `.so`), give optional
        # TestParserPlugin read-path resolvers a chance to map them back to managed workspace sources.
        resolved_read_map = self.plugins.resolve_read_paths(obs_reads | obs_execs, set(scope.pre_snapshot))
        resolved_read_targets: set[str] = set()
        for raw_obs_path, targets in resolved_read_map.items():
            resolved_read_targets.update(targets)
            raw_ts = read_first_ns_by_path.get(raw_obs_path)
            if raw_ts is not None:
                for target in targets:
                    prev = read_first_ns_by_path.get(target)
                    if prev is None or raw_ts < prev:
                        read_first_ns_by_path[target] = raw_ts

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

        read_candidates: set[str] = set()
        for rel in obs_reads | obs_execs | resolved_read_targets:
            if rel in excluded_scratch or rel in pruned_ephemeral:
                continue
            pre_node = scope.pre_snapshot.get(rel)
            if pre_node is None:
                # Created inside this same command (self-read), not an external input dependency.
                continue
            if not _is_file_mode(int(pre_node["mode"])):
                continue
            read_candidates.add(rel)

        promoted_to_tier2: list[str] = []
        linked_cross_command: list[str] = []
        read_refs: list[ActivityFileRef] = []
        write_refs: list[ActivityFileRef] = []

        with self.store.transaction():
            # 1. Sticky Tier 2 preservation on rebuilt paths whose previous version was already Tier 2.
            write_rows: list[tuple[str, int, int, Tier, str | None, int | None]] = []
            for rel in sorted(write_candidates):
                post_node = post_snapshot[rel]
                vid = int(post_node["version_id"])
                vnum = int(post_node["version"])
                tier = Tier(int(post_node["tier"]))
                sha = post_node["sha256"]
                mode = int(post_node["mode"])

                if (
                    tier == Tier.SOURCE
                    and stat.S_ISREG(mode)
                    and self._previous_version_was_artifact(vid)
                    and _should_promote_tier1_intermediate(rel, mode=mode, was_executed=False, policy=policy)
                ):
                    promoted = self._promote_version_to_tier2_in_tx(vid)
                    tier = Tier(int(promoted["tier"]))
                    sha = promoted["sha256"]
                    if rel not in promoted_to_tier2:
                        promoted_to_tier2.append(rel)

                w_done_ns = write_done_ns_by_path.get(rel)
                if trace_uses_wall_clock and (rel in cpr_created or rel in cpr_modified or rel in cpr_rewritten):
                    post_mtime = post_node.get("mtime_ns")
                    if post_mtime is not None:
                        post_mtime_int = int(post_mtime)
                        if scope.started_ns <= post_mtime_int <= ended_ns:
                            w_done_ns = post_mtime_int if w_done_ns is None else max(w_done_ns, post_mtime_int)

                write_rows.append((rel, vid, vnum, tier, sha, w_done_ns))

            # 2. LogGC Rule 2: Cross-command dynamic promotion & producer->consumer edge completion.
            read_rows: list[tuple[str, int, int, Tier, str | None, int | None]] = []
            backfill_writes: list[tuple[str, str, int]] = []
            for rel in sorted(read_candidates):
                pre_node = scope.pre_snapshot[rel]
                vid = int(pre_node["version_id"])
                vnum = int(pre_node["version"])
                tier = Tier(int(pre_node["tier"]))
                sha = pre_node["sha256"]
                mode = int(pre_node["mode"])

                prior_act = self._find_prior_producer_act(rel, vid, scope.act_id)
                if prior_act is not None:
                    backfill_writes.append((prior_act, rel, vid))
                    is_newly_created = rel not in dispatch_paths
                    if (
                        tier == Tier.SOURCE
                        and is_newly_created
                        and stat.S_ISREG(mode)
                        and _should_promote_tier1_intermediate(
                            rel,
                            mode=mode,
                            was_executed=(rel in obs_execs),
                            policy=policy,
                        )
                    ):
                        promoted = self._promote_version_to_tier2_in_tx(vid)
                        tier = Tier(int(promoted["tier"]))
                        sha = promoted["sha256"]
                        if rel not in promoted_to_tier2:
                            promoted_to_tier2.append(rel)
                    if tier == Tier.ARTIFACT and rel not in linked_cross_command:
                        linked_cross_command.append(rel)

                read_rows.append((rel, vid, vnum, tier, sha, read_first_ns_by_path.get(rel)))

            # 3. Update activities row and insert edges atomically.
            self.store.db.execute(
                """
                UPDATE activities
                SET exit_code = ?, duration_ms = ?, ended_ns = ?
                WHERE act_id = ?
                """,
                (eff_exit_code, eff_duration_ms, ended_ns, scope.act_id),
            )
            if backfill_writes:
                self.store.db.executemany(
                    "INSERT OR IGNORE INTO pf_activity_writes(act_id, path, version) VALUES(?, ?, ?)",
                    backfill_writes,
                )
            if read_rows:
                self.store.db.executemany(
                    "INSERT OR IGNORE INTO pf_activity_reads(act_id, path, version, first_read_ns) VALUES(?, ?, ?, ?)",
                    [(scope.act_id, rel, vid, r_ns) for rel, vid, _, _, _, r_ns in read_rows],
                )
            if write_rows:
                self.store.db.executemany(
                    "INSERT OR IGNORE INTO pf_activity_writes(act_id, path, version, write_done_ns) VALUES(?, ?, ?, ?)",
                    [(scope.act_id, rel, vid, w_ns) for rel, vid, _, _, _, w_ns in write_rows],
                )
            if stdout or stderr:
                self.store.record_activity_output(scope.act_id, stdout, stderr)

            for rel, vid, vnum, tier, sha, r_ns in read_rows:
                read_refs.append(
                    ActivityFileRef(path=rel, version_id=vid, version=vnum, tier=tier, sha256=sha, causal_ts_ns=r_ns)
                )
            for rel, vid, vnum, tier, sha, w_ns in write_rows:
                write_refs.append(
                    ActivityFileRef(path=rel, version_id=vid, version=vnum, tier=tier, sha256=sha, causal_ts_ns=w_ns)
                )

            # 4. Optional TestParserPlugin refinement (never fails or blocks base activity recording).
            parse_ctx = TestParseContext(
                act_id=scope.act_id,
                cmd=scope.cmd,
                cwd=scope.cwd,
                exit_code=eff_exit_code,
                stdout=stdout,
                stderr=stderr,
                read_paths=tuple(r.path for r in read_refs),
                write_paths=tuple(w.path for w in write_refs),
                exec_paths=tuple(sorted(obs_execs)),
                extra=extra or {},
            )
            parsed_test = self.plugins.parse_test_activity(parse_ctx)
            if parsed_test is not None and parsed_test.cases:
                if resolved_read_targets and not parsed_test.resolved_reads:
                    parsed_test = TestParseResult(
                        framework=parsed_test.framework,
                        act_id=parsed_test.act_id,
                        cases=parsed_test.cases,
                        resolved_reads=tuple(sorted(resolved_read_targets)),
                    )
                self.store.record_activity_test_cases(scope.act_id, parsed_test)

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
            promoted_to_tier2=tuple(sorted(promoted_to_tier2)),
            linked_cross_command_artifacts=tuple(sorted(linked_cross_command)),
            excluded_scratch_paths=tuple(sorted(excluded_scratch)),
            freeze_result=freeze_result,
            truncated=bool(observation.truncated) if observation is not None else False,
            warnings=observation.warnings if observation is not None else (),
            test_result=parsed_test,
            resolved_read_paths=tuple(sorted(resolved_read_targets)),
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
    rows = store.db.execute(
        f"""
        SELECT e.path, v.id AS version_id, v.version, v.tier, v.sha256, {ts_select}
        FROM {table} e
        JOIN versions v ON v.id = e.version
        WHERE e.act_id = ?
        ORDER BY e.path ASC, v.version ASC
        """,
        (act_id,),
    ).fetchall()
    return tuple(
        ActivityFileRef(
            path=str(r["path"]),
            version_id=int(r["version_id"]),
            version=int(r["version"]),
            tier=Tier(int(r["tier"])),
            sha256=r["sha256"],
            causal_ts_ns=int(r["causal_ts_ns"]) if r["causal_ts_ns"] is not None else None,
        )
        for r in rows
    )


def get_activity(store: Store, act_id: str) -> ActivityRecord | None:
    """Load a single persisted `ActivityRecord` with its read/write version edges."""
    with store.read_transaction():
        row = store.db.execute("SELECT * FROM activities WHERE act_id = ?", (act_id,)).fetchone()
        if row is None:
            return None
        reads = _load_activity_edges(store, "pf_activity_reads", act_id)
        writes = _load_activity_edges(store, "pf_activity_writes", act_id)
        test_res = store.get_activity_test_cases(act_id)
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
                )
            )
    return result
