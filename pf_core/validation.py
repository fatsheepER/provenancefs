"""Universal validation runner, query primitives, and `pf` UDS RPC server for ProvenanceFS v2.

Provides:
- `ValidationRunner`: executes observed commands (`pf run <cmd>`) under `pf-trace`
  with CPR command folding and LogGC lineage recording, executes non-destructive
  baseline checks (`pf run --at-base <cmd>`) on real libfuse3 `MountedSnapshot`
  without touching active drafts or `store.sqlite3`, and computes non-blocking
  `status`, `check`, and `impact` reports.
- `PfCommandDispatcher`: AXI-compliant CLI command dispatcher supporting
  `pf`, `pf status`, `pf impact [paths...]`, `pf check [paths...]`, and
  `pf run [--check|--at-base|--at PUB] [--cwd DIR] [--timeout SEC] [--] <cmd...>`.
- `PfRpcServer`: AF_UNIX JSONL RPC server speaking `pf.rpc.v2` (`RpcRequestFrame`,
  `RpcCancelFrame`, `RpcResponseFrame`) directly compatible with the C11 static
  `native/build/pf` binary.
"""

from __future__ import annotations

import contextlib
import logging
import os
import posixpath
import shlex
import shutil
import signal
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path, PurePosixPath
from typing import Any

from .active_trace import (
    ACTIVE_TRACE_REGISTRY,
    ActiveTraceEntry,
    active_trace_scope,
    is_concrete_store_path,
)
from .activity import ActivityRecord, ActivityRecorder, CommandBoundary, coerce_boundary, list_activities
from .cli import PFCliDispatcher
from .cli_format import format_check_text, format_impact_text, format_status_text
from .contracts import (
    CONTAINER_TRACE_BIN,
    MAX_AT_BASE_STDIN_BYTES,
    Tier,
    format_version_handle,
    validate_identifier,
)
from .current import current
from .dead_ends import list_dead_ends
from .mount import MountedSession
from .observer import (
    DEFAULT_COMMAND_TIMEOUT_SEC,
    TimeoutBudget,
    derive_stdio_path,
    normalize_skip_prefixes,
    run_observed_command,
)
from .plugin_api import PluginRegistry
from .queries import FileQueries
from .rpc import PFRpcServer, PfRpcServer
from .snapshot_view import MountedSnapshot
from .staleness import ImpactReport, StalenessEngine, StalenessReport
from .store import Store
from .timing import timed
from .view import View

DEFAULT_PF_TRACE_HOST_BIN = Path(__file__).resolve().parents[1] / "native" / "build" / "pf-trace"


def relative_cwd(value: str | Path | None) -> str:
    """Validate and normalize a workspace-relative directory path."""
    if value is None:
        return "."
    raw = os.fspath(value).strip()
    if not raw or raw == ".":
        return "."
    p = PurePosixPath(posixpath.normpath(raw))
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"cwd must stay within workspace root: {value!r}")
    return str(p)


def _cwd_relative_to_root(raw_cwd: str | None, workspace_root: str | Path) -> str:
    if not raw_cwd:
        return "."
    root_norm = posixpath.normpath(os.fspath(workspace_root))
    cwd_norm = posixpath.normpath(raw_cwd)
    if not cwd_norm.startswith("/"):
        return relative_cwd(cwd_norm)
    root_p = PurePosixPath(root_norm)
    cwd_p = PurePosixPath(cwd_norm)
    if cwd_p == root_p:
        return "."
    if cwd_p.is_relative_to(root_p):
        return cwd_p.relative_to(root_p).as_posix()
    return "."


def _normalize_command(argv_or_cmd: Sequence[str] | str) -> tuple[list[str], str]:
    if isinstance(argv_or_cmd, str):
        cmd_str = argv_or_cmd.strip()
        if not cmd_str:
            raise ValueError("command must be non-empty")
        return ["/bin/sh", "-c", cmd_str], cmd_str
    argv = [str(part) for part in argv_or_cmd]
    if not argv or not argv[0]:
        raise ValueError("command argv must be non-empty")
    return argv, shlex.join(argv)


@dataclass(frozen=True, slots=True)
class DraftEntry:
    """Summary of an uncommitted draft file in the current session."""

    path: str
    version: int | None
    tier: Tier
    mode: int
    size: int
    base_version: int | None = None
    is_draft: bool = False

    @property
    def handle(self) -> str:
        return (
            self.path
            if self.version is None
            else format_version_handle(self.path, self.version, is_draft=self.is_draft)
        )

    @property
    def deleted(self) -> bool:
        return self.mode == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "version": self.version,
            "pending": self.version is None,
            "is_draft": self.is_draft,
            "handle": self.handle,
            "tier": int(self.tier),
            "tier_label": self.tier.label,
            "mode": self.mode,
            "size": self.size,
            "deleted": self.deleted,
            "base_version": self.base_version,
        }


@dataclass(frozen=True, slots=True)
class StatusReport:
    """Compact objective recovery panel combining drafts, peer updates, staleness, and dead-ends."""

    session_id: str
    basis: int
    trunk_head: int
    drafts: tuple[DraftEntry, ...]
    staleness: StalenessReport
    recent_activities: tuple[ActivityRecord, ...] = ()
    conflicts: tuple[dict[str, Any], ...] = ()
    peer_updates: tuple[dict[str, Any], ...] = ()
    other_peer_updates_count: int = 0
    in_flight_peers: tuple[dict[str, Any], ...] = ()
    recent_dead_ends: tuple[dict[str, Any], ...] = ()
    draft_evolution: dict[str, dict[str, Any]] = field(default_factory=dict)
    enclosing_in_flight_act_id: str | None = None
    has_tracked_tests: bool | None = None

    @property
    def behind_trunk(self) -> bool:
        return self.trunk_head > self.basis

    @property
    def is_fresh(self) -> bool:
        return self.staleness.is_fresh

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "basis": self.basis,
            "trunk_head": self.trunk_head,
            "behind_trunk": self.behind_trunk,
            "draft_count": len(self.drafts),
            "drafts": [
                {
                    **d.to_dict(),
                    **(self.draft_evolution.get(d.path) or {}),
                }
                for d in self.drafts
            ],
            "conflicts": list(self.conflicts),
            "peer_updates": list(self.peer_updates),
            "other_peer_updates_count": self.other_peer_updates_count,
            "in_flight_peers": list(self.in_flight_peers),
            "recent_dead_ends": list(self.recent_dead_ends),
            "fresh": self.is_fresh,
            "coverage_status": self.staleness.effective_coverage_status,
            "verified_artifact_count": self.staleness.verified_artifact_count,
            "verified_test_count": self.staleness.verified_test_count,
            "builds_without_tests": self.staleness.builds_without_tests,
            "changed_builds": [b.to_dict() for b in self.staleness.changed_builds],
            "stale_artifact_count": len(self.staleness.stale_artifacts),
            "stale_test_count": len(self.staleness.stale_tests),
            "stale_artifacts": [a.to_dict() for a in self.staleness.stale_artifacts],
            "stale_tests": [t.to_dict() for t in self.staleness.stale_tests],
            "recent_activities": [
                {
                    "act_id": a.act_id,
                    "cmd": a.cmd,
                    "cwd": a.cwd,
                    "exit_code": a.exit_code,
                    "duration_ms": a.duration_ms,
                }
                for a in self.recent_activities
            ],
        }
        eff_empty = self.staleness.effective_empty_reason
        if eff_empty is not None:
            payload["empty_reason"] = eff_empty
        if self.staleness.failed_tests:
            payload["failed_test_count"] = len(self.staleness.failed_tests)
            payload["failed_tests"] = [t.to_dict() for t in self.staleness.failed_tests]
        if self.staleness.ambiguous_artifacts:
            payload["ambiguous_artifact_count"] = len(self.staleness.ambiguous_artifacts)
            payload["ambiguous_artifacts"] = [a.to_dict() for a in self.staleness.ambiguous_artifacts]
        if self.staleness.unknown_coverage:
            payload["unknown_coverage_count"] = len(self.staleness.unknown_coverage)
            payload["unknown_coverage"] = [u.to_dict() for u in self.staleness.unknown_coverage]
        eff_enclosing = self.enclosing_in_flight_act_id or self.staleness.enclosing_in_flight_act_id
        if eff_enclosing is not None:
            payload["enclosing_in_flight_act_id"] = eff_enclosing
        return payload


@dataclass(frozen=True, slots=True)
class CheckReport:
    """Non-blocking workspace freshness & activity health report (`pf check`)."""

    session_id: str
    basis: int
    trunk_head: int
    target_paths: tuple[str, ...]
    drafts: tuple[DraftEntry, ...]
    staleness: StalenessReport
    recent_activities: tuple[ActivityRecord, ...] = ()
    enclosing_in_flight_act_id: str | None = None
    has_tracked_tests: bool | None = None

    @property
    def is_fresh(self) -> bool:
        return self.staleness.is_fresh

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "basis": self.basis,
            "trunk_head": self.trunk_head,
            "target_paths": list(self.target_paths),
            "fresh": self.is_fresh,
            "coverage_status": self.staleness.effective_coverage_status,
            "verified_artifact_count": self.staleness.verified_artifact_count,
            "verified_test_count": self.staleness.verified_test_count,
            "builds_without_tests": self.staleness.builds_without_tests,
            "changed_builds": [b.to_dict() for b in self.staleness.changed_builds],
            "draft_count": len(self.drafts),
            "stale_artifact_count": len(self.staleness.stale_artifacts),
            "stale_test_count": len(self.staleness.stale_tests),
            "stale_artifacts": [a.to_dict() for a in self.staleness.stale_artifacts],
            "stale_tests": [t.to_dict() for t in self.staleness.stale_tests],
            "recent_activities": [a.to_dict() for a in self.recent_activities],
        }
        eff_empty = self.staleness.effective_empty_reason
        if eff_empty is not None:
            payload["empty_reason"] = eff_empty
        if self.staleness.failed_tests:
            payload["failed_test_count"] = len(self.staleness.failed_tests)
            payload["failed_tests"] = [t.to_dict() for t in self.staleness.failed_tests]
        if self.staleness.ambiguous_artifacts:
            payload["ambiguous_artifact_count"] = len(self.staleness.ambiguous_artifacts)
            payload["ambiguous_artifacts"] = [a.to_dict() for a in self.staleness.ambiguous_artifacts]
        if self.staleness.unknown_coverage:
            payload["unknown_coverage_count"] = len(self.staleness.unknown_coverage)
            payload["unknown_coverage"] = [u.to_dict() for u in self.staleness.unknown_coverage]
        eff_enclosing = self.enclosing_in_flight_act_id or self.staleness.enclosing_in_flight_act_id
        if eff_enclosing is not None:
            payload["enclosing_in_flight_act_id"] = eff_enclosing
        return payload


@dataclass(frozen=True, slots=True)
class RunCommandResult:
    """Result of executing an observed command (`pf run <cmd>`)."""

    act_id: str
    cmd: str
    cwd: str
    returncode: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool
    cancelled: bool
    activity: ActivityRecord
    staleness: StalenessReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "cmd": self.cmd,
            "cwd": self.cwd,
            "exit_code": self.returncode,
            "duration_ms": self.duration_ms,
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "reads": [r.to_dict() for r in self.activity.reads],
            "writes": [w.to_dict() for w in self.activity.writes],
            "pruned_ephemeral_paths": list(self.activity.pruned_ephemeral_paths),
            "promoted_to_tier2": list(self.activity.promoted_to_tier2),
            "linked_cross_command_artifacts": list(self.activity.linked_cross_command_artifacts),
            "resolved_read_paths": list(self.activity.resolved_read_paths),
            "test_result": self.activity.test_result.to_dict() if self.activity.test_result is not None else None,
            "staleness": self.staleness.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class AtBaseResult:
    """Result of executing a non-destructive baseline command (`pf run --at-base <cmd>`)."""

    session_id: str
    basis: int
    publication: int
    cmd: str
    cwd: str
    returncode: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool = False
    cancelled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "basis": self.basis,
            "publication": self.publication,
            "cmd": self.cmd,
            "cwd": self.cwd,
            "exit_code": self.returncode,
            "duration_ms": self.duration_ms,
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


def _drain_stream(stream: Any, chunks: list[bytes]) -> None:
    try:
        while True:
            data = stream.read(65536)
            if not data:
                break
            chunks.append(data)
    finally:
        with contextlib.suppress(OSError):
            stream.close()


def _run_subprocess_bounded(
    argv: Sequence[str],
    *,
    cwd: str | Path,
    env: Mapping[str, str] | None = None,
    stdin_bytes: bytes | None = None,
    timeout: float | None = DEFAULT_COMMAND_TIMEOUT_SEC,
    cancel_event: threading.Event | None = None,
) -> tuple[int, bytes, bytes, int, bool, bool]:
    """Run a local subprocess with bounded stdin, timeout, and cancellation."""
    t0 = time.monotonic()
    if cancel_event is not None and cancel_event.is_set():
        return 143, b"", b"", 0, False, True

    proc_env = {**os.environ, **dict(env)} if env is not None else None
    proc = subprocess.Popen(
        list(argv),
        cwd=os.fspath(cwd),
        env=proc_env,
        stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    t_out = threading.Thread(target=_drain_stream, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain_stream, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    if stdin_bytes is not None and proc.stdin is not None:
        try:
            proc.stdin.write(stdin_bytes)
            proc.stdin.flush()
        except BrokenPipeError:
            pass
        finally:
            with contextlib.suppress(OSError):
                proc.stdin.close()

    deadline = (t0 + float(timeout)) if timeout is not None else None
    timed_out = False
    cancelled = False

    def _terminate_pg() -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2.0)

    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                _terminate_pg()
                break
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                timed_out = True
                _terminate_pg()
                break
            step = 0.05
            if deadline is not None:
                step = min(step, max(0.005, deadline - now))
            try:
                proc.wait(timeout=step)
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        if proc.poll() is None:
            _terminate_pg()
        raise
    finally:
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    duration_ms = max(0, round((time.monotonic() - t0) * 1000.0))
    if cancelled:
        rc = 143
    elif timed_out:
        rc = 124
    else:
        rc = int(proc.returncode if proc.returncode is not None else -1)
    return rc, b"".join(out_chunks), b"".join(err_chunks), duration_ms, timed_out, cancelled


def _with_current(method):
    @wraps(method)
    def read(self, *args, **kwargs):
        with current(self.store, self.session, self.boundary) as pending:
            previous = self.staleness.pending
            self.staleness.pending = pending
            try:
                return method(self, *args, **kwargs)
            finally:
                self.staleness.pending = previous

    return read


class ValidationRunner:
    """Host-side universal validation, lineage execution, and query runner."""

    def __init__(
        self,
        store: Store,
        session: str,
        workspace_root: str | Path,
        *,
        boundary: CommandBoundary | View | MountedSession | str | Path | None = None,
        trace_bin: str | Path | None = None,
        trace_dir: str | Path | None = None,
        container_trace_dir: str | Path | None = None,
        trace_channel: Path | None = None,
        trace_skip_prefixes: Sequence[str | Path] = (),
        exec_prefix: Sequence[str] = (),
        at_base_runner: Callable[..., Any] | None = None,
        allow_other_snapshots: bool | None = False,
        plugins: PluginRegistry | None = None,
    ) -> None:
        self.store = store
        self.session = validate_identifier(session, field_name="session")
        self.store.session(self.session)
        self.exec_prefix = tuple(str(x) for x in exec_prefix)
        if self.exec_prefix:
            self.workspace_root = posixpath.normpath(os.fspath(workspace_root))
        else:
            self.workspace_root = str(Path(workspace_root).resolve())
        self.boundary = coerce_boundary(boundary)
        self.plugins = plugins if plugins is not None else store.plugins
        self.recorder = ActivityRecorder(store, self.session, boundary=self.boundary, plugins=self.plugins)
        self.staleness = StalenessEngine(store, self.session, plugins=self.plugins)

        if trace_bin is not None:
            self.trace_bin = os.fspath(trace_bin)
        elif self.exec_prefix:
            self.trace_bin = CONTAINER_TRACE_BIN
        else:
            self.trace_bin = str(DEFAULT_PF_TRACE_HOST_BIN)

        self.trace_dir = Path(trace_dir).resolve() if trace_dir is not None else (store.session_dir(self.session) / "traces")
        self.trace_channel = trace_channel
        self.container_trace_dir = (
            posixpath.normpath(os.fspath(container_trace_dir)) if container_trace_dir is not None else None
        )
        self.trace_skip_prefixes = normalize_skip_prefixes(trace_skip_prefixes)
        self.at_base_runner = at_base_runner
        self.allow_other_snapshots = allow_other_snapshots

    @timed(lambda timing, *args, **kwargs: logging.getLogger(__name__).info("validation stages %s", timing))
    def run(
        self,
        argv_or_cmd: Sequence[str] | str,
        *,
        cwd: str | Path = ".",
        extra_env: Mapping[str, str] | None = None,
        timeout: float | None = DEFAULT_COMMAND_TIMEOUT_SEC,
        stdin_bytes: bytes | None = None,
        cancel_event: threading.Event | None = None,
        cmd_label: str | None = None,
        explicit_check: bool = False,
    ) -> RunCommandResult:
        """Execute a command under `pf-trace` + CPR window and persist full activity lineage."""
        if timeout is not None and float(timeout) <= 0:
            raise ValueError(f"timeout must be > 0: {timeout!r}")
        rel_cwd = relative_cwd(cwd)
        argv, display_cmd = _normalize_command(argv_or_cmd)
        effective_label = cmd_label or display_cmd

        self.trace_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        scope = self.recorder.begin_activity(effective_label, rel_cwd)

        trace_filename = f"{scope.act_id}-{uuid.uuid4().hex[:8]}.jsonl"
        host_trace_path = self.trace_dir / trace_filename
        container_trace_path = (
            f"{self.container_trace_dir.rstrip('/')}/{trace_filename}"
            if self.container_trace_dir is not None
            else None
        )

        budget = TimeoutBudget(command_timeout_sec=float(timeout) if timeout is not None else None)
        proc_cwd: str | None = None
        run_argv = argv
        if self.exec_prefix:
            if rel_cwd != ".":
                target_dir = posixpath.join(self.workspace_root, rel_cwd)
                run_argv = ["/bin/sh", "-c", f"cd {shlex.quote(target_dir)} && exec {shlex.join(argv)}"]
        else:
            proc_cwd = self.workspace_root if rel_cwd == "." else str(Path(self.workspace_root) / rel_cwd)

        proc_env: dict[str, str] | None = None
        if extra_env is not None and not self.exec_prefix:
            proc_env = {**os.environ, **dict(extra_env)}

        trace_ctx: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
        store_path = getattr(self.store, "path", None)
        if is_concrete_store_path(store_path):
            assert store_path is not None
            trace_ctx = active_trace_scope(
                ActiveTraceEntry(
                    store_path=store_path,
                    session_id=scope.session_id,
                    act_id=scope.act_id,
                    cmd=scope.cmd,
                    cwd=scope.cwd,
                    host_trace_path=host_trace_path,
                    host_stdio_path=Path(derive_stdio_path(host_trace_path)),
                    workspace_root=self.workspace_root,
                    pre_snapshot=scope.pre_snapshot,
                    started_ns=scope.started_ns,
                    explicit_check=bool(explicit_check),
                )
            )

        t0 = time.monotonic()
        observed = None
        stdout_text = ""
        stderr_text = ""
        activity: ActivityRecord | None = None
        with trace_ctx:
            try:
                observed = run_observed_command(
                    run_argv,
                    host_trace_path=host_trace_path,
                    container_trace_path=container_trace_path,
                    trace_channel=self.trace_channel,
                    trace_bin=self.trace_bin,
                    exec_prefix=self.exec_prefix,
                    attempt_id=scope.act_id,
                    budget=budget,
                    cmd_label=effective_label,
                    cwd=proc_cwd,
                    env=proc_env,
                    stdin_bytes=stdin_bytes,
                    workspace_root=self.workspace_root,
                    cancel_event=cancel_event,
                    skip_prefixes=self.trace_skip_prefixes,
                )
                stdout_text = observed.stdout.decode("utf-8", errors="replace")
                stderr_text = observed.stderr.decode("utf-8", errors="replace")
            finally:
                wall_ms = max(0, round((time.monotonic() - t0) * 1000.0))
                if not scope.finished:
                    if observed is not None:
                        extra = {"explicit_check": True} if explicit_check else {}
                        if observed.cancelled or observed.host_timed_out:
                            extra["cancelled"] = True
                        activity = self.recorder.finish_activity(
                            scope,
                            observation=observed.observation,
                            events=observed.events,
                            exit_code=observed.returncode,
                            duration_ms=observed.observation.duration_ms
                            if observed.observation.duration_ms is not None
                            else wall_ms,
                            workspace_root=self.workspace_root,
                            stdout=stdout_text,
                            stderr=stderr_text,
                            extra=extra or None,
                        )
                    else:
                        self.recorder.finish_activity(scope, exit_code=None, duration_ms=wall_ms, extra={"cancelled": True})

        assert observed is not None
        assert activity is not None
        cancelled = bool(cancel_event is not None and cancel_event.is_set())
        timed_out = (not cancelled) and (
            observed.host_timed_out
            or (observed.observation.truncated and observed.observation.truncation_reason == "timeout")
        )
        duration_ms = (
            observed.observation.duration_ms
            if observed.observation.duration_ms is not None
            else max(0, round((time.monotonic() - t0) * 1000.0))
        )
        staleness = self.staleness.analyze()
        return RunCommandResult(
            act_id=activity.act_id,
            cmd=effective_label,
            cwd=rel_cwd,
            returncode=int(observed.returncode),
            stdout=stdout_text,
            stderr=stderr_text,
            duration_ms=int(duration_ms),
            timed_out=timed_out,
            cancelled=cancelled,
            activity=activity,
            staleness=staleness,
        )

    def run_at_checkpoint(
        self,
        queries: Any,
        ref: str,
        argv: Sequence[str],
        *,
        cwd: str,
        timeout: float | None,
        stdin_bytes: bytes | None,
        cancel_event: threading.Event | None,
    ) -> tuple[str, Any]:
        """Use a verified private lower store and the normal ephemeral container/COW backend."""
        from .checkpoints import TRACKED, error

        if self.at_base_runner is None:
            raise error("isolation_unavailable")
        cwd = relative_cwd(cwd)
        if stdin_bytes is not None and len(stdin_bytes) > MAX_AT_BASE_STDIN_BYTES:
            raise ValueError("stdin too large")
        with tempfile.TemporaryDirectory(dir=self.store.state_dir, prefix=".pf-replay-") as tmp:
            root = Path(tmp)
            seed = root / "empty"
            seed.mkdir()
            # Seed an empty database, then populate it explicitly. Re-importing a directory
            # would re-evaluate pf.toml and could silently drop files from an exact tree.
            with Store.initialize(root / "store.sqlite3", seed) as lower:
                with self.store.cas_ingest_guard(), self.store.read_transaction(), lower.transaction():
                    tree = queries.resolve(ref, queries.context())
                    if tree.policy == TRACKED:
                        raise error("exact_delivery_required")
                    for entry in tree.entries.values():
                        if entry.target is not None:
                            target = PurePosixPath(os.fsdecode(entry.target))
                            if target.is_absolute() or ".." in target.parts:
                                raise error("unsafe_link")
                        data = None if stat.S_ISDIR(entry.mode) else entry.data(self.store)
                        vid = lower.create_version(entry.path, entry.tier, entry.mode, 0, data=data, is_trunk=True)
                        lower.db.execute(
                            "INSERT INTO history(publication,path,version) VALUES(1,?,?)", (entry.path, vid)
                        )
                return tree.ref, self.at_base_runner(
                    store=lower,
                    publication=1,
                    argv=argv,
                    command=shlex.join(argv),
                    cwd=cwd,
                    timeout=timeout,
                    stdin_bytes=stdin_bytes,
                    cancel_event=cancel_event,
                )

    def run_at_base(
        self,
        argv_or_cmd: Sequence[str] | str,
        *,
        cwd: str | Path = ".",
        publication: int | None = None,
        extra_env: Mapping[str, str] | None = None,
        timeout: float | None = DEFAULT_COMMAND_TIMEOUT_SEC,
        stdin_bytes: bytes | None = None,
        cancel_event: threading.Event | None = None,
    ) -> AtBaseResult:
        """Replay a command against an immutable baseline publication snapshot without touching drafts."""
        if timeout is not None and float(timeout) <= 0:
            raise ValueError(f"timeout must be > 0: {timeout!r}")
        if stdin_bytes is not None and len(stdin_bytes) > MAX_AT_BASE_STDIN_BYTES:
            raise ValueError(f"stdin exceeds {MAX_AT_BASE_STDIN_BYTES} byte limit")

        rel_cwd = relative_cwd(cwd)
        argv, display_cmd = _normalize_command(argv_or_cmd)

        info = self.store.session(self.session)
        basis = int(info["basis"])
        if publication is None:
            target_pub = basis
        else:
            if isinstance(publication, bool) or not isinstance(publication, int) or publication < 1:
                raise ValueError(f"invalid publication id: {publication!r}")
            from .history import require_publication

            require_publication(self.store.db, publication)
            target_pub = int(publication)

        if cancel_event is not None and cancel_event.is_set():
            return AtBaseResult(
                session_id=self.session,
                basis=basis,
                publication=target_pub,
                cmd=display_cmd,
                cwd=rel_cwd,
                returncode=143,
                stdout="",
                stderr="",
                duration_ms=0,
                timed_out=False,
                cancelled=True,
            )

        if self.at_base_runner is not None:
            t0 = time.monotonic()
            res = self.at_base_runner(
                store=self.store,
                publication=target_pub,
                argv=argv,
                command=display_cmd,
                cwd=rel_cwd,
                extra_env=extra_env,
                timeout=timeout,
                stdin_bytes=stdin_bytes,
                cancel_event=cancel_event,
            )
            dur_ms = max(0, round((time.monotonic() - t0) * 1000.0))
            raw_out = getattr(res, "stdout", b"")
            raw_err = getattr(res, "stderr", b"")
            return AtBaseResult(
                session_id=self.session,
                basis=basis,
                publication=target_pub,
                cmd=display_cmd,
                cwd=rel_cwd,
                returncode=int(getattr(res, "returncode", -1)),
                stdout=raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, (bytes, bytearray)) else str(raw_out),
                stderr=raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, (bytes, bytearray)) else str(raw_err),
                duration_ms=int(getattr(res, "duration_ms", dur_ms)),
                timed_out=bool(getattr(res, "timed_out", False)),
                cancelled=bool(getattr(res, "cancelled", False)),
            )

        if self.exec_prefix:
            raise RuntimeError("container --at-base execution requires an explicit at_base_runner")

        snap_parent = self.store.state_dir / "snapshots-tmp"
        snap_parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(snap_parent, 0o700)
        snap_root = Path(tempfile.mkdtemp(prefix=f"atbase-p{target_pub}-", dir=snap_parent))
        os.chmod(snap_root, 0o700)
        snap_mp = snap_root / "mnt"
        snap_mp.mkdir(mode=0o755)
        try:
            with MountedSnapshot(
                self.store.path,
                target_pub,
                snap_mp,
                allow_other=self.allow_other_snapshots,
                upper_root=snap_root,
            ):
                exec_cwd = snap_mp if rel_cwd == "." else (snap_mp / rel_cwd)
                if not exec_cwd.is_dir():
                    raise FileNotFoundError(f"directory does not exist in publication #{target_pub}: {rel_cwd}")
                rc, out_b, err_b, dur_ms, timed_out, cancelled = _run_subprocess_bounded(
                    argv,
                    cwd=exec_cwd,
                    env=extra_env,
                    stdin_bytes=stdin_bytes,
                    timeout=timeout,
                    cancel_event=cancel_event,
                )
        finally:
            shutil.rmtree(snap_root, ignore_errors=True)

        return AtBaseResult(
            session_id=self.session,
            basis=basis,
            publication=target_pub,
            cmd=display_cmd,
            cwd=rel_cwd,
            returncode=rc,
            stdout=out_b.decode("utf-8", errors="replace"),
            stderr=err_b.decode("utf-8", errors="replace"),
            duration_ms=dur_ms,
            timed_out=timed_out,
            cancelled=cancelled,
        )

    def _draft_entries(self) -> tuple[DraftEntry, ...]:
        rows = self.store.drafts(self.session)
        entries: list[DraftEntry] = []
        for r in rows:
            if r["path"] == "/":
                continue
            disp_ver, is_draft = self.store.resolve_row_display_version(r)
            base_disp: int | None = None
            if r["base_version"] is not None:
                base_disp, _ = self.store.resolve_row_display_version(
                    r,
                    version_col="base_version",
                    trunk_col="base_trunk_version",
                    draft_col="base_draft_seq",
                )
            entries.append(
                DraftEntry(
                    path=str(r["path"]),
                    version=disp_ver,
                    tier=Tier(int(r["tier"])),
                    mode=int(r["mode"]),
                    size=int(r["size"]),
                    base_version=base_disp,
                    is_draft=is_draft,
                )
            )
        if pending := self.staleness.pending:
            entries = [e for e in entries if e.path not in pending]
            for path, row in sorted(pending.items()):
                if row["pruned"]:
                    continue
                entries.append(DraftEntry(path, None, Tier(row["tier"]), row["mode"], row["size"], is_draft=True))
        return tuple(entries)

    def _has_tracked_tests(self) -> bool:
        try:
            row = self.store.db.execute(
                """
                SELECT 1
                FROM pf_activity_test_cases tc
                JOIN activities a ON a.act_id = tc.act_id
                WHERE a.session_id = ?
                LIMIT 1
                """,
                (self.session,),
            ).fetchone()
            return row is not None
        except sqlite3.OperationalError:
            return False

    def resolve_active_trace(self, attempt_id: str | None) -> ActiveTraceEntry | None:
        """Resolve an in-flight `ActiveTraceEntry` for `(self.store.path, self.session, attempt_id)`."""
        if not attempt_id:
            return None
        store_path = getattr(self.store, "path", None)
        return ACTIVE_TRACE_REGISTRY.get(store_path, self.session, attempt_id)

    @_with_current
    def status(
        self,
        *,
        recent_limit: int = 5,
        dead_ends_limit: int | None = 5,
        include_silent_dead_ends: bool = False,
        attempt_id: str | None = None,
    ) -> StatusReport:
        """Compute compact recovery panel: drafts + symbols, peer updates, in-flight peers, staleness, dead-ends."""
        active_trace = self.resolve_active_trace(attempt_id)
        info = self.store.session(self.session)
        basis = int(info["basis"])
        head = int(self.store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
        drafts = self._draft_entries()
        staleness = self.staleness.analyze(active_trace=active_trace, attempt_id=attempt_id)
        recent = tuple(list_activities(self.store, self.session, limit=recent_limit))

        queries = FileQueries(self.store, self.session)
        draft_evo = queries.draft_symbol_evolution()
        conflicts = tuple(queries.pending_conflicts())
        peer_updates_objs, other_peer_count = queries.peer_overlapping_updates()
        peer_updates = tuple(p.to_dict() for p in peer_updates_objs)
        in_flight_objs = queries.in_flight_peers()
        in_flight_peers = tuple(p.to_dict() for p in in_flight_objs)
        recent_de_objs = list_dead_ends(
            self.store,
            viewer=self.session,
            include_silent=include_silent_dead_ends,
            limit=dead_ends_limit,
        )
        recent_dead_ends = tuple(d.to_dict() for d in recent_de_objs)
        has_tracked_tests = bool(staleness.stale_tests) or self._has_tracked_tests()

        return StatusReport(
            session_id=self.session,
            basis=basis,
            trunk_head=head,
            drafts=drafts,
            staleness=staleness,
            recent_activities=recent,
            conflicts=conflicts,
            peer_updates=peer_updates,
            other_peer_updates_count=other_peer_count,
            in_flight_peers=in_flight_peers,
            recent_dead_ends=recent_dead_ends,
            draft_evolution=draft_evo,
            enclosing_in_flight_act_id=staleness.enclosing_in_flight_act_id,
            has_tracked_tests=has_tracked_tests,
        )

    @_with_current
    def check(
        self,
        paths: Sequence[str] = (),
        *,
        cwd: str = ".",
        recent_limit: int = 10,
        attempt_id: str | None = None,
    ) -> CheckReport:
        """Run a non-blocking objective freshness & lineage check across the workspace or paths."""
        active_trace = self.resolve_active_trace(attempt_id)
        info = self.store.session(self.session)
        basis = int(info["basis"])
        head = int(self.store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
        drafts = self._draft_entries()
        if paths:
            imp = self.staleness.impact(paths, cwd=cwd, active_trace=active_trace, attempt_id=attempt_id)
            staleness = StalenessReport(
                session_id=self.session,
                stale_artifacts=imp.stale_artifacts,
                stale_tests=imp.stale_tests,
                enclosing_in_flight_act_id=imp.enclosing_in_flight_act_id,
                unknown_coverage=imp.unknown_coverage,
                ambiguous_artifacts=imp.ambiguous_artifacts,
                failed_tests=imp.failed_tests,
                coverage_status=imp.effective_coverage_status,
                verified_artifact_count=imp.verified_artifact_count,
                verified_test_count=imp.verified_test_count,
                builds_without_tests=imp.builds_without_tests,
                changed_builds=imp.changed_builds,
                empty_reason=imp.effective_empty_reason,
            )
            target_paths = imp.target_paths
        else:
            staleness = self.staleness.analyze(active_trace=active_trace, attempt_id=attempt_id)
            target_paths = ()
        recent = tuple(list_activities(self.store, self.session, limit=recent_limit))
        has_tracked_tests = bool(staleness.stale_tests) or self._has_tracked_tests()
        return CheckReport(
            session_id=self.session,
            basis=basis,
            trunk_head=head,
            target_paths=target_paths,
            drafts=drafts,
            staleness=staleness,
            recent_activities=recent,
            enclosing_in_flight_act_id=staleness.enclosing_in_flight_act_id,
            has_tracked_tests=has_tracked_tests,
        )

    @_with_current
    def impact(
        self,
        paths: Sequence[str] = (),
        *,
        cwd: str = ".",
        attempt_id: str | None = None,
    ) -> ImpactReport:
        """Return impacted stale & fresh artifacts and test cases for `paths` (or current drafts)."""
        active_trace = self.resolve_active_trace(attempt_id)
        return self.staleness.impact(paths, cwd=cwd, active_trace=active_trace, attempt_id=attempt_id)


# ---------------------------------------------------------------------------
# Re-exports: full AXI CLI dispatcher, formatters, and AF_UNIX RPC server
# ---------------------------------------------------------------------------

PfCommandDispatcher = PFCliDispatcher

__all__ = [
    "AtBaseResult",
    "CheckReport",
    "DraftEntry",
    "PFCliDispatcher",
    "PFRpcServer",
    "PfCommandDispatcher",
    "PfRpcServer",
    "RunCommandResult",
    "StatusReport",
    "ValidationRunner",
    "format_check_text",
    "format_impact_text",
    "format_status_text",
    "relative_cwd",
]
