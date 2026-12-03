"""Universal validation runner, query primitives, and `pf` UDS RPC server for ProvenanceFS v2.

Provides:
- `ValidationRunner`: executes observed commands (`pf run <cmd>`) under `pf-trace`
  with CPR command folding and LogGC lineage recording, executes non-destructive
  baseline checks (`pf run --at-base <cmd>`) on real libfuse3 `MountedSnapshot`
  without touching active drafts or `store.sqlite3`, and computes non-blocking
  `status`, `check`, and `impact` reports.
- `PfCommandDispatcher`: AXI-compliant CLI command dispatcher supporting
  `pf`, `pf status`, `pf impact [paths...]`, `pf check [paths...]`, and
  `pf run [--at-base|--at PUB] [--cwd DIR] [--timeout SEC] [--] <cmd...>`.
- `PfRpcServer`: AF_UNIX JSONL RPC server speaking `pf.rpc.v2` (`RpcRequestFrame`,
  `RpcCancelFrame`, `RpcResponseFrame`) directly compatible with the C11 static
  `native/build/pf` binary.
"""

from __future__ import annotations

import contextlib
import json
import os
import posixpath
import select
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .activity import ActivityRecord, ActivityRecorder, CommandBoundary, coerce_boundary, list_activities
from .contracts import (
    CONTAINER_TRACE_BIN,
    MAX_AT_BASE_STDIN_BYTES,
    MAX_RPC_REQUEST_BYTES,
    RpcCancelFrame,
    RpcRequestFrame,
    RpcResponseFrame,
    Tier,
    parse_rpc_client_frame,
    validate_identifier,
)
from .mount import MountedSession
from .observer import DEFAULT_COMMAND_TIMEOUT_SEC, TimeoutBudget, run_observed_command
from .plugin_api import PluginRegistry
from .snapshot_view import MountedSnapshot
from .staleness import ImpactReport, StalenessEngine, StalenessReport
from .store import Store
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
    version: int
    tier: Tier
    mode: int
    size: int
    base_version: int | None = None

    @property
    def handle(self) -> str:
        return f"{self.path}@v{self.version}"

    @property
    def deleted(self) -> bool:
        return self.mode == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "version": self.version,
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
    """Objective session status combining drafts, staleness, and trunk alignment."""

    session_id: str
    basis: int
    trunk_head: int
    drafts: tuple[DraftEntry, ...]
    staleness: StalenessReport
    recent_activities: tuple[ActivityRecord, ...] = ()

    @property
    def behind_trunk(self) -> bool:
        return self.trunk_head > self.basis

    @property
    def is_fresh(self) -> bool:
        return self.staleness.is_fresh

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "basis": self.basis,
            "trunk_head": self.trunk_head,
            "behind_trunk": self.behind_trunk,
            "draft_count": len(self.drafts),
            "drafts": [d.to_dict() for d in self.drafts],
            "fresh": self.is_fresh,
            "stale_artifact_count": len(self.staleness.stale_artifacts),
            "stale_command_count": len(self.staleness.stale_commands),
            "stale_test_count": len(self.staleness.stale_tests),
            "stale_artifacts": [a.to_dict() for a in self.staleness.stale_artifacts],
            "stale_commands": [c.to_dict() for c in self.staleness.stale_commands],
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

    @property
    def is_fresh(self) -> bool:
        return self.staleness.is_fresh

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "basis": self.basis,
            "trunk_head": self.trunk_head,
            "target_paths": list(self.target_paths),
            "fresh": self.is_fresh,
            "draft_count": len(self.drafts),
            "stale_artifact_count": len(self.staleness.stale_artifacts),
            "stale_command_count": len(self.staleness.stale_commands),
            "stale_test_count": len(self.staleness.stale_tests),
            "stale_artifacts": [a.to_dict() for a in self.staleness.stale_artifacts],
            "stale_commands": [c.to_dict() for c in self.staleness.stale_commands],
            "stale_tests": [t.to_dict() for t in self.staleness.stale_tests],
            "recent_activities": [a.to_dict() for a in self.recent_activities],
        }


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
        self.staleness = StalenessEngine(store, self.session)

        if trace_bin is not None:
            self.trace_bin = os.fspath(trace_bin)
        elif self.exec_prefix:
            self.trace_bin = CONTAINER_TRACE_BIN
        else:
            self.trace_bin = str(DEFAULT_PF_TRACE_HOST_BIN)

        self.trace_dir = Path(trace_dir).resolve() if trace_dir is not None else (store.session_dir(self.session) / "traces")
        self.container_trace_dir = (
            posixpath.normpath(os.fspath(container_trace_dir)) if container_trace_dir is not None else None
        )
        self.at_base_runner = at_base_runner
        self.allow_other_snapshots = allow_other_snapshots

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

        t0 = time.monotonic()
        observed = None
        stdout_text = ""
        stderr_text = ""
        try:
            observed = run_observed_command(
                run_argv,
                host_trace_path=host_trace_path,
                container_trace_path=container_trace_path,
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
            )
            stdout_text = observed.stdout.decode("utf-8", errors="replace")
            stderr_text = observed.stderr.decode("utf-8", errors="replace")
        finally:
            wall_ms = max(0, round((time.monotonic() - t0) * 1000.0))
            if not scope.finished:
                if observed is not None:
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
                    )
                else:
                    self.recorder.finish_activity(scope, exit_code=-1, duration_ms=wall_ms)

        assert observed is not None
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
            exists = self.store.db.execute("SELECT 1 FROM publications WHERE id=?", (publication,)).fetchone()
            if exists is None:
                raise ValueError(f"unknown publication #{publication}")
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
            entries.append(
                DraftEntry(
                    path=str(r["path"]),
                    version=int(r["version"]),
                    tier=Tier(int(r["tier"])),
                    mode=int(r["mode"]),
                    size=int(r["size"]),
                    base_version=int(r["base_version"]) if r["base_version"] is not None else None,
                )
            )
        return tuple(entries)

    def status(self, *, recent_limit: int = 5) -> StatusReport:
        """Compute compact session status including drafts and `STALE ARTIFACTS` / `STALE COMMANDS`."""
        info = self.store.session(self.session)
        basis = int(info["basis"])
        head = int(self.store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
        drafts = self._draft_entries()
        staleness = self.staleness.analyze()
        recent = tuple(list_activities(self.store, self.session, limit=recent_limit))
        return StatusReport(
            session_id=self.session,
            basis=basis,
            trunk_head=head,
            drafts=drafts,
            staleness=staleness,
            recent_activities=recent,
        )

    def check(self, paths: Sequence[str] = (), *, cwd: str = ".", recent_limit: int = 10) -> CheckReport:
        """Run a non-blocking objective freshness & lineage check across the workspace or paths."""
        info = self.store.session(self.session)
        basis = int(info["basis"])
        head = int(self.store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
        drafts = self._draft_entries()
        if paths:
            imp = self.staleness.impact(paths, cwd=cwd)
            staleness = StalenessReport(
                session_id=self.session,
                stale_artifacts=imp.stale_artifacts,
                stale_commands=imp.stale_commands,
                stale_tests=imp.stale_tests,
            )
            target_paths = imp.target_paths
        else:
            staleness = self.staleness.analyze()
            target_paths = ()
        recent = tuple(list_activities(self.store, self.session, limit=recent_limit))
        return CheckReport(
            session_id=self.session,
            basis=basis,
            trunk_head=head,
            target_paths=target_paths,
            drafts=drafts,
            staleness=staleness,
            recent_activities=recent,
        )

    def impact(self, paths: Sequence[str] = (), *, cwd: str = ".") -> ImpactReport:
        """Return impacted stale & fresh artifacts and commands for `paths` (or current drafts)."""
        return self.staleness.impact(paths, cwd=cwd)


# ---------------------------------------------------------------------------
# AXI compact text formatters
# ---------------------------------------------------------------------------


def _append_section_lines(lines: list[str], header: str, items: Sequence[str]) -> None:
    if not items:
        lines.append(f"{header}: none")
    elif len(items) == 1:
        lines.append(f"{header}: {items[0]}")
    else:
        lines.append(f"{header} ({len(items)}):")
        for item in items:
            lines.append(f"  {item}")


def format_status_text(report: StatusReport) -> str:
    lines: list[str] = [
        f"session: {report.session_id} | basis: #{report.basis} | head: #{report.trunk_head}"
        + (f" (behind by {report.trunk_head - report.basis})" if report.behind_trunk else ""),
        f"drafts: {len(report.drafts)} | stale_artifacts: {len(report.staleness.stale_artifacts)} | stale_commands: {len(report.staleness.stale_commands)}",
    ]
    if report.drafts:
        draft_items = [
            f"{d.handle} [{d.tier.label}{', deleted' if d.deleted else ''}]" for d in report.drafts
        ]
        _append_section_lines(lines, "DRAFTS", draft_items)
    else:
        lines.append("DRAFTS: none")

    _append_section_lines(
        lines,
        "STALE ARTIFACTS",
        [a.format_compact() for a in report.staleness.stale_artifacts],
    )
    _append_section_lines(
        lines,
        "STALE COMMANDS",
        [c.format_compact() for c in report.staleness.stale_commands],
    )
    if report.staleness.stale_tests:
        _append_section_lines(
            lines,
            "STALE TESTS",
            [t.format_compact() for t in report.staleness.stale_tests],
        )

    if not report.is_fresh:
        lines.append("help:")
        lines.append("  Run `pf impact <path>` to inspect downstream dependencies")
        lines.append("  Run `pf run -- <cmd>` to re-execute and refresh lineage")
    return "\n".join(lines) + "\n"


def format_impact_text(report: ImpactReport) -> str:
    lines: list[str] = []
    targets_label = ", ".join(report.target_paths) if report.target_paths else "(workspace)"
    lines.append(
        f"impact: {targets_label} | stale_artifacts: {len(report.stale_artifacts)} | stale_commands: {len(report.stale_commands)}"
    )
    _append_section_lines(
        lines,
        "STALE ARTIFACTS",
        [a.format_compact() for a in report.stale_artifacts],
    )
    _append_section_lines(
        lines,
        "STALE COMMANDS",
        [c.format_compact() for c in report.stale_commands],
    )
    if report.stale_tests:
        _append_section_lines(
            lines,
            "STALE TESTS",
            [t.format_compact() for t in report.stale_tests],
        )
    if report.fresh_artifacts:
        _append_section_lines(
            lines,
            "FRESH ARTIFACTS",
            [f"{a.handle} (by {a.producer_act_id}: {a.producer_cmd})" for a in report.fresh_artifacts],
        )
    if report.fresh_commands:
        _append_section_lines(
            lines,
            "FRESH COMMANDS",
            [
                f"{c.act_id}: {c.cmd} (exit={c.exit_code if c.exit_code is not None else 'running'})"
                for c in report.fresh_commands
            ],
        )
    if report.fresh_tests:
        _append_section_lines(
            lines,
            "FRESH TESTS",
            [t.format_compact() for t in report.fresh_tests],
        )
    return "\n".join(lines) + "\n"


def format_check_text(report: CheckReport) -> str:
    state = "fresh" if report.is_fresh else "stale"
    scope = ", ".join(report.target_paths) if report.target_paths else "all"
    lines: list[str] = [
        f"check: {state} (scope={scope}) | drafts: {len(report.drafts)} | stale_artifacts: {len(report.staleness.stale_artifacts)} | stale_commands: {len(report.staleness.stale_commands)}",
    ]
    _append_section_lines(
        lines,
        "STALE ARTIFACTS",
        [a.format_compact() for a in report.staleness.stale_artifacts],
    )
    _append_section_lines(
        lines,
        "STALE COMMANDS",
        [c.format_compact() for c in report.staleness.stale_commands],
    )
    if report.staleness.stale_tests:
        _append_section_lines(
            lines,
            "STALE TESTS",
            [t.format_compact() for t in report.staleness.stale_tests],
        )
    if report.recent_activities:
        act_items = [
            f"{a.act_id}: {a.cmd} (exit={a.exit_code}, {a.duration_ms}ms, r={len(a.reads)}, w={len(a.writes)})"
            for a in report.recent_activities[:5]
        ]
        _append_section_lines(lines, "RECENT ACTIVITIES", act_items)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# AXI CLI dispatcher (`pf status`, `pf impact`, `pf check`, `pf run`)
# ---------------------------------------------------------------------------

_TOP_HELP = """\
usage: pf [--json] <command> [args...]

commands:
  status                  Show drafts, STALE ARTIFACTS, and STALE COMMANDS (default)
  impact [paths...]       Show artifacts and commands affected by paths (or current drafts)
  check [paths...]        Non-blocking workspace freshness & activity summary
  run [opts] [--] <cmd>   Run command under pf-trace (or --at-base / --at PUB snapshot)

examples:
  pf status
  pf impact submission/solve.py
  pf run -- python3 submission/solve.py
  pf run --at-base -- python3 submission/solve.py
"""

_SUB_HELP: dict[str, str] = {
    "status": (
        "usage: pf status [--json]\n"
        "Show current session drafts, STALE ARTIFACTS, and STALE COMMANDS.\n"
        "flags: --json, --help\n"
    ),
    "impact": (
        "usage: pf impact [--json] [paths...]\n"
        "Show stale and fresh artifacts/commands impacted by paths (defaults to session drafts).\n"
        "flags: --json, --help\n"
    ),
    "check": (
        "usage: pf check [--json] [paths...]\n"
        "Non-blocking freshness and recent command activity check (always exits 0).\n"
        "flags: --json, --help\n"
    ),
    "run": (
        "usage: pf run [--at-base | --at PUB] [--cwd DIR] [--timeout SEC] [--json] [--] <cmd...>\n"
        "Run a command under pf-trace (recording lineage) or replay non-destructively at baseline.\n"
        "flags: --at-base, --at PUB, --cwd DIR, --timeout SEC, --json, --help\n"
        "examples:\n"
        "  pf run -- python3 solve.py\n"
        "  pf run --at-base -- python3 solve.py\n"
    ),
}


def _usage_error(msg: str, help_text: str, *, json_mode: bool) -> RpcResponseFrame:
    if json_mode:
        payload = {"error": msg, "help": help_text.strip()}
        return RpcResponseFrame(exit_code=2, stdout=json.dumps(payload, ensure_ascii=False) + "\n")
    return RpcResponseFrame(exit_code=2, stdout=f"error: {msg}\n{help_text}")


class PfCommandDispatcher:
    """Dispatches `pf` CLI argv frames to `ValidationRunner` with strict AXI validation."""

    def __init__(self, runner: ValidationRunner) -> None:
        self.runner = runner

    def dispatch(
        self,
        argv: Sequence[str],
        *,
        cwd: str = ".",
        stdin_bytes: bytes | None = None,
        cancel_event: threading.Event | None = None,
    ) -> RpcResponseFrame:
        tokens = list(argv)
        json_mode = False
        cwd_override: str | None = None

        i = 0
        while i < len(tokens) and tokens[i].startswith("-"):
            tok = tokens[i]
            if tok == "--":
                i += 1
                break
            if tok in ("-h", "--help"):
                return RpcResponseFrame(exit_code=0, stdout=_TOP_HELP)
            if tok == "--json":
                json_mode = True
                i += 1
            elif tok == "--cwd" and i + 1 < len(tokens):
                cwd_override = tokens[i + 1]
                i += 2
            elif tok.startswith("--cwd="):
                cwd_override = tok.split("=", 1)[1]
                i += 1
            else:
                return _usage_error(
                    f"unknown flag {tok!r}",
                    "valid global flags: --json, --cwd, --help\n" + _TOP_HELP,
                    json_mode=json_mode,
                )

        # AXI §8 Content-first: bare `pf` runs live `status`.
        if i >= len(tokens):
            subcmd = "status"
            rest: list[str] = []
        else:
            subcmd = tokens[i]
            rest = tokens[i + 1 :]

        rel_cwd = relative_cwd(cwd_override) if cwd_override is not None else _cwd_relative_to_root(cwd, self.runner.workspace_root)

        try:
            if subcmd == "status":
                return self._handle_status(rest, json_mode=json_mode)
            if subcmd == "impact":
                return self._handle_impact(rest, rel_cwd=rel_cwd, json_mode=json_mode)
            if subcmd == "check":
                return self._handle_check(rest, rel_cwd=rel_cwd, json_mode=json_mode)
            if subcmd == "run":
                return self._handle_run(
                    rest,
                    rel_cwd=rel_cwd,
                    json_mode=json_mode,
                    stdin_bytes=stdin_bytes,
                    cancel_event=cancel_event,
                )
            return _usage_error(f"unknown command {subcmd!r}", _TOP_HELP, json_mode=json_mode)
        except (ValueError, FileNotFoundError) as exc:
            if json_mode:
                return RpcResponseFrame(exit_code=1, stdout=json.dumps({"error": str(exc)}, ensure_ascii=False) + "\n")
            return RpcResponseFrame(exit_code=1, stdout=f"error: {exc}\n")

    def dispatch_request(
        self,
        req: RpcRequestFrame,
        *,
        cancel_event: threading.Event | None = None,
    ) -> RpcResponseFrame:
        return self.dispatch(
            req.argv,
            cwd=req.cwd,
            stdin_bytes=req.decode_stdin(),
            cancel_event=cancel_event,
        )

    def _handle_status(self, rest: list[str], *, json_mode: bool) -> RpcResponseFrame:
        for tok in rest:
            if tok in ("-h", "--help"):
                return RpcResponseFrame(exit_code=0, stdout=_SUB_HELP["status"])
            if tok == "--json":
                json_mode = True
            else:
                return _usage_error(f"unknown argument {tok!r} for `status`", _SUB_HELP["status"], json_mode=json_mode)

        report = self.runner.status()
        if json_mode:
            return RpcResponseFrame(exit_code=0, stdout=json.dumps(report.to_dict(), ensure_ascii=False) + "\n")
        return RpcResponseFrame(exit_code=0, stdout=format_status_text(report))

    def _handle_impact(self, rest: list[str], *, rel_cwd: str, json_mode: bool) -> RpcResponseFrame:
        paths: list[str] = []
        end_opts = False
        for tok in rest:
            if not end_opts and tok == "--":
                end_opts = True
                continue
            if not end_opts and tok in ("-h", "--help"):
                return RpcResponseFrame(exit_code=0, stdout=_SUB_HELP["impact"])
            if not end_opts and tok == "--json":
                json_mode = True
                continue
            if not end_opts and tok.startswith("-"):
                return _usage_error(f"unknown flag {tok!r} for `impact`", _SUB_HELP["impact"], json_mode=json_mode)
            paths.append(tok)

        report = self.runner.impact(paths, cwd=rel_cwd)
        if json_mode:
            return RpcResponseFrame(exit_code=0, stdout=json.dumps(report.to_dict(), ensure_ascii=False) + "\n")
        return RpcResponseFrame(exit_code=0, stdout=format_impact_text(report))

    def _handle_check(self, rest: list[str], *, rel_cwd: str, json_mode: bool) -> RpcResponseFrame:
        paths: list[str] = []
        end_opts = False
        for tok in rest:
            if not end_opts and tok == "--":
                end_opts = True
                continue
            if not end_opts and tok in ("-h", "--help"):
                return RpcResponseFrame(exit_code=0, stdout=_SUB_HELP["check"])
            if not end_opts and tok == "--json":
                json_mode = True
                continue
            if not end_opts and tok.startswith("-"):
                return _usage_error(f"unknown flag {tok!r} for `check`", _SUB_HELP["check"], json_mode=json_mode)
            paths.append(tok)

        report = self.runner.check(paths, cwd=rel_cwd)
        if json_mode:
            return RpcResponseFrame(exit_code=0, stdout=json.dumps(report.to_dict(), ensure_ascii=False) + "\n")
        return RpcResponseFrame(exit_code=0, stdout=format_check_text(report))

    def _handle_run(
        self,
        rest: list[str],
        *,
        rel_cwd: str,
        json_mode: bool,
        stdin_bytes: bytes | None,
        cancel_event: threading.Event | None,
    ) -> RpcResponseFrame:
        at_base = False
        publication: int | None = None
        timeout: float | None = DEFAULT_COMMAND_TIMEOUT_SEC
        run_cwd = rel_cwd

        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok == "--":
                i += 1
                break
            if not tok.startswith("-"):
                break
            if tok in ("-h", "--help"):
                return RpcResponseFrame(exit_code=0, stdout=_SUB_HELP["run"])
            if tok == "--json":
                json_mode = True
                i += 1
            elif tok == "--at-base":
                at_base = True
                i += 1
            elif tok == "--at" and i + 1 < len(rest):
                at_base = True
                try:
                    publication = int(rest[i + 1])
                except ValueError:
                    return _usage_error(f"invalid --at publication: {rest[i + 1]!r}", _SUB_HELP["run"], json_mode=json_mode)
                i += 2
            elif tok.startswith("--at="):
                at_base = True
                raw_pub = tok.split("=", 1)[1]
                try:
                    publication = int(raw_pub)
                except ValueError:
                    return _usage_error(f"invalid --at publication: {raw_pub!r}", _SUB_HELP["run"], json_mode=json_mode)
                i += 1
            elif tok == "--cwd" and i + 1 < len(rest):
                run_cwd = relative_cwd(rest[i + 1])
                i += 2
            elif tok.startswith("--cwd="):
                run_cwd = relative_cwd(tok.split("=", 1)[1])
                i += 1
            elif tok == "--timeout" and i + 1 < len(rest):
                try:
                    timeout = float(rest[i + 1])
                except ValueError:
                    return _usage_error(f"invalid --timeout value: {rest[i + 1]!r}", _SUB_HELP["run"], json_mode=json_mode)
                i += 2
            elif tok.startswith("--timeout="):
                raw_t = tok.split("=", 1)[1]
                try:
                    timeout = float(raw_t)
                except ValueError:
                    return _usage_error(f"invalid --timeout value: {raw_t!r}", _SUB_HELP["run"], json_mode=json_mode)
                i += 1
            else:
                return _usage_error(f"unknown flag {tok!r} for `run`", _SUB_HELP["run"], json_mode=json_mode)

        cmd_argv = rest[i:]
        if not cmd_argv:
            return _usage_error("missing command to execute", _SUB_HELP["run"], json_mode=json_mode)

        if at_base:
            res = self.runner.run_at_base(
                cmd_argv,
                cwd=run_cwd,
                publication=publication,
                timeout=timeout,
                stdin_bytes=stdin_bytes,
                cancel_event=cancel_event,
            )
            if json_mode:
                return RpcResponseFrame(
                    exit_code=res.returncode,
                    stdout=json.dumps(res.to_dict(), ensure_ascii=False) + "\n",
                    cancelled=res.cancelled,
                )
            return RpcResponseFrame(
                exit_code=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
                cancelled=res.cancelled,
            )

        res = self.runner.run(
            cmd_argv,
            cwd=run_cwd,
            timeout=timeout,
            stdin_bytes=stdin_bytes,
            cancel_event=cancel_event,
        )
        if json_mode:
            return RpcResponseFrame(
                exit_code=res.returncode,
                stdout=json.dumps(res.to_dict(), ensure_ascii=False) + "\n",
                cancelled=res.cancelled,
            )
        return RpcResponseFrame(
            exit_code=res.returncode,
            stdout=res.stdout,
            stderr=res.stderr,
            cancelled=res.cancelled,
        )


# ---------------------------------------------------------------------------
# Host AF_UNIX RPC server speaking `pf.rpc.v2` for C11 static `pf` CLI
# ---------------------------------------------------------------------------


class PfRpcServer:
    """Line-delimited JSON AF_UNIX RPC server compatible with C11 `native/build/pf`."""

    def __init__(self, sock_path: str | Path, dispatcher: PfCommandDispatcher) -> None:
        self.sock_path = Path(sock_path)
        self.dispatcher = dispatcher
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> PfRpcServer:
        self.sock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.sock_path.unlink(missing_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o600)
        srv.listen(16)
        srv.settimeout(0.2)
        self._sock = srv
        self._thread = threading.Thread(target=self._serve_loop, name="pf-rpc-server", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None
        self.sock_path.unlink(missing_ok=True)

    def __enter__(self) -> PfRpcServer:
        return self.start()

    def __exit__(self, *exc: object) -> bool:
        self.stop()
        return False

    def _serve_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            worker = threading.Thread(target=self._handle_conn, args=(conn,), daemon=True)
            worker.start()

    @staticmethod
    def _read_line(conn: socket.socket, limit: int = MAX_RPC_REQUEST_BYTES) -> tuple[bytes, bytes] | None:
        buf = bytearray()
        conn.settimeout(10.0)
        while len(buf) <= limit:
            chunk = conn.recv(4096)
            if not chunk:
                break
            buf.extend(chunk)
            nl = buf.find(b"\n")
            if nl >= 0:
                return bytes(buf[: nl + 1]), bytes(buf[nl + 1 :])
        if not buf:
            return None
        return bytes(buf), b""

    def _handle_conn(self, conn: socket.socket) -> None:
        with conn:
            try:
                read_res = self._read_line(conn)
                if read_res is None:
                    return
                first_line, trailing = read_res
                if not first_line.strip():
                    return
                frame = parse_rpc_client_frame(first_line)
                if not isinstance(frame, RpcRequestFrame):
                    resp = RpcResponseFrame(exit_code=2, stderr="pf: unexpected initial cancel frame\n")
                    conn.sendall(resp.to_jsonl())
                    return
            except Exception as exc:
                resp = RpcResponseFrame(exit_code=2, stderr=f"pf: invalid RPC request: {exc}\n")
                with contextlib.suppress(OSError):
                    conn.sendall(resp.to_jsonl())
                return

            cancel_event = threading.Event()
            done_event = threading.Event()

            def _watch_cancel() -> None:
                buf = bytearray(trailing)
                while b"\n" in buf:
                    nl = buf.index(b"\n")
                    line = bytes(buf[: nl + 1])
                    del buf[: nl + 1]
                    with contextlib.suppress(Exception):
                        parsed = parse_rpc_client_frame(line)
                        if isinstance(parsed, RpcCancelFrame):
                            cancel_event.set()
                            return
                while not done_event.is_set() and not self._stop.is_set():
                    try:
                        readable, _, errored = select.select([conn], [], [conn], 0.05)
                    except (OSError, ValueError):
                        break
                    if errored:
                        cancel_event.set()
                        break
                    if not readable:
                        continue
                    try:
                        chunk = conn.recv(4096)
                    except OSError:
                        cancel_event.set()
                        break
                    if not chunk:
                        # Client closed connection / POLLHUP.
                        cancel_event.set()
                        break
                    buf.extend(chunk)
                    while b"\n" in buf:
                        nl = buf.index(b"\n")
                        line = bytes(buf[: nl + 1])
                        del buf[: nl + 1]
                        with contextlib.suppress(Exception):
                            parsed = parse_rpc_client_frame(line)
                            if isinstance(parsed, RpcCancelFrame):
                                cancel_event.set()
                                return

            watcher = threading.Thread(target=_watch_cancel, daemon=True)
            watcher.start()
            try:
                resp = self.dispatcher.dispatch_request(frame, cancel_event=cancel_event)
            except Exception as exc:
                resp = RpcResponseFrame(exit_code=1, stderr=f"pf: internal error: {exc}\n")
            finally:
                done_event.set()
                watcher.join(timeout=1.0)

            with contextlib.suppress(OSError):
                conn.sendall(resp.to_jsonl())
