"""Host-side Python adapter for C11 `pf-trace` JSONL syscall observations.

Responsibilities:
- Parse `pf-trace` JSONL streams/files into typed `TraceEventFrame` objects with
  resilience to malformed or partially-flushed lines on crash/truncation.
- Aggregate raw syscall event streams into `CommandObservation` summaries
  (`read_paths`, `write_paths`, `renamed_paths`, `unlinked_paths`, `exec_paths`,
  `exit_code`, `signal`, `duration_ms`, `truncated`).
- Build canonical `pf-trace` argv invocations and enforce layered inner/outer
  timeout and graceful cancellation budgets (host hard timeout > inner `pf-trace`
  timeout + `SIGTERM`->`SIGKILL` grace window).
"""

from __future__ import annotations

import contextlib
import json
import os
import posixpath
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from pf_core.contracts import (
    CONTAINER_FSOP_BIN,
    CONTAINER_TRACE_BIN,
    PF_EXEC_TOKEN_ENV,
    PF_TRACE_SCHEMA_VERSION,
    AccessMode,
    TraceEventFrame,
    TraceEventKind,
    normalize_relpath,
    validate_identifier,
)

PF_TRACE_OUT_ENV = "PF_TRACE_OUT"
PF_TRACE_DIR_ENV = "PF_TRACE_DIR"

DEFAULT_COMMAND_TIMEOUT_SEC = 540.0
DEFAULT_KILL_GRACE_MS = 1000
DEFAULT_HOST_TIMEOUT_BUFFER_SEC = 15.0
DEFAULT_REAP_TIMEOUT_SEC = 3.0
DEFAULT_MAX_WARNINGS = 64

_DOCKER_EXEC_VALUE_FLAGS = frozenset(
    {"-u", "--user", "-e", "--env", "--env-file", "-w", "--workdir", "--detach-keys"}
)


@dataclass(frozen=True, slots=True)
class TimeoutBudget:
    """Two-layer timeout budget ensuring inner `pf-trace` tears down before host kill.

    Invariant when `command_timeout_sec` is set:
        command_timeout_sec < command_timeout_sec + kill_grace_s < host_hard_timeout_sec
    """

    command_timeout_sec: float | None = DEFAULT_COMMAND_TIMEOUT_SEC
    kill_grace_ms: int = DEFAULT_KILL_GRACE_MS
    host_buffer_sec: float = DEFAULT_HOST_TIMEOUT_BUFFER_SEC

    def __post_init__(self) -> None:
        if self.command_timeout_sec is not None and self.command_timeout_sec <= 0:
            raise ValueError(f"command_timeout_sec must be > 0 or None: {self.command_timeout_sec!r}")
        if self.kill_grace_ms < 0 or self.kill_grace_ms > 60_000:
            raise ValueError(f"kill_grace_ms must be in [0, 60000]: {self.kill_grace_ms!r}")
        if self.host_buffer_sec <= 0:
            raise ValueError(f"host_buffer_sec must be > 0: {self.host_buffer_sec!r}")

    @property
    def command_timeout_ms(self) -> int | None:
        if self.command_timeout_sec is None:
            return None
        return max(1, round(self.command_timeout_sec * 1000.0))

    @property
    def host_hard_timeout_sec(self) -> float | None:
        if self.command_timeout_sec is None:
            return None
        return self.command_timeout_sec + (self.kill_grace_ms / 1000.0) + self.host_buffer_sec


@dataclass(frozen=True, slots=True)
class RenameRecord:
    """Observed atomic rename (`src` -> `dst`)."""

    src: str
    dst: str


@dataclass(frozen=True, slots=True)
class TraceParseResult:
    """Result of parsing a `pf-trace` JSONL stream with malformed-line tracking."""

    events: tuple[TraceEventFrame, ...]
    malformed_lines: int = 0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CommandObservation:
    """Aggregated command execution and filesystem lineage summary from `pf-trace`."""

    attempt_id: str | None = None
    cmd: str | None = None
    cwd: str | None = None
    root_pid: int | None = None
    read_paths: tuple[str, ...] = ()
    write_paths: tuple[str, ...] = ()
    renamed_paths: tuple[RenameRecord, ...] = ()
    unlinked_paths: tuple[str, ...] = ()
    exec_paths: tuple[str, ...] = ()
    read_first_ns: tuple[tuple[str, int], ...] = ()
    write_done_ns: tuple[tuple[str, int], ...] = ()
    exit_code: int | None = None
    signal: int | None = None
    duration_ms: int | None = None
    truncated: bool = False
    truncation_reason: str | None = None
    malformed_lines: int = 0
    event_count: int = 0
    warnings: tuple[str, ...] = ()

    @property
    def effective_exit_code(self) -> int | None:
        """Return POSIX exit code (`exit_code` or `128 + signal` when killed by signal)."""
        if self.exit_code is not None:
            return self.exit_code
        if self.signal is not None:
            return 128 + self.signal
        return None

    @property
    def all_mutated_paths(self) -> tuple[str, ...]:
        """Return deduplicated ordered paths modified, renamed, or unlinked."""
        seen: dict[str, None] = {}
        for path in self.write_paths:
            seen.setdefault(path, None)
        for rec in self.renamed_paths:
            seen.setdefault(rec.src, None)
            seen.setdefault(rec.dst, None)
        for path in self.unlinked_paths:
            seen.setdefault(path, None)
        return tuple(seen)

    @property
    def read_first_ns_map(self) -> dict[str, int]:
        """Return mapping of path -> earliest observed read/exec timestamp in ns."""
        return dict(self.read_first_ns)

    @property
    def write_done_ns_map(self) -> dict[str, int]:
        """Return mapping of path -> causal write-completion upper-bound timestamp in ns."""
        return dict(self.write_done_ns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "cmd": self.cmd,
            "cwd": self.cwd,
            "root_pid": self.root_pid,
            "read_paths": list(self.read_paths),
            "write_paths": list(self.write_paths),
            "renamed_paths": [{"src": r.src, "dst": r.dst} for r in self.renamed_paths],
            "unlinked_paths": list(self.unlinked_paths),
            "exec_paths": list(self.exec_paths),
            "read_first_ns": dict(self.read_first_ns),
            "write_done_ns": dict(self.write_done_ns),
            "exit_code": self.exit_code,
            "signal": self.signal,
            "effective_exit_code": self.effective_exit_code,
            "duration_ms": self.duration_ms,
            "truncated": self.truncated,
            "truncation_reason": self.truncation_reason,
            "malformed_lines": self.malformed_lines,
            "event_count": self.event_count,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class ObservedCommandResult:
    """Combined stdout/stderr/exit status and structured `pf-trace` observation."""

    returncode: int
    stdout: bytes
    stderr: bytes
    observation: CommandObservation
    events: tuple[TraceEventFrame, ...]
    host_timed_out: bool = False
    cancelled: bool = False


def build_pf_trace_argv(
    cmd: Sequence[str],
    *,
    trace_bin: str | Path = CONTAINER_TRACE_BIN,
    out_path: str | Path | None = None,
    trace_dir: str | Path | None = None,
    attempt_id: str | None = None,
    timeout_sec: float | None = None,
    timeout_ms: int | None = None,
    kill_grace_ms: int | None = None,
    cmd_label: str | None = None,
) -> list[str]:
    """Construct a safe `pf-trace` argv vector for host or container execution."""
    if not cmd:
        raise ValueError("cmd must be a non-empty argument sequence")
    if timeout_sec is not None and timeout_ms is not None:
        raise ValueError("specify at most one of timeout_sec and timeout_ms")

    argv: list[str] = [os.fspath(trace_bin)]
    if out_path is not None:
        argv.extend(["--out", os.fspath(out_path)])
    if trace_dir is not None:
        argv.extend(["--trace-dir", os.fspath(trace_dir)])
    if attempt_id is not None:
        validate_identifier(attempt_id, field_name="attempt_id")
        argv.extend(["--attempt-id", attempt_id])
    if timeout_ms is not None:
        if timeout_ms < 0:
            raise ValueError(f"timeout_ms must be >= 0: {timeout_ms!r}")
        if timeout_ms > 0:
            argv.extend(["--timeout-ms", str(int(timeout_ms))])
    elif timeout_sec is not None:
        if timeout_sec < 0:
            raise ValueError(f"timeout_sec must be >= 0: {timeout_sec!r}")
        if timeout_sec > 0:
            argv.extend(["--timeout-ms", str(max(1, round(timeout_sec * 1000.0)))])
    if kill_grace_ms is not None:
        if kill_grace_ms < 0 or kill_grace_ms > 60_000:
            raise ValueError(f"kill_grace_ms must be in [0, 60000]: {kill_grace_ms!r}")
        argv.extend(["--kill-grace-ms", str(int(kill_grace_ms))])
    if cmd_label is not None and cmd_label != "":
        argv.extend(["--cmd-label", cmd_label])

    argv.append("--")
    argv.extend(str(part) for part in cmd)
    return argv


def parse_trace_lines(
    lines: Iterable[str | bytes],
    *,
    max_warnings: int = DEFAULT_MAX_WARNINGS,
) -> TraceParseResult:
    """Parse JSONL lines emitted by `pf-trace`, tolerating partial or malformed lines."""
    events: list[TraceEventFrame] = []
    warnings: list[str] = []
    malformed = 0

    def _warn(msg: str) -> None:
        if len(warnings) < max_warnings:
            warnings.append(msg)

    for line_no, raw_line in enumerate(lines, start=1):
        if isinstance(raw_line, bytes):
            try:
                text = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                malformed += 1
                _warn(f"line {line_no}: invalid utf-8 ({exc})")
                continue
        else:
            text = raw_line

        stripped = text.strip()
        if not stripped:
            continue

        try:
            frame = TraceEventFrame.from_jsonl(stripped)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            malformed += 1
            _warn(f"line {line_no}: malformed trace frame ({exc})")
            continue

        if frame.schema_version != PF_TRACE_SCHEMA_VERSION:
            _warn(
                f"line {line_no}: unexpected schema_version {frame.schema_version!r} "
                f"(expected {PF_TRACE_SCHEMA_VERSION!r})"
            )
        events.append(frame)

    return TraceParseResult(
        events=tuple(events),
        malformed_lines=malformed,
        warnings=tuple(warnings),
    )


def parse_trace_file(
    path: str | Path,
    *,
    max_warnings: int = DEFAULT_MAX_WARNINGS,
) -> TraceParseResult:
    """Read and parse a `pf-trace` JSONL file from disk."""
    with Path(path).open("rb") as fh:
        return parse_trace_lines(fh, max_warnings=max_warnings)


def _normalize_workspace_root(workspace_root: str | Path | None) -> PurePosixPath | None:
    if workspace_root is None:
        return None
    raw = os.fspath(workspace_root)
    if not raw:
        raise ValueError("workspace_root must be non-empty when provided")
    norm = posixpath.normpath(raw)
    if not norm.startswith("/"):
        raise ValueError(f"workspace_root must be an absolute POSIX path: {raw!r}")
    return PurePosixPath(norm)


def _scope_path(path: str, root: PurePosixPath | None) -> str | None:
    norm = posixpath.normpath(path)
    if root is None:
        return norm
    if not norm.startswith("/"):
        return None
    candidate = PurePosixPath(norm)
    if candidate == root or not candidate.is_relative_to(root):
        return None
    rel = candidate.relative_to(root).as_posix()
    return normalize_relpath(rel)


def _compute_causal_timestamps(
    events: Sequence[TraceEventFrame],
    *,
    root: PurePosixPath | None,
    root_pid: int | None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Compute OS-level happens-before timestamps from `pf-trace` syscall events.

    Returns `(read_first_ns, write_done_ns)` keyed by workspace-scoped path:
    - `read_first_ns[path]`: earliest `ts_ns` at which any traced process opened
      (`r` / `rw` / `x`) or executed (`exec`) `path`.
    - `write_done_ns[path]`: causal write-completion upper-bound `ts_ns` for writes
      or atomic renames targeting `path`. Uses process-subtree execution intervals
      (over all traced syscalls, not just workspace paths) merged across temporally
      overlapping sibling jobs so concurrent pipelines (`a | b > out`) and parallel
      jobs remain connected, while strictly sequential sibling commands (`cmd1 && cmd2`)
      stay causally separated.
    """
    pid_first: dict[int, int] = {}
    pid_last: dict[int, int] = {}
    parent_of: dict[int, int] = {}
    max_all_ts: int | None = None

    for ev in events:
        if max_all_ts is None or ev.ts_ns > max_all_ts:
            max_all_ts = ev.ts_ns
        if ev.kind in (
            TraceEventKind.OPEN,
            TraceEventKind.RENAME,
            TraceEventKind.UNLINK,
            TraceEventKind.EXEC,
        ):
            pid = ev.pid
            prev_first = pid_first.get(pid)
            if prev_first is None or ev.ts_ns < prev_first:
                pid_first[pid] = ev.ts_ns
            prev_last = pid_last.get(pid)
            if prev_last is None or ev.ts_ns > prev_last:
                pid_last[pid] = ev.ts_ns
            if ev.ppid is not None and ev.ppid != pid:
                parent_of.setdefault(pid, ev.ppid)

    def _job_root(pid: int) -> int:
        if root_pid is not None and pid == root_pid:
            return root_pid
        cur = pid
        visited: set[int] = {cur}
        while True:
            parent = parent_of.get(cur)
            if parent is None:
                return cur
            if root_pid is not None and parent == root_pid:
                return cur
            if parent not in pid_first or parent in visited:
                return cur
            visited.add(parent)
            cur = parent

    # Aggregate [first_ts, last_ts] for each non-root top-level child subtree (job).
    job_spans: dict[int, list[int]] = {}
    for pid, first_ts in pid_first.items():
        if root_pid is not None and pid == root_pid:
            continue
        jr = _job_root(pid)
        last_ts = pid_last[pid]
        span = job_spans.get(jr)
        if span is None:
            job_spans[jr] = [first_ts, last_ts]
        else:
            if first_ts < span[0]:
                span[0] = first_ts
            if last_ts > span[1]:
                span[1] = last_ts

    # Merge temporally overlapping job intervals into connected execution components
    # so concurrent pipelines (`gen | transform > out`) share the component's end time.
    sorted_jobs = sorted(job_spans.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]))
    job_comp_end: dict[int, int] = {}
    comp_members: list[int] = []
    comp_end = -1
    for jr, (start_ts, end_ts) in sorted_jobs:
        if not comp_members:
            comp_members = [jr]
            comp_end = end_ts
        elif start_ts <= comp_end:
            comp_members.append(jr)
            if end_ts > comp_end:
                comp_end = end_ts
        else:
            for member in comp_members:
                job_comp_end[member] = comp_end
            comp_members = [jr]
            comp_end = end_ts
    for member in comp_members:
        job_comp_end[member] = comp_end

    def _write_completion_ts(ev_pid: int, ev_ts: int) -> int:
        # A file descriptor opened by `root_pid` can be inherited by any descendant it
        # spawns (e.g. `exec 3>out; cmd >&3` or direct non-shell process), so bound
        # conservatively by the full trace end. Non-root child jobs are bounded by
        # their merged concurrent execution component.
        if root_pid is not None and ev_pid == root_pid:
            return max(ev_ts, max_all_ts) if max_all_ts is not None else ev_ts
        jr = _job_root(ev_pid)
        end = job_comp_end.get(jr, ev_ts)
        return max(ev_ts, end)

    read_first_ns: dict[str, int] = {}
    write_done_ns: dict[str, int] = {}

    for ev in events:
        if ev.kind == TraceEventKind.OPEN:
            assert ev.path is not None
            scoped = _scope_path(ev.path, root)
            if scoped is None:
                continue
            if ev.mode in (AccessMode.READ, AccessMode.READ_WRITE, AccessMode.EXEC):
                prev_r = read_first_ns.get(scoped)
                if prev_r is None or ev.ts_ns < prev_r:
                    read_first_ns[scoped] = ev.ts_ns
            if ev.mode in (AccessMode.WRITE, AccessMode.TRUNCATE, AccessMode.READ_WRITE):
                done_ts = _write_completion_ts(ev.pid, ev.ts_ns)
                prev_w = write_done_ns.get(scoped)
                if prev_w is None or done_ts > prev_w:
                    write_done_ns[scoped] = done_ts
        elif ev.kind == TraceEventKind.RENAME:
            assert ev.dst_path is not None
            dst_scoped = _scope_path(ev.dst_path, root)
            if dst_scoped is not None:
                done_ts = _write_completion_ts(ev.pid, ev.ts_ns)
                prev_w = write_done_ns.get(dst_scoped)
                if prev_w is None or done_ts > prev_w:
                    write_done_ns[dst_scoped] = done_ts
        elif ev.kind == TraceEventKind.EXEC:
            assert ev.path is not None
            scoped = _scope_path(ev.path, root)
            if scoped is not None:
                prev_r = read_first_ns.get(scoped)
                if prev_r is None or ev.ts_ns < prev_r:
                    read_first_ns[scoped] = ev.ts_ns

    return read_first_ns, write_done_ns


def summarize_trace(
    source: TraceParseResult | Iterable[TraceEventFrame],
    *,
    workspace_root: str | Path | None = None,
) -> CommandObservation:
    """Aggregate parsed `pf-trace` events into a `CommandObservation` summary.

    When `workspace_root` is provided, observed file paths are filtered to that
    directory and normalized to workspace-relative POSIX paths.
    """
    if isinstance(source, TraceParseResult):
        events = source.events
        malformed_lines = source.malformed_lines
        warnings = source.warnings
    else:
        events = tuple(source)
        malformed_lines = 0
        warnings = ()

    root = _normalize_workspace_root(workspace_root)

    attempt_id: str | None = None
    cmd: str | None = None
    cwd: str | None = None
    root_pid: int | None = None
    exit_code: int | None = None
    sig: int | None = None
    duration_ms: int | None = None
    truncated = False
    truncation_reason: str | None = None

    read_seen: dict[str, None] = {}
    write_seen: dict[str, None] = {}
    unlink_seen: dict[str, None] = {}
    exec_seen: dict[str, None] = {}
    renames: list[RenameRecord] = []

    for ev in events:
        if attempt_id is None and ev.attempt_id is not None:
            attempt_id = ev.attempt_id

        if ev.kind == TraceEventKind.CMD_START:
            if cmd is None:
                cmd = ev.cmd
            if cwd is None:
                cwd = ev.cwd
            if root_pid is None:
                root_pid = ev.pid
        elif ev.kind == TraceEventKind.OPEN:
            assert ev.path is not None
            scoped = _scope_path(ev.path, root)
            if scoped is None:
                continue
            if ev.mode == AccessMode.READ:
                read_seen.setdefault(scoped, None)
            elif ev.mode in (AccessMode.WRITE, AccessMode.TRUNCATE):
                write_seen.setdefault(scoped, None)
            elif ev.mode == AccessMode.READ_WRITE:
                read_seen.setdefault(scoped, None)
                write_seen.setdefault(scoped, None)
            elif ev.mode == AccessMode.EXEC:
                exec_seen.setdefault(scoped, None)
        elif ev.kind == TraceEventKind.RENAME:
            assert ev.path is not None and ev.dst_path is not None
            src_scoped = _scope_path(ev.path, root)
            dst_scoped = _scope_path(ev.dst_path, root)
            if root is not None:
                if src_scoped is None and dst_scoped is None:
                    continue
                rec = RenameRecord(
                    src=src_scoped if src_scoped is not None else posixpath.normpath(ev.path),
                    dst=dst_scoped if dst_scoped is not None else posixpath.normpath(ev.dst_path),
                )
            else:
                assert src_scoped is not None and dst_scoped is not None
                rec = RenameRecord(src=src_scoped, dst=dst_scoped)
            renames.append(rec)
        elif ev.kind == TraceEventKind.UNLINK:
            assert ev.path is not None
            scoped = _scope_path(ev.path, root)
            if scoped is not None:
                unlink_seen.setdefault(scoped, None)
        elif ev.kind == TraceEventKind.EXEC:
            assert ev.path is not None
            scoped = _scope_path(ev.path, root)
            if scoped is not None:
                exec_seen.setdefault(scoped, None)
        elif ev.kind == TraceEventKind.TRUNCATED:
            truncated = True
            raw_reason = ev.extra.get("reason")
            if isinstance(raw_reason, str) and raw_reason:
                truncation_reason = raw_reason
            if root_pid is None:
                root_pid = ev.pid
            if ev.signal is not None and sig is None:
                sig = ev.signal
            if ev.duration_ms is not None and duration_ms is None:
                duration_ms = ev.duration_ms
        elif ev.kind == TraceEventKind.CMD_END:
            if root_pid is None:
                root_pid = ev.pid
            exit_code = ev.exit_code
            if ev.signal is not None:
                sig = ev.signal
            if ev.duration_ms is not None:
                duration_ms = ev.duration_ms

    read_first_map, write_done_map = _compute_causal_timestamps(
        events,
        root=root,
        root_pid=root_pid,
    )

    return CommandObservation(
        attempt_id=attempt_id,
        cmd=cmd,
        cwd=cwd,
        root_pid=root_pid,
        read_paths=tuple(read_seen),
        write_paths=tuple(write_seen),
        renamed_paths=tuple(renames),
        unlinked_paths=tuple(unlink_seen),
        exec_paths=tuple(exec_seen),
        read_first_ns=tuple(read_first_map.items()),
        write_done_ns=tuple(write_done_map.items()),
        exit_code=exit_code,
        signal=sig,
        duration_ms=duration_ms,
        truncated=truncated,
        truncation_reason=truncation_reason,
        malformed_lines=malformed_lines,
        event_count=len(events),
        warnings=warnings,
    )


def load_command_observation(
    path: str | Path,
    *,
    workspace_root: str | Path | None = None,
    max_warnings: int = DEFAULT_MAX_WARNINGS,
) -> CommandObservation:
    """Parse a `pf-trace` JSONL file and return its aggregated `CommandObservation`."""
    parsed = parse_trace_file(path, max_warnings=max_warnings)
    return summarize_trace(parsed, workspace_root=workspace_root)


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


def _find_docker_exec_container_index(exec_prefix: Sequence[str]) -> int | None:
    """Return index of container argument in a `docker exec ... <cid>` prefix, or None."""
    if len(exec_prefix) < 3 or exec_prefix[1] != "exec":
        return None
    exe = os.path.basename(str(exec_prefix[0]))
    if exe != "docker":
        return None
    i = 2
    n = len(exec_prefix)
    while i < n:
        tok = str(exec_prefix[i])
        if tok == "--":
            return (i + 1) if (i + 1) < n else None
        if tok in _DOCKER_EXEC_VALUE_FLAGS:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        return i
    return None


def extract_docker_exec_token(exec_prefix: Sequence[str]) -> tuple[str, str, str | None, str] | None:
    """Extract `(docker_bin, container_id, user, token)` from a `docker exec` prefix if tokenized."""
    cid_idx = _find_docker_exec_container_index(exec_prefix)
    if cid_idx is None:
        return None
    docker_bin = str(exec_prefix[0])
    container_id = str(exec_prefix[cid_idx])
    user: str | None = None
    token: str | None = None
    prefix_eq = f"{PF_EXEC_TOKEN_ENV}="
    i = 2
    while i < cid_idx:
        tok = str(exec_prefix[i])
        if tok in ("-u", "--user") and i + 1 < cid_idx:
            user = str(exec_prefix[i + 1])
            i += 2
            continue
        if tok.startswith("--user="):
            user = tok.split("=", 1)[1]
            i += 1
            continue
        if tok in ("-e", "--env") and i + 1 < cid_idx:
            env_spec = str(exec_prefix[i + 1])
            if env_spec.startswith(prefix_eq):
                token = env_spec[len(prefix_eq) :]
            i += 2
            continue
        if tok.startswith("--env="):
            env_spec = tok.split("=", 1)[1]
            if env_spec.startswith(prefix_eq):
                token = env_spec[len(prefix_eq) :]
            i += 1
            continue
        if tok in _DOCKER_EXEC_VALUE_FLAGS:
            i += 2
            continue
        i += 1
    if not token:
        return None
    return docker_bin, container_id, user, token


def inject_docker_exec_token(
    exec_prefix: Sequence[str],
    token: str | None = None,
) -> tuple[list[str], str | None]:
    """Ensure a `docker exec` prefix carries `-e PF_EXEC_TOKEN=<token>` before `<container_id>`."""
    prefix_list = [str(part) for part in exec_prefix]
    existing = extract_docker_exec_token(prefix_list)
    if existing is not None:
        return prefix_list, existing[3]
    cid_idx = _find_docker_exec_container_index(prefix_list)
    if cid_idx is None:
        return prefix_list, None
    eff_token = token or uuid.uuid4().hex
    injected = [
        *prefix_list[:cid_idx],
        "-e",
        f"{PF_EXEC_TOKEN_ENV}={eff_token}",
        *prefix_list[cid_idx:],
    ]
    return injected, eff_token


def reap_container_exec_token(
    container_id: str,
    token: str,
    *,
    fsop_bin: str = CONTAINER_FSOP_BIN,
    user: str | None = None,
    docker_bin: str = "docker",
    timeout_sec: float = DEFAULT_REAP_TIMEOUT_SEC,
) -> bool:
    """Reap container processes matching `PF_EXEC_TOKEN=<token>` via static C11 `pf-fsop --reap-token`."""
    if not container_id or not token:
        return False
    argv: list[str] = [docker_bin, "exec"]
    if user is not None:
        argv.extend(["--user", user])
    argv.extend([container_id, fsop_bin, "--reap-token", token])
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode == 0
    return False


def run_observed_command(
    cmd: Sequence[str],
    *,
    host_trace_path: str | Path,
    container_trace_path: str | Path | None = None,
    trace_bin: str | Path = CONTAINER_TRACE_BIN,
    exec_prefix: Sequence[str] = (),
    attempt_id: str | None = None,
    budget: TimeoutBudget | None = None,
    cmd_label: str | None = None,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    stdin_bytes: bytes | None = None,
    workspace_root: str | Path | None = None,
    cancel_event: threading.Event | None = None,
    reap_fn: Callable[[], None] | None = None,
    fsop_bin: str = CONTAINER_FSOP_BIN,
) -> ObservedCommandResult:
    """Execute a command under `pf-trace` with unified two-layer timeout & cancellation.

    Works identically for local host execution (`exec_prefix=()`) and container
    execution (`exec_prefix=["docker", "exec", ...]` with `container_trace_path`
    mapped to `host_trace_path`).
    """
    effective_budget = budget if budget is not None else TimeoutBudget(command_timeout_sec=None)
    if cancel_event is not None and cancel_event.is_set():
        return ObservedCommandResult(
            returncode=143,
            stdout=b"",
            stderr=b"",
            observation=CommandObservation(attempt_id=attempt_id, cmd=cmd_label),
            events=(),
            host_timed_out=False,
            cancelled=True,
        )
    host_path = Path(host_trace_path)
    host_path.parent.mkdir(parents=True, exist_ok=True)
    inner_out = container_trace_path if container_trace_path is not None else host_path

    effective_exec_prefix, _exec_token = inject_docker_exec_token(exec_prefix)
    reaped = False

    def _trigger_reap() -> None:
        nonlocal reaped
        if reaped:
            return
        reaped = True
        if reap_fn is not None:
            with contextlib.suppress(Exception):
                reap_fn()
            return
        parsed_exec = extract_docker_exec_token(effective_exec_prefix)
        if parsed_exec is not None:
            d_bin, cid, exec_user, tok = parsed_exec
            reap_container_exec_token(
                cid,
                tok,
                fsop_bin=fsop_bin,
                user=exec_user,
                docker_bin=d_bin,
                timeout_sec=DEFAULT_REAP_TIMEOUT_SEC,
            )

    trace_argv = build_pf_trace_argv(
        cmd,
        trace_bin=trace_bin,
        out_path=inner_out,
        attempt_id=attempt_id,
        timeout_ms=effective_budget.command_timeout_ms,
        kill_grace_ms=effective_budget.kill_grace_ms,
        cmd_label=cmd_label,
    )
    full_argv = [*effective_exec_prefix, *trace_argv]

    proc_env = dict(env) if env is not None else None
    proc = subprocess.Popen(
        full_argv,
        cwd=os.fspath(cwd) if cwd is not None else None,
        env=proc_env,
        stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    out_thread = threading.Thread(target=_drain_stream, args=(proc.stdout, stdout_chunks), daemon=True)
    err_thread = threading.Thread(target=_drain_stream, args=(proc.stderr, stderr_chunks), daemon=True)
    out_thread.start()
    err_thread.start()

    if stdin_bytes is not None and proc.stdin is not None:
        try:
            proc.stdin.write(stdin_bytes)
            proc.stdin.flush()
        except BrokenPipeError:
            pass
        finally:
            with contextlib.suppress(OSError):
                proc.stdin.close()

    hard_timeout = effective_budget.host_hard_timeout_sec
    deadline = (time.monotonic() + hard_timeout) if hard_timeout is not None else None
    host_timed_out = False
    cancel_sent = False
    term_grace_s = (effective_budget.kill_grace_ms / 1000.0) + 3.0

    try:
        while proc.poll() is None:
            now = time.monotonic()
            if not cancel_sent and cancel_event is not None and cancel_event.is_set():
                cancel_sent = True
                try:
                    proc.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=term_grace_s)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    proc.wait()
                break
            if deadline is not None and now >= deadline:
                host_timed_out = True
                try:
                    proc.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=term_grace_s)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    proc.wait()
                break
            wait_step = 0.05
            if deadline is not None:
                wait_step = min(wait_step, max(0.005, deadline - now))
            try:
                proc.wait(timeout=wait_step)
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            proc.wait()
        _trigger_reap()
        raise
    finally:
        if cancel_sent or host_timed_out:
            _trigger_reap()
        out_thread.join(timeout=2.0)
        err_thread.join(timeout=2.0)

    returncode = proc.returncode if proc.returncode is not None else -1
    cancelled = cancel_sent or (cancel_event is not None and cancel_event.is_set())
    if host_path.exists():
        try:
            parsed = parse_trace_file(host_path)
        except OSError as exc:
            if cancelled:
                parsed = TraceParseResult(
                    events=(),
                    malformed_lines=0,
                    warnings=(f"trace read error during cancel: {exc}",),
                )
            else:
                raise
    else:
        parsed = TraceParseResult(events=(), malformed_lines=0, warnings=("trace file missing",))
    obs = summarize_trace(parsed, workspace_root=workspace_root)
    if (not reaped) and (cancelled or host_timed_out or (obs.truncated and obs.truncation_reason == "timeout")):
        _trigger_reap()

    return ObservedCommandResult(
        returncode=returncode,
        stdout=b"".join(stdout_chunks),
        stderr=b"".join(stderr_chunks),
        observation=obs,
        events=parsed.events,
        host_timed_out=host_timed_out,
        cancelled=cancelled,
    )
