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
import struct
import subprocess
import threading
import time
import uuid
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from pf_core.contracts import (
    CONTAINER_FSOP_BIN,
    CONTAINER_TRACE_BIN,
    PARTIAL_READ_OBSERVATION_KINDS,
    PF_EXEC_TOKEN_ENV,
    PF_TRACE_SCHEMA_VERSION,
    PF_TRACE_SUPPORTED_SCHEMA_VERSIONS,
    AccessMode,
    InputCompleteness,
    ReadEvidence,
    TraceEventFrame,
    TraceEventKind,
    normalize_relpath,
    validate_identifier,
)
from pf_core.policy import PolicyEngine
from pf_core.read_evidence import (
    RW_OPEN_MARKER,
    NormalizedTrace,
    normalize_read_evidence,
    unexplained_observations,
)
from pf_core.trace_stream import receive_stream

from .timing import mark

PF_TRACE_OUT_ENV = "PF_TRACE_OUT"
PF_TRACE_DIR_ENV = "PF_TRACE_DIR"

DEFAULT_COMMAND_TIMEOUT_SEC = 120.0
DEFAULT_KILL_GRACE_MS = 1000
DEFAULT_HOST_TIMEOUT_BUFFER_SEC = 15.0
DEFAULT_REAP_TIMEOUT_SEC = 3.0
DEFAULT_MAX_WARNINGS = 64
MAX_PF_TRACE_SKIP_PREFIXES = 32
PF_STDIO_MAGIC = b"PFSTDIO1"
_STDIO_FRAME_HEADER = struct.Struct("<IB3xQQqI")
PF_STDIO_MAX_FRAME_LEN = 512 * 1024

_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0o2000000)
_PSEUDO_FS_PREFIXES = ("/dev/", "/proc/", "/sys/")
_PSEUDO_FS_EXACT = frozenset({"/dev", "/proc", "/sys"})
_DEFAULT_POLICY: PolicyEngine | None = None


def _default_is_scratch(relpath: str) -> bool:
    global _DEFAULT_POLICY
    if _DEFAULT_POLICY is None:
        _DEFAULT_POLICY = PolicyEngine()
    return _DEFAULT_POLICY.is_untracked(relpath)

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
class ExecutionUnitSummary:
    """Per-`exec` execution unit with exact causal read closure and POSIX `(dev, ino)`-stitched stdio."""

    unit_id: int
    unit_seq: int | None = None
    exec_path: str = ""
    exec_realpath: str | None = None
    argv: tuple[str, ...] = ()
    cwd: str | None = None
    exit_code: int | None = None
    signal: int | None = None
    started_ns: int = 0
    ended_ns: int = 0
    is_terminal: bool = True
    causal_read_paths: tuple[str, ...] = ()
    stdio_stdout: str = ""
    stdio_stderr: str = ""
    stdio_combined: str = ""
    parent_unit_id: int | None = None
    replaces_unit_id: int | None = None
    written_paths: tuple[str, ...] = ()
    explicit_written_paths: tuple[str, ...] = ()
    # None denotes a legacy/manual summary. An observed empty set is authoritative.
    direct_read_paths: tuple[str, ...] | None = None
    subtree_read_paths: tuple[str, ...] | None = None
    # External absolute paths read (and not written) by this unit's subtree outside workspace_root.
    subtree_external_read_paths: tuple[str, ...] | None = None

    @property
    def effective_exit_code(self) -> int | None:
        """Return POSIX exit code (`exit_code` or `128 + signal` when killed by signal)."""
        if self.exit_code is not None:
            return self.exit_code
        if self.signal is not None:
            return 128 + self.signal
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "unit_seq": self.unit_seq,
            "exec_path": self.exec_path,
            "exec_realpath": self.exec_realpath,
            "argv": list(self.argv),
            "cwd": self.cwd,
            "exit_code": self.exit_code,
            "signal": self.signal,
            "effective_exit_code": self.effective_exit_code,
            "started_ns": self.started_ns,
            "ended_ns": self.ended_ns,
            "is_terminal": self.is_terminal,
            "causal_read_paths": list(self.causal_read_paths),
            "direct_read_paths": self.direct_read_paths,
            "subtree_read_paths": self.subtree_read_paths,
            "stdio_stdout": self.stdio_stdout,
            "stdio_stderr": self.stdio_stderr,
            "parent_unit_id": self.parent_unit_id,
            "replaces_unit_id": self.replaces_unit_id,
            "written_paths": list(self.written_paths),
            "explicit_written_paths": list(self.explicit_written_paths),
        }


def _materialize_artifact_causal_inputs(
    artifact_input_groups: tuple[tuple[str, tuple[str, ...]], ...],
    artifact_to_input_group: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Expand compact grouped causal inputs into per-artifact tuples on demand.

    Reuses the immutable group tuple directly whenever `artifact_path` is not a
    member of its own group, and slices out self-references only on overlap.
    """
    if not artifact_to_input_group:
        return ()
    groups_by_id: dict[str, tuple[str, ...]] = dict(artifact_input_groups)
    group_index_cache: dict[str, dict[str, int]] = {}
    out: list[tuple[str, tuple[str, ...]]] = []
    for art_path, gid in artifact_to_input_group:
        if not gid:
            out.append((art_path, ()))
            continue
        grp_tuple = groups_by_id.get(gid, ())
        if not grp_tuple:
            out.append((art_path, ()))
            continue
        idx_map = group_index_cache.get(gid)
        if idx_map is None:
            idx_map = {p: i for i, p in enumerate(grp_tuple)}
            group_index_cache[gid] = idx_map
        self_idx = idx_map.get(art_path)
        if self_idx is None:
            out.append((art_path, grp_tuple))
        else:
            out.append((art_path, grp_tuple[:self_idx] + grp_tuple[self_idx + 1 :]))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class InternalCausalInputEvidence:
    """Per-input cross-exec causal evidence for a workspace path mutated during the same command."""

    path: str
    read_ts_ns: int
    latest_prior_write_open_ns: int
    latest_prior_write_done_ns: int | None
    has_post_read_mutation: bool
    renamed_to_paths: tuple[str, ...] = ()
    status: str = "resolved"  # "resolved" | "ambiguous" | "excluded"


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
    artifact_causal_inputs: tuple[tuple[str, tuple[str, ...]], ...] = ()
    artifact_input_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    artifact_to_input_group: tuple[tuple[str, str], ...] = ()
    artifact_internal_evidence: tuple[tuple[str, tuple[InternalCausalInputEvidence, ...]], ...] = ()
    exec_units: tuple[ExecutionUnitSummary, ...] = ()
    has_stdio_capture: bool = False
    exit_code: int | None = None
    signal: int | None = None
    duration_ms: int | None = None
    truncated: bool = False
    truncation_reason: str | None = None
    malformed_lines: int = 0
    event_count: int = 0
    warnings: tuple[str, ...] = ()
    # How `read_paths` were established; manual observations without a v3 trace are legacy.
    read_evidence: ReadEvidence | None = ReadEvidence.LEGACY_OPEN
    # Workspace-relative paths without an exact read edge: (path, kind, first_ts_ns), where
    # kind is a `ReadObservationKind` (open / eof / error / map / unproven).
    read_observations: tuple[tuple[str, str, int], ...] = ()
    has_trace_stream: bool = False
    has_cmd_start: bool = False
    has_cmd_end: bool = False
    input_completeness: str | None = None

    def __getattribute__(self, name: str) -> Any:
        val = object.__getattribute__(self, name)
        if name == "artifact_causal_inputs" and not val:
            art_to_grp = object.__getattribute__(self, "artifact_to_input_group")
            if art_to_grp:
                materialized = _materialize_artifact_causal_inputs(
                    object.__getattribute__(self, "artifact_input_groups"),
                    art_to_grp,
                )
                object.__setattr__(self, "artifact_causal_inputs", materialized)
                return materialized
        return val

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

    @property
    def artifact_causal_inputs_map(self) -> dict[str, tuple[str, ...]]:
        """Return mapping of written/renamed target path -> exact causal input paths."""
        return dict(self.artifact_causal_inputs)

    @property
    def artifact_input_groups_map(self) -> dict[str, tuple[str, ...]]:
        """Return mapping of causal input group ID -> sorted raw closure input paths."""
        return dict(self.artifact_input_groups)

    @property
    def artifact_to_input_group_map(self) -> dict[str, str]:
        """Return mapping of written/renamed target path -> group ID ('' for empty)."""
        return dict(self.artifact_to_input_group)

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
            "artifact_causal_inputs": {k: list(v) for k, v in self.artifact_causal_inputs},
            "artifact_input_groups": {gid: list(paths) for gid, paths in self.artifact_input_groups},
            "artifact_to_input_group": dict(self.artifact_to_input_group),
            "exec_units": [u.to_dict() for u in self.exec_units],
            "has_stdio_capture": self.has_stdio_capture,
            "exit_code": self.exit_code,
            "signal": self.signal,
            "effective_exit_code": self.effective_exit_code,
            "duration_ms": self.duration_ms,
            "truncated": self.truncated,
            "truncation_reason": self.truncation_reason,
            "malformed_lines": self.malformed_lines,
            "event_count": self.event_count,
            "warnings": list(self.warnings),
            "read_evidence": str(self.read_evidence) if self.read_evidence is not None else None,
            "read_observations": [
                {"path": p, "kind": k, "first_ts_ns": ts} for p, k, ts in self.read_observations
            ],
            "has_trace_stream": self.has_trace_stream,
            "has_cmd_start": self.has_cmd_start,
            "has_cmd_end": self.has_cmd_end,
            "input_completeness": self.input_completeness,
        }


@dataclass(frozen=True, slots=True)
class StdioWriteFrame:
    """Single POSIX `(st_dev, st_ino)`-tagged stdout/stderr write frame from `pf-trace`."""

    unit_seq: int
    fd: int
    dev: int
    ino: int
    ts_ns: int
    data: bytes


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
    stdio_path: Path | None = None
    stdio_frames: tuple[StdioWriteFrame, ...] = ()


def derive_stdio_path(trace_path: str | Path) -> str:
    """Derive the sibling `.stdio` binary capture path for a `pf-trace` JSONL path."""
    text = os.fspath(trace_path)
    if text.endswith(".jsonl"):
        return text[:-6] + ".stdio"
    return text + ".stdio"


def parse_stdio_bytes(raw: bytes | bytearray | memoryview) -> tuple[StdioWriteFrame, ...]:
    """Decode binary `PFSTDIO1` frames, gracefully ignoring an incomplete tail frame."""
    view = memoryview(raw)
    total = len(view)
    if total == 0:
        return ()
    magic_len = len(PF_STDIO_MAGIC)
    if total < magic_len:
        if PF_STDIO_MAGIC.startswith(bytes(view)):
            return ()
        raise ValueError("invalid pf-trace stdio magic header")
    if bytes(view[:magic_len]) != PF_STDIO_MAGIC:
        raise ValueError("invalid pf-trace stdio magic header")

    frames: list[StdioWriteFrame] = []
    hdr_size = _STDIO_FRAME_HEADER.size
    offset = magic_len
    while offset + hdr_size <= total:
        unit_seq, fd, dev, ino, ts_ns, payload_len = _STDIO_FRAME_HEADER.unpack_from(view, offset)
        if fd not in (1, 2) or payload_len > PF_STDIO_MAX_FRAME_LEN:
            break
        payload_start = offset + hdr_size
        payload_end = payload_start + payload_len
        if payload_end > total:
            break
        frames.append(
            StdioWriteFrame(
                unit_seq=unit_seq,
                fd=fd,
                dev=dev,
                ino=ino,
                ts_ns=ts_ns,
                data=bytes(view[payload_start:payload_end]),
            )
        )
        offset = payload_end
    return tuple(frames)


def read_stdio_frames(path: str | Path) -> tuple[StdioWriteFrame, ...]:
    """Read and decode `pf-trace` binary `.stdio` frames (safe for live/in-progress files)."""
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return ()
    return parse_stdio_bytes(raw)


def normalize_skip_prefixes(skip_prefixes: Sequence[str | Path] | None) -> tuple[str, ...]:
    """Validate, normalize, and deduplicate absolute POSIX `--skip-prefix` directories."""
    if skip_prefixes is None:
        return ()
    if isinstance(skip_prefixes, (str, bytes, os.PathLike)):
        raise TypeError("skip_prefixes must be a sequence of path strings, not a single path")
    seen: dict[str, None] = {}
    for raw in skip_prefixes:
        if isinstance(raw, bytes):
            raise TypeError(f"skip_prefix must be str or Path, not bytes: {raw!r}")
        text = os.fspath(raw)
        if not isinstance(text, str):
            raise TypeError(f"skip_prefix must be str or Path, got {type(text).__name__}")
        if not text or "\x00" in text or not text.startswith("/"):
            raise ValueError(f"skip_prefix must be an absolute POSIX path: {raw!r}")
        norm = posixpath.normpath(text)
        if norm.startswith("//"):
            norm = posixpath.normpath("/" + norm.lstrip("/"))
        seen.setdefault(norm, None)
    result = tuple(seen)
    if len(result) > MAX_PF_TRACE_SKIP_PREFIXES:
        raise ValueError(
            f"at most {MAX_PF_TRACE_SKIP_PREFIXES} skip prefixes are supported, got {len(result)}"
        )
    return result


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
    skip_prefixes: Sequence[str | Path] = (),
    stdio_out_path: str | Path | None = None,
    workspace_root: str | Path | None = None,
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
    for prefix in normalize_skip_prefixes(skip_prefixes):
        argv.extend(["--skip-prefix", prefix])
    if stdio_out_path is not None:
        stdio_text = os.fspath(stdio_out_path)
        if not stdio_text or "\x00" in stdio_text:
            raise ValueError(f"stdio_out_path must be a non-empty path without NUL: {stdio_out_path!r}")
        argv.extend(["--stdio-out", stdio_text])
    if workspace_root is not None:
        ws_text = os.fspath(workspace_root)
        if not ws_text or "\x00" in ws_text or not ws_text.startswith("/"):
            raise ValueError(f"workspace_root must be an absolute POSIX path: {workspace_root!r}")
        ws_norm = posixpath.normpath(ws_text)
        if ws_norm.startswith("//"):
            ws_norm = posixpath.normpath("/" + ws_norm.lstrip("/"))
        argv.extend(["--workspace-root", ws_norm])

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

        if frame.schema_version not in PF_TRACE_SUPPORTED_SCHEMA_VERSIONS:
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


def _scope_cwd(raw_cwd: str | None, root: PurePosixPath | None) -> str | None:
    """Normalize an exec `cwd`, converting paths inside `root` to workspace-relative form."""
    if not raw_cwd:
        return None
    norm = posixpath.normpath(raw_cwd)
    if root is None or not norm.startswith("/"):
        return norm
    candidate = PurePosixPath(norm)
    if candidate == root:
        return "."
    if candidate.is_relative_to(root):
        return normalize_relpath(candidate.relative_to(root).as_posix())
    return norm


def _make_scoped_path_lookup(
    root: PurePosixPath | None,
    cache: dict[str, str | None] | None = None,
) -> Callable[[str], str | None]:
    scoped_cache = cache if cache is not None else {}
    root_str = root.as_posix() if root is not None else None
    root_prefix = ("/" if root_str == "/" else root_str + "/") if root_str is not None else None
    prefix_len = len(root_prefix) if root_prefix is not None else 0

    def _lookup(path: str) -> str | None:
        if path in scoped_cache:
            return scoped_cache[path]
        if root is None:
            res: str | None = posixpath.normpath(path)
        else:
            assert root_prefix is not None
            norm = posixpath.normpath(path)
            if not norm.startswith("/"):
                res = None
            elif not norm.startswith("//") and "\x00" not in norm:
                if norm.startswith(root_prefix):
                    rel = norm[prefix_len:]
                    res = rel if rel and rel not in (".", "..") else None
                else:
                    res = None
            else:
                res = _scope_path(path, root)
        scoped_cache[path] = res
        return res

    return _lookup


def _compute_causal_timestamps(
    events: Sequence[TraceEventFrame],
    *,
    root: PurePosixPath | None,
    root_pid: int | None,
    scope_cache: dict[str, str | None] | None = None,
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
            TraceEventKind.PROC_EXIT,
            TraceEventKind.PIPE,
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
    # v4: a reader has consumed all contributing bytes by its own exit.
    # Other processes staying alive cannot extend this write's timestamp.
    legacy = not any(ev.schema_version == PF_TRACE_SCHEMA_VERSION for ev in events)
    sorted_jobs = sorted(job_spans.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0])) if legacy else []
    job_comp_end = {} if legacy else {jr: span[1] for jr, span in job_spans.items()}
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
    scope_path = _make_scoped_path_lookup(root, scope_cache)

    for ev in events:
        if ev.kind == TraceEventKind.OPEN:
            assert ev.path is not None
            scoped = scope_path(ev.path)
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
            dst_scoped = scope_path(ev.dst_path)
            if dst_scoped is not None:
                done_ts = _write_completion_ts(ev.pid, ev.ts_ns)
                prev_w = write_done_ns.get(dst_scoped)
                if prev_w is None or done_ts > prev_w:
                    write_done_ns[dst_scoped] = done_ts
        elif ev.kind == TraceEventKind.EXEC:
            assert ev.path is not None
            scoped = scope_path(ev.path)
            if scoped is not None:
                prev_r = read_first_ns.get(scoped)
                if prev_r is None or ev.ts_ns < prev_r:
                    read_first_ns[scoped] = ev.ts_ns

    return read_first_ns, write_done_ns


def _is_dataflow_eligible(
    raw_abs_path: str,
    scoped: str | None,
    is_scratch_fn: Callable[[str], bool],
) -> bool:
    """Return True iff `raw_abs_path` may propagate intra-command file dataflow.

    Strictly filters out pseudo-filesystems (`/dev/*`, `/proc/*`, `/sys/*`) and
    `Tier.SCRATCH` paths (such as `__pycache__/*.pyc`) to prevent graph collapse.
    """
    norm = posixpath.normpath(raw_abs_path)
    if norm in _PSEUDO_FS_EXACT or norm.startswith(_PSEUDO_FS_PREFIXES):
        return False
    if scoped is not None:
        return not is_scratch_fn(scoped)
    return not ("/__pycache__/" in norm or norm.endswith((".pyc", ".pyo")))


def _compute_exact_causal_graph(
    events: Sequence[TraceEventFrame],
    *,
    root: PurePosixPath | None,
    is_scratch: Callable[[str], bool] | None = None,
    is_shared: Callable[[str], bool] | None = None,
    write_mtime_ns: Mapping[str, int] | None = None,
    stdio_frames: Sequence[StdioWriteFrame] | None = None,
    scope_cache: dict[str, str | None] | None = None,
    evidence: list[str] | None = None,
    reference: bool = False,
    graph_stats: dict[str, int] | None = None,
    uncertain_artifacts: set[str] | None = None,
) -> tuple[
    tuple[tuple[str, tuple[str, ...]], ...],
    tuple[tuple[str, str], ...],
    tuple[ExecutionUnitSummary, ...],
    tuple[tuple[str, tuple[InternalCausalInputEvidence, ...]], ...],
]:
    """Reconstruct exact OS-level per-artifact causal inputs and per-exec execution units.

    Implements four strict POSIX causality rules plus execution-unit lineage & stdio stitching:
    1. Address-space equivalence groups with `execve` as a strict memory barrier:
       - Pass 0 builds `tid_to_tgid` across all frames (including `proc_exit`) so forks
         from worker threads that never opened workspace files attach to the owning tgid unit.
       - Threads sharing `tgid` (`CLONE_THREAD`) share one execution unit.
       - Forked children that have not called `execve` inherit reads from their
         ancestor chain (and a writing parent inherits reads from its non-exec
         worker children, e.g. `multiprocessing.Pool`) bounded by happens-before.
       - Cross-`execve` spawns start a fresh execution unit, strictly cutting
         parent pre-`execve` memory-read inheritance; same-PID `execve` replacements
         (shebangs, tail-calls) become siblings with `is_terminal=False` on the replaced unit.
    2. Cross-`execve` non-`O_CLOEXEC` redirection inheritance:
       - Descriptors opened by the same `pid` before `execve` without `O_CLOEXEC`
         (bash, pipelines, tail-call `sh -c`, chained `env`) bind to the post-`execve`
         unit.
       - Pending non-`O_CLOEXEC` redirections opened by a parent shell immediately
         before spawning a direct `exec` child (Debian `dash`, BusyBox `ash`) bind
         to that child unit.
    3. Same-parent concurrent pipeline connectivity:
       - Multiple `exec` sibling jobs of the same parent merge ONLY when their
         `[first_ns, exit_ns]` intervals strictly overlap (`first_a < exit_b` and
         `first_b < exit_a`), using exact `spawn_ns` and `proc_exit` endpoints.
         Sequential sibling jobs remain strictly isolated.
    4. Filtered intra-command file dataflow transitive closure:
       - Regular files written/renamed by an earlier job (including `/tmp/a.o`,
         generated `gen.c`, atomic `.tmp -> rename`) propagate causal inputs to
         fixed point, resetting on `O_TRUNC` / `rename` overwrites while strictly
         excluding `/dev/*`, `/proc/*`, `/sys/*`, and `Tier.SCRATCH`.
    5. Per-execution-unit read closure & POSIX `(dev, ino)` stdio stitching:
       - Emits ordered `ExecutionUnitSummary` objects with exact workspace read closure
         over `{U} ∪ descendants(U)` plus transitive Rule 4 file producer inputs, and
         stitches `.stdio` frames matching `U`'s stdout/stderr `(dev, ino)` strictly.
    """
    if not events:
        return (), (), (), ()

    base_is_scratch = is_scratch if is_scratch is not None else _default_is_scratch
    if is_shared is not None:
        def is_scratch_fn(p: str) -> bool:
            return bool(is_shared(p) or base_is_scratch(p))
    else:
        is_scratch_fn = base_is_scratch
    scope_path = _make_scoped_path_lookup(root, scope_cache)
    norm_cache: dict[str, str] = {}
    elig_cache: dict[str, bool] = {}

    def _norm_path(raw_path: str) -> str:
        res = norm_cache.get(raw_path)
        if res is None:
            res = posixpath.normpath(raw_path)
            norm_cache[raw_path] = res
        return res

    def _is_eligible_cached(raw_norm: str, scoped: str | None) -> bool:
        res = elig_cache.get(raw_norm)
        if res is None:
            res = _is_dataflow_eligible(raw_norm, scoped, is_scratch_fn)
            elig_cache[raw_norm] = res
        return res

    ordered = [ev for _, ev in sorted(enumerate(events), key=lambda pair: (pair[1].ts_ns, pair[0]))]

    # Pass 0: Build complete tid -> tgid map across ALL frames (including `proc_exit`) so
    # children forked by worker threads that never touched workspace files attach cleanly.
    tid_to_tgid: dict[int, int] = {}
    for ev in ordered:
        if ev.tgid is not None and ev.tgid > 0:
            tid_to_tgid[ev.pid] = ev.tgid

    next_uid = 1
    pid_unit: dict[int, int] = {}
    tgid_unit: dict[int, int] = {}
    pid_ppid: dict[int, int] = {}
    unit_is_exec: set[int] = set()
    exec_unit_order: list[int] = []
    replaced_by_unit: dict[int, int] = {}
    replaces_unit: dict[int, int] = {}
    unit_has_syscall: set[int] = set()
    unit_parent_unit: dict[int, int | None] = {}
    unit_no_exec_parent: dict[int, int] = {}
    unit_no_exec_children: dict[int, list[int]] = {}
    unit_exec_children: dict[int, list[int]] = {}
    unit_members: dict[int, set[int]] = {}
    unit_first_ns: dict[int, int] = {}
    unit_last_ns: dict[int, int] = {}
    unit_exit_ns: dict[int, int] = {}
    unit_has_explicit_exit: set[int] = set()

    unit_exec_path: dict[int, str] = {}
    unit_exec_realpath: dict[int, str | None] = {}
    unit_argv: dict[int, tuple[str, ...]] = {}
    unit_cwd: dict[int, str | None] = {}
    unit_seq_by_unit: dict[int, int | None] = {}
    unit_seq_to_unit: dict[int, int] = {}
    unit_leader_pid: dict[int, int] = {}
    unit_leader_exit_ns: dict[int, int] = {}
    unit_exit_code: dict[int, int | None] = {}
    unit_signal: dict[int, int | None] = {}
    unit_fallback_exit_code: dict[int, int | None] = {}
    unit_fallback_signal: dict[int, int | None] = {}

    resolved_unit: dict[int, int] = {}
    extra_read_bindings: dict[int, list[int]] = {}
    pre_exec_non_cloexec_by_pid: dict[int, list[int]] = {}
    pending_parent_non_cloexec: dict[int, list[int]] = {}

    def _alloc_unit(ts_ns: int) -> int:
        nonlocal next_uid
        u = next_uid
        next_uid += 1
        unit_first_ns[u] = ts_ns
        unit_last_ns[u] = ts_ns
        unit_members[u] = set()
        return u

    def _touch_unit(u: int, ts_ns: int) -> None:
        if ts_ns < unit_first_ns[u]:
            unit_first_ns[u] = ts_ns
        if ts_ns > unit_last_ns[u]:
            unit_last_ns[u] = ts_ns

    def _resolve_parent_unit(ppid: int | None) -> int | None:
        if ppid is None:
            return None
        pu = pid_unit.get(ppid)
        if pu is not None:
            return pu
        parent_tgid = tid_to_tgid.get(ppid)
        if parent_tgid is not None:
            return tgid_unit.get(parent_tgid)
        return None

    def _ensure_pid_unit(
        pid: int,
        ppid: int | None,
        tgid: int | None,
        ts_ns: int,
        *,
        is_syscall: bool,
    ) -> int:
        if ppid is not None and ppid != pid:
            pid_ppid.setdefault(pid, ppid)
        eff_tgid = tgid if (tgid is not None and tgid > 0) else tid_to_tgid.get(pid, pid)
        existing = pid_unit.get(pid)
        if existing is not None:
            _touch_unit(existing, ts_ns)
            if is_syscall:
                unit_has_syscall.add(existing)
            return existing

        if eff_tgid != pid:
            # Same-process thread (`CLONE_THREAD`): share thread-group execution unit.
            if eff_tgid in tgid_unit:
                u = tgid_unit[eff_tgid]
            elif (pu := _resolve_parent_unit(ppid)) is not None:
                u = pu
                tgid_unit[eff_tgid] = u
            else:
                u = _alloc_unit(ts_ns)
                tgid_unit[eff_tgid] = u
            pid_unit[pid] = u
            unit_members[u].add(pid)
            _touch_unit(u, ts_ns)
            if is_syscall:
                unit_has_syscall.add(u)
            return u

        # Root process or forked child prior to any `execve`.
        u = _alloc_unit(ts_ns)
        pid_unit[pid] = u
        tgid_unit[eff_tgid] = u
        unit_members[u].add(pid)
        eff_ppid = ppid if (ppid is not None and ppid != pid) else pid_ppid.get(pid)
        pu = _resolve_parent_unit(eff_ppid)
        if pu is not None:
            unit_parent_unit[u] = pu
            unit_no_exec_parent[u] = pu
            unit_no_exec_children.setdefault(pu, []).append(u)
        else:
            unit_parent_unit[u] = None
        if is_syscall:
            unit_has_syscall.add(u)
        return u

    # Lazy lookahead index for post-exec reads, built ONLY when a pre-exec write open
    # needs disambiguation between shell builtins and inherited child redirections.
    pid_epoch_reads: dict[tuple[int, int], set[str]] | None = None
    exec_epoch_by_eidx: dict[int, int] | None = None

    def _get_post_exec_reads(exec_pid: int, exec_eidx: int) -> set[str]:
        nonlocal pid_epoch_reads, exec_epoch_by_eidx
        if pid_epoch_reads is None:
            pid_epoch_reads = {}
            exec_epoch_by_eidx = {}
            cur_epoch: dict[int, int] = {}
            for idx2, ev2 in enumerate(ordered):
                if ev2.kind == TraceEventKind.EXEC:
                    ep = cur_epoch.get(ev2.pid, 0) + 1
                    cur_epoch[ev2.pid] = ep
                    exec_epoch_by_eidx[idx2] = ep
                elif (
                    ev2.kind == TraceEventKind.OPEN
                    and ev2.path is not None
                    and ev2.mode in (AccessMode.READ, AccessMode.EXEC)
                ):
                    ep = cur_epoch.get(ev2.pid, 0)
                    if ep > 0:
                        pid_epoch_reads.setdefault((ev2.pid, ep), set()).add(_norm_path(ev2.path))
        assert exec_epoch_by_eidx is not None
        ep = exec_epoch_by_eidx.get(exec_eidx, 0)
        return pid_epoch_reads.get((exec_pid, ep), set())

    # Pass 1: Assign execution units and bind cross-`execve` non-`O_CLOEXEC` descriptors.
    for eidx, ev in enumerate(ordered):
        if ev.kind == TraceEventKind.CMD_START:
            _ensure_pid_unit(ev.pid, ev.ppid, ev.tgid, ev.ts_ns, is_syscall=False)
        elif ev.kind == TraceEventKind.OPEN:
            u = _ensure_pid_unit(ev.pid, ev.ppid, ev.tgid, ev.ts_ns, is_syscall=True)
            resolved_unit[eidx] = u
            is_cloexec = bool(ev.flags is not None and (ev.flags & _O_CLOEXEC))
            if not is_cloexec:
                pre_exec_non_cloexec_by_pid.setdefault(ev.pid, []).append(eidx)
                pending_parent_non_cloexec.setdefault(ev.pid, []).append(eidx)
        elif ev.kind in (TraceEventKind.RENAME, TraceEventKind.UNLINK, TraceEventKind.PIPE):
            u = _ensure_pid_unit(ev.pid, ev.ppid, ev.tgid, ev.ts_ns, is_syscall=True)
            resolved_unit[eidx] = u
        elif ev.kind == TraceEventKind.EXEC:
            pid = ev.pid
            ppid = ev.ppid if (ev.ppid is not None and ev.ppid != pid) else pid_ppid.get(pid)
            if ppid is not None and ppid != pid:
                pid_ppid[pid] = ppid
            prev_u = pid_unit.get(pid)
            resolved_pu = _resolve_parent_unit(ppid)
            if prev_u is not None and prev_u in unit_is_exec:
                # Same-PID exec replacement (shebang `#!/usr/bin/env node` -> `node`, bash tail-call):
                # `prev_u` and `new_u` are siblings under `ppid`'s unit, NOT parent/child.
                parent_u: int | None = (
                    resolved_pu if resolved_pu is not None else unit_parent_unit.get(prev_u)
                )
            elif resolved_pu is not None:
                parent_u = resolved_pu
            elif prev_u is not None:
                parent_u = prev_u
            else:
                parent_u = None

            start_ts = ev.ts_ns
            raw_spawn = ev.extra.get("spawn_ns")
            if isinstance(raw_spawn, int) and 0 < raw_spawn < start_ts:
                start_ts = raw_spawn

            new_u = _alloc_unit(start_ts)
            _touch_unit(new_u, ev.ts_ns)
            unit_is_exec.add(new_u)
            exec_unit_order.append(new_u)
            unit_has_syscall.add(new_u)
            if prev_u is not None and prev_u in unit_is_exec:
                replaced_by_unit[prev_u] = new_u
                replaces_unit[new_u] = prev_u
                prev_ex = unit_exit_ns.get(prev_u)
                if prev_ex is None or ev.ts_ns > prev_ex:
                    unit_exit_ns[prev_u] = ev.ts_ns
                unit_has_explicit_exit.add(prev_u)

            unit_exec_path[new_u] = posixpath.normpath(ev.path) if ev.path else ""
            raw_exe_realpath = ev.extra.get("exe_realpath")
            if isinstance(raw_exe_realpath, str) and raw_exe_realpath:
                unit_exec_realpath[new_u] = posixpath.normpath(raw_exe_realpath)
            else:
                unit_exec_realpath[new_u] = None
            raw_argv = ev.extra.get("argv")
            if isinstance(raw_argv, (list, tuple)):
                unit_argv[new_u] = tuple(str(item) for item in raw_argv)
            else:
                unit_argv[new_u] = ()
            unit_cwd[new_u] = _scope_cwd(ev.cwd, root)
            raw_seq = ev.extra.get("unit_seq")
            if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) and raw_seq > 0:
                unit_seq_by_unit[new_u] = raw_seq
                unit_seq_to_unit[raw_seq] = new_u
            else:
                unit_seq_by_unit[new_u] = None
            eff_tgid = ev.tgid if (ev.tgid is not None and ev.tgid > 0) else pid
            unit_leader_pid[new_u] = eff_tgid

            unit_parent_unit[new_u] = parent_u
            if parent_u is not None:
                unit_exec_children.setdefault(parent_u, []).append(new_u)

            # Detach single-pid pre-exec wrapper from parent's no-exec children list.
            if prev_u is not None and prev_u not in unit_is_exec and len(unit_members.get(prev_u, ())) <= 1:
                old_np = unit_no_exec_parent.get(prev_u)
                if old_np is not None:
                    kids = unit_no_exec_children.get(old_np)
                    if kids and prev_u in kids:
                        kids.remove(prev_u)

            pid_unit[pid] = new_u
            tgid_unit[eff_tgid] = new_u
            unit_members[new_u].add(pid)
            resolved_unit[eidx] = new_u

            # Source B1: Same-pid non-O_CLOEXEC opens before execve (bash, pipelines, env, tail-call).
            # Keep completed prior shell-builtin writes on `prev_u` instead of reassigning them to `new_u`.
            same_opens = pre_exec_non_cloexec_by_pid.get(pid, [])
            kept_same: list[int] = []
            child_has_own_write = False
            if same_opens:
                is_replaced_exec = prev_u is not None and prev_u in unit_is_exec
                post_reads_b1: set[str] | None = None
                same_read_max_pos: dict[str, int] = {}
                if is_replaced_exec:
                    for pos_s, oeidx in enumerate(same_opens):
                        oev = ordered[oeidx]
                        if oev.path is not None and oev.mode in (AccessMode.READ, AccessMode.EXEC):
                            same_read_max_pos[_norm_path(oev.path)] = pos_s
                for pos_s, oeidx in enumerate(same_opens):
                    oev = ordered[oeidx]
                    should_transfer = True
                    if (
                        is_replaced_exec
                        and oev.path is not None
                        and oev.mode in (AccessMode.WRITE, AccessMode.TRUNCATE)
                        and oev.extra.get(RW_OPEN_MARKER) is not True
                    ):
                        raw_o = _norm_path(oev.path)
                        scoped_o = scope_path(oev.path)
                        if (
                            write_mtime_ns is not None
                            and scoped_o is not None
                            and scoped_o in write_mtime_ns
                            and oev.ts_ns < int(write_mtime_ns[scoped_o]) < ev.ts_ns
                        ) or same_read_max_pos.get(raw_o, -1) > pos_s:
                            should_transfer = False
                        else:
                            if post_reads_b1 is None:
                                post_reads_b1 = _get_post_exec_reads(pid, eidx)
                            if raw_o in post_reads_b1:
                                should_transfer = False
                    if should_transfer:
                        resolved_unit[oeidx] = new_u
                        _touch_unit(new_u, oev.ts_ns)
                        kept_same.append(oeidx)
                        if oev.mode in (AccessMode.WRITE, AccessMode.TRUNCATE, AccessMode.READ_WRITE):
                            child_has_own_write = True
            pre_exec_non_cloexec_by_pid[pid] = kept_same
            pending_parent_non_cloexec[pid] = []

            # Source B2: Parent-pid pending non-O_CLOEXEC redirections (dash / BusyBox ash).
            # Keep completed prior parent-shell builtin writes on the parent unit.
            if ppid is not None and pending_parent_non_cloexec.get(ppid):
                parent_opens = pending_parent_non_cloexec.pop(ppid)
                parent_pre = pre_exec_non_cloexec_by_pid.get(ppid)
                if parent_pre:
                    moved_set = set(parent_opens)
                    pre_exec_non_cloexec_by_pid[ppid] = [idx for idx in parent_pre if idx not in moved_set]
                post_reads_b2: set[str] | None = None
                parent_read_max_pos: dict[str, int] = {}
                for pos_p, oeidx in enumerate(parent_opens):
                    oev = ordered[oeidx]
                    if oev.path is not None and oev.mode in (AccessMode.READ, AccessMode.EXEC):
                        parent_read_max_pos[_norm_path(oev.path)] = pos_p
                child_same_read_raws = {
                    _norm_path(ordered[oeidx].path)
                    for oeidx in kept_same
                    if ordered[oeidx].path is not None
                    and ordered[oeidx].mode in (AccessMode.READ, AccessMode.EXEC)
                }
                for pos_p, oeidx in enumerate(parent_opens):
                    oev = ordered[oeidx]
                    if oev.mode in (AccessMode.WRITE, AccessMode.TRUNCATE, AccessMode.READ_WRITE):
                        should_transfer = True
                        if (
                            oev.path is not None
                            and oev.mode in (AccessMode.WRITE, AccessMode.TRUNCATE)
                            and oev.extra.get(RW_OPEN_MARKER) is not True
                        ):
                            raw_o = _norm_path(oev.path)
                            scoped_o = scope_path(oev.path)
                            if (
                                child_has_own_write
                                or (
                                    write_mtime_ns is not None
                                    and scoped_o is not None
                                    and scoped_o in write_mtime_ns
                                    and oev.ts_ns < int(write_mtime_ns[scoped_o]) < ev.ts_ns
                                )
                                or parent_read_max_pos.get(raw_o, -1) > pos_p
                                or raw_o in child_same_read_raws
                            ):
                                should_transfer = False
                            else:
                                if post_reads_b2 is None:
                                    post_reads_b2 = _get_post_exec_reads(pid, eidx)
                                if raw_o in post_reads_b2:
                                    should_transfer = False
                        if should_transfer:
                            resolved_unit[oeidx] = new_u
                            _touch_unit(new_u, oev.ts_ns)
                    if oev.mode in (AccessMode.READ, AccessMode.READ_WRITE):
                        extra_read_bindings.setdefault(new_u, []).append(oeidx)
        elif ev.kind == TraceEventKind.PROC_EXIT:
            u = pid_unit.get(ev.pid)
            if u is None:
                u = _ensure_pid_unit(ev.pid, ev.ppid, ev.tgid, ev.ts_ns, is_syscall=False)
            _touch_unit(u, ev.ts_ns)
            prev_ex = unit_exit_ns.get(u)
            if prev_ex is None or ev.ts_ns > prev_ex:
                unit_exit_ns[u] = ev.ts_ns
            unit_has_explicit_exit.add(u)
            eff_tgid = ev.tgid if (ev.tgid is not None and ev.tgid > 0) else tid_to_tgid.get(ev.pid, ev.pid)
            is_leader = (ev.pid == eff_tgid) or (unit_leader_pid.get(u) == ev.pid)
            if is_leader:
                unit_leader_exit_ns[u] = ev.ts_ns
                if ev.exit_code is not None:
                    unit_exit_code[u] = ev.exit_code
                if ev.signal is not None:
                    unit_signal[u] = ev.signal
            else:
                if ev.exit_code is not None:
                    unit_fallback_exit_code[u] = ev.exit_code
                if ev.signal is not None:
                    unit_fallback_signal[u] = ev.signal

    # Finalize lifecycle right endpoints; only apply FUSE mtime fallback when `proc_exit` is absent.
    for u, last_ts in unit_last_ns.items():
        if u not in unit_exit_ns:
            unit_exit_ns[u] = last_ts

    if write_mtime_ns:
        for eidx, u in resolved_unit.items():
            if u in unit_has_explicit_exit:
                continue
            ev = ordered[eidx]
            target_raw: str | None = None
            if ev.kind == TraceEventKind.OPEN and ev.mode in (
                AccessMode.WRITE,
                AccessMode.TRUNCATE,
                AccessMode.READ_WRITE,
            ):
                target_raw = ev.path
            elif ev.kind == TraceEventKind.RENAME:
                target_raw = ev.dst_path
            if target_raw:
                scoped_w = scope_path(target_raw)
                if scoped_w is not None and scoped_w in write_mtime_ns:
                    mt = int(write_mtime_ns[scoped_w])
                    if mt > unit_exit_ns[u]:
                        unit_exit_ns[u] = mt

    # Only historical streams use the legacy inferred graph, never v4.
    legacy = not any(ev.schema_version == PF_TRACE_SCHEMA_VERSION for ev in ordered)
    # Pass 2: Same-parent concurrent pipeline connectivity (strict interval overlap).
    pipeline_peers: dict[int, frozenset[int]] = {}
    for siblings in unit_exec_children.values() if legacy else ():
        if len(siblings) < 2:
            continue
        sorted_sibs = sorted(siblings, key=lambda u: (unit_first_ns[u], unit_exit_ns[u], u))
        comp: list[int] = []
        comp_max_end = -1
        for u in sorted_sibs:
            s = unit_first_ns[u]
            e = unit_exit_ns[u]
            if not comp:
                comp = [u]
                comp_max_end = e
            elif s < comp_max_end:
                comp.append(u)
                if e > comp_max_end:
                    comp_max_end = e
            else:
                if len(comp) >= 2:
                    frozen = frozenset(comp)
                    for m in comp:
                        pipeline_peers[m] = frozen
                comp = [u]
                comp_max_end = e
        if len(comp) >= 2:
            frozen = frozenset(comp)
            for m in comp:
                pipeline_peers[m] = frozen

    if pipeline_peers and evidence is not None:
        evidence.append("legacy_pipeline_inference")

    # Map every unit to its direct children (both exec and non-exec) for pipeline-stage subshells.
    all_children: dict[int, list[int]] = {}
    for u, pu in unit_parent_unit.items():
        if pu is not None:
            all_children.setdefault(pu, []).append(u)

    desc_cache: dict[int, tuple[int, ...]] = {}

    def _descendants_of(root_u: int) -> tuple[int, ...]:
        cached = desc_cache.get(root_u)
        if cached is not None:
            return cached
        out: list[int] = []
        stack = list(all_children.get(root_u, ()))
        seen: set[int] = {root_u}
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            out.append(cur)
            stack.extend(all_children.get(cur, ()))
        res = tuple(out)
        desc_cache[root_u] = res
        return res

    # Pass 3: Build per-unit read lists and filtered intra-command file write timelines.
    # unit_reads[u]: list of (raw_norm, scoped_or_None, ts_ns, eidx)
    unit_reads: dict[int, list[tuple[str, str | None, int, int]]] = {}
    unit_writes: dict[int, set[str]] = {}
    unit_explicit_writes: dict[int, set[str]] = {}
    unit_external_reads: dict[int, set[str]] = {}
    unit_external_writes: dict[int, set[str]] = {}
    # file_write_log[raw_norm]: list of (ts_ns, eidx, unit_id, is_overwrite, is_rename, raw_src_or_None)
    file_write_log: dict[str, list[tuple[int, int, int, bool, bool, str | None]]] = {}
    file_write_eidxs: dict[str, list[int]] = {}
    # target_write_log[scoped_dst]: list of (ts_ns, eidx, unit_id, is_overwrite, is_rename, raw_src_elig, scoped_src)
    target_write_log: dict[str, list[tuple[int, int, int, bool, bool, str | None, str | None]]] = {}
    # path_muts[scoped]: list of (kind, open_ts_ns, eidx, unit_id, is_overwrite, dst_scoped_or_None)
    path_muts: dict[str, list[tuple[str, int, int, int, bool, str | None]]] = {}

    for eidx, ev in enumerate(ordered):
        u = resolved_unit.get(eidx)
        if u is None:
            continue
        if ev.kind == TraceEventKind.OPEN:
            assert ev.path is not None
            raw = _norm_path(ev.path)
            scoped = scope_path(ev.path)
            if scoped is not None and is_shared is not None and is_shared(scoped):
                continue
            if ev.mode in (AccessMode.READ, AccessMode.READ_WRITE, AccessMode.EXEC):
                unit_reads.setdefault(u, []).append((raw, scoped, ev.ts_ns, eidx))
                if (
                    root is not None
                    and scoped is None
                    and raw.startswith("/")
                    and raw not in _PSEUDO_FS_EXACT
                    and not raw.startswith(_PSEUDO_FS_PREFIXES)
                ):
                    unit_external_reads.setdefault(u, set()).add(raw)
            if ev.mode in (AccessMode.WRITE, AccessMode.TRUNCATE, AccessMode.READ_WRITE):
                is_ow = ev.mode == AccessMode.TRUNCATE
                if _is_eligible_cached(raw, scoped):
                    file_write_log.setdefault(raw, []).append((ev.ts_ns, eidx, u, is_ow, False, None))
                    file_write_eidxs.setdefault(raw, []).append(eidx)
                if scoped is None and root is not None and raw.startswith("/"):
                    unit_external_writes.setdefault(u, set()).add(raw)
                if scoped is not None:
                    target_write_log.setdefault(scoped, []).append((ev.ts_ns, eidx, u, is_ow, False, None, None))
                    path_muts.setdefault(scoped, []).append(("write", ev.ts_ns, eidx, u, is_ow, None))
                    if not (root is None and (scoped in _PSEUDO_FS_EXACT or scoped.startswith(_PSEUDO_FS_PREFIXES))):
                        unit_writes.setdefault(u, set()).add(scoped)
                        if (
                            ev.mode in (AccessMode.WRITE, AccessMode.TRUNCATE)
                            and ev.extra.get(RW_OPEN_MARKER) is not True
                        ):
                            unit_explicit_writes.setdefault(u, set()).add(scoped)
        elif ev.kind == TraceEventKind.RENAME:
            assert ev.path is not None and ev.dst_path is not None
            raw_src = _norm_path(ev.path)
            raw_dst = _norm_path(ev.dst_path)
            scoped_src = scope_path(ev.path)
            scoped_dst = scope_path(ev.dst_path)
            if scoped_src is not None and not (is_shared is not None and is_shared(scoped_src)):
                path_muts.setdefault(scoped_src, []).append(("rename_from", ev.ts_ns, eidx, u, True, scoped_dst))
            if scoped_dst is not None and is_shared is not None and is_shared(scoped_dst):
                continue
            src_elig = raw_src if _is_eligible_cached(raw_src, scoped_src) else None
            if _is_eligible_cached(raw_dst, scoped_dst):
                file_write_log.setdefault(raw_dst, []).append((ev.ts_ns, eidx, u, True, True, src_elig))
                file_write_eidxs.setdefault(raw_dst, []).append(eidx)
            if scoped_dst is None and root is not None and raw_dst.startswith("/"):
                unit_external_writes.setdefault(u, set()).add(raw_dst)
            if scoped_dst is not None:
                target_write_log.setdefault(scoped_dst, []).append(
                    (ev.ts_ns, eidx, u, True, True, src_elig, scoped_src)
                )
                path_muts.setdefault(scoped_dst, []).append(("rename_to", ev.ts_ns, eidx, u, True, None))
                if not (
                    root is None
                    and (scoped_dst in _PSEUDO_FS_EXACT or scoped_dst.startswith(_PSEUDO_FS_PREFIXES))
                ):
                    unit_writes.setdefault(u, set()).add(scoped_dst)
                    unit_explicit_writes.setdefault(u, set()).add(scoped_dst)
        elif ev.kind == TraceEventKind.UNLINK:
            assert ev.path is not None
            scoped = scope_path(ev.path)
            if scoped is not None and not (is_shared is not None and is_shared(scoped)):
                path_muts.setdefault(scoped, []).append(("unlink", ev.ts_ns, eidx, u, True, None))
        elif ev.kind == TraceEventKind.EXEC:
            assert ev.path is not None
            raw = _norm_path(ev.path)
            scoped = scope_path(ev.path)
            unit_reads.setdefault(u, []).append((raw, scoped, ev.ts_ns, eidx))

    for u, oeidx_list in extra_read_bindings.items():
        for oeidx in oeidx_list:
            oev = ordered[oeidx]
            assert oev.path is not None
            raw = _norm_path(oev.path)
            scoped = scope_path(oev.path)
            unit_reads.setdefault(u, []).append((raw, scoped, oev.ts_ns, oeidx))
            if (
                root is not None
                and scoped is None
                and raw.startswith("/")
                and raw not in _PSEUDO_FS_EXACT
                and not raw.startswith(_PSEUDO_FS_PREFIXES)
            ):
                unit_external_reads.setdefault(u, set()).add(raw)

    def _contributing_writers_of_file(
        raw_path: str,
        before_eidx: int,
        visited_files: set[str],
    ) -> list[tuple[int, int]]:
        """Return list of `(writer_unit, write_ts_ns)` contributing to `raw_path` before `before_eidx`."""
        if raw_path in visited_files:
            return []
        log = file_write_log.get(raw_path)
        if not log:
            return []
        pos_end = bisect_left(file_write_eidxs[raw_path], before_eidx)
        if pos_end == 0:
            return []
        # Find latest full overwrite (`O_TRUNC` or `RENAME`).
        start_pos = 0
        for pos in range(pos_end - 1, -1, -1):
            if log[pos][3]:
                start_pos = pos
                break
        visited_files.add(raw_path)
        writers: list[tuple[int, int]] = []
        for pos in range(start_pos, pos_end):
            w_ts, w_idx, w_u, _is_ow, is_ren, src_elig = log[pos]
            writers.append((w_u, w_ts))
            if is_ren and src_elig is not None:
                writers.extend(_contributing_writers_of_file(src_elig, w_idx, visited_files))
        return writers

    contrib_cache: dict[tuple[str, int], tuple[tuple[int, int], ...]] = {}

    def _contributing_writers_cached(raw_path: str, before_eidx: int) -> tuple[tuple[int, int], ...]:
        eidxs = file_write_eidxs.get(raw_path)
        if not eidxs:
            return ()
        pos_end = bisect_left(eidxs, before_eidx)
        if pos_end == 0:
            return ()
        ckey = (raw_path, pos_end)
        cached = contrib_cache.get(ckey)
        if cached is not None:
            return cached
        res = tuple(_contributing_writers_of_file(raw_path, before_eidx, set()))
        contrib_cache[ckey] = res
        return res

    # Pre-index per-unit scoped reads (minimum ts per path) and Rule 2(d) dataflow edges.
    unit_scoped_reads: dict[int, tuple[tuple[int, str], ...]] = {}
    unit_scoped_max_ts: dict[int, int] = {}
    unit_all_scoped_reads: dict[int, frozenset[str]] = {}
    unit_dataflow_edges: dict[int, tuple[tuple[int, int, int], ...]] = {}

    for u, rlist in unit_reads.items():
        min_ts_by_scoped: dict[str, int] = {}
        df_candidates: list[tuple[int, int, str]] = []
        for raw_r, scoped_r, r_ts, r_idx in rlist:
            if scoped_r is not None:
                prev_ts = min_ts_by_scoped.get(scoped_r)
                if prev_ts is None or r_ts < prev_ts:
                    min_ts_by_scoped[scoped_r] = r_ts
            if raw_r in file_write_log:
                df_candidates.append((r_ts, r_idx, raw_r))
        if min_ts_by_scoped:
            sorted_scoped = tuple(sorted((ts, path) for path, ts in min_ts_by_scoped.items()))
            unit_scoped_reads[u] = sorted_scoped
            unit_scoped_max_ts[u] = sorted_scoped[-1][0]
            unit_all_scoped_reads[u] = frozenset(min_ts_by_scoped)
        if df_candidates:
            df_candidates.sort()
            best_bound_by_prod: dict[int, int] = {}
            edges: list[tuple[int, int, int]] = []
            for r_ts, r_idx, raw_r in df_candidates:
                for prod_u, _prod_w_ts in _contributing_writers_cached(raw_r, r_idx):
                    prod_bound = min(unit_exit_ns[prod_u], r_ts)
                    prev_pb = best_bound_by_prod.get(prod_u)
                    if prev_pb is None or prod_bound > prev_pb:
                        best_bound_by_prod[prod_u] = prod_bound
                        edges.append((r_ts, prod_u, prod_bound))
            if edges:
                unit_dataflow_edges[u] = tuple(edges)

    # Match positive transfers in FIFO byte order. The reader may return
    # before a blocking writer exits; its producer bound is the write entry.
    uncertain_units = set(pipeline_peers)
    pipe_edges = 0
    pipes = {}

    # v4 emits both halves of a pipe-to-pipe splice with the same TID,
    # syscall entry/exit timestamps and return value. A downstream reader
    # bounds this producer at entry, so its paired input must be reachable
    # at that bound too. Ordinary reads still require a completed syscall.
    def transfer_key(event):
        return event.pid, event.extra["start"], event.ts_ns, event.extra["count"]

    pipe_writes = set()
    for i, ev in enumerate(ordered):
        if ev.kind == TraceEventKind.PIPE:
            pipes.setdefault(ev.extra.get("pipe_id"), []).append((resolved_unit[i], ev))
            if ev.extra["direction"] == "write" and ev.extra["count"] > 0:
                pipe_writes.add(transfer_key(ev))
    for frames in pipes.values():
        reads = []
        writes = []
        for unit, event in frames:
            if event.extra["count"] > 0:
                (reads if event.extra["direction"] == "read" else writes).append((unit, event))
        if not reads:
            continue
        if (
            frames[0][1].extra["direction"] != "create"
            or len({u for u, _ in reads}) != 1
            or len({u for u, _ in writes}) != 1
            or sum(e.extra["count"] for _, e in writes) < sum(e.extra["count"] for _, e in reads)
        ):
            if evidence is not None:
                evidence.append("unresolved_pipe_transfer")
            uncertain_units.update(unit for unit, _ in reads)
            continue
        reader = reads[0][0]
        writer = writes[0][0]
        edges = list(unit_dataflow_edges.get(reader, ()))
        wi = written = consumed = 0
        for _, read in reads:
            consumed += read.extra["count"]
            while written < consumed:
                write = writes[wi][1]
                written += write.extra["count"]
                wi += 1
            bound = writes[wi - 1][1].extra["start"]
            if bound > read.ts_ns:
                if evidence is not None:
                    evidence.append("pipe_order_unknown")
                uncertain_units.add(reader)
                break
            if reader != writer:
                transfer_ts = read.extra["start"] if transfer_key(read) in pipe_writes else read.ts_ns
                edges.append((transfer_ts, writer, bound))
                pipe_edges += 1
        unit_dataflow_edges[reader] = tuple(sorted(edges))

    if graph_stats is not None:
        graph_stats.update(
            pipe_edges=pipe_edges,
            dataflow_edges=sum(map(len, unit_dataflow_edges.values())),
            legacy_members=len(pipeline_peers),
            expansions=0,
        )

    def closure(seeds, *, artifact):
        # Bound, downward permission and legacy pipe permission form a product
        # order. Never borrow a later bound from a less privileged path.
        bounds = {}
        best = {}
        todo = []
        expanded = {}
        seen = set()

        def add(u, bound, down, pipe):
            key = (u, down, pipe)
            if reference:
                # Reference search enumerates distinct states, even dominated bounds.
                if (key, bound) in seen:
                    return
                seen.add((key, bound))
            elif best.get(key, -1) >= bound:
                return
            best[key] = bound
            bounds[u] = max(bounds.get(u, -1), bound)
            todo.append((key, bound))

        for u, bound in seeds:
            add(u, bound, True, artifact)
        while todo:
            key, bound = todo.pop()
            if not reference and best[key] > bound:
                continue
            if graph_stats is not None:
                graph_stats["expansions"] += 1
            u, down, pipe = key
            parent = unit_no_exec_parent.get(u)
            if parent is not None:
                add(parent, min(unit_exit_ns[parent], bound), False, artifact)
            if down and u in unit_has_syscall:
                for child in unit_no_exec_children.get(u, ()):
                    if unit_first_ns[child] <= bound:
                        add(child, min(unit_exit_ns[child], bound), True, pipe)
            peers = pipeline_peers.get(u) if pipe else None
            if peers and (reference or expanded.get(peers, -1) < bound):
                # The legacy component is a clique. Every member eventually
                # receives the largest exit/bound, including the first sender.
                if not reference:
                    bound_all = max(bound, component_exit[peers])
                    expanded[peers] = bound_all
                for peer in peers:
                    if reference and peer == u:
                        continue
                    pb = max(bound, unit_exit_ns[peer]) if reference else bound_all
                    add(peer, pb, True, True)
                    for child in _descendants_of(peer):
                        if unit_first_ns[child] <= pb:
                            add(child, unit_exit_ns[child], True, True)
            for ts, producer, limit in unit_dataflow_edges.get(u, ()):
                if ts > bound:
                    break
                add(producer, limit, True, True)
        return bounds

    component_exit = {group: max(unit_exit_ns[i] for i in group) for group in set(pipeline_peers.values())}

    def _collect_reads_from_bounds(bounds: Mapping[int, int]) -> set[str]:
        collected: set[str] = set()
        for member_u, m_bound in bounds.items():
            max_ts = unit_scoped_max_ts.get(member_u)
            if max_ts is None:
                continue
            if m_bound >= max_ts:
                collected.update(unit_all_scoped_reads[member_u])
            else:
                for r_ts, scoped_r in unit_scoped_reads[member_u]:
                    if r_ts > m_bound:
                        break
                    collected.add(scoped_r)
        return collected

    # Detect workspace paths that were BOTH mutated and read within this command.
    # On non-triggered workloads (disjoint read/write sets), skip all internal-evidence work in O(1).
    read_workspace_paths: set[str] = set()
    for rs in unit_all_scoped_reads.values():
        read_workspace_paths.update(rs)
    overlap_paths: frozenset[str] = frozenset(path_muts.keys() & read_workspace_paths)

    # Pass 4: Deduplicated fixed-point causal closure for written/renamed workspace targets.
    closure_cache: dict[
        tuple[tuple[int, int], ...],
        tuple[tuple[str, ...], frozenset[str], dict[int, int]],
    ] = {}
    group_tuple_to_id: dict[tuple[str, ...], str] = {}
    artifact_groups: list[tuple[str, tuple[str, ...]]] = []
    artifact_to_group: list[tuple[str, str]] = []
    artifact_internal_evidence: list[tuple[str, tuple[InternalCausalInputEvidence, ...]]] = []
    # Cache per-seed_key overlap reads + max read timestamp and per-(seed_key, cutoff_key) evidence tuples.
    seed_overlap_reads_cache: dict[
        tuple[tuple[int, int], ...],
        tuple[tuple[tuple[str, tuple[tuple[int, int, int], ...]], ...], int],
    ] = {}
    internal_ev_cache: dict[
        tuple[tuple[tuple[int, int], ...], tuple[tuple[str, int], ...] | None],
        tuple[InternalCausalInputEvidence, ...],
    ] = {}

    def _get_seed_overlap_reads(
        s_key: tuple[tuple[int, int], ...],
        c_bounds: Mapping[int, int],
        c_frozenset: frozenset[str],
    ) -> tuple[tuple[tuple[str, tuple[tuple[int, int, int], ...]], ...], int]:
        cached_val = seed_overlap_reads_cache.get(s_key)
        if cached_val is not None:
            return cached_val
        hit_paths = c_frozenset & overlap_paths
        if not hit_paths:
            empty_res: tuple[tuple[tuple[str, tuple[tuple[int, int, int], ...]], ...], int] = ((), -1)
            seed_overlap_reads_cache[s_key] = empty_res
            return empty_res
        by_path: dict[str, list[tuple[int, int, int]]] = {}
        max_r_ts = -1
        for member_u, m_bound in c_bounds.items():
            rlist = unit_reads.get(member_u)
            if not rlist:
                continue
            for _raw_r, scoped_r, r_ts, r_idx in rlist:
                if scoped_r is not None and scoped_r in hit_paths and r_ts <= m_bound:
                    by_path.setdefault(scoped_r, []).append((r_ts, r_idx, member_u))
                    if r_ts > max_r_ts:
                        max_r_ts = r_ts
        items = tuple((p, tuple(sorted(vals))) for p, vals in sorted(by_path.items()))
        res_val = (items, max_r_ts)
        seed_overlap_reads_cache[s_key] = res_val
        return res_val

    def _eval_internal_evidence_for_path(
        in_p: str,
        participating_reads: Sequence[tuple[int, int, int]],
        art_w_done_precise: int,
    ) -> InternalCausalInputEvidence | None:
        if not participating_reads:
            return InternalCausalInputEvidence(
                path=in_p,
                read_ts_ns=art_w_done_precise,
                latest_prior_write_open_ns=0,
                latest_prior_write_done_ns=None,
                has_post_read_mutation=False,
                status="excluded",
            )
        muts = path_muts[in_p]
        cross_records: list[InternalCausalInputEvidence] = []
        for r_ts, r_idx, u_cons in participating_reads:
            prior_writes = [m for m in muts if m[0] in ("write", "rename_to") and m[2] < r_idx and m[1] <= r_ts]
            if not prior_writes:
                continue
            ov_start = 0
            for idx_w in range(len(prior_writes) - 1, -1, -1):
                if prior_writes[idx_w][4]:
                    ov_start = idx_w
                    break
            active_writes = prior_writes[ov_start:]
            # Condition (b): producer and consumer execution units must differ.
            if any(m[3] == u_cons for m in active_writes):
                continue

            post_read_muts = [m for m in muts if m[2] > r_idx]
            has_post_read_write = any(m[0] in ("write", "rename_to") for m in post_read_muts)
            has_post_read_mut = bool(post_read_muts)
            renamed_to = tuple(
                dict.fromkeys(m[5] for m in post_read_muts if m[0] == "rename_from" and m[5] is not None)
            )

            # Condition (c): write completion must strictly precede actual read.
            all_done_before_read = True
            max_done_ts: int | None = None
            for m_kind, m_open_ts, _m_eidx, m_u, _m_ow, _m_dst in active_writes:
                if m_kind == "rename_to":
                    m_done = m_open_ts
                elif (
                    not has_post_read_write
                    and write_mtime_ns is not None
                    and in_p in write_mtime_ns
                ):
                    fuse_done = int(write_mtime_ns[in_p])
                    u_ex = unit_exit_ns[m_u]
                    if m_u in unit_has_explicit_exit or m_u in replaced_by_unit:
                        if u_ex < r_ts:
                            m_done = u_ex
                        elif fuse_done < r_ts:
                            m_done = fuse_done
                        else:
                            m_done = max(u_ex, fuse_done)
                    else:
                        m_done = max(u_ex, fuse_done)
                else:
                    m_done = unit_exit_ns[m_u]
                if max_done_ts is None or m_done > max_done_ts:
                    max_done_ts = m_done
                if not (m_done < r_ts):
                    all_done_before_read = False

            cross_records.append(
                InternalCausalInputEvidence(
                    path=in_p,
                    read_ts_ns=r_ts,
                    latest_prior_write_open_ns=active_writes[-1][1],
                    latest_prior_write_done_ns=max_done_ts,
                    has_post_read_mutation=has_post_read_mut,
                    renamed_to_paths=renamed_to,
                    status="resolved" if all_done_before_read else "ambiguous",
                )
            )
        if not cross_records:
            return None
        for rec in cross_records:
            if rec.status == "ambiguous":
                return rec
        for rec in cross_records:
            if rec.has_post_read_mutation:
                return rec
        return cross_records[0]

    for target_path, wlog in sorted(target_write_log.items()):
        # Start from the latest full overwrite of `target_path` (or all appends if none).
        start_pos = 0
        for pos in range(len(wlog) - 1, -1, -1):
            if wlog[pos][3]:
                start_pos = pos
                break

        seed_bounds: dict[int, int] = {}
        direct_inputs: set[str] = set()
        art_w_done_precise = -1

        for w_ts, w_idx, w_u, _is_ow, is_ren, src_elig, scoped_src in wlog[start_pos:]:
            if is_ren:
                prev_b = seed_bounds.get(w_u)
                if prev_b is None or w_ts > prev_b:
                    seed_bounds[w_u] = w_ts
                if w_ts > art_w_done_precise:
                    art_w_done_precise = w_ts
                if scoped_src is not None and scoped_src != target_path:
                    direct_inputs.add(scoped_src)
                if src_elig is not None:
                    for src_u, _src_w_ts in _contributing_writers_cached(src_elig, w_idx):
                        sb = min(unit_exit_ns[src_u], w_ts)
                        prev_sb = seed_bounds.get(src_u)
                        if prev_sb is None or sb > prev_sb:
                            seed_bounds[src_u] = sb
            else:
                wb = max(w_ts, unit_exit_ns[w_u])
                prev_b = seed_bounds.get(w_u)
                if prev_b is None or wb > prev_b:
                    seed_bounds[w_u] = wb
                if (
                    write_mtime_ns is not None
                    and target_path in write_mtime_ns
                    and int(write_mtime_ns[target_path]) > w_ts
                ):
                    cand_done = int(write_mtime_ns[target_path])
                else:
                    cand_done = wb
                if cand_done > art_w_done_precise:
                    art_w_done_precise = cand_done

        seed_key = tuple(sorted(seed_bounds.items()))
        cached_closure = closure_cache.get(seed_key)
        if cached_closure is None:
            causal_bounds = closure(seed_key, artifact=True)
            closure_reads = _collect_reads_from_bounds(causal_bounds)
            cached_closure = (tuple(sorted(closure_reads)), frozenset(closure_reads), causal_bounds)
            closure_cache[seed_key] = cached_closure

        closure_tuple, closure_frozenset, cached_bounds = cached_closure
        if uncertain_artifacts is not None and not uncertain_units.isdisjoint(cached_bounds):
            uncertain_artifacts.add(target_path)
        if not direct_inputs or direct_inputs.issubset(closure_frozenset):
            group_tuple = closure_tuple
            group_set = closure_frozenset
        else:
            group_set = closure_frozenset | direct_inputs
            group_tuple = tuple(sorted(group_set))

        if not group_set or (len(group_set) == 1 and target_path in group_set):
            artifact_to_group.append((target_path, ""))
        else:
            gid = group_tuple_to_id.get(group_tuple)
            if gid is None:
                gid = f"g{len(artifact_groups) + 1}"
                group_tuple_to_id[group_tuple] = gid
                artifact_groups.append((gid, group_tuple))
            artifact_to_group.append((target_path, gid))

        if overlap_paths:
            seed_ov_items, seed_ov_max_ts = _get_seed_overlap_reads(seed_key, cached_bounds, closure_frozenset)
            if seed_ov_items:
                if art_w_done_precise > seed_ov_max_ts:
                    # O(1) fast path: all reads in `seed_ov_items` strictly precede `art_w_done_precise`.
                    # Keep `target_path` inside the shared evidence tuple (activity.py skips `in_rel == art_rel`)
                    # so W outputs from the same execution unit compute evidence ONCE, avoiding O(W^2).
                    ev_cache_key: tuple[tuple[tuple[int, int], ...], tuple[tuple[str, int], ...] | None] = (
                        seed_key,
                        None,
                    )
                    ev_tuple = internal_ev_cache.get(ev_cache_key)
                    if ev_tuple is None:
                        ev_items: list[InternalCausalInputEvidence] = []
                        for in_p, rlist_p in seed_ov_items:
                            item = _eval_internal_evidence_for_path(
                                in_p,
                                rlist_p,
                                art_w_done_precise,
                            )
                            if item is not None:
                                ev_items.append(item)
                        ev_tuple = tuple(ev_items)
                        internal_ev_cache[ev_cache_key] = ev_tuple
                else:
                    cutoffs: list[tuple[str, int]] = []
                    for in_p, rlist_p in seed_ov_items:
                        if rlist_p[-1][0] < art_w_done_precise:
                            cnt = len(rlist_p)
                        else:
                            cnt = 0
                            for r_ts, _r_idx, _u_c in rlist_p:
                                if r_ts < art_w_done_precise:
                                    cnt += 1
                                else:
                                    break
                        cutoffs.append((in_p, cnt))
                    ev_cache_key = (seed_key, tuple(cutoffs))
                    ev_tuple = internal_ev_cache.get(ev_cache_key)
                    if ev_tuple is None:
                        ev_items = []
                        for (in_p, rlist_p), (_, cnt) in zip(seed_ov_items, cutoffs, strict=True):
                            item = _eval_internal_evidence_for_path(
                                in_p,
                                rlist_p[:cnt],
                                art_w_done_precise,
                            )
                            if item is not None:
                                ev_items.append(item)
                        ev_tuple = tuple(ev_items)
                        internal_ev_cache[ev_cache_key] = ev_tuple
                if ev_tuple:
                    artifact_internal_evidence.append((target_path, ev_tuple))

    # Pass 5: Build ordered ExecutionUnitSummary list with per-unit causal read closures
    # and strict POSIX `(dev, ino)` stdio stitching.
    frames_by_unit: dict[int, list[tuple[int, StdioWriteFrame]]] = {}
    all_indexed_frames: list[tuple[int, int | None, StdioWriteFrame]] = []
    if stdio_frames:
        sorted_stdio = [
            frame
            for _, frame in sorted(enumerate(stdio_frames), key=lambda pair: (pair[1].ts_ns, pair[0]))
        ]
        for fidx, frame in enumerate(sorted_stdio):
            owner_u = unit_seq_to_unit.get(frame.unit_seq)
            all_indexed_frames.append((fidx, owner_u, frame))
            if owner_u is not None:
                frames_by_unit.setdefault(owner_u, []).append((fidx, frame))

    def _stitch_unit_stdio(u: int, desc_set: set[int]) -> tuple[str, str, str]:
        if not all_indexed_frames:
            return "", "", ""
        subtree = {u} | desc_set
        direct_children = set(all_children.get(u, ()))

        own_frames = frames_by_unit.get(u, ())
        stdout_key: tuple[int, int] | None = None
        stderr_key: tuple[int, int] | None = None
        for _, f in own_frames:
            if f.fd == 1 and stdout_key is None:
                stdout_key = (f.dev, f.ino)
            elif f.fd == 2 and stderr_key is None:
                stderr_key = (f.dev, f.ino)
            if stdout_key is not None and stderr_key is not None:
                break

        # Identify internal pipes proven to differ from U's own stdout/stderr (e.g. `go test -json`
        # capturing `pkg.test` on a single internal pipe for both fd=1 and fd=2).
        known_internal: set[tuple[int, int]] = set()
        if stdout_key is not None or stderr_key is not None:
            for d in desc_set:
                for _, f in frames_by_unit.get(d, ()):
                    key = (f.dev, f.ino)
                    if (f.fd == 1 and stdout_key is not None and key != stdout_key) or (
                        f.fd == 2 and stderr_key is not None and key != stderr_key
                    ):
                        known_internal.add(key)

        non_subtree_keys: set[tuple[int, int]] | None = None

        def _get_non_subtree_keys() -> set[tuple[int, int]]:
            nonlocal non_subtree_keys
            if non_subtree_keys is None:
                non_subtree_keys = {
                    (f.dev, f.ino)
                    for _, owner_u, f in all_indexed_frames
                    if owner_u not in subtree
                }
            return non_subtree_keys

        def _infer_direct_child_key(fd: int, other_own_key: tuple[int, int] | None) -> tuple[int, int] | None:
            candidates: list[tuple[int, int, tuple[int, int]]] = []
            for child_u in direct_children:
                for fidx, f in frames_by_unit.get(child_u, ()):
                    if f.fd != fd:
                        continue
                    key = (f.dev, f.ino)
                    if key in known_internal:
                        continue
                    candidates.append((fidx, child_u, key))
            if not candidates:
                return None
            # 1. Exact 2>&1 match with U's other stream (e.g. `cargo test 2>&1 | tail -8`).
            if other_own_key is not None and any(k == other_own_key for _, _, k in candidates):
                return other_own_key
            # 2. Match any (dev, ino) written outside U's subtree (guaranteed inherited from parent).
            outer_keys = _get_non_subtree_keys()
            outer_matches = [(fidx, k) for fidx, _, k in candidates if k in outer_keys]
            if outer_matches:
                return max(outer_matches, key=lambda item: item[0])[1]
            # 3. Prefer the (dev, ino) shared across the most distinct direct children (e.g. multiple
            #    cargo test binaries inheriting stdout), breaking ties by latest chronological write
            #    so test binaries win over earlier compiler/probe internal pipes.
            by_key_children: dict[tuple[int, int], set[int]] = {}
            by_key_last_idx: dict[tuple[int, int], int] = {}
            for fidx, child_u, key in candidates:
                by_key_children.setdefault(key, set()).add(child_u)
                prev_idx = by_key_last_idx.get(key, -1)
                if fidx > prev_idx:
                    by_key_last_idx[key] = fidx
            return max(by_key_children, key=lambda k: (len(by_key_children[k]), by_key_last_idx[k]))

        if stdout_key is None:
            stdout_key = _infer_direct_child_key(1, stderr_key)
        if stderr_key is None:
            stderr_key = _infer_direct_child_key(2, stdout_key)

        if stdout_key is None and stderr_key is None:
            return "", "", ""

        subtree_frames: list[tuple[int, StdioWriteFrame]] = []
        for su in subtree:
            subtree_frames.extend(frames_by_unit.get(su, ()))
        if not subtree_frames:
            return "", "", ""
        subtree_frames.sort(key=lambda pair: pair[0])

        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        comb_chunks: list[bytes] = []
        last_comb_fd: int | None = None
        for _, f in subtree_frames:
            key = (f.dev, f.ino)
            if f.fd == 1 and stdout_key is not None and key == stdout_key:
                out_chunks.append(f.data)
                if comb_chunks and last_comb_fd == 2 and not comb_chunks[-1].endswith(b"\n"):
                    comb_chunks.append(b"\n")
                comb_chunks.append(f.data)
                last_comb_fd = 1
            elif f.fd == 2 and stderr_key is not None and key == stderr_key:
                err_chunks.append(f.data)
                if comb_chunks and last_comb_fd == 1 and not comb_chunks[-1].endswith(b"\n"):
                    comb_chunks.append(b"\n")
                comb_chunks.append(f.data)
                last_comb_fd = 2

        return (
            b"".join(out_chunks).decode("utf-8", errors="replace"),
            b"".join(err_chunks).decode("utf-8", errors="replace"),
            b"".join(comb_chunks).decode("utf-8", errors="replace"),
        )

    def _unit_causal_read_paths(u: int, desc_list: tuple[int, ...]) -> tuple[str, ...]:
        u_bounds = closure(((i, unit_exit_ns[i]) for i in (u, *desc_list)), artifact=False)
        return tuple(sorted(_collect_reads_from_bounds(u_bounds)))

    def _resolve_exec_parent_id(u: int) -> int | None:
        cur = unit_parent_unit.get(u)
        seen: set[int] = {u}
        while cur is not None and cur not in seen:
            if cur in unit_is_exec:
                return cur
            seen.add(cur)
            cur = unit_parent_unit.get(cur)
        return None

    exec_summaries: list[ExecutionUnitSummary] = []
    for u in exec_unit_order:
        is_terminal = u not in replaced_by_unit
        desc_list = _descendants_of(u)
        causal_reads = _unit_causal_read_paths(u, desc_list)
        direct_reads = unit_all_scoped_reads.get(u, frozenset())
        subtree_reads = set(direct_reads)
        for child in desc_list:
            subtree_reads.update(unit_all_scoped_reads.get(child, ()))
        subtree_writes: set[str] = set(unit_writes.get(u, ()))
        subtree_explicit_writes: set[str] = set(unit_explicit_writes.get(u, ()))
        for desc_u in desc_list:
            subtree_writes.update(unit_writes.get(desc_u, ()))
            subtree_explicit_writes.update(unit_explicit_writes.get(desc_u, ()))
        subtree_ext_reads: tuple[str, ...] | None = None
        if root is not None:
            ext_r = set(unit_external_reads.get(u, ()))
            ext_w = set(unit_external_writes.get(u, ()))
            for desc_u in desc_list:
                ext_r.update(unit_external_reads.get(desc_u, ()))
                ext_w.update(unit_external_writes.get(desc_u, ()))
            subtree_ext_reads = tuple(sorted(ext_r - ext_w))
        if is_terminal:
            s_out, s_err, s_comb = _stitch_unit_stdio(u, set(desc_list))
        else:
            s_out, s_err, s_comb = "", "", ""
        eff_ended = unit_leader_exit_ns.get(u, unit_exit_ns[u])
        eff_exit = unit_exit_code.get(u)
        eff_sig = unit_signal.get(u)
        if eff_exit is None and eff_sig is None:
            eff_exit = unit_fallback_exit_code.get(u)
            eff_sig = unit_fallback_signal.get(u)
        exec_summaries.append(
            ExecutionUnitSummary(
                unit_id=u,
                unit_seq=unit_seq_by_unit.get(u),
                exec_path=unit_exec_path.get(u, ""),
                exec_realpath=unit_exec_realpath.get(u),
                argv=unit_argv.get(u, ()),
                cwd=unit_cwd.get(u),
                exit_code=eff_exit,
                signal=eff_sig,
                started_ns=unit_first_ns[u],
                ended_ns=eff_ended,
                is_terminal=is_terminal,
                causal_read_paths=causal_reads,
                direct_read_paths=tuple(sorted(direct_reads)),
                subtree_read_paths=tuple(sorted(subtree_reads)),
                subtree_external_read_paths=subtree_ext_reads,
                stdio_stdout=s_out,
                stdio_stderr=s_err,
                stdio_combined=s_comb,
                parent_unit_id=_resolve_exec_parent_id(u),
                replaces_unit_id=replaces_unit.get(u),
                written_paths=tuple(sorted(subtree_writes)),
                explicit_written_paths=tuple(sorted(subtree_explicit_writes)),
            )
        )

    return tuple(artifact_groups), tuple(artifact_to_group), tuple(exec_summaries), tuple(artifact_internal_evidence)


def summarize_trace(
    source: TraceParseResult | NormalizedTrace | Iterable[TraceEventFrame],
    *,
    workspace_root: str | Path | None = None,
    is_scratch: Callable[[str], bool] | None = None,
    is_shared: Callable[[str], bool] | None = None,
    write_mtime_ns: Mapping[str, int] | None = None,
    stdio_frames: Sequence[StdioWriteFrame] | None = None,
    compute_causal: bool = True,
    reference: bool = False,
    graph_stats: dict[str, int] | None = None,
    uncertain_artifacts: set[str] | None = None,
) -> CommandObservation:
    """Aggregate parsed `pf-trace` events into a `CommandObservation` summary.

    When `workspace_root` is provided, observed file paths are filtered to that
    directory and normalized to workspace-relative POSIX paths.
    When `compute_causal=False`, skips the exact causal graph and execution-unit
    passes (leaving `artifact_causal_inputs`, `artifact_input_groups`,
    `artifact_to_input_group`, and `exec_units` empty) so callers that pass raw
    `events` into `finish_activity()` avoid duplicate causal graph computation.
    """
    if isinstance(source, TraceParseResult):
        raw_events: Iterable[TraceEventFrame] | NormalizedTrace = source.events
        malformed_lines = source.malformed_lines
        warnings = source.warnings
    else:
        raw_events = source if isinstance(source, NormalizedTrace) else tuple(source)
        malformed_lines = 0
        warnings = ()
    raw_event_count = len(raw_events.events) if isinstance(raw_events, NormalizedTrace) else len(raw_events)
    # Single read-evidence boundary: v3 opens become observations, positive-byte reads become
    # read frames at read time; legacy v2 streams pass through unchanged (idempotent).
    normalized = normalize_read_evidence(raw_events)
    events = normalized.events

    root = _normalize_workspace_root(workspace_root)
    scope_cache: dict[str, str | None] = {}
    scope_path = _make_scoped_path_lookup(root, scope_cache)

    attempt_id: str | None = None
    cmd: str | None = None
    cwd: str | None = None
    root_pid: int | None = None
    exit_code: int | None = None
    sig: int | None = None
    duration_ms: int | None = None
    truncated = False
    truncation_reason: str | None = None
    has_cmd_start = False
    has_cmd_end = False

    read_seen: dict[str, None] = {}
    write_seen: dict[str, None] = {}
    unlink_seen: dict[str, None] = {}
    exec_seen: dict[str, None] = {}
    renames: list[RenameRecord] = []

    for ev in events:
        if attempt_id is None and ev.attempt_id is not None:
            attempt_id = ev.attempt_id

        if ev.kind == TraceEventKind.CMD_START:
            has_cmd_start = True
            if cmd is None:
                cmd = ev.cmd
            if cwd is None:
                cwd = ev.cwd
            if root_pid is None:
                root_pid = ev.pid
        elif ev.kind == TraceEventKind.OPEN:
            assert ev.path is not None
            scoped = scope_path(ev.path)
            if scoped is None or (is_shared is not None and is_shared(scoped)):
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
            src_scoped = scope_path(ev.path)
            dst_scoped = scope_path(ev.dst_path)
            if is_shared is not None:
                src_is_shared = src_scoped is not None and is_shared(src_scoped)
                dst_is_shared = dst_scoped is not None and is_shared(dst_scoped)
                if src_is_shared and dst_is_shared:
                    continue
                if dst_is_shared and src_scoped is None:
                    continue
                if src_is_shared and dst_scoped is None:
                    continue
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
            scoped = scope_path(ev.path)
            if scoped is not None and not (is_shared is not None and is_shared(scoped)):
                unlink_seen.setdefault(scoped, None)
        elif ev.kind == TraceEventKind.EXEC:
            assert ev.path is not None
            scoped = scope_path(ev.path)
            if scoped is not None and not (is_shared is not None and is_shared(scoped)):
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
            has_cmd_end = True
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
        scope_cache=scope_cache,
    )
    if is_shared is not None:
        read_first_map = {p: ts for p, ts in read_first_map.items() if not is_shared(p)}
        write_done_map = {p: ts for p, ts in write_done_map.items() if not is_shared(p)}
    evidence = []
    if compute_causal:
        (
            artifact_input_groups,
            artifact_to_input_group,
            exec_units,
            artifact_internal_evidence,
        ) = _compute_exact_causal_graph(
            events,
            root=root,
            is_scratch=is_scratch,
            is_shared=is_shared,
            write_mtime_ns=write_mtime_ns,
            stdio_frames=stdio_frames,
            scope_cache=scope_cache,
            evidence=evidence,
            reference=reference,
            graph_stats=graph_stats,
            uncertain_artifacts=uncertain_artifacts,
        )
    else:
        artifact_input_groups = ()
        artifact_to_input_group = ()
        exec_units = ()
        artifact_internal_evidence = ()

    read_observations: list[tuple[str, str, int]] = []
    for raw_obs_path, kinds in unexplained_observations(normalized).items():
        scoped_obs = scope_path(raw_obs_path)
        if scoped_obs is None or (is_shared is not None and is_shared(scoped_obs)):
            continue
        for kind, first_ts in kinds.items():
            read_observations.append((scoped_obs, str(kind), int(first_ts)))
    read_observations.sort()
    has_trace_stream = raw_event_count > 0
    has_partial_obs = any(kind in PARTIAL_READ_OBSERVATION_KINDS for _, kind, _ in read_observations)
    has_uncertain = bool(uncertain_artifacts)
    if not has_trace_stream:
        obs_completeness = str(InputCompleteness.UNOBSERVED)
    elif truncated or malformed_lines > 0 or has_partial_obs or has_uncertain:
        obs_completeness = str(InputCompleteness.PARTIAL)
    elif read_seen or exec_seen:
        obs_completeness = (
            str(InputCompleteness.PARTIAL)
            if (normalized.read_evidence == ReadEvidence.SYSCALL and has_cmd_start and not has_cmd_end)
            else str(InputCompleteness.OBSERVED)
        )
    elif normalized.read_evidence == ReadEvidence.SYSCALL and has_cmd_start and has_cmd_end:
        obs_completeness = str(InputCompleteness.CONFIRMED_EMPTY)
    elif has_cmd_start and not has_cmd_end:
        obs_completeness = str(InputCompleteness.PARTIAL)
    else:
        obs_completeness = str(InputCompleteness.UNOBSERVED)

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
        artifact_causal_inputs=(),
        artifact_input_groups=artifact_input_groups,
        artifact_to_input_group=artifact_to_input_group,
        artifact_internal_evidence=artifact_internal_evidence,
        exec_units=exec_units,
        has_stdio_capture=bool(stdio_frames),
        exit_code=exit_code,
        signal=sig,
        duration_ms=duration_ms,
        truncated=truncated,
        truncation_reason=truncation_reason,
        malformed_lines=malformed_lines,
        event_count=raw_event_count,
        warnings=(*warnings, *dict.fromkeys(evidence)),
        read_evidence=normalized.read_evidence,
        read_observations=tuple(read_observations),
        has_trace_stream=has_trace_stream,
        has_cmd_start=has_cmd_start,
        has_cmd_end=has_cmd_end,
        input_completeness=obs_completeness,
    )


def load_command_observation(
    path: str | Path,
    *,
    workspace_root: str | Path | None = None,
    max_warnings: int = DEFAULT_MAX_WARNINGS,
    stdio_path: str | Path | None = None,
    stdio_frames: Sequence[StdioWriteFrame] | None = None,
    compute_causal: bool = True,
) -> CommandObservation:
    """Parse a `pf-trace` JSONL file (and optional sibling `.stdio`) into a `CommandObservation`."""
    parsed = parse_trace_file(path, max_warnings=max_warnings)
    resolved_stdio = stdio_frames
    if resolved_stdio is None:
        candidate = Path(stdio_path) if stdio_path is not None else Path(derive_stdio_path(path))
        if candidate.is_file():
            resolved_stdio = read_stdio_frames(candidate)
    return summarize_trace(
        parsed,
        workspace_root=workspace_root,
        stdio_frames=resolved_stdio,
        compute_causal=compute_causal,
    )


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
    trace_channel: Path | None = None,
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
    skip_prefixes: Sequence[str | Path] = (),
    compute_causal: bool = True,
) -> ObservedCommandResult:
    """Execute a command under `pf-trace` with unified two-layer timeout & cancellation.

    Works identically for local host execution (`exec_prefix=()`) and container
    execution (the container receives only a command-specific stream endpoint).
    """
    effective_budget = budget if budget is not None else TimeoutBudget(command_timeout_sec=None)
    if cancel_event is not None and cancel_event.is_set():
        mark("remaining")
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
    host_stdio_path = Path(derive_stdio_path(host_path))
    inner_stdio_path = derive_stdio_path(inner_out)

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
        skip_prefixes=skip_prefixes,
        stdio_out_path=inner_stdio_path,
        workspace_root=workspace_root,
    )
    full_argv = [*effective_exec_prefix, *trace_argv]

    proc_env = dict(env) if env is not None else None
    with contextlib.ExitStack() as streams:
        if trace_channel is not None:
            streams.enter_context(receive_stream(trace_channel, host_path))
            streams.enter_context(receive_stream(trace_channel, host_stdio_path))
        mark("subprocess")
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
            mark("drain")
            out_thread.join(timeout=2.0)
            err_thread.join(timeout=2.0)

    returncode = proc.returncode if proc.returncode is not None else -1
    cancelled = cancel_sent or (cancel_event is not None and cancel_event.is_set())
    mark("parse")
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
    stdio_path: Path | None = None
    stdio_frames: tuple[StdioWriteFrame, ...] = ()
    if host_stdio_path.exists():
        stdio_path = host_stdio_path
        try:
            stdio_frames = read_stdio_frames(host_stdio_path)
        except (OSError, ValueError):
            if trace_channel is not None:
                host_stdio_path.with_suffix(".stdio.incomplete").write_text("Incomplete stdio capture\n")
            if not cancelled:
                raise

    if trace_channel is not None and (
        cancelled or host_timed_out or parsed.malformed_lines or
        not any(e.kind == TraceEventKind.CMD_END for e in parsed.events)
    ):
        host_path.with_suffix(host_path.suffix + ".incomplete").write_text(
            f"cancelled={cancelled} timeout={host_timed_out} malformed={parsed.malformed_lines}\n"
        )
    obs = summarize_trace(
        parsed,
        workspace_root=workspace_root,
        stdio_frames=stdio_frames,
        compute_causal=compute_causal,
    )
    if (not reaped) and (cancelled or host_timed_out or (obs.truncated and obs.truncation_reason == "timeout")):
        _trigger_reap()

    mark("remaining")
    return ObservedCommandResult(
        returncode=returncode,
        stdout=b"".join(stdout_chunks),
        stderr=b"".join(stderr_chunks),
        observation=obs,
        events=parsed.events,
        host_timed_out=host_timed_out,
        cancelled=cancelled,
        stdio_path=stdio_path,
        stdio_frames=stdio_frames,
    )
