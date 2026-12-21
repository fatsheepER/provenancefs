"""Read-evidence normalization for `pf-trace` event streams (TB4-R3-7.7).

`pf.trace.v3` separates what a process *did* to a file from what it *consumed*:

- `open` is an observation. Opening and closing a file never creates a read edge.
- `read` with `extra.result == "data"` (a read syscall on a traced descriptor that returned
  > 0 bytes, including the input side of `sendfile` / `splice` / `copy_file_range`) is the
  only content-read evidence, attributed to the process that performed the syscall at the
  syscall's own timestamp (so inherited / duplicated descriptors bind to the real reader).
- `read` with `eof` / `error`, and `map` (mmap) stay observations.
- `exec` remains an execution dependency.

The lineage pipeline downstream (`observer._compute_causal_timestamps`,
`observer._compute_exact_causal_graph`, `activity.finish_activity`, staleness overlays)
expresses reads as `OPEN` frames with a read mode. `normalize_read_evidence()` therefore
rewrites a v3 stream into that shape exactly once, at the boundary:

- v3 `open` `r` frames are removed (kept as `ReadObservation(kind=open)`);
- v3 `open` `rw` frames keep only their write side (`mode=w`, `extra.rw_open=True`);
- every provable positive-byte `read` becomes `OPEN(mode=r)` stamped with the read time,
  `O_CLOEXEC` (a read is bound to the address space that performed it), and
  `extra.read_evidence="syscall"`;
- a positive-byte read whose file identity changed between `open` and the read (the
  opened path was renamed away, replaced by a rename, or unlinked), or whose descriptor
  pointed at a deleted file, is `UNPROVEN` partial evidence and never an exact edge.

Legacy `pf.trace.v2` frames are passed through untouched and the trace is tagged
`ReadEvidence.LEGACY_OPEN`, so old traces keep their raw events and their original (open
implies read) semantics without being upgraded to the new precision.

The function is idempotent: a normalized stream contains no `read` / `map` frames, its
synthesized read frames carry the `read_evidence` marker, and converted `rw` frames carry
`rw_open`, so a second pass returns the same frames.
"""

from __future__ import annotations

import os
import posixpath
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .contracts import (
    PF_TRACE_SCHEMA_VERSION,
    AccessMode,
    ReadEvidence,
    ReadObservationKind,
    TraceEventFrame,
    TraceEventKind,
)

_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0o2000000)
_SYNTH_READ_FLAGS = os.O_RDONLY | _O_CLOEXEC
READ_EVIDENCE_MARKER = "read_evidence"
RW_OPEN_MARKER = "rw_open"


@dataclass(frozen=True, slots=True)
class ReadObservation:
    """Raw (absolute, unscoped) per-event evidence that did not become an exact read edge."""

    path: str
    kind: ReadObservationKind
    ts_ns: int
    pid: int


@dataclass(frozen=True, slots=True)
class NormalizedTrace:
    """Trace frames in the read-edge shape consumed by the lineage pipeline."""

    events: tuple[TraceEventFrame, ...]
    read_evidence: ReadEvidence | None
    observations: tuple[ReadObservation, ...] = ()


def _is_v3(ev: TraceEventFrame) -> bool:
    # `read` / `map` frames only exist since v3, whatever schema label a caller attached.
    return ev.schema_version in (PF_TRACE_SCHEMA_VERSION, "pf.trace.v3") or ev.kind in (
        TraceEventKind.READ,
        TraceEventKind.MAP,
    )


def _int_extra(extra: dict[str, Any], key: str) -> int | None:
    raw = extra.get(key)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return None


def _needs_rewrite(ev: TraceEventFrame) -> bool:
    if ev.kind in (TraceEventKind.READ, TraceEventKind.MAP):
        return True
    if ev.kind != TraceEventKind.OPEN or not _is_v3(ev):
        return False
    if ev.mode == AccessMode.READ:
        return ev.extra.get(READ_EVIDENCE_MARKER) != ReadEvidence.SYSCALL.value
    return ev.mode == AccessMode.READ_WRITE


_LIFECYCLE_KINDS = frozenset(
    {TraceEventKind.CMD_START, TraceEventKind.CMD_END, TraceEventKind.PROC_EXIT, TraceEventKind.TRUNCATED}
)


def _trace_read_evidence(events: Sequence[TraceEventFrame]) -> ReadEvidence | None:
    """`SYSCALL` only when no file-access frame comes from a legacy (v2) producer."""
    if not events:
        return None
    if any(ev.kind not in _LIFECYCLE_KINDS and not _is_v3(ev) for ev in events):
        return ReadEvidence.LEGACY_OPEN
    if any(_is_v3(ev) for ev in events):
        return ReadEvidence.SYSCALL
    return ReadEvidence.LEGACY_OPEN


def normalize_read_evidence(source: Iterable[TraceEventFrame] | NormalizedTrace) -> NormalizedTrace:
    """Rewrite a raw `pf-trace` stream into read-edge shape (see module docstring)."""
    if isinstance(source, NormalizedTrace):
        return source
    events = source if isinstance(source, tuple) else tuple(source)
    semantics = _trace_read_evidence(events)
    if not any(_needs_rewrite(ev) for ev in events):
        return NormalizedTrace(events=events, read_evidence=semantics)

    # Pass 1: identity anchors. `open_id -> (open ts, normalized open path)` and every traced
    # namespace mutation that can detach an open descriptor from its path.
    opens_by_id: dict[int, tuple[int, str]] = {}
    detach_ts_by_path: dict[str, list[int]] = {}
    for ev in events:
        if not _is_v3(ev):
            continue
        if ev.kind == TraceEventKind.OPEN and ev.path:
            oid = _int_extra(ev.extra, "open_id")
            if oid is not None:
                opens_by_id[oid] = (ev.ts_ns, posixpath.normpath(ev.path))
        elif ev.kind == TraceEventKind.RENAME and ev.path and ev.dst_path:
            detach_ts_by_path.setdefault(posixpath.normpath(ev.path), []).append(ev.ts_ns)
            detach_ts_by_path.setdefault(posixpath.normpath(ev.dst_path), []).append(ev.ts_ns)
        elif ev.kind == TraceEventKind.UNLINK and ev.path:
            detach_ts_by_path.setdefault(posixpath.normpath(ev.path), []).append(ev.ts_ns)

    def _path_detached_between(norm_path: str, start_ts: int, end_ts: int) -> bool:
        if not detach_ts_by_path:
            return False
        cur = norm_path
        while True:
            for ts in detach_ts_by_path.get(cur, ()):
                if start_ts <= ts <= end_ts:
                    return True
            parent = posixpath.dirname(cur)
            if not parent or parent == cur:
                return False
            cur = parent

    inherited_anchor_ts: dict[int, int] = {}

    def _identity_proven(ev: TraceEventFrame) -> bool:
        if ev.extra.get("deleted") is True:
            return False
        oid = _int_extra(ev.extra, "open_id")
        read_path = posixpath.normpath(ev.path or "")
        if ev.extra.get("inherited") is True:
            # Resolved from /proc/<pid>/fd at first use; reject if a later in-trace
            # rename or unlink detached `read_path` (or an ancestor dir) before this read.
            if oid is None:
                return True
            first_ts = inherited_anchor_ts.setdefault(oid, ev.ts_ns)
            return not _path_detached_between(read_path, first_ts, ev.ts_ns)
        anchor = opens_by_id.get(oid) if oid is not None else None
        if anchor is None:
            return False
        open_ts, open_path = anchor
        if read_path != open_path:
            return False
        return not _path_detached_between(open_path, open_ts, ev.ts_ns)

    out: list[TraceEventFrame] = []
    observations: list[ReadObservation] = []
    for ev in events:
        if not _is_v3(ev):
            out.append(ev)
            continue
        if ev.kind == TraceEventKind.OPEN:
            if ev.mode == AccessMode.READ and ev.extra.get(READ_EVIDENCE_MARKER) != ReadEvidence.SYSCALL.value:
                assert ev.path is not None
                observations.append(ReadObservation(ev.path, ReadObservationKind.OPEN, ev.ts_ns, ev.pid))
                continue
            if ev.mode == AccessMode.READ_WRITE:
                out.append(replace(ev, mode=AccessMode.WRITE, extra={**ev.extra, RW_OPEN_MARKER: True}))
                continue
            out.append(ev)
        elif ev.kind == TraceEventKind.READ:
            assert ev.path is not None
            result = ev.extra.get("result")
            nbytes = _int_extra(ev.extra, "bytes") or 0
            if result == "data" and nbytes > 0:
                if _identity_proven(ev):
                    out.append(
                        TraceEventFrame(
                            kind=TraceEventKind.OPEN,
                            ts_ns=ev.ts_ns,
                            pid=ev.pid,
                            ppid=ev.ppid,
                            tgid=ev.tgid,
                            attempt_id=ev.attempt_id,
                            syscall=ev.syscall,
                            path=ev.path,
                            mode=AccessMode.READ,
                            flags=_SYNTH_READ_FLAGS,
                            extra={
                                READ_EVIDENCE_MARKER: ReadEvidence.SYSCALL.value,
                                "open_id": ev.extra.get("open_id"),
                                "fd": ev.extra.get("fd"),
                                "bytes": nbytes,
                            },
                            schema_version=ev.schema_version,
                        )
                    )
                else:
                    observations.append(ReadObservation(ev.path, ReadObservationKind.UNPROVEN, ev.ts_ns, ev.pid))
            elif result == "eof":
                observations.append(ReadObservation(ev.path, ReadObservationKind.EOF, ev.ts_ns, ev.pid))
            else:
                observations.append(ReadObservation(ev.path, ReadObservationKind.ERROR, ev.ts_ns, ev.pid))
        elif ev.kind == TraceEventKind.MAP:
            assert ev.path is not None
            observations.append(ReadObservation(ev.path, ReadObservationKind.MAP, ev.ts_ns, ev.pid))
        else:
            out.append(ev)
    return NormalizedTrace(events=tuple(out), read_evidence=semantics, observations=tuple(observations))


def unexplained_observations(
    normalized: NormalizedTrace,
) -> dict[str, dict[ReadObservationKind, int]]:
    """Per raw path, observation kinds (with earliest ts) for paths WITHOUT any exact read edge."""
    if not normalized.observations:
        return {}
    read_paths: set[str] = set()
    for ev in normalized.events:
        if ev.path is not None and (
            ev.kind == TraceEventKind.EXEC
            or (ev.kind == TraceEventKind.OPEN and ev.mode in (AccessMode.READ, AccessMode.EXEC))
        ):
            read_paths.add(posixpath.normpath(ev.path))
    out: dict[str, dict[ReadObservationKind, int]] = {}
    for obs in normalized.observations:
        p = posixpath.normpath(obs.path)
        if p in read_paths:
            continue
        kinds = out.setdefault(p, {})
        prev = kinds.get(obs.kind)
        if prev is None or obs.ts_ns < prev:
            kinds[obs.kind] = obs.ts_ns
    return out
