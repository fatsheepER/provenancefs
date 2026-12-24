"""SQLite WAL v2 storage engine for ProvenanceFS v2.

Unifies:
- Tier 1 (Source): chunk-deduplicated zlib/raw blobs in SQLite (`blobs` + `chunks`)
- Tier 2 (Artifact): host-side Btrfs FICLONE CAS (`cas/sha256/aa/bb/<sha256>`) with
  lightweight metadata pointers `(path, version, tier=2, sha256, size, mtime_ns)` in SQLite
- Tier 3 (Scratch): excluded completely from SQLite versions, nodes, events, and lineage;
  served from per-session local host scratch directories.

Canonical path convention:
- Root directory is `"/"`.
- All other workspace paths are normalized workspace-relative POSIX paths without a
  leading slash (e.g. `"src/app.py"`, `"results/walk.npz"`), matching
  `pf_core.contracts.normalize_relpath` and `pf_core.observer`.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import stat
import tempfile
import time
import tomllib
import zlib
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, Literal, overload

from .cas import CasGcResult, CasPutResult, CasStore, try_ficlone
from .contracts import (
    HANDLE_NUMBERING_MODE_LEGACY,
    HANDLE_NUMBERING_MODE_META_KEY,
    HANDLE_NUMBERING_MODE_SPLIT_V1,
    SHARED_DIRNAME,
    STORE_SCHEMA_VERSION,
    CasObjectRef,
    PolicySource,
    Tier,
    VersionedPathRef,
    format_version_handle,
    normalize_relpath,
    validate_identifier,
    validate_sha256,
)
from .plugin_api import (
    PluginRegistry,
    SymbolDelta,
    TestCaseOutcome,
    TestCaseStatus,
    TestParseResult,
    Verification,
    get_default_registry,
)
from .policy import REPO_POLICY_RELPATH, PolicyEngine, PolicyLayer, load_pf_toml_file, parse_pf_toml

logger = logging.getLogger(__name__)

CHUNK_SIZE = 1024 * 1024  # 1 MiB chunking for Tier 1 blobs
COMPRESSION_RAW = 0
COMPRESSION_ZLIB = 1
ZLIB_LEVEL = 6
USER_VERSION = 2

SEED_SCRATCH_DIRNAME = "seed_scratch"
SEED_SCRATCH_MANIFEST_FILENAME = "seed_scratch_manifest.json"
_SCRATCH_COPY_CHUNK_SIZE = 1024 * 1024  # 1 MiB fallback copy buffer

SESSION_STATUSES = frozenset({"active", "done", "superseded"})

SCHEMA_V2 = """
CREATE TABLE store_meta(
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE blobs(
    sha256 TEXT PRIMARY KEY,
    size INTEGER NOT NULL
);

CREATE TABLE chunks(
    sha256 TEXT NOT NULL REFERENCES blobs(sha256),
    idx INTEGER NOT NULL,
    data BLOB NOT NULL,
    encoding INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(sha256, idx)
);

CREATE TABLE versions(
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    version INTEGER NOT NULL,
    tier INTEGER NOT NULL CHECK(tier IN (1, 2)),
    mode INTEGER NOT NULL,
    sha256 TEXT,
    size INTEGER NOT NULL DEFAULT 0,
    mtime_ns INTEGER NOT NULL,
    previous INTEGER REFERENCES versions(id),
    author TEXT,
    trunk_version INTEGER,
    draft_seq INTEGER,
    UNIQUE(path, version)
);
CREATE INDEX versions_path_version ON versions(path, version);
CREATE INDEX versions_tier_sha256 ON versions(tier, sha256);
CREATE UNIQUE INDEX versions_path_trunk_version
    ON versions(path, trunk_version) WHERE trunk_version IS NOT NULL;
CREATE UNIQUE INDEX versions_author_path_draft_seq
    ON versions(author, path, draft_seq) WHERE draft_seq IS NOT NULL;

CREATE TABLE publications(
    id INTEGER PRIMARY KEY,
    session TEXT,
    reason TEXT NOT NULL DEFAULT '',
    parent_pub INTEGER REFERENCES publications(id),
    origin TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE history(
    publication INTEGER NOT NULL REFERENCES publications(id),
    path TEXT NOT NULL,
    version INTEGER NOT NULL REFERENCES versions(id),
    note TEXT,
    PRIMARY KEY(publication, path)
);
CREATE INDEX history_path ON history(path, publication);

CREATE TABLE sessions(
    id TEXT PRIMARY KEY,
    worker_id TEXT,
    dispatch INTEGER NOT NULL REFERENCES publications(id),
    basis INTEGER NOT NULL REFERENCES publications(id),
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL
);

CREATE TABLE nodes(
    id INTEGER PRIMARY KEY,
    session TEXT NOT NULL REFERENCES sessions(id),
    path TEXT,
    parent TEXT,
    version INTEGER NOT NULL REFERENCES versions(id),
    UNIQUE(session, path)
);
CREATE INDEX nodes_children ON nodes(session, parent);
CREATE INDEX nodes_version ON nodes(version);

CREATE TABLE changes(
    session TEXT NOT NULL REFERENCES sessions(id),
    path TEXT NOT NULL,
    version INTEGER NOT NULL REFERENCES versions(id),
    base INTEGER REFERENCES versions(id),
    draft_cycle_id TEXT,
    PRIMARY KEY(session, path)
);

CREATE TABLE events(
    id INTEGER PRIMARY KEY,
    session TEXT NOT NULL REFERENCES sessions(id),
    op TEXT NOT NULL,
    path TEXT NOT NULL,
    version INTEGER REFERENCES versions(id),
    basis INTEGER REFERENCES publications(id),
    pid INTEGER,
    command_id TEXT,
    offset INTEGER,
    length INTEGER,
    range_hash TEXT,
    detached INTEGER NOT NULL DEFAULT 0,
    ts_ns INTEGER NOT NULL
);
CREATE INDEX events_by_session ON events(session, id);

CREATE TABLE activities(
    act_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    cmd TEXT NOT NULL,
    cwd TEXT NOT NULL,
    exit_code INTEGER,
    duration_ms INTEGER,
    trace_overhead_ms INTEGER,
    started_ns INTEGER NOT NULL,
    ended_ns INTEGER,
    read_evidence TEXT,
    input_completeness TEXT,
    workspace_scope TEXT
);
CREATE INDEX activities_session ON activities(session_id, started_ns);

CREATE TABLE pf_activity_reads(
    act_id TEXT NOT NULL REFERENCES activities(act_id),
    path TEXT NOT NULL,
    version INTEGER NOT NULL REFERENCES versions(id),
    first_read_ns INTEGER,
    PRIMARY KEY(act_id, path, version)
);
CREATE INDEX pf_activity_reads_path ON pf_activity_reads(path, version);

CREATE TABLE pf_activity_writes(
    act_id TEXT NOT NULL REFERENCES activities(act_id),
    path TEXT NOT NULL,
    version INTEGER NOT NULL REFERENCES versions(id),
    write_done_ns INTEGER,
    exact_causal INTEGER,
    input_group TEXT,
    PRIMARY KEY(act_id, path, version)
);
CREATE INDEX pf_activity_writes_path ON pf_activity_writes(path, version);

CREATE TABLE IF NOT EXISTS pf_artifact_inputs(
    act_id TEXT NOT NULL REFERENCES activities(act_id),
    artifact_path TEXT NOT NULL,
    artifact_version INTEGER NOT NULL REFERENCES versions(id),
    input_path TEXT NOT NULL,
    input_version INTEGER NOT NULL REFERENCES versions(id),
    PRIMARY KEY(act_id, artifact_path, artifact_version, input_path, input_version)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS pf_artifact_inputs_input
    ON pf_artifact_inputs(input_path, input_version);

CREATE TABLE IF NOT EXISTS pf_artifact_input_groups(
    act_id TEXT NOT NULL REFERENCES activities(act_id),
    input_group TEXT NOT NULL,
    input_path TEXT NOT NULL,
    input_version INTEGER NOT NULL REFERENCES versions(id),
    PRIMARY KEY(act_id, input_group, input_path, input_version)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS pf_artifact_input_groups_input
    ON pf_artifact_input_groups(input_path, input_version);

CREATE TABLE IF NOT EXISTS pf_test_inputs(
    act_id TEXT NOT NULL,
    test_group TEXT NOT NULL,
    input_path TEXT NOT NULL,
    input_version INTEGER NOT NULL,
    PRIMARY KEY(act_id, test_group, input_path, input_version)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS pf_test_inputs_input
    ON pf_test_inputs(input_path, input_version);

-- Read evidence that did not produce an exact read edge (open-only, EOF, failed read, mmap,
-- read with unprovable file identity); `version` is the pre-command version when known.
CREATE TABLE IF NOT EXISTS pf_activity_read_observations(
    act_id TEXT NOT NULL REFERENCES activities(act_id),
    path TEXT NOT NULL,
    kind TEXT NOT NULL,
    version INTEGER REFERENCES versions(id),
    first_ts_ns INTEGER,
    PRIMARY KEY(act_id, path, kind)
) WITHOUT ROWID;

CREATE TABLE pf_dead_ends(
    dead_end_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    base_pub INTEGER NOT NULL REFERENCES publications(id),
    target_paths TEXT NOT NULL DEFAULT '[]',
    touched_symbols TEXT NOT NULL DEFAULT '[]',
    discarded_versions TEXT,
    last_failed_act_id TEXT,
    last_exit_code INTEGER,
    diff_blob_sha256 TEXT,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX pf_dead_ends_session ON pf_dead_ends(session_id, created_at);

CREATE TABLE IF NOT EXISTS version_semantics(
    version INTEGER PRIMARY KEY REFERENCES versions(id),
    language TEXT,
    added_symbols TEXT NOT NULL DEFAULT '[]',
    modified_symbols TEXT NOT NULL DEFAULT '[]',
    removed_symbols TEXT NOT NULL DEFAULT '[]',
    symbol_ranges TEXT NOT NULL DEFAULT '{}',
    changed_lines TEXT NOT NULL DEFAULT '+0/-0'
);

CREATE TABLE IF NOT EXISTS pf_activity_test_cases(
    act_id TEXT NOT NULL REFERENCES activities(act_id),
    framework TEXT NOT NULL,
    nodeid TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pass', 'fail', 'skip', 'error', 'xfail', 'xpass')),
    duration_ms INTEGER,
    message_head TEXT,
    file_path TEXT,
    test_group TEXT,
    test_ended_ns INTEGER,
    file_complete INTEGER NOT NULL DEFAULT 0,
    scope TEXT NOT NULL DEFAULT 'case',
    suite_key TEXT,
    input_completeness TEXT,
    definition_resolution TEXT,
    workspace_scope TEXT,
    verification TEXT,
    reported_nodeid TEXT,
    PRIMARY KEY(act_id, nodeid)
);
CREATE INDEX IF NOT EXISTS pf_activity_test_cases_nodeid ON pf_activity_test_cases(nodeid, act_id);

CREATE TABLE IF NOT EXISTS pf_merge_parents(
    version INTEGER NOT NULL REFERENCES versions(id),
    parent INTEGER NOT NULL REFERENCES versions(id),
    role TEXT NOT NULL,
    PRIMARY KEY(version, role)
);

CREATE TABLE IF NOT EXISTS pf_conflicts(
    session TEXT NOT NULL REFERENCES sessions(id),
    path TEXT NOT NULL,
    work INTEGER REFERENCES versions(id),
    peer INTEGER REFERENCES versions(id),
    detail TEXT NOT NULL,
    PRIMARY KEY(session, path)
);

CREATE TABLE IF NOT EXISTS file_notes(
    version INTEGER NOT NULL REFERENCES versions(id),
    session TEXT NOT NULL REFERENCES sessions(id),
    note TEXT NOT NULL,
    PRIMARY KEY(version, session)
);

CREATE TABLE IF NOT EXISTS pf_activity_outputs(
    act_id TEXT PRIMARY KEY REFERENCES activities(act_id),
    stdout_sha256 TEXT,
    stderr_sha256 TEXT,
    stdout_tail TEXT NOT NULL DEFAULT '',
    stderr_tail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS named_touches(
    session TEXT NOT NULL REFERENCES sessions(id),
    path TEXT NOT NULL,
    version INTEGER NOT NULL REFERENCES versions(id),
    PRIMARY KEY(session, path, version)
);

CREATE TABLE IF NOT EXISTS pf_notice_deliveries(
    session TEXT NOT NULL REFERENCES sessions(id),
    kind TEXT NOT NULL,
    target_key TEXT NOT NULL,
    delivered_at TEXT NOT NULL,
    logical_id TEXT,
    call_id TEXT,
    notice_sha256 TEXT,
    event_id TEXT,
    delivery_state TEXT,
    delivered_at_ns INTEGER,
    PRIMARY KEY(session, kind, target_key)
);
CREATE INDEX IF NOT EXISTS pf_notice_deliveries_event_id
    ON pf_notice_deliveries(event_id);

CREATE TABLE IF NOT EXISTS pf_sync_events(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    from_basis INTEGER NOT NULL,
    to_basis INTEGER NOT NULL,
    pulled_count INTEGER NOT NULL DEFAULT 0,
    merged_count INTEGER NOT NULL DEFAULT 0,
    conflict_count INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL CHECK(state IN ('synced', 'noop', 'conflict')),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS pf_sync_events_session ON pf_sync_events(session_id, id);

CREATE TABLE IF NOT EXISTS pf_conflict_events(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    op TEXT NOT NULL CHECK(op IN ('sync', 'publish')),
    from_basis INTEGER NOT NULL,
    head_pub INTEGER NOT NULL,
    conflict_count INTEGER NOT NULL DEFAULT 0,
    paths_json TEXT NOT NULL DEFAULT '[]',
    kinds_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS pf_conflict_events_session ON pf_conflict_events(session_id, id);

CREATE TABLE IF NOT EXISTS pf_stale_notice_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    cmd TEXT NOT NULL,
    attempt_id TEXT,
    stale_artifacts_count INTEGER NOT NULL,
    stale_tests_count INTEGER NOT NULL,
    created_at REAL NOT NULL,
    event_id TEXT,
    delivery_state TEXT,
    target_fingerprint TEXT,
    delivered_at_ns INTEGER,
    channel TEXT,
    suppressed_count INTEGER,
    ignored_count INTEGER,
    logical_id TEXT,
    call_id TEXT
);
CREATE INDEX IF NOT EXISTS pf_stale_notice_events_session_attempt
    ON pf_stale_notice_events(session_id, attempt_id);
CREATE INDEX IF NOT EXISTS pf_stale_notice_events_event_id
    ON pf_stale_notice_events(event_id);

CREATE TABLE IF NOT EXISTS pf_stale_notice_targets (
    session_id TEXT NOT NULL,
    target_key TEXT NOT NULL,
    basis_act_id TEXT NOT NULL,
    drift_fingerprint TEXT NOT NULL,
    event_id TEXT NOT NULL,
    delivery_state TEXT NOT NULL,
    drifts_json TEXT NOT NULL DEFAULT '[]',
    attempt_id TEXT,
    logical_id TEXT,
    call_id TEXT,
    created_at_ns INTEGER NOT NULL,
    delivered_at_ns INTEGER,
    PRIMARY KEY(session_id, target_key, basis_act_id, drift_fingerprint)
);
CREATE INDEX IF NOT EXISTS pf_stale_notice_targets_event_id
    ON pf_stale_notice_targets(event_id);
CREATE INDEX IF NOT EXISTS pf_stale_notice_targets_session_target
    ON pf_stale_notice_targets(session_id, target_key, basis_act_id);

PRAGMA user_version = 2;
"""

COLLAB_SATELLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS pf_merge_parents(
    version INTEGER NOT NULL REFERENCES versions(id),
    parent INTEGER NOT NULL REFERENCES versions(id),
    role TEXT NOT NULL,
    PRIMARY KEY(version, role)
);

CREATE TABLE IF NOT EXISTS pf_conflicts(
    session TEXT NOT NULL REFERENCES sessions(id),
    path TEXT NOT NULL,
    work INTEGER REFERENCES versions(id),
    peer INTEGER REFERENCES versions(id),
    detail TEXT NOT NULL,
    PRIMARY KEY(session, path)
);

CREATE TABLE IF NOT EXISTS file_notes(
    version INTEGER NOT NULL REFERENCES versions(id),
    session TEXT NOT NULL REFERENCES sessions(id),
    note TEXT NOT NULL,
    PRIMARY KEY(version, session)
);

CREATE TABLE IF NOT EXISTS pf_activity_outputs(
    act_id TEXT PRIMARY KEY REFERENCES activities(act_id),
    stdout_sha256 TEXT,
    stderr_sha256 TEXT,
    stdout_tail TEXT NOT NULL DEFAULT '',
    stderr_tail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS named_touches(
    session TEXT NOT NULL REFERENCES sessions(id),
    path TEXT NOT NULL,
    version INTEGER NOT NULL REFERENCES versions(id),
    PRIMARY KEY(session, path, version)
);

CREATE TABLE IF NOT EXISTS pf_notice_deliveries(
    session TEXT NOT NULL REFERENCES sessions(id),
    kind TEXT NOT NULL,
    target_key TEXT NOT NULL,
    delivered_at TEXT NOT NULL,
    logical_id TEXT,
    call_id TEXT,
    notice_sha256 TEXT,
    event_id TEXT,
    delivery_state TEXT,
    delivered_at_ns INTEGER,
    PRIMARY KEY(session, kind, target_key)
);

CREATE TABLE IF NOT EXISTS pf_sync_events(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    from_basis INTEGER NOT NULL,
    to_basis INTEGER NOT NULL,
    pulled_count INTEGER NOT NULL DEFAULT 0,
    merged_count INTEGER NOT NULL DEFAULT 0,
    conflict_count INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL CHECK(state IN ('synced', 'noop', 'conflict')),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS pf_sync_events_session ON pf_sync_events(session_id, id);

CREATE TABLE IF NOT EXISTS pf_conflict_events(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    op TEXT NOT NULL CHECK(op IN ('sync', 'publish')),
    from_basis INTEGER NOT NULL,
    head_pub INTEGER NOT NULL,
    conflict_count INTEGER NOT NULL DEFAULT 0,
    paths_json TEXT NOT NULL DEFAULT '[]',
    kinds_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS pf_conflict_events_session ON pf_conflict_events(session_id, id);

CREATE TABLE IF NOT EXISTS pf_stale_notice_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    cmd TEXT NOT NULL,
    attempt_id TEXT,
    stale_artifacts_count INTEGER NOT NULL,
    stale_tests_count INTEGER NOT NULL,
    created_at REAL NOT NULL,
    event_id TEXT,
    delivery_state TEXT,
    target_fingerprint TEXT,
    delivered_at_ns INTEGER,
    channel TEXT,
    suppressed_count INTEGER,
    ignored_count INTEGER,
    logical_id TEXT,
    call_id TEXT
);
CREATE INDEX IF NOT EXISTS pf_stale_notice_events_session_attempt
    ON pf_stale_notice_events(session_id, attempt_id);

CREATE TABLE IF NOT EXISTS pf_stale_notice_targets (
    session_id TEXT NOT NULL,
    target_key TEXT NOT NULL,
    basis_act_id TEXT NOT NULL,
    drift_fingerprint TEXT NOT NULL,
    event_id TEXT NOT NULL,
    delivery_state TEXT NOT NULL,
    drifts_json TEXT NOT NULL DEFAULT '[]',
    attempt_id TEXT,
    logical_id TEXT,
    call_id TEXT,
    created_at_ns INTEGER NOT NULL,
    delivered_at_ns INTEGER,
    PRIMARY KEY(session_id, target_key, basis_act_id, drift_fingerprint)
);
CREATE INDEX IF NOT EXISTS pf_stale_notice_targets_event_id
    ON pf_stale_notice_targets(event_id);
CREATE INDEX IF NOT EXISTS pf_stale_notice_targets_session_target
    ON pf_stale_notice_targets(session_id, target_key, basis_act_id);
"""

PLUGIN_SATELLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS version_semantics(
    version INTEGER PRIMARY KEY REFERENCES versions(id),
    language TEXT,
    added_symbols TEXT NOT NULL DEFAULT '[]',
    modified_symbols TEXT NOT NULL DEFAULT '[]',
    removed_symbols TEXT NOT NULL DEFAULT '[]',
    symbol_ranges TEXT NOT NULL DEFAULT '{}',
    changed_lines TEXT NOT NULL DEFAULT '+0/-0'
);

CREATE TABLE IF NOT EXISTS pf_activity_test_cases(
    act_id TEXT NOT NULL REFERENCES activities(act_id),
    framework TEXT NOT NULL,
    nodeid TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pass', 'fail', 'skip', 'error', 'xfail', 'xpass')),
    duration_ms INTEGER,
    message_head TEXT,
    file_path TEXT,
    test_group TEXT,
    test_ended_ns INTEGER,
    file_complete INTEGER NOT NULL DEFAULT 0,
    scope TEXT NOT NULL DEFAULT 'case',
    suite_key TEXT,
    input_completeness TEXT,
    definition_resolution TEXT,
    workspace_scope TEXT,
    verification TEXT,
    reported_nodeid TEXT,
    PRIMARY KEY(act_id, nodeid)
);
CREATE INDEX IF NOT EXISTS pf_activity_test_cases_nodeid ON pf_activity_test_cases(nodeid, act_id);
"""

LINEAGE_SATELLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS pf_artifact_inputs(
    act_id TEXT NOT NULL REFERENCES activities(act_id),
    artifact_path TEXT NOT NULL,
    artifact_version INTEGER NOT NULL REFERENCES versions(id),
    input_path TEXT NOT NULL,
    input_version INTEGER NOT NULL REFERENCES versions(id),
    PRIMARY KEY(act_id, artifact_path, artifact_version, input_path, input_version)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS pf_artifact_inputs_input
    ON pf_artifact_inputs(input_path, input_version);

CREATE TABLE IF NOT EXISTS pf_artifact_input_groups(
    act_id TEXT NOT NULL REFERENCES activities(act_id),
    input_group TEXT NOT NULL,
    input_path TEXT NOT NULL,
    input_version INTEGER NOT NULL REFERENCES versions(id),
    PRIMARY KEY(act_id, input_group, input_path, input_version)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS pf_artifact_input_groups_input
    ON pf_artifact_input_groups(input_path, input_version);

CREATE TABLE IF NOT EXISTS pf_test_inputs(
    act_id TEXT NOT NULL,
    test_group TEXT NOT NULL,
    input_path TEXT NOT NULL,
    input_version INTEGER NOT NULL,
    PRIMARY KEY(act_id, test_group, input_path, input_version)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS pf_test_inputs_input
    ON pf_test_inputs(input_path, input_version);

-- Read evidence that did not produce an exact read edge (open-only, EOF, failed read, mmap,
-- read with unprovable file identity); `version` is the pre-command version when known.
CREATE TABLE IF NOT EXISTS pf_activity_read_observations(
    act_id TEXT NOT NULL REFERENCES activities(act_id),
    path TEXT NOT NULL,
    kind TEXT NOT NULL,
    version INTEGER REFERENCES versions(id),
    first_ts_ns INTEGER,
    PRIMARY KEY(act_id, path, kind)
) WITHOUT ROWID;
"""


class CasObjectMissingError(FileNotFoundError):
    """Raised when a Tier 2 version's CAS backing file has been garbage-collected or is absent."""

    def __init__(self, version_id: int | None, path: str | None, sha256: str | None) -> None:
        self.version_id = version_id
        self.path = path
        self.sha256 = sha256
        super().__init__(
            f"Tier 2 CAS object missing for version={version_id} path={path!r} sha256={sha256!r}"
        )


@dataclass(frozen=True, slots=True)
class TrunkOverlayResult:
    """Result of atomically overlaying a host directory onto PF trunk."""

    applied: bool
    applied_files: tuple[str, ...] = ()
    overwritten_files: tuple[str, ...] = ()
    skipped_files: tuple[str, ...] = ()
    tracked_paths: tuple[str, ...] = ()
    policy_changed: bool = False
    publication_before: int | None = None
    publication_after: int | None = None
    trunk_advanced: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": bool(self.applied),
            "applied_files": list(self.applied_files),
            "overwritten_files": list(self.overwritten_files),
            "skipped_files": list(self.skipped_files),
            "tracked_paths": list(self.tracked_paths),
            "policy_changed": bool(self.policy_changed),
            "publication_before": self.publication_before,
            "publication_after": self.publication_after,
            "trunk_advanced": bool(self.trunk_advanced),
        }


def _is_within_root(candidate: Path, root: Path) -> bool:
    return candidate == root or root in candidate.parents


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def fail(code: int, path: object = "") -> None:
    """Raise a POSIX `OSError` with `errno` code."""
    raise OSError(code, os.strerror(code), str(path))


def path_key(path: str) -> str:
    """Normalize a FUSE or workspace path to canonical store key (`"/"` or relative POSIX path)."""
    if not isinstance(path, str) or not path or "\x00" in path:
        fail(errno.EINVAL, path)
    if path == "/":
        return "/"
    if path.startswith("//"):
        fail(errno.EINVAL, path)
    try:
        return normalize_relpath(path)
    except ValueError:
        fail(errno.EINVAL, path)
        raise  # pragma: no cover


def parent_path(path: str) -> str | None:
    """Return canonical parent key for a canonical store path."""
    if path == "/":
        return None
    if "/" not in path:
        return "/"
    return path.rsplit("/", 1)[0]


def child_path(parent: str, name: str) -> str:
    """Join a canonical parent key and child basename."""
    if parent == "/":
        return name
    return f"{parent}/{name}"


def basename_of(path: str) -> str:
    if path == "/":
        return ""
    return path.rsplit("/", 1)[-1]


def check_relative_symlink(path: str, target: str) -> None:
    """Validate that a relative symlink does not escape the workspace root."""
    rel = path_key(path)
    depth = 0 if rel == "/" else rel.count("/")
    seen_name = False
    if not target or target.startswith("/"):
        fail(errno.EPERM, path)
    for part in target.split("/"):
        if part == "..":
            if seen_name or depth == 0:
                fail(errno.EPERM, path)
            depth -= 1
        elif part not in ("", "."):
            seen_name = True


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_stream(stream: BinaryIO) -> tuple[str, int]:
    checksum = hashlib.sha256()
    total = 0
    while True:
        chunk = stream.read(CHUNK_SIZE)
        if not chunk:
            break
        checksum.update(chunk)
        total += len(chunk)
    return checksum.hexdigest(), total


def _decode_chunk(data: bytes, encoding: int) -> bytes:
    if encoding == COMPRESSION_ZLIB:
        return zlib.decompress(data)
    if encoding == COMPRESSION_RAW:
        return bytes(data)
    raise ValueError(f"unsupported PF chunk encoding: {encoding}")


def _safe_session_name(session: str) -> str:
    return validate_identifier(session, field_name="session")


def _unlink_force(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        with suppress(OSError):
            path.chmod(0o600)
        path.unlink(missing_ok=True)


def _rmtree_force(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or not path.is_dir():
        _unlink_force(path)
        return

    def _onexc(func: Any, target: str, _exc: BaseException) -> None:
        with suppress(OSError):
            os.chmod(target, 0o700)
        with suppress(OSError):
            os.chmod(os.path.dirname(target), 0o700)
        func(target)

    shutil.rmtree(path, onexc=_onexc)


def _resolve_host_task_layer(host_task_policy: PolicyLayer | str | Path | None) -> PolicyLayer | None:
    if host_task_policy is None:
        return None
    if isinstance(host_task_policy, PolicyLayer):
        return host_task_policy
    return load_pf_toml_file(host_task_policy, source=PolicySource.HOST_TASK)


def _is_vcs_git_path(relpath: str) -> bool:
    return relpath == ".git" or relpath.endswith("/.git")


def _write_all_fd(fd: int, buf: bytes) -> None:
    view = memoryview(buf)
    written = 0
    total = len(view)
    while written < total:
        n = os.write(fd, view[written:])
        if n <= 0:
            raise OSError(errno.EIO, "short write while copying scratch file")
        written += n


def _clone_file_reflink(
    src: Path,
    dst: Path,
    st: os.stat_result,
    *,
    prefer_reflink: bool = True,
) -> bool:
    """Copy a regular file preferring Linux Btrfs `ioctl(FICLONE)` with clean copy fallback."""
    used_reflink = False
    src_fd = os.open(src, os.O_RDONLY)
    try:
        dst_fd = os.open(dst, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            if prefer_reflink and st.st_size > 0:
                used_reflink = try_ficlone(src_fd, dst_fd)
            if not used_reflink and st.st_size > 0:
                while True:
                    chunk = os.read(src_fd, _SCRATCH_COPY_CHUNK_SIZE)
                    if not chunk:
                        break
                    _write_all_fd(dst_fd, chunk)
            with suppress(OSError):
                os.fchmod(dst_fd, stat.S_IMODE(st.st_mode))
            with suppress(OSError):
                os.utime(dst_fd, ns=(st.st_atime_ns, st.st_mtime_ns))
        finally:
            os.close(dst_fd)
    finally:
        os.close(src_fd)
    return used_reflink


def _clone_entry_reflink(
    src: Path,
    dst: Path,
    *,
    prefer_reflink: bool = True,
) -> dict[str, int]:
    """Clone a file, symlink, or directory subtree using O(1) `FICLONE` with copy fallback."""
    counts = {
        "dirs": 0,
        "files": 0,
        "symlinks": 0,
        "ficlone_files": 0,
        "copy_files": 0,
    }
    root_st = os.lstat(src)
    if stat.S_ISLNK(root_st.st_mode):
        dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            _unlink_force(dst)
        os.symlink(os.readlink(src), dst)
        counts["symlinks"] += 1
        return counts
    if stat.S_ISREG(root_st.st_mode):
        dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            _unlink_force(dst)
        used_reflink = _clone_file_reflink(src, dst, root_st, prefer_reflink=prefer_reflink)
        counts["files"] += 1
        counts["ficlone_files" if used_reflink else "copy_files"] += 1
        return counts
    if not stat.S_ISDIR(root_st.st_mode):
        return counts

    dir_finalize: list[tuple[Path, os.stat_result]] = []
    stack: list[tuple[Path, Path, os.stat_result]] = [(src, dst, root_st)]
    while stack:
        cur_src, cur_dst, cur_st = stack.pop()
        cur_dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        if cur_dst.is_symlink() or (cur_dst.exists() and not cur_dst.is_dir()):
            _unlink_force(cur_dst)
        cur_dst.mkdir(mode=0o755, exist_ok=True)
        with suppress(OSError):
            os.chmod(cur_dst, stat.S_IMODE(cur_st.st_mode) | 0o700)
        counts["dirs"] += 1
        dir_finalize.append((cur_dst, cur_st))

        with os.scandir(cur_src) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            child_src = Path(entry.path)
            child_dst = cur_dst / entry.name
            child_st = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(child_st.st_mode):
                if child_dst.exists() or child_dst.is_symlink():
                    _unlink_force(child_dst)
                os.symlink(os.readlink(child_src), child_dst)
                counts["symlinks"] += 1
            elif stat.S_ISDIR(child_st.st_mode):
                stack.append((child_src, child_dst, child_st))
            elif stat.S_ISREG(child_st.st_mode):
                if child_dst.exists() or child_dst.is_symlink():
                    _unlink_force(child_dst)
                used_reflink = _clone_file_reflink(
                    child_src,
                    child_dst,
                    child_st,
                    prefer_reflink=prefer_reflink,
                )
                counts["files"] += 1
                counts["ficlone_files" if used_reflink else "copy_files"] += 1

    # Restore exact directory permissions & timestamps bottom-up so read-only dirs stay intact.
    for cur_dst, cur_st in reversed(dir_finalize):
        with suppress(OSError):
            os.utime(cur_dst, ns=(cur_st.st_atime_ns, cur_st.st_mtime_ns))
        with suppress(OSError):
            os.chmod(cur_dst, stat.S_IMODE(cur_st.st_mode))
    return counts


class Store:
    """Host-side ProvenanceFS v2 store backed by SQLite WAL + Btrfs FICLONE CAS."""

    def __init__(
        self,
        database: str | Path,
        *,
        create: bool = False,
        read_only: bool = False,
        max_cache_bytes: int = 64 * 1024 * 1024,
        sessions_root: str | Path | None = None,
        host_task_policy: PolicyLayer | str | Path | None = None,
        plugins: PluginRegistry | None = None,
    ) -> None:
        self.path = Path(database).resolve()
        self.state_dir = self.path.parent
        self._read_only = read_only
        self._max_cache_bytes = max_cache_bytes
        self._chunk_cache: OrderedDict[tuple[str, int], bytes] = OrderedDict()
        self._cache_bytes = 0
        self._write_epoch = 0
        self._closed = False
        self._handle_numbering_mode: str | None = None
        self._has_changes_draft_cycle_id: bool | None = None
        self._has_notice_delivery_state: bool | None = None
        self._has_stale_notice_targets: bool | None = None
        self._active_tx_exit_stack: ExitStack | None = None
        self._active_tx_has_cas_guard = False
        self._host_task_layer = _resolve_host_task_layer(host_task_policy)
        self._plugins = plugins
        self._sessions_root = (
            Path(sessions_root).resolve() if sessions_root is not None else (self.state_dir / "sessions")
        )
        self.cas = CasStore(self.state_dir)

        mode = "ro" if read_only else "rwc" if create else "rw"
        self.db = sqlite3.connect(
            f"{self.path.as_uri()}?mode={mode}",
            uri=True,
            isolation_level=None,
            timeout=30.0,
            check_same_thread=False,
        )
        self.db.row_factory = sqlite3.Row
        self.db.create_function("pf_parent", 1, parent_path, deterministic=True)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA busy_timeout=30000")

        if not create:
            uv = self.db.execute("PRAGMA user_version").fetchone()[0]
            if uv != USER_VERSION:
                self.db.close()
                raise ValueError(f"unsupported or uninitialized PF v2 store (user_version={uv}, expected {USER_VERSION})")
            if read_only:
                self.db.execute("PRAGMA query_only=ON")
            else:
                mode_row = self.db.execute("PRAGMA journal_mode").fetchone()
                if mode_row and str(mode_row[0]).lower() == "wal":
                    self.db.execute("PRAGMA synchronous=NORMAL")
                else:
                    self.db.execute("PRAGMA synchronous=FULL")
                self._migrate_schema()

    @property
    def plugins(self) -> PluginRegistry:
        return self._plugins if self._plugins is not None else get_default_registry()

    def ensure_plugin_tables(self) -> None:
        """Idempotently ensure optional plugin satellite tables exist on writable v2 stores."""
        if self._read_only:
            return
        self.db.executescript(PLUGIN_SATELLITE_SCHEMA)

    def ensure_collab_tables(self) -> None:
        """Idempotently ensure collaboration, merge, notes, and notice tables exist on writable v2 stores."""
        if self._read_only:
            return
        self.db.executescript(COLLAB_SATELLITE_SCHEMA)
        for table, column, col_type in (
            ("pf_notice_deliveries", "logical_id", "TEXT"),
            ("pf_notice_deliveries", "call_id", "TEXT"),
            ("pf_notice_deliveries", "notice_sha256", "TEXT"),
            ("pf_notice_deliveries", "event_id", "TEXT"),
            ("pf_notice_deliveries", "delivery_state", "TEXT"),
            ("pf_notice_deliveries", "delivered_at_ns", "INTEGER"),
            ("pf_stale_notice_events", "event_id", "TEXT"),
            ("pf_stale_notice_events", "delivery_state", "TEXT"),
            ("pf_stale_notice_events", "target_fingerprint", "TEXT"),
            ("pf_stale_notice_events", "delivered_at_ns", "INTEGER"),
            ("pf_stale_notice_events", "channel", "TEXT"),
            ("pf_stale_notice_events", "suppressed_count", "INTEGER"),
            ("pf_stale_notice_events", "ignored_count", "INTEGER"),
            ("pf_stale_notice_events", "logical_id", "TEXT"),
            ("pf_stale_notice_events", "call_id", "TEXT"),
        ):
            cols = {
                str(row["name"])
                for row in self.db.execute(f"PRAGMA table_info({table})").fetchall()
            }
            if cols and column not in cols:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS pf_notice_deliveries_event_id "
            "ON pf_notice_deliveries(event_id)"
        )
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS pf_stale_notice_events_event_id "
            "ON pf_stale_notice_events(event_id)"
        )
        self._has_notice_delivery_state = None
        self._has_stale_notice_targets = None
        if self.db.execute("SELECT 1 FROM pf_conflict_events LIMIT 1").fetchone() is None:
            sync_conflicts = self.db.execute(
                """
                SELECT session_id, from_basis, to_basis, conflict_count, created_at
                FROM pf_sync_events
                WHERE state = 'conflict'
                ORDER BY id ASC
                """
            ).fetchall()
            if sync_conflicts:
                with self.transaction(invalidate_meta=False):
                    if self.db.execute("SELECT 1 FROM pf_conflict_events LIMIT 1").fetchone() is None:
                        self.db.executemany(
                            """
                            INSERT INTO pf_conflict_events(
                                session_id, op, from_basis, head_pub,
                                conflict_count, paths_json, kinds_json, created_at
                            ) VALUES(?, 'sync', ?, ?, ?, '[]', '[]', ?)
                            """,
                            [
                                (
                                    str(r["session_id"]),
                                    int(r["from_basis"]),
                                    int(r["to_basis"]),
                                    int(r["conflict_count"]),
                                    str(r["created_at"]),
                                )
                                for r in sync_conflicts
                            ],
                        )

    def _migrate_schema(self) -> None:
        """Idempotently migrate writable v2 stores to the current satellite & lineage schema."""
        self.ensure_plugin_tables()
        self.ensure_collab_tables()
        self.ensure_lineage_columns()
        self.ensure_handle_columns()

    def ensure_handle_columns(self) -> None:
        """Idempotently add split-handle columns and partial unique indexes on writable v2 stores.

        Intentionally does NOT set `handle_numbering_mode = 'split_v1'` in `store_meta` so
        historical / `--resume` stores continue operating cleanly in `'legacy'` mode.
        """
        if self._read_only:
            return
        cols = {
            str(row["name"])
            for row in self.db.execute("PRAGMA table_info(versions)").fetchall()
        }
        for column, col_type in (
            ("trunk_version", "INTEGER"),
            ("draft_seq", "INTEGER"),
        ):
            if cols and column not in cols:
                self.db.execute(f"ALTER TABLE versions ADD COLUMN {column} {col_type}")
        self.db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS versions_path_trunk_version "
            "ON versions(path, trunk_version) WHERE trunk_version IS NOT NULL"
        )
        self.db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS versions_author_path_draft_seq "
            "ON versions(author, path, draft_seq) WHERE draft_seq IS NOT NULL"
        )

    @property
    def handle_numbering_mode(self) -> str:
        """Return `'split_v1'` for newly initialized stores or `'legacy'` for historical stores."""
        if self._handle_numbering_mode is not None:
            return self._handle_numbering_mode
        try:
            row = self.db.execute(
                "SELECT value FROM store_meta WHERE key = ?",
                (HANDLE_NUMBERING_MODE_META_KEY,),
            ).fetchone()
        except sqlite3.OperationalError:
            return HANDLE_NUMBERING_MODE_LEGACY
        mode = str(row["value"]) if row is not None and row["value"] else HANDLE_NUMBERING_MODE_LEGACY
        if mode != HANDLE_NUMBERING_MODE_SPLIT_V1:
            mode = HANDLE_NUMBERING_MODE_LEGACY
        self._handle_numbering_mode = mode
        return mode

    @property
    def is_split_handle_mode(self) -> bool:
        return self.handle_numbering_mode == HANDLE_NUMBERING_MODE_SPLIT_V1

    def version_handle_cols(self, alias: str = "v", *, prefix: str = "") -> str:
        """Return SQL SELECT projection for split-handle columns, safe on legacy read-only DBs."""
        if self.is_split_handle_mode:
            if prefix:
                return f"{alias}.trunk_version AS {prefix}trunk_version, {alias}.draft_seq AS {prefix}draft_seq"
            return f"{alias}.trunk_version, {alias}.draft_seq"
        if prefix:
            return f"NULL AS {prefix}trunk_version, NULL AS {prefix}draft_seq"
        return "NULL AS trunk_version, NULL AS draft_seq"

    def resolve_display_version(
        self,
        version: int,
        trunk_version: int | None = None,
        draft_seq: int | None = None,
    ) -> tuple[int, bool]:
        """Resolve `(display_version, is_draft)` for a version row under the store's numbering mode."""
        if not self.is_split_handle_mode:
            return int(version), False
        if trunk_version is not None:
            return int(trunk_version), False
        if draft_seq is not None:
            return int(draft_seq), True
        return int(version), False

    def resolve_row_display_version(
        self,
        row: sqlite3.Row | dict[str, Any],
        *,
        version_col: str = "version",
        trunk_col: str = "trunk_version",
        draft_col: str = "draft_seq",
    ) -> tuple[int, bool]:
        """Resolve `(display_version, is_draft)` from a SQLite row or snapshot dict."""
        if not self.is_split_handle_mode:
            return int(row[version_col]), False
        try:
            tv = row[trunk_col]
        except (KeyError, IndexError):
            tv = None
        if tv is not None:
            return int(tv), False
        try:
            ds = row[draft_col]
        except (KeyError, IndexError):
            ds = None
        if ds is not None:
            return int(ds), True
        return int(row[version_col]), False

    def format_row_handle(
        self,
        row: sqlite3.Row | dict[str, Any],
        *,
        path: str | None = None,
        path_col: str = "path",
        version_col: str = "version",
        trunk_col: str = "trunk_version",
        draft_col: str = "draft_seq",
    ) -> str:
        """Format the canonical handle (`path@vN` or `path@~N`) for a `versions` row."""
        rel = path if path is not None else str(row[path_col])
        if isinstance(row, dict) and row.get("pending"):
            return rel
        disp_ver, is_draft = self.resolve_row_display_version(
            row,
            version_col=version_col,
            trunk_col=trunk_col,
            draft_col=draft_col,
        )
        return format_version_handle(rel, disp_ver, is_draft=is_draft)

    def format_version_id_handle(self, version_id: int) -> str:
        """Query `versions` by `id` and format its canonical handle (`path@vN` or `path@~N`)."""
        cols = self.version_handle_cols("v")
        row = self.db.execute(
            f"SELECT v.path, v.version, {cols} FROM versions v WHERE v.id = ?",
            (int(version_id),),
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown version id: {version_id}")
        return self.format_row_handle(row)

    def has_changes_draft_cycle_id(self) -> bool:
        """Return True iff `changes.draft_cycle_id` exists (zero DDL, safe on legacy read-only stores)."""
        if self._has_changes_draft_cycle_id is not None:
            return self._has_changes_draft_cycle_id
        cols = {
            str(row["name"])
            for row in self.db.execute("PRAGMA table_info(changes)").fetchall()
        }
        self._has_changes_draft_cycle_id = "draft_cycle_id" in cols
        return self._has_changes_draft_cycle_id

    def has_notice_delivery_state_columns(self) -> bool:
        """Return True iff `pf_notice_deliveries` has `delivery_state` & `event_id` (zero DDL)."""
        if self._has_notice_delivery_state is not None:
            return self._has_notice_delivery_state
        cols = {
            str(row["name"])
            for row in self.db.execute("PRAGMA table_info(pf_notice_deliveries)").fetchall()
        }
        self._has_notice_delivery_state = "delivery_state" in cols and "event_id" in cols
        return self._has_notice_delivery_state

    def has_stale_notice_targets_table(self) -> bool:
        """Return True iff `pf_stale_notice_targets` exists (zero DDL, safe on legacy read-only stores)."""
        if self._has_stale_notice_targets is not None:
            return self._has_stale_notice_targets
        row = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pf_stale_notice_targets'"
        ).fetchone()
        self._has_stale_notice_targets = row is not None
        return self._has_stale_notice_targets

    def ensure_lineage_columns(self) -> None:
        """Idempotently add nullable lineage columns and satellite tables on writable v2 stores."""
        if self._read_only:
            return
        self.db.executescript(LINEAGE_SATELLITE_SCHEMA)
        for table, column, col_type in (
            ("changes", "draft_cycle_id", "TEXT"),
            ("pf_dead_ends", "discarded_versions", "TEXT"),
            ("activities", "trace_overhead_ms", "INTEGER"),
            ("activities", "read_evidence", "TEXT"),
            ("activities", "input_completeness", "TEXT"),
            ("activities", "workspace_scope", "TEXT"),
            ("pf_activity_reads", "first_read_ns", "INTEGER"),
            ("pf_activity_writes", "write_done_ns", "INTEGER"),
            ("pf_activity_writes", "exact_causal", "INTEGER"),
            ("pf_activity_writes", "input_group", "TEXT"),
            ("pf_activity_test_cases", "test_group", "TEXT"),
            ("pf_activity_test_cases", "test_ended_ns", "INTEGER"),
            ("pf_activity_test_cases", "file_complete", "INTEGER"),
            ("pf_activity_test_cases", "scope", "TEXT NOT NULL DEFAULT 'case'"),
            ("pf_activity_test_cases", "suite_key", "TEXT"),
            ("pf_activity_test_cases", "input_completeness", "TEXT"),
            ("pf_activity_test_cases", "definition_resolution", "TEXT"),
            ("pf_activity_test_cases", "workspace_scope", "TEXT"),
            ("pf_activity_test_cases", "verification", "TEXT"),
            ("pf_activity_test_cases", "reported_nodeid", "TEXT"),
        ):
            cols = {
                str(row["name"])
                for row in self.db.execute(f"PRAGMA table_info({table})").fetchall()
            }
            if cols and column not in cols:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")
        self._has_changes_draft_cycle_id = None

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.db.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> bool:
        self.close()
        return False

    @property
    def sessions_root(self) -> Path:
        return self._sessions_root

    @property
    def seed_scratch_dir(self) -> Path:
        return self.state_dir / SEED_SCRATCH_DIRNAME

    @property
    def shared_dir(self) -> Path:
        """Trunk-global host directory backing `[shared]` pass-through paths."""
        return self.state_dir / SHARED_DIRNAME

    @property
    def seed_scratch_manifest_path(self) -> Path:
        return self.state_dir / SEED_SCRATCH_MANIFEST_FILENAME

    def seed_scratch_entries(self) -> tuple[str, ...]:
        """Return recorded Tier 3 scratch seed subtrees (zero SQLite storage)."""
        manifest = self.seed_scratch_manifest_path
        if not manifest.is_file():
            return ()
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ()
        raw_entries = payload.get("entries") if isinstance(payload, dict) else None
        if not isinstance(raw_entries, list):
            return ()
        out: list[str] = []
        for item in raw_entries:
            if isinstance(item, str) and item.strip():
                with suppress(ValueError):
                    out.append(normalize_relpath(item))
        return tuple(out)

    def _populate_session_scratch(
        self,
        session: str,
        *,
        prefer_reflink: bool = True,
    ) -> dict[str, int]:
        """Clone recorded seed Tier 3 subtrees into `session_scratch_dir` via FICLONE/fallback."""
        totals = {
            "entries": 0,
            "dirs": 0,
            "files": 0,
            "symlinks": 0,
            "ficlone_files": 0,
            "copy_files": 0,
        }
        entries = self.seed_scratch_entries()
        if not entries or not self.seed_scratch_dir.is_dir():
            return totals
        scratch_root = self.session_scratch_dir(session)
        scratch_root.mkdir(mode=0o755, parents=True, exist_ok=True)
        for rel in entries:
            src = self.seed_scratch_dir / rel
            if not src.exists() and not src.is_symlink():
                continue
            dst = self.scratch_file_path(session, rel)
            stats = _clone_entry_reflink(src, dst, prefer_reflink=prefer_reflink)
            totals["entries"] += 1
            for k in ("dirs", "files", "symlinks", "ficlone_files", "copy_files"):
                totals[k] += stats[k]
        return totals

    @property
    def host_task_layer(self) -> PolicyLayer | None:
        return self._host_task_layer

    def session_dir(self, session: str) -> Path:
        return self._sessions_root / _safe_session_name(session)

    def session_scratch_dir(self, session: str) -> Path:
        return self.session_dir(session) / "scratch"

    def session_staging_dir(self, session: str) -> Path:
        return self.session_dir(session) / "staging"

    def session_detached_dir(self, session: str) -> Path:
        return self.session_dir(session) / "detached"

    def mount_lock_path(self, session: str) -> Path:
        sdir = self.session_dir(session)
        sdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        return sdir / "mount.lock"

    def scratch_file_path(self, session: str, relpath: str) -> Path:
        key = path_key(relpath)
        if key == "/":
            return self.session_scratch_dir(session)
        base = self.session_scratch_dir(session)
        target = base / key
        if not target.is_relative_to(base):
            fail(errno.EINVAL, relpath)
        return target

    def shared_file_path(self, relpath: str) -> Path:
        """Return the host path inside `self.shared_dir` for a workspace-relative `[shared]` path."""
        key = path_key(relpath)
        if key == "/":
            return self.shared_dir
        base = self.shared_dir
        target = base / key
        if not target.is_relative_to(base):
            fail(errno.EINVAL, relpath)
        return target

    def detached_file_path(self, session: str, inode: int) -> Path:
        return self.session_detached_dir(session) / str(int(inode))

    def sync(self, *, truncate: bool = False) -> None:
        if not self._read_only:
            mode = "TRUNCATE" if truncate else "PASSIVE"
            self.db.execute(f"PRAGMA wal_checkpoint({mode})")

    def db_size_bytes(self) -> int:
        """Return total on-disk byte size of store.sqlite3 plus its WAL/SHM files."""
        total = 0
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{self.path}{suffix}")
            with suppress(OSError):
                total += p.stat().st_size
        return total

    @contextmanager
    def read_transaction(self) -> Iterator[None]:
        if self.db.in_transaction:
            yield
            return
        self.db.execute("BEGIN")
        try:
            yield
        finally:
            self.db.rollback()

    def cas_ingest_guard(self) -> AbstractContextManager[None]:
        """Acquire shared CAS lock (`LOCK_SH`) protecting Tier 2 ingest through SQLite commit."""
        return self.cas.ingest_lock()

    @contextmanager
    def transaction(self, *, invalidate_meta: bool = True) -> Iterator[None]:
        if self._read_only:
            raise ValueError("cannot start write transaction on read-only PF store")
        self.db.execute("BEGIN IMMEDIATE")
        tx_exit_stack = ExitStack()
        prev_exit_stack = self._active_tx_exit_stack
        prev_has_cas_guard = self._active_tx_has_cas_guard
        self._active_tx_exit_stack = tx_exit_stack
        self._active_tx_has_cas_guard = False
        try:
            yield
            self.db.commit()
            if invalidate_meta:
                self._write_epoch += 1
        except BaseException:
            self.db.rollback()
            raise
        finally:
            self._active_tx_exit_stack = prev_exit_stack
            self._active_tx_has_cas_guard = prev_has_cas_guard
            tx_exit_stack.close()

    # ------------------------------------------------------------------
    # Initialization (seeding from a workspace directory)
    # ------------------------------------------------------------------

    @classmethod
    def initialize(
        cls,
        database: str | Path,
        source: str | Path,
        origin: str = "seed",
        *,
        host_task_policy: PolicyLayer | str | Path | None = None,
        sessions_root: str | Path | None = None,
        strict_symlinks: bool = False,
        prefer_reflink: bool = True,
        plugins: PluginRegistry | None = None,
    ) -> Store:
        """Create and seed a new ProvenanceFS v2 store from `source` directory."""
        src_root = Path(source).resolve(strict=True)
        db_path = Path(database).resolve()
        if not src_root.is_dir() or db_path.is_relative_to(src_root) or not origin.strip():
            raise ValueError("supply a source directory, a separate database path, and a non-empty origin")
        if db_path.exists():
            fail(errno.EEXIST, db_path)

        db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        host_layer = _resolve_host_task_layer(host_task_policy)

        repo_layer: PolicyLayer | None = None
        repo_pf_toml = src_root / REPO_POLICY_RELPATH
        if repo_pf_toml.is_file() and not repo_pf_toml.is_symlink():
            try:
                repo_layer = load_pf_toml_file(repo_pf_toml, source=PolicySource.REPO_PF_TOML)
            except (tomllib.TOMLDecodeError, ValueError, UnicodeDecodeError) as exc:
                logger.warning(
                    "Invalid repo %s during Store.initialize(%s): %s; falling back to BUILTIN + HOST_TASK policy",
                    REPO_POLICY_RELPATH,
                    src_root,
                    exc,
                )
                repo_layer = None
        policy = PolicyEngine(host_task=host_layer, repo_pf_toml=repo_layer)

        fd, tmp_db = tempfile.mkstemp(prefix=".pf-seed-", dir=db_path.parent)
        os.close(fd)
        store = cls(
            tmp_db,
            create=True,
            sessions_root=sessions_root,
            host_task_policy=host_layer,
        )
        # Ensure CAS writes go directly into final state_dir (`db_path.parent`).
        store.cas.ensure_initialized()
        now_iso = _utc_now_iso()
        seed_scratch_entries: list[str] = []
        seed_shared_entries: list[str] = []
        seed_shared_dirs: list[tuple[str, int, int, int]] = []
        seed_scratch_dir = db_path.parent / SEED_SCRATCH_DIRNAME
        seed_scratch_manifest = db_path.parent / SEED_SCRATCH_MANIFEST_FILENAME
        shared_dir = db_path.parent / SHARED_DIRNAME
        created_shared_dir = False
        linked_final_db = False
        has_shared_negations = any(pat.startswith("!") for pat in policy.shared_patterns)
        positive_shared_prefixes = tuple(
            pat.lstrip("/") for pat in policy.shared_patterns if not pat.startswith("!")
        )

        def _dir_may_have_shared_descendants(rel_dir_path: str) -> bool:
            prefix = f"{rel_dir_path}/"
            return any(pat.startswith(prefix) for pat in positive_shared_prefixes)

        try:
            store.db.execute("PRAGMA journal_mode=WAL")
            store.db.execute("PRAGMA synchronous=NORMAL")
            store.db.executescript(SCHEMA_V2)
            with store.cas_ingest_guard(), store.transaction():
                store.db.executemany(
                    "INSERT INTO store_meta(key, value) VALUES(?, ?)",
                    [
                        ("schema_version", STORE_SCHEMA_VERSION),
                        ("origin", origin),
                        ("created_at", now_iso),
                        (HANDLE_NUMBERING_MODE_META_KEY, HANDLE_NUMBERING_MODE_SPLIT_V1),
                    ],
                )
                store._handle_numbering_mode = HANDLE_NUMBERING_MODE_SPLIT_V1
                pub = store.db.execute(
                    "INSERT INTO publications(session, reason, parent_pub, origin, created_at) VALUES(NULL, ?, NULL, ?, ?)",
                    ("initial seed", origin, now_iso),
                ).lastrowid
                assert pub is not None

                seeded_paths: set[str] = set()
                root_mtime_ns = src_root.stat().st_mtime_ns

                def _add_seeded(
                    key: str,
                    tier: Tier,
                    mode: int,
                    mtime_ns: int,
                    *,
                    sha256: str | None = None,
                    size: int = 0,
                ) -> None:
                    vid = store.create_version(
                        key,
                        tier,
                        mode,
                        mtime_ns,
                        sha256=sha256,
                        size=size,
                        author=None,
                        is_trunk=True,
                    )
                    store.db.execute(
                        "INSERT INTO history(publication, path, version, note) VALUES(?, ?, ?, NULL)",
                        (pub, key, vid),
                    )
                    seeded_paths.add(key)

                def _ensure_seeded_ancestors(rel_path: str, *, skip_untracked: bool = False) -> None:
                    missing: list[str] = []
                    cur = parent_path(rel_path)
                    while cur is not None and cur != "/" and cur not in seeded_paths:
                        if skip_untracked and policy.is_untracked(cur, mode=stat.S_IFDIR | 0o755):
                            break
                        missing.append(cur)
                        cur = parent_path(cur)
                    for anc in reversed(missing):
                        anc_src = src_root / anc
                        if anc_src.is_dir() and not anc_src.is_symlink():
                            anc_st = anc_src.stat()
                            anc_mode = stat.S_IFDIR | stat.S_IMODE(anc_st.st_mode)
                            anc_mtime = anc_st.st_mtime_ns
                        else:
                            anc_mode = stat.S_IFDIR | 0o755
                            anc_mtime = root_mtime_ns
                        _add_seeded(anc, Tier.SOURCE, anc_mode, anc_mtime)

                def _raise_err(err: OSError) -> None:
                    raise err

                for dirpath, dirnames, filenames, dirfd in os.fwalk(src_root, onerror=_raise_err):
                    rel_dir = Path(dirpath).relative_to(src_root)
                    if rel_dir == Path("."):
                        root_st = os.fstat(dirfd)
                        root_mtime_ns = root_st.st_mtime_ns
                        _add_seeded("/", Tier.SOURCE, stat.S_IFDIR | stat.S_IMODE(root_st.st_mode), root_st.st_mtime_ns)

                    # Prune `[shared]` and Tier 3 directories from traversal so untracked trees are never
                    # indexed in SQLite, while recording `[shared]` and non-`.git` scratch subtrees.
                    kept_dirs: list[str] = []
                    for dname in sorted(dirnames):
                        rel = dname if rel_dir == Path(".") else f"{rel_dir.as_posix()}/{dname}"
                        st = os.stat(dname, dir_fd=dirfd, follow_symlinks=False)
                        if stat.S_ISLNK(st.st_mode):
                            # Symlink to dir is handled as a symlink entry, not traversed.
                            filenames.append(dname)
                            continue
                        decision = policy.classify_path(rel, mode=st.st_mode)
                        if decision.is_shared:
                            if not has_shared_negations:
                                seed_shared_entries.append(rel)
                                continue
                            seed_shared_dirs.append((rel, st.st_mode, st.st_atime_ns, st.st_mtime_ns))
                            kept_dirs.append(dname)
                            continue
                        if decision.tier == Tier.SCRATCH:
                            if _dir_may_have_shared_descendants(rel):
                                kept_dirs.append(dname)
                                continue
                            if not _is_vcs_git_path(rel):
                                seed_scratch_entries.append(rel)
                            continue
                        _ensure_seeded_ancestors(rel)
                        _add_seeded(rel, Tier.SOURCE, stat.S_IFDIR | stat.S_IMODE(st.st_mode), st.st_mtime_ns)
                        kept_dirs.append(dname)
                    dirnames[:] = kept_dirs

                    for fname in sorted(set(filenames)):
                        rel = fname if rel_dir == Path(".") else f"{rel_dir.as_posix()}/{fname}"
                        st = os.stat(fname, dir_fd=dirfd, follow_symlinks=False)
                        if stat.S_ISLNK(st.st_mode):
                            if policy.is_shared(rel, mode=st.st_mode):
                                seed_shared_entries.append(rel)
                                continue
                            if policy.is_scratch(rel, mode=st.st_mode):
                                if not _is_vcs_git_path(rel):
                                    seed_scratch_entries.append(rel)
                                continue
                            target = os.readlink(fname, dir_fd=dirfd)
                            if strict_symlinks:
                                check_relative_symlink(rel, target)
                            raw_target = os.fsencode(target)
                            sha, sz = store.ingest_tier1(raw_target)
                            _ensure_seeded_ancestors(rel)
                            _add_seeded(rel, Tier.SOURCE, stat.S_IFLNK | 0o777, st.st_mtime_ns, sha256=sha, size=sz)
                            continue

                        if not stat.S_ISREG(st.st_mode):
                            continue

                        full_src = Path(dirpath) / fname
                        decision = policy.classify_file(rel, full_src, mode=st.st_mode)
                        if decision.is_shared:
                            seed_shared_entries.append(rel)
                            continue
                        if decision.tier == Tier.SCRATCH:
                            if not _is_vcs_git_path(rel):
                                seed_scratch_entries.append(rel)
                            continue
                        _ensure_seeded_ancestors(rel)
                        if decision.tier == Tier.ARTIFACT:
                            put = store.cas.put_file(full_src, prefer_reflink=prefer_reflink)
                            _add_seeded(
                                rel,
                                Tier.ARTIFACT,
                                stat.S_IFREG | stat.S_IMODE(st.st_mode),
                                st.st_mtime_ns,
                                sha256=put.sha256,
                                size=put.size,
                            )
                        else:
                            with full_src.open("rb") as fh:
                                sha, sz = store.ingest_tier1(fh)
                            _add_seeded(
                                rel,
                                Tier.SOURCE,
                                stat.S_IFREG | stat.S_IMODE(st.st_mode),
                                st.st_mtime_ns,
                                sha256=sha,
                                size=sz,
                            )

                # Ensure non-shared parent directories of declared trailing-slash `[shared]` prefixes
                # exist in `versions`/`history` so FUSE can traverse to the shared mount points.
                for prefix in policy.shared_dir_prefixes:
                    _ensure_seeded_ancestors(prefix, skip_untracked=True)
            store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            store.close()

            unique_shared = sorted(set(seed_shared_entries))
            if policy.shared_patterns or unique_shared or seed_shared_dirs or policy.shared_dir_prefixes:
                _rmtree_force(shared_dir)
                shared_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
                created_shared_dir = True
                for rel, dmode, _atime_ns, _mtime_ns in seed_shared_dirs:
                    dst_dir = shared_dir / rel
                    dst_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
                    with suppress(OSError):
                        os.chmod(dst_dir, stat.S_IMODE(dmode) | 0o700)
                for rel in unique_shared:
                    _clone_entry_reflink(
                        src_root / rel,
                        shared_dir / rel,
                        prefer_reflink=prefer_reflink,
                    )
                for rel, dmode, atime_ns, mtime_ns in reversed(seed_shared_dirs):
                    dst_dir = shared_dir / rel
                    with suppress(OSError):
                        os.utime(dst_dir, ns=(atime_ns, mtime_ns))
                    with suppress(OSError):
                        os.chmod(dst_dir, stat.S_IMODE(dmode))
                for prefix in policy.shared_dir_prefixes:
                    prefix_dir = shared_dir / prefix
                    if not prefix_dir.exists() and not prefix_dir.is_symlink():
                        prefix_dir.mkdir(mode=0o755, parents=True, exist_ok=True)

            unique_scratch = sorted(set(seed_scratch_entries))
            if unique_scratch:
                _rmtree_force(seed_scratch_dir)
                seed_scratch_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                for rel in unique_scratch:
                    _clone_entry_reflink(
                        src_root / rel,
                        seed_scratch_dir / rel,
                        prefer_reflink=prefer_reflink,
                    )
                tmp_manifest = db_path.parent / f".{SEED_SCRATCH_MANIFEST_FILENAME}.{os.getpid()}.tmp"
                try:
                    tmp_manifest.write_text(
                        json.dumps({"version": 1, "entries": unique_scratch}, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    os.replace(tmp_manifest, seed_scratch_manifest)
                finally:
                    _unlink_force(tmp_manifest)

            # Clean any empty WAL/SHM sidecars of tmp_db before linking final db_path.
            for suffix in ("-wal", "-shm"):
                Path(f"{tmp_db}{suffix}").unlink(missing_ok=True)
            os.link(tmp_db, db_path)
            linked_final_db = True
        finally:
            store.close()
            for suffix in ("", "-wal", "-shm"):
                Path(f"{tmp_db}{suffix}").unlink(missing_ok=True)
            if not linked_final_db:
                _rmtree_force(seed_scratch_dir)
                _unlink_force(seed_scratch_manifest)
                if created_shared_dir:
                    _rmtree_force(shared_dir)

        return cls(db_path, sessions_root=sessions_root, host_task_policy=host_layer, plugins=plugins)

    # ------------------------------------------------------------------
    # Tier 1 chunked blob storage + LRU cache
    # ------------------------------------------------------------------

    def ingest_tier1(self, data_or_stream: bytes | bytearray | memoryview | BinaryIO) -> tuple[str, int]:
        """Store Tier 1 bytes/stream into chunk-deduplicated SQLite `blobs` + `chunks`."""
        if isinstance(data_or_stream, (bytes, bytearray, memoryview)):
            raw = bytes(data_or_stream)
            sha = digest_bytes(raw)
            size = len(raw)
            if self.db.execute("INSERT OR IGNORE INTO blobs(sha256, size) VALUES(?, ?)", (sha, size)).rowcount:
                for idx in range(0, len(raw), CHUNK_SIZE):
                    chunk = raw[idx : idx + CHUNK_SIZE]
                    compressed = zlib.compress(chunk, ZLIB_LEVEL)
                    if len(compressed) < len(chunk):
                        stored, encoding = compressed, COMPRESSION_ZLIB
                    else:
                        stored, encoding = chunk, COMPRESSION_RAW
                    self.db.execute(
                        "INSERT INTO chunks(sha256, idx, data, encoding) VALUES(?, ?, ?, ?)",
                        (sha, idx // CHUNK_SIZE, stored, encoding),
                    )
            return sha, size

        stream = data_or_stream
        stream.seek(0)
        sha, size = hash_stream(stream)
        if self.db.execute("INSERT OR IGNORE INTO blobs(sha256, size) VALUES(?, ?)", (sha, size)).rowcount:
            stream.seek(0)
            verify = hashlib.sha256()
            idx = 0
            while True:
                chunk = stream.read(CHUNK_SIZE)
                if not chunk:
                    break
                verify.update(chunk)
                compressed = zlib.compress(chunk, ZLIB_LEVEL)
                if len(compressed) < len(chunk):
                    stored, encoding = compressed, COMPRESSION_ZLIB
                else:
                    stored, encoding = chunk, COMPRESSION_RAW
                self.db.execute(
                    "INSERT INTO chunks(sha256, idx, data, encoding) VALUES(?, ?, ?, ?)",
                    (sha, idx, stored, encoding),
                )
                idx += 1
            if verify.hexdigest() != sha:
                raise ValueError("file changed during Tier 1 ingest")
        return sha, size

    def iter_tier1_chunks(self, sha256: str | None) -> Iterator[bytes]:
        if sha256 is None:
            return
        rows = self.db.execute("SELECT data, encoding FROM chunks WHERE sha256=? ORDER BY idx", (sha256,))
        for data, encoding in rows:
            yield _decode_chunk(data, encoding)

    def read_tier1_bytes(self, sha256: str | None) -> bytes:
        """Read full bytes of a Tier 1 blob from chunked SQLite storage."""
        if sha256 is None:
            return b""
        return b"".join(self.iter_tier1_chunks(sha256))

    def _cache_get(self, key: tuple[str, int]) -> bytes | None:
        chunk = self._chunk_cache.get(key)
        if chunk is not None:
            self._chunk_cache.move_to_end(key)
        return chunk

    def _cache_put(self, key: tuple[str, int], chunk: bytes) -> None:
        chunk_len = len(chunk)
        if self._max_cache_bytes <= 0 or chunk_len > self._max_cache_bytes:
            return
        existing = self._chunk_cache.pop(key, None)
        if existing is not None:
            self._cache_bytes -= len(existing)
        while self._chunk_cache and self._cache_bytes + chunk_len > self._max_cache_bytes:
            _, evicted = self._chunk_cache.popitem(last=False)
            self._cache_bytes -= len(evicted)
        self._chunk_cache[key] = chunk
        self._cache_bytes += chunk_len

    def read_tier1_range(self, sha256: str | None, offset: int, size: int) -> bytes:
        if size <= 0 or sha256 is None:
            return b""
        first, skip = divmod(offset, CHUNK_SIZE)
        last = (offset + size - 1) // CHUNK_SIZE
        chunks: dict[int, bytes] = {}
        missing: list[int] = []
        for idx in range(first, last + 1):
            cached = self._cache_get((sha256, idx))
            if cached is None:
                missing.append(idx)
            else:
                chunks[idx] = cached
        if missing:
            if missing == list(range(missing[0], missing[-1] + 1)):
                rows = self.db.execute(
                    "SELECT idx, data, encoding FROM chunks WHERE sha256=? AND idx BETWEEN ? AND ? ORDER BY idx",
                    (sha256, missing[0], missing[-1]),
                )
            else:
                placeholders = ",".join("?" for _ in missing)
                rows = self.db.execute(
                    f"SELECT idx, data, encoding FROM chunks WHERE sha256=? AND idx IN ({placeholders}) ORDER BY idx",
                    (sha256, *missing),
                )
            for idx, data, encoding in rows:
                chunk = _decode_chunk(data, encoding)
                self._cache_put((sha256, idx), chunk)
                chunks[idx] = chunk
        if not chunks:
            return b""
        return b"".join(chunks[idx] for idx in range(first, last + 1) if idx in chunks)[skip : skip + size]

    # ------------------------------------------------------------------
    # Tier 2 CAS ingestion
    # ------------------------------------------------------------------

    def ingest_tier2_file(
        self,
        src_path: str | Path,
        *,
        known_sha256: str | None = None,
        known_size: int | None = None,
        immutable_src: bool = False,
        prefer_reflink: bool = True,
    ) -> CasPutResult:
        """Ingest a Tier 2 artifact file into host CAS (FICLONE preferred)."""
        return self.cas.put_file(
            src_path,
            known_sha256=known_sha256,
            known_size=known_size,
            immutable_src=immutable_src,
            prefer_reflink=prefer_reflink,
        )

    def ingest_tier2_bytes(self, data: bytes) -> CasPutResult:
        """Ingest Tier 2 raw bytes into host CAS."""
        return self.cas.put_bytes(data)

    # ------------------------------------------------------------------
    # First-class versions (Tier 1 & Tier 2)
    # ------------------------------------------------------------------

    def create_version(
        self,
        path: str,
        tier: Tier | int,
        mode: int,
        mtime_ns: int,
        *,
        sha256: str | None = None,
        size: int = 0,
        previous: int | None = None,
        author: str | None = None,
        data: bytes | None = None,
        is_trunk: bool = False,
    ) -> int:
        """Insert the next consecutive version row for `path` (Tier 1 or Tier 2 only)."""
        key = path_key(path)
        tier_enum = Tier(int(tier))
        if tier_enum == Tier.SCRATCH:
            raise ValueError("Tier.SCRATCH files must never be recorded in versions table")
        guard_cm: AbstractContextManager[None] = nullcontext()
        if data is not None and tier_enum == Tier.ARTIFACT:
            if self._active_tx_exit_stack is not None:
                if not self._active_tx_has_cas_guard:
                    self._active_tx_exit_stack.enter_context(self.cas_ingest_guard())
                    self._active_tx_has_cas_guard = True
            else:
                guard_cm = self.cas_ingest_guard()

        with guard_cm:
            if data is not None:
                if tier_enum == Tier.SOURCE:
                    sha256, size = self.ingest_tier1(data)
                else:
                    put = self.ingest_tier2_bytes(data)
                    sha256, size = put.sha256, put.size
            if sha256 is not None:
                validate_sha256(sha256)
            if self.is_split_handle_mode:
                if is_trunk or author is None:
                    cur = self.db.execute(
                        """
                        INSERT INTO versions(
                            path, version, tier, mode, sha256, size, mtime_ns, previous, author,
                            trunk_version, draft_seq
                        )
                        SELECT ?, COALESCE(MAX(version), 0) + 1, ?, ?, ?, ?, ?, ?, ?,
                               COALESCE(MAX(trunk_version), 0) + 1, NULL
                        FROM versions WHERE path = ?
                        """,
                        (key, int(tier_enum), int(mode), sha256, int(size), int(mtime_ns), previous, author, key),
                    )
                else:
                    next_draft_row = self.db.execute(
                        "SELECT COALESCE(MAX(draft_seq), 0) + 1 FROM versions WHERE author = ? AND path = ?",
                        (author, key),
                    ).fetchone()
                    next_draft_seq = int(next_draft_row[0])
                    cur = self.db.execute(
                        """
                        INSERT INTO versions(
                            path, version, tier, mode, sha256, size, mtime_ns, previous, author,
                            trunk_version, draft_seq
                        )
                        SELECT ?, COALESCE(MAX(version), 0) + 1, ?, ?, ?, ?, ?, ?, ?,
                               NULL, ?
                        FROM versions WHERE path = ?
                        """,
                        (
                            key,
                            int(tier_enum),
                            int(mode),
                            sha256,
                            int(size),
                            int(mtime_ns),
                            previous,
                            author,
                            next_draft_seq,
                            key,
                        ),
                    )
            else:
                cur = self.db.execute(
                    """
                    INSERT INTO versions(path, version, tier, mode, sha256, size, mtime_ns, previous, author)
                    SELECT ?, COALESCE(MAX(version), 0) + 1, ?, ?, ?, ?, ?, ?, ?
                    FROM versions WHERE path = ?
                    """,
                    (key, int(tier_enum), int(mode), sha256, int(size), int(mtime_ns), previous, author, key),
                )
            assert cur.lastrowid is not None
            vid = int(cur.lastrowid)
        if (
            author is not None
            and tier_enum == Tier.SOURCE
            and key != "/"
            and (stat.S_ISREG(int(mode)) or (int(mode) == 0 and previous is not None))
        ):
            self.refresh_version_semantics(vid)
        return vid

    def assign_trunk_version_in_tx(self, path: str, version_id: int) -> int:
        """Atomically assign the next contiguous `trunk_version` when publishing `version_id` to trunk.

        Preserves any existing `draft_seq` on the row so prior `@~N` handles remain resolvable
        for the author after fast-forward publication.
        """
        key = path_key(path)
        cols = self.version_handle_cols("v")
        row = self.db.execute(
            f"SELECT v.version, {cols} FROM versions v WHERE v.id = ?",
            (int(version_id),),
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown version id: {version_id}")
        if not self.is_split_handle_mode:
            return int(row["version"])
        if row["trunk_version"] is not None:
            return int(row["trunk_version"])
        next_tv_row = self.db.execute(
            "SELECT COALESCE(MAX(trunk_version), 0) + 1 FROM versions WHERE path = ?",
            (key,),
        ).fetchone()
        next_tv = int(next_tv_row[0])
        self.db.execute(
            "UPDATE versions SET trunk_version = ? WHERE id = ?",
            (next_tv, int(version_id)),
        )
        return next_tv

    # ------------------------------------------------------------------
    # Optional plugin satellite persistence (`version_semantics`, `pf_activity_test_cases`)
    # ------------------------------------------------------------------

    def record_version_semantics(
        self,
        version_id: int,
        path: str,
        old_bytes: bytes | None,
        new_bytes: bytes | None,
        *,
        plugins: PluginRegistry | None = None,
    ) -> SymbolDelta:
        """Extract and upsert semantic symbol delta for `version_id` into `version_semantics`."""
        reg = plugins if plugins is not None else self.plugins
        delta = reg.extract_semantics_bytes(path, old_bytes, new_bytes)
        ranges_json = json.dumps(
            {name: [list(span) for span in spans] for name, spans in delta.symbol_ranges.items()},
            separators=(",", ":"),
            ensure_ascii=False,
        )
        params = (
            int(version_id),
            delta.language,
            json.dumps(list(delta.added), separators=(",", ":"), ensure_ascii=False),
            json.dumps(list(delta.modified), separators=(",", ":"), ensure_ascii=False),
            json.dumps(list(delta.removed), separators=(",", ":"), ensure_ascii=False),
            ranges_json,
            delta.changed_lines,
        )
        sql = """
            INSERT INTO version_semantics(
                version, language, added_symbols, modified_symbols, removed_symbols, symbol_ranges, changed_lines
            )
            VALUES(?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(version) DO UPDATE SET
                language=excluded.language,
                added_symbols=excluded.added_symbols,
                modified_symbols=excluded.modified_symbols,
                removed_symbols=excluded.removed_symbols,
                symbol_ranges=excluded.symbol_ranges,
                changed_lines=excluded.changed_lines
        """
        if self.db.in_transaction:
            self.db.execute(sql, params)
        else:
            with self.transaction(invalidate_meta=False):
                self.db.execute(sql, params)
        return delta

    def refresh_version_semantics(
        self,
        version_id: int,
        *,
        plugins: PluginRegistry | None = None,
    ) -> SymbolDelta | None:
        """Compute and upsert `version_semantics` by diffing `version_id` against its `previous`."""
        row = self.db.execute(
            "SELECT id, path, tier, mode, sha256, size, previous FROM versions WHERE id=?",
            (int(version_id),),
        ).fetchone()
        if row is None or int(row["tier"]) != int(Tier.SOURCE):
            return None
        mode = int(row["mode"])
        if mode != 0 and not stat.S_ISREG(mode):
            return None

        new_bytes: bytes | None = None
        if mode != 0:
            new_bytes = self.read_version_range(row, 0, int(row["size"]))

        old_bytes: bytes | None = None
        prev_id = row["previous"]
        if prev_id is not None:
            prev_row = self.db.execute(
                "SELECT id, path, tier, mode, sha256, size FROM versions WHERE id=?",
                (int(prev_id),),
            ).fetchone()
            if (
                prev_row is not None
                and int(prev_row["tier"]) == int(Tier.SOURCE)
                and stat.S_ISREG(int(prev_row["mode"]))
            ):
                old_bytes = self.read_version_range(prev_row, 0, int(prev_row["size"]))

        return self.record_version_semantics(
            int(version_id),
            str(row["path"]),
            old_bytes,
            new_bytes,
            plugins=plugins,
        )

    def get_version_semantics(self, version_ids: Iterable[int]) -> dict[int, SymbolDelta]:
        """Fetch persisted `version_semantics` rows keyed by integer `version_id`."""
        ids = sorted({int(v) for v in version_ids if v is not None})
        if not ids:
            return {}
        result: dict[int, SymbolDelta] = {}
        try:
            for i in range(0, len(ids), 400):
                chunk = ids[i : i + 400]
                placeholders = ",".join("?" for _ in chunk)
                rows = self.db.execute(
                    f"""
                    SELECT version, language, added_symbols, modified_symbols, removed_symbols,
                           symbol_ranges, changed_lines
                    FROM version_semantics
                    WHERE version IN ({placeholders})
                    """,
                    chunk,
                ).fetchall()
                for r in rows:
                    raw_ranges = json.loads(r["symbol_ranges"]) if r["symbol_ranges"] else {}
                    parsed_ranges: dict[str, tuple[tuple[int, int], ...]] = {
                        str(k): tuple((int(sp[0]), int(sp[1])) for sp in v)
                        for k, v in raw_ranges.items()
                        if isinstance(v, list)
                    }
                    result[int(r["version"])] = SymbolDelta(
                        language=r["language"],
                        added=tuple(json.loads(r["added_symbols"]) if r["added_symbols"] else ()),
                        modified=tuple(json.loads(r["modified_symbols"]) if r["modified_symbols"] else ()),
                        removed=tuple(json.loads(r["removed_symbols"]) if r["removed_symbols"] else ()),
                        changed_lines=str(r["changed_lines"] or "+0/-0"),
                        symbol_ranges=parsed_ranges,
                    )
        except sqlite3.OperationalError:
            return {}
        return result

    def record_activity_test_cases(self, act_id: str, result: TestParseResult) -> None:
        """Persist parsed test-case outcomes bound to `act_id`."""
        if not result.cases:
            return
        # Preserve the original (act_id, nodeid) primary key on legacy stores.
        # Only repeated outcomes need a distinct storage key, never a changed logical target.
        used: set[str] = set()
        reserved = {c.nodeid for c in result.cases}
        rows = []
        for case in result.cases:
            key = case.nodeid
            while key in used:
                key = f"{key}#{len(rows)}"
                while key in reserved:
                    key += "#"
            used.add(key)
            rows.append(
                (
                    act_id,
                    case.framework or result.framework,
                    key,
                    str(case.status),
                    case.duration_ms,
                    case.message_head,
                    case.file_path,
                    case.test_group,
                    case.test_ended_ns,
                    int(case.file_complete),
                    case.scope,
                    case.suite_key,
                    case.input_completeness,
                    case.definition_resolution,
                    case.workspace_scope,
                    json.dumps(case.verification.to_dict(), separators=(",", ":")) if case.verification else None,
                    case.nodeid if key != case.nodeid else None,
                )
            )
        sql = """
            INSERT INTO pf_activity_test_cases(
                act_id, framework, nodeid, status, duration_ms, message_head, file_path,
                test_group, test_ended_ns, file_complete, scope, suite_key, input_completeness,
                definition_resolution, workspace_scope, verification, reported_nodeid
            )
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(act_id, nodeid) DO UPDATE SET
                framework=excluded.framework,
                status=excluded.status,
                duration_ms=excluded.duration_ms,
                message_head=excluded.message_head,
                file_path=excluded.file_path,
                test_group=excluded.test_group,
                test_ended_ns=excluded.test_ended_ns,
                file_complete=excluded.file_complete,
                scope=excluded.scope,
                suite_key=excluded.suite_key,
                input_completeness=excluded.input_completeness,
                definition_resolution=excluded.definition_resolution,
                workspace_scope=excluded.workspace_scope,
                verification=excluded.verification,
                reported_nodeid=excluded.reported_nodeid
        """
        if self.db.in_transaction:
            self.db.executemany(sql, rows)
        else:
            with self.transaction(invalidate_meta=False):
                self.db.executemany(sql, rows)

    def iter_test_cases(self, act_ids: Sequence[str]) -> Iterator[tuple[str, TestCaseOutcome]]:
        """One decoder for live queries, history and read-only pre-migration databases."""
        if not act_ids:
            return
        columns = {r["name"] for r in self.db.execute("PRAGMA table_info(pf_activity_test_cases)")}
        if not columns:
            return
        optional = (
            "test_group",
            "test_ended_ns",
            "file_complete",
            "scope",
            "suite_key",
            "input_completeness",
            "definition_resolution",
            "workspace_scope",
            "verification",
            "reported_nodeid",
        )
        projection = ", ".join(c if c in columns else f"NULL AS {c}" for c in optional)
        placeholders = ",".join("?" for _ in act_ids)
        for r in self.db.execute(
            f"""SELECT act_id, framework, nodeid, status, duration_ms, message_head, file_path, {projection}
                FROM pf_activity_test_cases WHERE act_id IN ({placeholders}) ORDER BY rowid""",
            act_ids,
        ):
            yield (
                r["act_id"],
                TestCaseOutcome(
                    nodeid=r["reported_nodeid"] or r["nodeid"],
                    status=TestCaseStatus(r["status"]),
                    duration_ms=r["duration_ms"],
                    message_head=r["message_head"],
                    file_path=r["file_path"],
                    test_group=r["test_group"],
                    test_ended_ns=r["test_ended_ns"],
                    framework=r["framework"],
                    file_complete=bool(r["file_complete"]),
                    scope=r["scope"] or "case",
                    suite_key=r["suite_key"],
                    input_completeness=r["input_completeness"],
                    definition_resolution=r["definition_resolution"],
                    workspace_scope=r["workspace_scope"],
                    verification=Verification.from_dict(json.loads(r["verification"])) if r["verification"] else None,
                ),
            )

    def get_activity_test_cases(self, act_id: str) -> TestParseResult | None:
        """Load persisted test-case outcomes bound to act_id, or None if absent."""
        cases = tuple(case for _, case in self.iter_test_cases((act_id,)))
        if not cases:
            return None
        framework = cases[0].framework or "unknown"
        return TestParseResult(framework=framework, act_id=act_id, cases=cases)

    def record_test_inputs(self, rows: Sequence[tuple[str, str, str, int]]) -> None:
        """Persist exact per-(act_id, test_group) causal input versions to `pf_test_inputs`."""
        if not rows or self._read_only:
            return
        sql = """
            INSERT OR IGNORE INTO pf_test_inputs(
                act_id, test_group, input_path, input_version
            ) VALUES(?, ?, ?, ?)
        """
        if self.db.in_transaction:
            self.db.executemany(sql, rows)
        else:
            with self.transaction(invalidate_meta=False):
                self.db.executemany(sql, rows)

    def get_test_inputs(self, act_id: str) -> dict[str, dict[str, int]]:
        """Load `pf_test_inputs` for `act_id` as `{test_group: {input_path: input_version_id}}`."""
        try:
            rows = self.db.execute(
                """
                SELECT test_group, input_path, input_version
                FROM pf_test_inputs
                WHERE act_id = ?
                ORDER BY test_group ASC, input_path ASC
                """,
                (act_id,),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        out: dict[str, dict[str, int]] = {}
        for r in rows:
            out.setdefault(str(r["test_group"]), {})[str(r["input_path"])] = int(r["input_version"])
        return out

    def record_activity_output(
        self,
        act_id: str,
        stdout: str = "",
        stderr: str = "",
        *,
        max_tail_chars: int = 4000,
    ) -> None:
        """Persist stdout/stderr blobs and bounded tails for an observed command activity."""
        if self._read_only:
            return
        out_text = stdout or ""
        err_text = stderr or ""
        out_tail = out_text[-max_tail_chars:] if len(out_text) > max_tail_chars else out_text
        err_tail = err_text[-max_tail_chars:] if len(err_text) > max_tail_chars else err_text

        def _persist() -> None:
            out_sha = self.ingest_tier1(out_text.encode("utf-8"))[0] if out_text else None
            err_sha = self.ingest_tier1(err_text.encode("utf-8"))[0] if err_text else None
            self.db.execute(
                """
                INSERT INTO pf_activity_outputs(act_id, stdout_sha256, stderr_sha256, stdout_tail, stderr_tail)
                VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(act_id) DO UPDATE SET
                    stdout_sha256=excluded.stdout_sha256,
                    stderr_sha256=excluded.stderr_sha256,
                    stdout_tail=excluded.stdout_tail,
                    stderr_tail=excluded.stderr_tail
                """,
                (act_id, out_sha, err_sha, out_tail, err_tail),
            )

        if self.db.in_transaction:
            _persist()
        else:
            with self.transaction(invalidate_meta=False):
                _persist()

    def get_activity_output(self, act_id: str) -> dict[str, Any] | None:
        """Load persisted stdout/stderr for `act_id`, or `None` if unavailable."""
        try:
            row = self.db.execute(
                "SELECT stdout_sha256, stderr_sha256, stdout_tail, stderr_tail FROM pf_activity_outputs WHERE act_id=?",
                (act_id,),
            ).fetchone()
        except sqlite3.OperationalError:
            return None
        if row is None:
            return None
        stdout = (
            self.read_tier1_bytes(str(row["stdout_sha256"])).decode("utf-8", errors="replace")
            if row["stdout_sha256"]
            else str(row["stdout_tail"] or "")
        )
        stderr = (
            self.read_tier1_bytes(str(row["stderr_sha256"])).decode("utf-8", errors="replace")
            if row["stderr_sha256"]
            else str(row["stderr_tail"] or "")
        )
        return {
            "act_id": act_id,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_tail": str(row["stdout_tail"] or ""),
            "stderr_tail": str(row["stderr_tail"] or ""),
        }

    def set_file_note(self, version_id: int, session: str, note: str) -> None:
        """Attach or update an explicit per-file note on `version_id` by `session`."""
        cleaned = note.strip()
        if not cleaned:
            raise ValueError("file note must be non-empty")
        sql = """
            INSERT INTO file_notes(version, session, note)
            VALUES(?, ?, ?)
            ON CONFLICT(version, session) DO UPDATE SET note=excluded.note
        """
        if self.db.in_transaction:
            self.db.execute(sql, (int(version_id), session, cleaned))
        else:
            with self.transaction(invalidate_meta=False):
                self.db.execute(sql, (int(version_id), session, cleaned))

    def get_file_notes(self, version_ids: Iterable[int]) -> dict[int, list[dict[str, Any]]]:
        """Return `file_notes` entries grouped by `version_id`."""
        ids = sorted({int(v) for v in version_ids if v is not None})
        if not ids:
            return {}
        out: dict[int, list[dict[str, Any]]] = {}
        try:
            for i in range(0, len(ids), 400):
                chunk = ids[i : i + 400]
                placeholders = ",".join("?" for _ in chunk)
                rows = self.db.execute(
                    f"SELECT version, session, note FROM file_notes WHERE version IN ({placeholders})",
                    chunk,
                ).fetchall()
                for r in rows:
                    out.setdefault(int(r["version"]), []).append(
                        {"version": int(r["version"]), "session": str(r["session"]), "note": str(r["note"])}
                    )
        except sqlite3.OperationalError:
            return {}
        return out

    def read_version_range(self, version_row: dict[str, Any] | sqlite3.Row, offset: int, size: int) -> bytes:
        """Read a byte range from either Tier 1 SQLite chunks or Tier 2 host CAS."""
        if size <= 0 or version_row["size"] == 0 or version_row["sha256"] is None:
            return b""
        tier = int(version_row["tier"])
        sha = str(version_row["sha256"])
        if tier == int(Tier.SOURCE):
            return self.read_tier1_range(sha, offset, size)
        if tier == int(Tier.ARTIFACT):
            try:
                return self.cas.read_range(sha, offset, size)
            except FileNotFoundError as exc:
                raise CasObjectMissingError(version_row["id"], version_row["path"], sha) from exc
        raise ValueError(f"unsupported version tier: {tier}")

    def read_version_bytes(self, version_id: int) -> bytes:
        """Read the full content of a version (Tier 1 or Tier 2)."""
        row = self.db.execute(
            "SELECT id, path, tier, mode, sha256, size FROM versions WHERE id=?",
            (version_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown version id: {version_id}")
        if not row["mode"] or stat.S_ISDIR(row["mode"]):
            raise ValueError(f"version {version_id} ({row['path']}) is not a file or symlink")
        if row["size"] == 0 or row["sha256"] is None:
            return b""
        return self.read_version_range(row, 0, int(row["size"]))

    def copy_version_to_file(self, version_row: dict[str, Any] | sqlite3.Row, dst_path: Path, *, writable: bool = True) -> str:
        """Copy or FICLONE a committed version's content to a host file."""
        tier = int(version_row["tier"])
        sha = version_row["sha256"]
        size = int(version_row["size"])
        mode = stat.S_IMODE(int(version_row["mode"])) or 0o644
        if size == 0 or sha is None:
            dst_path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            dst_path.write_bytes(b"")
            os.chmod(dst_path, mode | (0o200 if writable else 0))
            return "empty"
        if tier == int(Tier.ARTIFACT):
            return self.cas.materialize(str(sha), dst_path, mode=mode, writable=writable)
        dst_path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        with dst_path.open("wb") as out:
            for chunk in self.iter_tier1_chunks(str(sha)):
                out.write(chunk)
        os.chmod(dst_path, mode | (0o200 if writable else 0))
        return "tier1_chunks"

    def version_ref(self, version_id: int) -> VersionedPathRef:
        cols = self.version_handle_cols("v")
        row = self.db.execute(
            f"SELECT v.path, v.version, {cols}, v.tier, v.sha256 FROM versions v WHERE v.id=?",
            (version_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown version id: {version_id}")
        disp_ver, is_draft = self.resolve_row_display_version(row)
        return VersionedPathRef(
            path=row["path"],
            version=disp_ver,
            tier=Tier(int(row["tier"])),
            sha256=row["sha256"],
            is_draft=is_draft,
        )

    def cas_object_ref(self, version_id: int) -> CasObjectRef:
        row = self.db.execute(
            "SELECT path, tier, sha256, size, mtime_ns FROM versions WHERE id=?",
            (version_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown version id: {version_id}")
        if int(row["tier"]) != int(Tier.ARTIFACT) or not row["sha256"]:
            raise ValueError(f"version {version_id} is not a Tier 2 CAS artifact")
        return CasObjectRef(
            path=row["path"],
            sha256=row["sha256"],
            size=int(row["size"]),
            mtime_ns=int(row["mtime_ns"]),
        )

    # ------------------------------------------------------------------
    # Policy resolution (BUILTIN < HOST_TASK < live repo pf.toml)
    # ------------------------------------------------------------------

    def _read_repo_policy_bytes(self, session: str | None = None) -> bytes | None:
        if session is not None:
            row = self.db.execute(
                """
                SELECT v.id, v.mode FROM nodes n JOIN versions v ON v.id = n.version
                WHERE n.session = ? AND n.path = ?
                """,
                (session, REPO_POLICY_RELPATH),
            ).fetchone()
            if row is not None and stat.S_ISREG(int(row["mode"])):
                return self.read_version_bytes(int(row["id"]))
            return None
        row = self.db.execute(
            """
            SELECT v.id, v.mode FROM history h JOIN versions v ON v.id = h.version
            WHERE h.path = ? ORDER BY h.publication DESC LIMIT 1
            """,
            (REPO_POLICY_RELPATH,),
        ).fetchone()
        if row is not None and stat.S_ISREG(int(row["mode"])):
            return self.read_version_bytes(int(row["id"]))
        return None

    def validate_repo_policy(self, session: str | None = None) -> str | None:
        """Return a short human-readable error message iff the live repo `pf.toml` is invalid, else `None`."""
        repo_bytes = self._read_repo_policy_bytes(session)
        if repo_bytes is None:
            return None
        try:
            parse_pf_toml(repo_bytes, source=PolicySource.REPO_PF_TOML, origin_label=REPO_POLICY_RELPATH)
        except (tomllib.TOMLDecodeError, ValueError, UnicodeDecodeError) as exc:
            detail = " ".join(str(exc).split())
            if len(detail) > 160:
                detail = detail[:157] + "..."
            return f"invalid {REPO_POLICY_RELPATH}: {detail}"
        return None

    def _resolve_trunk_shared_layer(self) -> PolicyLayer:
        """Return trunk's latest published `pf.toml` layer for Trunk-Global `[shared]` resolution."""
        trunk_bytes = self._read_repo_policy_bytes(session=None)
        if trunk_bytes is not None:
            try:
                return parse_pf_toml(
                    trunk_bytes,
                    source=PolicySource.REPO_PF_TOML,
                    origin_label=REPO_POLICY_RELPATH,
                )
            except (tomllib.TOMLDecodeError, ValueError, UnicodeDecodeError) as exc:
                logger.warning(
                    "Invalid trunk %s while resolving [shared] policy: %s; falling back to HOST_TASK [shared]",
                    REPO_POLICY_RELPATH,
                    exc,
                )
        return PolicyLayer(source=PolicySource.REPO_PF_TOML, origin_label=REPO_POLICY_RELPATH)

    def resolve_policy_for_draft_toml(self, draft_bytes: bytes | None) -> PolicyEngine:
        """Evaluate `draft_bytes` for non-shared rules while locking `[shared]` to trunk's published layer."""
        trunk_shared_layer = self._resolve_trunk_shared_layer()
        engine = PolicyEngine(host_task=self._host_task_layer, trunk_shared_layer=trunk_shared_layer)
        if draft_bytes is not None:
            try:
                return engine.with_repo_toml(draft_bytes, trunk_shared_layer=trunk_shared_layer)
            except (tomllib.TOMLDecodeError, ValueError, UnicodeDecodeError) as exc:
                logger.warning(
                    "Invalid draft %s: %s; falling back to BUILTIN + HOST_TASK policy (with trunk [shared])",
                    REPO_POLICY_RELPATH,
                    exc,
                )
        return engine

    def resolve_policy(self, session: str | None = None) -> PolicyEngine:
        """Build effective PolicyEngine merging BUILTIN < HOST_TASK < live `pf.toml`.

        Tier 1/2/3, `[derived]`, `[tests]`, and `[limits]` resolve from `session`'s view
        (or trunk when `session is None`). `[shared]` ALWAYS resolves strictly from
        `HOST_TASK` + trunk's latest published `pf.toml` (`session=None`), never from
        unpublished session drafts.
        """
        repo_bytes = self._read_repo_policy_bytes(session)
        if session is None:
            engine = PolicyEngine(host_task=self._host_task_layer)
            if repo_bytes is not None:
                try:
                    return engine.with_repo_toml(repo_bytes)
                except (tomllib.TOMLDecodeError, ValueError, UnicodeDecodeError) as exc:
                    logger.warning(
                        "Invalid repo %s for session=%r: %s; falling back to BUILTIN + HOST_TASK policy",
                        REPO_POLICY_RELPATH,
                        session,
                        exc,
                    )
            return engine
        return self.resolve_policy_for_draft_toml(repo_bytes)

    # ------------------------------------------------------------------
    # Sessions, Publications, and CAS GC
    # ------------------------------------------------------------------

    def dispatch(
        self,
        session: str,
        *,
        worker_id: str | None = None,
        publication: int | None = None,
        prefer_reflink: bool = True,
    ) -> int:
        """Create a new isolated session branched from `publication` (default: latest trunk)."""
        sid = _safe_session_name(session)
        if worker_id is not None:
            validate_identifier(worker_id, field_name="worker_id")
        now_iso = _utc_now_iso()
        with self.transaction():
            if publication is None:
                row = self.db.execute("SELECT MAX(id) FROM publications").fetchone()
                if row is None or row[0] is None:
                    raise ValueError("store has no publications")
                publication = int(row[0])
            else:
                exists = self.db.execute("SELECT 1 FROM publications WHERE id=?", (int(publication),)).fetchone()
                if exists is None:
                    raise ValueError(f"unknown publication: {publication}")
                publication = int(publication)

            self.db.execute(
                "INSERT INTO sessions(id, worker_id, dispatch, basis, status, created_at) VALUES(?, ?, ?, ?, 'active', ?)",
                (sid, worker_id, publication, publication, now_iso),
            )
            self.db.execute(
                """
                INSERT INTO nodes(session, path, parent, version)
                SELECT ?, v.path, pf_parent(v.path), v.id
                FROM (
                    SELECT path, MAX(publication) AS pub
                    FROM history WHERE publication <= ?
                    GROUP BY path
                ) s
                JOIN history h ON h.path = s.path AND h.publication = s.pub
                JOIN versions v ON v.id = h.version
                WHERE v.mode != 0
                """,
                (sid, publication),
            )
        self._populate_session_scratch(sid, prefer_reflink=prefer_reflink)
        return publication

    def session(self, session: str) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM sessions WHERE id=?", (session,)).fetchone()
        if row is None:
            raise ValueError(f"unknown session: {session!r}")
        return row

    def session_status(self, session: str) -> str:
        return str(self.session(session)["status"])

    def set_session_idle(self, session: str, idle: bool) -> None:
        """Mark or clear a session's idle-parked flag in `store_meta` (no schema change, preserves CAS GC)."""
        key = f"session_idle:{session}"
        with self.transaction():
            if idle:
                self.db.execute(
                    "INSERT INTO store_meta(key, value) VALUES(?, '1') "
                    "ON CONFLICT(key) DO UPDATE SET value = '1'",
                    (key,),
                )
            else:
                self.db.execute("DELETE FROM store_meta WHERE key = ?", (key,))

    def idle_sessions(self) -> set[str]:
        """Return session IDs currently marked idle-parked in `store_meta`."""
        try:
            rows = self.db.execute(
                "SELECT key FROM store_meta WHERE key LIKE 'session_idle:%' AND value = '1'"
            ).fetchall()
        except sqlite3.OperationalError:
            return set()
        prefix = "session_idle:"
        return {str(r[0])[len(prefix) :] for r in rows if str(r[0]).startswith(prefix)}

    def set_session_status(
        self,
        session: str,
        status: str,
        *,
        run_gc: bool = True,
        gc_blocking: bool = True,
    ) -> CasGcResult | None:
        if status not in SESSION_STATUSES:
            raise ValueError(f"invalid session status: {status!r} (expected one of {sorted(SESSION_STATUSES)})")
        with self.transaction():
            updated = self.db.execute("UPDATE sessions SET status=? WHERE id=?", (status, session)).rowcount
            if not updated:
                raise ValueError(f"unknown session: {session!r}")
        if run_gc and status != "active":
            return self.gc_cas(blocking=gc_blocking)
        return None

    def publish_trunk(
        self,
        session: str,
        reason: str,
        *,
        paths: list[str] | tuple[str, ...] | None = None,
        notes: dict[str, str] | None = None,
        run_gc: bool = True,
    ) -> int:
        """Publish session draft changes (Tier 1 & Tier 2) to trunk when basis matches head.

        Note: Full 3-way DAG merge and partial-path conflict resolution are layered in TB4-R1-2.4.
        """
        if not reason.strip():
            raise ValueError("a publish reason is required")
        notes_map = {path_key(k): v for k, v in (notes or {}).items()}
        selected_keys = {path_key(p) for p in paths} if paths is not None else None
        now_iso = _utc_now_iso()

        with self.transaction():
            info = self.session(session)
            head = int(self.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
            if head != int(info["basis"]):
                raise ValueError(f"trunk head (#{head}) moved ahead of session basis (#{info['basis']})")

            change_rows = self.db.execute(
                "SELECT path, version FROM changes WHERE session=? ORDER BY path",
                (session,),
            ).fetchall()
            if selected_keys is not None:
                change_rows = [r for r in change_rows if r["path"] in selected_keys]
            if not change_rows:
                raise ValueError("no changes to publish")

            changed_paths = {r["path"] for r in change_rows}
            extra_notes = set(notes_map) - changed_paths
            if extra_notes:
                raise ValueError(f"notes reference unchanged paths: {sorted(extra_notes)}")

            pub = self.db.execute(
                "INSERT INTO publications(session, reason, parent_pub, origin, created_at) VALUES(?, ?, ?, NULL, ?)",
                (session, reason.strip(), head, now_iso),
            ).lastrowid
            assert pub is not None
            for r in change_rows:
                self.assign_trunk_version_in_tx(str(r["path"]), int(r["version"]))
            self.db.executemany(
                "INSERT INTO history(publication, path, version, note) VALUES(?, ?, ?, ?)",
                [(pub, r["path"], r["version"], notes_map.get(r["path"])) for r in change_rows],
            )
            if selected_keys is None:
                self.db.execute("DELETE FROM changes WHERE session=?", (session,))
                self.db.execute("UPDATE sessions SET basis=? WHERE id=?", (pub, session))
            else:
                placeholders = ",".join("?" for _ in changed_paths)
                self.db.execute(
                    f"DELETE FROM changes WHERE session=? AND path IN ({placeholders})",
                    (session, *sorted(changed_paths)),
                )
                self.db.execute("UPDATE sessions SET basis=? WHERE id=?", (pub, session))

        if run_gc:
            self.gc_cas()
        return int(pub)

    def commit_trunk_overlay(
        self,
        source_dir: Path | str,
        *,
        reason: str,
        origin: str = "step_workdir_overlay",
        skip_gitkeep: bool = True,
        skip_git: bool = True,
        prefer_reflink: bool = True,
    ) -> TrunkOverlayResult:
        """Atomically overlay a host directory onto trunk as a system (`session=NULL`) publication.

        Classifies entries using trunk's effective `PolicyEngine`:
        - Tier 1 (`SOURCE`): chunked SQLite ingest + `versions(author=None, is_trunk=True)` + semantics.
        - Tier 2 (`ARTIFACT`): CAS ingest (`prefer_reflink`) + `versions(author=None, is_trunk=True)`.
        - Symlinks: validated relative symlinks stored as `S_IFLNK | 0o777`.
        - Tier 3 (`SCRATCH`): cloned to `seed_scratch_dir` (manifest updated) and active session scratch dirs.
        - `[shared]`: cloned to `shared_dir` when matched by trunk policy.

        Never inserts an empty `publications` row when 0 tracked paths changed.
        """
        if self._read_only:
            raise ValueError("cannot commit trunk overlay on read-only PF store")
        clean_reason = reason.strip()
        if not clean_reason:
            raise ValueError("a trunk overlay reason is required")
        clean_origin = origin.strip() or "step_workdir_overlay"

        raw_src = Path(source_dir)
        if not (raw_src.exists() or raw_src.is_symlink()):
            raise FileNotFoundError(f"overlay source directory not found: {source_dir!r}")
        source_root = raw_src.resolve()
        if not source_root.is_dir():
            raise ValueError(f"overlay source is not a directory: {source_dir!r}")

        # Phase 1: Walk and validate all entries before mutating SQLite or host storage.
        skipped_files: list[str] = []
        scanned: list[tuple[str, str, Path, os.stat_result, str | None]] = []

        for dirpath, dirnames, filenames in os.walk(source_root, followlinks=False):
            cur_dir = Path(dirpath)
            rel_dir = cur_dir.relative_to(source_root)
            rel_dir_posix = "" if str(rel_dir) == "." else rel_dir.as_posix()

            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                sub_rel = f"{rel_dir_posix}/{dname}" if rel_dir_posix else dname
                if skip_git and not rel_dir_posix and dname == ".git":
                    skipped_files.append(sub_rel)
                    continue
                sub_path = cur_dir / dname
                if sub_path.is_symlink():
                    link_target = os.readlink(sub_path)
                    if os.path.isabs(link_target):
                        raise ValueError(
                            f"absolute symlink rejected in trunk overlay: {sub_rel!r} -> {link_target!r}"
                        )
                    resolved_src = (sub_path.parent / link_target).resolve()
                    if not _is_within_root(resolved_src, source_root):
                        raise ValueError(
                            f"symlink escapes trunk overlay root: {sub_rel!r} -> {link_target!r}"
                        )
                    norm_rel = path_key(sub_rel)
                    scanned.append(("symlink", norm_rel, sub_path, os.lstat(sub_path), link_target))
                    continue

                if not _is_within_root(sub_path.resolve(), source_root):
                    raise ValueError(f"directory escapes trunk overlay root: {sub_rel!r}")
                path_key(sub_rel)
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                file_rel = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
                src_file = cur_dir / fname

                if skip_git and not rel_dir_posix and fname == ".git":
                    skipped_files.append(file_rel)
                    continue
                if skip_gitkeep and fname == ".gitkeep":
                    skipped_files.append(file_rel)
                    continue

                if src_file.is_symlink():
                    link_target = os.readlink(src_file)
                    if os.path.isabs(link_target):
                        raise ValueError(
                            f"absolute symlink rejected in trunk overlay: {file_rel!r} -> {link_target!r}"
                        )
                    resolved_src = (src_file.parent / link_target).resolve()
                    if not _is_within_root(resolved_src, source_root):
                        raise ValueError(
                            f"symlink escapes trunk overlay root: {file_rel!r} -> {link_target!r}"
                        )
                    norm_rel = path_key(file_rel)
                    scanned.append(("symlink", norm_rel, src_file, os.lstat(src_file), link_target))
                    continue

                st = os.lstat(src_file)
                if not stat.S_ISREG(st.st_mode):
                    skipped_files.append(file_rel)
                    continue
                if not _is_within_root(src_file.resolve(), source_root):
                    raise ValueError(f"file escapes trunk overlay root: {file_rel!r}")
                norm_rel = path_key(file_rel)
                scanned.append(("file", norm_rel, src_file, st, None))

        scanned.sort(key=lambda item: item[1])

        applied_files: list[str] = []
        overwritten_files: list[str] = []
        tracked_paths: list[str] = []
        scratch_entries: list[tuple[str, Path]] = []
        shared_entries: list[tuple[str, Path]] = []
        policy_changed = False
        active_sessions: list[str] = []
        now_iso = _utc_now_iso()
        root_mtime_ns = source_root.stat().st_mtime_ns

        # Phase 2: Atomically ingest tracked Tier 1/2 entries and publish if any tracked path changed.
        with self.cas_ingest_guard(), self.transaction():
            head_row = self.db.execute("SELECT MAX(id) FROM publications").fetchone()
            if head_row is None or head_row[0] is None:
                raise ValueError("store has no publications")
            head = int(head_row[0])

            if not scanned:
                return TrunkOverlayResult(
                    applied=False,
                    skipped_files=tuple(sorted(skipped_files)),
                    publication_before=head,
                    publication_after=head,
                    trunk_advanced=False,
                )

            policy = self.resolve_policy(session=None)
            trunk_live: dict[str, dict[str, Any]] = {
                str(entry["path"]): entry for entry in self.publication_snapshot(head)
            }
            new_history: dict[str, int] = {}
            created_dirs: set[str] = set()

            def _latest_history_vid(rel: str) -> int | None:
                live_entry = trunk_live.get(rel)
                if live_entry is not None:
                    return int(live_entry["version_id"])
                row = self.db.execute(
                    "SELECT version FROM history WHERE path = ? AND publication <= ? "
                    "ORDER BY publication DESC LIMIT 1",
                    (rel, head),
                ).fetchone()
                return int(row[0]) if row is not None else None

            def _ensure_trunk_ancestors(rel_path: str) -> None:
                missing: list[str] = []
                cur = parent_path(rel_path)
                while cur is not None and cur != "/":
                    if cur in created_dirs:
                        break
                    live_cur = trunk_live.get(cur)
                    if live_cur is not None:
                        if not stat.S_ISDIR(int(live_cur["mode"])):
                            raise NotADirectoryError(
                                f"cannot create ancestor directory {cur!r}: occupied by non-directory on trunk"
                            )
                        break
                    missing.append(cur)
                    cur = parent_path(cur)
                for anc in reversed(missing):
                    anc_src = source_root / anc
                    if anc_src.is_dir() and not anc_src.is_symlink():
                        anc_st = anc_src.stat()
                        anc_mode = stat.S_IFDIR | stat.S_IMODE(anc_st.st_mode)
                        anc_mtime = anc_st.st_mtime_ns
                    else:
                        anc_mode = stat.S_IFDIR | 0o755
                        anc_mtime = root_mtime_ns
                    anc_vid = self.create_version(
                        anc,
                        Tier.SOURCE,
                        anc_mode,
                        anc_mtime,
                        previous=_latest_history_vid(anc),
                        author=None,
                        is_trunk=True,
                    )
                    new_history[anc] = anc_vid
                    created_dirs.add(anc)

            for kind, rel, src_path, st, link_target in scanned:
                if kind == "symlink":
                    assert link_target is not None
                    sym_mode = stat.S_IFLNK | 0o777
                    if policy.is_shared(rel, mode=sym_mode):
                        dst_shared = self.shared_file_path(rel)
                        existed = dst_shared.exists() or dst_shared.is_symlink()
                        shared_entries.append((rel, src_path))
                        applied_files.append(rel)
                        if existed:
                            overwritten_files.append(rel)
                        continue
                    if policy.is_scratch(rel, mode=sym_mode):
                        dst_scratch = self.seed_scratch_dir / rel
                        existed = dst_scratch.exists() or dst_scratch.is_symlink()
                        scratch_entries.append((rel, src_path))
                        applied_files.append(rel)
                        if existed:
                            overwritten_files.append(rel)
                        continue

                    live = trunk_live.get(rel)
                    if live is not None and stat.S_ISDIR(int(live["mode"])):
                        raise IsADirectoryError(f"cannot overwrite directory with symlink: {rel!r}")
                    raw_target = os.fsencode(link_target)
                    sha, sz = self.ingest_tier1(raw_target)
                    tracked_paths.append(rel)
                    applied_files.append(rel)
                    if live is not None:
                        overwritten_files.append(rel)
                    if (
                        live is not None
                        and int(live["tier"]) == int(Tier.SOURCE)
                        and int(live["mode"]) == sym_mode
                        and live["sha256"] == sha
                    ):
                        continue
                    _ensure_trunk_ancestors(rel)
                    vid = self.create_version(
                        rel,
                        Tier.SOURCE,
                        sym_mode,
                        st.st_mtime_ns,
                        sha256=sha,
                        size=sz,
                        previous=_latest_history_vid(rel),
                        author=None,
                        is_trunk=True,
                    )
                    new_history[rel] = vid
                    continue

                decision = policy.classify_file(rel, src_path, mode=st.st_mode)
                if decision.is_shared:
                    dst_shared = self.shared_file_path(rel)
                    existed = dst_shared.exists() or dst_shared.is_symlink()
                    shared_entries.append((rel, src_path))
                    applied_files.append(rel)
                    if existed:
                        overwritten_files.append(rel)
                    continue
                if decision.tier == Tier.SCRATCH:
                    dst_scratch = self.seed_scratch_dir / rel
                    existed = dst_scratch.exists() or dst_scratch.is_symlink()
                    scratch_entries.append((rel, src_path))
                    applied_files.append(rel)
                    if existed:
                        overwritten_files.append(rel)
                    continue

                live = trunk_live.get(rel)
                if live is not None and stat.S_ISDIR(int(live["mode"])):
                    raise IsADirectoryError(f"cannot overwrite directory with file: {rel!r}")
                new_mode = stat.S_IFREG | stat.S_IMODE(st.st_mode)
                tracked_paths.append(rel)
                applied_files.append(rel)
                if live is not None:
                    overwritten_files.append(rel)

                if decision.tier == Tier.ARTIFACT:
                    put = self.cas.put_file(src_path, prefer_reflink=prefer_reflink)
                    if (
                        live is not None
                        and int(live["tier"]) == int(Tier.ARTIFACT)
                        and int(live["mode"]) == new_mode
                        and live["sha256"] == put.sha256
                    ):
                        continue
                    _ensure_trunk_ancestors(rel)
                    vid = self.create_version(
                        rel,
                        Tier.ARTIFACT,
                        new_mode,
                        st.st_mtime_ns,
                        sha256=put.sha256,
                        size=put.size,
                        previous=_latest_history_vid(rel),
                        author=None,
                        is_trunk=True,
                    )
                    new_history[rel] = vid
                else:
                    with src_path.open("rb") as fh:
                        sha, sz = self.ingest_tier1(fh)
                    if (
                        live is not None
                        and int(live["tier"]) == int(Tier.SOURCE)
                        and int(live["mode"]) == new_mode
                        and live["sha256"] == sha
                    ):
                        continue
                    _ensure_trunk_ancestors(rel)
                    prev_vid = _latest_history_vid(rel)
                    vid = self.create_version(
                        rel,
                        Tier.SOURCE,
                        new_mode,
                        st.st_mtime_ns,
                        sha256=sha,
                        size=sz,
                        previous=prev_vid,
                        author=None,
                        is_trunk=True,
                    )
                    self.refresh_version_semantics(vid)
                    new_history[rel] = vid
                    if rel == REPO_POLICY_RELPATH:
                        policy_changed = True

            pub_after = head
            trunk_advanced = False
            if new_history:
                pub_id = self.db.execute(
                    "INSERT INTO publications(session, reason, parent_pub, origin, created_at) "
                    "VALUES(NULL, ?, ?, ?, ?)",
                    (clean_reason, head, clean_origin, now_iso),
                ).lastrowid
                assert pub_id is not None
                pub_after = int(pub_id)
                self.db.executemany(
                    "INSERT INTO history(publication, path, version, note) VALUES(?, ?, ?, NULL)",
                    [(pub_after, p, vid) for p, vid in sorted(new_history.items())],
                )
                trunk_advanced = True

            if scratch_entries:
                active_sessions = [
                    str(r[0])
                    for r in self.db.execute(
                        "SELECT id FROM sessions WHERE status = 'active' ORDER BY id ASC"
                    ).fetchall()
                ]

        # Phase 3: Apply untracked Tier 3 scratch and `[shared]` entries on host filesystem.
        if scratch_entries:
            self.seed_scratch_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            merged_entries = set(self.seed_scratch_entries())
            for rel, src_path in scratch_entries:
                _clone_entry_reflink(
                    src_path,
                    self.seed_scratch_dir / rel,
                    prefer_reflink=prefer_reflink,
                )
                merged_entries.add(rel)
                for sid in active_sessions:
                    _clone_entry_reflink(
                        src_path,
                        self.scratch_file_path(sid, rel),
                        prefer_reflink=prefer_reflink,
                    )
            tmp_manifest = self.state_dir / f".{SEED_SCRATCH_MANIFEST_FILENAME}.{os.getpid()}.tmp"
            try:
                tmp_manifest.write_text(
                    json.dumps({"version": 1, "entries": sorted(merged_entries)}, indent=2) + "\n",
                    encoding="utf-8",
                )
                os.replace(tmp_manifest, self.seed_scratch_manifest_path)
            finally:
                _unlink_force(tmp_manifest)

        if shared_entries:
            self.shared_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
            for rel, src_path in shared_entries:
                _clone_entry_reflink(
                    src_path,
                    self.shared_file_path(rel),
                    prefer_reflink=prefer_reflink,
                )

        return TrunkOverlayResult(
            applied=bool(applied_files),
            applied_files=tuple(sorted(applied_files)),
            overwritten_files=tuple(sorted(overwritten_files)),
            skipped_files=tuple(sorted(skipped_files)),
            tracked_paths=tuple(sorted(tracked_paths)),
            policy_changed=policy_changed,
            publication_before=head,
            publication_after=pub_after,
            trunk_advanced=trunk_advanced,
        )

    def referenced_cas_hashes(self) -> set[str]:
        """Return all Tier 2 SHA-256 hashes referenced by trunk publications or active session drafts."""
        with self.read_transaction():
            rows = self.db.execute(
                """
                SELECT DISTINCT v.sha256
                FROM history h
                JOIN versions v ON v.id = h.version
                WHERE v.tier = 2 AND v.sha256 IS NOT NULL
                UNION
                SELECT DISTINCT v.sha256
                FROM nodes n
                JOIN sessions s ON s.id = n.session
                JOIN versions v ON v.id = n.version
                WHERE s.status = 'active' AND v.tier = 2 AND v.sha256 IS NOT NULL
                """
            ).fetchall()
            if self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoint_entries'").fetchone():
                rows.extend(self.db.execute("SELECT DISTINCT sha256 FROM checkpoint_entries WHERE tier=2"))
        return {str(r[0]) for r in rows if r[0]}

    @overload
    def gc_cas(self, blocking: Literal[True] = True) -> CasGcResult: ...

    @overload
    def gc_cas(self, blocking: Literal[False]) -> CasGcResult | None: ...

    @overload
    def gc_cas(self, blocking: bool = True) -> CasGcResult | None: ...

    def gc_cas(self, blocking: bool = True) -> CasGcResult | None:
        """Garbage-collect unreferenced Tier 2 draft objects from host CAS."""
        if self._read_only:
            raise ValueError("cannot run CAS GC on read-only PF store")
        if self.db.in_transaction:
            raise RuntimeError("cannot run CAS GC inside an active SQLite transaction")
        with self.cas.gc_lock(blocking=blocking) as acquired:
            if not acquired:
                return None
            return self.cas.gc(self.referenced_cas_hashes(), _lock_held=True)

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def versions_for_path(self, path: str) -> list[dict[str, Any]]:
        key = path_key(path)
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM versions WHERE path=? ORDER BY version ASC",
                (key,),
            ).fetchall()
        ]

    def drafts(self, session: str) -> list[dict[str, Any]]:
        self.session(session)
        v_cols = self.version_handle_cols("v")
        b_cols = self.version_handle_cols("b", prefix="base_")
        return [
            dict(r)
            for r in self.db.execute(
                f"""
                SELECT c.path, c.version AS version_id, v.version, {v_cols}, v.tier, v.mode, v.sha256,
                       v.size, v.mtime_ns, v.previous, c.base AS base_version_id,
                       b.version AS base_version, {b_cols}
                FROM changes c
                JOIN versions v ON v.id = c.version
                LEFT JOIN versions b ON b.id = c.base
                WHERE c.session = ?
                ORDER BY c.path
                """,
                (session,),
            ).fetchall()
        ]

    def snapshot(self, session: str) -> list[dict[str, Any]]:
        self.session(session)
        v_cols = self.version_handle_cols("v")
        return [
            dict(r)
            for r in self.db.execute(
                f"""
                SELECT n.id AS inode, n.path, v.id AS version_id, v.version, {v_cols}, v.tier,
                       v.mode, v.sha256, v.size, v.mtime_ns, v.previous
                FROM nodes n
                JOIN versions v ON v.id = n.version
                WHERE n.session = ? AND n.path IS NOT NULL
                ORDER BY n.path
                """,
                (session,),
            ).fetchall()
        ]

    def publication_snapshot(self, publication: int) -> list[dict[str, Any]]:
        exists = self.db.execute("SELECT 1 FROM publications WHERE id=?", (int(publication),)).fetchone()
        if exists is None:
            raise ValueError(f"unknown publication: {publication}")
        v_cols = self.version_handle_cols("v")
        return [
            dict(r)
            for r in self.db.execute(
                f"""
                SELECT v.path, v.id AS version_id, v.version, {v_cols}, v.tier, v.mode,
                       v.sha256, v.size, v.mtime_ns, v.previous
                FROM (
                    SELECT path, MAX(publication) AS pub
                    FROM history WHERE publication <= ?
                    GROUP BY path
                ) s
                JOIN history h ON h.path = s.path AND h.publication = s.pub
                JOIN versions v ON v.id = h.version
                WHERE v.mode != 0
                ORDER BY v.path
                """,
                (int(publication),),
            ).fetchall()
        ]

    def history(self, path: str) -> list[dict[str, Any]]:
        key = path_key(path)
        v_cols = self.version_handle_cols("v")
        return [
            dict(r)
            for r in self.db.execute(
                f"""
                SELECT h.path, v.id AS version_id, v.version, {v_cols}, v.tier, v.sha256, v.mode,
                       v.size, v.mtime_ns, p.id AS publication, p.session AS author,
                       p.reason, h.note, p.origin, p.created_at
                FROM history h
                JOIN publications p ON p.id = h.publication
                JOIN versions v ON v.id = h.version
                WHERE h.path = ?
                ORDER BY p.id ASC
                """,
                (key,),
            ).fetchall()
        ]

    def events(self, session: str, *, after: int = 0) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self.db.execute(
                """
                SELECT e.*, v.version AS version_num, v.tier, v.sha256 AS file_sha256
                FROM events e
                LEFT JOIN versions v ON v.id = e.version
                WHERE e.session = ? AND e.id > ?
                ORDER BY e.id ASC
                """,
                (session, int(after)),
            ).fetchall()
        ]

    def live_content(self, session: str, path: str) -> bytes:
        key = path_key(path)
        row = self.db.execute(
            """
            SELECT v.id, v.path, v.tier, v.mode, v.sha256, v.size
            FROM nodes n JOIN versions v ON v.id = n.version
            WHERE n.session = ? AND n.path = ?
            """,
            (session, key),
        ).fetchone()
        if row is None:
            fail(errno.ENOENT, key)
        if not row["mode"] or stat.S_ISDIR(row["mode"]):
            raise ValueError(f"{key} has no file content")
        return self.read_version_range(row, 0, int(row["size"]))

    def record_stale_notice_event(
        self,
        session_id: str,
        cmd: str,
        attempt_id: str | None,
        stale_artifacts_count: int,
        stale_tests_count: int,
        *,
        event_id: str | None = None,
        delivery_state: str = "generated",
        target_fingerprint: str | None = None,
        delivered_at_ns: int | None = None,
        channel: str | None = None,
        suppressed_count: int | None = None,
        ignored_count: int | None = None,
        logical_id: str | None = None,
        call_id: str | None = None,
    ) -> str | None:
        """Persist a deterministic stale-notice event with stable `event_id` and delivery state.

        If an undelivered row with the same `event_id` already exists (e.g. after a crash/retry
        before an accepted LLM turn), update that row in place so the exact `event_id` is reused
        without inflating event counts.
        """
        if self._read_only:
            return None
        clean_attempt = str(attempt_id).strip() if attempt_id is not None else None
        if not clean_attempt:
            clean_attempt = None
        eff_event_id = str(event_id).strip() if event_id else ""
        if not eff_event_id:
            basis_str = (
                f"sne\0{session_id}\0{cmd}\0{clean_attempt or ''}\0"
                f"{target_fingerprint or ''}\0{time.time_ns()}"
            )
            eff_event_id = f"sne_{hashlib.sha256(basis_str.encode('utf-8')).hexdigest()[:16]}"
        eff_state = str(delivery_state or "generated")
        with self.transaction(invalidate_meta=False):
            existing = None
            if event_id and eff_state in ("generated", "selected_for_request"):
                existing = self.db.execute(
                    """
                    SELECT id, delivery_state
                    FROM pf_stale_notice_events
                    WHERE event_id = ? AND session_id = ?
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (eff_event_id, str(session_id)),
                ).fetchone()
            if existing is not None and str(existing["delivery_state"] or "") != "delivered":
                self.db.execute(
                    """
                    UPDATE pf_stale_notice_events
                    SET cmd = ?,
                        attempt_id = COALESCE(?, attempt_id),
                        stale_artifacts_count = ?,
                        stale_tests_count = ?,
                        created_at = ?,
                        delivery_state = ?,
                        target_fingerprint = COALESCE(?, target_fingerprint),
                        channel = COALESCE(?, channel),
                        suppressed_count = COALESCE(?, suppressed_count),
                        ignored_count = COALESCE(?, ignored_count),
                        logical_id = COALESCE(?, logical_id),
                        call_id = COALESCE(?, call_id)
                    WHERE id = ?
                    """,
                    (
                        str(cmd),
                        clean_attempt,
                        int(stale_artifacts_count),
                        int(stale_tests_count),
                        time.time(),
                        eff_state,
                        target_fingerprint,
                        channel,
                        suppressed_count,
                        ignored_count,
                        logical_id or None,
                        call_id or None,
                        int(existing["id"]),
                    ),
                )
            else:
                self.db.execute(
                    """
                    INSERT INTO pf_stale_notice_events(
                        session_id, cmd, attempt_id,
                        stale_artifacts_count, stale_tests_count, created_at,
                        event_id, delivery_state, target_fingerprint, delivered_at_ns,
                        channel, suppressed_count, ignored_count, logical_id, call_id
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(session_id),
                        str(cmd),
                        clean_attempt,
                        int(stale_artifacts_count),
                        int(stale_tests_count),
                        time.time(),
                        eff_event_id,
                        eff_state,
                        target_fingerprint,
                        delivered_at_ns,
                        channel,
                        suppressed_count,
                        ignored_count,
                        logical_id or None,
                        call_id or None,
                    ),
                )
        return eff_event_id

    def load_notified_stale_drifts(
        self,
        session_id: str,
        *,
        managed_delivery: bool = False,
        attempt_id: str | None = None,
    ) -> dict[tuple[str, str], set[str]]:
        """Return already-notified drift tokens keyed by `(target_key, basis_act_id)`.

        In managed host-runner mode, only `delivery_state = 'delivered'` rows (plus rows
        emitted within the exact same `attempt_id`) suppress re-emission; unconfirmed
        `generated` / `selected_for_request` rows from a crashed prior turn do NOT suppress.
        In standalone CLI mode (`managed_delivery=False`), any prior emitted state suppresses.
        """
        if not self.has_stale_notice_targets_table():
            return {}
        clean_attempt = str(attempt_id).strip() if attempt_id else None
        if managed_delivery:
            if clean_attempt:
                rows = self.db.execute(
                    """
                    SELECT target_key, basis_act_id, drifts_json
                    FROM pf_stale_notice_targets
                    WHERE session_id = ?
                      AND (delivery_state = 'delivered' OR attempt_id = ?)
                    """,
                    (str(session_id), clean_attempt),
                ).fetchall()
            else:
                rows = self.db.execute(
                    """
                    SELECT target_key, basis_act_id, drifts_json
                    FROM pf_stale_notice_targets
                    WHERE session_id = ? AND delivery_state = 'delivered'
                    """,
                    (str(session_id),),
                ).fetchall()
        else:
            rows = self.db.execute(
                """
                SELECT target_key, basis_act_id, drifts_json
                FROM pf_stale_notice_targets
                WHERE session_id = ?
                  AND delivery_state IN ('generated', 'selected_for_request', 'delivered')
                """,
                (str(session_id),),
            ).fetchall()
        out: dict[tuple[str, str], set[str]] = {}
        for row in rows:
            key = (str(row["target_key"]), str(row["basis_act_id"]))
            try:
                tokens = json.loads(str(row["drifts_json"] or "[]"))
            except (ValueError, TypeError):
                tokens = []
            if isinstance(tokens, list):
                out.setdefault(key, set()).update(str(t) for t in tokens if t)
        return out

    def record_stale_notice_targets(
        self,
        session_id: str,
        event_id: str,
        targets: Sequence[tuple[str, str, str, Sequence[str]]],
        *,
        delivery_state: str = "generated",
        attempt_id: str | None = None,
        logical_id: str | None = None,
        call_id: str | None = None,
        delivered_at_ns: int | None = None,
    ) -> None:
        """Upsert per-target stale notice state rows bound to `event_id` without downgrading `delivered`."""
        if self._read_only or not targets or not self.has_stale_notice_targets_table():
            return
        clean_attempt = str(attempt_id).strip() if attempt_id else None
        now_ns = time.time_ns()
        with self.transaction(invalidate_meta=False):
            for target_key, basis_act_id, drift_fp, drift_tokens in targets:
                drifts_json = json.dumps(sorted({str(t) for t in drift_tokens if t}), ensure_ascii=False)
                self.db.execute(
                    """
                    INSERT INTO pf_stale_notice_targets(
                        session_id, target_key, basis_act_id, drift_fingerprint,
                        event_id, delivery_state, drifts_json,
                        attempt_id, logical_id, call_id, created_at_ns, delivered_at_ns
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, target_key, basis_act_id, drift_fingerprint) DO UPDATE SET
                        event_id = excluded.event_id,
                        delivery_state = excluded.delivery_state,
                        drifts_json = excluded.drifts_json,
                        attempt_id = COALESCE(excluded.attempt_id, pf_stale_notice_targets.attempt_id),
                        logical_id = COALESCE(excluded.logical_id, pf_stale_notice_targets.logical_id),
                        call_id = COALESCE(excluded.call_id, pf_stale_notice_targets.call_id),
                        delivered_at_ns = excluded.delivered_at_ns
                    WHERE pf_stale_notice_targets.delivery_state != 'delivered'
                    """,
                    (
                        str(session_id),
                        str(target_key),
                        str(basis_act_id),
                        str(drift_fp),
                        str(event_id),
                        str(delivery_state),
                        drifts_json,
                        clean_attempt,
                        logical_id or None,
                        call_id or None,
                        now_ns,
                        delivered_at_ns,
                    ),
                )

    def mark_stale_notices_selected(
        self,
        event_ids: Sequence[str],
        *,
        logical_id: str | None = None,
        call_id: str | None = None,
    ) -> None:
        """Transition `generated` stale notice events/targets to `selected_for_request`."""
        if self._read_only:
            return
        clean_ids = sorted({str(eid).strip() for eid in event_ids if eid and str(eid).strip()})
        if not clean_ids:
            return
        placeholders = ",".join("?" for _ in clean_ids)
        with self.transaction(invalidate_meta=False):
            self.db.execute(
                f"""
                UPDATE pf_stale_notice_events
                SET delivery_state = 'selected_for_request',
                    logical_id = COALESCE(?, logical_id),
                    call_id = COALESCE(?, call_id)
                WHERE event_id IN ({placeholders})
                  AND COALESCE(delivery_state, 'generated') = 'generated'
                """,
                (logical_id or None, call_id or None, *clean_ids),
            )
            if self.has_stale_notice_targets_table():
                self.db.execute(
                    f"""
                    UPDATE pf_stale_notice_targets
                    SET delivery_state = 'selected_for_request',
                        logical_id = COALESCE(?, logical_id),
                        call_id = COALESCE(?, call_id)
                    WHERE event_id IN ({placeholders})
                      AND delivery_state = 'generated'
                    """,
                    (logical_id or None, call_id or None, *clean_ids),
                )

    def confirm_stale_notices_delivered(
        self,
        event_ids: Sequence[str],
        *,
        logical_id: str | None = None,
        call_id: str | None = None,
        delivered_at_ns: int | None = None,
    ) -> None:
        """Atomically mark stale notice events & targets `delivered` after an `ok` LLM turn."""
        if self._read_only:
            return
        clean_ids = sorted({str(eid).strip() for eid in event_ids if eid and str(eid).strip()})
        if not clean_ids:
            return
        ts_ns = int(delivered_at_ns) if delivered_at_ns is not None else time.time_ns()
        placeholders = ",".join("?" for _ in clean_ids)
        with self.transaction(invalidate_meta=False):
            self.db.execute(
                f"""
                UPDATE pf_stale_notice_events
                SET delivery_state = 'delivered',
                    delivered_at_ns = COALESCE(delivered_at_ns, ?),
                    logical_id = COALESCE(?, logical_id),
                    call_id = COALESCE(?, call_id)
                WHERE event_id IN ({placeholders})
                  AND COALESCE(delivery_state, 'generated') NOT IN ('suppressed_dedup', 'ignored_not_eligible')
                """,
                (ts_ns, logical_id or None, call_id or None, *clean_ids),
            )
            if self.has_stale_notice_targets_table():
                self.db.execute(
                    f"""
                    UPDATE pf_stale_notice_targets
                    SET delivery_state = 'delivered',
                        delivered_at_ns = COALESCE(delivered_at_ns, ?),
                        logical_id = COALESCE(?, logical_id),
                        call_id = COALESCE(?, call_id)
                    WHERE event_id IN ({placeholders})
                    """,
                    (ts_ns, logical_id or None, call_id or None, *clean_ids),
                )

    def stale_notice_events_for_attempt(
        self,
        session_id: str,
        attempt_id: str,
    ) -> list[dict[str, Any]]:
        """Return emitted stale notice events (with targets) recorded during `attempt_id`."""
        clean_attempt = str(attempt_id or "").strip()
        if not clean_attempt:
            return []
        cols = {
            str(r["name"])
            for r in self.db.execute("PRAGMA table_info(pf_stale_notice_events)").fetchall()
        }
        if not cols or "event_id" not in cols:
            return []
        rows = self.db.execute(
            """
            SELECT id, cmd, event_id, delivery_state, target_fingerprint, channel,
                   stale_artifacts_count, stale_tests_count
            FROM pf_stale_notice_events
            WHERE session_id = ? AND attempt_id = ?
              AND COALESCE(delivery_state, 'generated') IN ('generated', 'selected_for_request')
              AND (stale_artifacts_count > 0 OR stale_tests_count > 0)
            ORDER BY id ASC
            """,
            (str(session_id), clean_attempt),
        ).fetchall()
        out: list[dict[str, Any]] = []
        has_targets = self.has_stale_notice_targets_table()
        for r in rows:
            eid = str(r["event_id"] or "")
            targets: list[dict[str, Any]] = []
            if eid and has_targets:
                for tr in self.db.execute(
                    """
                    SELECT target_key, basis_act_id, drift_fingerprint, drifts_json
                    FROM pf_stale_notice_targets
                    WHERE session_id = ? AND event_id = ?
                    """,
                    (str(session_id), eid),
                ).fetchall():
                    try:
                        drifts = json.loads(str(tr["drifts_json"] or "[]"))
                    except (ValueError, TypeError):
                        drifts = []
                    targets.append(
                        {
                            "target_key": str(tr["target_key"]),
                            "basis_act_id": str(tr["basis_act_id"]),
                            "drift_fingerprint": str(tr["drift_fingerprint"]),
                            "drifts": [str(d) for d in drifts] if isinstance(drifts, list) else [],
                        }
                    )
            out.append(
                {
                    "id": int(r["id"]),
                    "cmd": str(r["cmd"]),
                    "event_id": eid,
                    "delivery_state": str(r["delivery_state"] or "generated"),
                    "target_fingerprint": str(r["target_fingerprint"] or ""),
                    "channel": str(r["channel"] or ""),
                    "stale_artifacts_count": int(r["stale_artifacts_count"]),
                    "stale_tests_count": int(r["stale_tests_count"]),
                    "targets": targets,
                }
            )
        return out
