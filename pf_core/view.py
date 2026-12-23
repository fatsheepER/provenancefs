"""POSIX FUSE session view with 3-Tier routing, deferred CAS hashing, and CPR command folding.

Responsibilities:
- Tier 1 (Source): chunk-deduplicated SQLite storage via `Store`.
- Tier 2 (Artifact): staging files on the store's host filesystem, deferred single-pass
  SHA-256 + Btrfs `FICLONE` ingestion into `CasStore` at command boundary or close,
  with automatic GC of unreferenced old draft objects.
- Tier 3 (Scratch / Ignored): direct host pass-through under `sessions/<session>/scratch/`,
  completely excluded from SQLite `versions`, `nodes`, `changes`, `events`, and lineage.
- CPR (Command-Level Path Reduction): `begin_command()` / `end_command()` buffers all
  Tier 1 & Tier 2 mutations within a command execution window and freezes them into at
  most one continuous version transition per surviving path (`path@vN -> path@vN+1`,
  unbroken `previous` chain), pruning ephemeral create+unlink and `.tmp -> rename` churn.
"""

from __future__ import annotations

import errno
import logging
import os
import posixpath
import shutil
import stat
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from .cas import CasGcResult, stream_sha256
from .contracts import Tier
from .policy import REPO_POLICY_RELPATH, PolicyEngine
from .store import (
    Store,
    _rmtree_force,
    _unlink_force,
    basename_of,
    check_relative_symlink,
    child_path,
    digest_bytes,
    fail,
    parent_path,
    path_key,
)

logger = logging.getLogger(__name__)

SPILL_THRESHOLD = 256 * 1024  # 256 KiB before spilling provisional Tier 1 writes to staging disk
CMD_INODE_BASE = 1 << 40
SCRATCH_INODE_BASE = 1 << 48
SHARED_INODE_BASE = 1 << 52
SHARED_CREATE_INODE_BASE = 1 << 53
EPHEMERAL_PRUNED_CAP = 4096
MISSING_PATHS_CAP = 16_384
EXCLUSIVE_SCRATCH_DIR_FD_CAP = 256


def _fast_path_key(path: str) -> str:
    """Fast-path equivalent of `path_key` for canonical FUSE paths (`/a/b/c`)."""
    if path == "/":
        return "/"
    if (
        isinstance(path, str)
        and len(path) > 1
        and path[0] == "/"
        and "\x00" not in path
        and "//" not in path
        and "/./" not in path
        and "/../" not in path
        and not path.endswith(("/", "/.", "/.."))
    ):
        return path[1:]
    return path_key(path)


@dataclass(slots=True)
class _SharedCreateState:
    """In-flight `[shared]` regular file state during its initial `create()`..`release()` window."""

    ino: int
    refcnt: int
    os_fd: int
    mode: int
    host_path: Path
    key: str


@dataclass(slots=True)
class OpenHandle:
    fh: int
    inode: int
    writable: bool
    pid: int
    is_dir: bool = False
    is_scratch: bool = False
    is_shared_create: bool = False
    os_fd: int | None = None
    scratch_path: Path | None = None
    scratch_key: str | None = None
    shared_key: str | None = None


@dataclass(frozen=True, slots=True)
class CommandFreezeResult:
    """Summary returned by `View.end_command()` after CPR folding."""

    command_id: str
    created_versions: dict[str, int] = field(default_factory=dict)
    modified_versions: dict[str, int] = field(default_factory=dict)
    rewritten_versions: dict[str, int] = field(default_factory=dict)
    deleted_versions: dict[str, int] = field(default_factory=dict)
    folded_ops_count: int = 0
    ephemeral_pruned_paths: tuple[str, ...] = ()
    ephemeral_pruned_count: int = 0
    cas_methods: dict[str, str] = field(default_factory=dict)
    gc_result: CasGcResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "created_versions": dict(self.created_versions),
            "modified_versions": dict(self.modified_versions),
            "rewritten_versions": dict(self.rewritten_versions),
            "deleted_versions": dict(self.deleted_versions),
            "folded_ops_count": self.folded_ops_count,
            "ephemeral_pruned_paths": list(self.ephemeral_pruned_paths),
            "ephemeral_pruned_count": self.ephemeral_pruned_count,
            "cas_methods": dict(self.cas_methods),
            "gc_removed": self.gc_result.removed_objects if self.gc_result else 0,
            "gc_bytes_freed": self.gc_result.bytes_freed if self.gc_result else 0,
        }


@dataclass(slots=True)
class _DirtyState:
    """Buffered dirty state for a regular file mutated outside a CPR command window."""

    inode: int
    path: str
    live_path: str | None
    base_version_id: int
    base_tier: int
    base_mode: int
    base_sha256: str | None
    base_size: int
    base_mtime_ns: int
    size: int
    mtime_ns: int
    last_writer_pid: int
    op: str
    buf: bytearray | None = None
    staging_path: Path | None = None
    staging_fp: BinaryIO | None = None
    write_offset: int | None = None
    write_chunk: bytes | None = None
    multi_write: bool = False

    def close_and_cleanup(self, *, delete_staging: bool = True) -> None:
        if self.staging_fp is not None:
            try:
                self.staging_fp.close()
            finally:
                self.staging_fp = None
        if delete_staging and self.staging_path is not None:
            _unlink_force(self.staging_path)
            self.staging_path = None


@dataclass(slots=True)
class _CmdEntry:
    """Mutable overlay entry inside an active CPR command window."""

    inode: int
    path: str | None  # canonical store path, or None if detached while open
    mode: int  # 0 == tombstone (deleted)
    mtime_ns: int
    size: int = 0
    symlink_target: bytes | None = None
    buf: bytearray | None = None
    staging_path: Path | None = None
    staging_fp: BinaryIO | None = None
    clean_source: dict[str, Any] | None = None  # original SQLite version row if bytes untouched
    content_dirty: bool = False
    write_ts_ns: int | None = None
    first_write_ns: int | None = None

    def close_and_cleanup(self, *, delete_staging: bool = True) -> None:
        if self.staging_fp is not None:
            try:
                self.staging_fp.close()
            finally:
                self.staging_fp = None
        if delete_staging and self.staging_path is not None:
            _unlink_force(self.staging_path)
            self.staging_path = None


@dataclass(slots=True)
class _ActiveCommand:
    command_id: str
    entries: dict[str, _CmdEntry] = field(default_factory=dict)
    pre: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    inodes: dict[int, _CmdEntry] = field(default_factory=dict)
    children_by_parent: dict[str, set[str]] = field(default_factory=dict)
    ephemeral_pruned: set[str] = field(default_factory=set)
    ephemeral_pruned_count: int = 0
    folded_ops: int = 0
    next_temp_inode: int = CMD_INODE_BASE
    prior_flushes: list[CommandFreezeResult] = field(default_factory=list)


def _ensure_parent_dirs(path: Path) -> None:
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)


def compute_st_blocks(mode: int, size: int, *, raw_blocks: int | None = None) -> int:
    """Compute POSIX 512-byte `st_blocks` for FUSE `getattr()`.

    - Directories and symlinks always return `0`.
    - When `raw_blocks` is provided (Tier 3 scratch regular files passing through host
      `os.lstat().st_blocks` / `os.fstat().st_blocks`), return `int(raw_blocks)` so
      sparse files preserve their actual allocated block count.
    - Regular files without `raw_blocks` return `0` when `size <= 0`, otherwise
      `((int(size) + 4095) // 4096) * 8` (POSIX 512B block units aligned to 4 KiB).
    """
    if stat.S_ISDIR(mode) or stat.S_ISLNK(mode):
        return 0
    if raw_blocks is not None:
        return int(raw_blocks)
    if stat.S_ISREG(mode):
        nbytes = int(size)
        if nbytes <= 0:
            return 0
        return ((nbytes + 4095) // 4096) * 8
    return 0


class View:
    """Durable per-session POSIX view supporting libfuse3, 3-Tier storage, CAS, and CPR."""

    SPILL_THRESHOLD = SPILL_THRESHOLD

    def __init__(
        self,
        store: Store,
        session: str,
        *,
        auto_gc: bool = True,
        prefer_reflink: bool = True,
        strict_symlinks: bool = False,
        shared_target_prefix: str | Path | None = None,
    ) -> None:
        self.store = store
        self.db = store.db
        self.session = session
        self.auto_gc = auto_gc
        self.prefer_reflink = prefer_reflink
        self.strict_symlinks = strict_symlinks
        raw_prefix = str(store.shared_dir) if shared_target_prefix is None else os.fspath(shared_target_prefix)
        self._shared_target_prefix: str = raw_prefix.rstrip("/") or "/"
        self._lock = threading.RLock()

        # Verify session exists.
        self.store.session(session)

        self._policy: PolicyEngine = self.store.resolve_policy(session)
        self._policy_gen = 0
        self._policy_has_tier3_negation = any(p.startswith("!") for p in self._policy._tier3_patterns)
        self._local_epoch = 0
        self._cached_dv: int | None = None
        self._cached_epoch: int | None = None
        self._cached_write_epoch: int | None = None

        self._scratch_root: Path = self.store.session_scratch_dir(session)
        self._scratch_root_str: str = str(self._scratch_root)
        self._scratch_root_real: str | None = None
        # Bounded LRU of proven exclusive whole-subtree scratch dirs: dir_key -> (dir_fd, host_dir_str)
        self._exclusive_scratch_dirs: OrderedDict[str, tuple[int, str]] = OrderedDict()

        self._node_by_path: dict[str, dict[str, Any]] = {}
        self._node_by_inode_cache: dict[int, dict[str, Any]] = {}
        self._missing_paths: set[str] = set()
        self._children_by_path: dict[str, list[str]] = {}
        self._children_entries_by_path: dict[str, list[tuple[str, int, int]]] = {}
        self._dir_links_by_path: dict[str, int] = {}
        self._basis: int | None = None

        self._handles: dict[int, OpenHandle] = {}
        self._open_file_handle_counts: dict[int, int] = {}
        self._next_fh = 1
        self._dirty: dict[int, _DirtyState] = {}
        self._coalesce_created: dict[int, int] = {}  # inode -> freshly created 0-byte version id
        self._recent_trunc_zero: dict[int, tuple[int, int, int]] = {}  # inode -> (zero_vid, prior_vid, pid)
        self._kernel_cached_version: dict[int, int] = {}
        self._detached_inodes: set[int] = set()

        # Scratch synthetic inode map (host (dev, ino) -> scratch_inode)
        self._scratch_inode_map: dict[tuple[int, int], int] = {}
        self._next_scratch_inode = SCRATCH_INODE_BASE

        # Dual independent inode spaces for `[shared]`:
        # - `SHARED_INODE_BASE`: virtual `S_IFLNK` redirection nodes
        # - `SHARED_CREATE_INODE_BASE`: temporary `S_IFREG` nodes during initial `create()` window
        self._shared_inode_map: dict[str, int] = {}
        self._next_shared_inode = SHARED_INODE_BASE
        self._open_shared_create: dict[str, _SharedCreateState] = {}
        self._open_shared_create_by_ino: dict[int, _SharedCreateState] = {}
        self._next_shared_create_inode = SHARED_CREATE_INODE_BASE

        # Active CPR command window (None when outside a command)
        self._cmd: _ActiveCommand | None = None

    @property
    def policy(self) -> PolicyEngine:
        return self._policy

    @property
    def shared_target_prefix(self) -> str:
        return self._shared_target_prefix

    @property
    def in_command(self) -> bool:
        return self._cmd is not None

    # ------------------------------------------------------------------
    # Cache & transaction helpers
    # ------------------------------------------------------------------

    def _set_policy(self, policy: PolicyEngine) -> None:
        self._policy = policy
        self._policy_gen += 1
        self._policy_has_tier3_negation = any(p.startswith("!") for p in policy._tier3_patterns)
        self._clear_exclusive_scratch_dirs()

    def _clear_exclusive_scratch_dirs(self) -> None:
        if not self._exclusive_scratch_dirs:
            return
        items = list(self._exclusive_scratch_dirs.values())
        self._exclusive_scratch_dirs.clear()
        for fd, _host_dir in items:
            with suppress(OSError):
                os.close(fd)

    def _evict_exclusive_scratch_dir(self, key: str, *, include_descendants: bool = True) -> None:
        if not self._exclusive_scratch_dirs:
            return
        if key == "/":
            self._clear_exclusive_scratch_dirs()
            return
        removed = self._exclusive_scratch_dirs.pop(key, None)
        if removed is not None:
            with suppress(OSError):
                os.close(removed[0])
        if include_descendants and self._exclusive_scratch_dirs:
            prefix = key + "/"
            stale = [k for k in self._exclusive_scratch_dirs if k.startswith(prefix)]
            for k in stale:
                item = self._exclusive_scratch_dirs.pop(k, None)
                if item is not None:
                    with suppress(OSError):
                        os.close(item[0])

    def _clear_cache(self) -> None:
        self._node_by_path.clear()
        self._node_by_inode_cache.clear()
        self._missing_paths.clear()
        self._children_by_path.clear()
        self._children_entries_by_path.clear()
        self._dir_links_by_path.clear()
        self._basis = None
        self._clear_exclusive_scratch_dirs()

    def _adjust_dir_links_cache(self, parent: str | None, delta: int) -> None:
        if parent is None:
            return
        cached = self._dir_links_by_path.get(parent)
        if cached is not None:
            updated = cached + delta
            if updated < 2:
                self._dir_links_by_path.pop(parent, None)
            else:
                self._dir_links_by_path[parent] = updated

    def _evict_dir_caches(self, key: str, *, include_descendants: bool = False) -> None:
        self._dir_links_by_path.pop(key, None)
        self._children_by_path.pop(key, None)
        self._children_entries_by_path.pop(key, None)
        if include_descendants:
            if key == "/":
                self._dir_links_by_path.clear()
                self._children_by_path.clear()
                self._children_entries_by_path.clear()
            else:
                prefix = key + "/"
                for cache in (
                    self._dir_links_by_path,
                    self._children_by_path,
                    self._children_entries_by_path,
                ):
                    stale = [k for k in cache if k.startswith(prefix)]
                    for k in stale:
                        cache.pop(k, None)

    def _invalidate_cache(self) -> None:
        self._local_epoch += 1
        self._clear_cache()

    def _sync_cache(self) -> None:
        if self.db.in_transaction:
            return
        dv = int(self.db.execute("PRAGMA data_version").fetchone()[0])
        write_epoch = self.store._write_epoch
        external = dv != self._cached_dv or write_epoch != self._cached_write_epoch
        if external or self._local_epoch != self._cached_epoch:
            self._clear_cache()
            self._cached_dv = dv
            self._cached_epoch = self._local_epoch
            self._cached_write_epoch = write_epoch
            if external:
                self._kernel_cached_version.clear()
                self._set_policy(self.store.resolve_policy(self.session))

    @contextmanager
    def _mutation_tx(self, *, reload_policy: bool = False):
        prev_write_epoch = self.store._write_epoch
        with self.store.transaction():
            dv = int(self.db.execute("PRAGMA data_version").fetchone()[0])
            external = (
                (self._cached_dv is not None and dv != self._cached_dv)
                or (self._cached_write_epoch is not None and prev_write_epoch != self._cached_write_epoch)
            )
            self._invalidate_cache()
            yield
        self._cached_dv = int(self.db.execute("PRAGMA data_version").fetchone()[0])
        self._cached_write_epoch = self.store._write_epoch
        self._cached_epoch = self._local_epoch
        if reload_policy or external:
            self._set_policy(self.store.resolve_policy(self.session))

    def _run_opportunistic_gc(self) -> CasGcResult | None:
        """Best-effort non-blocking CAS GC; isolates OSError from FUSE/command paths."""
        try:
            return self.store.gc_cas(blocking=False)
        except OSError as exc:
            logger.warning("Opportunistic CAS GC skipped: %s", exc)
            return None

    def reload_policy(self) -> PolicyEngine:
        """Reload `PolicyEngine` from BUILTIN < HOST_TASK < live repo `pf.toml`."""
        with self._lock:
            self._set_policy(self.store.resolve_policy(self.session))
            self._invalidate_cache()
            self._kernel_cached_version.clear()
            return self._policy

    def _get_basis(self) -> int:
        if not self.db.in_transaction:
            self._sync_cache()
            if self._basis is not None:
                return self._basis
        basis = int(self.db.execute("SELECT basis FROM sessions WHERE id=?", (self.session,)).fetchone()[0])
        if not self.db.in_transaction:
            self._basis = basis
        return basis

    def _alloc_handle(
        self,
        inode: int,
        *,
        writable: bool,
        pid: int,
        is_dir: bool = False,
        is_scratch: bool = False,
        is_shared_create: bool = False,
        os_fd: int | None = None,
        scratch_path: Path | None = None,
        scratch_key: str | None = None,
        shared_key: str | None = None,
    ) -> int:
        fh = self._next_fh
        self._next_fh += 1
        self._handles[fh] = OpenHandle(
            fh=fh,
            inode=inode,
            writable=writable,
            pid=pid,
            is_dir=is_dir,
            is_scratch=is_scratch,
            is_shared_create=is_shared_create,
            os_fd=os_fd,
            scratch_path=scratch_path,
            scratch_key=scratch_key,
            shared_key=shared_key,
        )
        if not is_dir:
            self._open_file_handle_counts[inode] = self._open_file_handle_counts.get(inode, 0) + 1
        return fh

    def _decr_open_file_handle(self, inode: int) -> None:
        cnt = self._open_file_handle_counts.get(inode, 0)
        if cnt <= 1:
            self._open_file_handle_counts.pop(inode, None)
        else:
            self._open_file_handle_counts[inode] = cnt - 1

    def _get_handle(self, fh: int) -> OpenHandle:
        handle = self._handles.get(fh)
        if handle is None:
            fail(errno.EBADF, fh)
            raise AssertionError  # unreachable
        return handle

    def _has_open_handles(self, inode: int) -> bool:
        return self._open_file_handle_counts.get(inode, 0) > 0

    def _alloc_staging_path(self, prefix: str = "stage") -> Path:
        sdir = self.store.session_staging_dir(self.session)
        sdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        return sdir / f".pf-{prefix}-{os.getpid()}-{uuid.uuid4().hex[:12]}"

    # ------------------------------------------------------------------
    # `[shared]` virtual symlink & create-window helpers
    # ------------------------------------------------------------------

    def _shared_inode(self, key: str) -> int:
        existing = self._shared_inode_map.get(key)
        if existing is not None:
            return existing
        ino = self._next_shared_inode
        self._next_shared_inode += 1
        self._shared_inode_map[key] = ino
        return ino

    def _alloc_shared_create_inode(self) -> int:
        ino = self._next_shared_create_inode
        self._next_shared_create_inode += 1
        return ino

    def _shared_symlink_target(self, key: str) -> str:
        return posixpath.join(self._shared_target_prefix, key)

    def _is_shared_path(self, key: str, *, mode: int = stat.S_IFREG | 0o644) -> bool:
        if key == "/" or not self._policy.shared_patterns:
            return False
        return self._policy.is_shared(key, mode=mode)

    def _shared_dir_is_world_writable(self) -> bool:
        try:
            return (os.stat(self.store.shared_dir).st_mode & 0o002) != 0
        except OSError:
            return False

    def _ensure_shared_parent_dirs(self, target: Path) -> None:
        base = self.store.shared_dir
        if not base.exists():
            base.mkdir(mode=0o755, parents=True, exist_ok=True)
        world_writable = self._shared_dir_is_world_writable()
        parent = target.parent
        if parent == base:
            return
        missing: list[Path] = []
        cur = parent
        while cur != base and not cur.exists():
            missing.append(cur)
            if cur.parent == cur:
                break
            cur = cur.parent
        parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        if world_writable:
            for d in reversed(missing):
                with suppress(OSError):
                    os.chmod(d, 0o777)

    def _chmod_new_shared_dir(self, path: Path, mode: int) -> None:
        if self._shared_dir_is_world_writable():
            with suppress(OSError):
                os.chmod(path, 0o777)
        else:
            with suppress(OSError):
                os.chmod(path, stat.S_IMODE(mode) or 0o755)

    def _chmod_new_shared_file(self, path_or_fd: Path | int, mode: int) -> None:
        eff_mode = (mode & 0o777) | 0o666 if self._shared_dir_is_world_writable() else (stat.S_IMODE(mode) or 0o644)
        with suppress(OSError):
            if isinstance(path_or_fd, int):
                os.fchmod(path_or_fd, eff_mode)
            else:
                os.chmod(path_or_fd, eff_mode)

    def _shared_symlink_row(self, key: str, st: os.stat_result) -> dict[str, Any]:
        target = self._shared_symlink_target(key)
        target_bytes = os.fsencode(target)
        return {
            "inode": self._shared_inode(key),
            "path": key,
            "live_path": key,
            "mode": stat.S_IFLNK | 0o777,
            "size": len(target_bytes),
            "mtime_ns": int(st.st_mtime_ns),
            "ctime_ns": int(st.st_ctime_ns),
            "st_nlink": 1,
            "st_blocks": 0,
            "tier": int(Tier.SCRATCH),
            "is_scratch": False,
            "is_shared": True,
            "is_shared_create": False,
            "shared_target": target,
            "host_mode": int(st.st_mode),
        }

    def _shared_create_stat_row(self, state: _SharedCreateState) -> dict[str, Any]:
        try:
            st = os.fstat(state.os_fd)
        except OSError as exc:
            fail(exc.errno or errno.EBADF, state.key)
            raise AssertionError from exc
        is_live = self._open_shared_create.get(state.key) is state
        return {
            "inode": state.ino,
            "path": state.key,
            "live_path": state.key if is_live else None,
            "mode": stat.S_IFREG | stat.S_IMODE(st.st_mode),
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "ctime_ns": int(st.st_ctime_ns),
            "st_nlink": 1 if is_live else 0,
            "st_blocks": int(st.st_blocks),
            "tier": int(Tier.SCRATCH),
            "is_scratch": False,
            "is_shared": True,
            "is_shared_create": True,
        }

    # ------------------------------------------------------------------
    # Tier 3 Scratch helpers (direct host pass-through, zero SQLite!)
    # ------------------------------------------------------------------

    def _scratch_inode(self, st: os.stat_result) -> int:
        key = (st.st_dev, st.st_ino)
        existing = self._scratch_inode_map.get(key)
        if existing is not None:
            return existing
        ino = self._next_scratch_inode
        self._next_scratch_inode += 1
        self._scratch_inode_map[key] = ino
        return ino

    def _scratch_host_path_str(self, key: str) -> str:
        if key == "/":
            return self._scratch_root_str
        return f"{self._scratch_root_str}/{key}"

    def _scratch_host_path(self, key: str) -> Path:
        if key == "/":
            return self._scratch_root
        return Path(f"{self._scratch_root_str}/{key}")

    def _can_use_exclusive_scratch(self) -> bool:
        if self._policy.shared_patterns or self._policy_has_tier3_negation:
            return False
        return not (self._cmd is not None and REPO_POLICY_RELPATH in self._cmd.entries)

    def _ensure_scratch_root_real(self) -> str:
        if self._scratch_root_real is None:
            self._scratch_root_real = os.path.realpath(self._scratch_root_str)
        return self._scratch_root_real

    def _store_exclusive_scratch_dir(self, dir_key: str, fd: int, host_dir_str: str) -> int:
        old = self._exclusive_scratch_dirs.pop(dir_key, None)
        if old is not None:
            with suppress(OSError):
                os.close(old[0])
        self._exclusive_scratch_dirs[dir_key] = (fd, host_dir_str)
        while len(self._exclusive_scratch_dirs) > EXCLUSIVE_SCRATCH_DIR_FD_CAP:
            _evicted_k, (evicted_fd, _evicted_p) = self._exclusive_scratch_dirs.popitem(last=False)
            with suppress(OSError):
                os.close(evicted_fd)
        return fd

    def _admit_exclusive_scratch_child_dir(self, dir_key: str, parent_fd: int, bname: str) -> int | None:
        """Admit a direct child directory of an already-proven exclusive scratch directory."""
        if not self._can_use_exclusive_scratch():
            return None
        existing = self._exclusive_scratch_dirs.get(dir_key)
        if existing is not None:
            return existing[0]
        try:
            fd = os.open(
                bname,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=parent_fd,
            )
        except OSError:
            return None
        return self._store_exclusive_scratch_dir(dir_key, fd, self._scratch_host_path_str(dir_key))

    def _try_admit_exclusive_scratch_dir(self, dir_key: str) -> int | None:
        """Admit `dir_key` into the host `dir_fd` fast-path ONLY if whole-subtree scratch is provable."""
        if dir_key == "/" or not self._can_use_exclusive_scratch():
            return None
        existing = self._exclusive_scratch_dirs.get(dir_key)
        if existing is not None:
            return existing[0]

        parent = parent_path(dir_key)
        if parent is not None and parent in self._exclusive_scratch_dirs:
            return self._admit_exclusive_scratch_child_dir(
                dir_key,
                self._exclusive_scratch_dirs[parent][0],
                dir_key.rsplit("/", 1)[1],
            )

        # Must be whole-subtree Tier 3 ignored (with zero `!` negations and zero `[shared]` patterns).
        if not self._policy.is_scratch(dir_key, is_dir=True):
            return None

        # Must have zero active CPR entries at or under `dir_key`.
        prefix = dir_key + "/"
        if self._cmd is not None and self._cmd.entries:
            if dir_key in self._cmd.entries:
                return None
            for k in self._cmd.entries:
                if k.startswith(prefix):
                    return None

        # Must have zero tracked SQLite nodes at or under `dir_key` (one indexed probe on admission).
        upper = dir_key + "0"
        if (
            self.db.execute(
                "SELECT 1 FROM nodes WHERE session=? AND (path=? OR (path>=? AND path<?)) LIMIT 1",
                (self.session, dir_key, prefix, upper),
            ).fetchone()
            is not None
        ):
            return None

        host_dir_str = self._scratch_host_path_str(dir_key)
        root_real = self._ensure_scratch_root_real()
        real_dir = os.path.realpath(host_dir_str)
        if real_dir != root_real and not real_dir.startswith(root_real + "/"):
            return None

        try:
            fd = os.open(host_dir_str, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError:
            return None
        return self._store_exclusive_scratch_dir(dir_key, fd, host_dir_str)

    def _exclusive_scratch_parent(self, key: str) -> tuple[int, str, str] | None:
        """Return `(parent_dir_fd, parent_key, basename)` if `key`'s parent is a cached exclusive scratch dir."""
        if not self._exclusive_scratch_dirs or "/" not in key or not self._can_use_exclusive_scratch():
            return None
        parent, bname = key.rsplit("/", 1)
        entry = self._exclusive_scratch_dirs.get(parent)
        if entry is None:
            return None
        if len(self._exclusive_scratch_dirs) > (EXCLUSIVE_SCRATCH_DIR_FD_CAP // 2):
            self._exclusive_scratch_dirs.move_to_end(parent)
        return entry[0], parent, bname

    def _is_scratch_path(self, key: str, *, mode: int = stat.S_IFREG | 0o644) -> bool:
        if key == "/":
            return False
        return self._policy.is_scratch(key, mode=mode)

    def _scratch_stat_row(
        self,
        key: str,
        host_path: Path | str | None,
        st: os.stat_result | None = None,
    ) -> dict[str, Any]:
        if st is None:
            assert host_path is not None
            try:
                st = os.lstat(host_path)
            except OSError as exc:
                fail(exc.errno or errno.ENOENT, key)
                raise AssertionError from exc
        return {
            "inode": self._scratch_inode(st),
            "path": key,
            "live_path": key,
            "mode": st.st_mode,
            "size": 0 if stat.S_ISDIR(st.st_mode) else st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "st_nlink": st.st_nlink,
            "st_blocks": int(st.st_blocks),
            "tier": int(Tier.SCRATCH),
            "is_scratch": True,
        }

    def _scratch_children(self, dir_key: str) -> list[str]:
        host_dir = self._scratch_host_path_str(dir_key)
        try:
            st = os.lstat(host_dir)
        except OSError:
            return []
        if not stat.S_ISDIR(st.st_mode):
            return []
        try:
            return sorted(os.listdir(host_dir))
        except OSError:
            return []

    def _verify_parent_dir_exists(self, key: str) -> str:
        if key == "/":
            fail(errno.EBUSY, key)
        parent = parent_path(key)
        assert parent is not None
        p_row = self._lookup_node(parent)
        if not stat.S_ISDIR(p_row["mode"]):
            fail(errno.ENOTDIR, key)
        return parent

    # ------------------------------------------------------------------
    # SQLite node lookup helpers
    # ------------------------------------------------------------------

    def _db_node_by_inode(self, inode: int, *, sync: bool = True) -> dict[str, Any]:
        if not self.db.in_transaction:
            if sync:
                self._sync_cache()
            cached = self._node_by_inode_cache.get(inode)
            if cached is not None:
                return cached
        row = self.db.execute(
            """
            SELECT n.id AS inode, n.path AS live_path, v.*
            FROM nodes n JOIN versions v ON v.id = n.version
            WHERE n.session = ? AND n.id = ?
            """,
            (self.session, inode),
        ).fetchone()
        if row is None:
            fail(errno.EBADF, inode)
            raise AssertionError
        record = dict(row)
        record["st_blocks"] = None
        if not self.db.in_transaction:
            self._node_by_inode_cache[inode] = record
            if record["live_path"] is not None:
                self._node_by_path[record["live_path"]] = record
                self._missing_paths.discard(record["live_path"])
        return record

    def _db_node_by_path_or_none(self, key: str, *, sync: bool = True) -> dict[str, Any] | None:
        if not self.db.in_transaction:
            if sync:
                self._sync_cache()
            if key in self._missing_paths:
                return None
            cached = self._node_by_path.get(key)
            if cached is not None:
                return cached
        row = self.db.execute(
            """
            SELECT n.id AS inode, n.path AS live_path, v.*
            FROM nodes n JOIN versions v ON v.id = n.version
            WHERE n.session = ? AND n.path = ?
            """,
            (self.session, key),
        ).fetchone()
        if row is None:
            if not self.db.in_transaction:
                if len(self._missing_paths) >= MISSING_PATHS_CAP:
                    self._missing_paths.clear()
                self._missing_paths.add(key)
            return None
        record = dict(row)
        record["st_blocks"] = None
        if not self.db.in_transaction:
            self._node_by_inode_cache[record["inode"]] = record
            self._node_by_path[key] = record
            self._missing_paths.discard(key)
        return record

    def _overlay_dirty(self, record: dict[str, Any]) -> dict[str, Any]:
        dirty = self._dirty.get(record["inode"])
        if dirty is None:
            return record
        overlaid = dict(record)
        overlaid["size"] = dirty.size
        overlaid["mtime_ns"] = dirty.mtime_ns
        return overlaid

    def _cmd_entry_to_row(self, entry: _CmdEntry) -> dict[str, Any]:
        return {
            "inode": entry.inode,
            "path": entry.path or "",
            "live_path": entry.path,
            "mode": entry.mode,
            "size": 0 if stat.S_ISDIR(entry.mode) else entry.size,
            "mtime_ns": entry.mtime_ns,
            "st_blocks": None,
            "is_scratch": False,
        }

    def _cmd_is_new_dir(self, key: str) -> bool:
        if self._cmd is None:
            return False
        entry = self._cmd.entries.get(key)
        return entry is not None and stat.S_ISDIR(entry.mode) and self._cmd.pre.get(key) is None

    def _lookup_node_or_none(self, key: str, *, sync: bool = True) -> dict[str, Any] | None:
        if sync and not self.db.in_transaction:
            self._sync_cache()

        # Fast-path: proven exclusive whole-subtree scratch directory or direct child via host `dir_fd`.
        if key != "/" and self._exclusive_scratch_dirs and self._can_use_exclusive_scratch():
            p_info = self._exclusive_scratch_parent(key)
            if p_info is not None:
                p_fd, _p_key, bname = p_info
                try:
                    st = os.lstat(bname, dir_fd=p_fd)
                except OSError:
                    return None
                if stat.S_ISDIR(st.st_mode):
                    self._admit_exclusive_scratch_child_dir(key, p_fd, bname)
                return self._scratch_stat_row(key, None, st)
            self_entry = self._exclusive_scratch_dirs.get(key)
            if self_entry is not None:
                host_dir_str = self_entry[1]
                try:
                    st = os.lstat(host_dir_str)
                except OSError:
                    self._evict_exclusive_scratch_dir(key, include_descendants=True)
                    return None
                if stat.S_ISDIR(st.st_mode):
                    return self._scratch_stat_row(key, host_dir_str, st)
                self._evict_exclusive_scratch_dir(key, include_descendants=True)

        # 0. Trunk-global `[shared]` redirection takes precedence over _cmd / SQLite / scratch.
        partial_shared = False
        if key != "/" and self._policy.shared_patterns:
            create_state = self._open_shared_create.get(key)
            if create_state is not None:
                return self._shared_create_stat_row(create_state)
            match_reg = self._policy.is_shared(key, is_dir=False)
            match_dir = self._policy.is_shared(key, is_dir=True)
            if match_reg or match_dir:
                shared_host = self.store.shared_file_path(key)
                try:
                    st = os.lstat(shared_host)
                except OSError:
                    st = None
                if st is not None:
                    host_is_dir = stat.S_ISDIR(st.st_mode)
                    if (host_is_dir and match_dir) or (not host_is_dir and match_reg):
                        return self._shared_symlink_row(key, st)
                if match_reg and match_dir:
                    return None
                partial_shared = True

        # 1. Active CPR command overlay takes precedence for Tier 1/2 paths.
        if self._cmd is not None and key in self._cmd.entries:
            entry = self._cmd.entries[key]
            if entry.mode == 0:
                # Could still be a scratch entry if someone created a Tier 3 file at a tombstoned path.
                if key != "/":
                    host_p_str = self._scratch_host_path_str(key)
                    try:
                        st = os.lstat(host_p_str)
                    except OSError:
                        return None
                    if self._is_scratch_path(key, mode=st.st_mode):
                        return self._scratch_stat_row(key, host_p_str, st)
                return None
            if partial_shared and self._policy.is_shared(key, mode=entry.mode):
                return None
            return self._cmd_entry_to_row(entry)

        # 2. Check SQLite committed/session nodes (skip DB + _missing_paths when parent is a new CPR dir).
        skip_db = False
        if self._cmd is not None and key != "/":
            parent = parent_path(key)
            if parent is not None and self._cmd_is_new_dir(parent):
                skip_db = True

        if not skip_db:
            db_row = self._db_node_by_path_or_none(key, sync=False)
            if db_row is not None:
                if partial_shared and self._policy.is_shared(key, mode=int(db_row["mode"])):
                    return None
                return self._overlay_dirty(db_row)

        # 3. Check Tier 3 scratch pass-through.
        if key != "/":
            host_p_str = self._scratch_host_path_str(key)
            try:
                st = os.lstat(host_p_str)
            except OSError:
                return None
            if self._is_scratch_path(key, mode=st.st_mode):
                if stat.S_ISDIR(st.st_mode):
                    self._try_admit_exclusive_scratch_dir(key)
                return self._scratch_stat_row(key, host_p_str, st)
        return None

    def _lookup_node(self, key: str, *, sync: bool = True) -> dict[str, Any]:
        row = self._lookup_node_or_none(key, sync=sync)
        if row is None:
            fail(errno.ENOENT, key)
            raise AssertionError
        return row

    def _event(
        self,
        op: str,
        path: str,
        vid: int | None,
        pid: int,
        *,
        command_id: str | None = None,
        offset: int | None = None,
        data: bytes | None = None,
        length: int | None = None,
        range_hash: str | None = None,
        detached: bool = False,
        ts_ns: int | None = None,
    ) -> None:
        if data is not None:
            ev_len: int | None = len(data)
            ev_hash: str | None = digest_bytes(data)
        else:
            ev_len = length
            ev_hash = range_hash
        self.db.execute(
            """
            INSERT INTO events(session, op, path, version, basis, pid, command_id, offset, length, range_hash, detached, ts_ns)
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.session,
                op,
                path,
                vid,
                self._get_basis(),
                pid,
                command_id,
                offset,
                ev_len,
                ev_hash,
                1 if detached else 0,
                time.time_ns() if ts_ns is None else int(ts_ns),
            ),
        )

    def _path_exists_at_basis(self, path: str) -> bool:
        """Return True if `path` has a live (non-deleted) trunk version at or before session basis."""
        row = self.db.execute(
            """
            SELECT v.mode
            FROM history h
            JOIN versions v ON v.id = h.version
            WHERE h.path = ? AND h.publication <= (SELECT basis FROM sessions WHERE id = ?)
            ORDER BY h.publication DESC
            LIMIT 1
            """,
            (path, self.session),
        ).fetchone()
        return row is not None and int(row["mode"]) != 0

    def _record_change(self, path: str, vid: int, *, deleted: bool | None = None) -> None:
        is_deleted = deleted
        if is_deleted is None:
            v_row = self.db.execute("SELECT mode FROM versions WHERE id = ?", (vid,)).fetchone()
            is_deleted = v_row is not None and int(v_row["mode"]) == 0
        if is_deleted and not self._path_exists_at_basis(path):
            self.db.execute(
                "DELETE FROM changes WHERE session = ? AND path = ?",
                (self.session, path),
            )
            return
        self.db.execute(
            """
            INSERT INTO changes(session, path, version, base, draft_cycle_id)
            VALUES(?, ?, ?, (
                SELECT version FROM history
                WHERE path = ? AND publication <= (SELECT basis FROM sessions WHERE id = ?)
                ORDER BY publication DESC LIMIT 1
            ), ?)
            ON CONFLICT(session, path) DO UPDATE SET version = excluded.version
            """,
            (self.session, path, vid, path, self.session, str(vid)),
        )

    def _touch_parent_db(self, key: str) -> None:
        parent = parent_path(key)
        if parent is None:
            return
        row = self._db_node_by_path_or_none(parent)
        if row is not None:
            self.db.execute("UPDATE versions SET mtime_ns=? WHERE id=?", (time.time_ns(), row["id"]))

    # ------------------------------------------------------------------
    # Public POSIX read/inspect operations
    # ------------------------------------------------------------------

    def _node_unlocked(self, path: str | None = None, fh: int | None = None, *, sync: bool = True) -> dict[str, Any]:
        if fh is not None:
            handle = self._get_handle(fh)
            if handle.is_shared_create:
                state = self._open_shared_create_by_ino.get(handle.inode)
                if state is not None:
                    return self._shared_create_stat_row(state)
                if handle.os_fd is not None:
                    st = os.fstat(handle.os_fd)
                    skey = handle.shared_key or ""
                    return {
                        "inode": handle.inode,
                        "path": skey,
                        "live_path": None,
                        "mode": stat.S_IFREG | stat.S_IMODE(st.st_mode),
                        "size": int(st.st_size),
                        "mtime_ns": int(st.st_mtime_ns),
                        "ctime_ns": int(st.st_ctime_ns),
                        "st_nlink": 0,
                        "st_blocks": int(st.st_blocks),
                        "tier": int(Tier.SCRATCH),
                        "is_scratch": False,
                        "is_shared": True,
                        "is_shared_create": True,
                    }
                fail(errno.EBADF, fh)
            if handle.is_scratch:
                assert handle.os_fd is not None or handle.scratch_path is not None
                st = os.fstat(handle.os_fd) if handle.os_fd is not None else handle.scratch_path.lstat()  # type: ignore[union-attr]
                skey = handle.scratch_key or ""
                return {
                    "inode": handle.inode,
                    "path": skey,
                    "live_path": skey if skey else None,
                    "mode": st.st_mode,
                    "size": 0 if stat.S_ISDIR(st.st_mode) else st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                    "st_nlink": st.st_nlink,
                    "st_blocks": int(st.st_blocks),
                    "is_scratch": True,
                }
            if self._cmd is not None and handle.inode in self._cmd.inodes:
                return self._cmd_entry_to_row(self._cmd.inodes[handle.inode])
            return self._overlay_dirty(self._db_node_by_inode(handle.inode, sync=sync))
        assert path is not None
        return self._lookup_node(_fast_path_key(path), sync=sync)

    def node(self, path: str | None = None, fh: int | None = None) -> dict[str, Any]:
        with self._lock:
            return self._node_unlocked(path, fh, sync=True)

    def getattr_info(self, path: str | None = None, fh: int | None = None) -> tuple[dict[str, Any], int]:
        """Return `(node_row, st_nlink)` under a single lock and single cache sync.

        `node_row["st_blocks"]` passes through host `st_blocks` for Tier 3 scratch nodes
        and is `None` when no real host stat is present.
        """
        with self._lock:
            can_cache = not self.db.in_transaction
            if can_cache:
                self._sync_cache()
            row = self._node_unlocked(path, fh, sync=False)
            if "st_blocks" not in row:
                row = {**row, "st_blocks": None}
            live_path = row["live_path"]
            if live_path is None:
                return row, 0
            if not stat.S_ISDIR(row["mode"]):
                if row.get("is_scratch"):
                    return row, int(row.get("st_nlink") or 1)
                return row, 1
            if row.get("is_scratch"):
                return row, int(row["st_nlink"])
            if can_cache:
                cached = self._dir_links_by_path.get(live_path)
                if cached is not None:
                    return row, cached
            links = self._compute_tier12_dir_links(live_path)
            if can_cache:
                self._dir_links_by_path[live_path] = links
            return row, links

    def children(self, path: str) -> list[str]:
        with self._lock:
            key = path_key(path)
            if not self.db.in_transaction:
                self._sync_cache()
            if self._policy.shared_patterns:
                return [name for name, _, _ in self.children_entries(path)]
            row = self._lookup_node(key, sync=False)
            if not stat.S_ISDIR(row["mode"]):
                fail(errno.ENOTDIR, path)
            if row.get("is_scratch"):
                return self._scratch_children(key)

            names: set[str] = set()
            if not self._cmd_is_new_dir(key):
                cached = self._children_by_path.get(key)
                if cached is None:
                    cached = [
                        basename_of(r[0])
                        for r in self.db.execute(
                            "SELECT path FROM nodes WHERE session=? AND parent=? ORDER BY path",
                            (self.session, key),
                        )
                    ]
                    if not self.db.in_transaction:
                        self._children_by_path[key] = list(cached)
                names.update(cached)

            if self._cmd is not None:
                for p in self._cmd.children_by_parent.get(key, ()):
                    entry = self._cmd.entries.get(p)
                    if entry is None:
                        continue
                    bname = basename_of(p)
                    if entry.mode == 0:
                        names.discard(bname)
                    else:
                        names.add(bname)

            # Union Tier 3 scratch children residing inside this directory.
            for sc_name in self._scratch_children(key):
                sc_key = child_path(key, sc_name)
                sc_host = self._scratch_host_path(sc_key)
                try:
                    sc_st = sc_host.lstat()
                except OSError:
                    continue
                if self._is_scratch_path(sc_key, mode=sc_st.st_mode):
                    names.add(sc_name)

            return sorted(names)

    def children_entries(self, path: str) -> list[tuple[str, int, int]]:
        """Return sorted `(name, inode, mode)` entries for `path` (non-zero `d_ino` for libfuse3)."""
        with self._lock:
            key = _fast_path_key(path)
            if not self.db.in_transaction:
                self._sync_cache()
            if key != "/" and self._exclusive_scratch_dirs and self._can_use_exclusive_scratch():
                cached_dir = self._exclusive_scratch_dirs.get(key)
                if cached_dir is not None:
                    host_dir_str = cached_dir[1]
                    out: list[tuple[str, int, int]] = []
                    try:
                        with os.scandir(host_dir_str) as it:
                            for entry in sorted(it, key=lambda e: e.name):
                                try:
                                    st = entry.stat(follow_symlinks=False)
                                except OSError:
                                    continue
                                out.append((entry.name, self._scratch_inode(st), st.st_mode))
                        return out
                    except OSError:
                        self._evict_exclusive_scratch_dir(key, include_descendants=True)
            row = self._lookup_node(key, sync=False)
            if not stat.S_ISDIR(row["mode"]):
                fail(errno.ENOTDIR, path)
            if row.get("is_scratch"):
                host_dir = self._scratch_host_path(key)
                if not host_dir.is_dir() or host_dir.is_symlink():
                    return []
                out: list[tuple[str, int, int]] = []
                try:
                    with os.scandir(host_dir) as it:
                        for entry in sorted(it, key=lambda e: e.name):
                            try:
                                st = entry.stat(follow_symlinks=False)
                            except OSError:
                                continue
                            out.append((entry.name, self._scratch_inode(st), st.st_mode))
                except OSError:
                    return []
                return out

            entries: dict[str, tuple[int, int]] = {}
            if not self._cmd_is_new_dir(key):
                cached = self._children_entries_by_path.get(key)
                if cached is None:
                    cached = [
                        (basename_of(str(r["path"])), int(r["inode"]), int(r["mode"]))
                        for r in self.db.execute(
                            """
                            SELECT n.path, n.id AS inode, v.mode
                            FROM nodes n JOIN versions v ON v.id = n.version
                            WHERE n.session = ? AND n.parent = ?
                            ORDER BY n.path
                            """,
                            (self.session, key),
                        )
                    ]
                    if not self.db.in_transaction:
                        self._children_entries_by_path[key] = list(cached)
                for bname, ino, mode in cached:
                    dirty = self._dirty.get(ino)
                    eff_mode = dirty.base_mode if dirty is not None else mode
                    entries[bname] = (ino, eff_mode)

            if self._cmd is not None:
                for p in self._cmd.children_by_parent.get(key, ()):
                    entry = self._cmd.entries.get(p)
                    if entry is None:
                        continue
                    bname = basename_of(p)
                    if entry.mode == 0:
                        entries.pop(bname, None)
                    else:
                        entries[bname] = (int(entry.inode), int(entry.mode))

            host_dir = self._scratch_host_path(key)
            if host_dir.is_dir() and not host_dir.is_symlink():
                try:
                    with os.scandir(host_dir) as it:
                        for entry in it:
                            sc_name = entry.name
                            sc_key = child_path(key, sc_name)
                            try:
                                sc_st = entry.stat(follow_symlinks=False)
                            except OSError:
                                continue
                            if self._is_scratch_path(sc_key, mode=sc_st.st_mode):
                                entries[sc_name] = (self._scratch_inode(sc_st), sc_st.st_mode)
                except OSError:
                    pass

            if self._policy.shared_patterns:
                # Filter out stale SQLite / _cmd / scratch entries now shadowed by `[shared]`.
                for bname in list(entries):
                    _ino, mode = entries[bname]
                    if self._policy.is_shared(child_path(key, bname), mode=mode):
                        entries.pop(bname, None)

                # Merge live `[shared]` children currently existing under `store.shared_dir / dir_key`.
                shared_dir = self.store.shared_file_path(key)
                if shared_dir.is_dir() and not shared_dir.is_symlink():
                    try:
                        with os.scandir(shared_dir) as it:
                            for entry in it:
                                sh_name = entry.name
                                if sh_name.startswith(".pf-shared-tmp."):
                                    continue
                                sh_key = child_path(key, sh_name)
                                try:
                                    sh_st = entry.stat(follow_symlinks=False)
                                except OSError:
                                    continue
                                if self._policy.is_shared(sh_key, mode=sh_st.st_mode):
                                    cstate = self._open_shared_create.get(sh_key)
                                    if cstate is not None:
                                        entries[sh_name] = (cstate.ino, stat.S_IFREG | stat.S_IMODE(cstate.mode))
                                    else:
                                        entries[sh_name] = (self._shared_inode(sh_key), stat.S_IFLNK | 0o777)
                    except OSError:
                        pass

                # Ensure any open `_open_shared_create` children under `dir_key` appear as `S_IFREG`.
                for ckey, cstate in self._open_shared_create.items():
                    if parent_path(ckey) == key:
                        entries[basename_of(ckey)] = (cstate.ino, stat.S_IFREG | stat.S_IMODE(cstate.mode))

            return [(name, ino, mode) for name, (ino, mode) in sorted(entries.items())]

    def _compute_tier12_dir_links(self, key: str) -> int:
        if self._cmd_is_new_dir(key):
            db_modes: dict[str, int] = {}
        else:
            db_modes = {
                basename_of(str(r[0])): int(r[1])
                for r in self.db.execute(
                    """
                    SELECT n.path, v.mode
                    FROM nodes n JOIN versions v ON v.id = n.version
                    WHERE n.session = ? AND n.parent = ?
                    """,
                    (self.session, key),
                )
            }
        if self._cmd is not None:
            for p in self._cmd.children_by_parent.get(key, ()):
                entry = self._cmd.entries.get(p)
                if entry is None:
                    continue
                bname = basename_of(p)
                if entry.mode == 0:
                    db_modes.pop(bname, None)
                else:
                    db_modes[bname] = int(entry.mode)

        if self._policy.shared_patterns:
            subdir_count = sum(
                1
                for bname, m in db_modes.items()
                if stat.S_ISDIR(m) and not self._policy.is_shared(child_path(key, bname), mode=m)
            )
        else:
            subdir_count = sum(1 for m in db_modes.values() if stat.S_ISDIR(m))

        host_dir = self._scratch_host_path(key)
        try:
            host_st = os.lstat(host_dir)
        except OSError:
            host_st = None
        if host_st is not None and stat.S_ISDIR(host_st.st_mode):
            try:
                with os.scandir(host_dir) as it:
                    for entry in it:
                        sc_name = entry.name
                        if sc_name in db_modes:
                            continue
                        try:
                            sc_st = entry.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        if stat.S_ISDIR(sc_st.st_mode) and self._is_scratch_path(
                            child_path(key, sc_name), mode=sc_st.st_mode
                        ):
                            subdir_count += 1
            except OSError:
                pass

        return 2 + subdir_count

    def directory_links(self, path: str) -> int:
        with self._lock:
            key = path_key(path)
            can_cache = not self.db.in_transaction
            if can_cache:
                self._sync_cache()
            row = self._lookup_node(key, sync=False)
            if not stat.S_ISDIR(row["mode"]):
                if row.get("is_scratch"):
                    return int(row.get("st_nlink") or 1)
                return 1
            if row.get("is_scratch"):
                return int(row["st_nlink"])
            if can_cache:
                cached = self._dir_links_by_path.get(key)
                if cached is not None:
                    return cached
            links = self._compute_tier12_dir_links(key)
            if can_cache:
                self._dir_links_by_path[key] = links
            return links

    def opendir(self, path: str, pid: int = 0) -> int:
        with self._lock:
            key = path_key(path)
            row = self._lookup_node(key)
            if not stat.S_ISDIR(row["mode"]):
                fail(errno.ENOTDIR, path)
            return self._alloc_handle(
                row["inode"],
                writable=False,
                pid=pid,
                is_dir=True,
                is_scratch=bool(row.get("is_scratch")),
                scratch_path=self._scratch_host_path(key) if row.get("is_scratch") else None,
                scratch_key=key if row.get("is_scratch") else None,
            )

    def releasedir(self, fh: int | None) -> None:
        with self._lock:
            if fh is not None:
                handle = self._handles.pop(fh, None)
                if handle is not None and not handle.is_dir:
                    self._decr_open_file_handle(handle.inode)

    def readlink(self, path: str) -> str:
        with self._lock:
            key = path_key(path)
            row = self._lookup_node(key)
            if not stat.S_ISLNK(row["mode"]):
                fail(errno.EINVAL, path)
            if row.get("is_shared"):
                return str(row["shared_target"])
            if row.get("is_scratch"):
                return os.readlink(self._scratch_host_path(key))
            if self._cmd is not None and key in self._cmd.entries:
                entry = self._cmd.entries[key]
                if entry.symlink_target is not None:
                    return os.fsdecode(entry.symlink_target)
                assert entry.clean_source is not None
                return os.fsdecode(self.store.read_version_bytes(int(entry.clean_source["id"])))
            return os.fsdecode(self.store.read_version_bytes(int(row["id"])))

    # ------------------------------------------------------------------
    # Dirty buffer & staging helpers (outside command window)
    # ------------------------------------------------------------------

    def _ensure_dirty(self, row: dict[str, Any], pid: int, *, op: str, truncate_empty: bool = False) -> _DirtyState:
        inode = int(row["inode"])
        dirty = self._dirty.get(inode)
        if dirty is not None:
            if truncate_empty:
                self._dirty_truncate(dirty, 0)
                dirty.op = op
                dirty.multi_write = True
                dirty.write_offset = None
                dirty.write_chunk = None
            dirty.last_writer_pid = pid
            dirty.mtime_ns = time.time_ns()
            return dirty

        use_staging = False
        if row["live_path"] is not None:
            dec = self._policy.classify_path(row["live_path"], mode=row["mode"])
            use_staging = dec.tier == Tier.ARTIFACT
        elif int(row["tier"]) == int(Tier.ARTIFACT):
            use_staging = True

        if not use_staging and not truncate_empty and int(row["size"]) > self.SPILL_THRESHOLD:
            use_staging = True

        if use_staging:
            stg_path = self._alloc_staging_path(f"dirty-{inode}")
            if truncate_empty or int(row["size"]) == 0:
                stg_fp = stg_path.open("w+b")
                size = 0
            else:
                self.store.copy_version_to_file(row, stg_path, writable=True)
                stg_fp = stg_path.open("r+b")
                stg_fp.seek(0, os.SEEK_END)
                size = stg_fp.tell()
            dirty = _DirtyState(
                inode=inode,
                path=row["path"],
                live_path=row["live_path"],
                base_version_id=int(row["id"]),
                base_tier=int(row["tier"]),
                base_mode=int(row["mode"]),
                base_sha256=row["sha256"],
                base_size=int(row["size"]),
                base_mtime_ns=int(row["mtime_ns"]),
                size=size,
                mtime_ns=time.time_ns(),
                last_writer_pid=pid,
                op=op,
                staging_path=stg_path,
                staging_fp=stg_fp,
            )
            self._dirty[inode] = dirty
            return dirty

        if truncate_empty or int(row["size"]) == 0:
            buf = bytearray()
        else:
            buf = bytearray(self.store.read_version_range(row, 0, int(row["size"])))
        dirty = _DirtyState(
            inode=inode,
            path=row["path"],
            live_path=row["live_path"],
            base_version_id=int(row["id"]),
            base_tier=int(row["tier"]),
            base_mode=int(row["mode"]),
            base_sha256=row["sha256"],
            base_size=int(row["size"]),
            base_mtime_ns=int(row["mtime_ns"]),
            size=len(buf),
            mtime_ns=time.time_ns(),
            last_writer_pid=pid,
            op=op,
            buf=buf,
        )
        self._dirty[inode] = dirty
        return dirty

    def _spill_dirty(self, dirty: _DirtyState) -> None:
        if dirty.staging_fp is not None:
            return
        stg_path = self._alloc_staging_path(f"spill-{dirty.inode}")
        stg_fp = stg_path.open("w+b")
        try:
            if dirty.buf:
                stg_fp.write(dirty.buf)
                stg_fp.flush()
        except BaseException:
            stg_fp.close()
            _unlink_force(stg_path)
            raise
        dirty.staging_path = stg_path
        dirty.staging_fp = stg_fp
        dirty.buf = None

    def _dirty_write(self, dirty: _DirtyState, offset: int, data: bytes) -> None:
        end = offset + len(data)
        if dirty.staging_fp is None and end > self.SPILL_THRESHOLD:
            self._spill_dirty(dirty)
        if dirty.staging_fp is not None:
            dirty.staging_fp.seek(offset)
            dirty.staging_fp.write(data)
            dirty.size = max(dirty.size, end)
            return
        assert dirty.buf is not None
        if offset > len(dirty.buf):
            dirty.buf.extend(b"\x00" * (offset - len(dirty.buf)))
        dirty.buf[offset:end] = data
        dirty.size = len(dirty.buf)

    def _dirty_truncate(self, dirty: _DirtyState, length: int) -> None:
        if dirty.staging_fp is None and length > self.SPILL_THRESHOLD:
            self._spill_dirty(dirty)
        if dirty.staging_fp is not None:
            dirty.staging_fp.truncate(length)
            dirty.size = length
            return
        assert dirty.buf is not None
        if length < len(dirty.buf):
            del dirty.buf[length:]
        elif length > len(dirty.buf):
            dirty.buf.extend(b"\x00" * (length - len(dirty.buf)))
        dirty.size = length

    def _dirty_read(self, dirty: _DirtyState, offset: int, size: int) -> bytes:
        if size <= 0 or offset >= dirty.size:
            return b""
        if dirty.staging_fp is not None:
            dirty.staging_fp.seek(offset)
            return dirty.staging_fp.read(size)
        assert dirty.buf is not None
        return bytes(dirty.buf[offset : offset + size])

    def _freeze_inode(self, inode: int, *, trigger_pid: int | None = None, bind=None) -> None:
        dirty = self._dirty.get(inode)
        if dirty is None:
            return
        pid = dirty.last_writer_pid if trigger_pid is None else trigger_pid
        preserve = False
        touches_policy = dirty.live_path == REPO_POLICY_RELPATH
        superseded_tier2 = False

        try:
            with self.store.cas_ingest_guard():
                if dirty.staging_fp is not None:
                    assert dirty.staging_path is not None
                    dirty.staging_fp.flush()
                    os.fsync(dirty.staging_fp.fileno())
                    target_path = dirty.live_path or dirty.path
                    decision = self._policy.classify_file(target_path, dirty.staging_path, mode=dirty.base_mode)
                    final_tier = Tier.ARTIFACT if decision.tier == Tier.SCRATCH else decision.tier

                    if final_tier == Tier.ARTIFACT:
                        if dirty.staging_path.stat().st_size == 0:
                            sha, final_size = digest_bytes(b""), 0
                        else:
                            put = self.store.ingest_tier2_file(dirty.staging_path, prefer_reflink=self.prefer_reflink)
                            sha, final_size = put.sha256, put.size
                    else:
                        sha, final_size = stream_sha256(dirty.staging_path)
                else:
                    assert dirty.buf is not None
                    raw = bytes(dirty.buf)
                    target_path = dirty.live_path or dirty.path
                    decision = self._policy.classify_content(target_path, raw, mode=dirty.base_mode)
                    final_tier = Tier.ARTIFACT if decision.tier == Tier.SCRATCH else decision.tier
                    if final_tier == Tier.ARTIFACT:
                        # Write to staging file on same Btrfs volume so FICLONE can be used consistently.
                        stg = self._alloc_staging_path(f"t2-{inode}")
                        try:
                            stg.write_bytes(raw)
                            put = self.store.ingest_tier2_file(stg, prefer_reflink=self.prefer_reflink)
                            sha, final_size = put.sha256, put.size
                        finally:
                            _unlink_force(stg)
                    else:
                        sha, final_size = digest_bytes(raw), len(raw)

                # A note needs its own private version even for a byte-identical rewrite.
                if (
                    bind is None
                    and sha == dirty.base_sha256
                    and final_size == dirty.base_size
                    and int(final_tier) == dirty.base_tier
                ):
                    self._coalesce_created.pop(inode, None)
                    return

                with self._mutation_tx(reload_policy=touches_policy):
                    row = self._db_node_by_inode(inode)
                    if bind is not None and (row["live_path"] != dirty.live_path or row["id"] != dirty.base_version_id):
                        raise ValueError("Note target changed. Retry.")
                    if row["live_path"] is not None:
                        commit_policy = self.store.resolve_policy(self.session)
                        if commit_policy.is_shared(row["live_path"], mode=int(row["mode"])):
                            if bind is not None:
                                raise ValueError("Note target changed. Retry.")
                            self._coalesce_created.pop(inode, None)
                            self._recent_trunc_zero.pop(inode, None)
                            return
                    if final_tier == Tier.SOURCE:
                        if dirty.staging_fp is not None:
                            dirty.staging_fp.seek(0)
                            sha, final_size = self.store.ingest_tier1(dirty.staging_fp)
                        else:
                            assert dirty.buf is not None
                            sha, final_size = self.store.ingest_tier1(bytes(dirty.buf))

                    coalesce_vid = self._coalesce_created.pop(inode, None)
                    trunc_entry = self._recent_trunc_zero.pop(inode, None)

                    if coalesce_vid is not None and coalesce_vid == int(row["id"]) and row["author"] == self.session:
                        vid = coalesce_vid
                        self.db.execute(
                            "UPDATE versions SET tier=?, sha256=?, size=?, mtime_ns=? WHERE id=?",
                            (int(final_tier), sha, final_size, dirty.mtime_ns, vid),
                        )
                        if final_tier == Tier.SOURCE:
                            self.store.refresh_version_semantics(vid)
                    elif (
                        trunc_entry is not None
                        and trunc_entry[0] == int(row["id"])
                        and trunc_entry[2] == pid
                        and final_size > 0
                        and row["author"] == self.session
                    ):
                        vid = trunc_entry[0]
                        self.db.execute(
                            "UPDATE versions SET tier=?, sha256=?, size=?, mtime_ns=? WHERE id=?",
                            (int(final_tier), sha, final_size, dirty.mtime_ns, vid),
                        )
                        self.db.execute("DELETE FROM events WHERE version=? AND op='truncate'", (vid,))
                        if final_tier == Tier.SOURCE:
                            self.store.refresh_version_semantics(vid)
                    else:
                        if int(row["tier"]) == int(Tier.ARTIFACT):
                            superseded_tier2 = True
                        vid = self.store.create_version(
                            row["path"],
                            final_tier,
                            int(row["mode"]),
                            dirty.mtime_ns,
                            sha256=sha,
                            size=final_size,
                            previous=int(row["id"]),
                            author=self.session,
                        )
                        self.db.execute("UPDATE nodes SET version=? WHERE id=?", (vid, inode))

                    if row["live_path"] is not None:
                        self._record_change(row["path"], vid)
                    self._event(
                        dirty.op,
                        row["path"],
                        vid,
                        pid,
                        offset=0 if dirty.multi_write else dirty.write_offset,
                        data=None if dirty.multi_write else dirty.write_chunk,
                        length=final_size if dirty.multi_write else None,
                        range_hash=sha if dirty.multi_write else None,
                        detached=row["live_path"] is None,
                    )
                    if bind is not None:
                        bind()
        except BaseException:
            preserve = bind is not None
            raise
        finally:
            if not preserve:
                dirty.close_and_cleanup(delete_staging=True)
                self._dirty.pop(inode, None)
            self._kernel_cached_version.pop(inode, None)

        if superseded_tier2 and self.auto_gc:
            self._run_opportunistic_gc()

    def _freeze_matching_paths(self, *keys: str) -> None:
        if not self._dirty:
            return
        targets: list[int] = []
        for inode, dirty in list(self._dirty.items()):
            lp = dirty.live_path
            if lp is None:
                continue
            for k in keys:
                if k == "/" or lp == k or lp.startswith(k + "/"):
                    targets.append(inode)
                    break
        for inode in targets:
            self._freeze_inode(inode)

    def capture_checkpoint(self, **options: Any) -> str | list[dict]:
        from .checkpoints import capture

        with self._lock:
            self.freeze_all()
            return capture(self.store, self.session, None, **options)

    def freeze_all(self) -> None:
        """Freeze all currently buffered dirty inodes, including mid-command CPR writes."""
        with self._lock:
            for inode in list(self._dirty):
                self._freeze_inode(inode)
            # If called from `pf publish` / `pf sync` / `pf discard` chained inside an
            # active `bash` CPR window (e.g. `make build && pf publish`), flush
            # buffered command entries to SQLite/CAS and immediately reopen the same
            # command window so the outer `end_command(cid)` still succeeds and merges results.
            if self._cmd is not None and self._cmd.entries:
                cid = self._cmd.command_id
                flushed = self.end_command(cid)
                self._cmd = _ActiveCommand(command_id=cid, prior_flushes=[flushed])

    # ------------------------------------------------------------------
    # CPR Command-Level Path Folding (`begin_command` / `end_command`)
    # ------------------------------------------------------------------

    def begin_command(self, command_id: str | None = None) -> str:
        """Open a CPR command window; subsequent Tier 1/2 mutations fold until `end_command()`."""
        with self._lock:
            if self._cmd is not None:
                raise RuntimeError(f"command window already active: {self._cmd.command_id!r}")
            self.freeze_all()
            cid = command_id or f"cmd-{uuid.uuid4().hex[:12]}"
            self._cmd = _ActiveCommand(command_id=cid)
            return cid

    def _cmd_capture_pre(self, key: str) -> dict[str, Any] | None:
        assert self._cmd is not None
        if key not in self._cmd.pre:
            parent = parent_path(key)
            if parent is not None and self._cmd_is_new_dir(parent):
                self._cmd.pre[key] = None
            else:
                self._cmd.pre[key] = self._db_node_by_path_or_none(key)
        return self._cmd.pre[key]

    def _cmd_alloc_inode(self) -> int:
        assert self._cmd is not None
        ino = self._cmd.next_temp_inode
        self._cmd.next_temp_inode += 1
        return ino

    def _cmd_unindex_child(self, key: str) -> None:
        assert self._cmd is not None
        parent = parent_path(key)
        if parent is not None:
            bucket = self._cmd.children_by_parent.get(parent)
            if bucket is not None:
                bucket.discard(key)
                if not bucket:
                    del self._cmd.children_by_parent[parent]

    def _cmd_record_ephemeral_pruned(self, key: str) -> None:
        assert self._cmd is not None
        self._cmd.ephemeral_pruned_count += 1
        if len(self._cmd.ephemeral_pruned) < EPHEMERAL_PRUNED_CAP:
            self._cmd.ephemeral_pruned.add(key)

    def _cmd_set_entry(self, key: str, entry: _CmdEntry) -> None:
        assert self._cmd is not None
        if key == REPO_POLICY_RELPATH:
            self._clear_exclusive_scratch_dirs()
        elif self._exclusive_scratch_dirs:
            self._evict_exclusive_scratch_dir(key, include_descendants=True)
            cur_anc = parent_path(key)
            while cur_anc is not None and cur_anc != "/":
                if cur_anc in self._exclusive_scratch_dirs:
                    self._evict_exclusive_scratch_dir(cur_anc, include_descendants=True)
                cur_anc = parent_path(cur_anc)
        self._cmd.entries[key] = entry
        if entry.mode != 0:
            self._cmd.inodes[entry.inode] = entry
            if key in self._cmd.ephemeral_pruned:
                self._cmd.ephemeral_pruned.discard(key)
                if self._cmd.ephemeral_pruned_count > 0:
                    self._cmd.ephemeral_pruned_count -= 1
        parent = parent_path(key)
        if parent is not None:
            bucket = self._cmd.children_by_parent.get(parent)
            if bucket is None:
                bucket = set()
                self._cmd.children_by_parent[parent] = bucket
            bucket.add(key)

    def _cmd_remove_or_tombstone(
        self,
        key: str,
        *,
        has_open_handles: bool = False,
        ts_ns: int | None = None,
    ) -> None:
        assert self._cmd is not None
        pre = self._cmd.pre.get(key)
        if pre is None and not has_open_handles:
            self._cmd.entries.pop(key, None)
            self._cmd.pre.pop(key, None)
            self._cmd_unindex_child(key)
            self._cmd_record_ephemeral_pruned(key)
            return
        now_ns = time.time_ns() if ts_ns is None else ts_ns
        tomb = _CmdEntry(
            inode=self._cmd_alloc_inode(),
            path=key,
            mode=0,
            mtime_ns=now_ns,
            write_ts_ns=now_ns,
        )
        self._cmd_set_entry(key, tomb)

    def _cmd_ensure_entry_for_path(self, key: str) -> _CmdEntry:
        assert self._cmd is not None
        existing = self._cmd.entries.get(key)
        if existing is not None:
            if existing.mode == 0:
                fail(errno.ENOENT, key)
            return existing
        pre = self._cmd_capture_pre(key)
        if pre is None:
            fail(errno.ENOENT, key)
            raise AssertionError
        entry = _CmdEntry(
            inode=int(pre["inode"]),
            path=key,
            mode=int(pre["mode"]),
            mtime_ns=int(pre["mtime_ns"]),
            size=int(pre["size"]),
            clean_source=pre,
            content_dirty=False,
        )
        self._cmd_set_entry(key, entry)
        return entry

    def _cmd_ensure_writable_backing(self, entry: _CmdEntry, *, truncate_empty: bool = False) -> None:
        if entry.content_dirty:
            if truncate_empty:
                self._cmd_truncate_entry(entry, 0)
            return
        use_staging = False
        if entry.path is not None:
            dec = self._policy.classify_path(entry.path, mode=entry.mode)
            use_staging = dec.tier == Tier.ARTIFACT
        if not use_staging and not truncate_empty and entry.size > self.SPILL_THRESHOLD:
            use_staging = True

        if use_staging:
            stg_path = self._alloc_staging_path(f"cmd-{entry.inode}")
            if truncate_empty or entry.size == 0 or entry.clean_source is None:
                stg_fp = stg_path.open("w+b")
                entry.size = 0
            else:
                self.store.copy_version_to_file(entry.clean_source, stg_path, writable=True)
                stg_fp = stg_path.open("r+b")
                stg_fp.seek(0, os.SEEK_END)
                entry.size = stg_fp.tell()
            entry.staging_path = stg_path
            entry.staging_fp = stg_fp
            entry.buf = None
            entry.content_dirty = True
            if truncate_empty:
                now_ns = time.time_ns()
                entry.mtime_ns = now_ns
                entry.first_write_ns = entry.first_write_ns or entry.write_ts_ns or now_ns
                entry.write_ts_ns = now_ns
            return

        if truncate_empty or entry.size == 0 or entry.clean_source is None:
            entry.buf = bytearray()
            entry.size = 0
        else:
            entry.buf = bytearray(self.store.read_version_range(entry.clean_source, 0, int(entry.clean_source["size"])))
            entry.size = len(entry.buf)
        entry.content_dirty = True
        if truncate_empty:
            now_ns = time.time_ns()
            entry.mtime_ns = now_ns
            entry.first_write_ns = entry.first_write_ns or entry.write_ts_ns or now_ns
            entry.write_ts_ns = now_ns

    def _cmd_spill_entry(self, entry: _CmdEntry) -> None:
        if entry.staging_fp is not None:
            return
        stg_path = self._alloc_staging_path(f"cmdspill-{entry.inode}")
        stg_fp = stg_path.open("w+b")
        try:
            if entry.buf:
                stg_fp.write(entry.buf)
                stg_fp.flush()
        except BaseException:
            stg_fp.close()
            _unlink_force(stg_path)
            raise
        entry.staging_path = stg_path
        entry.staging_fp = stg_fp
        entry.buf = None

    def _cmd_write_entry(self, entry: _CmdEntry, offset: int, data: bytes) -> None:
        end = offset + len(data)
        if entry.staging_fp is None and end > self.SPILL_THRESHOLD:
            self._cmd_spill_entry(entry)
        if entry.staging_fp is not None:
            entry.staging_fp.seek(offset)
            entry.staging_fp.write(data)
            entry.size = max(entry.size, end)
        else:
            assert entry.buf is not None
            if offset > len(entry.buf):
                entry.buf.extend(b"\x00" * (offset - len(entry.buf)))
            entry.buf[offset:end] = data
            entry.size = len(entry.buf)
        now_ns = time.time_ns()
        entry.mtime_ns = now_ns
        entry.first_write_ns = entry.first_write_ns or entry.write_ts_ns or now_ns
        entry.write_ts_ns = now_ns

    def _cmd_truncate_entry(self, entry: _CmdEntry, length: int) -> None:
        if entry.staging_fp is None and length > self.SPILL_THRESHOLD:
            self._cmd_spill_entry(entry)
        if entry.staging_fp is not None:
            entry.staging_fp.truncate(length)
            entry.size = length
        else:
            assert entry.buf is not None
            if length < len(entry.buf):
                del entry.buf[length:]
            elif length > len(entry.buf):
                entry.buf.extend(b"\x00" * (length - len(entry.buf)))
            entry.size = length
        now_ns = time.time_ns()
        entry.mtime_ns = now_ns
        entry.first_write_ns = entry.first_write_ns or entry.write_ts_ns or now_ns
        entry.write_ts_ns = now_ns

    def _cmd_read_entry(self, entry: _CmdEntry, offset: int, size: int) -> bytes:
        if size <= 0 or offset >= entry.size:
            return b""
        if entry.content_dirty:
            if entry.staging_fp is not None:
                entry.staging_fp.seek(offset)
                return entry.staging_fp.read(size)
            assert entry.buf is not None
            return bytes(entry.buf[offset : offset + size])
        if entry.clean_source is not None:
            return self.store.read_version_range(entry.clean_source, offset, size)
        return b""

    def _cmd_entry_bytes(self, entry: _CmdEntry) -> bytes:
        if entry.content_dirty:
            if entry.staging_fp is not None:
                entry.staging_fp.flush()
                entry.staging_fp.seek(0)
                return entry.staging_fp.read()
            assert entry.buf is not None
            return bytes(entry.buf)
        if entry.clean_source is not None:
            return self.store.read_version_range(entry.clean_source, 0, int(entry.clean_source["size"]))
        return b""

    def _materialize_for_note(self, path, bind):
        """Pin only this file when it has no pending namespace or policy dependencies."""
        cmd = self._cmd
        assert cmd is not None
        entry = cmd.entries[path]
        pre = cmd.pre.get(path)
        independent = (
            REPO_POLICY_RELPATH not in cmd.entries
            and stat.S_ISREG(entry.mode)
            and (pre is None and entry.inode >= CMD_INODE_BASE or pre and pre["inode"] == entry.inode)
            and not any(path.startswith(p + "/") for p in cmd.entries)
        )
        if not independent:
            # Renames, directories and policy changes must commit together.
            result = self.end_command(cmd.command_id, note=(path, bind))
            self._cmd = _ActiveCommand(command_id=cmd.command_id, prior_flushes=[result])
            return
        self._cmd = _ActiveCommand(
            command_id=cmd.command_id, entries={path: entry}, pre={path: pre}, inodes={entry.inode: entry}
        )
        try:
            result = self.end_command(cmd.command_id, note=(path, bind))
        finally:
            self._cmd = cmd
        cmd.prior_flushes.append(result)
        self._cmd_unindex_child(path)
        del cmd.entries[path]
        cmd.inodes.pop(entry.inode, None)
        cmd.pre.pop(path, None)

    def end_command(
        self, command_id: str | None = None, *, note: tuple[str, Callable[[], None]] | None = None
    ) -> CommandFreezeResult:
        """Freeze the active CPR command window into minimal folded SQLite/CAS versions."""
        with self._lock:
            if self._cmd is None:
                raise RuntimeError("no active command window to end")
            cmd = self._cmd
            if command_id is not None and command_id != cmd.command_id:
                raise ValueError(f"mismatched command_id {command_id!r} (active: {cmd.command_id!r})")

            note_path, bind = note or (None, None)

            # Pure-scratch / read-only command fast exit: preserve warm policy & exclusive-scratch caches
            # when no Tier 1/2 entries or folded ops occurred and SQLite has not changed externally.
            if not cmd.entries and not cmd.inodes and cmd.folded_ops == 0:
                dv = int(self.db.execute("PRAGMA data_version").fetchone()[0])
                external = dv != self._cached_dv or self.store._write_epoch != self._cached_write_epoch
                self._cmd = None
                if external:
                    self._cached_dv = dv
                    self._cached_write_epoch = self.store._write_epoch
                    self._kernel_cached_version.clear()
                    self._invalidate_cache()
                    self._set_policy(self.store.resolve_policy(self.session))
                current_empty = CommandFreezeResult(
                    command_id=cmd.command_id,
                    folded_ops_count=cmd.folded_ops,
                    ephemeral_pruned_paths=tuple(sorted(cmd.ephemeral_pruned)),
                    ephemeral_pruned_count=cmd.ephemeral_pruned_count,
                )
                if not cmd.prior_flushes:
                    return current_empty
                merged_created: dict[str, int] = {}
                merged_modified: dict[str, int] = {}
                merged_rewritten: dict[str, int] = {}
                merged_deleted: dict[str, int] = {}
                merged_folded = 0
                merged_ephemeral: set[str] = set()
                merged_ephemeral_count = 0
                merged_cas: dict[str, str] = {}
                last_gc: CasGcResult | None = None
                for part in (*cmd.prior_flushes, current_empty):
                    merged_created.update(part.created_versions)
                    merged_modified.update(part.modified_versions)
                    merged_rewritten.update(part.rewritten_versions)
                    merged_deleted.update(part.deleted_versions)
                    merged_folded += part.folded_ops_count
                    merged_ephemeral_count += part.ephemeral_pruned_count
                    if len(merged_ephemeral) < EPHEMERAL_PRUNED_CAP:
                        for ep in part.ephemeral_pruned_paths:
                            if len(merged_ephemeral) >= EPHEMERAL_PRUNED_CAP:
                                break
                            merged_ephemeral.add(ep)
                    merged_cas.update(part.cas_methods)
                    if part.gc_result is not None:
                        last_gc = part.gc_result
                for p in (*merged_created, *merged_modified, *merged_deleted):
                    merged_rewritten.pop(p, None)
                return CommandFreezeResult(
                    command_id=cmd.command_id,
                    created_versions=merged_created,
                    modified_versions=merged_modified,
                    rewritten_versions=merged_rewritten,
                    deleted_versions=merged_deleted,
                    folded_ops_count=merged_folded,
                    ephemeral_pruned_paths=tuple(sorted(merged_ephemeral)),
                    ephemeral_pruned_count=merged_ephemeral_count,
                    cas_methods=merged_cas,
                    gc_result=last_gc,
                )

            created_versions: dict[str, int] = {}
            modified_versions: dict[str, int] = {}
            rewritten_versions: dict[str, int] = {}
            deleted_versions: dict[str, int] = {}
            preserve = False
            ephemeral_pruned: set[str] = set(cmd.ephemeral_pruned)
            ephemeral_pruned_count: int = cmd.ephemeral_pruned_count
            cas_methods: dict[str, str] = {}
            superseded_tier2 = False

            try:
                # Step 1: Resolve effective policy with trunk-global `[shared]` enforcement.
                # Unpublished draft `pf.toml` can update Tier 1/2/3/`[derived]`/`[tests]` locally
                # but can NEVER locally activate `[shared]`.
                pf_entry = cmd.entries.get(REPO_POLICY_RELPATH)
                draft_pf_bytes: bytes | None = None
                if pf_entry is not None:
                    if pf_entry.mode != 0 and stat.S_ISREG(pf_entry.mode):
                        draft_pf_bytes = self._cmd_entry_bytes(pf_entry)
                    effective_policy = self.store.resolve_policy_for_draft_toml(draft_pf_bytes)
                else:
                    effective_policy = self.store.resolve_policy(self.session)

                # Step 2 + Step 3: Hold shared CAS ingest guard across Tier 2 CAS puts and atomic SQLite commit
                # so concurrent CAS GC cannot delete freshly ingested objects before they become visible in SQLite.
                inode_remap: dict[int, int] = {}
                with self.store.cas_ingest_guard():
                    # Step 2: Pre-ingest Tier 2 files into host CAS outside the SQLite write lock (single-pass SHA + FICLONE),
                    # and route newly created entries (`pre is None`) matching updated `pf.toml` Tier 3 rules straight to scratch.
                    # Map path -> (tier, sha256, size, mode, mtime_ns, tier1_source)
                    prepared_live: dict[str, tuple[Tier, str | None, int, int, int, _CmdEntry]] = {}
                    deleted_paths: list[str] = []
                    scratch_routed: list[tuple[str, _CmdEntry]] = []

                    blocked_scratch_paths: set[str] = set()
                    if pf_entry is not None and self._handles:
                        open_cmd_inodes = {
                            h.inode
                            for h in self._handles.values()
                            if not h.is_scratch and not h.is_shared_create
                        }
                        if open_cmd_inodes:
                            for p_open, e_open in cmd.entries.items():
                                if e_open.mode != 0 and e_open.inode in open_cmd_inodes:
                                    cur_anc: str | None = p_open
                                    while cur_anc is not None and cur_anc != "/":
                                        blocked_scratch_paths.add(cur_anc)
                                        cur_anc = parent_path(cur_anc)

                    for p, entry in sorted(cmd.entries.items()):
                        pre = cmd.pre.get(p)
                        if entry.mode == 0:
                            if pre is None:
                                ephemeral_pruned_count += 1
                                if len(ephemeral_pruned) < EPHEMERAL_PRUNED_CAP:
                                    ephemeral_pruned.add(p)
                            elif not effective_policy.is_shared(p, mode=int(pre["mode"])):
                                deleted_paths.append(p)
                            continue

                        # Late-promote guard: skip any entry whose path has been promoted to
                        # trunk `[shared]` during command execution.
                        if effective_policy.is_shared(p, mode=entry.mode):
                            continue

                        if (
                            pf_entry is not None
                            and pre is None
                            and p not in blocked_scratch_paths
                            and effective_policy.is_scratch(p, mode=entry.mode)
                        ):
                            scratch_routed.append((p, entry))
                            continue

                        if stat.S_ISDIR(entry.mode):
                            prepared_live[p] = (Tier.SOURCE, None, 0, entry.mode, entry.mtime_ns, entry)
                            continue

                        if stat.S_ISLNK(entry.mode):
                            raw_target = (
                                entry.symlink_target
                                if entry.symlink_target is not None
                                else self.store.read_version_bytes(int(entry.clean_source["id"]))  # type: ignore[index]
                            )
                            prepared_live[p] = (
                                Tier.SOURCE,
                                digest_bytes(raw_target),
                                len(raw_target),
                                entry.mode,
                                entry.mtime_ns,
                                entry,
                            )
                            continue

                        # Regular file: classify and compute single deferred hash / CAS put.
                        if entry.content_dirty:
                            if entry.staging_fp is not None:
                                assert entry.staging_path is not None
                                entry.staging_fp.flush()
                                os.fsync(entry.staging_fp.fileno())
                                dec = effective_policy.classify_file(p, entry.staging_path, mode=entry.mode)
                                final_tier = Tier.ARTIFACT if dec.tier == Tier.SCRATCH else dec.tier
                                if final_tier == Tier.ARTIFACT:
                                    if entry.staging_path.stat().st_size == 0:
                                        sha, sz = digest_bytes(b""), 0
                                        cas_methods[p] = "empty"
                                    else:
                                        put = self.store.ingest_tier2_file(
                                            entry.staging_path, prefer_reflink=self.prefer_reflink
                                        )
                                        sha, sz = put.sha256, put.size
                                        cas_methods[p] = put.method
                                    prepared_live[p] = (final_tier, sha, sz, entry.mode, entry.mtime_ns, entry)
                                else:
                                    sha, sz = stream_sha256(entry.staging_path)
                                    prepared_live[p] = (final_tier, sha, sz, entry.mode, entry.mtime_ns, entry)
                            else:
                                assert entry.buf is not None
                                raw = bytes(entry.buf)
                                dec = effective_policy.classify_content(p, raw, mode=entry.mode)
                                final_tier = Tier.ARTIFACT if dec.tier == Tier.SCRATCH else dec.tier
                                if final_tier == Tier.ARTIFACT:
                                    stg = self._alloc_staging_path("cmdt2")
                                    try:
                                        stg.write_bytes(raw)
                                        put = self.store.ingest_tier2_file(stg, prefer_reflink=self.prefer_reflink)
                                        cas_methods[p] = put.method
                                        prepared_live[p] = (
                                            final_tier,
                                            put.sha256,
                                            put.size,
                                            entry.mode,
                                            entry.mtime_ns,
                                            entry,
                                        )
                                    finally:
                                        _unlink_force(stg)
                                else:
                                    prepared_live[p] = (
                                        final_tier,
                                        digest_bytes(raw),
                                        len(raw),
                                        entry.mode,
                                        entry.mtime_ns,
                                        entry,
                                    )
                        else:
                            # Bytes came untouched from an existing SQLite version (e.g. rename or chmod).
                            assert entry.clean_source is not None
                            src = entry.clean_source
                            src_tier = Tier(int(src["tier"]))
                            src_sha = src["sha256"]
                            src_size = int(src["size"])
                            dec = effective_policy.classify_path(p, mode=entry.mode)
                            if dec.tier == Tier.ARTIFACT:
                                final_tier = Tier.ARTIFACT
                            elif dec.tier == Tier.SOURCE and not dec.needs_content_check:
                                final_tier = Tier.SOURCE
                            else:
                                final_tier = src_tier

                            if final_tier == Tier.ARTIFACT and src_tier == Tier.SOURCE:
                                stg = self._alloc_staging_path("cmdconv")
                                try:
                                    self.store.copy_version_to_file(src, stg, writable=True)
                                    put = self.store.ingest_tier2_file(stg, prefer_reflink=self.prefer_reflink)
                                    cas_methods[p] = put.method
                                    prepared_live[p] = (
                                        final_tier,
                                        put.sha256,
                                        put.size,
                                        entry.mode,
                                        entry.mtime_ns,
                                        entry,
                                    )
                                finally:
                                    _unlink_force(stg)
                            else:
                                prepared_live[p] = (final_tier, src_sha, src_size, entry.mode, entry.mtime_ns, entry)

                    # Materialize same-command scratch entries directly under `sessions/<session>/scratch/`
                    # (directories shallow->deep first, then files/symlinks), leaving 0 rows in SQLite/CAS.
                    if scratch_routed:
                        ordered_scratch = sorted(
                            scratch_routed,
                            key=lambda item: (0 if stat.S_ISDIR(item[1].mode) else 1, item[0].count("/"), item[0]),
                        )
                        scratch_dirs_to_finalize: list[tuple[Path, _CmdEntry]] = []
                        for p, entry in ordered_scratch:
                            dst_host = self._scratch_host_path(p)
                            _ensure_parent_dirs(dst_host)
                            if stat.S_ISDIR(entry.mode):
                                if dst_host.is_symlink() or (dst_host.exists() and not dst_host.is_dir()):
                                    _unlink_force(dst_host)
                                dst_host.mkdir(mode=0o755, parents=True, exist_ok=True)
                                with suppress(OSError):
                                    os.chmod(dst_host, (stat.S_IMODE(entry.mode) or 0o755) | 0o700)
                                scratch_dirs_to_finalize.append((dst_host, entry))
                                continue

                            if dst_host.exists() or dst_host.is_symlink():
                                if dst_host.is_dir() and not dst_host.is_symlink():
                                    _rmtree_force(dst_host)
                                else:
                                    _unlink_force(dst_host)

                            if stat.S_ISLNK(entry.mode):
                                raw_target = (
                                    entry.symlink_target
                                    if entry.symlink_target is not None
                                    else self.store.read_version_bytes(int(entry.clean_source["id"]))  # type: ignore[index]
                                )
                                os.symlink(os.fsdecode(raw_target), dst_host)
                                with suppress(OSError):
                                    os.utime(dst_host, ns=(entry.mtime_ns, entry.mtime_ns), follow_symlinks=False)
                                continue

                            if entry.content_dirty:
                                if entry.staging_fp is not None:
                                    assert entry.staging_path is not None
                                    entry.staging_fp.flush()
                                    entry.staging_fp.close()
                                    entry.staging_fp = None
                                    try:
                                        os.replace(entry.staging_path, dst_host)
                                        entry.staging_path = None
                                    except OSError as exc:
                                        if exc.errno != errno.EXDEV:
                                            raise
                                        shutil.copyfile(entry.staging_path, dst_host)
                                else:
                                    assert entry.buf is not None
                                    dst_host.write_bytes(bytes(entry.buf))
                            elif entry.clean_source is not None:
                                self.store.copy_version_to_file(entry.clean_source, dst_host, writable=True)
                            else:
                                dst_host.write_bytes(b"")

                            with suppress(OSError):
                                os.chmod(dst_host, stat.S_IMODE(entry.mode) or 0o644)
                            with suppress(OSError):
                                os.utime(dst_host, ns=(entry.mtime_ns, entry.mtime_ns))

                        for dst_host, entry in reversed(scratch_dirs_to_finalize):
                            with suppress(OSError):
                                os.utime(dst_host, ns=(entry.mtime_ns, entry.mtime_ns))
                            with suppress(OSError):
                                os.chmod(dst_host, stat.S_IMODE(entry.mode) or 0o755)

                    # Step 3: Commit all folded net changes in a single atomic SQLite transaction.
                    # Order: live directories shallow->deep, live files/symlinks, deletions deep->shallow.
                    with self._mutation_tx(reload_policy=(pf_entry is not None)):
                        # Refresh trunk policy under write lock for late-promote guard.
                        commit_policy = (
                            self.store.resolve_policy_for_draft_toml(draft_pf_bytes)
                            if pf_entry is not None
                            else self.store.resolve_policy(self.session)
                        )
                        effective_policy = commit_policy

                        if note_path is not None:
                            if note_path not in prepared_live or commit_policy.is_shared(
                                note_path, mode=cmd.entries[note_path].mode
                            ):
                                raise ValueError("Note target changed. Retry.")
                            for key in cmd.entries:
                                expected = cmd.pre.get(key)
                                current = self.db.execute(
                                    "SELECT version FROM nodes WHERE session=? AND path=?", (self.session, key)
                                ).fetchone()
                                if (current[0] if current else None) != (expected["id"] if expected else None):
                                    raise ValueError("Note target changed. Retry.")
                        # First handle deletions (deepest first so children disappear before parents).
                        for p in sorted(deleted_paths, key=lambda x: (-x.count("/"), x)):
                            pre = cmd.pre[p]
                            assert pre is not None
                            if commit_policy.is_shared(p, mode=int(pre["mode"])):
                                continue
                            pre_inode = int(pre["inode"])
                            if int(pre["tier"]) == int(Tier.ARTIFACT):
                                superseded_tier2 = True
                            vid = self.store.create_version(
                                p,
                                Tier(int(pre["tier"])),
                                0,
                                time.time_ns(),
                                previous=int(pre["id"]),
                                author=self.session,
                            )
                            if self._has_open_handles(pre_inode):
                                self.db.execute("UPDATE nodes SET path=NULL, parent=NULL WHERE id=?", (pre_inode,))
                                self._detached_inodes.add(pre_inode)
                            else:
                                self.db.execute("DELETE FROM nodes WHERE id=?", (pre_inode,))
                            self._record_change(p, vid, deleted=True)
                            op = "rmdir" if stat.S_ISDIR(int(pre["mode"])) else "unlink"
                            del_entry = cmd.entries.get(p)
                            self._event(
                                op,
                                p,
                                vid,
                                0,
                                command_id=cmd.command_id,
                                ts_ns=del_entry.write_ts_ns if del_entry is not None else None,
                            )
                            deleted_versions[p] = int(
                                self.db.execute("SELECT version FROM versions WHERE id=?", (vid,)).fetchone()[0]
                            )

                        # Next handle live entries (directories shallow->deep, then files/symlinks).
                        ordered_live = sorted(
                            prepared_live.items(),
                            key=lambda kv: (0 if stat.S_ISDIR(kv[1][3]) else 1, kv[0].count("/"), kv[0]),
                        )
                        for p, (final_tier, sha, sz, mode, mtime_ns, entry) in ordered_live:
                            if commit_policy.is_shared(p, mode=mode):
                                continue
                            pre = cmd.pre.get(p)
                            # Only the note target needs a private identity for an otherwise
                            # identical rewrite. Keep folding other paths in this window.
                            if (
                                p != note_path
                                and pre is not None
                                and int(pre["tier"]) == int(final_tier)
                                and int(pre["mode"]) == mode
                                and pre["sha256"] == sha
                                and int(pre["size"]) == sz
                            ):
                                if mtime_ns != int(pre["mtime_ns"]):
                                    self.db.execute("UPDATE versions SET mtime_ns=? WHERE id=?", (mtime_ns, pre["id"]))
                                if entry.inode != int(pre["inode"]):
                                    inode_remap[entry.inode] = int(pre["inode"])
                                was_rewritten = stat.S_ISREG(mode) and (
                                    entry.content_dirty
                                    or entry.clean_source is None
                                    or int(entry.clean_source["id"]) != int(pre["id"])
                                )
                                if was_rewritten:
                                    self._event(
                                        "rewrite",
                                        p,
                                        int(pre["id"]),
                                        0,
                                        command_id=cmd.command_id,
                                        offset=0,
                                        length=sz,
                                        range_hash=sha,
                                        ts_ns=entry.write_ts_ns,
                                    )
                                    rewritten_versions[p] = int(pre["version"])
                                continue

                            # Ingest Tier 1 payload bytes into SQLite chunks if needed.
                            if final_tier == Tier.SOURCE and stat.S_ISREG(mode):
                                if entry.content_dirty:
                                    if entry.staging_fp is not None:
                                        entry.staging_fp.seek(0)
                                        sha, sz = self.store.ingest_tier1(entry.staging_fp)
                                    else:
                                        assert entry.buf is not None
                                        sha, sz = self.store.ingest_tier1(bytes(entry.buf))
                                elif entry.clean_source is not None and int(entry.clean_source["tier"]) == int(
                                    Tier.ARTIFACT
                                ):
                                    raw = self.store.read_version_bytes(int(entry.clean_source["id"]))
                                    sha, sz = self.store.ingest_tier1(raw)
                            elif stat.S_ISLNK(mode):
                                raw_target = (
                                    entry.symlink_target
                                    if entry.symlink_target is not None
                                    else self.store.read_version_bytes(int(entry.clean_source["id"]))  # type: ignore[index]
                                )
                                sha, sz = self.store.ingest_tier1(raw_target)

                            prev_id = int(pre["id"]) if pre is not None else None
                            if pre is not None and int(pre["tier"]) == int(Tier.ARTIFACT):
                                superseded_tier2 = True
                            vid = self.store.create_version(
                                p,
                                final_tier,
                                mode,
                                mtime_ns,
                                sha256=sha,
                                size=sz,
                                previous=prev_id,
                                author=self.session,
                            )
                            vnum = int(self.db.execute("SELECT version FROM versions WHERE id=?", (vid,)).fetchone()[0])

                            if pre is not None:
                                pre_inode = int(pre["inode"])
                                if entry.inode != pre_inode and self._has_open_handles(pre_inode):
                                    # Detach old open inode and allocate fresh node row for new version.
                                    self.db.execute("UPDATE nodes SET path=NULL, parent=NULL WHERE id=?", (pre_inode,))
                                    self._detached_inodes.add(pre_inode)
                                    new_ino = int(
                                        self.db.execute(
                                            "INSERT INTO nodes(session, path, parent, version) VALUES(?, ?, ?, ?)",
                                            (self.session, p, parent_path(p), vid),
                                        ).lastrowid  # type: ignore[arg-type]
                                    )
                                    inode_remap[entry.inode] = new_ino
                                else:
                                    self.db.execute("UPDATE nodes SET version=? WHERE id=?", (vid, pre_inode))
                                    if entry.inode != pre_inode:
                                        inode_remap[entry.inode] = pre_inode
                                modified_versions[p] = vnum
                                op = "write"
                            else:
                                new_ino = int(
                                    self.db.execute(
                                        "INSERT INTO nodes(session, path, parent, version) VALUES(?, ?, ?, ?)",
                                        (self.session, p, parent_path(p), vid),
                                    ).lastrowid  # type: ignore[arg-type]
                                )
                                inode_remap[entry.inode] = new_ino
                                created_versions[p] = vnum
                                op = "create"

                            self._record_change(p, vid)
                            self._event(
                                op,
                                p,
                                vid,
                                0,
                                command_id=cmd.command_id,
                                offset=0 if stat.S_ISREG(mode) else None,
                                length=sz if stat.S_ISREG(mode) else None,
                                range_hash=sha if stat.S_ISREG(mode) else None,
                                ts_ns=entry.write_ts_ns,
                            )

                        if bind is not None:
                            bind()

                # Step 4: Remap any still-open FUSE handles pointing to temporary command inodes.
                for handle in self._handles.values():
                    if not handle.is_scratch and not handle.is_shared_create and handle.inode in inode_remap:
                        old_ino = handle.inode
                        new_ino = inode_remap[old_ino]
                        handle.inode = new_ino
                        if not handle.is_dir:
                            self._decr_open_file_handle(old_ino)
                            self._open_file_handle_counts[new_ino] = self._open_file_handle_counts.get(new_ino, 0) + 1

                self._set_policy(effective_policy)
            except BaseException:
                preserve = bind is not None
                raise
            finally:
                if not preserve:
                    for entry in cmd.inodes.values():
                        entry.close_and_cleanup(delete_staging=True)
                    self._cmd = None
                self._kernel_cached_version.clear()
                self._invalidate_cache()

            cid_out = cmd.command_id
            folded_ops_out = cmd.folded_ops
            prior_flushes = list(cmd.prior_flushes)

        # Opportunistic non-blocking GC runs outside `self._lock` so FUSE operations are never blocked.
        gc_res: CasGcResult | None = None
        if superseded_tier2 and self.auto_gc:
            gc_res = self._run_opportunistic_gc()

        current_result = CommandFreezeResult(
            command_id=cid_out,
            created_versions=created_versions,
            modified_versions=modified_versions,
            rewritten_versions=rewritten_versions,
            deleted_versions=deleted_versions,
            folded_ops_count=folded_ops_out,
            ephemeral_pruned_paths=tuple(sorted(ephemeral_pruned)),
            ephemeral_pruned_count=ephemeral_pruned_count,
            cas_methods=cas_methods,
            gc_result=gc_res,
        )
        if not prior_flushes:
            return current_result

        merged_created: dict[str, int] = {}
        merged_modified: dict[str, int] = {}
        merged_rewritten: dict[str, int] = {}
        merged_deleted: dict[str, int] = {}
        merged_folded = 0
        merged_ephemeral: set[str] = set()
        merged_ephemeral_count = 0
        merged_cas: dict[str, str] = {}
        last_gc: CasGcResult | None = None
        for part in (*prior_flushes, current_result):
            merged_created.update(part.created_versions)
            merged_modified.update(part.modified_versions)
            merged_rewritten.update(part.rewritten_versions)
            merged_deleted.update(part.deleted_versions)
            merged_folded += part.folded_ops_count
            merged_ephemeral_count += part.ephemeral_pruned_count
            if len(merged_ephemeral) < EPHEMERAL_PRUNED_CAP:
                for ep in part.ephemeral_pruned_paths:
                    if len(merged_ephemeral) >= EPHEMERAL_PRUNED_CAP:
                        break
                    merged_ephemeral.add(ep)
            merged_cas.update(part.cas_methods)
            if part.gc_result is not None:
                last_gc = part.gc_result
        for p in (*merged_created, *merged_modified, *merged_deleted):
            merged_rewritten.pop(p, None)
        return CommandFreezeResult(
            command_id=cid_out,
            created_versions=merged_created,
            modified_versions=merged_modified,
            rewritten_versions=merged_rewritten,
            deleted_versions=merged_deleted,
            folded_ops_count=merged_folded,
            ephemeral_pruned_paths=tuple(sorted(merged_ephemeral)),
            ephemeral_pruned_count=merged_ephemeral_count,
            cas_methods=merged_cas,
            gc_result=last_gc,
        )

    # ------------------------------------------------------------------
    # Public POSIX mutating operations (create, open, read, write, ...)
    # ------------------------------------------------------------------

    def create(self, path: str, mode: int, pid: int, data: bytes = b"", *, flags: int = 0) -> int:
        with self._lock:
            key = _fast_path_key(path)
            if not self.db.in_transaction:
                self._sync_cache()

            # Fast-path: creating directly inside a proven exclusive-scratch directory via cached `dir_fd`.
            p_info = self._exclusive_scratch_parent(key)
            if p_info is not None:
                p_fd, _parent_key, bname = p_info
                try:
                    if stat.S_ISDIR(mode):
                        os.mkdir(bname, stat.S_IMODE(mode) or 0o755, dir_fd=p_fd)
                        st = os.lstat(bname, dir_fd=p_fd)
                        self._admit_exclusive_scratch_child_dir(key, p_fd, bname)
                        return self._scratch_inode(st)
                    if stat.S_ISLNK(mode):
                        os.symlink(os.fsdecode(data), bname, dir_fd=p_fd)
                        st = os.lstat(bname, dir_fd=p_fd)
                        return self._scratch_inode(st)
                    if stat.S_ISREG(mode):
                        fd = os.open(
                            bname,
                            os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC,
                            stat.S_IMODE(mode) or 0o644,
                            dir_fd=p_fd,
                        )
                        try:
                            if data:
                                os.pwrite(fd, data, 0)
                            ino = self._scratch_inode(os.fstat(fd))
                        except BaseException:
                            with suppress(OSError):
                                os.close(fd)
                            raise
                        return self._alloc_handle(
                            ino,
                            writable=True,
                            pid=pid,
                            is_scratch=True,
                            os_fd=fd,
                            scratch_path=self._scratch_host_path(key),
                            scratch_key=key,
                        )
                    fail(errno.EOPNOTSUPP, path)
                except OSError as exc:
                    fail(exc.errno or errno.EIO, path)
                    raise AssertionError from exc

            parent = self._verify_parent_dir_exists(key)

            # Trunk-global `[shared]` pass-through: direct host `shared_dir`, ZERO SQLite rows!
            if self._is_shared_path(key, mode=mode):
                shared_host = self.store.shared_file_path(key)
                self._ensure_shared_parent_dirs(shared_host)
                if stat.S_ISDIR(mode):
                    if self._lookup_node_or_none(key, sync=False) is not None:
                        fail(errno.EEXIST, path)
                    dir_perm = stat.S_IMODE(mode) or 0o755
                    try:
                        os.mkdir(shared_host, dir_perm)
                    except FileExistsError:
                        fail(errno.EEXIST, path)
                    self._chmod_new_shared_dir(shared_host, dir_perm)
                    return self._shared_inode(key)
                if stat.S_ISLNK(mode):
                    if self._lookup_node_or_none(key, sync=False) is not None:
                        fail(errno.EEXIST, path)
                    try:
                        os.symlink(os.fsdecode(data), shared_host)
                    except FileExistsError:
                        fail(errno.EEXIST, path)
                    return self._shared_inode(key)
                if stat.S_ISREG(mode):
                    require_excl = (flags == 0) or bool(flags & os.O_EXCL)
                    existing_state = self._open_shared_create.get(key)
                    if existing_state is not None:
                        if require_excl:
                            fail(errno.EEXIST, path)
                        open_flags = flags & ~(os.O_CREAT | os.O_EXCL)
                        try:
                            fd = os.open(existing_state.host_path, open_flags)
                        except OSError as exc:
                            fail(exc.errno or errno.EIO, path)
                            raise AssertionError from exc
                        existing_state.refcnt += 1
                        return self._alloc_handle(
                            existing_state.ino,
                            writable=True,
                            pid=pid,
                            is_shared_create=True,
                            os_fd=fd,
                            shared_key=key,
                        )

                    file_perm = stat.S_IMODE(mode) or 0o644
                    open_flags = os.O_CREAT | os.O_RDWR
                    if require_excl:
                        open_flags |= os.O_EXCL
                    if flags & os.O_APPEND:
                        open_flags |= os.O_APPEND
                    if (flags & os.O_TRUNC) and not require_excl:
                        open_flags |= os.O_TRUNC
                    try:
                        fd = os.open(shared_host, open_flags, file_perm)
                    except OSError as exc:
                        fail(exc.errno or errno.EIO, path)
                        raise AssertionError from exc
                    try:
                        if self._shared_dir_is_world_writable():
                            existing_perm = stat.S_IMODE(os.fstat(fd).st_mode)
                            self._chmod_new_shared_file(fd, existing_perm | file_perm)
                        if data:
                            os.pwrite(fd, data, 0)
                        ino = self._alloc_shared_create_inode()
                        state = _SharedCreateState(
                            ino=ino,
                            refcnt=1,
                            os_fd=fd,
                            mode=stat.S_IFREG | file_perm,
                            host_path=shared_host,
                            key=key,
                        )
                        self._open_shared_create[key] = state
                        self._open_shared_create_by_ino[ino] = state
                        return self._alloc_handle(
                            ino,
                            writable=True,
                            pid=pid,
                            is_shared_create=True,
                            os_fd=fd,
                            shared_key=key,
                        )
                    except BaseException:
                        with suppress(OSError):
                            os.close(fd)
                        raise
                fail(errno.EOPNOTSUPP, path)

            if self._lookup_node_or_none(key, sync=False) is not None:
                fail(errno.EEXIST, path)

            # Tier 3 Scratch pass-through: direct host filesystem, ZERO SQLite rows!
            if self._is_scratch_path(key, mode=mode):
                host_p = self._scratch_host_path(key)
                _ensure_parent_dirs(host_p)
                if stat.S_ISDIR(mode):
                    os.mkdir(host_p, stat.S_IMODE(mode) or 0o755)
                    self._dir_links_by_path.pop(parent, None)
                    st = host_p.lstat()
                    self._try_admit_exclusive_scratch_dir(key)
                    return self._scratch_inode(st)
                if stat.S_ISLNK(mode):
                    os.symlink(os.fsdecode(data), host_p)
                    return self._scratch_inode(host_p.lstat())
                if stat.S_ISREG(mode):
                    fd = os.open(
                        host_p,
                        os.O_CREAT | os.O_EXCL | os.O_RDWR,
                        stat.S_IMODE(mode) or 0o644,
                    )
                    if data:
                        os.pwrite(fd, data, 0)
                    ino = self._scratch_inode(os.fstat(fd))
                    return self._alloc_handle(
                        ino,
                        writable=True,
                        pid=pid,
                        is_scratch=True,
                        os_fd=fd,
                        scratch_path=host_p,
                        scratch_key=key,
                    )
                fail(errno.EOPNOTSUPP, path)

            if stat.S_ISLNK(mode) and self.strict_symlinks:
                check_relative_symlink(key, os.fsdecode(data))

            # Inside CPR command window: buffer purely in overlay!
            if self._cmd is not None:
                self._cmd_capture_pre(key)
                self._cmd.folded_ops += 1
                ino = self._cmd_alloc_inode()
                now_ns = time.time_ns()
                entry = _CmdEntry(
                    inode=ino,
                    path=key,
                    mode=mode,
                    mtime_ns=now_ns,
                    size=len(data) if not stat.S_ISDIR(mode) else 0,
                    symlink_target=bytes(data) if stat.S_ISLNK(mode) else None,
                    content_dirty=stat.S_ISREG(mode),
                    write_ts_ns=now_ns,
                )
                if stat.S_ISREG(mode):
                    dec = self._policy.classify_path(key, mode=mode)
                    if dec.tier == Tier.ARTIFACT or len(data) > self.SPILL_THRESHOLD:
                        stg = self._alloc_staging_path(f"cmd-{ino}")
                        fp = stg.open("w+b")
                        if data:
                            fp.write(data)
                        entry.staging_path = stg
                        entry.staging_fp = fp
                    else:
                        entry.buf = bytearray(data)
                self._cmd_set_entry(key, entry)
                if stat.S_ISDIR(mode):
                    self._adjust_dir_links_cache(parent, +1)
                    self._evict_dir_caches(key)
                if stat.S_ISREG(mode):
                    return self._alloc_handle(ino, writable=True, pid=pid)
                return ino

            # Outside command window: commit node immediately; coalesce initial 0-byte writes on flush/release.
            now_ns = time.time_ns()
            decision = (
                self._policy.classify_content(key, data, mode=mode)
                if stat.S_ISREG(mode)
                else self._policy.classify_path(key, mode=mode)
            )
            tier = Tier.ARTIFACT if decision.tier == Tier.SCRATCH else decision.tier

            with self.store.cas_ingest_guard():
                t2_sha: str | None = None
                t2_sz = 0
                if stat.S_ISREG(mode) and tier == Tier.ARTIFACT:
                    if data:
                        stg = self._alloc_staging_path("create-t2")
                        try:
                            stg.write_bytes(data)
                            put = self.store.ingest_tier2_file(stg, prefer_reflink=self.prefer_reflink)
                            t2_sha, t2_sz = put.sha256, put.size
                        finally:
                            _unlink_force(stg)
                    else:
                        t2_sha, t2_sz = digest_bytes(b""), 0

                with self._mutation_tx(reload_policy=(key == REPO_POLICY_RELPATH)):
                    if stat.S_ISDIR(mode):
                        vid = self.store.create_version(key, Tier.SOURCE, mode, now_ns, author=self.session)
                    elif stat.S_ISLNK(mode):
                        sha, sz = self.store.ingest_tier1(data)
                        vid = self.store.create_version(
                            key, Tier.SOURCE, mode, now_ns, sha256=sha, size=sz, author=self.session
                        )
                    elif tier == Tier.ARTIFACT:
                        vid = self.store.create_version(
                            key, Tier.ARTIFACT, mode, now_ns, sha256=t2_sha, size=t2_sz, author=self.session
                        )
                    else:
                        sha, sz = self.store.ingest_tier1(data)
                        vid = self.store.create_version(
                            key, Tier.SOURCE, mode, now_ns, sha256=sha, size=sz, author=self.session
                        )

                    inode = int(
                        self.db.execute(
                            "INSERT INTO nodes(session, path, parent, version) VALUES(?, ?, ?, ?)",
                            (self.session, key, parent_path(key), vid),
                        ).lastrowid  # type: ignore[arg-type]
                    )
                    self._record_change(key, vid)
                    self._event("create", key, vid, pid)
                    self._touch_parent_db(key)

            if stat.S_ISREG(mode):
                if len(data) == 0:
                    self._coalesce_created[inode] = vid
                return self._alloc_handle(inode, writable=True, pid=pid)
            return inode

    def open_with_cache(self, path: str, flags: int, pid: int) -> tuple[int, bool]:
        with self._lock:
            key = _fast_path_key(path)
            if not self.db.in_transaction:
                self._sync_cache()

            p_info = self._exclusive_scratch_parent(key)
            if p_info is not None:
                p_fd, _parent_key, bname = p_info
                writable = bool((flags & os.O_ACCMODE) != os.O_RDONLY or (flags & (os.O_TRUNC | os.O_APPEND)))
                open_flags = (flags & ~(os.O_CREAT | os.O_EXCL)) | os.O_NOFOLLOW | os.O_CLOEXEC
                try:
                    fd = os.open(bname, open_flags, dir_fd=p_fd)
                except OSError as exc:
                    fail(exc.errno or errno.EIO, path)
                    raise AssertionError from exc
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode):
                        fail(errno.EISDIR if stat.S_ISDIR(st.st_mode) else errno.ELOOP, path)
                    ino = self._scratch_inode(st)
                except BaseException:
                    with suppress(OSError):
                        os.close(fd)
                    raise
                return (
                    self._alloc_handle(
                        ino,
                        writable=writable,
                        pid=pid,
                        is_scratch=True,
                        os_fd=fd,
                        scratch_path=self._scratch_host_path(key),
                        scratch_key=key,
                    ),
                    False,
                )

            row = self._lookup_node(key, sync=False)
            if not stat.S_ISREG(row["mode"]):
                fail(errno.EISDIR if stat.S_ISDIR(row["mode"]) else errno.ELOOP, path)
            writable = bool((flags & os.O_ACCMODE) != os.O_RDONLY or (flags & (os.O_TRUNC | os.O_APPEND)))

            if row.get("is_shared_create"):
                state = self._open_shared_create.get(key)
                if state is None:
                    fail(errno.ENOENT, path)
                    raise AssertionError
                open_flags = flags & ~(os.O_CREAT | os.O_EXCL)
                try:
                    fd = os.open(state.host_path, open_flags)
                except OSError as exc:
                    fail(exc.errno or errno.EIO, path)
                    raise AssertionError from exc
                state.refcnt += 1
                return (
                    self._alloc_handle(
                        state.ino,
                        writable=writable,
                        pid=pid,
                        is_shared_create=True,
                        os_fd=fd,
                        shared_key=key,
                    ),
                    False,
                )

            if row.get("is_scratch"):
                host_p = self._scratch_host_path(key)
                open_flags = flags & ~(os.O_CREAT | os.O_EXCL)
                fd = os.open(host_p, open_flags)
                ino = self._scratch_inode(os.fstat(fd))
                return (
                    self._alloc_handle(
                        ino,
                        writable=writable,
                        pid=pid,
                        is_scratch=True,
                        os_fd=fd,
                        scratch_path=host_p,
                        scratch_key=key,
                    ),
                    False,
                )

            inode = int(row["inode"])

            if self._cmd is not None:
                if flags & os.O_TRUNC:
                    entry = self._cmd_ensure_entry_for_path(key)
                    self._cmd_ensure_writable_backing(entry, truncate_empty=True)
                    self._cmd.folded_ops += 1
                    inode = entry.inode
                return self._alloc_handle(inode, writable=writable, pid=pid), False

            if flags & os.O_TRUNC:
                self._kernel_cached_version.pop(inode, None)
                existing_dirty = self._dirty.get(inode)
                if existing_dirty is not None and pid != existing_dirty.last_writer_pid:
                    self._freeze_inode(inode)
                raw_row = self._db_node_by_inode(inode)
                self._ensure_dirty(raw_row, pid, op="truncate", truncate_empty=True)
                return self._alloc_handle(inode, writable=True, pid=pid), False

            dirty = self._dirty.get(inode)
            if dirty is not None and pid != dirty.last_writer_pid:
                self._freeze_inode(inode)
                row = self._lookup_node(key)
            trunc_entry = self._recent_trunc_zero.get(inode)
            if trunc_entry is not None and pid != trunc_entry[2]:
                self._recent_trunc_zero.pop(inode, None)

            if not writable and inode not in self._dirty:
                vid = int(row["id"])
                keep_cache = self._kernel_cached_version.get(inode) == vid
                self._kernel_cached_version[inode] = vid
            else:
                keep_cache = False
                self._kernel_cached_version.pop(inode, None)
            return self._alloc_handle(inode, writable=writable, pid=pid), keep_cache

    def open(self, path: str, flags: int, pid: int) -> int:
        return self.open_with_cache(path, flags, pid)[0]

    def read(self, fh: int, size: int, offset: int, pid: int) -> bytes:
        with self._lock:
            handle = self._get_handle(fh)
            if handle.is_scratch or handle.is_shared_create:
                assert handle.os_fd is not None
                return os.pread(handle.os_fd, size, offset)
            inode = handle.inode
            if self._cmd is not None and inode in self._cmd.inodes:
                return self._cmd_read_entry(self._cmd.inodes[inode], offset, size)
            dirty = self._dirty.get(inode)
            if dirty is not None:
                if pid != dirty.last_writer_pid:
                    self._freeze_inode(inode)
                else:
                    return self._dirty_read(dirty, offset, size)
            trunc_entry = self._recent_trunc_zero.get(inode)
            if trunc_entry is not None and pid != trunc_entry[2]:
                self._recent_trunc_zero.pop(inode, None)
            row = self._db_node_by_inode(inode)
            return self.store.read_version_range(row, offset, size)

    def write(self, fh: int, data: bytes, offset: int, pid: int) -> int:
        with self._lock:
            handle = self._get_handle(fh)
            if handle.is_scratch or handle.is_shared_create:
                assert handle.os_fd is not None
                return os.pwrite(handle.os_fd, data, offset)
            inode = handle.inode
            self._kernel_cached_version.pop(inode, None)

            if self._cmd is not None:
                entry = self._cmd.inodes.get(inode)
                if entry is None:
                    db_row = self._db_node_by_inode(inode)
                    assert db_row["live_path"] is not None
                    entry = self._cmd_ensure_entry_for_path(db_row["live_path"])
                self._cmd_ensure_writable_backing(entry, truncate_empty=False)
                self._cmd_write_entry(entry, offset, data)
                self._cmd.folded_ops += 1
                return len(data)

            row = self._db_node_by_inode(inode)
            already_dirty = inode in self._dirty
            dirty = self._ensure_dirty(row, pid, op="write", truncate_empty=False)
            if already_dirty:
                dirty.multi_write = True
                dirty.write_offset = None
                dirty.write_chunk = None
            else:
                dirty.write_offset = offset
                dirty.write_chunk = bytes(data) if len(data) <= self.SPILL_THRESHOLD else None
                if dirty.write_chunk is None:
                    dirty.multi_write = True
            dirty.op = "write"
            self._dirty_write(dirty, offset, data)
            dirty.mtime_ns = time.time_ns()
            return len(data)

    def truncate(self, path: str | None, length: int, pid: int, fh: int | None = None) -> None:
        with self._lock:
            if fh is not None:
                handle = self._get_handle(fh)
                if handle.is_scratch or handle.is_shared_create:
                    assert handle.os_fd is not None
                    os.ftruncate(handle.os_fd, length)
                    return
                inode = handle.inode
                if self._cmd is not None:
                    entry = self._cmd.inodes.get(inode)
                    if entry is None:
                        db_row = self._db_node_by_inode(inode)
                        assert db_row["live_path"] is not None
                        entry = self._cmd_ensure_entry_for_path(db_row["live_path"])
                    if not stat.S_ISREG(entry.mode):
                        fail(errno.EISDIR, path or entry.path or "")
                    self._cmd_ensure_writable_backing(entry, truncate_empty=(length == 0))
                    if length != 0:
                        self._cmd_truncate_entry(entry, length)
                    self._cmd.folded_ops += 1
                    return

                self._kernel_cached_version.pop(inode, None)
                existing_dirty = self._dirty.get(inode)
                if existing_dirty is not None and pid != existing_dirty.last_writer_pid:
                    self._freeze_inode(inode)
                row = self._db_node_by_inode(inode)
                if not stat.S_ISREG(row["mode"]):
                    fail(errno.EISDIR, path or row["path"])
                dirty = self._ensure_dirty(row, pid, op="truncate", truncate_empty=(length == 0))
                if length != 0:
                    self._dirty_truncate(dirty, length)
                dirty.op = "truncate"
                dirty.multi_write = True
                dirty.write_offset = None
                dirty.write_chunk = None
                return

            assert path is not None
            key = path_key(path)
            row = self._lookup_node(key)
            if row.get("is_shared_create"):
                state = self._open_shared_create.get(key)
                if state is None:
                    fail(errno.ENOENT, path)
                    raise AssertionError
                os.ftruncate(state.os_fd, length)
                return
            if row.get("is_shared"):
                if stat.S_ISDIR(int(row.get("host_mode", 0))):
                    fail(errno.EISDIR, path)
                os.truncate(self.store.shared_file_path(key), length)
                return
            if not stat.S_ISREG(row["mode"]):
                fail(errno.EISDIR, path)
            if row.get("is_scratch"):
                os.truncate(self._scratch_host_path(key), length)
                return

            if self._cmd is not None:
                entry = self._cmd_ensure_entry_for_path(key)
                self._cmd_ensure_writable_backing(entry, truncate_empty=(length == 0))
                if length != 0:
                    self._cmd_truncate_entry(entry, length)
                self._cmd.folded_ops += 1
                return

            inode = int(row["inode"])
            self._kernel_cached_version.pop(inode, None)
            if length == 0 and (inode in self._dirty or self._has_open_handles(inode)):
                existing_dirty = self._dirty.get(inode)
                if existing_dirty is not None and pid != existing_dirty.last_writer_pid:
                    self._freeze_inode(inode)
                raw_row = self._db_node_by_inode(inode)
                dirty = self._ensure_dirty(raw_row, pid, op="truncate", truncate_empty=True)
                dirty.op = "truncate"
                dirty.multi_write = True
                dirty.write_offset = None
                dirty.write_chunk = None
                return
            if inode in self._dirty:
                self._freeze_inode(inode)
            raw_row = self._db_node_by_inode(inode)
            if length == 0 and int(raw_row["size"]) == 0:
                return
            dirty = self._ensure_dirty(raw_row, pid, op="truncate", truncate_empty=(length == 0))
            if length != 0:
                self._dirty_truncate(dirty, length)
            self._freeze_inode(inode, trigger_pid=pid)
            if length == 0 and int(raw_row["size"]) > 0 and raw_row["live_path"] is not None:
                new_row = self._db_node_by_inode(inode)
                self._recent_trunc_zero[inode] = (int(new_row["id"]), int(raw_row["id"]), pid)

    def metadata(
        self,
        path: str | None,
        pid: int,
        *,
        permissions: int | None = None,
        mtime: int | None = None,
        fh: int | None = None,
    ) -> None:
        with self._lock:
            if fh is not None:
                handle = self._get_handle(fh)
                if handle.is_shared_create:
                    assert handle.os_fd is not None
                    if permissions is not None:
                        eff_perm = stat.S_IMODE(permissions)
                        os.fchmod(handle.os_fd, eff_perm)
                        state = self._open_shared_create_by_ino.get(handle.inode)
                        if state is not None:
                            state.mode = stat.S_IFREG | eff_perm
                    if mtime is not None:
                        os.utime(handle.os_fd, ns=(mtime, mtime))
                    return
                if handle.is_scratch:
                    if permissions is not None:
                        if handle.os_fd is not None:
                            os.fchmod(handle.os_fd, stat.S_IMODE(permissions))
                        elif handle.scratch_path is not None:
                            os.chmod(handle.scratch_path, stat.S_IMODE(permissions))
                    if mtime is not None:
                        if handle.os_fd is not None:
                            os.utime(handle.os_fd, ns=(mtime, mtime))
                        elif handle.scratch_path is not None:
                            os.utime(handle.scratch_path, ns=(mtime, mtime))
                    return
                inode = handle.inode
                if self._cmd is not None:
                    entry = self._cmd.inodes.get(inode)
                    if entry is None:
                        db_row = self._db_node_by_inode(inode)
                        assert db_row["live_path"] is not None
                        entry = self._cmd_ensure_entry_for_path(db_row["live_path"])
                    if permissions is not None:
                        entry.mode = stat.S_IFMT(entry.mode) | stat.S_IMODE(permissions)
                    if mtime is not None:
                        entry.mtime_ns = mtime
                    self._cmd.folded_ops += 1
                    return
                if inode in self._dirty:
                    self._freeze_inode(inode)
                row = self._db_node_by_inode(inode)
            else:
                assert path is not None
                key = path_key(path)
                row = self._lookup_node(key)
                if row.get("is_shared_create"):
                    state = self._open_shared_create.get(key)
                    if state is not None:
                        if permissions is not None:
                            eff_perm = stat.S_IMODE(permissions)
                            os.fchmod(state.os_fd, eff_perm)
                            state.mode = stat.S_IFREG | eff_perm
                        if mtime is not None:
                            os.utime(state.os_fd, ns=(mtime, mtime))
                    return
                if row.get("is_shared"):
                    shared_host = self.store.shared_file_path(key)
                    if permissions is not None and not stat.S_ISLNK(int(row.get("host_mode", 0))):
                        with suppress(OSError):
                            os.chmod(shared_host, stat.S_IMODE(permissions))
                    if mtime is not None:
                        with suppress(OSError):
                            os.utime(shared_host, ns=(mtime, mtime), follow_symlinks=False)
                    return
                if row.get("is_scratch"):
                    host_p = self._scratch_host_path(key)
                    if permissions is not None:
                        os.chmod(host_p, stat.S_IMODE(permissions))
                    if mtime is not None:
                        os.utime(host_p, ns=(mtime, mtime))
                    return
                if self._cmd is not None:
                    entry = self._cmd_ensure_entry_for_path(key)
                    if permissions is not None:
                        entry.mode = stat.S_IFMT(entry.mode) | stat.S_IMODE(permissions)
                    if mtime is not None:
                        entry.mtime_ns = mtime
                    self._cmd.folded_ops += 1
                    return
                inode = int(row["inode"])
                if inode in self._dirty:
                    self._freeze_inode(inode)
                row = self._db_node_by_inode(inode)

            new_mode = int(row["mode"]) if permissions is None else stat.S_IFMT(int(row["mode"])) | stat.S_IMODE(permissions)
            new_mtime = int(row["mtime_ns"]) if mtime is None else int(mtime)
            if new_mode == int(row["mode"]) and new_mtime == int(row["mtime_ns"]):
                return
            with self._mutation_tx():
                self._recent_trunc_zero.pop(int(row["inode"]), None)
                self._kernel_cached_version.pop(int(row["inode"]), None)
                vid = self.store.create_version(
                    row["path"],
                    Tier(int(row["tier"])),
                    new_mode,
                    new_mtime,
                    sha256=row["sha256"],
                    size=int(row["size"]),
                    previous=int(row["id"]),
                    author=self.session,
                )
                self.db.execute("UPDATE nodes SET version=? WHERE id=?", (vid, row["inode"]))
                if row["live_path"] is not None:
                    self._record_change(row["path"], vid)
                self._event("setattr", row["path"], vid, pid, detached=row["live_path"] is None)

    def unlink(self, path: str, pid: int, *, directory: bool = False) -> None:
        with self._lock:
            key = _fast_path_key(path)
            if not self.db.in_transaction:
                self._sync_cache()

            p_info = self._exclusive_scratch_parent(key)
            if p_info is not None:
                p_fd, _parent_key, bname = p_info
                if directory:
                    self._evict_exclusive_scratch_dir(key, include_descendants=True)
                    try:
                        os.rmdir(bname, dir_fd=p_fd)
                    except OSError as exc:
                        fail(exc.errno or errno.EIO, path)
                else:
                    try:
                        os.unlink(bname, dir_fd=p_fd)
                    except OSError as exc:
                        fail(exc.errno or errno.EIO, path)
                return

            parent = self._verify_parent_dir_exists(key)
            row = self._lookup_node(key, sync=False)
            if row.get("is_shared"):
                shared_host = self.store.shared_file_path(key)
                create_state = self._open_shared_create.get(key)
                if create_state is not None:
                    if directory:
                        fail(errno.ENOTDIR, path)
                    with suppress(FileNotFoundError):
                        os.unlink(shared_host)
                    self._open_shared_create.pop(key, None)
                    return
                try:
                    host_st = os.lstat(shared_host)
                except FileNotFoundError as exc:
                    fail(errno.ENOENT, path)
                    raise AssertionError from exc
                if stat.S_ISDIR(host_st.st_mode):
                    if not directory:
                        fail(errno.EISDIR, path)
                    try:
                        if os.listdir(shared_host):
                            fail(errno.ENOTEMPTY, path)
                        os.rmdir(shared_host)
                    except OSError as exc:
                        fail(exc.errno or errno.EIO, path)
                    return
                if directory:
                    fail(errno.ENOTDIR, path)
                try:
                    os.unlink(shared_host)
                except OSError as exc:
                    fail(exc.errno or errno.EIO, path)
                return

            if stat.S_ISDIR(row["mode"]) != directory:
                fail(errno.ENOTDIR if directory else errno.EISDIR, path)
            if directory and self.children(key):
                fail(errno.ENOTEMPTY, path)

            if row.get("is_scratch"):
                host_p = self._scratch_host_path(key)
                if directory:
                    self._evict_exclusive_scratch_dir(key, include_descendants=True)
                    os.rmdir(host_p)
                    self._dir_links_by_path.pop(parent, None)
                else:
                    os.unlink(host_p)
                return

            # Clean up any empty scratch mirror dir if removing a Tier 1/2 directory.
            if directory:
                mirror = self._scratch_host_path(key)
                if mirror.is_dir() and not mirror.is_symlink():
                    _rmtree_force(mirror)

            if self._cmd is not None:
                entry = self._cmd_ensure_entry_for_path(key)
                old_ino = entry.inode
                has_open = self._has_open_handles(old_ino)
                if has_open:
                    # Keep detached open entry alive in `_cmd.inodes` until handle releases!
                    entry.path = None
                else:
                    entry.close_and_cleanup(delete_staging=True)
                    self._cmd.inodes.pop(old_ino, None)
                self._cmd_remove_or_tombstone(key, has_open_handles=has_open)
                if directory:
                    self._adjust_dir_links_cache(parent, -1)
                    self._evict_dir_caches(key)
                self._cmd.folded_ops += 1
                return

            if self._dirty:
                self._freeze_matching_paths(key)

            superseded_tier2 = False
            with self._mutation_tx(reload_policy=(key == REPO_POLICY_RELPATH)):
                db_row = self._db_node_by_path_or_none(key)
                if db_row is None:
                    fail(errno.ENOENT, path)
                    raise AssertionError
                inode = int(db_row["inode"])
                self._coalesce_created.pop(inode, None)
                self._recent_trunc_zero.pop(inode, None)
                self._kernel_cached_version.pop(inode, None)
                if int(db_row["tier"]) == int(Tier.ARTIFACT):
                    superseded_tier2 = True
                exists_at_basis = self._path_exists_at_basis(key)
                skip_tombstone = (not exists_at_basis) and int(db_row["tier"]) == int(Tier.ARTIFACT)
                vid: int | None = None
                if not skip_tombstone:
                    vid = self.store.create_version(
                        key,
                        Tier(int(db_row["tier"])),
                        0,
                        time.time_ns(),
                        previous=int(db_row["id"]),
                        author=self.session,
                    )
                if self._has_open_handles(inode):
                    self.db.execute("UPDATE nodes SET path=NULL, parent=NULL WHERE id=?", (inode,))
                    self._detached_inodes.add(inode)
                else:
                    self.db.execute("DELETE FROM nodes WHERE id=?", (inode,))
                if vid is not None:
                    self._record_change(key, vid, deleted=True)
                else:
                    self.db.execute(
                        "DELETE FROM changes WHERE session = ? AND path = ?",
                        (self.session, key),
                    )
                self._event("rmdir" if directory else "unlink", key, vid, pid)
                self._touch_parent_db(key)

            if superseded_tier2 and self.auto_gc:
                self._run_opportunistic_gc()

    def _collect_live_subtree_keys(self, root_key: str) -> list[str]:
        """Return sorted list of all live Tier 1/2 keys under `root_key` (including `root_key`)."""
        if self._cmd_is_new_dir(root_key) or (
            self._cmd is not None and root_key in self._cmd.entries and self._cmd.pre.get(root_key) is None
        ):
            db_keys: set[str] = set()
        else:
            prefix = root_key + "/"
            upper = root_key + "0"
            db_keys = {
                r[0]
                for r in self.db.execute(
                    "SELECT path FROM nodes WHERE session=? AND (path=? OR (path>=? AND path<?))",
                    (self.session, root_key, prefix, upper),
                )
            }

        if self._cmd is None:
            return sorted(db_keys, key=lambda x: (x.count("/"), x))

        live_keys: set[str] = set()
        for k in db_keys:
            entry = self._cmd.entries.get(k)
            if entry is None or entry.mode != 0:
                live_keys.add(k)

        root_entry = self._cmd.entries.get(root_key)
        if root_entry is not None and root_entry.mode != 0:
            live_keys.add(root_key)

        visited: set[str] = set(db_keys)
        visited.add(root_key)
        queue: deque[str] = deque(visited)
        while queue:
            cur = queue.popleft()
            for child in self._cmd.children_by_parent.get(cur, ()):
                child_entry = self._cmd.entries.get(child)
                if child_entry is None:
                    continue
                if child_entry.mode == 0:
                    live_keys.discard(child)
                else:
                    live_keys.add(child)
                if child not in visited:
                    visited.add(child)
                    queue.append(child)

        return sorted(live_keys, key=lambda x: (x.count("/"), x))

    def _copy_non_shared_file_to_host(self, key: str, row: dict[str, Any], dst_host: Path) -> None:
        """Copy a non-shared regular file (Tier 3 scratch, CPR `_cmd`, `_dirty`, or SQLite/CAS) to `dst_host`."""
        if row.get("is_scratch"):
            shutil.copyfile(self._scratch_host_path(key), dst_host)
            return
        if self._cmd is not None and key in self._cmd.entries:
            entry = self._cmd.entries[key]
            if entry.content_dirty:
                if entry.staging_fp is not None:
                    assert entry.staging_path is not None
                    entry.staging_fp.flush()
                    shutil.copyfile(entry.staging_path, dst_host)
                else:
                    dst_host.write_bytes(bytes(entry.buf or b""))
            elif entry.clean_source is not None:
                self.store.copy_version_to_file(entry.clean_source, dst_host, writable=True)
            else:
                dst_host.write_bytes(b"")
            return
        inode = int(row["inode"])
        dirty = self._dirty.get(inode)
        if dirty is not None:
            if dirty.staging_fp is not None:
                assert dirty.staging_path is not None
                dirty.staging_fp.flush()
                shutil.copyfile(dirty.staging_path, dst_host)
            else:
                dst_host.write_bytes(bytes(dirty.buf or b""))
            return
        db_r = self._db_node_by_path_or_none(key, sync=False)
        if db_r is None:
            fail(errno.ENOENT, key)
            raise AssertionError
        self.store.copy_version_to_file(db_r, dst_host, writable=True)

    def _copy_non_shared_tree_to_shared(self, src_dir_key: str, dst_host_dir: Path, pid: int) -> None:
        """Recursively copy a non-shared directory tree into `dst_host_dir` and unlink the source subtree."""
        for child_name in self.children(src_dir_key):
            c_key = child_path(src_dir_key, child_name)
            c_row = self._lookup_node(c_key, sync=False)
            c_dst = dst_host_dir / child_name
            if stat.S_ISDIR(c_row["mode"]):
                c_dst.mkdir(mode=stat.S_IMODE(c_row["mode"]) or 0o755, exist_ok=True)
                self._chmod_new_shared_dir(c_dst, c_row["mode"])
                self._copy_non_shared_tree_to_shared(c_key, c_dst, pid)
                self.unlink(c_key, pid, directory=True)
            elif stat.S_ISLNK(c_row["mode"]):
                target = self.readlink(c_key)
                _unlink_force(c_dst)
                os.symlink(target, c_dst)
                self.unlink(c_key, pid, directory=False)
            else:
                tmp_path = dst_host_dir / f".pf-shared-tmp.{uuid.uuid4().hex[:12]}"
                try:
                    self._copy_non_shared_file_to_host(c_key, c_row, tmp_path)
                    self._chmod_new_shared_file(tmp_path, c_row["mode"])
                    os.replace(tmp_path, c_dst)
                except BaseException:
                    _unlink_force(tmp_path)
                    raise
                self.unlink(c_key, pid, directory=False)

    def _copy_shared_tree_to_view(self, src_host_dir: Path, dst_dir_key: str, pid: int) -> None:
        """Recursively copy a host `[shared]` directory tree into normal non-shared FUSE space."""
        with os.scandir(src_host_dir) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            if entry.name.startswith(".pf-shared-tmp."):
                continue
            st = entry.stat(follow_symlinks=False)
            c_dst = child_path(dst_dir_key, entry.name)
            if stat.S_ISDIR(st.st_mode):
                self.create(c_dst, stat.S_IFDIR | stat.S_IMODE(st.st_mode), pid)
                self._copy_shared_tree_to_view(Path(entry.path), c_dst, pid)
            elif stat.S_ISLNK(st.st_mode):
                target = os.readlink(entry.path)
                self.create(c_dst, stat.S_IFLNK | 0o777, pid, os.fsencode(target))
            elif stat.S_ISREG(st.st_mode):
                data_bytes = Path(entry.path).read_bytes()
                fh = self.create(c_dst, stat.S_IFREG | stat.S_IMODE(st.st_mode), pid, data_bytes)
                self.release(fh, pid)

    def rename(self, old: str, new: str, pid: int, *, noreplace: bool = False) -> None:
        with self._lock:
            old_key = _fast_path_key(old)
            new_key = _fast_path_key(new)
            self._evict_exclusive_scratch_dir(old_key, include_descendants=True)
            self._evict_exclusive_scratch_dir(new_key, include_descendants=True)
            old_parent = self._verify_parent_dir_exists(old_key)
            new_parent = self._verify_parent_dir_exists(new_key)

            src_row = self._lookup_node(old_key, sync=False)
            if old_key == new_key:
                if noreplace:
                    fail(errno.EEXIST, new)
                return
            if new_key.startswith(old_key + "/"):
                fail(errno.EINVAL, new)

            src_is_shared = bool(src_row.get("is_shared"))
            src_eff_mode = (
                int(src_row["host_mode"])
                if (src_is_shared and not src_row.get("is_shared_create"))
                else int(src_row["mode"])
            )

            dst_row = self._lookup_node_or_none(new_key, sync=False)
            if dst_row is not None:
                if noreplace:
                    fail(errno.EEXIST, new)
                dst_eff_mode = (
                    int(dst_row["host_mode"])
                    if (dst_row.get("is_shared") and not dst_row.get("is_shared_create"))
                    else int(dst_row["mode"])
                )
                if stat.S_ISDIR(src_eff_mode) != stat.S_ISDIR(dst_eff_mode):
                    fail(errno.ENOTDIR if stat.S_ISDIR(src_eff_mode) else errno.EISDIR, new)
                if stat.S_ISDIR(dst_eff_mode):
                    if dst_row.get("is_shared"):
                        if os.listdir(self.store.shared_file_path(new_key)):
                            fail(errno.ENOTEMPTY, new)
                    elif self.children(new_key):
                        fail(errno.ENOTEMPTY, new)

            dst_is_shared = self._is_shared_path(new_key, mode=src_eff_mode)

            # Quadrant 1: shared -> shared
            if src_is_shared and dst_is_shared:
                shared_src = self.store.shared_file_path(old_key)
                shared_dst = self.store.shared_file_path(new_key)
                self._ensure_shared_parent_dirs(shared_dst)
                if dst_row is not None and not dst_row.get("is_shared"):
                    self.unlink(new_key, pid, directory=stat.S_ISDIR(dst_row["mode"]))
                create_state = self._open_shared_create.get(old_key)
                if create_state is not None:
                    with suppress(OSError):
                        os.fsync(create_state.os_fd)
                os.replace(shared_src, shared_dst)
                self._open_shared_create.pop(new_key, None)
                if create_state is not None:
                    self._open_shared_create.pop(old_key, None)
                    create_state.key = new_key
                    create_state.host_path = shared_dst
                    self._open_shared_create[new_key] = create_state
                    for h in self._handles.values():
                        if h.is_shared_create and h.inode == create_state.ino:
                            h.shared_key = new_key
                return

            # Quadrant 2: shared -> non_shared
            if src_is_shared and not dst_is_shared:
                shared_src = self.store.shared_file_path(old_key)
                create_state = self._open_shared_create.get(old_key)
                if create_state is not None:
                    with suppress(OSError):
                        os.fsync(create_state.os_fd)
                if stat.S_ISDIR(src_eff_mode):
                    if dst_row is not None:
                        self.unlink(new_key, pid, directory=True)
                    self.create(new_key, stat.S_IFDIR | stat.S_IMODE(src_eff_mode), pid)
                    self._copy_shared_tree_to_view(shared_src, new_key, pid)
                    _rmtree_force(shared_src)
                    return
                if dst_row is not None:
                    self.unlink(new_key, pid, directory=False)
                if stat.S_ISLNK(src_eff_mode):
                    target = os.readlink(shared_src)
                    self.create(new_key, stat.S_IFLNK | 0o777, pid, os.fsencode(target))
                else:
                    data_bytes = shared_src.read_bytes()
                    fh = self.create(new_key, stat.S_IFREG | stat.S_IMODE(src_eff_mode), pid, data_bytes)
                    self.release(fh, pid)
                self._open_shared_create.pop(old_key, None)
                _unlink_force(shared_src)
                return

            # Quadrant 3: non_shared -> shared (atomic temp file replace into `shared_dir`)
            if not src_is_shared and dst_is_shared:
                shared_dst = self.store.shared_file_path(new_key)
                self._ensure_shared_parent_dirs(shared_dst)
                if stat.S_ISDIR(src_eff_mode):
                    if dst_row is not None and not dst_row.get("is_shared"):
                        self.unlink(new_key, pid, directory=True)
                    shared_dst.mkdir(mode=stat.S_IMODE(src_eff_mode) or 0o755, exist_ok=True)
                    self._chmod_new_shared_dir(shared_dst, src_eff_mode)
                    self._copy_non_shared_tree_to_shared(old_key, shared_dst, pid)
                    self.unlink(old_key, pid, directory=True)
                    self._dir_links_by_path.pop(old_parent, None)
                    self._evict_dir_caches(old_key, include_descendants=True)
                    return
                if dst_row is not None and not dst_row.get("is_shared"):
                    self.unlink(new_key, pid, directory=False)
                tmp_path = shared_dst.parent / f".pf-shared-tmp.{uuid.uuid4().hex[:12]}"
                try:
                    if stat.S_ISLNK(src_eff_mode):
                        target = self.readlink(old_key)
                        os.symlink(target, tmp_path)
                    else:
                        self._copy_non_shared_file_to_host(old_key, src_row, tmp_path)
                        self._chmod_new_shared_file(tmp_path, src_eff_mode)
                    os.replace(tmp_path, shared_dst)
                except BaseException:
                    _unlink_force(tmp_path)
                    raise
                self._open_shared_create.pop(new_key, None)
                self.unlink(old_key, pid, directory=False)
                return

            # Quadrant 4: non_shared -> non_shared
            src_is_scratch = bool(src_row.get("is_scratch"))
            dst_is_scratch = self._is_scratch_path(new_key, mode=src_row["mode"])

            # Case 1: Scratch -> Scratch (zero SQLite!)
            if src_is_scratch and dst_is_scratch:
                self._evict_exclusive_scratch_dir(old_key, include_descendants=True)
                self._evict_exclusive_scratch_dir(new_key, include_descendants=True)
                src_host = self._scratch_host_path(old_key)
                dst_host = self._scratch_host_path(new_key)
                _ensure_parent_dirs(dst_host)
                if dst_row is not None and not dst_row.get("is_scratch"):
                    self.unlink(new_key, pid, directory=stat.S_ISDIR(dst_row["mode"]))
                os.replace(src_host, dst_host)
                if stat.S_ISDIR(src_row["mode"]):
                    self._dir_links_by_path.pop(old_parent, None)
                    self._dir_links_by_path.pop(new_parent, None)
                    self._evict_dir_caches(old_key, include_descendants=True)
                    self._evict_dir_caches(new_key, include_descendants=True)
                return

            # Case 2: Scratch -> Tier 1/2 (promote scratch file into tracked/CPR space)
            if src_is_scratch and not dst_is_scratch:
                self._evict_exclusive_scratch_dir(old_key, include_descendants=True)
                self._evict_exclusive_scratch_dir(new_key, include_descendants=True)
                src_host = self._scratch_host_path(old_key)
                if stat.S_ISDIR(src_row["mode"]):
                    if dst_row is not None:
                        self.unlink(new_key, pid, directory=True)
                    self.create(new_key, src_row["mode"], pid)
                    for child in sorted(os.listdir(src_host)):
                        self.rename(child_path(old_key, child), child_path(new_key, child), pid)
                    _rmtree_force(src_host)
                    self._dir_links_by_path.pop(old_parent, None)
                    self._evict_dir_caches(old_key, include_descendants=True)
                    self._evict_dir_caches(new_key, include_descendants=True)
                    return
                if dst_row is not None:
                    self.unlink(new_key, pid, directory=False)
                if stat.S_ISLNK(src_row["mode"]):
                    target = os.readlink(src_host)
                    self.create(new_key, stat.S_IFLNK | 0o777, pid, os.fsencode(target))
                    _unlink_force(src_host)
                    return
                # Regular file: move/copy via create + write/stage
                data_bytes = src_host.read_bytes()
                fh = self.create(new_key, src_row["mode"], pid, data_bytes)
                self.release(fh, pid)
                _unlink_force(src_host)
                return

            # Case 3: Tier 1/2 -> Scratch (demote to host scratch and remove Tier 1/2 source)
            if not src_is_scratch and dst_is_scratch:
                self._evict_exclusive_scratch_dir(old_key, include_descendants=True)
                self._evict_exclusive_scratch_dir(new_key, include_descendants=True)
                dst_host = self._scratch_host_path(new_key)
                _ensure_parent_dirs(dst_host)
                if stat.S_ISDIR(src_row["mode"]):
                    if dst_row is not None and not dst_row.get("is_scratch"):
                        self.unlink(new_key, pid, directory=True)
                    dst_host.mkdir(mode=stat.S_IMODE(src_row["mode"]) or 0o755, exist_ok=True)
                    self._dir_links_by_path.pop(new_parent, None)
                    for child in self.children(old_key):
                        self.rename(child_path(old_key, child), child_path(new_key, child), pid)
                    self.unlink(old_key, pid, directory=True)
                    self._dir_links_by_path.pop(old_parent, None)
                    self._evict_dir_caches(old_key, include_descendants=True)
                    self._evict_dir_caches(new_key, include_descendants=True)
                    return
                if dst_row is not None and not dst_row.get("is_scratch"):
                    self.unlink(new_key, pid, directory=False)
                if stat.S_ISLNK(src_row["mode"]):
                    target = self.readlink(old_key)
                    _unlink_force(dst_host)
                    os.symlink(target, dst_host)
                else:
                    if self._cmd is not None and old_key in self._cmd.entries:
                        dst_host.write_bytes(self._cmd_entry_bytes(self._cmd.entries[old_key]))
                    else:
                        if self._dirty:
                            self._freeze_matching_paths(old_key)
                        db_r = self._db_node_by_path_or_none(old_key)
                        assert db_r is not None
                        self.store.copy_version_to_file(db_r, dst_host, writable=True)
                    os.chmod(dst_host, stat.S_IMODE(src_row["mode"]) or 0o644)
                self.unlink(old_key, pid, directory=False)
                return

            # Case 4: Tier 1/2 -> Tier 1/2
            if self._cmd is not None:
                # Fold entire rename in CPR command overlay!
                subtree_keys = self._collect_live_subtree_keys(old_key)
                moved: list[tuple[str, str, _CmdEntry]] = []
                for src_k in subtree_keys:
                    entry = self._cmd_ensure_entry_for_path(src_k)
                    dst_k = new_key + src_k[len(old_key) :]
                    if stat.S_ISLNK(entry.mode) and self.strict_symlinks:
                        target = (
                            os.fsdecode(entry.symlink_target)
                            if entry.symlink_target is not None
                            else os.fsdecode(self.store.read_version_bytes(int(entry.clean_source["id"])))  # type: ignore[index]
                        )
                        check_relative_symlink(dst_k, target)
                    moved.append((src_k, dst_k, entry))

                # Handle victim at destination (if any).
                if dst_row is not None:
                    if dst_row.get("is_scratch"):
                        _rmtree_force(self._scratch_host_path(new_key))
                    else:
                        victim = self._cmd_ensure_entry_for_path(new_key)
                        v_ino = victim.inode
                        if self._has_open_handles(v_ino):
                            victim.path = None
                        else:
                            victim.close_and_cleanup(delete_staging=True)
                            self._cmd.inodes.pop(v_ino, None)

                rename_ts_ns = time.time_ns()
                for src_k, dst_k, entry in moved:
                    self._cmd_capture_pre(dst_k)
                    self._cmd_remove_or_tombstone(src_k, has_open_handles=False, ts_ns=rename_ts_ns)
                    entry.path = dst_k
                    entry.write_ts_ns = rename_ts_ns
                    self._cmd_set_entry(dst_k, entry)

                if stat.S_ISDIR(src_row["mode"]):
                    self._adjust_dir_links_cache(old_parent, -1)
                    if dst_row is None:
                        self._adjust_dir_links_cache(new_parent, +1)
                    elif dst_row.get("is_scratch"):
                        self._dir_links_by_path.pop(new_parent, None)
                    self._evict_dir_caches(old_key, include_descendants=True)
                    self._evict_dir_caches(new_key, include_descendants=True)

                self._cmd.folded_ops += 1
                return

            # Outside command window: atomic SQLite rename (folding regular replacement cleanly).
            if self._dirty:
                self._freeze_matching_paths(old_key, new_key)

            superseded_tier2 = False
            reload_pol = old_key == REPO_POLICY_RELPATH or new_key == REPO_POLICY_RELPATH
            with self.store.cas_ingest_guard(), self._mutation_tx(reload_policy=reload_pol):
                subtree_keys = self._collect_live_subtree_keys(old_key)
                items: list[tuple[str, str, dict[str, Any]]] = []
                for src_k in subtree_keys:
                    item = self._db_node_by_path_or_none(src_k)
                    if item is None:
                        continue
                    dst_k = new_key + src_k[len(old_key) :]
                    if stat.S_ISLNK(int(item["mode"])) and self.strict_symlinks:
                        check_relative_symlink(dst_k, os.fsdecode(self.store.read_version_bytes(int(item["id"]))))
                    items.append((src_k, dst_k, item))

                victim_db = self._db_node_by_path_or_none(new_key)
                if victim_db is not None:
                    v_ino = int(victim_db["inode"])
                    self._coalesce_created.pop(v_ino, None)
                    self._recent_trunc_zero.pop(v_ino, None)
                    self._kernel_cached_version.pop(v_ino, None)
                    if int(victim_db["tier"]) == int(Tier.ARTIFACT):
                        superseded_tier2 = True
                    if self._has_open_handles(v_ino):
                        self.db.execute("UPDATE nodes SET path=NULL, parent=NULL WHERE id=?", (v_ino,))
                        self._detached_inodes.add(v_ino)
                    else:
                        self.db.execute("DELETE FROM nodes WHERE id=?", (v_ino,))

                for src_k, dst_k, item in items:
                    ino = int(item["inode"])
                    self._coalesce_created.pop(ino, None)
                    self._recent_trunc_zero.pop(ino, None)
                    self._kernel_cached_version.pop(ino, None)

                    src_tier = Tier(int(item["tier"]))
                    sha = item["sha256"]
                    sz = int(item["size"])
                    mode = int(item["mode"])
                    dst_tier = src_tier

                    if stat.S_ISREG(mode):
                        dec = self._policy.classify_path(dst_k, mode=mode)
                        if dec.tier == Tier.ARTIFACT and src_tier == Tier.SOURCE:
                            stg = self._alloc_staging_path("ren-t2")
                            try:
                                self.store.copy_version_to_file(item, stg, writable=True)
                                put = self.store.ingest_tier2_file(stg, prefer_reflink=self.prefer_reflink)
                                sha, sz = put.sha256, put.size
                                dst_tier = Tier.ARTIFACT
                            finally:
                                _unlink_force(stg)
                        elif dec.tier == Tier.SOURCE and not dec.needs_content_check and src_tier == Tier.ARTIFACT:
                            raw = self.store.read_version_bytes(int(item["id"]))
                            sha, sz = self.store.ingest_tier1(raw)
                            dst_tier = Tier.SOURCE
                            superseded_tier2 = True

                    # Tombstone old path.
                    tomb_vid = self.store.create_version(
                        src_k,
                        src_tier,
                        0,
                        time.time_ns(),
                        previous=int(item["id"]),
                        author=self.session,
                    )
                    self._record_change(src_k, tomb_vid, deleted=True)
                    self._event("rename_from", src_k, tomb_vid, pid)

                    # New version at destination (chaining `previous` to victim if regular file replacement!).
                    prev_dst_id = (
                        int(victim_db["id"])
                        if (src_k == old_key and victim_db is not None and stat.S_ISREG(mode))
                        else int(item["id"])
                    )
                    new_vid = self.store.create_version(
                        dst_k,
                        dst_tier,
                        mode,
                        int(item["mtime_ns"]),
                        sha256=sha,
                        size=sz,
                        previous=prev_dst_id,
                        author=self.session,
                    )
                    self.db.execute(
                        "UPDATE nodes SET path=?, parent=?, version=? WHERE id=?",
                        (dst_k, parent_path(dst_k), new_vid, ino),
                    )
                    self._record_change(dst_k, new_vid)
                    self._event("rename_to", dst_k, new_vid, pid)

                self._touch_parent_db(old_key)
                self._touch_parent_db(new_key)

            if superseded_tier2 and self.auto_gc:
                self._run_opportunistic_gc()

    def link(self, target: str, source: str, pid: int) -> None:
        """Create a hard link `target -> source` (POSIX `link(2)`).

        - Shared -> Shared and Scratch -> Scratch delegate directly to host `os.link()`.
        - Tier 1/2 (and cross-tier) links create a copy-on-link entry at `target`
          preserving exact bytes/symlink target, file mode, and `mtime_ns`, reusing
          content-addressed blobs/CAS (or CPR `clean_source`) without redundant hashing.
        """
        with self._lock:
            src_key = path_key(source)
            dst_key = path_key(target)
            self._verify_parent_dir_exists(src_key)
            self._verify_parent_dir_exists(dst_key)

            src_row = self._lookup_node(src_key, sync=False)
            src_is_shared = bool(src_row.get("is_shared"))
            src_eff_mode = (
                int(src_row["host_mode"])
                if (src_is_shared and not src_row.get("is_shared_create"))
                else int(src_row["mode"])
            )
            if stat.S_ISDIR(src_eff_mode):
                fail(errno.EPERM, source)

            if self._lookup_node_or_none(dst_key, sync=False) is not None:
                fail(errno.EEXIST, target)

            dst_is_shared = self._is_shared_path(dst_key, mode=src_eff_mode)

            # Quadrant 1: shared -> shared (real host hard link)
            if src_is_shared and dst_is_shared:
                shared_src = self.store.shared_file_path(src_key)
                shared_dst = self.store.shared_file_path(dst_key)
                create_state = self._open_shared_create.get(src_key)
                if create_state is not None:
                    with suppress(OSError):
                        os.fsync(create_state.os_fd)
                self._ensure_shared_parent_dirs(shared_dst)
                try:
                    os.link(shared_src, shared_dst, follow_symlinks=False)
                except OSError as exc:
                    fail(exc.errno or errno.EIO, target)
                return

            # Quadrant 2: shared -> non_shared (isolated copy into target tier)
            if src_is_shared and not dst_is_shared:
                shared_src = self.store.shared_file_path(src_key)
                create_state = self._open_shared_create.get(src_key)
                if create_state is not None:
                    with suppress(OSError):
                        os.fsync(create_state.os_fd)
                st = os.lstat(shared_src)
                if stat.S_ISLNK(src_eff_mode):
                    link_target = os.readlink(shared_src)
                    self.create(dst_key, stat.S_IFLNK | 0o777, pid, os.fsencode(link_target))
                else:
                    data_bytes = shared_src.read_bytes()
                    fh = self.create(dst_key, stat.S_IFREG | stat.S_IMODE(src_eff_mode), pid, data_bytes)
                    self.release(fh, pid)
                    self.metadata(dst_key, pid, mtime=int(st.st_mtime_ns))
                return

            # Quadrant 3: non_shared -> shared (atomic exclusive link into `shared_dir`)
            if not src_is_shared and dst_is_shared:
                shared_dst = self.store.shared_file_path(dst_key)
                self._ensure_shared_parent_dirs(shared_dst)
                tmp_path = shared_dst.parent / f".pf-shared-tmp.{uuid.uuid4().hex[:12]}"
                try:
                    if stat.S_ISLNK(src_eff_mode):
                        os.symlink(self.readlink(src_key), tmp_path)
                    else:
                        self._copy_non_shared_file_to_host(src_key, src_row, tmp_path)
                        self._chmod_new_shared_file(tmp_path, src_eff_mode)
                        src_mtime = int(src_row["mtime_ns"])
                        with suppress(OSError):
                            os.utime(tmp_path, ns=(src_mtime, src_mtime))
                    try:
                        os.link(tmp_path, shared_dst, follow_symlinks=False)
                    except OSError as exc:
                        fail(exc.errno or errno.EIO, target)
                finally:
                    _unlink_force(tmp_path)
                return

            # Quadrant 4: non_shared -> non_shared
            src_is_scratch = bool(src_row.get("is_scratch"))
            dst_is_scratch = self._is_scratch_path(dst_key, mode=src_eff_mode)

            # Case 1: Scratch -> Scratch (real host hard link, zero SQLite!)
            if src_is_scratch and dst_is_scratch:
                src_host = self._scratch_host_path(src_key)
                dst_host = self._scratch_host_path(dst_key)
                _ensure_parent_dirs(dst_host)
                try:
                    os.link(src_host, dst_host, follow_symlinks=False)
                except OSError as exc:
                    fail(exc.errno or errno.EIO, target)
                return

            # Case 2: Scratch -> Tier 1/2
            if src_is_scratch and not dst_is_scratch:
                src_host = self._scratch_host_path(src_key)
                st = os.lstat(src_host)
                if stat.S_ISLNK(src_eff_mode):
                    self.create(dst_key, stat.S_IFLNK | 0o777, pid, os.fsencode(os.readlink(src_host)))
                else:
                    fh = self.create(dst_key, stat.S_IFREG | stat.S_IMODE(src_eff_mode), pid, src_host.read_bytes())
                    self.release(fh, pid)
                    self.metadata(dst_key, pid, mtime=int(st.st_mtime_ns))
                return

            # Case 3: Tier 1/2 -> Scratch
            if not src_is_scratch and dst_is_scratch:
                dst_host = self._scratch_host_path(dst_key)
                _ensure_parent_dirs(dst_host)
                if stat.S_ISLNK(src_eff_mode):
                    os.symlink(self.readlink(src_key), dst_host)
                else:
                    self._copy_non_shared_file_to_host(src_key, src_row, dst_host)
                    os.chmod(dst_host, stat.S_IMODE(src_eff_mode) or 0o644)
                    src_mtime = int(src_row["mtime_ns"])
                    with suppress(OSError):
                        os.utime(dst_host, ns=(src_mtime, src_mtime))
                return

            # Case 4: Tier 1/2 -> Tier 1/2
            if self._cmd is not None:
                src_entry = self._cmd_ensure_entry_for_path(src_key)
                if stat.S_ISLNK(src_entry.mode):
                    raw_target = (
                        bytes(src_entry.symlink_target)
                        if src_entry.symlink_target is not None
                        else self.store.read_version_bytes(int(src_entry.clean_source["id"]))  # type: ignore[index]
                    )
                    if self.strict_symlinks:
                        check_relative_symlink(dst_key, os.fsdecode(raw_target))
                    self._cmd_capture_pre(dst_key)
                    self._cmd.folded_ops += 1
                    ino = self._cmd_alloc_inode()
                    dst_entry = _CmdEntry(
                        inode=ino,
                        path=dst_key,
                        mode=src_entry.mode,
                        mtime_ns=src_entry.mtime_ns,
                        size=len(raw_target),
                        symlink_target=raw_target,
                        content_dirty=False,
                        write_ts_ns=time.time_ns(),
                    )
                    self._cmd_set_entry(dst_key, dst_entry)
                    return

                self._cmd_capture_pre(dst_key)
                self._cmd.folded_ops += 1
                ino = self._cmd_alloc_inode()
                now_ns = time.time_ns()
                if not src_entry.content_dirty and src_entry.clean_source is not None:
                    dst_entry = _CmdEntry(
                        inode=ino,
                        path=dst_key,
                        mode=src_entry.mode,
                        mtime_ns=src_entry.mtime_ns,
                        size=src_entry.size,
                        clean_source=dict(src_entry.clean_source),
                        content_dirty=False,
                        write_ts_ns=now_ns,
                    )
                else:
                    dst_entry = _CmdEntry(
                        inode=ino,
                        path=dst_key,
                        mode=src_entry.mode,
                        mtime_ns=src_entry.mtime_ns,
                        size=src_entry.size,
                        content_dirty=True,
                        write_ts_ns=now_ns,
                    )
                    if src_entry.staging_fp is not None:
                        assert src_entry.staging_path is not None
                        src_entry.staging_fp.flush()
                        stg = self._alloc_staging_path(f"cmd-{ino}")
                        shutil.copyfile(src_entry.staging_path, stg)
                        dst_entry.staging_path = stg
                        dst_entry.staging_fp = stg.open("r+b")
                    else:
                        dst_entry.buf = bytearray(src_entry.buf or b"")
                self._cmd_set_entry(dst_key, dst_entry)
                return

            # Outside CPR command window: commit directly reusing content-addressed storage.
            if self._dirty:
                self._freeze_matching_paths(src_key)
            db_r = self._db_node_by_path_or_none(src_key)
            if db_r is None:
                fail(errno.ENOENT, source)
                raise AssertionError
            mode = int(db_r["mode"])
            mtime_ns = int(db_r["mtime_ns"])
            src_tier = Tier(int(db_r["tier"]))
            sha = db_r["sha256"]
            sz = int(db_r["size"])

            if stat.S_ISLNK(mode):
                raw_target = self.store.read_version_bytes(int(db_r["id"]))
                if self.strict_symlinks:
                    check_relative_symlink(dst_key, os.fsdecode(raw_target))
                with self._mutation_tx(reload_policy=(dst_key == REPO_POLICY_RELPATH)):
                    vid = self.store.create_version(
                        dst_key, Tier.SOURCE, mode, mtime_ns, sha256=sha, size=sz, author=self.session
                    )
                    self.db.execute(
                        "INSERT INTO nodes(session, path, parent, version) VALUES(?, ?, ?, ?)",
                        (self.session, dst_key, parent_path(dst_key), vid),
                    )
                    self._record_change(dst_key, vid)
                    self._event("create", dst_key, vid, pid)
                    self._touch_parent_db(dst_key)
                return

            with self.store.cas_ingest_guard():
                dst_sha = sha
                dst_sz = sz
                if src_tier == Tier.SOURCE:
                    raw = self.store.read_version_bytes(int(db_r["id"]))
                    dec = self._policy.classify_content(dst_key, raw, mode=mode)
                    dst_tier = Tier.ARTIFACT if dec.tier == Tier.SCRATCH else dec.tier
                    if dst_tier == Tier.ARTIFACT:
                        if raw:
                            stg = self._alloc_staging_path("link-t2")
                            try:
                                stg.write_bytes(raw)
                                put = self.store.ingest_tier2_file(stg, prefer_reflink=self.prefer_reflink)
                                dst_sha, dst_sz = put.sha256, put.size
                            finally:
                                _unlink_force(stg)
                        else:
                            dst_sha, dst_sz = digest_bytes(b""), 0
                else:
                    dec = self._policy.classify_path(dst_key, mode=mode)
                    if not dec.needs_content_check:
                        dst_tier = Tier.ARTIFACT if dec.tier == Tier.SCRATCH else dec.tier
                    elif sz > 0 and sha is not None and self.store.cas.object_path(sha).exists():
                        cdec = self._policy.classify_file(dst_key, self.store.cas.object_path(sha), mode=mode)
                        dst_tier = Tier.ARTIFACT if cdec.tier == Tier.SCRATCH else cdec.tier
                    else:
                        raw = self.store.read_version_bytes(int(db_r["id"]))
                        cdec = self._policy.classify_content(dst_key, raw, mode=mode)
                        dst_tier = Tier.ARTIFACT if cdec.tier == Tier.SCRATCH else cdec.tier
                    if dst_tier == Tier.SOURCE:
                        raw = self.store.read_version_bytes(int(db_r["id"]))
                        dst_sha, dst_sz = self.store.ingest_tier1(raw)

                with self._mutation_tx(reload_policy=(dst_key == REPO_POLICY_RELPATH)):
                    vid = self.store.create_version(
                        dst_key, dst_tier, mode, mtime_ns, sha256=dst_sha, size=dst_sz, author=self.session
                    )
                    self.db.execute(
                        "INSERT INTO nodes(session, path, parent, version) VALUES(?, ?, ?, ?)",
                        (self.session, dst_key, parent_path(dst_key), vid),
                    )
                    self._record_change(dst_key, vid)
                    self._event("create", dst_key, vid, pid)
                    self._touch_parent_db(dst_key)

    def flush(self, fh: int, pid: int = 0) -> None:
        with self._lock:
            handle = self._handles.get(fh)
            if handle is None:
                return
            if handle.is_scratch or handle.is_shared_create:
                return
            if self._cmd is not None:
                entry = self._cmd.inodes.get(handle.inode)
                if entry is not None and entry.staging_fp is not None:
                    entry.staging_fp.flush()
                return
            if handle.inode in self._dirty:
                self._freeze_inode(handle.inode, trigger_pid=pid)

    def release(self, fh: int, pid: int = 0) -> None:
        with self._lock:
            handle = self._handles.pop(fh, None)
            if handle is None:
                return
            if not handle.is_dir:
                self._decr_open_file_handle(handle.inode)
            if handle.is_shared_create:
                state = self._open_shared_create_by_ino.get(handle.inode)
                if state is None:
                    if handle.os_fd is not None:
                        with suppress(OSError):
                            os.close(handle.os_fd)
                    return
                state.refcnt -= 1
                if handle.os_fd is not None and handle.os_fd != state.os_fd:
                    with suppress(OSError):
                        os.close(handle.os_fd)
                if state.refcnt <= 0:
                    with suppress(OSError):
                        os.close(state.os_fd)
                    if self._open_shared_create.get(state.key) is state:
                        self._open_shared_create.pop(state.key, None)
                    self._open_shared_create_by_ino.pop(state.ino, None)
                return
            if handle.is_scratch:
                if handle.os_fd is not None:
                    with suppress(OSError):
                        os.close(handle.os_fd)
                return
            if self._cmd is not None:
                entry = self._cmd.inodes.get(handle.inode)
                if entry is not None:
                    if entry.staging_fp is not None:
                        entry.staging_fp.flush()
                    if entry.path is None and not self._has_open_handles(handle.inode):
                        entry.close_and_cleanup(delete_staging=True)
                        self._cmd.inodes.pop(handle.inode, None)
                return
            if handle.inode in self._dirty:
                self._freeze_inode(handle.inode, trigger_pid=pid)
            if (
                not handle.is_dir
                and not self._has_open_handles(handle.inode)
                and handle.inode in self._detached_inodes
            ):
                self._detached_inodes.discard(handle.inode)
                self._kernel_cached_version.pop(handle.inode, None)
                with self.store.transaction(invalidate_meta=False):
                    self.db.execute("DELETE FROM nodes WHERE id=? AND path IS NULL", (handle.inode,))

    def fsync(self, fh: int, pid: int = 0) -> None:
        with self._lock:
            handle = self._handles.get(fh)
            if handle is not None:
                if handle.is_scratch or handle.is_shared_create:
                    if handle.os_fd is not None:
                        os.fsync(handle.os_fd)
                    return
                if self._cmd is not None:
                    entry = self._cmd.inodes.get(handle.inode)
                    if entry is not None and entry.staging_fp is not None:
                        entry.staging_fp.flush()
                        os.fsync(entry.staging_fp.fileno())
                    return
                if handle.inode in self._dirty:
                    self._freeze_inode(handle.inode, trigger_pid=pid)
            self.store.sync()

    def destroy(self) -> None:
        with self._lock:
            if self._cmd is not None:
                self.end_command()
            for inode in list(self._dirty):
                self._freeze_inode(inode)
            closed_fds: set[int] = set()
            for handle in list(self._handles.values()):
                if (
                    (handle.is_scratch or handle.is_shared_create)
                    and handle.os_fd is not None
                    and handle.os_fd not in closed_fds
                ):
                    closed_fds.add(handle.os_fd)
                    with suppress(OSError):
                        os.close(handle.os_fd)
            for state in list(self._open_shared_create_by_ino.values()):
                if state.os_fd not in closed_fds:
                    closed_fds.add(state.os_fd)
                    with suppress(OSError):
                        os.close(state.os_fd)
            self._open_shared_create.clear()
            self._open_shared_create_by_ino.clear()
            self._clear_exclusive_scratch_dirs()
            self._handles.clear()
            self._open_file_handle_counts.clear()
            self._coalesce_created.clear()
            self._recent_trunc_zero.clear()
            self._kernel_cached_version.clear()
            if self._detached_inodes:
                with self.store.transaction(invalidate_meta=False):
                    for ino in list(self._detached_inodes):
                        self.db.execute("DELETE FROM nodes WHERE id=? AND path IS NULL", (ino,))
                self._detached_inodes.clear()
            self.store.sync(truncate=True)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "session": self.session,
                "in_command": self._cmd is not None,
                "active_command_id": self._cmd.command_id if self._cmd else None,
                "cmd_entries": len(self._cmd.entries) if self._cmd else 0,
                "open_handles": len(self._handles),
                "dirty_inodes": len(self._dirty),
                "cas_stats": self.store.cas.stats.to_dict(),
                "db_size_bytes": self.store.db_size_bytes(),
            }
