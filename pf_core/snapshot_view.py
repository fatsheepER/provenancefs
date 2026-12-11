"""Immutable publication snapshot view with an ephemeral writable COW overlay (libfuse3).

Supports `pf run --at-base <cmd>` without modifying, stashing, or touching the active
session's draft tree or `store.sqlite3`:
- Lower layer: immutable publication snapshot (Tier 1 from SQLite chunks + Tier 2 from
  host Btrfs CAS `cas/sha256/...`).
- Upper layer: ephemeral per-mount writable directory (mode `0700`); copy-on-write of
  Tier 2 lower files uses `CasStore.materialize()` (`FICLONE` O(1) Btrfs reflink!).
- Destroyed completely on unmount, leaving zero side effects in the store or session.
"""

from __future__ import annotations

import argparse
import errno
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import Tier
from .mount import ensure_private_mount_parent, resolve_allow_other, unmount_path
from .store import (
    Store,
    _rmtree_force,
    _unlink_force,
    basename_of,
    child_path,
    fail,
    parent_path,
    path_key,
)
from .view import compute_st_blocks

FUSE_CAP_ATOMIC_O_TRUNC = 1 << 3  # libfuse3 FUSE_CAP_ATOMIC_O_TRUNC


@dataclass(slots=True)
class _SnapEntry:
    inode: int
    mode: int
    size: int
    mtime_ns: int
    live_path: str | None
    tier: int = int(Tier.SOURCE)
    symlink_target: bytes | None = None
    upper_file: Path | None = None
    lower_sha256: str | None = None
    lower_version_id: int | None = None

    def clone_for_upper(self, live_path: str | None = None) -> _SnapEntry:
        return _SnapEntry(
            inode=self.inode,
            mode=self.mode,
            size=self.size,
            mtime_ns=self.mtime_ns,
            live_path=self.live_path if live_path is None else live_path,
            tier=self.tier,
            symlink_target=self.symlink_target,
            upper_file=self.upper_file,
            lower_sha256=self.lower_sha256,
            lower_version_id=self.lower_version_id,
        )


@dataclass(slots=True)
class _SnapHandle:
    fh: int
    inode: int
    writable: bool
    is_dir: bool = False


def _ancestors(key: str):
    cur = parent_path(key)
    while cur and cur != "/":
        yield cur
        cur = parent_path(cur)


class EphemeralSnapshotView:
    """Pure storage/FUSE view: immutable publication lower layer + ephemeral COW upper."""

    def __init__(
        self,
        store: Store,
        publication: int,
        *,
        upper_root: str | Path | None = None,
    ) -> None:
        if isinstance(publication, bool) or not isinstance(publication, int) or publication < 1:
            raise ValueError(f"invalid publication id: {publication!r}")
        self.store = store
        self.publication = int(publication)
        self._lower: dict[str, _SnapEntry] = {}
        self._lower_children: dict[str, set[str]] = {}
        self._upper: dict[str, _SnapEntry] = {}
        self._upper_children: dict[str, set[str]] = {}
        self._whiteouts: set[str] = set()
        self._opaque_dirs: set[str] = set()
        self._dir_links_cache: dict[str, int] = {}
        self._nodes_by_inode: dict[int, _SnapEntry] = {}
        self._handles: dict[int, _SnapHandle] = {}
        self._next_fh = 1
        self._next_inode = 1
        self._destroyed = False

        if upper_root is not None:
            Path(upper_root).mkdir(mode=0o700, parents=True, exist_ok=True)
        else:
            # Prefer placing upper_dir under store.state_dir so Btrfs FICLONE works on Tier 2 COW.
            snap_parent = store.state_dir / "snapshots-tmp"
            snap_parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            upper_root = snap_parent

        self.upper_dir = Path(tempfile.mkdtemp(prefix=f"pf-snap-p{self.publication}-", dir=upper_root))
        os.chmod(self.upper_dir, 0o700)
        try:
            self._load_lower()
        except BaseException:
            self.destroy()
            raise

    def __enter__(self) -> EphemeralSnapshotView:
        return self

    def __exit__(self, *exc: object) -> bool:
        self.destroy()
        return False

    def _alloc_inode(self) -> int:
        ino = self._next_inode
        self._next_inode += 1
        return ino

    def _alloc_upper_file(self, inode: int) -> Path:
        return self.upper_dir / f"f-{inode}-{uuid.uuid4().hex[:10]}"

    def _register_lower(self, key: str, entry: _SnapEntry) -> None:
        self._lower[key] = entry
        self._nodes_by_inode[entry.inode] = entry
        if key != "/":
            parent = parent_path(key)
            assert parent is not None
            self._lower_children.setdefault(parent, set()).add(basename_of(key))

    def _ensure_lower_ancestors(self, key: str, now_ns: int) -> None:
        missing: list[str] = []
        cur = parent_path(key)
        while cur and cur not in self._lower:
            missing.append(cur)
            cur = parent_path(cur)
        for anc in reversed(missing):
            self._register_lower(
                anc,
                _SnapEntry(
                    inode=self._alloc_inode(),
                    mode=stat.S_IFDIR | 0o755,
                    size=0,
                    mtime_ns=now_ns,
                    live_path=anc,
                ),
            )

    def _load_lower(self) -> None:
        rows = self.store.publication_snapshot(self.publication)
        now_ns = time.time_ns()
        root_row = next((r for r in rows if r["path"] == "/"), None)
        self._register_lower(
            "/",
            _SnapEntry(
                inode=self._alloc_inode(),
                mode=int(root_row["mode"]) if root_row else (stat.S_IFDIR | 0o755),
                size=0,
                mtime_ns=int(root_row["mtime_ns"]) if root_row else now_ns,
                live_path="/",
            ),
        )
        for row in rows:
            key = str(row["path"])
            if key == "/":
                continue
            self._ensure_lower_ancestors(key, now_ns)
            mode = int(row["mode"])
            self._register_lower(
                key,
                _SnapEntry(
                    inode=self._alloc_inode(),
                    mode=mode,
                    size=0 if stat.S_ISDIR(mode) else int(row["size"]),
                    mtime_ns=int(row["mtime_ns"]),
                    live_path=key,
                    tier=int(row["tier"]),
                    lower_sha256=row["sha256"],
                    lower_version_id=int(row["version_id"]),
                ),
            )

    def _put_upper(self, key: str, entry: _SnapEntry) -> None:
        entry.live_path = key
        self._upper[key] = entry
        self._nodes_by_inode[entry.inode] = entry
        self._whiteouts.discard(key)
        if key != "/":
            parent = parent_path(key)
            assert parent is not None
            self._upper_children.setdefault(parent, set()).add(basename_of(key))

    def _del_upper(self, key: str) -> None:
        self._upper.pop(key, None)
        if key != "/":
            parent = parent_path(key)
            assert parent is not None
            names = self._upper_children.get(parent)
            if names is not None:
                names.discard(basename_of(key))
                if not names:
                    self._upper_children.pop(parent, None)

    def _has_opaque_or_hidden_ancestor(self, key: str) -> bool:
        for anc in _ancestors(key):
            if anc in self._whiteouts or anc in self._opaque_dirs:
                return True
            u_anc = self._upper.get(anc)
            if u_anc is not None and not stat.S_ISDIR(u_anc.mode):
                return True
        return False

    def _discard_descendant_markers(self, key: str) -> None:
        if key not in self._lower:
            return
        prefix = "/" if key == "/" else f"{key}/"
        if self._opaque_dirs:
            for k in [p for p in self._opaque_dirs if p.startswith(prefix)]:
                self._opaque_dirs.discard(k)
        if self._whiteouts:
            for k in [p for p in self._whiteouts if p.startswith(prefix)]:
                self._whiteouts.discard(k)

    def _invalidate_dir_links(self, *keys: str | None, include_descendants: bool = False) -> None:
        if not self._dir_links_cache:
            return
        for key in keys:
            if key is None:
                continue
            self._dir_links_cache.pop(key, None)
            if include_descendants:
                if key == "/":
                    self._dir_links_cache.clear()
                    return
                prefix = f"{key}/"
                for k in [p for p in self._dir_links_cache if p.startswith(prefix)]:
                    self._dir_links_cache.pop(k, None)

    def _is_lower_hidden(self, key: str) -> bool:
        return key in self._whiteouts or self._has_opaque_or_hidden_ancestor(key)

    def _is_dir_lower_opaque(self, key: str) -> bool:
        return key in self._opaque_dirs or key in self._whiteouts or self._has_opaque_or_hidden_ancestor(key)

    def _lookup_or_none(self, key: str) -> _SnapEntry | None:
        for anc in _ancestors(key):
            u_anc = self._upper.get(anc)
            if u_anc is not None:
                if not stat.S_ISDIR(u_anc.mode):
                    return None
            else:
                if self._is_lower_hidden(anc):
                    return None
                l_anc = self._lower.get(anc)
                if l_anc is None or not stat.S_ISDIR(l_anc.mode):
                    return None
        upper = self._upper.get(key)
        if upper is not None:
            return upper
        if self._is_lower_hidden(key):
            return None
        return self._lower.get(key)

    def _lookup(self, path: str) -> _SnapEntry:
        key = path_key(path)
        entry = self._lookup_or_none(key)
        if entry is None:
            fail(errno.ENOENT, key)
            raise AssertionError
        return entry

    def _require_parent_dir(self, key: str) -> _SnapEntry:
        parent = parent_path(key)
        if parent is None:
            fail(errno.EINVAL, key)
            raise AssertionError
        p_entry = self._lookup_or_none(parent)
        if p_entry is None:
            fail(errno.ENOENT, key)
            raise AssertionError
        if not stat.S_ISDIR(p_entry.mode):
            fail(errno.ENOTDIR, key)
        return p_entry

    def _resolve_handle(self, fh: int) -> _SnapHandle:
        handle = self._handles.get(fh)
        if handle is None:
            fail(errno.EBADF, fh)
            raise AssertionError
        return handle

    def _has_open_handles(self, inode: int) -> bool:
        return any(h.inode == inode and not h.is_dir for h in self._handles.values())

    def _alloc_handle(self, inode: int, *, writable: bool, is_dir: bool = False) -> int:
        fh = self._next_fh
        self._next_fh += 1
        self._handles[fh] = _SnapHandle(fh=fh, inode=inode, writable=writable, is_dir=is_dir)
        return fh

    def _materialize_cow(self, entry: _SnapEntry, *, truncate_empty: bool = False) -> _SnapEntry:
        """Copy-up a lower entry into the ephemeral upper layer (FICLONE for Tier 2!)."""
        key = entry.live_path
        if key is not None and key in self._upper:
            target = self._upper[key]
        else:
            target = entry.clone_for_upper(live_path=key)
            if key is not None:
                self._put_upper(key, target)
            else:
                self._nodes_by_inode[target.inode] = target

        if not stat.S_ISREG(target.mode):
            return target

        if target.upper_file is None:
            up = self._alloc_upper_file(target.inode)
            if truncate_empty or target.size == 0 or target.lower_sha256 is None:
                up.write_bytes(b"")
                target.size = 0
            else:
                row_stub = {
                    "id": target.lower_version_id,
                    "path": target.live_path or "",
                    "tier": target.tier,
                    "mode": target.mode,
                    "sha256": target.lower_sha256,
                    "size": target.size,
                }
                self.store.copy_version_to_file(row_stub, up, writable=True)
            target.upper_file = up
        elif truncate_empty:
            with target.upper_file.open("wb"):
                pass
            target.size = 0

        target.mtime_ns = time.time_ns()
        return target

    def _entry_to_dict(self, entry: _SnapEntry) -> dict[str, Any]:
        return {
            "inode": entry.inode,
            "path": entry.live_path or "",
            "live_path": entry.live_path,
            "mode": entry.mode,
            "size": 0 if stat.S_ISDIR(entry.mode) else entry.size,
            "mtime_ns": entry.mtime_ns,
        }

    # ------------------------------------------------------------------
    # POSIX Operations
    # ------------------------------------------------------------------

    def node(self, path: str | None = None, fh: int | None = None) -> dict[str, Any]:
        if fh is not None:
            handle = self._resolve_handle(fh)
            entry = self._nodes_by_inode.get(handle.inode)
            if entry is None:
                fail(errno.EBADF, fh)
                raise AssertionError
            return self._entry_to_dict(entry)
        assert path is not None
        return self._entry_to_dict(self._lookup(path))

    def children(self, path: str) -> list[str]:
        key = path_key(path)
        entry = self._lookup(key)
        if not stat.S_ISDIR(entry.mode):
            fail(errno.ENOTDIR, path)
        names: set[str] = set()
        if not self._is_dir_lower_opaque(key):
            for name in self._lower_children.get(key, ()):
                c_key = child_path(key, name)
                if c_key not in self._whiteouts:
                    names.add(name)
        names.update(self._upper_children.get(key, ()))
        return sorted(names)

    def directory_links(self, path: str) -> int:
        key = path_key(path)
        cached = self._dir_links_cache.get(key)
        if cached is not None:
            return cached
        entry = self._lookup(key)
        if not stat.S_ISDIR(entry.mode):
            return 1
        subdirs = 0
        for name in self.children(key):
            c = self._lookup_or_none(child_path(key, name))
            if c is not None and stat.S_ISDIR(c.mode):
                subdirs += 1
        links = 2 + subdirs
        self._dir_links_cache[key] = links
        return links

    def opendir(self, path: str) -> int:
        entry = self._lookup(path)
        if not stat.S_ISDIR(entry.mode):
            fail(errno.ENOTDIR, path)
        return self._alloc_handle(entry.inode, writable=False, is_dir=True)

    def releasedir(self, fh: int | None) -> None:
        if fh is not None:
            self._handles.pop(fh, None)

    def create(self, path: str, mode: int) -> int:
        key = path_key(path)
        self._require_parent_dir(key)
        if self._lookup_or_none(key) is not None:
            fail(errno.EEXIST, path)
        ino = self._alloc_inode()
        up = self._alloc_upper_file(ino)
        up.write_bytes(b"")
        entry = _SnapEntry(
            inode=ino,
            mode=stat.S_IFREG | stat.S_IMODE(mode),
            size=0,
            mtime_ns=time.time_ns(),
            live_path=key,
            upper_file=up,
        )
        self._put_upper(key, entry)
        return self._alloc_handle(ino, writable=True)

    def open(self, path: str, flags: int) -> int:
        entry = self._lookup(path)
        if not stat.S_ISREG(entry.mode):
            fail(errno.EISDIR if stat.S_ISDIR(entry.mode) else errno.ELOOP, path)
        writable = bool((flags & os.O_ACCMODE) != os.O_RDONLY or (flags & (os.O_TRUNC | os.O_APPEND)))
        if flags & os.O_TRUNC:
            entry = self._materialize_cow(entry, truncate_empty=True)
        return self._alloc_handle(entry.inode, writable=writable)

    def read(self, fh: int, size: int, offset: int) -> bytes:
        handle = self._resolve_handle(fh)
        entry = self._nodes_by_inode.get(handle.inode)
        if entry is None:
            fail(errno.EBADF, fh)
            raise AssertionError
        if size <= 0 or offset >= entry.size:
            return b""
        if entry.upper_file is not None:
            with entry.upper_file.open("rb") as fp:
                fp.seek(offset)
                return fp.read(size)
        if entry.lower_sha256 is None:
            return b""
        row_stub = {
            "id": entry.lower_version_id,
            "path": entry.live_path or "",
            "tier": entry.tier,
            "mode": entry.mode,
            "sha256": entry.lower_sha256,
            "size": entry.size,
        }
        return self.store.read_version_range(row_stub, offset, size)

    def write(self, fh: int, data: bytes, offset: int) -> int:
        handle = self._resolve_handle(fh)
        entry = self._nodes_by_inode.get(handle.inode)
        if entry is None:
            fail(errno.EBADF, fh)
            raise AssertionError
        target = self._materialize_cow(entry, truncate_empty=False)
        assert target.upper_file is not None
        with target.upper_file.open("r+b") as fp:
            fp.seek(offset)
            fp.write(data)
            fp.seek(0, os.SEEK_END)
            target.size = fp.tell()
        target.mtime_ns = time.time_ns()
        return len(data)

    def truncate(self, path: str | None, length: int, fh: int | None = None) -> None:
        if fh is not None:
            handle = self._resolve_handle(fh)
            entry = self._nodes_by_inode.get(handle.inode)
            if entry is None:
                fail(errno.EBADF, fh)
                raise AssertionError
        else:
            assert path is not None
            entry = self._lookup(path)
        if not stat.S_ISREG(entry.mode):
            fail(errno.EISDIR, path or entry.live_path or "")
        target = self._materialize_cow(entry, truncate_empty=(length == 0))
        if length != 0:
            assert target.upper_file is not None
            with target.upper_file.open("r+b") as fp:
                fp.truncate(length)
            target.size = length
        target.mtime_ns = time.time_ns()

    def mkdir(self, path: str, mode: int) -> None:
        key = path_key(path)
        self._require_parent_dir(key)
        if self._lookup_or_none(key) is not None:
            fail(errno.EEXIST, path)
        entry = _SnapEntry(
            inode=self._alloc_inode(),
            mode=stat.S_IFDIR | (stat.S_IMODE(mode) or 0o755),
            size=0,
            mtime_ns=time.time_ns(),
            live_path=key,
        )
        if key in self._lower and not self._has_opaque_or_hidden_ancestor(key):
            self._opaque_dirs.add(key)
        self._put_upper(key, entry)
        self._invalidate_dir_links(parent_path(key))
        self._invalidate_dir_links(key, include_descendants=True)

    def symlink(self, target: str, source: str) -> None:
        key = path_key(target)
        self._require_parent_dir(key)
        if self._lookup_or_none(key) is not None:
            fail(errno.EEXIST, target)
        raw = os.fsencode(source)
        entry = _SnapEntry(
            inode=self._alloc_inode(),
            mode=stat.S_IFLNK | 0o777,
            size=len(raw),
            mtime_ns=time.time_ns(),
            live_path=key,
            symlink_target=raw,
        )
        self._put_upper(key, entry)

    def link(self, target: str, source: str) -> None:
        src_key = path_key(source)
        dst_key = path_key(target)
        self._require_parent_dir(src_key)
        self._require_parent_dir(dst_key)
        src = self._lookup(src_key)
        if stat.S_ISDIR(src.mode):
            fail(errno.EPERM, source)
        if self._lookup_or_none(dst_key) is not None:
            fail(errno.EEXIST, target)
        new_ino = self._alloc_inode()
        upper_copy: Path | None = None
        if src.upper_file is not None:
            upper_copy = self._alloc_upper_file(new_ino)
            shutil.copyfile(src.upper_file, upper_copy)
        entry = _SnapEntry(
            inode=new_ino,
            mode=src.mode,
            size=src.size,
            mtime_ns=src.mtime_ns,
            live_path=dst_key,
            tier=src.tier,
            symlink_target=src.symlink_target,
            upper_file=upper_copy,
            lower_sha256=src.lower_sha256,
            lower_version_id=src.lower_version_id,
        )
        self._put_upper(dst_key, entry)

    def readlink(self, path: str) -> str:
        entry = self._lookup(path)
        if not stat.S_ISLNK(entry.mode):
            fail(errno.EINVAL, path)
        if entry.symlink_target is not None:
            return os.fsdecode(entry.symlink_target)
        assert entry.lower_version_id is not None
        return os.fsdecode(self.store.read_version_bytes(entry.lower_version_id))

    def metadata(
        self,
        path: str | None,
        *,
        permissions: int | None = None,
        mtime: int | None = None,
        fh: int | None = None,
    ) -> None:
        if fh is not None:
            handle = self._resolve_handle(fh)
            entry = self._nodes_by_inode.get(handle.inode)
            if entry is None:
                fail(errno.EBADF, fh)
                raise AssertionError
        else:
            assert path is not None
            entry = self._lookup(path)
        target = self._materialize_cow(entry) if stat.S_ISREG(entry.mode) else entry.clone_for_upper()
        if target.live_path is not None:
            self._put_upper(target.live_path, target)
        if permissions is not None:
            target.mode = stat.S_IFMT(target.mode) | stat.S_IMODE(permissions)
        if mtime is not None:
            target.mtime_ns = mtime

    def unlink(self, path: str) -> None:
        key = path_key(path)
        self._require_parent_dir(key)
        entry = self._lookup(key)
        if stat.S_ISDIR(entry.mode):
            fail(errno.EISDIR, path)
        self._del_upper(key)
        if key in self._lower and not self._has_opaque_or_hidden_ancestor(key):
            self._whiteouts.add(key)
        if self._has_open_handles(entry.inode):
            detached = entry.clone_for_upper(live_path=None)
            self._nodes_by_inode[detached.inode] = detached
        else:
            if entry.upper_file is not None:
                _unlink_force(entry.upper_file)
            self._nodes_by_inode.pop(entry.inode, None)

    def rmdir(self, path: str) -> None:
        key = path_key(path)
        self._require_parent_dir(key)
        entry = self._lookup(key)
        if not stat.S_ISDIR(entry.mode):
            fail(errno.ENOTDIR, path)
        if self.children(key):
            fail(errno.ENOTEMPTY, path)
        self._del_upper(key)
        self._opaque_dirs.discard(key)
        self._discard_descendant_markers(key)
        if key in self._lower and not self._has_opaque_or_hidden_ancestor(key):
            self._whiteouts.add(key)
        self._nodes_by_inode.pop(entry.inode, None)
        self._invalidate_dir_links(parent_path(key))
        self._invalidate_dir_links(key, include_descendants=True)

    def rename(self, old: str, new: str, *, noreplace: bool = False) -> None:
        old_key = path_key(old)
        new_key = path_key(new)
        self._require_parent_dir(old_key)
        self._require_parent_dir(new_key)
        src = self._lookup(old_key)
        if old_key == new_key:
            if noreplace:
                fail(errno.EEXIST, new)
            return
        if new_key.startswith(old_key + "/"):
            fail(errno.EINVAL, new)

        dst = self._lookup_or_none(new_key)
        if dst is not None:
            if noreplace:
                fail(errno.EEXIST, new)
            if stat.S_ISDIR(src.mode) != stat.S_ISDIR(dst.mode):
                fail(errno.ENOTDIR if stat.S_ISDIR(src.mode) else errno.EISDIR, new)
            if stat.S_ISDIR(dst.mode) and self.children(new_key):
                fail(errno.ENOTEMPTY, new)
            if stat.S_ISDIR(dst.mode):
                self.rmdir(new_key)
            else:
                self.unlink(new_key)

        if stat.S_ISDIR(src.mode):
            # Collect subtree and move recursively in upper layer.
            child_names = self.children(old_key)
            new_dir = src.clone_for_upper(live_path=new_key)
            if new_key in self._lower and not self._has_opaque_or_hidden_ancestor(new_key):
                self._opaque_dirs.add(new_key)
            self._put_upper(new_key, new_dir)
            for name in child_names:
                self.rename(child_path(old_key, name), child_path(new_key, name))
            self._del_upper(old_key)
            self._opaque_dirs.discard(old_key)
            self._discard_descendant_markers(old_key)
            if old_key in self._lower and not self._has_opaque_or_hidden_ancestor(old_key):
                self._whiteouts.add(old_key)
            self._invalidate_dir_links(parent_path(old_key), parent_path(new_key))
            self._invalidate_dir_links(old_key, new_key, include_descendants=True)
            return

        moved = src.clone_for_upper(live_path=new_key)
        self._del_upper(old_key)
        if old_key in self._lower and not self._has_opaque_or_hidden_ancestor(old_key):
            self._whiteouts.add(old_key)
        self._put_upper(new_key, moved)

    def flush(self, fh: int) -> None:
        return None

    def release(self, fh: int) -> None:
        handle = self._handles.pop(fh, None)
        if handle is None or handle.is_dir:
            return
        if not self._has_open_handles(handle.inode):
            entry = self._nodes_by_inode.get(handle.inode)
            if entry is not None and entry.live_path is None:
                if entry.upper_file is not None:
                    _unlink_force(entry.upper_file)
                self._nodes_by_inode.pop(handle.inode, None)

    def fsync(self, fh: int) -> None:
        return None

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self._handles.clear()
        self._upper.clear()
        self._upper_children.clear()
        self._whiteouts.clear()
        self._opaque_dirs.clear()
        self._dir_links_cache.clear()
        self._nodes_by_inode.clear()
        _rmtree_force(self.upper_dir)


def _make_fuse_classes():
    from mfusepy import FUSE, Operations, fuse_version_major

    class _SnapshotDriver(FUSE):
        def rename_fuse_3(self, old: bytes, new: bytes, flags: int) -> int:
            if flags & ~1:
                fail(errno.EOPNOTSUPP, os.fsdecode(old))
            self.operations.view.rename(os.fsdecode(old), os.fsdecode(new), noreplace=bool(flags))
            return 0

        def chmod_fuse_3(self, path: bytes | None, mode: int, fip: Any) -> int:
            self.operations.view.metadata(
                os.fsdecode(path) if path else None,
                permissions=mode,
                fh=(fip.contents.fh or None) if fip else None,
            )
            return 0

        def utimens_fuse_3(self, path: bytes | None, buf: Any, fip: Any) -> int:
            mtime = time.time_ns()
            if buf:
                stamp = buf.contents.modtime
                if stamp.tv_nsec == (1 << 30) - 2:
                    return 0
                if stamp.tv_nsec != (1 << 30) - 1:
                    mtime = stamp.tv_sec * 10**9 + stamp.tv_nsec
            self.operations.view.metadata(
                os.fsdecode(path) if path else None,
                mtime=mtime,
                fh=(fip.contents.fh or None) if fip else None,
            )
            return 0

        def truncate_fuse_3(self, path: bytes | None, length: int, fip: Any) -> int:
            return self.ftruncate(path, length, fip)

    class _SnapshotOperations(Operations):
        use_ns = True

        def __init__(self, view: EphemeralSnapshotView, uid: int, gid: int) -> None:
            self.view = view
            self.uid = uid
            self.gid = gid

        def init_with_config(self, conn: Any, config: Any) -> None:
            if conn is not None and getattr(conn, "capable", 0) & FUSE_CAP_ATOMIC_O_TRUNC:
                conn.want |= FUSE_CAP_ATOMIC_O_TRUNC
            config.nullpath_ok = True
            config.hard_remove = True
            config.use_ino = True
            config.kernel_cache = False
            config.auto_cache = True
            config.attr_timeout = config.entry_timeout = config.negative_timeout = 0

        def getattr(self, path: str, fh: Any = None) -> dict[str, int]:
            row = self.view.node(path, fh or None)
            mode = int(row["mode"])
            size = int(row["size"])
            links = self.view.directory_links(row["live_path"]) if stat.S_ISDIR(mode) and row["live_path"] else 1
            return {
                "st_ino": int(row["inode"]),
                "st_mode": mode,
                "st_size": size,
                "st_blocks": compute_st_blocks(mode, size),
                "st_blksize": 4096,
                "st_nlink": int(links if row["live_path"] is not None else 0),
                "st_uid": self.uid,
                "st_gid": self.gid,
                "st_mtime": int(row["mtime_ns"]),
                "st_ctime": int(row["mtime_ns"]),
                "st_atime": int(row["mtime_ns"]),
            }

        def readdir(self, path: str, fh: Any) -> list[tuple[str, dict[str, int], int]]:
            row = self.view.node(path, fh or None)
            cur_ino = int(row["inode"])
            cur_mode = int(row["mode"])
            if row["live_path"] is None:
                return [
                    (".", {"st_ino": cur_ino, "st_mode": cur_mode}, 0),
                    ("..", {"st_ino": cur_ino, "st_mode": stat.S_IFDIR | 0o755}, 0),
                ]
            dir_key = str(row["path"])
            parent_ino = cur_ino
            parent_mode = cur_mode
            if dir_key and dir_key != "/":
                parent_key = dir_key.rsplit("/", 1)[0] if "/" in dir_key else "/"
                try:
                    p_row = self.view.node(parent_key)
                    parent_ino = int(p_row["inode"])
                    parent_mode = int(p_row["mode"])
                except OSError:
                    pass
            result: list[tuple[str, dict[str, int], int]] = [
                (".", {"st_ino": cur_ino, "st_mode": cur_mode}, 0),
                ("..", {"st_ino": parent_ino, "st_mode": parent_mode}, 0),
            ]
            for name in self.view.children(dir_key):
                c_key = child_path(dir_key, name)
                c_entry = self.view._lookup_or_none(c_key)
                if c_entry is not None:
                    result.append((name, {"st_ino": int(c_entry.inode), "st_mode": int(c_entry.mode)}, 0))
            return result

        def opendir(self, path: str) -> int:
            return self.view.opendir(path)

        def releasedir(self, path: str, fh: Any) -> int:
            self.view.releasedir(fh)
            return 0

        def create(self, path: str, mode: int) -> int:
            return self.view.create(path, mode)

        def open(self, path: str, flags: int) -> int:
            return self.view.open(path, flags)

        def read(self, path: str, size: int, offset: int, fh: Any) -> bytes:
            return self.view.read(fh, size, offset)

        def write(self, path: str, data: bytes, offset: int, fh: Any) -> int:
            return self.view.write(fh, data, offset)

        def truncate(self, path: str, length: int, fh: Any = None) -> int:
            self.view.truncate(path, length, fh or None)
            return 0

        def unlink(self, path: str) -> int:
            self.view.unlink(path)
            return 0

        def rename(self, old: str, new: str) -> int:
            self.view.rename(old, new)
            return 0

        def mkdir(self, path: str, mode: int) -> int:
            self.view.mkdir(path, mode)
            return 0

        def rmdir(self, path: str) -> int:
            self.view.rmdir(path)
            return 0

        def readlink(self, path: str) -> str:
            return self.view.readlink(path)

        def symlink(self, target: str, source: str) -> int:
            self.view.symlink(target, source)
            return 0

        def link(self, target: str, source: str) -> int:
            self.view.link(target, source)
            return 0

        def chmod(self, path: str, mode: int) -> int:
            self.view.metadata(path, permissions=mode)
            return 0

        def chown(self, path: str, uid: int, gid: int) -> int:
            if uid not in (-1, self.uid) or gid not in (-1, self.gid):
                fail(errno.EPERM, path)
            return 0

        def utimens(self, path: str, times: tuple[int, int] | None = None) -> int:
            self.view.metadata(path, mtime=time.time_ns() if times is None else times[1])
            return 0

        def flush(self, path: str, fh: Any) -> int:
            self.view.flush(fh)
            return 0

        def release(self, path: str, fh: Any) -> int:
            self.view.release(fh)
            return 0

        def destroy(self, path: str) -> None:
            return None

        def fsync(self, path: str, datasync: int, fh: Any) -> int:
            self.view.fsync(fh)
            return 0

        def statfs(self, path: str) -> dict[str, int]:
            target = self.view.upper_dir if self.view.upper_dir.exists() else self.view.store.path
            st = os.statvfs(target)
            return {
                name: getattr(st, name)
                for name in ("f_bsize", "f_frsize", "f_blocks", "f_bfree", "f_bavail", "f_files", "f_ffree", "f_namemax")
            }

    return _SnapshotDriver, _SnapshotOperations, fuse_version_major


def mount_snapshot(
    store: Store,
    publication: int,
    mountpoint: str | Path,
    *,
    uid: int | None = None,
    gid: int | None = None,
    allow_other: bool | None = False,
    fallback_to_private: bool = True,
    upper_root: str | Path | None = None,
) -> None:
    """Serve an immutable publication snapshot with an ephemeral COW overlay via libfuse3."""
    directory = Path(mountpoint).resolve(strict=True)
    if not directory.is_dir() or store.path.is_relative_to(directory) or any(directory.iterdir()):
        raise ValueError("mountpoint must be an empty directory separate from the database")
    effective_allow, warning = resolve_allow_other(allow_other, fallback_to_private=fallback_to_private)
    if warning:
        print(f"warning: {warning}", file=sys.stderr)
    if effective_allow:
        parent_mode = stat.S_IMODE(directory.parent.stat().st_mode)
        if parent_mode & 0o077:
            raise PermissionError(f"mountpoint parent {directory.parent} must be mode 0700 when allow_other=True")

    driver_cls, ops_cls, fuse_major = _make_fuse_classes()
    if fuse_major != 3 or not sys.platform.startswith("linux"):
        raise ValueError("Linux libfuse3 is required")
    eff_uid = os.getuid() if uid is None else int(uid)
    eff_gid = os.getgid() if gid is None else int(gid)
    view = EphemeralSnapshotView(store, int(publication), upper_root=upper_root)
    try:
        driver_cls(
            ops_cls(view, eff_uid, eff_gid),
            str(directory),
            foreground=True,
            nothreads=True,
            default_permissions=True,
            allow_other=effective_allow,
            nosuid=True,
            nodev=True,
        )
    finally:
        view.destroy()


class MountedSnapshot:
    """Subprocess-backed real libfuse3 ephemeral snapshot mount (for `pf run --at-base`)."""

    def __init__(
        self,
        database: str | Path,
        publication: int,
        mountpoint: str | Path,
        *,
        uid: int | None = None,
        gid: int | None = None,
        allow_other: bool | None = False,
        fallback_to_private: bool = True,
        upper_root: str | Path | None = None,
        ready_timeout: float = 10.0,
    ) -> None:
        self.database = Path(database).resolve()
        self.publication = int(publication)
        self.mountpoint = Path(mountpoint).resolve()
        self.uid = os.getuid() if uid is None else int(uid)
        self.gid = os.getgid() if gid is None else int(gid)
        self.allow_other = allow_other
        self.fallback_to_private = fallback_to_private
        self.upper_root = Path(upper_root).resolve() if upper_root is not None else None
        self.ready_timeout = ready_timeout
        self._proc: subprocess.Popen[bytes] | None = None
        self.log_path: Path | None = None

    def _read_log_tail(self, max_bytes: int = 8192) -> str:
        if self.log_path is None:
            return ""
        try:
            with self.log_path.open("rb") as fp:
                fp.seek(0, os.SEEK_END)
                size = fp.tell()
                if size > max_bytes:
                    fp.seek(-max_bytes, os.SEEK_END)
                else:
                    fp.seek(0)
                return fp.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def _cleanup_log_file(self) -> None:
        if self.log_path is not None:
            _unlink_force(self.log_path)
            self.log_path = None

    def start(self) -> MountedSnapshot:
        effective_allow, _ = resolve_allow_other(self.allow_other, fallback_to_private=self.fallback_to_private)
        if effective_allow:
            ensure_private_mount_parent(self.mountpoint)
        self.mountpoint.mkdir(mode=0o755, parents=True, exist_ok=True)
        parent_dev = os.stat(self.mountpoint.parent).st_dev

        cmd: list[str] = [
            sys.executable,
            "-m",
            "pf_core.snapshot_view",
            str(self.database),
            str(self.publication),
            str(self.mountpoint),
            "--uid",
            str(self.uid),
            "--gid",
            str(self.gid),
        ]
        if effective_allow:
            cmd.append("--allow-other")
        else:
            cmd.append("--no-allow-other")
        if self.upper_root is not None:
            cmd.extend(["--upper-root", str(self.upper_root)])

        log_dir = self.upper_root if self.upper_root is not None else (self.database.parent / "snapshots-tmp")
        log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f"pf-snap-p{self.publication}-",
            suffix=".log",
            dir=log_dir,
            delete=False,
        ) as log_fh:
            self.log_path = Path(log_fh.name)
            try:
                self._proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
            except BaseException:
                self._cleanup_log_file()
                raise

        try:
            deadline = time.monotonic() + self.ready_timeout
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    rc = self._proc.returncode
                    tail = self._read_log_tail()
                    self._proc = None
                    self._cleanup_log_file()
                    raise RuntimeError(
                        f"pf_core.snapshot_view exited prematurely (rc={rc}): output={tail!r}"
                    )
                try:
                    cur_dev = os.stat(self.mountpoint).st_dev
                except OSError:
                    cur_dev = parent_dev
                if cur_dev != parent_dev:
                    return self
                time.sleep(0.05)

            tail = self._read_log_tail()
            self.stop()
            raise TimeoutError(
                f"Timed out waiting for libfuse3 snapshot mount at {self.mountpoint}"
                + (f": output={tail!r}" if tail else "")
            )
        except BaseException:
            if self._proc is not None or self.log_path is not None:
                self.stop()
            raise

    def stop(self) -> None:
        proc = self._proc
        try:
            if proc is not None:
                unmount_path(self.mountpoint, lazy_fallback=True)
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5.0)
        finally:
            self._proc = None
            self._cleanup_log_file()

    def __enter__(self) -> MountedSnapshot:
        return self.start()

    def __exit__(self, *exc: object) -> bool:
        self.stop()
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pf_core.snapshot_view",
        description="Mount an immutable ProvenanceFS v2 publication snapshot with ephemeral COW overlay.",
    )
    parser.add_argument("database", help="Path to store.sqlite3")
    parser.add_argument("publication", type=int, help="Publication id to serve as lower layer")
    parser.add_argument("mountpoint", help="Empty directory mountpoint")
    parser.add_argument("--upper-root", type=Path, default=None, help="Parent directory for ephemeral COW upper")
    parser.add_argument("--uid", type=int, default=os.getuid(), help="Owner UID reported by FUSE")
    parser.add_argument("--gid", type=int, default=os.getgid(), help="Owner GID reported by FUSE")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--allow-other", dest="allow_other", action="store_true", default=False)
    group.add_argument("--no-allow-other", dest="allow_other", action="store_false")
    parser.add_argument("--strict-allow-other", action="store_true")
    args = parser.parse_args(argv)

    store = Store(args.database, read_only=True)
    with closing(store):
        mount_snapshot(
            store,
            args.publication,
            args.mountpoint,
            uid=args.uid,
            gid=args.gid,
            allow_other=args.allow_other,
            fallback_to_private=not args.strict_allow_other,
            upper_root=args.upper_root,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
