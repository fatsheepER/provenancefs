"""Host-side content-addressed storage (CAS) for Tier 2 artifacts with Linux Btrfs FICLONE.

Layout:
    <state_dir>/cas/sha256/<aa>/<bb>/<64-hex-sha256>

Design invariants:
- Prioritizes Linux `ioctl(FICLONE)` (`0x40049409`) for O(1) zero-copy Btrfs/XFS reflink.
- Falls back cleanly to hardlink (for immutable sources/destinations) or streaming copy
  when crossing filesystems (`EXDEV`) or running on filesystems without reflink support.
- Deferred single-pass streaming SHA-256 hashing at command-boundary freeze or publish.
- Garbage collection (`gc()`) retains only hashes referenced by published trunk versions
  and active session current drafts, removing unreferenced old draft artifacts.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import os
import shutil
import stat
import struct
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, overload

from .contracts import CAS_ROOT_RELPATH, cas_relpath_for_sha256, validate_sha256

# Linux ioctl constants
FICLONE_IOCTL = 0x40049409  # _IOW(0x94, 9, int)
FS_IOC_FIEMAP = 0xC020660B  # _IOWR('f', 11, struct fiemap)
FIEMAP_FLAG_SYNC = 0x00000001
FIEMAP_EXTENT_LAST = 0x00000001
FIEMAP_EXTENT_SHARED = 0x00002000

STREAM_CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming buffer
_TMP_PREFIX = ".pf-cas-tmp-"
_LOCK_STATE = threading.local()


def _thread_sh_locks() -> dict[str, list[int]]:
    """Per-thread map of canonical lock path -> [fd, nesting_depth] for re-entrant LOCK_SH."""
    locks: dict[str, list[int]] | None = getattr(_LOCK_STATE, "sh_locks", None)
    if locks is None:
        locks = {}
        _LOCK_STATE.sh_locks = locks
    return locks


def _thread_ex_depths() -> dict[str, int]:
    """Per-thread map of canonical lock path -> nesting_depth for LOCK_EX self-deadlock guard."""
    depths: dict[str, int] | None = getattr(_LOCK_STATE, "ex_depths", None)
    if depths is None:
        depths = {}
        _LOCK_STATE.ex_depths = depths
    return depths


@dataclass(frozen=True, slots=True)
class CasPutResult:
    """Outcome of storing an artifact into the host CAS."""

    sha256: str
    size: int
    path: Path
    method: str  # "existing" | "ficlone" | "hardlink" | "copy"
    deduplicated: bool


@dataclass(frozen=True, slots=True)
class CasGcResult:
    """Outcome of garbage-collecting unreferenced CAS objects."""

    kept_objects: int
    removed_objects: int
    bytes_freed: int
    stale_temps_removed: int


@dataclass(slots=True)
class CasStats:
    """Cumulative operational telemetry for a `CasStore` instance."""

    ficlone_puts: int = 0
    hardlink_puts: int = 0
    copy_puts: int = 0
    dedup_hits: int = 0
    ficlone_materializes: int = 0
    hardlink_materializes: int = 0
    copy_materializes: int = 0
    gc_runs: int = 0
    gc_removed_objects: int = 0
    gc_bytes_freed: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "ficlone_puts": self.ficlone_puts,
            "hardlink_puts": self.hardlink_puts,
            "copy_puts": self.copy_puts,
            "dedup_hits": self.dedup_hits,
            "ficlone_materializes": self.ficlone_materializes,
            "hardlink_materializes": self.hardlink_materializes,
            "copy_materializes": self.copy_materializes,
            "gc_runs": self.gc_runs,
            "gc_removed_objects": self.gc_removed_objects,
            "gc_bytes_freed": self.gc_bytes_freed,
        }


def try_ficlone(src_fd: int, dst_fd: int) -> bool:
    """Attempt Linux `ioctl(FICLONE)` zero-copy reflink from `src_fd` to `dst_fd`."""
    try:
        fcntl.ioctl(dst_fd, FICLONE_IOCTL, src_fd)
        return True
    except OSError:
        return False


def stream_sha256(path: str | Path, *, chunk_size: int = STREAM_CHUNK_SIZE) -> tuple[str, int]:
    """Compute a single-pass streaming SHA-256 hex digest and byte length for a file."""
    hasher = hashlib.sha256()
    total = 0
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
    return hasher.hexdigest(), total


def get_file_extents(path: str | Path, *, max_extents: int = 64) -> list[tuple[int, int, int]]:
    """Query Linux FIEMAP physical extents as `(logical, physical, length)` tuples.

    Returns an empty list on filesystems/files where FIEMAP is unavailable or empty.
    """
    # struct fiemap (32 bytes): fm_start(Q), fm_length(Q), fm_flags(I),
    # fm_mapped_extents(I), fm_extent_count(I), fm_reserved(I)
    # struct fiemap_extent (56 bytes): fe_logical(Q), fe_physical(Q), fe_length(Q),
    # fe_reserved64[2](2Q), fe_flags(I), fe_reserved[3](3I)
    header_fmt = "<QQIIII"
    extent_fmt = "<QQQQQIIII"
    header_size = struct.calcsize(header_fmt)
    extent_size = struct.calcsize(extent_fmt)
    buf = bytearray(header_size + max_extents * extent_size)
    struct.pack_into(header_fmt, buf, 0, 0, (1 << 64) - 1, FIEMAP_FLAG_SYNC, 0, max_extents, 0)
    try:
        with Path(path).open("rb") as fh:
            fcntl.ioctl(fh.fileno(), FS_IOC_FIEMAP, buf, True)
    except OSError:
        return []
    _, _, _, mapped_count, _, _ = struct.unpack_from(header_fmt, buf, 0)
    extents: list[tuple[int, int, int]] = []
    for idx in range(min(mapped_count, max_extents)):
        offset = header_size + idx * extent_size
        logical, physical, length, _, _, _, _, _, _ = struct.unpack_from(extent_fmt, buf, offset)
        if physical != 0 and length > 0:
            extents.append((logical, physical, length))
    return extents


def files_share_physical_extents(path_a: str | Path, path_b: str | Path) -> bool:
    """Return True if two non-empty files share identical physical disk extents (Btrfs reflink)."""
    ext_a = get_file_extents(path_a)
    ext_b = get_file_extents(path_b)
    if not ext_a or not ext_b:
        return False
    return ext_a == ext_b


def _unlink_force(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        with contextlib.suppress(OSError):
            path.chmod(0o600)
        path.unlink(missing_ok=True)


class CasStore:
    """Host-side sharded CAS (`<state_dir>/cas/sha256/aa/bb/<sha256>`)."""

    def __init__(self, state_dir: str | Path) -> None:
        self.state_dir = Path(state_dir).resolve()
        self.root = self.state_dir / CAS_ROOT_RELPATH
        self.lock_path = self.root.parent / ".cas.lock"
        self._lock_key = os.path.realpath(self.lock_path)
        self.stats = CasStats()

    def ensure_initialized(self) -> None:
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _open_lock_fd(self) -> int:
        self.root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        return os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)

    @contextlib.contextmanager
    def ingest_lock(self) -> Iterator[None]:
        """Acquire shared cross-process/cross-thread CAS lock (`LOCK_SH`, re-entrant per thread)."""
        key = self._lock_key
        sh_locks = _thread_sh_locks()
        existing = sh_locks.get(key)
        if existing is not None:
            existing[1] += 1
            try:
                yield
            finally:
                existing[1] -= 1
                if existing[1] <= 0:
                    sh_locks.pop(key, None)
                    try:
                        fcntl.flock(existing[0], fcntl.LOCK_UN)
                    finally:
                        os.close(existing[0])
            return

        if _thread_ex_depths().get(key, 0) > 0:
            raise RuntimeError(f"cannot acquire CAS ingest_lock while current thread holds gc_lock on {key}")

        fd = self._open_lock_fd()
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
        except BaseException:
            os.close(fd)
            raise

        entry = [fd, 1]
        sh_locks[key] = entry
        try:
            yield
        finally:
            entry[1] -= 1
            if entry[1] <= 0:
                sh_locks.pop(key, None)
                try:
                    fcntl.flock(entry[0], fcntl.LOCK_UN)
                finally:
                    os.close(entry[0])

    @contextlib.contextmanager
    def gc_lock(self, blocking: bool = True) -> Iterator[bool]:
        """Acquire exclusive cross-process/cross-thread CAS GC lock (`LOCK_EX`).

        Yields `True` when acquired. Yields `False` when `blocking=False` and the lock is busy
        or the current thread already holds a CAS lock. Raises `RuntimeError` immediately when
        `blocking=True` and the current thread already holds `ingest_lock` or `gc_lock` to
        prevent `LOCK_SH -> LOCK_EX` self-deadlock.
        """
        key = self._lock_key
        if key in _thread_sh_locks():
            if not blocking:
                yield False
                return
            raise RuntimeError(
                f"cannot acquire blocking CAS gc_lock while current thread holds ingest_lock on {key}"
            )
        ex_depths = _thread_ex_depths()
        if ex_depths.get(key, 0) > 0:
            if not blocking:
                yield False
                return
            raise RuntimeError(
                f"cannot acquire blocking CAS gc_lock while current thread already holds gc_lock on {key}"
            )

        fd = self._open_lock_fd()
        flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            fcntl.flock(fd, flags)
        except BlockingIOError:
            os.close(fd)
            yield False
            return
        except OSError as exc:
            os.close(fd)
            if not blocking and exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                yield False
                return
            raise
        except BaseException:
            os.close(fd)
            raise

        ex_depths[key] = 1
        try:
            yield True
        finally:
            ex_depths.pop(key, None)
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _open_temp_file(self, parent: Path) -> tuple[Path, int]:
        """Create a unique temp file in `parent`, retrying once on transient FileNotFoundError."""
        for attempt in range(2):
            parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            tmp = parent / f"{_TMP_PREFIX}{os.getpid()}-{uuid.uuid4().hex[:12]}"
            try:
                fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
                return tmp, fd
            except FileNotFoundError:
                if attempt == 0:
                    continue
                raise
        raise AssertionError("unreachable")  # pragma: no cover

    def object_path(self, sha256: str) -> Path:
        """Return canonical host path for a 64-hex SHA-256 digest."""
        rel = cas_relpath_for_sha256(sha256)
        return self.state_dir / rel

    def contains(self, sha256: str) -> bool:
        target = self.object_path(sha256)
        return target.is_file() and not target.is_symlink()

    def stat_object(self, sha256: str) -> os.stat_result:
        target = self.object_path(sha256)
        if not target.is_file() or target.is_symlink():
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(target))
        return target.stat()

    def open_read(self, sha256: str):
        target = self.object_path(sha256)
        return target.open("rb")

    def read_range(self, sha256: str, offset: int, size: int) -> bytes:
        if size <= 0:
            return b""
        with self.open_read(sha256) as fh:
            fh.seek(offset)
            return fh.read(size)

    def read_bytes(self, sha256: str) -> bytes:
        return self.object_path(sha256).read_bytes()

    def put_bytes(self, data: bytes) -> CasPutResult:
        """Store raw bytes in CAS (intended for small Tier 2 payloads or tests)."""
        sha = hashlib.sha256(data).hexdigest()
        size = len(data)
        target = self.object_path(sha)
        with self.ingest_lock():
            if target.is_file() and not target.is_symlink():
                try:
                    if target.stat().st_size == size:
                        self.stats.dedup_hits += 1
                        return CasPutResult(sha256=sha, size=size, path=target, method="existing", deduplicated=True)
                except OSError:
                    pass

            tmp: Path | None = None
            try:
                tmp, fd = self._open_temp_file(target.parent)
                with os.fdopen(fd, "wb") as out:
                    out.write(data)
                os.chmod(tmp, 0o444)
                os.replace(tmp, target)
            except BaseException:
                if tmp is not None:
                    _unlink_force(tmp)
                raise
            self.stats.copy_puts += 1
            return CasPutResult(sha256=sha, size=size, path=target, method="copy", deduplicated=False)

    def put_file(
        self,
        src_path: str | Path,
        *,
        known_sha256: str | None = None,
        known_size: int | None = None,
        immutable_src: bool = False,
        prefer_reflink: bool = True,
    ) -> CasPutResult:
        """Ingest a host regular file into CAS with single-pass hashing and FICLONE priority.

        1. Computes streaming SHA-256 once if `known_sha256` is not provided.
        2. Deduplicates immediately if the CAS object already exists.
        3. Stages into `<cas>/<aa>/<bb>/.pf-cas-tmp-*` using:
           - `ioctl(FICLONE)` zero-copy Btrfs reflink (preferred; CoW-safe even if `src_path` is mutable)
           - `os.link()` hardlink fallback ONLY when `immutable_src=True` (prevents mutating CAS)
           - streaming copy fallback otherwise
        4. Sets read-only permissions (`0o444`) and atomically `os.replace()`s into place.
        """
        src = Path(src_path)
        st = src.lstat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"CAS only accepts regular files: {src}")

        if known_sha256 is not None:
            sha = validate_sha256(known_sha256)
            size = int(st.st_size) if known_size is None else int(known_size)
        else:
            sha, size = stream_sha256(src)

        target = self.object_path(sha)
        with self.ingest_lock():
            if target.is_file() and not target.is_symlink():
                try:
                    if target.stat().st_size == size:
                        self.stats.dedup_hits += 1
                        return CasPutResult(sha256=sha, size=size, path=target, method="existing", deduplicated=True)
                except OSError:
                    pass

            tmp: Path | None = None
            method = "copy"
            try:
                cloned = False
                if prefer_reflink:
                    tmp, fd_dst = self._open_temp_file(target.parent)
                    try:
                        with src.open("rb") as src_f:
                            cloned = try_ficlone(src_f.fileno(), fd_dst)
                    finally:
                        os.close(fd_dst)
                    if cloned:
                        method = "ficlone"
                    else:
                        _unlink_force(tmp)
                        tmp = None

                if not cloned and immutable_src:
                    target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
                    link_tmp = target.parent / f"{_TMP_PREFIX}{os.getpid()}-{uuid.uuid4().hex[:12]}"
                    try:
                        os.link(src, link_tmp)
                        tmp = link_tmp
                        cloned = True
                        method = "hardlink"
                    except OSError:
                        cloned = False

                if not cloned:
                    tmp, fd_dst = self._open_temp_file(target.parent)
                    with os.fdopen(fd_dst, "wb") as dst_f, src.open("rb") as src_f:
                        shutil.copyfileobj(src_f, dst_f, STREAM_CHUNK_SIZE)
                    method = "copy"

                assert tmp is not None
                # Make CAS object read-only (`immutable_src=True` explicitly opts in to read-only CAS semantics).
                os.chmod(tmp, 0o444)
                os.replace(tmp, target)
            except BaseException:
                if tmp is not None:
                    _unlink_force(tmp)
                raise

            if method == "ficlone":
                self.stats.ficlone_puts += 1
            elif method == "hardlink":
                self.stats.hardlink_puts += 1
            else:
                self.stats.copy_puts += 1
            return CasPutResult(sha256=sha, size=size, path=target, method=method, deduplicated=False)

    def materialize(
        self,
        sha256: str,
        dst_path: str | Path,
        *,
        mode: int = 0o644,
        writable: bool = True,
        prefer_reflink: bool = True,
    ) -> str:
        """Materialize a CAS object to `dst_path` using FICLONE -> hardlink (ro) -> copy.

        Returns the materialization method (`"ficlone"`, `"hardlink"`, or `"copy"`).
        """
        src = self.object_path(sha256)
        if not src.is_file() or src.is_symlink():
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(src))
        dst = Path(dst_path)
        dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        tmp = dst.parent / f"{_TMP_PREFIX}mat-{os.getpid()}-{uuid.uuid4().hex[:12]}"
        method = "copy"
        try:
            done = False
            if prefer_reflink:
                fd_dst = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
                try:
                    with src.open("rb") as src_f:
                        done = try_ficlone(src_f.fileno(), fd_dst)
                finally:
                    os.close(fd_dst)
                if done:
                    method = "ficlone"
                else:
                    _unlink_force(tmp)

            if not done and not writable:
                try:
                    os.link(src, tmp)
                    done = True
                    method = "hardlink"
                except OSError:
                    done = False

            if not done:
                fd_dst = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
                with os.fdopen(fd_dst, "wb") as dst_f, src.open("rb") as src_f:
                    shutil.copyfileobj(src_f, dst_f, STREAM_CHUNK_SIZE)
                method = "copy"

            if method != "hardlink":
                effective_mode = stat.S_IMODE(mode)
                if writable:
                    effective_mode |= 0o200
                os.chmod(tmp, effective_mode)
            os.replace(tmp, dst)
        except BaseException:
            _unlink_force(tmp)
            raise

        if method == "ficlone":
            self.stats.ficlone_materializes += 1
        elif method == "hardlink":
            self.stats.hardlink_materializes += 1
        else:
            self.stats.copy_materializes += 1
        return method

    def list_hashes(self) -> list[str]:
        """List all valid 64-hex SHA-256 objects currently stored in CAS."""
        if not self.root.is_dir():
            return []
        hashes: list[str] = []
        try:
            aa_dirs = sorted(self.root.iterdir())
        except FileNotFoundError:
            return []
        for aa in aa_dirs:
            if not aa.is_dir() or len(aa.name) != 2:
                continue
            try:
                bb_dirs = sorted(aa.iterdir())
            except FileNotFoundError:
                continue
            for bb in bb_dirs:
                if not bb.is_dir() or len(bb.name) != 2:
                    continue
                try:
                    entries = sorted(bb.iterdir())
                except FileNotFoundError:
                    continue
                for entry in entries:
                    if entry.name.startswith(_TMP_PREFIX):
                        continue
                    try:
                        is_valid = len(entry.name) == 64 and entry.is_file() and not entry.is_symlink()
                    except FileNotFoundError:
                        continue
                    if is_valid:
                        hashes.append(entry.name)
        return hashes

    @overload
    def gc(
        self,
        referenced_hashes: Iterable[str],
        *,
        stale_temp_age_sec: float = 300.0,
        blocking: Literal[True] = True,
        _lock_held: bool = False,
    ) -> CasGcResult: ...

    @overload
    def gc(
        self,
        referenced_hashes: Iterable[str],
        *,
        stale_temp_age_sec: float = 300.0,
        blocking: Literal[False],
        _lock_held: bool = False,
    ) -> CasGcResult | None: ...

    @overload
    def gc(
        self,
        referenced_hashes: Iterable[str],
        *,
        stale_temp_age_sec: float = 300.0,
        blocking: bool = True,
        _lock_held: bool = False,
    ) -> CasGcResult | None: ...

    def gc(
        self,
        referenced_hashes: Iterable[str],
        *,
        stale_temp_age_sec: float = 300.0,
        blocking: bool = True,
        _lock_held: bool = False,
    ) -> CasGcResult | None:
        """Delete all CAS objects not in `referenced_hashes`."""
        if not _lock_held:
            with self.gc_lock(blocking=blocking) as acquired:
                if not acquired:
                    return None
                return self._gc_locked(referenced_hashes, stale_temp_age_sec=stale_temp_age_sec)
        return self._gc_locked(referenced_hashes, stale_temp_age_sec=stale_temp_age_sec)

    def _gc_locked(
        self,
        referenced_hashes: Iterable[str],
        *,
        stale_temp_age_sec: float = 300.0,
    ) -> CasGcResult:
        if not self.root.is_dir():
            self.stats.gc_runs += 1
            return CasGcResult(kept_objects=0, removed_objects=0, bytes_freed=0, stale_temps_removed=0)

        live = {validate_sha256(h) for h in referenced_hashes}
        kept = 0
        removed = 0
        bytes_freed = 0
        stale_temps = 0
        now = time.time()

        try:
            aa_dirs = list(self.root.iterdir())
        except FileNotFoundError:
            aa_dirs = []
        for aa in aa_dirs:
            if not aa.is_dir():
                continue
            try:
                bb_dirs = list(aa.iterdir())
            except FileNotFoundError:
                continue
            for bb in bb_dirs:
                if not bb.is_dir():
                    continue
                try:
                    entries = list(bb.iterdir())
                except FileNotFoundError:
                    continue
                for entry in entries:
                    name = entry.name
                    if name.startswith(_TMP_PREFIX):
                        try:
                            age = now - entry.stat().st_mtime
                            if age >= stale_temp_age_sec:
                                _unlink_force(entry)
                                stale_temps += 1
                        except OSError:
                            pass
                        continue
                    if len(name) != 64:
                        continue
                    if name in live:
                        kept += 1
                        continue
                    try:
                        size = entry.lstat().st_size
                    except OSError:
                        size = 0
                    _unlink_force(entry)
                    removed += 1
                    bytes_freed += size

        self.stats.gc_runs += 1
        self.stats.gc_removed_objects += removed
        self.stats.gc_bytes_freed += bytes_freed
        return CasGcResult(
            kept_objects=kept,
            removed_objects=removed,
            bytes_freed=bytes_freed,
            stale_temps_removed=stale_temps,
        )
