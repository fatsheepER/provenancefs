"""Linux libfuse3 mount adapter for ProvenanceFS v2 session views.

Features:
- Real `libfuse3` binding via `mfusepy==3.1.1` with `FUSE_CAP_ATOMIC_O_TRUNC`,
  `rename_fuse_3`, `chmod_fuse_3`, `utimens_fuse_3`, and `truncate_fuse_3`.
- Supports `allow_other` with mandatory `0700` host parent directory enforcement
  and automatic/explicit fallback to private mounts when `/etc/fuse.conf` does
  not enable `user_allow_other`.
- Optional lightweight Unix Domain Socket (`--control-sock`) exposing CPR command
  boundaries (`begin_command`, `end_command`), `freeze`, `reload_policy`, and `stats`.
- `MountedSession` context manager spawning `python -m pf_core.mount` cleanly for
  real libfuse3 production sessions and integration tests.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import logging
import os
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
from contextlib import closing, suppress
from pathlib import Path
from typing import Any

from mfusepy import FUSE, Operations, fuse_get_context, fuse_version_major

from .policy import PolicyLayer
from .store import Store, fail
from .view import View, compute_st_blocks

logger = logging.getLogger(__name__)

FUSE_CAP_ATOMIC_O_TRUNC = 1 << 3  # libfuse3 FUSE_CAP_ATOMIC_O_TRUNC
DEFAULT_FUSE_CONF = Path("/etc/fuse.conf")


def is_user_allow_other_enabled(fuse_conf: Path = DEFAULT_FUSE_CONF) -> bool:
    """Return True if `/etc/fuse.conf` contains an active uncommented `user_allow_other` line."""
    try:
        content = fuse_conf.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for raw_line in content.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line == "user_allow_other":
            return True
    return False


def resolve_allow_other(
    requested: bool | None,
    *,
    fallback_to_private: bool = True,
    fuse_conf: Path = DEFAULT_FUSE_CONF,
) -> tuple[bool, str | None]:
    """Resolve effective `allow_other` setting against host `/etc/fuse.conf` (read-only).

    - `requested=False`: always returns `(False, None)`.
    - `requested=True`: returns `(True, None)` if `user_allow_other` is enabled; otherwise
      falls back to `(False, warning)` when `fallback_to_private=True`, or raises `PermissionError`.
    - `requested=None`: auto-detects `user_allow_other`.
    """
    if requested is False:
        return False, None
    enabled = is_user_allow_other_enabled(fuse_conf)
    if enabled:
        return True, None
    if requested is True and not fallback_to_private:
        raise PermissionError(
            f"allow_other requested, but 'user_allow_other' is not enabled in {fuse_conf}. "
            "Enable it once on the host (`sudo sed -i 's/^#\\s*user_allow_other/user_allow_other/' /etc/fuse.conf`) "
            "or pass fallback_to_private=True / --no-allow-other."
        )
    return False, f"user_allow_other not enabled in {fuse_conf}; falling back to private FUSE mount"


def ensure_private_mount_parent(mountpoint: str | Path) -> Path:
    """Ensure the parent directory of `mountpoint` exists and has strict `0700` host permissions."""
    mp = Path(mountpoint).resolve()
    parent = mp.parent
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(parent, 0o700)
    return parent


def validate_mountpoint(store: Store, mountpoint: str | Path, *, allow_other: bool = False) -> Path:
    """Validate that `mountpoint` is an empty directory separate from store & CAS."""
    mp = Path(mountpoint).resolve(strict=True)
    if not mp.is_dir() or any(mp.iterdir()):
        raise ValueError(f"mountpoint must be an empty directory: {mp}")
    if store.path.is_relative_to(mp) or store.cas.root.is_relative_to(mp):
        raise ValueError("mountpoint must be separate from store database and CAS")
    if allow_other:
        parent_mode = stat.S_IMODE(mp.parent.stat().st_mode)
        if parent_mode & 0o077:
            raise PermissionError(
                f"mountpoint parent {mp.parent} must be mode 0700 when allow_other=True (got {oct(parent_mode)})"
            )
    return mp


class Driver(FUSE):
    """libfuse3 FUSE subclass bridging mfusepy 3.1.1 fuse3-specific callbacks."""

    def rename_fuse_3(self, old: bytes, new: bytes, flags: int) -> int:
        if flags & ~1:
            fail(errno.EOPNOTSUPP, os.fsdecode(old))
        self.operations.view.rename(os.fsdecode(old), os.fsdecode(new), self.operations.pid(), noreplace=bool(flags))
        return 0

    def chmod_fuse_3(self, path: bytes | None, mode: int, fip: Any) -> int:
        self.operations.view.metadata(
            os.fsdecode(path) if path else None,
            self.operations.pid(),
            permissions=mode,
            fh=(fip.contents.fh or None) if fip else None,
        )
        return 0

    def utimens_fuse_3(self, path: bytes | None, buf: Any, fip: Any) -> int:
        mtime = time.time_ns()
        if buf:
            stamp = buf.contents.modtime
            if stamp.tv_nsec == (1 << 30) - 2:  # UTIME_OMIT
                return 0
            if stamp.tv_nsec != (1 << 30) - 1:  # UTIME_NOW
                mtime = stamp.tv_sec * 10**9 + stamp.tv_nsec
        self.operations.view.metadata(
            os.fsdecode(path) if path else None,
            self.operations.pid(),
            mtime=mtime,
            fh=(fip.contents.fh or None) if fip else None,
        )
        return 0

    def truncate_fuse_3(self, path: bytes | None, length: int, fip: Any) -> int:
        return self.ftruncate(path, length, fip)


class Workspace(Operations):
    """FUSE Operations adapter delegating all POSIX operations to `pf_core.view.View`."""

    use_ns = True

    def __init__(self, view: View, uid: int, gid: int) -> None:
        self.view = view
        self.uid = uid
        self.gid = gid

    def pid(self) -> int:
        return int(fuse_get_context()[2])

    def init_with_config(self, conn: Any, config: Any) -> None:
        if conn is not None and getattr(conn, "capable", 0) & FUSE_CAP_ATOMIC_O_TRUNC:
            conn.want |= FUSE_CAP_ATOMIC_O_TRUNC
        config.nullpath_ok = True
        config.hard_remove = True
        config.use_ino = True
        config.kernel_cache = False
        config.auto_cache = False
        config.attr_timeout = config.entry_timeout = config.negative_timeout = 0

    @staticmethod
    def _extract_fh(fi_or_fh: Any) -> int | None:
        if fi_or_fh is None:
            return None
        if hasattr(fi_or_fh, "fh"):
            return int(fi_or_fh.fh) if fi_or_fh.fh else None
        return int(fi_or_fh) if fi_or_fh else None

    def getattr(self, path: str, fh: Any = None) -> dict[str, int]:
        row, nlink = self.view.getattr_info(path, self._extract_fh(fh))
        mode = int(row["mode"])
        size = int(row["size"])
        mtime_ns = int(row["mtime_ns"])
        ctime_ns = int(row.get("ctime_ns", mtime_ns))
        return {
            "st_ino": int(row["inode"]),
            "st_mode": mode,
            "st_size": size,
            "st_blocks": compute_st_blocks(mode, size, raw_blocks=row.get("st_blocks")),
            "st_blksize": 4096,
            "st_nlink": int(nlink),
            "st_uid": self.uid,
            "st_gid": self.gid,
            "st_mtime": mtime_ns,
            "st_ctime": ctime_ns,
            "st_atime": mtime_ns,
        }

    def readdir(self, path: str, fh: Any) -> list[tuple[str, dict[str, int], int]]:
        row = self.view.node(path, self._extract_fh(fh))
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
        for name, ino, mode in self.view.children_entries(dir_key):
            result.append((name, {"st_ino": ino, "st_mode": mode}, 0))
        return result

    def opendir(self, path: str) -> int:
        return self.view.opendir(path, self.pid())

    def releasedir(self, path: str, fh: Any) -> int:
        self.view.releasedir(self._extract_fh(fh))
        return 0

    def create(self, path: str, mode: int, fi: Any = None) -> int:
        flags = int(fi.flags) if (fi is not None and hasattr(fi, "flags")) else 0
        fh = self.view.create(path, stat.S_IFREG | stat.S_IMODE(mode), self.pid(), flags=flags)
        if fi is not None and hasattr(fi, "fh"):
            fi.fh = fh
            fi.keep_cache = 0
            return 0
        return fh

    def open(self, path: str, fi: Any) -> int:
        if hasattr(fi, "flags"):
            fh, keep_cache = self.view.open_with_cache(path, fi.flags, self.pid())
            fi.fh = fh
            fi.keep_cache = 1 if keep_cache else 0
            return 0
        return self.view.open(path, fi, self.pid())

    def read(self, path: str, size: int, offset: int, fh: Any) -> bytes:
        return self.view.read(self._extract_fh(fh) or 0, size, offset, self.pid())

    def write(self, path: str, data: bytes, offset: int, fh: Any) -> int:
        return self.view.write(self._extract_fh(fh) or 0, data, offset, self.pid())

    def truncate(self, path: str, length: int, fh: Any = None) -> int:
        self.view.truncate(path, length, self.pid(), self._extract_fh(fh))
        return 0

    def unlink(self, path: str) -> int:
        self.view.unlink(path, self.pid())
        return 0

    def rename(self, old: str, new: str) -> int:
        self.view.rename(old, new, self.pid())
        return 0

    def mkdir(self, path: str, mode: int) -> int:
        self.view.create(path, stat.S_IFDIR | stat.S_IMODE(mode), self.pid())
        return 0

    def rmdir(self, path: str) -> int:
        self.view.unlink(path, self.pid(), directory=True)
        return 0

    def readlink(self, path: str) -> str:
        return self.view.readlink(path)

    def symlink(self, target: str, source: str) -> int:
        self.view.create(target, stat.S_IFLNK | 0o777, self.pid(), os.fsencode(source))
        return 0

    def link(self, target: str, source: str) -> int:
        self.view.link(target=target, source=source, pid=self.pid())
        return 0

    def chmod(self, path: str, mode: int) -> int:
        self.view.metadata(path, self.pid(), permissions=mode)
        return 0

    def chown(self, path: str, uid: int, gid: int) -> int:
        if uid not in (-1, self.uid) or gid not in (-1, self.gid):
            fail(errno.EPERM, path)
        return 0

    def utimens(self, path: str, times: tuple[int, int] | None = None) -> int:
        self.view.metadata(path, self.pid(), mtime=time.time_ns() if times is None else times[1])
        return 0

    def flush(self, path: str, fh: Any) -> int:
        self.view.flush(self._extract_fh(fh) or 0, self.pid())
        return 0

    def release(self, path: str, fh: Any) -> int:
        self.view.release(self._extract_fh(fh) or 0, self.pid())
        return 0

    def destroy(self, path: str) -> None:
        self.view.destroy()

    def fsync(self, path: str, datasync: int, fh: Any) -> int:
        self.view.fsync(self._extract_fh(fh) or 0, self.pid())
        return 0

    def statfs(self, path: str) -> dict[str, int]:
        st = os.statvfs(self.view.store.path)
        return {
            name: getattr(st, name)
            for name in ("f_bsize", "f_frsize", "f_blocks", "f_bfree", "f_bavail", "f_files", "f_ffree", "f_namemax")
        }


# ---------------------------------------------------------------------------
# Lightweight AF_UNIX control server for CPR command boundaries on live mounts
# ---------------------------------------------------------------------------


class _ControlServer:
    """Background UDS JSON-line server allowing host runner to control a mounted `View`."""

    def __init__(self, view: View, sock_path: Path) -> None:
        self.view = view
        self.sock_path = sock_path
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.sock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.sock_path.unlink(missing_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o600)
        srv.listen(8)
        srv.settimeout(0.2)
        self._sock = srv
        self._thread = threading.Thread(target=self._serve_loop, name="pf-mount-ctl", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._sock is not None:
            with suppress(OSError):
                self._sock.close()
        self.sock_path.unlink(missing_ok=True)

    def _serve_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                self._handle_conn(conn)

    def _handle_conn(self, conn: socket.socket) -> None:
        op: Any = None
        try:
            raw = b""
            while b"\n" not in raw and len(raw) < 65536:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                raw += chunk
            if not raw.strip():
                return
            req = json.loads(raw.decode("utf-8"))
            op = req.get("op")
            if op == "ping":
                resp: dict[str, Any] = {"ok": True, "session": self.view.session}
            elif op == "begin_command":
                cid = self.view.begin_command(req.get("command_id"))
                resp = {"ok": True, "command_id": cid}
            elif op == "end_command":
                res = self.view.end_command(req.get("command_id"))
                resp = {"ok": True, "result": res.to_dict()}
            elif op == "checkpoint":
                from .checkpoints import Projection

                options = req["options"]
                if "transform" in options:
                    options["transform"] = Projection(**options["transform"])
                resp = {"ok": True, "result": self.view.capture_checkpoint(**options)}
            elif op == "current":
                from .current import view_request

                resp = {"ok": True, "result": view_request(self.view, req["session"], **req["params"])}
            elif op == "freeze":
                self.view.freeze_all()
                resp = {"ok": True}
            elif op == "reload_policy":
                self.view.reload_policy()
                resp = {"ok": True}
            elif op == "stats":
                resp = {"ok": True, "stats": self.view.stats()}
            else:
                resp = {"ok": False, "error": f"unknown control op: {op!r}"}
        except Exception as exc:
            logger.exception("FUSE control request %r failed (session=%s)", op, self.view.session)
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        with suppress(OSError):
            conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))


def capture_via_control(sock_path: str | Path, options: dict) -> str | list[dict]:
    from dataclasses import asdict

    from .checkpoints import error

    if "transform" in options:
        options["transform"] = asdict(options["transform"])
    resp = send_control_request(sock_path, {"op": "checkpoint", "options": options})
    if not resp.get("ok"):
        message = resp.get("error", "")
        if message.startswith("HistoryError: "):
            raise error(message.split(": ", 1)[1])
        raise error()
    return resp["result"]


def send_control_request(sock_path: str | Path, payload: dict[str, Any], *, timeout: float = 120.0) -> dict[str, Any]:
    """Send a single JSON-line control request to a running `pf_core.mount` daemon."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(sock_path))
        sock.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    return json.loads(b"".join(chunks).decode("utf-8"))


# ---------------------------------------------------------------------------
# Synchronous mount / serve API
# ---------------------------------------------------------------------------


def serve(
    store: Store,
    session: str,
    mountpoint: str | Path,
    *,
    uid: int | None = None,
    gid: int | None = None,
    allow_other: bool | None = False,
    fallback_to_private: bool = True,
    control_sock: str | Path | None = None,
    auto_gc: bool = True,
    prefer_reflink: bool = True,
    shared_target_prefix: str | Path | None = None,
) -> None:
    """Serve `session` from `store` on `mountpoint` using Linux libfuse3 (blocking)."""
    if fuse_version_major != 3 or not sys.platform.startswith("linux"):
        raise ValueError("Linux libfuse3 is required")

    effective_allow_other, warning = resolve_allow_other(allow_other, fallback_to_private=fallback_to_private)
    if warning:
        print(f"warning: {warning}", file=sys.stderr)

    mp = validate_mountpoint(store, mountpoint, allow_other=effective_allow_other)
    eff_uid = os.getuid() if uid is None else int(uid)
    eff_gid = os.getgid() if gid is None else int(gid)
    view = View(
        store,
        session,
        auto_gc=auto_gc,
        prefer_reflink=prefer_reflink,
        shared_target_prefix=shared_target_prefix,
    )

    ctl: _ControlServer | None = None
    lock_path = store.mount_lock_path(session)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if control_sock is not None:
                ctl = _ControlServer(view, Path(control_sock))
                ctl.start()
            Driver(
                Workspace(view, eff_uid, eff_gid),
                str(mp),
                raw_fi=True,
                foreground=True,
                nothreads=True,
                default_permissions=True,
                allow_other=effective_allow_other,
                nosuid=True,
                nodev=True,
            )
        finally:
            if ctl is not None:
                ctl.stop()
            view.destroy()


def unmount_path(mountpoint: str | Path, *, lazy_fallback: bool = True) -> None:
    """Unmount a FUSE mountpoint cleanly using `fusermount3 -u`."""
    mp = str(Path(mountpoint).resolve())
    fm = shutil.which("fusermount3") or shutil.which("fusermount") or "fusermount3"
    proc = subprocess.run([fm, "-u", mp], capture_output=True, text=True, timeout=15.0, check=False)
    if proc.returncode != 0 and lazy_fallback:
        subprocess.run([fm, "-uz", mp], capture_output=True, text=True, timeout=15.0, check=False)


class MountedSession:
    """Subprocess-backed real libfuse3 session mount with CPR control RPC."""

    def __init__(
        self,
        database: str | Path,
        session: str,
        mountpoint: str | Path,
        *,
        uid: int | None = None,
        gid: int | None = None,
        allow_other: bool | None = False,
        fallback_to_private: bool = True,
        host_task_policy_path: str | Path | None = None,
        sessions_root: str | Path | None = None,
        control_sock: str | Path | None = None,
        auto_gc: bool = True,
        ready_timeout: float = 10.0,
        shared_target_prefix: str | Path | None = None,
    ) -> None:
        self.database = Path(database).resolve()
        self.session = session
        self.mountpoint = Path(mountpoint).resolve()
        self.uid = os.getuid() if uid is None else int(uid)
        self.gid = os.getgid() if gid is None else int(gid)
        self.allow_other = allow_other
        self.fallback_to_private = fallback_to_private
        self.host_task_policy_path = Path(host_task_policy_path).resolve() if host_task_policy_path else None
        self.sessions_root = Path(sessions_root).resolve() if sessions_root else None
        self.shared_target_prefix: str | None = (
            os.fspath(shared_target_prefix) if shared_target_prefix is not None else None
        )
        effective_sessions_root = (
            self.sessions_root if self.sessions_root is not None else (self.database.parent / "sessions")
        )
        self.control_sock = (
            Path(control_sock).resolve()
            if control_sock is not None
            else (self.database.parent / "sessions" / session / "mount-ctl.sock")
        )
        self.log_path: Path = effective_sessions_root / session / "mount.log"
        self.auto_gc = auto_gc
        self.ready_timeout = ready_timeout
        self._proc: subprocess.Popen[bytes] | None = None

    def _read_log_tail(self, *, start_offset: int = 0, max_bytes: int = 8192) -> str:
        try:
            with self.log_path.open("rb") as fp:
                fp.seek(0, os.SEEK_END)
                size = fp.tell()
                begin = max(start_offset, size - max_bytes)
                if begin < 0 or begin > size:
                    begin = max(0, size - max_bytes)
                fp.seek(begin)
                return fp.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def start(self) -> MountedSession:
        effective_allow, _ = resolve_allow_other(self.allow_other, fallback_to_private=self.fallback_to_private)
        if effective_allow:
            ensure_private_mount_parent(self.mountpoint)
        self.mountpoint.mkdir(mode=0o755, parents=True, exist_ok=True)
        parent_dev = os.stat(self.mountpoint.parent).st_dev

        cmd: list[str] = [
            sys.executable,
            "-m",
            "pf_core.mount",
            str(self.database),
            self.session,
            str(self.mountpoint),
            "--uid",
            str(self.uid),
            "--gid",
            str(self.gid),
            "--control-sock",
            str(self.control_sock),
        ]
        if effective_allow:
            cmd.append("--allow-other")
        else:
            cmd.append("--no-allow-other")
        if self.host_task_policy_path is not None:
            cmd.extend(["--policy-file", str(self.host_task_policy_path)])
        if self.sessions_root is not None:
            cmd.extend(["--sessions-root", str(self.sessions_root)])
        if self.shared_target_prefix is not None:
            cmd.extend(["--shared-target-prefix", self.shared_target_prefix])
        if not self.auto_gc:
            cmd.append("--no-auto-gc")

        self.log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.log_path.open("ab") as log_fh:
            log_offset = log_fh.tell()
            self._proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

        try:
            deadline = time.monotonic() + self.ready_timeout
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    rc = self._proc.returncode
                    tail = self._read_log_tail(start_offset=log_offset)
                    self._proc = None
                    raise RuntimeError(
                        f"pf_core.mount exited prematurely (rc={rc}): log={self.log_path} output={tail!r}"
                    )
                try:
                    cur_dev = os.stat(self.mountpoint).st_dev
                except OSError:
                    cur_dev = parent_dev
                if cur_dev != parent_dev and self.control_sock.exists():
                    try:
                        ping = send_control_request(self.control_sock, {"op": "ping"}, timeout=1.0)
                        if ping.get("ok"):
                            return self
                    except OSError:
                        pass
                time.sleep(0.05)

            tail = self._read_log_tail(start_offset=log_offset)
            self.stop()
            raise TimeoutError(
                f"Timed out waiting for libfuse3 mount at {self.mountpoint} (log={self.log_path})"
                + (f": output={tail!r}" if tail else "")
            )
        except BaseException:
            if self._proc is not None:
                self.stop()
            raise

    def stop(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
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

    def __enter__(self) -> MountedSession:
        return self.start()

    def __exit__(self, *exc: object) -> bool:
        self.stop()
        return False

    def _ctl(self, payload: dict[str, Any]) -> dict[str, Any]:
        resp = send_control_request(self.control_sock, payload)
        if not resp.get("ok"):
            raise RuntimeError(f"FUSE control error for {payload.get('op')!r}: {resp.get('error')}")
        return resp

    def begin_command(self, command_id: str | None = None) -> str:
        return str(self._ctl({"op": "begin_command", "command_id": command_id})["command_id"])

    def end_command(self, command_id: str | None = None) -> dict[str, Any]:
        return dict(self._ctl({"op": "end_command", "command_id": command_id})["result"])

    def capture_checkpoint(self, **options: Any) -> str | list[dict]:
        return capture_via_control(self.control_sock, options)

    def current_workspace(self, session: str, **params: Any) -> dict:
        return self._ctl(dict(op="current", session=session, params=params))["result"]

    def freeze(self) -> None:
        self._ctl({"op": "freeze"})

    def reload_policy(self) -> None:
        self._ctl({"op": "reload_policy"})

    def stats(self) -> dict[str, Any]:
        return dict(self._ctl({"op": "stats"})["stats"])


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        prog="python -m pf_core.mount",
        description="Mount a ProvenanceFS v2 session via Linux libfuse3.",
    )
    parser.add_argument("database", help="Path to store.sqlite3")
    parser.add_argument("session", help="Session ID to mount")
    parser.add_argument("mountpoint", help="Empty host directory mountpoint")
    parser.add_argument("--uid", type=int, default=os.getuid(), help="Owner UID reported by FUSE")
    parser.add_argument("--gid", type=int, default=os.getgid(), help="Owner GID reported by FUSE")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--allow-other", dest="allow_other", action="store_true", default=False)
    group.add_argument("--no-allow-other", dest="allow_other", action="store_false")
    parser.add_argument("--strict-allow-other", action="store_true", help="Fail instead of falling back if user_allow_other is disabled")
    parser.add_argument("--policy-file", type=Path, default=None, help="Host-injected task pf.toml path")
    parser.add_argument("--sessions-root", type=Path, default=None, help="Override sessions root directory")
    parser.add_argument("--control-sock", type=Path, default=None, help="Optional AF_UNIX control socket for CPR commands")
    parser.add_argument(
        "--shared-target-prefix",
        type=str,
        default=None,
        help="Override virtual symlink target prefix for [shared] paths (e.g. container bind-mount path)",
    )
    parser.add_argument("--no-auto-gc", action="store_true", help="Disable automatic CAS GC on freeze/unlink")
    args = parser.parse_args(argv)

    host_policy: PolicyLayer | Path | None = args.policy_file
    store = Store(args.database, sessions_root=args.sessions_root, host_task_policy=host_policy)
    with closing(store):
        serve(
            store,
            args.session,
            args.mountpoint,
            uid=args.uid,
            gid=args.gid,
            allow_other=args.allow_other,
            fallback_to_private=not args.strict_allow_other,
            control_sock=args.control_sock,
            auto_gc=not args.no_auto_gc,
            shared_target_prefix=args.shared_target_prefix,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
