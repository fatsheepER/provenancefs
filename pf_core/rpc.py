"""Host AF_UNIX JSONL RPC server (`PFRpcServer`) speaking `pf.rpc.v2` to C11 static `pf`.

Wire protocol (`pf_core/contracts.py` & `native/common/pf_rpc.c`):
- Request line: `RpcRequestFrame` JSONL (`<= MAX_RPC_REQUEST_BYTES`)
- Optional cancel line while socket stays open: `RpcCancelFrame` (`{"cancel": true, ...}`)
  or abrupt client close (`POLLHUP` / EOF) triggers `cancel_event`.
- Response line: `RpcResponseFrame` JSONL (`exit_code`, `stdout`, `stderr`, `cancelled`).
"""

from __future__ import annotations

import contextlib
import os
import select
import socket
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable

from .contracts import (
    MAX_RPC_REQUEST_BYTES,
    RpcCancelFrame,
    RpcRequestFrame,
    RpcResponseFrame,
    parse_rpc_client_frame,
)


@runtime_checkable
class RpcRequestDispatcher(Protocol):
    def dispatch_request(
        self,
        req: RpcRequestFrame,
        *,
        cancel_event: threading.Event | None = None,
    ) -> RpcResponseFrame: ...


def _bind_unix_socket(sock: socket.socket, path: Path) -> None:
    """Bind AF_UNIX socket safely even when the absolute path exceeds Linux's 104-byte sun_path limit."""
    raw = os.fsencode(str(path))
    if len(raw) <= 104:
        sock.bind(str(path))
        return
    dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        sock.bind(f"/proc/self/fd/{dfd}/{path.name}")
    finally:
        os.close(dfd)


class PFRpcServer:
    """Line-delimited JSON AF_UNIX RPC server compatible with C11 static `native/build/pf`."""

    def __init__(
        self,
        sock_path: str | Path,
        dispatcher: RpcRequestDispatcher | None = None,
        *,
        session_dispatchers: Mapping[str, RpcRequestDispatcher] | None = None,
        dispatcher_factory: Callable[[str], RpcRequestDispatcher] | None = None,
        sock_mode: int = 0o600,
        dir_mode: int = 0o700,
    ) -> None:
        if dispatcher is None and session_dispatchers is None and dispatcher_factory is None:
            raise ValueError("PFRpcServer requires a dispatcher, session_dispatchers, or dispatcher_factory")
        self.sock_path = Path(sock_path)
        self.dispatcher = dispatcher
        self._session_dispatchers: dict[str, RpcRequestDispatcher] = dict(session_dispatchers or {})
        self._dispatcher_factory = dispatcher_factory
        self._sock_mode = int(sock_mode)
        self._dir_mode = int(dir_mode)
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._conn_lock = threading.Lock()
        self._conn_threads: set[threading.Thread] = set()

    def register_session(self, session_id: str, dispatcher: RpcRequestDispatcher) -> None:
        with self._lock:
            self._session_dispatchers[session_id] = dispatcher

    def unregister_session(self, session_id: str) -> None:
        with self._lock:
            self._session_dispatchers.pop(session_id, None)

    def _resolve_dispatcher(self, frame: RpcRequestFrame) -> RpcRequestDispatcher:
        if frame.session_id:
            with self._lock:
                found = self._session_dispatchers.get(frame.session_id)
                if found is not None:
                    return found
                if self._dispatcher_factory is not None:
                    created = self._dispatcher_factory(frame.session_id)
                    self._session_dispatchers[frame.session_id] = created
                    return created
        if self.dispatcher is not None:
            return self.dispatcher
        raise ValueError(f"no RPC dispatcher registered for session {frame.session_id!r}")

    def start(self) -> PFRpcServer:
        self.sock_path.parent.mkdir(mode=self._dir_mode, parents=True, exist_ok=True)
        os.chmod(self.sock_path.parent, self._dir_mode)
        self.sock_path.unlink(missing_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        _bind_unix_socket(srv, self.sock_path)
        os.chmod(self.sock_path, self._sock_mode)
        srv.listen(32)
        srv.settimeout(0.2)
        self._sock = srv
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve_loop, name="pf-rpc-server", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        self.sock_path.unlink(missing_ok=True)
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        with self._conn_lock:
            threads = list(self._conn_threads)
        cur = threading.current_thread()
        for t in threads:
            if t is not cur:
                t.join(timeout=5.0)

    def __enter__(self) -> PFRpcServer:
        return self.start()

    def __exit__(self, *exc: object) -> bool:
        self.stop()
        return False

    def _serve_loop(self) -> None:
        sock = self._sock
        if sock is None:
            return
        while not self._stop.is_set():
            try:
                conn, _ = sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            worker = threading.Thread(target=self._handle_conn, args=(conn,), name="pf-rpc-conn", daemon=True)
            with self._conn_lock:
                self._conn_threads.add(worker)
            worker.start()

    @staticmethod
    def _read_line(
        conn: socket.socket,
        limit: int = MAX_RPC_REQUEST_BYTES,
        *,
        stop_event: threading.Event | None = None,
    ) -> tuple[bytes, bytes] | None:
        buf = bytearray()
        deadline = time.monotonic() + 10.0
        conn.settimeout(0.2)
        while len(buf) <= limit:
            if stop_event is not None and stop_event.is_set():
                return None
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for PF RPC request line")
            try:
                chunk = conn.recv(4096)
            except TimeoutError:
                continue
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
        cur = threading.current_thread()
        try:
            with conn:
                try:
                    read_res = self._read_line(conn, stop_event=self._stop)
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
                    while not done_event.is_set():
                        if self._stop.is_set():
                            cancel_event.set()
                            return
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
                    target_dispatcher = self._resolve_dispatcher(frame)
                    resp = target_dispatcher.dispatch_request(frame, cancel_event=cancel_event)
                except Exception as exc:
                    resp = RpcResponseFrame(exit_code=1, stderr=f"pf: internal error: {exc}\n")
                finally:
                    done_event.set()
                    watcher.join(timeout=1.0)

                with contextlib.suppress(OSError):
                    conn.sendall(resp.to_jsonl())
        finally:
            with self._conn_lock:
                self._conn_threads.discard(cur)


# Backward-compatible alias used in earlier TB4-R1-2.2 code/tests.
PfRpcServer = PFRpcServer


def send_rpc_request(
    sock_path: str | Path,
    request: RpcRequestFrame,
    *,
    timeout: float = 30.0,
) -> RpcResponseFrame:
    """Send a single `RpcRequestFrame` to `PFRpcServer` over AF_UNIX and return `RpcResponseFrame`."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(sock_path))
        sock.sendall(request.to_jsonl())
        chunks: list[bytes] = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    raw = b"".join(chunks)
    if not raw.strip():
        raise ConnectionError(f"PF RPC server at {sock_path} closed without a response")
    line = raw.split(b"\n", 1)[0]
    return RpcResponseFrame.from_jsonl(line)


__all__ = [
    "PFRpcServer",
    "PfRpcServer",
    "RpcRequestDispatcher",
    "send_rpc_request",
]
