"""Host and real Docker integration tests for the pure C11 static toolchain (pf, board, pf-fsop)."""

from __future__ import annotations

import contextlib
import json
import os
import select
import shutil
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from pf_core.contracts import (
    BOARD_RPC_DIR,
    CONTAINER_BIN_DIR,
    MAX_AT_BASE_STDIN_BYTES,
    PF_RPC_DIR,
    RPC_SCHEMA_VERSION,
    RpcCancelFrame,
    RpcRequestFrame,
    RpcResponseFrame,
    parse_rpc_client_frame,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "native"
BUILD_DIR = NATIVE_DIR / "build"
PF_BIN = BUILD_DIR / "pf"
BOARD_BIN = BUILD_DIR / "board"
FSOP_BIN = BUILD_DIR / "pf-fsop"

PYTHONLESS_IMAGE = "swe-milestone-preflight/busybox:1.37.0"
PYTHON_IMAGE = "swe-milestone/scikit-learn_scikit-learn_1.5.2_1.6.0__base-offline:v1.0.2"


def _bind_unix(sock: socket.socket, path: Path) -> None:
    raw = os.fsencode(str(path))
    if len(raw) <= 104:
        sock.bind(str(path))
        return
    dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        sock.bind(f"/proc/self/fd/{dfd}/{path.name}")
    finally:
        os.close(dfd)


def _read_line(conn: socket.socket) -> tuple[bytes, bytes]:
    buf = bytearray()
    while True:
        chunk = conn.recv(65536)
        if not chunk:
            return bytes(buf), b""
        buf.extend(chunk)
        nl = buf.find(b"\n")
        if nl >= 0:
            return bytes(buf[: nl + 1]), bytes(buf[nl + 1 :])


class StubRpcServer:
    """Real AF_UNIX line-delimited JSON RPC server implementing pf.rpc.v2 for tests."""

    def __init__(
        self,
        sock_path: Path,
        handler: Callable[[RpcRequestFrame, threading.Event, list[RpcCancelFrame], socket.socket], RpcResponseFrame | None],
        *,
        socket_mode: int = 0o666,
    ) -> None:
        self.sock_path = sock_path
        self.handler = handler
        self.socket_mode = socket_mode
        self.requests: list[RpcRequestFrame] = []
        self.cancels: list[RpcCancelFrame] = []
        self.request_received = threading.Event()
        self.cancel_received = threading.Event()
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._workers: list[threading.Thread] = []
        self._lock = threading.Lock()

    def start(self) -> StubRpcServer:
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        self.sock_path.unlink(missing_ok=True)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        _bind_unix(sock, self.sock_path)
        os.chmod(self.sock_path, self.socket_mode)
        sock.listen(16)
        sock.settimeout(0.1)
        self._sock = sock
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        for w in list(self._workers):
            w.join(timeout=3.0)
        self.sock_path.unlink(missing_ok=True)

    def __enter__(self) -> StubRpcServer:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            worker = threading.Thread(target=self._handle_conn, args=(conn,), daemon=True)
            self._workers.append(worker)
            worker.start()

    def _handle_conn(self, conn: socket.socket) -> None:
        cancel_ev = threading.Event()
        done_ev = threading.Event()
        local_cancels: list[RpcCancelFrame] = []
        with conn:
            conn.settimeout(5.0)
            line, leftover = _read_line(conn)
            if not line:
                return
            frame = parse_rpc_client_frame(line)
            if not isinstance(frame, RpcRequestFrame):
                return
            with self._lock:
                self.requests.append(frame)
            self.request_received.set()
            conn.settimeout(None)

            def _watch() -> None:
                pending = bytearray(leftover)
                if b"\n" in pending:
                    try:
                        cf = parse_rpc_client_frame(bytes(pending.split(b"\n", 1)[0]))
                        if isinstance(cf, RpcCancelFrame):
                            local_cancels.append(cf)
                            with self._lock:
                                self.cancels.append(cf)
                            cancel_ev.set()
                            self.cancel_received.set()
                            return
                    except ValueError:
                        pass
                poller = select.poll()
                fd = conn.fileno()
                if fd < 0:
                    return
                poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
                while not done_ev.is_set() and not self._stop.is_set():
                    events = poller.poll(20)
                    if not events:
                        continue
                    for _, revents in events:
                        if revents & select.POLLIN:
                            try:
                                chunk = conn.recv(4096, socket.MSG_DONTWAIT)
                            except (BlockingIOError, OSError):
                                continue
                            if not chunk:
                                cancel_ev.set()
                                return
                            pending.extend(chunk)
                            while b"\n" in pending:
                                raw_l, rest = pending.split(b"\n", 1)
                                pending = bytearray(rest)
                                try:
                                    cf = parse_rpc_client_frame(bytes(raw_l))
                                except ValueError:
                                    continue
                                if isinstance(cf, RpcCancelFrame):
                                    local_cancels.append(cf)
                                    with self._lock:
                                        self.cancels.append(cf)
                                    cancel_ev.set()
                                    self.cancel_received.set()
                                    return
                        if revents & (select.POLLHUP | select.POLLERR):
                            cancel_ev.set()
                            return

            watcher = threading.Thread(target=_watch, daemon=True)
            watcher.start()
            try:
                resp = self.handler(frame, cancel_ev, local_cancels, conn)
            finally:
                done_ev.set()
                watcher.join(timeout=1.0)
            if resp is not None:
                with contextlib.suppress(OSError):
                    conn.sendall(resp.to_jsonl())


def _has_docker_image(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    proc = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


@pytest.fixture(scope="module", autouse=True)
def built_binaries() -> dict[str, Path]:
    proc = subprocess.run(
        ["make", "-C", str(NATIVE_DIR), "all"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"make failed:\n{proc.stdout}\n{proc.stderr}"
    return {"pf": PF_BIN, "board": BOARD_BIN, "pf-fsop": FSOP_BIN}


# ---------------------------------------------------------------------------
# 1. Build speed, static ELF & zero dynamic dependency verification
# ---------------------------------------------------------------------------


def test_clean_build_under_two_seconds_and_static_elf() -> None:
    subprocess.run(["make", "-C", str(NATIVE_DIR), "clean"], check=True, capture_output=True)
    jobs = max(1, os.cpu_count() or 1)
    t0 = time.monotonic()
    proc = subprocess.run(
        ["make", "-C", str(NATIVE_DIR), f"-j{jobs}", "all"],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, f"clean build failed:\n{proc.stdout}\n{proc.stderr}"
    assert elapsed < 2.0, f"clean build took {elapsed:.3f}s (expected < 2.0s)"

    for binary in (PF_BIN, BOARD_BIN, FSOP_BIN):
        assert binary.is_file()
        file_out = subprocess.run(["file", str(binary)], capture_output=True, text=True, check=True).stdout
        assert "ELF" in file_out and "statically linked" in file_out, f"unexpected file output: {file_out}"

        ldd_proc = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
        combined = (ldd_proc.stdout + ldd_proc.stderr).lower()
        assert ldd_proc.returncode != 0 or "not a dynamic executable" in combined or "statically linked" in combined
        assert ".so" not in combined, f"dynamic library leaked into {binary}: {combined}"

        for flag in ("-v", "-V", "--version"):
            vproc = subprocess.run([str(binary), flag], capture_output=True, text=True, check=True)
            assert vproc.stdout.strip() == "0.2.0"


# ---------------------------------------------------------------------------
# 2. Host AF_UNIX RPC tests for `pf`
# ---------------------------------------------------------------------------


def test_pf_rpc_roundtrip_env_unicode_and_large_payload(tmp_path: Path) -> None:
    sock_path = tmp_path / "pf.sock"
    big_out = ("line-payload-中文-🚀\n" * 4000)  # > 80 KiB to test multi-chunk reads

    def handler(req: RpcRequestFrame, _cancel: threading.Event, _cfs: list[RpcCancelFrame], _c: socket.socket) -> RpcResponseFrame:
        return RpcResponseFrame(
            exit_code=7,
            stdout=big_out,
            stderr="warn: test stderr\n",
        )

    with StubRpcServer(sock_path, handler) as srv:
        env = {
            **os.environ,
            "PF_RPC_SOCK": str(sock_path),
            "PF_ATTEMPT_ID": "att-42",
            "PF_SESSION_ID": "sess-alpha",
            "PF_WORKER_ID": "worker-1",
        }
        proc = subprocess.run(
            [str(PF_BIN), "status", "--json", "foo bar"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    assert proc.returncode == 7
    assert proc.stdout == big_out
    assert proc.stderr == "warn: test stderr\n"
    assert len(srv.requests) == 1
    req = srv.requests[0]
    assert req.schema_version == RPC_SCHEMA_VERSION
    assert req.argv == ("status", "--json", "foo bar")
    assert req.cwd == str(tmp_path)
    assert req.attempt_id == "att-42"
    assert req.session_id == "sess-alpha"
    assert req.worker_id == "worker-1"
    assert req.stdin_b64 is None


def test_pf_rpc_decodes_json_unicode_surrogates_and_long_socket_path(tmp_path: Path) -> None:
    # Build a socket path guaranteed > 110 bytes to exercise /proc/self/fd fallback.
    deep_dir = tmp_path / ("very_long_segment_" * 7)
    deep_dir.mkdir(parents=True)
    sock_path = deep_dir / "pf.sock"
    assert len(os.fsencode(str(sock_path))) > 110

    def handler(req: RpcRequestFrame, _cancel: threading.Event, _cfs: list[RpcCancelFrame], conn: socket.socket) -> RpcResponseFrame | None:
        # Send ensure_ascii=True JSON containing \uXXXX + UTF-16 surrogate pair.
        raw = json.dumps(
            {
                "schema_version": RPC_SCHEMA_VERSION,
                "exit_code": 0,
                "stdout": "中文测试 🚀\n",
                "stderr": "",
                "cancelled": False,
            },
            ensure_ascii=True,
        ) + "\n"
        conn.sendall(raw.encode("ascii"))
        return None

    with StubRpcServer(sock_path, handler):
        proc = subprocess.run(
            [str(PF_BIN), "log"],
            env={**os.environ, "PF_RPC_SOCK": str(sock_path)},
            capture_output=True,
            text=True,
            check=False,
        )
    assert proc.returncode == 0
    assert proc.stdout == "中文测试 🚀\n"


def test_pf_at_base_bounded_stdin_success_and_overflow(tmp_path: Path) -> None:
    sock_path = tmp_path / "pf.sock"
    sample_stdin = b"hello\x00world\n" + (b"A" * 65536)

    def handler(req: RpcRequestFrame, _cancel: threading.Event, _cfs: list[RpcCancelFrame], _c: socket.socket) -> RpcResponseFrame:
        decoded = req.decode_stdin()
        assert decoded == sample_stdin
        return RpcResponseFrame(exit_code=0, stdout=f"received {len(decoded)} bytes\n")

    with StubRpcServer(sock_path, handler) as srv:
        proc = subprocess.run(
            [str(PF_BIN), "run", "--at-base", "--", "cat"],
            input=sample_stdin,
            env={**os.environ, "PF_RPC_SOCK": str(sock_path)},
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0
        assert proc.stdout == f"received {len(sample_stdin)} bytes\n".encode()
        assert len(srv.requests) == 1
        assert srv.requests[0].decode_stdin() == sample_stdin

        # Exceeding MAX_AT_BASE_STDIN_BYTES (512 KiB) must fail locally with exit 2.
        oversized = b"X" * (MAX_AT_BASE_STDIN_BYTES + 1)
        over_text = subprocess.run(
            [str(PF_BIN), "run", "--at-base", "--", "cat"],
            input=oversized,
            env={**os.environ, "PF_RPC_SOCK": str(sock_path)},
            capture_output=True,
            check=False,
        )
        assert over_text.returncode == 2
        assert b"512 KiB" in over_text.stderr
        assert len(srv.requests) == 1  # Not sent to host

        over_json = subprocess.run(
            [str(PF_BIN), "--json", "run", "--at-base", "--", "cat"],
            input=oversized,
            env={**os.environ, "PF_RPC_SOCK": str(sock_path)},
            capture_output=True,
            check=False,
        )
        assert over_json.returncode == 2
        payload = json.loads(over_json.stdout.decode("utf-8"))
        assert "512 KiB" in payload["error"]
        assert "hint" in payload


def test_pf_non_at_base_does_not_block_on_open_stdin_pipe(tmp_path: Path) -> None:
    sock_path = tmp_path / "pf.sock"

    def handler(req: RpcRequestFrame, _cancel: threading.Event, _cfs: list[RpcCancelFrame], _c: socket.socket) -> RpcResponseFrame:
        return RpcResponseFrame(exit_code=0, stdout="ok\n")

    with StubRpcServer(sock_path, handler) as srv:
        proc = subprocess.Popen(
            [str(PF_BIN), "status"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "PF_RPC_SOCK": str(sock_path)},
            text=True,
        )
        try:
            # Leave proc.stdin open and unwritten; `pf status` must finish without blocking on stdin.
            assert proc.wait(timeout=3.0) == 0
            assert proc.stdout is not None
            assert proc.stdout.read() == "ok\n"
            assert len(srv.requests) == 1
            assert srv.requests[0].stdin_b64 is None
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()


@pytest.mark.parametrize(
    ("sig", "reply_on_cancel", "expected_rc"),
    [
        (signal.SIGTERM, True, 143),
        (signal.SIGINT, False, 130),
    ],
)
def test_pf_signal_safe_cancellation_and_pollhup(
    tmp_path: Path,
    sig: signal.Signals,
    reply_on_cancel: bool,
    expected_rc: int,
) -> None:
    sock_path = tmp_path / f"pf_cancel_{sig.value}.sock"

    def handler(
        req: RpcRequestFrame,
        cancel_ev: threading.Event,
        local_cancels: list[RpcCancelFrame],
        _conn: socket.socket,
    ) -> RpcResponseFrame | None:
        cancel_ev.wait(timeout=5.0)
        if reply_on_cancel:
            return RpcResponseFrame(exit_code=expected_rc, stdout="", stderr="cancelled by host\n", cancelled=True)
        # Close connection immediately (POLLHUP) without sending a response frame.
        return None

    with StubRpcServer(sock_path, handler) as srv:
        proc = subprocess.Popen(
            [str(PF_BIN), "run", "--", "sleep", "60"],
            env={**os.environ, "PF_RPC_SOCK": str(sock_path), "PF_ATTEMPT_ID": "att-cancel"},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert srv.request_received.wait(timeout=3.0), "stub server never received request"
        proc.send_signal(sig)
        stdout, stderr = proc.communicate(timeout=5.0)

    assert srv.cancel_received.wait(timeout=1.0), "stub server never received RpcCancelFrame"
    assert len(srv.cancels) == 1
    assert srv.cancels[0].cancel is True
    assert srv.cancels[0].signal == int(sig)
    assert proc.returncode == expected_rc
    if reply_on_cancel:
        assert "cancelled by host" in stderr
    else:
        assert stdout == ""


def test_pf_cancel_grace_timeout_exits_cleanly_when_server_hangs(tmp_path: Path) -> None:
    sock_path = tmp_path / "pf_hang.sock"
    release_server = threading.Event()

    def handler(
        req: RpcRequestFrame,
        cancel_ev: threading.Event,
        _local_cancels: list[RpcCancelFrame],
        _conn: socket.socket,
    ) -> RpcResponseFrame | None:
        # Deliberately ignore cancel and wait until test tears down.
        release_server.wait(timeout=10.0)
        return None

    with StubRpcServer(sock_path, handler) as srv:
        proc = subprocess.Popen(
            [str(PF_BIN), "run", "--", "sleep", "60"],
            env={**os.environ, "PF_RPC_SOCK": str(sock_path)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert srv.request_received.wait(timeout=3.0)
        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        _out, _err = proc.communicate(timeout=5.0)
        elapsed = time.monotonic() - t0
        release_server.set()

    assert srv.cancel_received.wait(timeout=1.0)
    assert proc.returncode == 128 + int(signal.SIGTERM)
    assert 1.8 <= elapsed <= 3.5, f"expected ~2.0s grace timeout, got {elapsed:.2f}s"


def test_pf_unreachable_socket_returns_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.sock"
    proc = subprocess.run(
        [str(PF_BIN), "status"],
        env={**os.environ, "PF_RPC_SOCK": str(missing)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "host RPC unavailable" in proc.stderr


# ---------------------------------------------------------------------------
# 3. Host AF_UNIX RPC tests for `board`
# ---------------------------------------------------------------------------


def test_board_rpc_all_actions_and_axi_validation(tmp_path: Path) -> None:
    sock_path = tmp_path / "board.sock"

    def handler(req: RpcRequestFrame, _cancel: threading.Event, _cfs: list[RpcCancelFrame], _c: socket.socket) -> RpcResponseFrame:
        action = req.argv[0] if req.argv else "<bare>"
        if "--json" in req.argv:
            body = json.dumps({"action": action, "argv": list(req.argv), "worker_id": req.worker_id}) + "\n"
        else:
            body = f"ok: {' '.join(req.argv)}\n"
        return RpcResponseFrame(exit_code=0, stdout=body)

    env = {
        **os.environ,
        "PF_BOARD_SOCK": str(sock_path),
        "PF_SESSION_ID": "sess-board",
        "PF_WORKER_ID": "w-2",
        "PF_ATTEMPT_ID": "att-9",
    }

    with StubRpcServer(sock_path, handler) as srv:
        # Bare `board` and `board --json` forward verbatim so host decides `status` (v2) vs `list` (v1).
        bare = subprocess.run([str(BOARD_BIN)], env=env, capture_output=True, text=True, check=True)
        assert bare.stdout == "ok: \n"

        bare_json = subprocess.run([str(BOARD_BIN), "--json"], env=env, capture_output=True, text=True, check=True)
        assert json.loads(bare_json.stdout)["argv"] == ["--json"]

        # `--help` is forwarded to host RPC when connected so host returns authoritative protocol help.
        help_rpc = subprocess.run([str(BOARD_BIN), "--help"], env=env, capture_output=True, text=True, check=True)
        assert help_rpc.stdout == "ok: --help\n"

        action_invocations = [
            ["status"],
            ["status", "--notes", "20", "--full"],
            ["note", "Parser API ready", "--json"],
            ["wait", "-m", "waiting for peer"],
            ["ready", "-m", "published", "--json"],
            ["wake", "w1", "-m", "recheck edge case"],
            ["finalize", "--epoch", "1", "--json"],
            ["list", "--status", "all"],
            ["show", "t1", "--json"],
            ["post", "Legacy task"],
        ]
        for argv in action_invocations:
            proc = subprocess.run([str(BOARD_BIN), *argv], env=env, capture_output=True, text=True, check=True)
            if "--json" in argv:
                parsed = json.loads(proc.stdout)
                assert parsed["action"] == argv[0]
                assert parsed["worker_id"] == "w-2"
            else:
                assert proc.stdout == f"ok: {' '.join(argv)}\n"

        assert len(srv.requests) == 3 + len(action_invocations)
        for req in srv.requests:
            assert req.schema_version == RPC_SCHEMA_VERSION
            assert req.session_id == "sess-board"
            assert req.worker_id == "w-2"
            assert req.attempt_id == "att-9"

    # Explicit free protocol rejects `--worker` locally before connecting (exit 2).
    bad_worker = subprocess.run(
        [str(BOARD_BIN), "--worker", "w2", "ready", "--json"],
        env={**env, "PF_BOARD_PROTOCOL": "free"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_worker.returncode == 2
    assert json.loads(bad_worker.stdout)["error_code"] == "worker_override_forbidden"

    # Offline help falls back to free-collab by default (zero claim-board terms) and legacy when requested.
    offline_env = {**env, "PF_BOARD_SOCK": str(tmp_path / "missing.sock")}
    offline_env.pop("PF_BOARD_PROTOCOL", None)
    for help_argv in (["--help"], ["status", "--help"], ["note", "--help"], ["wait", "--help"], ["ready", "--help"], ["wake", "--help"], ["finalize", "--help"]):
        hproc = subprocess.run([str(BOARD_BIN), *help_argv], env=offline_env, capture_output=True, text=True, check=True)
        assert "usage:" in hproc.stdout
        for legacy_word in ("claim", "release", "[INTEGRATION]", "board post"):
            assert legacy_word not in hproc.stdout

    legacy_env = {**offline_env, "PF_BOARD_PROTOCOL": "legacy"}
    for help_argv in (["--help"], ["list", "--help"], ["show", "--help"], ["post", "--help"]):
        hproc = subprocess.run([str(BOARD_BIN), *help_argv], env=legacy_env, capture_output=True, text=True, check=True)
        assert "usage:" in hproc.stdout

    # Socket unreachable produces structured AXI error on stdout (exit 1).
    unreach = subprocess.run(
        [str(BOARD_BIN), "status", "--json"],
        env=offline_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert unreach.returncode == 1
    assert "host RPC unavailable" in json.loads(unreach.stdout)["error"]


# ---------------------------------------------------------------------------
# 4. Host `pf-fsop` unit & edge-case tests
# ---------------------------------------------------------------------------


def test_fsop_read_write_edit_search_glob_and_json_stdin(tmp_path: Path) -> None:
    # --- write_file (atomic + creates parents + preserves mode + no temp leftovers) ---
    target = tmp_path / "nested" / "app.py"
    w = subprocess.run(
        [str(FSOP_BIN), "write_file", str(target), "--content", "alpha = 1\nbeta = 2\nalpha = 1\n", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    wdata = json.loads(w.stdout)
    assert wdata["bytes_written"] == len("alpha = 1\nbeta = 2\nalpha = 1\n")
    assert not list(target.parent.glob(".pf-fsop.tmp.*"))
    os.chmod(target, 0o750)

    # --no-parents fails cleanly when parent does not exist
    no_par = subprocess.run(
        [str(FSOP_BIN), "write_file", str(tmp_path / "no_such_dir" / "f.txt"), "--content", "x", "--no-parents", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert no_par.returncode == 1
    assert "error" in json.loads(no_par.stdout)

    # --- read_file (pagination, byte limit, binary detection, AXI text) ---
    r_json = subprocess.run(
        [str(FSOP_BIN), "read_file", str(target), "--start-line", "2", "--limit", "1", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    rdata = json.loads(r_json.stdout)
    assert rdata["output"] == "2\tbeta = 2\n"
    assert rdata["start_line"] == 2
    assert rdata["end_line"] == 2
    assert rdata["total_lines"] == 3
    assert rdata["has_more"] is True
    assert rdata["truncated"] is False

    r_trunc = subprocess.run(
        [str(FSOP_BIN), "read_file", str(target), "--max-bytes", "15", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    rtdata = json.loads(r_trunc.stdout)
    assert rtdata["truncated"] is True
    assert rtdata["end_line"] == 1

    r_axi = subprocess.run(
        [str(FSOP_BIN), "read_file", str(target), "--limit", "2"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "1\talpha = 1\n2\tbeta = 2\n" in r_axi.stdout
    assert "help: Run `pf-fsop read_file" in r_axi.stdout

    bin_file = tmp_path / "blob.bin"
    bin_file.write_bytes(b"\x7fELF\x00\x01\x02\x03")
    r_bin = subprocess.run([str(FSOP_BIN), "read_file", str(bin_file), "--json"], capture_output=True, text=True, check=False)
    assert r_bin.returncode == 1
    assert json.loads(r_bin.stdout)["error_code"] == "binary_file"

    # --- edit_file (ambiguous conflict, not_found hint, single exact, replace_all, mode preserved) ---
    e_ambig = subprocess.run(
        [str(FSOP_BIN), "edit_file", str(target), "--old", "alpha = 1", "--new", "alpha = 9", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert e_ambig.returncode == 1
    ambig_data = json.loads(e_ambig.stdout)
    assert ambig_data["error_code"] == "ambiguous"
    assert ambig_data["match_count"] == 2
    assert ambig_data["match_lines"] == [1, 3]
    assert target.read_text() == "alpha = 1\nbeta = 2\nalpha = 1\n"

    e_miss = subprocess.run(
        [str(FSOP_BIN), "edit_file", str(target), "--old", "beta = 2\nmissing_line", "--new", "x", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert e_miss.returncode == 1
    miss_data = json.loads(e_miss.stdout)
    assert miss_data["error_code"] == "not_found"
    assert "Closest line(s)" in miss_data["error"]
    assert "2" in miss_data["error"]

    e_all = subprocess.run(
        [str(FSOP_BIN), "edit_file", str(target), "--old", "alpha = 1", "--new", "alpha = 9", "--replace-all", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(e_all.stdout)["replacements"] == 2
    assert target.read_text() == "alpha = 9\nbeta = 2\nalpha = 9\n"
    assert (target.stat().st_mode & 0o777) == 0o750

    # Atomic multi-hunk rollback via --json-stdin: hunk #1 matches, hunk #2 fails -> file unchanged!
    rollback_req = json.dumps(
        {
            "tool": "edit_file",
            "args": {
                "path": str(target),
                "edits": [
                    {"old": "beta = 2", "new": "beta = 999"},
                    {"old": "NO_SUCH_TEXT", "new": "oops"},
                ],
            },
        }
    )
    rb = subprocess.run(
        [str(FSOP_BIN), "--json-stdin"],
        input=rollback_req,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rb.returncode == 1
    assert "Edit #2" in json.loads(rb.stdout)["error"]
    assert "beta = 2" in target.read_text()

    # Atomic multi-hunk success via --json-stdin
    multi_ok = json.dumps(
        [
            "edit_file",
            {
                "path": str(target),
                "edits": [
                    {"old": "beta = 2", "new": "beta = 42"},
                    {"old": "alpha = 9", "new": "alpha = 10", "replace_all": True},
                ],
            },
        ]
    )
    mok = subprocess.run(
        [str(FSOP_BIN), "--json-stdin"],
        input=multi_ok,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(mok.stdout)["replacements"] == 3
    assert target.read_text() == "alpha = 10\nbeta = 42\nalpha = 10\n"

    # --- search_files & glob_files skipping Tier 3 noise directories ---
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "mod.c").write_text("int func_10(void) {\n    // literal a[0]+(b)*\n    return 10;\n}\n")
    (tmp_path / "src" / "mod.h").write_text("int func_10(void);\n")
    for noise in (".git", "__pycache__", "node_modules", ".pytest_cache", "target", "build"):
        nd = tmp_path / noise
        nd.mkdir()
        (nd / "junk.c").write_text("int func_99(void) { return 99; } // a[0]+(b)*\n")

    # Regex search with context & glob filter
    s_rx = subprocess.run(
        [str(FSOP_BIN), "search_files", "func_[0-9]+", "--path", str(tmp_path), "--glob", "*.{c,h}", "-C", "1", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    sdata = json.loads(s_rx.stdout)
    assert sdata["matches"] == 2
    assert "mod.c:1:" in sdata["output"]
    assert "mod.c-2-" in sdata["output"]
    assert "mod.h:1:" in sdata["output"]
    for noise in (".git", "__pycache__", "node_modules", ".pytest_cache", "target", "build"):
        assert noise not in sdata["output"]

    # Literal search with regex metacharacters + case-insensitive
    s_lit = subprocess.run(
        [str(FSOP_BIN), "search_files", "LITERAL A[0]+(B)*", "--path", str(tmp_path), "-F", "-i", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    ldata = json.loads(s_lit.stdout)
    assert ldata["matches"] == 1
    assert "mod.c:2:" in ldata["output"]

    # Definitive empty state in AXI text mode
    s_empty = subprocess.run(
        [str(FSOP_BIN), "search_files", "NEVER_MATCHES_XYZ", "--path", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "matches: 0 matches found" in s_empty.stdout

    # glob_files with ** and brace expansion, skipping Tier 3 dirs
    g_res = subprocess.run(
        [str(FSOP_BIN), "glob_files", "**/*.{c,h}", "--path", str(tmp_path), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    gdata = json.loads(g_res.stdout)
    assert gdata["count"] == 2
    assert gdata["total_matches"] == 2
    assert gdata["output"].splitlines() == [f"{tmp_path}/src/mod.c", f"{tmp_path}/src/mod.h"]

    # Unknown flag rejected loudly with exit 2
    bad = subprocess.run(
        [str(FSOP_BIN), "read_file", str(target), "--unknown-flag"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
    assert "unknown or incomplete flag" in bad.stdout


# ---------------------------------------------------------------------------
# 5. Real Docker container integration tests (Python-less AND Python-present)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_docker_image(PYTHONLESS_IMAGE), reason=f"Docker image {PYTHONLESS_IMAGE} unavailable")
def test_docker_pythonless_container_pf_board_and_fsop(tmp_path: Path) -> None:
    """Verify pf, board, and pf-fsop inside a true Python-less container (BusyBox)."""
    # 1. Confirm container truly has NO python3
    chk = subprocess.run(
        ["docker", "run", "--rm", PYTHONLESS_IMAGE, "sh", "-c", "command -v python3 || command -v python || echo NO_PYTHON"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert chk.stdout.strip() == "NO_PYTHON"

    # Prepare host-mounted sockets and app workspace
    pf_sock_dir = tmp_path / "pf-rpc"
    board_sock_dir = tmp_path / "board-rpc"
    app_dir = tmp_path / "app"
    pf_sock_dir.mkdir()
    board_sock_dir.mkdir()
    app_dir.mkdir()
    os.chmod(tmp_path, 0o755)
    os.chmod(pf_sock_dir, 0o777)
    os.chmod(board_sock_dir, 0o777)
    os.chmod(app_dir, 0o777)

    (app_dir / "main.txt").write_text("line1\nhello_container\nline3\n")
    (app_dir / "main.txt").chmod(0o644)
    for noise in (".git", "__pycache__", "node_modules", ".pytest_cache", "target", "build"):
        nd = app_dir / noise
        nd.mkdir()
        (nd / "skip.txt").write_text("hello_container\n")

    # Root-owned secret & writable user subdir for non-root USER test
    user_work = app_dir / "work"
    user_work.mkdir()
    os.chmod(user_work, 0o777)

    def pf_handler(
        req: RpcRequestFrame,
        cancel_ev: threading.Event,
        _cfs: list[RpcCancelFrame],
        _conn: socket.socket,
    ) -> RpcResponseFrame | None:
        if req.argv and req.argv[0] == "wait-cancel":
            cancel_ev.wait(timeout=5.0)
            return RpcResponseFrame(exit_code=143, stdout="", stderr="container-cancelled\n", cancelled=True)
        decoded = req.decode_stdin()
        info = {
            "argv": list(req.argv),
            "cwd": req.cwd,
            "attempt_id": req.attempt_id,
            "session_id": req.session_id,
            "worker_id": req.worker_id,
            "stdin_text": decoded.decode("utf-8") if decoded is not None else None,
        }
        return RpcResponseFrame(exit_code=0, stdout=json.dumps(info) + "\n")

    def board_handler(
        req: RpcRequestFrame,
        _cancel: threading.Event,
        _cfs: list[RpcCancelFrame],
        _conn: socket.socket,
    ) -> RpcResponseFrame:
        return RpcResponseFrame(
            exit_code=0,
            stdout=json.dumps({"action": req.argv[0], "argv": list(req.argv), "worker_id": req.worker_id}) + "\n",
        )

    pf_sock = pf_sock_dir / "pf.sock"
    board_sock = board_sock_dir / "board.sock"

    with StubRpcServer(pf_sock, pf_handler) as pf_srv, StubRpcServer(board_sock, board_handler) as board_srv:
        common_mounts = [
            "-v", f"{BUILD_DIR}:{CONTAINER_BIN_DIR}:ro",
            "-v", f"{pf_sock_dir}:{PF_RPC_DIR}",
            "-v", f"{board_sock_dir}:{BOARD_RPC_DIR}",
            "-v", f"{app_dir}:/app",
            "-w", "/app",
            "-e", "PF_ATTEMPT_ID=att-bb-1",
            "-e", "PF_SESSION_ID=sess-bb-1",
            "-e", "PF_WORKER_ID=worker-bb",
        ]

        # Test pf roundtrip, pf run --at-base stdin_b64, board actions, and pf-fsop ops
        script = r"""
set -eu
PF=/e2e_workspace/bin/pf
BOARD=/e2e_workspace/bin/board
FSOP=/e2e_workspace/bin/pf-fsop

echo "===PF_STATUS==="
"$PF" status --json
echo "===PF_AT_BASE==="
printf 'base-stdin-payload' | "$PF" run --at-base -- cat
echo "===BOARD_LIST==="
"$BOARD" list --json
echo "===BOARD_POST==="
"$BOARD" post "Zero python task" --json
echo "===BOARD_CLAIM==="
"$BOARD" claim t1 --json
echo "===BOARD_DONE==="
"$BOARD" done t1 --json
echo "===BOARD_FINALIZE==="
"$BOARD" finalize --json
echo "===FSOP_READ_APP==="
"$FSOP" read_file /app/main.txt --json
echo "===FSOP_READ_ETC==="
"$FSOP" read_file /etc/hostname --json
echo "===FSOP_WRITE==="
printf 'dup\nkeep\ndup\n' | "$FSOP" write_file /app/work/created.txt --content-stdin --json
echo "===FSOP_EDIT_CONFLICT==="
if "$FSOP" edit_file /app/work/created.txt --old "dup" --new "one" --json; then
    echo "UNEXPECTED_SUCCESS"
    exit 99
fi
echo "===FSOP_EDIT_OK==="
"$FSOP" edit_file /app/work/created.txt --old "keep" --new "updated" --json
echo "===FSOP_SEARCH_REGEX==="
"$FSOP" search_files "hello_[a-z]+" --path /app --json
echo "===FSOP_SEARCH_LITERAL==="
"$FSOP" search_files "updated" --path /app/work -F --json
echo "===FSOP_GLOB==="
"$FSOP" glob_files "**/*.txt" --path /app --json
"""
        run = subprocess.run(
            ["docker", "run", "--rm", *common_mounts, PYTHONLESS_IMAGE, "sh", "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert run.returncode == 0, f"BusyBox container script failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"

        sections: dict[str, str] = {}
        current = ""
        for line in run.stdout.splitlines():
            if line.startswith("===") and line.endswith("==="):
                current = line.strip("=")
                sections[current] = ""
            elif current:
                sections[current] += line + "\n"

        pf_status = json.loads(sections["PF_STATUS"])
        assert pf_status["argv"] == ["status", "--json"]
        assert pf_status["cwd"] == "/app"
        assert pf_status["attempt_id"] == "att-bb-1"
        assert pf_status["session_id"] == "sess-bb-1"
        assert pf_status["worker_id"] == "worker-bb"

        pf_at_base = json.loads(sections["PF_AT_BASE"])
        assert pf_at_base["stdin_text"] == "base-stdin-payload"

        assert json.loads(sections["BOARD_LIST"])["action"] == "list"
        assert json.loads(sections["BOARD_POST"])["action"] == "post"
        assert json.loads(sections["BOARD_CLAIM"])["action"] == "claim"
        assert json.loads(sections["BOARD_DONE"])["action"] == "done"
        assert json.loads(sections["BOARD_FINALIZE"])["action"] == "finalize"
        assert len(board_srv.requests) == 5

        assert "2\thello_container\n" in json.loads(sections["FSOP_READ_APP"])["output"]
        assert json.loads(sections["FSOP_READ_ETC"])["total_lines"] >= 1
        assert json.loads(sections["FSOP_WRITE"])["bytes_written"] == len("dup\nkeep\ndup\n")
        assert json.loads(sections["FSOP_EDIT_CONFLICT"])["error_code"] == "ambiguous"
        assert json.loads(sections["FSOP_EDIT_OK"])["replacements"] == 1
        assert (app_dir / "work" / "created.txt").read_text() == "dup\nupdated\ndup\n"

        s_rx = json.loads(sections["FSOP_SEARCH_REGEX"])
        assert s_rx["matches"] == 1
        assert "/app/main.txt:2:hello_container" in s_rx["output"]
        assert "node_modules" not in s_rx["output"]
        assert ".git" not in s_rx["output"]

        s_lit = json.loads(sections["FSOP_SEARCH_LITERAL"])
        assert s_lit["matches"] == 1
        assert "created.txt:2:updated" in s_lit["output"]

        g_out = json.loads(sections["FSOP_GLOB"])
        assert g_out["count"] == 2
        assert sorted(g_out["output"].splitlines()) == ["/app/main.txt", "/app/work/created.txt"]

        # Test SIGTERM cancellation across container boundary
        cancel_script = r"""
/e2e_workspace/bin/pf wait-cancel &
PID=$!
sleep 0.3
kill -TERM "$PID"
wait "$PID"
"""
        c_run = subprocess.run(
            ["docker", "run", "--rm", *common_mounts, PYTHONLESS_IMAGE, "sh", "-c", cancel_script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert c_run.returncode == 143
        assert "container-cancelled" in c_run.stderr
        assert pf_srv.cancel_received.wait(timeout=1.0)
        assert any(c.signal == int(signal.SIGTERM) for c in pf_srv.cancels)

        # Test non-root USER permission enforcement inside container
        # Create root-owned 0600 secret & 0755 dir inside container, then drop to uid 65534 (nobody) via su/setpriv or two steps.
        perm_script = r"""
set -eu
FSOP=/e2e_workspace/bin/pf-fsop
mkdir -p /tmp/locked_dir /tmp/anticheat
echo "top-secret" > /tmp/secret.txt
chmod 0600 /tmp/secret.txt
chmod 0755 /tmp/locked_dir
echo "hidden" > /tmp/anticheat/flag.txt
chmod 0111 /tmp/anticheat
mkdir -p /tmp/nobody_ok
chmod 0777 /tmp/nobody_ok

su -s /bin/sh nobody -c '
FSOP=/e2e_workspace/bin/pf-fsop
echo "===READ_SECRET==="
"$FSOP" read_file /tmp/secret.txt --json || echo "RC=$?"
echo "===WRITE_LOCKED==="
"$FSOP" write_file /tmp/locked_dir/pwn.txt --content "no" --json || echo "RC=$?"
echo "===READ_ETC_NOBODY==="
"$FSOP" read_file /etc/hostname --json
echo "===WRITE_OK_NOBODY==="
printf 'allowed\n' | "$FSOP" write_file /tmp/nobody_ok/ok.txt --content-stdin --json
echo "===GLOB_ANTICHEAT==="
"$FSOP" glob_files "**/*" --path /tmp/anticheat --json
'
"""
        p_run = subprocess.run(
            ["docker", "run", "--rm", "-v", f"{BUILD_DIR}:{CONTAINER_BIN_DIR}:ro", PYTHONLESS_IMAGE, "sh", "-c", perm_script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_run.returncode == 0, f"non-root permission test failed:\n{p_run.stdout}\n{p_run.stderr}"
        p_sec: dict[str, list[str]] = {}
        cur = ""
        for line in p_run.stdout.splitlines():
            if line.startswith("===") and line.endswith("==="):
                cur = line.strip("=")
                p_sec[cur] = []
            elif cur:
                p_sec[cur].append(line)

        sec_err: dict[str, Any] = json.loads(p_sec["READ_SECRET"][0])
        assert sec_err["error_code"] == "permission_denied"
        assert p_sec["READ_SECRET"][1] == "RC=1"

        wr_err: dict[str, Any] = json.loads(p_sec["WRITE_LOCKED"][0])
        assert wr_err["error_code"] == "permission_denied"
        assert p_sec["WRITE_LOCKED"][1] == "RC=1"

        assert json.loads(p_sec["READ_ETC_NOBODY"][0])["total_lines"] >= 1
        assert json.loads(p_sec["WRITE_OK_NOBODY"][0])["bytes_written"] == 8
        # chmod 111 directory cannot be enumerated by non-root user
        assert json.loads(p_sec["GLOB_ANTICHEAT"][0])["total_matches"] == 0


@pytest.mark.skipif(not _has_docker_image(PYTHON_IMAGE), reason=f"Docker image {PYTHON_IMAGE} unavailable")
def test_docker_python_container_pf_board_and_fsop(tmp_path: Path) -> None:
    """Verify pf, board, and pf-fsop inside a real Python-equipped Debian/Ubuntu container."""
    pf_sock_dir = tmp_path / "pf-rpc"
    board_sock_dir = tmp_path / "board-rpc"
    pf_sock_dir.mkdir()
    board_sock_dir.mkdir()
    os.chmod(tmp_path, 0o755)
    os.chmod(pf_sock_dir, 0o777)
    os.chmod(board_sock_dir, 0o777)

    def echo_handler(
        req: RpcRequestFrame,
        _cancel: threading.Event,
        _cfs: list[RpcCancelFrame],
        _conn: socket.socket,
    ) -> RpcResponseFrame:
        return RpcResponseFrame(
            exit_code=0,
            stdout=json.dumps({"argv": list(req.argv), "attempt_id": req.attempt_id, "cwd": req.cwd}) + "\n",
        )

    with (
        StubRpcServer(pf_sock_dir / "pf.sock", echo_handler),
        StubRpcServer(board_sock_dir / "board.sock", echo_handler),
    ):
        script = r"""
set -eu
python3 --version >/dev/null
/e2e_workspace/bin/pf status --json
/e2e_workspace/bin/board list --json
/e2e_workspace/bin/pf-fsop read_file /etc/os-release --limit 5 --json
"""
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-v", f"{BUILD_DIR}:{CONTAINER_BIN_DIR}:ro",
                "-v", f"{pf_sock_dir}:{PF_RPC_DIR}",
                "-v", f"{board_sock_dir}:{BOARD_RPC_DIR}",
                "-e", "PF_ATTEMPT_ID=att-py-1",
                PYTHON_IMAGE,
                "sh",
                "-c",
                script,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Python container test failed:\n{proc.stdout}\n{proc.stderr}"
        lines = proc.stdout.strip().splitlines()
        assert len(lines) == 3
        assert json.loads(lines[0])["attempt_id"] == "att-py-1"
        assert json.loads(lines[1])["argv"] == ["list", "--json"]
        os_rel = json.loads(lines[2])
        assert os_rel["path"] == "/etc/os-release"
        assert os_rel["end_line"] >= 1
        assert "NAME=" in os_rel["output"]
