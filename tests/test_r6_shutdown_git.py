"""Regression tests for R6 P0/P1 runtime fixes:
- (A) P0: External SIGTERM (e.g. systemd KillMode=control-group) killing FUSE mount-ctl.sock
  and traced child processes simultaneously must produce clean `tool_cancelled` + `operator_stop`
  (with `active_tool` preserved for `--resume`), never fake `uncertain_tool` / `workspace_error`,
  while genuine non-shutdown workspace faults still report `uncertain_tool` + `workspace_error`.
- (B) P1: `_run_host_git()` and `GitRpcServer` safely handle non-UTF-8 binary output (e.g.
  `git show origin/main:<binary.npz|.pyc>`) and unexpected errors without crashing `pf-git-rpc-conn`.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
from pf_core.activity import ActivityRecorder, ControlSockBoundary
from pf_core.contracts import RpcRequestFrame, RpcResponseFrame
from pf_core.observer import TimeoutBudget, run_observed_command
from pf_core.store import Store
from pf_plugins.harbor.results import VerificationResult
from pf_runner.board import BoardService
from pf_runner.contracts import (
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    PauseReason,
    RunStatus,
    WorkerStatus,
)
from pf_runner.git_runtime import (
    GIT_SHIM_MARKER,
    GitRpcServer,
    _run_host_git,
    _worker_git_env,
)
from pf_runner.host_archive import archive, encode
from pf_runner.host_loop import (
    DEFAULT_HOST_NATIVE_BIN_DIR,
    LocalToolWorkspace,
    ToolCancelled,
    _run_fsop_json,
    _run_traced_shell,
    run_session,
)
from pf_runner.host_provider import Provider
from pf_runner.orchestrator import (
    MultiWorkerOrchestrator,
    RunConfig,
    _LivenessGuardedWorkspace,
    _SignalSafeEvent,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_provider() -> Provider:
    return Provider(
        provider="mock",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        model="deepseek-v4.1-flash",
        api_key_env="PF_TEST_API_KEY",
        reasoning_effort="high",
        context_window=200_000,
        protocol="chat_completions",
        allow_insecure_local=True,
    )


def _make_tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": encode(args)},
    }


def _make_fake_task_dir(tmp_path: Path) -> Path:
    task_dir = tmp_path / "fake-task"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Solve the R6 shutdown regression task.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path, *, workdir: str = "/app") -> Any:
    return SimpleNamespace(
        slug="r6-shutdown-task",
        task_dir=task_dir,
        instruction_text="Solve the R6 shutdown regression task.",
        workdir=workdir,
        artifacts=(),
    )


class _FakeAdapter:
    def __init__(self, spec: Any) -> None:
        self._spec = spec

    def load_task(self, _task_dir: Path) -> Any:
        return self._spec

    def verify_workspace(self, *_args: Any, **_kwargs: Any) -> VerificationResult:
        return VerificationResult(
            exit_code=0,
            reward=1.0,
            verified=True,
            ctrf_passed=1,
            ctrf_failed=0,
            ctrf_skipped=0,
            ctrf_total=1,
        )


class _FakeMountCtlServer:
    """Minimal AF_UNIX server emulating `mount-ctl.sock` that can be abruptly unlinked."""

    def __init__(self, sock_path: Path) -> None:
        self.sock_path = sock_path
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self.begin_calls = 0
        self.end_calls = 0

    def start(self) -> _FakeMountCtlServer:
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        self.sock_path.unlink(missing_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        srv.listen(16)
        srv.settimeout(0.05)
        self._sock = srv
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                raw = conn.recv(65536)
                if not raw:
                    continue
                req = json.loads(raw.decode("utf-8").strip())
                op = req.get("op")
                if op == "begin_command":
                    self.begin_calls += 1
                    resp = {"ok": True, "command_id": req.get("command_id") or f"cmd-{self.begin_calls}"}
                elif op == "end_command":
                    self.end_calls += 1
                    resp = {
                        "ok": True,
                        "result": {
                            "command_id": req.get("command_id") or "cmd",
                            "frozen_paths": [],
                            "version_ids": {},
                            "written_paths": [],
                            "renamed_paths": [],
                            "unlinked_paths": [],
                        },
                    }
                else:
                    resp = {"ok": False, "error": f"unknown op: {op}"}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    def kill_abruptly(self) -> None:
        """Simulate `python -m pf_core.mount` killed by systemd SIGTERM (socket unlinked)."""
        self._stop.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        self.sock_path.unlink(missing_ok=True)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def _send_git_rpc(sock_path: Path, frame: RpcRequestFrame) -> RpcResponseFrame:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(15.0)
        sock.connect(str(sock_path))
        sock.sendall(frame.to_jsonl())
        chunks: list[bytes] = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    return RpcResponseFrame.from_jsonl(b"".join(chunks))


# ---------------------------------------------------------------------------
# (A) P0: External SIGTERM + disappearing FUSE mount-ctl.sock regression tests
# ---------------------------------------------------------------------------


def test_signal_safe_event_reentrant_set() -> None:
    ev = _SignalSafeEvent()
    assert isinstance(ev, threading.Event)
    assert not ev.is_set()
    # Acquire the underlying condition lock on the current thread and call `.set()`,
    # simulating a signal interrupting the main thread while inside `.set()`.
    with ev._cond:
        ev.set()
    assert ev.is_set()


def test_observer_marks_cancelled_when_child_killed_externally_by_sigterm(tmp_path: Path) -> None:
    """When external SIGTERM kills the traced child before poll loop sends SIGTERM,
    `cancel_event.is_set()` must still yield `ObservedCommandResult.cancelled == True`."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    trace_bin = DEFAULT_HOST_NATIVE_BIN_DIR / "pf-trace"
    assert trace_bin.is_file(), "Build native binaries with `make -C native all` first"

    cancel_ev = threading.Event()
    pid_file = tmp_path / "child.pid"

    def _external_sigterm() -> None:
        deadline = time.monotonic() + 3.0
        while not pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert pid_file.is_file()
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        # Simulate systemd killing the traced process and signaling orchestrator together.
        cancel_ev.set()
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)

    killer = threading.Thread(target=_external_sigterm, daemon=True)
    killer.start()
    res = run_observed_command(
        ["/bin/sh", "-c", f"echo $$ > {pid_file}; exec sleep 30"],
        host_trace_path=tmp_path / "trace.jsonl",
        trace_bin=trace_bin,
        budget=TimeoutBudget(command_timeout_sec=30.0),
        cwd=ws_dir,
        workspace_root=str(ws_dir),
        cancel_event=cancel_ev,
    )
    killer.join(timeout=2.0)
    assert res.cancelled is True


def test_traced_shell_degrades_missing_ctl_sock_during_cancel_but_raises_normally(tmp_path: Path) -> None:
    """FUSE `mount-ctl.sock` vanishing during cancellation degrades to `ToolCancelled`;
    vanishing during normal (non-stopping) execution still raises `FileNotFoundError`."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "a.txt").write_text("hello\n", encoding="utf-8")
    trace_bin = DEFAULT_HOST_NATIVE_BIN_DIR / "pf-trace"
    assert trace_bin.is_file()

    store = Store.initialize(tmp_path / "store.sqlite3", ws_dir)
    try:
        store.dispatch("w1", worker_id="w1")

        # 1. Cancelled + mount-ctl.sock unlinked -> clean ToolCancelled (no FileNotFoundError escape).
        ctl_sock1 = tmp_path / "ctl1.sock"
        srv1 = _FakeMountCtlServer(ctl_sock1).start()
        try:
            recorder1 = ActivityRecorder(store, "w1", boundary=ControlSockBoundary(ctl_sock1))
            cancel_ev = threading.Event()

            def _kill_mount_and_cancel() -> None:
                time.sleep(0.15)
                srv1.kill_abruptly()
                cancel_ev.set()

            t = threading.Thread(target=_kill_mount_and_cancel, daemon=True)
            t.start()
            with pytest.raises(ToolCancelled):
                _run_traced_shell(
                    (),
                    "/bin/sh",
                    "sleep 30",
                    trace_bin=str(trace_bin),
                    host_trace_dir=tmp_path / "traces1",
                    container_trace_dir=None,
                    workspace_root=str(ws_dir),
                    cwd=ws_dir,
                    timeout_sec=30.0,
                    activity_recorder=recorder1,
                    cancel_event=cancel_ev,
                )
            t.join(timeout=2.0)
            assert srv1.begin_calls == 1
        finally:
            srv1.kill_abruptly()

        # 2. Non-cancelled + mount-ctl.sock unlinked -> genuine FileNotFoundError MUST NOT be swallowed!
        ctl_sock2 = tmp_path / "ctl2.sock"
        srv2 = _FakeMountCtlServer(ctl_sock2).start()
        try:
            recorder2 = ActivityRecorder(store, "w1", boundary=ControlSockBoundary(ctl_sock2))
            cancel_never = threading.Event()

            def _kill_mount_only() -> None:
                time.sleep(0.1)
                srv2.kill_abruptly()

            t2 = threading.Thread(target=_kill_mount_only, daemon=True)
            t2.start()
            with pytest.raises(FileNotFoundError):
                _run_traced_shell(
                    (),
                    "/bin/sh",
                    "sleep 0.3",
                    trace_bin=str(trace_bin),
                    host_trace_dir=tmp_path / "traces2",
                    container_trace_dir=None,
                    workspace_root=str(ws_dir),
                    cwd=ws_dir,
                    timeout_sec=10.0,
                    activity_recorder=recorder2,
                    cancel_event=cancel_never,
                )
            t2.join(timeout=2.0)
        finally:
            srv2.kill_abruptly()
    finally:
        store.close()


def test_boundary_write_file_degrades_ctl_sock_loss_on_cancel_only(tmp_path: Path) -> None:
    """`write_file`/`edit_file` boundary `end_command()` failure during cancellation raises
    `ToolCancelled`, while non-cancel failure still raises `FileNotFoundError`."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    slow_fsop = tmp_path / "slow-fsop.sh"
    slow_fsop.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
    os.chmod(slow_fsop, 0o755)

    ctl_sock = tmp_path / "write-ctl.sock"
    srv = _FakeMountCtlServer(ctl_sock).start()
    try:
        cancel_ev = threading.Event()
        lws = LocalToolWorkspace(
            ws_dir,
            fsop_bin=slow_fsop,
            trace_enabled=False,
            boundary=ControlSockBoundary(ctl_sock),
            cancel_event=cancel_ev,
        )

        def _trip() -> None:
            time.sleep(0.15)
            srv.kill_abruptly()
            cancel_ev.set()

        t = threading.Thread(target=_trip, daemon=True)
        t.start()
        with pytest.raises(ToolCancelled):
            lws.call("write_file", {"path": "x.txt", "content": "hi"})
        t.join(timeout=2.0)
    finally:
        srv.kill_abruptly()

    # Non-cancelled: missing control socket on begin_command raises FileNotFoundError.
    lws_err = LocalToolWorkspace(
        ws_dir,
        fsop_bin=slow_fsop,
        trace_enabled=False,
        boundary=ControlSockBoundary(tmp_path / "nonexistent.sock"),
        cancel_event=threading.Event(),
    )
    with pytest.raises(FileNotFoundError):
        lws_err.call("write_file", {"path": "x.txt", "content": "hi"})


def test_host_loop_converts_workspace_error_to_tool_cancelled_only_when_stopping(tmp_path: Path) -> None:
    """`_execute_next_tool` records `tool_cancelled` + `operator_stop` when `pause_requested()` is True,
    and keeps `uncertain_tool` + `workspace_error` when `pause_requested()` is False."""
    provider = _mock_provider()

    class _FailingWorkspace:
        identity = {"kind": "fake_failing"}

        def __init__(self, on_call: Callable[[], None] | None = None) -> None:
            self._on_call = on_call

        def call(self, _name: str, _args: dict[str, Any]) -> dict[str, Any]:
            if self._on_call is not None:
                self._on_call()
            raise FileNotFoundError(2, "No such file or directory", "/tmp/mount-ctl.sock")

    def _one_tool_transport(_prov: Provider, _sid: str, _body: str, obs: dict[str, Any]) -> dict[str, Any]:
        obs["http_status"] = 200
        obs["done"] = True
        obs["usage"] = {"prompt_tokens": 50, "completion_tokens": 10}
        return {
            "role": "assistant",
            "content": "running tool",
            "tool_calls": [_make_tool_call("tc-sock", "bash", {"command": "echo hi"})],
        }

    # Case 1: Stopping (pause_requested flips True as socket disappears) -> tool_cancelled + operator_stop.
    stopping = False

    def _flip_stop() -> None:
        nonlocal stopping
        stopping = True

    sess1 = tmp_path / "sess-stopping"
    state1 = run_session(
        sess1,
        provider,
        _FailingWorkspace(on_call=_flip_stop),
        task="test stop",
        transport=_one_tool_transport,
        wait=lambda _s: None,
        pause_requested=lambda: stopping,
        pause_reason_fn=lambda: str(PauseReason.OPERATOR_STOP),
    )
    assert state1["phase"] == "paused"
    assert state1["pause"] == str(PauseReason.OPERATOR_STOP)
    assert state1["active_tool"] is not None
    assert state1["active_tool"]["id"] == "tc-sock"
    with archive(sess1) as db:
        kinds1 = [r["kind"] for r in db.execute("SELECT kind FROM events ORDER BY id ASC")]
    assert "tool_cancelled" in kinds1
    assert "uncertain_tool" not in kinds1

    # Case 2: NOT stopping -> genuine workspace_error + uncertain_tool MUST be preserved.
    sess2 = tmp_path / "sess-real-fault"
    state2 = run_session(
        sess2,
        provider,
        _FailingWorkspace(),
        task="test genuine error",
        transport=_one_tool_transport,
        wait=lambda _s: None,
        pause_requested=lambda: False,
        pause_reason_fn=lambda: None,
    )
    assert state2["pause"] == str(PauseReason.WORKSPACE_ERROR)
    assert state2["active_tool"] is not None
    with archive(sess2) as db:
        kinds2 = [r["kind"] for r in db.execute("SELECT kind FROM events ORDER BY id ASC")]
    assert "uncertain_tool" in kinds2
    assert "tool_cancelled" not in kinds2


def test_liveness_guarded_workspace_converts_error_during_shutdown_even_when_container_alive() -> None:
    """When container is still alive in dockerd during systemd SIGTERM, `_LivenessGuardedWorkspace`
    must still convert host-side `FileNotFoundError` to `ToolCancelled` iff `is_stopping()` is True."""

    class _ErrInner:
        identity = {"kind": "mock_pf"}

        def call(self, _name: str, _args: dict[str, Any]) -> dict[str, Any]:
            raise FileNotFoundError(2, "No such file or directory", "/tmp/mount-ctl.sock")

    ws_stopping = _LivenessGuardedWorkspace(_ErrInner(), lambda: True, is_stopping=lambda: True)
    with pytest.raises(ToolCancelled):
        ws_stopping.call("bash", {"command": "echo hi"})

    ws_running = _LivenessGuardedWorkspace(_ErrInner(), lambda: True, is_stopping=lambda: False)
    with pytest.raises(FileNotFoundError):
        ws_running.call("bash", {"command": "echo hi"})


def test_orchestrator_real_sigterm_with_vanishing_ctl_sock_records_clean_operator_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end simulation of TB4-R1-4.2-PF-002 systemd SIGTERM:
    3 PF workers running traced bash commands when SIGTERM arrives on main thread AND
    all 3 FUSE `mount-ctl.sock` sockets vanish simultaneously (containers still alive).
    All 3 workers must land cleanly as `tool_cancelled` + `operator_stop` with `active_tool`
    preserved, zero `uncertain_tool` / `workspace_error` / `isolated`, and `--resume` succeeds."""
    trace_bin = DEFAULT_HOST_NATIVE_BIN_DIR / "pf-trace"
    assert trace_bin.is_file(), "Build native binaries with `make -C native all` first"

    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-pf-sigterm"
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "main.py").write_text("print('ok')\n", encoding="utf-8")

    store_db = tmp_path / "pf-store.sqlite3"
    ctl_servers: dict[str, _FakeMountCtlServer] = {}
    stores: dict[str, Store] = {}
    in_tool_events: dict[str, threading.Event] = {f"w{i}": threading.Event() for i in range(1, 4)}
    containers_alive: dict[str, bool] = {f"w{i}": True for i in range(1, 4)}

    class _FakePFRuntime:
        arm = Arm.PF

        def __init__(self, **_kwargs: Any) -> None:
            self._handles: dict[str, Any] = {}

        def workspace_prompt(self) -> str:
            return "PF workspace"

        def prepare(self, worker_ids: list[str]) -> None:
            if not store_db.is_file():
                s = Store.initialize(store_db, seed_dir)
                try:
                    for wid in worker_ids:
                        s.dispatch(wid, worker_id=wid)
                finally:
                    s.close()

        def start_worker(self, worker_id: str) -> Any:
            ws_dir = tmp_path / f"ws-{worker_id}"
            ws_dir.mkdir(exist_ok=True)
            ctl_sock = tmp_path / f"ctl-{worker_id}.sock"
            srv = _FakeMountCtlServer(ctl_sock).start()
            ctl_servers[worker_id] = srv
            st = Store(store_db)
            stores[worker_id] = st
            recorder = ActivityRecorder(st, worker_id, boundary=ControlSockBoundary(ctl_sock))

            base_ws = LocalToolWorkspace(
                ws_dir,
                trace_bin=trace_bin,
                trace_enabled=True,
                trace_dir=tmp_path / f"traces-{worker_id}",
                activity_recorder=recorder,
                boundary=ControlSockBoundary(ctl_sock),
            )

            class _SignalingWorkspace:
                identity = {"kind": "fake_pf_sigterm", "worker": worker_id}

                def configure_cancellation(
                    self,
                    *,
                    cancel_event: threading.Event | None = None,
                    wall_deadline: float | None = None,
                ) -> None:
                    base_ws.configure_cancellation(cancel_event=cancel_event, wall_deadline=wall_deadline)

                def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                    in_tool_events[worker_id].set()
                    return base_ws.call(name, arguments)

            handle = SimpleNamespace(
                worker_id=worker_id,
                container_name=f"fake-pf-{worker_id}",
                workspace=_SignalingWorkspace(),
                compaction_snapshot=lambda: "pf status ok",
                is_container_alive=lambda wid=worker_id: containers_alive[wid],
            )
            self._handles[worker_id] = handle
            return handle

        def stop_worker_containers(self, worker_ids: list[str]) -> None:
            for wid in worker_ids:
                containers_alive[wid] = False

        def stop_worker(self, worker_id: str, *, isolated: bool = False) -> None:
            _ = isolated
            containers_alive[worker_id] = False

        def checkpoint_state(self) -> None:
            pass

        def export_trunk(self, dest_dir: Path) -> Path:
            dest_dir.mkdir(parents=True, exist_ok=True)
            return dest_dir

        def close(self) -> None:
            for srv in list(ctl_servers.values()):
                srv.kill_abruptly()
            for st in list(stores.values()):
                st.close()
            stores.clear()

    monkeypatch.setattr(orch_mod, "PFRuntime", _FakePFRuntime)

    def _on_workers_ready(_handles: dict[str, Any]) -> None:
        # Pre-seed 2 open tasks so w2 and w3 release from cold-start barrier immediately too.
        board_db = run_dir / "board.sqlite3"
        b = BoardService(board_db)
        try:
            b.post_task("t1", desc="subtask 1", worker_id="w1")
            b.post_task("t2", desc="subtask 2", worker_id="w1")
        finally:
            b.close()

        def _fire_sigterm_and_kill_mounts() -> None:
            for ev in in_tool_events.values():
                assert ev.wait(timeout=10.0), "Timed out waiting for all 3 workers to enter bash tool"
            time.sleep(0.15)
            # Simulate systemd KillMode=control-group: FUSE mounts vanish AND orchestrator gets SIGTERM!
            for srv in list(ctl_servers.values()):
                srv.kill_abruptly()
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=_fire_sigterm_and_kill_mounts, daemon=True).start()

    def _transport_factory(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, _body: str, obs: dict[str, Any]) -> dict[str, Any]:
            obs["http_status"] = 200
            obs["done"] = True
            obs["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}
            return {
                "role": "assistant",
                "content": f"{wid} running long bash",
                "tool_calls": [_make_tool_call(f"tc-{wid}-1", "bash", {"command": "sleep 30"})],
            }

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-PF-099",
        provider=_mock_provider(),
        workers_count=3,
        wall_timeout_sec=120,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=10.0,
        transport_factory=_transport_factory,
        wait=lambda _s: None,
        on_workers_ready=_on_workers_ready,
    )

    result = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert result.run_state.status == RunStatus.PAUSED
    assert result.run_state.pause_reason == PauseReason.OPERATOR_STOP

    saved_state = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    assert saved_state["status"] == "paused"
    assert saved_state["pause_reason"] == "operator_stop"
    assert len(saved_state["workers"]) == 3
    for w_snap in saved_state["workers"]:
        assert w_snap["status"] == str(WorkerStatus.WAITING)
        assert w_snap["pause_reason"] == str(PauseReason.OPERATOR_STOP)

    for wid in ("w1", "w2", "w3"):
        sess_dir = run_dir / WORKERS_DIRNAME / wid
        assert (sess_dir / SESSION_DB_FILENAME).is_file()
        with archive(sess_dir) as db:
            ckpt = json.loads(db.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()[0])
            events = [(r["kind"], json.loads(r["detail"])) for r in db.execute("SELECT kind, detail FROM events ORDER BY id ASC")]
        assert ckpt["phase"] == "paused", f"{wid}: expected paused, got {ckpt['phase']}"
        assert ckpt["pause"] == str(PauseReason.OPERATOR_STOP), f"{wid}: expected operator_stop, got {ckpt['pause']}"
        assert ckpt["active_tool"] is not None
        assert ckpt["active_tool"]["id"] == f"tc-{wid}-1"
        kinds = [k for k, _ in events]
        assert "tool_cancelled" in kinds, f"{wid}: missing tool_cancelled in {kinds}"
        assert "uncertain_tool" not in kinds, f"{wid}: unexpected uncertain_tool in {kinds}"

    # Verify `--resume` recovers cleanly from all 3 workers' preserved active_tool!
    for wid in ("w1", "w2", "w3"):
        containers_alive[wid] = True

    def _resume_transport_factory(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
            parsed = json.loads(body)
            interrupted_msgs = [
                m for m in parsed["messages"] if m.get("role") == "tool" and m.get("tool_call_id") == f"tc-{wid}-1"
            ]
            assert len(interrupted_msgs) == 1
            assert "interrupted" in interrupted_msgs[0]["content"]
            obs["http_status"] = 200
            obs["done"] = True
            obs["usage"] = {"prompt_tokens": 110, "completion_tokens": 15}
            if wid == "w1":
                b = BoardService(run_dir / "board.sqlite3")
                try:
                    integ_id: str | None = None
                    for t_obj in b.list_tasks(limit=100):
                        if not t_obj.is_integration and str(t_obj.status) == "open":
                            b.claim_task(t_obj.id, worker_id="w1")
                            _, _, unlocked = b.complete_task(t_obj.id, worker_id="w1", summary="completed")
                            if unlocked is not None:
                                integ_id = unlocked.id
                    if integ_id is None:
                        for t_obj in b.list_tasks(limit=100):
                            if t_obj.is_integration:
                                integ_id = t_obj.id
                                break
                    assert integ_id is not None
                    b.claim_task(integ_id, worker_id="w1")
                    b.finalize(worker_id="w1", summary="resumed and done")
                finally:
                    b.close()
            return {"role": "assistant", "content": f"{wid} resumed cleanly"}

        return _send

    resume_cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-PF-099",
        provider=_mock_provider(),
        workers_count=3,
        wall_timeout_sec=60,
        resume=True,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
        transport_factory=_resume_transport_factory,
        wait=lambda _s: None,
    )
    resumed = MultiWorkerOrchestrator(resume_cfg, adapter=_FakeAdapter(spec)).run()
    assert resumed.run_state.status == RunStatus.COMPLETED


def test_run_fsop_json_raises_tool_cancelled_if_cancel_set_when_child_killed_externally(tmp_path: Path) -> None:
    """`_run_subprocess_cancellable` raises `ToolCancelled` even when external SIGTERM kills
    the subprocess before the poll loop observes `cancel_event.is_set()`."""
    pid_file = tmp_path / "fsop.pid"
    shim = tmp_path / "fsop-shim.sh"
    shim.write_text(f"#!/bin/sh\necho $$ > {pid_file}\nexec sleep 30\n", encoding="utf-8")
    os.chmod(shim, 0o755)
    cancel_ev = threading.Event()

    def _kill() -> None:
        deadline = time.monotonic() + 3.0
        while not pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        cancel_ev.set()
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)

    t = threading.Thread(target=_kill, daemon=True)
    t.start()
    with pytest.raises(ToolCancelled):
        _run_fsop_json((), str(shim), "read_file", {"path": "x"}, cwd=tmp_path, timeout_sec=30.0, cancel_event=cancel_ev)
    t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# (B) P1: Git arm binary output decoding & GitRpcServer thread safety
# ---------------------------------------------------------------------------


def test_run_host_git_and_git_rpc_server_handle_binary_show_output(tmp_path: Path) -> None:
    """`git show origin/main:<binary.npz|.pyc>` must decode with UTF-8 replacement without
    raising `UnicodeDecodeError` or crashing `pf-git-rpc-conn`."""
    bare_dir = tmp_path / "bare.git"
    wt_dir = tmp_path / "w2"
    env = _worker_git_env("w2")

    _run_host_git(["init", "--bare", str(bare_dir)], cwd=tmp_path, env=env)
    _run_host_git(["clone", str(bare_dir), str(wt_dir)], cwd=tmp_path, env=env)
    _run_host_git(["checkout", "-b", "main"], cwd=wt_dir, env=env)

    # Write real non-UTF-8 binary payloads matching `.npz` (ZIP header + invalid bytes) and `.pyc`.
    npz_bytes = b"PK\x03\x04\x14\x00\x00\x00\x80\xff\xfe\xfd\x90\x00NUMPY\x01\x00\xc3\x28binary-npz-tail"
    pyc_bytes = b"\xcb\x0d\x0d\x0a\x00\x00\x00\x00\xff\xfe\x81\x82\xe3\x00\x00\x00pyc-payload"
    (wt_dir / "weights.npz").write_bytes(npz_bytes)
    (wt_dir / "mod.pyc").write_bytes(pyc_bytes)
    (wt_dir / "readme.txt").write_text("clean utf8 text\n", encoding="utf-8")

    _run_host_git(["add", "weights.npz", "mod.pyc", "readme.txt"], cwd=wt_dir, env=env)
    _run_host_git(["commit", "-m", "add binary artifacts"], cwd=wt_dir, env=env)
    _run_host_git(["push", "origin", "HEAD:main"], cwd=wt_dir, env=env)
    _run_host_git(["fetch", "origin"], cwd=wt_dir, env=env)

    # 1. Direct `_run_host_git` handles binary `.npz` and `.pyc` cleanly.
    proc_npz = _run_host_git(["show", "origin/main:weights.npz"], cwd=wt_dir, env=env, check=True)
    assert proc_npz.returncode == 0
    assert "PK\x03\x04" in proc_npz.stdout
    assert "\ufffd" in proc_npz.stdout
    assert "binary-npz-tail" in proc_npz.stdout

    proc_pyc = _run_host_git(["show", "origin/main:mod.pyc"], cwd=wt_dir, env=env, check=True)
    assert proc_pyc.returncode == 0
    assert "\ufffd" in proc_pyc.stdout
    assert "pyc-payload" in proc_pyc.stdout

    # 2. Full `GitRpcServer` over AF_UNIX serves binary `git show` losslessly via `stdout_b64`
    #    without UTF-8 replacement corruption or crashing `pf-git-rpc-conn`.
    sock_path = tmp_path / "git.sock"
    events_log = tmp_path / "events.jsonl"
    server = GitRpcServer(
        sock_path,
        container_workdir="/app",
        events_log_path=events_log,
        bare_repo_dir=bare_dir,
    ).start()
    try:
        server.register_worker("w2", wt_dir)

        resp_npz = _send_git_rpc(
            sock_path,
            RpcRequestFrame(
                argv=(GIT_SHIM_MARKER, "show", "origin/main:weights.npz"),
                cwd="/app",
                worker_id="w2",
                session_id="w2",
            ),
        )
        assert resp_npz.exit_code == 0
        assert resp_npz.stdout == ""
        assert resp_npz.stdout_b64 is not None
        assert resp_npz.stdout_bytes() == npz_bytes

        resp_pyc = _send_git_rpc(
            sock_path,
            RpcRequestFrame(
                argv=(GIT_SHIM_MARKER, "show", "origin/main:mod.pyc"),
                cwd="/app",
                worker_id="w2",
                session_id="w2",
            ),
        )
        assert resp_pyc.exit_code == 0
        assert resp_pyc.stdout == ""
        assert resp_pyc.stdout_b64 is not None
        assert resp_pyc.stdout_bytes() == pyc_bytes

        # Subsequent normal git commands continue to work smoothly.
        resp_status = _send_git_rpc(
            sock_path,
            RpcRequestFrame(
                argv=(GIT_SHIM_MARKER, "status", "--short"),
                cwd="/app",
                worker_id="w2",
                session_id="w2",
            ),
        )
        assert resp_status.exit_code == 0
    finally:
        server.close()


def test_git_rpc_server_handle_conn_returns_error_frame_on_unexpected_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unexpected exceptions in `_execute_git` must return a structured error `RpcResponseFrame`
    instead of crashing `pf-git-rpc-conn` with EOF."""
    sock_path = tmp_path / "git-err.sock"
    events_log = tmp_path / "events.jsonl"
    server = GitRpcServer(
        sock_path,
        container_workdir="/app",
        events_log_path=events_log,
    ).start()
    try:
        def _boom(_frame: RpcRequestFrame) -> RpcResponseFrame:
            raise RuntimeError("simulated internal git-rpc boom")

        monkeypatch.setattr(server, "_execute_git", _boom)

        resp = _send_git_rpc(
            sock_path,
            RpcRequestFrame(
                argv=(GIT_SHIM_MARKER, "status"),
                cwd="/app",
                worker_id="w1",
                session_id="w1",
            ),
        )
        assert resp.exit_code == 1
        assert "git-rpc: internal error: simulated internal git-rpc boom" in resp.stderr
    finally:
        server.close()
