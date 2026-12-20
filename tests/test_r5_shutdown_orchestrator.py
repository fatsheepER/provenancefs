"""Unit & mock-container tests for Wave 2 R5 fixes:
- Clean wall_timeout / team-stop cancellation (`ToolCancelled`, process-group kill, `--resume`)
- Container-only teardown before join() + zero `"running"` workers in final `run_state.json`
- Dual-channel `board_notice` delivery on rework & ghost-lock soft reminder with 15m cooldown
- Bounded mid-run anti-starvation wake (stagger, 2-probe cap, silent during integration, thread survival)
- Ambient `board list` snapshot in peer startup & idle-wake prompts + `3-6` subtask alignment + `pf note` prompt
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

import pf_runner.orchestrator as orch_mod
from pf_core.activity import ActivityRecorder
from pf_core.contracts import PF_SHARED_DIR, PF_TRACE_DIR
from pf_core.observer import TimeoutBudget, run_observed_command
from pf_core.store import Store
from pf_plugins.harbor.results import VerificationResult
from pf_runner.board import BoardService, IntegrationState
from pf_runner.contracts import (
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    SUMMARY_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    PauseReason,
    RunStatus,
    WorkerStatus,
)
from pf_runner.git_runtime import GitRuntime, GitWorkerHandle, build_git_workspace_prompt
from pf_runner.host_archive import archive, encode
from pf_runner.host_loop import (
    DEFAULT_BASH_TIMEOUT_SEC,
    DEFAULT_HOST_NATIVE_BIN_DIR,
    ContainerToolWorkspace,
    LocalToolWorkspace,
    ToolCancelled,
    _run_direct_shell,
    _run_fsop_json,
    _run_traced_shell,
    run_session,
)
from pf_runner.host_provider import Provider
from pf_runner.orchestrator import (
    MultiWorkerOrchestrator,
    RunConfig,
    _build_midrun_idle_wake_prompt,
    _build_worker_initial_prompt,
    _LivenessGuardedWorkspace,
)
from pf_runner.pf_runtime import PFRuntime, PFWorkerHandle, build_pf_workspace_prompt

pytestmark = pytest.mark.real_stack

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


def _make_fake_task_dir(tmp_path: Path) -> Path:
    task_dir = tmp_path / "fake-task"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Solve the R5 benchmark task.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path, *, workdir: str = "/app") -> Any:
    return SimpleNamespace(
        slug="r5-synthetic-task",
        task_dir=task_dir,
        instruction_text="Solve the R5 benchmark task.",
        workdir=workdir,
        artifacts=(),
    )


class _FakeAdapter:
    def __init__(self, spec: Any, *, on_verify: Callable[[], None] | None = None) -> None:
        self._spec = spec
        self._on_verify = on_verify

    def load_task(self, _task_dir: Path) -> Any:
        return self._spec

    def verify_workspace(self, *_args: Any, **_kwargs: Any) -> VerificationResult:
        if self._on_verify is not None:
            self._on_verify()
        return VerificationResult(
            exit_code=0,
            reward=1.0,
            verified=True,
            ctrf_passed=1,
            ctrf_failed=0,
            ctrf_skipped=0,
            ctrf_total=1,
        )


def _make_tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": encode(args)},
    }


def _backdate_task_claimed_at(db_path: Path, task_id: str, age_sec: float) -> None:
    past = (datetime.now(UTC) - timedelta(seconds=age_sec)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("UPDATE tasks SET claimed_at = ?, updated_at = ? WHERE id = ?", (past, past, task_id))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# (a) ToolCancelled mid-command cancellation, timeout clamping, & clean --resume
# ---------------------------------------------------------------------------


def test_tool_cancelled_exception_hierarchy_and_subprocess_cancellation(tmp_path: Path) -> None:
    assert issubclass(ToolCancelled, Exception)
    assert not issubclass(ToolCancelled, RuntimeError)

    # 1. _run_direct_shell cancels mid-command and kills the subprocess group promptly.
    cancel_ev = threading.Event()

    def _trip_cancel() -> None:
        time.sleep(0.15)
        cancel_ev.set()

    t = threading.Thread(target=_trip_cancel, daemon=True)
    t.start()
    t0 = time.monotonic()
    with pytest.raises(ToolCancelled):
        _run_direct_shell((), "/bin/sh", "sleep 30", cwd=tmp_path, timeout_sec=30.0, cancel_event=cancel_ev)
    elapsed = time.monotonic() - t0
    t.join(timeout=2.0)
    assert elapsed < 3.0, f"Expected prompt direct shell cancellation, took {elapsed:.2f}s"

    # 2. _run_fsop_json raises ToolCancelled when cancelled mid-execution (using sleep shim as fsop_bin).
    cancel_fsop = threading.Event()
    slow_shim = tmp_path / "slow-fsop.sh"
    slow_shim.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
    os.chmod(slow_shim, 0o755)
    threading.Timer(0.15, cancel_fsop.set).start()
    t0 = time.monotonic()
    with pytest.raises(ToolCancelled):
        _run_fsop_json((), str(slow_shim), "read_file", {"path": "x"}, cwd=tmp_path, timeout_sec=30.0, cancel_event=cancel_fsop)
    assert time.monotonic() - t0 < 3.0

    # 3. Pre-set cancel_event short-circuits immediately without spawning.
    already_set = threading.Event()
    already_set.set()
    with pytest.raises(ToolCancelled):
        _run_direct_shell((), "/bin/sh", "echo should-not-run", cwd=tmp_path, cancel_event=already_set)


def test_traced_shell_cancellation_closes_activity_and_sets_observed_cancelled(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "hello.txt").write_text("hi\n", encoding="utf-8")
    trace_dir = tmp_path / "traces"
    trace_bin = DEFAULT_HOST_NATIVE_BIN_DIR / "pf-trace"
    assert trace_bin.is_file(), "Build native binaries with `make -C native all` first"

    # 1. ObservedCommandResult.cancelled reflects cancel_sent.
    cancel_obs = threading.Event()
    threading.Timer(0.2, cancel_obs.set).start()
    obs_res = run_observed_command(
        ["/bin/sh", "-c", "sleep 30"],
        host_trace_path=trace_dir / "obs-cancel.jsonl",
        trace_bin=trace_bin,
        budget=TimeoutBudget(command_timeout_sec=30.0),
        cwd=ws_dir,
        workspace_root=str(ws_dir),
        cancel_event=cancel_obs,
    )
    assert obs_res.cancelled is True

    # 2. _run_traced_shell finishes PF ActivityRecorder cleanly in finally: and raises ToolCancelled.
    store_db = tmp_path / "store.sqlite3"
    store = Store.initialize(store_db, ws_dir)
    try:
        store.dispatch("w1", worker_id="w1")
        recorder = ActivityRecorder(store, "w1")
        cancel_traced = threading.Event()
        threading.Timer(0.2, cancel_traced.set).start()
        t0 = time.monotonic()
        with pytest.raises(ToolCancelled):
            _run_traced_shell(
                (),
                "/bin/sh",
                "sleep 30",
                trace_bin=str(trace_bin),
                host_trace_dir=trace_dir,
                container_trace_dir=None,
                workspace_root=str(ws_dir),
                cwd=ws_dir,
                timeout_sec=30.0,
                activity_recorder=recorder,
                expose_act_id=True,
                cancel_event=cancel_traced,
            )
        assert time.monotonic() - t0 < 6.0
        # Activity row was cleanly finished (exit_code, duration_ms, ended_ns persisted, not left open).
        rows = store.db.execute(
            "SELECT act_id, exit_code, duration_ms, ended_ns FROM activities WHERE session_id = 'w1'"
        ).fetchall()
        assert len(rows) == 1
        assert rows[0]["exit_code"] is not None
        assert rows[0]["duration_ms"] is not None
        assert rows[0]["ended_ns"] is not None
    finally:
        store.close()


def test_container_workspace_clamps_timeout_to_remaining_wall(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_timeouts: list[float] = []

    def _fake_direct(
        _exec_prefix: Any,
        _shell_bin: str,
        _cmd: str,
        *,
        timeout_sec: float,
        cancel_event: threading.Event | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        _ = cancel_event
        captured_timeouts.append(timeout_sec)
        return {"exit_code": 0, "output": "ok"}

    monkeypatch.setattr("pf_runner.host_loop._run_direct_shell", _fake_direct)

    cws = object.__new__(ContainerToolWorkspace)
    cws._workdir = "/app"
    cws._shell_bin = "/bin/sh"
    cws._trace_enabled = False
    cws._bash_timeout_sec = DEFAULT_BASH_TIMEOUT_SEC
    cws._fsop_timeout_sec = 60.0
    cws._boundary = None
    cws.exec_prefix = ["docker", "exec", "-i", "-w", "/app", "cid-test"]

    cws.configure_cancellation(cancel_event=threading.Event(), wall_deadline=time.monotonic() + 12.0)
    cws.call("bash", {"command": "echo hi"})
    assert 1.0 <= captured_timeouts[-1] <= 12.5

    # Positive sub-second remaining budget is clamped tightly without a 1.0s free floor.
    cws.configure_cancellation(cancel_event=threading.Event(), wall_deadline=time.monotonic() + 0.05)
    cws.call("bash", {"command": "echo hi"})
    assert 0.001 <= captured_timeouts[-1] <= 0.1

    # When wall_deadline is already past, refuse to dispatch new tools (TB4-R3-7.1).
    cws.configure_cancellation(cancel_event=threading.Event(), wall_deadline=time.monotonic() - 5.0)
    with pytest.raises(ToolCancelled):
        cws.call("bash", {"command": "echo hi"})


def test_host_loop_tool_cancelled_and_clean_resume_without_uncertain_tool(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    sess_dir = tmp_path / "sess"
    provider = _mock_provider()
    cancel_ev = threading.Event()

    local_ws = LocalToolWorkspace(ws_dir, trace_enabled=False, cancel_event=cancel_ev)

    turn_calls = 0

    def _transport_run1(_prov: Provider, _sid: str, _body: str, obs: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn_calls
        turn_calls += 1
        obs["http_status"] = 200
        obs["done"] = True
        obs["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}
        # Trip cancellation right after tool starts.
        threading.Timer(0.15, cancel_ev.set).start()
        return {
            "role": "assistant",
            "content": "Running long command",
            "tool_calls": [_make_tool_call("tc-1", "bash", {"command": "sleep 30"})],
        }

    state1 = run_session(
        sess_dir,
        provider,
        local_ws,
        task="run slow command",
        transport=_transport_run1,
        wait=lambda _s: None,
        pause_requested=cancel_ev.is_set,
        pause_reason_fn=lambda: str(PauseReason.WALL_TIMEOUT),
    )

    assert state1["phase"] == "paused"
    assert state1["pause"] == str(PauseReason.WALL_TIMEOUT)
    assert state1["active_tool"] is not None
    assert state1["active_tool"]["id"] == "tc-1"

    with archive(sess_dir) as db:
        events = [(r["kind"], json.loads(r["detail"])) for r in db.execute("SELECT kind, detail FROM events ORDER BY id ASC")]
    kinds = [k for k, _ in events]
    assert "tool_cancelled" in kinds
    assert "uncertain_tool" not in kinds
    cancelled_detail = next(d for k, d in events if k == "tool_cancelled")
    assert cancelled_detail["pause"] == str(PauseReason.WALL_TIMEOUT)
    assert cancelled_detail["call"]["id"] == "tc-1"

    # Resume with acknowledge_uncertain=True -> resolves tc-1 cleanly and finishes!
    fresh_ws = LocalToolWorkspace(ws_dir, trace_enabled=False)

    def _transport_resume(_prov: Provider, _sid: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
        parsed = json.loads(body)
        tool_msgs = [m for m in parsed["messages"] if m.get("role") == "tool" and m.get("tool_call_id") == "tc-1"]
        assert len(tool_msgs) == 1
        assert "interrupted" in tool_msgs[0]["content"]
        obs["http_status"] = 200
        obs["done"] = True
        obs["usage"] = {"prompt_tokens": 120, "completion_tokens": 25}
        return {"role": "assistant", "content": "Resumed cleanly and done."}

    state2 = run_session(
        sess_dir,
        provider,
        fresh_ws,
        task=None,
        transport=_transport_resume,
        wait=lambda _s: None,
        acknowledge_uncertain=True,
    )
    assert state2["phase"] == "complete"
    assert state2["pause"] is None
    assert state2["active_tool"] is None
    assert state2["answer"] == "Resumed cleanly and done."


# ---------------------------------------------------------------------------
# (b) Orchestrator wall_timeout teardown order, stop_worker_containers, zero "running"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_wall_timeout_mid_tool_no_false_isolation_and_zero_running_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    """Symmetric Git/PF test: wall_timeout during a hanging tool cancels cleanly with zero
    false `worker_isolated`, zero `uncertain_tool`, zero `"running"` workers in final
    `run_state.json`, and `stop_worker_containers` runs BEFORE `runtime.close()`.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / f"run-wall-{arm}"
    order_log: list[str] = []

    class _ContainerAwareFakeWorkspace:
        def __init__(self, wid: str, alive_flag: dict[str, bool], container_killed_ev: threading.Event) -> None:
            self.identity = {"kind": "fake_docker", "worker": wid}
            self._alive_flag = alive_flag
            self._container_killed_ev = container_killed_ev
            self._cancel_event: threading.Event | None = None

        def configure_cancellation(
            self,
            *,
            cancel_event: threading.Event | None = None,
            wall_deadline: float | None = None,
        ) -> None:
            _ = wall_deadline
            self._cancel_event = cancel_event

        def compaction_status(self) -> str:
            return "clean"

        def call(self, _name: str, _arguments: dict[str, Any]) -> dict[str, Any]:
            # Simulate a command that ignores SIGTERM until stop_worker_containers kills the container!
            self._container_killed_ev.wait(timeout=5.0)
            # Container is now dead; return or raise — _LivenessGuardedWorkspace must turn this into ToolCancelled!
            return {"exit_code": 137, "output": ""}

    @dataclass
    class _TrackHandle:
        worker_id: str
        container_name: str
        workspace: Any
        alive_flag: dict[str, bool]
        killed_ev: threading.Event

        def is_container_alive(self) -> bool:
            return bool(self.alive_flag["alive"])

        def compaction_snapshot(self) -> str:
            return "clean"

    class _MockRuntime:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.handles: dict[str, _TrackHandle] = {}
            self.stopped_containers: list[list[str]] = []

        def prepare(self, _worker_ids: Sequence[str]) -> None:
            return None

        def start_worker(self, wid: str) -> _TrackHandle:
            alive_flag = {"alive": True}
            killed_ev = threading.Event()
            h = _TrackHandle(
                worker_id=wid,
                container_name=f"mock-{arm}-{wid}",
                workspace=_ContainerAwareFakeWorkspace(wid, alive_flag, killed_ev),
                alive_flag=alive_flag,
                killed_ev=killed_ev,
            )
            self.handles[wid] = h
            return h

        def workspace_prompt(self) -> str:
            return build_pf_workspace_prompt() if arm == Arm.PF else build_git_workspace_prompt()

        def stop_worker_containers(self, worker_ids: Sequence[str]) -> None:
            order_log.append("stop_worker_containers")
            self.stopped_containers.append(list(worker_ids))
            for wid in worker_ids:
                h = self.handles.get(wid)
                if h is not None:
                    h.alive_flag["alive"] = False
                    h.killed_ev.set()

        def checkpoint_state(self) -> None:
            order_log.append("checkpoint_state")

        def export_trunk(self, dest: Path) -> None:
            order_log.append("export_trunk")
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "out.txt").write_text("ok\n", encoding="utf-8")

        def stop_worker(self, _wid: str, *, isolated: bool = False) -> None:
            _ = isolated

        def close(self) -> None:
            order_log.append("runtime_close")

    monkeypatch.setattr(orch_mod, "GitRuntime" if arm == Arm.GIT else "PFRuntime", _MockRuntime)

    def _transport(_prov: Provider, _sid: str, _body: str, obs: dict[str, Any]) -> dict[str, Any]:
        obs["http_status"] = 200
        obs["done"] = True
        obs["usage"] = {"prompt_tokens": 50, "completion_tokens": 10}
        return {
            "role": "assistant",
            "content": "Executing long task",
            "tool_calls": [_make_tool_call("call-hang", "bash", {"command": "sleep 60"})],
        }

    cfg = RunConfig(
        task_dir=task_dir,
        arm=arm,
        run_dir=run_dir,
        run_id=f"TB4-R1-4.2-{'PF' if arm == Arm.PF else 'Git'}-001",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=1,
        shutdown_grace_sec=3.0,
        cold_start_barrier_timeout_sec=10.0,
        skip_verifier=False,
        watchdog_interval_sec=0.05,
        transport=_transport,
        wait=lambda _s: None,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert res.run_state.status == RunStatus.CAP_REACHED
    assert res.run_state.pause_reason == PauseReason.WALL_TIMEOUT

    # Zero false worker_isolated warnings!
    warning_codes = [w.code for w in res.run_state.warnings]
    assert "worker_isolated" not in warning_codes

    # Zero "running" workers in persisted run_state.json!
    saved_state = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    for w in saved_state["workers"]:
        assert w["status"] != str(WorkerStatus.RUNNING), f"Worker {w['worker_id']} left running!"
        assert w["status"] != str(WorkerStatus.ISOLATED), f"Worker {w['worker_id']} falsely isolated!"

    # Order verification (R7-1 quiescence barrier): stop_worker_containers -> runtime_close -> checkpoint_state -> export_trunk.
    assert "stop_worker_containers" in order_log
    assert order_log.index("stop_worker_containers") < order_log.index("runtime_close")
    assert order_log.index("runtime_close") < order_log.index("checkpoint_state")
    assert order_log.index("checkpoint_state") < order_log.index("export_trunk")

    # Verification & summary files exist cleanly.
    assert (run_dir / VERIFIER_DIRNAME / "verification.json").is_file()
    assert (run_dir / SUMMARY_FILENAME).is_file()

    # Worker 1's session.sqlite3 has tool_cancelled and zero uncertain_tool!
    w1_db = run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME
    with archive(w1_db.parent) as db:
        kinds = [r["kind"] for r in db.execute("SELECT kind FROM events ORDER BY id ASC").fetchall()]
    assert "tool_cancelled" in kinds
    assert "uncertain_tool" not in kinds


def test_stop_worker_containers_keeps_pf_fuse_and_stores_alive_and_git_rpc_alive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify stop_worker_containers() ONLY stops live containers (short chown + remove),
    NEVER unmounts PF FUSE mounts or closes PF stores / GitRpcServer.
    """
    chown_calls: list[tuple[tuple[str, ...], float]] = []

    def _fake_chown(
        _ctr: Any,
        paths: Sequence[str],
        *,
        runs_as_root: bool,
        timeout_sec: float = 5.0,
        **_kwargs: Any,
    ) -> bool:
        if runs_as_root:
            chown_calls.append((tuple(paths), timeout_sec))
        return True

    monkeypatch.setattr("pf_runner.pf_runtime._chown_container_paths_best_effort", _fake_chown)
    monkeypatch.setattr("pf_runner.git_runtime._chown_container_paths_best_effort", _fake_chown)

    # PFRuntime check
    pf_rt = object.__new__(PFRuntime)
    pf_rt._lock = threading.RLock()
    pf_ctr = MagicMock()
    pf_mounted = MagicMock()
    pf_tool_store = MagicMock()
    pf_rpc_store = MagicMock()
    pf_handle = PFWorkerHandle(
        worker_id="w1",
        session_id="w1",
        mountpoint=tmp_path / "m",
        mounted=pf_mounted,
        container=pf_ctr,
        container_name="ctr-pf-w1",
        workspace=MagicMock(),
        compaction_snapshot=lambda: "",
        tool_store=pf_tool_store,
        rpc_store=pf_rpc_store,
        rpc_runner=MagicMock(),
        runs_as_root=True,
    )
    pf_handle.is_container_alive = lambda: True  # type: ignore[method-assign]
    pf_rt._workers = {"w1": pf_handle}

    pf_rt.stop_worker_containers(["w1"])

    assert chown_calls[-1] == ((PF_TRACE_DIR, PF_SHARED_DIR), 3.0)
    pf_ctr.remove.assert_called_once_with(force=True)
    pf_mounted.stop.assert_not_called()
    pf_tool_store.close.assert_not_called()
    pf_rpc_store.close.assert_not_called()
    assert "w1" in pf_rt._workers

    # GitRuntime check
    git_rt = object.__new__(GitRuntime)
    git_rt._lock = threading.RLock()
    git_rt.spec = SimpleNamespace(workdir="/app")
    git_rpc = MagicMock()
    git_rt._rpc_server = git_rpc
    git_ctr = MagicMock()
    git_handle = GitWorkerHandle(
        worker_id="w1",
        session_id="w1",
        worktree_dir=tmp_path / "wt",
        container=git_ctr,
        container_name="ctr-git-w1",
        workspace=MagicMock(),
        compaction_snapshot=lambda: "",
        runs_as_root=True,
    )
    git_handle.is_container_alive = lambda: True  # type: ignore[method-assign]
    git_rt._workers = {"w1": git_handle}

    git_rt.stop_worker_containers(["w1"])

    assert chown_calls[-1] == (("/app",), 3.0)
    git_ctr.remove.assert_called_once_with(force=True)
    git_rpc.close.assert_not_called()
    assert "w1" in git_rt._workers


def test_pf_workspace_prompt_includes_pf_note_and_stays_symmetric() -> None:
    pf_prompt = build_pf_workspace_prompt()
    git_prompt = build_git_workspace_prompt()
    assert 'pf note <path> "<caveat>"' in pf_prompt
    assert pf_prompt.count("\n- ") == git_prompt.count("\n- ") == 3


# ---------------------------------------------------------------------------
# (c) Dual-channel board_notice delivery within 1 tool call on rework
# ---------------------------------------------------------------------------


def test_board_notice_delivered_within_one_tool_call_on_rework(tmp_path: Path) -> None:
    board = BoardService(tmp_path / "board.sqlite3")
    try:
        # w1 finishes normal task t1 -> unlocks [INTEGRATION] t2 -> w1 claims t2.
        t1, _ = board.post_task("Core solver", worker_id="w1")
        board.claim_task(t1.id, worker_id="w1")
        _, _, integ = board.complete_task(t1.id, worker_id="w1", summary="done")
        assert integ is not None
        board.claim_task(integ.id, worker_id="w1")

        # w2 posts a rework task -> cancels integration task & enqueues notice for w1.
        t3, reverted = board.post_task("Fix edge case", worker_id="w2")
        assert reverted == integ.id

        class _DummyInner:
            identity = {"kind": "dummy"}

            def compaction_status(self) -> str:
                return "clean"

            def call(self, _name: str, _args: dict[str, Any]) -> dict[str, Any]:
                return {"exit_code": 0, "output": "pytest passed"}

        guarded = _LivenessGuardedWorkspace(
            _DummyInner(),
            lambda: True,
            board=board,
            worker_id="w1",
        )

        # Very first non-board tool call receives board_notice!
        res1 = guarded.call("bash", {"command": "pytest"})
        assert "board_notice" in res1
        assert integ.id in res1["board_notice"]
        assert t3.id in res1["board_notice"]

        # Second tool call has no duplicate notice.
        res2 = guarded.call("read_file", {"path": "main.py"})
        assert "board_notice" not in res2
    finally:
        board.close()


# ---------------------------------------------------------------------------
# (d) Ghost-lock soft reminder + 15m cooldown
# ---------------------------------------------------------------------------


def test_ghost_lock_soft_reminder_and_cooldown(tmp_path: Path) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=tmp_path / "run-ghost",
        run_id="TB4-R1-4.2-PF-002",
        provider=_mock_provider(),
        workers_count=3,
        hold_reminder_age_sec=1500.0,
        hold_reminder_cooldown_sec=900.0,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    board = BoardService(tmp_path / "board.sqlite3")
    orch._board = board
    try:
        t1, _ = board.post_task("Long task", worker_id="w1")
        board.claim_task(t1.id, worker_id="w1")
        _backdate_task_claimed_at(board.db_path, t1.id, age_sec=1600.0)

        # No idle peers parked -> no reminder.
        orch._maybe_enqueue_hold_reminders(now_mono=1000.0)
        assert board.consume_worker_notices("w1") == []

        # Park w2 & w3 in idle waiting -> reminder enqueued with duration & idle peer IDs.
        orch._enter_idle_parked("w2", now_mono=900.0)
        orch._enter_idle_parked("w3", now_mono=910.0)
        orch._maybe_enqueue_hold_reminders(now_mono=1000.0)
        notices_1 = board.consume_worker_notices("w1")
        assert len(notices_1) == 1
        assert notices_1[0]["kind"] == "hold_reminder"
        assert t1.id in notices_1[0]["message"]
        assert "w2" in notices_1[0]["message"]
        assert "w3" in notices_1[0]["message"]
        assert "board done" in notices_1[0]["message"]
        assert "board post" in notices_1[0]["message"]

        # Within 15m (900s) cooldown -> suppressed.
        orch._maybe_enqueue_hold_reminders(now_mono=1899.0)
        assert board.consume_worker_notices("w1") == []

        # After 15m cooldown -> enqueued again.
        orch._maybe_enqueue_hold_reminders(now_mono=1901.0)
        notices_2 = board.consume_worker_notices("w1")
        assert len(notices_2) == 1
        assert notices_2[0]["kind"] == "hold_reminder"

        # If open_tasks > 0 -> suppressed even after cooldown.
        board.post_task("New open task", worker_id="w2")
        orch._maybe_enqueue_hold_reminders(now_mono=3000.0)
        assert board.consume_worker_notices("w1") == []
    finally:
        board.close()


# ---------------------------------------------------------------------------
# (e) Mid-run anti-starvation wake: stagger, 2-probe cap, silent during integration,
#     early trigger, backoff, reset, and thread survival on rational pass
# ---------------------------------------------------------------------------


def test_midrun_anti_starvation_wake_stagger_cap_early_and_integration_silence(tmp_path: Path) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=tmp_path / "run-midrun",
        run_id="TB4-R1-4.2-Git-002",
        provider=_mock_provider(),
        workers_count=3,
        midrun_idle_wake_sec=240.0,
        max_midrun_idle_probes=1,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    board = BoardService(tmp_path / "board.sqlite3")
    orch._board = board
    try:
        # Setup: t1 done, t2 in_progress by w1, 0 open tasks, integration PENDING.
        t1, _ = board.post_task("Module A", worker_id="w1")
        t2, _ = board.post_task("Module B", worker_id="w1")
        board.claim_task(t1.id, worker_id="w2")
        board.complete_task(t1.id, worker_id="w2", summary="module A done")
        board.claim_task(t2.id, worker_id="w1")

        # Park w2 at t=100, w3 at t=110 (w2 is longest-idle).
        orch._enter_idle_parked("w2", now_mono=100.0)
        orch._enter_idle_parked("w3", now_mono=110.0)

        all_tasks = board.list_tasks(limit=1000)
        # Before 240s -> nobody wakes (even if a board note is posted; early_sec removed in TB4-R2-2.2).
        board.post_note("Module B halfway", worker_id="w1")
        assert orch._try_claim_midrun_idle_wake("w2", all_tasks=all_tasks, now_mono=300.0) is False
        assert orch._try_claim_midrun_idle_wake("w3", all_tasks=all_tasks, now_mono=300.0) is False

        # At t=360 (both w2=260s and w3=250s >= 240s): w3 MUST yield to longest-idle w2!
        assert orch._try_claim_midrun_idle_wake("w3", all_tasks=all_tasks, now_mono=360.0) is False
        assert orch._try_claim_midrun_idle_wake("w2", all_tasks=all_tasks, now_mono=360.0) is True
        assert orch._midrun_probe_count["w2"] == 1

        # Once w2 is popped, w3 (>= 240s idle) is next longest-idle eligible worker.
        assert orch._try_claim_midrun_idle_wake("w3", all_tasks=all_tasks, now_mono=360.0) is True
        assert orch._midrun_probe_count["w3"] == 1

        # 1-probe cap reached (frozen TB4-R2 default): even after 5000s, w2 will NOT wake again until reset.
        orch._enter_idle_parked("w2", now_mono=400.0)
        assert orch._try_claim_midrun_idle_wake("w2", all_tasks=all_tasks, now_mono=5000.0) is False

        # Integration finale: finish t2 -> unlocks [INTEGRATION], w1 claims it -> idle peers stay SILENTLY parked!
        _, _, integ = board.complete_task(t2.id, worker_id="w1", summary="module B done")
        assert integ is not None
        board.claim_task(integ.id, worker_id="w1")
        assert board.integration_state()[0] == IntegrationState.IN_PROGRESS
        orch._midrun_probe_count["w3"] = 0
        orch._enter_idle_parked("w3", now_mono=650.0)
        all_tasks_integ = board.list_tasks(limit=1000)
        assert orch._try_claim_midrun_idle_wake("w3", all_tasks=all_tasks_integ, now_mono=5000.0) is False
    finally:
        board.close()


def test_midrun_probe_rational_pass_preserves_worker_thread_survival(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even with max_idle_completions=1, rational passes during mid-run probes NEVER kill
    the worker thread; when w1 later posts a new open task, w2 wakes and claims it.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-probe-survival"

    class _SimpleFakeWS:
        def __init__(self, wid: str) -> None:
            self.identity = {"kind": "fake", "worker": wid}

        def compaction_status(self) -> str:
            return "clean"

        def call(self, _name: str, _args: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True}

    @dataclass
    class _SimpleHandle:
        container_name: str
        workspace: Any

        def is_container_alive(self) -> bool:
            return True

        def compaction_snapshot(self) -> str:
            return "clean"

    class _SimpleRuntime:
        def __init__(self, **kwargs: Any) -> None:
            self.board: BoardService = kwargs["board"]

        def prepare(self, _wids: Sequence[str]) -> None:
            return None

        def start_worker(self, wid: str) -> _SimpleHandle:
            return _SimpleHandle(container_name=f"fake-{wid}", workspace=_SimpleFakeWS(wid))

        def workspace_prompt(self) -> str:
            return "Workspace: fake"

        def checkpoint_state(self) -> None:
            return None

        def export_trunk(self, dest: Path) -> None:
            dest.mkdir(parents=True, exist_ok=True)

        def stop_worker(self, _wid: str, *, isolated: bool = False) -> None:
            _ = isolated

        def close(self) -> None:
            return None

    monkeypatch.setattr(orch_mod, "GitRuntime", _SimpleRuntime)

    w2_probes_seen: list[str] = []
    w2_claimed_late_task = threading.Event()
    two_probes_done = threading.Event()
    orch_ref: list[MultiWorkerOrchestrator] = []

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        task: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None
        prompt_text = task or ""

        if wid == "w1":
            # Turn 1: post t1 & t2, claim t2, wait until w2 completes t1 and passes 2 mid-run probes!
            if not board.list_tasks(limit=10):
                t1, _ = board.post_task("Initial part 1", worker_id="w1")
                t2, _ = board.post_task("Long part 2", worker_id="w1", claim=True)
                assert t1.id == "t1"
                # Wait for w2 to rationally pass 2 probes while w1 holds t2.
                assert two_probes_done.wait(timeout=5.0), "Expected w2 to execute 2 mid-run probes"
                # Now post a new task t3 -> w2 must still be alive to claim it!
                t3, _ = board.post_task("Late follow-up", worker_id="w1")
                assert w2_claimed_late_task.wait(timeout=5.0), "w2 thread died instead of claiming late task!"
                board.complete_task(t2.id, worker_id="w1", summary="part 2 done")
                # Claim and finalize integration once unlocked.
                for _ in range(50):
                    st, integ = board.integration_state()
                    if st == IntegrationState.UNLOCKED and integ is not None:
                        board.claim_task(integ.id, worker_id="w1")
                        board.finalize(worker_id="w1", summary="all verified")
                        break
                    time.sleep(0.02)
            return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}

        # wid == "w2"
        if "Choose ONE option:" in prompt_text:
            w2_probes_seen.append(prompt_text)
            if len(w2_probes_seen) >= 2:
                two_probes_done.set()
            # Rational pass: return phase="complete" without claiming or posting!
            return {"turns": 1, "total_tokens": 20, "phase": "complete", "pause": None, "warnings": []}

        open_t = board.list_tasks(status=orch_mod.BoardTaskStatus.OPEN, limit=10)
        # w1 owns integration. w2 can wake again between unlock and w1's claim.
        if open_t and not open_t[0].is_integration:
            claimed = board.claim_task(open_t[0].id, worker_id="w2")
            board.complete_task(claimed.id, worker_id="w2", summary="done by w2")
            if claimed.title == "Late follow-up":
                w2_claimed_late_task.set()
        return {"turns": 1, "total_tokens": 30, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-Git-003",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        max_idle_completions=1,  # Turn 1 completes t1 (count=1); any probe increment would immediately kill w2!
        midrun_idle_wake_sec=0.05,
        max_midrun_idle_probes=2,
        cold_start_barrier_timeout_sec=5.0,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert len(w2_probes_seen) == 2
    assert w2_claimed_late_task.is_set()
    assert all(w.status != orch_mod.WorkerStatus.ISOLATED for w in res.run_state.workers)
    # Mid-run wake prompt embeds live board snapshot with silent-wait as primary Option 1.
    assert "Current board snapshot (`board list`)" in w2_probes_seen[0]
    assert "Long part 2" in w2_probes_seen[0]
    assert "1. Stay silent / wait" in w2_probes_seen[0]
    assert '2. Post and claim 1 concrete task atomically via `board post "<title>" --claim`' in w2_probes_seen[0]
    assert "3. Post a brief `board note`" in w2_probes_seen[0]


# ---------------------------------------------------------------------------
# (f) Ambient board list snapshot in peer startup & idle-wake prompts + 3-6 alignment
# ---------------------------------------------------------------------------


def test_ambient_board_list_snapshot_and_subtask_guidance_alignment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)

    # 1. Worker 1 prompt aligns with board.py (`3-6` subtasks) and is Git/PF symmetric.
    w1_git = _build_worker_initial_prompt(
        spec, worker_index=1, workers_count=3, workspace_prompt=build_git_workspace_prompt()
    )
    w1_pf = _build_worker_initial_prompt(
        spec, worker_index=1, workers_count=3, workspace_prompt=build_pf_workspace_prompt()
    )
    assert "3-6 concrete, independent subtasks" in w1_git
    assert "3-6 concrete, independent subtasks" in w1_pf
    assert "2-4" not in w1_git
    assert "2-4" not in w1_pf
    assert w1_git.split("## Workspace synchronization")[0] == w1_pf.split("## Workspace synchronization")[0]

    # 2. Mid-run wake prompt embeds snapshot cleanly with silent-wait primary option.
    wake_prompt = _build_midrun_idle_wake_prompt("summary: 2 total (0 open, 1 in_progress, 1 done)")
    assert "summary: 2 total" in wake_prompt
    assert "1. Stay silent / wait" in wake_prompt
    assert "hidden-config stress test" not in wake_prompt

    # 3. Live orchestrator embeds compact `board list` snapshot in peer startup prompt & open-task wake prompt.
    run_dir = tmp_path / "run-ambient"

    class _SimpleWS:
        def __init__(self, wid: str) -> None:
            self.identity = {"kind": "fake", "worker": wid}

        def compaction_status(self) -> str:
            return "clean"

        def call(self, _name: str, _args: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True}

    @dataclass
    class _SimpleHandle:
        container_name: str
        workspace: Any

        def is_container_alive(self) -> bool:
            return True

        def compaction_snapshot(self) -> str:
            return "clean"

    class _SimpleRuntime:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def prepare(self, _wids: Sequence[str]) -> None:
            return None

        def start_worker(self, wid: str) -> _SimpleHandle:
            return _SimpleHandle(container_name=f"fake-{wid}", workspace=_SimpleWS(wid))

        def workspace_prompt(self) -> str:
            return build_pf_workspace_prompt()

        def checkpoint_state(self) -> None:
            return None

        def export_trunk(self, dest: Path) -> None:
            dest.mkdir(parents=True, exist_ok=True)

        def stop_worker(self, _wid: str, *, isolated: bool = False) -> None:
            _ = isolated

        def close(self) -> None:
            return None

    monkeypatch.setattr(orch_mod, "PFRuntime", _SimpleRuntime)

    seen_prompts: dict[str, list[str]] = {"w1": [], "w2": []}
    w2_done_t1 = threading.Event()
    orch_ref: list[MultiWorkerOrchestrator] = []

    def _fake_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        task: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None
        if task is not None:
            seen_prompts[wid].append(task)
        if wid == "w1":
            if not board.list_tasks(limit=10):
                t1, _ = board.post_task("Parser implementation", worker_id="w1")
                t2, _ = board.post_task("Solver implementation", worker_id="w1")
                board.claim_task(t2.id, worker_id="w1")
                assert t1.id == "t1"
                assert w2_done_t1.wait(timeout=5.0)
                # Post a new open task t3 while w2 is idle -> w2 gets idle-wake prompt with snapshot!
                board.post_task("Edge-case tests", worker_id="w1")
                board.complete_task(t2.id, worker_id="w1", summary="solver done")
                for _ in range(100):
                    st, integ = board.integration_state()
                    if st == IntegrationState.UNLOCKED and integ is not None:
                        board.claim_task(integ.id, worker_id="w1")
                        board.finalize(worker_id="w1", summary="done")
                        break
                    time.sleep(0.02)
            return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}

        # wid == "w2"
        open_t = board.list_tasks(status=orch_mod.BoardTaskStatus.OPEN, limit=10)
        if open_t:
            claimed = board.claim_next_task("w2")
            board.complete_task(claimed.id, worker_id="w2", summary="done")
            if claimed.title == "Parser implementation":
                w2_done_t1.set()
        return {"turns": 1, "total_tokens": 30, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-PF-003",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        cold_start_barrier_timeout_sec=5.0,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    # w2 startup prompt (after barrier) embeds live board snapshot with t1/Parser implementation!
    assert len(seen_prompts["w2"]) >= 2
    assert "Current Board Snapshot (`board list`)" in seen_prompts["w2"][0]
    assert "Parser implementation" in seen_prompts["w2"][0]
    # w2 idle-wake prompt embeds live board snapshot with t3/Edge-case tests!
    assert "Current board snapshot (`board list`)" in seen_prompts["w2"][1]
    assert "Edge-case tests" in seen_prompts["w2"][1]
