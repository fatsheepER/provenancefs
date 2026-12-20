"""Comprehensive unit and real-component tests for R7-1:
- Layer 1: Host quiescence barrier, PFRpcServer in-flight thread draining, PF/Git close()
  teardown reversal & idempotency, unconditional post-join barrier for all terminal states.
- Layer 2: Zero-ms trunk write freeze (`freeze_trunk(reason)`) on PFRuntime & GitRuntime,
  immediate freeze on `board finalize` before worker join, write rejection vs read-only pass.
- Layer 3: Symmetric pure C11 `pf-fsop --reap-token <token>` (statically linked, zero dynamic
  deps, Python-less BusyBox container verification), `-e PF_EXEC_TOKEN=<uuid>` injection on
  every `docker exec`, and dual-arm 10s single-command timeout + cancel process tree cleanup.
- Real Docker + FUSE dual-arm finalize escape test (`w2` runs `sleep 5 && pf publish` /
  `git commit && git push`, `w1` runs `board finalize` at t=1s): asserts
  `exported trunk == final store.sqlite3 HEAD / bare.git:main == summary.json` and 0 leftover
  containers / FUSE mounts.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import sqlite3
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

import pf_runner.orchestrator as orch_mod
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    PF_EXEC_TOKEN_ENV,
    STORE_DB_FILENAME,
    RpcRequestFrame,
    RpcResponseFrame,
)
from pf_core.observer import (
    TimeoutBudget,
    extract_docker_exec_token,
    inject_docker_exec_token,
    run_observed_command,
)
from pf_core.rpc import PFRpcServer, send_rpc_request
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.results import VerificationResult
from pf_runner.board import BoardService
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    DOCKER_LABEL_RUN_ID,
    PF_STATE_DIRNAME,
    SUMMARY_FILENAME,
    VERIFIER_DIRNAME,
    Arm,
    RunStatus,
)
from pf_runner.git_runtime import (
    GIT_SHIM_MARKER,
    GitRpcServer,
    GitRuntime,
    GitWorkerHandle,
    _run_host_git,
    _worker_git_env,
)
from pf_runner.host_loop import (
    ToolCancelled,
    _run_subprocess_cancellable,
)
from pf_runner.host_provider import GoUsageLimitError, Provider
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig, run_multi_worker
from pf_runner.pf_runtime import (
    PFRuntime,
    PFWorkerHandle,
    _LockedDispatcher,
    materialize_pf_trunk,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
BUILD_DIR = NATIVE_DIR / "build"
FSOP_BIN = BUILD_DIR / "pf-fsop"
PYTHONLESS_IMAGE = "swe-milestone-preflight/busybox:1.37.0"
WAL_TASK_DIR = Path.home() / "codes" / "terminal-bench" / "tasks" / "wal-recovery-ordering"


def _has_docker() -> bool:
    return (
        bool(shutil.which("docker"))
        and subprocess.run(["docker", "info"], capture_output=True, check=False).returncode == 0
    )


def _has_docker_image(image: str) -> bool:
    if not _has_docker():
        return False
    return subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False).returncode == 0


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


def _active_fuse_mounts_under(root: Path) -> list[str]:
    prefix = str(root.resolve())
    found: list[str] = []
    with Path("/proc/self/mountinfo").open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 5 and parts[4].startswith(prefix):
                found.append(parts[4])
    return found


def _containers_for_run(run_id: str) -> list[str]:
    proc = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={DOCKER_LABEL_RUN_ID}={run_id}"],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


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
    (task_dir / "instruction.md").write_text("Solve the R7 shutdown barrier test task.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path, *, workdir: str = "/app") -> Any:
    return SimpleNamespace(
        slug="r7-shutdown-task",
        task_dir=task_dir,
        instruction_text="Solve the R7 shutdown barrier test task.",
        workdir=workdir,
        artifacts=(),
    )


def _tool_msg(
    name: str,
    args: dict[str, Any],
    *,
    observed: dict[str, Any],
    prompt_tokens: int = 120,
    completion_tokens: int = 30,
) -> dict[str, Any]:
    observed["http_status"] = 200
    observed["done"] = True
    observed["finish"] = "tool_calls"
    observed["model"] = "deepseek-v4.1-flash"
    observed["usage"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"call_{uuid.uuid4().hex[:10]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


def _text_msg(text: str, *, observed: dict[str, Any]) -> dict[str, Any]:
    observed["http_status"] = 200
    observed["done"] = True
    observed["finish"] = "stop"
    observed["model"] = "deepseek-v4.1-flash"
    observed["usage"] = {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100}
    return {"role": "assistant", "content": text}


@pytest.fixture(scope="module")
def built_native_bins() -> Path:
    res = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"make -C native all failed:\n{res.stdout}\n{res.stderr}"
    return BUILD_DIR


# ---------------------------------------------------------------------------
# 1. Layer 1 Unit Tests: PFRpcServer draining & PF/Git close() reversal + idempotency
# ---------------------------------------------------------------------------


def test_pf_rpc_server_stop_closes_socket_first_and_drains_inflight_threads(tmp_path: Path) -> None:
    started = threading.Event()
    finished = threading.Event()

    class _SlowDispatcher:
        def dispatch_request(
            self,
            req: RpcRequestFrame,
            *,
            cancel_event: threading.Event | None = None,
        ) -> RpcResponseFrame:
            _ = req, cancel_event
            started.set()
            time.sleep(0.35)
            finished.set()
            return RpcResponseFrame(exit_code=0, stdout="ok\n")

    sock_path = tmp_path / "pf.sock"
    srv = PFRpcServer(sock_path, dispatcher=_SlowDispatcher()).start()

    client_result: list[RpcResponseFrame] = []

    def _client() -> None:
        resp = send_rpc_request(sock_path, RpcRequestFrame(argv=("publish", "-m", "hi"), cwd=".", session_id="w1"))
        client_result.append(resp)

    t = threading.Thread(target=_client, daemon=True)
    t.start()
    assert started.wait(timeout=3.0)

    # stop() must reject new connections immediately and block until the in-flight handler finishes.
    stop_thread = threading.Thread(target=srv.stop, daemon=True)
    stop_thread.start()
    time.sleep(0.05)

    # New connection must fail immediately while in-flight thread is still draining.
    with pytest.raises(OSError):
        send_rpc_request(sock_path, RpcRequestFrame(argv=("status",), cwd=".", session_id="w1"), timeout=1.0)

    stop_thread.join(timeout=5.0)
    assert not stop_thread.is_alive()
    assert finished.is_set(), "PFRpcServer.stop() returned before in-flight _handle_conn finished"
    t.join(timeout=2.0)
    assert len(client_result) == 1 and client_result[0].exit_code == 0
    assert len(srv._conn_threads) == 0


def test_pf_and_git_runtime_close_reverses_teardown_order_and_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    def _fake_chown(
        ctr: Any,
        paths: Sequence[str],
        *,
        runs_as_root: bool,
        timeout_sec: float = 5.0,
        **_kwargs: Any,
    ) -> bool:
        _ = paths, runs_as_root
        events.append(f"chown:{ctr.name}:{timeout_sec}")
        return True

    monkeypatch.setattr("pf_runner.pf_runtime._chown_container_paths_best_effort", _fake_chown)
    monkeypatch.setattr("pf_runner.git_runtime._chown_container_paths_best_effort", _fake_chown)

    # --- PFRuntime ---
    pf_run_dir = tmp_path / "pf-run"
    pf_run_dir.mkdir()
    spec = _make_fake_spec(tmp_path)
    board = BoardService(pf_run_dir / BOARD_DB_FILENAME)
    try:
        pf_rt = PFRuntime(
            run_dir=pf_run_dir,
            run_id="TB4-R1-R7-PF-001",
            spec=spec,
            adapter=MagicMock(docker_bin="docker"),
            board=board,
            board_rpc_dir=pf_run_dir / "board-rpc",
        )
        fake_rpc = MagicMock()
        fake_rpc.stop.side_effect = lambda: events.append("pf_rpc_stop")
        pf_rt._rpc_server = fake_rpc

        for wid in ("w1", "w2"):
            ctr = MagicMock()
            ctr.name = f"pf-{wid}"
            ctr.remove.side_effect = lambda force=True, w=wid: events.append(f"pf_rm:{w}:{force}")
            mounted = MagicMock()
            mounted.stop.side_effect = lambda w=wid: events.append(f"pf_umount:{w}")
            tstore = MagicMock()
            tstore.close.side_effect = lambda w=wid: events.append(f"pf_tstore_close:{w}")
            rstore = MagicMock()
            rstore.close.side_effect = lambda w=wid: events.append(f"pf_rstore_close:{w}")
            pf_rt._workers[wid] = PFWorkerHandle(
                worker_id=wid,
                session_id=wid,
                mountpoint=pf_run_dir / wid,
                mounted=mounted,
                container=ctr,
                container_name=f"pf-{wid}",
                workspace=MagicMock(),
                compaction_snapshot=lambda: "",
                tool_store=tstore,
                rpc_store=rstore,
                rpc_runner=MagicMock(),
                runs_as_root=True,
            )

        orig_ckpt = pf_rt.checkpoint_state
        pf_rt.checkpoint_state = lambda: (events.append("pf_wal_ckpt"), orig_ckpt())[1]  # type: ignore[method-assign]

        pf_rt.close()
        assert pf_rt.is_trunk_frozen
        # Verify exact 3-phase order: RPC stop -> ALL containers chown(3.0)+rm -> ALL FUSE umount + stores -> WAL ckpt
        assert events[0] == "pf_rpc_stop"
        idx_rm_w1 = events.index("pf_rm:w1:True")
        idx_rm_w2 = events.index("pf_rm:w2:True")
        idx_um_w1 = events.index("pf_umount:w1")
        idx_um_w2 = events.index("pf_umount:w2")
        idx_ckpt = events.index("pf_wal_ckpt")
        assert events.index("chown:pf-w1:3.0") < idx_rm_w1
        assert events.index("chown:pf-w2:3.0") < idx_rm_w2
        assert max(idx_rm_w1, idx_rm_w2) < min(idx_um_w1, idx_um_w2)
        assert max(idx_um_w1, idx_um_w2) < idx_ckpt

        # Idempotent second close() does not duplicate teardown calls.
        snapshot_len = len(events)
        pf_rt.close()
        assert len(events) == snapshot_len

        # --- GitRuntime ---
        events.clear()
        git_run_dir = tmp_path / "git-run"
        git_run_dir.mkdir()
        git_rt = GitRuntime(
            run_dir=git_run_dir,
            run_id="TB4-R1-R7-Git-001",
            spec=spec,
            adapter=MagicMock(docker_bin="docker"),
            board=board,
            board_rpc_dir=git_run_dir / "board-rpc",
        )
        fake_git_rpc = MagicMock()
        fake_git_rpc.freeze_trunk.side_effect = lambda r: events.append(f"git_freeze:{r}")
        fake_git_rpc.close.side_effect = lambda: events.append("git_rpc_close")
        git_rt._rpc_server = fake_git_rpc

        for wid in ("w1", "w2"):
            ctr = MagicMock()
            ctr.name = f"git-{wid}"
            ctr.remove.side_effect = lambda force=True, w=wid: events.append(f"git_rm:{w}:{force}")
            git_rt._workers[wid] = GitWorkerHandle(
                worker_id=wid,
                session_id=wid,
                worktree_dir=git_run_dir / wid,
                container=ctr,
                container_name=f"git-{wid}",
                workspace=MagicMock(),
                compaction_snapshot=lambda: "",
                runs_as_root=True,
            )

        git_rt.close()
        assert git_rt.is_trunk_frozen
        assert events[0] == "git_freeze:runtime_closing"
        assert events[1] == "git_rpc_close"
        assert events.index("git_rpc_close") < events.index("chown:git-w1:3.0") < events.index("git_rm:w1:True")
        assert events.index("git_rpc_close") < events.index("chown:git-w2:3.0") < events.index("git_rm:w2:True")

        # Idempotent second close() does nothing.
        snapshot_len = len(events)
        git_rt.close()
        assert len(events) == snapshot_len
    finally:
        board.close()


# ---------------------------------------------------------------------------
# 2. Layer 2 Unit Tests: Zero-ms Trunk Write Freeze on PF & Git RPC
# ---------------------------------------------------------------------------


def test_pf_locked_dispatcher_rejects_write_ops_when_frozen_and_allows_reads(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "a.txt").write_text("hello\n", encoding="utf-8")
    db_path = tmp_path / STORE_DB_FILENAME
    store = Store.initialize(db_path, seed, origin="test")
    try:
        store.dispatch("w1", worker_id="w1")
        runner = ValidationRunner(store, "w1", str(seed), trace_dir=tmp_path / "traces")
        frozen = threading.Event()
        reason_box = [""]
        disp = _LockedDispatcher(
            PFCliDispatcher(runner),
            frozen_event=frozen,
            freeze_reason_fn=lambda: reason_box[0],
        )

        # Unfrozen: read-only status succeeds.
        r_ok = disp.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", session_id="w1"))
        assert r_ok.exit_code == 0

        # Freeze trunk.
        reason_box[0] = "board_finalized"
        frozen.set()

        # All PF write commands rejected with exit_code=1 and freeze reason.
        for argv in (
            ("publish", "-m", "late"),
            ("--json", "publish", "-m", "late"),
            ("--cwd", ".", "sync"),
            ("discard", "-m", "nope"),
            ("note", "a.txt", "late note"),
            ("run", "--", "echo", "hi"),
        ):
            resp = disp.dispatch_request(RpcRequestFrame(argv=argv, cwd=".", session_id="w1"))
            assert resp.exit_code == 1, f"Expected exit_code=1 for frozen argv={argv}, got {resp}"
            combined = resp.stdout + resp.stderr
            assert "frozen" in combined.lower() and "board_finalized" in combined

        # Read-only commands still succeed even when frozen.
        for ro_argv in (("status",), ("log",), ("diff",), ("check",), ("publish", "--help")):
            resp = disp.dispatch_request(RpcRequestFrame(argv=ro_argv, cwd=".", session_id="w1"))
            assert resp.exit_code == 0, f"Read-only argv={ro_argv} failed while frozen: {resp}"
    finally:
        store.close()


def test_git_rpc_server_rejects_mutating_ops_when_frozen_and_allows_reads(tmp_path: Path) -> None:
    bare = tmp_path / "bare.git"
    wt = tmp_path / "wt"
    _run_host_git(["init", "--quiet", "--bare", "--initial-branch=main", str(bare)], cwd=tmp_path)
    _run_host_git(["clone", "--quiet", str(bare), str(wt)], cwd=tmp_path)
    (wt / "f.txt").write_text("v1\n", encoding="utf-8")
    env = _worker_git_env("w1")
    _run_host_git(["add", "f.txt"], cwd=wt, env=env)
    _run_host_git(["commit", "--quiet", "-m", "init"], cwd=wt, env=env)
    _run_host_git(["push", "--quiet", "origin", "main"], cwd=wt, env=env)

    sock_path = tmp_path / "git.sock"
    events_log = tmp_path / "events.jsonl"
    srv = GitRpcServer(
        sock_path,
        container_workdir="/app",
        events_log_path=events_log,
        bare_repo_dir=bare,
    ).start()
    try:
        srv.register_worker("w1", wt)

        # Modify file locally.
        (wt / "f.txt").write_text("v2\n", encoding="utf-8")
        _run_host_git(["add", "f.txt"], cwd=wt, env=env)
        _run_host_git(["commit", "--quiet", "-m", "v2"], cwd=wt, env=env)

        head_before = _run_host_git(["--git-dir", str(bare), "rev-parse", "refs/heads/main"], cwd=tmp_path).stdout.strip()

        # Freeze trunk immediately.
        srv.freeze_trunk("board_finalized")

        for mut_argv in (
            (GIT_SHIM_MARKER, "push", "origin", "HEAD:main"),
            (GIT_SHIM_MARKER, "commit", "--allow-empty", "-m", "late"),
            (GIT_SHIM_MARKER, "merge", "origin/main"),
            (GIT_SHIM_MARKER, "pull"),
            (GIT_SHIM_MARKER, "fetch"),
            (GIT_SHIM_MARKER, "reset", "--hard", "HEAD"),
            (GIT_SHIM_MARKER, "tag", "v-late"),
            (GIT_SHIM_MARKER, "update-ref", "refs/heads/late", "HEAD"),
        ):
            resp = send_rpc_request(
                sock_path,
                RpcRequestFrame(argv=mut_argv, cwd="/app", worker_id="w1", session_id="w1"),
            )
            assert resp.exit_code == 1, f"Expected exit_code=1 for frozen git argv={mut_argv}, got {resp}"
            assert "frozen" in resp.stderr.lower() and "board_finalized" in resp.stderr

        # bare.git HEAD must be completely untouched!
        head_after = _run_host_git(["--git-dir", str(bare), "rev-parse", "refs/heads/main"], cwd=tmp_path).stdout.strip()
        assert head_after == head_before

        # Read-only commands still work.
        for ro_argv in ((GIT_SHIM_MARKER, "status", "--short"), (GIT_SHIM_MARKER, "rev-parse", "HEAD")):
            resp = send_rpc_request(
                sock_path,
                RpcRequestFrame(argv=ro_argv, cwd="/app", worker_id="w1", session_id="w1"),
            )
            assert resp.exit_code == 0, f"Read-only git argv={ro_argv} failed while frozen: {resp}"
    finally:
        srv.close()


# ---------------------------------------------------------------------------
# 3. Orchestrator Hard Quiescence Barrier Across All Terminal States
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "terminal_case",
    ["completed", "cap_reached", "hold", "paused_token_fuse", "failed_all_isolated"],
)
def test_orchestrator_quiescence_barrier_runs_for_all_terminal_states(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal_case: str,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / f"run-{terminal_case}"
    order_log: list[str] = []
    orch_holder: list[MultiWorkerOrchestrator] = []

    class _FakeWorkspace:
        def __init__(self, wid: str) -> None:
            self.wid = wid
            self.identity = {"kind": "fake", "container_id": f"cid-{wid}", "workdir": "/app"}
            self._cancel: threading.Event | None = None

        def configure_cancellation(
            self,
            *,
            cancel_event: threading.Event | None = None,
            wall_deadline: float | None = None,
        ) -> None:
            _ = wall_deadline
            self._cancel = cancel_event

        def compaction_status(self) -> str:
            return "clean"

        def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            _ = name, arguments
            if terminal_case == "cap_reached":
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if self._cancel is not None and self._cancel.is_set():
                        raise ToolCancelled("cancelled")
                    time.sleep(0.02)
            return {"exit_code": 0, "output": "ok"}

    @dataclass
    class _FakeHandle:
        worker_id: str
        container_name: str
        workspace: _FakeWorkspace
        alive: bool = True

        def is_container_alive(self) -> bool:
            return self.alive

        def compaction_snapshot(self) -> str:
            return "clean"

    class _TrackingRuntime:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.handles: dict[str, _FakeHandle] = {}
            self.freeze_reasons: list[str] = []
            self.close_calls = 0

        def prepare(self, _worker_ids: Sequence[str]) -> None:
            return None

        def start_worker(self, wid: str) -> _FakeHandle:
            h = _FakeHandle(worker_id=wid, container_name=f"ctr-{wid}", workspace=_FakeWorkspace(wid))
            self.handles[wid] = h
            return h

        def workspace_prompt(self) -> str:
            return "Workspace: fake"

        def freeze_trunk(self, reason: str = "frozen") -> None:
            if not self.freeze_reasons:
                order_log.append(f"freeze_trunk:{reason}")
            self.freeze_reasons.append(reason)

        def stop_worker_containers(self, worker_ids: Sequence[str]) -> None:
            order_log.append("stop_worker_containers")
            for wid in worker_ids:
                if wid in self.handles:
                    self.handles[wid].alive = False

        def stop_worker(self, wid: str, *, isolated: bool = False) -> None:
            _ = isolated
            if wid in self.handles:
                self.handles[wid].alive = False

        def close(self) -> None:
            self.close_calls += 1
            if self.close_calls == 1:
                order_log.append("runtime_close")
                # Board RPC must already be closed & cleared before runtime.close() completes in barrier.
                assert orch_holder[0]._board_rpc is None

        def checkpoint_state(self) -> None:
            order_log.append("checkpoint_state")

        def export_trunk(self, dest: Path) -> Path:
            order_log.append("export_trunk")
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "ok.txt").write_text("ok\n", encoding="utf-8")
            return dest

    class _TrackingAdapter:
        def load_task(self, _task_dir: Path) -> Any:
            return spec

        def verify_workspace(self, *_args: Any, **_kwargs: Any) -> VerificationResult:
            order_log.append("verify_workspace")
            return VerificationResult(
                exit_code=0,
                reward=1.0,
                verified=True,
                ctrf_passed=1,
                ctrf_failed=0,
                ctrf_skipped=0,
                ctrf_total=1,
            )

    monkeypatch.setattr(orch_mod, "PFRuntime", _TrackingRuntime)

    def _transport(_prov: Provider, _sid: str, _body: str, obs: dict[str, Any]) -> dict[str, Any]:
        orch = orch_holder[0]
        if terminal_case == "completed":
            board = orch._board
            assert board is not None
            with contextlib.suppress(Exception):
                t1, _ = board.post_task("sub1", worker_id="w1")
                board.claim_task(t1.id, worker_id="w1")
                _, _, integ = board.complete_task(t1.id, worker_id="w1", summary="done")
                assert integ is not None
                board.claim_task(integ.id, worker_id="w1")
                board.finalize(worker_id="w1", summary="done")
            return _text_msg("finalized", observed=obs)
        if terminal_case == "cap_reached":
            return _tool_msg("bash", {"command": "sleep 30"}, observed=obs)
        if terminal_case == "hold":
            raise GoUsageLimitError("quota exhausted")
        if terminal_case == "paused_token_fuse":
            return _text_msg("high tokens", observed=obs)
        if terminal_case == "failed_all_isolated":
            rt = orch._runtime
            assert isinstance(rt, _TrackingRuntime)
            rt.handles["w1"].alive = False
            return _tool_msg("bash", {"command": "echo hi"}, observed=obs)
        raise AssertionError(f"unexpected case {terminal_case}")

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R1-R7-PF-001",
        provider=_mock_provider(),
        workers_count=1,
        wall_timeout_sec=1 if terminal_case == "cap_reached" else 30,
        max_total_tokens=10 if terminal_case == "paused_token_fuse" else 1_000_000,
        shutdown_grace_sec=3.0,
        skip_verifier=False,
        watchdog_interval_sec=0.05,
        transport=_transport,
        wait=lambda _s: None,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_TrackingAdapter())  # type: ignore[arg-type]
    orch_holder.append(orch)
    res = orch.run()

    expected_status = {
        "completed": RunStatus.COMPLETED,
        "cap_reached": RunStatus.CAP_REACHED,
        "hold": RunStatus.HOLD,
        "paused_token_fuse": RunStatus.PAUSED,
        "failed_all_isolated": RunStatus.FAILED,
    }[terminal_case]
    assert res.run_state.status == expected_status

    # Quiescence barrier ALWAYS ran: freeze_trunk -> runtime_close -> checkpoint_state!
    freeze_entries = [i for i, e in enumerate(order_log) if e.startswith("freeze_trunk:")]
    assert freeze_entries, f"freeze_trunk was not called: {order_log}"
    idx_freeze = freeze_entries[0]
    idx_close = order_log.index("runtime_close")
    idx_ckpt = order_log.index("checkpoint_state")
    assert idx_freeze < idx_close < idx_ckpt, f"Unexpected barrier order: {order_log}"

    if terminal_case == "completed":
        assert order_log[idx_freeze] == "freeze_trunk:board_finalized"
    if expected_status in (RunStatus.COMPLETED, RunStatus.CAP_REACHED):
        assert idx_ckpt < order_log.index("export_trunk") < order_log.index("verify_workspace")

    # Board RPC & BoardService are closed and summary.json is written.
    assert orch._board_rpc is None
    assert orch._board is None
    assert (run_dir / SUMMARY_FILENAME).is_file()


# ---------------------------------------------------------------------------
# 4. Layer 3 Unit & Static Binary + Real Python-less Container Reap Tests
# ---------------------------------------------------------------------------


def test_docker_exec_token_helpers_and_abort_reap_hook(tmp_path: Path) -> None:
    base = ["docker", "exec", "-i", "--user", "1000:1000", "-e", "HOME=/tmp", "-w", "/app", "abc123def"]
    injected, tok = inject_docker_exec_token(base)
    assert tok is not None and len(tok) >= 16
    assert injected[-1] == "abc123def"
    assert f"{PF_EXEC_TOKEN_ENV}={tok}" in injected

    parsed = extract_docker_exec_token(injected)
    assert parsed == ("docker", "abc123def", "1000:1000", tok)

    # Idempotent if already tokenized.
    injected2, tok2 = inject_docker_exec_token(injected)
    assert injected2 == injected and tok2 == tok

    # Local prefix returns None.
    local_p, local_tok = inject_docker_exec_token(())
    assert local_p == [] and local_tok is None

    # _run_subprocess_cancellable invokes on_abort on timeout & cancel.
    abort_hits: list[str] = []
    rc, _o, _e, timed_out = _run_subprocess_cancellable(
        ["/bin/sh", "-c", "sleep 10"],
        timeout_sec=0.15,
        on_abort=lambda: abort_hits.append("timeout"),
    )
    assert timed_out is True and rc == 124
    assert abort_hits == ["timeout"]

    cancel_ev = threading.Event()
    threading.Timer(0.1, cancel_ev.set).start()
    with pytest.raises(ToolCancelled):
        _run_subprocess_cancellable(
            ["/bin/sh", "-c", "sleep 10"],
            timeout_sec=10.0,
            cancel_event=cancel_ev,
            on_abort=lambda: abort_hits.append("cancel"),
        )
    assert abort_hits == ["timeout", "cancel"]

    # run_observed_command invokes reap_fn on cancel.
    trace_bin = BUILD_DIR / "pf-trace"
    if trace_bin.is_file():
        obs_reaps: list[str] = []
        cancel_ev2 = threading.Event()
        threading.Timer(0.15, cancel_ev2.set).start()
        obs_res = run_observed_command(
            ["/bin/sh", "-c", "sleep 10"],
            host_trace_path=tmp_path / "trace.jsonl",
            trace_bin=trace_bin,
            budget=TimeoutBudget(command_timeout_sec=10.0),
            cancel_event=cancel_ev2,
            reap_fn=lambda: obs_reaps.append("reaped"),
        )
        assert obs_res.cancelled is True
        assert obs_reaps == ["reaped"]


def test_pf_fsop_static_elf_and_pythonless_container_reap_token(built_native_bins: Path) -> None:
    fsop_bin = built_native_bins / "pf-fsop"
    assert fsop_bin.is_file()

    # Verify static ELF with zero dynamic dependencies.
    file_out = subprocess.run(["file", str(fsop_bin)], capture_output=True, text=True, check=True).stdout
    assert "statically linked" in file_out, f"pf-fsop is not statically linked: {file_out}"
    ldd_res = subprocess.run(["ldd", str(fsop_bin)], capture_output=True, text=True, check=False)
    assert ldd_res.returncode != 0 or "not a dynamic executable" in (ldd_res.stdout + ldd_res.stderr).lower()

    if not _has_docker_image(PYTHONLESS_IMAGE):
        pytest.skip(f"Python-less image {PYTHONLESS_IMAGE} unavailable")

    # Confirm image genuinely has NO python.
    chk = subprocess.run(
        ["docker", "run", "--rm", PYTHONLESS_IMAGE, "sh", "-c", "command -v python3 || command -v python || echo NO_PYTHON"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert chk.stdout.strip() == "NO_PYTHON"

    cname = f"tb4-r7-reap-busybox-{uuid.uuid4().hex[:8]}"
    cid: str | None = None
    try:
        start_proc = subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                cname,
                "-v",
                f"{fsop_bin}:/e2e_workspace/bin/pf-fsop:ro",
                PYTHONLESS_IMAGE,
                "sh",
                "-c",
                "while true; do sleep 60; done",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        cid = start_proc.stdout.strip()

        tok_target = f"tok-{uuid.uuid4().hex[:12]}"
        tok_prefix_collision = f"{tok_target}-extra"

        # 1. Target process tree: normal child + stubborn SIGTERM-ignoring child, both sharing tok_target.
        subprocess.run(
            [
                "docker",
                "exec",
                "-d",
                "-e",
                f"{PF_EXEC_TOKEN_ENV}={tok_target}",
                cid,
                "sh",
                "-c",
                "sleep 121 & (trap '' TERM; exec sleep 122) & wait",
            ],
            check=True,
        )
        # 2. Prefix-colliding token process (MUST survive exact match check!).
        subprocess.run(
            [
                "docker",
                "exec",
                "-d",
                "-e",
                f"{PF_EXEC_TOKEN_ENV}={tok_prefix_collision}",
                cid,
                "sh",
                "-c",
                "exec sleep 123",
            ],
            check=True,
        )
        # 3. Untokenized unrelated process (MUST survive!).
        subprocess.run(
            ["docker", "exec", "-d", cid, "sh", "-c", "exec sleep 124"],
            check=True,
        )
        time.sleep(0.3)

        ps_before = subprocess.run(["docker", "exec", cid, "ps"], capture_output=True, text=True, check=True).stdout
        assert "sleep 121" in ps_before
        assert "sleep 122" in ps_before
        assert "sleep 123" in ps_before
        assert "sleep 124" in ps_before

        # Invoke pure C11 pf-fsop --json --reap-token <tok_target> inside Python-less container.
        reap_proc = subprocess.run(
            ["docker", "exec", cid, "/e2e_workspace/bin/pf-fsop", "--json", "--reap-token", tok_target],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
        reap_data = json.loads(reap_proc.stdout.strip())
        assert reap_data["ok"] is True
        assert reap_data["reaped_term"] >= 2
        assert reap_data["reaped_kill"] >= 1, f"Expected SIGKILL on trapped sleeper: {reap_data}"

        # Verify target tree completely wiped while prefix-colliding & unrelated processes survived!
        ps_after = subprocess.run(["docker", "exec", cid, "ps"], capture_output=True, text=True, check=True).stdout
        assert "sleep 121" not in ps_after, f"sleep 121 survived:\n{ps_after}"
        assert "sleep 122" not in ps_after, f"trapped sleep 122 survived:\n{ps_after}"
        assert "sleep 123" in ps_after, f"prefix-colliding token process was wrongly killed:\n{ps_after}"
        assert "sleep 124" in ps_after, f"unrelated process was wrongly killed:\n{ps_after}"
    finally:
        if cid is not None:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, check=False)


# ---------------------------------------------------------------------------
# 5. Real Docker Dual-Arm 10s Single-Command Timeout Process Tree Cleanup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_real_dual_arm_10s_command_timeout_reaps_container_process_tree(
    tmp_path: Path,
    built_native_bins: Path,
    arm: Arm,
) -> None:
    if not _has_docker():
        pytest.skip("Docker daemon unavailable")
    if arm == Arm.PF and not _has_fuse3():
        pytest.skip("libfuse3 unavailable")
    if not WAL_TASK_DIR.is_dir():
        pytest.skip(f"Terminal-Bench task dir unavailable: {WAL_TASK_DIR}")

    adapter = HarborAdapter()
    spec = adapter.load_task(WAL_TASK_DIR)
    run_dir = tmp_path / f"timeout-reap-{arm.value}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"TB4-R1-R7-{'PF' if arm == Arm.PF else 'Git'}-t10-{uuid.uuid4().hex[:6]}"
    board = BoardService(run_dir / BOARD_DB_FILENAME)
    board_rpc_dir = run_dir / "runtime" / "board-rpc"
    board_rpc_dir.mkdir(parents=True, exist_ok=True)

    runtime: GitRuntime | PFRuntime
    if arm == Arm.GIT:
        runtime = GitRuntime(
            run_dir=run_dir,
            run_id=run_id,
            spec=spec,
            adapter=adapter,
            board=board,
            board_rpc_dir=board_rpc_dir,
            native_bin_dir=built_native_bins,
            bash_timeout_sec=10.0,
        )
    else:
        runtime = PFRuntime(
            run_dir=run_dir,
            run_id=run_id,
            spec=spec,
            adapter=adapter,
            board=board,
            board_rpc_dir=board_rpc_dir,
            native_bin_dir=built_native_bins,
            bash_timeout_sec=10.0,
        )

    try:
        runtime.prepare(["w1"])
        handle = runtime.start_worker("w1")
        cid = handle.container.container_id
        assert cid is not None

        # 1. 10s single-command timeout with normal + SIGTERM-trapped + nohup detached children.
        t0 = time.monotonic()
        res = handle.workspace.call(
            "bash",
            {
                "command": (
                    "(sleep 181) & "
                    "(trap '' TERM; exec sleep 182) & "
                    "nohup sleep 183 >/dev/null 2>&1 & "
                    "wait"
                )
            },
        )
        elapsed = time.monotonic() - t0
        assert res.get("timeout") is True, f"Expected timeout receipt, got {res}"
        assert 9.0 <= elapsed <= 22.0, f"Unexpected 10s timeout elapsed={elapsed:.2f}s"

        # Inspect container /proc cmdlines — ZERO sleep 181/182/183 processes may survive!
        ps_check = subprocess.run(
            [
                "docker",
                "exec",
                cid,
                "/bin/sh",
                "-c",
                "for p in /proc/[0-9]*/cmdline; do tr '\\0' ' ' < \"$p\" 2>/dev/null; echo; done",
            ],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=True,
        ).stdout
        for marker in ("sleep 181", "sleep 182", "sleep 183"):
            assert marker not in ps_check, f"[{arm}] Leaked background process {marker!r} after 10s timeout:\n{ps_check}"

        # 2. Mid-command cancel_event reaping check (trapped child must also die promptly).
        cancel_ev = threading.Event()
        handle.workspace.configure_cancellation(cancel_event=cancel_ev)
        threading.Timer(0.6, cancel_ev.set).start()
        with pytest.raises(ToolCancelled):
            handle.workspace.call(
                "bash",
                {"command": "(trap '' TERM; exec sleep 184) & wait"},
            )
        ps_after_cancel = subprocess.run(
            [
                "docker",
                "exec",
                cid,
                "/bin/sh",
                "-c",
                "for p in /proc/[0-9]*/cmdline; do tr '\\0' ' ' < \"$p\" 2>/dev/null; echo; done",
            ],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=True,
        ).stdout
        assert "sleep 184" not in ps_after_cancel, (
            f"[{arm}] Leaked trapped process after cancel:\n{ps_after_cancel}"
        )
    finally:
        runtime.close()
        board.close()

    assert _containers_for_run(run_id) == [], f"[{arm}] Leftover Docker containers for {run_id}"
    assert _active_fuse_mounts_under(run_dir) == [], f"[{arm}] Leftover FUSE mounts under {run_dir}"


# ---------------------------------------------------------------------------
# 6. Real Docker + FUSE Dual-Arm Finalize Escape Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_real_dual_arm_finalize_escape_barrier_and_consistency(
    tmp_path: Path,
    built_native_bins: Path,
    arm: Arm,
) -> None:
    """Real Docker + FUSE dual-arm finalize escape test:
    - w1 publishes/pushes `w1_clean.txt`, posts tasks, claims [INTEGRATION].
    - w2 writes `escaped.txt` and runs `sleep 5 && pf publish ...` / `sleep 5 && git commit && git push`.
    - w1 runs `board finalize` at t=1s while w2's 5s command is in flight.
    - Asserts:
      1. Zero containers and zero FUSE mounts ALREADY exist when `verify_workspace()` starts.
      2. `exported trunk == final store.sqlite3 HEAD / bare.git:main` (byte-for-byte on deliverables,
         and `escaped.txt` is ABSENT from both).
      3. `summary.json` publish/push telemetry matches final trunk (exactly 1 effective publish, NOT 2).
      4. Zero leftover Docker containers and zero leftover FUSE mounts after completion.
    """
    if not _has_docker():
        pytest.skip("Docker daemon unavailable")
    if arm == Arm.PF and not _has_fuse3():
        pytest.skip("libfuse3 unavailable")
    if not WAL_TASK_DIR.is_dir():
        pytest.skip(f"Terminal-Bench task dir unavailable: {WAL_TASK_DIR}")

    run_dir = tmp_path / f"finalize-escape-{arm.value}"
    run_id = f"TB4-R1-R7-{'PF' if arm == Arm.PF else 'Git'}-esc-{uuid.uuid4().hex[:6]}"
    verify_observations: dict[str, Any] = {}

    class _InspectingHarborAdapter(HarborAdapter):
        def verify_workspace(
            self,
            spec: Any,
            workspace_dir: Path,
            **kwargs: Any,
        ) -> VerificationResult:
            _ = spec, kwargs
            verify_observations["containers_at_verify"] = _containers_for_run(run_id)
            verify_observations["fuse_mounts_at_verify"] = _active_fuse_mounts_under(run_dir)
            verify_observations["w1_clean_exists"] = (workspace_dir / "w1_clean.txt").is_file()
            verify_observations["w1_clean_text"] = (
                (workspace_dir / "w1_clean.txt").read_text(encoding="utf-8")
                if (workspace_dir / "w1_clean.txt").is_file()
                else None
            )
            verify_observations["escaped_exists"] = (workspace_dir / "escaped.txt").is_file()
            return VerificationResult(
                exit_code=0,
                reward=1.0,
                verified=True,
                ctrf_passed=1,
                ctrf_failed=0,
                ctrf_skipped=0,
                ctrf_total=1,
            )

    w2_race_started = threading.Event()
    w1_step = {"n": 0}
    w2_step = {"n": 0}

    def _transport_factory(worker_id: str) -> Callable[..., dict[str, Any]]:
        def _transport(
            _prov: Provider,
            _sid: str,
            _body: str,
            obs: dict[str, Any],
            **_kw: Any,
        ) -> dict[str, Any]:
            if worker_id == "w1":
                w1_step["n"] += 1
                step = w1_step["n"]
                if step == 1:
                    return _tool_msg(
                        "write_file",
                        {"path": "w1_clean.txt", "content": "authoritative_w1_v1\n"},
                        observed=obs,
                    )
                if step == 2:
                    if arm == Arm.PF:
                        cmd = (
                            'pf publish w1_clean.txt -m "w1 authoritative" && '
                            'board post "task-a" --desc "w1 part" && '
                            'board post "task-b" --desc "w2 part" && '
                            'board claim t1 && board done t1 -m "w1 part done"'
                        )
                    else:
                        cmd = (
                            'git add w1_clean.txt && git commit -m "w1 authoritative" && git push && '
                            'board post "task-a" --desc "w1 part" && '
                            'board post "task-b" --desc "w2 part" && '
                            'board claim t1 && board done t1 -m "w1 part done"'
                        )
                    return _tool_msg("bash", {"command": cmd}, observed=obs)
                if step == 3:
                    # Wait until w2 has completed t2 (unlocking [INTEGRATION] t3) and started its sleep 5 escape.
                    assert w2_race_started.wait(timeout=45.0), "Timed out waiting for w2 race start"
                    # Wait 1.0s so w2's `sleep 5 && ...` is actively in flight inside w2's container.
                    time.sleep(1.0)
                    return _tool_msg(
                        "bash",
                        {"command": 'board claim t3 && board finalize -m "finalized at t=1s"'},
                        observed=obs,
                    )
                return _text_msg("w1 finished", observed=obs)

            # worker_id == "w2"
            w2_step["n"] += 1
            step = w2_step["n"]
            if step == 1:
                return _tool_msg(
                    "write_file",
                    {"path": "escaped.txt", "content": "late_escaped_payload\n"},
                    observed=obs,
                )
            if step == 2:
                return _tool_msg(
                    "bash",
                    {"command": 'board claim t2 && board done t2 -m "w2 done unlocking integration"'},
                    observed=obs,
                )
            if step == 3:
                # Signal w1 right before launching `sleep 5 && publish/push`.
                w2_race_started.set()
                if arm == Arm.PF:
                    escape_cmd = 'sleep 5 && pf publish escaped.txt -m "late w2 escape"'
                else:
                    escape_cmd = (
                        'sleep 5 && git add escaped.txt && git commit -m "late w2 escape" && git push'
                    )
                return _tool_msg("bash", {"command": escape_cmd}, observed=obs)
            return _text_msg("w2 finished", observed=obs)

        return _transport

    cfg = RunConfig(
        task_dir=WAL_TASK_DIR,
        arm=arm,
        run_dir=run_dir,
        run_id=run_id,
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=120,
        shutdown_grace_sec=8.0,
        cold_start_barrier_timeout_sec=30.0,
        cold_start_settle_sec=0.5,
        native_bin_dir=built_native_bins,
        skip_verifier=False,
        watchdog_interval_sec=0.1,
        transport_factory=_transport_factory,
        wait=lambda _s: None,
    )

    result = run_multi_worker(cfg, adapter=_InspectingHarborAdapter())

    assert result.run_state.status == RunStatus.COMPLETED
    assert result.verification is not None and result.verification.verified is True

    # 1. Hard quiescence barrier: 0 containers and 0 FUSE mounts ALREADY at verify_workspace() time!
    assert verify_observations["containers_at_verify"] == [], (
        f"[{arm}] Containers still alive during verify_workspace: {verify_observations['containers_at_verify']}"
    )
    assert verify_observations["fuse_mounts_at_verify"] == [], (
        f"[{arm}] FUSE mounts still active during verify_workspace: {verify_observations['fuse_mounts_at_verify']}"
    )

    # 2. Exported trunk contains w1_clean.txt and does NOT contain escaped.txt.
    assert verify_observations["w1_clean_exists"] is True
    assert verify_observations["w1_clean_text"] == "authoritative_w1_v1\n"
    assert verify_observations["escaped_exists"] is False

    # 3. Exported trunk == final store.sqlite3 HEAD (PF) / bare.git:main (Git) == summary.json!
    trunk_export = run_dir / VERIFIER_DIRNAME / "trunk-export"
    summary_data = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))

    if arm == Arm.PF:
        store_db = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
        re_export = tmp_path / "pf-re-export"
        materialize_pf_trunk(store_db, re_export)
        assert (re_export / "w1_clean.txt").read_text(encoding="utf-8") == (
            trunk_export / "w1_clean.txt"
        ).read_text(encoding="utf-8")
        assert not (re_export / "escaped.txt").exists()
        assert not (trunk_export / "escaped.txt").exists()

        conn = sqlite3.connect(f"file:{store_db.resolve()}?mode=ro", uri=True)
        try:
            pub_count = int(conn.execute("SELECT COUNT(*) FROM publications WHERE id > 1").fetchone()[0])
        finally:
            conn.close()
        assert pub_count == 1, f"Expected exactly 1 non-seed PF publication, found {pub_count}"
        assert summary_data["collaboration"]["trunk_publishes"] == 1
    else:
        bare_git = run_dir / "git-state" / "bare.git"
        files_in_main = _run_host_git(
            ["--git-dir", str(bare_git), "ls-tree", "-r", "--name-only", "refs/heads/main"],
            cwd=run_dir,
        ).stdout.splitlines()
        assert "w1_clean.txt" in files_in_main
        assert "escaped.txt" not in files_in_main
        blob = _run_host_git(
            ["--git-dir", str(bare_git), "show", "refs/heads/main:w1_clean.txt"],
            cwd=run_dir,
        ).stdout
        assert blob == (trunk_export / "w1_clean.txt").read_text(encoding="utf-8")
        assert not (trunk_export / "escaped.txt").exists()
        assert summary_data["collaboration"]["trunk_publishes"] == 1

    # 4. Zero leftover Docker containers and FUSE mounts post-run.
    assert _containers_for_run(run_id) == []
    assert _active_fuse_mounts_under(run_dir) == []
