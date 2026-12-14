"""Regression suite for TB4-R2-3.2-PF-010 multi-agent deadlock & collaboration fixes.

Covers:
1. Exact PF-010 reproduction: task holder waiting on a peer dependency parks via event-driven
   `wait_for_board_change`, wakes immediately on peer `board done`/`board note`, and never dies
   on `max_idle_completions` leaving its `in_progress` task stranded.
2. Healthy multi-task worker completing > `max_idle_completions` tasks never silently exits.
3. Mutual-wait deadlock prevention: two task holders pausing simultaneously cannot both park.
4. Unresponsive sole task holder and `[INTEGRATION]` holder auto-release tasks to idle peers
   instead of exiting while holding an `in_progress` task.
5. `--resume` recovery for orphaned `in_progress` tasks (e.g. shrunk `workers_count`) and
   missing `[INTEGRATION]` unlock when all normal tasks are already closed.
6. Mid-run probe properly clears `runtime.set_worker_idle(wid, False)`.
7. `BoardService.wait_for_board_change` instant wakeup on `complete_task`, `post_note`,
   `claim_task`, and `enqueue_worker_notice`.
8. `_run_subprocess_cancellable` large (>64KB pipe buffer) `stdin_bytes` never blocks timeout/cancel.
9. Exited leader is excluded from `healthy_workers` so cold-start/leadership promotes cleanly.
"""

from __future__ import annotations

import contextlib
import sqlite3
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
from pf_runner.board import BoardService, BoardTaskStatus, IntegrationState
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    Arm,
    RunStatus,
    WorkerStateSnapshot,
    WorkerStatus,
)
from pf_runner.host_loop import ToolCancelled, _run_subprocess_cancellable
from pf_runner.host_provider import Provider
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig, _LivenessGuardedWorkspace


def _mock_provider() -> Provider:
    return Provider(
        provider="mock",
        model="mock-deadlock-model",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="MOCK_KEY",
        protocol="chat_completions",
        token_fuse=50_000_000,
        allow_insecure_local=True,
    )


def _make_fake_task_dir(tmp_path: Path) -> Path:
    task_dir = tmp_path / "task-deadlock"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Deadlock regression test task.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path) -> Any:
    return SimpleNamespace(
        slug="deadlock-test",
        task_dir=task_dir,
        instruction_text="Deadlock regression test task.",
        workdir="/app",
        artifacts=(),
    )


class _FakeAdapter:
    def __init__(self, spec: Any) -> None:
        self._spec = spec
        self.docker_bin = "docker"

    def load_task(self, _task_dir: Path) -> Any:
        return self._spec


class _FakeWS:
    def __init__(self, wid: str) -> None:
        self.identity = {"kind": "fake", "worker": wid}

    def compaction_status(self) -> str:
        return "clean"

    def call(self, _name: str, _args: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}


@dataclass
class _FakeHandle:
    container_name: str
    workspace: Any

    def is_container_alive(self) -> bool:
        return True

    def compaction_snapshot(self) -> str:
        return "clean"


class _FakeRuntime:
    def __init__(self, **kwargs: Any) -> None:
        self.board: BoardService = kwargs["board"]
        self.idle_transitions: list[tuple[str, bool]] = []
        self._idle_lock = threading.Lock()

    def prepare(self, _wids: Sequence[str]) -> None:
        return None

    def start_worker(self, wid: str) -> _FakeHandle:
        return _FakeHandle(container_name=f"fake-{wid}", workspace=_FakeWS(wid))

    def workspace_prompt(self) -> str:
        return "Workspace: fake"

    def set_worker_idle(self, wid: str, idle: bool) -> None:
        with self._idle_lock:
            self.idle_transitions.append((wid, bool(idle)))

    def checkpoint_state(self) -> None:
        return None

    def export_trunk(self, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)

    def stop_worker(self, _wid: str, *, isolated: bool = False) -> None:
        _ = isolated

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. Exact PF-010 reproduction: blocked task holder wakes on peer done
# ---------------------------------------------------------------------------


def test_pf010_repro_blocked_task_holder_wakes_on_peer_done_no_deadlock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces TB4-R2-3.2-PF-010: w3 holds t5 waiting on w1's t1 across > max_idle_completions
    text-only pauses; w3 must park cleanly, wake immediately on w1's `board done t1`, finish t5,
    and converge to COMPLETED instead of dying and stranding t5 forever.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-pf010-repro"

    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    w3_pauses = 0
    w3_saw_peer_wake_prompt = threading.Event()
    w3_paused_at_least_once = threading.Event()
    w3_lock = threading.Lock()
    w1_finished_t1 = threading.Event()

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        task: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        nonlocal w3_pauses
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None
        prompt_text = task or ""

        if wid == "w1":
            if not board.list_tasks(limit=10):
                board.post_task("t1 pipeline", worker_id="w1", claim=True)
                board.post_task("t2 ledger", worker_id="w1")
                board.post_task("t3 calendar", worker_id="w1")
                board.post_task("t4 form", worker_id="w1")
                board.post_task("t5 e2e harness", worker_id="w1")
                # Wait until w3 has claimed t5 and entered hold-wait (multiple pauses if hold_wait_max_sec is short).
                assert w3_paused_at_least_once.wait(timeout=5.0), "w3 never paused while holding t5"
                time.sleep(0.15)
                board.complete_task("t1", worker_id="w1", summary="pipeline landed")
                board.post_note("w1 t1 pipeline published", worker_id="w1")
                w1_finished_t1.set()
                return {"turns": 5, "total_tokens": 500, "phase": "complete", "pause": None, "warnings": []}

            integ_st, integ_task = board.integration_state()
            if integ_st == IntegrationState.UNLOCKED and integ_task is not None:
                try:
                    board.claim_task(integ_task.id, worker_id="w1")
                    board.finalize(worker_id="w1", summary="all verified")
                except Exception:
                    pass
            return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}

        if wid == "w2":
            open_t = board.list_tasks(status=BoardTaskStatus.OPEN, limit=10)
            for t in open_t:
                if t.id == "t2":
                    try:
                        board.claim_task("t2", worker_id="w2")
                        board.complete_task("t2", worker_id="w2", summary="ledger done")
                    except Exception:
                        pass
                    return {"turns": 2, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}
                if t.is_integration:
                    try:
                        board.claim_task(t.id, worker_id="w2")
                        board.finalize(worker_id="w2", summary="all verified by w2")
                    except Exception:
                        pass
                    return {"turns": 2, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}
            return {"turns": 1, "total_tokens": 20, "phase": "complete", "pause": None, "warnings": []}

        # wid == "w3"
        active = next(
            (t for t in board.list_tasks(status=BoardTaskStatus.IN_PROGRESS, limit=20) if t.claimed_by == "w3"),
            None,
        )
        if active is None:
            for tid in ("t3", "t4", "t5"):
                t = board.get_task(tid)
                if t is not None and t.status == BoardTaskStatus.OPEN:
                    try:
                        board.claim_task(tid, worker_id="w3")
                    except Exception:
                        continue
                    if tid in ("t3", "t4"):
                        board.complete_task(tid, worker_id="w3", summary=f"{tid} done")
                    else:
                        # Claimed t5; now pause waiting for w1's t1!
                        with w3_lock:
                            w3_pauses += 1
                            w3_paused_at_least_once.set()
                        return {"turns": 3, "total_tokens": 150, "phase": "complete", "pause": None, "warnings": []}
            integ_st, integ_task = board.integration_state()
            if integ_st == IntegrationState.UNLOCKED and integ_task is not None:
                try:
                    board.claim_task(integ_task.id, worker_id="w3")
                    board.finalize(worker_id="w3", summary="all verified by w3")
                except Exception:
                    pass
            return {"turns": 1, "total_tokens": 20, "phase": "complete", "pause": None, "warnings": []}

        # w3 holds t5
        if "Peer board activity occurred" in prompt_text:
            w3_saw_peer_wake_prompt.set()
        t1 = board.get_task("t1")
        if t1 is not None and t1.status == BoardTaskStatus.DONE:
            board.complete_task("t5", worker_id="w3", summary="full e2e green")
            return {"turns": 2, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}
        # Still waiting on w1 -> pause again (even if > max_idle_completions=2!).
        with w3_lock:
            w3_pauses += 1
            w3_paused_at_least_once.set()
        return {"turns": 1, "total_tokens": 30, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-PF-011",
        provider=_mock_provider(),
        workers_count=3,
        wall_timeout_sec=15,
        max_idle_completions=2,  # Low cap; w3 would have died under old code!
        hold_wait_max_sec=0.05,  # Short hold-wait ceiling so w3 pauses > max_idle_completions times!
        cold_start_barrier_timeout_sec=5.0,
        cold_start_settle_sec=0.1,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert w1_finished_t1.is_set()
    assert w3_pauses >= 3, f"Expected w3 to survive > max_idle_completions pauses, got {w3_pauses}"
    assert w3_saw_peer_wake_prompt.is_set(), "w3 should receive peer-activity wake prompt when t1 completes"


# ---------------------------------------------------------------------------
# 2. Healthy worker completing > max_idle_completions tasks never dies
# ---------------------------------------------------------------------------


def test_healthy_worker_completing_many_tasks_never_killed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker completing 6 separate tasks with max_idle_completions=2 must never die on task #3."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-many-tasks"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    w2_done_count = 0

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        nonlocal w2_done_count
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None

        if wid == "w1":
            if not board.list_tasks(limit=20):
                board.post_task("Subtask 1", worker_id="w1", claim=True)
                for i in range(2, 7):
                    board.post_task(f"Subtask {i}", worker_id="w1")
                board.complete_task("t1", worker_id="w1", summary="t1 done")
            return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}

        # wid == "w2" completes t2..t6 (5 tasks > max_idle_completions=2!) then [INTEGRATION]!
        open_t = board.list_tasks(status=BoardTaskStatus.OPEN, limit=20)
        if open_t:
            claimed = board.claim_next_task("w2")
            if claimed.is_integration:
                board.finalize(worker_id="w2", summary="finalized after 5 tasks")
            else:
                board.complete_task(claimed.id, worker_id="w2", summary="done")
                w2_done_count += 1
        return {"turns": 1, "total_tokens": 40, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-Git-011",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        max_idle_completions=2,
        cold_start_barrier_timeout_sec=5.0,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert w2_done_count == 5


# ---------------------------------------------------------------------------
# 3. Mutual-wait deadlock prevention between two task holders
# ---------------------------------------------------------------------------


def test_mutual_wait_between_two_task_holders_never_deadlocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When w1 holds t1 and w2 holds t2 and BOTH try to pause waiting on each other,
    atomic `_try_enter_hold_wait` prevents both from parking simultaneously and breaks the deadlock.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-mutual-wait"
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    both_claimed = threading.Barrier(2, timeout=5.0)
    saw_no_active_peer_hint = threading.Event()

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        workspace: Any,
        task: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None
        prompt_text = task or ""

        if "No peer worker is currently active" in prompt_text:
            saw_no_active_peer_hint.set()

        if wid == "w1":
            if not board.list_tasks(limit=10):
                board.post_task("t1", worker_id="w1", claim=True)
                board.post_task("t2", worker_id="w1")
                both_claimed.wait()
                workspace.call("bash", {"command": "board list"})
                # Pause immediately trying to wait on w2!
                return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}
            t1 = board.get_task("t1")
            if (
                t1 is not None
                and t1.status == BoardTaskStatus.IN_PROGRESS
                and t1.claimed_by == "w1"
                and ("No peer worker is currently active" in prompt_text or "Peer board activity" in prompt_text)
            ):
                board.complete_task("t1", worker_id="w1", summary="broke mutual wait")
                return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}
            integ_st, integ_task = board.integration_state()
            if integ_st == IntegrationState.UNLOCKED and integ_task is not None:
                try:
                    board.claim_task(integ_task.id, worker_id="w1")
                    board.finalize(worker_id="w1", summary="finalized")
                except Exception:
                    pass
            return {"turns": 1, "total_tokens": 30, "phase": "complete", "pause": None, "warnings": []}

        # wid == "w2"
        t2 = board.get_task("t2")
        if t2 is not None and t2.status == BoardTaskStatus.OPEN:
            board.claim_task("t2", worker_id="w2")
            both_claimed.wait()
            workspace.call("bash", {"command": "board list"})
            # Pause immediately trying to wait on w1!
            return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}
        if (
            t2 is not None
            and t2.status == BoardTaskStatus.IN_PROGRESS
            and t2.claimed_by == "w2"
            and ("No peer worker is currently active" in prompt_text or "Peer board activity" in prompt_text)
        ):
            board.complete_task("t2", worker_id="w2", summary="broke mutual wait")
            return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}
        integ_st, integ_task = board.integration_state()
        if integ_st == IntegrationState.UNLOCKED and integ_task is not None:
            try:
                board.claim_task(integ_task.id, worker_id="w2")
                board.finalize(worker_id="w2", summary="finalized by w2")
            except Exception:
                pass
        return {"turns": 1, "total_tokens": 30, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-PF-012",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        max_idle_completions=3,
        hold_wait_max_sec=30.0,  # Long hold-wait: must NOT wait 30s — mutual wait must break immediately!
        cold_start_barrier_timeout_sec=5.0,
        cold_start_settle_sec=0.1,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    t0 = time.monotonic()
    res = orch.run()
    elapsed = time.monotonic() - t0

    assert res.run_state.status == RunStatus.COMPLETED
    assert saw_no_active_peer_hint.is_set()
    assert elapsed < 5.0, f"Mutual wait should break immediately without waiting for hold_wait_max_sec (took {elapsed:.2f}s)"


# ---------------------------------------------------------------------------
# 4. Unresponsive sole task holder auto-releases task to idle peer
# ---------------------------------------------------------------------------


def test_unresponsive_sole_task_holder_auto_releases_to_idle_peer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If w2 holds the sole remaining task t2 and repeatedly returns text-only with zero progress,
    the orchestrator must auto-release t2 back to `open` so idle peer w1 claims it and finishes.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-auto-release"
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    w2_claimed_t2 = threading.Event()

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None

        if wid == "w1":
            if not board.list_tasks(limit=10):
                board.post_task("t1 by w1", worker_id="w1", claim=True)
                board.post_task("t2 stuck on w2", worker_id="w1")
                board.complete_task("t1", worker_id="w1", summary="t1 done")
                assert w2_claimed_t2.wait(timeout=5.0)
                return {"turns": 2, "total_tokens": 80, "phase": "complete", "pause": None, "warnings": []}

            open_t = board.list_tasks(status=BoardTaskStatus.OPEN, limit=10)
            if open_t:
                claimed = board.claim_next_task("w1")
                if claimed.is_integration:
                    board.finalize(worker_id="w1", summary="rescued and finalized")
                else:
                    board.complete_task(claimed.id, worker_id="w1", summary="rescued t2")
            return {"turns": 1, "total_tokens": 40, "phase": "complete", "pause": None, "warnings": []}

        # wid == "w2" claims t2 once, then becomes completely unresponsive (returns text-only forever).
        t2 = board.get_task("t2")
        if t2 is not None and t2.status == BoardTaskStatus.OPEN and not w2_claimed_t2.is_set():
            board.claim_task("t2", worker_id="w2")
            w2_claimed_t2.set()
        return {"turns": 1, "total_tokens": 20, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-PF-013",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        max_idle_completions=2,
        cold_start_barrier_timeout_sec=5.0,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    warning_codes = {w.code for w in res.warnings}
    assert "worker_task_auto_released" in warning_codes


# ---------------------------------------------------------------------------
# 5. Unresponsive [INTEGRATION] holder auto-releases to healthy peer
# ---------------------------------------------------------------------------


def test_unresponsive_integration_holder_auto_releases_to_peer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If a worker claims `[INTEGRATION]` and refuses to finalize, it must be auto-released so a peer finalizes."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-integ-release"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    w2_claimed_integ = threading.Event()

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None

        if wid == "w1":
            if not board.list_tasks(limit=10):
                board.post_task("t1", worker_id="w1", claim=True)
                board.complete_task("t1", worker_id="w1", summary="t1 done")
                assert w2_claimed_integ.wait(timeout=5.0)
                return {"turns": 2, "total_tokens": 60, "phase": "complete", "pause": None, "warnings": []}

            integ_st, integ_task = board.integration_state()
            if integ_st == IntegrationState.UNLOCKED and integ_task is not None:
                board.claim_task(integ_task.id, worker_id="w1")
                board.finalize(worker_id="w1", summary="w1 took over integration")
            return {"turns": 1, "total_tokens": 40, "phase": "complete", "pause": None, "warnings": []}

        # wid == "w2" grabs [INTEGRATION] once and then stops acting.
        integ_st, integ_task = board.integration_state()
        if integ_st == IntegrationState.UNLOCKED and integ_task is not None and not w2_claimed_integ.is_set():
            board.claim_task(integ_task.id, worker_id="w2")
            w2_claimed_integ.set()
        return {"turns": 1, "total_tokens": 20, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-Git-012",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        max_idle_completions=2,
        cold_start_barrier_timeout_sec=5.0,
        cold_start_settle_sec=0.05,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert any(w.code == "worker_task_auto_released" for w in res.warnings)


# ---------------------------------------------------------------------------
# 6 & 7. --resume orphan in_progress task recovery & missing [INTEGRATION] repair
# ---------------------------------------------------------------------------


def test_resume_releases_orphan_in_progress_task_from_dropped_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On --resume with shrunk workers_count (w3 dropped), any in_progress task owned by w3 is released."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-resume-orphan"
    run_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    with BoardService(run_dir / BOARD_DB_FILENAME) as b:
        b.post_task("t1 done", worker_id="w1")
        b.post_task("t2 orphaned on w3", worker_id="w1")
        b.claim_task("t1", worker_id="w1")
        b.complete_task("t1", worker_id="w1", summary="done")
        b.claim_task("t2", worker_id="w3")

    orch_ref: list[MultiWorkerOrchestrator] = []

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None
        open_t = board.list_tasks(status=BoardTaskStatus.OPEN, limit=10)
        if open_t:
            try:
                claimed = board.claim_next_task(wid)
            except Exception:
                return {"turns": 1, "total_tokens": 20, "phase": "complete", "pause": None, "warnings": []}
            if claimed.is_integration:
                board.finalize(worker_id=wid, summary="recovered orphan and finalized")
            else:
                board.complete_task(claimed.id, worker_id=wid, summary="finished orphaned t2")
        return {"turns": 1, "total_tokens": 30, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-Git-013",
        provider=_mock_provider(),
        workers_count=2,  # w3 is NOT part of active workers!
        resume=True,
        wall_timeout_sec=10,
        max_idle_completions=2,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert any(w.code == "orphan_task_released_on_resume" for w in res.warnings)


def test_resume_repairs_missing_integration_unlock_when_all_tasks_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If board.sqlite3 has all normal tasks done, finalized=0, and no active [INTEGRATION] row,
    startup/resume repairs the missing unlock instead of parking all workers forever.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-resume-missing-integ"
    run_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    with BoardService(run_dir / BOARD_DB_FILENAME) as b:
        b.post_task("t1", worker_id="w1")
        b.claim_task("t1", worker_id="w1")
        b.complete_task("t1", worker_id="w1", summary="done")

    # Simulate corrupted/missing integration row (e.g. deleted or legacy interrupted state).
    conn = sqlite3.connect(str(run_dir / BOARD_DB_FILENAME))
    try:
        conn.execute("DELETE FROM tasks WHERE is_integration = 1")
        conn.commit()
    finally:
        conn.close()

    orch_ref: list[MultiWorkerOrchestrator] = []

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None
        integ_st, integ_task = board.integration_state()
        if integ_st == IntegrationState.UNLOCKED and integ_task is not None:
            try:
                board.claim_task(integ_task.id, worker_id=wid)
                board.finalize(worker_id=wid, summary="finalized after repair")
            except Exception:
                pass
        return {"turns": 1, "total_tokens": 30, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-PF-014",
        provider=_mock_provider(),
        workers_count=2,
        resume=True,
        wall_timeout_sec=10,
        max_idle_completions=2,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED


# ---------------------------------------------------------------------------
# 8. Mid-run probe clears runtime idle flag (set_worker_idle(wid, False))
# ---------------------------------------------------------------------------


def test_midrun_probe_clears_runtime_idle_flag(tmp_path: Path) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-probe-idle-sync"
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-PF-015",
        provider=_mock_provider(),
        workers_count=2,
        midrun_idle_wake_sec=10.0,
        max_midrun_idle_probes=1,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    with BoardService(run_dir / BOARD_DB_FILENAME) as board:
        board.post_task("t1", worker_id="w1")
        board.post_task("t2", worker_id="w1")
        board.claim_task("t1", worker_id="w1")
        board.complete_task("t1", worker_id="w1", summary="done")
        board.claim_task("t2", worker_id="w1")

        rt = _FakeRuntime(board=board)
        orch._board = board
        orch._runtime = rt

        orch._enter_idle_parked("w2", 100.0)
        assert rt.idle_transitions[-1] == ("w2", True)

        all_tasks = board.list_tasks(limit=10)
        claimed = orch._try_claim_midrun_idle_wake("w2", all_tasks=all_tasks, now_mono=120.0)
        assert claimed is True
        assert rt.idle_transitions[-1] == ("w2", False), "Mid-run probe wake MUST clear runtime idle flag!"


# ---------------------------------------------------------------------------
# 9. BoardService.wait_for_board_change wakes immediately on mutations/notices
# ---------------------------------------------------------------------------


def test_board_wait_for_board_change_wakes_immediately_on_mutations(tmp_path: Path) -> None:
    with BoardService(tmp_path / BOARD_DB_FILENAME) as board:
        board.post_task("t1", worker_id="w1")
        board.post_task("t2", worker_id="w1")

        # (a) Wake on claim_task
        since = board.max_event_id()
        result_holder: list[Any] = []

        def _waiter(ev_id: int, wid: str | None = None) -> None:
            result_holder.append(board.wait_for_board_change(since_event_id=ev_id, timeout=3.0, worker_id=wid))

        t = threading.Thread(target=_waiter, args=(since,))
        t.start()
        time.sleep(0.03)
        board.claim_task("t1", worker_id="w1")
        t.join(timeout=2.0)
        assert result_holder and result_holder[-1].reason == "board_event"
        assert result_holder[-1].waited_ms < 500.0

        # (b) Wake on normal complete_task (without unlocking integration since t2 is still open)
        since = board.max_event_id()
        t = threading.Thread(target=_waiter, args=(since,))
        t.start()
        time.sleep(0.03)
        board.complete_task("t1", worker_id="w1", summary="done")
        t.join(timeout=2.0)
        assert result_holder[-1].reason == "board_event"
        assert result_holder[-1].waited_ms < 500.0

        # (c) Wake on post_note
        since = board.max_event_id()
        t = threading.Thread(target=_waiter, args=(since,))
        t.start()
        time.sleep(0.03)
        board.post_note("head updated", worker_id="w1")
        t.join(timeout=2.0)
        assert result_holder[-1].reason == "board_event"
        assert result_holder[-1].waited_ms < 500.0

        # (d) Wake on enqueue_worker_notice
        since = board.max_event_id()
        t = threading.Thread(target=_waiter, args=(since, "w2"))
        t.start()
        time.sleep(0.03)
        board.enqueue_worker_notice("w2", "hold_reminder", "please wrap up")
        t.join(timeout=2.0)
        assert result_holder[-1].reason == "worker_notice"
        assert result_holder[-1].waited_ms < 500.0


# ---------------------------------------------------------------------------
# 10. _run_subprocess_cancellable large (>64KB) stdin respects timeout & cancel
# ---------------------------------------------------------------------------


def test_run_subprocess_cancellable_large_stdin_respects_timeout_and_cancel() -> None:
    """Writing > 64KB stdin to a child that never reads stdin must NOT deadlock before timeout/cancel."""
    big_payload = b"x" * (256 * 1024)  # 256KB > 64KB Linux pipe buffer

    # (a) Timeout
    t0 = time.monotonic()
    rc, _out, _err, timed_out = _run_subprocess_cancellable(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin_bytes=big_payload,
        timeout_sec=0.2,
    )
    elapsed = time.monotonic() - t0
    assert timed_out is True
    assert rc == 124
    assert elapsed < 2.5, f"Large stdin write blocked timeout handling ({elapsed:.2f}s)"

    # (b) Cancellation
    cancel_ev = threading.Event()
    timer = threading.Timer(0.15, cancel_ev.set)
    timer.start()
    t1 = time.monotonic()
    try:
        with pytest.raises(ToolCancelled):
            _run_subprocess_cancellable(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdin_bytes=big_payload,
                timeout_sec=10.0,
                cancel_event=cancel_ev,
            )
    finally:
        timer.cancel()
    elapsed_cancel = time.monotonic() - t1
    assert elapsed_cancel < 2.5, f"Large stdin write blocked cancel handling ({elapsed_cancel:.2f}s)"


# ---------------------------------------------------------------------------
# 11. Exited leader excluded from healthy_workers so peer promotes cleanly
# ---------------------------------------------------------------------------


def test_exited_leader_excluded_from_healthy_workers_and_peer_promotes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If w1 refuses to post any task on an empty board and exits after max_idle_completions,
    w1 is added to `_exited_workers` and w2 promotes to leader to complete the run.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-exited-leader"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None
        if wid == "w1":
            # w1 refuses to post anything ever.
            return {"turns": 1, "total_tokens": 10, "phase": "complete", "pause": None, "warnings": []}

        # w2 takes over once promoted after w1 exits!
        if not board.list_tasks(limit=10):
            board.post_task("t1 by promoted w2", worker_id="w2", claim=True)
            board.complete_task("t1", worker_id="w2", summary="done")
        integ_st, integ_task = board.integration_state()
        if integ_st == IntegrationState.UNLOCKED and integ_task is not None:
            board.claim_task(integ_task.id, worker_id="w2")
            board.finalize(worker_id="w2", summary="finalized by promoted w2")
        return {"turns": 2, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-Git-014",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        max_idle_completions=1,
        cold_start_barrier_timeout_sec=0.2,
        cold_start_stall_timeout_sec=0.05,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert "w1" in orch._exited_workers


# ---------------------------------------------------------------------------
# 12. TOCTOU race: peer completes t1 AND claims t6 during w3's LLM turn
# ---------------------------------------------------------------------------


def test_hold_wait_does_not_miss_peer_event_during_inflight_llm_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If w1 finishes t1 AND claims t6 while w3's text-only LLM turn is in-flight, w3 must NOT
    miss the t1 completion event and sleep for hold_wait_max_sec (30s); it wakes immediately!
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-toctou-race"
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    w3_in_llm = threading.Event()
    w1_done_t1_and_claimed_t6 = threading.Event()

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None

        if wid == "w1":
            if not board.list_tasks(limit=10):
                board.post_task("t1", worker_id="w1", claim=True)
                board.post_task("t2 e2e harness", worker_id="w1")
                assert w3_in_llm.wait(timeout=5.0)
                # Complete t1 AND immediately post+claim t3 while w2 is still inside run_session!
                board.complete_task("t1", worker_id="w1", summary="t1 done")
                t3, _ = board.post_task("t3 long follow-up", worker_id="w1", claim=True)
                w1_done_t1_and_claimed_t6.set()
                # Wait until w2 finishes t2 before finishing t3!
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    t2_now = board.get_task("t2")
                    if t2_now is not None and t2_now.status == BoardTaskStatus.DONE:
                        break
                    time.sleep(0.02)
                board.complete_task(t3.id, worker_id="w1", summary="t3 done")
                integ_st, integ_task = board.integration_state()
                if integ_st == IntegrationState.UNLOCKED and integ_task is not None:
                    board.claim_task(integ_task.id, worker_id="w1")
                    board.finalize(worker_id="w1", summary="all done")
            return {"turns": 2, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}

        # wid == "w2" holds t2
        t2 = board.get_task("t2")
        if t2 is not None and t2.status == BoardTaskStatus.OPEN:
            board.claim_task("t2", worker_id="w2")
            # Simulate a tool call before the final LLM turn so guarded_ws records observed event_id.
            workspace.call("bash", {"command": "board list"})
            # Now simulate LLM thinking while w1 finishes t1 and claims t3!
            w3_in_llm.set()
            assert w1_done_t1_and_claimed_t6.wait(timeout=5.0)
            return {"turns": 2, "total_tokens": 80, "phase": "complete", "pause": None, "warnings": []}

        t1 = board.get_task("t1")
        if t2 is not None and t2.status == BoardTaskStatus.IN_PROGRESS and t1 is not None and t1.status == BoardTaskStatus.DONE:
            board.complete_task("t2", worker_id="w2", summary="t2 woke immediately without missing t1 done!")
        return {"turns": 1, "total_tokens": 30, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-PF-016",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        max_idle_completions=3,
        hold_wait_max_sec=30.0,  # Must NOT sleep 30s waiting on t6!
        cold_start_barrier_timeout_sec=5.0,
        cold_start_settle_sec=0.05,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    t0 = time.monotonic()
    res = orch.run()
    elapsed = time.monotonic() - t0

    assert res.run_state.status == RunStatus.COMPLETED
    assert elapsed < 4.0, f"w2 missed peer event during in-flight LLM turn (took {elapsed:.2f}s)"


# ---------------------------------------------------------------------------
# 13. Single-worker unresponsive holder terminates cleanly (no infinite loop)
# ---------------------------------------------------------------------------


def test_single_worker_unresponsive_holder_terminates_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a 1-worker run, if the sole worker claims a task and refuses to progress, it must
    auto-release the task and then terminate cleanly instead of spinning until wall_timeout.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-single-unresponsive"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    claimed_once = False

    def _fake_run_session(
        _directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        nonlocal claimed_once
        board = orch_ref[0]._board
        assert board is not None
        if not claimed_once:
            claimed_once = True
            board.post_task("t1 stuck", worker_id="w1", claim=True)
        return {"turns": 1, "total_tokens": 10, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-Git-015",
        provider=_mock_provider(),
        workers_count=1,
        wall_timeout_sec=10,
        max_idle_completions=2,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    t0 = time.monotonic()
    res = orch.run()
    elapsed = time.monotonic() - t0

    assert elapsed < 3.0, f"Single unresponsive worker should terminate well before wall_timeout (took {elapsed:.2f}s)"
    assert any(w.code == "worker_task_auto_released" for w in res.warnings)
    with BoardService(run_dir / BOARD_DB_FILENAME) as b:
        t1 = b.get_task("t1")
        assert t1 is not None and t1.status == BoardTaskStatus.OPEN


# ---------------------------------------------------------------------------
# 14. Arm symmetry: Git arm also wakes blocked task holder identically to PF
# ---------------------------------------------------------------------------


def test_git_arm_blocked_task_holder_symmetric_with_pf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm 100% Git/PF arm symmetry for blocked task-holder event wakeup."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-git-symmetry"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    w2_parked = threading.Event()
    w2_prompts: list[str] = []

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
        if wid == "w1":
            if not board.list_tasks(limit=10):
                board.post_task("t1", worker_id="w1", claim=True)
                board.post_task("t2", worker_id="w1")
                assert w2_parked.wait(timeout=5.0)
                time.sleep(0.05)
                board.complete_task("t1", worker_id="w1", summary="t1 done")
                return {"turns": 2, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}
            integ_st, integ_task = board.integration_state()
            if integ_st == IntegrationState.UNLOCKED and integ_task is not None:
                try:
                    board.claim_task(integ_task.id, worker_id="w1")
                    board.finalize(worker_id="w1", summary="git finalized")
                except Exception:
                    pass
            return {"turns": 1, "total_tokens": 20, "phase": "complete", "pause": None, "warnings": []}

        if task:
            w2_prompts.append(task)
        t2 = board.get_task("t2")
        if t2 is not None and t2.status == BoardTaskStatus.OPEN:
            board.claim_task("t2", worker_id="w2")
            w2_parked.set()
            return {"turns": 1, "total_tokens": 30, "phase": "complete", "pause": None, "warnings": []}
        t1 = board.get_task("t1")
        if t2 is not None and t2.status == BoardTaskStatus.IN_PROGRESS and t1 is not None and t1.status == BoardTaskStatus.DONE:
            board.complete_task("t2", worker_id="w2", summary="t2 done")
        integ_st, integ_task = board.integration_state()
        if integ_st == IntegrationState.UNLOCKED and integ_task is not None:
            try:
                board.claim_task(integ_task.id, worker_id="w2")
                board.finalize(worker_id="w2", summary="git finalized by w2")
            except Exception:
                pass
        return {"turns": 1, "total_tokens": 20, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-Git-016",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        max_idle_completions=2,
        hold_wait_max_sec=30.0,
        cold_start_barrier_timeout_sec=5.0,
        cold_start_settle_sec=0.05,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert any("Peer board activity occurred" in p and "Current board snapshot" in p for p in w2_prompts)


# ---------------------------------------------------------------------------
# 15. Mutual-wait with unclaimed OPEN task when all healthy peers hold tasks
# ---------------------------------------------------------------------------


def test_open_task_only_allows_hold_wait_when_free_healthy_peer_exists(tmp_path: Path) -> None:
    """An `OPEN` task must NOT allow hold-wait when all other healthy peers already hold
    `in_progress` tasks and are in `_hold_waiting_workers`.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)

    # (a) 2 healthy workers: w1 holds t1, w2 holds t2, t3 is OPEN -> no free peer exists!
    run_dir_2 = tmp_path / "run-open-2w"
    run_dir_2.mkdir(parents=True, exist_ok=True)
    cfg2 = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir_2,
        run_id="TB4-R2-3.2-PF-017a",
        provider=_mock_provider(),
        workers_count=2,
    )
    orch2 = MultiWorkerOrchestrator(cfg2, adapter=_FakeAdapter(spec))
    for wid in orch2.worker_ids:
        orch2._worker_snapshots[wid] = WorkerStateSnapshot(worker_id=wid, session_id=wid, status=WorkerStatus.RUNNING)

    with BoardService(run_dir_2 / BOARD_DB_FILENAME) as board:
        board.post_task("t1", worker_id="w1", claim=True)
        board.post_task("t2", worker_id="w1")
        board.post_task("t3 unclaimed open", worker_id="w1")
        board.claim_task("t2", worker_id="w2")
        all_tasks = board.list_tasks(limit=20)

        assert orch2._try_enter_hold_wait("w1", all_tasks) is True
        # Now w1 is hold-waiting and holds t1; w2 holds t2; t3 is OPEN but NO free peer exists!
        assert orch2._try_enter_hold_wait("w2", all_tasks) is False

    # (b) 3 healthy workers: w1 holds t1, w2 holds t2, w3 is free (no in_progress), t3 is OPEN -> allowed!
    run_dir_3 = tmp_path / "run-open-3w"
    run_dir_3.mkdir(parents=True, exist_ok=True)
    cfg3 = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir_3,
        run_id="TB4-R2-3.2-PF-017b",
        provider=_mock_provider(),
        workers_count=3,
    )
    orch3 = MultiWorkerOrchestrator(cfg3, adapter=_FakeAdapter(spec))
    for wid in orch3.worker_ids:
        orch3._worker_snapshots[wid] = WorkerStateSnapshot(worker_id=wid, session_id=wid, status=WorkerStatus.RUNNING)

    with BoardService(run_dir_3 / BOARD_DB_FILENAME) as board:
        board.post_task("t1", worker_id="w1", claim=True)
        board.post_task("t2", worker_id="w1")
        board.post_task("t3 unclaimed open", worker_id="w1")
        board.post_task("t4 extra open", worker_id="w1")
        board.claim_task("t2", worker_id="w2")
        tasks_before_w3 = board.list_tasks(limit=20)

        assert orch3._try_enter_hold_wait("w1", tasks_before_w3) is True
        # w3 is free (holds no in_progress task and is not hold-waiting), so w2 may wait.
        assert orch3._try_enter_hold_wait("w2", tasks_before_w3) is True

        # Once w3 claims t3, NO free peer remains even though t4 is still OPEN -> w3 MUST NOT park!
        board.claim_task("t3", worker_id="w3")
        tasks_after_w3 = board.list_tasks(limit=20)
        assert orch3._try_enter_hold_wait("w3", tasks_after_w3) is False


def test_mutual_wait_with_unclaimed_open_task_breaks_immediately_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: 2 healthy workers hold t1 and t2 while t3 is OPEN and both pause simultaneously.
    Because no free peer exists to claim t3, the second worker must NOT enter hold-wait for 30s.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-mutual-wait-with-open"
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    both_claimed = threading.Barrier(2, timeout=5.0)
    saw_no_active_peer_hint = threading.Event()

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        workspace: Any,
        task: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None
        prompt_text = task or ""

        if "No peer worker is currently active" in prompt_text:
            saw_no_active_peer_hint.set()

        if wid == "w1":
            if not board.list_tasks(limit=10):
                board.post_task("t1", worker_id="w1", claim=True)
                board.post_task("t2", worker_id="w1")
                board.post_task("t3 open backlog", worker_id="w1")
                both_claimed.wait()
                # Both workers observe the board AFTER both claims so neither wakes spuriously on claim events.
                workspace.call("bash", {"command": "board list"})
                return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}
            t1 = board.get_task("t1")
            if (
                t1 is not None
                and t1.status == BoardTaskStatus.IN_PROGRESS
                and t1.claimed_by == "w1"
                and ("No peer worker is currently active" in prompt_text or "Peer board activity" in prompt_text)
            ):
                board.complete_task("t1", worker_id="w1", summary="w1 broke mutual wait with open t3")
                return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}
        else:
            t2 = board.get_task("t2")
            if t2 is not None and t2.status == BoardTaskStatus.OPEN:
                board.claim_task("t2", worker_id="w2")
                both_claimed.wait()
                workspace.call("bash", {"command": "board list"})
                return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}
            if (
                t2 is not None
                and t2.status == BoardTaskStatus.IN_PROGRESS
                and t2.claimed_by == "w2"
                and ("No peer worker is currently active" in prompt_text or "Peer board activity" in prompt_text)
            ):
                board.complete_task("t2", worker_id="w2", summary="w2 broke mutual wait with open t3")
                return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}

        # Claim and finish remaining open tasks (t3 and [INTEGRATION]).
        open_t = board.list_tasks(status=BoardTaskStatus.OPEN, limit=10)
        if open_t:
            try:
                claimed = board.claim_next_task(wid)
            except Exception:
                return {"turns": 1, "total_tokens": 20, "phase": "complete", "pause": None, "warnings": []}
            if claimed.is_integration:
                board.finalize(worker_id=wid, summary="all done including open backlog")
            else:
                board.complete_task(claimed.id, worker_id=wid, summary=f"{claimed.id} done")
        return {"turns": 1, "total_tokens": 30, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-PF-017c",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        max_idle_completions=3,
        hold_wait_max_sec=30.0,  # Must break immediately without stalling 30s!
        cold_start_barrier_timeout_sec=5.0,
        cold_start_settle_sec=0.05,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    t0 = time.monotonic()
    res = orch.run()
    elapsed = time.monotonic() - t0

    assert res.run_state.status == RunStatus.COMPLETED
    assert saw_no_active_peer_hint.is_set()
    assert elapsed < 5.0, f"Mutual wait with open task stalled (took {elapsed:.2f}s)"


# ---------------------------------------------------------------------------
# 16. Non-bash tool calls do NOT swallow peer board events
# ---------------------------------------------------------------------------


def test_guarded_workspace_only_advances_observed_event_on_bash_or_own_board_event(tmp_path: Path) -> None:
    """`_LivenessGuardedWorkspace` has no dead `tool_call_count` and only advances
    `_last_observed_board_event_id` on `bash` (without swallowing concurrent peer events)
    or when the worker itself emitted a board event.
    """
    with BoardService(tmp_path / BOARD_DB_FILENAME) as board:
        board.post_task("t1", worker_id="w1", claim=True)
        board.post_task("t2", worker_id="w1")
        board.claim_task("t2", worker_id="w2")

        class _HookWS:
            def __init__(self) -> None:
                self.on_call: Any = None

            def compaction_status(self) -> str:
                return "clean"

            def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
                if self.on_call is not None:
                    self.on_call(name, args)
                return {"ok": True}

        inner = _HookWS()
        guarded = _LivenessGuardedWorkspace(
            inner,
            lambda: True,
            board=board,
            worker_id="w2",
        )
        assert not hasattr(guarded, "tool_call_count")
        assert not hasattr(guarded, "_tool_call_count")
        assert guarded.last_observed_board_event_id() == 0

        # Peer completes t1 before w2 invokes non-bash file tools -> must NOT swallow event!
        board.complete_task("t1", worker_id="w1", summary="t1 done")
        peer_done_ev = board.max_event_id()
        for non_bash in ("read_file", "edit_file", "write_file"):
            guarded.call(non_bash, {"path": "README.md"})
            assert guarded.last_observed_board_event_id() == 0, f"{non_bash} must not swallow peer event {peer_done_ev}"

        # Non-bash tool that emits a board event as w2 updates ONLY to w2's event id.
        def _emit_w2_note(_name: str, _args: dict[str, Any]) -> None:
            board.post_note("w2 self event", worker_id="w2")

        inner.on_call = _emit_w2_note
        guarded.call("read_file", {"path": "README.md"})
        w2_ev = board.max_event_id("w2")
        assert guarded.last_observed_board_event_id() == w2_ev

        # bash call advances to before_global_event_id without swallowing a peer event racing during bash.
        board.post_note("w1 pre-bash note", worker_id="w1")
        pre_bash_global = board.max_event_id()
        racing_peer_ev: list[int] = []

        def _peer_races_during_bash(_name: str, _args: dict[str, Any]) -> None:
            board.post_note("w1 concurrent note during bash", worker_id="w1")
            racing_peer_ev.append(board.max_event_id())

        inner.on_call = _peer_races_during_bash
        guarded.call("bash", {"command": "board list"})
        assert guarded.last_observed_board_event_id() == pre_bash_global
        assert guarded.last_observed_board_event_id() < racing_peer_ev[0]


def test_non_bash_tool_call_does_not_swallow_peer_done_before_hold_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: w1 completes t1 and claims t3 right BEFORE w2 runs `read_file` / `edit_file`
    and then pauses. w2 must wake immediately instead of sleeping for `hold_wait_max_sec` (30s).
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-non-bash-no-swallow"
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    w2_ready_for_peer_done = threading.Event()
    w1_done_t1_and_claimed_t3 = threading.Event()

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None

        if wid == "w1":
            if not board.list_tasks(limit=10):
                board.post_task("t1", worker_id="w1", claim=True)
                board.post_task("t2", worker_id="w1")
                assert w2_ready_for_peer_done.wait(timeout=5.0)
                board.complete_task("t1", worker_id="w1", summary="t1 done")
                t3, _ = board.post_task("t3 long follow-up", worker_id="w1", claim=True)
                w1_done_t1_and_claimed_t3.set()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    t2_now = board.get_task("t2")
                    if t2_now is not None and t2_now.status == BoardTaskStatus.DONE:
                        break
                    time.sleep(0.02)
                board.complete_task(t3.id, worker_id="w1", summary="t3 done")
                integ_st, integ_task = board.integration_state()
                if integ_st == IntegrationState.UNLOCKED and integ_task is not None:
                    board.claim_task(integ_task.id, worker_id="w1")
                    board.finalize(worker_id="w1", summary="all done")
            return {"turns": 2, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}

        t2 = board.get_task("t2")
        if t2 is not None and t2.status == BoardTaskStatus.OPEN:
            board.claim_task("t2", worker_id="w2")
            workspace.call("bash", {"command": "board list"})
            # Wait for w1 to complete t1 and claim t3 BEFORE w2 runs non-bash tools!
            w2_ready_for_peer_done.set()
            assert w1_done_t1_and_claimed_t3.wait(timeout=5.0)
            workspace.call("read_file", {"path": "notes.txt"})
            workspace.call("edit_file", {"path": "notes.txt", "old": "a", "new": "b"})
            return {"turns": 3, "total_tokens": 90, "phase": "complete", "pause": None, "warnings": []}

        t1 = board.get_task("t1")
        if t2 is not None and t2.status == BoardTaskStatus.IN_PROGRESS and t1 is not None and t1.status == BoardTaskStatus.DONE:
            board.complete_task("t2", worker_id="w2", summary="t2 woke immediately after non-bash tools!")
        return {"turns": 1, "total_tokens": 30, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-PF-018",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        max_idle_completions=3,
        hold_wait_max_sec=30.0,  # Must NOT sleep 30s because read_file/edit_file didn't swallow t1 done!
        cold_start_barrier_timeout_sec=5.0,
        cold_start_settle_sec=0.05,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    t0 = time.monotonic()
    res = orch.run()
    elapsed = time.monotonic() - t0

    assert res.run_state.status == RunStatus.COMPLETED
    assert elapsed < 4.0, f"Non-bash tool call swallowed peer board done event (took {elapsed:.2f}s)"


# ---------------------------------------------------------------------------
# 17. Two-worker unresponsive ping-pong terminates cleanly (no wall_timeout spin)
# ---------------------------------------------------------------------------


def test_two_unresponsive_workers_ping_pong_terminates_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When two workers repeatedly claim the same task and return text-only with zero progress,
    each worker exits cleanly after `auto_release_count >= 2` instead of ping-ponging until `wall_timeout_sec`.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-ping-pong"
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    call_counts = {"w1": 0, "w2": 0}
    counts_lock = threading.Lock()

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        with counts_lock:
            call_counts[wid] = call_counts.get(wid, 0) + 1
        board = orch_ref[0]._board
        assert board is not None
        if wid == "w1" and not board.list_tasks(limit=10):
            board.post_task("t1 pingpong", worker_id="w1", claim=True)
        else:
            open_t = board.list_tasks(status=BoardTaskStatus.OPEN, limit=10)
            if open_t:
                with contextlib.suppress(Exception):
                    board.claim_next_task(wid)
        return {"turns": 1, "total_tokens": 10, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-PF-019",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=15,
        max_idle_completions=1,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    t0 = time.monotonic()
    res = orch.run()
    elapsed = time.monotonic() - t0

    assert elapsed < 4.0, f"Two unresponsive ping-ponging workers spun instead of exiting cleanly ({elapsed:.2f}s)"
    assert res.run_state.pause_reason != "wall_timeout"
    assert any(w.code == "worker_task_auto_released" for w in res.warnings)
    assert call_counts["w1"] < 20 and call_counts["w2"] < 20
    with BoardService(run_dir / BOARD_DB_FILENAME) as b:
        t1 = b.get_task("t1")
        assert t1 is not None and t1.status == BoardTaskStatus.OPEN


# ---------------------------------------------------------------------------
# 18. Host worker_notice wakes hold-waiter WITHOUT falsely claiming peer activity
# ---------------------------------------------------------------------------


def test_hold_wait_worker_notice_wakeup_delivers_notice_without_false_peer_activity_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a hold-waiting worker is woken solely by a host `worker_notice` (no board event),
    it must receive `[BOARD NOTICE]` without falsely being told `Peer board activity occurred`.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-worker-notice-wake"
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    w2_in_hold = threading.Event()
    notice_prompt_box: list[str] = []

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        workspace: Any,
        task: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None
        prompt_text = task or ""

        if wid == "w1":
            if not board.list_tasks(limit=10):
                board.post_task("t1", worker_id="w1", claim=True)
                board.post_task("t2", worker_id="w1")
                assert w2_in_hold.wait(timeout=5.0)
                time.sleep(0.08)
                board.enqueue_worker_notice("w2", "hold_reminder", "host reminder only")
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    t2_now = board.get_task("t2")
                    if t2_now is not None and t2_now.status == BoardTaskStatus.DONE:
                        break
                    time.sleep(0.02)
                board.complete_task("t1", worker_id="w1", summary="t1 done")
            integ_st, integ_task = board.integration_state()
            if integ_st == IntegrationState.UNLOCKED and integ_task is not None:
                try:
                    board.claim_task(integ_task.id, worker_id="w1")
                    board.finalize(worker_id="w1", summary="done")
                except Exception:
                    pass
            return {"turns": 1, "total_tokens": 20, "phase": "complete", "pause": None, "warnings": []}

        t2 = board.get_task("t2")
        if t2 is not None and t2.status == BoardTaskStatus.OPEN:
            board.claim_task("t2", worker_id="w2")
            workspace.call("bash", {"command": "board list"})
            w2_in_hold.set()
            return {"turns": 1, "total_tokens": 20, "phase": "complete", "pause": None, "warnings": []}
        if "[BOARD NOTICE] host reminder only" in prompt_text:
            notice_prompt_box.append(prompt_text)
            board.complete_task("t2", worker_id="w2", summary="t2 done after host notice")
        return {"turns": 1, "total_tokens": 10, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-PF-020",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        max_idle_completions=2,
        hold_wait_max_sec=30.0,
        cold_start_barrier_timeout_sec=5.0,
        cold_start_settle_sec=0.05,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert len(notice_prompt_box) == 1
    assert "[BOARD NOTICE] host reminder only" in notice_prompt_box[0]
    assert "Peer board activity occurred" not in notice_prompt_box[0]
    assert "You still hold active task `t2`" in notice_prompt_box[0]


# ---------------------------------------------------------------------------
# 19. hold_wait_max_sec=0 cleanly bypasses hold-wait without tight spinning
# ---------------------------------------------------------------------------


def test_hold_wait_max_sec_zero_bypasses_hold_wait_without_spinning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `hold_wait_max_sec=0.0`, a paused task holder must bypass hold-wait cleanly
    (falling through to normal idle_completions + auto-release) instead of tight-spinning.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-hold-wait-zero"
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    orch_ref: list[MultiWorkerOrchestrator] = []
    w2_claimed_once = threading.Event()
    w2_calls = 0

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        nonlocal w2_calls
        wid = Path(directory).name
        board = orch_ref[0]._board
        assert board is not None

        if wid == "w1":
            if not board.list_tasks(limit=10):
                board.post_task("t1", worker_id="w1", claim=True)
                board.post_task("t2", worker_id="w1")
                assert w2_claimed_once.wait(timeout=5.0)
                # Wait until w2 auto-releases t2 (since hold_wait_max_sec=0 disables hold-wait).
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    t2_now = board.get_task("t2")
                    if t2_now is not None and t2_now.status == BoardTaskStatus.OPEN:
                        break
                    time.sleep(0.02)
                board.complete_task("t1", worker_id="w1", summary="t1 done")
                return {"turns": 2, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}
            open_t = board.list_tasks(status=BoardTaskStatus.OPEN, limit=10)
            if open_t:
                claimed = board.claim_next_task("w1")
                if claimed.is_integration:
                    board.finalize(worker_id="w1", summary="finished t1 and rescued t2")
                else:
                    board.complete_task(claimed.id, worker_id="w1", summary="t2 rescued")
            return {"turns": 1, "total_tokens": 30, "phase": "complete", "pause": None, "warnings": []}

        w2_calls += 1
        t2 = board.get_task("t2")
        if t2 is not None and t2.status == BoardTaskStatus.OPEN and not w2_claimed_once.is_set():
            board.claim_task("t2", worker_id="w2")
            w2_claimed_once.set()
        return {"turns": 1, "total_tokens": 10, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R2-3.2-PF-021",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        max_idle_completions=2,
        hold_wait_max_sec=0.0,
        cold_start_barrier_timeout_sec=5.0,
        cold_start_settle_sec=0.05,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    t0 = time.monotonic()
    res = orch.run()
    elapsed = time.monotonic() - t0

    assert res.run_state.status == RunStatus.COMPLETED
    assert elapsed < 4.0
    assert any(w.code == "worker_task_auto_released" for w in res.warnings)
    assert w2_calls <= 10



