"""Regression tests for resuming paused workers with no active or open board tasks."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
from pf_runner.board import BoardService
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    RunStatus,
    WorkerStatus,
)
from pf_runner.host_archive import archive, save
from pf_runner.host_provider import Provider
from pf_runner.orchestrator import (
    MultiWorkerOrchestrator,
    RunConfig,
    _read_saved_session_phase,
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


def _make_fake_task_dir(tmp_path: Path) -> Path:
    task_dir = tmp_path / "fake-task"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Solve the benchmark task.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path, *, workdir: str = "/app") -> Any:
    return SimpleNamespace(
        slug="synthetic-task",
        task_dir=task_dir,
        instruction_text="Solve the benchmark task.",
        workdir=workdir,
        artifacts=(),
    )


class _FakeAdapter:
    def __init__(self, spec: Any) -> None:
        self._spec = spec

    def load_task(self, _task_dir: Path) -> Any:
        return self._spec


class _FakeWorkspace:
    def __init__(self, wid: str = "w1") -> None:
        self.identity = {"kind": "fake", "worker": wid, "workdir": "/app"}

    def compaction_status(self) -> str:
        return "clean"

    def call(self, _name: str, _arguments: dict[str, Any]) -> dict[str, Any]:
        return {"exit_code": 0, "output": "ok"}


@dataclass
class _FakeHandle:
    container_name: str
    workspace: _FakeWorkspace

    def is_container_alive(self) -> bool:
        return True

    def compaction_snapshot(self) -> str:
        return "clean"


class _FakeRuntime:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def prepare(self, _worker_ids: tuple[str, ...]) -> None:
        return None

    def start_worker(self, wid: str) -> _FakeHandle:
        return _FakeHandle(container_name=f"fake-{wid}", workspace=_FakeWorkspace(wid))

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


def _seed_worker_checkpoint(
    run_dir: Path,
    worker_id: str,
    *,
    phase: str,
    pause: str | None = None,
    turns: int = 53,
    provider: Provider | None = None,
) -> Path:
    """Create a realistic `workers/<wid>/session.sqlite3` matching the production checkpoint shape."""
    prov = provider or _mock_provider()
    session_dir = run_dir / WORKERS_DIRNAME / worker_id
    state: dict[str, Any] = {
        "id": f"sess-{worker_id}",
        "origin": prov.identity,
        "provider": prov.identity,
        "workspace": {"kind": "fake", "worker": worker_id, "workdir": "/app"},
        "git_commit_short": "641b0be",
        "phase": phase,
        "tasks": ["Initial prompt"],
        "draft_paths": [],
        "messages": [
            {"role": "system", "content": "Work on the task."},
            {"role": "user", "content": "Initial prompt"},
        ],
        "pending_hash": None,
        "last_prompt_tokens": 1200,
        "last_prompt_msg_count": 2,
        "active_tool": None,
        "queue": [],
        "answer": "Done" if phase == "complete" else None,
        "logical_id": f"logical-{worker_id}",
        "portable_for": None,
        "pause": pause,
        "turns": turns,
        "compaction_tier1_count": 0,
        "compaction_tier2_count": 0,
        "compaction_tokens": 0,
        "total_tokens": 5000,
        "warnings": [],
    }
    with archive(session_dir) as db, db:
        save(db, state)
    return session_dir / SESSION_DB_FILENAME


def _seed_git006_board(run_dir: Path) -> None:
    """Seed board.sqlite3 matching TB4-R1-4.1-Git-006: t1 done by w1, t2/t3 in_progress by w2/w3."""
    with BoardService(run_dir / BOARD_DB_FILENAME) as board:
        t1, _ = board.post_task("Subtask 1", desc="scope 1", worker_id="w1")
        t2, _ = board.post_task("Subtask 2", desc="scope 2", worker_id="w1")
        t3, _ = board.post_task("Subtask 3", desc="scope 3", worker_id="w1")
        board.claim_task(t1.id, worker_id="w1")
        board.complete_task(t1.id, worker_id="w1", summary="t1 complete")
        board.claim_task(t2.id, worker_id="w2")
        board.claim_task(t3.id, worker_id="w3")


def _wait_for_condition(pred: Callable[[], bool], *, timeout_sec: float = 5.0, interval_sec: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval_sec)
    return pred()


# ---------------------------------------------------------------------------
# 1. Read-only checkpoint phase inspection (including Git-006 shape & failures)
# ---------------------------------------------------------------------------


def test_read_saved_session_phase_handles_checkpoint_shapes_and_unreadable_dbs(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-phase-probe"

    # Production TB4-R1-4.1-Git-006 w1 shape: phase="paused", pause="wall_timeout", turns=53.
    paused_db = _seed_worker_checkpoint(run_dir, "w1", phase="paused", pause="wall_timeout", turns=53)
    before_bytes = paused_db.read_bytes()
    assert _read_saved_session_phase(paused_db) == "paused"
    assert paused_db.read_bytes() == before_bytes

    # Other valid phases.
    complete_db = _seed_worker_checkpoint(run_dir, "w2", phase="complete", pause=None, turns=54)
    assert _read_saved_session_phase(complete_db) == "complete"

    running_db = _seed_worker_checkpoint(run_dir, "w3", phase="running", pause=None, turns=12)
    assert _read_saved_session_phase(running_db) == "running"

    model_db = _seed_worker_checkpoint(run_dir, "w4", phase="model", pause="wall_timeout", turns=7)
    assert _read_saved_session_phase(model_db) == "model"

    tools_db = _seed_worker_checkpoint(run_dir, "w5", phase="tools", pause="operator_stop", turns=8)
    assert _read_saved_session_phase(tools_db) == "tools"

    # Missing file -> None.
    assert _read_saved_session_phase(tmp_path / "does-not-exist" / SESSION_DB_FILENAME) is None

    # Corrupt non-SQLite file -> None (never raises).
    corrupt_db = tmp_path / "corrupt.sqlite3"
    corrupt_db.write_bytes(b"definitely-not-a-sqlite-header")
    assert _read_saved_session_phase(corrupt_db) is None

    # SQLite DB without checkpoint table -> None.
    no_table_db = tmp_path / "no_table.sqlite3"
    conn = sqlite3.connect(no_table_db)
    conn.execute("CREATE TABLE other(id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()
    assert _read_saved_session_phase(no_table_db) is None

    # SQLite DB with empty checkpoint table -> None.
    empty_ckpt_db = tmp_path / "empty_ckpt.sqlite3"
    conn = sqlite3.connect(empty_ckpt_db)
    conn.execute("CREATE TABLE checkpoint(id INTEGER PRIMARY KEY, state TEXT NOT NULL)")
    conn.commit()
    conn.close()
    assert _read_saved_session_phase(empty_ckpt_db) is None

    # Malformed JSON and missing/empty phase -> None.
    bad_json_db = tmp_path / "bad_json.sqlite3"
    conn = sqlite3.connect(bad_json_db)
    conn.execute("CREATE TABLE checkpoint(id INTEGER PRIMARY KEY, state TEXT NOT NULL)")
    conn.execute("INSERT INTO checkpoint(id, state) VALUES(1, '{not-json')")
    conn.commit()
    conn.close()
    assert _read_saved_session_phase(bad_json_db) is None

    missing_phase_db = tmp_path / "missing_phase.sqlite3"
    conn = sqlite3.connect(missing_phase_db)
    conn.execute("CREATE TABLE checkpoint(id INTEGER PRIMARY KEY, state TEXT NOT NULL)")
    conn.execute("INSERT INTO checkpoint(id, state) VALUES(1, ?)", (json.dumps({"turns": 5}),))
    conn.commit()
    conn.close()
    assert _read_saved_session_phase(missing_phase_db) is None


# ---------------------------------------------------------------------------
# 2. Paused idle worker resumes once with task=None, then parks cleanly in WAITING
# ---------------------------------------------------------------------------


def test_resume_paused_idle_worker_resumes_interrupted_turn_then_parks_in_waiting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-resume-paused-idle"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    _seed_git006_board(run_dir)
    _seed_worker_checkpoint(run_dir, "w1", phase="paused", pause="wall_timeout", turns=53)
    _seed_worker_checkpoint(run_dir, "w2", phase="paused", pause="wall_timeout", turns=47)
    _seed_worker_checkpoint(run_dir, "w3", phase="paused", pause="wall_timeout", turns=36)

    calls_lock = threading.Lock()
    calls: dict[str, list[str | None]] = {"w1": [], "w2": [], "w3": []}
    w1_resumed_once = threading.Event()
    allow_peers_finish = threading.Event()

    orch = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task_dir,
            arm=Arm.GIT,
            run_dir=run_dir,
            run_id="TB4-R1-4.1-Git-006",
            provider=_mock_provider(),
            workers_count=3,
            wall_timeout_sec=30,
            resume=True,
            skip_verifier=True,
            watchdog_interval_sec=0.05,
        ),
        adapter=_FakeAdapter(spec),
    )

    def _stub_run_session(
        directory: Path,
        _provider: Provider,
        _workspace: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        task_arg = kwargs.get("task")
        with calls_lock:
            calls[wid].append(task_arg)

        if wid == "w1":
            w1_resumed_once.set()
            return {"turns": 54, "total_tokens": 5200, "phase": "complete", "pause": None, "warnings": []}

        # Peers wait until test verifies w1 resumed once and then entered WAITING cleanly.
        allow_peers_finish.wait(timeout=5.0)
        assert orch._board is not None
        if wid == "w2":
            orch._board.complete_task("t2", worker_id="w2", summary="t2 done")
            return {"turns": 48, "total_tokens": 5100, "phase": "complete", "pause": None, "warnings": []}

        # w3 finishes t3, claims unlocked [INTEGRATION], and finalizes the run.
        _wait_for_condition(lambda: orch._board.get_task("t2").status.value == "done", timeout_sec=5.0)
        # This scenario has no claimable work for w1, including during peer teardown.
        with orch._board._lock:
            _, _, unlocked = orch._board.complete_task("t3", worker_id="w3", summary="t3 done")
            assert unlocked is not None
            orch._board.claim_task(unlocked.id, worker_id="w3")
            orch._board.finalize(worker_id="w3", summary="all done")
        return {"turns": 37, "total_tokens": 5100, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _stub_run_session)

    result_box: dict[str, Any] = {}

    def _runner() -> None:
        result_box["res"] = orch.run()

    t = threading.Thread(target=_runner, daemon=True)
    t.start()

    # 1. w1 MUST resume its paused session without being stalled by must_wait_idle.
    assert w1_resumed_once.wait(timeout=5.0), "Paused idle worker w1 was never resumed!"

    # 2. After finishing its resumed pass (phase="complete"), w1 must park cleanly in WAITING.
    assert _wait_for_condition(
        lambda: orch._worker_snapshots.get("w1") is not None
        and orch._worker_snapshots["w1"].status == WorkerStatus.WAITING,
        timeout_sec=5.0,
    ), "w1 did not enter WAITING after completing its resumed pass!"

    # Give the loop a brief window to confirm w1 does NOT burn tokens with a second call while idle.
    time.sleep(0.15)
    with calls_lock:
        assert calls["w1"] == [None]

    allow_peers_finish.set()
    t.join(timeout=10.0)
    assert not t.is_alive()

    res = result_box["res"]
    assert res.run_state.status == RunStatus.COMPLETED
    with calls_lock:
        assert calls["w1"] == [None]
        assert calls["w2"][0] is None
        assert calls["w3"][0] is None


# ---------------------------------------------------------------------------
# 3. Completed idle worker stays in WAITING without calling run_session
# ---------------------------------------------------------------------------


def test_resume_complete_idle_worker_stays_in_waiting_without_calling_run_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-resume-complete-idle"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    _seed_git006_board(run_dir)
    _seed_worker_checkpoint(run_dir, "w1", phase="complete", pause=None, turns=54)
    _seed_worker_checkpoint(run_dir, "w2", phase="paused", pause="wall_timeout", turns=47)
    _seed_worker_checkpoint(run_dir, "w3", phase="paused", pause="wall_timeout", turns=36)

    calls_lock = threading.Lock()
    calls: dict[str, list[str | None]] = {"w1": [], "w2": [], "w3": []}
    peers_started = threading.Event()
    allow_peers_finish = threading.Event()

    orch = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task_dir,
            arm=Arm.GIT,
            run_dir=run_dir,
            run_id="TB4-R1-4.1-Git-006",
            provider=_mock_provider(),
            workers_count=3,
            wall_timeout_sec=30,
            resume=True,
            skip_verifier=True,
            watchdog_interval_sec=0.05,
        ),
        adapter=_FakeAdapter(spec),
    )

    def _stub_run_session(
        directory: Path,
        _provider: Provider,
        _workspace: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        with calls_lock:
            calls[wid].append(kwargs.get("task"))
            if calls["w2"] and calls["w3"]:
                peers_started.set()

        if wid == "w1":
            return {"turns": 55, "total_tokens": 5500, "phase": "complete", "pause": None, "warnings": []}

        allow_peers_finish.wait(timeout=5.0)
        assert orch._board is not None
        if wid == "w2":
            orch._board.complete_task("t2", worker_id="w2", summary="t2 done")
            return {"turns": 48, "total_tokens": 5100, "phase": "complete", "pause": None, "warnings": []}

        _wait_for_condition(lambda: orch._board.get_task("t2").status.value == "done", timeout_sec=5.0)
        # This scenario has no claimable work for w1, including during peer teardown.
        with orch._board._lock:
            _, _, unlocked = orch._board.complete_task("t3", worker_id="w3", summary="t3 done")
            assert unlocked is not None
            orch._board.claim_task(unlocked.id, worker_id="w3")
            orch._board.finalize(worker_id="w3", summary="all done")
        return {"turns": 37, "total_tokens": 5100, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _stub_run_session)

    result_box: dict[str, Any] = {}
    t = threading.Thread(target=lambda: result_box.setdefault("res", orch.run()), daemon=True)
    t.start()

    assert peers_started.wait(timeout=5.0)
    # Wait several idle-poll cycles to verify w1 stays parked in WAITING and never calls run_session.
    time.sleep(0.2)
    with calls_lock:
        assert calls["w1"] == []
    assert orch._worker_snapshots["w1"].status == WorkerStatus.WAITING

    allow_peers_finish.set()
    t.join(timeout=10.0)
    assert not t.is_alive()

    assert result_box["res"].run_state.status == RunStatus.COMPLETED
    with calls_lock:
        assert calls["w1"] == []


# ---------------------------------------------------------------------------
# 4. Completed idle worker wakes directly with open-task prompt when task unlocks
# ---------------------------------------------------------------------------


def test_resume_complete_idle_worker_wakes_with_open_task_prompt_when_task_appears(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-resume-complete-wake"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    with BoardService(run_dir / BOARD_DB_FILENAME) as board:
        t1, _ = board.post_task("Subtask 1", desc="scope 1", worker_id="w1")
        t2, _ = board.post_task("Subtask 2", desc="scope 2", worker_id="w1")
        board.claim_task(t1.id, worker_id="w1")
        board.complete_task(t1.id, worker_id="w1", summary="t1 done")
        board.claim_task(t2.id, worker_id="w2")

    _seed_worker_checkpoint(run_dir, "w1", phase="complete", pause=None, turns=20)
    _seed_worker_checkpoint(run_dir, "w2", phase="paused", pause="wall_timeout", turns=18)

    calls_lock = threading.Lock()
    calls: dict[str, list[str | None]] = {"w1": [], "w2": []}
    w2_started = threading.Event()
    allow_w2_unlock = threading.Event()

    orch = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task_dir,
            arm=Arm.GIT,
            run_dir=run_dir,
            run_id="TB4-R1-4.1-Git-006",
            provider=_mock_provider(),
            workers_count=2,
            wall_timeout_sec=30,
            max_idle_completions=0,
            resume=True,
            skip_verifier=True,
            watchdog_interval_sec=0.05,
        ),
        adapter=_FakeAdapter(spec),
    )

    def _stub_run_session(
        directory: Path,
        _provider: Provider,
        _workspace: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        task_arg = kwargs.get("task")
        with calls_lock:
            calls[wid].append(task_arg)

        assert orch._board is not None
        if wid == "w2":
            w2_started.set()
            allow_w2_unlock.wait(timeout=5.0)
            # Finish t2 to unlock [INTEGRATION], leaving it open for w1 to claim.
            orch._board.complete_task("t2", worker_id="w2", summary="t2 done")
            return {"turns": 19, "total_tokens": 5100, "phase": "complete", "pause": None, "warnings": []}

        # w1 wakes up when [INTEGRATION] becomes open and receives the open-task continuation prompt!
        open_tasks = [t for t in orch._board.list_tasks(limit=100) if t.status.value == "open"]
        assert len(open_tasks) == 1
        orch._board.claim_task(open_tasks[0].id, worker_id="w1")
        orch._board.finalize(worker_id="w1", summary="integrated by w1")
        return {"turns": 21, "total_tokens": 5200, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _stub_run_session)

    result_box: dict[str, Any] = {}
    t = threading.Thread(target=lambda: result_box.setdefault("res", orch.run()), daemon=True)
    t.start()

    assert w2_started.wait(timeout=5.0)
    time.sleep(0.15)
    with calls_lock:
        assert calls["w1"] == []

    allow_w2_unlock.set()
    t.join(timeout=10.0)
    assert not t.is_alive()

    assert result_box["res"].run_state.status == RunStatus.COMPLETED
    with calls_lock:
        assert len(calls["w1"]) == 1
        assert isinstance(calls["w1"][0], str)
        assert "open tasks on the board" in calls["w1"][0]


# ---------------------------------------------------------------------------
# 5. Unreadable / corrupt session.sqlite3 treated as unfinished (Operator Sovereignty)
# ---------------------------------------------------------------------------


def test_resume_unreadable_session_db_treated_as_unfinished_without_blocking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-resume-corrupt-db"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    with BoardService(run_dir / BOARD_DB_FILENAME) as board:
        t1, _ = board.post_task("Subtask 1", desc="scope 1", worker_id="w1")
        t2, _ = board.post_task("Subtask 2", desc="scope 2", worker_id="w1")
        board.claim_task(t1.id, worker_id="w1")
        board.complete_task(t1.id, worker_id="w1", summary="t1 done")
        board.claim_task(t2.id, worker_id="w2")

    # Corrupt w1 session.sqlite3 (non-empty but unreadable as SQLite).
    w1_db = run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME
    w1_db.parent.mkdir(parents=True, exist_ok=True)
    w1_db.write_bytes(b"corrupt-sqlite-payload")
    _seed_worker_checkpoint(run_dir, "w2", phase="paused", pause="wall_timeout", turns=10)

    calls_lock = threading.Lock()
    calls: dict[str, list[str | None]] = {"w1": [], "w2": []}
    w1_called = threading.Event()
    allow_w2_finish = threading.Event()

    orch = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task_dir,
            arm=Arm.GIT,
            run_dir=run_dir,
            run_id="TB4-R1-4.1-Git-006",
            provider=_mock_provider(),
            workers_count=2,
            wall_timeout_sec=30,
            resume=True,
            skip_verifier=True,
            watchdog_interval_sec=0.05,
        ),
        adapter=_FakeAdapter(spec),
    )

    def _stub_run_session(
        directory: Path,
        _provider: Provider,
        _workspace: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        with calls_lock:
            calls[wid].append(kwargs.get("task"))
        if wid == "w1":
            # Simulate recovery replacing the unreadable DB once run_session runs so summary metrics finish cleanly.
            w1_db.unlink(missing_ok=True)
            _seed_worker_checkpoint(run_dir, "w1", phase="complete", pause=None, turns=1)
            w1_called.set()
            return {"turns": 1, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}

        allow_w2_finish.wait(timeout=5.0)
        assert orch._board is not None
        # This scenario has no claimable work for w1, including during peer teardown.
        with orch._board._lock:
            _, _, unlocked = orch._board.complete_task("t2", worker_id="w2", summary="t2 done")
            assert unlocked is not None
            orch._board.claim_task(unlocked.id, worker_id="w2")
            orch._board.finalize(worker_id="w2", summary="done")
        return {"turns": 11, "total_tokens": 200, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _stub_run_session)

    result_box: dict[str, Any] = {}
    t = threading.Thread(target=lambda: result_box.setdefault("res", orch.run()), daemon=True)
    t.start()

    assert w1_called.wait(timeout=5.0), "Unreadable session DB should be treated as unfinished!"
    assert _wait_for_condition(
        lambda: orch._worker_snapshots["w1"].status == WorkerStatus.WAITING,
        timeout_sec=5.0,
    )
    time.sleep(0.1)
    with calls_lock:
        assert calls["w1"] == [None]

    allow_w2_finish.set()
    t.join(timeout=10.0)
    assert not t.is_alive()

    res = result_box["res"]
    assert res.run_state.status == RunStatus.COMPLETED
    assert any(w.code in ("sqlite_unreadable", "sqlite_schema_check_error") for w in res.warnings)


# ---------------------------------------------------------------------------
# 6. Real host_loop.run_session integration (no stubbing of run_session)
# ---------------------------------------------------------------------------


def test_resume_paused_idle_worker_end_to_end_with_real_run_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-resume-real-host-loop"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    provider = _mock_provider()
    with BoardService(run_dir / BOARD_DB_FILENAME) as board:
        t1, _ = board.post_task("Subtask 1", desc="scope 1", worker_id="w1")
        t2, _ = board.post_task("Subtask 2", desc="scope 2", worker_id="w1")
        board.claim_task(t1.id, worker_id="w1")
        board.complete_task(t1.id, worker_id="w1", summary="t1 done")
        board.claim_task(t2.id, worker_id="w2")

    # Seed w1 with exact Git-006 paused checkpoint shape, w2 also paused.
    w1_db = _seed_worker_checkpoint(run_dir, "w1", phase="paused", pause="wall_timeout", turns=53, provider=provider)
    _seed_worker_checkpoint(run_dir, "w2", phase="paused", pause="wall_timeout", turns=47, provider=provider)

    transport_calls_lock = threading.Lock()
    transport_calls: dict[str, int] = {"w1": 0, "w2": 0}
    w1_turn_done = threading.Event()
    allow_w2_finalize = threading.Event()

    orch_ref: dict[str, MultiWorkerOrchestrator] = {}

    def _transport_factory(wid: str) -> Callable[[Provider, str, str, dict[str, Any]], dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
            with transport_calls_lock:
                transport_calls[wid] += 1
            observed["http_status"] = 200
            if wid == "w1":
                w1_turn_done.set()
                return {
                    "choices": [{"message": {"role": "assistant", "content": "Finished interrupted turn."}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                }
            allow_w2_finalize.wait(timeout=5.0)
            board = orch_ref["orch"]._board
            assert board is not None
            # This scenario has no claimable work for w1, including during peer teardown.
            with board._lock:
                _, _, unlocked = board.complete_task("t2", worker_id="w2", summary="t2 done")
                assert unlocked is not None
                board.claim_task(unlocked.id, worker_id="w2")
                board.finalize(worker_id="w2", summary="finalized")
            return {
                "choices": [{"message": {"role": "assistant", "content": "Finalized."}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }

        return _send

    orch = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task_dir,
            arm=Arm.GIT,
            run_dir=run_dir,
            run_id="TB4-R1-4.1-Git-006",
            provider=provider,
            workers_count=2,
            wall_timeout_sec=30,
            resume=True,
            skip_verifier=True,
            watchdog_interval_sec=0.05,
            transport_factory=_transport_factory,
        ),
        adapter=_FakeAdapter(spec),
    )
    orch_ref["orch"] = orch

    result_box: dict[str, Any] = {}
    t = threading.Thread(target=lambda: result_box.setdefault("res", orch.run()), daemon=True)
    t.start()

    assert w1_turn_done.wait(timeout=5.0), "Real run_session never resumed paused idle worker w1!"
    assert _wait_for_condition(
        lambda: orch._worker_snapshots["w1"].status == WorkerStatus.WAITING,
        timeout_sec=5.0,
    )
    time.sleep(0.15)
    with transport_calls_lock:
        assert transport_calls["w1"] == 1

    allow_w2_finalize.set()
    t.join(timeout=10.0)
    assert not t.is_alive()

    assert result_box["res"].run_state.status == RunStatus.COMPLETED
    with transport_calls_lock:
        assert transport_calls["w1"] == 1
    assert _read_saved_session_phase(w1_db) == "complete"
