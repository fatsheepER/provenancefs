"""Unit & integration tests for R2 board lifecycle (`board cancel`, global `board note`) and quorum-aware cold-start barrier."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
from pf_plugins.harbor.results import VerificationResult
from pf_runner.board import (
    BoardEventAction,
    BoardRpcServer,
    BoardService,
    IntegrationState,
    build_worker1_kickoff_prompt,
    dispatch_board_cli,
)
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    INTEGRATION_TASK_TAG,
    WORKERS_DIRNAME,
    Arm,
    BoardTaskStatus,
    WorkerStateSnapshot,
    WorkerStatus,
    utc_now_iso,
)
from pf_runner.host_archive import archive, save, start_attempt
from pf_runner.host_provider import Provider
from pf_runner.orchestrator import (
    DEFAULT_COLD_START_SETTLE_SEC,
    MultiWorkerOrchestrator,
    RunConfig,
    _build_peer_kickoff_prompt,
    _build_worker_initial_prompt,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
BOARD_BIN = NATIVE_DIR / "build" / "board"


# ---------------------------------------------------------------------------
# Fast deterministic orchestrator fakes (no Docker needed)
# ---------------------------------------------------------------------------


def _mock_provider() -> Provider:
    return Provider(
        provider="mock",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        model="deepseek-v4.1-flash",
        api_key_env="PF_TEST_API_KEY",
        reasoning_effort="high",
        context_window=200_000,
        allow_insecure_local=True,
    )


def _make_fake_task_dir(tmp_path: Path) -> Path:
    task_dir = tmp_path / "fake-task"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Solve the synthetic R2 task.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path, *, workdir: str = "/app") -> Any:
    return SimpleNamespace(
        slug="synthetic-r2",
        task_dir=task_dir,
        instruction_text="Solve the synthetic R2 task.",
        workdir=workdir,
        artifacts=(),
    )


class _FakeAdapter:
    def __init__(self, spec: Any) -> None:
        self._spec = spec

    def load_task(self, _task_dir: Path) -> Any:
        return self._spec

    def verify_workspace(self, *_args: Any, **_kwargs: Any) -> VerificationResult:
        return VerificationResult(exit_code=0, reward=1.0, verified=True)


class _FakeWorkspace:
    def __init__(self, wid: str) -> None:
        self.identity = {"kind": "fake", "worker": wid}

    def compaction_status(self) -> str:
        return "clean"

    def call(self, _name: str, _arguments: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}


@dataclass
class _FakeHandle:
    container_name: str
    workspace: _FakeWorkspace
    alive: bool = True

    def is_container_alive(self) -> bool:
        return self.alive

    def compaction_snapshot(self) -> str:
        return "clean"


class _FakeRuntime:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.handles: dict[str, _FakeHandle] = {}

    def prepare(self, _worker_ids: tuple[str, ...]) -> None:
        return None

    def start_worker(self, wid: str) -> _FakeHandle:
        h = _FakeHandle(container_name=f"fake-{wid}", workspace=_FakeWorkspace(wid))
        self.handles[wid] = h
        return h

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


def _write_session_state(
    session_dir: Path,
    *,
    turns: int = 0,
    draft_paths: list[str] | None = None,
    inflight_started: float | None = None,
) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    with archive(session_dir) as db:
        state: dict[str, Any] = {
            "id": session_dir.name,
            "phase": "model",
            "turns": turns,
            "draft_paths": list(draft_paths or []),
            "total_tokens": turns * 1000,
        }
        with db:
            save(db, state)
            if inflight_started is not None:
                start_attempt(
                    db,
                    "logical-turn-1",
                    '{"messages":[]}',
                    {"provider": "mock", "model": "deepseek-v4.1-flash"},
                    inflight_started,
                    purpose="turn",
                )


# ---------------------------------------------------------------------------
# 1. `board cancel` semantics, invariants, idempotency & integration unlock
# ---------------------------------------------------------------------------


def test_cancel_open_duplicate_without_claiming_or_blocking_active_slot(tmp_path: Path) -> None:
    with BoardService(tmp_path / BOARD_DB_FILENAME) as board:
        t1, _ = board.post_task("Implement walk", desc="Walk gait", worker_id="w1")
        t2, _ = board.post_task("Implement walk duplicate", desc="Dup", worker_id="w3")
        t3, _ = board.post_task("NOTE: schema freeze", desc="Oops posted as task", worker_id="w1")
        board.claim_task(t1.id, worker_id="w1")

        # w1 holds active task t1, yet CAN cancel open task t3 without claiming it!
        resp_t3 = dispatch_board_cli(
            board,
            ["cancel", t3.id, "-m", "posted as note by mistake", "--json"],
            worker_id="w1",
        )
        assert resp_t3.exit_code == 0
        payload_t3 = json.loads(resp_t3.stdout)
        assert payload_t3["already_cancelled"] is False
        assert payload_t3["task"]["status"] == "cancelled"
        assert payload_t3["task"]["claimed_by"] is None
        assert payload_t3["task"]["completed_at"] is None
        assert payload_t3["task"]["result"] == "posted as note by mistake"
        assert payload_t3["integration_task"] is None
        # w1 still holds t1 in_progress!
        t1_now = board.get_task(t1.id)
        assert t1_now is not None
        assert t1_now.status == BoardTaskStatus.IN_PROGRESS
        assert t1_now.claimed_by == "w1"

        # w3 cancels open duplicate t2 without claiming it (does NOT pollute board_dones!).
        resp_t2 = dispatch_board_cli(
            board,
            ["cancel", t2.id, "--reason", "duplicate of t1"],
            worker_id="w3",
        )
        assert resp_t2.exit_code == 0
        assert f'cancelled: {t2.id} (by w3) "Implement walk duplicate"' in resp_t2.stdout
        assert "duplicate of t1" in resp_t2.stdout

        summary = board.summary()
        assert summary.board_dones == 0
        assert summary.board_cancels == 2
        assert summary.tasks_cancelled == 2
        assert summary.tasks_in_progress == 1
        assert summary.tasks_open == 0

        cancel_events = board.list_events(action=BoardEventAction.CANCEL)
        assert len(cancel_events) == 2
        assert {e.task_id for e in cancel_events} == {t2.id, t3.id}
        assert json.loads(cancel_events[0].detail)["previous_status"] == "open"


def test_cancel_own_in_progress_frees_active_slot_and_refuses_others(tmp_path: Path) -> None:
    with BoardService(tmp_path / BOARD_DB_FILENAME) as board:
        t1, _ = board.post_task("Task A", worker_id="w1")
        t2, _ = board.post_task("Task B", worker_id="w1")
        board.claim_task(t1.id, worker_id="w1")

        # Another worker cannot cancel w1's in_progress task.
        other_resp = dispatch_board_cli(board, ["cancel", t1.id, "-m", "steal", "--json"], worker_id="w2")
        assert other_resp.exit_code == 1
        assert json.loads(other_resp.stdout)["error_code"] == "not_task_owner"

        # w1 cancels its own in_progress task -> frees active slot!
        own_resp = dispatch_board_cli(board, ["cancel", t1.id, "-m", "obsolete", "--json"], worker_id="w1")
        assert own_resp.exit_code == 0
        own_payload = json.loads(own_resp.stdout)
        assert own_payload["task"]["status"] == "cancelled"
        assert own_payload["task"]["claimed_by"] is None

        # w1 can now immediately claim t2.
        claimed = board.claim_task(t2.id, worker_id="w1")
        assert claimed.status == BoardTaskStatus.IN_PROGRESS
        assert claimed.claimed_by == "w1"


def test_cancel_idempotency_and_terminal_refusals(tmp_path: Path) -> None:
    with BoardService(tmp_path / BOARD_DB_FILENAME) as board:
        t1, _ = board.post_task("Done work", worker_id="w1")
        t2, _ = board.post_task("Duplicate work", worker_id="w2")

        # Cancel t2 once, then repeat -> idempotent exit 0 no-op without duplicate event.
        first = dispatch_board_cli(board, ["cancel", t2.id, "-m", "dup"], worker_id="w2")
        assert first.exit_code == 0
        second_text = dispatch_board_cli(board, ["cancel", t2.id, "-m", "dup again"], worker_id="w1")
        assert second_text.exit_code == 0
        assert second_text.stdout == f"cancel: {t2.id} already cancelled (no-op)\n"
        second_json = dispatch_board_cli(board, ["cancel", t2.id, "--json"], worker_id="w1")
        assert second_json.exit_code == 0
        assert json.loads(second_json.stdout)["already_cancelled"] is True
        assert len(board.list_events(action=BoardEventAction.CANCEL)) == 1

        # Cancelled task cannot be claimed, done, or released.
        for cmd in (["claim", t2.id, "--json"], ["done", t2.id, "--json"], ["release", t2.id, "--json"]):
            res = dispatch_board_cli(board, cmd, worker_id="w2")
            assert res.exit_code == 1
            assert json.loads(res.stdout)["error_code"] == "task_cancelled"

        # Complete t1 -> unlocks [INTEGRATION] (t3).
        board.claim_task(t1.id, worker_id="w1")
        _, _, integ = board.complete_task(t1.id, worker_id="w1", summary="finished")
        assert integ is not None
        assert integ.is_integration is True

        # Cannot cancel a done task.
        cancel_done = dispatch_board_cli(board, ["cancel", t1.id, "--json"], worker_id="w1")
        assert cancel_done.exit_code == 1
        assert json.loads(cancel_done.stdout)["error_code"] == "task_already_done"

        # Cannot cancel the [INTEGRATION] task.
        cancel_integ = dispatch_board_cli(board, ["cancel", integ.id, "--json"], worker_id="w1")
        assert cancel_integ.exit_code == 1
        assert json.loads(cancel_integ.stdout)["error_code"] == "cannot_cancel_integration"


def test_integration_unlock_with_done_plus_cancelled_and_not_all_cancelled(tmp_path: Path) -> None:
    # Board A: cancelling ALL tasks (0 done) must NOT unlock [INTEGRATION]!
    with BoardService(tmp_path / "board-a.sqlite3") as board_a:
        t1, _ = board_a.post_task("Mistake 1", worker_id="w1")
        t2, _ = board_a.post_task("Mistake 2", worker_id="w1")
        _, _, u1 = board_a.cancel_task(t1.id, worker_id="w1", reason="bad")
        _, _, u2 = board_a.cancel_task(t2.id, worker_id="w1", reason="bad")
        assert u1 is None
        assert u2 is None
        state, integ = board_a.integration_state()
        assert state == IntegrationState.PENDING
        assert integ is None

        # Posting and completing 1 real task then unlocks [INTEGRATION] and allows finalize!
        t3, _ = board_a.post_task("Real work", worker_id="w1")
        board_a.claim_task(t3.id, worker_id="w1")
        _, _, unlocked = board_a.complete_task(t3.id, worker_id="w1", summary="real done")
        assert unlocked is not None
        assert INTEGRATION_TASK_TAG in unlocked.title

        board_a.claim_task(unlocked.id, worker_id="w1")
        fin_task, sig = board_a.finalize(worker_id="w1", summary="all verified")
        assert fin_task.status == BoardTaskStatus.DONE
        assert sig.reason == "finalized"

    # Board B: t1 is done, t2 is open duplicate -> cancelling t2 unlocks [INTEGRATION]!
    with BoardService(tmp_path / "board-b.sqlite3") as board_b:
        t1, _ = board_b.post_task("Core task", worker_id="w1")
        t2, _ = board_b.post_task("Duplicate core task", worker_id="w2")
        board_b.claim_task(t1.id, worker_id="w1")
        _, _, u_done = board_b.complete_task(t1.id, worker_id="w1", summary="done")
        assert u_done is None

        resp = dispatch_board_cli(board_b, ["cancel", t2.id, "-m", "duplicate of t1"], worker_id="w2")
        assert resp.exit_code == 0
        assert "integration_unlocked: t3" in resp.stdout
        state, integ = board_b.integration_state()
        assert state == IntegrationState.UNLOCKED
        assert integ is not None and integ.id == "t3"

        board_b.claim_task("t3", worker_id="w2")
        fin_task, _ = board_b.finalize(worker_id="w2", summary="verified after dup cancel")
        assert fin_task.status == BoardTaskStatus.DONE


def test_legacy_sqlite_board_migrates_check_constraint_for_cancel(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    now = utc_now_iso()
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE tasks (
                id TEXT PRIMARY KEY,
                seq INTEGER NOT NULL UNIQUE,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL CHECK (status IN ('open', 'in_progress', 'done')),
                claimed_by TEXT,
                created_by TEXT NOT NULL DEFAULT 'host',
                result TEXT NOT NULL DEFAULT '',
                is_integration INTEGER NOT NULL DEFAULT 0 CHECK (is_integration IN (0, 1)),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                completed_at TEXT
            );
            CREATE TABLE notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                worker_id TEXT NOT NULL,
                task_id TEXT,
                body TEXT NOT NULL
            );
            CREATE TABLE events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                worker_id TEXT NOT NULL,
                action TEXT NOT NULL,
                task_id TEXT,
                detail TEXT NOT NULL DEFAULT ''
            );
            """
        )
        conn.execute(
            """
            INSERT INTO tasks (id, seq, title, description, status, claimed_by, created_by, result, is_integration, created_at, updated_at, completed_at)
            VALUES ('t1', 1, 'Done legacy', '', 'done', 'w1', 'w1', 'ok', 0, ?, ?, ?)
            """,
            (now, now, now),
        )
        conn.execute(
            """
            INSERT INTO tasks (id, seq, title, description, status, claimed_by, created_by, result, is_integration, created_at, updated_at, completed_at)
            VALUES ('t2', 2, 'Open duplicate legacy', '', 'open', NULL, 'w2', '', 0, ?, ?, NULL)
            """,
            (now, now),
        )
        conn.commit()
    finally:
        conn.close()

    # Reopening via BoardService transparently migrates CHECK constraint and allows cancel!
    with BoardService(db_path) as board:
        cancelled, already, unlocked = board.cancel_task("t2", worker_id="w2", reason="duplicate of t1")
        assert already is False
        assert cancelled.status == BoardTaskStatus.CANCELLED
        assert unlocked is not None
        assert unlocked.is_integration is True


# ---------------------------------------------------------------------------
# 2. AXI `board list`, `board post` echo, `board note`, and C11 static binary
# ---------------------------------------------------------------------------


def test_board_list_cancelled_filter_and_post_echo_hint(tmp_path: Path) -> None:
    with BoardService(tmp_path / BOARD_DB_FILENAME) as board:
        # Empty cancelled filter gives definitive empty state.
        empty_c = dispatch_board_cli(board, ["list", "--status", "cancelled"])
        assert empty_c.exit_code == 0
        assert "tasks: 0 cancelled tasks found" in empty_c.stdout
        assert "0 cancelled" not in empty_c.stdout.splitlines()[1]

        t1, _ = board.post_task("Build walk", worker_id="w1")
        t2, _ = board.post_task("Build walk copy", worker_id="w2")
        board.cancel_task(t2.id, worker_id="w2", reason="duplicate of t1")

        # `board list` shows cancelled count in summary and surfaces `board note` & `board cancel` hints.
        lst = dispatch_board_cli(board, ["list"])
        assert lst.exit_code == 0
        assert "summary: 2 total (1 open, 0 in_progress, 0 done, 1 cancelled)" in lst.stdout
        assert "t2,cancelled,-,-,Build walk copy" in lst.stdout
        assert 'board note "<short broadcast>"' in lst.stdout
        assert 'board cancel <id> -m "<reason>"' in lst.stdout

        # `board list --status cancelled` filters strictly to cancelled tasks.
        only_c = dispatch_board_cli(board, ["list", "--status", "cancelled", "--json"])
        assert only_c.exit_code == 0
        c_payload = json.loads(only_c.stdout)
        assert [t["id"] for t in c_payload["tasks"]] == [t2.id]
        assert c_payload["counts"]["cancelled"] == 1

        # `board post` echo omits cancelled t2 and suggests `board cancel` + `board note`.
        t3_resp = dispatch_board_cli(board, ["post", "Build jump", "--desc", "Jump"], worker_id="w3")
        assert t3_resp.exit_code == 0
        assert "existing_tasks[1]{id,status,claimed_by,title}:" in t3_resp.stdout
        assert "t1,open,-,Build walk" in t3_resp.stdout
        assert "t2," not in t3_resp.stdout
        assert 'board cancel t3 -m "duplicate of <existing_id>"' in t3_resp.stdout
        assert 'board note "<short broadcast>"' in t3_resp.stdout


def test_c11_board_binary_static_help_cancel_and_global_note_over_uds(tmp_path: Path) -> None:
    if not BOARD_BIN.is_file():
        subprocess.run(["make", "-C", str(NATIVE_DIR), "build/board"], check=True)
    assert BOARD_BIN.is_file()

    # Static ELF + zero dynamic dependency verification.
    file_out = subprocess.run(["file", str(BOARD_BIN)], capture_output=True, text=True, check=True).stdout
    assert "ELF" in file_out and "statically linked" in file_out
    ldd_proc = subprocess.run(["ldd", str(BOARD_BIN)], capture_output=True, text=True, check=False)
    combined_ldd = (ldd_proc.stdout + ldd_proc.stderr).lower()
    assert ldd_proc.returncode != 0 or "not a dynamic executable" in combined_ldd or "statically linked" in combined_ldd
    assert ".so" not in combined_ldd

    # Legacy offline help (zero socket needed) surfaces `cancel` and taskless global `board note`.
    legacy_env = {**os.environ, "PF_BOARD_PROTOCOL": "legacy"}
    legacy_env.pop("PF_BOARD_SOCK", None)
    top_help = subprocess.run([str(BOARD_BIN), "--help"], env=legacy_env, capture_output=True, text=True, check=True).stdout
    assert "cancel" in top_help
    assert 'board note "<msg>"' in top_help

    note_help = subprocess.run([str(BOARD_BIN), "note", "--help"], env=legacy_env, capture_output=True, text=True, check=True).stdout
    assert 'board note "<short broadcast>"' in note_help
    assert 'board note <task_id> "<message>"' in note_help

    post_help = subprocess.run([str(BOARD_BIN), "post", "--help"], env=legacy_env, capture_output=True, text=True, check=True).stdout
    assert 'board note "<short broadcast>"' in post_help

    cancel_help = subprocess.run([str(BOARD_BIN), "cancel", "--help"], env=legacy_env, capture_output=True, text=True, check=True).stdout
    assert "board cancel <task_id>" in cancel_help
    assert "--reason" in cancel_help

    # Real UDS RPC roundtrip with C11 binary: post, global note, cancel, idempotent cancel, list --status cancelled.
    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = tmp_path / "board-r2.sock"
    with BoardService(db_path) as board, BoardRpcServer(board, sock_path):
        env = {**os.environ, "PF_BOARD_SOCK": str(sock_path), "PF_WORKER_ID": "w2"}

        p1 = subprocess.run([str(BOARD_BIN), "post", "Accidental dup", "--json"], env=env, capture_output=True, text=True)
        assert p1.returncode == 0, p1.stdout + p1.stderr
        assert json.loads(p1.stdout)["task"]["id"] == "t1"

        n1 = subprocess.run(
            [str(BOARD_BIN), "note", "API schema frozen; check src/api.py", "--json"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert n1.returncode == 0, n1.stdout + n1.stderr
        n_payload = json.loads(n1.stdout)["note"]
        assert n_payload["task_id"] is None
        assert n_payload["body"] == "API schema frozen; check src/api.py"

        c1 = subprocess.run(
            [str(BOARD_BIN), "cancel", "t1", "-m", "duplicate of existing", "--json"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert c1.returncode == 0, c1.stdout + c1.stderr
        c1_payload = json.loads(c1.stdout)
        assert c1_payload["task"]["status"] == "cancelled"
        assert c1_payload["already_cancelled"] is False

        c2 = subprocess.run(
            [str(BOARD_BIN), "cancel", "t1"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert c2.returncode == 0
        assert "already cancelled (no-op)" in c2.stdout

        lc = subprocess.run(
            [str(BOARD_BIN), "list", "--status", "cancelled", "--json"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert lc.returncode == 0
        assert [t["id"] for t in json.loads(lc.stdout)["tasks"]] == ["t1"]


# ---------------------------------------------------------------------------
# 3. Quorum + Settle-Aware Cold-Start Barrier & Symmetric Prompts
# ---------------------------------------------------------------------------


def test_quorum_barrier_holds_peers_on_single_task_and_releases_on_quorum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With 3 workers (quorum=2), posting t1 alone holds w2 & w3; posting t2 releases both immediately."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-quorum-met"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    lock = threading.Lock()
    events: dict[str, float] = {}
    peer_prompts: dict[str, str] = {}

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        task: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        if wid == "w1":
            with BoardService(run_dir / BOARD_DB_FILENAME) as b:
                b.post_task("Subtask 1", desc="Part 1", worker_id="w1")
            with lock:
                events["t1_posted"] = time.monotonic()
            # Pause before posting t2: well below settle (3.0s), long enough to prove peers waited!
            time.sleep(0.30)
            with BoardService(run_dir / BOARD_DB_FILENAME) as b:
                b.post_task("Subtask 2", desc="Part 2", worker_id="w1")
            with lock:
                events["t2_posted"] = time.monotonic()
            time.sleep(0.15)
            return {"turns": 2, "total_tokens": 200, "phase": "complete", "pause": None, "warnings": []}

        with lock:
            events.setdefault(f"{wid}_started", time.monotonic())
            if task is not None and wid not in peer_prompts:
                peer_prompts[wid] = task
        # Claim an open task to exercise staggered-claim safety across w2 and w3!
        with BoardService(run_dir / BOARD_DB_FILENAME) as b:
            for open_t in b.list_tasks(status=BoardTaskStatus.OPEN):
                try:
                    b.claim_task(open_t.id, worker_id=wid)
                    break
                except Exception:
                    continue
        return {"turns": 1, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-PF-010",
        provider=_mock_provider(),
        workers_count=3,
        wall_timeout_sec=10,
        cold_start_barrier_timeout_sec=5.0,
        cold_start_settle_sec=3.0,
        max_idle_completions=0,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert "t1_posted" in events and "t2_posted" in events
    assert "w2_started" in events and "w3_started" in events
    # Neither peer started before t2 landed!
    assert events["w2_started"] >= events["t2_posted"] - 0.02
    assert events["w3_started"] >= events["t2_posted"] - 0.02
    # Both released well before the 3.0s settle window!
    assert events["w2_started"] - events["t2_posted"] < 1.0
    assert events["w3_started"] - events["t2_posted"] < 1.0
    for wid in ("w2", "w3"):
        assert "cold-start wait elapsed" not in peer_prompts[wid]
        assert "board list --status open" in peer_prompts[wid]


def test_quorum_barrier_releases_after_settle_window_on_single_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If w1 posts only 1 task and never posts a 2nd, peers release after `cold_start_settle_sec` (not soft cap)."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-settle-release"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    lock = threading.Lock()
    events: dict[str, float] = {}
    peers_done = threading.Event()
    started_peers: set[str] = set()
    peer_prompts: dict[str, str] = {}

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        task: str | None = None,
        *,
        on_progress: Callable[[int, int], None] | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        if wid == "w1":
            with BoardService(run_dir / BOARD_DB_FILENAME) as b:
                b.post_task("Only subtask", desc="Single", worker_id="w1")
            with lock:
                events["t1_posted"] = time.monotonic()
            # Keep w1 active in planning without claiming or posting a 2nd task until peers release.
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not peers_done.is_set():
                if on_progress is not None:
                    on_progress(2, 500)
                time.sleep(0.03)
            return {"turns": 2, "total_tokens": 500, "phase": "complete", "pause": None, "warnings": []}

        with lock:
            events.setdefault(f"{wid}_started", time.monotonic())
            if task is not None and wid not in peer_prompts:
                peer_prompts[wid] = task
            started_peers.add(wid)
            if started_peers == {"w2", "w3"}:
                peers_done.set()
        return {"turns": 1, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    settle_sec = 0.25
    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-Git-011",
        provider=_mock_provider(),
        workers_count=3,
        wall_timeout_sec=10,
        cold_start_barrier_timeout_sec=5.0,
        cold_start_settle_sec=settle_sec,
        max_idle_completions=0,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert peers_done.is_set()
    for wid in ("w2", "w3"):
        delta = events[f"{wid}_started"] - events["t1_posted"]
        assert delta >= settle_sec - 0.03, f"{wid} released too early ({delta:.3f}s < {settle_sec}s)"
        assert delta < 1.5, f"{wid} stalled past settle window ({delta:.3f}s)"
        assert "cold-start wait elapsed" not in peer_prompts[wid]


def test_quorum_barrier_releases_early_when_leader_claims_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If w1 posts 1 task and claims it (`claimed_by == 'w1'`), peers release immediately without waiting for settle."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-leader-claimed"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)

    lock = threading.Lock()
    events: dict[str, float] = {}
    peers_started = threading.Event()
    started_set: set[str] = set()

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        if wid == "w1":
            with BoardService(run_dir / BOARD_DB_FILENAME) as b:
                b.post_task("W1 own task", desc="Only 1 task", worker_id="w1")
                b.claim_task("t1", worker_id="w1")
            with lock:
                events["w1_claimed"] = time.monotonic()
            peers_started.wait(timeout=3.0)
            return {"turns": 2, "total_tokens": 200, "phase": "complete", "pause": None, "warnings": []}

        with lock:
            events.setdefault(f"{wid}_started", time.monotonic())
            started_set.add(wid)
            if started_set == {"w2", "w3"}:
                peers_started.set()
        return {"turns": 1, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-Git-012",
        provider=_mock_provider(),
        workers_count=3,
        wall_timeout_sec=10,
        cold_start_barrier_timeout_sec=5.0,
        cold_start_settle_sec=5.0,
        max_idle_completions=0,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert peers_started.is_set()
    for wid in ("w2", "w3"):
        elapsed = events[f"{wid}_started"] - events["w1_claimed"]
        assert elapsed < 1.2, f"{wid} should release immediately on leader claim (took {elapsed:.3f}s)"


def test_evaluate_cold_start_barrier_unit_edge_cases(tmp_path: Path) -> None:
    """Unit tests covering drafts, planning turns, cancelled-only tasks, and progress-aware soft/hard cap."""
    assert DEFAULT_COLD_START_SETTLE_SEC == 30.0
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)

    def _make_orch(name: str, *, settle_sec: float = 30.0) -> MultiWorkerOrchestrator:
        cfg = RunConfig(
            task_dir=task_dir,
            arm=Arm.PF,
            run_dir=tmp_path / name,
            run_id="TB4-R1-4.2-PF-013",
            provider=_mock_provider(),
            workers_count=3,
            wall_timeout_sec=1200,
            cold_start_settle_sec=settle_sec,
        )
        o = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
        now = time.monotonic()
        for wid in ("w1", "w2", "w3"):
            o._worker_snapshots[wid] = WorkerStateSnapshot(
                worker_id=wid, session_id=wid, status=WorkerStatus.RUNNING, turns=2
            )
        o._record_worker_progress("w1", now_mono=now)
        return o

    now_iso = utc_now_iso()
    open_t1 = SimpleNamespace(id="t1", status=BoardTaskStatus.OPEN, claimed_by=None, created_at=now_iso)
    cancelled_t1 = SimpleNamespace(id="t1", status=BoardTaskStatus.CANCELLED, claimed_by=None, created_at=now_iso)

    # 1. Leader writes draft_paths while 1 open task < quorum -> releases immediately!
    o1 = _make_orch("u1")
    _write_session_state(o1.run_dir / WORKERS_DIRNAME / "w1", turns=2, draft_paths=["src/app.py"])
    now = time.monotonic()
    wait, timed_out, _ext, reason, _rem = o1._evaluate_cold_start_barrier(
        leader_id="w1",
        open_tasks=[open_t1],
        all_tasks=[open_t1],
        quorum=2,
        now_mono=now,
        soft_deadline=now + 300.0,
        hard_deadline=now + 600.0,
    )
    assert wait is False and timed_out is False and reason == "leader_has_drafts"

    # 2. Leader exceeds planning turns (> 8) while 1 open task < quorum -> releases immediately!
    o2 = _make_orch("u2")
    _write_session_state(o2.run_dir / WORKERS_DIRNAME / "w1", turns=9, draft_paths=[])
    wait, timed_out, _ext, reason, _rem = o2._evaluate_cold_start_barrier(
        leader_id="w1",
        open_tasks=[open_t1],
        all_tasks=[open_t1],
        quorum=2,
        now_mono=now,
        soft_deadline=now + 300.0,
        hard_deadline=now + 600.0,
    )
    assert wait is False and timed_out is False and reason == "leader_exceeded_planning_turns"

    # 3. Cancelled-only task (0 non-cancelled tasks) stays in pre-first-task wait even if settle_sec=0!
    o3 = _make_orch("u3", settle_sec=0.0)
    wait, timed_out, _ext, reason, _rem = o3._evaluate_cold_start_barrier(
        leader_id="w1",
        open_tasks=[],
        all_tasks=[cancelled_t1],
        quorum=2,
        now_mono=now,
        soft_deadline=now + 300.0,
        hard_deadline=now + 600.0,
    )
    assert wait is True and timed_out is False and reason == "waiting_first_task"

    # 4. 0 non-cancelled tasks + past soft deadline with active in-flight LLM -> extends; at hard cap -> times out!
    o4 = _make_orch("u4")
    _write_session_state(o4.run_dir / WORKERS_DIRNAME / "w1", turns=3, draft_paths=[], inflight_started=time.time())
    wait, timed_out, ext, reason, _rem = o4._evaluate_cold_start_barrier(
        leader_id="w1",
        open_tasks=[],
        all_tasks=[],
        quorum=2,
        now_mono=now + 310.0,
        soft_deadline=now + 300.0,
        hard_deadline=now + 600.0,
    )
    assert wait is True and timed_out is False and ext is True and reason == "extended:inflight_llm"

    wait2, timed_out2, _ext2, reason2, _rem2 = o4._evaluate_cold_start_barrier(
        leader_id="w1",
        open_tasks=[],
        all_tasks=[],
        quorum=2,
        now_mono=now + 605.0,
        soft_deadline=now + 300.0,
        hard_deadline=now + 600.0,
    )
    assert wait2 is False and timed_out2 is True and reason2 == "hard_cap"


def test_symmetric_kickoff_prompts_cover_batch_post_global_note_and_cancel(tmp_path: Path) -> None:
    # build_worker1_kickoff_prompt stays strictly 2 sentences & arm-symmetric.
    k1 = build_worker1_kickoff_prompt(workers_count=3)
    sentences = [s.strip() for s in k1.split(".") if s.strip()]
    assert len(sentences) == 2
    assert "3-6" in k1
    assert "single batch/turn" in k1
    assert 'board note "<short broadcast>"' in k1
    assert 'board cancel <id> -m "<reason>"' in k1

    spec = _make_fake_spec(tmp_path)
    for widx in (1, 2):
        for timed_out in (False, True) if widx == 2 else (False,):
            git_p = _build_worker_initial_prompt(
                spec,
                worker_index=widx,
                workers_count=3,
                workspace_prompt="Git Workspace",
                barrier_timed_out=timed_out,
            )
            pf_p = _build_worker_initial_prompt(
                spec,
                worker_index=widx,
                workers_count=3,
                workspace_prompt="ProvenanceFS Workspace",
                barrier_timed_out=timed_out,
            )
            assert git_p.split("## Git Workspace")[0] == pf_p.split("## ProvenanceFS Workspace")[0]
            assert 'board note "<short broadcast>"' in git_p
            assert "never `board post`" in git_p
            assert 'board cancel <id> -m "<reason>"' in git_p
            if widx == 1:
                assert 'chained `board post "<title>" --desc "<scope & acceptance>"` commands' in git_p
                assert "single batch/turn" in git_p
                assert git_p.count("3-6 concrete, independent subtasks") == 1

    # Peer kickoff normal prompt handles already-claimed tasks cleanly.
    peer_ok = _build_peer_kickoff_prompt(worker_index=2, workers_count=3, barrier_timed_out=False)
    assert "board list --status open" in peer_ok
    assert "already claimed" in peer_ok
