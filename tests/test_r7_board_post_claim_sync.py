"""Unit, concurrency, real C11/no-Python container, and E2E tests for R7-3 board collaboration upgrades."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
from pf_core.contracts import BOARD_RPC_DIR, CONTAINER_BIN_DIR
from pf_plugins.harbor.results import VerificationResult
from pf_runner.board import (
    BoardError,
    BoardEventAction,
    BoardRpcServer,
    BoardService,
    build_worker1_kickoff_prompt,
    dispatch_board_cli,
)
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    RUNNER_REQUIRED_TABLES,
    Arm,
    BoardTaskStatus,
    WorkerStateSnapshot,
    WorkerStatus,
)
from pf_runner.host_provider import Provider
from pf_runner.orchestrator import (
    DEFAULT_OFFBOARD_BASH_THRESHOLD,
    DEFAULT_OFFBOARD_REMINDER_COOLDOWN_SEC,
    MultiWorkerOrchestrator,
    RunConfig,
    _build_midrun_idle_wake_prompt,
    _build_peer_kickoff_prompt,
    _build_worker_initial_prompt,
    _LivenessGuardedWorkspace,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
BOARD_BIN = NATIVE_DIR / "build" / "board"
PYTHONLESS_IMAGE = "swe-milestone-preflight/busybox:1.37.0"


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


@pytest.fixture(scope="module")
def built_board_binary() -> Path:
    proc = subprocess.run(
        ["make", "-C", str(NATIVE_DIR), "build/board"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"make failed:\n{proc.stdout}\n{proc.stderr}"
    assert BOARD_BIN.is_file()
    return BOARD_BIN


def _run_c11_board(
    board_bin: Path,
    sock_path: Path | None,
    argv: list[str],
    *,
    worker_id: str | None = None,
    protocol: str | None = "legacy",
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if sock_path is not None:
        env["PF_BOARD_SOCK"] = str(sock_path)
    else:
        env.pop("PF_BOARD_SOCK", None)
    if worker_id is not None:
        env["PF_WORKER_ID"] = worker_id
    else:
        env.pop("PF_WORKER_ID", None)
    if protocol is not None:
        env["PF_BOARD_PROTOCOL"] = protocol
    else:
        env.pop("PF_BOARD_PROTOCOL", None)
    return subprocess.run(
        [str(board_bin), *argv],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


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
    (task_dir / "instruction.md").write_text("Solve synthetic R7-3 task.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path, *, workdir: str = "/app") -> Any:
    return SimpleNamespace(
        slug="synthetic-r7-3",
        task_dir=task_dir,
        instruction_text="Solve synthetic R7-3 task.",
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


class _FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> float:
        self.now += delta
        return self.now


class _CallbackWorkspace:
    def __init__(self, wid: str, on_call: Any = None) -> None:
        self.identity = {"kind": "fake", "worker": wid}
        self._on_call = on_call

    def compaction_status(self) -> str:
        return "clean"

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self._on_call is not None:
            return dict(self._on_call(name, arguments))
        return {"ok": True, "tool": name}


@dataclass
class _FakeHandle:
    container_name: str
    workspace: Any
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
        h = _FakeHandle(container_name=f"fake-{wid}", workspace=_CallbackWorkspace(wid))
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


def _backdate_task_claimed_at(db_path: Path, task_id: str, age_sec: float) -> None:
    ts = (datetime.now(UTC) - timedelta(seconds=age_sec)).isoformat().replace("+00:00", "Z")
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("UPDATE tasks SET claimed_at = ?, updated_at = ? WHERE id = ?", (ts, ts, task_id))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Part 1: Atomic `board post --claim` (`-c`), rollback, concurrency & rework
# ---------------------------------------------------------------------------


def test_post_claim_atomic_single_txn_events_and_zero_orphan_rollback(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    with BoardService(db_path) as board:
        # Atomic post + claim via `--claim`
        resp = dispatch_board_cli(
            board,
            ["post", "Stress-test hidden configs", "--desc", "Run edge suite", "--claim", "--json"],
            worker_id="w1",
        )
        assert resp.exit_code == 0
        payload = json.loads(resp.stdout)
        assert payload["claimed"] is True
        assert payload["reverted_integration_task_id"] is None
        task = payload["task"]
        assert task["id"] == "t1"
        assert task["status"] == "in_progress"
        assert task["claimed_by"] == "w1"
        assert task["claimed_at"] is not None
        assert task["created_by"] == "w1"
        assert task["description"] == "Run edge suite"

        # Sequential post -> claim audit events and compatible metrics
        events = board.list_events()
        assert [(e.action, e.task_id, e.worker_id) for e in events] == [
            (str(BoardEventAction.POST), "t1", "w1"),
            (str(BoardEventAction.CLAIM), "t1", "w1"),
        ]
        assert events[0].id < events[1].id
        metrics = board.collaboration_metrics()
        assert metrics.board_posts == 1
        assert metrics.board_claims == 1

        # Reject second `post --claim` while w1 holds active task t1 -> ZERO orphan task rows, zero seq drift!
        rej_json = dispatch_board_cli(
            board,
            ["post", "Should rollback cleanly", "-c", "--json"],
            worker_id="w1",
        )
        assert rej_json.exit_code == 1
        err = json.loads(rej_json.stdout)
        assert err["error_code"] == "worker_already_has_active_task"
        assert err["active_task_id"] == "t1"
        assert len(board.list_tasks()) == 1
        assert len(board.list_events()) == 2

        # Short flag `-c` works for another worker (w2) and gets seq t2 (proving no seq leaked on rollback)
        resp_w2 = dispatch_board_cli(board, ["post", "Verify parser", "-c"], worker_id="w2")
        assert resp_w2.exit_code == 0
        assert 'posted & claimed: t2 (in_progress by w2) "Verify parser"' in resp_w2.stdout
        assert "board done t2" in resp_w2.stdout
        assert board.get_task("t2") is not None
        assert board.get_task("t2").status == BoardTaskStatus.IN_PROGRESS
        assert board.get_task("t2").claimed_by == "w2"

        # `--claim=1` fails loud with exit 2 (AXI §6)
        bad_flag = dispatch_board_cli(board, ["post", "Bad", "--claim=1"], worker_id="w3")
        assert bad_flag.exit_code == 2
        assert "does not accept a value" in bad_flag.stdout

    # Schema still satisfies `RUNNER_REQUIRED_TABLES["board"]` with zero schema changes.
    conn = sqlite3.connect(str(db_path))
    try:
        for table, required_cols in RUNNER_REQUIRED_TABLES["board"].items():
            cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            assert required_cols <= cols
    finally:
        conn.close()


def test_post_claim_concurrency_and_integration_rework_via_c11_uds(
    tmp_path: Path,
    built_board_binary: Path,
) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = tmp_path / "board-post-claim.sock"

    with BoardService(db_path) as board, BoardRpcServer(board, sock_path):
        # 1. Same worker fires 6 concurrent `board post --claim` calls via real C11 binary ->
        #    strictly 1 succeeds, 5 fail with worker_already_has_active_task, strictly 1 task row exists!
        barrier = threading.Barrier(6)

        def _same_worker_race(idx: int) -> tuple[int, dict[str, Any]]:
            barrier.wait(timeout=5.0)
            proc = _run_c11_board(
                built_board_binary,
                sock_path,
                ["post", f"Race task {idx}", "--claim", "--json"],
                worker_id="w1",
            )
            return proc.returncode, json.loads(proc.stdout)

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_same_worker_race, range(6)))

        wins = [p for rc, p in results if rc == 0]
        fails = [p for rc, p in results if rc == 1]
        assert len(wins) == 1
        assert len(fails) == 5
        assert all(p["error_code"] == "worker_already_has_active_task" for p in fails)
        assert len(board.list_tasks()) == 1
        t1_id = wins[0]["task"]["id"]
        assert t1_id == "t1"

        # 2. Complete t1 -> unlocks [INTEGRATION] t2 -> w2 claims t2.
        board.complete_task("t1", worker_id="w1", summary="done")
        integ = board.claim_task("t2", worker_id="w2")
        assert integ.is_integration is True

        # 3. w1 calls `board post "Fix boundary bug" -c` via C11 binary ->
        #    cancels [INTEGRATION] t2 (rework), dispatches rework notice to w2, AND claims t3 atomically!
        rework_proc = _run_c11_board(
            built_board_binary,
            sock_path,
            ["post", "Fix boundary bug", "-c", "--json"],
            worker_id="w1",
        )
        assert rework_proc.returncode == 0, rework_proc.stdout + rework_proc.stderr
        rework_data = json.loads(rework_proc.stdout)
        assert rework_data["claimed"] is True
        assert rework_data["reverted_integration_task_id"] == "t2"
        assert rework_data["task"]["id"] == "t3"
        assert rework_data["task"]["status"] == "in_progress"
        assert rework_data["task"]["claimed_by"] == "w1"

        t2_now = board.get_task("t2")
        assert t2_now is not None
        assert t2_now.status == BoardTaskStatus.CANCELLED
        assert t2_now.claimed_by is None

        w2_notices = board.consume_worker_notices("w2")
        assert len(w2_notices) == 1
        assert w2_notices[0]["kind"] == "rework"
        assert "t2" in w2_notices[0]["message"] and "t3" in w2_notices[0]["message"]

        # 4. Complete t3 -> unlocks [INTEGRATION] t4 -> w1 claims t4 -> self-rework via `post --claim`
        #    cleanly cancels t4 and claims t5 with zero deadlock and zero self-notice!
        board.complete_task("t3", worker_id="w1", summary="fixed")
        board.claim_task("t4", worker_id="w1")
        t5, reverted = board.post_task("Self rework polish", worker_id="w1", claim=True)
        assert t5.id == "t5"
        assert t5.status == BoardTaskStatus.IN_PROGRESS
        assert t5.claimed_by == "w1"
        assert reverted == "t4"
        assert board.get_task("t4").status == BoardTaskStatus.CANCELLED
        assert board.consume_worker_notices("w1") == []

        # 5. Finalize -> post --claim rejected with board_finalized.
        board.complete_task("t5", worker_id="w1", summary="polished")
        board.claim_task("t6", worker_id="w1")
        board.finalize(worker_id="w1", summary="ship")
        with pytest.raises(BoardError) as exc_info:
            board.post_task("Too late", worker_id="w2", claim=True)
        assert exc_info.value.code == "board_finalized"


def test_c11_board_static_elf_and_nopython_container_smoke(
    tmp_path: Path,
    built_board_binary: Path,
) -> None:
    # 1. Verify static ELF + zero dynamic library dependencies.
    file_out = subprocess.run(["file", str(built_board_binary)], capture_output=True, text=True, check=True).stdout
    assert "ELF" in file_out and "statically linked" in file_out
    ldd_proc = subprocess.run(["ldd", str(built_board_binary)], capture_output=True, text=True, check=False)
    combined = (ldd_proc.stdout + ldd_proc.stderr).lower()
    assert ldd_proc.returncode != 0 or "not a dynamic executable" in combined or "statically linked" in combined
    assert ".so" not in combined

    # 2. Local C11 `board post --help`
    help_proc = _run_c11_board(built_board_binary, None, ["post", "--help"])
    assert help_proc.returncode == 0
    assert "--claim|-c" in help_proc.stdout
    assert "--claim" in help_proc.stdout

    # 3. Real no-Python busybox container smoke test over host BoardRpcServer UDS socket.
    if not _has_docker_image(PYTHONLESS_IMAGE):
        pytest.skip(f"Docker image {PYTHONLESS_IMAGE} not available")

    db_path = tmp_path / BOARD_DB_FILENAME
    rpc_dir = tmp_path / "board-rpc"
    sock_path = rpc_dir / "board.sock"

    with BoardService(db_path) as board, BoardRpcServer(board, sock_path, socket_mode=0o666):
        script = (
            "set -e\n"
            "! command -v python >/dev/null 2>&1\n"
            "! command -v python3 >/dev/null 2>&1\n"
            f"{CONTAINER_BIN_DIR}/board post --help | grep -q -- '--claim'\n"
            f"{CONTAINER_BIN_DIR}/board post 'Busybox atomic task' --desc 'No python' --claim --json\n"
            f"if {CONTAINER_BIN_DIR}/board post 'Should fail active' -c --json >/dev/null; then exit 99; fi\n"
        )
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-e",
                f"PF_BOARD_SOCK={BOARD_RPC_DIR}/board.sock",
                "-e",
                "PF_WORKER_ID=w1",
                "-v",
                f"{built_board_binary.resolve()}:{CONTAINER_BIN_DIR}/board:ro",
                "-v",
                f"{rpc_dir.resolve()}:{BOARD_RPC_DIR}:rw",
                PYTHONLESS_IMAGE,
                "/bin/sh",
                "-c",
                script,
            ],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["claimed"] is True
        assert payload["task"]["id"] == "t1"
        assert payload["task"]["status"] == "in_progress"
        assert payload["task"]["claimed_by"] == "w1"
        # Zero orphan rows from the rejected second `post -c`
        assert len(board.list_tasks()) == 1


# ---------------------------------------------------------------------------
# 2. Part 1: 3-state context-aware `board done` receipt
# ---------------------------------------------------------------------------


def test_board_done_three_context_aware_receipt_states(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    with BoardService(db_path) as board:
        # Post 6 tasks: w1 claims t1, w2 claims t2, t3..t6 remain open (4 open tasks).
        for idx in range(1, 7):
            board.post_task(f"Task {idx}", worker_id="w1")
        board.claim_task("t1", worker_id="w1")
        board.claim_task("t2", worker_id="w2")

        # State 2: open tasks remain (> 3) -> lists top 3 open tasks + guides `board claim --next`.
        done_open = dispatch_board_cli(board, ["done", "t1", "-m", "t1 complete"], worker_id="w1")
        assert done_open.exit_code == 0
        assert 'done: t1 (by w1) "Task 1"' in done_open.stdout
        assert "open_tasks[3]{id,title}:" in done_open.stdout
        assert "  t3,Task 3" in done_open.stdout
        assert "  t4,Task 4" in done_open.stdout
        assert "  t5,Task 5" in done_open.stdout
        assert "t6" not in done_open.stdout
        assert "showing: 3 of 4 open tasks" in done_open.stdout
        assert "board claim --next" in done_open.stdout

        # Claim & finish t3, t4, t5, claim t6 by w3, backdate w2/w3 so elapsed duration is visible.
        board.claim_task("t3", worker_id="w1")
        done_open_json = dispatch_board_cli(board, ["done", "t3", "-m", "t3 complete", "--json"], worker_id="w1")
        assert done_open_json.exit_code == 0
        jdata = json.loads(done_open_json.stdout)
        assert jdata["open_tasks_total"] == 3
        assert [t["id"] for t in jdata["open_tasks"]] == ["t4", "t5", "t6"]

        board.claim_task("t4", worker_id="w1")
        board.complete_task("t4", worker_id="w1", summary="ok")
        board.claim_task("t5", worker_id="w1")
        board.claim_task("t6", worker_id="w3")
        _backdate_task_claimed_at(db_path, "t2", age_sec=750.0)  # 12m
        _backdate_task_claimed_at(db_path, "t6", age_sec=45.0)  # 45s

        # State 3: 0 open tasks and peers (w2, w3) hold in_progress tasks ->
        # lists peer active tasks + elapsed age + exact `board post "<title>" --claim` guidance!
        done_peers = dispatch_board_cli(board, ["done", "t5", "-m", "t5 complete"], worker_id="w1")
        assert done_peers.exit_code == 0
        assert "peer_in_progress[2]{id,claimed_by,age,title}:" in done_peers.stdout
        assert "t2,w2,12m,Task 2" in done_peers.stdout
        assert "t6,w3," in done_peers.stdout
        assert (
            'Before starting follow-up edits/stress-tests, register atomically via '
            'board post "<title>" --claim (so peers & [INTEGRATION] see you are active); '
            "otherwise reply briefly with no tool calls to wait idle."
        ) in done_peers.stdout

        # JSON mode also reports peer_in_progress for State 3.
        board.post_task("Task 7", worker_id="w1")
        board.claim_task("t7", worker_id="w1")
        done_peers_json = dispatch_board_cli(board, ["done", "t7", "-m", "t7 complete", "--json"], worker_id="w1")
        assert done_peers_json.exit_code == 0
        pj = json.loads(done_peers_json.stdout)
        assert {item["id"] for item in pj["peer_in_progress"]} == {"t2", "t6"}

        # State 1: complete last normal tasks -> `[INTEGRATION]` unlocked -> guides `board claim <integ_id>`.
        board.complete_task("t2", worker_id="w2", summary="t2 done")
        done_integ = dispatch_board_cli(board, ["done", "t6", "-m", "t6 done"], worker_id="w3")
        assert done_integ.exit_code == 0
        assert "integration_unlocked: t8" in done_integ.stdout
        assert "board claim t8" in done_integ.stdout


# ---------------------------------------------------------------------------
# 3. Part 2: Channel A (`offboard_work_reminder`, zero shell regex)
# ---------------------------------------------------------------------------


def test_channel_a_offboard_reminder_triggers_cooldown_reset_and_integration_hint(tmp_path: Path) -> None:
    clock = _FakeClock(1000.0)
    db_path = tmp_path / BOARD_DB_FILENAME

    with BoardService(db_path) as board:
        inner = _CallbackWorkspace("w2")
        ws = _LivenessGuardedWorkspace(
            inner,
            lambda: True,
            board=board,
            worker_id="w2",
            offboard_bash_threshold=3,
            offboard_reminder_cooldown_sec=300.0,
            monotonic_fn=clock,
        )

        # 1. Board has 0 tasks -> NEVER triggers even on edit_file / 5 bash calls.
        assert "board_notice" not in ws.call("edit_file", {"path": "a.py"})
        for _ in range(5):
            assert "board_notice" not in ws.call("bash", {"command": "echo hi"})

        # Only cancelled task -> still 0 non-cancelled tasks -> NEVER triggers.
        t0, _ = board.post_task("Cancelled", worker_id="w1")
        board.cancel_task(t0.id, worker_id="w1", reason="dup")
        assert "board_notice" not in ws.call("write_file", {"path": "b.py"})

        # 2. Board now has >= 1 non-cancelled task (w1 holds t2), w2 has NO active task.
        t2, _ = board.post_task("Main task", worker_id="w1")
        board.claim_task(t2.id, worker_id="w1")

        # Read-only tools do NOT trigger or increment bash streak.
        assert "board_notice" not in ws.call("read_file", {"path": "a.py"})

        # 2 bash calls producing 0 board events -> silent (< K=3).
        assert "board_notice" not in ws.call("bash", {"command": "pytest"})
        assert "board_notice" not in ws.call("bash", {"command": "pytest -k foo"})

        # 3rd consecutive bash call -> triggers 1-line non-blocking reminder!
        res3 = ws.call("bash", {"command": "pytest -k bar"})
        assert "board_notice" in res3
        assert 'board post "<title>" --claim' in res3["board_notice"]
        assert "\n" not in res3["board_notice"]

        # Within 300s cooldown -> even edit_file is suppressed!
        clock.advance(299.0)
        assert "board_notice" not in ws.call("edit_file", {"path": "a.py"})

        # Past 300s cooldown -> edit_file triggers IMMEDIATELY!
        clock.advance(2.0)
        res_edit = ws.call("edit_file", {"path": "a.py"})
        assert "board_notice" in res_edit
        assert 'board post "<title>" --claim' in res_edit["board_notice"]

        # Advance past cooldown -> write_file triggers IMMEDIATELY!
        clock.advance(301.0)
        res_write = ws.call("write_file", {"path": "c.py"})
        assert "board_notice" in res_write

        # Advance past cooldown -> test bash event reset (zero shell regex: a bash call that emits a board event resets streak).
        clock.advance(301.0)
        assert "board_notice" not in ws.call("bash", {"command": "step 1"})
        assert "board_notice" not in ws.call("bash", {"command": "step 2"})

        def _post_note_side_effect(name: str, _args: dict[str, Any]) -> dict[str, Any]:
            if name == "bash":
                board.post_note("progress ping", worker_id="w2")
            return {"ok": True}

        ws._inner = _CallbackWorkspace("w2", on_call=_post_note_side_effect)
        # 3rd bash produces a board event -> resets streak, NO reminder!
        assert "board_notice" not in ws.call("bash", {"command": "board note"})
        ws._inner = _CallbackWorkspace("w2")
        # Next 2 bash calls still < K=3 -> no reminder yet!
        assert "board_notice" not in ws.call("bash", {"command": "after-note 1"})
        assert "board_notice" not in ws.call("bash", {"command": "after-note 2"})

        # `reset_offboard_tracking()` (called when run_session() ends) resets counter -> 2 more bash calls still silent!
        ws.reset_offboard_tracking()
        assert "board_notice" not in ws.call("bash", {"command": "new-session 1"})
        assert "board_notice" not in ws.call("bash", {"command": "new-session 2"})

        # When worker claims a task -> counter resets and edits/bash NEVER trigger!
        t3, _ = board.post_task("W2 task", worker_id="w2")
        board.claim_task(t3.id, worker_id="w2")
        assert "board_notice" not in ws.call("edit_file", {"path": "d.py"})
        assert "board_notice" not in ws.call("bash", {"command": "x"})
        assert "board_notice" not in ws.call("bash", {"command": "y"})
        assert "board_notice" not in ws.call("bash", {"command": "z"})

        # Complete all normal tasks -> [INTEGRATION] unlocks -> w2 (now off-board) edits ->
        # reminder explicitly mentions pausing integration via `board post "<title>" --claim`!
        board.complete_task(t2.id, worker_id="w1", summary="done")
        _, _, integ = board.complete_task(t3.id, worker_id="w2", summary="done")
        assert integ is not None
        clock.advance(301.0)
        res_integ = ws.call("edit_file", {"path": "e.py"})
        assert "board_notice" in res_integ
        assert "[INTEGRATION]" in res_integ["board_notice"]
        assert integ.id in res_integ["board_notice"]
        assert "pause integration" in res_integ["board_notice"]
        assert 'board post "<title>" --claim' in res_integ["board_notice"]

        # Once finalized -> NEVER triggers even after cooldown.
        board.claim_task(integ.id, worker_id="w1")
        board.finalize(worker_id="w1", summary="all green")
        clock.advance(500.0)
        assert "board_notice" not in ws.call("edit_file", {"path": "f.py"})


# ---------------------------------------------------------------------------
# 4. Part 2: Channel B (`integration_unlocked` instant notice)
# ---------------------------------------------------------------------------


def test_channel_b_integration_unlocked_notice_on_done_and_cancel(tmp_path: Path) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=tmp_path / "run-ch-b",
        run_id="TB4-R1-4.2-PF-004",
        provider=_mock_provider(),
        workers_count=4,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    for wid, status in (
        ("w1", WorkerStatus.RUNNING),
        ("w2", WorkerStatus.RUNNING),
        ("w3", WorkerStatus.WAITING),
        ("w4", WorkerStatus.ISOLATED),
    ):
        orch._worker_snapshots[wid] = WorkerStateSnapshot(worker_id=wid, session_id=wid, status=status)
    orch._worker_isolated_events["w4"].set()

    with BoardService(tmp_path / BOARD_DB_FILENAME) as board:
        orch._board = board
        board.register_integration_unlock_listener(orch._on_integration_unlocked)

        # Case 1: complete_task() unlocks [INTEGRATION] t2 -> ONLY RUNNING peer w2 receives notice!
        board.post_task("Core work", worker_id="w1")
        board.claim_task("t1", worker_id="w1")
        _, _, integ1 = board.complete_task("t1", worker_id="w1", summary="done")
        assert integ1 is not None and integ1.id == "t2"

        assert board.consume_worker_notices("w1") == []  # triggerer gets CLI receipt directly
        assert board.consume_worker_notices("w3") == []  # WAITING peer wakes via condition
        assert board.consume_worker_notices("w4") == []  # ISOLATED peer excluded

        w2_notices = board.consume_worker_notices("w2")
        assert len(w2_notices) == 1
        assert w2_notices[0]["kind"] == "integration_unlocked"
        assert "[INTEGRATION]" in w2_notices[0]["message"]
        assert "t2" in w2_notices[0]["message"]
        assert 'board post "<title>" --claim' in w2_notices[0]["message"]

        # Case 2: rework then cancel_task() unlocks [INTEGRATION] t4 -> RUNNING peer w2 receives notice again!
        board.post_task("Extra task to cancel", worker_id="w1")  # cancels t2, creates t3 open
        _, _, integ2 = board.cancel_task("t3", worker_id="w1", reason="not needed")
        assert integ2 is not None and integ2.id == "t4"

        w2_notices_2 = board.consume_worker_notices("w2")
        assert len(w2_notices_2) == 1
        assert w2_notices_2[0]["kind"] == "integration_unlocked"
        assert "t4" in w2_notices_2[0]["message"]


# ---------------------------------------------------------------------------
# 5. Part 2: Channel C (active off-board peer facts + `finalize` terminal warning)
# ---------------------------------------------------------------------------


def test_channel_c_active_offboard_peers_warning_and_finalize_notice(tmp_path: Path) -> None:
    clock = _FakeClock(2000.0)
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=tmp_path / "run-ch-c",
        run_id="TB4-R1-4.2-Git-004",
        provider=_mock_provider(),
        workers_count=4,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    for wid, status in (
        ("w1", WorkerStatus.RUNNING),
        ("w2", WorkerStatus.RUNNING),
        ("w3", WorkerStatus.RUNNING),
        ("w4", WorkerStatus.WAITING),
    ):
        orch._worker_snapshots[wid] = WorkerStateSnapshot(worker_id=wid, session_id=wid, status=status)

    with BoardService(
        tmp_path / BOARD_DB_FILENAME,
        active_offboard_peers_fn=orch._active_offboard_peers,
    ) as board:
        orch._board = board

        # Set up w2 with an in-flight bash started 42s ago, and w3 with last tool finished 8s ago.
        in_flight_started = threading.Event()
        release_in_flight = threading.Event()

        def _blocking_tool(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
            in_flight_started.set()
            assert release_in_flight.wait(timeout=5.0)
            return {"ok": True}

        ws_w2 = _LivenessGuardedWorkspace(
            _CallbackWorkspace("w2", on_call=_blocking_tool),
            lambda: True,
            board=board,
            worker_id="w2",
            monotonic_fn=clock,
        )
        ws_w3 = _LivenessGuardedWorkspace(
            _CallbackWorkspace("w3"),
            lambda: True,
            board=board,
            worker_id="w3",
            monotonic_fn=clock,
        )
        orch._guarded_workspaces["w2"] = ws_w2
        orch._guarded_workspaces["w3"] = ws_w3

        board.post_task("Work 1", worker_id="w1")
        board.claim_task("t1", worker_id="w1")

        # Start w2's bash call at t=2000, advance clock +34s -> w3 runs quick tool at t=2034 -> advance +8s -> t=2042.
        t_w2 = threading.Thread(target=lambda: ws_w2.call("bash", {"command": "stress_test"}), daemon=True)
        t_w2.start()
        assert in_flight_started.wait(timeout=5.0)

        clock.advance(34.0)
        ws_w3.call("read_file", {"path": "foo.py"})
        clock.advance(8.0)

        try:
            # While PENDING (not in integration), `board list` does NOT emit off-board integration warning.
            pending_list = dispatch_board_cli(board, ["list"], worker_id="w1")
            assert pending_list.exit_code == 0
            assert "warning: active off-board peer(s):" not in pending_list.stdout

            # Complete t1 -> unlocks [INTEGRATION] t2.
            board.complete_task("t1", worker_id="w1", summary="done")

            # During UNLOCKED integration, `board list` renders the 1-line objective warning!
            unlocked_list = dispatch_board_cli(board, ["list"], worker_id="w1")
            assert unlocked_list.exit_code == 0
            assert (
                "warning: active off-board peer(s): "
                "w2 (in-flight bash 42s, no claimed task), "
                "w3 (last tool 8s ago, no claimed task)"
            ) in unlocked_list.stdout
            assert "w4" not in unlocked_list.stdout  # WAITING worker excluded

            # On `board claim t2` ([INTEGRATION]), renders BOTH active off-board peer warning AND finalize warning!
            claim_integ = dispatch_board_cli(board, ["claim", "t2"], worker_id="w1")
            assert claim_integ.exit_code == 0
            assert (
                "warning: active off-board peer(s): "
                "w2 (in-flight bash 42s, no claimed task), "
                "w3 (last tool 8s ago, no claimed task)"
            ) in claim_integ.stdout
            assert (
                "WARNING: board finalize immediately terminates ALL peer workers and exports trunk for grading. "
                "Coordinate via board note or wait for active peers before running board finalize."
            ) in claim_integ.stdout

            # JSON mode for `board list` during IN_PROGRESS integration includes structured peer facts.
            inprog_list_json = dispatch_board_cli(board, ["list", "--json"], worker_id="w1")
            assert inprog_list_json.exit_code == 0
            lj = json.loads(inprog_list_json.stdout)
            assert len(lj["active_offboard_peers"]) == 2
            assert lj["active_offboard_peers"][0]["worker_id"] == "w2"
            assert lj["active_offboard_peers"][0]["in_flight_tool"] == "bash"
            assert lj["active_offboard_peers"][0]["in_flight_sec"] == 42.0
            assert lj["active_offboard_peers"][1]["worker_id"] == "w3"
            assert lj["active_offboard_peers"][1]["last_tool_ago_sec"] == 8.0
            assert "warning: active off-board peer(s):" in lj["offboard_peers_warning"]

            # Non-blocking guarantee: `board finalize` STILL succeeds (never hard-blocked!).
            fin = dispatch_board_cli(board, ["finalize", "-m", "verified"], worker_id="w1")
            assert fin.exit_code == 0
            assert board.is_finalized() is True
        finally:
            release_in_flight.set()
            t_w2.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 6. Part 3: Symmetric shared prompts, RunConfig knobs, & live orchestrator wiring
# ---------------------------------------------------------------------------


def test_symmetric_prompts_and_run_config_offboard_knobs(tmp_path: Path) -> None:
    # RunConfig defaults
    cfg = RunConfig(
        task_dir=tmp_path,
        arm=Arm.PF,
        run_dir=tmp_path / "run-cfg",
        run_id="TB4-R1-4.2-PF-005",
        provider=_mock_provider(),
    )
    assert DEFAULT_OFFBOARD_BASH_THRESHOLD == 3
    assert DEFAULT_OFFBOARD_REMINDER_COOLDOWN_SEC == 300.0
    assert cfg.offboard_bash_threshold == 3
    assert cfg.offboard_reminder_cooldown_sec == 300.0

    # Worker 1 kickoff remains strictly 2 sentences, symmetric, and mentions `board post "<title>" --claim`
    k1 = build_worker1_kickoff_prompt(workers_count=3)
    sentences = [s.strip() for s in k1.split(".") if s.strip()]
    assert len(sentences) == 2
    assert 'board post "<title>" --claim' in k1
    assert "pf publish" not in k1.lower()
    assert "git commit" not in k1.lower()

    # Peer kickoff (both timed_out=False and True) mentions `board post "<title>" --claim` and is arm-symmetric
    spec = _make_fake_spec(tmp_path)
    for timed_out in (False, True):
        peer = _build_peer_kickoff_prompt(worker_index=2, workers_count=3, barrier_timed_out=timed_out)
        assert 'board post "<title>" --claim' in peer
        git_p = _build_worker_initial_prompt(
            spec, worker_index=2, workers_count=3, workspace_prompt="Git Workspace", barrier_timed_out=timed_out
        )
        pf_p = _build_worker_initial_prompt(
            spec,
            worker_index=2,
            workers_count=3,
            workspace_prompt="ProvenanceFS Workspace",
            barrier_timed_out=timed_out,
        )
        assert git_p.split("## Git Workspace")[0] == pf_p.split("## ProvenanceFS Workspace")[0]

    # Mid-run idle wake prompt has silent-wait as Option 1 and mentions `board post "<title>" --claim` in Option 2
    wake_prompt = _build_midrun_idle_wake_prompt("summary: 2 total")
    assert 'board post "<title>" --claim' in wake_prompt
    assert "1. Stay silent / wait" in wake_prompt
    assert "2. Post and claim 1 concrete task" in wake_prompt

    # Hold reminder notice mentions `board post "<title>" --claim`
    task_dir = _make_fake_task_dir(tmp_path)
    orch = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task_dir,
            arm=Arm.GIT,
            run_dir=tmp_path / "run-hold",
            run_id="TB4-R1-4.2-Git-005",
            provider=_mock_provider(),
            workers_count=2,
            hold_reminder_age_sec=60.0,
            hold_reminder_cooldown_sec=900.0,
        ),
        adapter=_FakeAdapter(_make_fake_spec(task_dir)),
    )
    with BoardService(tmp_path / "hold-board.sqlite3") as board:
        orch._board = board
        t1, _ = board.post_task("Long task", worker_id="w1")
        board.claim_task(t1.id, worker_id="w1")
        _backdate_task_claimed_at(board.db_path, t1.id, age_sec=120.0)
        orch._enter_idle_parked("w2", now_mono=10.0)
        orch._maybe_enqueue_hold_reminders(now_mono=100.0)
        notices = board.consume_worker_notices("w1")
        assert len(notices) == 1
        assert notices[0]["kind"] == "hold_reminder"
        assert 'board post "<title>" --claim' in notices[0]["message"]


def test_orchestrator_e2e_wires_channels_a_b_c_and_resets_counter_between_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live MultiWorkerOrchestrator test verifying Channels A, B, and C end-to-end without Docker."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-e2e-r7-3"

    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    w2_tool_results: list[dict[str, Any]] = []
    w1_claim_integ_stdout: list[str] = []
    w2_ready_offboard = threading.Event()
    w1_unlocked_integ = threading.Event()
    w1_claimed_integ = threading.Event()

    def _fake_run_session(
        session_dir: Path,
        _provider: Any,
        workspace: _LivenessGuardedWorkspace,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = session_dir.name
        board = workspace._board
        assert board is not None

        if wid == "w1":
            if board.get_task("t1") is None:
                # Post t1 (claim) and t2 (open) so w2 wakes from cold-start barrier.
                board.post_task("W1 work", worker_id="w1", claim=True)
                board.post_task("W2 work", worker_id="w1")
                assert w2_ready_offboard.wait(timeout=5.0)
                # Finish t1 -> unlocks [INTEGRATION] t3 -> Channel B enqueues notice to RUNNING off-board w2!
                board.complete_task("t1", worker_id="w1", summary="w1 done")
                w1_unlocked_integ.set()
                # Claim [INTEGRATION] t3 -> Channel C sees RUNNING off-board w2!
                claim_resp = dispatch_board_cli(board, ["claim", "t3"], worker_id="w1")
                w1_claim_integ_stdout.append(claim_resp.stdout)
                w1_claimed_integ.set()
                # Wait briefly for w2 to observe Channel A + B, then finalize.
                time.sleep(0.1)
                board.finalize(worker_id="w1", summary="all verified")
            return {"turns": 1, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}

        # wid == "w2"
        if board.get_task("t2") is not None and board.get_task("t2").status == BoardTaskStatus.OPEN:
            board.claim_task("t2", worker_id="w2")
            board.complete_task("t2", worker_id="w2", summary="w2 done")
            # Now w2 is RUNNING with no active task; signal w1 to unlock [INTEGRATION]
            w2_ready_offboard.set()
            assert w1_unlocked_integ.wait(timeout=5.0)
            assert w1_claimed_integ.wait(timeout=5.0)
            # Run a bash tool call (threshold=2): 1st bash receives Channel B `integration_unlocked` notice!
            r1 = workspace.call("bash", {"command": "pytest"})
            w2_tool_results.append(r1)
            # 2nd bash triggers Channel A `offboard_work_reminder` (since threshold=2)!
            r2 = workspace.call("bash", {"command": "pytest -k edge"})
            w2_tool_results.append(r2)
        return {"turns": 1, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-Git-006",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=30,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
        offboard_bash_threshold=2,
        offboard_reminder_cooldown_sec=300.0,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()
    assert res.run_state.status == orch_mod.RunStatus.COMPLETED

    # Channel C verified in live orchestrator: w1 saw w2 as active off-board peer + finalize warning.
    assert len(w1_claim_integ_stdout) == 1
    assert "warning: active off-board peer(s): w2" in w1_claim_integ_stdout[0]
    assert (
        "WARNING: board finalize immediately terminates ALL peer workers and exports trunk for grading."
        in w1_claim_integ_stdout[0]
    )

    # Channel B + Channel A verified in live orchestrator: w2 got integration_unlocked on r1 and offboard reminder on r2!
    assert len(w2_tool_results) == 2
    assert "board_notice" in w2_tool_results[0]
    assert "[INTEGRATION] (t3) unlocked" in w2_tool_results[0]["board_notice"]
    assert "board_notice" in w2_tool_results[1]
    assert 'board post "<title>" --claim' in w2_tool_results[1]["board_notice"]
