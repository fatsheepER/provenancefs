"""Comprehensive tests for R5 board rework notices, hold-age visibility, and `claim --next`."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from pf_runner.board import (
    BoardError,
    BoardRpcServer,
    BoardService,
    IntegrationState,
    build_worker1_kickoff_prompt,
    dispatch_board_cli,
)
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    RUNNER_REQUIRED_TABLES,
    BoardTaskStatus,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "native"
BOARD_BIN = NATIVE_DIR / "build" / "board"


@pytest.fixture(scope="module")
def built_board_binary() -> Path:
    if not BOARD_BIN.is_file():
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
    sock_path: Path,
    argv: list[str],
    *,
    worker_id: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PF_BOARD_SOCK": str(sock_path)}
    if worker_id is not None:
        env["PF_WORKER_ID"] = worker_id
    else:
        env.pop("PF_WORKER_ID", None)
    return subprocess.run(
        [str(board_bin), *argv],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _iso_minutes_ago(minutes: float) -> str:
    dt = datetime.now(UTC) - timedelta(minutes=minutes)
    return dt.isoformat().replace("+00:00", "Z")


def _set_task_timestamps(
    db_path: Path,
    task_id: str,
    *,
    claimed_at: str | None = None,
    updated_at: str | None = None,
    set_claimed_at: bool = True,
) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        if set_claimed_at and updated_at is not None:
            conn.execute(
                "UPDATE tasks SET claimed_at = ?, updated_at = ? WHERE id = ?",
                (claimed_at, updated_at, task_id),
            )
        elif set_claimed_at:
            conn.execute("UPDATE tasks SET claimed_at = ? WHERE id = ?", (claimed_at, task_id))
        elif updated_at is not None:
            conn.execute("UPDATE tasks SET updated_at = ? WHERE id = ?", (updated_at, task_id))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Non-destructive [INTEGRATION] rework + zero-deadlock re-unlock + finalize
# ---------------------------------------------------------------------------


def test_rework_cancels_integration_non_destructively_and_reunlocks_multi_round(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    with BoardService(db_path) as board:
        t1, _ = board.post_task("Implement core", worker_id="w1")
        board.claim_task(t1.id, worker_id="w1")
        _, _, integ1 = board.complete_task(t1.id, worker_id="w1", summary="core done")
        assert integ1 is not None and integ1.id == "t2"

        # w1 claims integration t2; w2 discovers a gap and posts t3.
        claimed_integ1 = board.claim_task("t2", worker_id="w1")
        assert claimed_integ1.claimed_at is not None

        t3, reverted1 = board.post_task("Fix edge case A", desc="Handle empty input", worker_id="w2")
        assert t3.id == "t3"
        assert reverted1 == "t2"
        assert board.integration_state() == (IntegrationState.PENDING, None)

        # t2 is preserved as cancelled (not deleted), claimer and claimed_at cleared, result explains rework.
        t2_row = board.get_task("t2")
        assert t2_row is not None
        assert t2_row.status == BoardTaskStatus.CANCELLED
        assert t2_row.claimed_by is None
        assert t2_row.claimed_at is None
        assert "w2" in t2_row.result and "t3" in t2_row.result and "Fix edge case A" in t2_row.result

        # w1 is NOT deadlocked and can claim t3 immediately; completing t3 re-unlocks [INTEGRATION] t4!
        board.claim_task("t3", worker_id="w1")
        _, _, integ2 = board.complete_task("t3", worker_id="w1", summary="edge case A fixed")
        assert integ2 is not None and integ2.id == "t4"
        assert board.integration_state() == (IntegrationState.UNLOCKED, integ2)

        # Second rework round: w2 claims t4, w3 posts t5 -> cancels t4, then t5 done -> unlocks t6.
        board.claim_task("t4", worker_id="w2")
        t5, reverted2 = board.post_task("Fix edge case B", worker_id="w3")
        assert t5.id == "t5" and reverted2 == "t4"
        t4_row = board.get_task("t4")
        assert t4_row is not None and t4_row.status == BoardTaskStatus.CANCELLED
        assert t4_row.claimed_by is None and t4_row.claimed_at is None

        board.claim_task("t5", worker_id="w3")
        _, _, integ3 = board.complete_task("t5", worker_id="w3", summary="edge case B fixed")
        assert integ3 is not None and integ3.id == "t6"
        assert board.integration_state() == (IntegrationState.UNLOCKED, integ3)

        # Finalize t6 and verify finalized state picks t6 (done), never cancelled t2/t4.
        board.claim_task("t6", worker_id="w1")
        fin_task, signal = board.finalize(worker_id="w1", summary="All green after 2 reworks")
        assert fin_task.id == "t6" and fin_task.status == BoardTaskStatus.DONE
        assert signal.task_id == "t6"

        state, state_task = board.integration_state()
        assert state == IntegrationState.FINALIZED
        assert state_task is not None and state_task.id == "t6"

    # Defensive check: even if a cancelled integration row existed with a higher seq, finalized picks `status='done'`.
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            INSERT INTO tasks (
                id, seq, title, description, status, claimed_by, claimed_at,
                created_by, result, is_integration, created_at, updated_at, completed_at
            ) VALUES (
                't99', 99, '[INTEGRATION] Stale cancelled', '', 'cancelled', NULL, NULL,
                'board', 'cancelled', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    with BoardService(db_path) as reopened:
        state, state_task = reopened.integration_state()
        assert state == IntegrationState.FINALIZED
        assert state_task is not None and state_task.id == "t6"
        sig = reopened.shutdown_signal()
        assert sig is not None and sig.task_id == "t6"


# ---------------------------------------------------------------------------
# 2. `worker_notices` table & dual-channel CLI plumbing
# ---------------------------------------------------------------------------


def test_worker_notices_schema_fifo_atomicity_and_rework_delivery(
    tmp_path: Path,
    built_board_binary: Path,
) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = tmp_path / "board-notices.sock"

    # `worker_notices` must NOT be added to RUNNER_REQUIRED_TABLES["board"] (swe-watch backwards compat).
    assert "worker_notices" not in RUNNER_REQUIRED_TABLES["board"]

    with BoardService(db_path) as board, BoardRpcServer(board, sock_path):
        # Verify worker_notices table exists with expected columns.
        conn = sqlite3.connect(str(db_path))
        try:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(worker_notices)").fetchall()}
            assert {"id", "worker_id", "kind", "message", "created_at", "delivered_at"} <= cols
        finally:
            conn.close()

        # Enqueue & consume FIFO order, mark delivered atomically.
        n1 = board.enqueue_worker_notice("w1", "info", "First notice")
        n2 = board.enqueue_worker_notice("w1", "rework", "Second notice")
        board.enqueue_worker_notice("w2", "info", "For w2 only")
        assert n2 > n1 > 0

        got = board.consume_worker_notices("w1")
        assert [g["id"] for g in got] == [n1, n2]
        assert [g["kind"] for g in got] == ["info", "rework"]
        assert [g["message"] for g in got] == ["First notice", "Second notice"]
        assert all(g["delivered_at"] is not None for g in got)

        # Second consume is empty; w2's notice is untouched.
        assert board.consume_worker_notices("w1") == []
        got_w2 = board.consume_worker_notices("w2")
        assert len(got_w2) == 1 and got_w2[0]["message"] == "For w2 only"

        # Concurrent consumers for the same worker never double-deliver.
        for idx in range(5):
            board.enqueue_worker_notice("w3", "info", f"msg-{idx}")

        barrier = threading.Barrier(6)

        def _consumer(_: int) -> list[dict[str, object]]:
            barrier.wait(timeout=5.0)
            return board.consume_worker_notices("w3")

        with ThreadPoolExecutor(max_workers=6) as pool:
            batches = list(pool.map(_consumer, range(6)))
        delivered_ids = [item["id"] for batch in batches for item in batch]
        assert len(delivered_ids) == 5
        assert len(set(delivered_ids)) == 5

        # End-to-end rework notice: w1 holds [INTEGRATION] t2, w2 posts t3 -> notice for w1 only!
        board.post_task("Work 1", worker_id="w1")
        board.claim_task("t1", worker_id="w1")
        board.complete_task("t1", worker_id="w1", summary="done")
        board.claim_task("t2", worker_id="w1")  # [INTEGRATION]

        # Posting rework from DIFFERENT worker (w2) enqueues notice for w1.
        board.post_task("Fix parser bug", worker_id="w2")

        # --help and usage error (exit 2) must NOT consume w1's pending notice.
        help_resp = dispatch_board_cli(board, ["--help"], worker_id="w1")
        assert help_resp.exit_code == 0
        assert "[BOARD NOTICE]" not in help_resp.stdout

        bad_resp = dispatch_board_cli(board, ["list", "--bogus", "1"], worker_id="w1")
        assert bad_resp.exit_code == 2
        assert "[BOARD NOTICE]" not in bad_resp.stdout

        # When w1 tries `board finalize` (exit 1 error), w1 STILL sees the rework notice prepended!
        fin_err = _run_c11_board(built_board_binary, sock_path, ["finalize", "-m", "ship"], worker_id="w1")
        assert fin_err.returncode == 1
        lines = fin_err.stdout.splitlines()
        assert lines[0].startswith("[BOARD NOTICE] ")
        assert "t2" in lines[0] and "w2" in lines[0] and "t3" in lines[0] and "Fix parser bug" in lines[0]
        assert "board list" in lines[0]
        assert any(line.startswith("error: ") for line in lines[1:])

        # Next command by w1 has NO duplicate notice.
        next_list = dispatch_board_cli(board, ["list"], worker_id="w1")
        assert next_list.exit_code == 0
        assert "[BOARD NOTICE]" not in next_list.stdout

        # JSON output includes `board_notices` when non-empty and omits when empty.
        empty_json = dispatch_board_cli(board, ["list", "--json"], worker_id="w1")
        assert "board_notices" not in json.loads(empty_json.stdout)

        board.enqueue_worker_notice("w1", "rework", "JSON rework alert")
        with_notice_json = _run_c11_board(built_board_binary, sock_path, ["list", "--json"], worker_id="w1")
        assert with_notice_json.returncode == 0
        payload = json.loads(with_notice_json.stdout)
        assert "board_notices" in payload
        assert len(payload["board_notices"]) == 1
        assert payload["board_notices"][0]["kind"] == "rework"
        assert payload["board_notices"][0]["message"] == "JSON rework alert"

        # Self-rework (prev_claimer == clean_worker) and unclaimed integration rework must NOT enqueue notices.
        board.claim_task("t3", worker_id="w2")
        _, _, integ_t4 = board.complete_task("t3", worker_id="w2", summary="fixed")
        assert integ_t4 is not None and integ_t4.id == "t4"

        # Unclaimed integration rework -> no notice for anyone.
        board.post_task("Extra check", worker_id="w1")
        assert board.consume_worker_notices("w1") == []
        assert board.consume_worker_notices("w2") == []

        board.claim_task("t5", worker_id="w1")
        _, _, integ_t6 = board.complete_task("t5", worker_id="w1", summary="checked")
        assert integ_t6 is not None and integ_t6.id == "t6"

        # Self-rework: w1 claims t6 and posts t7 itself -> no notice for w1.
        board.claim_task("t6", worker_id="w1")
        board.post_task("Self rework task", worker_id="w1")
        assert board.consume_worker_notices("w1") == []


# ---------------------------------------------------------------------------
# 3. `claimed_at` migration, `list_long_held_normal_tasks`, `age` column, & hold reminder
# ---------------------------------------------------------------------------


def test_claimed_at_migration_fallback_and_lifecycle(tmp_path: Path) -> None:
    # Build a legacy DB without the `claimed_at` column or `worker_notices` table.
    db_path = tmp_path / BOARD_DB_FILENAME
    old_ts = _iso_minutes_ago(48)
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
                status TEXT NOT NULL CHECK (status IN ('open', 'in_progress', 'done', 'cancelled')),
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
            INSERT INTO tasks (
                id, seq, title, description, status, claimed_by,
                created_by, result, is_integration, created_at, updated_at, completed_at
            ) VALUES ('t1', 1, 'Legacy held task', '', 'in_progress', 'w1', 'w1', '', 0, ?, ?, NULL)
            """,
            (old_ts, old_ts),
        )
        conn.commit()
    finally:
        conn.close()

    with BoardService(db_path) as board:
        # Column was auto-migrated via ALTER TABLE.
        c2 = sqlite3.connect(str(db_path))
        try:
            cols = {row[1] for row in c2.execute("PRAGMA table_info(tasks)").fetchall()}
            assert "claimed_at" in cols
        finally:
            c2.close()

        # Legacy row has claimed_at=None, but falls back to updated_at for hold-age reporting & TOON `age`.
        long_held = board.list_long_held_normal_tasks(15 * 60)
        assert len(long_held) == 1
        assert long_held[0]["task_id"] == "t1"
        assert long_held[0]["title"] == "Legacy held task"
        assert long_held[0]["claimed_by"] == "w1"
        assert long_held[0]["claimed_at"] == old_ts
        assert long_held[0]["age_sec"] >= 47 * 60

        lst = dispatch_board_cli(board, ["list"], worker_id="w1")
        assert lst.exit_code == 0
        assert "tasks[1]{id,status,claimed_by,age,title}:" in lst.stdout
        assert "  t1,in_progress,w1,48m,Legacy held task" in lst.stdout

        # Release clears claimed_at; re-claim populates claimed_at; cancel clears claimed_at.
        rel, _ = board.release_task("t1", worker_id="w1")
        assert rel.claimed_at is None

        claimed = board.claim_task("t1", worker_id="w2")
        assert claimed.claimed_at is not None

        cancelled, _, _ = board.cancel_task("t1", worker_id="w2", reason="obsolete")
        assert cancelled.claimed_at is None


def test_list_age_column_long_held_helper_and_cli_soft_reminder(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    with BoardService(db_path) as board:
        board.post_task("Long task", worker_id="w1")
        board.post_task("Short task", worker_id="w1")
        board.post_task("Open task", worker_id="w1")

        board.claim_task("t1", worker_id="w1")
        board.claim_task("t2", worker_id="w2")

        ts_48m = _iso_minutes_ago(48.2)
        ts_2m = _iso_minutes_ago(2.2)
        _set_task_timestamps(db_path, "t1", claimed_at=ts_48m)
        _set_task_timestamps(db_path, "t2", claimed_at=ts_2m)

        # `list_long_held_normal_tasks(900)` returns only t1 (48m >= 15m), not t2 (2m) or open t3.
        long_held = board.list_long_held_normal_tasks(900.0)
        assert [row["task_id"] for row in long_held] == ["t1"]
        assert long_held[0]["claimed_by"] == "w1"
        assert long_held[0]["claimed_at"] == ts_48m
        assert long_held[0]["age_sec"] >= 48 * 60

        # `board list` TOON table renders `age` for in_progress and `-` for open.
        # Because t3 is still open (open_tasks == 1), soft reminder MUST NOT trigger yet!
        lst_with_open = dispatch_board_cli(board, ["list"], worker_id="w1")
        assert lst_with_open.exit_code == 0
        assert "tasks[3]{id,status,claimed_by,age,title}:" in lst_with_open.stdout
        assert "  t1,in_progress,w1,48m,Long task" in lst_with_open.stdout
        assert "  t2,in_progress,w2,2m,Short task" in lst_with_open.stdout
        assert "  t3,open,-,-,Open task" in lst_with_open.stdout
        assert "notice: you have held" not in lst_with_open.stdout

        note_with_open = dispatch_board_cli(board, ["note", "still working"], worker_id="w1")
        assert note_with_open.exit_code == 0
        assert "notice: you have held" not in note_with_open.stdout

        # Now claim t3 (so open_tasks == 0) -> soft reminder triggers for w1 on BOTH `board list` and `board note`!
        board.claim_task("t3", worker_id="w3")

        expected_notice = (
            'notice: you have held t1 for 48m (0 open tasks); '
            'run `board done t1 -m "..."` if finished or `board release t1` to hand off. '
            "[INTEGRATION] unlocks only when all open/in_progress normal tasks close; "
            "avoid spawning non-essential polish tasks."
        )
        lst_w1 = dispatch_board_cli(board, ["list"], worker_id="w1")
        assert lst_w1.exit_code == 0
        assert lst_w1.stdout.splitlines()[-1] == expected_notice

        note_w1 = dispatch_board_cli(board, ["note", "polishing edge cases"], worker_id="w1")
        assert note_w1.exit_code == 0
        assert note_w1.stdout.splitlines()[-1] == expected_notice

        # JSON mode includes `hold_notice` when triggered, omits when not triggered.
        note_w1_json = dispatch_board_cli(board, ["note", "json check", "--json"], worker_id="w1")
        assert json.loads(note_w1_json.stdout)["hold_notice"] == expected_notice

        # w2 only held t2 for 2m (< 15m) -> no reminder.
        lst_w2 = dispatch_board_cli(board, ["list"], worker_id="w2")
        assert "notice: you have held" not in lst_w2.stdout
        note_w2_json = dispatch_board_cli(board, ["note", "quick update", "--json"], worker_id="w2")
        assert "hold_notice" not in json.loads(note_w2_json.stdout)

        # Complete all normal tasks -> unlock [INTEGRATION] t4 -> hold t4 for 30m:
        # [INTEGRATION] tasks must NEVER appear in `list_long_held_normal_tasks` or trigger the normal-task reminder!
        board.complete_task("t1", worker_id="w1", summary="d1")
        board.complete_task("t2", worker_id="w2", summary="d2")
        _, _, integ = board.complete_task("t3", worker_id="w3", summary="d3")
        assert integ is not None and integ.id == "t4"
        board.claim_task("t4", worker_id="w1")
        _set_task_timestamps(db_path, "t4", claimed_at=_iso_minutes_ago(30))

        assert board.list_long_held_normal_tasks(900.0) == []
        lst_integ = dispatch_board_cli(board, ["list"], worker_id="w1")
        assert "notice: you have held" not in lst_integ.stdout
        assert "  t1,done,w1,-,Long task" in lst_integ.stdout


# ---------------------------------------------------------------------------
# 4. `task_already_claimed` inline open tasks, `board claim --next`, & W1 prompt
# ---------------------------------------------------------------------------


def test_task_already_claimed_inlines_up_to_five_open_tasks(tmp_path: Path) -> None:
    with BoardService(tmp_path / BOARD_DB_FILENAME) as board:
        for i in range(1, 9):
            board.post_task(f"Subtask number {i}", worker_id="w1")
        board.claim_task("t1", worker_id="w1")

        # w2 collides on t1 -> error/help inlines t2..t6 (5 max) + "(+2 more)"!
        err_text = dispatch_board_cli(board, ["claim", "t1"], worker_id="w2")
        assert err_text.exit_code == 1
        assert "task 't1' is already claimed by 'w1'" in err_text.stdout
        assert "Remaining open tasks:" in err_text.stdout
        for tid in ("t2", "t3", "t4", "t5", "t6"):
            assert tid in err_text.stdout
        assert "t7" not in err_text.stdout
        assert "(+2 more)" in err_text.stdout
        assert "board claim --next" in err_text.stdout

        # JSON payload exposes structured `open_tasks` (capped at 5) and `open_tasks_total`.
        err_json = dispatch_board_cli(board, ["claim", "t1", "--json"], worker_id="w2")
        assert err_json.exit_code == 1
        data = json.loads(err_json.stdout)
        assert data["error_code"] == "task_already_claimed"
        assert data["claimed_by"] == "w1"
        assert data["open_tasks_total"] == 7
        assert [t["id"] for t in data["open_tasks"]] == ["t2", "t3", "t4", "t5", "t6"]

        # When 0 open tasks remain, error clearly states no open tasks remain.
        for idx, tid in enumerate(("t2", "t3", "t4", "t5", "t6", "t7", "t8"), start=2):
            board.claim_task(tid, worker_id=f"w{idx}")
        no_open_err = dispatch_board_cli(board, ["claim", "t1", "--json"], worker_id="w9")
        assert no_open_err.exit_code == 1
        no_open_data = json.loads(no_open_err.stdout)
        assert no_open_data["open_tasks"] == []
        assert no_open_data["open_tasks_total"] == 0
        assert "No open tasks remain" in no_open_data["help"]


def test_claim_next_semantics_cli_validation_and_c11_concurrency(
    tmp_path: Path,
    built_board_binary: Path,
) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = tmp_path / "board-claim-next.sock"

    with BoardService(db_path) as board, BoardRpcServer(board, sock_path):
        # No open tasks -> clean error.
        empty_next = dispatch_board_cli(board, ["claim", "--next", "--json"], worker_id="w1")
        assert empty_next.exit_code == 1
        assert json.loads(empty_next.stdout)["error_code"] == "no_open_tasks"

        # Invalid flag combinations -> usage error (exit 2).
        conflict = dispatch_board_cli(board, ["claim", "--next", "t1"], worker_id="w1")
        assert conflict.exit_code == 2
        bad_val = dispatch_board_cli(board, ["claim", "--next=1"], worker_id="w1")
        assert bad_val.exit_code == 2

        # Post 4 tasks; 8 concurrent workers race using `board claim --next` via real C11 binary!
        for i in range(1, 5):
            board.post_task(f"Parallel task {i}", worker_id="w0")

        barrier = threading.Barrier(8)

        def _racer(idx: int) -> tuple[str, int, dict[str, object]]:
            wid = f"w{idx}"
            barrier.wait(timeout=5.0)
            proc = _run_c11_board(built_board_binary, sock_path, ["claim", "--next", "--json"], worker_id=wid)
            return wid, proc.returncode, json.loads(proc.stdout)

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_racer, range(1, 9)))

        winners = [(w, p["task"]["id"]) for w, rc, p in results if rc == 0]
        losers = [(w, p["error_code"]) for w, rc, p in results if rc != 0]
        assert len(winners) == 4
        assert {tid for _, tid in winners} == {"t1", "t2", "t3", "t4"}
        assert len({w for w, _ in winners}) == 4
        assert len(losers) == 4
        assert all(code == "no_open_tasks" for _, code in losers)

        # 1-task/worker invariant still enforced by `claim_next_task`.
        board.post_task("Fifth task", worker_id="w0")
        first_winner, first_tid = winners[0]
        with pytest.raises(BoardError) as exc_info:
            board.claim_next_task(first_winner)
        assert exc_info.value.code == "worker_already_has_active_task"
        assert exc_info.value.extra["active_task_id"] == first_tid

        # Complete all normal tasks -> `[INTEGRATION]` unlocks as t6 -> `board claim --next` claims t6!
        for wid, tid in winners:
            board.complete_task(tid, worker_id=wid, summary="ok")
        t5 = board.claim_next_task(first_winner)
        assert t5.id == "t5"
        _, _, integ = board.complete_task("t5", worker_id=first_winner, summary="ok")
        assert integ is not None and integ.id == "t6"

        integ_claim = _run_c11_board(built_board_binary, sock_path, ["claim", "--next"], worker_id=first_winner)
        assert integ_claim.returncode == 0
        assert 'claimed: t6 (in_progress by ' in integ_claim.stdout
        assert "board finalize" in integ_claim.stdout
        assert board.integration_state()[0] == IntegrationState.IN_PROGRESS


def test_worker1_kickoff_prompt_relaxed_to_3_to_6_subtasks() -> None:
    prompt = build_worker1_kickoff_prompt(workers_count=3)
    sentences = [s.strip() for s in prompt.split(".") if s.strip()]
    assert len(sentences) == 2
    assert (
        "3-6 concrete, independent subtasks "
        "(including independent verification / edge-case testing where helpful)"
    ) in prompt
    assert "pf publish" not in prompt.lower()
    assert "git commit" not in prompt.lower()
