"""Unit, concurrency, and real C11/Docker acceptance tests for `pf_runner.board`."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from pf_core.contracts import BOARD_RPC_DIR, CONTAINER_BIN_DIR
from pf_runner.board import (
    BoardError,
    BoardEventAction,
    BoardRpcServer,
    BoardService,
    IntegrationState,
    ShutdownSignal,
    WakeupResult,
    build_worker1_kickoff_prompt,
    dispatch_board_cli,
    load_collaboration_metrics,
)
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    BOARD_SCHEMA_VERSION,
    DEFAULT_BOARD_NOTE_MAX_CHARS,
    INTEGRATION_TASK_TAG,
    RUNNER_REQUIRED_TABLES,
    BoardTaskStatus,
    CollaborationMetrics,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "native"
BUILD_DIR = NATIVE_DIR / "build"
BOARD_BIN = BUILD_DIR / "board"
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


@pytest.fixture(scope="module", autouse=True)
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
    sock_path: Path,
    argv: list[str],
    *,
    worker_id: str | None = None,
    session_id: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PF_BOARD_SOCK": str(sock_path),
    }
    if worker_id is not None:
        env["PF_WORKER_ID"] = worker_id
    else:
        env.pop("PF_WORKER_ID", None)
    if session_id is not None:
        env["PF_SESSION_ID"] = session_id
    else:
        env.pop("PF_SESSION_ID", None)
    return subprocess.run(
        [str(BOARD_BIN), *argv],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. SQLite WAL schema, contract fidelity, and restart persistence
# ---------------------------------------------------------------------------


def test_sqlite_wal_schema_matches_runner_contracts_and_persists(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    with BoardService(db_path) as board:
        t1, rev = board.post_task("Parse inputs", desc="Support UTF-8", worker_id="w1")
        assert t1.id == "t1"
        assert t1.status == BoardTaskStatus.OPEN
        assert rev is None
        board.claim_task("t1", worker_id="w1")
        board.post_note("Starting parser work", worker_id="w1", task_id="t1")

    conn = sqlite3.connect(str(db_path))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        for table, required_cols in RUNNER_REQUIRED_TABLES["board"].items():
            cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            assert required_cols <= cols, f"table {table} missing columns: {required_cols - cols}"

        schema_ver = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0]
        assert schema_ver == BOARD_SCHEMA_VERSION
    finally:
        conn.close()

    # Reopen from disk: state and monotonic IDs survive intact.
    with BoardService(db_path) as reopened:
        assert reopened.get_task("t1") is not None
        assert reopened.get_task("t1").status == BoardTaskStatus.IN_PROGRESS
        t2, _ = reopened.post_task("Write tests", worker_id="w2")
        assert t2.id == "t2"
        assert len(reopened.list_notes()) == 1


# ---------------------------------------------------------------------------
# 2. Kickoff prompt, AXI CLI validation, errors, and all 7 actions
# ---------------------------------------------------------------------------


def test_worker1_kickoff_prompt_is_two_sentences_and_arm_symmetric() -> None:
    prompt = build_worker1_kickoff_prompt(workers_count=3)
    sentences = [s.strip() for s in prompt.split(".") if s.strip()]
    assert len(sentences) == 2
    assert "board post" in prompt
    assert "board claim" in prompt
    assert "[INTEGRATION]" in prompt
    # Strictly symmetric: no arm-specific hints.
    assert "pf publish" not in prompt.lower()
    assert "git commit" not in prompt.lower()


def test_cli_axi_validation_attachment_bans_and_note_cap(tmp_path: Path) -> None:
    with BoardService(tmp_path / BOARD_DB_FILENAME) as board:
        # Empty board gives definitive empty state (AXI §5)
        empty = dispatch_board_cli(board, ["list"])
        assert empty.exit_code == 0
        assert "tasks: 0 tasks on the board" in empty.stdout
        assert "integration: pending" in empty.stdout

        # Unknown flag fails loud with exit 2 and inline valid flags (AXI §6)
        bad_flag = dispatch_board_cli(board, ["list", "--bogus", "1"])
        assert bad_flag.exit_code == 2
        assert "error: unknown flag --bogus for `list`" in bad_flag.stdout
        assert "help: valid flags for `list`:" in bad_flag.stdout

        # Forbidden attachment flags on post and note
        for cmd in (
            ["post", "Task A", "--file", "/tmp/a.txt"],
            ["post", "Task A", "--attach", "/tmp/a.txt"],
            ["note", "See file", "--attachment", "/tmp/a.txt"],
            ["note", "See file", "-f", "/tmp/a.txt"],
        ):
            resp = dispatch_board_cli(board, cmd, worker_id="w1")
            assert resp.exit_code == 2
            assert "attachment-free" in resp.stdout

        # Manual [INTEGRATION] post is rejected
        manual_integ = dispatch_board_cli(
            board, ["post", f"{INTEGRATION_TASK_TAG} Manual"], worker_id="w1"
        )
        assert manual_integ.exit_code == 1
        assert "automatically" in manual_integ.stdout

        # Missing worker_id on mutating actions fails with exit 2
        no_worker = dispatch_board_cli(board, ["post", "Task A"])
        assert no_worker.exit_code == 2
        assert "worker_id is required" in no_worker.stdout

        # Post with --desc succeeds
        posted = dispatch_board_cli(
            board, ["post", "Task A", "--desc", "Implement A and add unit test", "--json"], worker_id="w1"
        )
        assert posted.exit_code == 0
        tdata = json.loads(posted.stdout)
        assert tdata["task"]["id"] == "t1"
        assert tdata["task"]["description"] == "Implement A and add unit test"

        # Note cap boundary: exact max chars passes, max+1 chars rejected
        exact_max = "x" * DEFAULT_BOARD_NOTE_MAX_CHARS
        ok_note = dispatch_board_cli(board, ["note", exact_max, "--json"], worker_id="w1")
        assert ok_note.exit_code == 0
        assert len(json.loads(ok_note.stdout)["note"]["body"]) == DEFAULT_BOARD_NOTE_MAX_CHARS

        over_max = "y" * (DEFAULT_BOARD_NOTE_MAX_CHARS + 1)
        bad_note = dispatch_board_cli(board, ["note", over_max, "--json"], worker_id="w1")
        assert bad_note.exit_code == 1
        err_obj = json.loads(bad_note.stdout)
        assert err_obj["error_code"] == "note_too_long"
        assert err_obj["max_chars"] == DEFAULT_BOARD_NOTE_MAX_CHARS
        assert err_obj["actual_chars"] == DEFAULT_BOARD_NOTE_MAX_CHARS + 1
        assert len(board.list_notes()) == 1  # oversized note was NOT stored

        # Both 1-arg broadcast note and 2-arg task note work (C11 main.c compatibility)
        task_note = dispatch_board_cli(board, ["note", "t1", "Checked failing case", "--json"], worker_id="w2")
        assert task_note.exit_code == 0
        assert json.loads(task_note.stdout)["note"]["task_id"] == "t1"


def test_board_show_and_list_status_all_python_and_c11_uds(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = tmp_path / "board-show.sock"
    long_desc = "Line 1: full specification\n" + ("Detail " * 100)
    assert len(long_desc) > 500

    with BoardService(db_path) as board, BoardRpcServer(board, sock_path):
        t1, _ = board.post_task("Implement solver", desc=long_desc, worker_id="w1")
        t2, _ = board.post_task("Add tests", desc="Unit coverage", worker_id="w1")
        board.claim_task(t1.id, worker_id="w2")
        board.post_note("Started matrix assembly", worker_id="w2", task_id=t1.id)
        board.post_note("Verified convergence", worker_id="w3", task_id=t1.id)
        board.post_note("Broadcast unrelated to t1", worker_id="w1")

        # 1. `board list --status all` matches unfiltered `board list` (both text and JSON).
        all_list = dispatch_board_cli(board, ["list", "--status", "all", "--json"])
        plain_list = dispatch_board_cli(board, ["list", "--json"])
        assert all_list.exit_code == 0
        assert json.loads(all_list.stdout) == json.loads(plain_list.stdout)
        assert len(json.loads(all_list.stdout)["tasks"]) == 2

        all_text = dispatch_board_cli(board, ["list", "--status", "ALL"])
        assert all_text.exit_code == 0
        assert t1.id in all_text.stdout and t2.id in all_text.stdout

        # 2. `board show <id>` shows full title, status, claimer, untruncated description, and task notes.
        show_text = dispatch_board_cli(board, ["show", t1.id])
        assert show_text.exit_code == 0
        assert f"id: {t1.id}" in show_text.stdout
        assert "title: Implement solver" in show_text.stdout
        assert "status: in_progress" in show_text.stdout
        assert "claimed_by: w2" in show_text.stdout
        assert "Line 1: full specification" in show_text.stdout
        assert ("Detail " * 100).strip() in show_text.stdout
        assert "Started matrix assembly" in show_text.stdout
        assert "Verified convergence" in show_text.stdout
        assert "Broadcast unrelated to t1" not in show_text.stdout

        # Task with 0 notes renders explicit empty state.
        show_t2 = dispatch_board_cli(board, ["show", t2.id])
        assert show_t2.exit_code == 0
        assert f"notes: 0 notes for task {t2.id}" in show_t2.stdout

        # Missing task and missing arg errors.
        missing = dispatch_board_cli(board, ["show", "t999", "--json"])
        assert missing.exit_code == 1
        assert json.loads(missing.stdout)["error_code"] == "task_not_found"

        no_arg = dispatch_board_cli(board, ["show"])
        assert no_arg.exit_code == 2
        assert "exactly one <task_id> is required" in no_arg.stdout

        # 3. Real C11 `native/build/board` binary forwards `show` and `list --status all` over UDS.
        c11_show_json = _run_c11_board(sock_path, ["show", t1.id, "--notes", "1", "--json"], worker_id="w1")
        assert c11_show_json.returncode == 0, c11_show_json.stdout + c11_show_json.stderr
        payload = json.loads(c11_show_json.stdout)
        assert payload["task"]["id"] == t1.id
        assert payload["task"]["description"] == long_desc.strip()
        assert payload["notes_total"] == 2
        assert len(payload["notes"]) == 1
        assert payload["notes"][0]["body"] == "Verified convergence"

        c11_all = _run_c11_board(sock_path, ["list", "--status", "all", "--json"], worker_id="w1")
        assert c11_all.returncode == 0, c11_all.stdout + c11_all.stderr
        assert {t["id"] for t in json.loads(c11_all.stdout)["tasks"]} == {t1.id, t2.id}


def test_release_and_host_isolation_recovery(tmp_path: Path) -> None:
    with BoardService(tmp_path / BOARD_DB_FILENAME) as board:
        board.post_task("Task 1", worker_id="w1")
        board.post_task("Task 2", worker_id="w1")
        board.claim_task("t1", worker_id="w1")

        # Non-owner cannot release
        with pytest.raises(BoardError) as exc_info:
            board.release_task("t1", worker_id="w2")
        assert exc_info.value.code == "not_task_owner"

        # Worker releases own task -> reverts to open
        released, already = board.release_task("t1", worker_id="w1", reason="switching focus")
        assert not already
        assert released.status == BoardTaskStatus.OPEN
        assert released.claimed_by is None

        # Repeat release is idempotent no-op (no duplicate release event)
        _, already2 = board.release_task("t1", worker_id="w1")
        assert already2

        # W2 claims t1, then gets isolated -> host API releases W2's task and wakes W3
        board.claim_task("t1", worker_id="w2")
        board.claim_task("t2", worker_id="w1")  # now 0 open tasks

        woke: list[WakeupResult] = []

        def _waiter() -> None:
            woke.append(board.wait_for_open_task(timeout=3.0))

        t = threading.Thread(target=_waiter)
        t.start()
        time.sleep(0.03)
        t_rel = time.monotonic()
        rel_ids = board.release_worker_tasks("w2", reason="worker_isolated")
        t.join(timeout=3.0)
        elapsed_ms = (time.monotonic() - t_rel) * 1000.0

        assert rel_ids == ["t1"]
        assert len(woke) == 1
        assert woke[0].woken is True
        assert woke[0].reason == "open_task"
        assert woke[0].open_task_ids == ("t1",)
        assert elapsed_ms < 200.0

        # W3 can now claim the recovered task
        claimed = board.claim_task("t1", worker_id="w3")
        assert claimed.claimed_by == "w3"


# ---------------------------------------------------------------------------
# 3. Acceptance Test (a): 3-way concurrent race via real C11 `board` over UDS
# ---------------------------------------------------------------------------


def test_acceptance_a_three_way_race_wakeup_exclusivity_and_note_cap_via_c11_uds(tmp_path: Path) -> None:
    """Acceptance (a):
    W1 posts 3 tasks & claims 1 via C11 `board` -> W2 & W3 wake by event in < 200ms
    and mutually exclusively claim the remaining 2 tasks (zero double-claim);
    2nd claim by same worker deterministically rejected; oversized note rejected.
    """
    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = tmp_path / "board-rpc" / "board.sock"

    with BoardService(db_path) as board, BoardRpcServer(board, sock_path):
        ready_barrier = threading.Barrier(3)
        post_started_at: dict[str, float] = {}
        wake_results: dict[str, WakeupResult] = {}
        wake_timestamps: dict[str, float] = {}
        claim_results: dict[str, dict[str, Any]] = {}
        all_three_posted = threading.Event()

        def _peer_worker(wid: str) -> None:
            ready_barrier.wait(timeout=5.0)
            res = board.wait_for_open_task(timeout=5.0)
            wake_timestamps[wid] = time.monotonic()
            wake_results[wid] = res

            # Wait until W1 finishes posting all 3 tasks and claiming t1, then race for t2 & t3.
            assert all_three_posted.wait(timeout=5.0)

            claimed_id: str | None = None
            attempts: list[dict[str, Any]] = []
            # Deliberately try t2 first from BOTH W2 and W3 simultaneously to force a true race!
            for candidate in ("t2", "t3"):
                proc = _run_c11_board(sock_path, ["claim", candidate, "--json"], worker_id=wid)
                payload = json.loads(proc.stdout)
                attempts.append({"candidate": candidate, "rc": proc.returncode, "payload": payload})
                if proc.returncode == 0:
                    claimed_id = payload["task"]["id"]
                    break
            claim_results[wid] = {"claimed_id": claimed_id, "attempts": attempts}

        t_w2 = threading.Thread(target=_peer_worker, args=("w2",), daemon=True)
        t_w3 = threading.Thread(target=_peer_worker, args=("w3",), daemon=True)
        t_w2.start()
        t_w3.start()

        # Release W2 & W3 into wait_for_open_task, wait briefly so both are blocked on condition.
        ready_barrier.wait(timeout=5.0)
        time.sleep(0.05)

        # W1 posts 3 tasks and claims t1 via real C11 `board` binary over UDS.
        post_started_at["t1"] = time.monotonic()
        p1 = _run_c11_board(
            sock_path,
            ["post", "Implement solver core", "--desc", "Write core equations", "--json"],
            worker_id="w1",
        )
        assert p1.returncode == 0, p1.stdout + p1.stderr
        assert json.loads(p1.stdout)["task"]["id"] == "t1"

        p2 = _run_c11_board(
            sock_path,
            ["post", "Add CLI options", "--desc", "Parse flags", "--json"],
            worker_id="w1",
        )
        assert p2.returncode == 0
        assert json.loads(p2.stdout)["task"]["id"] == "t2"

        p3 = _run_c11_board(
            sock_path,
            ["post", "Write regression tests", "--desc", "Cover edge cases", "--json"],
            worker_id="w1",
        )
        assert p3.returncode == 0
        assert json.loads(p3.stdout)["task"]["id"] == "t3"

        c1 = _run_c11_board(sock_path, ["claim", "t1", "--json"], worker_id="w1")
        assert c1.returncode == 0
        assert json.loads(c1.stdout)["task"]["claimed_by"] == "w1"

        # Unleash simultaneous race between W2 and W3 for t2 & t3.
        all_three_posted.set()
        t_w2.join(timeout=10.0)
        t_w3.join(timeout=10.0)

        # Verify event wakeup < 200ms for both W2 and W3.
        for wid in ("w2", "w3"):
            assert wake_results[wid].woken is True
            assert wake_results[wid].reason == "open_task"
            wake_latency_ms = (wake_timestamps[wid] - post_started_at["t1"]) * 1000.0
            assert wake_latency_ms < 200.0, f"{wid} wakeup took {wake_latency_ms:.2f}ms (SLA < 200ms)"

        # Verify mutual exclusion: W2 and W3 hold {t2, t3} with zero double-claims.
        w2_id = claim_results["w2"]["claimed_id"]
        w3_id = claim_results["w3"]["claimed_id"]
        assert {w2_id, w3_id} == {"t2", "t3"}
        assert w2_id != w3_id

        # Verify single worker attempting a 2nd claim is deterministically rejected.
        p4 = _run_c11_board(sock_path, ["post", "Extra cleanup", "--desc", "Lint docs", "--json"], worker_id="w1")
        assert p4.returncode == 0
        assert json.loads(p4.stdout)["task"]["id"] == "t4"

        second_claim = _run_c11_board(sock_path, ["claim", "t4", "--json"], worker_id="w1")
        assert second_claim.returncode == 1
        sc_err = json.loads(second_claim.stdout)
        assert sc_err["error_code"] == "worker_already_has_active_task"
        assert sc_err["active_task_id"] == "t1"
        assert board.get_task("t4").status == BoardTaskStatus.OPEN

        # Verify oversized board note (> DEFAULT_BOARD_NOTE_MAX_CHARS) is explicitly rejected via C11 `board`.
        over_len = DEFAULT_BOARD_NOTE_MAX_CHARS + 1
        oversized = _run_c11_board(sock_path, ["note", "A" * over_len, "--json"], worker_id="w2")
        assert oversized.returncode == 1
        ov_err = json.loads(oversized.stdout)
        assert ov_err["error_code"] == "note_too_long"
        assert ov_err["max_chars"] == DEFAULT_BOARD_NOTE_MAX_CHARS
        assert ov_err["actual_chars"] == over_len

        # Concise broadcast note succeeds and shows up in `board list`.
        ok_note = _run_c11_board(sock_path, ["note", "t2 interface stabilized"], worker_id="w2")
        assert ok_note.returncode == 0
        listing = _run_c11_board(sock_path, [])  # bare `board` defaults to `list`
        assert listing.returncode == 0
        assert "t2 interface stabilized" in listing.stdout
        assert "summary: 4 total (1 open, 3 in_progress, 0 done)" in listing.stdout


def test_high_contention_12_way_concurrent_claim_race_zero_double_claim(tmp_path: Path) -> None:
    """12 concurrent threads race via C11 `board claim` on 3 tasks -> exact 3 winners, 0 double-claims."""
    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = tmp_path / "race.sock"

    with BoardService(db_path) as board, BoardRpcServer(board, sock_path):
        for i in range(1, 4):
            board.post_task(f"Task {i}", worker_id="w0")

        start_barrier = threading.Barrier(12)

        def _contender(idx: int) -> tuple[str, str | None]:
            wid = f"w{idx}"
            start_barrier.wait(timeout=5.0)
            for tid in ("t1", "t2", "t3"):
                proc = _run_c11_board(sock_path, ["claim", tid, "--json"], worker_id=wid)
                if proc.returncode == 0:
                    return wid, json.loads(proc.stdout)["task"]["id"]
            return wid, None

        with ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(_contender, range(1, 13)))

        winners = [(w, t) for w, t in results if t is not None]
        assert len(winners) == 3
        assert {t for _, t in winners} == {"t1", "t2", "t3"}
        assert len({w for w, _ in winners}) == 3
        assert board.collaboration_metrics().board_claims == 3


# ---------------------------------------------------------------------------
# 4. Acceptance Test (b): Full [INTEGRATION] lifecycle + gap rework + shutdown
# ---------------------------------------------------------------------------


def test_acceptance_b_full_integration_rework_reunlock_and_shutdown_via_c11_uds(tmp_path: Path) -> None:
    """Acceptance (b):
    all normal tasks done -> [INTEGRATION] auto-created -> discover gap & post new task ->
    complete new task -> [INTEGRATION] re-unlocks (no duplicate) -> finalize broadcasts
    graceful team shutdown with zero deadlock.
    """
    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = tmp_path / "board-rpc" / "board.sock"

    with BoardService(db_path) as board, BoardRpcServer(board, sock_path):
        shutdown_signals: list[ShutdownSignal] = []
        board.register_shutdown_listener(shutdown_signals.append)

        # Post and complete 2 normal tasks (t1, t2) via C11 `board`.
        assert _run_c11_board(sock_path, ["post", "Module A", "--desc", "Build A"], worker_id="w1").returncode == 0
        assert _run_c11_board(sock_path, ["post", "Module B", "--desc", "Build B"], worker_id="w1").returncode == 0
        assert _run_c11_board(sock_path, ["claim", "t1"], worker_id="w1").returncode == 0
        assert _run_c11_board(sock_path, ["claim", "t2"], worker_id="w2").returncode == 0

        # Cannot finalize before [INTEGRATION] unlocks.
        early_fin = _run_c11_board(sock_path, ["finalize", "-m", "too early", "--json"], worker_id="w1")
        assert early_fin.returncode == 1
        assert json.loads(early_fin.stdout)["error_code"] == "integration_not_unlocked"

        d1 = _run_c11_board(sock_path, ["done", "t1", "-m", "A verified", "--json"], worker_id="w1")
        assert d1.returncode == 0
        assert json.loads(d1.stdout)["integration_task"] is None
        assert board.integration_state()[0] == IntegrationState.PENDING

        # Completing the last normal task auto-creates [INTEGRATION] task t3.
        d2 = _run_c11_board(sock_path, ["done", "t2", "-m", "B verified", "--json"], worker_id="w2")
        assert d2.returncode == 0
        d2_data = json.loads(d2.stdout)
        integ1 = d2_data["integration_task"]
        assert integ1 is not None
        assert integ1["id"] == "t3"
        assert integ1["is_integration"] is True
        assert integ1["status"] == "open"
        assert integ1["title"].startswith(INTEGRATION_TASK_TAG)
        assert board.integration_state()[0] == IntegrationState.UNLOCKED

        # Finalize while [INTEGRATION] is still open is rejected.
        unclaimed_fin = _run_c11_board(sock_path, ["finalize", "-m", "unclaimed", "--json"], worker_id="w1")
        assert unclaimed_fin.returncode == 1
        assert json.loads(unclaimed_fin.stdout)["error_code"] == "integration_not_claimed"

        # W1 claims [INTEGRATION] t3.
        c3 = _run_c11_board(sock_path, ["claim", "t3", "--json"], worker_id="w1")
        assert c3.returncode == 0
        assert board.integration_state()[0] == IntegrationState.IN_PROGRESS

        # Non-claimer W2 cannot finalize.
        wrong_fin = _run_c11_board(sock_path, ["finalize", "-m", "not mine", "--json"], worker_id="w2")
        assert wrong_fin.returncode == 1
        assert json.loads(wrong_fin.stdout)["error_code"] == "not_integration_claimer"

        # Using `board done` on [INTEGRATION] is rejected with self-correcting guidance.
        wrong_done = _run_c11_board(sock_path, ["done", "t3", "-m", "wrong", "--json"], worker_id="w1")
        assert wrong_done.returncode == 1
        assert json.loads(wrong_done.stdout)["error_code"] == "use_finalize_for_integration"

        # Gap discovered! W1 posts a new normal task t4 -> reverts t3 cleanly with zero deadlock.
        p4 = _run_c11_board(
            sock_path,
            ["post", "Fix integration gap", "--desc", "Handle empty payload", "--json"],
            worker_id="w1",
        )
        assert p4.returncode == 0
        p4_data = json.loads(p4.stdout)
        assert p4_data["task"]["id"] == "t4"
        assert p4_data["reverted_integration_task_id"] == "t3"
        assert board.integration_state() == (IntegrationState.PENDING, None)
        cancelled_integ = board.get_task("t3")
        assert cancelled_integ is not None
        assert cancelled_integ.status == BoardTaskStatus.CANCELLED
        assert cancelled_integ.claimed_by is None
        assert cancelled_integ.claimed_at is None
        assert "t4" in cancelled_integ.result and "w1" in cancelled_integ.result

        # W1 is immediately free (zero deadlock!) and can claim & complete t4.
        c4 = _run_c11_board(sock_path, ["claim", "t4", "--json"], worker_id="w1")
        assert c4.returncode == 0
        assert json.loads(c4.stdout)["task"]["claimed_by"] == "w1"

        # Completing t4 cleanly re-unlocks [INTEGRATION] as t5 (no duplicates among active integration rows).
        d4 = _run_c11_board(sock_path, ["done", "t4", "-m", "Gap fixed", "--json"], worker_id="w1")
        assert d4.returncode == 0
        integ2 = json.loads(d4.stdout)["integration_task"]
        assert integ2 is not None
        assert integ2["id"] == "t5"
        assert integ2["is_integration"] is True
        assert integ2["status"] == "open"
        active_integ_tasks = [
            t for t in board.list_tasks() if t.is_integration and t.status != BoardTaskStatus.CANCELLED
        ]
        assert len(active_integ_tasks) == 1
        assert active_integ_tasks[0].id == "t5"
        cancelled_integ_tasks = [
            t for t in board.list_tasks() if t.is_integration and t.status == BoardTaskStatus.CANCELLED
        ]
        assert [t.id for t in cancelled_integ_tasks] == ["t3"]

        # Park W3 on wait_for_open_task after W2 claims t5 (so 0 open tasks remain).
        assert _run_c11_board(sock_path, ["claim", "t5", "--json"], worker_id="w2").returncode == 0

        w3_wakeup: list[WakeupResult] = []
        w3_thread = threading.Thread(target=lambda: w3_wakeup.append(board.wait_for_open_task(timeout=5.0)))
        w3_thread.start()
        time.sleep(0.04)

        # W2 calls `board finalize -m "..."` -> marks t5 done & broadcasts graceful shutdown!
        t_fin = time.monotonic()
        fin = _run_c11_board(sock_path, ["finalize", "-m", "End-to-end tests pass", "--json"], worker_id="w2")
        assert fin.returncode == 0, fin.stdout + fin.stderr
        fin_data = json.loads(fin.stdout)
        assert fin_data["finalized"] is True
        assert fin_data["finalized_by"] == "w2"
        assert fin_data["shutdown_broadcast"] is True
        assert fin_data["task"]["id"] == "t5"
        assert fin_data["task"]["status"] == "done"

        w3_thread.join(timeout=3.0)
        shutdown_wake_ms = (time.monotonic() - t_fin) * 1000.0
        assert len(w3_wakeup) == 1
        assert w3_wakeup[0].woken is True
        assert w3_wakeup[0].reason == "finalized"
        assert shutdown_wake_ms < 200.0
        assert board.is_finalized() is True
        assert board.wait_for_shutdown(timeout=0.1) is True
        assert len(shutdown_signals) == 1
        assert shutdown_signals[0].triggered_by == "w2"
        assert shutdown_signals[0].summary == "End-to-end tests pass"

        # Post-finalize mutations are rejected cleanly.
        late_post = _run_c11_board(sock_path, ["post", "Too late", "--json"], worker_id="w3")
        assert late_post.returncode == 1
        assert json.loads(late_post.stdout)["error_code"] == "board_finalized"

        # Verify complete event audit log & CollaborationMetrics alignment.
        events = board.list_events()
        actions = [e.action for e in events]
        assert actions == [
            str(BoardEventAction.POST),
            str(BoardEventAction.POST),
            str(BoardEventAction.CLAIM),
            str(BoardEventAction.CLAIM),
            str(BoardEventAction.DONE),
            str(BoardEventAction.DONE),
            str(BoardEventAction.INTEGRATION_UNLOCK),
            str(BoardEventAction.CLAIM),
            str(BoardEventAction.POST),
            str(BoardEventAction.REWORK),
            str(BoardEventAction.CLAIM),
            str(BoardEventAction.DONE),
            str(BoardEventAction.INTEGRATION_UNLOCK),
            str(BoardEventAction.CLAIM),
            str(BoardEventAction.FINALIZE),
        ]

        summary = board.summary()
        assert summary.integration_state == IntegrationState.FINALIZED
        assert summary.integration_rounds == 2
        assert summary.board_posts == 3
        assert summary.board_claims == 5
        assert summary.board_dones == 3
        assert summary.board_reworks == 1
        assert summary.integration_unlocks == 2
        assert summary.finalizes == 1

        metrics = board.collaboration_metrics(trunk_syncs=4, trunk_publishes=5)
        assert isinstance(metrics, CollaborationMetrics)
        assert metrics.board_posts == 3
        assert metrics.board_claims == 5
        assert metrics.board_dones == 3
        assert metrics.board_releases == 0
        assert metrics.board_notes == 0
        assert metrics.trunk_syncs == 4
        assert metrics.trunk_publishes == 5

    # Offline loader matches live metrics.
    reloaded_metrics = load_collaboration_metrics(db_path)
    assert reloaded_metrics.board_posts == 3
    assert reloaded_metrics.board_claims == 5
    assert reloaded_metrics.board_dones == 3


def test_cross_process_sqlite_write_wakes_waiter_under_200ms(tmp_path: Path) -> None:
    """Even if an external connection writes an open task directly, waiter wakes < 200ms."""
    db_path = tmp_path / BOARD_DB_FILENAME
    with BoardService(db_path) as board:
        woke: list[WakeupResult] = []
        t = threading.Thread(target=lambda: woke.append(board.wait_for_open_task(timeout=3.0)))
        t.start()
        time.sleep(0.03)

        t_write = time.monotonic()
        with BoardService(db_path) as external:
            external.post_task("External task", worker_id="w_ext")
        t.join(timeout=3.0)
        latency_ms = (time.monotonic() - t_write) * 1000.0

        assert len(woke) == 1
        assert woke[0].woken is True
        assert woke[0].reason == "open_task"
        assert woke[0].open_task_ids == ("t1",)
        assert latency_ms < 200.0


def test_host_request_shutdown_unblocks_waiters_cleanly(tmp_path: Path) -> None:
    with BoardService(tmp_path / BOARD_DB_FILENAME) as board:
        woke: list[WakeupResult] = []
        t = threading.Thread(target=lambda: woke.append(board.wait_for_open_task(timeout=5.0)))
        t.start()
        time.sleep(0.03)
        board.request_shutdown(reason="wall_timeout", triggered_by="runner")
        t.join(timeout=3.0)

        assert len(woke) == 1
        assert woke[0].woken is True
        assert woke[0].reason == "wall_timeout"
        assert board.is_shutdown_requested() is True


def test_integration_edge_cases_unclaimed_rework_multi_gap_isolation_and_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    with BoardService(db_path) as board:
        # Complete t1 -> unlocks [INTEGRATION] t2 (still open / unclaimed).
        board.post_task("Initial feature", worker_id="w1")
        board.claim_task("t1", worker_id="w1")
        _, _, integ1 = board.complete_task("t1", worker_id="w1", summary="done")
        assert integ1 is not None and integ1.id == "t2"

        # Post TWO gap tasks while [INTEGRATION] is open (unclaimed).
        g1, rev1 = board.post_task("Gap 1", worker_id="w2")
        g2, rev2 = board.post_task("Gap 2", worker_id="w2")
        assert g1.id == "t3" and rev1 == "t2"
        assert g2.id == "t4" and rev2 is None

        # Completing only Gap 1 must NOT unlock [INTEGRATION] yet.
        board.claim_task("t3", worker_id="w1")
        _, _, u1 = board.complete_task("t3", worker_id="w1", summary="gap 1 fixed")
        assert u1 is None
        assert board.integration_state() == (IntegrationState.PENDING, None)

        # Completing Gap 2 unlocks [INTEGRATION] t5 (strictly 1 active integration task).
        board.claim_task("t4", worker_id="w2")
        _, _, u2 = board.complete_task("t4", worker_id="w2", summary="gap 2 fixed")
        assert u2 is not None and u2.id == "t5"

        # W1 claims [INTEGRATION] t5, then gets isolated -> host recovers t5 back to open.
        board.claim_task("t5", worker_id="w1")
        recovered = board.release_worker_tasks("w1", reason="worker_isolated")
        assert recovered == ["t5"]
        assert board.integration_state()[0] == IntegrationState.UNLOCKED

        # Healthy W3 claims t5 and finalizes cleanly.
        board.claim_task("t5", worker_id="w3")
        fin_task, _ = board.finalize(worker_id="w3", summary="Recovered integration complete")
        assert fin_task.status == BoardTaskStatus.DONE

    # Reopening an already-finalized board restores shutdown state immediately.
    with BoardService(db_path) as reopened:
        assert reopened.is_finalized() is True
        assert reopened.is_shutdown_requested() is True
        wake = reopened.wait_for_open_task(timeout=1.0)
        assert wake.woken is True
        assert wake.reason == "finalized"
        assert wake.waited_ms < 50.0


def test_long_unix_socket_path_fallback_with_c11_board(tmp_path: Path) -> None:
    deep_dir = tmp_path / ("nested_segment_" * 6) / "board-rpc"
    sock_path = deep_dir / "board.sock"
    assert len(os.fsencode(str(sock_path))) > 104

    with BoardService(tmp_path / BOARD_DB_FILENAME) as board, BoardRpcServer(board, sock_path):
        proc = _run_c11_board(sock_path, ["post", "Long path task", "--json"], worker_id="w1")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert json.loads(proc.stdout)["task"]["id"] == "t1"



# ---------------------------------------------------------------------------
# 5. Real 3-container BusyBox Docker acceptance test over `/e2e_workspace/board-rpc/board.sock`
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_docker_image(PYTHONLESS_IMAGE), reason=f"Docker image {PYTHONLESS_IMAGE} unavailable")
def test_real_three_docker_containers_concurrent_board_lifecycle(tmp_path: Path) -> None:
    """Run 3 real pythonless BusyBox containers sharing `/e2e_workspace/board-rpc/board.sock`."""
    board_rpc_dir = tmp_path / "board-rpc"
    board_rpc_dir.mkdir()
    os.chmod(tmp_path, 0o755)
    os.chmod(board_rpc_dir, 0o777)

    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = board_rpc_dir / "board.sock"

    def _run_container(worker_id: str, script: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{BUILD_DIR}:{CONTAINER_BIN_DIR}:ro",
                "-v",
                f"{board_rpc_dir}:{BOARD_RPC_DIR}",
                "-e",
                f"PF_WORKER_ID={worker_id}",
                "-e",
                f"PF_SESSION_ID={worker_id}_s1",
                PYTHONLESS_IMAGE,
                "sh",
                "-c",
                script,
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    with BoardService(db_path) as board, BoardRpcServer(board, sock_path):
        # W1 container posts 3 tasks and claims t1.
        w1_proc = _run_container(
            "w1",
            r"""
set -eu
B=/e2e_workspace/bin/board
"$B" post "Container task 1" --desc "Part 1" --json
"$B" post "Container task 2" --desc "Part 2" --json
"$B" post "Container task 3" --desc "Part 3" --json
"$B" claim t1 --json
""",
        )
        assert w1_proc.returncode == 0, w1_proc.stdout + w1_proc.stderr

        # W2 and W3 containers concurrently race to claim t2 / t3, complete them, and verify 2nd-claim rejection.
        peer_script = r"""
set -u
B=/e2e_workspace/bin/board
CLAIMED=""
for TID in t2 t3; do
    OUT=$("$B" claim "$TID" --json)
    RC=$?
    if [ "$RC" -eq 0 ]; then
        CLAIMED="$TID"
        echo "CLAIMED=$TID"
        break
    fi
done
if [ -z "$CLAIMED" ]; then
    echo "FAILED_TO_CLAIM"
    exit 10
fi
"$B" done "$CLAIMED" -m "Completed inside busybox container" --json >/dev/null
"""
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_w2 = pool.submit(_run_container, "w2", peer_script)
            f_w3 = pool.submit(_run_container, "w3", peer_script)
            r_w2 = f_w2.result(timeout=30.0)
            r_w3 = f_w3.result(timeout=30.0)

        assert r_w2.returncode == 0, r_w2.stdout + r_w2.stderr
        assert r_w3.returncode == 0, r_w3.stdout + r_w3.stderr
        w2_claimed = next(line.split("=", 1)[1] for line in r_w2.stdout.splitlines() if line.startswith("CLAIMED="))
        w3_claimed = next(line.split("=", 1)[1] for line in r_w3.stdout.splitlines() if line.startswith("CLAIMED="))
        assert {w2_claimed, w3_claimed} == {"t2", "t3"}

        # W1 finishes t1 -> unlocks [INTEGRATION] t4 -> W1 claims t4 and finalizes!
        w1_fin = _run_container(
            "w1",
            r"""
set -eu
B=/e2e_workspace/bin/board
"$B" done t1 -m "Part 1 done" --json >/dev/null
"$B" claim t4 --json >/dev/null
"$B" finalize -m "All 3 containers converged" --json
""",
        )
        assert w1_fin.returncode == 0, w1_fin.stdout + w1_fin.stderr
        fin_payload = json.loads(w1_fin.stdout.strip().splitlines()[-1])
        assert fin_payload["finalized"] is True
        assert fin_payload["finalized_by"] == "w1"
        assert board.is_finalized() is True
        assert board.is_shutdown_requested() is True
