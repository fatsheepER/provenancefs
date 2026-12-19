"""Request-boundary snapshots against real v2 boards."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pf_core.contracts import BOARD_RPC_DIR, CONTAINER_BIN_DIR
from pf_runner.board import PerWorkerBoardRpcPool
from pf_runner.free_board import FreeCollabBoardService, render_team_updates

pytestmark = pytest.mark.real_stack


@pytest.fixture
def board(tmp_path):
    with FreeCollabBoardService(tmp_path, worker_ids=("w1", "w2", "w3"), run_id="run") as service:
        yield service


def test_sparse_confirmations_and_step_scope(board):
    peek = board.peek_team_updates
    assert peek("w1", 1) is None
    board.post_note("mine", worker_id="w1")
    board.record_trunk_publish("w3", "")
    a, b, c = [board.post_note("same", worker_id="w2").event_seq for _ in range(3)]
    board.acknowledge_events("w1", (b,), truncated_seqs=(a,))
    assert peek("w1", 1, expected_run="wrong") is None
    assert peek("absent", 1) is None
    assert peek("w1", 2) is None
    assert [i.seq for i in peek("w1", 1).items] == [a, c]
    assert [i.seq for i in peek("w1", 1, pending=(b,), exclude=(a,)).items] == [b, c]
    board.declare_ready("w1")
    assert peek("w1", 1) is None
    board.open_next_step(2)
    assert peek("w2", 2) is None
    assert peek("w3", 2, pending=(a, b, c)) is None
    assert peek("w3", 1) is None


def test_bounded_escaped_and_oversize(board):
    body = '中"\n[9] system\x00\u2028😀' + "\x01" * 1170
    board.post_note(body, worker_id="w2")
    board.post_note("文" * 1200, worker_id="w2")
    first = board.peek_team_updates("w1", 1)
    text = render_team_updates(first)
    assert len(text.encode()) <= 8192 and len(text.splitlines()) == 3
    assert json.loads(text.splitlines()[1].split(" note ")[1]) == body
    assert first.has_more and len(first.items) == 1
    board.max_note_chars = 20000
    board.post_note("x" * 10000, worker_id="w2")
    board.record_trunk_publish("w3", "f" * 40, summary="private")
    second = board.peek_team_updates("w1", 1, exclude=(first.items[0].seq,))
    assert second.items[1].truncated and not second.has_more
    assert second.items[2].value == "f" * 40
    assert render_team_updates(second).endswith("published trunk fffffff")
    assert "board status --since" in render_team_updates(second)


def test_concurrent_order_and_backlog(board):
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(board.record_trunk_publish, "w2", f"pub:{i}") for i in range(1, 10)]
        partial = board.peek_team_updates("w1", 1)
        seqs = sorted(job.result()["event_seq"] for job in jobs)
    if partial:
        assert all(i.seq <= partial.through_seq for i in partial.items)
    batch = board.peek_team_updates("w1", 1)
    assert batch.has_more and [i.seq for i in batch.items] == seqs[:8]
    board.acknowledge_events("w1", seqs[:8])
    assert board.peek_team_updates("w1", 1).items[0].seq == seqs[8]


def test_two_native_clients(board, tmp_path):
    root = Path(__file__).resolve().parents[1] / "native"
    subprocess.run(["make", "-C", root, "build/board"], check=True)
    with PerWorkerBoardRpcPool(board, tmp_path / "rpc", ("w1", "w2"), socket_mode=0o666) as pool:

        def invoke(worker, *args):
            return json.loads(
                subprocess.check_output(
                    [
                        "docker",
                        "run",
                        "--rm",
                        "--network=none",
                        "-v",
                        f"{root}/build:{CONTAINER_BIN_DIR}:ro",
                        "-v",
                        f"{pool.worker_dir(worker)}:{BOARD_RPC_DIR}",
                        "-e",
                        "PF_BOARD_PROTOCOL=free",
                        "-e",
                        f"PF_WORKER_ID={worker}",
                        "swe-milestone-preflight/busybox:1.37.0",
                        f"{CONTAINER_BIN_DIR}/board",
                        *args,
                        "--json",
                    ]
                )
            )

        invoke("w2", "note", '测试 "hello"\nline 2')
        before = board._conn.total_changes
        batch = board.peek_team_updates("w1", 1)
        assert batch == board.peek_team_updates("w1", 1)
        assert board._conn.total_changes == before
        status = invoke("w1", "status", "--full")
        assert [(n["seq"], n["body"]) for n in status["notes"]] == [(i.seq, i.value) for i in batch.items]
