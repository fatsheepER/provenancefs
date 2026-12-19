"""Regression tests for R3 board & cold-start coordination fixes (TB4-R1-4.1-005 & NOTE-440)."""

from __future__ import annotations

import inspect
import json
import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pf_runner.board import (
    BoardRpcServer,
    BoardService,
    build_worker1_kickoff_prompt,
    dispatch_board_cli,
    load_collaboration_metrics,
)
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    BoardTaskStatus,
    CollaborationMetrics,
)
from pf_runner.orchestrator import (
    DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC,
    DEFAULT_COLD_START_SETTLE_SEC,
    DEFAULT_COLD_START_STALL_TIMEOUT_SEC,
    _build_peer_kickoff_prompt,
    _build_worker_initial_prompt,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
BOARD_BIN = NATIVE_DIR / "build" / "board"


def _make_fake_spec(tmp_path: Path, *, workdir: str = "/app") -> Any:
    return SimpleNamespace(
        slug="synthetic-r3",
        task_dir=tmp_path / "fake-task",
        instruction_text="Solve the synthetic R3 benchmark task.",
        workdir=workdir,
        artifacts=(),
    )


def _ensure_c11_board_binary() -> Path:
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
    sock_path: Path | None,
    argv: list[str],
    *,
    worker_id: str | None = None,
    protocol: str | None = "legacy",
) -> subprocess.CompletedProcess[str]:
    board_bin = _ensure_c11_board_binary()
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


# ---------------------------------------------------------------------------
# 1. Multi-ID `board claim` guardrail & active-task non-zero rejection
# ---------------------------------------------------------------------------


def test_multi_id_claim_rejected_with_clear_single_task_guidance(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = tmp_path / "board-r3.sock"

    with BoardService(db_path) as board, BoardRpcServer(board, sock_path):
        t1, _ = board.post_task("Subtask 1", desc="Do 1", worker_id="w1")
        t2, _ = board.post_task("Subtask 2", desc="Do 2", worker_id="w1")
        assert (t1.id, t2.id) == ("t1", "t2")

        # Python CLI text mode
        text_resp = dispatch_board_cli(board, ["claim", "t1", "t2"], worker_id="w2")
        assert text_resp.exit_code == 2
        assert "cannot claim multiple tasks at once (t1, t2)" in text_resp.stdout
        assert "at most 1 in_progress task" in text_resp.stdout
        assert "board claim t1" in text_resp.stdout
        assert "board done t1" in text_resp.stdout
        assert "board release t1" in text_resp.stdout
        assert "unclaimed" in text_resp.stdout.lower()

        # Python CLI JSON mode
        json_resp = dispatch_board_cli(board, ["claim", "t1", "t2", "--json"], worker_id="w2")
        assert json_resp.exit_code == 2
        payload = json.loads(json_resp.stdout)
        assert payload["error_code"] == "multiple_claim_not_allowed"
        assert payload["requested_task_ids"] == ["t1", "t2"]
        assert "at most 1 in_progress task" in payload["error"]
        assert "board claim t1" in payload["help"]

        # Real C11 binary over UDS returns identical non-zero exit code & guidance
        c11_resp = _run_c11_board(sock_path, ["claim", "t1", "t2"], worker_id="w2")
        assert c11_resp.returncode == 2
        assert "cannot claim multiple tasks at once (t1, t2)" in c11_resp.stdout
        assert "at most 1 in_progress task" in c11_resp.stdout

        # Neither task was claimed; both remain open
        assert board.get_task("t1") is not None and board.get_task("t1").status == BoardTaskStatus.OPEN
        assert board.get_task("t2") is not None and board.get_task("t2").status == BoardTaskStatus.OPEN


def test_second_claim_while_holding_active_task_fails_nonzero_and_blocks_and_chained_note(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = tmp_path / "board-r3-chain.sock"
    board_bin = _ensure_c11_board_binary()

    with BoardService(db_path) as board, BoardRpcServer(board, sock_path):
        board.post_task("Subtask 1", desc="Do 1", worker_id="w1")
        board.post_task("Subtask 2", desc="Do 2", worker_id="w1")
        board.claim_task("t1", worker_id="w3")

        # Direct Python RPC check
        py_err = dispatch_board_cli(board, ["claim", "t2"], worker_id="w3")
        assert py_err.exit_code == 1
        assert "already holds active task 't1'" in py_err.stdout
        assert "cannot claim 't2'" in py_err.stdout
        assert "max 1 in_progress task per worker" in py_err.stdout
        assert "do NOT announce ownership of 't2'" in py_err.stdout

        # Real C11 binary with `&&`-chained `board note` must short-circuit and NOT post false ownership note!
        env = {**os.environ, "PF_BOARD_SOCK": str(sock_path), "PF_WORKER_ID": "w3"}
        cmd = (
            f"{shlex.quote(str(board_bin))} claim t2 && "
            f"{shlex.quote(str(board_bin))} note 'claiming t2'"
        )
        proc = subprocess.run(["sh", "-c", cmd], env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 1
        assert "already holds active task 't1'" in proc.stdout
        assert "do NOT announce ownership of 't2'" in proc.stdout
        assert board.list_notes() == []
        assert board.get_task("t2") is not None and board.get_task("t2").status == BoardTaskStatus.OPEN


# ---------------------------------------------------------------------------
# 2. Worker 1 fast-kickoff + defer-deep-solving & single-active-task symmetry
# ---------------------------------------------------------------------------


def test_worker1_kickoff_prompt_fast_kickoff_single_task_and_dual_arm_symmetry(tmp_path: Path) -> None:
    # `build_worker1_kickoff_prompt` remains strictly 2 sentences and arm-symmetric.
    k1 = build_worker1_kickoff_prompt(workers_count=3)
    sentences = [s.strip() for s in k1.split(".") if s.strip()]
    assert len(sentences) == 2

    # Fast structural kickoff + defer deep solving guidance
    assert "brief read-only structural inspection" in k1
    assert "task statement, config, entrypoints" in k1
    assert "3-6" in k1
    assert "single batch/turn" in k1
    assert "save deep investigation" in k1
    assert "deep mathematical derivation" not in k1
    assert "AFTER posting and claiming" in k1

    # Single-active-task & no-false-broadcast guidance
    assert "at most 1 `in_progress` task at a time" in k1
    assert "board done" in k1 and "board release" in k1
    assert "never chain multiple `board claim` commands" in k1
    assert "announce ownership of tasks you have not successfully claimed" in k1
    assert "`&&`" in k1 and "`;`" in k1

    # Zero arm-specific hints
    assert "pf publish" not in k1.lower()
    assert "git commit" not in k1.lower()

    # Identical across Git and PF arms in `_build_worker_initial_prompt`
    spec = _make_fake_spec(tmp_path)
    w1_git = _build_worker_initial_prompt(spec, worker_index=1, workers_count=3, workspace_prompt="Git Workspace")
    w1_pf = _build_worker_initial_prompt(
        spec, worker_index=1, workers_count=3, workspace_prompt="ProvenanceFS Workspace"
    )
    assert w1_git.split("## Git Workspace")[0] == w1_pf.split("## ProvenanceFS Workspace")[0]
    assert "brief read-only structural inspection" in w1_git
    assert "save deep investigation" in w1_git
    assert "deep mathematical derivation" not in w1_git
    assert "at most 1 `in_progress` task at a time" in w1_git

    # Cold-start barrier defaults stay intact and unweakened
    assert DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC == 300.0
    assert DEFAULT_COLD_START_STALL_TIMEOUT_SEC == 120.0
    assert DEFAULT_COLD_START_SETTLE_SEC == 30.0


# ---------------------------------------------------------------------------
# 3. Peer prompts, `board --help`, `board claim/note --help`, and `board list`
# ---------------------------------------------------------------------------


def test_peer_prompts_board_help_and_list_enforce_single_claim_and_no_false_broadcast(tmp_path: Path) -> None:
    spec = _make_fake_spec(tmp_path)
    for timed_out in (False, True):
        peer = _build_peer_kickoff_prompt(worker_index=2, workers_count=3, barrier_timed_out=timed_out)
        assert "at most 1 `in_progress` task at a time" in peer
        assert "board done" in peer and "board release" in peer
        assert "Never chain multiple `board claim` commands" in peer
        assert "announce ownership of tasks you have not successfully claimed" in peer
        assert "`&&` (not `;`)" in peer

        git_p = _build_worker_initial_prompt(
            spec,
            worker_index=2,
            workers_count=3,
            workspace_prompt="Git Workspace",
            barrier_timed_out=timed_out,
        )
        pf_p = _build_worker_initial_prompt(
            spec,
            worker_index=2,
            workers_count=3,
            workspace_prompt="ProvenanceFS Workspace",
            barrier_timed_out=timed_out,
        )
        assert git_p.split("## Git Workspace")[0] == pf_p.split("## ProvenanceFS Workspace")[0]

    # C11 `board --help`, `board claim --help`, and `board note --help`
    c11_top = _run_c11_board(None, ["--help"])
    assert c11_top.returncode == 0
    assert "max 1 in_progress task per worker" in c11_top.stdout
    assert "at most 1 in_progress task per worker" in c11_top.stdout
    assert "announce unclaimed tasks" in c11_top.stdout
    assert "`&&` (not `;`)" in c11_top.stdout
    assert "500" not in c11_top.stdout
    assert "(max 1200 chars)" in c11_top.stdout

    c11_claim_help = _run_c11_board(None, ["claim", "--help"])
    assert c11_claim_help.returncode == 0
    assert "at most 1 in_progress task at a time" in c11_claim_help.stdout
    assert "board done" in c11_claim_help.stdout and "board release" in c11_claim_help.stdout
    assert "announce unclaimed tasks" in c11_claim_help.stdout
    assert "`&&` (not `;`)" in c11_claim_help.stdout

    c11_note_help = _run_c11_board(None, ["note", "--help"])
    assert c11_note_help.returncode == 0
    assert "500" not in c11_note_help.stdout
    assert "1200" in c11_note_help.stdout
    assert "`&&`, not `;`" in c11_note_help.stdout

    # Python `dispatch_board_cli` `--help` and `board list` hints
    with BoardService(tmp_path / BOARD_DB_FILENAME, max_note_chars=1200) as board:
        py_top = dispatch_board_cli(board, ["--help"])
        assert py_top.exit_code == 0
        assert "at most 1 in_progress task per worker" in py_top.stdout
        assert "announce unclaimed tasks" in py_top.stdout
        assert "`&&` (not `;`)" in py_top.stdout
        assert "(max 1200 chars)" in py_top.stdout

        py_claim_help = dispatch_board_cli(board, ["claim", "--help"])
        assert py_claim_help.exit_code == 0
        assert "at most 1 in_progress task at a time" in py_claim_help.stdout
        assert "announce unclaimed tasks" in py_claim_help.stdout

        py_note_help = dispatch_board_cli(board, ["note", "--help"])
        assert py_note_help.exit_code == 0
        assert "max 1200 chars" in py_note_help.stdout
        assert "500" not in py_note_help.stdout

        board.post_task("Open task", desc="Work", worker_id="w1")
        lst = dispatch_board_cli(board, ["list"])
        assert lst.exit_code == 0
        assert "max 1 in_progress task per worker" in lst.stdout
        assert "board done" in lst.stdout and "board release" in lst.stdout
        assert "announce unclaimed tasks" in lst.stdout
        assert "`&&`, not `;`" in lst.stdout


# ---------------------------------------------------------------------------
# 4. Dynamic `max_note_chars` error & help formatting (zero hardcoded `500`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("limit", [1200, 123])
def test_dynamic_max_note_chars_formatting_without_hardcoded_500(tmp_path: Path, limit: int) -> None:
    with BoardService(tmp_path / f"board-{limit}.sqlite3", max_note_chars=limit) as board:
        # Exact limit passes
        ok = dispatch_board_cli(board, ["note", "a" * limit, "--json"], worker_id="w1")
        assert ok.exit_code == 0
        assert len(json.loads(ok.stdout)["note"]["body"]) == limit

        # Over limit fails with dynamic limit in text & JSON (never stale 500)
        over_text = dispatch_board_cli(board, ["note", "b" * (limit + 1)], worker_id="w1")
        assert over_text.exit_code == 1
        assert f"exceeds {limit} character limit (got {limit + 1} chars)" in over_text.stdout
        assert f"<= {limit} characters" in over_text.stdout
        assert "500" not in over_text.stdout

        over_json = dispatch_board_cli(board, ["note", "b" * (limit + 1), "--json"], worker_id="w1")
        assert over_json.exit_code == 1
        err_payload = json.loads(over_json.stdout)
        assert err_payload["error_code"] == "note_too_long"
        assert err_payload["max_chars"] == limit
        assert err_payload["actual_chars"] == limit + 1

        # Missing / empty note help text formats `max {limit} chars` dynamically
        missing = dispatch_board_cli(board, ["note"], worker_id="w1")
        assert missing.exit_code == 2
        assert f"(max {limit} chars)" in missing.stdout
        assert "500" not in missing.stdout

        empty = dispatch_board_cli(board, ["note", "   "], worker_id="w1")
        assert empty.exit_code == 2
        assert f"(max {limit} chars)" in empty.stdout
        assert "500" not in empty.stdout

        # `board note --help` dynamically formats `max {limit} chars`
        note_help = dispatch_board_cli(board, ["note", "--help"])
        assert note_help.exit_code == 0
        assert f"(max {limit} chars)" in note_help.stdout
        assert "500" not in note_help.stdout


# ---------------------------------------------------------------------------
# 5. Contract B (NOTE-440): `conflict_resolution_turns` removed from board.py
# ---------------------------------------------------------------------------


def test_collaboration_metrics_and_loader_omit_conflict_resolution_turns(tmp_path: Path) -> None:
    sig_method = inspect.signature(BoardService.collaboration_metrics)
    sig_loader = inspect.signature(load_collaboration_metrics)
    assert "conflict_resolution_turns" not in sig_method.parameters
    assert "conflict_resolution_turns" not in sig_loader.parameters

    db_path = tmp_path / BOARD_DB_FILENAME
    with BoardService(db_path) as board:
        board.post_task("Task A", worker_id="w1")
        board.claim_task("t1", worker_id="w1")
        board.post_note("Progress update", worker_id="w1", task_id="t1")
        board.complete_task("t1", worker_id="w1", summary="ok")

        metrics = board.collaboration_metrics(trunk_syncs=2, trunk_publishes=3, merge_conflicts=1)
        assert isinstance(metrics, CollaborationMetrics)
        assert metrics.board_posts == 1
        assert metrics.board_claims == 1
        assert metrics.board_dones == 1
        assert metrics.board_notes == 1
        assert metrics.trunk_syncs == 2
        assert metrics.trunk_publishes == 3
        assert metrics.merge_conflicts == 1

        with pytest.raises(TypeError):
            board.collaboration_metrics(conflict_resolution_turns=1)  # type: ignore[call-arg]

    reloaded = load_collaboration_metrics(db_path, trunk_syncs=2, trunk_publishes=3, merge_conflicts=1)
    assert isinstance(reloaded, CollaborationMetrics)
    assert reloaded.board_posts == 1
    assert reloaded.board_claims == 1
    assert reloaded.board_dones == 1
    assert reloaded.board_notes == 1
    assert reloaded.trunk_syncs == 2
    assert reloaded.trunk_publishes == 3
    assert reloaded.merge_conflicts == 1

    with pytest.raises(TypeError):
        load_collaboration_metrics(db_path, conflict_resolution_turns=1)  # type: ignore[call-arg]
