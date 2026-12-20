"""Tests for Wave 1 runner/board tasks W1-4 and W1-5.

- W1-4: Raise default `board note` character limit from 800 to 1200 and sync
  C11/Python help text `(max 1200 chars)`.
- W1-5: Clarify isolated per-worker workspace copy in `_build_worker_initial_prompt()`
  identically across Git and PF arms without modifying `build_worker1_kickoff_prompt()`.
"""

from __future__ import annotations

import json
import os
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
)
from pf_runner.contracts import BOARD_DB_FILENAME, DEFAULT_BOARD_NOTE_MAX_CHARS
from pf_runner.git_runtime import build_git_workspace_prompt
from pf_runner.orchestrator import _build_worker_initial_prompt
from pf_runner.pf_runtime import build_pf_workspace_prompt

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
BOARD_BIN = NATIVE_DIR / "build" / "board"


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
    return subprocess.run(
        [str(board_bin), *argv],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _make_fake_spec(tmp_path: Path, *, workdir: str = "/app") -> Any:
    return SimpleNamespace(
        slug="synthetic-w1",
        task_dir=tmp_path / "fake-task",
        instruction_text="Implement the synthetic benchmark deliverable.",
        workdir=workdir,
        artifacts=(),
    )


def test_board_note_limit_1200_accepts_1200_and_rejects_1201_python_and_c11(tmp_path: Path) -> None:
    assert DEFAULT_BOARD_NOTE_MAX_CHARS == 1200

    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = tmp_path / "board.sock"

    with BoardService(db_path) as board:
        assert board.max_note_chars == 1200

        # Python CLI: 1200 chars accepted, 1201 chars rejected.
        py_ok = dispatch_board_cli(board, ["note", "a" * 1200, "--json"], worker_id="w1")
        assert py_ok.exit_code == 0
        assert len(json.loads(py_ok.stdout)["note"]["body"]) == 1200

        py_over = dispatch_board_cli(board, ["note", "b" * 1201, "--json"], worker_id="w1")
        assert py_over.exit_code == 1
        py_err = json.loads(py_over.stdout)
        assert py_err["error_code"] == "note_too_long"
        assert py_err["max_chars"] == 1200
        assert py_err["actual_chars"] == 1201

        # Python help text shows `(max 1200 chars)` in both top-level and `note` subcommand.
        py_top_help = dispatch_board_cli(board, ["--help"])
        assert py_top_help.exit_code == 0
        assert "(max 1200 chars)" in py_top_help.stdout
        assert "800" not in py_top_help.stdout

        py_note_help = dispatch_board_cli(board, ["note", "--help"])
        assert py_note_help.exit_code == 0
        assert "(max 1200 chars)" in py_note_help.stdout
        assert "800" not in py_note_help.stdout

        # C11 binary over real UDS RPC: 1200 chars accepted, 1201 chars rejected.
        with BoardRpcServer(board, sock_path):
            c11_ok = _run_c11_board(sock_path, ["note", "c" * 1200, "--json"], worker_id="w2")
            assert c11_ok.returncode == 0
            assert len(json.loads(c11_ok.stdout)["note"]["body"]) == 1200

            c11_over = _run_c11_board(sock_path, ["note", "d" * 1201, "--json"], worker_id="w2")
            assert c11_over.returncode == 1
            c11_err = json.loads(c11_over.stdout)
            assert c11_err["error_code"] == "note_too_long"
            assert c11_err["max_chars"] == 1200
            assert c11_err["actual_chars"] == 1201

    # C11 help text shows `(max 1200 chars)` in both top-level and `note` subcommand.
    c11_top_help = _run_c11_board(None, ["--help"])
    assert c11_top_help.returncode == 0
    assert "(max 1200 chars)" in c11_top_help.stdout
    assert "800" not in c11_top_help.stdout

    c11_note_help = _run_c11_board(None, ["note", "--help"])
    assert c11_note_help.returncode == 0
    assert "(max 1200 chars)" in c11_note_help.stdout
    assert "800" not in c11_note_help.stdout


def test_initial_prompts_include_symmetric_isolated_workspace_copy_sentence(tmp_path: Path) -> None:
    git_ws = build_git_workspace_prompt()
    pf_ws = build_pf_workspace_prompt()

    # Worker 1 kickoff helper remains untouched (strictly 2 sentences).
    k1 = build_worker1_kickoff_prompt(workers_count=3)
    assert len([s.strip() for s in k1.split(".") if s.strip()]) == 2
    assert "isolated container" not in k1

    for workdir in ("/app", "/workspace"):
        spec = _make_fake_spec(tmp_path, workdir=workdir)
        expected_sentence = (
            f"Each worker runs in an isolated container with its own workspace copy of {workdir}; "
            "local edits to any file remain private to that worker until synchronized via trunk."
        )
        for worker_index in (1, 2):
            for barrier_timed_out in (False, True):
                if worker_index == 1 and barrier_timed_out:
                    continue
                git_prompt = _build_worker_initial_prompt(
                    spec,
                    worker_index=worker_index,
                    workers_count=3,
                    workspace_prompt=git_ws,
                    barrier_timed_out=barrier_timed_out,
                )
                pf_prompt = _build_worker_initial_prompt(
                    spec,
                    worker_index=worker_index,
                    workers_count=3,
                    workspace_prompt=pf_ws,
                    barrier_timed_out=barrier_timed_out,
                )

                git_prefix = git_prompt.split("## Workspace synchronization")[0]
                pf_prefix = pf_prompt.split("## Workspace synchronization")[0]
                assert git_prefix == pf_prefix

                deliverables_section = git_prefix.split("## Expected Deliverables\n", 1)[1].split(
                    "\n\n## Multi-Worker Coordination",
                    1,
                )[0]
                assert expected_sentence in deliverables_section
                assert expected_sentence in git_prompt
                assert expected_sentence in pf_prompt
