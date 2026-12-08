"""Unit tests for TB4-R2-3.2-005 Issue 2 & Issue 3 prompt fixes:
- Issue 2: Concise, arm-symmetric idle-wait / no-`sleep`-polling guidance in shared worker prompts
  and `board done` help, with ZERO sleep-detection heuristics in `pf_runner/board.py`.
- Issue 3: Concise `pf status` vs `--all` (trunk/noted default vs full/silent discards) explanation
  in `build_pf_workspace_prompt()` preserving strict dual-arm symmetry (< 60 chars).
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pf_runner.board import (
    BoardService,
    _format_active_offboard_peers_warning,
    build_worker1_kickoff_prompt,
    dispatch_board_cli,
)
from pf_runner.git_runtime import build_git_workspace_prompt
from pf_runner.orchestrator import (
    _build_midrun_idle_wake_prompt,
    _build_worker_initial_prompt,
)
from pf_runner.pf_runtime import build_pf_workspace_prompt


def _dummy_spec(tmp_path: Path) -> Any:
    return SimpleNamespace(
        slug="dummy-task",
        task_dir=tmp_path,
        instruction_text="Implement solver and write /app/out.txt.",
        workdir="/app",
        artifacts=(),
    )


def test_shared_worker_prompts_include_symmetric_idle_no_sleep_guidance(tmp_path: Path) -> None:
    spec = _dummy_spec(tmp_path)
    git_ws = build_git_workspace_prompt()
    pf_ws = build_pf_workspace_prompt()

    # Worker 1 kickoff helper stays strictly 2 sentences.
    k1 = build_worker1_kickoff_prompt(workers_count=3)
    assert len([s.strip() for s in k1.split(".") if s.strip()]) == 2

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

            # Shared coordination prefix is byte-for-byte identical across Git and PF arms.
            git_prefix = git_prompt.split("## Workspace synchronization")[0]
            pf_prefix = pf_prompt.split("## Workspace synchronization")[0]
            assert git_prefix == pf_prefix

            # Concise idle-wait / no-sleep-polling guidance is present in the shared prefix.
            assert "reply briefly with no tool calls to wait idle" in git_prefix
            assert "wakes you automatically" in git_prefix
            assert "`sleep` polling loops" in git_prefix
            assert "active off-board work" in git_prefix
            assert not re.search(r"\b(countdown|seconds? left|minutes? left|steps? left|turns? left)\b", git_prefix, re.I)

    # Mid-run idle wake prompt reinforces avoiding `sleep` polling loops.
    wake = _build_midrun_idle_wake_prompt("summary: 2 total")
    assert "reply briefly with no tool calls" in wake
    assert "`sleep` polling loops" in wake


def test_board_done_peer_in_progress_help_avoids_sleep_polling(tmp_path: Path) -> None:
    with BoardService(tmp_path / "board.sqlite3") as board:
        t1, _ = board.post_task("Task 1", worker_id="w1")
        t2, _ = board.post_task("Task 2", worker_id="w1")
        board.claim_task(t1.id, worker_id="w1")
        board.claim_task(t2.id, worker_id="w2")

        done_resp = dispatch_board_cli(board, ["done", t1.id, "-m", "t1 done"], worker_id="w1")
        assert done_resp.exit_code == 0
        assert "otherwise reply briefly with no tool calls to wait idle." in done_resp.stdout
        assert "Avoid `sleep` polling loops" in done_resp.stdout
        assert "wakes you automatically" in done_resp.stdout


def test_pf_workspace_prompt_explains_status_vs_all_and_preserves_symmetry() -> None:
    pf_prompt = build_pf_workspace_prompt()
    git_prompt = build_git_workspace_prompt()

    # Clearly distinguishes default `pf status` (trunk/noted) from `--all` (full/silent discards).
    assert "`pf status`" in pf_prompt
    assert "trunk/noted" in pf_prompt
    assert "`--all`" in pf_prompt
    assert "full" in pf_prompt
    assert "silent discards" in pf_prompt

    # Strict dual-arm structural & length symmetry.
    assert len(pf_prompt.splitlines()) == len(git_prompt.splitlines()) == 4
    assert pf_prompt.count("\n- ") == git_prompt.count("\n- ") == 3
    assert abs(len(pf_prompt) - len(git_prompt)) < 60

    # No coercive or task-specific wording.
    lowered = pf_prompt.lower()
    for forbidden in ("must", "always", "required", "every publish", "every edit", "unlike", "scrolls off"):
        assert forbidden not in lowered


def test_board_has_zero_sleep_detection_heuristics() -> None:
    # `_format_active_offboard_peers_warning` stays purely objective with zero sleep-filtering heuristics.
    src = inspect.getsource(_format_active_offboard_peers_warning)
    assert "sleep" not in src.lower()

    warn = _format_active_offboard_peers_warning(
        [
            {"worker_id": "w2", "in_flight_tool": "bash", "in_flight_sec": 35.0, "command": "sleep 30"},
            {"worker_id": "w3", "last_tool_ago_sec": 12.0},
        ]
    )
    assert warn == (
        "warning: active off-board peer(s): "
        "w2 (in-flight bash 35s, no claimed task), "
        "w3 (last tool 12s ago, no claimed task)"
    )
    assert _format_active_offboard_peers_warning([]) is None
