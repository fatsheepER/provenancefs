"""Unit tests for R6 PF-arm `pf note` workspace prompt ergonomics and dual-arm symmetry."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pf_runner.git_runtime import build_git_workspace_prompt
from pf_runner.orchestrator import _build_worker_initial_prompt
from pf_runner.pf_runtime import build_pf_workspace_prompt


def _dummy_spec(tmp_path: Path) -> Any:
    return SimpleNamespace(
        slug="dummy-task",
        task_dir=tmp_path,
        instruction_text="Implement solver and write /app/out.txt.",
        workdir="/app",
        artifacts=(),
    )


def test_pf_workspace_prompt_explains_pf_note_value_without_coercion() -> None:
    pf_prompt = build_pf_workspace_prompt()
    lines = pf_prompt.splitlines()
    assert len(lines) == 4
    note_bullet = lines[-1]

    # Exact canonical syntax & unique auto-push value vs scrolling `board note`.
    assert 'pf note <path> "<caveat>"' in note_bullet
    assert "invariants/contracts/gotchas" in note_bullet
    assert "board note" in note_bullet
    assert "scrolls off" in note_bullet
    assert "auto-pushes it inline" in note_bullet
    assert "peer read/edit" in note_bullet

    # Explicitly optional — never mandate `pf note` on every edit/publish.
    assert note_bullet.startswith("- Optional:")
    lowered = note_bullet.lower()
    for coercive in ("must", "always", "required", "every publish", "every edit"):
        assert coercive not in lowered


def test_pf_workspace_prompt_preserves_commands_and_dual_arm_symmetry() -> None:
    pf_prompt = build_pf_workspace_prompt()
    git_prompt = build_git_workspace_prompt()

    for expected in (
        "pf status",
        'pf publish [paths...] -m "<msg>"',
        "pf sync",
        'pf discard [paths...] -m "<lesson>"',
        "pf log [path[@vN]]",
        "pf show <path@vN|dN|aN>",
        "pf diff",
        "pf impact",
        "pf check",
        "pf run",
        "pf run --at-base",
        "[INTEGRATION]",
        "never paste file contents into `board note`",
    ):
        assert expected in pf_prompt

    assert "pf log <path>[@vN]" not in pf_prompt
    assert "git push" not in pf_prompt
    assert pf_prompt.count("\n- ") == git_prompt.count("\n- ") == 3
    assert abs(len(pf_prompt) - len(git_prompt)) < 120


def test_initial_worker_prompts_keep_shared_prefix_symmetric_and_complement_board_note(tmp_path: Path) -> None:
    spec = _dummy_spec(tmp_path)
    git_ws = build_git_workspace_prompt()
    pf_ws = build_pf_workspace_prompt()

    for worker_index in (1, 2):
        git_full = _build_worker_initial_prompt(
            spec,
            worker_index=worker_index,
            workers_count=3,
            workspace_prompt=git_ws,
        )
        pf_full = _build_worker_initial_prompt(
            spec,
            worker_index=worker_index,
            workers_count=3,
            workspace_prompt=pf_ws,
        )
        assert git_full.split("## Workspace synchronization")[0] == pf_full.split("## Workspace synchronization")[0]
        assert 'board note "<short broadcast>"' in pf_full
        assert 'pf note <path> "<caveat>"' in pf_full
