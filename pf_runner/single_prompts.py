"""Symmetric neutral prompt builders for single-agent (`single`) and Track B post-fork runs.

Delegates N=1 task and Level 1 workspace references to `pf_runner.level1_prompts`
so all 4 experimental groups share a single unified source of truth while N=1
preserves direct active-workspace delivery with ZERO board/multiplayer ceremony:
- Byte-for-byte identical single-agent task prompt across Git and PF arms.
- Neutral, equal-depth Level 1 English tool references with zero board/`[INTEGRATION]`/
  `[shared]`/multi-worker copy, zero countdown/time-pressure framing, and zero forced
  `git commit` or `pf publish`.
- Reusable `[Original Task Requirements]` and `[Session Continuation Handoff]` header
  constants shared with Tier-2 compaction pinning and Track B fork resume.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from pf_runner.contracts import Arm
from pf_runner.host_loop import SYSTEM
from pf_runner.level1_prompts import (
    FORK_CONTINUATION_HEADER,
    ORIGINAL_TASK_HEADER,
    build_level1_system_prompt,
    build_level1_workspace_reference,
    build_persistent_task_context,
    build_pinned_step_context,
    build_single_step_prompt,
    build_single_task_prompt,
    coerce_arm,
)

if TYPE_CHECKING:
    from pf_core.checkpoints import Features
    from pf_plugins.harbor.spec import HarborTaskSpec

_ORIGINAL_TASK_HEADER = ORIGINAL_TASK_HEADER
_FORK_CONTINUATION_HEADER = FORK_CONTINUATION_HEADER


def _coerce_arm(arm: Arm | str) -> Arm:
    return coerce_arm(arm)


def build_single_agent_task_prompt(
    spec: HarborTaskSpec | Any,
    *,
    step_index: int | None = None,
    step_name: str | None = None,
    instruction_text: str | None = None,
) -> str:
    """Build the single-agent task prompt (byte-for-byte identical for Git and PF arms)."""
    return build_single_task_prompt(
        spec,
        step_index=step_index,
        step_name=step_name,
        instruction_text=instruction_text,
    )


def build_single_agent_step_prompt(
    *,
    slug: str,
    workdir: str,
    deliverables_block: str,
    step_index: int,
    step_name: str = "",
    instruction_text: str = "",
    workdir_updated: bool = False,
) -> str:
    """Build the N=1 continuation prompt for Multi-step-SWE step k >= 2 (byte-for-byte identical across arms)."""
    return build_single_step_prompt(
        slug=slug,
        workdir=workdir,
        deliverables_block=deliverables_block,
        step_index=step_index,
        step_name=step_name,
        instruction_text=instruction_text,
        workdir_updated=workdir_updated,
    )


def build_single_agent_pinned_context(
    step_prompt: str,
    *,
    prior_steps: Sequence[tuple[int, str]] = (),
) -> str:
    """Pin ONLY the active step prompt plus already-disclosed prior step titles for Tier-2 compaction."""
    return build_pinned_step_context(step_prompt, prior_steps=prior_steps)


def build_single_agent_persistent_context(
    spec: HarborTaskSpec | Any,
    *,
    step_index: int | None = None,
    step_name: str | None = None,
    instruction_text: str | None = None,
    prior_steps: Sequence[tuple[int, str]] = (),
) -> str:
    """Build the N=1 persistent `[Original Task Requirements]` block from structured revealed inputs."""
    return build_persistent_task_context(
        spec,
        workers_count=1,
        step_index=step_index,
        step_name=step_name,
        instruction_text=instruction_text,
        prior_steps=prior_steps,
    )


def build_single_agent_workspace_prompt(
    arm: Arm | str,
    *,
    checkpoint_features: Features | None = None,
) -> str:
    """Build the symmetric N=1 Level 1 English workspace tool reference for Git or PF."""
    return build_level1_workspace_reference(arm, workers_count=1, checkpoint_features=checkpoint_features)


def build_single_agent_system_prompt(
    arm: Arm | str, *, base_system: str = SYSTEM, checkpoint_features: Features | None = None
) -> str:
    """Build the symmetric N=1 system prompt (`SYSTEM` + Level 1 Tool Reference) for Git or PF."""
    return build_level1_system_prompt(
        arm, workers_count=1, base_system=base_system, checkpoint_features=checkpoint_features
    )


def build_post_fork_system_prompt(
    arm: Arm | str,
    *,
    base_system: str = SYSTEM,
    checkpoint_features: Features | None = None,
) -> str:
    """Build a symmetric single-agent post-fork system prompt reusing the Level 1 N=1 tool reference."""
    resolved_arm = coerce_arm(arm)
    ws_section = build_single_agent_workspace_prompt(resolved_arm, checkpoint_features=checkpoint_features)
    if resolved_arm == Arm.PF:
        fork_sentence = (
            "- Prior workspace history and command lineage were recorded in the background and can be "
            "inspected on demand via `pf status`, `pf log`, `pf show`, `pf check`, or `pf impact`."
        )
    else:
        fork_sentence = (
            "- A standard Git repository is ready (`HEAD` pointing to the initial seed) and current "
            "changes can be inspected on demand via `git status -sb`, `git diff`, `git log`, or `git show`."
        )
    return f"{base_system.rstrip()}\n\n{ws_section}\n{fork_sentence}"


def build_fork_continuation_handoff() -> str:
    """Return the concise, arm-neutral `[Session Continuation Handoff]` block for Track B resume."""
    return (
        f"{FORK_CONTINUATION_HEADER}\n"
        "You are resuming an in-progress single-agent task whose conversation context was compacted "
        "while the workspace preserves prior edits and files. "
        "Combine the original task requirements, the handoff summary, and the objective workspace "
        "snapshot below to avoid redoing completed work, and finish the remaining implementation "
        "and verification."
    )
