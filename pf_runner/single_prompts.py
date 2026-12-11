"""Symmetric neutral prompt builders for single-agent (`single`) and Track B post-fork runs.

Guarantees strict arm symmetry between Git and ProvenanceFS (`pf`) arms:
- Byte-for-byte identical single-agent task prompt across arms.
- Neutral, concise system prompts with zero board/`[INTEGRATION]`/multi-worker copy,
  zero countdown/time-pressure framing, zero forced `git commit` or `pf publish`,
  and tightly matched character length (< 80 chars difference between Git and PF).
- Reusable `[Original Task Requirements]` and `[Session Continuation Handoff]` header
  constants shared with Tier-2 compaction pinning and Track B fork resume.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pf_runner.contracts import Arm
from pf_runner.host_loop import SYSTEM

if TYPE_CHECKING:
    from pf_plugins.harbor.spec import HarborTaskSpec

ORIGINAL_TASK_HEADER = "[Original Task Requirements]"
FORK_CONTINUATION_HEADER = "[Session Continuation Handoff]"

_ORIGINAL_TASK_HEADER = ORIGINAL_TASK_HEADER
_FORK_CONTINUATION_HEADER = FORK_CONTINUATION_HEADER


def _coerce_arm(arm: Arm | str) -> Arm:
    if isinstance(arm, Arm):
        return arm
    if isinstance(arm, str):
        cleaned = arm.strip().lower()
        try:
            return Arm(cleaned)
        except ValueError as exc:
            raise ValueError(f"Unsupported arm {arm!r}; expected 'git' or 'pf'") from exc
    raise ValueError(f"Unsupported arm type {type(arm).__name__}: {arm!r}")


def build_single_agent_task_prompt(spec: HarborTaskSpec | Any) -> str:
    """Build the single-agent task prompt (byte-for-byte identical for Git and PF arms)."""
    slug = str(getattr(spec, "slug", "") or "task").strip()
    workdir = str(getattr(spec, "workdir", "") or "/app").strip()
    instruction = str(getattr(spec, "instruction_text", "") or "").strip()

    raw_artifacts = getattr(spec, "artifacts", None) or ()
    artifact_sources: list[str] = []
    for item in raw_artifacts:
        src = getattr(item, "source", None)
        if isinstance(src, str) and src.strip():
            artifact_sources.append(src.strip())
        elif isinstance(item, str) and item.strip():
            artifact_sources.append(item.strip())

    deliverables_block = ", ".join(artifact_sources) if artifact_sources else workdir

    sections = [f"# Task: {slug}"]
    if instruction:
        sections.append(instruction)
    sections.append(
        "## Expected Deliverables\n"
        f"Deliverables are verified directly from the active workspace upon completion: `{deliverables_block}` "
        f"(container workspace root: `{workdir}`). "
        f"Keep persistent source code, helper scripts, and required outputs inside `{workdir}` (NOT `/tmp`), "
        f"as paths outside `{workdir}` are not persisted if the container is recreated on resume; "
        "put high-frequency temporary test or soak scratch directories under `/tmp`."
    )
    return "\n\n".join(sections) + "\n"


def build_single_agent_workspace_prompt(arm: Arm | str) -> str:
    """Build the strictly symmetric single-agent workspace tool reference for Git or PF."""
    resolved_arm = _coerce_arm(arm)
    if resolved_arm == Arm.GIT:
        return (
            "Workspace tools (Git):\n"
            "- A standard local Git repository is initialized in this workspace (`HEAD` is the initial seed).\n"
            "- Inspect history and changes: `git status -s`, `git diff`, `git log`, `git show <ref>:<path>`.\n"
            "- Rollback and local work: `git restore <paths>` reverts edits to `HEAD`; remove untracked temp files with `rm`.\n"
            "- Verification: run tests and builds directly in the workspace via `bash` as needed.\n"
            "- Optional local checkpoints: `git add <paths> && git commit -m \"<msg>\"` can record local milestones, "
            "but commits are NOT required and there is no remote push/pull—editing workspace files directly delivers results."
        )
    return (
        "Workspace tools (PF):\n"
        "- ProvenanceFS is mounted at this workspace with the initial seed as baseline.\n"
        "- Inspect history and lineage: `pf status` (`--all` for full/silent discards), `pf diff`, "
        "`pf log [path[@vN]]`, `pf show <path@vN|dN|aN>`, `pf check`, `pf impact`.\n"
        "- Rollback and verification: `pf discard [paths...] [-m \"<lesson>\"]` (`-m` records failed attempt lessons; "
        "use `rm` for temp files), `pf run --check -- <cmd>`, `pf run --at-base -- <cmd>`.\n"
        "- Optional local checkpoints: `pf publish [paths...] -m \"<msg>\"` can snapshot a new local baseline, "
        "but publishing is NOT required—editing workspace files directly delivers results."
    )


def build_single_agent_system_prompt(arm: Arm | str, *, base_system: str = SYSTEM) -> str:
    """Build a strictly symmetric neutral single-agent system prompt for Git or PF."""
    ws_section = build_single_agent_workspace_prompt(arm)
    return f"{base_system.rstrip()}\n\n{ws_section}"


def build_post_fork_system_prompt(arm: Arm | str, *, base_system: str = SYSTEM) -> str:
    """Build a symmetric single-agent post-fork system prompt reusing the single-agent tool section."""
    resolved_arm = _coerce_arm(arm)
    ws_section = build_single_agent_workspace_prompt(resolved_arm)
    if resolved_arm == Arm.PF:
        fork_sentence = (
            "- Prior workspace history and command lineage were recorded in the background and can be "
            "inspected on demand via `pf status`, `pf log`, `pf show`, `pf check`, or `pf impact`."
        )
    else:
        fork_sentence = (
            "- A standard Git repository is ready (`HEAD` pointing to the initial seed) and current "
            "changes can be inspected on demand via `git status -s`, `git diff`, `git log`, or `git show`."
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
