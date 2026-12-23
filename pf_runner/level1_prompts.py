"""Unified Level 1 English tool references and 4-group prompt builders (TB4-R3).

Single source of truth for the symmetric 4-group experimental matrix:
- N=1 Git (`mode="single"`, `arm="git"`)
- N=1 PF  (`mode="single"`, `arm="pf"`)
- N=3 Git (`mode="free-collab"`, `arm="git"`)
- N=3 PF  (`mode="free-collab"`, `arm="pf"`)

Design guarantees (NOTE-527, TB4-R3-1.2, VISION.md, AGENTS.md):
1. Physical separation of shared collaboration/delivery boundary from arm-specific
   Level 1 tool reference: for a given member count `N`, the task prompt and
   collaboration/delivery boundary are byte-for-byte identical between Git and PF.
2. Unified task objective framing across all 4 groups, while N=1 preserves direct
   active-workspace delivery with ZERO board, peer, trunk, or multiplayer ceremony.
3. Equal-depth Level 1 English tool teaching describing real container-verified
   capabilities, syntax, and boundaries — ZERO task-specific leakage, ZERO legacy
   claim-board or `[INTEGRATION]` copy, ZERO frozen `[shared]` promotion, and ZERO
   prescriptive usage/frequency/read-avoidance/token-saving strategy advice.
4. System-level tool reference placement (`SYSTEM + Level 1 Tool Reference`) plus
   pinned `[Original Task Requirements]` so both survive Tier-2 compaction verbatim.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pf_core.checkpoints import Features
from pf_runner.contracts import DEFAULT_BOARD_NOTE_MAX_CHARS, Arm
from pf_runner.host_loop import SYSTEM

TEAM_DELIVERY_VERSION = "team-updates.v1"
TEAM_DELIVERY_GUIDE = (
    "Working peers receive new team notes and trunk versions on their next turn, in order and in bounded batches. "
    "Updates do not interrupt tools or wake ready peers. Use board status for team history. "
    "A publication does not update your private workspace."
)

LEVEL1_PROMPT_VERSION = "tb4-r3-level1.v2"
ORIGINAL_TASK_HEADER = "[Original Task Requirements]"
FORK_CONTINUATION_HEADER = "[Session Continuation Handoff]"


def coerce_arm(arm: Arm | str) -> Arm:
    """Coerce an `Arm` enum or arm string (`git` / `pf`) cleanly."""
    if isinstance(arm, Arm):
        return arm
    if isinstance(arm, str):
        cleaned = arm.strip().lower()
        try:
            return Arm(cleaned)
        except ValueError as exc:
            raise ValueError(f"Unsupported arm {arm!r}; expected 'git' or 'pf'") from exc
    raise ValueError(f"Unsupported arm type {type(arm).__name__}: {arm!r}")


def _extract_spec_fields(spec: Any) -> tuple[str, str, str, str]:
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
    return slug, workdir, instruction, deliverables_block


def _peer_count_phrase(workers_count: int) -> str:
    if workers_count == 3:
        return "three peers"
    if workers_count == 2:
        return "two peers"
    return f"{workers_count} peers"


# ---------------------------------------------------------------------------
# 1. Shared collaboration & delivery boundaries (byte-identical across arms)
# ---------------------------------------------------------------------------


def build_shared_collaboration_boundary(
    *,
    workdir: str = "/app",
    workers_count: int = 3,
    max_note_chars: int = DEFAULT_BOARD_NOTE_MAX_CHARS,
) -> str:
    """Return the arm-identical collaboration/delivery boundary for N=1 or N>1 free-collab."""
    clean_workdir = (workdir or "/app").strip() or "/app"
    if workers_count <= 1:
        return (
            f"Work independently in `{clean_workdir}`. Keep deliverables there. "
            "Evaluation uses your active workspace directly. Local checkpoints are optional."
        )

    peers_phrase = _peer_count_phrase(int(workers_count))
    return (
        f"You are one of {peers_phrase}. Each has a private workspace at `{clean_workdir}`. "
        "Deliver one shared trunk. You may divide work, overlap, review, or wait. "
        "Keep deliverables in the workspace. Team messages carry text only.\n\n"
        "- `board status` shows members, full notes, key events, and review state.\n"
        f'- `board note "<message>"` (or `board note -m "<message>"`) broadcasts a short text message '
        f"(<= {max_note_chars} chars after trimming outer whitespace; same limit for `-m`).\n"
        '- `board wait [-m "<reason>"]` is a non-blocking state-transition command that returns immediately: '
        "if unread events exist, it returns them and keeps you `working`; otherwise it switches you to `waiting` "
        "and the host pauses your session until a new relevant event arrives (do not wrap with `timeout` or "
        "write `sleep` polling loops). Waiting does not declare readiness.\n"
        '- `board ready [-m "<summary>"]` declares your intended changes published or set aside. '
        "Only you can declare yourself ready.\n"
        '- `board wake <worker|all> -m "<reason>"` requests help or rework and revokes the current review.\n'
        "- Once all available peers are ready and writes have settled, one reviewer receives an epoch "
        "and a read-only snapshot path in a separate review input. Review that snapshot as you see fit. "
        '`board finalize --epoch <N> [-m "<summary>"]` confirms that exact snapshot. '
        "A new publication, membership change or step invalidates the previous epoch."
    )


# ---------------------------------------------------------------------------
# 2. Symmetric Level 1 English tool references (N=1 and N=3)
# ---------------------------------------------------------------------------


def build_level1_workspace_reference(
    arm: Arm | str,
    *,
    workers_count: int = 3,
    checkpoint_features: Features | None = None,
) -> str:
    """Return the Level 1 English tool reference for Git or PF at member count `N`."""
    resolved = coerce_arm(arm)
    is_single = int(workers_count) <= 1

    if resolved == Arm.GIT:
        history = (
            "- Inspect: `git status -sb`, `git diff` (unstaged), `git diff --cached` (staged), `git ls-files`. "
            "Empty diff means no tracked changes in that scope; untracked files appear under `??` unless ignored by `.gitignore`.\n"
            "- History: `git log --oneline [-- <path>]` lists commits. `git show <ref>:<path>` reads committed file bytes "
            "(check exit status; use `git log --oneline` or `git ls-tree -r --name-only <ref>` if missing). "
            "`git rev-parse HEAD` gives the current commit ID.\n"
            "- Compare: `git diff <ref> -- [paths...]` compares tracked working files with a commit. "
            "`git diff <ref> <ref> -- [paths...]` compares commits. Add `--name-only` for paths only.\n"
        )
        snapshot = (
            "- Snapshot: `git archive <ref> | tar -x -C <tmp_dir>` extracts a committed tree into a standalone writable "
            "directory (excludes uncommitted edits). Run commands there with `(cd <tmp_dir> && <cmd>)`.\n"
        )
        bridge_boundary = (
            "- Host bridge: Git runs through a host bridge from the workspace. Container paths outside the workspace "
            "(including `git worktree add` targets under `/tmp`) and host remote paths are unavailable to host git; "
            "use `git archive <ref> | tar -x -C <tmp_dir>` for an isolated writable copy."
        )
        if is_single:
            return (
                "Workspace Tool Reference (Git)\n"
                "Your local repository starts at the task seed. Delivery uses your active workspace directly, "
                "including uncommitted files; committing or pushing is optional.\n\n"
                f"{history}"
                '- Record: `git add <paths>` stages files. `git commit -m "<message>"` records the index. '
                "`.gitignore` filters untracked paths.\n"
                "- Restore: `git restore <paths>` restores working files from the index. "
                "`git restore --source=HEAD <paths>` restores from HEAD. Neither changes the index.\n"
                "- Stash: `git stash` sets aside tracked edits (`-u` includes untracked files); `git stash pop` reapplies them. "
                "Remove untracked temporary files with `rm`.\n"
                f"{snapshot}"
                f"{bridge_boundary}"
            )
        return (
            "Workspace Tool Reference (Git)\n"
            "Your worktree is on `worker/<id>`, tracking `origin/main` (the sole shared trunk; "
            "`origin` does not host peers' private branches). Local commits stay private until pushed.\n\n"
            f"{history}"
            '- Record: `git add <paths>` stages files. `git commit -m "<message>"` records the index. '
            "`.gitignore` filters untracked paths.\n"
            "- Restore: `git restore <paths>` restores working files from the index. "
            "`git restore --source=HEAD <paths>` restores from HEAD. Neither changes the index.\n"
            "- Stash: `git stash` sets aside tracked edits (`-u` includes untracked files); `git stash pop` reapplies them "
            "(linked worktrees share `git stash list`; specify `stash@{n}` if needed). "
            "Remove untracked temporary files with `rm`.\n"
            f"{snapshot}"
            "- Share: `git fetch origin` updates remote refs. `git pull` merges trunk (`git merge` also merges "
            "a fetched ref). `git pull --rebase --autostash` replays commits and reapplies tracked edits. "
            "`git push` publishes to `main` (if rejected as non-fast-forward, fetch and integrate before retrying).\n"
            "- Conflicts: resolve the files (or `git checkout --ours/--theirs <paths>`), stage them, "
            "then run `git commit` for a merge or `git rebase --continue` for a rebase. "
            "Use `git merge --abort` or `git rebase --abort` to cancel.\n"
            f"{bridge_boundary}"
        )

    # ProvenanceFS (PF) arm
    features = checkpoint_features or Features.from_env()
    trees = "- Trees: PUB = N or pub:N. "
    if features.manual:
        trees += "`pf checkpoint [-m TEXT]` privately saves tracked files/drafts (`cp:N`, cat/diff only). "
    if features.read or features.manual:
        trees += "`pf checkpoints` lists visible refs (`total: 0` if none). "
        if features.read:
            if is_single:
                trees += "`cp:prev` names the prior delivery (`no_previous_delivery` if none). "
            else:
                trees += "`cp:tN` is a team delivery; `cp:prev` names the prior delivery (`no_previous_delivery` if none). "
        trees += (
            "REF = PUB or checkpoint: `pf cat --at REF PATH`, "
            "`pf diff --from REF --to REF|current [paths...] [--name-only]` (`current` includes drafts)."
        )
    else:
        trees += "`pf cat --at PUB PATH`, `pf diff --from PUB --to PUB [paths...] [--name-only]`."
    inspect = (
        "- Inspect: `pf status [--all]`, `pf diff [paths...]`, `pf diff path@vA path@vB`. "
        "Bounded summaries (`--all`/`--json`/`--toon` expand).\n"
        "- History: `pf log [path] [--dead-ends]`, `pf show <path@vN|dN|aN>`, "
        "`pf cat <path@vN>` (raw bytes, errors on stderr; check exit status).\n"
        f"{trees}\n"
    )
    dependencies = (
        "- Dependencies: `pf impact [paths...]` and `pf check [paths...]` (`--all` expands) report effects "
        "and coverage (`verified_clean`/`stale`/`failed`/`unverified`/`unknown`/`partial`). "
        "Stale means an upstream input changed; it does not imply failure or block publication. "
        "Missing evidence leaves coverage `unknown`; empty stale is not verified.\n"
    )
    verification = (
        "- Verification: `pf run --check -- <cmd>` tracks a custom check. "
        "Isolated runs use an ephemeral writable copy (drafts/results unchanged): "
        "`pf run --at-base -- <cmd>` (baseline), `pf run --at PUB -- <cmd>` (publication)"
    )
    if features.execute and features.read:
        verification += ", `pf run --at cp:prev -- <cmd>` (confirmed deliveries only)"
    verification += ".\n"
    policy_line = "- Policy: root `pf.toml` configures `[scratch] ignore`, `[derived] include`, and `[tests] include`."
    if is_single:
        return (
            "Workspace Tool Reference (PF)\n"
            "ProvenanceFS starts at the task seed. Delivery uses your active workspace directly, "
            "including unpublished drafts; publishing is optional. "
            "Published versions use `path@vN`; local drafts use `path@~N`.\n\n"
            f"{inspect}"
            '- Record: `pf publish [paths...] -m "<message>"` saves a local version.\n'
            "- Restore: `pf discard [paths...]` reverts drafts to baseline and records `dN` "
            '(`-m "<lesson>"` adds context). Remove temporary files with `rm`.\n'
            f"{dependencies}"
            f"{verification}"
            f"{policy_line}"
        )
    return (
        "Workspace Tool Reference (PF)\n"
        "Your private view is mounted on ProvenanceFS with a session baseline and a shared trunk. "
        "Edits stay local until published. PF tracks files, commands and supported tests. "
        "Trunk versions use `path@vN`; private drafts use `path@~N`. "
        "In-flight reminders show metadata about unpublished peer work, never draft contents. "
        "They do not reserve files.\n\n"
        f"{inspect}"
        '- Record: `pf publish [paths...] -m "<message>"` merges drafts into trunk. '
        "`pf sync` integrates trunk updates while preserving nonconflicting drafts.\n"
        '- File notes: `pf note <path> "<text>"` attaches a note to the current file version. '
        "Notes can explain non-obvious design constraints, cross-file invariants, or intentional breaking changes. "
        '`pf publish -m "<message>" --note <path> "<text>"` adds a note for a changed file alongside the publication message. '
        "Draft notes stay private until that version is published. PF automatically shows each peer the note once "
        "when they next read or edit that path.\n"
        "- Restore: `pf discard [paths...]` reverts drafts to baseline and records the attempt (`dN`). "
        'An optional `-m "<lesson>"` can notify peers touching the same path. Remove temporary files with `rm`.\n'
        f"{dependencies}"
        f"{verification}"
        f"{policy_line}\n"
        "- Conflicts: edit conflict markers and retry the operation. `pf sync --theirs <paths>` adopts trunk; "
        "`pf sync --ours <paths>` keeps local output for binary/artifact conflicts (passing path arguments to "
        "`pf sync` requires `--ours` or `--theirs`). See `pf publish --help` for resolution flags."
    )


def build_level1_system_prompt(
    arm: Arm | str,
    *,
    workers_count: int = 3,
    base_system: str = SYSTEM,
    team_delivery: bool = True,
    checkpoint_features: Features | None = None,
) -> str:
    """Build the unified system prompt (`SYSTEM` + Level 1 Tool Reference) for any of the 4 groups."""
    ws_ref = build_level1_workspace_reference(arm, workers_count=workers_count, checkpoint_features=checkpoint_features)
    if team_delivery and workers_count == 3:
        ws_ref += "\n\n" + TEAM_DELIVERY_GUIDE
    return f"{base_system.rstrip()}\n\n{ws_ref}"


# ---------------------------------------------------------------------------
# 3. Unified task prompts & 4-group initial message assembly
# ---------------------------------------------------------------------------


def build_single_task_prompt(
    spec: Any,
    *,
    step_index: int | None = None,
    step_name: str | None = None,
    instruction_text: str | None = None,
) -> str:
    """Build the N=1 single-agent task prompt (byte-for-byte identical across Git and PF)."""
    slug, workdir, spec_instruction, deliverables_block = _extract_spec_fields(spec)
    boundary = build_shared_collaboration_boundary(workdir=workdir, workers_count=1)
    effective_instruction = instruction_text.strip() if instruction_text is not None else spec_instruction

    if step_index is not None:
        clean_step_name = (step_name or "").strip()
        step_suffix = f" — Step {int(step_index)}: {clean_step_name}" if clean_step_name else f" — Step {int(step_index)}"
        heading = f"# Task: {slug}{step_suffix}"
    else:
        heading = f"# Task: {slug}"

    sections = [heading]
    if effective_instruction:
        sections.append(effective_instruction)
    sections.append(
        "## Expected Deliverables\n"
        f"Deliverables are verified directly from the active workspace upon completion: `{deliverables_block}` "
        f"(container workspace root: `{workdir}`). "
        f"{boundary} "
        f"Keep persistent source code, helper scripts, and required outputs inside `{workdir}` (NOT `/tmp`), "
        f"as paths outside `{workdir}` are not persisted if the container is recreated on resume; "
        "put throwaway temporary scratch directories under `/tmp`."
    )
    return "\n\n".join(sections) + "\n"


def build_single_step_prompt(
    *,
    slug: str,
    workdir: str,
    deliverables_block: str,
    step_index: int,
    step_name: str = "",
    instruction_text: str = "",
    workdir_updated: bool = False,
) -> str:
    """Build the N=1 continuation prompt for Multi-step-SWE step k >= 2 (arm-identical, zero board copy)."""
    clean_slug = (slug or "task").strip()
    clean_workdir = (workdir or "/app").strip() or "/app"
    clean_deliverables = (deliverables_block or clean_workdir).strip() or clean_workdir
    clean_step_name = (step_name or "").strip()
    heading = f"# Task: {clean_slug} — Step {int(step_index)}" + (
        f": {clean_step_name}" if clean_step_name else ""
    )

    sections = [heading]
    clean_instr = (instruction_text or "").strip()
    if clean_instr:
        sections.append(clean_instr)

    carry_lines = [
        f"Your active workspace (`{clean_workdir}`), version history, and session context carry forward from prior steps.",
        f"Evaluation for this step uses your active workspace directly upon completion (expected deliverables: `{clean_deliverables}`).",
    ]
    if workdir_updated:
        carry_lines.append("Additional starter files for this step have been added to your workspace.")
    sections.append(" ".join(carry_lines))
    return "\n\n".join(sections) + "\n"


def build_free_collab_task_prompt(
    spec: Any,
    *,
    workers_count: int = 3,
    max_note_chars: int = DEFAULT_BOARD_NOTE_MAX_CHARS,
    step_index: int | None = None,
    step_name: str | None = None,
    instruction_text: str | None = None,
) -> str:
    """Build the N>1 free-collaboration task prompt (byte-for-byte identical across Git and PF)."""
    if int(workers_count) <= 1:
        return build_single_task_prompt(
            spec,
            step_index=step_index,
            step_name=step_name,
            instruction_text=instruction_text,
        )
    slug, workdir, spec_instruction, deliverables_block = _extract_spec_fields(spec)
    boundary = build_shared_collaboration_boundary(workdir=workdir, workers_count=workers_count, max_note_chars=max_note_chars)
    effective_instruction = instruction_text.strip() if instruction_text is not None else spec_instruction

    if step_index is not None:
        clean_step_name = (step_name or "").strip()
        step_suffix = f" — Step {int(step_index)}: {clean_step_name}" if clean_step_name else f" — Step {int(step_index)}"
        heading = f"# Task: {slug}{step_suffix}"
    else:
        heading = f"# Task: {slug}"

    sections = [heading]
    if effective_instruction:
        sections.append(effective_instruction)
    sections.append(
        "## Expected Deliverables\n"
        f"Deliverables are verified from the confirmed shared trunk upon completion: `{deliverables_block}` "
        f"(container workspace root: `{workdir}`). "
        f"Keep persistent source code, helper scripts, and required outputs inside `{workdir}` (NOT `/tmp`), "
        f"as paths outside `{workdir}` are not persisted if the container is recreated on resume; "
        "put throwaway temporary scratch directories under `/tmp`."
    )
    sections.append(f"## Peer Collaboration\n{boundary}")
    return "\n\n".join(sections) + "\n"


def build_pinned_task_context(task_prompt: str) -> str:
    """Wrap `task_prompt` with `[Original Task Requirements]` for Tier-2 compaction pinning."""
    cleaned = (task_prompt or "").strip()
    if not cleaned:
        return ""
    if cleaned.startswith(ORIGINAL_TASK_HEADER):
        return cleaned
    return f"{ORIGINAL_TASK_HEADER}\n\n{cleaned}"


def build_pinned_step_context(
    step_prompt: str,
    *,
    prior_steps: Sequence[tuple[int, str]] = (),
) -> str:
    """Pin ONLY the static active-step requirements plus already-disclosed prior step titles.

    Callers should prefer `build_persistent_task_context()` so dynamic board snapshots
    and one-shot step-transition notices can never enter the persistent block.
    """
    cleaned = (step_prompt or "").strip()
    if not cleaned:
        return ""
    body = cleaned[len(ORIGINAL_TASK_HEADER) :].strip() if cleaned.startswith(ORIGINAL_TASK_HEADER) else cleaned
    prior_labels: list[str] = []
    for idx, name in prior_steps:
        clean_name = str(name or "").strip()
        label = f"Step {int(idx)}: {clean_name}" if clean_name else f"Step {int(idx)}"
        prior_labels.append(label)
    if prior_labels:
        prior_line = "Previously disclosed steps: " + "; ".join(prior_labels) + "."
        return f"{ORIGINAL_TASK_HEADER}\n\n{prior_line}\n\n{body}"
    return f"{ORIGINAL_TASK_HEADER}\n\n{body}"


def build_persistent_task_context(
    spec: Any,
    *,
    workers_count: int = 3,
    step_index: int | None = None,
    step_name: str | None = None,
    instruction_text: str | None = None,
    prior_steps: Sequence[tuple[int, str]] = (),
) -> str:
    """Build the persistent `[Original Task Requirements]` block from structured revealed task inputs.

    Generates strictly static, arm-identical content:
    - Previously disclosed step titles (never future steps),
    - Active step/task original title, verbatim instruction text, and expected deliverables,
    - Static Level 1 peer collaboration boundary when `workers_count > 1` (direct delivery for N=1).

    Dynamic collaboration state (live board status, notes, events, active review epochs) and
    one-shot step-transition notices are intentionally excluded so they never persist across
    steps or Tier-2 compactions.
    """
    static_prompt = (
        build_single_task_prompt(
            spec,
            step_index=step_index,
            step_name=step_name,
            instruction_text=instruction_text,
        )
        if int(workers_count) <= 1
        else build_free_collab_task_prompt(
            spec,
            workers_count=workers_count,
            step_index=step_index,
            step_name=step_name,
            instruction_text=instruction_text,
        )
    )
    if step_index is not None or prior_steps:
        return build_pinned_step_context(static_prompt, prior_steps=prior_steps)
    return build_pinned_task_context(static_prompt)


def assemble_group_initial_messages(
    spec: Any,
    *,
    arm: Arm | str,
    workers_count: int,
    base_system: str = SYSTEM,
    team_delivery: bool = True,
    checkpoint_features: Features | None = None,
) -> list[dict[str, str]]:
    """Assemble the exact initial `[system, user]` messages for any of the 4 comparison groups."""
    sys_prompt = build_level1_system_prompt(
        arm,
        workers_count=workers_count,
        base_system=base_system,
        team_delivery=team_delivery,
        checkpoint_features=checkpoint_features,
    )
    user_prompt = (
        build_single_task_prompt(spec)
        if int(workers_count) <= 1
        else build_free_collab_task_prompt(spec, workers_count=workers_count)
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]


# ---------------------------------------------------------------------------
# 4. Neutral free-collaboration runtime wakeup / review / continuation prompts
# ---------------------------------------------------------------------------


def build_live_board_state_block(board_snapshot: str) -> str:
    """Format the dynamic current-collaboration-state block constructed from the live board."""
    clean = (board_snapshot or "").strip()
    if not clean:
        return ""
    return f"\n\nCurrent board status (`board status`):\n```text\n{clean}\n```"


def _format_board_status_block(board_snapshot: str) -> str:
    return build_live_board_state_block(board_snapshot)


def _format_event_summary_line(ev: Mapping[str, Any]) -> str:
    seq = ev.get("id") or ev.get("seq") or "?"
    action = str(ev.get("action") or "event")
    actor = str(ev.get("worker_id") or "system")
    detail = ev.get("detail")
    if isinstance(detail, Mapping):
        body = str(
            detail.get("body")
            or detail.get("reason")
            or detail.get("summary")
            or detail.get("message")
            or ""
        ).strip()
        if body:
            return f"- #{seq} {action} ({actor}): {body}"
    trunk = str(ev.get("trunk_version") or "").strip()
    if trunk:
        return f"- #{seq} {action} ({actor}, trunk {trunk})"
    return f"- #{seq} {action} ({actor})"


def build_free_collab_wakeup_prompt(
    *,
    reason: str,
    events: Sequence[Mapping[str, Any]] = (),
    notices: Sequence[str] = (),
    board_snapshot: str = "",
) -> str:
    """Build a neutral factual wakeup message when a `WAITING` or `READY` peer resumes."""
    parts: list[str] = []
    clean_notices = [str(n).strip() for n in notices if str(n).strip()]
    if clean_notices:
        parts.append("\n".join(f"[BOARD NOTICE] {line}" for line in clean_notices))

    clean_reason = (reason or "event").strip()
    parts.append(f"You were woken from standby (reason: {clean_reason}).")

    if events:
        ev_lines = [_format_event_summary_line(ev) for ev in events]
        parts.append("New board events:\n" + "\n".join(ev_lines))

    parts.append(
        "Continue working as needed, call `board wait [-m \"<reason>\"]` to pause for further updates, "
        "or call `board ready [-m \"<summary>\"]` once your intended changes are published or set aside."
    )
    return "\n\n".join(parts) + _format_board_status_block(board_snapshot)


def build_free_collab_all_waiting_nudge_prompt(
    *,
    nudge_count: int,
    max_nudges: int,
    board_snapshot: str = "",
) -> str:
    """Build an objective single-member wakeup prompt when no member is working and peers are waiting."""
    return (
        f"No member is currently working while one or more peers are waiting "
        f"(mutual-wait check {int(nudge_count)}/{int(max_nudges)}). "
        "Review the current team state below and decide your next step: continue working, "
        "broadcast a `board note \"<message>\"`, wake a peer with `board wake <worker|all> -m \"<reason>\"`, "
        "or declare readiness with `board ready [-m \"<summary>\"]` if your intended changes are already "
        "published or set aside."
        f"{_format_board_status_block(board_snapshot)}"
    )


def build_free_collab_empty_reply_prompt(
    *,
    worker_id: str,
    board_snapshot: str = "",
) -> str:
    """Build a factual continuation prompt when a `WORKING` member ends a turn without a board transition."""
    return (
        f"Member `{worker_id}` is still `working`. Ending a turn without calling `board wait` or `board ready` "
        "does not pause standby or declare readiness. "
        "Continue working, call `board wait [-m \"<reason>\"]` to pause until a relevant event arrives, "
        "or call `board ready [-m \"<summary>\"]` once your intended changes are published or set aside."
        f"{_format_board_status_block(board_snapshot)}"
    )


def build_free_collab_review_prompt(
    *,
    epoch: int,
    bound_trunk: str | None = None,
    review_dir: str | None = None,
    board_snapshot: str = "",
) -> str:
    """Build the neutral acceptance-review assignment prompt for the active verifier."""
    trunk_clause = f" bound to trunk `{bound_trunk}`" if bound_trunk else ""
    dir_clause = f" Read-only review snapshot path: `{review_dir}`." if review_dir else ""
    return (
        f"All available members are ready and trunk writes have settled. "
        f"You have been assigned acceptance epoch `{int(epoch)}`{trunk_clause}.{dir_clause} "
        "Review the snapshot as you see fit. "
        f"Run `board finalize --epoch {int(epoch)} [-m \"<summary>\"]` to confirm this exact snapshot, "
        "or run `board wake <worker|all> -m \"<reason>\"` (or publish a fix and re-run `board ready`) "
        "if additional changes are needed."
        f"{_format_board_status_block(board_snapshot)}"
    )


def build_free_collab_step_prompt(
    *,
    step_index: int,
    step_name: str = "",
    instruction_text: str = "",
    board_snapshot: str = "",
    workdir_updated: bool = False,
    unsynced_trunk_notice: bool = False,
) -> str:
    """Build the one-shot sequential-step disclosure & transition prompt for Multi-step-SWE.

    Sent once per member when entering `step_index`. Appends dynamic current-step board state
    separately via `build_live_board_state_block()` and must NEVER be passed to
    `build_pinned_step_context()`; use `build_persistent_task_context()` for the persistent block.
    """
    heading = f"# Step {int(step_index)}" + (f": {step_name.strip()}" if step_name.strip() else "")
    sections = [heading]
    clean_instr = (instruction_text or "").strip()
    if clean_instr:
        sections.append(clean_instr)
    carry_sentences = [
        "Previous readiness and acceptance states have been cleared for this step. "
        "Your workspace, version history, and session context carry forward from prior steps."
    ]
    if workdir_updated:
        carry_sentences.append("Additional starter files for this step have been added to the shared trunk.")
    if unsynced_trunk_notice:
        carry_sentences.append(
            "Your private workspace has local edits overlapping the updated trunk files, "
            "so those files were not automatically merged into your view."
        )
    sections.append(" ".join(carry_sentences))
    return "\n\n".join(sections) + build_live_board_state_block(board_snapshot)
