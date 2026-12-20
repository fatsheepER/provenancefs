"""TB4-R3-7.5 (R08, R11) — Persistent prompt hygiene across steps, compaction, resume, and D1/D2 delivery.

Verifies:
1. Structured separation of persistent `[Original Task Requirements]` vs dynamic live board state:
   - Persistent block preserves revealed step titles, active step original title, verbatim instruction
     (including literal `finalize` / `board status` wording with ZERO regex stripping), and deliverables.
   - Dynamic collaboration state is built solely from the live current-step board (never baked into
     `pinned_task_context`), while prior-step notes and actions remain queryable via `board status`.
   - Step transitions are sent once per member and never leak unrevealed future steps.
2. End-to-end 3-step runs across BOTH arms (`git`, `pf`) and BOTH transport protocols
   (`chat_completions`, `responses`) with 2+ rounds of Tier 2 compaction, HOLD (`GoUsageLimitError`),
   transient request failure (`ProviderError("transient", ...)`), peer notes, and trunk publications.
   Inspects actual outbound request bodies AND `resolve_attempt_model_inputs` AND `board.sqlite3`
   ack cursors for every member.
3. Legacy/existing run `--resume` rebuilds persistent context from the revealed task source (healing
   both `state["pinned_task_context"]` and compacted `messages[1]` without regex stripping or wiping
   conversation context) and preserves operator sovereignty warnings.
4. D1/D2 staging, frozen wire retry, compaction retry, HOLD redelivery, ack cursors, and zero extra
   model calls to refresh the board.
5. N=1 direct delivery & multi-step compaction symmetry (Git vs PF, zero board/peer copy).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pf_runner.board import dispatch_board_cli
from pf_runner.compaction import (
    _COMPACTION_SUMMARY_HEADER,
    _WORKSPACE_SNAPSHOT_HEADER,
    DEFAULT_COMPACT_TAIL_TOKENS,
    build_pf_workspace_snapshot,
    replace_compacted_pinned_context,
)
from pf_runner.contracts import Arm, PauseReason, RunMode, RunStatus
from pf_runner.free_board import FreeCollabBoardService, render_free_board_compaction_status
from pf_runner.host_archive import archive
from pf_runner.host_loop import LocalToolWorkspace, checkpoint, run_session
from pf_runner.host_provider import GoUsageLimitError, Provider, ProviderError
from pf_runner.ledger import resolve_attempt_model_inputs
from pf_runner.level1_prompts import (
    ORIGINAL_TASK_HEADER,
    build_free_collab_step_prompt,
    build_live_board_state_block,
    build_persistent_task_context,
)
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig, _TeamDelivery
from pf_runner.single_prompts import (
    build_single_agent_persistent_context,
    build_single_agent_step_prompt,
    build_single_agent_system_prompt,
    build_single_agent_task_prompt,
)
from tests.test_tb4_r3_2_7_stage2_acceptance import _dummy_provider
from tests.test_tb4_r3_4_5_multistep_progression import (
    _HostOnlyGitRuntime,
    _HostOnlyN3PFWorkspace,
    _HostOnlyPFRuntime,
    _SyntheticMultiStepAdapter,
    _tool_call_msg,
)

# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------

STEP1_NOTE_SENTINEL = "STEP1_NOTE_SENTINEL: parser fixed, verifier please run board finalize --epoch 1"
STEP1_FINALIZE_SUMMARY = "STEP1_FINALIZE_SUMMARY_TOKEN"
STEP2_NOTE_RETRY_SENTINEL = "STEP2_NOTE_RETRY_SENTINEL: verify retry redelivery"
STEP2_NOTE_HOLD_SENTINEL = "STEP2_NOTE_HOLD_SENTINEL: verify hold redelivery"
STEP2_FINALIZE_SUMMARY = "STEP2_FINALIZE_SUMMARY_TOKEN"
STEP3_LIVE_NOTE_SENTINEL = "STEP3_LIVE_NOTE_SENTINEL: step 3 parser checks green"
STEP3_LITERAL_FINALIZE_PHRASE = (
    "Implement `finalize_invoice()` to finalize pending invoices and emit `board status` diagnostics."
)
STEP4_UNREVEALED_SENTINEL = "STEP4_SECRET_FUTURE_UNREVEALED_REQUIREMENT_XYZ"


def _make_provider(protocol: str) -> Provider:
    return replace(
        _dummy_provider(),
        protocol=protocol,
        replay_family="openai-responses" if protocol == "responses" else "deepseek-chat",
        compact_threshold_tokens=100_000,
        compact_tail_tokens=DEFAULT_COMPACT_TAIL_TOKENS,
        token_fuse=None,
        max_retries=5,
        backoff_seconds=0.0,
        max_backoff_seconds=0.0,
    )


def _ok_summary_response(obs: dict[str, Any], *, note: str = "Summary preserved.") -> dict[str, Any]:
    obs.update(
        http_status=200,
        done=True,
        finish="stop",
        usage={"prompt_tokens": 180, "completion_tokens": 60, "total_tokens": 240},
    )
    return {
        "role": "assistant",
        "content": (
            f"## 当前目标与进展\n- {note}\n\n"
            "## 已完成改动与产物\n- Updated deliverables.\n\n"
            "## 已验证通过与失败项\n- Checks run.\n\n"
            "## 已排除的死胡同与约束\n- None.\n\n"
            "## 未决问题与下一步\n- Continue current step."
        ),
    }


def _ok_usage(obs: dict[str, Any], *, prompt_tokens: int = 120) -> None:
    obs.update(
        http_status=200,
        done=True,
        finish="stop",
        usage={"prompt_tokens": prompt_tokens, "completion_tokens": 25, "total_tokens": prompt_tokens + 25},
    )


def _extract_wire_messages(parsed_body: dict[str, Any], protocol: str) -> list[dict[str, Any]]:
    """Extract normalized role/content message dicts from either Chat Completions or Responses payloads."""
    if protocol == "chat_completions":
        return list(parsed_body.get("messages") or [])
    items = list(parsed_body.get("input") or [])
    out: list[dict[str, Any]] = []
    instructions = parsed_body.get("instructions")
    if isinstance(instructions, str) and instructions:
        out.append({"role": "system", "content": instructions})
    for it in items:
        if not isinstance(it, dict):
            continue
        itype = it.get("type")
        if itype == "function_call_output":
            out.append({"role": "tool", "call_id": it.get("call_id"), "content": str(it.get("output") or "")})
        elif itype == "function_call":
            out.append({"role": "assistant", "function_call": it})
        else:
            role = str(it.get("role") or "")
            raw_content = it.get("content")
            if isinstance(raw_content, list):
                text_parts = [
                    str(p.get("text") or "")
                    for p in raw_content
                    if isinstance(p, dict) and p.get("type") in ("input_text", "output_text", "text")
                ]
                text = "\n".join(text_parts)
            else:
                text = str(raw_content or "")
            out.append({"role": role, "content": text})
    return out


def _is_compaction_request(parsed_body: dict[str, Any], protocol: str) -> bool:
    if "tools" in parsed_body and parsed_body["tools"]:
        return False
    msgs = _extract_wire_messages(parsed_body, protocol)
    return any("5-section handoff summary" in str(m.get("content") or "") for m in msgs)


def _split_handoff_blocks(content: str) -> tuple[str, str, str]:
    """Return `(pinned_block, summary_block, snapshot_block)` from a compacted handoff user message."""
    sum_idx = content.rfind(f"\n\n{_COMPACTION_SUMMARY_HEADER}\n")
    if sum_idx != -1:
        sum_idx += 2
    else:
        sum_idx = content.find(_COMPACTION_SUMMARY_HEADER)
    snap_idx = content.rfind(f"\n\n{_WORKSPACE_SNAPSHOT_HEADER}\n")
    if snap_idx != -1:
        snap_idx += 2
    else:
        snap_idx = content.find(_WORKSPACE_SNAPSHOT_HEADER)
    assert sum_idx != -1, f"Missing summary header in compacted message: {content[:300]!r}"
    pinned = content[:sum_idx].strip()
    if snap_idx != -1 and snap_idx > sum_idx:
        summary = content[sum_idx:snap_idx].strip()
        snapshot = content[snap_idx:].strip()
    else:
        summary = content[sum_idx:].strip()
        snapshot = ""
    return pinned, summary, snapshot


def _make_4step_fixture(root: Path) -> tuple[Path, Path]:
    """Create a 4-step synthetic Multi-step-SWE task (run with max_steps=3 so Step 4 stays unrevealed)."""
    task_dir = root / "hygiene-chain"
    env_dir = task_dir / "environment"
    seed_dir = env_dir / "seed"
    steps_dir = task_dir / "steps"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "app.txt").write_text("seed\n", encoding="utf-8")
    (env_dir / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n", encoding="utf-8")

    (task_dir / "task.toml").write_text(
        'schema_version = "1.4"\n'
        'multi_step_reward_strategy = "mean"\n'
        "artifacts = []\n\n"
        "[task]\n"
        'name = "hygiene-chain"\n'
        'version = "1.0.0"\n\n'
        "[agent]\n"
        "timeout_sec = 600.0\n\n"
        "[verifier]\n"
        "timeout_sec = 120.0\n\n"
        "[environment]\n"
        'workdir = "/app"\n\n'
        "[[steps]]\n"
        'name = "01-init"\n\n'
        "[[steps]]\n"
        'name = "02-middle"\n\n'
        "[[steps]]\n"
        'name = "03-finalize-feature"\n\n'
        "[[steps]]\n"
        'name = "04-secret-future"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("", encoding="utf-8")

    step_defs = [
        ("01-init", "Step 1: create `step1.txt` with `S1_OK`.\n"),
        ("02-middle", "Step 2: create `step2.txt` with `S2_OK`.\n"),
        (
            "03-finalize-feature",
            f"Step 3: create `step3.txt` with `S3_OK`. {STEP3_LITERAL_FINALIZE_PHRASE}\n",
        ),
        (
            "04-secret-future",
            f"Step 4: {STEP4_UNREVEALED_SENTINEL}\n",
        ),
    ]
    for name, instr in step_defs:
        sdir = steps_dir / name
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "instruction.md").write_text(instr, encoding="utf-8")
        (sdir / "tests").mkdir(exist_ok=True)
    return task_dir, seed_dir


class _HostOnlyPFRuntimeWithBoardSnapshot(_HostOnlyPFRuntime):
    """Host-only PFRuntime whose `compaction_snapshot` renders real `render_free_board_compaction_status`."""

    def start_worker(self, worker_id: str) -> Any:
        with self._lock:
            if worker_id in self._workers:
                return self._workers[worker_id]
            ws = _HostOnlyN3PFWorkspace(self, worker_id)
            board_ref = self.board

            def _pf_compaction_snap(wid: str = worker_id) -> str:
                return build_pf_workspace_snapshot(
                    lambda: f"session: {wid} | drafts: 0",
                    board_list_fn=lambda: render_free_board_compaction_status(
                        board_ref, worker_id=wid
                    ).strip(),
                    board_section_title="board status",
                    board_empty_text="(empty board status)",
                )

            handle = SimpleNamespace(
                worker_id=worker_id,
                session_id=worker_id,
                container_name=f"hostonly-pf-{worker_id}",
                workspace=ws,
                mounted=None,
                rpc_lock=threading.RLock(),
                compaction_snapshot=_pf_compaction_snap,
                extra_env={},
                is_container_alive=lambda: True,
            )
            self._workers[worker_id] = handle
            return handle


def _always_pass_verifier(workspace_dir: Path, step_name: str | None) -> Any:
    from pf_plugins.harbor.results import VerificationResult

    _ = workspace_dir, step_name
    return VerificationResult(
        reward=1.0,
        verified=True,
        exit_code=0,
        ctrf_passed=1,
        ctrf_failed=0,
        ctrf_total=1,
        reward_source="tb4-r3-7-5-verifier",
    )


# ---------------------------------------------------------------------------
# 1. Structured Separation, Arm Symmetry, Literal `finalize`, & Unit Edge Cases
# ---------------------------------------------------------------------------


def test_structured_persistent_vs_dynamic_blocks_and_literal_finalize_preservation() -> None:
    """Verify persistent block keeps verbatim task wording (including `finalize`) and excludes dynamic board state."""
    spec = SimpleNamespace(
        slug="billing-chain",
        workdir="/app",
        instruction_text="",
        artifacts=(SimpleNamespace(source="/app/report.py"),),
    )

    pinned_n3_git = build_persistent_task_context(
        spec,
        workers_count=3,
        step_index=3,
        step_name="03-finalize-feature",
        instruction_text=STEP3_LITERAL_FINALIZE_PHRASE,
        prior_steps=[(1, "01-init"), (2, "02-middle")],
    )
    pinned_n3_pf = build_persistent_task_context(
        spec,
        workers_count=3,
        step_index=3,
        step_name="03-finalize-feature",
        instruction_text=STEP3_LITERAL_FINALIZE_PHRASE,
        prior_steps=[(1, "01-init"), (2, "02-middle")],
    )
    assert pinned_n3_git == pinned_n3_pf
    assert pinned_n3_git.startswith(ORIGINAL_TASK_HEADER)
    assert "Previously disclosed steps: Step 1: 01-init; Step 2: 02-middle." in pinned_n3_git
    assert "# Task: billing-chain — Step 3: 03-finalize-feature" in pinned_n3_git
    assert STEP3_LITERAL_FINALIZE_PHRASE in pinned_n3_git
    assert "## Expected Deliverables" in pinned_n3_git
    assert "/app/report.py" in pinned_n3_git
    assert "## Peer Collaboration" in pinned_n3_git
    # Must contain ZERO dynamic board state or one-shot transition text
    assert "Current board status" not in pinned_n3_git
    assert "Previous readiness and acceptance states" not in pinned_n3_git
    assert "Additional starter files" not in pinned_n3_git
    assert STEP4_UNREVEALED_SENTINEL not in pinned_n3_git

    # Dynamic live board block is strictly separate from persistent block
    dyn_block = build_live_board_state_block("phase: running (step 3, seq 20)")
    assert "Current board status (`board status`):" in dyn_block
    step_transition = build_free_collab_step_prompt(
        step_index=3,
        step_name="03-finalize-feature",
        instruction_text=STEP3_LITERAL_FINALIZE_PHRASE,
        board_snapshot="phase: running (step 3, seq 20)",
        workdir_updated=True,
    )
    assert "Previous readiness and acceptance states have been cleared" in step_transition
    assert "Current board status (`board status`):" in step_transition

    # N=1 persistent block preserves direct delivery with ZERO board/peer copy
    pinned_n1 = build_single_agent_persistent_context(
        spec,
        step_index=3,
        step_name="03-finalize-feature",
        instruction_text=STEP3_LITERAL_FINALIZE_PHRASE,
        prior_steps=[(1, "01-init"), (2, "02-middle")],
    )
    assert pinned_n1.startswith(ORIGINAL_TASK_HEADER)
    assert "Previously disclosed steps: Step 1: 01-init; Step 2: 02-middle." in pinned_n1
    assert STEP3_LITERAL_FINALIZE_PHRASE in pinned_n1
    assert "## Expected Deliverables" in pinned_n1
    assert "active workspace directly" in pinned_n1
    assert "Peer Collaboration" not in pinned_n1
    assert "board ready" not in pinned_n1
    assert "Additional starter files" not in pinned_n1


def test_replace_compacted_pinned_context_structural_and_adversarial_prose() -> None:
    """Verify structural replacement never regex-strips task instructions even with adversarial headers."""
    adversarial_instr = (
        f"Keep literal {STEP3_LITERAL_FINALIZE_PHRASE} and even mention "
        f"{_COMPACTION_SUMMARY_HEADER} inside task prose."
    )
    old_pinned = (
        f"{ORIGINAL_TASK_HEADER}\n\n# Step 3: old\n\n{adversarial_instr}\n\n"
        "Current board status (`board status`):\n```text\nnotes[1]: 1,w2,\"OLD_STEP1_NOTE\"\n```"
    )
    new_pinned = (
        f"{ORIGINAL_TASK_HEADER}\n\nPreviously disclosed steps: Step 1: 01-init; Step 2: 02-middle.\n\n"
        f"# Task: demo — Step 3: 03-finalize-feature\n\n{adversarial_instr}\n\n## Expected Deliverables\n`/app`"
    )
    summary = (
        f"{_COMPACTION_SUMMARY_HEADER}\n## 当前目标与进展\n- ok\n\n"
        "## 已完成改动与产物\n- a\n\n## 已验证通过与失败项\n- b\n\n"
        "## 已排除的死胡同与约束\n- c\n\n## 未决问题与下一步\n- d"
    )
    snapshot = f"{_WORKSPACE_SNAPSHOT_HEADER}\n[Arm: git]\n### git status -s\nclean"
    legacy_msg = f"{old_pinned}\n\n{summary}\n\n{snapshot}"

    # 1. Exact previous_pinned prefix replacement
    updated, changed = replace_compacted_pinned_context(legacy_msg, new_pinned, previous_pinned=old_pinned)
    assert changed is True
    p_blk, s_blk, w_blk = _split_handoff_blocks(updated)
    assert p_blk == new_pinned
    assert "OLD_STEP1_NOTE" not in p_blk
    assert adversarial_instr in p_blk
    assert s_blk == summary
    assert w_blk == snapshot

    # 2. Structural fallback when previous_pinned is absent (legacy checkpoint without saved pinned_task_context)
    updated2, changed2 = replace_compacted_pinned_context(legacy_msg, new_pinned, previous_pinned=None)
    assert changed2 is True
    assert updated2 == updated

    # 3. Normal non-synthetic user message is untouched
    plain_user_msg = f"# Step 3\n\n{STEP3_LITERAL_FINALIZE_PHRASE}"
    untouched, changed3 = replace_compacted_pinned_context(plain_user_msg, new_pinned)
    assert changed3 is False
    assert untouched == plain_user_msg


def test_current_step_only_status_snapshot_isolates_prior_steps_while_cli_history_stays_queryable(
    tmp_path: Path,
) -> None:
    """Verify current_step_only=True hides Step 1 notes/finalize while `board status` CLI keeps full history."""
    with FreeCollabBoardService(tmp_path, worker_ids=("w1", "w2", "w3"), run_id="r-hist") as board:
        board.post_note(STEP1_NOTE_SENTINEL, worker_id="w2")
        board.record_trunk_publish("w2", "pub:1", summary="s1 pub")
        board.declare_ready("w1")
        board.declare_ready("w2")
        ep1 = int(board.declare_ready("w3")["acceptance_epoch"])
        board.finalize("w3", expected_epoch=ep1, summary=STEP1_FINALIZE_SUMMARY)

        board.open_next_step(2, step_name="02-middle", trunk_version="pub:1", advance_cursors=True)
        # Host current-step snapshot in Step 2 must NOT contain Step 1 note or Step 1 finalized event
        s2_scoped = render_free_board_compaction_status(board, worker_id="w1")
        assert "phase: running (step 2," in s2_scoped
        assert STEP1_NOTE_SENTINEL not in s2_scoped
        assert STEP1_FINALIZE_SUMMARY not in s2_scoped
        assert "finalized" not in s2_scoped
        assert "earlier in history" in s2_scoped

        # Agent explicit `board status` / `board status --since 0` CLI MUST still query Step 1 history cleanly
        cli_hist = dispatch_board_cli(board, ["status"], worker_id="w1")
        assert cli_hist.exit_code == 0
        assert STEP1_NOTE_SENTINEL in cli_hist.stdout
        cli_since0 = dispatch_board_cli(board, ["status", "--since", "0"], worker_id="w1")
        assert cli_since0.exit_code == 0
        assert STEP1_NOTE_SENTINEL in cli_since0.stdout
        assert STEP1_FINALIZE_SUMMARY in cli_since0.stdout


# ---------------------------------------------------------------------------
# 2. Full 3-Step × {Git, PF} × {chat_completions, responses} End-to-End R08 Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
def test_r08_three_steps_two_tier2_compactions_hold_retry_notes_publish_both_protocols(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
    protocol: str,
) -> None:
    """R08 acceptance: 3 steps + 2+ Tier 2 compactions + HOLD + request failure + notes + publish."""
    task_dir, seed_dir = _make_4step_fixture(tmp_path)
    run_dir = tmp_path / f"run-{arm.value}-{protocol}"
    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_always_pass_verifier)

    monkeypatch.setattr("pf_runner.orchestrator.GitRuntime", _HostOnlyGitRuntime)
    monkeypatch.setattr("pf_runner.orchestrator.PFRuntime", _HostOnlyPFRuntimeWithBoardSnapshot)

    # Track every outbound wire request per worker across BOTH segments (pre-HOLD & post-HOLD)
    wire_requests: dict[str, list[dict[str, Any]]] = {"w1": [], "w2": [], "w3": []}
    compaction_calls: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}
    state_lock = threading.Lock()
    script_state: dict[str, Any] = {
        "transient_injected": False,
        "hold_injected": False,
        "w2_s2_note_posted": threading.Event(),
        "w2_s2_hold_note_posted": threading.Event(),
        "w2_s3_note_posted": threading.Event(),
        "w1_s3_cli_status_seen": False,
        "step_turns": {w: {1: 0, 2: 0, 3: 0} for w in ("w1", "w2", "w3")},
        "orch": None,
    }

    def _detect_step(board: FreeCollabBoardService) -> int:
        return int(board.summary().step_index or 1)

    def _publish_cmd(wid: str, rel: str, val: str, msg: str) -> str:
        if arm == Arm.GIT:
            return (
                f"printf '%s\\n' '{val}' > {rel} && "
                f"git add {rel} && git commit -m '{msg}' && git push origin HEAD:main"
            )
        return f"pf_test_write {rel} {val}"

    def _factory(wid: str):
        def _send(_provider: Provider, _sid: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
            parsed = json.loads(body)
            if _is_compaction_request(parsed, protocol):
                with state_lock:
                    compaction_calls[wid] += 1
                return _ok_summary_response(obs, note=f"{wid} compaction #{compaction_calls[wid]}")

            orch_ref: MultiWorkerOrchestrator = script_state["orch"]
            assert orch_ref is not None and isinstance(orch_ref._board, FreeCollabBoardService)
            board = orch_ref._board
            cur_step = _detect_step(board)

            msgs = _extract_wire_messages(parsed, protocol)
            with state_lock:
                wire_requests[wid].append({"step": cur_step, "body": parsed, "raw": body})

                # Step 2: inject ONE transient error on w1 right after w2 posts STEP2_NOTE_RETRY_SENTINEL
                if (
                    cur_step == 2
                    and wid == "w1"
                    and not script_state["transient_injected"]
                    and script_state["step_turns"][wid][2] == 1
                ):
                    script_state["transient_injected"] = True
                    raise ProviderError("transient", "simulated transient network drop")

                # Step 2: inject ONE HOLD (GoUsageLimitError) on w1 mid-Step 2 before w1 finishes Step 2
                if (
                    cur_step == 2
                    and wid == "w1"
                    and not script_state["hold_injected"]
                    and script_state["step_turns"][wid][2] == 2
                ):
                    script_state["hold_injected"] = True
                    # Post an unacked Step 2 note during HOLD to prove redelivery after resume
                    board.post_note(STEP2_NOTE_HOLD_SENTINEL, worker_id="w2")
                    script_state["w2_s2_hold_note_posted"].set()
                    raise GoUsageLimitError("simulated operator HOLD mid-step-2")

                script_state["step_turns"][wid][cur_step] += 1
                tnum = script_state["step_turns"][wid][cur_step]

            # Report large prompt_tokens on turn 2 of Step 2 and turn 2 of Step 3 so Tier 2 compaction
            # naturally triggers twice per worker (once in Step 2, once in Step 3)!
            big_prompt = 5_000 if (cur_step in (2, 3) and tnum == 1) else 120
            _ok_usage(obs, prompt_tokens=big_prompt)

            # Check if this worker is the assigned verifier for the current step
            bs = board.summary()
            if bs.verifier_id == wid and not bs.finalized and bs.acceptance_epoch > 0:
                if cur_step == 1:
                    fsum = STEP1_FINALIZE_SUMMARY
                elif cur_step == 2:
                    fsum = STEP2_FINALIZE_SUMMARY
                else:
                    fsum = "STEP3_FINALIZE_OK"
                return _tool_call_msg(
                    f"{wid}-s{cur_step}-fin-{tnum}",
                    f'board finalize --epoch {bs.acceptance_epoch} -m "{fsum}"',
                )

            # Step 1: w2 posts note + publishes, all declare ready, verifier finalizes
            if cur_step == 1:
                if wid == "w2" and tnum == 1:
                    return _tool_call_msg(f"{wid}-s1-note", f'board note "{STEP1_NOTE_SENTINEL}"')
                if wid == "w2" and tnum == 2:
                    return _tool_call_msg(f"{wid}-s1-write", _publish_cmd("w2", "step1.txt", "S1_OK", "s1"))
                if wid == "w2" and arm == Arm.PF and tnum == 3:
                    return _tool_call_msg(f"{wid}-s1-pub", "pf_test_publish s1")
                return _tool_call_msg(f"{wid}-s1-ready-{tnum}", f'board ready -m "{wid} s1 ready"')

            # Step 2: w2 posts retry note + publishes; w1/w2/w3 each run >=2 turns to trigger Tier 2 Round 1
            if cur_step == 2:
                if wid == "w2" and tnum == 1:
                    script_state["w2_s2_note_posted"].set()
                    return _tool_call_msg(f"{wid}-s2-note", f'board note "{STEP2_NOTE_RETRY_SENTINEL}"')
                if wid == "w2" and tnum == 2:
                    return _tool_call_msg(f"{wid}-s2-write", _publish_cmd("w2", "step2.txt", "S2_OK", "s2"))
                if wid == "w2" and arm == Arm.PF and tnum == 3:
                    return _tool_call_msg(f"{wid}-s2-pub", "pf_test_publish s2")
                if wid == "w1" and tnum == 1:
                    script_state["w2_s2_note_posted"].wait(timeout=5.0)
                    return _tool_call_msg(f"{wid}-s2-work1", "echo w1-step2-turn1")
                if wid == "w1" and tnum == 2:
                    return _tool_call_msg(f"{wid}-s2-work2", "echo w1-step2-turn2")
                if wid == "w1" and tnum == 3:
                    return _tool_call_msg(f"{wid}-s2-work3", "echo w1-step2-after-hold")
                if wid == "w3" and tnum == 1:
                    return _tool_call_msg(f"{wid}-s2-work1", "echo w3-step2-turn1")
                return _tool_call_msg(f"{wid}-s2-ready-{tnum}", f'board ready -m "{wid} s2 ready"')

            # Step 3: w2 posts Step 3 live note + publishes; all workers trigger Tier 2 Round 2;
            # w1 also explicitly queries `board status` to prove Step 1/2 notes remain queryable in history!
            if cur_step == 3:
                if wid == "w2" and tnum == 1:
                    script_state["w2_s3_note_posted"].set()
                    return _tool_call_msg(f"{wid}-s3-note", f'board note "{STEP3_LIVE_NOTE_SENTINEL}"')
                if wid == "w2" and tnum == 2:
                    return _tool_call_msg(f"{wid}-s3-write", _publish_cmd("w2", "step3.txt", "S3_OK", "s3"))
                if wid == "w2" and arm == Arm.PF and tnum == 3:
                    return _tool_call_msg(f"{wid}-s3-pub", "pf_test_publish s3")
                if wid == "w1" and tnum == 1:
                    script_state["w2_s3_note_posted"].wait(timeout=5.0)
                    return _tool_call_msg(f"{wid}-s3-work1", "echo w1-step3-turn1")
                if wid == "w1" and tnum == 2:
                    # Explicit `board status` CLI call in Step 3 to verify history remains queryable
                    return _tool_call_msg(f"{wid}-s3-status", "board status")
                if wid == "w1" and tnum == 3:
                    # Check previous tool output in wire messages had STEP1_NOTE_SENTINEL!
                    tool_texts = [str(m.get("content") or "") for m in msgs if m.get("role") == "tool"]
                    if any(STEP1_NOTE_SENTINEL in t for t in tool_texts):
                        with state_lock:
                            script_state["w1_s3_cli_status_seen"] = True
                    return _tool_call_msg(f"{wid}-s3-ready", 'board ready -m "w1 s3 ready"')
                if wid == "w3" and tnum == 1:
                    return _tool_call_msg(f"{wid}-s3-work1", "echo w3-step3-turn1")
                return _tool_call_msg(f"{wid}-s3-ready-{tnum}", f'board ready -m "{wid} s3 ready"')

            raise AssertionError(f"Unexpected step {cur_step} for {wid}")

        return _send

    provider = _make_provider(protocol)

    # Segment 1: Runs Step 1 -> enters Step 2 -> hits HOLD mid-Step 2
    orch1 = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task_dir,
            run_dir=run_dir,
            arm=arm,
            run_id=f"TB4-R3-7.5-r08-n3-{arm.value}-001",
            mode=RunMode.FREE_COLLAB,
            provider=provider,
            transport_factory=_factory,
            wall_timeout_sec=60.0,
            compact_threshold_tokens=1_000,
            compact_tail_tokens=DEFAULT_COMPACT_TAIL_TOKENS,
            watchdog_interval_sec=0.05,
            wait=lambda _: None,
            max_steps=3,
        ),
        adapter=adapter,
    )
    script_state["orch"] = orch1
    res1 = orch1.run()
    assert res1.run_state.status == RunStatus.HOLD
    assert res1.run_state.pause_reason == PauseReason.USAGE_LIMIT

    # Segment 2: Resume from HOLD -> finishes Step 2 -> advances to Step 3 -> completes all 3 steps!
    orch2 = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task_dir,
            run_dir=run_dir,
            arm=arm,
            run_id=f"TB4-R3-7.5-r08-n3-{arm.value}-001",
            mode=RunMode.FREE_COLLAB,
            provider=provider,
            transport_factory=_factory,
            wall_timeout_sec=60.0,
            compact_threshold_tokens=1_000,
            compact_tail_tokens=DEFAULT_COMPACT_TAIL_TOKENS,
            watchdog_interval_sec=0.05,
            wait=lambda _: None,
            max_steps=3,
            resume=True,
        ),
        adapter=adapter,
    )
    script_state["orch"] = orch2
    res2 = orch2.run()
    assert res2.run_state.status == RunStatus.COMPLETED, f"Expected COMPLETED, got {res2.run_state}"
    assert script_state["transient_injected"] is True
    assert script_state["hold_injected"] is True
    assert script_state["w1_s3_cli_status_seen"] is True, "Explicit `board status` in Step 3 must still query Step 1 history"

    # Verify every worker ran >= 2 rounds of Tier 2 compaction (Step 2 + Step 3)
    # and received Step 2 & Step 3 one-shot transition prompts EXACTLY ONCE!
    for wid in ("w1", "w2", "w3"):
        assert compaction_calls[wid] >= 2, f"{wid} compaction_calls={compaction_calls[wid]}"
        session_db_chk = run_dir / "workers" / wid / "session.sqlite3"
        with sqlite3.connect(session_db_chk) as conn:
            ckpt_chk = json.loads(conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()[0])
            recorded_tasks = [str(t) for t in ckpt_chk.get("tasks") or ()]
        s2_prompts = [t for t in recorded_tasks if t.startswith("# Step 2:")]
        s3_prompts = [t for t in recorded_tasks if t.startswith("# Step 3:")]
        assert len(s2_prompts) == 1, f"{wid} Step 2 transition count={len(s2_prompts)}"
        assert len(s3_prompts) == 1, f"{wid} Step 3 transition count={len(s3_prompts)}"
        # Step 2 & Step 3 one-shot transition prompts must NOT carry Step 1 notes or finalize events!
        assert STEP1_NOTE_SENTINEL not in s2_prompts[0]
        assert STEP1_FINALIZE_SUMMARY not in s2_prompts[0]
        assert STEP1_NOTE_SENTINEL not in s3_prompts[0]
        assert STEP1_FINALIZE_SUMMARY not in s3_prompts[0]
        assert STEP2_FINALIZE_SUMMARY not in s3_prompts[0]

    # Inspect persisted `pinned_task_context` AND actual outbound wire requests for EVERY worker in Step 3!
    pinned_by_worker: dict[str, str] = {}
    for wid in ("w1", "w2", "w3"):
        session_db = run_dir / "workers" / wid / "session.sqlite3"
        with sqlite3.connect(session_db) as conn:
            ckpt = json.loads(conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()[0])
            pinned_saved = str(ckpt.get("pinned_task_context") or "")
            pinned_by_worker[wid] = pinned_saved
            assert int(ckpt.get("compaction_tier2_count") or 0) >= 2

        # 1. Saved persistent block assertions
        assert pinned_saved.startswith(ORIGINAL_TASK_HEADER)
        assert "Previously disclosed steps: Step 1: 01-init; Step 2: 02-middle." in pinned_saved
        assert "# Task: hygiene-chain — Step 3: 03-finalize-feature" in pinned_saved
        assert STEP3_LITERAL_FINALIZE_PHRASE in pinned_saved
        assert "## Expected Deliverables" in pinned_saved
        assert "Current board status" not in pinned_saved
        assert STEP1_NOTE_SENTINEL not in pinned_saved
        assert STEP1_FINALIZE_SUMMARY not in pinned_saved
        assert STEP2_NOTE_RETRY_SENTINEL not in pinned_saved
        assert STEP2_NOTE_HOLD_SENTINEL not in pinned_saved
        assert STEP2_FINALIZE_SUMMARY not in pinned_saved
        assert STEP3_LIVE_NOTE_SENTINEL not in pinned_saved
        assert "board finalize --epoch 1" not in pinned_saved
        assert "Previous readiness and acceptance states" not in pinned_saved
        assert STEP4_UNREVEALED_SENTINEL not in pinned_saved

        # 2. Outbound wire request assertions (Step 3 compacted requests)
        s3_reqs = [r for r in wire_requests[wid] if r["step"] == 3]
        assert len(s3_reqs) >= 2, f"Expected >=2 Step 3 turns for {wid}"
        compacted_s3_checked = False
        step3_live_snapshot_checked = False
        for req in s3_reqs:
            msgs = _extract_wire_messages(req["body"], protocol)
            assert len(msgs) >= 2
            # Never leak unrevealed Step 4 anywhere in any outbound request
            assert STEP4_UNREVEALED_SENTINEL not in req["raw"]
            msg1_text = str(msgs[1].get("content") or "")
            if msg1_text.startswith(ORIGINAL_TASK_HEADER) and _COMPACTION_SUMMARY_HEADER in msg1_text:
                compacted_s3_checked = True
                pinned_blk, _sum_blk, snap_blk = _split_handoff_blocks(msg1_text)
                assert pinned_blk == pinned_saved
                assert STEP3_LITERAL_FINALIZE_PHRASE in pinned_blk
                assert "Current board status" not in pinned_blk
                assert STEP1_NOTE_SENTINEL not in pinned_blk
                assert STEP1_FINALIZE_SUMMARY not in pinned_blk
                assert STEP2_FINALIZE_SUMMARY not in pinned_blk
                assert "board finalize --epoch 1" not in pinned_blk
                # Dynamic live board snapshot in Step 3 compaction must NOT resurrect Step 1/2 notes or finalize!
                if "phase: running (step 3," in snap_blk or "phase: verifying (step 3," in snap_blk:
                    step3_live_snapshot_checked = True
                    assert STEP1_NOTE_SENTINEL not in snap_blk
                    assert STEP1_FINALIZE_SUMMARY not in snap_blk
                    assert STEP2_NOTE_RETRY_SENTINEL not in snap_blk
                    assert STEP2_FINALIZE_SUMMARY not in snap_blk
        assert compacted_s3_checked, f"Expected at least one compacted Step 3 outbound request for {wid}"
        assert step3_live_snapshot_checked, (
            f"Expected at least one Step 3 Tier-2 snapshot with live step-3 board state for {wid}"
        )

        # 3. Verify `resolve_attempt_model_inputs` matches the final outbound wire request
        with sqlite3.connect(session_db) as conn:
            last_turn_att = conn.execute(
                "SELECT id FROM attempts WHERE purpose='turn' AND status='ok' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            assert last_turn_att is not None
        resolved = resolve_attempt_model_inputs(session_db, int(last_turn_att[0]))
        assert resolved["request_body"] == wire_requests[wid][-1]["body"]

    # All 3 workers share identical persistent block in Step 3
    assert pinned_by_worker["w1"] == pinned_by_worker["w2"] == pinned_by_worker["w3"]

    # 4. Verify D1/D2 delivery & ack cursors on w1:
    #    - STEP2_NOTE_HOLD_SENTINEL posted during HOLD was delivered to w1 after resume!
    #    - STEP2_NOTE_RETRY_SENTINEL was delivered cleanly despite transient error!
    #    - No unacked Step 3 events remain for w1 after completion.
    w1_s2_blobs = [r["raw"] for r in wire_requests["w1"] if r["step"] == 2]
    assert any(STEP2_NOTE_RETRY_SENTINEL in b for b in w1_s2_blobs)
    assert any(STEP2_NOTE_HOLD_SENTINEL in b for b in w1_s2_blobs)
    with FreeCollabBoardService(run_dir, worker_ids=("w1", "w2", "w3"), run_id=f"TB4-R3-7.5-r08-n3-{arm.value}-001") as bcheck:
        assert bcheck.peek_team_updates("w1", 3) is None
        # Old Step 1 & Step 2 notes stay in board history and remain queryable via `board status`
        full_status = dispatch_board_cli(bcheck, ["status", "--notes", "20"], worker_id="w1")
        assert STEP1_NOTE_SENTINEL in full_status.stdout
        assert STEP2_NOTE_RETRY_SENTINEL in full_status.stdout
        assert STEP3_LIVE_NOTE_SENTINEL in full_status.stdout


# ---------------------------------------------------------------------------
# 3. Legacy Run Resume Rebuilds Persistent Context Without Regex Stripping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
def test_legacy_run_resume_rebuilds_persistent_context_without_wiping_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
) -> None:
    """Resuming a legacy Step-3 run with contaminated `pinned_task_context` & compacted `messages[1]` heals both."""
    task_dir, seed_dir = _make_4step_fixture(tmp_path)
    run_dir = tmp_path / f"legacy-resume-{protocol}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"TB4-R3-7.5-legacy-{protocol}-001"
    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_always_pass_verifier)
    monkeypatch.setattr("pf_runner.orchestrator.GitRuntime", _HostOnlyGitRuntime)

    # Write legacy run_config.json (missing `team_delivery_version`)
    (run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "arm": "git",
                "mode": "free-collab",
                "board_protocol": "free-collab",
                "workers_count": 3,
                "max_steps": 3,
            }
        ),
        encoding="utf-8",
    )

    # Seed board.sqlite3 at Step 3 with Step 1 & Step 2 history
    with FreeCollabBoardService(run_dir, worker_ids=("w1", "w2", "w3"), run_id=run_id) as board:
        board.post_note(STEP1_NOTE_SENTINEL, worker_id="w2")
        board.declare_ready("w1")
        board.declare_ready("w2")
        ep1 = int(board.declare_ready("w3")["acceptance_epoch"])
        board.finalize("w3", expected_epoch=ep1, summary=STEP1_FINALIZE_SUMMARY)
        board.open_next_step(2, step_name="02-middle", trunk_version="sha:s1", advance_cursors=True)
        board.declare_ready("w1")
        board.declare_ready("w2")
        ep2 = int(board.declare_ready("w3")["acceptance_epoch"])
        board.finalize("w3", expected_epoch=ep2, summary=STEP2_FINALIZE_SUMMARY)
        open3 = board.open_next_step(3, step_name="03-finalize-feature", trunk_version="sha:s2", advance_cursors=True)
        step3_seq = int(open3["step_start_seq"])
        for wid in ("w1", "w2", "w3"):
            board.acknowledge_events(wid, [step3_seq])

    # Pre-seed Step 1 & Step 2 completed chain_report.json so orchestrator resumes directly at Step 3
    steps_out = run_dir / "steps"
    steps_out.mkdir(parents=True, exist_ok=True)
    (steps_out / "chain_report.json").write_text(
        json.dumps(
            {
                "steps": [
                    {"step_index": 1, "step_name": "01-init", "status": "completed", "reward": 1.0},
                    {"step_index": 2, "step_name": "02-middle", "status": "completed", "reward": 1.0},
                ]
            }
        ),
        encoding="utf-8",
    )

    provider = _make_provider(protocol)
    legacy_contaminated_pinned = (
        f"{ORIGINAL_TASK_HEADER}\n\n"
        "Previously disclosed steps: Step 1: 01-init; Step 2: 02-middle.\n\n"
        f"# Step 3: 03-finalize-feature\n\n{STEP3_LITERAL_FINALIZE_PHRASE}\n\n"
        "Previous readiness and acceptance states have been cleared for this step.\n\n"
        "Current board status (`board status`):\n```text\n"
        "phase: verifying (step 1, seq 11)\n"
        f'notes[1]{{seq,worker_id,body}}:\n  4,w2,"{STEP1_NOTE_SENTINEL}"\n'
        f"events[1]{{seq,action,worker_id,summary}}:\n  11,finalized,w3,{STEP1_FINALIZE_SUMMARY}\n"
        "help[1]:\n  Active verifier w3 may run `board finalize --epoch 1 -m \"<summary>\"`\n```"
    )
    existing_summary = (
        f"{_COMPACTION_SUMMARY_HEADER}\n"
        "## 当前目标与进展\n- PRESERVED_PRIOR_SESSION_CONTEXT_MARKER\n\n"
        "## 已完成改动与产物\n- step1.txt, step2.txt\n\n"
        "## 已验证通过与失败项\n- ok\n\n"
        "## 已排除的死胡同与约束\n- none\n\n"
        "## 未决问题与下一步\n- finish step 3"
    )
    existing_snapshot = f"{_WORKSPACE_SNAPSHOT_HEADER}\n[Arm: git]\n### git status -s\n## worker/w1"
    preserved_tail_marker = "PRESERVED_TAIL_TURN_MARKER_75"

    # Seed contaminated legacy session.sqlite3 for all 3 workers
    for wid in ("w1", "w2", "w3"):
        wdir = run_dir / "workers" / wid
        wdir.mkdir(parents=True, exist_ok=True)
        with archive(wdir) as db:
            legacy_state = {
                "id": f"legacy-{wid}",
                "origin": provider.identity,
                "provider": provider.identity,
                "workspace": {"kind": "git", "workdir": "/app"},
                "git_commit_short": "legacy0",
                "phase": "model",
                "task_id": "step:3:03-finalize-feature",
                "step_index": 3,
                "tasks": ["# Step 3"],
                "draft_paths": [],
                "pinned_task_context": legacy_contaminated_pinned,
                "messages": [
                    {"role": "system", "content": "system"},
                    {
                        "role": "user",
                        "content": f"{legacy_contaminated_pinned}\n\n{existing_summary}\n\n{existing_snapshot}",
                    },
                    {"role": "assistant", "content": f"Prior work before HOLD: {preserved_tail_marker}"},
                    {"role": "user", "content": "Continue step 3."},
                ],
                "pending_hash": None,
                "last_prompt_tokens": 0,
                "last_prompt_msg_count": 0,
                "tier1_fold_frontier": 0,
                "reasoning_summary_disabled": False,
                "active_tool": None,
                "queue": [],
                "answer": None,
                "logical_id": f"lid-{wid}",
                "portable_for": None,
                "pause": str(PauseReason.USAGE_LIMIT),
                "turns": 4,
                "compaction_tier1_count": 0,
                "compaction_tier2_count": 1,
                "compaction_tokens": 100,
                "total_tokens": 500,
                "warnings": [],
            }
            checkpoint(db, legacy_state, "usage_limit", {"legacy": True})

    captured: dict[str, list[dict[str, Any]]] = {"w1": [], "w2": [], "w3": []}
    orch_box: dict[str, Any] = {}

    def _factory(wid: str):
        def _send(_p: Provider, _sid: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
            parsed = json.loads(body)
            captured[wid].append({"body": parsed, "raw": body})
            _ok_usage(obs)
            board = orch_box["orch"]._board
            bs = board.summary()
            if bs.verifier_id == wid and not bs.finalized and bs.acceptance_epoch > 0:
                return _tool_call_msg(f"{wid}-fin", f'board finalize --epoch {bs.acceptance_epoch} -m "legacy ok"')
            return _tool_call_msg(f"{wid}-ready", f'board ready -m "{wid} ready"')

        return _send

    orch = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task_dir,
            run_dir=run_dir,
            arm=Arm.GIT,
            run_id=run_id,
            mode=RunMode.FREE_COLLAB,
            provider=provider,
            transport_factory=_factory,
            wall_timeout_sec=30.0,
            watchdog_interval_sec=0.05,
            wait=lambda _: None,
            max_steps=3,
            resume=True,
        ),
        adapter=adapter,
    )
    orch_box["orch"] = orch
    res = orch.run()
    assert res.run_state.status == RunStatus.COMPLETED
    # The board already opened step 3. Legacy scores without receipts stay unverified.
    assert res.multi_step_summary["pending_steps"] == 2
    assert res.multi_step_summary["chain_mean_reward"] is None
    assert res.multi_step_summary["full_chain_pass"] is None
    assert all(row["reward"] is None for row in res.multi_step_summary["steps"][:2])
    # Operator sovereignty: legacy config emits warning instead of hard-blocking
    assert any(w.code == "team_delivery_legacy" for w in orch._warnings)

    for wid in ("w1", "w2", "w3"):
        assert captured[wid], f"Expected resumed request for {wid}"
        first_req = captured[wid][0]
        msgs = _extract_wire_messages(first_req["body"], protocol)
        pinned_blk, summary_blk, _snap_blk = _split_handoff_blocks(str(msgs[1]["content"]))
        # Rebuilt from revealed Step 1-3 source: clean persistent block, literal finalize preserved!
        assert pinned_blk.startswith(ORIGINAL_TASK_HEADER)
        assert "Previously disclosed steps: Step 1: 01-init; Step 2: 02-middle." in pinned_blk
        assert "# Task: hygiene-chain — Step 3: 03-finalize-feature" in pinned_blk
        assert STEP3_LITERAL_FINALIZE_PHRASE in pinned_blk
        assert "## Expected Deliverables" in pinned_blk
        assert "Current board status" not in pinned_blk
        assert STEP1_NOTE_SENTINEL not in pinned_blk
        assert STEP1_FINALIZE_SUMMARY not in pinned_blk
        assert "board finalize --epoch 1" not in pinned_blk
        assert STEP4_UNREVEALED_SENTINEL not in first_req["raw"]
        # Existing session history & tail were NOT wiped!
        assert "PRESERVED_PRIOR_SESSION_CONTEXT_MARKER" in summary_blk
        assert preserved_tail_marker in first_req["raw"]


# ---------------------------------------------------------------------------
# 4. D1/D2 Staging, Retry, Compaction Retry, & HOLD Regression (Both Protocols)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
def test_d1_d2_staging_retry_compaction_retry_and_hold_with_rebuilt_pinned_context(
    tmp_path: Path,
    protocol: str,
) -> None:
    """Verify D1/D2 redelivery, zero duplicates, ack cursors, and zero extra refresh calls across failures."""
    with FreeCollabBoardService(tmp_path, worker_ids=("w1", "w2", "w3"), run_id="r-d1d2") as board:
        board.post_note(STEP1_NOTE_SENTINEL, worker_id="w2")
        board.open_next_step(2, step_name="02-middle", trunk_version="pub:1", advance_cursors=True)
        seq_a = board.post_note("STEP2_UNACKED_A", worker_id="w2").event_seq
        seq_b = board.post_note("STEP2_UNACKED_B", worker_id="w3").event_seq
        pub_seq = int(board.record_trunk_publish("w2", "pub:2", summary="s2 pub")["event_seq"])

        spec = SimpleNamespace(slug="d1d2-task", workdir="/app", instruction_text="")
        pinned_clean = build_persistent_task_context(
            spec,
            workers_count=3,
            step_index=2,
            step_name="02-middle",
            instruction_text=STEP3_LITERAL_FINALIZE_PHRASE,
            prior_steps=[(1, "01-init")],
        )
        delivery = _TeamDelivery(board, "r-d1d2", "w1", 2)
        provider = _make_provider(protocol)
        ws = LocalToolWorkspace(tmp_path, trace_enabled=False)

        turn_bodies: list[str] = []
        compact_bodies: list[str] = []
        seq_after_box: dict[str, int | None] = {"seq": None}

        def _send(_p: Provider, _s: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
            parsed = json.loads(body)
            if _is_compaction_request(parsed, protocol):
                compact_bodies.append(body)
                # Compaction must NOT consume or ack pending team_updates
                assert seq_after_box["seq"] is not None
                assert not board.has_acked_event("w1", seq_after_box["seq"])
                assert "STEP2_AFTER_COMPACT_RETRY" not in body
                return _ok_summary_response(obs)

            turn_bodies.append(body)
            n = len(turn_bodies)
            if n == 1:
                # Fail with transient error after freeze; post another note before retry
                assert not board.has_acked_event("w1", seq_a)
                raise ProviderError("transient", "transient fail")
            if n == 2:
                # Retry replays EXACT frozen wire body
                assert body == turn_bodies[0]
                _ok_usage(obs)
                return _tool_call_msg("t1", "echo ok")
            if n == 3:
                # After first turn succeeded, seq_a, seq_b, pub_seq are acked!
                assert board.has_acked_event("w1", seq_a)
                assert board.has_acked_event("w1", seq_b)
                assert board.has_acked_event("w1", pub_seq)
                _ok_usage(obs)
                return _tool_call_msg("t2", "echo ok-2")
            if n == 4:
                # Now len(messages) > 4: post a new note and fail with context_length -> compaction retry!
                seq_after_box["seq"] = board.post_note("STEP2_AFTER_COMPACT_RETRY", worker_id="w2").event_seq
                raise ProviderError("context_length", "context too long")
            if n == 5:
                # Hit HOLD on post-compaction turn BEFORE it succeeds
                assert seq_after_box["seq"] is not None
                assert not board.has_acked_event("w1", seq_after_box["seq"])
                raise GoUsageLimitError("hold after compaction retry")
            _ok_usage(obs)
            return {"role": "assistant", "content": "done"}

        # First run: transient retry -> tool -> context_length compaction -> HOLD
        st1 = run_session(
            tmp_path / "sess",
            provider,
            ws,
            "Begin step 2.",
            transport=_send,
            wait=lambda _: None,
            turn_delivery=delivery,
            pinned_task_context=pinned_clean,
            snapshot_callback=lambda: build_pf_workspace_snapshot(
                lambda: "clean",
                board_list_fn=lambda: render_free_board_compaction_status(board, worker_id="w1").strip(),
                board_section_title="board status",
            ),
            compact_tail_tokens=0,
            step_index=2,
        )
        assert st1["pause"] == str(PauseReason.USAGE_LIMIT)
        assert len(compact_bodies) == 1

        # Resume after HOLD: frozen post-compaction request replays verbatim and delivers STEP2_AFTER_COMPACT_RETRY!
        st2 = run_session(
            tmp_path / "sess",
            provider,
            ws,
            None,
            transport=_send,
            wait=lambda _: None,
            turn_delivery=delivery,
            pinned_task_context=pinned_clean,
            snapshot_callback=lambda: build_pf_workspace_snapshot(
                lambda: "clean",
                board_list_fn=lambda: render_free_board_compaction_status(board, worker_id="w1").strip(),
                board_section_title="board status",
            ),
            compact_tail_tokens=0,
            step_index=2,
        )
        assert st2["phase"] == "complete"
        assert len(turn_bodies) == 6
        assert turn_bodies[5] == turn_bodies[4]  # exact frozen replay after HOLD

        # Verify final outbound request has clean persistent block, no Step 1 note, and delivered new note once
        final_msgs = _extract_wire_messages(json.loads(turn_bodies[5]), protocol)
        pinned_blk, _sum_blk, snap_blk = _split_handoff_blocks(str(final_msgs[1]["content"]))
        assert pinned_blk == pinned_clean
        assert STEP3_LITERAL_FINALIZE_PHRASE in pinned_blk
        assert STEP1_NOTE_SENTINEL not in pinned_blk
        assert STEP1_NOTE_SENTINEL not in snap_blk
        assert turn_bodies[5].count("STEP2_AFTER_COMPACT_RETRY") == 1
        # Already acked events were NOT re-sent as duplicate team_updates!
        assert "STEP2_UNACKED_A" not in turn_bodies[5]
        assert board.peek_team_updates("w1", 2) is None


def test_pinned_context_rebuild_preserves_d2_staged_snapshot_digest(tmp_path: Path) -> None:
    """Rebuilding `[Original Task Requirements]` in `messages[1]` keeps D2 snapshot proofs valid (zero dup)."""
    import hashlib

    with FreeCollabBoardService(tmp_path, worker_ids=("w1", "w2", "w3"), run_id="r-digest") as board:
        board.open_next_step(2, step_name="02-middle", trunk_version="pub:1", advance_cursors=True)
        note_seq = board.post_note("LIVE_STEP2_NOTE_IN_SNAPSHOT", worker_id="w2").event_seq
        snap_text = render_free_board_compaction_status(board, worker_id="w1").strip()
        assert "LIVE_STEP2_NOTE_IN_SNAPSHOT" in snap_text

        old_pinned = (
            f"{ORIGINAL_TASK_HEADER}\n\n# Step 2: old\n\n"
            f"Current board status (`board status`):\n```text\n{STEP1_NOTE_SENTINEL}\n```"
        )
        new_pinned = build_persistent_task_context(
            SimpleNamespace(slug="digest-demo", workdir="/app", instruction_text=""),
            workers_count=3,
            step_index=2,
            step_name="02-middle",
            instruction_text=STEP3_LITERAL_FINALIZE_PHRASE,
            prior_steps=[(1, "01-init")],
        )
        summary = (
            f"{_COMPACTION_SUMMARY_HEADER}\n## 当前目标与进展\n- ok\n\n"
            "## 已完成改动与产物\n- a\n\n## 已验证通过与失败项\n- b\n\n"
            "## 已排除的死胡同与约束\n- c\n\n## 未决问题与下一步\n- d"
        )
        old_msg1 = f"{old_pinned}\n\n{summary}\n\n{_WORKSPACE_SNAPSHOT_HEADER}\n{snap_text}"
        old_digest = hashlib.sha256(old_msg1.encode()).hexdigest()

        provider = _make_provider("chat_completions")
        delivery = _TeamDelivery(board, "r-digest", "w1", 2)
        sess_dir = tmp_path / "sess"
        with archive(sess_dir) as db:
            saved = {
                "id": "s-digest",
                "origin": provider.identity,
                "provider": provider.identity,
                "workspace": {"kind": "LocalToolWorkspace", "workdir": str(tmp_path)},
                "git_commit_short": None,
                "phase": "model",
                "step_index": 2,
                "tasks": ["step2"],
                "draft_paths": [],
                "pinned_task_context": old_pinned,
                "delivery_scope": dict(delivery.scope),
                "delivery_staged": {str(note_seq): ["snapshot", old_digest, None]},
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": old_msg1},
                    {"role": "assistant", "content": "working"},
                    {"role": "user", "content": "continue"},
                ],
                "pending_hash": None,
                "last_prompt_tokens": 0,
                "last_prompt_msg_count": 0,
                "tier1_fold_frontier": 0,
                "reasoning_summary_disabled": False,
                "active_tool": None,
                "queue": [],
                "answer": None,
                "logical_id": "lid-digest",
                "portable_for": None,
                "pause": str(PauseReason.USAGE_LIMIT),
                "turns": 1,
                "compaction_tier1_count": 0,
                "compaction_tier2_count": 1,
                "compaction_tokens": 100,
                "total_tokens": 200,
                "warnings": [],
            }
            checkpoint(db, saved, "usage_limit", {})

        bodies: list[str] = []

        def _send(_p: Provider, _s: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
            bodies.append(body)
            _ok_usage(obs)
            return {"role": "assistant", "content": "done"}

        st = run_session(
            sess_dir,
            provider,
            LocalToolWorkspace(tmp_path, trace_enabled=False),
            None,
            transport=_send,
            wait=lambda _: None,
            turn_delivery=delivery,
            pinned_task_context=new_pinned,
            step_index=2,
        )
        assert st["phase"] == "complete"
        assert len(bodies) == 1
        # Rebuilt persistent block has zero Step 1 note, and LIVE_STEP2_NOTE_IN_SNAPSHOT appears ONCE (not duplicated!)
        assert STEP1_NOTE_SENTINEL not in bodies[0]
        assert STEP3_LITERAL_FINALIZE_PHRASE in bodies[0]
        assert bodies[0].count("LIVE_STEP2_NOTE_IN_SNAPSHOT") == 1
        assert "Team updates (step 2)" not in bodies[0]
        assert board.has_acked_event("w1", note_seq) is True


# ---------------------------------------------------------------------------
# 5. N=1 Multi-Step Direct Delivery & Compaction Symmetry (R11)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
def test_n1_multistep_direct_delivery_and_clean_persistent_context(
    tmp_path: Path,
    arm: Arm,
    protocol: str,
) -> None:
    """Verify N=1 multi-step keeps direct delivery, zero board copy, and clean persistent block across Tier 2."""
    task_dir, seed_dir = _make_4step_fixture(tmp_path)
    run_dir = tmp_path / f"n1-{arm.value}-{protocol}"
    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_always_pass_verifier)

    spec = adapter.load_task(task_dir)
    sys_prompt = build_single_agent_system_prompt(arm)
    assert "board status" not in sys_prompt
    assert "board finalize" not in sys_prompt

    assert spec.multi_step is not None
    steps = spec.multi_step.steps[:3]
    sess_dir = run_dir / "session"
    ws = LocalToolWorkspace(tmp_path, trace_enabled=False)
    provider = _make_provider(protocol)
    sent_bodies: list[dict[str, Any]] = []
    prior_steps: list[tuple[int, str]] = []

    for st in steps:
        instr = st.read_instruction()
        if st.index == 1:
            prompt = build_single_agent_task_prompt(
                spec, step_index=st.index, step_name=st.name, instruction_text=instr
            )
        else:
            prompt = build_single_agent_step_prompt(
                slug=spec.slug,
                workdir=spec.workdir,
                deliverables_block=spec.workdir,
                step_index=st.index,
                step_name=st.name,
                instruction_text=instr,
                workdir_updated=True,
            )
        pinned = build_single_agent_persistent_context(
            spec,
            step_index=st.index,
            step_name=st.name,
            instruction_text=instr,
            prior_steps=prior_steps,
        )

        step_turn = {"n": 0}

        def _send(
            _p: Provider,
            _s: str,
            body: str,
            obs: dict[str, Any],
            *,
            _step_turn: dict[str, int] = step_turn,
            _st_idx: int = st.index,
        ) -> dict[str, Any]:
            parsed = json.loads(body)
            if _is_compaction_request(parsed, protocol):
                return _ok_summary_response(obs)
            sent_bodies.append(parsed)
            _step_turn["n"] += 1
            _ok_usage(obs, prompt_tokens=5_000 if _step_turn["n"] == 1 else 120)
            if _step_turn["n"] == 1:
                return _tool_call_msg(f"n1-s{_st_idx}", f"echo step-{_st_idx}")
            return {"role": "assistant", "content": f"done step {_st_idx}"}

        run_session(
            sess_dir,
            provider,
            ws,
            prompt,
            task_id=f"step:{st.index}:{st.name}",
            step_index=st.index,
            system=sys_prompt,
            transport=_send,
            wait=lambda _: None,
            pinned_task_context=pinned,
            snapshot_callback=lambda: f"[Arm: {arm.value}]\nclean",
            compact_threshold_tokens=1_000,
        )
        prior_steps.append((st.index, st.name))

    with sqlite3.connect(sess_dir / "session.sqlite3") as conn:
        ckpt = json.loads(conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()[0])
    assert int(ckpt["compaction_tier2_count"]) >= 2
    saved_pinned = str(ckpt["pinned_task_context"])
    assert saved_pinned.startswith(ORIGINAL_TASK_HEADER)
    assert "Previously disclosed steps: Step 1: 01-init; Step 2: 02-middle." in saved_pinned
    assert STEP3_LITERAL_FINALIZE_PHRASE in saved_pinned
    assert "Additional starter files" not in saved_pinned
    assert "Peer Collaboration" not in saved_pinned
    assert "board ready" not in saved_pinned
    assert STEP4_UNREVEALED_SENTINEL not in saved_pinned

    # Verify final outbound request in Step 3 has clean persistent block & zero board copy
    last_msgs = _extract_wire_messages(sent_bodies[-1], protocol)
    pinned_blk, _sum_blk, _snap_blk = _split_handoff_blocks(str(last_msgs[1]["content"]))
    assert pinned_blk == saved_pinned
    assert "### board" not in str(last_msgs[1]["content"])
    assert replace(provider, model="test-model").model == "test-model"
