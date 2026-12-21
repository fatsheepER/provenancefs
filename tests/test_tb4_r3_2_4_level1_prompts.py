"""TB4-R3-2.4 acceptance & regression suite: unified Level 1 prompts, N=1 baseline, and container CLI checks.

Covers every acceptance requirement in TB4-R3-2.4, TB4-R3-1.2, NOTE-527, VISION.md, and AGENTS.md:
1. Real assembled LLM HTTP request comparison across all 4 groups (N=1 Git, N=1 PF, N=3 Git, N=3 PF)
   under both `chat_completions` (DeepSeek) and `responses` (GPT) protocols via real `run_session()`.
2. Zero task-leakage audit scanning all 51 Terminal-Bench tasks, all 69 Multi-step-SWE chains, and
   historical task-specific fingerprints across EVERY model-visible text surface.
3. Zero claim-board, `[INTEGRATION]`, `[shared]`, and prescriptive/single-arm strategy residue in
   N=1 and N=3 free-collab prompts, compaction templates, snapshots, and CLI help/hints; while
   preserving legacy `claim-board` prompt paths and legacy compaction heading parsing.
4. N=1 single-agent zero-board isolation & direct active-workspace delivery (zero `git commit` or
   `pf publish` required, zero `board.sqlite3`, zero `board` binary) on both Git and PF arms.
5. Post-compaction recovery across all 4 groups verifying neutral section 0 (`当前目标与进展`),
   verbatim preservation of `system` (Level 1 Tool Reference) & `[Original Task Requirements]`,
   free-collab `### board status` vs N=1 zero-board snapshots, and default 16K verbatim tail.
6. Real Docker container (`swe-milestone-preflight/busybox:1.37.0`) CLI availability verification
   for EVERY Git command (`status -sb`, `diff`, `diff --cached`, `log --oneline`, `show`, `ls-files`,
   `add`, `commit`, `.gitignore`, 3-way `restore` & `--source=HEAD`, `stash`/`stash pop`,
   `archive | tar`, `-C /app` workspace mapping, `fetch`, `pull`, `merge`, `pull --rebase --autostash`,
   `push`, conflict `--theirs`/`--abort`) and EVERY PF command (`status`, `status --all`, `diff`,
   `diff path@vA path@vB`, `log`, `log --dead-ends`, `show`, `cat`, `publish`, `sync` with drafts,
   `sync` conflict `--ours`/`--theirs` + positional-arg exit 2, `discard`, `note`, `impact`, `check`
   non-blocking stale, `pf.toml`, `run --check`, `run --at-base` isolated baseline).
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pf_core.cli import (
    _BOARD_MISUSE_HINT,
    _GLOBAL_FLAGS_HINT,
    _SUB_HELP,
    _TOP_HELP,
    _UNKNOWN_COMMAND_HINT,
    PFCliDispatcher,
)
from pf_core.contracts import (
    CONTAINER_BIN_DIR,
    PF_RPC_DIR,
    PF_RPC_SOCK,
    PF_RPC_SOCK_ENV,
    PF_SESSION_ENV,
    PF_WORKSPACE_ROOT_ENV,
)
from pf_core.mount import MountedSession, ensure_private_mount_parent, is_user_allow_other_enabled
from pf_core.rpc import PFRpcServer
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.results import VerificationResult
from pf_plugins.harbor.spec import ArtifactSpec
from pf_runner.board import BoardService
from pf_runner.compaction import (
    _COMPACTION_SYSTEM_PROMPT,
    COMPACTION_SECTION_TITLES,
    LEGACY_COMPACTION_SECTION_TITLES,
    build_git_workspace_snapshot,
    build_pf_workspace_snapshot,
    compact_tier2,
    parse_five_section_summary,
)
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    DEFAULT_COMPACT_TAIL_TOKENS,
    Arm,
    BoardProtocol,
)
from pf_runner.free_board import FREE_BOARD_SUBCOMMANDS, FreeCollabBoardService, format_free_help_text
from pf_runner.git_runtime import (
    GIT_EVENTS_FILENAME,
    GIT_RPC_DIR,
    GitRpcServer,
    GitRuntime,
    _prepare_git_bin_dir,
    _rewrite_container_dash_c,
    _run_host_git,
    _worker_git_env,
    build_git_workspace_prompt,
)
from pf_runner.host_archive import archive, encode
from pf_runner.host_loop import LocalToolWorkspace, run_session
from pf_runner.host_provider import Provider
from pf_runner.level1_prompts import (
    LEVEL1_PROMPT_VERSION,
    ORIGINAL_TASK_HEADER,
    assemble_group_initial_messages,
    build_free_collab_all_waiting_nudge_prompt,
    build_free_collab_empty_reply_prompt,
    build_free_collab_review_prompt,
    build_free_collab_step_prompt,
    build_free_collab_task_prompt,
    build_free_collab_wakeup_prompt,
    build_level1_system_prompt,
    build_level1_workspace_reference,
    build_pinned_task_context,
    build_shared_collaboration_boundary,
)
from pf_runner.orchestrator import RunConfig
from pf_runner.pf_runtime import PFRuntime, _LockedDispatcher, build_pf_workspace_prompt
from pf_runner.single_agent import (
    SINGLE_AGENT_WORKER_ID,
    SingleAgentConfig,
    _init_git_single_workspace,
    _prepare_git_single_bin_dir,
    _prepare_pf_single_bin_dir,
    run_single_agent,
)
from pf_runner.single_prompts import (
    build_fork_continuation_handoff,
    build_post_fork_system_prompt,
    build_single_agent_system_prompt,
    build_single_agent_task_prompt,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_BUILD_DIR = REPO_ROOT / "native" / "build"
PYTHONLESS_IMAGE = "swe-milestone-preflight/busybox:1.37.0"
TERMINAL_BENCH_TASKS_DIR = Path.home() / "codes" / "terminal-bench" / "tasks"
MULTI_STEP_TASKS_DIR = Path.home() / "codes" / "Multi-step-SWE" / "tasks"


def _has_docker_image(image: str) -> bool:
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        return proc.returncode == 0
    except OSError:
        return False


def _has_fuse_and_docker() -> bool:
    return (
        _has_docker_image(PYTHONLESS_IMAGE)
        and Path("/dev/fuse").exists()
        and shutil.which("fusermount3") is not None
        and (NATIVE_BUILD_DIR / "pf").is_file()
        and (NATIVE_BUILD_DIR / "pf-fsop").is_file()
        and (NATIVE_BUILD_DIR / "pf-trace").is_file()
    )


def _synthetic_spec(tmp_path: Path) -> Any:
    task_dir = tmp_path / "synthetic-task"
    task_dir.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        slug="synthetic-demo",
        task_dir=task_dir,
        instruction_text=(
            "Implement the requested command-line processor in the workspace, "
            "handle malformed input gracefully, and ensure all unit checks pass."
        ),
        workdir="/app",
        artifacts=(ArtifactSpec(source="/app/out/result.txt"),),
    )


def _mock_chat_provider(**kwargs: Any) -> Provider:
    return replace(
        Provider.opencode_deepseek_v41_flash(**kwargs),
        endpoint="https://example.invalid/v1/chat/completions",
    )


def _mock_responses_provider(**kwargs: Any) -> Provider:
    return replace(
        Provider.openai_gpt_62_sol(**kwargs),
        endpoint="https://example.invalid/v1/responses",
    )


def _make_tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, separators=(",", ":"))},
    }


def _collect_benchmark_slugs() -> list[str]:
    slugs: set[str] = {
        "react-lead-form",
        "production-planning",
        "rs-archive-clone",
        "biped-contact-dynamics",
        "retro-console-soc",
        "wal-recovery-ordering",
        "batched-eval-parity",
        "data-anonymization",
        "distributed-dedup",
        "live-database-cutover",
        "ontology-kg-querying",
        "session-window-debug",
        "jax-speedrun-gpu",
        "ks-solver-cpp",
        "lake-temp-glm",
        "satb-audio-transcription",
        "21-py-packaging-to-lockfiles",
        "react-classes-to-19",
    }
    if TERMINAL_BENCH_TASKS_DIR.is_dir():
        for entry in sorted(TERMINAL_BENCH_TASKS_DIR.iterdir()):
            if entry.is_dir() and not entry.name.startswith("."):
                slugs.add(entry.name)
    if MULTI_STEP_TASKS_DIR.is_dir():
        for entry in sorted(MULTI_STEP_TASKS_DIR.iterdir()):
            if entry.is_dir() and not entry.name.startswith("."):
                slugs.add(entry.name)
    return sorted(slugs)


# ---------------------------------------------------------------------------
# 1. Real 4-group assembled LLM HTTP requests (Chat Completions & Responses)
# ---------------------------------------------------------------------------


def test_four_group_assembled_llm_requests_chat_and_responses(tmp_path: Path) -> None:
    """Drive real `run_session` across all 4 groups and audit the exact HTTP JSON payloads."""
    spec = _synthetic_spec(tmp_path)
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "README.md").write_text("seed\n", encoding="utf-8")

    groups = (
        ("n1_git", Arm.GIT, 1),
        ("n1_pf", Arm.PF, 1),
        ("n3_git", Arm.GIT, 3),
        ("n3_pf", Arm.PF, 3),
    )

    captured_chat: dict[str, dict[str, Any]] = {}
    captured_resp: dict[str, dict[str, Any]] = {}

    for label, arm, n_workers in groups:
        init_msgs = assemble_group_initial_messages(spec, arm=arm, workers_count=n_workers)
        sys_prompt = init_msgs[0]["content"]
        user_prompt = init_msgs[1]["content"]
        pinned = build_pinned_task_context(user_prompt)

        for proto_label, prov, store_map in (
            ("chat", _mock_chat_provider(), captured_chat),
            ("responses", _mock_responses_provider(), captured_resp),
        ):
            seen_bodies: list[dict[str, Any]] = []

            def _transport(
                _p: Provider,
                _sid: str,
                body: str,
                observed: dict[str, Any],
                _bucket: list[dict[str, Any]] = seen_bodies,
            ) -> dict[str, Any]:
                _bucket.append(json.loads(body))
                observed["http_status"] = 200
                observed["done"] = True
                observed["finish"] = "stop"
                observed["usage"] = {"prompt_tokens": 300, "completion_tokens": 20}
                return {"role": "assistant", "content": "ok"}

            ws = LocalToolWorkspace(ws_dir, trace_enabled=False)
            sess_dir = tmp_path / f"sess_{label}_{proto_label}"
            state = run_session(
                sess_dir,
                prov,
                ws,
                task=user_prompt,
                system=sys_prompt,
                pinned_task_context=pinned,
                transport=_transport,
                wait=lambda _s: None,
            )
            assert state["phase"] == "complete"
            assert len(seen_bodies) == 1
            store_map[label] = seen_bodies[0]

            # Verify archive persisted the exact messages in `session.sqlite3`.
            with sqlite3.connect(sess_dir / "session.sqlite3") as conn:
                archived_rows = conn.execute("SELECT json FROM body_messages ORDER BY id ASC").fetchall()
                archived_msgs = [json.loads(r[0]) for r in archived_rows]
                expected_sys_role = "developer" if proto_label == "responses" else "system"
                assert archived_msgs[0]["role"] == expected_sys_role
                assert archived_msgs[0]["content"] == sys_prompt
                assert archived_msgs[1]["role"] == "user"
                assert archived_msgs[1]["content"] == user_prompt

    # --- Chat Completions 4-group symmetry & structure ---
    # Same-N user messages are byte-for-byte identical across Git and PF.
    assert captured_chat["n1_git"]["messages"][1] == captured_chat["n1_pf"]["messages"][1]
    assert captured_chat["n3_git"]["messages"][1] == captured_chat["n3_pf"]["messages"][1]

    # Responses API 4-group symmetry & structure (`input[0]` developer = system, `input[1]` user).
    assert captured_resp["n1_git"]["input"][1] == captured_resp["n1_pf"]["input"][1]
    assert captured_resp["n3_git"]["input"][1] == captured_resp["n3_pf"]["input"][1]
    for label in ("n1_git", "n1_pf", "n3_git", "n3_pf"):
        assert captured_resp[label]["input"][0]["role"] == "developer"
        assert captured_resp[label]["input"][0]["content"] == captured_chat[label]["messages"][0]["content"]
        assert captured_resp[label]["input"][1]["content"] == captured_chat[label]["messages"][1]["content"]

    # Unified task objective across ALL 4 groups.
    for label in ("n1_git", "n1_pf", "n3_git", "n3_pf"):
        user_txt = captured_chat[label]["messages"][1]["content"]
        assert "# Task: synthetic-demo" in user_txt
        assert spec.instruction_text in user_txt
        assert "## Expected Deliverables" in user_txt
        assert "/app/out/result.txt" in user_txt
        assert "`/app`" in user_txt
        assert "`/tmp`" in user_txt

    # N=1 has ZERO multiplayer / board / trunk / finalize ceremony.
    for label in ("n1_git", "n1_pf"):
        combined = (
            captured_chat[label]["messages"][0]["content"]
            + "\n"
            + captured_chat[label]["messages"][1]["content"]
        )
        lowered = combined.lower()
        for forbidden in ("board", "peer", "trunk", "finalize", "worker 1 of", "in-flight", "pf sync", "pf note"):
            assert forbidden not in lowered, f"N=1 {label} unexpectedly contained {forbidden!r}"

    # N=3 free-collab has unified Peer Collaboration with all 6 board subcommands.
    for label in ("n3_git", "n3_pf"):
        user_txt = captured_chat[label]["messages"][1]["content"]
        assert "## Peer Collaboration" in user_txt
        assert "You are one of three peers." in user_txt
        for subcmd in FREE_BOARD_SUBCOMMANDS:
            assert f"board {subcmd}" in user_txt

    # Equal Level 1 bullet depth for same N across Git and PF.
    n1_git_sys = captured_chat["n1_git"]["messages"][0]["content"]
    n1_pf_sys = captured_chat["n1_pf"]["messages"][0]["content"]
    n3_git_sys = captured_chat["n3_git"]["messages"][0]["content"]
    n3_pf_sys = captured_chat["n3_pf"]["messages"][0]["content"]
    assert n1_git_sys.count("\n- ") == n1_pf_sys.count("\n- ")
    assert n3_git_sys.count("\n- ") == n3_pf_sys.count("\n- ")
    assert n3_git_sys.count("\n- ") > n1_git_sys.count("\n- ")

    # The PF reference explains file-scoped delivery separately from a team broadcast.
    assert "pf note" not in n3_git_sys
    assert "pf submit" not in n3_pf_sys
    file_notes = next(line for line in n3_pf_sys.splitlines() if line.startswith("- File notes:"))
    assert 'pf note <path> "<text>"' in file_notes
    assert 'pf publish -m "<message>" --note <path> "<text>"' in file_notes
    for example in ("design constraints", "cross-file invariants", "intentional breaking changes"):
        assert example in file_notes
    assert "Draft notes stay private until that version is published" in file_notes
    assert "automatically shows each peer the note once" in file_notes
    assert "next read or edit that path" in file_notes

    # Runtime workspace_prompt() returns Level 1 on free-collab and preserves legacy on claim-board.
    assert build_git_workspace_prompt(protocol=BoardProtocol.FREE_COLLAB) == build_level1_workspace_reference(
        Arm.GIT, workers_count=3
    )
    assert build_pf_workspace_prompt(protocol=BoardProtocol.FREE_COLLAB) == build_level1_workspace_reference(
        Arm.PF, workers_count=3
    )
    assert "[INTEGRATION]" in build_git_workspace_prompt(protocol=BoardProtocol.CLAIM_BOARD)
    assert "[INTEGRATION]" in build_pf_workspace_prompt(protocol=BoardProtocol.CLAIM_BOARD)
    assert LEVEL1_PROMPT_VERSION == "tb4-r3-level1.v2"


# ---------------------------------------------------------------------------
# 2. Zero task-leakage & zero claim-board/prescriptive/[shared] residue audit
# ---------------------------------------------------------------------------


def _collect_all_model_visible_surfaces(tmp_path: Path) -> dict[str, str]:
    spec = _synthetic_spec(tmp_path)
    surfaces: dict[str, str] = {
        "n1_git_system": build_single_agent_system_prompt(Arm.GIT),
        "n1_pf_system": build_single_agent_system_prompt(Arm.PF),
        "n1_task_prompt": build_single_agent_task_prompt(spec),
        "n1_post_fork_git_system": build_post_fork_system_prompt(Arm.GIT),
        "n1_post_fork_pf_system": build_post_fork_system_prompt(Arm.PF),
        "n1_fork_handoff": build_fork_continuation_handoff(),
        "n3_git_system": build_level1_system_prompt(Arm.GIT, workers_count=3),
        "n3_pf_system": build_level1_system_prompt(Arm.PF, workers_count=3),
        "n3_task_prompt": build_free_collab_task_prompt(spec, workers_count=3),
        "n3_shared_boundary": build_shared_collaboration_boundary(workdir="/app", workers_count=3),
        "n3_wakeup_prompt": build_free_collab_wakeup_prompt(
            reason="peer_note",
            events=[{"id": 5, "action": "note", "worker_id": "w2", "detail": {"body": "Module tests green"}}],
            notices=["Trunk updated"],
            board_snapshot="phase: running (step 1, seq 5)",
        ),
        "n3_all_waiting_nudge": build_free_collab_all_waiting_nudge_prompt(
            nudge_count=1, max_nudges=3, board_snapshot="phase: running (step 1, seq 5)"
        ),
        "n3_empty_reply": build_free_collab_empty_reply_prompt(
            worker_id="w1", board_snapshot="phase: running (step 1, seq 5)"
        ),
        "n3_review_prompt": build_free_collab_review_prompt(
            epoch=2, bound_trunk="pub:4", review_dir="/review/epoch-2", board_snapshot="phase: verifying"
        ),
        "n3_step_prompt": build_free_collab_step_prompt(
            step_index=2, step_name="Follow-up phase", instruction_text="Add validation option."
        ),
        "compaction_system_prompt": _COMPACTION_SYSTEM_PROMPT,
        "pf_top_help": _TOP_HELP,
        "pf_board_misuse_hint": _BOARD_MISUSE_HINT,
        "pf_unknown_cmd_hint": _UNKNOWN_COMMAND_HINT,
        "pf_global_flags_hint": _GLOBAL_FLAGS_HINT,
        "board_free_top_help": format_free_help_text(None),
    }
    for cmd, text in _SUB_HELP.items():
        surfaces[f"pf_sub_help_{cmd}"] = text
    for subcmd in FREE_BOARD_SUBCOMMANDS:
        surfaces[f"board_free_help_{subcmd}"] = format_free_help_text(subcmd)
    return surfaces


def test_zero_task_leakage_across_all_model_visible_surfaces(tmp_path: Path) -> None:
    """Scan all 51 Terminal-Bench slugs, 69 Multi-step-SWE chains, and historical paths."""
    surfaces = _collect_all_model_visible_surfaces(tmp_path)
    benchmark_slugs = _collect_benchmark_slugs()
    historical_fingerprints = (
        "submitlead",
        "lead_input",
        "lead_sources",
        "erp.db",
        "audit.log",
        "archive-clone",
        "retro-console",
        "wal_recovery",
        "biped_core",
        "solve.py",
        "rk4",
        "euler",
        "dbgw",
        "mes.sql",
    )

    for surface_name, text in surfaces.items():
        lowered = text.lower()
        for slug in benchmark_slugs:
            assert slug.lower() not in lowered, f"Benchmark slug {slug!r} leaked into {surface_name}"
        for fp in historical_fingerprints:
            assert fp not in lowered, f"Historical fingerprint {fp!r} leaked into {surface_name}"


def test_zero_claim_board_prescriptive_and_shared_residue(tmp_path: Path) -> None:
    """Verify zero claim-board, `[INTEGRATION]`, `[shared]`, or prescriptive copy in new surfaces."""
    surfaces = _collect_all_model_visible_surfaces(tmp_path)

    forbidden_universal = (
        "[integration]",
        "board claim",
        "board post",
        "board done",
        "board release",
        "board cancel",
        "board list",
        "3-6",
        "subtask",
        "without duplicating",
        "never overlap",
        "save tokens",
        "fewer files",
        "read fewer",
        "before every",
        "[shared]",
        "当前目标与子单",
        "reply briefly with no tool calls",
        "no remote push/pull",
        "must publish",
        "must commit",
        "required to publish",
        "required to commit",
        "unlike ",
        "scrolls off",
    )

    for surface_name, text in surfaces.items():
        lowered = text.lower()
        for bad in forbidden_universal:
            assert bad not in lowered, f"Forbidden phrase {bad!r} found in {surface_name}: {text!r}"

    # Verify N=1 specific surfaces have zero multiplayer terms.
    for n1_name in (
        "n1_git_system",
        "n1_pf_system",
        "n1_task_prompt",
        "n1_post_fork_git_system",
        "n1_post_fork_pf_system",
        "n1_fork_handoff",
    ):
        lowered = surfaces[n1_name].lower()
        for bad_n1 in ("board", "peer", "worker 1 of", "finalize", "trunk", "in-flight"):
            assert bad_n1 not in lowered, f"Multiplayer phrase {bad_n1!r} leaked into N=1 surface {n1_name}"


# ---------------------------------------------------------------------------
# 3. N=1 direct active-workspace delivery & zero-board isolation (Git & PF)
# ---------------------------------------------------------------------------


def test_n1_zero_board_direct_delivery_both_arms(tmp_path: Path) -> None:
    """Verify N=1 Git and N=1 PF run with zero board artifacts and deliver uncommitted/unpublished files."""
    spec = _synthetic_spec(tmp_path)
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "input.txt").write_text("raw-input\n", encoding="utf-8")

    stub_bins = tmp_path / "stub-bins"
    stub_bins.mkdir()
    for name in ("pf", "pf-fsop", "pf-trace", "board"):
        p = stub_bins / name
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(p, 0o755)

    seen_requests: dict[str, dict[str, Any]] = {}

    for arm in (Arm.GIT, Arm.PF):
        run_dir = tmp_path / f"run-n1-{arm.value}"
        calls = 0

        if arm == Arm.GIT:
            live_root = run_dir / "git-state" / "worktrees" / SINGLE_AGENT_WORKER_ID
        else:
            live_root = run_dir / "pf-state" / "mounts" / SINGLE_AGENT_WORKER_ID

        class _DirectWS:
            def __init__(self, root: Path, arm_val: Arm) -> None:
                self._root = root
                self._arm = arm_val
                self.identity = {"kind": "direct-test", "arm": arm_val.value}

            def compaction_status(self) -> str:
                return (
                    build_git_workspace_snapshot(lambda: "?? out/result.txt", board_list_fn=None)
                    if self._arm == Arm.GIT
                    else build_pf_workspace_snapshot(lambda: "session: w1 | drafts: 1", board_list_fn=None)
                )

            def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                if name == "write_file":
                    rel = str(arguments["path"]).lstrip("/")
                    target = self._root / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(str(arguments["content"]), encoding="utf-8")
                    return {"outcome": "ok", "path": rel}
                return {"outcome": "ok"}

        def _transport(
            _p: Provider,
            _sid: str,
            body: str,
            observed: dict[str, Any],
            _arm: Arm = arm,
        ) -> dict[str, Any]:
            nonlocal calls
            parsed = json.loads(body)
            if _arm.value not in seen_requests:
                seen_requests[_arm.value] = parsed
            calls += 1
            observed["http_status"] = 200
            observed["done"] = True
            if calls == 1:
                observed["finish"] = "tool_calls"
                observed["usage"] = {"prompt_tokens": 250, "completion_tokens": 30}
                return {
                    "role": "assistant",
                    "content": "Writing deliverable directly.",
                    "tool_calls": [
                        _make_tool_call(
                            f"tc-{_arm.value}",
                            "write_file",
                            {"path": "out/result.txt", "content": f"delivered-{_arm.value}\n"},
                        )
                    ],
                }
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 300, "completion_tokens": 20}
            return {"role": "assistant", "content": "Completed directly without commit or publish."}

        # For PF arm with use_local_workspace=True, run only if /dev/fuse + fusermount3 available.
        if arm == Arm.PF and not (Path("/dev/fuse").exists() and shutil.which("fusermount3")):
            continue

        result = run_single_agent(
            spec.task_dir,
            arm,
            run_dir,
            run_id=f"TB4-R3-2.4-demo-n1-{arm.value.upper()}-001",
            model="deepseek-v4.1-flash",
            provider=_mock_chat_provider(),
            native_bin_dir=stub_bins,
            use_local_workspace=True,
            seed_dir_override=seed_dir,
            workspace_override=_DirectWS(live_root, arm),
            spec=spec,
            transport=_transport,
            verifier_fn=lambda d, _a=arm: VerificationResult(
                reward=1.0
                if (d / "out" / "result.txt").read_text(encoding="utf-8").strip() == f"delivered-{_a.value}"
                else 0.0,
                verified=True,
                exit_code=0,
            ),
            git_commit_short="8242364",
            git_dirty=False,
        )

        assert result.summary.outcome.reward == 1.0
        assert not (run_dir / BOARD_DB_FILENAME).exists()
        assert not (run_dir / "runtime" / "bin" / "board").exists()
        if arm == Arm.GIT:
            assert not (run_dir / "runtime" / "bin" / "pf").exists()
            assert not (run_dir / "runtime" / "bin" / "pf-trace").exists()
        assert (run_dir / "final-workspace" / "out" / "result.txt").read_text(encoding="utf-8").strip() == (
            f"delivered-{arm.value}"
        )

    if "git" in seen_requests and "pf" in seen_requests:
        assert seen_requests["git"]["messages"][1] == seen_requests["pf"]["messages"][1]
        assert "Workspace Tool Reference (Git)" in seen_requests["git"]["messages"][0]["content"]
        assert "Workspace Tool Reference (PF)" in seen_requests["pf"]["messages"][0]["content"]


# ---------------------------------------------------------------------------
# 4. Post-compaction recovery & default 16K verbatim tail across all 4 groups
# ---------------------------------------------------------------------------


def test_four_group_post_compaction_recovery_and_default_16k_tail(tmp_path: Path) -> None:
    """Verify default 16K tail, neutral compaction headings, legacy parsing, and 4-group snapshots."""
    # Verify default 16,000-token tail contract everywhere.
    assert DEFAULT_COMPACT_TAIL_TOKENS == 16_000
    assert Provider.opencode_deepseek_v41_flash().compact_tail_tokens == 16_000
    assert Provider.openai_gpt_62_sol().compact_tail_tokens == 16_000
    assert SingleAgentConfig.__dataclass_fields__["compact_tail_tokens"].default == 16_000
    assert RunConfig.__dataclass_fields__["compact_tail_tokens"].default == 16_000

    # Verify neutral section 0 AND backward-compatible parsing of legacy `当前目标与子单`.
    assert COMPACTION_SECTION_TITLES[0] == "当前目标与进展"
    assert LEGACY_COMPACTION_SECTION_TITLES[0] == "当前目标与子单"
    assert "当前目标与子单" not in _COMPACTION_SYSTEM_PROMPT
    assert "## 当前目标与进展" in _COMPACTION_SYSTEM_PROMPT

    legacy_raw = (
        "## 当前目标与子单\n- Legacy goal item\n\n"
        "## 已完成改动与产物\n- src/core.py\n\n"
        "## 已验证通过与失败项\n- pytest ok\n\n"
        "## 已排除的死胡同与约束\n- none\n\n"
        "## 未决问题与下一步\n- finish\n"
    )
    parsed_legacy = parse_five_section_summary(legacy_raw)
    assert parsed_legacy["当前目标与进展"] == "- Legacy goal item"
    assert parsed_legacy["已完成改动与产物"] == "- src/core.py"

    # Build ~30K-token transcript and run real Tier-2 compaction across all 4 groups.
    spec = _synthetic_spec(tmp_path)
    provider = _mock_chat_provider()

    def _make_history(sys_prompt: str, user_prompt: str) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        for idx in range(1, 11):
            cid = f"call_{idx}"
            msgs.append(
                {
                    "role": "assistant",
                    "content": f"Step {idx} analysis.",
                    "tool_calls": [_make_tool_call(cid, "bash", {"command": f"echo turn-{idx}"})],
                }
            )
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": encode({"exit_code": 0, "output": f"TURN_{idx}_HEAD " + ("X" * 11_800) + f" TURN_{idx}_TAIL"}),
                }
            )
        return msgs

    def _mock_compact_transport(_p: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        parsed = json.loads(body)
        assert "## 当前目标与进展" in parsed["messages"][0]["content"]
        assert "当前目标与子单" not in parsed["messages"][0]["content"]
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 4_000, "completion_tokens": 200}
        return {
            "role": "assistant",
            "content": (
                "## 当前目标与进展\n- Implement synthetic-demo\n\n"
                "## 已完成改动与产物\n- Updated processor module\n\n"
                "## 已验证通过与失败项\n- Smoke check passed\n\n"
                "## 已排除的死胡同与约束\n- Avoided invalid flag\n\n"
                "## 未决问题与下一步\n- Finalize verification\n"
            ),
        }

    # Also test real GitRuntime.compaction_snapshot & PFRuntime.compaction_snapshot in free-collab vs legacy.
    free_board_db = tmp_path / "free-board" / BOARD_DB_FILENAME
    legacy_board_db = tmp_path / "legacy-board" / BOARD_DB_FILENAME
    with (
        FreeCollabBoardService(free_board_db, worker_ids=("w1", "w2", "w3")) as free_board,
        BoardService(legacy_board_db) as legacy_board,
    ):
        free_board.post_note("API ready on trunk", worker_id="w2")

        adapter = HarborAdapter()
        board_rpc_dir = tmp_path / "board-rpc"
        board_rpc_dir.mkdir(exist_ok=True)
        git_rt_free = GitRuntime(
            spec=spec,
            adapter=adapter,
            run_dir=tmp_path / "rt-git-free",
            run_id="TB4-R3-2.4-demo-n3-Git-001",
            board=free_board,
            board_rpc_dir=board_rpc_dir,
        )
        pf_rt_free = PFRuntime(
            spec=spec,
            adapter=adapter,
            run_dir=tmp_path / "rt-pf-free",
            run_id="TB4-R3-2.4-demo-n3-PF-001",
            board=free_board,
            board_rpc_dir=board_rpc_dir,
        )
        git_rt_legacy = GitRuntime(
            spec=spec,
            adapter=adapter,
            run_dir=tmp_path / "rt-git-legacy",
            run_id="TB4-R2-0.0-Git-001",
            board=legacy_board,
            board_rpc_dir=board_rpc_dir,
        )
        pf_rt_legacy = PFRuntime(
            spec=spec,
            adapter=adapter,
            run_dir=tmp_path / "rt-pf-legacy",
            run_id="TB4-R2-0.0-PF-001",
            board=legacy_board,
            board_rpc_dir=board_rpc_dir,
        )

        # Verify workspace_prompt() switches cleanly by protocol_mode!
        assert git_rt_free.workspace_prompt() == build_level1_workspace_reference(Arm.GIT, workers_count=3)
        assert pf_rt_free.workspace_prompt() == build_level1_workspace_reference(Arm.PF, workers_count=3)
        assert "[INTEGRATION]" in git_rt_legacy.workspace_prompt()
        assert "[INTEGRATION]" in pf_rt_legacy.workspace_prompt()

        # Verify compaction_snapshot() uses `### board status` for free-collab and `### board list` for legacy!
        git_free_snap = git_rt_free.compaction_snapshot("w1")
        pf_free_snap = pf_rt_free.compaction_snapshot("w1")
        assert "### board status" in git_free_snap
        assert "### board status" in pf_free_snap
        assert "### board list" not in git_free_snap
        assert "### board list" not in pf_free_snap
        assert "(no board tasks)" not in git_free_snap
        assert "(no board tasks)" not in pf_free_snap
        assert "API ready on trunk" in git_free_snap
        assert "API ready on trunk" in pf_free_snap

        git_legacy_snap = git_rt_legacy.compaction_snapshot("w1")
        pf_legacy_snap = pf_rt_legacy.compaction_snapshot("w1")
        assert "### board list" in git_legacy_snap
        assert "### board list" in pf_legacy_snap

        group_snapshots = {
            "n1_git": lambda: build_git_workspace_snapshot(lambda: " M proc.py", board_list_fn=None),
            "n1_pf": lambda: build_pf_workspace_snapshot(lambda: "session: w1 | drafts: 1", board_list_fn=None),
            "n3_git": lambda: git_rt_free.compaction_snapshot("w1"),
            "n3_pf": lambda: pf_rt_free.compaction_snapshot("w1"),
        }

        for label, arm, n_workers in (
            ("n1_git", Arm.GIT, 1),
            ("n1_pf", Arm.PF, 1),
            ("n3_git", Arm.GIT, 3),
            ("n3_pf", Arm.PF, 3),
        ):
            init_msgs = assemble_group_initial_messages(spec, arm=arm, workers_count=n_workers)
            sys_prompt = init_msgs[0]["content"]
            user_prompt = init_msgs[1]["content"]
            pinned = build_pinned_task_context(user_prompt)
            history = _make_history(sys_prompt, user_prompt)

            with archive(tmp_path / f"compact_{label}") as db:
                res = compact_tier2(
                    history,
                    provider,
                    session_id=f"s-{label}",
                    db=db,
                    snapshot_callback=group_snapshots[label],
                    tail_tokens=DEFAULT_COMPACT_TAIL_TOKENS,
                    transport=_mock_compact_transport,
                    pinned_task_context=pinned,
                )

            # 1. System prompt (with Level 1 Tool Reference) survives verbatim.
            assert res.messages[0] == {"role": "system", "content": sys_prompt}
            # 2. Pinned task requirements + neutral 5-section summary + snapshot in single user msg.
            handoff_user = res.messages[1]["content"]
            assert ORIGINAL_TASK_HEADER in handoff_user
            assert spec.instruction_text in handoff_user
            assert "## 当前目标与进展" in handoff_user
            assert "当前目标与子单" not in handoff_user
            assert "[Host Objective Workspace Snapshot]" in handoff_user
            if n_workers == 1:
                assert "### board" not in handoff_user
            else:
                assert "### board status" in handoff_user
                assert "### board list" not in handoff_user
            # 3. Default 16K verbatim tail preserved without splitting tool groups.
            raw_tail = res.messages[2:]
            assert len(raw_tail) >= 4
            assert raw_tail[0]["role"] == "assistant"
            assert 8_000 <= res.tail_tokens_est <= DEFAULT_COMPACT_TAIL_TOKENS
            assert "TURN_10_TAIL" in raw_tail[-1]["content"]


# ---------------------------------------------------------------------------
# 5. Real container Git Level 1 command availability & RPC boundary check
# ---------------------------------------------------------------------------


def test_git_rpc_dash_c_rewrite_helper_unit(tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    (wt / "src").mkdir(parents=True)
    assert _rewrite_container_dash_c(["-C", "/app", "status"], container_workdir="/app", worktree_dir=wt) == [
        "-C",
        str(wt.resolve()),
        "status",
    ]
    assert _rewrite_container_dash_c(["-C/app/src", "log"], container_workdir="/app", worktree_dir=wt) == [
        f"-C{(wt / 'src').resolve()}",
        "log",
    ]
    # Outside container_workdir and post-subcommand args are untouched.
    assert _rewrite_container_dash_c(["-C", "/tmp/other", "status"], container_workdir="/app", worktree_dir=wt) == [
        "-C",
        "/tmp/other",
        "status",
    ]
    assert _rewrite_container_dash_c(
        ["commit", "-m", "-C /app"], container_workdir="/app", worktree_dir=wt
    ) == ["commit", "-m", "-C /app"]


@pytest.mark.skipif(
    not (_has_docker_image(PYTHONLESS_IMAGE) and (NATIVE_BUILD_DIR / "pf").is_file()),
    reason="Docker busybox image or native/build/pf unavailable",
)
def test_real_container_git_level1_commands_and_rpc_boundaries(tmp_path: Path) -> None:
    """Verify every Git command referenced in Level 1 inside a real BusyBox container via GitRpcServer."""
    os.chmod(tmp_path, 0o755)
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "shared.txt").write_text("line1-seed\nline2-seed\n", encoding="utf-8")
    (seed_dir / "other.txt").write_text("other-seed\n", encoding="utf-8")

    git_state = tmp_path / "git-state"
    bare_dir, wt_repo, wt1 = _init_git_single_workspace(git_state, seed_dir, slug="synthetic-demo", worker_id="w1")
    wt2 = git_state / "worktrees" / "w2"
    _run_host_git(["worktree", "add", "--quiet", "-b", "worker/w2", str(wt2), "origin/main"], cwd=wt_repo)
    _run_host_git(["config", "branch.worker/w2.remote", "origin"], cwd=wt2)
    _run_host_git(["config", "branch.worker/w2.merge", "refs/heads/main"], cwd=wt2)
    _run_host_git(["config", "pull.rebase", "false"], cwd=wt2)
    _run_host_git(["config", "push.default", "upstream"], cwd=wt2)

    bin_n1 = tmp_path / "bin-n1"
    bin_n3 = tmp_path / "bin-n3"
    _prepare_git_single_bin_dir(bin_n1, NATIVE_BUILD_DIR, install_git_shim=True)
    _prepare_git_bin_dir(bin_n3, NATIVE_BUILD_DIR)
    os.chmod(bin_n1, 0o755)
    os.chmod(bin_n3, 0o755)

    # Confirm N=1 Git bin dir has NO board / pf / pf-trace.
    assert (bin_n1 / "git").is_file()
    assert (bin_n1 / "pf-fsop").is_file()
    assert not (bin_n1 / "board").exists()
    assert not (bin_n1 / "pf").exists()
    assert not (bin_n1 / "pf-trace").exists()

    short_git_tmp = Path(tempfile.mkdtemp(prefix="git-t24-"))
    os.chmod(short_git_tmp, 0o755)
    rpc_dir = short_git_tmp / "rpc"
    rpc_dir.mkdir(mode=0o777)
    os.chmod(rpc_dir, 0o777)
    rpc_sock = rpc_dir / "git.sock"
    events_log = git_state / GIT_EVENTS_FILENAME

    # Peer w2 commits & pushes an update to other.txt on trunk before w1 tests pull/merge/autostash.
    (wt2 / "other.txt").write_text("other-from-w2\n", encoding="utf-8")
    _run_host_git(["add", "other.txt"], cwd=wt2, env=_worker_git_env("w2"))
    _run_host_git(["commit", "-m", "w2 updates other"], cwd=wt2, env=_worker_git_env("w2"))
    _run_host_git(["push", "origin", "HEAD:main"], cwd=wt2, env=_worker_git_env("w2"))

    srv = GitRpcServer(
        rpc_sock,
        container_workdir="/app",
        events_log_path=events_log,
        bare_repo_dir=bare_dir,
        socket_mode=0o666,
    ).start()
    try:
        srv.register_worker("w1", wt1)
        srv.register_worker("w2", wt2)
        os.chmod(wt1, 0o777)
        os.chmod(wt2, 0o777)

        def _exec_git(script: str, *, wid: str = "w1", wt: Path = wt1, bindir: Path = bin_n1) -> subprocess.CompletedProcess[str]:
            cmd = [
                "docker",
                "run",
                "--rm",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-w",
                "/app",
                "-v",
                f"{wt}:/app",
                "-v",
                f"{bindir}:{CONTAINER_BIN_DIR}:ro",
                "-v",
                f"{rpc_dir}:{GIT_RPC_DIR}",
                "-e",
                f"PATH={CONTAINER_BIN_DIR}:/bin:/usr/bin",
                "-e",
                f"PF_WORKER_ID={wid}",
                "-e",
                f"{PF_SESSION_ENV}={wid}",
                PYTHONLESS_IMAGE,
                "sh",
                "-c",
                script,
            ]
            return subprocess.run(cmd, capture_output=True, text=True, check=False)

        # Part 1: Inspect, History, Record, .gitignore, 3-way Restore, Stash, Archive, -C /app, Pull --rebase --autostash, Push.
        res1 = _exec_git(
            r"""
set -eu
echo "===NO_BOARD_IN_N1==="
command -v board || echo "NO_BOARD"
command -v pf || echo "NO_PF"

echo "===STATUS_SB==="
git status -sb
echo "===DASH_C_APP==="
git -C /app status -sb
echo "===DASH_C_TMP_FAIL==="
git -C /tmp/nonexistent_repo_dir status 2>&1 || echo "RC_TMP=$?"

echo "===GITIGNORE==="
printf "*.tmp\n" > .gitignore
printf "ignored\n" > scratch.tmp
git status -sb
rm -f scratch.tmp

echo "===THREE_WAY_RESTORE==="
printf "line1-staged\nline2-seed\n" > shared.txt
git add shared.txt
printf "line1-working\nline2-seed\n" > shared.txt
git diff -- shared.txt
git diff --cached -- shared.txt
git restore shared.txt
echo "AFTER_RESTORE_INDEX=$(head -n1 shared.txt)"
git restore --source=HEAD shared.txt
echo "AFTER_RESTORE_HEAD=$(head -n1 shared.txt)"
echo "STAGED_STILL=$(git show :shared.txt | head -n1)"
git restore --staged shared.txt

echo "===STASH_AND_POP==="
printf "line1-stashed\nline2-seed\n" > shared.txt
git stash push -m "w1-temp"
echo "AFTER_STASH=$(head -n1 shared.txt)"
git stash pop
echo "AFTER_POP=$(head -n1 shared.txt)"

echo "===PULL_REBASE_AUTOSTASH==="
git fetch origin
git pull --rebase --autostash
echo "OTHER_PULLED=$(cat other.txt)"
echo "SHARED_PRESERVED=$(head -n1 shared.txt)"

echo "===COMMIT_LOG_SHOW_LS_ARCHIVE_PUSH==="
git add shared.txt .gitignore
git commit -m "w1 update shared"
git log --oneline -n 3
git log --oneline -- shared.txt
git show HEAD:shared.txt | head -n1
git ls-files
git diff HEAD~1 -- shared.txt
mkdir -p /tmp/archive-check
git archive HEAD | tar -x -C /tmp/archive-check
echo "ARCHIVED=$(head -n1 /tmp/archive-check/shared.txt)"
git push
""",
            wid="w1",
            wt=wt1,
            bindir=bin_n1,
        )
        assert res1.returncode == 0, f"Git container script 1 failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}"
        assert "NO_BOARD" in res1.stdout
        assert "NO_PF" in res1.stdout
        assert "## worker/w1...origin/main" in res1.stdout
        assert "RC_TMP=128" in res1.stdout
        assert "scratch.tmp" not in res1.stdout
        assert "AFTER_RESTORE_INDEX=line1-staged" in res1.stdout
        assert "AFTER_RESTORE_HEAD=line1-seed" in res1.stdout
        assert "STAGED_STILL=line1-staged" in res1.stdout
        assert "AFTER_STASH=line1-seed" in res1.stdout
        assert "AFTER_POP=line1-stashed" in res1.stdout
        assert "OTHER_PULLED=other-from-w2" in res1.stdout
        assert "SHARED_PRESERVED=line1-stashed" in res1.stdout
        assert "ARCHIVED=line1-stashed" in res1.stdout

        # Part 2: Conflict lifecycle (`git merge`, `git merge --abort`, `git checkout --theirs`, `git commit`, `git push`).
        res2 = _exec_git(
            r"""
set -eu
printf "line1-w2-conflict\nline2-seed\n" > shared.txt
git add shared.txt
git commit -m "w2 conflicting edit"
git fetch origin
git merge origin/main 2>&1 || echo "MERGE_RC=$?"
git merge --abort
echo "AFTER_ABORT=$(head -n1 shared.txt)"
git merge origin/main 2>&1 || echo "MERGE2_RC=$?"
git checkout --theirs shared.txt
git add shared.txt
git commit -m "resolve conflict with theirs"
echo "RESOLVED=$(head -n1 shared.txt)"
git push
""",
            wid="w2",
            wt=wt2,
            bindir=bin_n3,
        )
        assert res2.returncode == 0, f"Git container script 2 failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"
        assert "MERGE_RC=1" in res2.stdout
        assert "AFTER_ABORT=line1-w2-conflict" in res2.stdout
        assert "MERGE2_RC=1" in res2.stdout
        assert "RESOLVED=line1-stashed" in res2.stdout
    finally:
        srv.close()
        shutil.rmtree(short_git_tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 6. Real container PF Level 1 command availability & at-base isolation check
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _has_fuse_and_docker(),
    reason="Real FUSE (/dev/fuse + fusermount3), Docker busybox image, or native C11 binaries unavailable",
)
def test_real_container_pf_level1_commands_and_at_base(tmp_path: Path) -> None:
    """Verify every PF command referenced in Level 1 inside a real BusyBox container over live FUSE."""
    os.chmod(tmp_path, 0o755)
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "app.sh").write_text("#!/bin/sh\necho v1-seed\n", encoding="utf-8")
    os.chmod(seed_dir / "app.sh", 0o755)
    (seed_dir / "peer.txt").write_text("peer-v1\n", encoding="utf-8")
    (seed_dir / "conflict.txt").write_text("base-line\n", encoding="utf-8")
    (seed_dir / "verify.sh").write_text(
        '#!/bin/sh\nout="$(sh ./app.sh)"\necho "$out"\ntest "$out" = "v2-updated"\n',
        encoding="utf-8",
    )
    os.chmod(seed_dir / "verify.sh", 0o755)

    pf_state = tmp_path / "pf-state"
    pf_state.mkdir(mode=0o700)
    store_db = pf_state / "store.sqlite3"
    store = Store.initialize(store_db, seed_dir, origin="tb4:synthetic-demo")
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
    finally:
        store.close()

    bin_n1 = tmp_path / "bin-pf-n1"
    _prepare_pf_single_bin_dir(bin_n1, NATIVE_BUILD_DIR)
    os.chmod(bin_n1, 0o755)
    assert (bin_n1 / "pf").is_file()
    assert (bin_n1 / "pf-fsop").is_file()
    assert (bin_n1 / "pf-trace").is_file()
    assert not (bin_n1 / "board").exists()

    allow_other = is_user_allow_other_enabled()
    mounts_dir = pf_state / "mounts"
    mounts_dir.mkdir(mode=0o755)
    mnt1 = mounts_dir / "w1"
    mnt2 = mounts_dir / "w2"
    ensure_private_mount_parent(mnt1)
    mnt1.mkdir(mode=0o755)
    mnt2.mkdir(mode=0o755)

    # Keep UDS paths short under /tmp to stay well below sun_path 108-byte limit.
    short_rpc_tmp = Path(tempfile.mkdtemp(prefix="pf-t24-"))
    os.chmod(short_rpc_tmp, 0o755)
    rpc_dir = short_rpc_tmp / "rpc"
    rpc_dir.mkdir(mode=0o777)
    os.chmod(rpc_dir, 0o777)
    rpc_sock = rpc_dir / "pf.sock"
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir(mode=0o700)

    mounted1 = MountedSession(
        store_db,
        "w1",
        mnt1,
        uid=os.getuid(),
        gid=os.getgid(),
        allow_other=allow_other,
        fallback_to_private=True,
    )
    mounted2 = MountedSession(
        store_db,
        "w2",
        mnt2,
        uid=os.getuid(),
        gid=os.getgid(),
        allow_other=allow_other,
        fallback_to_private=True,
    )

    store1: Store | None = None
    store2: Store | None = None
    rpc_srv: PFRpcServer | None = None
    try:
        mounted1.start()
        mounted2.start()

        store1 = Store(store_db)
        store2 = Store(store_db)
        runner1 = ValidationRunner(
            store1,
            "w1",
            mnt1,
            boundary=mounted1,
            trace_bin=str(NATIVE_BUILD_DIR / "pf-trace"),
            trace_dir=trace_dir,
        )
        runner2 = ValidationRunner(
            store2,
            "w2",
            mnt2,
            boundary=mounted2,
            trace_bin=str(NATIVE_BUILD_DIR / "pf-trace"),
            trace_dir=trace_dir,
        )
        disp1 = _LockedDispatcher(PFCliDispatcher(runner1, client_workspace_root="/app"))
        disp2 = _LockedDispatcher(PFCliDispatcher(runner2, client_workspace_root="/app"))

        rpc_srv = PFRpcServer(
            rpc_sock,
            session_dispatchers={"w1": disp1, "w2": disp2},
            sock_mode=0o666,
            dir_mode=0o777,
        ).start()

        def _exec_pf(script: str, *, wid: str = "w1", mnt: Path = mnt1) -> subprocess.CompletedProcess[str]:
            cmd = [
                "docker",
                "run",
                "--rm",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "--cap-add",
                "SYS_PTRACE",
                "--security-opt",
                "seccomp=unconfined",
                "-w",
                "/app",
                "-v",
                f"{mnt}:/app",
                "-v",
                f"{bin_n1}:{CONTAINER_BIN_DIR}:ro",
                "-v",
                f"{rpc_dir}:{PF_RPC_DIR}",
                "-e",
                f"PATH={CONTAINER_BIN_DIR}:/bin:/usr/bin",
                "-e",
                f"PF_WORKER_ID={wid}",
                "-e",
                f"{PF_SESSION_ENV}={wid}",
                "-e",
                f"{PF_RPC_SOCK_ENV}={PF_RPC_SOCK}",
                "-e",
                f"{PF_WORKSPACE_ROOT_ENV}=/app",
                PYTHONLESS_IMAGE,
                "sh",
                "-c",
                script,
            ]
            return subprocess.run(cmd, capture_output=True, text=True, check=False)

        # 1. Peer w2 publishes an update to peer.txt on trunk (pub #2).
        r_w2_a = _exec_pf(
            r"""
set -eu
printf "peer-v2-from-w2\n" > peer.txt
pf publish peer.txt -m "w2 publishes peer update"
""",
            wid="w2",
            mnt=mnt2,
        )
        assert r_w2_a.returncode == 0, f"PF w2_a failed:\n{r_w2_a.stdout}\n{r_w2_a.stderr}"
        assert "published: #2" in r_w2_a.stdout

        # 2. w1 exercises PF Level 1 commands including sync preserving drafts, --at-base, --check,
        #    discard, note, stale impact/check, and non-blocking publish (pub #3).
        r_w1 = _exec_pf(
            r"""
set -eu
echo "===NO_BOARD_IN_N1==="
command -v board || echo "NO_BOARD"

echo "===PF_HELP==="
pf --help

echo "===PF_BARE_AND_STATUS==="
pf
pf status --all

echo "===PF_TOML_AND_EDIT==="
printf '[scratch]\nignore = ["*.scratch"]\n[derived]\ninclude = ["*.out"]\n[tests]\ninclude = ["verify.sh"]\n' > pf.toml
printf "#!/bin/sh\necho v2-updated\n" > app.sh
chmod +x app.sh
printf "ignored\n" > temp.scratch
rm -f temp.scratch

echo "===PF_SYNC_WITH_DRAFTS==="
pf sync
echo "PEER_SYNCED=$(cat peer.txt)"
echo "DRAFT_SURVIVED_SYNC=$(sh ./app.sh)"

echo "===PF_DIFF_LOG_SHOW_CAT==="
pf diff app.sh
pf cat app.sh@v1
pf cat --at 1 app.sh | grep "v1-seed"
pf diff --from 1 --to 2 --name-only | grep -x peer.txt
pf show app.sh@v1
pf log
pf log app.sh

echo "===PF_RUN_AT_BASE==="
pf run --at-base -- sh ./app.sh
echo "DRAFT_UNCHANGED=$(sh ./app.sh)"

echo "===PF_RUN_CHECK==="
pf run --check -- sh ./verify.sh

echo "===PF_DISCARD_AND_SHOW_DEAD_END==="
printf "bad-idea\n" > probe.txt
pf discard probe.txt -m "probe approach did not work"
pf log --dead-ends
pf show d1

echo "===PF_STALE_CHECK_IMPACT_AND_NONBLOCKING_PUBLISH==="
printf "#!/bin/sh\necho v3-changed\n" > app.sh
chmod +x app.sh
pf impact app.sh
pf check app.sh
pf note app.sh "Keep stdout single-line"
pf publish app.sh pf.toml -m "w1 publish even while check is stale" --note pf.toml "Scratch files stay local"
pf diff app.sh@v1 app.sh@v2
""",
            wid="w1",
            mnt=mnt1,
        )
        assert r_w1.returncode == 0, f"PF w1 failed:\nSTDOUT:\n{r_w1.stdout}\nSTDERR:\n{r_w1.stderr}"
        assert "NO_BOARD" in r_w1.stdout
        assert "[shared]" not in r_w1.stdout
        assert '[scratch] ignore = ["..."]' in r_w1.stdout
        assert '[derived] include = ["..."]' in r_w1.stdout
        assert '[tests] include = ["..."]' in r_w1.stdout
        assert "PEER_SYNCED=peer-v2-from-w2" in r_w1.stdout
        assert "DRAFT_SURVIVED_SYNC=v2-updated" in r_w1.stdout
        assert "echo v1-seed" in r_w1.stdout
        assert "v1-seed" in r_w1.stdout
        assert "DRAFT_UNCHANGED=v2-updated" in r_w1.stdout
        assert "discarded: d1" in r_w1.stdout
        assert "probe approach did not work" in r_w1.stdout
        assert "check: stale" in r_w1.stdout or "stale_tests:" in r_w1.stdout
        assert "published: #3" in r_w1.stdout

        # 3. Check both kinds of file notes from w2 before exercising sync conflicts.
        r_w2_b = _exec_pf(
            r"""
set -eu
pf sync
pf log app.sh --json | grep -F "Keep stdout single-line"
pf log pf.toml --json | grep -F "Scratch files stay local"
printf "w2-conflict-line\n" > conflict.txt
pf publish conflict.txt -m "w2 modifies conflict.txt"
""",
            wid="w2",
            mnt=mnt2,
        )
        assert r_w2_b.returncode == 0, f"PF w2_b failed:\n{r_w2_b.stdout}\n{r_w2_b.stderr}"
        assert "published: #4" in r_w2_b.stdout

        r_w1_conflict = _exec_pf(
            r"""
set -eu
printf "w1-conflict-line\n" > conflict.txt
pf sync conflict.txt 2>&1 || echo "SYNC_POS_RC=$?"
pf sync 2>&1 || echo "SYNC_CONFLICT_RC=$?"
pf sync --theirs conflict.txt
echo "CONFLICT_AFTER_THEIRS=$(cat conflict.txt)"
""",
            wid="w1",
            mnt=mnt1,
        )
        assert r_w1_conflict.returncode == 0, (
            f"PF w1 conflict script failed:\nSTDOUT:\n{r_w1_conflict.stdout}\nSTDERR:\n{r_w1_conflict.stderr}"
        )
        assert "SYNC_POS_RC=2" in r_w1_conflict.stdout
        assert "SYNC_CONFLICT_RC=1" in r_w1_conflict.stdout
        assert "CONFLICT_AFTER_THEIRS=w2-conflict-line" in r_w1_conflict.stdout

        # 4. Also test text conflict resolved by editing markers + binary/artifact conflict resolved via `pf sync --ours`!
        r_w2_c = _exec_pf(
            r"""
set -eu
pf sync
printf "w2-second-edit\n" > conflict.txt
printf "\x00\x01\x02w2-bin" > model.bin
pf publish conflict.txt model.bin -m "w2 text and binary update"
""",
            wid="w2",
            mnt=mnt2,
        )
        assert r_w2_c.returncode == 0, f"PF w2_c failed:\n{r_w2_c.stdout}\n{r_w2_c.stderr}"

        r_w1_ours = _exec_pf(
            r"""
set -eu
printf "w1-resolved-text\n" > conflict.txt
printf "\x00\x01\x02w1-bin" > model.bin
pf sync 2>&1 || echo "SYNC_MIXED_CONFLICT_RC=$?"
# Resolve text conflict by editing out markers, and binary/artifact conflict via `pf sync --ours model.bin`.
printf "w1-manually-merged\n" > conflict.txt
pf sync --ours model.bin
echo "TEXT_AFTER_EDIT=$(cat conflict.txt)"
echo "BIN_HAS_W1=$(grep -a -c 'w1-bin' model.bin)"
""",
            wid="w1",
            mnt=mnt1,
        )
        assert r_w1_ours.returncode == 0, (
            f"PF w1 ours script failed:\nSTDOUT:\n{r_w1_ours.stdout}\nSTDERR:\n{r_w1_ours.stderr}"
        )
        assert "SYNC_MIXED_CONFLICT_RC=1" in r_w1_ours.stdout
        assert "TEXT_AFTER_EDIT=w1-manually-merged" in r_w1_ours.stdout
        assert "BIN_HAS_W1=1" in r_w1_ours.stdout
    finally:
        if rpc_srv is not None:
            rpc_srv.stop()
        mounted1.stop()
        mounted2.stop()
        if store1 is not None:
            store1.close()
        if store2 is not None:
            store2.close()
        shutil.rmtree(short_rpc_tmp, ignore_errors=True)
