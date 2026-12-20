"""TB4-R3-7.4 (A4 / Issue 7 / R06) comprehensive verification suite.

Covers unified idempotent step-workspace preparation, crash-resilient trunk adoption,
per-member sync with local-edit preservation & conflict evidence, reveal gating,
step-identity `STEP_OPENED` / prompt deduplication, and system-injection separation
across all 4 arms (`{N=1, N=3} x {Git, PF}`).
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
import pf_runner.single_agent as single_mod
import pf_runner.step_workspace as sw_mod
from pf_core.contracts import STORE_DB_FILENAME
from pf_core.publication import publish
from pf_core.store import Store
from pf_plugins.harbor.results import VerificationResult
from pf_plugins.harbor.spec import MultiStepSpec
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    PF_STATE_DIRNAME,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    MemberLogicalState,
    RunMode,
    RunStatus,
)
from pf_runner.free_board import FreeBoardEventAction, FreeCollabBoardService
from pf_runner.git_runtime import (
    GIT_EVENTS_FILENAME,
    GIT_STATE_DIRNAME,
)
from pf_runner.ledger import collect_pf_side_channel_evidence
from pf_runner.metrics import collect_step_accounting
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig
from pf_runner.run_lock import ChainStateStore
from pf_runner.single_agent import SingleAgentConfig
from pf_runner.step_workspace import (
    MemberSyncStatus,
    WorkspacePrepStatus,
    prepare_step_workspace,
    scan_step_workdir_manifest,
    step_identity,
)
from tests.test_tb4_r3_4_5_multistep_progression import (
    STEP1_INSTR_SENTINEL,
    STEP2_INSTR_SENTINEL,
    STEP3_INSTR_SENTINEL,
    _create_synthetic_3step_harbor_task,
    _dummy_provider,
    _final_text_msg,
    _git_commit_count,
    _HostOnlyGitRuntime,
    _HostOnlyPFRuntime,
    _make_host_only_bin_dir,
    _patch_host_only_image_inspect,
    _read_pf_session_text,
    _seed_tree,
    _SingleAgentRunner,
    _SyntheticMultiStepAdapter,
    _tool_call_msg,
    _write_pf_draft,
)

# ---------------------------------------------------------------------------
# Dedicated R06 synthetic fixtures & assertion helpers
# ---------------------------------------------------------------------------

R06_S1_DOC = "R06_STEP1_DOC_TOKEN"
R06_S1_HANDOFF = "R06_HANDOFF_STEP1"
R06_S2_DOC = "R06_STEP2_DOC_TOKEN"
R06_S2_HANDOFF = "R06_HANDOFF_STEP2"
R06_S1_INSTR = "R06_STEP1_INSTRUCTION_TOKEN"
R06_S2_INSTR = "R06_STEP2_INSTRUCTION_TOKEN"


class _SimulatedCrash(RuntimeError):
    """Deterministic hard-kill sentinel raised inside a specific crash window."""


def _create_r06_2step_task(tmp_path: Path, *, slug: str = "r06-synth-2step") -> Path:
    """Create a dedicated 2-step Harbor task where BOTH Step 1 and Step 2 have incremental workdir/ overlays."""
    task_dir = tmp_path / slug
    (task_dir / "environment").mkdir(parents=True, exist_ok=True)
    (task_dir / "environment" / "Dockerfile").write_text("FROM busybox:1.36\nWORKDIR /app\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        'schema_version = "1.4"\n'
        'multi_step_reward_strategy = "mean"\n'
        "artifacts = []\n\n"
        "[task]\n"
        f'name = "{slug}"\n'
        'version = "1.0.0"\n\n'
        "[metadata]\n"
        'difficulty = "medium"\n\n'
        "[agent]\n"
        "timeout_sec = 60.0\n\n"
        "[verifier]\n"
        "timeout_sec = 30.0\n\n"
        "[environment]\n"
        "build_timeout_sec = 60.0\n"
        "cpus = 1\n"
        "memory_mb = 512\n"
        "storage_mb = 1024\n"
        'workdir = "/app"\n\n'
        "[[steps]]\n"
        'name = "01-init"\n'
        "[steps.agent]\n"
        "timeout_sec = 60.0\n\n"
        "[[steps]]\n"
        'name = "02-feature"\n'
        "[steps.agent]\n"
        "timeout_sec = 60.0\n",
        encoding="utf-8",
    )

    s1 = task_dir / "steps" / "01-init"
    (s1 / "workdir" / "docs").mkdir(parents=True, exist_ok=True)
    (s1 / "workdir" / "scripts").mkdir(parents=True, exist_ok=True)
    (s1 / "workdir" / "keep_only").mkdir(parents=True, exist_ok=True)
    (s1 / "solution").mkdir(parents=True, exist_ok=True)
    (s1 / "tests").mkdir(parents=True, exist_ok=True)
    (s1 / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (s1 / "instruction.md").write_text(
        f"# Step 1 ({R06_S1_INSTR})\nVerify Step 1 overlay files and produce out_step1.txt.\n",
        encoding="utf-8",
    )
    (s1 / "workdir" / "docs" / "step1.md").write_text(f"{R06_S1_DOC}\n", encoding="utf-8")
    (s1 / "workdir" / "handoff.txt").write_text(f"{R06_S1_HANDOFF}\n", encoding="utf-8")
    chk1 = s1 / "workdir" / "scripts" / "check1.sh"
    chk1.write_text("#!/bin/sh\necho S1_CHECK_OK\n", encoding="utf-8")
    os.chmod(chk1, 0o755)
    (s1 / "workdir" / "keep_only" / ".gitkeep").write_text("", encoding="utf-8")
    (s1 / "workdir" / ".git").write_text("gitdir: /evil\n", encoding="utf-8")

    s2 = task_dir / "steps" / "02-feature"
    (s2 / "workdir" / "docs").mkdir(parents=True, exist_ok=True)
    (s2 / "workdir" / "placeholder").mkdir(parents=True, exist_ok=True)
    (s2 / "solution").mkdir(parents=True, exist_ok=True)
    (s2 / "tests").mkdir(parents=True, exist_ok=True)
    (s2 / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (s2 / "instruction.md").write_text(
        f"# Step 2 ({R06_S2_INSTR})\nVerify Step 2 overlay files and produce out_step2.txt.\n",
        encoding="utf-8",
    )
    (s2 / "workdir" / "docs" / "step2.md").write_text(f"{R06_S2_DOC}\n", encoding="utf-8")
    (s2 / "workdir" / "handoff.txt").write_text(f"{R06_S2_HANDOFF}\n", encoding="utf-8")
    (s2 / "workdir" / "placeholder" / ".gitkeep").write_text("", encoding="utf-8")
    return task_dir


def _r06_2step_verifier(workspace_dir: Path, step_name: str | None) -> VerificationResult:
    """Strict R06 verifier: Step 1 fails (0.0) if Step 1 overlay is missing or incomplete."""
    assert not (workspace_dir / ".git").exists()
    if step_name == "01-init":
        doc1 = workspace_dir / "docs" / "step1.md"
        chk1 = workspace_dir / "scripts" / "check1.sh"
        ho = workspace_dir / "handoff.txt"
        out1 = workspace_dir / "out_step1.txt"
        ok = (
            doc1.is_file()
            and doc1.read_text(encoding="utf-8").strip() == R06_S1_DOC
            and chk1.is_file()
            and os.access(chk1, os.X_OK)
            and ho.is_file()
            and ho.read_text(encoding="utf-8").strip() == R06_S1_HANDOFF
            and out1.is_file()
            and out1.read_text(encoding="utf-8").strip() == "S1_OK"
            and not (workspace_dir / "keep_only" / ".gitkeep").exists()
        )
    elif step_name == "02-feature":
        doc2 = workspace_dir / "docs" / "step2.md"
        ho = workspace_dir / "handoff.txt"
        out2 = workspace_dir / "out_step2.txt"
        ok = (
            doc2.is_file()
            and doc2.read_text(encoding="utf-8").strip() == R06_S2_DOC
            and ho.is_file()
            and ho.read_text(encoding="utf-8").strip() == R06_S2_HANDOFF
            and out2.is_file()
            and out2.read_text(encoding="utf-8").strip() == "S2_OK"
            and not (workspace_dir / "placeholder" / ".gitkeep").exists()
        )
    else:
        raise AssertionError(f"Unexpected step_name={step_name!r}")
    return VerificationResult(
        reward=1.0 if ok else 0.0,
        verified=True,
        exit_code=0 if ok else 1,
        ctrf_passed=1 if ok else 0,
        ctrf_failed=0 if ok else 1,
        ctrf_total=1,
        reward_source="r06-verifier",
    )


def _create_empty_then_overlay_3step_task(tmp_path: Path, *, slug: str = "r06-empty-overlay-3step") -> Path:
    """Step 1: no workdir_dir; Step 2: .gitkeep-only empty workdir/; Step 3: real incremental overlay."""
    task_dir = tmp_path / slug
    (task_dir / "environment").mkdir(parents=True, exist_ok=True)
    (task_dir / "environment" / "Dockerfile").write_text("FROM busybox:1.36\nWORKDIR /app\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        'schema_version = "1.4"\n'
        'multi_step_reward_strategy = "mean"\n'
        "artifacts = []\n\n"
        "[task]\n"
        f'name = "{slug}"\n'
        'version = "1.0.0"\n\n'
        "[metadata]\n"
        'difficulty = "medium"\n\n'
        "[agent]\n"
        "timeout_sec = 60.0\n\n"
        "[verifier]\n"
        "timeout_sec = 30.0\n\n"
        "[environment]\n"
        "build_timeout_sec = 60.0\n"
        "cpus = 1\n"
        "memory_mb = 512\n"
        "storage_mb = 1024\n"
        'workdir = "/app"\n\n'
        "[[steps]]\n"
        'name = "01-no-dir"\n'
        "[steps.agent]\n"
        "timeout_sec = 60.0\n\n"
        "[[steps]]\n"
        'name = "02-empty-dir"\n'
        "[steps.agent]\n"
        "timeout_sec = 60.0\n\n"
        "[[steps]]\n"
        'name = "03-with-overlay"\n'
        "[steps.agent]\n"
        "timeout_sec = 60.0\n",
        encoding="utf-8",
    )
    s1 = task_dir / "steps" / "01-no-dir"
    (s1 / "solution").mkdir(parents=True, exist_ok=True)
    (s1 / "tests").mkdir(parents=True, exist_ok=True)
    (s1 / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (s1 / "instruction.md").write_text(f"# Step 1 ({STEP1_INSTR_SENTINEL})\nWrite out_step1.txt.\n", encoding="utf-8")

    s2 = task_dir / "steps" / "02-empty-dir"
    (s2 / "workdir").mkdir(parents=True, exist_ok=True)
    (s2 / "solution").mkdir(parents=True, exist_ok=True)
    (s2 / "tests").mkdir(parents=True, exist_ok=True)
    (s2 / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (s2 / "workdir" / ".gitkeep").write_text("", encoding="utf-8")
    (s2 / "instruction.md").write_text(f"# Step 2 ({STEP2_INSTR_SENTINEL})\nWrite out_step2.txt.\n", encoding="utf-8")

    s3 = task_dir / "steps" / "03-with-overlay"
    (s3 / "workdir" / "docs").mkdir(parents=True, exist_ok=True)
    (s3 / "solution").mkdir(parents=True, exist_ok=True)
    (s3 / "tests").mkdir(parents=True, exist_ok=True)
    (s3 / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (s3 / "workdir" / "docs" / "step3.md").write_text("S3_OVERLAY_DATA\n", encoding="utf-8")
    (s3 / "instruction.md").write_text(f"# Step 3 ({STEP3_INSTR_SENTINEL})\nWrite out_step3.txt.\n", encoding="utf-8")
    return task_dir


def _count_step_opened_events(board_db: Path, step_index: int) -> int:
    with sqlite3.connect(board_db) as con:
        row = con.execute(
            "SELECT COUNT(*) FROM events WHERE action = ? AND step_index = ?",
            (str(FreeBoardEventAction.STEP_OPENED), int(step_index)),
        ).fetchone()
    return int(row[0] or 0) if row else 0


def _count_user_prompt_occurrences(session_db: Path, sentinel: str) -> int:
    with sqlite3.connect(session_db) as con:
        row = con.execute("SELECT state FROM checkpoint WHERE id = 1").fetchone()
    if not row or not row[0]:
        return 0
    st = json.loads(str(row[0]))
    return sum(
        1
        for m in (st.get("messages") or [])
        if isinstance(m, dict) and m.get("role") == "user" and sentinel in str(m.get("content") or "")
    )


def _count_pf_system_and_agent_pubs(store_db: Path) -> tuple[int, int, int]:
    """Return `(total_pubs, system_overlay_pubs, agent_pubs)`."""
    with sqlite3.connect(store_db) as con:
        total = int(con.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        sys_ov = int(
            con.execute(
                "SELECT COUNT(*) FROM publications WHERE session IS NULL AND origin = 'step_workdir_overlay'"
            ).fetchone()[0]
        )
        agent = int(
            con.execute("SELECT COUNT(*) FROM publications WHERE id > 1 AND session IS NOT NULL").fetchone()[0]
        )
    return total, sys_ov, agent


def _count_git_system_commits(bare_repo_dir: Path) -> int:
    proc = subprocess.run(
        ["git", "-C", str(bare_repo_dir), "log", "--format=%an|%ae", "refs/heads/main"],
        capture_output=True,
        text=True,
        check=True,
    )
    count = 0
    for ln in proc.stdout.splitlines():
        name, _, email = ln.strip().partition("|")
        if name in ("worker-harbor-step", "harbor-step") or email == "harbor-step@provenancefs.local":
            count += 1
    return count


# ---------------------------------------------------------------------------
# Layer 1: Unit tests for state machine, manifest, drift warning, dedup & accounting
# ---------------------------------------------------------------------------


def test_l1_step_workspace_prep_manifest_not_required_and_drift_warning(tmp_path: Path) -> None:
    """Empty overlay records `not_required`; non-empty registers before side effects; drift warns without blocking."""
    task_dir = _create_empty_then_overlay_3step_task(tmp_path)
    step1 = MultiStepSpec(index=1, name="01-no-dir", step_dir=task_dir / "steps" / "01-no-dir", workdir_dir=None)
    step2 = MultiStepSpec(
        index=2,
        name="02-empty-dir",
        step_dir=task_dir / "steps" / "02-empty-dir",
        workdir_dir=task_dir / "steps" / "02-empty-dir" / "workdir",
    )
    step3 = MultiStepSpec(
        index=3,
        name="03-with-overlay",
        step_dir=task_dir / "steps" / "03-with-overlay",
        workdir_dir=task_dir / "steps" / "03-with-overlay" / "workdir",
    )

    run_dir = tmp_path / "run-l1"
    cs = ChainStateStore(run_dir, total_steps=3, selected_steps=3, resume=False)
    apply_calls: list[int] = []

    def _never_apply(st: MultiStepSpec, **_kw: Any) -> Any:
        apply_calls.append(st.index)
        raise AssertionError("apply_overlay_fn must not be called for not_required steps")

    # 1. Absent workdir_dir -> `not_required`, zero side effects
    r1 = prepare_step_workspace(
        chain_state=cs,
        step=step1,
        arm=Arm.PF,
        worker_ids=("w1",),
        get_baseline_version=lambda: "pub:1",
        apply_overlay_fn=_never_apply,
    )
    assert r1.status == WorkspacePrepStatus.NOT_REQUIRED
    assert r1.is_ready is True
    assert r1.generation == 0
    assert r1.system_injection["performed"] is False
    assert r1.system_injection["counts_as_agent_contribution"] is False
    assert cs.get_step(1)["overlay_status"] == "not_required"
    assert cs.get_step(1)["workspace_prep"]["status"] == "not_required"

    # 2. `.gitkeep`-only empty workdir -> `not_required`, zero side effects
    r2 = prepare_step_workspace(
        chain_state=cs,
        step=step2,
        arm=Arm.GIT,
        worker_ids=("w1", "w2", "w3"),
        get_baseline_version=lambda: "abc123",
        apply_overlay_fn=_never_apply,
    )
    assert r2.status == WorkspacePrepStatus.NOT_REQUIRED
    assert r2.is_ready is True
    assert ".gitkeep" in r2.overlay_result.skipped_files
    assert apply_calls == []

    # 3. Non-empty overlay: registration persisted as `preparing` BEFORE side effects!
    observed_status_before_apply: list[str] = []
    observed_digest_before_apply: list[str | None] = []

    def _apply_step3(
        st: MultiStepSpec,
        *,
        manifest: Any,
        target_baseline: str | None,
        on_trunk_landed: Callable[..., None],
        on_member_synced: Callable[[str, dict[str, Any]], None],
        **_kw: Any,
    ) -> Any:
        # Verify ChainStateStore already persisted `preparing` -> `applying` with manifest & digest!
        disk_state = json.loads((run_dir / "steps" / "chain_state.json").read_text(encoding="utf-8"))
        wp = disk_state["steps"]["3"]["workspace_prep"]
        assert wp["status"] == "applying"
        assert wp["input_digest"] == manifest.digest
        assert wp["target_baseline"] == target_baseline
        assert wp["generation"] == 1
        assert len(wp["input_manifest"]) == 1
        on_trunk_landed(trunk_before=target_baseline, trunk_after="pub:2", trunk_advanced=True, trunk_adopted=False)
        on_member_synced(
            "w1",
            {
                "worker_id": "w1",
                "status": str(MemberSyncStatus.SYNCED),
                "target_trunk_version": "pub:2",
                "adopted": False,
                "preserved_local_edits": [],
                "conflict_paths": [],
                "conflict_evidence_path": None,
            },
        )
        from pf_runner.trunk_gate import RuntimeStepOverlayResult

        return RuntimeStepOverlayResult(
            step_index=st.index,
            step_name=st.name,
            applied=True,
            applied_files=("docs/step3.md",),
            trunk_version_before=target_baseline,
            trunk_version_after="pub:2",
            trunk_advanced=True,
            synced_workers=("w1",),
        )

    def _check_preparing(prep_doc: dict[str, Any]) -> None:
        observed_status_before_apply.append(str(prep_doc["status"]))
        observed_digest_before_apply.append(prep_doc["input_digest"])
        disk_state = json.loads((run_dir / "steps" / "chain_state.json").read_text(encoding="utf-8"))
        assert disk_state["steps"]["3"]["workspace_prep"]["status"] == "preparing"

    r3 = prepare_step_workspace(
        chain_state=cs,
        step=step3,
        arm=Arm.PF,
        worker_ids=("w1",),
        get_baseline_version=lambda: "pub:1",
        apply_overlay_fn=_apply_step3,
        on_after_register=_check_preparing,
    )
    assert observed_status_before_apply == ["preparing"]
    assert observed_digest_before_apply[0] is not None
    assert r3.status == WorkspacePrepStatus.COMMITTED
    assert r3.generation == 1
    assert r3.system_injection["counts_as_agent_contribution"] is False

    # 4. Operator Sovereignty: manifest drift emits warning and NEVER hard-blocks resume!
    (task_dir / "steps" / "03-with-overlay" / "workdir" / "docs" / "step3.md").write_text(
        "DRIFTED_CONTENT\n", encoding="utf-8"
    )
    r3_drift = prepare_step_workspace(
        chain_state=cs,
        step=step3,
        arm=Arm.PF,
        worker_ids=("w1",),
        get_baseline_version=lambda: "pub:2",
        apply_overlay_fn=_never_apply,
    )
    assert r3_drift.status == WorkspacePrepStatus.COMMITTED
    assert any(w.code == "step_overlay_manifest_drifted" for w in r3_drift.warnings)


def test_l1_free_board_open_next_step_deduplicates_by_step_identity(tmp_path: Path) -> None:
    """Repeated `open_next_step` calls never emit duplicate `STEP_OPENED` events."""
    db_path = tmp_path / BOARD_DB_FILENAME
    with FreeCollabBoardService(db_path, worker_ids=("w1", "w2", "w3"), initial_trunk_version="pub:1") as board:
        first = board.open_next_step(2, step_name="02-feature", trunk_version="pub:2", advance_cursors=True)
        second = board.open_next_step(2, step_name="02-feature", trunk_version="pub:2", advance_cursors=True)
        assert first["already_open"] is False
        assert second["already_open"] is True
        assert first["step_start_seq"] == second["step_start_seq"]
        assert _count_step_opened_events(db_path, 2) == 1

        # Simulate corrupted meta `step_start_seq=0` while STEP_OPENED row already exists in events table
        board._set_meta("step_start_seq", "0")
        board._conn.commit()
        third = board.open_next_step(2, step_name="02-feature", trunk_version="pub:2", advance_cursors=True)
        assert third["already_open"] is True
        assert third["step_start_seq"] == first["step_start_seq"]
        assert _count_step_opened_events(db_path, 2) == 1


def test_l1_system_workspace_injection_separated_from_agent_contribution(tmp_path: Path) -> None:
    """System workspace injections are reported separately and NEVER counted as agent `trunk_publishes`."""
    run_dir = tmp_path / "run-pf-sep"
    pf_dir = run_dir / PF_STATE_DIRNAME
    pf_dir.mkdir(parents=True, exist_ok=True)
    seed_dir = _seed_tree(tmp_path / "seed", {"app.py": "BASE = 0\n"})
    ov_dir = _seed_tree(tmp_path / "ov", {"docs/step1.md": "SYS_OVERLAY\n"})
    store_db = pf_dir / STORE_DB_FILENAME

    with Store.initialize(store_db, seed_dir, origin="seed") as store:
        store.dispatch("w1", worker_id="w1")
        # System overlay -> pub:2 (session=NULL, origin='step_workdir_overlay')
        store.commit_trunk_overlay(ov_dir, reason="step(1): overlay workdir for 01-init", origin="step_workdir_overlay")
        # Agent publish -> pub:3 (session='w1')
        _write_pf_draft(store, "w1", "agent_work.txt", "AGENT_CONTRIB\n")
        pub_res = publish(store, "w1", reason="agent work")
        assert pub_res.state == "published"

    conn = sqlite3.connect(store_db)
    conn.row_factory = sqlite3.Row
    try:
        ev = collect_pf_side_channel_evidence(conn, receipt_pf_context_index={})
    finally:
        conn.close()
    assert ev["publications_count"] == 3
    assert ev["agent_publications_count"] == 1
    assert ev["system_workspace_injections_count"] == 1

    acc = collect_step_accounting(
        run_dir,
        arm=Arm.PF,
        workers_count=1,
        expected_worker_ids=("w1",),
        step_index=1,
        step_name="01-init",
        watermarks_start={"publications_max_id": 1},
        watermarks_end={"publications_max_id": 3},
    )
    assert acc["collaboration"]["trunk_publishes"] == 1  # ONLY agent pub:3, NOT system pub:2!


# ---------------------------------------------------------------------------
# Layer 2: Full R06 4-Arm Matrix x 6 Crash Windows x 2 Consecutive Resumes
# ---------------------------------------------------------------------------

R06_CRASH_WINDOWS = (
    "kill_before_register",
    "kill_after_register_during_apply",
    "kill_after_publish_before_state_write",
    "kill_after_partial_member_sync_with_local_edits",
    "kill_before_reveal",
    "kill_after_reveal",
)


@pytest.mark.parametrize("workers_count", [1, 3])
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
@pytest.mark.parametrize("window", R06_CRASH_WINDOWS)
def test_l2_r06_step_workdir_injection_crash_recovery_two_consecutive_resumes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
    window: str,
) -> None:
    """R06 full matrix: kill in each of 6 windows -> Resume #1 -> Resume #2 across all 4 arms.

    Checks:
    - 2-step scores == [1.0, 1.0]
    - Exact trunk commit / publication counts (ZERO duplicate system overlay commits/pubs!)
    - Preserved unrelated & colliding local edits + structured conflict evidence
    - Member visibility of Step 1 and Step 2 overlays
    - Deduplicated `STEP_OPENED` (== 1 for Step 2) and prompt counts (== 1 per step per worker)
    - System injection recorded separately (`counts_as_agent_contribution == False`)
    """
    _patch_host_only_image_inspect(monkeypatch)
    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_r06_2step_task(tmp_path, slug=f"r06-{arm.value}-n{workers_count}-{window[:12]}")
    seed_dir = _seed_tree(
        tmp_path / "seed",
        {
            "app.py": "BASE = 0\n",
            "handoff.txt": "HANDOFF_BASE\n",
            "notes.txt": "NOTES_BASE\n",
        },
    )
    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_r06_2step_verifier)
    run_dir = tmp_path / f"run-{arm.value}-n{workers_count}-{window}"
    run_id = f"TB4-R3-7.4-r06-n{workers_count}-{arm.value.upper()}-001"
    spec = adapter.load_task(task_dir)
    assert spec.multi_step is not None
    step1_spec = spec.multi_step.steps[0]

    # Patch N=1 PF MountedSession to host-only stub
    if workers_count == 1 and arm == Arm.PF:
        from pf_core.mount import MountedSession
        from pf_runner.pf_runtime import materialize_pf_session

        class _StubMount(MountedSession):
            def __init__(self, store_db_path: Path, session_id: str, mountpoint: Path, **kw: Any) -> None:
                self.store_db_path = Path(store_db_path)
                self.session_id = session_id
                self.mountpoint = Path(mountpoint)
                self.control_sock = None

            def start(self) -> None:
                self.mountpoint.mkdir(parents=True, exist_ok=True)
                if not any(self.mountpoint.iterdir()):
                    materialize_pf_session(self.store_db_path, self.session_id, self.mountpoint)

            def freeze(self) -> None:
                pass

            def begin_command(self, command_id: str | None = None) -> str:
                return str(command_id or "a1")

            def end_command(self, _cid: str | None = None) -> None:
                pass

            def stop(self) -> None:
                pass

        monkeypatch.setattr(single_mod, "MountedSession", _StubMount)

    # Track conflict-resolution & mid-run pause triggers for Resume #1 -> Resume #2
    resume1_paused_once = {"done": False}
    w1_published_steps: set[int] = set()
    w1_s1_wrote_n1 = {"done": False}
    local_edit_check: dict[str, bool] = {"saw_unrelated": False, "saw_colliding_preserved": False}
    rt_attr = "GitRuntime" if arm == Arm.GIT else "PFRuntime"
    base_rt_cls = _HostOnlyGitRuntime if arm == Arm.GIT else _HostOnlyPFRuntime

    # ------------------------------------------------------------------
    # Phase A: Attempt 1 — simulate hard kill inside the targeted crash window
    # ------------------------------------------------------------------
    orig_prepare = sw_mod.prepare_step_workspace
    crash_fired = {"count": 0}

    def _injecting_prepare(*args: Any, **kwargs: Any) -> Any:
        step_arg: MultiStepSpec = kwargs["step"]
        if step_arg.index == 1 and crash_fired["count"] == 0:
            if window == "kill_before_register":
                def _boom_before(_m: Any) -> None:
                    crash_fired["count"] += 1
                    raise _SimulatedCrash("kill_before_register")

                kwargs["on_before_register"] = _boom_before
            elif window == "kill_after_register_during_apply":
                def _boom_after_reg(_prep_doc: dict[str, Any]) -> None:
                    crash_fired["count"] += 1
                    # For N=1 Git, simulate partial file write (1 of 3 overlay files written)
                    if workers_count == 1 and arm == Arm.GIT:
                        wt_dir = run_dir / GIT_STATE_DIRNAME / "worktrees" / "w1"
                        (wt_dir / "docs").mkdir(parents=True, exist_ok=True)
                        (wt_dir / "docs" / "step1.md").write_text(f"{R06_S1_DOC}\n", encoding="utf-8")
                    raise _SimulatedCrash("kill_after_register_during_apply")

                kwargs["on_after_register"] = _boom_after_reg
            elif window == "kill_after_publish_before_state_write":
                orig_apply = kwargs["apply_overlay_fn"]

                def _apply_then_crash_before_state_write(st: MultiStepSpec, **akw: Any) -> Any:
                    # Drop `on_trunk_landed` and `on_member_synced` so ChainStateStore never learns trunk landed!
                    akw_no_cb = dict(akw)
                    akw_no_cb["on_trunk_landed"] = None
                    akw_no_cb["on_member_synced"] = None
                    orig_apply(st, **akw_no_cb)
                    crash_fired["count"] += 1
                    raise _SimulatedCrash("kill_after_publish_before_state_write")

                kwargs["apply_overlay_fn"] = _apply_then_crash_before_state_write
            elif window == "kill_after_partial_member_sync_with_local_edits":
                orig_apply = kwargs["apply_overlay_fn"]

                def _partial_sync_then_crash(st: MultiStepSpec, **akw: Any) -> Any:
                    # Plant local edits BEFORE overlay/sync completes, then crash before committed state write!
                    if workers_count == 3 and arm == Arm.GIT:
                        # Land trunk commit directly without syncing w2/w3 yet, then sync ONLY w1 and plant edits
                        akw_trunk = dict(akw)
                        akw_trunk["worker_ids"] = ("w1",)
                        akw_trunk["isolated_workers"] = ("w2", "w3")
                        orig_apply(st, **akw_trunk)
                        # Plant edits: w1 (synced) unrelated edit; w2 (unsynced) unrelated edit; w3 (unsynced) colliding edit
                        wt_root = run_dir / GIT_STATE_DIRNAME / "worktrees"
                        (wt_root / "w1" / "w1_local.txt").write_text("W1_KEEP_ME\n", encoding="utf-8")
                        (wt_root / "w2" / "w2_unrelated.txt").write_text("W2_UNRELATED_KEEP\n", encoding="utf-8")
                        (wt_root / "w3" / "handoff.txt").write_text("W3_COLLIDING_EDIT\n", encoding="utf-8")
                    elif workers_count == 3 and arm == Arm.PF:
                        akw_trunk = dict(akw)
                        akw_trunk["worker_ids"] = ("w1",)
                        akw_trunk["isolated_workers"] = ("w2", "w3")
                        orig_apply(st, **akw_trunk)
                        store_db = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
                        with Store(store_db) as store:
                            _write_pf_draft(store, "w1", "w1_local.txt", "W1_KEEP_ME\n")
                            _write_pf_draft(store, "w2", "w2_unrelated.txt", "W2_UNRELATED_KEEP\n")
                            _write_pf_draft(store, "w3", "handoff.txt", "W3_COLLIDING_EDIT\n")
                    elif workers_count == 1 and arm == Arm.GIT:
                        wt_dir = run_dir / GIT_STATE_DIRNAME / "worktrees" / "w1"
                        (wt_dir / "w1_unrelated.txt").write_text("W1_UNRELATED_KEEP\n", encoding="utf-8")
                        (wt_dir / "handoff.txt").write_text("W1_COLLIDING_EDIT\n", encoding="utf-8")
                    else:
                        # N=1 PF: commit trunk pub:2, leave w1 unsynced with unrelated + colliding draft
                        store_db = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
                        mp = run_dir / PF_STATE_DIRNAME / "mounts" / "w1"
                        with Store(store_db) as store:
                            store.commit_trunk_overlay(
                                st.workdir_dir,
                                reason=f"step({st.index}): overlay workdir for {st.name}",
                                origin="step_workdir_overlay",
                                skip_gitkeep=True,
                                skip_git=True,
                            )
                            _write_pf_draft(store, "w1", "w1_unrelated.txt", "W1_UNRELATED_KEEP\n")
                            _write_pf_draft(store, "w1", "handoff.txt", "W1_COLLIDING_EDIT\n")
                        (mp / "w1_unrelated.txt").write_text("W1_UNRELATED_KEEP\n", encoding="utf-8")
                        (mp / "handoff.txt").write_text("W1_COLLIDING_EDIT\n", encoding="utf-8")
                    crash_fired["count"] += 1
                    raise _SimulatedCrash("kill_after_partial_member_sync_with_local_edits")

                kwargs["apply_overlay_fn"] = _partial_sync_then_crash
        return orig_prepare(*args, **kwargs)

    # Helper to run N=1 or N=3 segment cleanly
    def _run_segment(*, resume: bool, phase: str) -> Any:
        # phase in {"attempt1", "resume1", "resume2"}
        if workers_count == 1:
            step_turn: dict[int, int] = {1: 0, 2: 0}

            def _n1_transport(
                _prov: Any,
                _sid: str,
                body: str,
                obs: dict[str, Any],
                **_kw: Any,
            ) -> dict[str, Any]:
                cur_step = 2 if R06_S2_INSTR in body else 1
                step_turn[cur_step] += 1
                t = step_turn[cur_step]

                if phase == "attempt1" and window == "kill_after_reveal" and cur_step == 1 and t == 1:
                    # Prompt ALREADY persisted in session.sqlite3! Now crash before model completes!
                    crash_fired["count"] += 1
                    raise _SimulatedCrash("kill_after_reveal_n1")

                obs.update(
                    http_status=200,
                    done=True,
                    finish="tool_calls",
                    usage={"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
                )
                if cur_step == 1:
                    if not w1_s1_wrote_n1["done"]:
                        w1_s1_wrote_n1["done"] = True
                        # Check local-edit preservation for partial_sync window before reconciling!
                        if window == "kill_after_partial_member_sync_with_local_edits":
                            if arm == Arm.GIT:
                                wt_dir = run_dir / GIT_STATE_DIRNAME / "worktrees" / "w1"
                                if (wt_dir / "w1_unrelated.txt").read_text(encoding="utf-8").strip() == "W1_UNRELATED_KEEP":
                                    local_edit_check["saw_unrelated"] = True
                                if (wt_dir / "handoff.txt").read_text(encoding="utf-8").strip() == "W1_COLLIDING_EDIT":
                                    local_edit_check["saw_colliding_preserved"] = True
                                # Non-colliding docs/step1.md must already be visible!
                                assert (wt_dir / "docs" / "step1.md").is_file()
                                # Agent reconciles handoff.txt after inspecting conflict
                                cmd = (
                                    f"printf '{R06_S1_HANDOFF}\\n' > handoff.txt && "
                                    "printf 'S1_OK\\n' > out_step1.txt && "
                                    "git add out_step1.txt && git commit -m 'n1 s1'"
                                )
                            else:
                                mp = run_dir / PF_STATE_DIRNAME / "mounts" / "w1"
                                if (mp / "w1_unrelated.txt").read_text(encoding="utf-8").strip() == "W1_UNRELATED_KEEP":
                                    local_edit_check["saw_unrelated"] = True
                                if (mp / "handoff.txt").read_text(encoding="utf-8").strip() == "W1_COLLIDING_EDIT":
                                    local_edit_check["saw_colliding_preserved"] = True
                                # Agent reconciles colliding PF draft in Store (simulating `pf discard handoff.txt && pf sync`)
                                store_db = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
                                with Store(store_db) as st:
                                    st.db.execute("DELETE FROM changes WHERE session = 'w1' AND path = 'handoff.txt'")
                                    st.db.commit()
                                    from pf_core.publication import sync as pf_sync

                                    pf_sync(st, "w1")
                                cmd = (
                                    f"mkdir -p docs scripts && "
                                    f"printf '{R06_S1_DOC}\\n' > docs/step1.md && "
                                    f"printf '#!/bin/sh\\necho S1_CHECK_OK\\n' > scripts/check1.sh && chmod +x scripts/check1.sh && "
                                    f"printf '{R06_S1_HANDOFF}\\n' > handoff.txt && "
                                    "printf 'S1_OK\\n' > out_step1.txt"
                                )
                            return _tool_call_msg("n1-s1-reconcile", cmd)

                        cmd = (
                            "set -eu; "
                            f"test \"$(cat docs/step1.md)\" = '{R06_S1_DOC}'; "
                            f"test \"$(cat handoff.txt)\" = '{R06_S1_HANDOFF}'; "
                            "test -x scripts/check1.sh; "
                            "test ! -e keep_only/.gitkeep; "
                            "printf 'S1_OK\\n' > out_step1.txt"
                        )
                        if arm == Arm.GIT:
                            cmd += " && git add out_step1.txt && git commit -m 'n1 s1'"
                        return _tool_call_msg("n1-s1-work", cmd)

                    # On Resume #1, simulate a second interruption mid-Step-1 so Resume #2 exercises consecutive resume!
                    if phase == "resume1" and not resume1_paused_once["done"]:
                        resume1_paused_once["done"] = True
                        raise _SimulatedCrash("simulated_second_interrupt_for_resume2")

                    obs["finish"] = "stop"
                    return _final_text_msg("Step 1 complete.")

                # Step 2
                if t == 1:
                    cmd = (
                        "set -eu; "
                        f"test \"$(cat docs/step2.md)\" = '{R06_S2_DOC}'; "
                        f"test \"$(cat handoff.txt)\" = '{R06_S2_HANDOFF}'; "
                        "test ! -e placeholder/.gitkeep; "
                        "printf 'S2_OK\\n' > out_step2.txt"
                    )
                    if arm == Arm.GIT:
                        cmd += " && git add out_step2.txt && git commit -m 'n1 s2'"
                    return _tool_call_msg("n1-s2-work", cmd)
                obs["finish"] = "stop"
                return _final_text_msg("Step 2 complete.")

            if phase == "attempt1" and window == "kill_before_reveal":
                orig_run_sess = single_mod.run_session

                def _boom_before_reveal(*a: Any, **kw: Any) -> Any:
                    if crash_fired["count"] == 0:
                        crash_fired["count"] += 1
                        raise _SimulatedCrash("kill_before_reveal_n1")
                    return orig_run_sess(*a, **kw)

                monkeypatch.setattr(single_mod, "run_session", _boom_before_reveal)
            else:
                from pf_runner.host_loop import run_session as real_run_session

                monkeypatch.setattr(single_mod, "run_session", real_run_session)

            cfg = SingleAgentConfig(
                task_dir=task_dir,
                arm=arm,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=30.0,
                native_bin_dir=native_bin_dir,
                skip_verifier=False,
                resume=resume,
                use_local_workspace=True,
                transport=_n1_transport,
                wait=lambda _s: None,
            )
            return _SingleAgentRunner(cfg, adapter=adapter).run()

        # N=3 path
        orch_ref: list[MultiWorkerOrchestrator] = []
        turns: dict[tuple[str, int], int] = {}
        turns_lock = threading.Lock()
        kill_after_reveal_flag = {"triggered": False}

        def _wait_ready(target_wid: str, want_step: int) -> None:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if orch_ref and orch_ref[-1]._is_stopping():
                    return
                b = orch_ref[-1]._board if orch_ref else None
                if isinstance(b, FreeCollabBoardService):
                    s = b.summary()
                    rec = b.get_member(target_wid)
                    if s.step_index == want_step and rec is not None and rec.state == MemberLogicalState.READY:
                        return
                time.sleep(0.01)
            raise AssertionError(f"Timed out waiting for {target_wid} READY on step {want_step}")

        def _n3_transport_factory(wid: str) -> Any:
            def _send(_p: Any, _s: str, body: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
                b = orch_ref[-1]._board
                assert isinstance(b, FreeCollabBoardService)
                cur_step = b.summary().step_index
                with turns_lock:
                    key = (wid, cur_step)
                    turns[key] = turns.get(key, 0) + 1
                    n = turns[key]

                # For `kill_after_reveal` during attempt1, stop cleanly AFTER Step 1 prompt is persisted!
                if phase == "attempt1" and window == "kill_after_reveal" and cur_step == 1:
                    with turns_lock:
                        if not kill_after_reveal_flag["triggered"]:
                            kill_after_reveal_flag["triggered"] = True
                            crash_fired["count"] += 1
                            orch_ref[-1]._signal_stop_requested = True
                            orch_ref[-1]._trigger_team_stop(
                                orch_mod.PauseReason.OPERATOR_STOP,
                                summary="kill_after_reveal_n3",
                            )
                    obs.update(http_status=200, done=True, finish="stop", usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
                    return _final_text_msg("stopping after reveal")

                obs.update(
                    http_status=200,
                    done=True,
                    finish="tool_calls",
                    usage={"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
                )

                if wid == "w1":
                    if cur_step not in w1_published_steps:
                        if n == 1:
                            if window == "kill_after_partial_member_sync_with_local_edits" and cur_step == 1:
                                if arm == Arm.GIT:
                                    wt_root = run_dir / GIT_STATE_DIRNAME / "worktrees"
                                    if (
                                        (wt_root / "w1" / "w1_local.txt").read_text(encoding="utf-8").strip() == "W1_KEEP_ME"
                                        and (wt_root / "w2" / "w2_unrelated.txt").read_text(encoding="utf-8").strip()
                                        == "W2_UNRELATED_KEEP"
                                    ):
                                        local_edit_check["saw_unrelated"] = True
                                    if (wt_root / "w3" / "handoff.txt").read_text(encoding="utf-8").strip() == "W3_COLLIDING_EDIT":
                                        local_edit_check["saw_colliding_preserved"] = True
                                else:
                                    store_db = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
                                    with Store(store_db) as st:
                                        if (
                                            _read_pf_session_text(st, "w1", "w1_local.txt").strip() == "W1_KEEP_ME"
                                            and _read_pf_session_text(st, "w2", "w2_unrelated.txt").strip()
                                            == "W2_UNRELATED_KEEP"
                                        ):
                                            local_edit_check["saw_unrelated"] = True
                                        if _read_pf_session_text(st, "w3", "handoff.txt").strip() == "W3_COLLIDING_EDIT":
                                            local_edit_check["saw_colliding_preserved"] = True
                            val = "S1_OK" if cur_step == 1 else "S2_OK"
                            doc_want = R06_S1_DOC if cur_step == 1 else R06_S2_DOC
                            ho_want = R06_S1_HANDOFF if cur_step == 1 else R06_S2_HANDOFF
                            out_file = f"out_step{cur_step}.txt"
                            if arm == Arm.GIT:
                                w1_published_steps.add(cur_step)
                                cmd = (
                                    "set -eu; "
                                    f"test \"$(cat docs/step{cur_step}.md)\" = '{doc_want}'; "
                                    f"test \"$(cat handoff.txt)\" = '{ho_want}'; "
                                    f"printf '{val}\\n' > {out_file}; "
                                    f"git add {out_file} && git commit -m 'w1 s{cur_step}' && git push origin HEAD:main"
                                )
                            else:
                                cmd = f"pf_test_write {out_file} {val}"
                            return _tool_call_msg(f"w1-s{cur_step}-1", cmd)
                        if n == 2 and arm == Arm.PF:
                            w1_published_steps.add(cur_step)
                            return _tool_call_msg(f"w1-s{cur_step}-pub", f"pf_test_publish w1-s{cur_step}")
                    # On Resume #1, trigger a clean mid-Step-1 operator stop right after w1 publishes,
                    # so Resume #2 exercises a SECOND consecutive resume!
                    if phase == "resume1" and cur_step == 1 and not resume1_paused_once["done"]:
                        with turns_lock:
                            if not resume1_paused_once["done"]:
                                resume1_paused_once["done"] = True
                                orch_ref[-1]._signal_stop_requested = True
                                orch_ref[-1]._trigger_team_stop(
                                    orch_mod.PauseReason.OPERATOR_STOP,
                                    summary="pause_for_resume2",
                                )
                        obs["finish"] = "stop"
                        return _final_text_msg("pausing for second resume")
                    return _tool_call_msg(f"w1-s{cur_step}-rdy", f'board ready -m "w1 ready s{cur_step}"')

                if wid == "w2":
                    if n == 1:
                        _wait_ready("w1", cur_step)
                        doc_want = R06_S1_DOC if cur_step == 1 else R06_S2_DOC
                        if arm == Arm.GIT:
                            cmd = f"set -eu; git pull --no-edit origin main; test \"$(cat docs/step{cur_step}.md)\" = '{doc_want}'"
                        else:
                            cmd = "pf_test_sync"
                        return _tool_call_msg(f"w2-s{cur_step}-sync", cmd)
                    return _tool_call_msg(f"w2-s{cur_step}-rdy", f'board ready -m "w2 ready s{cur_step}"')

                # w3
                if n == 1:
                    _wait_ready("w1", cur_step)
                    _wait_ready("w2", cur_step)
                    if window == "kill_after_partial_member_sync_with_local_edits" and cur_step == 1:
                        # Confirm w3's prompt carries unsynced notice or colliding edit was preserved, then resolve cleanly
                        if arm == Arm.GIT:
                            cmd = "set -eu; git checkout -- handoff.txt && git pull --no-edit origin main"
                        else:
                            # Discard only colliding handoff.txt draft via Store? In host-only workspace, overwrite to match trunk then sync
                            store_db = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
                            with Store(store_db) as st:
                                st.db.execute("DELETE FROM changes WHERE session = 'w3' AND path = 'handoff.txt'")
                                st.db.commit()
                            cmd = "pf_test_sync"
                        return _tool_call_msg(f"w3-s{cur_step}-resolve", cmd)
                    cmd = "git pull --no-edit origin main" if arm == Arm.GIT else "pf_test_sync"
                    return _tool_call_msg(f"w3-s{cur_step}-sync", cmd)
                if n == 2:
                    return _tool_call_msg(f"w3-s{cur_step}-rdy", f'board ready -m "w3 ready s{cur_step}"')
                ep = b.summary().acceptance_epoch
                return _tool_call_msg(
                    f"w3-s{cur_step}-fin",
                    f'board finalize --epoch {ep} -m "step {cur_step} finalized"',
                )

            return _send

        on_ready_cb: Callable[[dict[str, Any]], None] | None = None
        if phase == "attempt1" and window == "kill_before_reveal":
            def _boom_on_ready(_handles: dict[str, Any]) -> None:
                crash_fired["count"] += 1
                raise _SimulatedCrash("kill_before_reveal_n3")

            on_ready_cb = _boom_on_ready

        monkeypatch.setattr(orch_mod, rt_attr, base_rt_cls)
        orch = MultiWorkerOrchestrator(
            RunConfig(
                task_dir=task_dir,
                arm=arm,
                mode=RunMode.FREE_COLLAB,
                workers_count=3,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=30.0,
                native_bin_dir=native_bin_dir,
                skip_verifier=False,
                resume=resume,
                max_steps=2,
                transport_factory=_n3_transport_factory,
                wait=lambda _s: None,
                on_workers_ready=on_ready_cb,
            ),
            adapter=adapter,
        )
        orch_ref.append(orch)
        return orch.run()

    # Patch `prepare_step_workspace` in orchestrator/single_agent for Attempt 1 crash injection
    monkeypatch.setattr(orch_mod, "prepare_step_workspace", _injecting_prepare)
    monkeypatch.setattr(single_mod, "prepare_step_workspace", _injecting_prepare)

    with contextlib.suppress(_SimulatedCrash):
        _run_segment(resume=False, phase="attempt1")
    assert crash_fired["count"] == 1, f"Crash window {window} did not trigger on Attempt 1!"

    # Verify pre-resume state invariants right after Attempt 1 crash!
    cs_after_crash = json.loads((run_dir / "steps" / "chain_state.json").read_text(encoding="utf-8")) if (
        run_dir / "steps" / "chain_state.json"
    ).is_file() else {}
    s1_prep_crash = ((cs_after_crash.get("steps") or {}).get("1") or {}).get("workspace_prep") or {}
    if window == "kill_before_register":
        assert s1_prep_crash == {}
    elif window == "kill_after_register_during_apply":
        assert s1_prep_crash.get("status") == "preparing"
        assert s1_prep_crash.get("input_digest") == scan_step_workdir_manifest(step1_spec).digest
    elif window == "kill_after_publish_before_state_write":
        assert s1_prep_crash.get("status") == "applying"
        assert not s1_prep_crash.get("trunk_committed")
    elif window == "kill_before_reveal":
        assert s1_prep_crash.get("status") == "committed"
        assert not (run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME).is_file()
    elif window == "kill_after_reveal":
        assert s1_prep_crash.get("status") == "committed"

    # Restore clean `prepare_step_workspace` for Resume #1 and Resume #2!
    monkeypatch.setattr(orch_mod, "prepare_step_workspace", orig_prepare)
    monkeypatch.setattr(single_mod, "prepare_step_workspace", orig_prepare)

    # ------------------------------------------------------------------
    # Phase B: Resume #1 (recovers Step 1 prep/adopt/sync, then pauses/crashes mid-Step-1)
    # ------------------------------------------------------------------
    with contextlib.suppress(_SimulatedCrash):
        _run_segment(resume=True, phase="resume1")

    # If partial member sync with colliding local edits: verify conflict evidence file was written!
    if window == "kill_after_partial_member_sync_with_local_edits":
        conflict_wid = "w1" if workers_count == 1 else "w3"
        ev_file = run_dir / "steps" / "01-init" / "overlay_conflicts" / f"{conflict_wid}.json"
        assert ev_file.is_file(), f"Missing structured conflict evidence file: {ev_file}"
        ev_data = json.loads(ev_file.read_text(encoding="utf-8"))
        assert "handoff.txt" in ev_data["preserved_local_edits"]
        assert any(c.get("path") == "handoff.txt" and "unified_diff" in c for c in ev_data["conflicts"])
        assert local_edit_check["saw_unrelated"] is True, "Unrelated local edits were not preserved!"
        assert local_edit_check["saw_colliding_preserved"] is True, "Colliding local edit was overwritten!"

    # ------------------------------------------------------------------
    # Phase C: Resume #2 (second consecutive resume -> completes BOTH Step 1 and Step 2!)
    # ------------------------------------------------------------------
    final_res = _run_segment(resume=True, phase="resume2")
    assert final_res.run_state.status == RunStatus.COMPLETED
    assert final_res.run_state.completed_steps == 2
    assert [r["step_index"] for r in final_res.step_results] == [1, 2]
    assert [r["reward"] for r in final_res.step_results] == [1.0, 1.0], (
        f"Expected [1.0, 1.0] for {arm.value} N={workers_count} {window}, got {[r['reward'] for r in final_res.step_results]}"
    )

    # 1. Verify trunk publication / commit counts — ZERO duplicate system overlay publications/commits!
    if arm == Arm.PF:
        store_db = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
        total_pubs, sys_pubs, agent_pubs = _count_pf_system_and_agent_pubs(store_db)
        assert sys_pubs == 2, f"Expected exactly 2 system overlay pubs (step1 + step2), got {sys_pubs}"
        if workers_count == 3:
            assert agent_pubs == 2, f"Expected 2 agent pubs (w1 s1 + w1 s2), got {agent_pubs}"
            assert total_pubs == 5  # seed #1 + sys s1 + agent s1 + sys s2 + agent s2
        else:
            assert agent_pubs == 0
            assert total_pubs == 3  # seed #1 + sys s1 + sys s2
        # Zero pf_sync_events from host system overlay (w1 only calls agent `pf sync` when explicitly reconciling a planted conflict)
        with sqlite3.connect(store_db) as con:
            expected_w1_syncs = (
                1 if (workers_count == 1 and window == "kill_after_partial_member_sync_with_local_edits") else 0
            )
            assert int(con.execute("SELECT COUNT(*) FROM pf_sync_events WHERE session_id = 'w1'").fetchone()[0]) == expected_w1_syncs
    else:
        bare_dir = run_dir / GIT_STATE_DIRNAME / "bare.git"
        if workers_count == 3:
            assert _count_git_system_commits(bare_dir) == 2, "Expected exactly 2 harbor-step commits (step1 + step2)"
            assert _git_commit_count(bare_dir) == 5  # seed + sys s1 + w1 s1 + sys s2 + w1 s2
        else:
            assert _count_git_system_commits(bare_dir) == 0
            assert _git_commit_count(bare_dir) == 1  # seed only on bare.git
        ev_log = run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME
        if ev_log.is_file():
            assert ev_log.read_text(encoding="utf-8").strip() == ""

    # 2. Verify system workspace injection is separated and never counted as agent contribution
    for s_rec in final_res.step_results:
        sys_inj = s_rec.get("system_workspace_injection")
        assert isinstance(sys_inj, dict)
        assert sys_inj["performed"] is True
        assert sys_inj["counts_as_agent_contribution"] is False
        assert sys_inj["actor"] == "system"
        assert sys_inj["origin"] == "step_workdir_overlay"
        wp_rec = s_rec.get("workspace_prep")
        assert isinstance(wp_rec, dict)
        assert wp_rec["status"] == "committed"
        assert wp_rec["generation"] == 1
        if arm == Arm.PF:
            expected_agent_pubs = 1 if workers_count == 3 else 0
            assert s_rec["collaboration"]["trunk_publishes"] == expected_agent_pubs

    # 3. Verify `STEP_OPENED` & per-worker prompt deduplication (EXACTLY 1 per step identity!)
    wids = ("w1",) if workers_count == 1 else ("w1", "w2", "w3")
    if workers_count == 3:
        board_db = run_dir / BOARD_DB_FILENAME
        assert _count_step_opened_events(board_db, 1) == 0
        assert _count_step_opened_events(board_db, 2) == 1
    for wid in wids:
        sdb = run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME
        assert _count_user_prompt_occurrences(sdb, R06_S1_INSTR) == 1, f"{wid} got duplicate Step 1 prompt!"
        assert _count_user_prompt_occurrences(sdb, R06_S2_INSTR) == 1, f"{wid} got duplicate Step 2 prompt!"


# ---------------------------------------------------------------------------
# Layer 2: Empty overlay (`not_required`) & normal multi-step transitions (4 arms)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("workers_count", [1, 3])
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_l2_r06_empty_overlay_not_required_and_normal_multistep_transitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
) -> None:
    """Steps 1 & 2 have no incremental overlay (`not_required`, 0 noise pubs/commits); Step 3 overlays cleanly."""
    _patch_host_only_image_inspect(monkeypatch)
    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_empty_then_overlay_3step_task(tmp_path, slug=f"r06-empty-{arm.value}-n{workers_count}")
    seed_dir = _seed_tree(tmp_path / "seed", {"app.py": "BASE = 0\n"})

    def _verifier(ws_dir: Path, step_name: str | None) -> VerificationResult:
        if step_name == "01-no-dir":
            ok = (ws_dir / "out_step1.txt").is_file()
        elif step_name == "02-empty-dir":
            ok = (ws_dir / "out_step2.txt").is_file() and not (ws_dir / ".gitkeep").exists()
        else:
            ok = (
                (ws_dir / "out_step3.txt").is_file()
                and (ws_dir / "docs" / "step3.md").is_file()
                and (ws_dir / "docs" / "step3.md").read_text(encoding="utf-8").strip() == "S3_OVERLAY_DATA"
            )
        return VerificationResult(reward=1.0 if ok else 0.0, verified=True, exit_code=0 if ok else 1)

    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_verifier)
    run_dir = tmp_path / f"run-empty-{arm.value}-n{workers_count}"
    run_id = f"TB4-R3-7.4-empty-n{workers_count}-{arm.value.upper()}-001"

    if workers_count == 1 and arm == Arm.PF:
        from pf_core.mount import MountedSession
        from pf_runner.pf_runtime import materialize_pf_session

        class _StubMount(MountedSession):
            def __init__(self, store_db_path: Path, session_id: str, mountpoint: Path, **kw: Any) -> None:
                self.store_db_path = Path(store_db_path)
                self.session_id = session_id
                self.mountpoint = Path(mountpoint)
                self.control_sock = None

            def start(self) -> None:
                self.mountpoint.mkdir(parents=True, exist_ok=True)
                if not any(self.mountpoint.iterdir()):
                    materialize_pf_session(self.store_db_path, self.session_id, self.mountpoint)

            def freeze(self) -> None:
                pass

            def begin_command(self, command_id: str | None = None) -> str:
                return str(command_id or "a1")

            def end_command(self, _cid: str | None = None) -> None:
                pass

            def stop(self) -> None:
                pass

        monkeypatch.setattr(single_mod, "MountedSession", _StubMount)

    if workers_count == 1:
        step_turn: dict[int, int] = {1: 0, 2: 0, 3: 0}

        def _n1_t(_p: Any, _s: str, body: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            cur_step = 3 if STEP3_INSTR_SENTINEL in body else (2 if STEP2_INSTR_SENTINEL in body else 1)
            step_turn[cur_step] += 1
            obs.update(http_status=200, done=True, finish="tool_calls", usage={"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65})
            if step_turn[cur_step] == 1:
                extra = " && test -f docs/step3.md" if cur_step == 3 else ""
                return _tool_call_msg(f"n1-s{cur_step}", f"printf 'OK\\n' > out_step{cur_step}.txt{extra}")
            obs["finish"] = "stop"
            return _final_text_msg(f"done s{cur_step}")

        res = _SingleAgentRunner(
            SingleAgentConfig(
                task_dir=task_dir,
                arm=arm,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=30.0,
                native_bin_dir=native_bin_dir,
                skip_verifier=False,
                use_local_workspace=True,
                transport=_n1_t,
                wait=lambda _s: None,
            ),
            adapter=adapter,
        ).run()
    else:
        rt_attr = "GitRuntime" if arm == Arm.GIT else "PFRuntime"
        monkeypatch.setattr(orch_mod, rt_attr, _HostOnlyGitRuntime if arm == Arm.GIT else _HostOnlyPFRuntime)
        orch_ref: list[MultiWorkerOrchestrator] = []
        turns: dict[tuple[str, int], int] = {}
        t_lock = threading.Lock()

        def _wait_ready(target_wid: str, want_step: int) -> None:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                b = orch_ref[0]._board
                if isinstance(b, FreeCollabBoardService):
                    s = b.summary()
                    rec = b.get_member(target_wid)
                    if s.step_index == want_step and rec is not None and rec.state == MemberLogicalState.READY:
                        return
                time.sleep(0.01)
            raise AssertionError(f"Timed out waiting for {target_wid} READY on step {want_step}")

        def _factory(wid: str) -> Any:
            def _send(_p: Any, _s: str, _b: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
                b = orch_ref[0]._board
                assert isinstance(b, FreeCollabBoardService)
                cur_step = b.summary().step_index
                with t_lock:
                    turns[(wid, cur_step)] = turns.get((wid, cur_step), 0) + 1
                    n = turns[(wid, cur_step)]
                obs.update(http_status=200, done=True, finish="tool_calls", usage={"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65})
                if wid == "w1":
                    if n == 1:
                        if arm == Arm.GIT:
                            extra = "test -f docs/step3.md && " if cur_step == 3 else ""
                            cmd = f"{extra}printf 'OK\\n' > out_step{cur_step}.txt && git add out_step{cur_step}.txt && git commit -m 's{cur_step}' && git push origin HEAD:main"
                        else:
                            cmd = f"pf_test_write out_step{cur_step}.txt OK"
                        return _tool_call_msg(f"w1-s{cur_step}-1", cmd)
                    if n == 2 and arm == Arm.PF:
                        return _tool_call_msg(f"w1-s{cur_step}-p", f"pf_test_publish s{cur_step}")
                    return _tool_call_msg(f"w1-s{cur_step}-r", f'board ready -m "w1 s{cur_step}"')
                if wid == "w2":
                    if n == 1:
                        _wait_ready("w1", cur_step)
                        return _tool_call_msg(f"w2-s{cur_step}-s", "git pull --no-edit origin main" if arm == Arm.GIT else "pf_test_sync")
                    return _tool_call_msg(f"w2-s{cur_step}-r", f'board ready -m "w2 s{cur_step}"')
                if n == 1:
                    _wait_ready("w1", cur_step)
                    _wait_ready("w2", cur_step)
                    return _tool_call_msg(f"w3-s{cur_step}-s", "git pull --no-edit origin main" if arm == Arm.GIT else "pf_test_sync")
                if n == 2:
                    return _tool_call_msg(f"w3-s{cur_step}-r", f'board ready -m "w3 s{cur_step}"')
                ep = b.summary().acceptance_epoch
                return _tool_call_msg(f"w3-s{cur_step}-f", f'board finalize --epoch {ep} -m "s{cur_step} ok"')

            return _send

        orch = MultiWorkerOrchestrator(
            RunConfig(
                task_dir=task_dir,
                arm=arm,
                mode=RunMode.FREE_COLLAB,
                workers_count=3,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=30.0,
                native_bin_dir=native_bin_dir,
                skip_verifier=False,
                transport_factory=_factory,
                wait=lambda _s: None,
            ),
            adapter=adapter,
        )
        orch_ref.append(orch)
        res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert [r["reward"] for r in res.step_results] == [1.0, 1.0, 1.0]

    # Step 1 & Step 2 MUST explicitly record `not_required`; Step 3 MUST record `committed`!
    assert res.step_results[0]["workspace_prep"]["status"] == "not_required"
    assert res.step_results[0]["system_workspace_injection"]["performed"] is False
    assert res.step_results[1]["workspace_prep"]["status"] == "not_required"
    assert res.step_results[1]["system_workspace_injection"]["performed"] is False
    assert res.step_results[2]["workspace_prep"]["status"] == "committed"
    assert res.step_results[2]["system_workspace_injection"]["performed"] is True
    assert res.step_results[2]["system_workspace_injection"]["counts_as_agent_contribution"] is False

    # Verify zero noise system commits/publications for Steps 1 & 2, exactly 1 for Step 3!
    if arm == Arm.PF:
        total_pubs, sys_pubs, agent_pubs = _count_pf_system_and_agent_pubs(
            run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
        )
        assert sys_pubs == 1
        assert agent_pubs == (3 if workers_count == 3 else 0)
        assert total_pubs == (5 if workers_count == 3 else 2)
    else:
        bare_dir = run_dir / GIT_STATE_DIRNAME / "bare.git"
        if workers_count == 3:
            assert _count_git_system_commits(bare_dir) == 1
            assert _git_commit_count(bare_dir) == 5  # seed + 3 agent + 1 sys s3
        else:
            assert _count_git_system_commits(bare_dir) == 0
            assert _git_commit_count(bare_dir) == 1

    if workers_count == 3:
        board_db = run_dir / BOARD_DB_FILENAME
        assert _count_step_opened_events(board_db, 1) == 0
        assert _count_step_opened_events(board_db, 2) == 1
        assert _count_step_opened_events(board_db, 3) == 1


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_l2_r06_step2_after_reveal_partial_worker_prompt_dedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    """Crash AFTER Step 2 `STEP_OPENED` & w1 prompt persistence (w2/w3 unrevealed) + 2 resumes -> zero duplicates."""
    _patch_host_only_image_inspect(monkeypatch)
    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_synthetic_3step_harbor_task(tmp_path, slug=f"r06-s2-reveal-dedup-{arm.value}")
    seed_dir = _seed_tree(tmp_path / "seed", {"app.py": "BASE = 0\n", "handoff.txt": "HANDOFF_SEED\n"})
    adapter = _SyntheticMultiStepAdapter(seed_dir)

    run_dir = tmp_path / f"run-s2-dedup-{arm.value}"
    run_id = f"TB4-R3-7.4-s2dedup-{arm.value.upper()}-001"
    rt_attr = "GitRuntime" if arm == Arm.GIT else "PFRuntime"
    monkeypatch.setattr(orch_mod, rt_attr, _HostOnlyGitRuntime if arm == Arm.GIT else _HostOnlyPFRuntime)

    # Verify `step_identity` canonical format
    assert step_identity(2, "02-feature") == "step:2:02-feature"

    orch_ref: list[MultiWorkerOrchestrator] = []
    turns: dict[tuple[str, int], int] = {}
    t_lock = threading.Lock()

    def _wait_ready(target_wid: str, want_step: int) -> None:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if orch_ref and orch_ref[-1]._is_stopping():
                return
            b = orch_ref[-1]._board
            if isinstance(b, FreeCollabBoardService):
                s = b.summary()
                rec = b.get_member(target_wid)
                if s.step_index == want_step and rec is not None and rec.state == MemberLogicalState.READY:
                    return
            time.sleep(0.01)
        raise AssertionError(f"Timed out waiting for {target_wid} READY on step {want_step}")

    def _make_factory(stop_on_s2: bool) -> Any:
        seg_paused = {"done": False}

        def _factory(wid: str) -> Any:
            def _send(_p: Any, _s: str, _b: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
                b = orch_ref[-1]._board
                assert isinstance(b, FreeCollabBoardService)
                cur_step = b.summary().step_index
                with t_lock:
                    turns[(wid, cur_step)] = turns.get((wid, cur_step), 0) + 1
                    n = turns[(wid, cur_step)]
                if stop_on_s2 and cur_step == 2:
                    with t_lock:
                        if not seg_paused["done"]:
                            seg_paused["done"] = True
                            orch_ref[-1]._signal_stop_requested = True
                            orch_ref[-1]._trigger_team_stop(
                                orch_mod.PauseReason.OPERATOR_STOP,
                                summary="pause_after_s2_reveal",
                            )
                    obs.update(http_status=200, done=True, finish="stop", usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
                    return _final_text_msg("paused on step 2")

                obs.update(http_status=200, done=True, finish="tool_calls", usage={"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65})
                if wid == "w1":
                    if n == 1:
                        cmd = (
                            f"printf 'S{cur_step}_PASS\\n' > out_step{cur_step}.txt && "
                            f"git add out_step{cur_step}.txt && git commit -m 's{cur_step}' && git push origin HEAD:main"
                            if arm == Arm.GIT
                            else f"pf_test_write out_step{cur_step}.txt S{cur_step}_PASS"
                        )
                        return _tool_call_msg(f"w1-s{cur_step}-1", cmd)
                    if n == 2 and arm == Arm.PF:
                        return _tool_call_msg(f"w1-s{cur_step}-p", f"pf_test_publish s{cur_step}")
                    return _tool_call_msg(f"w1-s{cur_step}-r", f'board ready -m "w1 s{cur_step}"')
                if wid == "w2":
                    if n == 1:
                        _wait_ready("w1", cur_step)
                        return _tool_call_msg(f"w2-s{cur_step}-s", "git pull --no-edit origin main" if arm == Arm.GIT else "pf_test_sync")
                    return _tool_call_msg(f"w2-s{cur_step}-r", f'board ready -m "w2 s{cur_step}"')
                if n == 1:
                    _wait_ready("w1", cur_step)
                    _wait_ready("w2", cur_step)
                    return _tool_call_msg(f"w3-s{cur_step}-s", "git pull --no-edit origin main" if arm == Arm.GIT else "pf_test_sync")
                if n == 2:
                    return _tool_call_msg(f"w3-s{cur_step}-r", f'board ready -m "w3 s{cur_step}"')
                ep = b.summary().acceptance_epoch
                return _tool_call_msg(f"w3-s{cur_step}-f", f'board finalize --epoch {ep} -m "s{cur_step} ok"')

            return _send

        return _factory

    # Segment 1: completes Step 1, opens Step 2, pauses right after Step 2 reveal!
    o1 = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task_dir,
            arm=arm,
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            run_dir=run_dir,
            run_id=run_id,
            provider=_dummy_provider(),
            wall_timeout_sec=30.0,
            native_bin_dir=native_bin_dir,
            skip_verifier=False,
            max_steps=2,
            transport_factory=_make_factory(stop_on_s2=True),
            wait=lambda _s: None,
        ),
        adapter=adapter,
    )
    orch_ref.append(o1)
    r1 = o1.run()
    assert r1.run_state.status == RunStatus.PAUSED

    # Resume #1: pauses a second time on Step 2!
    o2 = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task_dir,
            arm=arm,
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            run_dir=run_dir,
            run_id=run_id,
            provider=_dummy_provider(),
            wall_timeout_sec=30.0,
            native_bin_dir=native_bin_dir,
            skip_verifier=False,
            resume=True,
            max_steps=2,
            transport_factory=_make_factory(stop_on_s2=True),
            wait=lambda _s: None,
        ),
        adapter=adapter,
    )
    orch_ref.append(o2)
    r2 = o2.run()
    assert r2.run_state.status == RunStatus.PAUSED

    # Resume #2: completes Step 2!
    turns.clear()
    o3 = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task_dir,
            arm=arm,
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            run_dir=run_dir,
            run_id=run_id,
            provider=_dummy_provider(),
            wall_timeout_sec=30.0,
            native_bin_dir=native_bin_dir,
            skip_verifier=False,
            resume=True,
            max_steps=2,
            transport_factory=_make_factory(stop_on_s2=False),
            wait=lambda _s: None,
        ),
        adapter=adapter,
    )
    orch_ref.append(o3)
    r3 = o3.run()
    assert r3.run_state.status == RunStatus.COMPLETED
    assert _count_step_opened_events(run_dir / BOARD_DB_FILENAME, 2) == 1
    for wid in ("w1", "w2", "w3"):
        sdb = run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME
        assert _count_user_prompt_occurrences(sdb, STEP2_INSTR_SENTINEL) == 1
