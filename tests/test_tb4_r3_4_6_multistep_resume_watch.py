"""TB4-R3-4.6 comprehensive model-free test suite for multi-step recovery, accounting, and watch linkage.

Covers all three verification layers with zero paid LLM calls:
1. Layer 1 (Unit & Primitive Contracts):
   - `StepPhase` enum, `RunState` multi-step fields (`step_phase`, `step_phase_started_at`,
     `selected_steps`) & 100% single-step JSON backward compatibility.
   - `parse_breakdown_json` / `parse_verifier_logs` compact diagnostic parsing (never alters primary reward).
   - `RunDirLock` active duplicate launch rejection (`DuplicateRunnerError`, zero state mutation,
     CLI exit code 3) vs crashed stale lock auto-recovery (`IntegrityWarning(code="stale_runner_lock_recovered")`).
   - Idempotent `GitRuntime.apply_step_workdir` & `PFRuntime.apply_step_workdir` after crash between
     trunk commit/publication and worker sync (0 duplicate commits/publications, behind workers synced).
   - Per-step independent accounting (`collect_step_accounting` + `collect_summary_metrics`) proving
     exact partition across steps, zero double-counting, and strict `None` preservation for missing
     usage / unknown cost (never fabricated as `0` or `0.0`).
2. Layer 2 (4-Arm `{N=1, N=3} × {Git, PF}` Symmetric Recovery Matrix):
   - Full HOLD (`usage_limit`) -> drift tampering + stale lock -> `--resume` -> `WALL_TIMEOUT`
     (`cap_reached`) -> `--resume` -> chain completion, proving Operator Sovereignty warnings,
     provisional `cap_reached` replacement (no duplicate step records), zero Step 1 re-grading,
     strict per-step accounting closure against team summary, and `breakdown.json` diagnostics.
   - All 7 crash recovery windows between Step 1 and Step 2 across all 4 arms:
     (1) before export, (2) dirty/partial export + `.workspace.tmp.*`, (3) after export before grading,
     (4) during grading with partial logs, (5) after `verification.json` before `chain_report.json`
     (zero verifier re-run!), (6) after `chain_report.json` before advancing, (7a) mid-overlay crash,
     (7b) post-`open_next_step` partial prompt injection recovery (zero duplicate prompt injection!).
   - Concurrent duplicate runner rejection during live `step_phase == "verifying"` with zero state mutation.
3. Layer 3 (Real Docker + Real `libfuse3` + Real `GitRpcServer` + Real `swe-milestone-watch`):
   - Real 4-arm (`{N=1, N=3} × {Git, PF}`) multi-step run on cached busybox image with real C11 CLI:
     * Mid-Step-1 `step_phase == "verifying"` live watch inspection (N=3 containers alive &
       `board.sqlite3:meta.finalized == "1"` -> zero `orphan_resource`, zero premature `trial_complete`,
       zero `schema_drift`).
     * Step 2 `HOLD` -> zero residual containers/FUSE mounts & truncated WALs -> real watch replay
       detects `run_hold`.
     * `--resume` -> completes Step 2, writes `breakdown.json`, verifies per-step independent
       accounting & real watch replay reports `trial_complete` with zero residual resources.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import pf_runner.cli as cli_mod
import pf_runner.orchestrator as orch_mod
from pf_core.contracts import STORE_DB_FILENAME
from pf_core.store import Store
from pf_plugins.harbor.artifacts import compute_workspace_manifest_digest
from pf_plugins.harbor.results import VerificationResult, parse_breakdown_json, parse_verifier_logs
from pf_runner.board import FreeCollabBoardService
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    PF_STATE_DIRNAME,
    RUN_CONFIG_FILENAME,
    RUN_STATE_FILENAME,
    RUNNER_LOCK_FILENAME,
    SESSION_DB_FILENAME,
    STEPS_DIRNAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    DuplicateRunnerError,
    PauseReason,
    RunMode,
    RunState,
    RunStatus,
    StepPhase,
)
from pf_runner.git_runtime import GIT_STATE_DIRNAME, _run_host_git
from pf_runner.host_archive import archive, finish_attempt, start_attempt
from pf_runner.host_provider import GoUsageLimitError, Provider
from pf_runner.metrics import collect_step_accounting, collect_summary_metrics
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig
from pf_runner.run_lock import ChainStateStore, RunDirLock, read_runner_lock_info
from pf_runner.single_agent import SingleAgentConfig, _SingleAgentRunner
from tests.test_tb4_r3_4_5_multistep_progression import (
    NATIVE_BUILD_DIR,
    PYTHONLESS_IMAGE,
    STEP1_INSTR_SENTINEL,
    STEP2_INSTR_SENTINEL,
    STEP3_INSTR_SENTINEL,
    _assert_wal_truncated,
    _assert_zero_orphan_containers_and_mounts,
    _create_synthetic_3step_harbor_task,
    _dummy_provider,
    _final_text_msg,
    _git_commit_count,
    _has_docker_image,
    _has_fuse_support,
    _has_native_binaries,
    _HostOnlyGitRuntime,
    _HostOnlyPFRuntime,
    _install_fake_pf_mounted_session,
    _make_host_only_bin_dir,
    _patch_host_only_image_inspect,
    _pf_publication_and_version_counts,
    _seed_tree,
    _synthetic_3step_verifier,
    _SyntheticMultiStepAdapter,
    _tool_call_msg,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
WATCH_REPO = REPO_ROOT.parent / "swe-milestone-watch"


def _load_swe_watch_modules() -> tuple[Any, Any, Any]:
    """Dynamically load real read-only `swe-milestone-watch` modules without mutating watch repo."""
    if not WATCH_REPO.is_dir():
        pytest.skip(f"swe-milestone-watch repo not found at {WATCH_REPO}")
    if str(WATCH_REPO) not in sys.path:
        sys.path.insert(0, str(WATCH_REPO))
    loaded = []
    for mod_name in ("contracts", "probes", "swe_watch"):
        spec = importlib.util.spec_from_file_location(mod_name, WATCH_REPO / f"{mod_name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        loaded.append(mod)
    return loaded[0], loaded[1], loaded[2]


def _write_sample_breakdown(log_dir: Path, *, reward: float = 1.0, passed: int = 8, total: int = 8) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    p = log_dir / "breakdown.json"
    p.write_text(
        json.dumps(
            {
                "reward": reward,
                "families": {
                    "behavior": 1.0,
                    "migrated": reward,
                    "regression": 1.0,
                    "T1": reward,
                    "T2": 1.0,
                },
                "inputs": {"own_tests": 1.0, "migrated": reward, "regression": 1.0},
                "recorded": {
                    "score": passed / max(1, total),
                    "passed": passed,
                    "total": total,
                    "retried": [],
                    "retry_survived": [],
                    "failures": [] if passed == total else ["case-fail-1"],
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return p


def _step_from_request_body(body: str) -> int:
    """Determine highest disclosed step in a serialized model request body."""
    if STEP3_INSTR_SENTINEL in body:
        return 3
    if STEP2_INSTR_SENTINEL in body:
        return 2
    if STEP1_INSTR_SENTINEL in body:
        return 1
    return 1


def _n3_write_and_publish_cmd(arm: Arm, rel: str, content: str, msg: str, *, host_only: bool) -> str:
    if arm == Arm.GIT:
        return f"printf '{content}\\n' > {rel} && git add {rel} && git commit -m '{msg}' && git push origin HEAD:main"
    if host_only:
        return f"pf_test_write {rel} {content}"
    return f"printf '{content}\\n' > {rel} && pf publish -m '{msg}'"


def _n3_publish_only_cmd(arm: Arm, msg: str, *, host_only: bool) -> str:
    if arm == Arm.GIT:
        return "git push origin HEAD:main"
    if host_only:
        return f"pf_test_publish {msg}"
    return f"pf publish -m '{msg}'"


# ===========================================================================
# LAYER 1 — Unit & Primitive Contracts
# ===========================================================================


def test_l1_contracts_step_phase_breakdown_and_single_step_compat(tmp_path: Path) -> None:
    """Verify StepPhase, RunState multi-step fields, single-step omission, and breakdown.json parsing."""
    assert {str(p) for p in StepPhase} == {"running", "verifying", "advancing", "completed"}
    assert RUNNER_LOCK_FILENAME == ".runner.lock"

    # Single-step RunState MUST omit multi-step optional keys.
    single_state = RunState(
        run_id="TB4-R3-4.6-single-PF-001",
        task_slug="demo-single",
        arm=Arm.PF,
        mode=RunMode.SINGLE,
        status=RunStatus.RUNNING,
        workers_count=1,
        model="mock",
        provider="mock",
        git_commit_short="cd41a90",
    )
    single_dict = single_state.to_dict()
    assert "step_phase" not in single_dict
    assert "step_phase_started_at" not in single_dict
    assert "selected_steps" not in single_dict
    assert "total_steps" not in single_dict
    assert "completed_steps" not in single_dict

    # Multi-step RunState round-trips all fields cleanly.
    ms_state = RunState(
        run_id="TB4-R3-4.6-ms-PF-001",
        task_slug="demo-ms",
        arm=Arm.PF,
        mode=RunMode.FREE_COLLAB,
        status=RunStatus.RUNNING,
        workers_count=3,
        model="mock",
        provider="mock",
        git_commit_short="cd41a90",
        step_index=2,
        step_name="02-feature",
        total_steps=3,
        selected_steps=3,
        completed_steps=1,
        step_phase=str(StepPhase.VERIFYING),
        step_phase_started_at="2026-12-19T04:00:00Z",
    )
    rt = RunState.from_json(ms_state.to_json())
    assert rt.step_phase == "verifying"
    assert rt.step_phase_started_at == "2026-12-19T04:00:00Z"
    assert rt.selected_steps == 3
    assert rt.total_steps == 3
    assert rt.completed_steps == 1

    # breakdown.json diagnostic parsing must NEVER override primary reward.txt.
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True)
    (log_dir / "reward.txt").write_text("0.75\n", encoding="utf-8")
    _write_sample_breakdown(log_dir, reward=0.99, passed=7, total=8)
    bd = parse_breakdown_json(log_dir)
    assert bd is not None
    assert bd["families"]["T1"] == 0.99
    assert bd["recorded"]["passed"] == 7
    assert bd["recorded"]["total"] == 8
    assert bd["recorded"]["failures_count"] == 1
    vr = parse_verifier_logs(log_dir)
    assert vr.reward == pytest.approx(0.75)
    assert vr.reward_details["breakdown"]["recorded"]["passed"] == 7


def test_l1_run_dir_lock_duplicate_active_vs_stale_crash_and_cli_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify active flock rejection, zero state mutation, crashed lock recovery, and CLI exit 3."""
    run_dir = tmp_path / "locked-run"
    run_dir.mkdir(parents=True)
    sentinel_state = run_dir / RUN_STATE_FILENAME
    sentinel_state.write_text('{"sentinel": "untouched"}\n', encoding="utf-8")

    # 1. Active lock held in-process rejects concurrent acquire with DuplicateRunnerError.
    lock1 = RunDirLock(run_dir, run_id="TB4-R3-4.6-lock-PF-001", mode="free-collab", arm="pf")
    assert lock1.acquire() == []
    info = read_runner_lock_info(run_dir)
    assert info["state"] == "active"
    assert info["pid"] == os.getpid()

    lock2 = RunDirLock(run_dir, run_id="TB4-R3-4.6-lock-PF-001", mode="free-collab", arm="pf")
    with pytest.raises(DuplicateRunnerError) as exc_info:
        lock2.acquire()
    assert exc_info.value.holder.get("pid") == os.getpid()
    assert sentinel_state.read_text(encoding="utf-8") == '{"sentinel": "untouched"}\n'

    # CLI catches DuplicateRunnerError and exits with code 3 without touching run_state.json.
    monkeypatch.setattr(
        cli_mod,
        "_resolve_common_args",
        lambda _args, **_kw: cli_mod._ResolvedCommonArgs(
            provider=_dummy_provider(),
            model_name="mock",
            network_policy="none",
            allow_internet=False,
            verifier_allow_internet=False,
            host_user_fallback=True,
            policy_path=None,
            wall_timeout_sec=60,
            max_total_tokens=1_000_000,
            compact_threshold_tokens=None,
            compact_tail_tokens=16_000,
        ),
    )
    monkeypatch.setattr(
        cli_mod,
        "run_single_agent",
        lambda **_kw: (_ for _ in ()).throw(
            DuplicateRunnerError("busy", run_dir=run_dir, lock_path=run_dir / RUNNER_LOCK_FILENAME, holder=info)
        ),
    )
    task_dir = _create_synthetic_3step_harbor_task(tmp_path)
    rc_cli = cli_mod.main(
        [
            "--mode",
            "single",
            "--task",
            str(task_dir),
            "--arm",
            "pf",
            "--run-dir",
            str(run_dir),
            "--run-id",
            "TB4-R3-4.6-lock-PF-001",
            "--model",
            "mock",
            "--json",
        ]
    )
    assert rc_cli == 3
    assert sentinel_state.read_text(encoding="utf-8") == '{"sentinel": "untouched"}\n'

    # Clean release rewrites state="released" without unlinking inode.
    inode_before = (run_dir / RUNNER_LOCK_FILENAME).stat().st_ino
    lock1.release()
    assert (run_dir / RUNNER_LOCK_FILENAME).is_file()
    assert (run_dir / RUNNER_LOCK_FILENAME).stat().st_ino == inode_before
    assert read_runner_lock_info(run_dir)["state"] == "released"

    # 2. Simulated ungraceful process crash (os._exit while holding lock): kernel releases flock!
    crash_script = (
        "import os; from pathlib import Path; "
        "from pf_runner.run_lock import RunDirLock; "
        f"lk = RunDirLock(Path({str(run_dir)!r}), run_id='TB4-R3-4.6-lock-PF-001', mode='single', arm='pf'); "
        "lk.acquire(); "
        "os._exit(9)"
    )
    proc = subprocess.run([sys.executable, "-c", crash_script], cwd=str(REPO_ROOT), check=False)
    assert proc.returncode == 9
    assert read_runner_lock_info(run_dir)["state"] == "active"

    # New process acquires immediately with warn-only stale_runner_lock_recovered!
    lock3 = RunDirLock(run_dir, run_id="TB4-R3-4.6-lock-PF-001", mode="single", arm="pf")
    warnings = lock3.acquire()
    try:
        assert lock3.recovered_stale_lock is True
        assert any(w.code == "stale_runner_lock_recovered" for w in warnings)
        assert read_runner_lock_info(run_dir)["pid"] == os.getpid()
    finally:
        lock3.release()


def test_l1_idempotent_overlay_after_mid_transition_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate crash between trunk overlay commit/pub and worker sync -> retry syncs with 0 duplicates."""
    _patch_host_only_image_inspect(monkeypatch)
    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_synthetic_3step_harbor_task(tmp_path)
    seed_dir = _seed_tree(tmp_path / "seed", {"app.py": "V0\n", "handoff.txt": "HANDOFF_V0\n"})
    adapter = _SyntheticMultiStepAdapter(seed_dir)
    spec = adapter.load_task(task_dir)
    step2 = spec.multi_step.steps[1]

    # --- GitRuntime ---
    git_run = tmp_path / "idempotent-git"
    board_g = FreeCollabBoardService(git_run / BOARD_DB_FILENAME, worker_ids=("w1", "w2", "w3"))
    try:
        grt = _HostOnlyGitRuntime(
            run_dir=git_run,
            run_id="TB4-R3-4.6-idem-Git-001",
            spec=spec,
            adapter=adapter,
            board=board_g,
            board_rpc_dir=git_run / "runtime" / "board-rpc",
            native_bin_dir=native_bin_dir,
        )
        grt.prepare(("w1", "w2", "w3"))
        for wid in ("w1", "w2", "w3"):
            grt.start_worker(wid)
        commits_before = _git_commit_count(grt.bare_repo_dir)
        res1 = grt.apply_step_workdir(step2)
        assert res1.applied is True
        commits_after_1 = _git_commit_count(grt.bare_repo_dir)
        assert commits_after_1 == commits_before + 1

        # Simulate crash that left w2 behind origin/main (before w2 merged overlay commit).
        w2_wt = grt.worktrees_root / "w2"
        _run_host_git(["reset", "--hard", "HEAD~1"], cwd=w2_wt)
        assert not (w2_wt / "docs" / "step2.md").exists()

        # Retry apply_step_workdir: ZERO duplicate commit on bare.git, AND w2 gets synced cleanly!
        res2 = grt.apply_step_workdir(step2)
        assert _git_commit_count(grt.bare_repo_dir) == commits_after_1
        assert "w2" in res2.synced_workers
        assert (w2_wt / "docs" / "step2.md").is_file()
        grt.stop_all_workers()
        grt.close()
    finally:
        board_g.close()

    # --- PFRuntime ---
    pf_run = tmp_path / "idempotent-pf"
    board_p = FreeCollabBoardService(pf_run / BOARD_DB_FILENAME, worker_ids=("w1", "w2", "w3"))
    try:
        prt = _HostOnlyPFRuntime(
            run_dir=pf_run,
            run_id="TB4-R3-4.6-idem-PF-001",
            spec=spec,
            adapter=adapter,
            board=board_p,
            board_rpc_dir=pf_run / "runtime" / "board-rpc",
            native_bin_dir=native_bin_dir,
        )
        prt.prepare(("w1", "w2", "w3"))
        for wid in ("w1", "w2", "w3"):
            prt.start_worker(wid)
        pubs_before, _ = _pf_publication_and_version_counts(prt.store_db_path)
        pres1 = prt.apply_step_workdir(step2)
        assert pres1.applied is True
        pubs_after_1, _ = _pf_publication_and_version_counts(prt.store_db_path)
        assert pubs_after_1 == pubs_before + 1

        # Simulate crash leaving w2 behind latest publication (basis = 1).
        with Store(prt.store_db_path) as st:
            st.db.execute("UPDATE sessions SET basis = 1 WHERE id = 'w2'")
            st.db.commit()

        # Retry apply_step_workdir: ZERO duplicate publication, AND w2 synced back to latest pub!
        pres2 = prt.apply_step_workdir(step2)
        pubs_after_2, _ = _pf_publication_and_version_counts(prt.store_db_path)
        assert pubs_after_2 == pubs_after_1
        assert "w2" in pres2.synced_workers
        with Store(prt.store_db_path) as st:
            row = st.db.execute("SELECT basis FROM sessions WHERE id = 'w2'").fetchone()
            assert int(row[0]) == pubs_after_1
        prt.stop_all_workers()
        prt.close()
    finally:
        board_p.close()


def test_l1_per_step_accounting_missing_usage_and_unknown_cost_stay_none(tmp_path: Path) -> None:
    """Verify exact per-step partitioning and strict None preservation when usage or cost is missing."""
    run_dir = tmp_path / "step-acct-run"
    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    w1_dir.mkdir(parents=True)

    with archive(w1_dir) as db:
        ident = {"provider": "mock", "model": "mock-m"}
        body = json.dumps({"model": "mock-m", "messages": [{"role": "user", "content": "hi"}]})

        # Step 1: exact usage + exact direct cost ($0.0125)
        with db:
            a1, _ = start_attempt(db, "l1", body, ident, purpose="turn", step_index=1)
            finish_attempt(
                db,
                a1,
                0.5,
                "ok",
                {
                    "http_status": 200,
                    "usage": {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250, "cost": 0.0125},
                },
                response={"role": "assistant", "content": "s1"},
            )

        # Step 2: exact usage WITHOUT provider cost -> usage_complete=True, cost_complete=False, billed_cost_usd=None!
        with db:
            a2, _ = start_attempt(db, "l2", body, ident, purpose="turn", step_index=2)
            finish_attempt(
                db,
                a2,
                0.4,
                "ok",
                {
                    "http_status": 200,
                    "usage": {"prompt_tokens": 300, "completion_tokens": 70, "total_tokens": 370},
                },
                response={"role": "assistant", "content": "s2"},
            )

        # Step 3: missing usage on ok attempt -> usage_complete=False, total_tokens_complete=None, billed_cost_usd=None!
        with db:
            a3, _ = start_attempt(db, "l3", body, ident, purpose="turn", step_index=3)
            finish_attempt(
                db,
                a3,
                0.3,
                "ok",
                {"http_status": 200},
                response={"role": "assistant", "content": "s3"},
            )

    s1 = collect_step_accounting(
        run_dir,
        arm=Arm.PF,
        workers_count=1,
        expected_worker_ids=("w1",),
        step_index=1,
        step_name="01-init",
        agent_wall_clock_ms=100,
        verifier_duration_ms=20,
    )
    assert s1["cost_timing"]["attempts_total"] == 1
    assert s1["cost_timing"]["retained_input_tokens"] == 200
    assert s1["cost_timing"]["retained_output_tokens"] == 50
    assert s1["cost_timing"]["usage_complete"] is True
    assert s1["cost_timing"]["total_tokens_complete"] == 250
    assert s1["cost_timing"]["cost_complete"] is True
    assert s1["cost_timing"]["billed_cost_usd"] == pytest.approx(0.0125)

    s2 = collect_step_accounting(
        run_dir,
        arm=Arm.PF,
        workers_count=1,
        expected_worker_ids=("w1",),
        step_index=2,
        step_name="02-feature",
        agent_wall_clock_ms=150,
        verifier_duration_ms=25,
    )
    assert s2["cost_timing"]["attempts_total"] == 1
    assert s2["cost_timing"]["usage_complete"] is True
    assert s2["cost_timing"]["total_tokens_complete"] == 370
    assert s2["cost_timing"]["cost_complete"] is False
    assert s2["cost_timing"]["billed_cost_usd"] is None

    s3 = collect_step_accounting(
        run_dir,
        arm=Arm.PF,
        workers_count=1,
        expected_worker_ids=("w1",),
        step_index=3,
        step_name="03-finalize",
        agent_wall_clock_ms=120,
        verifier_duration_ms=15,
    )
    assert s3["cost_timing"]["attempts_total"] == 1
    assert s3["cost_timing"]["usage_complete"] is False
    assert s3["cost_timing"]["total_tokens_complete"] is None
    assert s3["cost_timing"]["cost_complete"] is False
    assert s3["cost_timing"]["billed_cost_usd"] is None

    # Whole-chain summary reconciles cleanly and NEVER fabricates 0.0 for missing cost/usage.
    state = RunState(
        run_id="TB4-R3-4.6-acct-PF-001",
        task_slug="acct-demo",
        arm=Arm.PF,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="mock-m",
        provider="mock",
        git_commit_short="cd41a90",
        total_steps=3,
        selected_steps=3,
        completed_steps=3,
        step_phase=str(StepPhase.COMPLETED),
    )
    (run_dir / RUN_STATE_FILENAME).write_text(state.to_json(), encoding="utf-8")
    summary = collect_summary_metrics(run_dir, run_state=state)
    assert summary.cost_timing.retained_input_tokens == 200 + 300
    assert summary.cost_timing.retained_output_tokens == 50 + 70
    assert summary.cost_timing.usage_complete is False
    assert summary.cost_timing.total_tokens_complete is None
    assert summary.cost_timing.cost_complete is False
    assert summary.cost_timing.billed_cost_usd is None


# ===========================================================================
# LAYER 2 — 4-Arm `{N=1, N=3} × {Git, PF}` Recovery, Accounting & Lock Matrix
# ===========================================================================


def _make_n1_scripted_transport(
    *,
    fail_on_step2_hold: list[bool],
    delay_step2_wall_cap: list[bool],
    token_costs: dict[int, tuple[int, int, float | None]],
) -> Callable[..., dict[str, Any]]:
    step_phase_calls: dict[int, int] = {1: 0, 2: 0, 3: 0}

    def _send(_p: Provider, _sid: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
        step_idx = _step_from_request_body(body)
        step_phase_calls[step_idx] = step_phase_calls.get(step_idx, 0) + 1
        inp, out, cost = token_costs.get(step_idx, (100, 25, 0.005))
        usage: dict[str, Any] = {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}
        if cost is not None:
            usage["cost"] = cost

        if step_idx == 2 and fail_on_step2_hold and fail_on_step2_hold[0]:
            fail_on_step2_hold[0] = False
            obs.update(http_status=429, done=False)
            raise GoUsageLimitError("synthetic step2 HOLD")

        if step_idx == 2 and delay_step2_wall_cap and delay_step2_wall_cap[0]:
            delay_step2_wall_cap[0] = False
            time.sleep(0.6)
            obs.update(http_status=200, done=True, finish="tool_calls", usage=usage)
            return _tool_call_msg("s2-slow", "printf 'S2_PARTIAL\\n' > partial_s2.txt")

        obs.update(http_status=200, done=True, finish="tool_calls", usage=usage)
        if step_phase_calls[step_idx] == 1:
            return _tool_call_msg(
                f"s{step_idx}-write",
                f"printf 'S{step_idx}_PASS\\n' > out_step{step_idx}.txt",
            )
        obs["finish"] = "stop"
        return _final_text_msg(f"Step {step_idx} complete.")

    return _send


def _make_n3_scripted_transport_factory(
    arm: Arm,
    *,
    orch_ref: list[MultiWorkerOrchestrator],
    host_only: bool,
    fail_on_step2_hold: list[bool],
    delay_step2_wall_cap: list[bool],
    token_costs: dict[int, tuple[int, int, float | None]],
) -> Callable[[str], Callable[..., dict[str, Any]]]:
    lock = threading.Lock()
    step_worker_calls: dict[tuple[int, str], int] = {}
    published_steps: set[int] = set()
    wrote_steps: set[int] = set()

    def _factory(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_p: Provider, _sid: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
            board = orch_ref[-1]._board if orch_ref else None
            assert isinstance(board, FreeCollabBoardService)
            bs = board.summary()
            step_idx = int(bs.step_index or _step_from_request_body(body))
            with lock:
                key = (step_idx, wid)
                step_worker_calls[key] = step_worker_calls.get(key, 0) + 1
                call_n = step_worker_calls[key]

            inp, out, cost = token_costs.get(step_idx, (100, 20, 0.004))
            usage: dict[str, Any] = {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}
            if cost is not None:
                usage["cost"] = cost

            if step_idx == 2 and wid == "w1":
                with lock:
                    trigger_hold = bool(fail_on_step2_hold and fail_on_step2_hold[0])
                    if trigger_hold:
                        fail_on_step2_hold[0] = False
                if trigger_hold:
                    obs.update(http_status=429, done=False)
                    raise GoUsageLimitError("synthetic N=3 step2 HOLD")

                with lock:
                    trigger_cap = bool(delay_step2_wall_cap and delay_step2_wall_cap[0])
                    if trigger_cap:
                        delay_step2_wall_cap[0] = False
                if trigger_cap:
                    time.sleep(0.8)
                    obs.update(http_status=200, done=True, finish="tool_calls", usage=usage)
                    return _tool_call_msg(f"w1-s2-partial-{call_n}", 'board note "w1 partial before cap"')

            obs.update(http_status=200, done=True, finish="tool_calls", usage=usage)

            # Verifier acceptance turn: finalize with exact active `--epoch`.
            if bs.verifier_id == wid and bs.acceptance_epoch > 0:
                return _tool_call_msg(
                    f"{wid}-s{step_idx}-fin-{call_n}",
                    f'board finalize --epoch {bs.acceptance_epoch} -m "step {step_idx} ok"',
                )

            if wid == "w1":
                if arm == Arm.PF and host_only:
                    with lock:
                        need_write = step_idx not in wrote_steps
                        if need_write:
                            wrote_steps.add(step_idx)
                    if need_write:
                        return _tool_call_msg(
                            f"w1-s{step_idx}-w-{call_n}",
                            f"pf_test_write out_step{step_idx}.txt S{step_idx}_PASS",
                        )
                    with lock:
                        need_pub = step_idx not in published_steps
                        if need_pub:
                            published_steps.add(step_idx)
                    if need_pub:
                        return _tool_call_msg(f"w1-s{step_idx}-p-{call_n}", f"pf_test_publish step{step_idx}")
                    return _tool_call_msg(f"w1-s{step_idx}-r-{call_n}", f'board ready -m "w1 s{step_idx} ready"')
                with lock:
                    need_pub = step_idx not in published_steps
                    if need_pub:
                        published_steps.add(step_idx)
                if need_pub:
                    return _tool_call_msg(
                        f"w1-s{step_idx}-wp-{call_n}",
                        _n3_write_and_publish_cmd(
                            arm,
                            f"out_step{step_idx}.txt",
                            f"S{step_idx}_PASS",
                            f"step{step_idx}",
                            host_only=host_only,
                        ),
                    )
                return _tool_call_msg(f"w1-s{step_idx}-r-{call_n}", f'board ready -m "w1 s{step_idx} ready"')

            # w2 and w3 wait until w1 has published step deliverable, then declare ready cleanly.
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                with lock:
                    if step_idx in published_steps:
                        break
                if orch_ref[-1]._stop_event.is_set():
                    break
                time.sleep(0.02)
            return _tool_call_msg(f"{wid}-s{step_idx}-r-{call_n}", f'board ready -m "{wid} s{step_idx} ready"')

        return _send

    return _factory


@pytest.mark.parametrize(
    ("workers_count", "arm"),
    [(1, Arm.GIT), (1, Arm.PF), (3, Arm.GIT), (3, Arm.PF)],
)
def test_l2_4arm_hold_wall_cap_resume_drift_warnings_and_per_step_accounting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
) -> None:
    """4-arm matrix: Step 1 ok -> Step 2 HOLD -> drift+stale lock resume -> Step 2 CAP_REACHED -> resume -> Step 3 ok."""
    _patch_host_only_image_inspect(monkeypatch)
    if workers_count == 1 and arm == Arm.PF:
        _install_fake_pf_mounted_session(monkeypatch)
    if workers_count == 3:
        monkeypatch.setattr(orch_mod, "GitRuntime", _HostOnlyGitRuntime)
        monkeypatch.setattr(orch_mod, "PFRuntime", _HostOnlyPFRuntime)

    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_synthetic_3step_harbor_task(tmp_path)
    seed_dir = _seed_tree(tmp_path / "seed", {"app.py": "V0\n", "handoff.txt": "HANDOFF_V0\n"})
    run_dir = tmp_path / f"run-n{workers_count}-{arm.value}"
    run_id = f"TB4-R3-4.6-n{workers_count}-{arm.value.upper()}-001"

    observed_step_phases: list[tuple[str | None, str | None]] = []

    def _verifier(ws_dir: Path, step_name: str | None) -> VerificationResult:
        # Assert run_state.json already reflects step_phase="verifying" and status="running" during grading!
        st_raw = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
        observed_step_phases.append((st_raw.get("status"), st_raw.get("step_phase")))
        assert st_raw.get("status") == "running"
        assert st_raw.get("step_phase") == "verifying"
        assert st_raw.get("step_phase_started_at")
        res = _synthetic_3step_verifier(ws_dir, step_name)
        if step_name == "01-init":
            log_dir = run_dir / STEPS_DIRNAME / "01-init" / VERIFIER_DIRNAME / "logs"
            _write_sample_breakdown(log_dir, reward=1.0, passed=5, total=5)
            res = VerificationResult(
                reward=res.reward,
                verified=res.verified,
                exit_code=res.exit_code,
                ctrf_passed=res.ctrf_passed,
                ctrf_failed=res.ctrf_failed,
                ctrf_total=res.ctrf_total,
                reward_source=res.reward_source,
                reward_details={"breakdown": parse_breakdown_json(log_dir)},
                duration_ms=42,
            )
        return res

    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_verifier)
    # Step 1 has cost; Step 2 has unknown cost (None) to prove blank-when-missing; Step 3 has cost.
    token_costs: dict[int, tuple[int, int, float | None]] = {
        1: (120, 30, 0.01),
        2: (200, 40, None),
        3: (150, 35, 0.02),
    }

    def _run_segment(
        *,
        resume: bool,
        wall_timeout_sec: float,
        hold_flag: list[bool],
        cap_flag: list[bool],
        git_commit_short: str = "cd41a90",
        model: str = "mock-m1",
    ) -> Any:
        if workers_count == 1:
            t_fn = _make_n1_scripted_transport(
                fail_on_step2_hold=hold_flag,
                delay_step2_wall_cap=cap_flag,
                token_costs=token_costs,
            )
            cfg = SingleAgentConfig(
                task_dir=task_dir,
                arm=arm,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(model=model),
                wall_timeout_sec=wall_timeout_sec,
                native_bin_dir=native_bin_dir,
                resume=resume,
                acknowledge_uncertain=resume,
                git_commit_short=git_commit_short,
                use_local_workspace=True,
                transport=t_fn,
                wait=lambda _s: None,
            )
            return _SingleAgentRunner(cfg, adapter=adapter).run()
        orch_ref: list[MultiWorkerOrchestrator] = []
        tf = _make_n3_scripted_transport_factory(
            arm,
            orch_ref=orch_ref,
            host_only=True,
            fail_on_step2_hold=hold_flag,
            delay_step2_wall_cap=cap_flag,
            token_costs=token_costs,
        )
        cfg3 = RunConfig(
            run_id=run_id,
            task_dir=task_dir,
            run_dir=run_dir,
            arm=arm,
            provider=_dummy_provider(model=model),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=wall_timeout_sec,
            native_bin_dir=native_bin_dir,
            resume=resume,
            git_commit_short=git_commit_short,
            watchdog_interval_sec=0.02,
            shutdown_grace_sec=5.0,
            transport_factory=tf,
            wait=lambda _s: None,
        )
        orch = MultiWorkerOrchestrator(cfg3, adapter=adapter)
        orch_ref.append(orch)
        return orch.run()

    # Segment 1: Step 1 completes -> Step 2 hits HOLD (usage_limit).
    res1 = _run_segment(resume=False, wall_timeout_sec=60.0, hold_flag=[True], cap_flag=[False])
    assert res1.run_state.status == RunStatus.HOLD
    assert res1.run_state.pause_reason == PauseReason.USAGE_LIMIT
    assert res1.run_state.step_index == 2
    assert res1.run_state.completed_steps == 1
    assert res1.run_state.selected_steps == 3
    assert len([c for c in adapter.verify_calls if c["step_name"] == "01-init"]) == 1
    _assert_wal_truncated(run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME)
    if workers_count == 3:
        _assert_wal_truncated(run_dir / BOARD_DB_FILENAME)

    # Tamper state_checksum + write stale active .runner.lock + drift git_commit_short/model -> MUST NOT BLOCK!
    rc_path = run_dir / RUN_CONFIG_FILENAME
    rc_doc = json.loads(rc_path.read_text(encoding="utf-8"))
    rc_doc["state_checksum"] = "deadbeef" * 8
    rc_path.write_text(json.dumps(rc_doc, indent=2) + "\n", encoding="utf-8")
    (run_dir / RUNNER_LOCK_FILENAME).write_text(
        json.dumps({"state": "active", "pid": 999999, "run_id": run_id, "started_at": "2026-12-19T00:00:00Z"})
        + "\n",
        encoding="utf-8",
    )

    # Segment 2: `--resume` with tight wall timeout -> Step 2 hits WALL_TIMEOUT (CAP_REACHED)!
    res2 = _run_segment(
        resume=True,
        wall_timeout_sec=0.35,
        hold_flag=[False],
        cap_flag=[True],
        git_commit_short="abcdef1",
        model="mock-m2",
    )
    assert res2.run_state.status == RunStatus.CAP_REACHED
    assert res2.run_state.pause_reason == PauseReason.WALL_TIMEOUT
    warn_codes = {w.code for w in res2.warnings}
    assert "stale_runner_lock_recovered" in warn_codes
    assert "checkpoint_checksum_drift" in warn_codes
    assert "git_commit_drift" in warn_codes
    # Step 1 MUST NOT have been re-graded!
    assert len([c for c in adapter.verify_calls if c["step_name"] == "01-init"]) == 1

    # Segment 3: `--resume` again -> Step 2 completes (replaces provisional cap_reached!) & Step 3 completes!
    res3 = _run_segment(
        resume=True,
        wall_timeout_sec=60.0,
        hold_flag=[False],
        cap_flag=[False],
        git_commit_short="abcdef1",
        model="mock-m2",
    )
    assert res3.run_state.status == RunStatus.COMPLETED
    assert res3.run_state.step_phase == str(StepPhase.COMPLETED)
    assert res3.run_state.completed_steps == 3
    assert res3.run_state.selected_steps == 3
    assert res3.run_state.total_steps == 3
    assert len([c for c in adapter.verify_calls if c["step_name"] == "01-init"]) == 1

    ms = res3.summary.multi_step
    assert ms is not None
    assert ms["completed_steps"] == 3
    assert ms["full_chain_pass"] is True
    assert ms["chain_mean_reward"] == pytest.approx(1.0)
    assert [s["step_index"] for s in ms["steps"]] == [1, 2, 3]
    assert [s["status"] for s in ms["steps"]] == ["completed", "completed", "completed"]

    # Step 1 has breakdown + complete cost; Step 2 has unknown cost (None); Step 3 has complete cost.
    s1, s2, s3 = ms["steps"]
    assert s1["breakdown"]["recorded"]["passed"] == 5
    assert s1["cost_timing"]["usage_complete"] is True
    assert s1["cost_timing"]["cost_complete"] is True
    assert s1["cost_timing"]["billed_cost_usd"] is not None and s1["cost_timing"]["billed_cost_usd"] > 0
    assert s2["cost_timing"]["cost_complete"] is False
    assert s2["cost_timing"]["billed_cost_usd"] is None
    assert s3["cost_timing"]["usage_complete"] is True
    assert s3["cost_timing"]["cost_complete"] is True
    assert s3["cost_timing"]["billed_cost_usd"] is not None and s3["cost_timing"]["billed_cost_usd"] > 0

    # Per-step token & attempt sums match whole-chain summary 1:1 (zero double-counting!).
    sum_attempts = sum(st["cost_timing"]["attempts_total"] for st in ms["steps"])
    sum_ret_in = sum(st["cost_timing"]["retained_input_tokens"] for st in ms["steps"])
    sum_ret_out = sum(st["cost_timing"]["retained_output_tokens"] for st in ms["steps"])
    assert sum_ret_in == res3.summary.cost_timing.retained_input_tokens
    assert sum_ret_out == res3.summary.cost_timing.retained_output_tokens
    assert sum_attempts == (
        res3.summary.cost_timing.turn_attempts_ok
        + res3.summary.cost_timing.compaction_attempts_ok
        + res3.summary.cost_timing.failed_attempts
    )
    # Whole-chain billed_cost_usd MUST stay None because Step 2 had unknown cost!
    assert res3.summary.cost_timing.cost_complete is False
    assert res3.summary.cost_timing.billed_cost_usd is None

    # Offline recomputation matches live summary identically.
    offline = collect_summary_metrics(run_dir)
    assert offline.multi_step is not None
    assert [s["cost_timing"]["retained_input_tokens"] for s in offline.multi_step["steps"]] == [
        s["cost_timing"]["retained_input_tokens"] for s in ms["steps"]
    ]
    assert offline.cost_timing.billed_cost_usd is None


@pytest.mark.parametrize(
    ("workers_count", "arm"),
    [(1, Arm.GIT), (1, Arm.PF), (3, Arm.GIT), (3, Arm.PF)],
)
@pytest.mark.parametrize(
    "window",
    [
        "w1_before_export",
        "w2_dirty_export",
        "w3_after_export_before_verify",
        "w4_during_verify",
        "w5_after_verify_before_report",
        "w6_after_report_before_advance",
        "w7_mid_overlay_and_prompt",
    ],
)
def test_l2_4arm_crash_recovery_all_7_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
    window: str,
) -> None:
    """Verify lossless recovery across all 7 inter-step crash windows for all 4 arms."""
    _patch_host_only_image_inspect(monkeypatch)
    if workers_count == 1 and arm == Arm.PF:
        _install_fake_pf_mounted_session(monkeypatch)
    if workers_count == 3:
        monkeypatch.setattr(orch_mod, "GitRuntime", _HostOnlyGitRuntime)
        monkeypatch.setattr(orch_mod, "PFRuntime", _HostOnlyPFRuntime)

    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_synthetic_3step_harbor_task(tmp_path)
    seed_dir = _seed_tree(tmp_path / "seed", {"app.py": "V0\n", "handoff.txt": "HANDOFF_V0\n"})
    run_dir = tmp_path / f"crash-{window}-n{workers_count}-{arm.value}"
    run_id = f"TB4-R3-4.6-n{workers_count}-{arm.value.upper()}-002"
    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_synthetic_3step_verifier)
    token_costs: dict[int, tuple[int, int, float | None]] = {
        1: (100, 20, 0.005),
        2: (110, 25, 0.006),
    }

    def _run_2steps(*, resume: bool, max_steps: int = 2) -> Any:
        if workers_count == 1:
            t_fn = _make_n1_scripted_transport(
                fail_on_step2_hold=[False],
                delay_step2_wall_cap=[False],
                token_costs=token_costs,
            )
            cfg = SingleAgentConfig(
                task_dir=task_dir,
                arm=arm,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=60.0,
                max_steps=max_steps,
                native_bin_dir=native_bin_dir,
                resume=resume,
                acknowledge_uncertain=resume,
                use_local_workspace=True,
                transport=t_fn,
                wait=lambda _s: None,
            )
            return _SingleAgentRunner(cfg, adapter=adapter).run()
        orch_ref: list[MultiWorkerOrchestrator] = []
        tf = _make_n3_scripted_transport_factory(
            arm,
            orch_ref=orch_ref,
            host_only=True,
            fail_on_step2_hold=[False],
            delay_step2_wall_cap=[False],
            token_costs=token_costs,
        )
        cfg3 = RunConfig(
            run_id=run_id,
            task_dir=task_dir,
            run_dir=run_dir,
            arm=arm,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=60.0,
            max_steps=max_steps,
            native_bin_dir=native_bin_dir,
            resume=resume,
            watchdog_interval_sec=0.02,
            shutdown_grace_sec=5.0,
            transport_factory=tf,
            wait=lambda _s: None,
        )
        orch = MultiWorkerOrchestrator(cfg3, adapter=adapter)
        orch_ref.append(orch)
        return orch.run()

    # First produce a clean Step 1 completion (max_steps=1), then sculpt the exact crash state for `window`.
    res_s1 = _run_2steps(resume=False, max_steps=1)
    assert res_s1.run_state.status == RunStatus.COMPLETED
    assert len(adapter.verify_calls) == 1
    s1_root = run_dir / STEPS_DIRNAME / "01-init"
    s1_ws = s1_root / "workspace"
    s1_ver_json = s1_root / VERIFIER_DIRNAME / "verification.json"
    s1_logs_dir = s1_root / VERIFIER_DIRNAME / "logs"
    chain_report_path = run_dir / STEPS_DIRNAME / "chain_report.json"

    # Reset run_state.json to simulate mid-run crash (`status="running"`, stale active `.runner.lock`).
    rs_doc = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    rs_doc["status"] = "running"
    rs_doc["ended_at"] = None
    rs_doc["total_steps"] = 3
    rs_doc["selected_steps"] = 2
    (run_dir / RUN_STATE_FILENAME).write_text(json.dumps(rs_doc, indent=2) + "\n", encoding="utf-8")
    rc_doc = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    rc_doc["max_steps"] = 2
    rc_doc["selected_steps"] = 2
    (run_dir / RUN_CONFIG_FILENAME).write_text(json.dumps(rc_doc, indent=2) + "\n", encoding="utf-8")
    (run_dir / RUNNER_LOCK_FILENAME).write_text(
        json.dumps({"state": "active", "pid": 888888, "run_id": run_id, "started_at": "2026-12-19T00:00:00Z"})
        + "\n",
        encoding="utf-8",
    )

    cs = ChainStateStore(run_dir, total_steps=3, selected_steps=2, resume=True)
    adapter.verify_calls.clear()

    if window == "w1_before_export":
        shutil.rmtree(s1_root, ignore_errors=True)
        chain_report_path.unlink(missing_ok=True)
        cs.update_step(1, step_name="01-init", lifecycle="running", export_manifest_digest="", verification_path=None)
        cs.set_phase(StepPhase.VERIFYING, step_index=1, step_name="01-init")
        expected_s1_verify_calls = 1
    elif window == "w2_dirty_export":
        if s1_ws.is_symlink():
            s1_ws.unlink()
        else:
            shutil.rmtree(s1_ws, ignore_errors=True)
        shutil.rmtree(s1_root / "submissions", ignore_errors=True)
        s1_ws.mkdir(parents=True)
        (s1_ws / "CORRUPT_PARTIAL.tmp").write_text("broken", encoding="utf-8")
        (s1_root / ".workspace.tmp.99999.abcd").mkdir(parents=True)
        ((s1_root / ".workspace.tmp.99999.abcd") / "junk").write_text("junk", encoding="utf-8")
        s1_ver_json.unlink(missing_ok=True)
        chain_report_path.unlink(missing_ok=True)
        cs.update_step(1, step_name="01-init", lifecycle="exporting", export_manifest_digest="", verification_path=None)
        cs.set_phase(StepPhase.VERIFYING, step_index=1, step_name="01-init")
        expected_s1_verify_calls = 1
    elif window == "w3_after_export_before_verify":
        s1_ver_json.unlink(missing_ok=True)
        chain_report_path.unlink(missing_ok=True)
        digest = compute_workspace_manifest_digest(s1_ws)
        cs.update_step(
            1,
            step_name="01-init",
            lifecycle="exported",
            export_manifest_digest=digest,
            verification_path=None,
        )
        cs.set_phase(StepPhase.VERIFYING, step_index=1, step_name="01-init")
        expected_s1_verify_calls = 1
    elif window == "w4_during_verify":
        s1_ver_json.unlink(missing_ok=True)
        chain_report_path.unlink(missing_ok=True)
        s1_logs_dir.mkdir(parents=True, exist_ok=True)
        (s1_logs_dir / "partial_crash_log.tmp").write_text("partial", encoding="utf-8")
        digest = compute_workspace_manifest_digest(s1_ws)
        cs.update_step(
            1,
            step_name="01-init",
            lifecycle="verifying",
            export_manifest_digest=digest,
            verification_path=None,
        )
        cs.set_phase(StepPhase.VERIFYING, step_index=1, step_name="01-init")
        expected_s1_verify_calls = 1
    elif window == "w5_after_verify_before_report":
        # Atomic verification.json IS present; only chain_report.json is missing!
        chain_report_path.unlink(missing_ok=True)
        cs.update_step(1, step_name="01-init", lifecycle="verified")
        cs.set_phase(StepPhase.VERIFYING, step_index=1, step_name="01-init")
        expected_s1_verify_calls = 0
    elif window == "w6_after_report_before_advance":
        # Both verification.json and chain_report.json exist; crashed before advancing to Step 2!
        cs.update_step(1, step_name="01-init", lifecycle="reported")
        cs.set_phase(StepPhase.ADVANCING, step_index=1, step_name="01-init")
        expected_s1_verify_calls = 0
    else:
        # w7_mid_overlay_and_prompt:
        # Simulate overlay already applied + (for N=3) open_next_step(2) already committed +
        # w1 already received Step 2 prompt (`task_id="step:2:02-feature"`) while w2/w3 have NOT!
        cs.update_step(1, step_name="01-init", lifecycle="reported")
        spec = adapter.load_task(task_dir)
        step2 = spec.multi_step.steps[1]
        if workers_count == 3:
            board = FreeCollabBoardService(run_dir / BOARD_DB_FILENAME, worker_ids=("w1", "w2", "w3"))
            try:
                if arm == Arm.GIT:
                    rt_g = _HostOnlyGitRuntime(
                        run_dir=run_dir,
                        run_id=run_id,
                        spec=spec,
                        adapter=adapter,
                        board=board,
                        board_rpc_dir=run_dir / "runtime" / "board-rpc",
                        native_bin_dir=native_bin_dir,
                    )
                    rt_g.prepare(("w1", "w2", "w3"))
                    ov = rt_g.apply_step_workdir(step2)
                    rt_g.stop_all_workers()
                    rt_g.close()
                else:
                    rt_p = _HostOnlyPFRuntime(
                        run_dir=run_dir,
                        run_id=run_id,
                        spec=spec,
                        adapter=adapter,
                        board=board,
                        board_rpc_dir=run_dir / "runtime" / "board-rpc",
                        native_bin_dir=native_bin_dir,
                    )
                    rt_p.prepare(("w1", "w2", "w3"))
                    ov = rt_p.apply_step_workdir(step2)
                    rt_p.close()
                cs.update_step(2, step_name="02-feature", workdir_overlay=ov.to_dict(), overlay_status="applied")
                board.open_next_step(2, step_name="02-feature", advance_cursors=True)
            finally:
                board.close()
            # Simulate w1 having persisted Step 2 prompt before crash, while w2/w3 did NOT.
            w1_db = run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME
            with sqlite3.connect(w1_db) as con:
                st_j = json.loads(con.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()[0])
                st_j["task_id"] = "step:2:02-feature"
                st_j["step_index"] = 2
                st_j["phase"] = "model"
                st_j["messages"].append({"role": "user", "content": f"Step 2 {STEP2_INSTR_SENTINEL}"})
                con.execute("UPDATE checkpoint SET state=? WHERE id=1", (json.dumps(st_j),))
                con.commit()
        else:
            # N=1: overlay already applied before crash, prompt NOT yet persisted.
            if arm == Arm.GIT:
                from pf_runner.git_runtime import apply_single_git_step_workdir

                ov = apply_single_git_step_workdir(step2, run_dir / GIT_STATE_DIRNAME / "worktrees" / "w1")
            else:
                from pf_runner.pf_runtime import apply_single_pf_step_workdir

                ov = apply_single_pf_step_workdir(
                    step2,
                    store_db_path=run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME,
                    session_id="w1",
                    mountpoint=run_dir / PF_STATE_DIRNAME / "mounts" / "w1",
                )
            cs.update_step(2, step_name="02-feature", workdir_overlay=ov.to_dict(), overlay_status="applied")
        cs.set_phase(StepPhase.ADVANCING, step_index=2, step_name="02-feature")
        expected_s1_verify_calls = 0

    # Resume into 2-step chain and verify clean completion with exact invariants!
    res_rec = _run_2steps(resume=True, max_steps=2)
    assert res_rec.run_state.status == RunStatus.COMPLETED
    assert res_rec.run_state.step_phase == str(StepPhase.COMPLETED)
    assert res_rec.run_state.completed_steps == 2

    s1_calls = [c for c in adapter.verify_calls if c["step_name"] == "01-init"]
    s2_calls = [c for c in adapter.verify_calls if c["step_name"] == "02-feature"]
    assert len(s1_calls) == expected_s1_verify_calls, f"{window}: unexpected Step 1 verify count {len(s1_calls)}"
    assert len(s2_calls) == 1, f"{window}: expected exactly 1 Step 2 verify call"

    ms = res_rec.summary.multi_step
    assert ms is not None
    assert [s["step_index"] for s in ms["steps"]] == [1, 2]
    assert [s["reward"] for s in ms["steps"]] == [1.0, 1.0]
    assert not any(p.name.startswith(".workspace.tmp.") for p in s1_root.iterdir())
    if window == "w4_during_verify":
        assert not (s1_logs_dir / "partial_crash_log.tmp").exists()
    if window == "w7_mid_overlay_and_prompt" and workers_count == 3:
        # w1 MUST NOT have received duplicate Step 2 prompt!
        w1_db = run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME
        with sqlite3.connect(w1_db) as con:
            st_j = json.loads(con.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()[0])
        s2_user_msgs = [
            m for m in st_j["messages"] if m.get("role") == "user" and STEP2_INSTR_SENTINEL in str(m.get("content"))
        ]
        assert len(s2_user_msgs) == 1, f"Duplicate Step 2 prompt injected for w1: {len(s2_user_msgs)}"


@pytest.mark.parametrize("workers_count", [1, 3])
def test_l2_duplicate_runner_rejected_during_active_verifying_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
) -> None:
    """While an active runner is in `step_phase='verifying'`, a duplicate launch is rejected with zero mutation."""
    _patch_host_only_image_inspect(monkeypatch)
    if workers_count == 3:
        monkeypatch.setattr(orch_mod, "GitRuntime", _HostOnlyGitRuntime)

    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_synthetic_3step_harbor_task(tmp_path)
    seed_dir = _seed_tree(tmp_path / "seed", {"app.py": "V0\n", "handoff.txt": "HANDOFF_V0\n"})
    run_dir = tmp_path / f"dup-active-n{workers_count}"
    run_id = f"TB4-R3-4.6-dup-n{workers_count}-Git-001"

    in_verify = threading.Event()
    release_verify = threading.Event()

    def _blocking_verifier(ws_dir: Path, step_name: str | None) -> VerificationResult:
        if step_name == "01-init":
            in_verify.set()
            assert release_verify.wait(timeout=15.0)
        return _synthetic_3step_verifier(ws_dir, step_name)

    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_blocking_verifier)
    token_costs = {1: (80, 20, 0.005)}

    def _launch(resume: bool) -> Any:
        if workers_count == 1:
            cfg = SingleAgentConfig(
                task_dir=task_dir,
                arm=Arm.GIT,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=60.0,
                max_steps=1,
                native_bin_dir=native_bin_dir,
                resume=resume,
                use_local_workspace=True,
                transport=_make_n1_scripted_transport(
                    fail_on_step2_hold=[False],
                    delay_step2_wall_cap=[False],
                    token_costs=token_costs,
                ),
                wait=lambda _s: None,
            )
            return _SingleAgentRunner(cfg, adapter=adapter).run()
        orch_ref: list[MultiWorkerOrchestrator] = []
        cfg3 = RunConfig(
            run_id=run_id,
            task_dir=task_dir,
            run_dir=run_dir,
            arm=Arm.GIT,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=60.0,
            max_steps=1,
            native_bin_dir=native_bin_dir,
            resume=resume,
            watchdog_interval_sec=0.02,
            shutdown_grace_sec=5.0,
            transport_factory=_make_n3_scripted_transport_factory(
                Arm.GIT,
                orch_ref=orch_ref,
                host_only=True,
                fail_on_step2_hold=[False],
                delay_step2_wall_cap=[False],
                token_costs=token_costs,
            ),
            wait=lambda _s: None,
        )
        orch = MultiWorkerOrchestrator(cfg3, adapter=adapter)
        orch_ref.append(orch)
        return orch.run()

    result_box: list[Any] = []
    err_box: list[BaseException] = []

    def _worker() -> None:
        try:
            result_box.append(_launch(resume=False))
        except BaseException as exc:
            err_box.append(exc)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    assert in_verify.wait(timeout=20.0)

    state_before = (run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8")
    assert json.loads(state_before)["step_phase"] == "verifying"

    with pytest.raises(DuplicateRunnerError):
        _launch(resume=True)

    # Zero mutation to run_state.json!
    assert (run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8") == state_before
    release_verify.set()
    t.join(timeout=20.0)
    assert not err_box, f"Active runner failed: {err_box}"
    assert result_box[0].run_state.status == RunStatus.COMPLETED


# ===========================================================================
# LAYER 3 — Real Docker + Real libfuse3 + Real GitRpcServer + Real swe-watch
# ===========================================================================


@pytest.mark.parametrize(
    ("workers_count", "arm"),
    [(1, Arm.GIT), (1, Arm.PF), (3, Arm.GIT), (3, Arm.PF)],
)
def test_l3_real_docker_fuse_git_multistep_hold_resume_and_real_watch(
    tmp_path: Path,
    workers_count: int,
    arm: Arm,
) -> None:
    """Real Docker + libfuse3 + GitRpcServer + C11 CLI + real swe-watch read-only probe/replay linkage."""
    if not _has_docker_image(PYTHONLESS_IMAGE):
        pytest.skip(f"Docker image {PYTHONLESS_IMAGE} not available")
    if not _has_native_binaries():
        pytest.skip("C11 native binaries not built under native/build")
    if arm == Arm.PF and not _has_fuse_support():
        pytest.skip("FUSE / user_allow_other not available on host")

    contracts_w, probes_w, swe_watch_w = _load_swe_watch_modules()

    task_dir = _create_synthetic_3step_harbor_task(tmp_path)
    seed_dir = _seed_tree(tmp_path / "seed-real", {"app.py": "V0\n", "handoff.txt": "HANDOFF_V0\n"})
    run_dir = tmp_path / f"real46-n{workers_count}-{arm.value}"
    run_id = f"TB4-R3-4.6-real-n{workers_count}-{arm.value.upper()}-001"
    mid_verify_watch_checks: list[dict[str, Any]] = []

    def _real_verifier(ws_dir: Path, step_name: str | None) -> VerificationResult:
        res = _synthetic_3step_verifier(ws_dir, step_name)
        log_dir = run_dir / STEPS_DIRNAME / str(step_name) / VERIFIER_DIRNAME / "logs"
        _write_sample_breakdown(log_dir, reward=float(res.reward or 0.0), passed=6, total=6)
        bd = parse_breakdown_json(log_dir)

        if step_name == "01-init":
            # Mid-Step-1 verifying check: containers MUST still be alive for N=3 while board.finalized=="1",
            # run_state.status=="running", step_phase=="verifying", and real swe-watch reports ZERO
            # orphan_resource, ZERO premature trial_complete, and ZERO schema_drift!
            rs_now = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
            assert rs_now["status"] == "running"
            assert rs_now["step_phase"] == "verifying"
            assert rs_now.get("step_phase_started_at")
            if workers_count == 3:
                with sqlite3.connect(f"file:{run_dir / BOARD_DB_FILENAME}?mode=ro", uri=True) as con:
                    fin_row = con.execute("SELECT value FROM meta WHERE key='finalized'").fetchone()
                    assert fin_row is not None and str(fin_row[0]) == "1"
                ps_live = subprocess.run(
                    [
                        "docker",
                        "ps",
                        "--filter",
                        f"label=org.provenancefs.run-id={run_id}",
                        "--format",
                        "{{.Names}}",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                live_names = [ln.strip() for ln in ps_live.stdout.splitlines() if ln.strip()]
                assert len(live_names) == 3, f"Expected 3 live N=3 containers during step-1 verify, got {live_names}"

            rep_mid = swe_watch_w.run_replay(trial_dir=run_dir, name=run_id)
            mid_events = [a["event_type"] for a in rep_mid["alerts"]]
            mid_verify_watch_checks.append(
                {
                    "layout": rep_mid["layout"],
                    "events": mid_events,
                    "snapshot": rep_mid["snapshot"],
                }
            )
            assert rep_mid["layout"] == contracts_w.LAYOUT_TB4
            assert "schema_drift" not in mid_events
            assert "orphan_resource" not in mid_events
            assert "trial_complete" not in mid_events

        return VerificationResult(
            reward=res.reward,
            verified=res.verified,
            exit_code=res.exit_code,
            ctrf_passed=res.ctrf_passed,
            ctrf_failed=res.ctrf_failed,
            ctrf_total=res.ctrf_total,
            reward_source="real-46-verifier",
            reward_details={"breakdown": bd} if bd else {},
            duration_ms=35,
        )

    adapter = _SyntheticMultiStepAdapter(
        seed_dir,
        image=PYTHONLESS_IMAGE,
        step_verifier=_real_verifier,
        real_docker_inspect=True,
    )
    token_costs: dict[int, tuple[int, int, float | None]] = {
        1: (130, 30, 0.01),
        2: (160, 40, 0.02),
    }

    def _run_real(*, resume: bool, hold_step2: bool) -> Any:
        if workers_count == 1:
            cfg = SingleAgentConfig(
                task_dir=task_dir,
                arm=arm,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=120.0,
                max_steps=2,
                native_bin_dir=NATIVE_BUILD_DIR,
                resume=resume,
                acknowledge_uncertain=resume,
                transport=_make_n1_scripted_transport(
                    fail_on_step2_hold=[hold_step2],
                    delay_step2_wall_cap=[False],
                    token_costs=token_costs,
                ),
                wait=lambda _s: None,
            )
            return _SingleAgentRunner(cfg, adapter=adapter).run()
        orch_ref: list[MultiWorkerOrchestrator] = []
        cfg3 = RunConfig(
            run_id=run_id,
            task_dir=task_dir,
            run_dir=run_dir,
            arm=arm,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=120.0,
            max_steps=2,
            native_bin_dir=NATIVE_BUILD_DIR,
            resume=resume,
            watchdog_interval_sec=0.05,
            shutdown_grace_sec=10.0,
            transport_factory=_make_n3_scripted_transport_factory(
                arm,
                orch_ref=orch_ref,
                host_only=False,
                fail_on_step2_hold=[hold_step2],
                delay_step2_wall_cap=[False],
                token_costs=token_costs,
            ),
            wait=lambda _s: None,
        )
        orch = MultiWorkerOrchestrator(cfg3, adapter=adapter)
        orch_ref.append(orch)
        return orch.run()

    # Phase 1: Real Docker/FUSE/GitRpcServer completes Step 1 (verified with live watch probe), hits HOLD on Step 2!
    res1 = _run_real(resume=False, hold_step2=True)
    assert res1.run_state.status == RunStatus.HOLD
    assert res1.run_state.pause_reason == PauseReason.USAGE_LIMIT
    assert len(mid_verify_watch_checks) == 1
    _assert_zero_orphan_containers_and_mounts(run_id, run_dir)
    _assert_wal_truncated(run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME)
    if workers_count == 3:
        _assert_wal_truncated(run_dir / BOARD_DB_FILENAME)
    if arm == Arm.PF:
        _assert_wal_truncated(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)

    # Real swe-watch replay on HOLD state: detects run_hold, zero schema_drift, zero trial_complete!
    rep_hold = swe_watch_w.run_replay(trial_dir=run_dir, name=run_id)
    hold_events = [a["event_type"] for a in rep_hold["alerts"]]
    assert "run_hold" in hold_events
    assert "schema_drift" not in hold_events
    assert "trial_complete" not in hold_events

    # Phase 2: `--resume` in real Docker/FUSE/GitRpcServer finishes Step 2 cleanly!
    res2 = _run_real(resume=True, hold_step2=False)
    assert res2.run_state.status == RunStatus.COMPLETED
    assert res2.run_state.step_phase == str(StepPhase.COMPLETED)
    assert res2.run_state.completed_steps == 2
    assert len([c for c in adapter.verify_calls if c["step_name"] == "01-init"]) == 1
    assert len([c for c in adapter.verify_calls if c["step_name"] == "02-feature"]) == 1
    _assert_zero_orphan_containers_and_mounts(run_id, run_dir)

    ms = res2.summary.multi_step
    assert ms is not None
    assert [s["reward"] for s in ms["steps"]] == [1.0, 1.0]
    assert ms["steps"][0]["breakdown"]["recorded"]["passed"] == 6
    assert ms["steps"][1]["breakdown"]["recorded"]["passed"] == 6
    assert (
        ms["steps"][0]["cost_timing"]["retained_input_tokens"]
        + ms["steps"][1]["cost_timing"]["retained_input_tokens"]
        == res2.summary.cost_timing.retained_input_tokens
    )
    # Step 1 had complete exact usage & cost -> independent billed_cost_usd is populated!
    assert ms["steps"][0]["cost_timing"]["usage_complete"] is True
    assert ms["steps"][0]["cost_timing"]["cost_complete"] is True
    assert ms["steps"][0]["cost_timing"]["billed_cost_usd"] is not None
    assert ms["steps"][0]["cost_timing"]["billed_cost_usd"] > 0.0
    # Step 2 experienced an HTTP-429 usage_limit attempt with no upstream usage ->
    # strict blank-when-missing invariant keeps Step 2 & chain billed_cost_usd=None (never 0.0)!
    assert ms["steps"][1]["cost_timing"]["failed_attempts"] >= 1
    assert ms["steps"][1]["cost_timing"]["usage_complete"] is False
    assert ms["steps"][1]["cost_timing"]["cost_complete"] is False
    assert ms["steps"][1]["cost_timing"]["billed_cost_usd"] is None
    assert res2.summary.cost_timing.cost_complete is False
    assert res2.summary.cost_timing.billed_cost_usd is None

    # Real swe-watch replay on completed 2-step chain: triggers trial_complete, zero schema_drift/orphan_resource!
    rep_done = swe_watch_w.run_replay(trial_dir=run_dir, name=run_id)
    done_events = [a["event_type"] for a in rep_done["alerts"]]
    assert "trial_complete" in done_events
    assert "schema_drift" not in done_events
    assert "orphan_resource" not in done_events
