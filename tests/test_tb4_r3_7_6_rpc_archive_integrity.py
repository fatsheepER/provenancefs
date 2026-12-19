"""TB4-R3-7.6 (R09, R12) comprehensive tests for RPC archive windowing, crash-loss detection,
cross-step attribution, persistent gaps across repeated resumes, legacy pre-7.6 tagging,
and `swe-milestone-watch` integrity replay.
"""

from __future__ import annotations

import importlib.util
import multiprocessing
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from pf_runner.contracts import (
    CLI_ARCHIVE_PROTOCOL_LEGACY_HEURISTIC,
    CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED,
    CLI_ARCHIVE_STATE_FILENAME,
    CLI_EXEC_EVENT_KIND,
    CLI_EXEC_GAP_EVENT_KIND,
    CLI_EXEC_META_EVENT_KIND,
    CLI_EXEC_WINDOW_EVENT_KIND,
    CLI_MEASUREMENT_SCHEMA_VERSION,
    CLI_MEASUREMENT_SOURCE_HOST_RPC,
    CLI_MEASUREMENT_SOURCE_LEGACY,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    CliArchiveIntegrityStatus,
    CliExecResult,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    WorkerStateSnapshot,
    WorkerStatus,
    write_run_config,
)
from pf_runner.host_archive import (
    CliExecRecorderHub,
    archive,
    encode,
    event,
    load_cli_archive_state,
    save,
)
from pf_runner.ledger import collect_session_traceability
from pf_runner.metrics import collect_step_accounting, collect_summary_metrics, write_summary_metrics
from pf_runner.run_lock import ChainStateStore

_WATCH_REPO = Path("/home/feiyang/codes/swe-milestone-watch")


def _write_run_state(
    run_dir: Path,
    *,
    run_id: str,
    arm: Arm = Arm.GIT,
    mode: RunMode = RunMode.SINGLE,
    status: RunStatus = RunStatus.COMPLETED,
    worker_ids: tuple[str, ...] = ("w1",),
    warnings: tuple[Any, ...] = (),
    cli_archive_integrity: dict[str, Any] | None = None,
) -> RunState:
    st = RunState(
        run_id=run_id,
        task_slug="tb4-r3-7-6-test",
        arm=arm,
        mode=mode,
        status=status,
        workers_count=len(worker_ids),
        model="mock-model",
        provider="mock",
        git_commit_short="af1048b",
        started_at="2026-12-19T14:00:00Z",
        ended_at="2026-12-19T14:01:00Z" if status == RunStatus.COMPLETED else None,
        workers=tuple(
            WorkerStateSnapshot(
                worker_id=wid,
                session_id=wid,
                status=WorkerStatus.DONE if status == RunStatus.COMPLETED else WorkerStatus.RUNNING,
            )
            for wid in worker_ids
        ),
        warnings=tuple(warnings),
        cli_archive_integrity=cli_archive_integrity,
    )
    (run_dir / RUN_STATE_FILENAME).write_text(st.to_json(), encoding="utf-8")
    return st


# ---------------------------------------------------------------------------
# Subprocess targets for real SIGKILL / os._exit(137) crash points
# ---------------------------------------------------------------------------


def _child_kill_at_entry(run_dir_str: str, run_id: str) -> None:
    hub = CliExecRecorderHub(run_dir=run_dir_str, run_id=run_id, worker_ids=("w1",), step_index=1)
    _h = hub.begin_invocation(family="git", subcommand="status", worker_id="w1")
    # Hard kill BEFORE finish_invocation / enqueue!
    os._exit(137)


def _child_kill_after_enqueue(run_dir_str: str, run_id: str) -> None:
    hub = CliExecRecorderHub(
        run_dir=run_dir_str,
        run_id=run_id,
        worker_ids=("w1",),
        step_index=1,
        batch_max_wait_s=0.5,  # ensure RPC sits in async batch buffer on kill
    )
    h = hub.begin_invocation(family="git", subcommand="status", worker_id="w1")
    hub.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
    # Hard kill immediately while 1 RPC sits in async batch queue!
    os._exit(137)


def _child_kill_after_sqlite_commit_before_close(run_dir_str: str, run_id: str) -> None:
    hub = CliExecRecorderHub(run_dir=run_dir_str, run_id=run_id, worker_ids=("w1",), step_index=1)
    for sub in ("status", "diff"):
        h = hub.begin_invocation(family="git", subcommand=sub, worker_id="w1")
        hub.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
    hub.flush()
    # Hard kill AFTER SQLite commit of 2 rows, BEFORE close_window persists `closed` marker!
    os._exit(137)


def _child_kill_after_close_marker(run_dir_str: str, run_id: str) -> None:
    hub = CliExecRecorderHub(run_dir=run_dir_str, run_id=run_id, worker_ids=("w1",), step_index=1)
    for sub in ("status", "diff"):
        h = hub.begin_invocation(family="git", subcommand=sub, worker_id="w1")
        hub.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
    hub.close(reason="step_complete")
    # Hard kill AFTER `closed` marker is durably persisted (before run_config/summary exist)!
    os._exit(137)


def _run_crash_child(target: Any, run_dir: Path, run_id: str) -> int:
    ctx = multiprocessing.get_context("spawn")
    p = ctx.Process(target=target, args=(str(run_dir), run_id))
    p.start()
    p.join(timeout=15)
    assert not p.is_alive(), "crash child hung"
    assert p.exitcode is not None
    return int(p.exitcode)


# ---------------------------------------------------------------------------
# 1. Hard-kill matrix: entry, after-enqueue, after-commit/before-close, after-close
# ---------------------------------------------------------------------------


def test_hard_kill_at_entry_detects_unclosed_window(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-7.6-entry-kill-n1-Git-001"
    run_dir.mkdir()
    run_id = "TB4-R3-7.6-entry-kill-n1-Git-001"

    assert _run_crash_child(_child_kill_at_entry, run_dir, run_id) == 137

    # Open marker MUST already be on disk (both session.sqlite3 & cli_archive_state.json).
    db_path = run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME
    assert db_path.is_file()
    arch = load_cli_archive_state(run_dir)
    assert len(arch.get("windows") or {}) == 1
    assert next(iter(arch["windows"].values()))["state"] == "open"

    _write_run_state(run_dir, run_id=run_id, status=RunStatus.FAILED)
    summary = collect_summary_metrics(run_dir)
    cov = summary.cost_timing.cli_coverage
    assert cov["integrity_status"] == str(CliArchiveIntegrityStatus.INCOMPLETE)
    assert cov["complete"] is False
    assert cov["observed_count"] == 0
    assert cov["trusted_total"] is None
    assert cov["total"] is None
    assert cov["windows_unclosed"] == 1
    assert summary.cost_timing.cli_calls_by_family is None
    assert summary.cost_timing.cli_exec_ms_by_family is None
    assert "cli_exec_unclosed_window" in {w.code for w in summary.integrity_warnings}


def test_hard_kill_after_enqueue_in_async_batch_never_claims_complete(tmp_path: Path) -> None:
    """Exact reproduction of TB4-R3-7.6 defect: 1 RPC enqueued in async batch, hard-killed -> 0 rows persisted."""
    run_dir = tmp_path / "TB4-R3-7.6-enq-kill-n1-Git-001"
    run_dir.mkdir()
    run_id = "TB4-R3-7.6-enq-kill-n1-Git-001"

    assert _run_crash_child(_child_kill_after_enqueue, run_dir, run_id) == 137

    db_path = run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME
    with sqlite3.connect(db_path) as con:
        rpc_rows = con.execute("SELECT COUNT(*) FROM events WHERE kind = ?", (CLI_EXEC_EVENT_KIND,)).fetchone()[0]
        win_rows = con.execute("SELECT COUNT(*) FROM events WHERE kind = ?", (CLI_EXEC_WINDOW_EVENT_KIND,)).fetchone()[0]
    assert rpc_rows == 0
    assert win_rows == 1

    # Resume with a clean segment that runs 0 RPCs and exits cleanly.
    hub2 = CliExecRecorderHub(run_dir=run_dir, run_id=run_id, worker_ids=("w1",), step_index=1)
    try:
        resume_codes = {w.code for w in hub2.resume_warnings()}
        assert "cli_exec_unclosed_window" in resume_codes
    finally:
        hub2.close(reason="completed")

    _write_run_state(
        run_dir,
        run_id=run_id,
        warnings=tuple(hub2.integrity_warnings()),
        cli_archive_integrity=hub2.integrity_summary(),
    )
    write_run_config(
        run_dir,
        {
            "run_id": run_id,
            "mode": "single",
            "arm": "git",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": hub2.coverage_snapshot(),
        },
    )

    summary = collect_summary_metrics(run_dir)
    cov = summary.cost_timing.cli_coverage
    assert cov["integrity_status"] == str(CliArchiveIntegrityStatus.INCOMPLETE)
    assert cov["complete"] is False
    assert cov["observed_count"] == 0
    assert cov["trusted_total"] is None
    assert cov["total"] is None
    assert cov["gaps_count"] >= 1
    assert summary.cost_timing.cli_calls_by_family is None
    assert "cli_exec_unclosed_window" in {w.code for w in summary.integrity_warnings}


def test_hard_kill_after_sqlite_commit_before_close_marker_preserves_observed_nulls_trusted(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-7.6-commit-kill-n1-Git-001"
    run_dir.mkdir()
    run_id = "TB4-R3-7.6-commit-kill-n1-Git-001"

    assert _run_crash_child(_child_kill_after_sqlite_commit_before_close, run_dir, run_id) == 137

    _write_run_state(run_dir, run_id=run_id, status=RunStatus.FAILED)
    summary = collect_summary_metrics(run_dir)
    cov = summary.cost_timing.cli_coverage
    # Observed rows (2) are preserved for inspection, while trusted_total stays None!
    assert cov["observed_count"] == 2
    assert cov["observed_calls_by_family"] == {"git": 2}
    assert cov["trusted_total"] is None
    assert cov["total"] is None
    assert cov["integrity_status"] == str(CliArchiveIntegrityStatus.INCOMPLETE)
    assert cov["complete"] is False
    assert cov["windows_unclosed"] == 1
    assert summary.cost_timing.cli_calls_by_family is None
    assert "cli_exec_unclosed_window" in {w.code for w in summary.integrity_warnings}

    # Direct per-worker traceability check agrees with summary.
    tr = collect_session_traceability(run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME, worker_id="w1")
    assert tr["cli_coverage"]["observed_count"] == 2
    assert tr["cli_coverage"]["trusted_total"] is None
    assert tr["cli_coverage"]["integrity_status"] == str(CliArchiveIntegrityStatus.INCOMPLETE)


def test_hard_kill_after_close_marker_is_complete(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-7.6-after-close-n1-Git-001"
    run_dir.mkdir()
    run_id = "TB4-R3-7.6-after-close-n1-Git-001"

    assert _run_crash_child(_child_kill_after_close_marker, run_dir, run_id) == 137

    # Note: run_config.json was NEVER written before kill, yet closed marker proves completeness!
    _write_run_state(run_dir, run_id=run_id, status=RunStatus.COMPLETED)
    summary = collect_summary_metrics(run_dir)
    cov = summary.cost_timing.cli_coverage
    assert cov["integrity_status"] == str(CliArchiveIntegrityStatus.COMPLETE)
    assert cov["complete"] is True
    assert cov["observed_count"] == 2
    assert cov["trusted_total"] == 2
    assert cov["total"] == 2
    assert cov["windows_closed"] == 1
    assert cov["windows_unclosed"] == 0
    assert cov["gaps_count"] == 0
    assert summary.cost_timing.cli_calls_by_family == {"git": 2}
    assert summary.integrity_warnings == ()


# ---------------------------------------------------------------------------
# 2. Slow writer drain timeout, lock release, write failure, & stop-accepting
# ---------------------------------------------------------------------------


def test_slow_writer_drain_timeout_releases_locks_and_never_claims_clean_close(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-7.6-slow-writer-n1-PF-001"
    run_dir.mkdir()
    run_id = "TB4-R3-7.6-slow-writer-n1-PF-001"

    release_writer = threading.Event()
    writer_entered = threading.Event()

    def _slow_observer(_rec: dict[str, Any]) -> None:
        writer_entered.set()
        release_writer.wait(timeout=5.0)

    hub = CliExecRecorderHub(
        run_dir=run_dir,
        run_id=run_id,
        worker_ids=("w1",),
        step_index=1,
        write_observer=_slow_observer,
        batch_max_wait_s=0.005,
        drain_timeout_s=0.1,
    )
    try:
        h = hub.begin_invocation(family="pf", subcommand="status", worker_id="w1")
        hub.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
        assert writer_entered.wait(timeout=2.0)

        t0 = time.monotonic()
        clean = hub.close_window(reason="pause", timeout=0.08)
        elapsed = time.monotonic() - t0
        assert clean is False
        # Must respect explicit drain timeout rather than hanging until writer finishes!
        assert elapsed < 0.8

        # Now let the slow writer finish; it MUST NOT retroactively turn the timed-out window clean!
        release_writer.set()
        time.sleep(0.15)
    finally:
        release_writer.set()
        hub.close(reason="exit", timeout=0.5)

    _write_run_state(
        run_dir,
        run_id=run_id,
        arm=Arm.PF,
        status=RunStatus.HOLD,
        warnings=tuple(hub.integrity_warnings()),
        cli_archive_integrity=hub.integrity_summary(),
    )
    summary = collect_summary_metrics(run_dir)
    cov = summary.cost_timing.cli_coverage
    assert cov["integrity_status"] == str(CliArchiveIntegrityStatus.INCOMPLETE)
    assert cov["complete"] is False
    assert cov["trusted_total"] is None
    assert cov["gaps_count"] >= 1
    assert summary.cost_timing.cli_calls_by_family is None
    assert "cli_exec_drain_timeout" in {w.code for w in summary.integrity_warnings}


def test_stop_accepting_new_rpcs_during_window_close_and_write_failure_handling(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-7.6-stop-accept-n1-PF-001"
    run_dir.mkdir()
    run_id = "TB4-R3-7.6-stop-accept-n1-PF-001"

    hub = CliExecRecorderHub(run_dir=run_dir, run_id=run_id, worker_ids=("w1",), step_index=1)
    try:
        # Start an in-flight RPC that will hold close_window in the draining state briefly.
        in_flight_h = hub.begin_invocation(family="pf", subcommand="status", worker_id="w1")

        close_result: list[bool] = []
        close_thread = threading.Thread(
            target=lambda: close_result.append(hub.close_window(reason="hold", timeout=2.0)),
            daemon=True,
        )
        close_thread.start()

        # Wait until window transitions to "closing".
        rec = hub._workers["w1"]
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with rec._stats_lock:
                if rec._window_state == "closing":
                    break
            time.sleep(0.005)
        assert rec._window_state == "closing"

        # A new RPC arriving during close MUST NOT be accepted into the closing window!
        rejected_h = hub.begin_invocation(family="pf", subcommand="diff", worker_id="w1")
        assert rejected_h.accepted is False

        # Finish the in-flight RPC so close_window drains cleanly.
        hub.finish_invocation(in_flight_h, result=CliExecResult.OK, exit_code=0)
        close_thread.join(timeout=3.0)
        assert close_result == [True]

        # Completing the rejected handle records a persistent gap without raising.
        hub.finish_invocation(rejected_h, result=CliExecResult.REJECTED, exit_code=1)
    finally:
        hub.close(reason="exit")

    _write_run_state(run_dir, run_id=run_id, arm=Arm.PF, warnings=tuple(hub.integrity_warnings()))
    summary = collect_summary_metrics(run_dir)
    cov = summary.cost_timing.cli_coverage
    assert cov["observed_count"] == 1
    assert cov["trusted_total"] is None
    assert cov["integrity_status"] == str(CliArchiveIntegrityStatus.INCOMPLETE)
    assert "cli_exec_rpc_during_close" in {w.code for w in summary.integrity_warnings}

    # Also test persistent write failure (observer raises OperationalError): never blocks RPCs.
    fail_dir = tmp_path / "TB4-R3-7.6-write-fail-n1-PF-001"
    fail_dir.mkdir()
    fail_id = "TB4-R3-7.6-write-fail-n1-PF-001"
    calls = {"n": 0}

    def _fail_second(_rec: dict[str, Any]) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise sqlite3.OperationalError("injected disk full")

    fhub = CliExecRecorderHub(
        run_dir=fail_dir,
        run_id=fail_id,
        worker_ids=("w1",),
        step_index=1,
        write_observer=_fail_second,
    )
    try:
        for sub in ("status", "diff", "log"):
            h = fhub.begin_invocation(family="pf", subcommand=sub, worker_id="w1")
            fhub.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
    finally:
        fhub.close(reason="exit")

    _write_run_state(fail_dir, run_id=fail_id, arm=Arm.PF, warnings=tuple(fhub.integrity_warnings()))
    fsum = collect_summary_metrics(fail_dir)
    fcov = fsum.cost_timing.cli_coverage
    assert fcov["observed_count"] == 2  # 1st and 3rd persisted, 2nd failed
    assert fcov["observed_calls_by_family"] == {"pf": 2}
    assert fcov["trusted_total"] is None
    assert fcov["integrity_status"] == str(CliArchiveIntegrityStatus.INCOMPLETE)
    assert fcov["write_failures"] >= 1
    assert fsum.cost_timing.cli_calls_by_family is None
    assert "cli_exec_recorder_write_failure" in {w.code for w in fsum.integrity_warnings}


# ---------------------------------------------------------------------------
# 3. Cross-step late-arriving RPC attribution (both within & exceeding drain_timeout)
# ---------------------------------------------------------------------------


def test_late_cross_step_rpc_attributes_to_originating_step(tmp_path: Path) -> None:
    # Case A: In-flight Step 1 RPC finishes during step transition within drain_timeout -> clean both steps!
    run_a = tmp_path / "TB4-R3-7.6-xstep-clean-n1-PF-001"
    run_a.mkdir()
    id_a = "TB4-R3-7.6-xstep-clean-n1-PF-001"
    hub_a = CliExecRecorderHub(run_dir=run_a, run_id=id_a, worker_ids=("w1",), step_index=1)
    try:
        h_step1 = hub_a.begin_invocation(family="pf", subcommand="status", worker_id="w1")
        assert h_step1.step_index == 1

        def _finish_slow_step1() -> None:
            time.sleep(0.05)
            hub_a.finish_invocation(h_step1, result=CliExecResult.OK, exit_code=0)

        t = threading.Thread(target=_finish_slow_step1, daemon=True)
        t.start()
        clean_trans = hub_a.transition_step(2, timeout=2.0)
        t.join(timeout=2.0)
        assert clean_trans is True

        h_step2 = hub_a.begin_invocation(family="pf", subcommand="diff", worker_id="w1")
        assert h_step2.step_index == 2
        hub_a.finish_invocation(h_step2, result=CliExecResult.OK, exit_code=0)
    finally:
        hub_a.close(reason="completed")

    acc1_a = collect_step_accounting(
        run_a, arm=Arm.PF, workers_count=1, expected_worker_ids=("w1",), step_index=1, step_name="step-1"
    )
    acc2_a = collect_step_accounting(
        run_a, arm=Arm.PF, workers_count=1, expected_worker_ids=("w1",), step_index=2, step_name="step-2"
    )
    assert acc1_a["cost_timing"]["cli_calls_by_family"] == {"pf": 1}
    assert acc1_a["cost_timing"]["cli_coverage"]["integrity_status"] == str(CliArchiveIntegrityStatus.COMPLETE)
    assert acc1_a["cost_timing"]["cli_coverage"]["trusted_total"] == 1
    assert acc2_a["cost_timing"]["cli_calls_by_family"] == {"pf": 1}
    assert acc2_a["cost_timing"]["cli_coverage"]["integrity_status"] == str(CliArchiveIntegrityStatus.COMPLETE)
    assert acc2_a["cost_timing"]["cli_coverage"]["trusted_total"] == 1

    # Case B: In-flight Step 1 RPC exceeds drain_timeout and finishes AFTER Step 2 opens!
    # Must STILL attribute to Step 1 (NEVER pollute Step 2!), while Step 1 is marked incomplete & Step 2 is complete!
    run_b = tmp_path / "TB4-R3-7.6-xstep-late-n1-PF-001"
    run_b.mkdir()
    id_b = "TB4-R3-7.6-xstep-late-n1-PF-001"
    hub_b = CliExecRecorderHub(run_dir=run_b, run_id=id_b, worker_ids=("w1",), step_index=1)
    try:
        h_late = hub_b.begin_invocation(family="pf", subcommand="log", worker_id="w1")
        assert h_late.step_index == 1

        # Transition to step 2 with short drain timeout while h_late is still in-flight!
        clean_b = hub_b.transition_step(2, timeout=0.05)
        assert clean_b is False

        # Run a clean Step 2 RPC.
        h_s2 = hub_b.begin_invocation(family="pf", subcommand="status", worker_id="w1")
        assert h_s2.step_index == 2
        hub_b.finish_invocation(h_s2, result=CliExecResult.OK, exit_code=0)

        # Now h_late FINALLY finishes during Step 2!
        hub_b.finish_invocation(h_late, result=CliExecResult.OK, exit_code=0)
    finally:
        hub_b.close(reason="completed")

    acc1_b = collect_step_accounting(
        run_b, arm=Arm.PF, workers_count=1, expected_worker_ids=("w1",), step_index=1, step_name="step-1"
    )
    acc2_b = collect_step_accounting(
        run_b, arm=Arm.PF, workers_count=1, expected_worker_ids=("w1",), step_index=2, step_name="step-2"
    )
    # Step 1 received the late RPC (observed_count=1) and is marked incomplete (trusted_total=None)!
    cov1_b = acc1_b["cost_timing"]["cli_coverage"]
    assert cov1_b["observed_count"] == 1
    assert cov1_b["observed_calls_by_family"] == {"pf": 1}
    assert cov1_b["trusted_total"] is None
    assert cov1_b["integrity_status"] == str(CliArchiveIntegrityStatus.INCOMPLETE)
    assert acc1_b["cost_timing"]["cli_calls_by_family"] is None

    # Step 2 has ONLY its own RPC (NOT contaminated by Step 1's late RPC!) and is complete!
    cov2_b = acc2_b["cost_timing"]["cli_coverage"]
    assert cov2_b["observed_count"] == 1
    assert cov2_b["trusted_total"] == 1
    assert cov2_b["integrity_status"] == str(CliArchiveIntegrityStatus.COMPLETE)
    assert acc2_b["cost_timing"]["cli_calls_by_family"] == {"pf": 1}


# ---------------------------------------------------------------------------
# 4. Clean empty window (0 calls) vs incomplete, & consistency contradiction
# ---------------------------------------------------------------------------


def test_clean_empty_window_distinguished_from_incomplete_and_contradiction_detected(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-7.6-empty-n2-Git-001"
    run_dir.mkdir()
    run_id = "TB4-R3-7.6-empty-n2-Git-001"

    # Seed w1 session DB (LLM turn ran, 0 CLI RPCs in Step 2); leave w2 unstarted (no session DB).
    with archive(run_dir / WORKERS_DIRNAME / "w1") as db, db:
        save(db, {"id": "sess_w1", "phase": "complete", "turns": 1})

    hub = CliExecRecorderHub(run_dir=run_dir, run_id=run_id, worker_ids=("w1", "w2"), step_index=1)
    try:
        # Step 1: 2 RPCs on w1, 0 RPCs on w2
        for sub in ("status", "diff"):
            h = hub.begin_invocation(family="git", subcommand=sub, worker_id="w1")
            hub.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
        # Step 2: 0 RPCs on BOTH w1 and w2 (clean empty window!)
        assert hub.transition_step(2) is True
        # Step 3: 1 RPC on w1
        assert hub.transition_step(3) is True
        h3 = hub.begin_invocation(family="git", subcommand="branch", worker_id="w1")
        hub.finish_invocation(h3, result=CliExecResult.OK, exit_code=0)
    finally:
        hub.close(reason="completed")

    # w2 never received an RPC -> lazy DB non-creation preserved!
    assert not (run_dir / WORKERS_DIRNAME / "w2" / SESSION_DB_FILENAME).exists()

    # Step 2 MUST report clean empty window: observed_count=0, trusted_total=0, integrity="complete"!
    acc2 = collect_step_accounting(
        run_dir, arm=Arm.GIT, workers_count=2, expected_worker_ids=("w1", "w2"), step_index=2, step_name="step-2"
    )
    cov2 = acc2["cost_timing"]["cli_coverage"]
    assert cov2["observed_count"] == 0
    assert cov2["trusted_total"] == 0
    assert cov2["total"] == 0
    assert cov2["integrity_status"] == str(CliArchiveIntegrityStatus.COMPLETE)
    assert cov2["complete"] is True
    assert acc2["cost_timing"]["cli_calls_by_family"] == {}

    # Whole run MUST report observed_count=3, trusted_total=3, complete=True.
    _write_run_state(run_dir, run_id=run_id, mode=RunMode.FREE_COLLAB, worker_ids=("w1", "w2"))
    s_clean = collect_summary_metrics(run_dir)
    assert s_clean.cost_timing.cli_coverage["observed_count"] == 3
    assert s_clean.cost_timing.cli_coverage["trusted_total"] == 3
    assert s_clean.cost_timing.cli_coverage["integrity_status"] == str(CliArchiveIntegrityStatus.COMPLETE)
    assert s_clean.cost_timing.cli_calls_by_family == {"git": 3}

    # Now delete 1 committed row from SQLite -> consistency contradiction MUST be detected!
    w1_db = run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME
    with sqlite3.connect(w1_db) as con:
        first_id = con.execute(
            "SELECT id FROM events WHERE kind = ? ORDER BY id ASC LIMIT 1",
            (CLI_EXEC_EVENT_KIND,),
        ).fetchone()[0]
        con.execute("DELETE FROM events WHERE id = ?", (first_id,))
        con.commit()

    # Reconciling on resume persists the contradiction gap permanently!
    hub_res = CliExecRecorderHub(run_dir=run_dir, run_id=run_id, worker_ids=("w1", "w2"), step_index=3)
    try:
        assert "cli_exec_consistency_contradiction" in {w.code for w in hub_res.resume_warnings()}
    finally:
        hub_res.close(reason="completed")

    s_broken = collect_summary_metrics(run_dir)
    bcov = s_broken.cost_timing.cli_coverage
    assert bcov["observed_count"] == 2
    assert bcov["trusted_total"] is None
    assert bcov["integrity_status"] == str(CliArchiveIntegrityStatus.INCOMPLETE)
    assert s_broken.cost_timing.cli_calls_by_family is None
    assert any(
        w.code in ("cli_exec_consistency_contradiction", "cli_exec_missing_records")
        for w in s_broken.integrity_warnings
    )


# ---------------------------------------------------------------------------
# 5. Legacy pre-7.6 run replay & repeated resumes never erasing historical gaps
# ---------------------------------------------------------------------------


def test_legacy_pre_7_6_host_rpc_run_tagged_separately_and_preserved_across_resume(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-7.6-legacy-pre76-n1-PF-001"
    run_dir.mkdir()
    run_id = "TB4-R3-7.6-legacy-pre76-n1-PF-001"

    # Simulate a pre-7.6 L1 host-RPC run (has cli_rpc_exec & cli_exec_meta, NO cli_exec_window / cli_archive_state.json).
    with archive(run_dir / WORKERS_DIRNAME / "w1") as db, db:
        for idx, sub in enumerate(("status", "diff"), start=1):
            event(
                db,
                CLI_EXEC_EVENT_KIND,
                {
                    "schema_version": CLI_MEASUREMENT_SCHEMA_VERSION,
                    "invocation_id": f"inv_old_{idx}",
                    "run_id": run_id,
                    "step_index": 1,
                    "worker_id": "w1",
                    "family": "pf",
                    "subcommand": sub,
                    "started_at": "2026-12-18T00:00:00Z",
                    "ended_at": "2026-12-18T00:00:01Z",
                    "duration_ms": 12,
                    "result": "ok",
                    "exit_code": 0,
                },
                step_index=1,
            )
        event(
            db,
            CLI_EXEC_META_EVENT_KIND,
            {
                "schema_version": CLI_MEASUREMENT_SCHEMA_VERSION,
                "source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
                "phase": "close",
                "run_id": run_id,
                "worker_id": "w1",
                "ts": "2026-12-18T00:00:02Z",
                "prior_count": 0,
                "enqueued_count": 2,
                "committed_count": 2,
                "dedup_skipped_count": 0,
                "expected_total_count": 2,
                "write_failures": 0,
                "last_error": None,
            },
            step_index=1,
        )

    _write_run_state(run_dir, run_id=run_id, arm=Arm.PF)
    write_run_config(
        run_dir,
        {
            "run_id": run_id,
            "mode": "single",
            "arm": "pf",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": {
                "schema_version": CLI_MEASUREMENT_SCHEMA_VERSION,
                "source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
                "write_failures": 0,
                "unattributed_worker_records": 0,
                "workers": {"w1": {"expected_total_count": 2, "write_failures": 0}},
            },
        },
    )

    s_leg = collect_summary_metrics(run_dir)
    lcov = s_leg.cost_timing.cli_coverage
    assert lcov["legacy_pre_7_6"] is True
    assert lcov["archive_protocol"] == CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED
    assert lcov["integrity_status"] == str(CliArchiveIntegrityStatus.UNKNOWN)
    assert lcov["observed_count"] == 2
    assert lcov["observed_calls_by_family"] == {"pf": 2}
    assert lcov["trusted_total"] is None
    assert s_leg.cost_timing.cli_calls_by_family is None
    assert "cli_exec_legacy_pre_7_6_unwindowed" in {w.code for w in s_leg.integrity_warnings}

    # Resuming a pre-7.6 run under 7.6+ MUST preserve legacy_pre_7_6=True and NEVER claim complete!
    hub_after = CliExecRecorderHub(run_dir=run_dir, run_id=run_id, worker_ids=("w1",), step_index=1)
    try:
        assert "cli_exec_legacy_pre_7_6_unwindowed" in {w.code for w in hub_after.resume_warnings()}
        h = hub_after.begin_invocation(family="pf", subcommand="log", worker_id="w1")
        hub_after.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
    finally:
        hub_after.close(reason="completed")

    s_resumed = collect_summary_metrics(run_dir)
    rcov = s_resumed.cost_timing.cli_coverage
    assert rcov["legacy_pre_7_6"] is True
    assert rcov["observed_count"] == 3
    assert rcov["trusted_total"] is None
    assert rcov["integrity_status"] == str(CliArchiveIntegrityStatus.UNKNOWN)


def test_repeated_clean_resumes_never_erase_historical_gaps(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-7.6-repeat-resume-n1-Git-001"
    run_dir.mkdir()
    run_id = "TB4-R3-7.6-repeat-resume-n1-Git-001"

    # Segment 1: hard-killed after enqueue (1 RPC lost -> unclosed window!).
    assert _run_crash_child(_child_kill_after_enqueue, run_dir, run_id) == 137

    # Segment 2 (--resume): runs 2 clean RPCs and closes cleanly.
    hub2 = CliExecRecorderHub(run_dir=run_dir, run_id=run_id, worker_ids=("w1",), step_index=1)
    try:
        assert "cli_exec_unclosed_window" in {w.code for w in hub2.resume_warnings()}
        for sub in ("status", "diff"):
            h = hub2.begin_invocation(family="git", subcommand=sub, worker_id="w1")
            hub2.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
    finally:
        hub2.close(reason="hold")

    # Segment 3 (--resume): runs 1 clean RPC and closes cleanly.
    hub3 = CliExecRecorderHub(run_dir=run_dir, run_id=run_id, worker_ids=("w1",), step_index=1)
    try:
        h = hub3.begin_invocation(family="git", subcommand="branch", worker_id="w1")
        hub3.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
    finally:
        hub3.close(reason="hold")

    # Segment 4 (--resume): runs 0 RPCs and closes cleanly.
    hub4 = CliExecRecorderHub(run_dir=run_dir, run_id=run_id, worker_ids=("w1",), step_index=1)
    try:
        assert "cli_exec_unclosed_window" in {w.code for w in hub4.resume_warnings()}
    finally:
        hub4.close(reason="completed")

    # Even after 3 consecutive clean resumes, Segment 1's gap MUST remain persisted & visible!
    arch = load_cli_archive_state(run_dir)
    assert len(arch.get("gaps") or ()) >= 1
    assert any(g.get("code") == "cli_exec_unclosed_window" for g in arch["gaps"])

    with sqlite3.connect(run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME) as con:
        gap_rows = con.execute("SELECT COUNT(*) FROM events WHERE kind = ?", (CLI_EXEC_GAP_EVENT_KIND,)).fetchone()[0]
    assert gap_rows >= 1

    _write_run_state(
        run_dir,
        run_id=run_id,
        warnings=tuple(hub4.integrity_warnings()),
        cli_archive_integrity=hub4.integrity_summary(),
    )
    write_run_config(
        run_dir,
        {
            "run_id": run_id,
            "mode": "single",
            "arm": "git",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": hub4.coverage_snapshot(),
        },
    )

    summary, _ = write_summary_metrics(run_dir)
    cov = summary.cost_timing.cli_coverage
    assert cov["observed_count"] == 3
    assert cov["observed_calls_by_family"] == {"git": 3}
    assert cov["trusted_total"] is None
    assert cov["total"] is None
    assert cov["integrity_status"] == str(CliArchiveIntegrityStatus.INCOMPLETE)
    assert cov["complete"] is False
    assert cov["gaps_count"] >= 1
    assert summary.cost_timing.cli_calls_by_family is None
    assert "cli_exec_unclosed_window" in {w.code for w in summary.integrity_warnings}
    # JSON round-trip preserves null trusted_total & warnings cleanly!
    assert SummaryMetrics.from_json(summary.to_json()) == summary


# ---------------------------------------------------------------------------
# 6. ChainStateStore, RunState round-trip, & swe-milestone-watch R12 replay
# ---------------------------------------------------------------------------


def test_run_state_chain_state_and_swe_watch_r12_replay(tmp_path: Path) -> None:
    if not (_WATCH_REPO / "contracts.py").is_file() or not (_WATCH_REPO / "probes.py").is_file():
        pytest.skip("swe-milestone-watch repo not present on host")

    old_path = list(sys.path)
    sys.path.insert(0, str(_WATCH_REPO))
    try:
        spec_c = importlib.util.spec_from_file_location("contracts", _WATCH_REPO / "contracts.py")
        spec_p = importlib.util.spec_from_file_location("watch_probes_7_6", _WATCH_REPO / "probes.py")
        assert spec_c and spec_c.loader and spec_p and spec_p.loader
        mod_c = importlib.util.module_from_spec(spec_c)
        sys.modules["contracts"] = mod_c
        spec_c.loader.exec_module(mod_c)
        mod_p = importlib.util.module_from_spec(spec_p)
        sys.modules["watch_probes_7_6"] = mod_p
        spec_p.loader.exec_module(mod_p)
    finally:
        sys.path[:] = old_path

    # A. Incomplete run (hard-killed + resumed): swe-watch matches ledger & emits non-waking cli_archive_gap.
    inc_dir = tmp_path / "TB4-R3-7.6-watch-inc-n1-Git-001"
    inc_dir.mkdir()
    inc_id = "TB4-R3-7.6-watch-inc-n1-Git-001"
    assert _run_crash_child(_child_kill_after_sqlite_commit_before_close, inc_dir, inc_id) == 137

    hub_inc = CliExecRecorderHub(run_dir=inc_dir, run_id=inc_id, worker_ids=("w1",), step_index=1)
    hub_inc.close(reason="completed")

    cs = ChainStateStore(inc_dir, total_steps=2, selected_steps=2, resume=False)
    cs.record_step_cli_archive_integrity(1, hub_inc.integrity_summary(), step_name="step-1")
    assert cs.get_step(1)["cli_archive_integrity"]["integrity_status"] == str(CliArchiveIntegrityStatus.INCOMPLETE)

    st_inc = _write_run_state(
        inc_dir,
        run_id=inc_id,
        warnings=tuple(hub_inc.integrity_warnings()),
        cli_archive_integrity=hub_inc.integrity_summary(),
    )
    assert RunState.from_json(st_inc.to_json()).cli_archive_integrity == hub_inc.integrity_summary()

    write_run_config(
        inc_dir,
        {
            "run_id": inc_id,
            "mode": "single",
            "arm": "git",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": hub_inc.coverage_snapshot(),
        },
    )
    summary_inc, _ = write_summary_metrics(inc_dir)
    assert summary_inc.cost_timing.cli_coverage["observed_count"] == 2
    assert summary_inc.cost_timing.cli_coverage["trusted_total"] is None

    snap_inc, alerts_inc = mod_p._inspect_tb4_target(
        {"name": inc_id, "trial_dir": str(inc_dir), "arm": "git", "layout": "tb4"},
        {},
        now=1800000000.0,
        th=dict(mod_c.DEFAULT_THRESHOLDS),
        replay=True,
        replay_session=None,
        replay_cutoff_ts=None,
        ps_rows=[],
        docker_containers=[],
        fuse_mounts=[],
    )
    assert [a for a in alerts_inc if a.event_type == "schema_drift"] == []
    watch_cli = snap_inc["cli_archive_integrity"]
    assert watch_cli["integrity_status"] == "incomplete"
    assert watch_cli["observed_count"] == 2
    assert watch_cli["trusted_total"] is None
    assert watch_cli["gaps_count"] >= 1
    assert "cli_exec_unclosed_window" in watch_cli["warning_codes"]
    gap_alerts = [a for a in alerts_inc if a.event_type == "cli_archive_gap"]
    assert len(gap_alerts) == 1
    assert gap_alerts[0].severity == "warning"
    assert gap_alerts[0].wake is False
    comp_alerts = [a for a in alerts_inc if a.event_type == "trial_complete"]
    assert len(comp_alerts) == 1
    assert comp_alerts[0].metrics["cli_archive_integrity"]["trusted_total"] is None

    # B. Complete run: swe-watch reports integrity_status="complete", trusted_total=2, zero cli_archive_gap alerts.
    ok_dir = tmp_path / "TB4-R3-7.6-watch-ok-n1-Git-001"
    ok_dir.mkdir()
    ok_id = "TB4-R3-7.6-watch-ok-n1-Git-001"
    hub_ok = CliExecRecorderHub(run_dir=ok_dir, run_id=ok_id, worker_ids=("w1",), step_index=1)
    for sub in ("status", "diff"):
        h = hub_ok.begin_invocation(family="git", subcommand=sub, worker_id="w1")
        hub_ok.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
    hub_ok.close(reason="completed")
    _write_run_state(ok_dir, run_id=ok_id, cli_archive_integrity=hub_ok.integrity_summary())
    write_run_config(
        ok_dir,
        {
            "run_id": ok_id,
            "mode": "single",
            "arm": "git",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": hub_ok.coverage_snapshot(),
        },
    )
    write_summary_metrics(ok_dir)
    snap_ok, alerts_ok = mod_p._inspect_tb4_target(
        {"name": ok_id, "trial_dir": str(ok_dir), "arm": "git", "layout": "tb4"},
        {},
        now=1800000000.0,
        th=dict(mod_c.DEFAULT_THRESHOLDS),
        replay=True,
        replay_session=None,
        replay_cutoff_ts=None,
        ps_rows=[],
        docker_containers=[],
        fuse_mounts=[],
    )
    assert [a for a in alerts_ok if a.event_type == "schema_drift"] == []
    assert [a for a in alerts_ok if a.event_type == "cli_archive_gap"] == []
    assert snap_ok["cli_archive_integrity"]["integrity_status"] == "complete"
    assert snap_ok["cli_archive_integrity"]["observed_count"] == 2
    assert snap_ok["cli_archive_integrity"]["trusted_total"] == 2
    assert (ok_dir / CLI_ARCHIVE_STATE_FILENAME).is_file()

    # C. Pre-L1 legacy heuristic run: explicitly tagged legacy_heuristic & unknown trusted_total with note!
    leg_dir = tmp_path / "TB4-R3-7.6-watch-leg-n1-Git-001"
    leg_dir.mkdir()
    leg_id = "TB4-R3-7.6-watch-leg-n1-Git-001"
    with archive(leg_dir / WORKERS_DIRNAME / "w1") as db, db:
        db.execute(
            "INSERT INTO receipts(logical_id, call_id, name, arguments, result) VALUES(?,?,?,?,?)",
            ("l1", "c1", "bash", encode({"command": "git status"}), encode({"exit_code": 0, "output": "ok\n"})),
        )
    _write_run_state(leg_dir, run_id=leg_id)
    leg_sum, _ = write_summary_metrics(leg_dir)
    assert leg_sum.cost_timing.cli_measurement_source == CLI_MEASUREMENT_SOURCE_LEGACY
    assert leg_sum.cost_timing.cli_coverage["archive_protocol"] == CLI_ARCHIVE_PROTOCOL_LEGACY_HEURISTIC
    assert leg_sum.cost_timing.cli_coverage["legacy_pre_7_6"] is True
    assert leg_sum.cost_timing.cli_coverage["trusted_total"] is None

    snap_leg, alerts_leg = mod_p._inspect_tb4_target(
        {"name": leg_id, "trial_dir": str(leg_dir), "arm": "git", "layout": "tb4"},
        {},
        now=1800000000.0,
        th=dict(mod_c.DEFAULT_THRESHOLDS),
        replay=True,
        replay_session=None,
        replay_cutoff_ts=None,
        ps_rows=[],
        docker_containers=[],
        fuse_mounts=[],
    )
    assert [a for a in alerts_leg if a.event_type == "schema_drift"] == []
    assert snap_leg["cli_archive_integrity"]["legacy_pre_7_6"] is True
    assert snap_leg["cli_archive_integrity"]["trusted_total"] is None
    assert "note" in snap_leg["cli_archive_integrity"]
