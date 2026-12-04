"""Unit tests for pf_runner.contracts."""

from __future__ import annotations

import pytest

from pf_core.contracts import PassiveNoticeKind
from pf_runner.contracts import (
    RUN_STATE_SCHEMA_VERSION,
    SUMMARY_SCHEMA_VERSION,
    Arm,
    ArtifactFreshnessMetrics,
    BoardAction,
    BoardTaskStatus,
    CollaborationMetrics,
    CostTimingMetrics,
    IntegrityWarning,
    NegativeExpCompactionMetrics,
    OutcomeMetrics,
    PauseReason,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    WorkerStateSnapshot,
    WorkerStatus,
    is_standard_run_id,
)


def test_standard_run_id_helper() -> None:
    assert is_standard_run_id("TB4-R1-4.2-PF-001")
    assert is_standard_run_id("TB4-R1-4.2-Git-002")
    assert is_standard_run_id("TB4-R1-1.4-001")
    assert not is_standard_run_id("custom-local-smoke")


def test_run_state_round_trip_with_integrity_warning() -> None:
    state = RunState(
        run_id="TB4-R1-4.2-PF-001",
        task_slug="biped-contact-dynamics",
        arm=Arm.PF,
        mode=RunMode.TRACK_A,
        status=RunStatus.CAP_REACHED,
        pause_reason=PauseReason.WALL_TIMEOUT,
        workers_count=3,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="abc1234",
        wall_timeout_sec=3600,
        workers=(
            WorkerStateSnapshot(
                worker_id="w1",
                session_id="w1_s1",
                status=WorkerStatus.DONE,
                container_name="tb4-r1-4.2-pf-001-w1",
                active_task_id="t1",
                turns=14,
                total_tokens=420_000,
            ),
        ),
        warnings=(
            IntegrityWarning(
                code="git_commit_drift",
                message="Resumed on a newer dev commit; operator override allowed.",
                expected="abc1234",
                actual="def5678",
            ),
        ),
    )
    raw = state.to_json()
    restored = RunState.from_json(raw)
    assert restored == state
    assert restored.schema_version == RUN_STATE_SCHEMA_VERSION
    assert restored.warnings[0].code == "git_commit_drift"


def test_summary_metrics_five_groups_round_trip() -> None:
    summary = SummaryMetrics(
        run_id="TB4-R1-4.2-PF-001",
        task_slug="biped-contact-dynamics",
        arm=Arm.PF,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=3,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="abc1234",
        started_at="2026-12-03T06:00:00Z",
        ended_at="2026-12-03T06:45:00Z",
        outcome=OutcomeMetrics(
            reward=1.0,
            verified=True,
            cap_reached=False,
            ctrf_passed=12,
            ctrf_failed=0,
            ctrf_skipped=0,
            ctrf_total=12,
            reward_details={"walk": 1.0, "jump": 1.0, "run": 1.0},
        ),
        cost_timing=CostTimingMetrics(
            retained_input_tokens=1_200_000,
            retained_output_tokens=80_000,
            retained_cached_tokens=600_000,
            compaction_tokens=25_000,
            waste_tokens=50_000,
            total_tokens=1_330_000,
            logical_llm_ms=420_000,
            wall_clock_ms=2_700_000,
            avg_task_duration_ms=540_000.0,
        ),
        collaboration=CollaborationMetrics(
            board_posts=4,
            board_claims=5,
            board_dones=4,
            board_releases=0,
            board_notes=2,
            trunk_syncs=6,
            trunk_publishes=7,
            merge_conflicts=1,
            conflict_resolution_turns=2,
        ),
        artifact_freshness=ArtifactFreshnessMetrics(
            repeated_builds_or_sims=1,
            stale_artifacts_notices=3,
            stale_commands_notices=2,
            stale_triggered_reruns=3,
            integration_stale_detections=1,
        ),
        negative_exp_compaction=NegativeExpCompactionMetrics(
            discard_total=4,
            discard_with_note=2,
            passive_notices_by_kind={
                str(PassiveNoticeKind.PEER_UPDATE): 3,
                str(PassiveNoticeKind.FILE_NOTE): 1,
                str(PassiveNoticeKind.DEAD_END): 2,
                str(PassiveNoticeKind.IN_FLIGHT): 2,
            },
            passive_causal_hits_within_3_turns=5,
            passive_causal_hit_rate=0.625,
            compaction_tier1_count=4,
            compaction_tier2_count=1,
            post_compaction_rereads=1,
            post_compaction_repeats=0,
        ),
    )
    restored = SummaryMetrics.from_json(summary.to_json())
    assert restored == summary
    assert restored.schema_version == SUMMARY_SCHEMA_VERSION
    assert restored.outcome.ctrf_passed == 12
    assert restored.negative_exp_compaction.passive_notices_by_kind["dead_end"] == 2


def test_board_enums_and_invalid_run_state() -> None:
    assert {str(a) for a in BoardAction} == {
        "list",
        "post",
        "claim",
        "done",
        "cancel",
        "note",
        "release",
        "finalize",
    }
    assert {str(s) for s in BoardTaskStatus} == {"open", "in_progress", "done", "cancelled"}
    with pytest.raises(ValueError):
        RunState(
            run_id="TB4-R1-4.2-PF-001",
            task_slug="biped-contact-dynamics",
            arm=Arm.PF,
            mode=RunMode.TRACK_A,
            status=RunStatus.RUNNING,
            workers_count=0,
            model="deepseek-v4.1-flash",
            provider="opencode",
            git_commit_short="abc1234",
        )
