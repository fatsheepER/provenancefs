"""Unit tests for pf_runner.contracts."""

from __future__ import annotations

import json

import pytest

from pf_core.contracts import PassiveNoticeKind
from pf_runner.contracts import (
    DEFAULT_BOARD_NOTE_MAX_CHARS,
    RUN_STATE_SCHEMA_VERSION,
    SUMMARY_SCHEMA_VERSION,
    SYSTEMD_UNIT_PREFIXES,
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
    container_prefix_for_run_id,
    is_standard_run_id,
)


def test_default_board_note_max_chars_contract_a() -> None:
    assert DEFAULT_BOARD_NOTE_MAX_CHARS == 1200


def test_standard_run_id_helper() -> None:
    assert is_standard_run_id("TB4-R1-4.2-PF-001")
    assert is_standard_run_id("TB4-R1-4.2-Git-002")
    assert is_standard_run_id("TB4-R1-1.4-001")
    assert is_standard_run_id("TB4-R2-3.4-rs-PF-001")
    assert is_standard_run_id("TB4-R2-3.4-pp-Git-008")
    assert is_standard_run_id("TB4-R2-4.1-rlf-Prefix-003")
    assert is_standard_run_id("TB4-R3-1.1-PF-001")
    assert is_standard_run_id("TB4-R3-2.1-bep-PF-001")
    assert is_standard_run_id("TB4-R3-2.1-retro-soc-Git-001")
    assert is_standard_run_id("TB4-R3-2.1-batched-eval-parity-Prefix-001")
    assert is_standard_run_id("TB4-R3-1.1-001")
    assert not is_standard_run_id("custom-local-smoke")
    assert not is_standard_run_id("TB4-R0-1.1-PF-001")
    assert not is_standard_run_id("TB4-R3-4.2-BAD-001")
    assert not is_standard_run_id("TB4-R3-2.1--PF-001")
    assert "tb4-r1-" in SYSTEMD_UNIT_PREFIXES
    assert "tb4-r2-" in SYSTEMD_UNIT_PREFIXES
    assert "tb4-r3-" in SYSTEMD_UNIT_PREFIXES


@pytest.mark.parametrize("arm", ["Git", "PF"])
def test_r4_runtime_prefix_is_registered(arm: str) -> None:
    run_id = f"TB4-R4-6.2-example-n3-{arm}-001"
    assert is_standard_run_id(run_id)
    assert container_prefix_for_run_id(run_id) == "tb4-r4-"
    assert "tb4-r4-" in SYSTEMD_UNIT_PREFIXES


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
        ),
        artifact_freshness=ArtifactFreshnessMetrics(
            stale_artifacts_notices=3,
            stale_commands_notices=2,
            stale_tests_notices=4,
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
            compaction_tier1_count=4,
            compaction_tier2_count=1,
        ),
    )
    restored = SummaryMetrics.from_json(summary.to_json())
    assert restored == summary
    assert restored.schema_version == SUMMARY_SCHEMA_VERSION
    assert restored.outcome.ctrf_passed == 12
    assert restored.negative_exp_compaction.passive_notices_by_kind["dead_end"] == 2
    dumped = restored.to_dict()
    assert set(dumped["collaboration"]) == {
        "board_posts",
        "board_claims",
        "board_dones",
        "board_releases",
        "board_notes",
        "board_status_calls",
        "board_waits",
        "board_readies",
        "board_wakes",
        "board_finalize_attempts",
        "board_finalize_success",
        "verifier_assignments",
        "verifier_revocations",
        "all_waiting_breaks",
        "trunk_syncs",
        "trunk_publishes",
        "merge_conflicts",
    }
    assert set(dumped["artifact_freshness"]) == {
        "stale_artifacts_notices",
        "stale_commands_notices",
        "stale_tests_notices",
    }
    assert set(dumped["negative_exp_compaction"]) == {
        "discard_total",
        "discard_with_note",
        "passive_notices_by_kind",
        "compaction_tier1_count",
        "compaction_tier2_count",
    }


def test_summary_metrics_legacy_deserialization_ignores_deprecated_heuristic_keys() -> None:
    """Legacy 001-005 `summary.json` files carrying the 8 removed heuristic keys must deserialize cleanly."""
    legacy_payload = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "run_id": "TB4-R1-4.1-PF-005",
        "task_slug": "biped-contact-dynamics",
        "arm": "pf",
        "mode": "track-a",
        "status": "completed",
        "workers_count": 3,
        "model": "deepseek-v4.1-flash",
        "provider": "opencode",
        "git_commit_short": "6baaafc",
        "started_at": "2026-12-04T06:00:00Z",
        "ended_at": "2026-12-04T06:30:00Z",
        "outcome": {
            "reward": 0.5,
            "verified": True,
            "cap_reached": False,
            "ctrf_passed": 3,
            "ctrf_failed": 3,
            "ctrf_skipped": 0,
            "ctrf_total": 6,
            "reward_details": {"walk": 1.0, "jump": 0.0},
        },
        "cost_timing": {
            "retained_input_tokens": 1000,
            "retained_output_tokens": 200,
            "retained_cached_tokens": 400,
            "compaction_tokens": 100,
            "waste_tokens": 50,
            "total_tokens": 1350,
            "logical_llm_ms": 5000,
            "wall_clock_ms": 60000,
            "avg_task_duration_ms": 12000.5,
        },
        "collaboration": {
            "board_posts": 5,
            "board_claims": 4,
            "board_dones": 1,
            "board_releases": 0,
            "board_notes": 6,
            "trunk_syncs": 1,
            "trunk_publishes": 1,
            "merge_conflicts": 2,
            "conflict_resolution_turns": 7,
        },
        "artifact_freshness": {
            "repeated_builds_or_sims": 4,
            "stale_artifacts_notices": 2,
            "stale_commands_notices": 3,
            "stale_triggered_reruns": 2,
            "integration_stale_detections": 1,
        },
        "negative_exp_compaction": {
            "discard_total": 1,
            "discard_with_note": 1,
            "passive_notices_by_kind": {
                "peer_update": 1,
                "file_note": 0,
                "dead_end": 0,
                "in_flight": 9,
            },
            "passive_causal_hits_within_3_turns": 4,
            "passive_causal_hit_rate": 0.4,
            "compaction_tier1_count": 9,
            "compaction_tier2_count": 1,
            "post_compaction_rereads": 3,
            "post_compaction_repeats": 2,
        },
        "integrity_warnings": [],
    }
    from_dict = SummaryMetrics.from_dict(legacy_payload)
    from_json = SummaryMetrics.from_json(json.dumps(legacy_payload))
    assert from_dict == from_json
    assert from_dict.collaboration.merge_conflicts == 2
    assert from_dict.artifact_freshness.stale_artifacts_notices == 2
    assert from_dict.artifact_freshness.stale_commands_notices == 3
    assert from_dict.artifact_freshness.stale_tests_notices == 0
    assert from_dict.negative_exp_compaction.passive_notices_by_kind["in_flight"] == 9
    assert from_dict.negative_exp_compaction.compaction_tier1_count == 9
    reserialized = from_dict.to_dict()
    for deprecated_key in (
        "conflict_resolution_turns",
        "repeated_builds_or_sims",
        "stale_triggered_reruns",
        "integration_stale_detections",
        "passive_causal_hits_within_3_turns",
        "passive_causal_hit_rate",
        "post_compaction_rereads",
        "post_compaction_repeats",
    ):
        assert deprecated_key not in reserialized["collaboration"]
        assert deprecated_key not in reserialized["artifact_freshness"]
        assert deprecated_key not in reserialized["negative_exp_compaction"]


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
