"""Unit tests for `pf_runner.cli`, `pf_runner.metrics`, runtime symmetry, and Operator Sovereignty checks."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from pf_core.contracts import STORE_DB_FILENAME, PassiveNoticeKind
from pf_core.store import Store
from pf_plugins.harbor.results import VerificationResult
from pf_runner.board import BoardService
from pf_runner.cli import build_parser, resolve_provider
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    IntegrityWarning,
    PauseReason,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
)
from pf_runner.git_runtime import (
    GIT_EVENTS_FILENAME,
    GIT_STATE_DIRNAME,
    _rewrite_push_main_refspec,
    build_git_workspace_prompt,
)
from pf_runner.host_archive import archive, encode, event, finish_attempt, save, start_attempt
from pf_runner.metrics import collect_summary_metrics, write_summary_metrics
from pf_runner.pf_runtime import build_pf_workspace_prompt


def test_workspace_prompts_are_symmetric_in_length_and_structure() -> None:
    git_p = build_git_workspace_prompt()
    pf_p = build_pf_workspace_prompt()
    assert "board note" in git_p
    assert "board note" in pf_p
    assert "[INTEGRATION]" in git_p
    assert "[INTEGRATION]" in pf_p
    assert "pf publish" not in git_p
    assert "git push" not in pf_p
    # Keep prompt length balanced within a reasonable symmetric margin.
    assert abs(len(git_p) - len(pf_p)) < 120


def test_git_push_main_refspec_translation() -> None:
    assert _rewrite_push_main_refspec(["push", "origin", "main"]) == ["push", "origin", "HEAD:main"]
    assert _rewrite_push_main_refspec(["push", "-u", "origin", "main"]) == ["push", "-u", "origin", "HEAD:main"]
    assert _rewrite_push_main_refspec(["push", "origin", "HEAD:main"]) == ["push", "origin", "HEAD:main"]
    assert _rewrite_push_main_refspec(["pull", "origin", "main"]) == ["pull", "origin", "main"]


def test_cli_parser_supports_all_track_a_and_track_b_flags() -> None:
    parser = build_parser()
    a_args = parser.parse_args(
        [
            "--task",
            "biped-contact-dynamics",
            "--arm",
            "pf",
            "--workers",
            "3",
            "--model",
            "deepseek-v4.1-flash",
            "--wall-timeout-sec",
            "1800",
            "--max-total-tokens",
            "100000000",
            "--run-id",
            "TB4-R1-4.2-PF-001",
            "--allow-internet",
        ]
    )
    assert a_args.task == "biped-contact-dynamics"
    assert a_args.arm == "pf"
    assert a_args.workers == 3
    assert a_args.wall_timeout_sec == 1800
    assert a_args.max_total_tokens == 100_000_000
    assert a_args.run_id == "TB4-R1-4.2-PF-001"
    assert a_args.allow_internet is True

    r_args = parser.parse_args(["--resume", "/tmp/some-run", "--wall-timeout-sec", "7200"])
    assert r_args.resume == "/tmp/some-run"
    assert r_args.wall_timeout_sec == 7200

    b_args = parser.parse_args(
        [
            "--mode",
            "silent-prefix",
            "--source-dir",
            "/tmp/src",
            "--checkpoint-dir",
            "/tmp/ckpt",
            "--fork-at-tokens",
            "50000",
            "--fork-at-turns",
            "10",
        ]
    )
    assert b_args.mode == "silent-prefix"
    assert b_args.fork_at_tokens == 50_000
    assert b_args.fork_at_turns == 10

    f_args = parser.parse_args(["--resume-fork", "/tmp/ckpt", "--arm", "git"])
    assert f_args.resume_fork == "/tmp/ckpt"
    assert f_args.arm == "git"

    p_ds = resolve_provider(model="deepseek-v4.1-flash", reasoning_effort="high")
    assert p_ds.protocol == "chat_completions"
    assert p_ds.model == "deepseek-v4.1-flash"

    p_gpt = resolve_provider(model="gpt-6.2-sol", reasoning_effort="high")
    assert p_gpt.protocol == "responses"
    assert p_gpt.model == "gpt-6.2-sol"


def _insert_receipt(
    db: sqlite3.Connection,
    logical_id: str,
    call_id: str,
    name: str,
    args: dict[str, Any],
    result: dict[str, Any],
) -> None:
    db.execute(
        "INSERT INTO receipts(logical_id, call_id, name, arguments, result) VALUES(?, ?, ?, ?, ?)",
        (logical_id, call_id, name, encode(args), encode(result)),
    )


def test_metrics_aggregates_all_five_groups_for_pf_arm(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-pf"
    run_dir.mkdir()

    # 1. Board events: 2 posts, 3 claims (2 normal + 1 integration), 2 dones, 1 release, 1 note, 1 finalize.
    with BoardService(run_dir / BOARD_DB_FILENAME) as board:
        t1, _ = board.post_task("Implement gait solver", desc="walk", worker_id="w1")
        t2, _ = board.post_task("Implement jump solver", desc="jump", worker_id="w1")
        board.claim_task(t1.id, worker_id="w1")
        board.claim_task(t2.id, worker_id="w2")
        board.post_note("API frozen", worker_id="w1")
        board.release_worker_tasks("w2", reason="worker_isolated")
        board.complete_task(t1.id, worker_id="w1", summary="walk done")
        board.claim_task(t2.id, worker_id="w3")
        _, _, integ = board.complete_task(t2.id, worker_id="w3", summary="jump done")
        assert integ is not None
        board.claim_task(integ.id, worker_id="w1")
        board.finalize(worker_id="w1", summary="all verified")
        integ_id = integ.id

    # 2. PF Store with publications, dead-end (with & without note), and passive notice deliveries.
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "solve.py").write_text("def step():\n    return 1\n", encoding="utf-8")
    store_db = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
    store = Store.initialize(store_db, seed, origin="metrics-test")
    store.dispatch("w1", worker_id="w1")
    store.dispatch("w2", worker_id="w2")
    with store.transaction():
        store.db.execute(
            "INSERT INTO publications(session, reason, created_at) VALUES('w1', 'pub1', '2026-12-03T00:00:01Z')"
        )
        store.db.execute(
            "INSERT INTO publications(session, reason, created_at) VALUES('w2', 'pub2', '2026-12-03T00:00:02Z')"
        )
        store.db.execute(
            """
            INSERT INTO pf_dead_ends(dead_end_id, session_id, base_pub, target_paths, touched_symbols,
                                     last_failed_act_id, last_exit_code, diff_blob_sha256, note, created_at)
            VALUES('d1', 'w1', 1, '["solve.py"]', '["step"]', NULL, 1, NULL, 'Euler diverged', '2026-12-03T00:00:03Z')
            """
        )
        store.db.execute(
            """
            INSERT INTO pf_dead_ends(dead_end_id, session_id, base_pub, target_paths, touched_symbols,
                                     last_failed_act_id, last_exit_code, diff_blob_sha256, note, created_at)
            VALUES('d2', 'w2', 1, '["solve.py"]', '[]', NULL, 0, NULL, '', '2026-12-03T00:00:04Z')
            """
        )
        store.db.execute(
            "INSERT INTO pf_notice_deliveries(session, kind, target_key, delivered_at) VALUES('w2', ?, 'k1', '2026-12-03T00:00:05Z')",
            (str(PassiveNoticeKind.DEAD_END),),
        )
        store.db.execute(
            "INSERT INTO pf_notice_deliveries(session, kind, target_key, delivered_at) VALUES('w2', ?, 'k2', '2026-12-03T00:00:06Z')",
            (str(PassiveNoticeKind.IN_FLIGHT),),
        )
    store.close()

    # 3. Worker w1 session.sqlite3: attempts (turn + compaction + failed waste), receipts (conflict, stale, pf_context, post-compaction reread/repeat).
    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    with archive(w1_dir) as db, db:
        a1, _ = start_attempt(db, "L1", '{"messages":[]}', {"provider": "mock"}, purpose="turn")
        finish_attempt(
            db,
            a1,
            1.2,
            "ok",
            {"usage": {"prompt_tokens": 1000, "completion_tokens": 200, "cached_tokens": 300}},
        )
        a_fail, _ = start_attempt(db, "L1b", '{"messages":[]}', {"provider": "mock"}, purpose="turn")
        finish_attempt(
            db,
            a_fail,
            0.5,
            "transient",
            {"usage": {"prompt_tokens": 400, "completion_tokens": 50}},
            error="502",
        )
        # Pre-compaction reads, commands, passive notice + reactive `pf show d1`, conflict + resolution.
        _insert_receipt(db, "L1", "c1", "read_file", {"path": "solve.py"}, {"content": "x", "pf_context": "! dead-end d1 [w1] solve.py: Euler diverged"})
        _insert_receipt(db, "L1", "c2", "bash", {"command": "pf show d1"}, {"exit_code": 0, "output": "DIFF:"})
        _insert_receipt(db, "L1", "c3", "bash", {"command": "python3 solve.py"}, {"exit_code": 0, "output": "ok"})
        _insert_receipt(db, "L1", "c4", "bash", {"command": "pf publish solve.py -m 'x'"}, {"exit_code": 1, "output": "CONFLICT (text): solve.py"})
        _insert_receipt(db, "L1", "c5", "bash", {"command": "pf publish solve.py -m 'resolved'"}, {"exit_code": 0, "output": "published: #2"})

        # Compaction attempt (Tier 2).
        ac, _ = start_attempt(db, "LC1", '{"messages":[]}', {"provider": "mock"}, purpose="compaction")
        finish_attempt(
            db,
            ac,
            0.8,
            "ok",
            {"usage": {"prompt_tokens": 500, "completion_tokens": 100}},
        )
        a2, _ = start_attempt(db, "L2", '{"messages":[]}', {"provider": "mock"}, purpose="turn")
        finish_attempt(
            db,
            a2,
            0.9,
            "ok",
            {"usage": {"prompt_tokens": 600, "completion_tokens": 150}},
        )
        # Post-compaction reread of `solve.py`, repeated `python3 solve.py`, plus [INTEGRATION] stale detection & rerun!
        _insert_receipt(db, "L2", "c6", "read_file", {"path": "solve.py"}, {"content": "x"})
        _insert_receipt(db, "L2", "c7", "bash", {"command": f"board claim {integ_id}"}, {"exit_code": 0, "output": "claimed"})
        _insert_receipt(db, "L2", "c8", "bash", {"command": "pf status"}, {"exit_code": 0, "output": "STALE ARTIFACTS (1):\n  results/walk.npz@v1"})
        _insert_receipt(db, "L2", "c9", "bash", {"command": "python3 solve.py"}, {"exit_code": 0, "output": "ok"})
        _insert_receipt(db, "L2", "c10", "bash", {"command": "pf sync"}, {"exit_code": 0, "output": "synced"})
        _insert_receipt(db, "L2", "c11", "bash", {"command": "board finalize -m 'done'"}, {"exit_code": 0, "output": "finalized"})

        event(db, "compaction_tier1", {"folded_count": 2})
        save(db, {"turns": 2, "compaction_tier1_count": 3, "compaction_tier2_count": 1})

    run_state = RunState(
        run_id="TB4-R1-3.3-PF-001",
        task_slug="biped-contact-dynamics",
        arm=Arm.PF,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=3,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="8523e0c",
        warnings=(IntegrityWarning(code="git_commit_drift", message="drift test", expected="aaaaaaa", actual="8523e0c"),),
    )
    (run_dir / RUN_STATE_FILENAME).write_text(run_state.to_json(), encoding="utf-8")

    ver = VerificationResult(
        exit_code=0,
        reward=1.0,
        verified=True,
        ctrf_passed=6,
        ctrf_failed=0,
        ctrf_skipped=0,
        ctrf_total=6,
        reward_details={"walk": 1.0, "jump": 1.0},
    )
    summary, out_path = write_summary_metrics(run_dir, run_state=run_state, verification=ver, wall_clock_ms=12345)
    assert out_path.is_file()

    # Round-trip parse via contracts.SummaryMetrics.from_json.
    loaded = SummaryMetrics.from_json(out_path.read_text(encoding="utf-8"))
    assert loaded.outcome.reward == 1.0
    assert loaded.outcome.ctrf_passed == 6
    assert loaded.outcome.cap_reached is False

    assert loaded.cost_timing.retained_input_tokens == 1600
    assert loaded.cost_timing.retained_output_tokens == 350
    assert loaded.cost_timing.retained_cached_tokens == 300
    assert loaded.cost_timing.compaction_tokens == 600
    assert loaded.cost_timing.waste_tokens == 450
    assert loaded.cost_timing.total_tokens == 3000
    assert loaded.cost_timing.wall_clock_ms == 12345
    assert loaded.cost_timing.avg_task_duration_ms is not None

    assert loaded.collaboration.board_posts == 2
    assert loaded.collaboration.board_claims == 4
    assert loaded.collaboration.board_dones == 2
    assert loaded.collaboration.board_releases == 1
    assert loaded.collaboration.board_notes == 1
    assert loaded.collaboration.trunk_publishes == 2
    assert loaded.collaboration.trunk_syncs == 1
    assert loaded.collaboration.merge_conflicts == 1
    assert loaded.collaboration.conflict_resolution_turns == 1

    assert loaded.artifact_freshness.repeated_builds_or_sims == 1
    assert loaded.artifact_freshness.stale_artifacts_notices == 1
    assert loaded.artifact_freshness.stale_triggered_reruns == 1
    assert loaded.artifact_freshness.integration_stale_detections == 1

    assert loaded.negative_exp_compaction.discard_total == 2
    assert loaded.negative_exp_compaction.discard_with_note == 1
    assert loaded.negative_exp_compaction.passive_notices_by_kind[str(PassiveNoticeKind.DEAD_END)] == 1
    assert loaded.negative_exp_compaction.passive_notices_by_kind[str(PassiveNoticeKind.IN_FLIGHT)] == 1
    assert loaded.negative_exp_compaction.passive_causal_hits_within_3_turns == 1
    assert loaded.negative_exp_compaction.passive_causal_hit_rate == 0.5
    assert loaded.negative_exp_compaction.compaction_tier1_count == 3
    assert loaded.negative_exp_compaction.compaction_tier2_count == 1
    assert loaded.negative_exp_compaction.post_compaction_rereads == 1
    assert loaded.negative_exp_compaction.post_compaction_repeats == 1
    assert len(loaded.integrity_warnings) == 1


def test_metrics_aggregates_git_arm_events(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-git"
    (run_dir / GIT_STATE_DIRNAME).mkdir(parents=True)
    events = [
        {"ts": "2026-12-03T00:00:01Z", "worker_id": "w1", "subcommand": "push", "exit_code": 0, "conflict_detected": False},
        {"ts": "2026-12-03T00:00:02Z", "worker_id": "w2", "subcommand": "pull", "exit_code": 1, "conflict_detected": True},
        {"ts": "2026-12-03T00:00:03Z", "worker_id": "w2", "subcommand": "push", "exit_code": 0, "conflict_detected": False},
    ]
    (run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME).write_text(
        "\n".join(json.dumps(e) for e in events) + "\n",
        encoding="utf-8",
    )
    run_state = RunState(
        run_id="TB4-R1-3.3-Git-001",
        task_slug="wal-recovery-ordering",
        arm=Arm.GIT,
        mode=RunMode.TRACK_A,
        status=RunStatus.CAP_REACHED,
        pause_reason=PauseReason.WALL_TIMEOUT,
        workers_count=3,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="8523e0c",
    )
    (run_dir / RUN_STATE_FILENAME).write_text(run_state.to_json(), encoding="utf-8")

    summary = collect_summary_metrics(run_dir)
    assert summary.outcome.cap_reached is True
    assert summary.collaboration.trunk_syncs == 1
    assert summary.collaboration.trunk_publishes == 2
    assert summary.collaboration.merge_conflicts == 1
    assert summary.negative_exp_compaction.discard_total == 0


def test_view_freeze_all_flushes_active_cpr_command_window_and_merges_result(tmp_path: Path) -> None:
    """Verify `pf publish`/`pf discard` chained inside a bash CPR window sees writes before `end_command`."""
    from pf_core.view import View

    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "a.txt").write_text("seed\n", encoding="utf-8")
    db_path = tmp_path / "pf-state" / STORE_DB_FILENAME
    store = Store.initialize(db_path, seed, origin="cpr-mid-flush")
    store.dispatch("w1", worker_id="w1")
    try:
        view = View(store, "w1")
        cid = view.begin_command("cmd-chain-1")
        fh = view.create("/out.txt", 0o100644, 100)
        view.write(fh, b"hello mid-cmd\n", 0, 100)
        view.release(fh, 100)
        # Before freeze_all, draft is buffered inside the active CPR command window.
        view.freeze_all()
        # Immediately visible in Store drafts while the command window remains open!
        draft_paths = {d["path"] for d in store.drafts("w1")}
        assert "out.txt" in draft_paths
        # Additional write after mid-command freeze also merges cleanly on end_command!
        fh2 = view.create("/out2.txt", 0o100644, 100)
        view.write(fh2, b"second part\n", 0, 100)
        view.release(fh2, 100)
        res = view.end_command(cid)
        assert "out.txt" in res.created_versions
        assert "out2.txt" in res.created_versions
    finally:
        store.close()
