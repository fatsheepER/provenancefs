"""Unit tests for `pf_runner.cli`, `pf_runner.metrics`, runtime symmetry, and Operator Sovereignty checks."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pf_core.contracts import PF_SHARED_DIR, PF_TRACE_DIR, STORE_DB_FILENAME, PassiveNoticeKind
from pf_core.store import Store
from pf_plugins.harbor.docker import ExecResult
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
    GitRpcServer,
    GitRuntime,
    GitWorkerHandle,
    _chown_container_paths_best_effort,
    _find_foreign_owned_relpaths,
    _rewrite_push_main_refspec,
    _run_host_git,
    build_git_workspace_prompt,
)
from pf_runner.host_archive import archive, encode, event, finish_attempt, save, start_attempt
from pf_runner.metrics import collect_step_accounting, collect_summary_metrics, write_summary_metrics
from pf_runner.pf_runtime import PFRuntime, PFWorkerHandle, build_pf_workspace_prompt
from pf_runner.run_lock import ChainStateStore, capture_step_watermarks


def test_workspace_prompts_are_symmetric_in_length_and_structure() -> None:
    git_p = build_git_workspace_prompt()
    pf_p = build_pf_workspace_prompt()
    assert "board note" in git_p
    assert "board note" in pf_p
    assert "[INTEGRATION]" in git_p
    assert "[INTEGRATION]" in pf_p
    assert "pf publish" not in git_p
    assert "git push" not in pf_p
    assert "pf log [path[@vN]]" in pf_p or "pf log <path>[@vN]" in pf_p
    assert "pf show <path@vN|dN|aN>" in pf_p
    # Keep prompt length balanced within the strict TB4-R2 < 60 char symmetric margin.
    assert abs(len(git_p) - len(pf_p)) < 60


def test_run_host_git_forces_c_locale_despite_chinese_host_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANG", "zh_CN.UTF-8")
    monkeypatch.setenv("LC_ALL", "zh_CN.UTF-8")
    monkeypatch.setenv("LANGUAGE", "zh_CN:zh")

    _run_host_git(["init", "--initial-branch=main"], cwd=tmp_path)
    proc = _run_host_git(["status"], cwd=tmp_path)
    assert "On branch main" in proc.stdout
    assert "位于分支" not in proc.stdout

    captured_env: dict[str, str] = {}

    def _fake_run(*args: Any, **kwargs: Any) -> Any:
        captured_env.update(kwargs["env"])
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("pf_runner.git_runtime.subprocess.run", _fake_run)
    _run_host_git(["status"], cwd=tmp_path)
    assert captured_env["LC_ALL"] == "C"
    assert captured_env["LANG"] == "C"
    assert captured_env["LANGUAGE"] == "C"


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
        if store.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pf_sync_events'"
        ).fetchone():
            store.db.execute(
                """
                INSERT INTO pf_sync_events(session_id, from_basis, to_basis, pulled_count, merged_count, conflict_count, state, created_at)
                VALUES('w1', 1, 2, 1, 0, 0, 'synced', '2026-12-03T00:00:07Z')
                """
            )
        if store.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pf_stale_notice_events'"
        ).fetchone():
            store.db.execute(
                """
                INSERT INTO pf_stale_notice_events(session_id, cmd, attempt_id, stale_artifacts_count, stale_tests_count, created_at)
                VALUES('w1', 'status', 'a1', 1, 0, 1764720008.0)
                """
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
        _insert_receipt(
            db,
            "L2",
            "c8",
            "bash",
            {"command": "pf status"},
            {"exit_code": 0, "output": "STALE ARTIFACTS (1):\n  results/walk.npz@v1 (from solve.py@v1, now @v2)"},
        )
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

    assert loaded.artifact_freshness.stale_artifacts_notices == 1
    assert loaded.artifact_freshness.stale_commands_notices == 0
    assert loaded.artifact_freshness.stale_tests_notices == 0

    assert loaded.negative_exp_compaction.discard_total == 2
    assert loaded.negative_exp_compaction.discard_with_note == 1
    assert loaded.negative_exp_compaction.passive_notices_by_kind[str(PassiveNoticeKind.DEAD_END)] == 1
    assert loaded.negative_exp_compaction.passive_notices_by_kind[str(PassiveNoticeKind.IN_FLIGHT)] == 1
    assert loaded.negative_exp_compaction.compaction_tier1_count == 3
    assert loaded.negative_exp_compaction.compaction_tier2_count == 1
    assert len(loaded.integrity_warnings) == 2
    assert {w.code for w in loaded.integrity_warnings} == {"git_commit_drift", "compaction_tier1_count_drift"}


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


def test_metrics_git_conflicts_detects_english_localized_and_events_fallback(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-git-conflicts"
    (run_dir / GIT_STATE_DIRNAME).mkdir(parents=True)

    # w1: localized Chinese git pull conflict + intermediate `git status` showing 未合并的路径 + resolve commit.
    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    with archive(w1_dir) as db, db:
        _insert_receipt(db, "L1", "c0", "bash", {"command": "board note '讨论冲突策略'"}, {"exit_code": 0, "output": "冲突"})
        _insert_receipt(
            db,
            "L1",
            "c1",
            "bash",
            {"command": "git pull"},
            {"exit_code": 1, "output": "自动合并 a.py\n冲突（内容）：合并冲突于 a.py\n自动合并失败，修正冲突然后提交修正的结果。"},
        )
        _insert_receipt(
            db,
            "L1",
            "c2",
            "bash",
            {"command": "git status"},
            {"exit_code": 0, "output": "未合并的路径：\n  双方修改： a.py"},
        )
        _insert_receipt(db, "L1", "c3", "edit_file", {"path": "a.py"}, {"ok": True})
        _insert_receipt(db, "L1", "c4", "bash", {"command": "git add a.py && git commit -m 'resolve'"}, {"exit_code": 0, "output": "[worker/w1]"})

    # w2: English conflict detected via Unmerged paths / CONFLICT + resolve commit.
    w2_dir = run_dir / WORKERS_DIRNAME / "w2"
    with archive(w2_dir) as db, db:
        _insert_receipt(
            db,
            "L1",
            "c1",
            "bash",
            {"command": "git merge origin/main"},
            {"exit_code": 1, "output": "CONFLICT (content): Merge conflict in b.py\nAutomatic merge failed"},
        )
        _insert_receipt(db, "L1", "c2", "bash", {"command": "git commit -m 'fix b.py'"}, {"exit_code": 0, "output": "ok"})

    # w3: Unrecognized locale/truncated stdout, backed by `git-state/events.jsonl` conflict_detected=true.
    w3_dir = run_dir / WORKERS_DIRNAME / "w3"
    with archive(w3_dir) as db, db:
        _insert_receipt(db, "L1", "c1", "bash", {"command": "git pull"}, {"exit_code": 1, "output": "fatal: truncated"})
        _insert_receipt(db, "L1", "c2", "edit_file", {"path": "c.py"}, {"ok": True})
        _insert_receipt(db, "L1", "c3", "bash", {"command": "git commit -m 'resolve c.py'"}, {"exit_code": 0, "output": "ok"})

    events = [
        {"ts": "2026-12-03T00:00:01Z", "worker_id": "w1", "subcommand": "pull", "exit_code": 1, "conflict_detected": True},
        {"ts": "2026-12-03T00:00:02Z", "worker_id": "w2", "subcommand": "merge", "exit_code": 1, "conflict_detected": True},
        {"ts": "2026-12-03T00:00:03Z", "worker_id": "w3", "subcommand": "pull", "exit_code": 1, "conflict_detected": True},
    ]
    (run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME).write_text(
        "\n".join(json.dumps(e) for e in events) + "\n",
        encoding="utf-8",
    )

    run_state = RunState(
        run_id="TB4-R1-4.1-Git-002",
        task_slug="wal-recovery-ordering",
        arm=Arm.GIT,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=3,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="1d0a21e",
    )
    (run_dir / RUN_STATE_FILENAME).write_text(run_state.to_json(), encoding="utf-8")

    summary = collect_summary_metrics(run_dir)
    assert summary.collaboration.merge_conflicts == 3


def test_chown_container_paths_best_effort_and_teardown_hooks(tmp_path: Path) -> None:
    ctr = MagicMock()
    ctr.exec.return_value = ExecResult(exit_code=0, stdout="", stderr="", duration_ms=5)

    # Runs chown -Rh <uid>:<gid> when container runs as root and host uid != 0.
    ok = _chown_container_paths_best_effort(
        ctr,
        ("/app", "/", PF_TRACE_DIR),
        runs_as_root=True,
        host_uid=1000,
        host_gid=1000,
        timeout_sec=3.0,
    )
    assert ok is True
    ctr.exec.assert_called_once_with(
        ["chown", "-Rh", "1000:1000", "/app", PF_TRACE_DIR],
        user="0:0",
        timeout_sec=3.0,
    )

    # Skips when container does not run as root or host uid is 0.
    ctr.reset_mock()
    assert _chown_container_paths_best_effort(ctr, ("/app",), runs_as_root=False, host_uid=1000, host_gid=1000) is False
    assert _chown_container_paths_best_effort(ctr, ("/app",), runs_as_root=True, host_uid=0, host_gid=0) is False
    ctr.exec.assert_not_called()

    # Suppresses exceptions without raising so teardown never blocks.
    ctr.exec.side_effect = RuntimeError("container stopped")
    assert _chown_container_paths_best_effort(ctr, ("/app",), runs_as_root=True, host_uid=1000, host_gid=1000) is False

    # Verify GitRuntime.stop_worker runs chown BEFORE container.remove(force=True).
    call_order: list[str] = []
    git_ctr = MagicMock()
    git_ctr.exec.side_effect = lambda cmd, **kw: (
        call_order.append(f"exec:{' '.join(cmd)}"),
        ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1),
    )[1]
    git_ctr.remove.side_effect = lambda **kw: call_order.append("remove")

    git_rt = GitRuntime.__new__(GitRuntime)
    git_rt._lock = MagicMock()
    git_rt._lock.__enter__.return_value = None
    git_rt._lock.__exit__.return_value = None
    git_rt._rpc_server = None
    git_rt.spec = MagicMock(workdir="/app")
    git_rt._workers = {
        "w1": GitWorkerHandle(
            worker_id="w1",
            session_id="w1",
            worktree_dir=tmp_path,
            container=git_ctr,
            container_name="c-git",
            workspace=MagicMock(),
            compaction_snapshot=lambda: "",
            runs_as_root=True,
        )
    }
    git_rt.stop_worker("w1")
    assert len(call_order) == 2
    assert call_order[0].startswith("exec:chown -Rh ") and call_order[0].endswith(" /app")
    assert call_order[1] == "remove"

    # Verify PFRuntime.stop_worker runs chown on writable shared storage only BEFORE container.remove(force=True) and mounted.stop().
    pf_order: list[str] = []
    pf_ctr = MagicMock()
    pf_ctr.exec.side_effect = lambda cmd, **kw: (
        pf_order.append(f"exec:{' '.join(cmd)}"),
        ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1),
    )[1]
    pf_ctr.remove.side_effect = lambda **kw: pf_order.append("remove")
    mounted = MagicMock()
    mounted.stop.side_effect = lambda: pf_order.append("unmount")

    pf_rt = PFRuntime.__new__(PFRuntime)
    pf_rt._lock = MagicMock()
    pf_rt._lock.__enter__.return_value = None
    pf_rt._lock.__exit__.return_value = None
    pf_rt._rpc_server = None
    pf_rt._workers = {
        "w1": PFWorkerHandle(
            worker_id="w1",
            session_id="w1",
            mountpoint=tmp_path,
            mounted=mounted,
            container=pf_ctr,
            container_name="c-pf",
            workspace=MagicMock(),
            compaction_snapshot=lambda: "",
            tool_store=MagicMock(),
            rpc_store=MagicMock(),
            rpc_runner=MagicMock(),
            runs_as_root=True,
        )
    }
    pf_rt.stop_worker("w1")
    assert len(pf_order) == 3
    assert pf_order[0].startswith("exec:chown -Rh ") and pf_order[0].endswith(f" {PF_SHARED_DIR}")
    assert PF_TRACE_DIR not in pf_order[0]
    assert pf_order[1] == "remove"
    assert pf_order[2] == "unmount"


def test_git_rpc_reclaims_foreign_owned_paths_before_worktree_git_cmd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pf_core.contracts import RpcRequestFrame

    wt = tmp_path / "wt"
    (wt / ".git").mkdir(parents=True)
    (wt / "results").mkdir()
    (wt / "results" / "walk.npz").write_bytes(b"npz")

    # Using a different host_uid simulates root-created entries while skipping `.git`.
    foreign = _find_foreign_owned_relpaths(wt, host_uid=999999)
    assert foreign == ["results"]

    reclaimed_batches: list[tuple[str, ...]] = []
    srv = GitRpcServer(
        tmp_path / "git.sock",
        container_workdir="/app",
        events_log_path=tmp_path / "events.jsonl",
    )
    srv.register_worker(
        "w1",
        wt,
        reclaim_ownership=lambda paths: (reclaimed_batches.append(tuple(paths)), True)[1],
    )
    monkeypatch.setattr("pf_runner.git_runtime._find_foreign_owned_relpaths", lambda root, uid: ["results"])
    monkeypatch.setattr(
        "pf_runner.git_runtime._run_host_git",
        lambda argv, **kw: MagicMock(returncode=0, stdout="Already up to date.\n", stderr=""),
    )

    resp = srv._execute_git(RpcRequestFrame(argv=("pull", "--no-edit"), cwd="/app", worker_id="w1"))
    assert resp.exit_code == 0
    assert reclaimed_batches == [("/app/results",)]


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


def test_pf_step_watermarks_partition_discards_across_resume(tmp_path: Path) -> None:
    from pf_core.dead_ends import discard
    from pf_core.view import View

    seed = tmp_path / "seed"
    seed.mkdir()
    chain = ChainStateStore(tmp_path, total_steps=2, selected_steps=2)
    with Store.initialize(tmp_path / PF_STATE_DIRNAME / STORE_DB_FILENAME, seed) as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        start = chain.ensure_watermarks_start(1, step_name="first", arm=Arm.PF)
        assert start["pf_dead_ends_max_id"] == 0
        assert "pf_notice_deliveries_max_id" not in start
        for number in range(1, 12):
            fh = view.create("/draft.txt", 0o100644, 100)
            view.write(fh, b"draft", 0, 100)
            view.release(fh, 100)
            result = discard(store, "w1", note="lesson" if number in (9, 10) else "", boundary=view)
            assert result.record and result.record.dead_end_id == f"d{number}"
            if number in (1, 10):
                assert capture_step_watermarks(tmp_path, arm=Arm.PF)["pf_dead_ends_max_id"] == number
            if number == 9:
                store.db.execute(
                    "INSERT INTO pf_notice_deliveries(session, kind, target_key, delivered_at) "
                    "VALUES ('w1', 'dead_end', 'd9', 'now')"
                )
                # Crash after discards, before the end watermark reaches chain_state.json.
                chain = ChainStateStore(tmp_path, total_steps=2, selected_steps=2, resume=True)
                assert chain.ensure_watermarks_start(1, step_name="first", arm=Arm.PF) == start
                end = chain.record_watermarks_end(1, step_name="first", arm=Arm.PF)
                assert end["pf_dead_ends_max_id"] == 9
                assert "pf_notice_deliveries_max_id" not in end
                assert chain.ensure_watermarks_start(2, step_name="second", arm=Arm.PF) == end

    chain = ChainStateStore(tmp_path, total_steps=2, selected_steps=2, resume=True)
    assert chain.record_watermarks_end(1, step_name="first", arm=Arm.PF) == end
    assert chain.record_watermarks_end(2, step_name="second", arm=Arm.PF)["pf_dead_ends_max_id"] == 11
    for index, count in ((1, 9), (2, 2)):
        step = chain.get_step(index)
        metrics = collect_step_accounting(
            tmp_path, arm=Arm.PF, workers_count=1, expected_worker_ids=["w1"],
            step_index=index, step_name=step["step_name"],
            watermarks_start=step["watermarks_start"], watermarks_end=step["watermarks_end"],
        )["collaboration"]
        assert (metrics["discard_total"], metrics["discard_with_note"]) == (count, 1)
