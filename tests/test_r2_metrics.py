"""Unit and frozen-run verification tests for R2/R3 deterministic factual metrics.

Covers:
1. Ground-truth Git `trunk_publishes` (Contract A `effective_publish`/`trunk_head_changed` + legacy argv parsing).
2. Deterministic SQLite-only `board_dones` and `avg_task_duration_ms` (excluding `status = 'cancelled'`
   without any English text regex heuristics).
3. Read-only verification against frozen `TB4-R1-4.1-{Git,PF}-{004,005}` runs when present, including
   backward-compatible deserialization of legacy `summary.json`.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    RUN_STATE_FILENAME,
    SUMMARY_FILENAME,
    Arm,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
)
from pf_runner.git_runtime import GIT_EVENTS_FILENAME, GIT_STATE_DIRNAME
from pf_runner.metrics import _is_legacy_trunk_push, collect_summary_metrics

_FROZEN_GIT_004 = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-Git-004")
_FROZEN_PF_004 = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-004")
_FROZEN_GIT_005 = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-Git-005")
_FROZEN_PF_005 = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-005")


def _write_run_state(run_dir: Path, *, arm: Arm, run_id: str) -> RunState:
    rs = RunState(
        run_id=run_id,
        task_slug="biped-contact-dynamics",
        arm=arm,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=3,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="3990ed1",
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / RUN_STATE_FILENAME).write_text(rs.to_json(), encoding="utf-8")
    return rs


def _create_board_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE tasks (
            id TEXT PRIMARY KEY,
            seq INTEGER NOT NULL,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            claimed_by TEXT,
            created_by TEXT NOT NULL DEFAULT 'host',
            result TEXT NOT NULL DEFAULT '',
            is_integration INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            completed_at TEXT
        );
        CREATE TABLE events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            worker_id TEXT NOT NULL,
            action TEXT NOT NULL,
            task_id TEXT,
            detail TEXT NOT NULL DEFAULT ''
        );
        """
    )
    return conn


# ---------------------------------------------------------------------------
# 1. Git `trunk_publishes` (Contract A + legacy argv parsing)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        # Counted trunk pushes
        (["push"], True),
        (["push", "-q"], True),
        (["push", "origin"], True),
        (["push", "-u", "origin"], True),
        (["push", "origin", "main"], True),
        (["push", "origin", "refs/heads/main"], True),
        (["push", "-q", "origin", "HEAD:main"], True),
        (["push", "origin", "+HEAD:refs/heads/main"], True),
        (["push", "origin", "worker/w1:main"], True),
        (["-C", "/app", "push", "-q", "origin", "HEAD:main"], True),
        (["-c", "push.default=upstream", "push", "origin"], True),
        (["push", "--repo=origin", "HEAD:main"], True),
        (["push", "--repo", "origin"], True),
        (["push", "-o", "delete", "origin", "HEAD:main"], True),
        (["push", "-odry", "origin", "HEAD:main"], True),
        (["push", "origin", "--", "HEAD:main"], True),
        (["push", "origin", "worker/w1", "HEAD:main"], True),
        (["push", "--follow-tags", "origin", "HEAD:main"], True),
        # Excluded non-trunk / non-publish pushes
        (["push", "-q", "origin", "HEAD"], False),
        (["push", "origin", "worker/w2"], False),
        (["push", "origin", "HEAD:worker/w2"], False),
        (["push", "origin", "HEAD:foo"], False),
        (["push", "origin", "--delete", "main"], False),
        (["push", "-d", "origin", "main"], False),
        (["push", "-qd", "origin", "main"], False),
        (["push", "origin", ":main"], False),
        (["push", "origin", "+:refs/heads/main"], False),
        (["push", "origin", "--tags"], False),
        (["push", "--dry-run", "origin", "HEAD:main"], False),
        (["push", "-n", "origin", "main"], False),
        (["push", "-qn", "origin", "main"], False),
        (["push", "--all", "origin"], False),
        (["push", "--branches", "origin"], False),
        (["push", "--mirror", "origin"], False),
        (["push", "--help"], False),
        (["push", "-h"], False),
        (["push", "--repo=origin", "HEAD"], False),
        (["push", "origin", "HEAD:refs/tags/v1"], False),
    ],
)
def test_legacy_trunk_push_argv_parsing(argv: list[str], expected: bool) -> None:
    ev = {"subcommand": "push", "exit_code": 0, "argv": argv}
    assert _is_legacy_trunk_push(ev) is expected


def test_git_trunk_publishes_prefers_contract_a_effective_publish_and_filters_legacy(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-git-contract-a"
    (run_dir / GIT_STATE_DIRNAME).mkdir(parents=True)
    events = [
        # Contract A: effective_publish=True counts even when argv is `push -q origin HEAD` (normalized by git-trunk).
        {
            "ts": "2026-12-04T00:00:01Z",
            "worker_id": "w1",
            "subcommand": "push",
            "argv": ["push", "-q", "origin", "HEAD"],
            "exit_code": 0,
            "conflict_detected": False,
            "trunk_head_changed": True,
            "effective_publish": True,
        },
        # Contract A: up-to-date no-op push (`effective_publish=False`) must NOT count despite rc=0 & HEAD:main.
        {
            "ts": "2026-12-04T00:00:02Z",
            "worker_id": "w1",
            "subcommand": "push",
            "argv": ["push", "origin", "HEAD:main"],
            "exit_code": 0,
            "conflict_detected": False,
            "trunk_head_changed": False,
            "effective_publish": False,
        },
        # Contract A: failed push (`effective_publish=False`) must NOT count.
        {
            "ts": "2026-12-04T00:00:03Z",
            "worker_id": "w2",
            "subcommand": "push",
            "argv": ["push", "origin", "HEAD:main"],
            "exit_code": 1,
            "conflict_detected": False,
            "trunk_head_changed": False,
            "effective_publish": False,
        },
        # Legacy push targeting main -> counts (+1).
        {
            "ts": "2026-12-04T00:00:04Z",
            "worker_id": "w2",
            "subcommand": "push",
            "argv": ["push", "-q", "origin", "HEAD:main"],
            "exit_code": 0,
            "conflict_detected": False,
        },
        # Legacy push targeting non-main branch (`HEAD` -> `origin/worker/w2`) -> excluded!
        {
            "ts": "2026-12-04T00:00:05Z",
            "worker_id": "w2",
            "subcommand": "push",
            "argv": ["push", "-q", "origin", "HEAD"],
            "exit_code": 0,
            "conflict_detected": False,
        },
        # Legacy delete push -> excluded!
        {
            "ts": "2026-12-04T00:00:06Z",
            "worker_id": "w3",
            "subcommand": "push",
            "argv": ["push", "origin", "--delete", "worker/w3"],
            "exit_code": 0,
            "conflict_detected": False,
        },
    ]
    (run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME).write_text(
        "\n".join(json.dumps(e) for e in events) + "\n",
        encoding="utf-8",
    )
    _write_run_state(run_dir, arm=Arm.GIT, run_id="TB4-R1-4.1-Git-101")
    summary = collect_summary_metrics(run_dir)
    assert summary.collaboration.trunk_publishes == 2


# ---------------------------------------------------------------------------
# 2. Board `cancelled` exclusion (deterministic SQLite status only)
# ---------------------------------------------------------------------------


def test_board_metrics_excludes_cancelled_tasks_deterministically(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-board-contract-b"
    _write_run_state(run_dir, arm=Arm.PF, run_id="TB4-R1-4.1-PF-103")

    conn = _create_board_db(run_dir / BOARD_DB_FILENAME)
    with conn:
        # t1: completed task (duration = 120_000 ms).
        conn.execute(
            "INSERT INTO tasks VALUES(?, ?, ?, '', 'done', 'w1', 'w1', ?, 0, ?, ?, ?)",
            (
                "t1",
                1,
                "Fix duplicate timestamp bug",
                "fixed duplicate bug in parser; all unit tests pass",
                "2026-12-04T04:00:00Z",
                "2026-12-04T04:02:10Z",
                "2026-12-04T04:02:10Z",
            ),
        )
        conn.execute(
            "INSERT INTO events(ts, worker_id, action, task_id, detail) VALUES(?, 'w1', 'post', 't1', '{}')",
            ("2026-12-04T04:00:00Z",),
        )
        conn.execute(
            "INSERT INTO events(ts, worker_id, action, task_id, detail) VALUES(?, 'w1', 'claim', 't1', '{}')",
            ("2026-12-04T04:00:10Z",),
        )
        conn.execute(
            "INSERT INTO events(ts, worker_id, action, task_id, detail) VALUES(?, 'w1', 'done', 't1', ?)",
            ("2026-12-04T04:02:10Z", json.dumps({"summary": "fixed duplicate bug in parser; all unit tests pass"})),
        )

        # t2: Contract B cancelled task (with completed_at set and cancel event) -> strictly excluded!
        conn.execute(
            "INSERT INTO tasks VALUES(?, ?, ?, '', 'cancelled', NULL, 'w2', 'duplicate of t1', 0, ?, ?, ?)",
            (
                "t2",
                2,
                "Duplicate parser fix",
                "2026-12-04T04:00:05Z",
                "2026-12-04T04:00:06Z",
                "2026-12-04T04:00:06Z",
            ),
        )
        conn.execute(
            "INSERT INTO events(ts, worker_id, action, task_id, detail) VALUES(?, 'w2', 'post', 't2', '{}')",
            ("2026-12-04T04:00:05Z",),
        )
        conn.execute(
            "INSERT INTO events(ts, worker_id, action, task_id, detail) VALUES(?, 'w2', 'cancel', 't2', ?)",
            ("2026-12-04T04:00:06Z", json.dumps({"reason": "duplicate of t1"})),
        )

        # t3: Contract B task that had a historical `done` event then became `cancelled` -> excluded from board_dones too!
        conn.execute(
            "INSERT INTO tasks VALUES(?, ?, ?, '', 'cancelled', NULL, 'w2', 'withdrawn', 0, ?, ?, ?)",
            (
                "t3",
                3,
                "Later cancelled task",
                "2026-12-04T04:00:20Z",
                "2026-12-04T04:00:25Z",
                "2026-12-04T04:00:25Z",
            ),
        )
        conn.execute(
            "INSERT INTO events(ts, worker_id, action, task_id, detail) VALUES(?, 'w2', 'done', 't3', ?)",
            ("2026-12-04T04:00:21Z", json.dumps({"summary": "premature done"})),
        )
        conn.execute(
            "INSERT INTO events(ts, worker_id, action, task_id, detail) VALUES(?, 'w2', 'cancel', 't3', '{}')",
            ("2026-12-04T04:00:25Z",),
        )
    conn.close()

    summary = collect_summary_metrics(run_dir)
    assert summary.collaboration.board_dones == 1
    assert summary.cost_timing.avg_task_duration_ms == 120000.0


def test_board_metrics_returns_none_duration_when_only_cancelled_task_exists(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-board-only-cancelled"
    _write_run_state(run_dir, arm=Arm.PF, run_id="TB4-R1-4.1-PF-104")

    conn = _create_board_db(run_dir / BOARD_DB_FILENAME)
    with conn:
        conn.execute(
            "INSERT INTO tasks VALUES(?, ?, ?, '', 'cancelled', NULL, 'w3', 'duplicate of t2', 0, ?, ?, ?)",
            (
                "t5",
                5,
                "Walk generator",
                "2026-12-04T04:13:32.223085Z",
                "2026-12-04T04:13:40.203196Z",
                "2026-12-04T04:13:40.203196Z",
            ),
        )
        conn.execute(
            "INSERT INTO events(ts, worker_id, action, task_id, detail) VALUES(?, 'w3', 'cancel', 't5', ?)",
            ("2026-12-04T04:13:40.203196Z", json.dumps({"reason": "duplicate of t2"})),
        )
    conn.close()

    summary = collect_summary_metrics(run_dir)
    assert summary.collaboration.board_dones == 0
    assert summary.cost_timing.avg_task_duration_ms is None


# ---------------------------------------------------------------------------
# 3. Read-only verification against frozen TB4-R1-4.1-{004,005} runs
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _FROZEN_GIT_004.is_dir(), reason="Frozen local run TB4-R1-4.1-Git-004 not present")
def test_frozen_tb4_r1_4_1_git_004_metrics() -> None:
    legacy = SummaryMetrics.from_json((_FROZEN_GIT_004 / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert legacy.run_id == "TB4-R1-4.1-Git-004"

    summary = collect_summary_metrics(_FROZEN_GIT_004)
    assert summary.collaboration.trunk_publishes == 1
    assert summary.collaboration.trunk_syncs == 1
    assert summary.collaboration.board_dones == 2
    assert summary.cost_timing.avg_task_duration_ms == 812680.53


@pytest.mark.skipif(not _FROZEN_PF_004.is_dir(), reason="Frozen local run TB4-R1-4.1-PF-004 not present")
def test_frozen_tb4_r1_4_1_pf_004_metrics() -> None:
    legacy = SummaryMetrics.from_json((_FROZEN_PF_004 / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert legacy.run_id == "TB4-R1-4.1-PF-004"

    summary = collect_summary_metrics(_FROZEN_PF_004)
    assert summary.collaboration.trunk_publishes == 1
    assert summary.collaboration.board_dones == 1
    assert summary.cost_timing.avg_task_duration_ms == 1.31
    assert summary.artifact_freshness.stale_commands_notices == 0
    assert summary.artifact_freshness.stale_tests_notices == 0
    assert summary.negative_exp_compaction.passive_notices_by_kind["in_flight"] == 6


@pytest.mark.skipif(not _FROZEN_GIT_005.is_dir(), reason="Frozen local run TB4-R1-4.1-Git-005 not present")
def test_frozen_tb4_r1_4_1_git_005_metrics() -> None:
    legacy = SummaryMetrics.from_json((_FROZEN_GIT_005 / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert legacy.run_id == "TB4-R1-4.1-Git-005"

    summary = collect_summary_metrics(_FROZEN_GIT_005)
    assert summary.collaboration.trunk_syncs == 0
    assert summary.collaboration.trunk_publishes == 0
    assert summary.collaboration.board_dones == 1
    assert summary.cost_timing.avg_task_duration_ms == 757387.8


@pytest.mark.skipif(not _FROZEN_PF_005.is_dir(), reason="Frozen local run TB4-R1-4.1-PF-005 not present")
def test_frozen_tb4_r1_4_1_pf_005_metrics() -> None:
    legacy = SummaryMetrics.from_json((_FROZEN_PF_005 / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert legacy.run_id == "TB4-R1-4.1-PF-005"

    summary = collect_summary_metrics(_FROZEN_PF_005)
    assert summary.collaboration.trunk_syncs == 1
    assert summary.collaboration.trunk_publishes == 1
    assert summary.collaboration.board_dones == 1
    assert summary.cost_timing.avg_task_duration_ms == 264886.51
    assert summary.artifact_freshness.stale_artifacts_notices == 2
    assert summary.artifact_freshness.stale_commands_notices == 0
    assert summary.artifact_freshness.stale_tests_notices == 0
    assert legacy.artifact_freshness.stale_tests_notices == 0
    assert summary.negative_exp_compaction.passive_notices_by_kind["peer_update"] == 1
    assert summary.negative_exp_compaction.passive_notices_by_kind["in_flight"] == 9
