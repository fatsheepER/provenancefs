"""Unit and frozen-run verification tests for R2 metrics & audit accuracy fixes.

Covers:
1. Ground-truth Git `trunk_publishes` (Contract A `effective_publish`/`trunk_head_changed` + legacy argv parsing).
2. True causal `passive_causal_hits_within_3_turns` (structured `pf_context` parsing, reactive commands,
   peer-path reads, and matched-path conflict backoff without empty-`src_path` false positives).
3. Excluding Contract B `cancelled` tasks and legacy duplicate-withdrawal closures from `board_dones`
   and `avg_task_duration_ms` while preserving genuine engineering tasks that mention "duplicate".
4. Read-only verification against frozen `TB4-R1-4.1-Git-004` and `TB4-R1-4.1-PF-004` runs when present.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    RUN_STATE_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    RunMode,
    RunState,
    RunStatus,
)
from pf_runner.git_runtime import GIT_EVENTS_FILENAME, GIT_STATE_DIRNAME
from pf_runner.host_archive import archive, encode
from pf_runner.metrics import (
    _is_duplicate_withdrawal_summary,
    _is_legacy_trunk_push,
    _is_pf_reactive_bash_cmd,
    _parse_pf_context,
    collect_summary_metrics,
)

_FROZEN_GIT_004 = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-Git-004")
_FROZEN_PF_004 = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-004")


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
# 2. Causal `passive_causal_hits_within_3_turns`
# ---------------------------------------------------------------------------


def test_parse_pf_context_extracts_all_notice_kinds_and_paths() -> None:
    ctx = _parse_pf_context(
        "\n".join(
            [
                "! in-flight: w1 creating dev/w1/verify.py (+load, +p95) [unpublished draft]",
                '! peer update: submission/biped_core.py@v2 [w2, pub #2] (+leg_ik) | "fixed sign" (pf diff ...)',
                'note: submission/gen_walk.py@v1 [w1] "keep 200Hz"',
                '! dead-end d2 [w3] submission/gen_run.py (flight) exit=1: "RK4 diverged" (pf show d2)',
                "! dead-end d3: missing path",
            ]
        )
    )
    assert ctx.notice_kinds == {"in_flight", "peer_update", "file_note", "dead_end"}
    assert ctx.all_paths == {
        "dev/w1/verify.py",
        "submission/biped_core.py",
        "submission/gen_walk.py",
        "submission/gen_run.py",
    }
    assert ctx.conflict_paths == {"dev/w1/verify.py", "submission/gen_run.py"}


def test_is_pf_reactive_bash_cmd_covers_pf_and_board_and_ignores_heredocs_and_help() -> None:
    assert _is_pf_reactive_bash_cmd("cd /app && pf status | head -20") is True
    assert _is_pf_reactive_bash_cmd("pf diff solve.py@v1 solve.py@v2") is True
    assert _is_pf_reactive_bash_cmd("pf log") is True
    assert _is_pf_reactive_bash_cmd("pf show d1") is True
    assert _is_pf_reactive_bash_cmd("pf sync") is True
    assert _is_pf_reactive_bash_cmd("pf impact solve.py") is True
    assert _is_pf_reactive_bash_cmd("board list") is True
    assert _is_pf_reactive_bash_cmd("board show t2") is True
    assert _is_pf_reactive_bash_cmd("board note t2 -m 'switching to biped_core'") is True
    assert _is_pf_reactive_bash_cmd("board claim t3") is True
    assert _is_pf_reactive_bash_cmd("board release t2") is True
    assert _is_pf_reactive_bash_cmd("board cancel t5 -m 'duplicate of t2'") is True

    # Help invocations and heredoc prose mentioning pf/board are NOT reactive commands.
    assert _is_pf_reactive_bash_cmd("pf status --help") is False
    assert _is_pf_reactive_bash_cmd("board list -h") is False
    assert (
        _is_pf_reactive_bash_cmd(
            "cat > notes.txt <<'EOF'\nRemember to run pf status and board list later\nEOF"
        )
        is False
    )
    assert _is_pf_reactive_bash_cmd("python3 submission/gen_walk.py") is False


def test_passive_causal_hits_rejects_bash_empty_src_path_and_unrelated_file_writes(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-pf-causal-false-positives"
    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    with archive(w1_dir) as db, db:
        # Case 1 (PF-004 bug): bash receipt with empty src_path gets in-flight on w3lib.py,
        # followed by planned writes to unrelated files gen.py & verify.py -> NOT a causal hit.
        _insert_receipt(
            db,
            "L1",
            "c1",
            "bash",
            {"command": "python3 -c 'print(1)'"},
            {
                "exit_code": 0,
                "output": "1\n",
                "pf_context": "! in-flight: w3 creating submission/w3lib.py (+leg_ik) [unpublished draft]",
            },
        )
        _insert_receipt(db, "L1", "c2", "write_file", {"path": "/app/dev/w1/gen.py", "content": "x"}, {"ok": True})
        _insert_receipt(db, "L1", "c3", "write_file", {"path": "/app/dev/w1/verify.py", "content": "y"}, {"ok": True})
        _insert_receipt(db, "L1", "c4", "bash", {"command": "python3 /app/dev/w1/verify.py"}, {"exit_code": 0, "output": "ok"})

        # Case 2: write_file on dev/w1/core.py gets in-flight on a DIFFERENT path (submission/biped_core.py),
        # followed by writing another unrelated file dev/w1/run_gen.py -> NOT a causal hit.
        _insert_receipt(
            db,
            "L2",
            "c5",
            "write_file",
            {"path": "/app/dev/w1/core.py", "content": "a"},
            {
                "ok": True,
                "pf_context": "! in-flight: w2 creating submission/biped_core.py (~leg_ik) [unpublished draft]",
            },
        )
        _insert_receipt(db, "L2", "c6", "write_file", {"path": "/app/dev/w1/run_gen.py", "content": "b"}, {"ok": True})
        _insert_receipt(db, "L2", "c7", "bash", {"command": "python3 /app/dev/w1/run_gen.py"}, {"exit_code": 0, "output": "ok"})
        _insert_receipt(db, "L2", "c8", "bash", {"command": "ls /app"}, {"exit_code": 0, "output": "dev"})

        # Case 3: write_file on solve.py gets in-flight on SAME path solve.py, touches other.py,
        # BUT continues editing solve.py in the 3-receipt window -> NOT a causal backoff!
        _insert_receipt(
            db,
            "L3",
            "c9",
            "write_file",
            {"path": "/app/solve.py", "content": "v1"},
            {"ok": True, "pf_context": "! in-flight: w2 editing solve.py [unpublished draft]"},
        )
        _insert_receipt(db, "L3", "c10", "read_file", {"path": "/app/helper.py"}, {"content": "h"})
        _insert_receipt(db, "L3", "c11", "edit_file", {"path": "/app/solve.py"}, {"ok": True})
        _insert_receipt(db, "L3", "c12", "bash", {"command": "echo done"}, {"exit_code": 0, "output": "done"})

        # Case 4: write_file on solve.py gets peer update (NOT in-flight/dead-end) on solve.py,
        # then moves on to write unrelated other.py without syncing or reading -> NOT a causal hit.
        _insert_receipt(
            db,
            "L4",
            "c13",
            "write_file",
            {"path": "/app/solve.py", "content": "v2"},
            {"ok": True, "pf_context": '! peer update: solve.py@v2 [w2, pub #2] (+step) | "updated"'},
        )
        _insert_receipt(db, "L4", "c14", "write_file", {"path": "/app/other.py", "content": "z"}, {"ok": True})
        _insert_receipt(db, "L4", "c15", "bash", {"command": "echo ok"}, {"exit_code": 0, "output": "ok"})

    _write_run_state(run_dir, arm=Arm.PF, run_id="TB4-R1-4.1-PF-101")
    summary = collect_summary_metrics(run_dir)
    assert summary.negative_exp_compaction.passive_causal_hits_within_3_turns == 0
    assert summary.negative_exp_compaction.passive_causal_hit_rate == 0.0


def test_passive_causal_hits_counts_genuine_signals_a_b_and_c(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-pf-causal-true-positives"
    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    with archive(w1_dir) as db, db:
        # Signal (a): reactive coordination command (`board list` + `pf status`).
        _insert_receipt(
            db,
            "L1",
            "c1",
            "write_file",
            {"path": "/app/verify_submission.py", "content": "x"},
            {
                "ok": True,
                "pf_context": "! in-flight: w1 creating dev/w1/verify.py (+load) [unpublished draft]",
            },
        )
        _insert_receipt(db, "L1", "c2", "bash", {"command": "cd /app && board list && pf status"}, {"exit_code": 0, "output": ""})
        _insert_receipt(db, "L1", "c3", "bash", {"command": "echo pad1"}, {"exit_code": 0, "output": ""})
        _insert_receipt(db, "L1", "c4", "bash", {"command": "echo pad2"}, {"exit_code": 0, "output": ""})

        # Signal (b): explicitly reading a peer path mentioned in `pf_ctx` after a bash receipt.
        _insert_receipt(
            db,
            "L2",
            "c5",
            "bash",
            {"command": "python3 /app/submission/gen_walk.py"},
            {
                "exit_code": 0,
                "output": "ok",
                "pf_context": '! peer update: submission/biped_core.py@v2 [w2, pub #2] (+leg_ik) | "fixed"',
            },
        )
        _insert_receipt(db, "L2", "c6", "read_file", {"path": "/app/submission/biped_core.py"}, {"content": "def leg_ik(): ..."})
        _insert_receipt(db, "L2", "c7", "bash", {"command": "echo pad3"}, {"exit_code": 0, "output": ""})
        _insert_receipt(db, "L2", "c8", "bash", {"command": "echo pad4"}, {"exit_code": 0, "output": ""})

        # Signal (c): matched-path conflict backoff — editing solve.py sees in-flight on solve.py,
        # stops editing solve.py, and switches to helper.py without re-editing solve.py in window.
        _insert_receipt(
            db,
            "L3",
            "c9",
            "edit_file",
            {"path": "/app/solve.py"},
            {"ok": True, "pf_context": "! in-flight: w2 editing solve.py [unpublished draft]"},
        )
        _insert_receipt(db, "L3", "c10", "edit_file", {"path": "/app/helper.py"}, {"ok": True})
        _insert_receipt(db, "L3", "c11", "bash", {"command": "echo pad5"}, {"exit_code": 0, "output": ""})
        _insert_receipt(db, "L3", "c12", "bash", {"command": "echo pad6"}, {"exit_code": 0, "output": ""})

        # Out-of-window reaction (4 receipts later) must NOT count!
        _insert_receipt(
            db,
            "L4",
            "c13",
            "bash",
            {"command": "python3 test.py"},
            {"exit_code": 0, "output": "", "pf_context": 'note: submission/gen_jump.py@v1 [w2] "keep dt"'},
        )
        _insert_receipt(db, "L4", "c14", "bash", {"command": "echo 1"}, {"exit_code": 0, "output": ""})
        _insert_receipt(db, "L4", "c15", "bash", {"command": "echo 2"}, {"exit_code": 0, "output": ""})
        _insert_receipt(db, "L4", "c16", "bash", {"command": "echo 3"}, {"exit_code": 0, "output": ""})
        _insert_receipt(db, "L4", "c17", "read_file", {"path": "/app/submission/gen_jump.py"}, {"content": "dt=0.01"})

    _write_run_state(run_dir, arm=Arm.PF, run_id="TB4-R1-4.1-PF-102")
    summary = collect_summary_metrics(run_dir)
    assert summary.negative_exp_compaction.passive_causal_hits_within_3_turns == 3
    assert summary.negative_exp_compaction.passive_causal_hit_rate == 0.75


# ---------------------------------------------------------------------------
# 3. Board `cancelled` & duplicate-withdrawal exclusion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        # Duplicate / withdrawal closures (True)
        ("duplicate of t2", True),
        ("Duplicate of t1 (already covered by w1)", True),
        ("duplicate", True),
        ("duplicate task", True),
        ("dup of t3", True),
        ("w3: duplicate of t2", True),
        ("superseded by t2", True),
        ("cancelled: duplicate of t2", True),
        ("withdrawn: covered by t1", True),
        ("closing as duplicate of t2", True),
        ("not needed, duplicate of t4", True),
        # Genuine engineering completion summaries (False)
        ("fixed duplicate bug in parser", False),
        ("removed duplicate entries from index and all tests pass", False),
        ("duplicate keys deduplicated in WAL recovery", False),
        ("cancelled pending timers on shutdown", False),
        ("redundant checks removed; pytest green", False),
        ("tools/check_npz.py committed to main: fixed duplicate timestamp check", False),
        ("submission/gen_jump.py complete: all checks pass", False),
        ("ok", False),
        ("", False),
    ],
)
def test_duplicate_withdrawal_summary_classification(summary: str, expected: bool) -> None:
    assert _is_duplicate_withdrawal_summary(summary) is expected


def test_board_metrics_excludes_cancelled_and_duplicate_closed_tasks(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-board-contract-b"
    _write_run_state(run_dir, arm=Arm.PF, run_id="TB4-R1-4.1-PF-103")

    conn = _create_board_db(run_dir / BOARD_DB_FILENAME)
    with conn:
        # t1: genuine completed task whose summary mentions "fixed duplicate bug" (duration = 120_000 ms).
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

        # t4: Legacy duplicate-withdrawal closed via `claim && done -m "duplicate of t1"` (1.3ms) -> excluded!
        conn.execute(
            "INSERT INTO tasks VALUES(?, ?, ?, '', 'done', 'w3', 'w3', 'duplicate of t1', 0, ?, ?, ?)",
            (
                "t4",
                4,
                "Legacy duplicate task",
                "2026-12-04T04:01:00.000000Z",
                "2026-12-04T04:01:05.001300Z",
                "2026-12-04T04:01:05.001300Z",
            ),
        )
        conn.execute(
            "INSERT INTO events(ts, worker_id, action, task_id, detail) VALUES(?, 'w3', 'claim', 't4', '{}')",
            ("2026-12-04T04:01:05.000000Z",),
        )
        conn.execute(
            "INSERT INTO events(ts, worker_id, action, task_id, detail) VALUES(?, 'w3', 'done', 't4', ?)",
            ("2026-12-04T04:01:05.001300Z", json.dumps({"summary": "duplicate of t1"})),
        )
    conn.close()

    summary = collect_summary_metrics(run_dir)
    assert summary.collaboration.board_dones == 1
    assert summary.cost_timing.avg_task_duration_ms == 120000.0


def test_board_metrics_returns_none_duration_when_only_duplicate_closed_task_exists(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-board-only-dup"
    _write_run_state(run_dir, arm=Arm.PF, run_id="TB4-R1-4.1-PF-104")

    conn = _create_board_db(run_dir / BOARD_DB_FILENAME)
    with conn:
        conn.execute(
            "INSERT INTO tasks VALUES(?, ?, ?, '', 'done', 'w3', 'w3', 'duplicate of t2', 0, ?, ?, ?)",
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
            "INSERT INTO events(ts, worker_id, action, task_id, detail) VALUES(?, 'w3', 'claim', 't5', '{}')",
            ("2026-12-04T04:13:40.201888Z",),
        )
        conn.execute(
            "INSERT INTO events(ts, worker_id, action, task_id, detail) VALUES(?, 'w3', 'done', 't5', ?)",
            ("2026-12-04T04:13:40.203196Z", json.dumps({"summary": "duplicate of t2"})),
        )
    conn.close()

    summary = collect_summary_metrics(run_dir)
    assert summary.collaboration.board_dones == 0
    assert summary.cost_timing.avg_task_duration_ms is None


# ---------------------------------------------------------------------------
# 4. Read-only verification against frozen TB4-R1-4.1-004 runs
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _FROZEN_GIT_004.is_dir(), reason="Frozen local run TB4-R1-4.1-Git-004 not present")
def test_frozen_tb4_r1_4_1_git_004_metrics() -> None:
    summary = collect_summary_metrics(_FROZEN_GIT_004)
    assert summary.collaboration.trunk_publishes == 1
    assert summary.collaboration.trunk_syncs == 1
    assert summary.collaboration.board_dones == 2
    assert summary.cost_timing.avg_task_duration_ms == 812680.53


@pytest.mark.skipif(not _FROZEN_PF_004.is_dir(), reason="Frozen local run TB4-R1-4.1-PF-004 not present")
def test_frozen_tb4_r1_4_1_pf_004_metrics() -> None:
    summary = collect_summary_metrics(_FROZEN_PF_004)
    assert summary.collaboration.trunk_publishes == 1
    assert summary.collaboration.board_dones == 0
    assert summary.cost_timing.avg_task_duration_ms is None
    assert summary.negative_exp_compaction.passive_causal_hits_within_3_turns == 1
    assert summary.negative_exp_compaction.passive_causal_hit_rate == 0.1667
