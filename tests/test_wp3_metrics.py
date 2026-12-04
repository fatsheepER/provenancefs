"""Unit and offline replay tests for WP3: Git sync facts, symmetric trunk_syncs, causal stale reruns, Tier-1 drift."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from pf_core.contracts import STORE_DB_FILENAME, RpcRequestFrame, Tier
from pf_core.store import Store
from pf_runner.contracts import (
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    RunMode,
    RunState,
    RunStatus,
)
from pf_runner.git_runtime import (
    GIT_EVENTS_FILENAME,
    GIT_STATE_DIRNAME,
    GitRpcServer,
    _run_host_git,
    _worker_git_env,
)
from pf_runner.host_archive import archive, encode, event, save
from pf_runner.metrics import collect_summary_metrics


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


def _write_run_state(run_dir: Path, *, arm: Arm, run_id: str) -> RunState:
    rs = RunState(
        run_id=run_id,
        task_slug="biped-contact-dynamics",
        arm=arm,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=2,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="909d0f3",
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / RUN_STATE_FILENAME).write_text(rs.to_json(), encoding="utf-8")
    return rs


def _setup_two_worker_git_repos(run_dir: Path) -> tuple[Path, Path, Path]:
    """Initialize a real bare repo + two worker worktrees (`w1`, `w2`) matching `GitRuntime`."""
    git_state = run_dir / GIT_STATE_DIRNAME
    bare = git_state / "bare.git"
    wt_repo = git_state / "worktrees.git"
    wt_root = git_state / "worktrees"
    wt_root.mkdir(parents=True, exist_ok=True)

    _run_host_git(["init", "--quiet", "--bare", "--initial-branch=main", str(bare)], cwd=git_state)

    seed_tmp = git_state / "seed_tmp"
    seed_tmp.mkdir()
    _run_host_git(["init", "--quiet", "--initial-branch=main"], cwd=seed_tmp)
    (seed_tmp / "a.txt").write_text("base\n", encoding="utf-8")
    _run_host_git(["add", "-A"], cwd=seed_tmp, env=_worker_git_env("seed"))
    _run_host_git(["commit", "--quiet", "-m", "seed"], cwd=seed_tmp, env=_worker_git_env("seed"))
    _run_host_git(["remote", "add", "origin", str(bare)], cwd=seed_tmp)
    _run_host_git(["push", "--quiet", "-u", "origin", "main"], cwd=seed_tmp, env=_worker_git_env("seed"))

    _run_host_git(["clone", "--quiet", "--bare", str(bare), str(wt_repo)], cwd=git_state)
    _run_host_git(["config", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*"], cwd=wt_repo)
    _run_host_git(["fetch", "--quiet", "origin"], cwd=wt_repo)
    _run_host_git(["branch", "-f", "_worktree_base", "origin/main"], cwd=wt_repo)
    _run_host_git(["symbolic-ref", "HEAD", "refs/heads/_worktree_base"], cwd=wt_repo)
    _run_host_git(["branch", "-D", "main"], cwd=wt_repo, check=False)
    _run_host_git(["config", "pull.rebase", "false"], cwd=wt_repo)

    w1 = wt_root / "w1"
    w2 = wt_root / "w2"
    for wid, wt in (("w1", w1), ("w2", w2)):
        _run_host_git(
            ["worktree", "add", "--quiet", "-b", f"worker/{wid}", str(wt), "origin/main"],
            cwd=wt_repo,
            env=_worker_git_env(wid),
        )
        _run_host_git(["branch", "--set-upstream-to=origin/main", f"worker/{wid}"], cwd=wt)
    return git_state, w1, w2


# ---------------------------------------------------------------------------
# 1. Git arm structured sync facts (`effective_sync`, `head_changed`, `refs_changed`)
# ---------------------------------------------------------------------------


def test_git_rpc_records_structured_sync_facts_and_metrics_counts_only_effective(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-git-facts"
    git_state, w1, w2 = _setup_two_worker_git_repos(run_dir)
    events_path = git_state / GIT_EVENTS_FILENAME

    srv = GitRpcServer(
        tmp_path / "git.sock",
        container_workdir="/app",
        events_log_path=events_path,
    )
    srv.register_worker("w1", w1)
    srv.register_worker("w2", w2)

    # Step 1: Push directly into bare.git from an independent clone so `worktrees.git` has a stale `origin/main`.
    ext_clone = tmp_path / "ext-clone"
    _run_host_git(["clone", "--quiet", str(git_state / "bare.git"), str(ext_clone)], cwd=tmp_path)
    (ext_clone / "ext.txt").write_text("from external\n", encoding="utf-8")
    _run_host_git(["add", "ext.txt"], cwd=ext_clone, env=_worker_git_env("ext"))
    _run_host_git(["commit", "--quiet", "-m", "ext add"], cwd=ext_clone, env=_worker_git_env("ext"))
    _run_host_git(["push", "--quiet", "origin", "main"], cwd=ext_clone, env=_worker_git_env("ext"))

    # Step 2: w2 runs `git fetch origin` -> updates refs/remotes/origin/main (refs_changed=True) but NOT effective_sync!
    resp_fetch1 = srv._execute_git(RpcRequestFrame(argv=("fetch", "origin"), cwd="/app", worker_id="w2"))
    assert resp_fetch1.exit_code == 0

    # Step 3: w2 runs `git fetch origin` again -> no-op fetch (refs_changed=False, effective_sync=False).
    resp_fetch2 = srv._execute_git(RpcRequestFrame(argv=("fetch", "origin"), cwd="/app", worker_id="w2"))
    assert resp_fetch2.exit_code == 0

    # Step 4: w2 runs `git pull --no-edit` -> advances HEAD (head_changed=True, refs_changed=True, effective_sync=True).
    resp_pull1 = srv._execute_git(RpcRequestFrame(argv=("pull", "--no-edit"), cwd="/app", worker_id="w2"))
    assert resp_pull1.exit_code == 0

    # Step 5: w2 runs `git pull --no-edit` again -> already up to date (head_changed=False, effective_sync=False).
    resp_pull2 = srv._execute_git(RpcRequestFrame(argv=("pull", "--no-edit"), cwd="/app", worker_id="w2"))
    assert resp_pull2.exit_code == 0

    # Step 6: Produce a merge conflict: w1 pulls & modifies a.txt and pushes; w2 modifies a.txt locally and merges.
    assert srv._execute_git(RpcRequestFrame(argv=("pull", "--no-edit"), cwd="/app", worker_id="w1")).exit_code == 0
    (w1 / "a.txt").write_text("w1 version\n", encoding="utf-8")
    assert srv._execute_git(RpcRequestFrame(argv=("add", "a.txt"), cwd="/app", worker_id="w1")).exit_code == 0
    assert (
        srv._execute_git(RpcRequestFrame(argv=("commit", "-m", "w1 edit a"), cwd="/app", worker_id="w1")).exit_code == 0
    )
    assert (
        srv._execute_git(RpcRequestFrame(argv=("push", "origin", "main"), cwd="/app", worker_id="w1")).exit_code == 0
    )

    (w2 / "a.txt").write_text("w2 version\n", encoding="utf-8")
    assert srv._execute_git(RpcRequestFrame(argv=("add", "a.txt"), cwd="/app", worker_id="w2")).exit_code == 0
    assert (
        srv._execute_git(RpcRequestFrame(argv=("commit", "-m", "w2 edit a"), cwd="/app", worker_id="w2")).exit_code == 0
    )
    assert srv._execute_git(RpcRequestFrame(argv=("fetch", "origin"), cwd="/app", worker_id="w2")).exit_code == 0
    resp_merge_conflict = srv._execute_git(
        RpcRequestFrame(argv=("merge", "origin/main"), cwd="/app", worker_id="w2")
    )
    assert resp_merge_conflict.exit_code != 0

    # Inspect recorded JSONL sync events.
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    sync_events = [e for e in events if e["subcommand"] in ("fetch", "pull", "merge")]
    assert len(sync_events) == 7

    fetch1, fetch2, pull_adv, pull_noop, w1_pull_adv, fetch3, merge_conf = sync_events
    assert (fetch1["head_changed"], fetch1["refs_changed"], fetch1["effective_sync"]) == (False, True, False)
    assert (fetch2["head_changed"], fetch2["refs_changed"], fetch2["effective_sync"]) == (False, False, False)
    assert (pull_adv["head_changed"], pull_adv["refs_changed"], pull_adv["effective_sync"]) == (True, True, True)
    assert (pull_noop["head_changed"], pull_noop["refs_changed"], pull_noop["effective_sync"]) == (False, False, False)
    assert (w1_pull_adv["head_changed"], w1_pull_adv["refs_changed"], w1_pull_adv["effective_sync"]) == (True, True, True)
    # Shared worktrees.git already updated refs/remotes/origin/main on w1's push, so fetch3 sees no ref change.
    assert (fetch3["head_changed"], fetch3["refs_changed"], fetch3["effective_sync"]) == (False, False, False)
    assert merge_conf["conflict_detected"] is True
    assert (merge_conf["head_changed"], merge_conf["effective_sync"]) == (False, True)

    # Metrics ledger counts ONLY pull_adv + w1_pull_adv + merge_conf = 3 effective trunk_syncs!
    _write_run_state(run_dir, arm=Arm.GIT, run_id="TB4-R1-4.1-Git-010")
    summary = collect_summary_metrics(run_dir)
    assert summary.collaboration.trunk_syncs == 3
    assert summary.collaboration.trunk_publishes == 1
    assert summary.collaboration.merge_conflicts == 1


def test_git_legacy_events_exclude_fetch_and_non_conflict_failures(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-git-legacy"
    (run_dir / GIT_STATE_DIRNAME).mkdir(parents=True)
    legacy_events = [
        {"ts": "2026-12-03T00:00:01Z", "worker_id": "w1", "subcommand": "fetch", "exit_code": 0, "conflict_detected": False},
        {"ts": "2026-12-03T00:00:02Z", "worker_id": "w1", "subcommand": "pull", "exit_code": 0, "conflict_detected": False},
        {"ts": "2026-12-03T00:00:03Z", "worker_id": "w1", "subcommand": "merge", "exit_code": 1, "conflict_detected": True},
        {"ts": "2026-12-03T00:00:04Z", "worker_id": "w1", "subcommand": "rebase", "exit_code": 0, "conflict_detected": False},
        {"ts": "2026-12-03T00:00:05Z", "worker_id": "w1", "subcommand": "pull", "exit_code": 1, "conflict_detected": False},
        # Mixed new event with explicit effective_sync=False overrides legacy heuristic.
        {
            "ts": "2026-12-03T00:00:06Z",
            "worker_id": "w1",
            "subcommand": "pull",
            "exit_code": 0,
            "conflict_detected": False,
            "head_changed": False,
            "refs_changed": False,
            "effective_sync": False,
        },
    ]
    (run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME).write_text(
        "\n".join(json.dumps(e) for e in legacy_events) + "\n",
        encoding="utf-8",
    )
    _write_run_state(run_dir, arm=Arm.GIT, run_id="TB4-R1-4.1-Git-011")
    summary = collect_summary_metrics(run_dir)
    # Counted: pull(rc=0), merge(conflict=True), rebase(rc=0) == 3.
    # Excluded: fetch, failed non-conflict pull, explicit effective_sync=False pull.
    assert summary.collaboration.trunk_syncs == 3


# ---------------------------------------------------------------------------
# 2. PF arm `pf_sync_events` source of truth AND legacy receipt fallback
# ---------------------------------------------------------------------------


def test_pf_sync_events_table_counts_synced_and_conflict_excludes_noop(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-pf-sync-events"
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "solve.py").write_text("x = 1\n", encoding="utf-8")

    store_db = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
    store = Store.initialize(store_db, seed, origin="wp3-test")
    store.dispatch("w1", worker_id="w1")
    with store.transaction():
        store.db.execute(
            """
            CREATE TABLE IF NOT EXISTS pf_sync_events(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                from_basis INTEGER NOT NULL,
                to_basis INTEGER NOT NULL,
                pulled_count INTEGER NOT NULL DEFAULT 0,
                merged_count INTEGER NOT NULL DEFAULT 0,
                conflict_count INTEGER NOT NULL DEFAULT 0,
                state TEXT NOT NULL CHECK(state IN ('synced', 'noop', 'conflict')),
                created_at TEXT NOT NULL
            )
            """
        )
        rows = [
            ("w1", 1, 1, 0, 0, 0, "noop", "2026-12-03T00:00:01Z"),
            ("w1", 1, 2, 2, 0, 0, "synced", "2026-12-03T00:00:02Z"),
            ("w1", 2, 2, 0, 0, 0, "noop", "2026-12-03T00:00:03Z"),
            ("w1", 2, 3, 0, 0, 1, "conflict", "2026-12-03T00:00:04Z"),
        ]
        store.db.executemany(
            """
            INSERT INTO pf_sync_events(
                session_id, from_basis, to_basis, pulled_count, merged_count, conflict_count, state, created_at
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    store.close()

    # Even if worker receipts have noisy/no-op sync commands, `pf_sync_events` is authoritative.
    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    with archive(w1_dir) as db, db:
        _insert_receipt(db, "L1", "c1", "bash", {"command": "pf sync"}, {"exit_code": 0, "output": "synced: #1 -> #2"})
        _insert_receipt(db, "L1", "c2", "bash", {"command": "pf sync"}, {"exit_code": 0, "output": "synced: #2 -> #3"})
        _insert_receipt(db, "L1", "c3", "bash", {"command": "pf sync"}, {"exit_code": 0, "output": "synced: #3 -> #4"})

    _write_run_state(run_dir, arm=Arm.PF, run_id="TB4-R1-4.1-PF-010")
    summary = collect_summary_metrics(run_dir)
    assert summary.collaboration.trunk_syncs == 2


def test_pf_legacy_sync_receipt_fallback_excludes_noop_and_help(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-pf-sync-legacy"
    # No pf-state/store.sqlite3 (or older DB lacking pf_sync_events) triggers legacy receipt fallback.
    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    with archive(w1_dir) as db, db:
        # Excluded: no-op
        _insert_receipt(
            db,
            "L1",
            "c1",
            "bash",
            {"command": "cd /app && pf sync 2>&1 | tail -3"},
            {"exit_code": 0, "output": "sync: already up to date at head #3 (no-op)\n"},
        )
        # Excluded: already up to date (without "(no-op)" marker)
        _insert_receipt(
            db,
            "L1",
            "c2",
            "bash",
            {"command": "pf sync"},
            {"exit_code": 0, "output": "Already up to date at #3\n"},
        )
        # Excluded: --help / -h
        _insert_receipt(db, "L1", "c3", "bash", {"command": "pf sync --help"}, {"exit_code": 0, "output": "usage: pf sync"})
        _insert_receipt(db, "L1", "c4", "bash", {"command": "pf sync -h"}, {"exit_code": 0, "output": "usage: pf sync"})
        # Excluded: non-conflict failure
        _insert_receipt(db, "L1", "c5", "bash", {"command": "pf sync"}, {"exit_code": 1, "output": "error: rpc timeout"})
        # Counted: real sync (rc=0)
        _insert_receipt(
            db,
            "L1",
            "c6",
            "bash",
            {"command": "cd /app && pf sync && board --help"},
            {"exit_code": 0, "output": "synced: #1 -> #2 (pulled 1)\nusage: board"},
        )
        # Counted: sync conflict (rc=1 with CONFLICT)
        _insert_receipt(
            db,
            "L1",
            "c7",
            "bash",
            {"command": "pf sync"},
            {"exit_code": 1, "output": "CONFLICT (text): solve.py\n"},
        )

    _write_run_state(run_dir, arm=Arm.PF, run_id="TB4-R1-4.1-PF-011")
    summary = collect_summary_metrics(run_dir)
    assert summary.collaboration.trunk_syncs == 2


# ---------------------------------------------------------------------------
# 3. Causal `stale_triggered_reruns` (PF graph + `pf run` + controlled text fallback)
# ---------------------------------------------------------------------------


def _seed_store_with_activities(run_dir: Path, tmp_path: Path) -> Store:
    seed = tmp_path / f"seed-{run_dir.name}"
    seed.mkdir(parents=True, exist_ok=True)
    (seed / "tools").mkdir(exist_ok=True)
    (seed / "tools" / "check.py").write_text("print('v1')\n", encoding="utf-8")
    (seed / "planar_walker.urdf").write_text("<robot/>\n", encoding="utf-8")
    (seed / "make_trajectories.py").write_text("print('traj')\n", encoding="utf-8")
    store_db = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
    store = Store.initialize(store_db, seed, origin="wp3-causal")
    store.dispatch("w1", worker_id="w1")
    return store


def _version_id(store: Store, path: str) -> int:
    row = store.db.execute("SELECT id FROM versions WHERE path = ? ORDER BY version DESC LIMIT 1", (path,)).fetchone()
    assert row is not None
    return int(row["id"])


def test_causal_stale_triggered_reruns_pf_graph_rules(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-pf-causal"
    store = _seed_store_with_activities(run_dir, tmp_path)

    check_vid = _version_id(store, "tools/check.py")
    urdf_vid = _version_id(store, "planar_walker.urdf")
    make_vid = _version_id(store, "make_trajectories.py")

    with store.transaction():
        # Create a Tier-2 artifact version and a separate Tier-1 report version.
        store.db.execute(
            """
            INSERT INTO versions(path, version, tier, mode, sha256, size, mtime_ns, author)
            VALUES('results/walk.npz', 1, ?, 33188, NULL, 128, 1000, 'w1')
            """,
            (int(Tier.ARTIFACT),),
        )
        walk_vid = _version_id(store, "results/walk.npz")

        store.db.execute(
            """
            INSERT INTO versions(path, version, tier, mode, sha256, size, mtime_ns, author)
            VALUES('report.json', 1, ?, 33188, NULL, 32, 1000, 'w1')
            """,
            (int(Tier.SOURCE),),
        )
        report_vid = _version_id(store, "report.json")

        # Stale activity a35 (previously ran python tools/check.py)
        store.db.execute(
            "INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns) "
            "VALUES('a35', 'w1', 'python tools/check.py --config configs/visible.json', '/app', 0, 50, 10, 20)"
        )
        store.db.execute("INSERT INTO pf_activity_reads(act_id, path, version) VALUES('a35', 'tools/check.py', ?)", (check_vid,))

        # a46: Unrelated cross-task URDF heredoc probe (reads planar_walker.urdf only) -> MUST NOT count.
        store.db.execute(
            "INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns) "
            "VALUES('a46', 'w1', 'python - <<EOF\nopen(\"planar_walker.urdf\").read()\nEOF', '/app', 0, 10, 30, 40)"
        )
        store.db.execute("INSERT INTO pf_activity_reads(act_id, path, version) VALUES('a46', 'planar_walker.urdf', ?)", (urdf_vid,))

        # a47: In-place Tier-1 source edit on tools/check.py (reads AND writes tools/check.py Tier 1) -> MUST NOT count.
        store.db.execute(
            "INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns) "
            "VALUES('a47', 'w1', 'python - <<EOF\np=\"tools/check.py\"; open(p,\"w\").write(open(p).read())\nEOF', '/app', 0, 10, 50, 60)"
        )
        store.db.execute("INSERT INTO pf_activity_reads(act_id, path, version) VALUES('a47', 'tools/check.py', ?)", (check_vid,))
        store.db.execute("INSERT INTO pf_activity_writes(act_id, path, version) VALUES('a47', 'tools/check.py', ?)", (check_vid,))

        # a48: True rerun reading drifted tools/check.py and writing separate report.json -> MUST count.
        store.db.execute(
            "INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns) "
            "VALUES('a48', 'w1', 'python tools/check.py > report.json', '/app', 0, 40, 70, 80)"
        )
        store.db.execute("INSERT INTO pf_activity_reads(act_id, path, version) VALUES('a48', 'tools/check.py', ?)", (check_vid,))
        store.db.execute("INSERT INTO pf_activity_writes(act_id, path, version) VALUES('a48', 'report.json', ?)", (report_vid,))

        # a49: True rerun rebuilding stale Tier-2 artifact results/walk.npz -> MUST count.
        store.db.execute(
            "INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns) "
            "VALUES('a49', 'w1', 'python make_trajectories.py', '/app', 0, 90, 90, 100)"
        )
        store.db.execute(
            "INSERT INTO pf_activity_reads(act_id, path, version) VALUES('a49', 'make_trajectories.py', ?)",
            (make_vid,),
        )
        store.db.execute(
            "INSERT INTO pf_activity_writes(act_id, path, version) VALUES('a49', 'results/walk.npz', ?)",
            (walk_vid,),
        )
    store.close()

    stale_cmd_out = (
        "session: w1 | basis: #2 | head: #2\n"
        "drafts: 0 | stale_artifacts: 0 | stale_commands: 1\n"
        "STALE ARTIFACTS: none\n"
        "STALE COMMANDS (1):\n"
        "  a35: python tools/check.py --config configs/visible.json (exit=0; from tools/check.py@v1, now @v5)\n"
    )
    stale_art_out = (
        "STALE ARTIFACTS (1):\n"
        "  results/walk.npz@v1 (from make_trajectories.py@v1, now @v2)\n"
    )

    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    with archive(w1_dir) as db, db:
        # Case 1: Stale notice followed by board commands + unrelated URDF heredoc probe -> 0 reruns.
        _insert_receipt(db, "L1", "c1", "bash", {"command": "pf status"}, {"exit_code": 0, "output": stale_cmd_out})
        _insert_receipt(db, "L1", "c2", "bash", {"command": "board done t1 -m 'ok'"}, {"exit_code": 0, "output": "done"})
        _insert_receipt(db, "L1", "c3", "bash", {"command": "board claim t3"}, {"exit_code": 0, "output": "claimed"})
        _insert_receipt(
            db,
            "L1",
            "c4",
            "bash",
            {"command": "cd /app && python - <<'EOF'\nimport re\ns=open('planar_walker.urdf').read()\nEOF"},
            {"exit_code": 0, "output": "urdf", "act_id": "a46"},
        )

        # Case 2: Stale notice followed by read-only cat + in-place Tier-1 edit + anonymous `-c` probe -> 0 reruns.
        _insert_receipt(db, "L2", "c5", "bash", {"command": "pf status"}, {"exit_code": 0, "output": stale_cmd_out})
        _insert_receipt(db, "L2", "c6", "bash", {"command": "cat tools/check.py"}, {"exit_code": 0, "output": "src"})
        _insert_receipt(
            db,
            "L2",
            "c7",
            "bash",
            {"command": "python - <<'EOF'\np='tools/check.py'\nopen(p,'w').write(open(p).read())\nEOF"},
            {"exit_code": 0, "output": "", "act_id": "a47"},
        )
        _insert_receipt(
            db,
            "L2",
            "c8",
            "bash",
            {"command": "python -c \"import os; print(os.getcwd())\""},
            {"exit_code": 0, "output": "/app"},
        )

        # Case 3: Stale notice followed by true rerun reading drifted tools/check.py (writing report.json) -> +1 rerun.
        _insert_receipt(db, "L3", "c9", "bash", {"command": "pf status"}, {"exit_code": 0, "output": stale_cmd_out})
        _insert_receipt(
            db,
            "L3",
            "c10",
            "bash",
            {"command": "python tools/check.py > report.json"},
            {"exit_code": 0, "output": "PASS", "act_id": "a48"},
        )
        # Pad 3 neutral receipts so Case 3 & Case 4 windows do not overlap.
        _insert_receipt(db, "L3", "c11", "bash", {"command": "ls"}, {"exit_code": 0, "output": ""})
        _insert_receipt(db, "L3", "c12", "bash", {"command": "ls"}, {"exit_code": 0, "output": ""})
        _insert_receipt(db, "L3", "c13", "bash", {"command": "ls"}, {"exit_code": 0, "output": ""})

        # Case 4: Stale artifact notice followed by true rerun rebuilding Tier-2 results/walk.npz -> +1 rerun.
        _insert_receipt(db, "L4", "c14", "bash", {"command": "pf check"}, {"exit_code": 0, "output": stale_art_out})
        _insert_receipt(
            db,
            "L4",
            "c15",
            "bash",
            {"command": "python make_trajectories.py"},
            {"exit_code": 0, "output": "wrote walk.npz", "act_id": "a49"},
        )
        _insert_receipt(db, "L4", "c16", "bash", {"command": "ls"}, {"exit_code": 0, "output": ""})
        _insert_receipt(db, "L4", "c17", "bash", {"command": "ls"}, {"exit_code": 0, "output": ""})
        _insert_receipt(db, "L4", "c18", "bash", {"command": "ls"}, {"exit_code": 0, "output": ""})

        # Case 5: Header-only truncated stale notice followed by explicit `pf run` -> +1 rerun.
        _insert_receipt(
            db,
            "L5",
            "c19",
            "bash",
            {"command": "pf status | head -2"},
            {"exit_code": 0, "output": "session: w1 | basis: #2 | head: #2\ndrafts: 0 | stale_artifacts: 0 | stale_commands: 1\n"},
        )
        _insert_receipt(
            db,
            "L5",
            "c20",
            "bash",
            {"command": "pf run -- pytest -q"},
            {"exit_code": 0, "output": "1 passed"},
        )

    _write_run_state(run_dir, arm=Arm.PF, run_id="TB4-R1-4.1-PF-012")
    summary = collect_summary_metrics(run_dir)
    assert summary.artifact_freshness.stale_commands_notices == 4
    assert summary.artifact_freshness.stale_artifacts_notices == 1
    assert summary.artifact_freshness.stale_triggered_reruns == 3


def test_causal_stale_triggered_reruns_controlled_text_fallback(tmp_path: Path) -> None:
    """When no PF store / act_id is available, fallback requires stale path or command key match."""
    run_dir = tmp_path / "run-pf-text-fallback"
    stale_out = (
        "STALE COMMANDS (1):\n"
        "  a10: cd /app && python3 tools/check.py --fast (exit=0; from tools/check.py@v1, now @v2)\n"
    )
    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    with archive(w1_dir) as db, db:
        # Unrelated python command -> NOT counted.
        _insert_receipt(db, "L1", "c1", "bash", {"command": "pf status"}, {"exit_code": 0, "output": stale_out})
        _insert_receipt(db, "L1", "c2", "bash", {"command": "python3 other_tool.py"}, {"exit_code": 0, "output": "ok"})
        _insert_receipt(db, "L1", "c3", "bash", {"command": "ls"}, {"exit_code": 0, "output": ""})
        _insert_receipt(db, "L1", "c4", "bash", {"command": "ls"}, {"exit_code": 0, "output": ""})

        # Matching stale path -> COUNTED.
        _insert_receipt(db, "L2", "c5", "bash", {"command": "pf status"}, {"exit_code": 0, "output": stale_out})
        _insert_receipt(
            db,
            "L2",
            "c6",
            "bash",
            {"command": "cd /app && python3 tools/check.py --strict"},
            {"exit_code": 0, "output": "ok"},
        )

    _write_run_state(run_dir, arm=Arm.PF, run_id="TB4-R1-4.1-PF-013")
    summary = collect_summary_metrics(run_dir)
    assert summary.artifact_freshness.stale_commands_notices == 2
    assert summary.artifact_freshness.stale_triggered_reruns == 1


# ---------------------------------------------------------------------------
# 4. Tier-1 compaction count drift warning
# ---------------------------------------------------------------------------


def test_tier1_compaction_count_drift_emits_warning_and_keeps_max(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-t1-drift"

    # w1: checkpoint=5, events=2 -> keeps max=5, emits drift warning.
    with archive(run_dir / WORKERS_DIRNAME / "w1") as db, db:
        event(db, "compaction_tier1", {"folded_count": 2})
        event(db, "compaction_tier1", {"folded_count": 3})
        save(db, {"turns": 4, "compaction_tier1_count": 5, "compaction_tier2_count": 0})

    # w2: checkpoint=1, events=3 -> keeps max=3, emits drift warning.
    with archive(run_dir / WORKERS_DIRNAME / "w2") as db, db:
        event(db, "compaction_tier1", {"folded_count": 1})
        event(db, "compaction_tier1", {"folded_count": 1})
        event(db, "compaction_tier1", {"folded_count": 1})
        save(db, {"turns": 4, "compaction_tier1_count": 1, "compaction_tier2_count": 0})

    # w3: checkpoint=2, events=2 -> exact match, NO drift warning.
    with archive(run_dir / WORKERS_DIRNAME / "w3") as db, db:
        event(db, "compaction_tier1", {"folded_count": 2})
        event(db, "compaction_tier1", {"folded_count": 2})
        save(db, {"turns": 4, "compaction_tier1_count": 2, "compaction_tier2_count": 0})

    _write_run_state(run_dir, arm=Arm.GIT, run_id="TB4-R1-4.1-Git-012")
    summary = collect_summary_metrics(run_dir)
    assert summary.negative_exp_compaction.compaction_tier1_count == 5 + 3 + 2
    drift_warnings = [w for w in summary.integrity_warnings if w.code == "compaction_tier1_count_drift"]
    assert len(drift_warnings) == 2
    assert any("worker w1" in w.message and w.expected == "2" and w.actual == "5" for w in drift_warnings)
    assert any("worker w2" in w.message and w.expected == "3" and w.actual == "1" for w in drift_warnings)


# ---------------------------------------------------------------------------
# 5. Read-only offline replay tests against real host fixtures (skip if absent)
# ---------------------------------------------------------------------------


_PF_003_FIXTURE = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-003")
_GIT_002_FIXTURE = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-Git-002")


@pytest.mark.skipif(not _PF_003_FIXTURE.is_dir(), reason="TB4-R1-4.1-PF-003 fixture not present")
def test_offline_replay_tb4_r1_41_pf_003() -> None:
    summary = collect_summary_metrics(_PF_003_FIXTURE)
    assert summary.collaboration.trunk_syncs == 0
    assert summary.artifact_freshness.stale_triggered_reruns == 0


@pytest.mark.skipif(not _GIT_002_FIXTURE.is_dir(), reason="TB4-R1-4.1-Git-002 fixture not present")
def test_offline_replay_tb4_r1_41_git_002() -> None:
    summary = collect_summary_metrics(_GIT_002_FIXTURE)
    assert summary.collaboration.trunk_syncs == 0
    assert summary.negative_exp_compaction.compaction_tier1_count == 46
    drift_warnings = [w for w in summary.integrity_warnings if w.code == "compaction_tier1_count_drift"]
    assert len(drift_warnings) == 3
