"""Tests for WP1: objective staleness lineage contract and `pf_sync_events` source of truth."""

from __future__ import annotations

import os
import sqlite3
import stat
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder, get_activity
from pf_core.contracts import STORE_REQUIRED_TABLES
from pf_core.observer import CommandObservation
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseResult
from pf_core.publication import publish, sync
from pf_core.queries import parse_shell_command
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.view import View

OFFLINE_PF003_DB = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-003/pf-state/store.sqlite3")


def _make_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed"
    (seed / "submission").mkdir(parents=True)
    (seed / "tools").mkdir(parents=True)
    (seed / "lib").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)
    (seed / "submission" / "solve.py").write_text("VALUE = 1\n", encoding="utf-8")
    (seed / "tools" / "check.py").write_text("print('ok')\n", encoding="utf-8")
    (seed / "lib" / "kin.py").write_text("def fk(): return 1\n", encoding="utf-8")
    (seed / "lib" / "kin_selftest.py").write_text("import kin\n", encoding="utf-8")
    (seed / "configs").mkdir(parents=True)
    (seed / "configs" / "visible.json").write_text("{}\n", encoding="utf-8")
    return seed


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def test_parse_shell_command_handles_unmatched_quotes_inside_heredoc() -> None:
    cmd = "cd /app/lib && python - <<'EOF'\n# it's an apostrophe\ns = '''triple\nEOF\npython tools/check.py"
    parsed = parse_shell_command(cmd)
    assert parsed.parse_error is False
    assert parsed.has_heredoc is True
    assert [seg.cmd_name for seg in parsed.segments] == ["cd", "python", "python"]


# ---------------------------------------------------------------------------
# End-to-end StalenessEngine integration (`STALE ARTIFACTS` + `STALE TESTS` + lossless DB)
# ---------------------------------------------------------------------------


def test_staleness_engine_tracks_only_objective_artifacts_and_tests_while_preserving_db(
    tmp_path: Path,
) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        # a1: read-only inspection (`cat`) -> recorded losslessly, never triggers staleness
        s1 = recorder.begin_activity("cat submission/solve.py", ".")
        recorder.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("submission/solve.py",), exit_code=0),
        )

        # a2: heredoc script producing a Tier-2 artifact -> tracked in STALE ARTIFACTS with exact producer_cmd
        heredoc_cmd = "python3 - <<'EOF'\nbuild_artifact()\nEOF"
        s2 = recorder.begin_activity(heredoc_cmd, ".")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/walk.npz",),
                exit_code=0,
            ),
        )

        # a3: Tier-1 report write (no Tier-2 artifact, no parsed tests) -> recorded losslessly, zero heuristic staleness
        s3 = recorder.begin_activity("python3 tools/check.py > report.json", ".")
        _write_via_view(view, "report.json", b'{"ok": true}\n')
        recorder.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("submission/solve.py", "tools/check.py"),
                write_paths=("report.json",),
                exit_code=0,
            ),
        )

        # a4: command with parsed test cases -> tracked deterministically in STALE TESTS
        s4 = recorder.begin_activity("python3 -c 'run_tests()'", ".")
        recorder.finish_activity(
            s4,
            observation=CommandObservation(read_paths=("submission/solve.py",), exit_code=0),
        )
        store.record_activity_test_cases(
            "a4",
            TestParseResult(
                act_id="a4",
                framework="pytest",
                cases=(TestCaseOutcome(nodeid="tests/test_s.py::test_ok", status=TestCaseStatus.PASS),),
            ),
        )

        imp_fresh = engine.impact(["submission/solve.py"])
        assert [a.artifact_path for a in imp_fresh.fresh_artifacts] == ["results/walk.npz"]
        assert [t.nodeid for t in imp_fresh.fresh_tests] == ["tests/test_s.py::test_ok"]

        # Mutate submission/solve.py via in-place `sed -i` (a5) -> Tier-2 artifact & parsed test become stale.
        s5 = recorder.begin_activity("sed -i 's/1/2/' submission/solve.py", ".")
        _write_via_view(view, "submission/solve.py", b"VALUE = 2\n")
        recorder.finish_activity(
            s5,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("submission/solve.py",),
                exit_code=0,
            ),
        )

        rep = engine.analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["results/walk.npz"]
        assert rep.stale_artifacts[0].producer_act_id == "a2"
        assert rep.stale_artifacts[0].producer_cmd == heredoc_cmd
        assert [t.nodeid for t in rep.stale_tests] == ["tests/test_s.py::test_ok"]

        imp_stale = engine.impact(["submission/solve.py"])
        assert [a.artifact_path for a in imp_stale.stale_artifacts] == ["results/walk.npz"]
        assert [t.nodeid for t in imp_stale.stale_tests] == ["tests/test_s.py::test_ok"]
        assert imp_stale.fresh_artifacts == ()
        assert imp_stale.fresh_tests == ()

        # Underlying activities & read/write edges stay lossless for `pf show aN`.
        for aid in ("a1", "a2", "a3", "a5"):
            rec = get_activity(store, aid)
            assert rec is not None
            assert any(r.path == "submission/solve.py" for r in rec.reads)


# ---------------------------------------------------------------------------
# Requirement 2: `pf_sync_events` source of truth in `store.sqlite3`
# ---------------------------------------------------------------------------


def test_pf_sync_events_lifecycle_noop_synced_merged_conflict_and_migration(tmp_path: Path) -> None:
    # Backward compatibility with swe-milestone-watch: STORE_REQUIRED_TABLES must NOT require pf_sync_events.
    assert "pf_sync_events" not in STORE_REQUIRED_TABLES

    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        # Verify schema + index exist immediately after initialize.
        cols = {row["name"] for row in store.db.execute("PRAGMA table_info(pf_sync_events)").fetchall()}
        assert cols == {
            "id",
            "session_id",
            "from_basis",
            "to_basis",
            "pulled_count",
            "merged_count",
            "conflict_count",
            "state",
            "created_at",
        }
        indexes = {row["name"] for row in store.db.execute("PRAGMA index_list(pf_sync_events)").fetchall()}
        assert "pf_sync_events_session" in indexes

        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # 1. No-op sync when already at trunk head with no pulls/merges.
        res_noop = sync(store, "w2", boundary=v2)
        assert res_noop.state == "synced"
        rows = store.db.execute("SELECT * FROM pf_sync_events ORDER BY id ASC").fetchall()
        assert len(rows) == 1
        assert dict(rows[0])["session_id"] == "w2"
        assert rows[0]["from_basis"] == 1
        assert rows[0]["to_basis"] == 1
        assert (rows[0]["pulled_count"], rows[0]["merged_count"], rows[0]["conflict_count"]) == (0, 0, 0)
        assert rows[0]["state"] == "noop"
        assert rows[0]["created_at"].endswith("Z")

        # 2. Clean pull sync (`synced`, pulled_count=1).
        _write_via_view(v1, "submission/solve.py", b"LINE1\nLINE2\nLINE3\nLINE4\nLINE5\n")
        pub2 = publish(store, "w1", "w1 initial multi-line solve", boundary=v1)
        assert pub2.state == "published" and pub2.publication == 2

        res_pull = sync(store, "w2", boundary=v2)
        assert res_pull.state == "synced"
        assert len(res_pull.pulled) == 1
        r2 = store.db.execute("SELECT * FROM pf_sync_events ORDER BY id DESC LIMIT 1").fetchone()
        assert r2 is not None
        assert (r2["session_id"], r2["from_basis"], r2["to_basis"]) == ("w2", 1, 2)
        assert (r2["pulled_count"], r2["merged_count"], r2["conflict_count"]) == (1, 0, 0)
        assert r2["state"] == "synced"

        # 3. Clean 3-way merge sync (`synced`, merged_count=1).
        _write_via_view(v1, "submission/solve.py", b"LINE1_W1\nLINE2\nLINE3\nLINE4\nLINE5\n")
        pub3 = publish(store, "w1", "w1 top edit", boundary=v1)
        assert pub3.state == "published" and pub3.publication == 3
        _write_via_view(v2, "submission/solve.py", b"LINE1\nLINE2\nLINE3\nLINE4\nLINE5_W2\n")

        res_merge = sync(store, "w2", boundary=v2)
        assert res_merge.state == "synced"
        assert len(res_merge.merged) == 1
        r3 = store.db.execute("SELECT * FROM pf_sync_events ORDER BY id DESC LIMIT 1").fetchone()
        assert r3 is not None
        assert (r3["session_id"], r3["from_basis"], r3["to_basis"]) == ("w2", 2, 3)
        assert (r3["pulled_count"], r3["merged_count"], r3["conflict_count"]) == (0, 1, 0)
        assert r3["state"] == "synced"

        # 4. Conflicting sync (`conflict`, conflict_count=1).
        _write_via_view(v1, "tools/check.py", b"print('w1')\n")
        pub4 = publish(store, "w1", "w1 check", boundary=v1)
        assert pub4.state == "published" and pub4.publication == 4
        _write_via_view(v2, "tools/check.py", b"print('w2')\n")

        res_conf = sync(store, "w2", boundary=v2)
        assert res_conf.state == "conflict"
        assert len(res_conf.conflicts) == 1
        r4 = store.db.execute("SELECT * FROM pf_sync_events ORDER BY id DESC LIMIT 1").fetchone()
        assert r4 is not None
        assert (r4["session_id"], r4["from_basis"], r4["to_basis"]) == ("w2", 3, 4)
        assert r4["conflict_count"] == 1
        assert r4["state"] == "conflict"

        # CHECK constraint rejects invalid state values.
        with pytest.raises(sqlite3.IntegrityError):
            store.db.execute(
                """
                INSERT INTO pf_sync_events(session_id, from_basis, to_basis, state, created_at)
                VALUES('w2', 1, 1, 'invalid', '2026-12-04T00:00:00Z')
                """
            )

    # 5. Simulate an older v2 store without `pf_sync_events`: reopening writable creates it safely.
    raw = sqlite3.connect(db_path)
    raw.execute("DROP TABLE pf_sync_events")
    raw.commit()
    raw.close()

    with Store(db_path) as reopened:
        row = reopened.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='pf_sync_events'"
        ).fetchone()
        assert row is not None
        res_after = sync(reopened, "w1")
        assert res_after.state == "synced"
        cnt = reopened.db.execute("SELECT COUNT(*) FROM pf_sync_events WHERE session_id='w1'").fetchone()[0]
        assert cnt == 1


# ---------------------------------------------------------------------------
# Offline read-only replay regression on TB4-R1-4.1-PF-003
# ---------------------------------------------------------------------------


def test_offline_replay_tb4_r1_4_1_pf_003_staleness() -> None:
    if not OFFLINE_PF003_DB.is_file():
        pytest.skip(f"offline fixture missing: {OFFLINE_PF003_DB}")

    with Store(OFFLINE_PF003_DB, read_only=True) as store:
        rep_w1 = StalenessEngine(store, "w1").analyze()
        assert isinstance(rep_w1.stale_artifacts, tuple)
        for art in rep_w1.stale_artifacts:
            assert art.producer_act_id
            assert art.producer_cmd

        rep_w3 = StalenessEngine(store, "w3").analyze()
        assert isinstance(rep_w3.stale_artifacts, tuple)

        # Underlying activities remain lossless for `pf show aN`.
        a62 = get_activity(store, "a62")
        assert a62 is not None and a62.reads
        a39 = get_activity(store, "a39")
        assert a39 is not None and a39.reads and a39.writes
