"""Regression tests for objective freshness: `STALE ARTIFACTS` producer lineage and `STALE TESTS` dedupe.

Covers:
1. `STALE ARTIFACTS` preserves exact `producer_act_id` and `producer_cmd` (including
   through repeated rebuilds, heredoc rebuilds, and artifact deletion), while keeping
   `activities.cmd` lossless in SQLite.
2. `STALE TESTS` deduplicates deterministically by `(framework, nodeid)` from
   `pf_plugins/test_parsers/` records with zero shell-string heuristics — re-running
   a test under different shell wrappers (`| tail -5` vs `time ... | tail -10`) clears
   staleness cleanly, and polyglot frameworks sharing a `nodeid` remain distinct.
3. `pf status`, `pf check`, and `pf impact` omit `STALE COMMANDS` / `FRESH COMMANDS`
   in both compact text and JSON outputs.
4. Read-only temp-copy replay verification on `TB4-R1-4.1-PF-006` and `TB4-R1-4.1-PF-005`.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder, get_activity
from pf_core.cli import PFCliDispatcher
from pf_core.observer import CommandObservation
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseResult
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View

OFFLINE_PF006_STATE = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-006/pf-state")
OFFLINE_PF005_STATE = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-005/pf-state")


def _make_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed"
    (seed / "submission").mkdir(parents=True)
    (seed / "tools").mkdir(parents=True)
    (seed / "configs").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "submission" / "jump_gen.py").write_text("JUMP = 1\n", encoding="utf-8")
    (seed / "submission" / "verify_local.py").write_text("VERIFY = 1\n", encoding="utf-8")
    (seed / "tools" / "check_traj.py").write_text("CHECK = 1\n", encoding="utf-8")
    (seed / "configs" / "visible.json").write_text('{"v": 1}\n', encoding="utf-8")
    (seed / "tests" / "test_jump.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    return seed


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


# ---------------------------------------------------------------------------
# 1. `STALE ARTIFACTS` keeps exact `producer_act_id` & `producer_cmd`
# ---------------------------------------------------------------------------


def test_stale_artifacts_preserve_exact_producer_lineage_across_rebuilds_and_deletion(
    tmp_path: Path,
) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w3", worker_id="w3")
        view = View(store, "w3")
        recorder = ActivityRecorder(store, "w3", boundary=view)
        engine = StalenessEngine(store, "w3")

        cmd1 = "cd /app && python submission/jump_gen.py configs/visible.json results 2>&1 | tail -5"
        s1 = recorder.begin_activity(cmd1, ".")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v1")
        recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py", "configs/visible.json"),
                write_paths=("results/jump.npz",),
                exit_code=0,
            ),
        )

        # Edit jump_gen.py -> v2: results/jump.npz@v1 becomes stale with exact producer a1 & cmd1.
        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 2\n")
        rep1 = engine.analyze()
        assert len(rep1.stale_artifacts) == 1
        art1 = rep1.stale_artifacts[0]
        assert art1.artifact_path == "results/jump.npz"
        assert art1.producer_act_id == "a1"
        assert art1.producer_cmd == cmd1
        assert art1.to_dict()["producer_act_id"] == "a1"
        assert art1.to_dict()["producer_cmd"] == cmd1

        # Rebuild via heredoc/wrapper -> fresh!
        cmd2 = (
            "cd /app && python - <<'EOF'\n"
            "open('/app/submission/jump_gen.py','w').write('JUMP = 2\\n')\n"
            "EOF\n"
            "cd /app && time python submission/jump_gen.py configs/visible.json results 2>&1 | tail -10"
        )
        s2 = recorder.begin_activity(cmd2, ".")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v2")
        recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py", "configs/visible.json"),
                write_paths=("results/jump.npz",),
                exit_code=0,
            ),
        )
        rep_fresh = engine.analyze()
        assert rep_fresh.is_fresh
        assert rep_fresh.stale_artifacts == ()

        imp_fresh = engine.impact(["submission/jump_gen.py"])
        assert [a.artifact_path for a in imp_fresh.fresh_artifacts] == ["results/jump.npz"]
        assert imp_fresh.fresh_artifacts[0].producer_act_id == "a2"
        assert imp_fresh.fresh_artifacts[0].producer_cmd == cmd2

        # Mutate jump_gen.py -> v3: results/jump.npz@v2 becomes stale with exact producer a2 & cmd2.
        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 3\n")
        rep2 = engine.analyze()
        assert len(rep2.stale_artifacts) == 1
        assert rep2.stale_artifacts[0].producer_act_id == "a2"
        assert rep2.stale_artifacts[0].producer_cmd == cmd2

        # Deleting the artifact removes it from STALE ARTIFACTS; workspace becomes fresh.
        view.unlink("results/jump.npz", pid=100)
        rep_del = engine.analyze()
        assert rep_del.stale_artifacts == ()
        assert rep_del.is_fresh

        # Underlying activities remain lossless in SQLite.
        loaded_a1 = get_activity(store, "a1")
        assert loaded_a1 is not None and loaded_a1.cmd == cmd1


# ---------------------------------------------------------------------------
# 2. `STALE TESTS` deterministic `(framework, nodeid)` dedupe
# ---------------------------------------------------------------------------


def test_stale_tests_deterministic_framework_nodeid_dedupe_without_shell_heuristics(
    tmp_path: Path,
) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # a1: pytest runs two cases under `| tail -5`.
        s1 = rec.begin_activity("pytest tests/test_jump.py -q 2>&1 | tail -5", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py", "tests/test_jump.py"),
                exit_code=0,
            ),
        )
        store.record_activity_test_cases(
            "a1",
            TestParseResult(
                act_id="a1",
                framework="pytest",
                cases=(
                    TestCaseOutcome(
                        nodeid="tests/test_jump.py::test_alpha",
                        status=TestCaseStatus.PASS,
                        file_path="tests/test_jump.py",
                    ),
                    TestCaseOutcome(
                        nodeid="tests/test_jump.py::test_beta",
                        status=TestCaseStatus.PASS,
                        file_path="tests/test_jump.py",
                    ),
                ),
            ),
        )

        # a2: second framework (`unittest`) happens to record the same nodeid `test_alpha`.
        s2 = rec.begin_activity("python -m unittest tests/test_jump.py", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py", "tests/test_jump.py"),
                exit_code=0,
            ),
        )
        store.record_activity_test_cases(
            "a2",
            TestParseResult(
                act_id="a2",
                framework="unittest",
                cases=(
                    TestCaseOutcome(
                        nodeid="tests/test_jump.py::test_alpha",
                        status=TestCaseStatus.PASS,
                        file_path="tests/test_jump.py",
                    ),
                ),
            ),
        )

        assert eng.analyze().is_fresh

        # Edit jump_gen.py -> v2: all 3 `(framework, nodeid)` entries become stale!
        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 2\n")
        rep_stale = eng.analyze()
        assert [(t.framework, t.nodeid) for t in rep_stale.stale_tests] == [
            ("pytest", "tests/test_jump.py::test_alpha"),
            ("unittest", "tests/test_jump.py::test_alpha"),
            ("pytest", "tests/test_jump.py::test_beta"),
        ]

        # Re-run ONLY pytest `test_alpha` under a completely different shell command wrapper ->
        # deterministically clears ONLY `("pytest", "tests/test_jump.py::test_alpha")` by `(framework, nodeid)`!
        s3 = rec.begin_activity("time python -m pytest -k test_alpha --tb=short 2>&1 | head -20", ".")
        rec.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py", "tests/test_jump.py"),
                exit_code=0,
            ),
        )
        store.record_activity_test_cases(
            "a3",
            TestParseResult(
                act_id="a3",
                framework="pytest",
                cases=(
                    TestCaseOutcome(
                        nodeid="tests/test_jump.py::test_alpha",
                        status=TestCaseStatus.PASS,
                        file_path="tests/test_jump.py",
                    ),
                ),
            ),
        )

        rep_partial = eng.analyze()
        assert [(t.framework, t.nodeid) for t in rep_partial.stale_tests] == [
            ("unittest", "tests/test_jump.py::test_alpha"),
            ("pytest", "tests/test_jump.py::test_beta"),
        ]

        imp = eng.impact(["submission/jump_gen.py"])
        assert [(t.framework, t.nodeid) for t in imp.stale_tests] == [
            ("unittest", "tests/test_jump.py::test_alpha"),
            ("pytest", "tests/test_jump.py::test_beta"),
        ]
        assert [(t.framework, t.nodeid) for t in imp.fresh_tests] == [
            ("pytest", "tests/test_jump.py::test_alpha"),
        ]

        # CLI `pf status`, `pf check`, and `pf impact` omit `STALE COMMANDS` / `FRESH COMMANDS` cleanly.
        runner = ValidationRunner(store, "w1", tmp_path / "ws", boundary=view)
        cli = PFCliDispatcher(runner)
        for argv in (["status"], ["check"], ["impact", "submission/jump_gen.py"]):
            resp = cli.dispatch(argv)
            assert resp.exit_code == 0
            assert "STALE COMMANDS" not in resp.stdout
            assert "FRESH COMMANDS" not in resp.stdout
            assert "stale_commands" not in resp.stdout
            assert "STALE TESTS (2):" in resp.stdout

            resp_json = cli.dispatch([*argv, "--json"])
            assert resp_json.exit_code == 0
            payload = json.loads(resp_json.stdout)
            assert "stale_commands" not in payload
            assert "stale_command_count" not in payload
            assert "fresh_commands" not in payload
            assert payload["stale_test_count"] == 2


# ---------------------------------------------------------------------------
# 3. Offline temp-copy replay on PF-006 and PF-005 (NEVER writes to runs/)
# ---------------------------------------------------------------------------


def test_offline_replay_pf006_and_pf005_temp_copies(tmp_path: Path) -> None:
    if not (OFFLINE_PF006_STATE / "store.sqlite3").is_file():
        pytest.skip(f"offline PF-006 fixture missing: {OFFLINE_PF006_STATE}")

    pf006_copy = tmp_path / "pf006-state"
    shutil.copytree(OFFLINE_PF006_STATE, pf006_copy)
    with Store(pf006_copy / "store.sqlite3") as store:
        for sess in ("w1", "w2", "w3"):
            rep = StalenessEngine(store, sess).analyze()
            assert rep.stale_artifacts == ()
            assert rep.is_fresh

    if not (OFFLINE_PF005_STATE / "store.sqlite3").is_file():
        return

    pf005_copy = tmp_path / "pf005-state"
    shutil.copytree(OFFLINE_PF005_STATE, pf005_copy)
    with Store(pf005_copy / "store.sqlite3") as store:
        rep_w1 = StalenessEngine(store, "w1").analyze()
        assert len(rep_w1.stale_artifacts) == 7
        for art in rep_w1.stale_artifacts:
            assert art.producer_act_id
            assert art.producer_cmd

        rep_w3 = StalenessEngine(store, "w3").analyze()
        assert rep_w3.stale_artifacts == ()
        assert rep_w3.is_fresh
