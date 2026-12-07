"""Unit and in-process View tests for `pf_core.activity`, `pf_core.staleness`, and `pf_core.validation`."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from pf_core.activity import ActivityRecorder, get_activity, list_activities
from pf_core.contracts import AccessMode, Tier, TraceEventFrame, TraceEventKind
from pf_core.observer import CommandObservation, RenameRecord
from pf_core.plugin_api import TestCaseStatus
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.validation import PfCommandDispatcher, ValidationRunner
from pf_core.view import View


def _make_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed"
    (seed / "submission").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)
    (seed / "submission" / "solve.py").write_text("VALUE = 1\n", encoding="utf-8")
    (seed / "config.toml").write_text("dt = 0.01\n", encoding="utf-8")
    return seed


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def test_activity_lifecycle_loggc_pruning_and_tier3_exclusion(tmp_path: Path) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)

        scope = recorder.begin_activity("python3 submission/solve.py", ".")
        assert scope.act_id == "a1"

        # Inside command window: write binary artifact, ephemeral temp file (create+unlink),
        # `.tmp -> rename`, and Tier 3 scratch files (`__pycache__/*.pyc`, `*.swp`).
        _write_via_view(view, "results/walk.npz.tmp", b"PK\x03\x04\x00walk-v1")
        view.rename("results/walk.npz.tmp", "results/walk.npz", pid=100)
        _write_via_view(view, "tmp_scratch_1234", b"ephemeral")
        view.unlink("tmp_scratch_1234", pid=100)
        view.create("submission/__pycache__", stat.S_IFDIR | 0o755, pid=100)
        _write_via_view(view, "submission/__pycache__/solve.cpython-313.pyc", b"\x00pyc")
        _write_via_view(view, "submission/solve.py.swp", b"swap")

        obs = CommandObservation(
            attempt_id=scope.act_id,
            cmd="python3 submission/solve.py",
            cwd="/app",
            read_paths=(
                "submission/solve.py",
                "tmp_scratch_1234",
                "submission/__pycache__/solve.cpython-313.pyc",
            ),
            write_paths=(
                "results/walk.npz.tmp",
                "tmp_scratch_1234",
                "submission/__pycache__/solve.cpython-313.pyc",
                "submission/solve.py.swp",
            ),
            renamed_paths=(RenameRecord(src="results/walk.npz.tmp", dst="results/walk.npz"),),
            unlinked_paths=("tmp_scratch_1234",),
            exit_code=0,
            duration_ms=42,
        )
        rec = recorder.finish_activity(scope, observation=obs)

        assert rec.act_id == "a1"
        assert rec.exit_code == 0
        assert rec.duration_ms == 42
        assert rec.read_handles == ("submission/solve.py@v1",)
        assert rec.write_handles == ("results/walk.npz@v1",)
        assert rec.writes[0].tier == Tier.ARTIFACT
        assert "tmp_scratch_1234" in rec.pruned_ephemeral_paths
        assert "results/walk.npz.tmp" in rec.pruned_ephemeral_paths
        assert "submission/__pycache__/solve.cpython-313.pyc" in rec.excluded_scratch_paths
        assert "submission/solve.py.swp" in rec.excluded_scratch_paths

        # Verify SQLite persistence and zero ephemeral/Tier-3 leakage.
        loaded = get_activity(store, "a1")
        assert loaded is not None
        assert loaded.read_handles == ("submission/solve.py@v1",)
        assert loaded.write_handles == ("results/walk.npz@v1",)
        assert store.db.execute("SELECT COUNT(*) FROM pf_activity_reads WHERE path LIKE '%tmp%' OR path LIKE '%pyc%'").fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM pf_activity_writes WHERE path LIKE '%tmp%' OR path LIKE '%swp%'").fetchone()[0] == 0
        assert len(list_activities(store, "w1")) == 1


def test_cross_command_dynamic_tier2_promotion_and_source_guardrail(tmp_path: Path) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)

        # Command A creates:
        # 1) UTF-8 extensionless executable script `solver` (initially Tier 1!)
        # 2) UTF-8 intermediate `stage1.dat` (initially Tier 1!)
        # 3) Normal Python source `submission/helper.py` (must STAY Tier 1!)
        scope_a = recorder.begin_activity("build-stage1", ".")
        _write_via_view(view, "solver", b"#!/bin/sh\necho ok\n", mode=0o755)
        _write_via_view(view, "stage1.dat", b"1.0,2.0,3.0\n")
        _write_via_view(view, "submission/helper.py", b"def f(): return 1\n")
        obs_a = CommandObservation(
            read_paths=("submission/solve.py",),
            write_paths=("solver", "stage1.dat", "submission/helper.py"),
            exit_code=0,
            duration_ms=10,
        )
        rec_a = recorder.finish_activity(scope_a, observation=obs_a)
        assert {w.path: w.tier for w in rec_a.writes} == {
            "solver": Tier.SOURCE,
            "stage1.dat": Tier.SOURCE,
            "submission/helper.py": Tier.SOURCE,
        }

        # Command B executes `solver`, reads `stage1.dat` and `submission/helper.py`, writes `results/final.npz`.
        scope_b = recorder.begin_activity("./solver", ".")
        _write_via_view(view, "results/final.npz", b"PK\x03\x04\x00final-v1")
        obs_b = CommandObservation(
            read_paths=("stage1.dat", "submission/helper.py"),
            exec_paths=("solver",),
            write_paths=("results/final.npz",),
            exit_code=0,
            duration_ms=15,
        )
        rec_b = recorder.finish_activity(scope_b, observation=obs_b)

        # `solver` and `stage1.dat` dynamically promoted to Tier 2 CAS; `submission/helper.py` stays Tier 1!
        assert set(rec_b.promoted_to_tier2) == {"solver", "stage1.dat"}
        assert set(rec_b.linked_cross_command_artifacts) == {"solver", "stage1.dat"}
        tiers_in_db = {
            path: store.versions_for_path(path)[-1]["tier"]
            for path in ("solver", "stage1.dat", "submission/helper.py")
        }
        assert tiers_in_db == {
            "solver": int(Tier.ARTIFACT),
            "stage1.dat": int(Tier.ARTIFACT),
            "submission/helper.py": int(Tier.SOURCE),
        }
        # Promoted Tier 2 content is materialized in host CAS and readable via Store.
        solver_v = store.versions_for_path("solver")[-1]
        assert store.cas.contains(solver_v["sha256"])
        assert store.live_content("w1", "solver") == b"#!/bin/sh\necho ok\n"

        # Sticky promotion on rebuild: Command A2 overwrites `stage1.dat` with new UTF-8 -> remains Tier 2!
        scope_a2 = recorder.begin_activity("build-stage1", ".")
        _write_via_view(view, "stage1.dat", b"4.0,5.0,6.0\n")
        rec_a2 = recorder.finish_activity(
            scope_a2,
            observation=CommandObservation(read_paths=("submission/solve.py",), write_paths=("stage1.dat",), exit_code=0),
        )
        assert rec_a2.writes[0].tier == Tier.ARTIFACT
        assert store.versions_for_path("stage1.dat")[-1]["tier"] == int(Tier.ARTIFACT)


def test_direct_transitive_staleness_idempotent_rebuild_and_cross_session(tmp_path: Path) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        # a1: reads submission/solve.py@v1 -> writes solver@v1 (binary ELF -> Tier 2)
        s1 = recorder.begin_activity("gcc -o solver submission/solve.py", ".")
        _write_via_view(view, "solver", b"\x7fELF\x02\x01v1", mode=0o755)
        recorder.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("submission/solve.py",), write_paths=("solver",), exit_code=0),
        )

        # a2: executes solver@v1 -> writes results/walk.npz@v1
        s2 = recorder.begin_activity("./solver --gait walk", ".")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        recorder.finish_activity(
            s2,
            observation=CommandObservation(exec_paths=("solver",), write_paths=("results/walk.npz",), exit_code=0),
        )

        assert engine.analyze().is_fresh

        # Edit submission/solve.py to v2 -> solver is directly stale, results/walk.npz is transitively stale!
        _write_via_view(view, "submission/solve.py", b"VALUE = 2\n")
        rep = engine.analyze()
        assert not rep.is_fresh
        by_art = {a.artifact_path: a for a in rep.stale_artifacts}
        assert set(by_art) == {"solver", "results/walk.npz"}
        assert by_art["solver"].format_compact() == "solver@v1 (from submission/solve.py@v1, now @v2)"
        assert by_art["solver"].producer_act_id == "a1"
        assert by_art["solver"].producer_cmd == "gcc -o solver submission/solve.py"
        assert by_art["solver"].to_contract_records()[0].format_compact() == "solver@v1 (from submission/solve.py@v1, now @v2)"
        assert by_art["results/walk.npz"].is_transitive
        assert by_art["results/walk.npz"].transitive_via == ("solver",)
        assert by_art["results/walk.npz"].producer_act_id == "a2"
        assert by_art["results/walk.npz"].producer_cmd == "./solver --gait walk"

        imp = engine.impact(["solve.py"], cwd="submission")
        assert {a.artifact_path for a in imp.stale_artifacts} == {"solver", "results/walk.npz"}

        # Rebuild solver -> v2; solver becomes fresh, results/walk.npz becomes DIRECTLY stale (from solver@v1, now @v2).
        s3 = recorder.begin_activity("gcc -o solver submission/solve.py", ".")
        _write_via_view(view, "solver", b"\x7fELF\x02\x01v2", mode=0o755)
        recorder.finish_activity(
            s3,
            observation=CommandObservation(read_paths=("submission/solve.py",), write_paths=("solver",), exit_code=0),
        )
        rep2 = engine.analyze()
        assert [a.artifact_path for a in rep2.stale_artifacts] == ["results/walk.npz"]
        assert rep2.stale_artifacts[0].format_compact() == "results/walk.npz@v1 (from solver@v1, now @v2)"
        assert rep2.stale_artifacts[0].producer_act_id == "a2"
        assert rep2.stale_artifacts[0].producer_cmd == "./solver --gait walk"

        # Deterministic byte-identical rebuild of results/walk.npz (same bytes -> CPR no-op, still @v1,
        # but explicit O_TRUNC write updates producer to a4 reading solver@v2 -> clears staleness!).
        s4 = recorder.begin_activity("./solver --gait walk", ".")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        trunc_ev = TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=1,
            pid=100,
            path="/app/results/walk.npz",
            mode=AccessMode.TRUNCATE,
        )
        recorder.finish_activity(
            s4,
            observation=CommandObservation(exec_paths=("solver",), write_paths=("results/walk.npz",), exit_code=0),
            events=(trunc_ev,),
            workspace_root="/app",
        )
        assert engine.analyze().is_fresh

        # Publish to trunk and verify cross-session staleness in Worker 2!
        pub2 = store.publish_trunk("w1", "publish solver and walk.npz")
        store.dispatch("w2", worker_id="w2", publication=pub2)
        view2 = View(store, "w2")
        _write_via_view(view2, "submission/solve.py", b"VALUE = 3\n")
        rep_w2 = StalenessEngine(store, "w2").analyze()
        assert {a.artifact_path for a in rep_w2.stale_artifacts} == {"solver", "results/walk.npz"}


def test_inplace_edit_does_not_self_invalidate_and_deleted_input_drift(tmp_path: Path) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        # In-place read-modify-write of submission/solve.py (e.g. `sed -i`): must NOT mark itself stale!
        s1 = recorder.begin_activity("sed -i 's/1/2/' submission/solve.py", ".")
        _write_via_view(view, "submission/solve.py", b"VALUE = 2\n")
        recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("submission/solve.py",),
                exit_code=0,
            ),
        )
        assert engine.analyze().is_fresh

        # Produce artifact from config.toml@v1, then delete config.toml -> deleted drift reported cleanly.
        s2 = recorder.begin_activity("gen", ".")
        _write_via_view(view, "results/out.npz", b"PK\x03\x04\x00out")
        recorder.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("config.toml",), write_paths=("results/out.npz",), exit_code=0),
        )
        view.unlink("config.toml", pid=100)
        rep = engine.analyze()
        assert len(rep.stale_artifacts) == 1
        assert rep.stale_artifacts[0].format_compact() == "results/out.npz@v1 (from config.toml@v1, now deleted)"


def test_axi_dispatcher_flags_help_and_json(tmp_path: Path) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        runner = ValidationRunner(store, "w1", tmp_path / "fake-ws")
        dispatcher = PfCommandDispatcher(runner)

        # Bare `pf` shows live status (AXI content-first)
        r_bare = dispatcher.dispatch([])
        assert r_bare.exit_code == 0
        assert "session: w1" in r_bare.stdout
        assert "STALE ARTIFACTS: none" in r_bare.stdout
        assert "stale_tests: 0" in r_bare.stdout
        assert "STALE COMMANDS" not in r_bare.stdout

        # JSON output
        r_json = dispatcher.dispatch(["status", "--json"])
        assert r_json.exit_code == 0
        data = json.loads(r_json.stdout)
        assert data["session_id"] == "w1"
        assert data["fresh"] is True
        assert "stale_commands" not in data
        assert "stale_command_count" not in data

        # Subcommand --help
        for sub in ("status", "impact", "check", "run"):
            r_h = dispatcher.dispatch([sub, "--help"])
            assert r_h.exit_code == 0
            assert f"usage: pf {sub}" in r_h.stdout

        # Unknown flag rejected with exit code 2 + actionable help (AXI §6)
        r_bad_flag = dispatcher.dispatch(["status", "--bogus"])
        assert r_bad_flag.exit_code == 2
        assert "error:" in r_bad_flag.stdout
        assert "usage: pf status" in r_bad_flag.stdout

        r_bad_cmd = dispatcher.dispatch(["nonexistent"])
        assert r_bad_cmd.exit_code == 2
        assert "unknown command" in r_bad_cmd.stdout

        r_bad_run = dispatcher.dispatch(["run", "--nope", "echo", "hi"])
        assert r_bad_run.exit_code == 2
        assert "unknown flag" in r_bad_run.stdout


def test_staleness_bidirectional_file_and_case_test_overrides(tmp_path: Path) -> None:
    seed = tmp_path / "seed_js"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "src" / "submit.ts").write_text("export const v = 1;\n", encoding="utf-8")
    (seed / "tests" / "pipeline.test.ts").write_text("// pipeline tests\n", encoding="utf-8")
    (seed / "tests" / "other.test.ts").write_text("// other tests\n", encoding="utf-8")
    (seed / "tests" / "broken.test.ts").write_text("// broken tests\n", encoding="utf-8")
    (seed / "tests" / "err.test.ts").write_text("// err tests\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        # 1) Case-level FAIL in tests/pipeline.test.ts and tests/other.test.ts (mirrors a83).
        s1 = recorder.begin_activity("cd /app && timeout 900 npm test 2>&1 | tail -30", ".")
        recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/submit.ts", "tests/pipeline.test.ts", "tests/other.test.ts"),
                exit_code=0,
            ),
            stdout=(
                " ❯ tests/pipeline.test.ts  (30 tests | 1 failed) 152ms\n"
                "   ❯ tests/pipeline.test.ts > batch > rejects contradictory\n"
                "     → ENOENT: submission.json\n"
                " ❯ tests/other.test.ts  (2 tests | 1 failed) 40ms\n"
                "   ❯ tests/other.test.ts > suite > other fail\n"
                "     → AssertionError: boom\n"
                " Test Files  2 failed (2)\n"
                "   Duration  1.50s\n"
            ),
        )

        # Edit src/submit.ts -> both case-level FAILs become stale.
        _write_via_view(view, "src/submit.ts", b"export const v = 2;\n")
        rep1 = engine.analyze()
        assert {st.nodeid for st in rep1.stale_tests} == {
            "tests/pipeline.test.ts::batch > rejects contradictory",
            "tests/other.test.ts::suite > other fail",
        }

        # 2) Direction A: Later file-level PASS for tests/pipeline.test.ts (mirrors a137) clears its earlier case-level FAIL,
        # while leaving tests/other.test.ts::suite > other fail intact.
        s2 = recorder.begin_activity("cd /app && timeout 900 npm test 2>&1 | tail -25", ".")
        recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("src/submit.ts", "tests/pipeline.test.ts"),
                exit_code=0,
            ),
            stdout=(
                " ✓ tests/pipeline.test.ts  (30 tests) 190ms\n"
                " Test Files  1 passed (1)\n"
                "   Duration  1.20s\n"
            ),
        )
        rep2 = engine.analyze()
        assert {st.nodeid for st in rep2.stale_tests} == {"tests/other.test.ts::suite > other fail"}

        # Edit src/submit.ts -> now tests/pipeline.test.ts (file-level PASS from a2) becomes stale, NOT a1's case-level FAIL.
        _write_via_view(view, "src/submit.ts", b"export const v = 3;\n")
        rep3 = engine.analyze()
        by_nid3 = {st.nodeid: st for st in rep3.stale_tests}
        assert "tests/pipeline.test.ts" in by_nid3
        assert by_nid3["tests/pipeline.test.ts"].last_status == TestCaseStatus.PASS
        assert "tests/pipeline.test.ts::batch > rejects contradictory" not in by_nid3

        # 3) Direction B (PASS -> case-level): Later case-level FAIL for tests/pipeline.test.ts clears earlier file-level PASS.
        s3 = recorder.begin_activity("cd /app && npx vitest run tests/pipeline.test.ts", ".")
        recorder.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("src/submit.ts", "tests/pipeline.test.ts"),
                exit_code=1,
            ),
            stdout=(
                " FAIL  tests/pipeline.test.ts > batch > new regression\n"
                "AssertionError: expected 3 to be 2\n"
                " Test Files  1 failed (1)\n"
                "   Duration  0.90s\n"
            ),
        )
        _write_via_view(view, "src/submit.ts", b"export const v = 4;\n")
        rep4 = engine.analyze()
        nids4 = {st.nodeid for st in rep4.stale_tests}
        assert "tests/pipeline.test.ts" not in nids4
        assert "tests/pipeline.test.ts::batch > new regression" in nids4

        # 4) Direction B (file-level FAIL -> case-level PASS) & (file-level ERROR -> case-level FAIL) + non-clobber on file-level FAIL.
        s4 = recorder.begin_activity("cd /app && npm test", ".")
        recorder.finish_activity(
            s4,
            observation=CommandObservation(read_paths=("src/submit.ts", "tests/broken.test.ts"), exit_code=1),
            stdout=" × tests/broken.test.ts  (0 tests)\n Test Files  1 failed (1)\n   Duration  0.50s\n",
        )
        s5 = recorder.begin_activity("cd /app && npx vitest run tests/broken.test.ts", ".")
        recorder.finish_activity(
            s5,
            observation=CommandObservation(read_paths=("src/submit.ts", "tests/broken.test.ts"), exit_code=0),
            stdout=" ✓ tests/broken.test.ts > suite > now works 5ms\n",
        )
        # Jest file-level ERROR -> later Jest case-level FAIL clears file-level ERROR; also cross-framework isolation.
        s6 = recorder.begin_activity("cd /app && npx jest tests/err.test.ts", ".")
        recorder.finish_activity(
            s6,
            observation=CommandObservation(read_paths=("src/submit.ts", "tests/err.test.ts"), exit_code=1),
            stderr="FAIL tests/err.test.ts\n  Test suite failed to run\nTest Suites: 1 failed, 1 total\nTests: 0 total\n",
        )
        s7 = recorder.begin_activity("cd /app && npx jest --verbose tests/err.test.ts", ".")
        recorder.finish_activity(
            s7,
            observation=CommandObservation(read_paths=("src/submit.ts", "tests/err.test.ts"), exit_code=1),
            stderr="FAIL tests/err.test.ts\n  Suite\n    ✕ fails cleanly (2 ms)\nTest Suites: 1 failed, 1 total\nTests: 1 failed, 1 total\n",
        )
        # File-level FAIL on tests/pipeline.test.ts does NOT clear earlier case-level FAIL on tests/pipeline.test.ts.
        s8 = recorder.begin_activity("cd /app && npm test", ".")
        recorder.finish_activity(
            s8,
            observation=CommandObservation(read_paths=("src/submit.ts", "tests/pipeline.test.ts"), exit_code=1),
            stdout=" × tests/pipeline.test.ts  (0 tests)\n Test Files  1 failed (1)\n   Duration  0.40s\n",
        )
        # Different framework (jest) file-level PASS on tests/other.test.ts must NOT clear vitest case-level FAIL.
        s9 = recorder.begin_activity("cd /app && npx jest tests/other.test.ts", ".")
        recorder.finish_activity(
            s9,
            observation=CommandObservation(read_paths=("src/submit.ts", "tests/other.test.ts"), exit_code=0),
            stderr="PASS tests/other.test.ts\nTest Suites: 1 passed, 1 total\nTests: 1 passed, 1 total\n",
        )

        _write_via_view(view, "src/submit.ts", b"export const v = 5;\n")
        rep5 = engine.analyze()
        keys5 = {(st.framework, st.nodeid) for st in rep5.stale_tests}
        # File-level FAIL on broken.test.ts was cleared by case-level PASS:
        assert ("vitest", "tests/broken.test.ts") not in keys5
        assert ("vitest", "tests/broken.test.ts::suite > now works") in keys5
        # File-level ERROR on err.test.ts was cleared by case-level FAIL:
        assert ("jest", "tests/err.test.ts") not in keys5
        assert ("jest", "tests/err.test.ts::Suite > fails cleanly") in keys5
        # Later file-level FAIL did NOT clear earlier case-level record:
        assert ("vitest", "tests/pipeline.test.ts::batch > new regression") in keys5
        assert ("vitest", "tests/pipeline.test.ts") in keys5
        # Cross-framework isolation: jest PASS did NOT clear vitest FAIL on tests/other.test.ts:
        assert ("vitest", "tests/other.test.ts::suite > other fail") in keys5
        assert ("jest", "tests/other.test.ts") in keys5


def test_stale_tests_exclude_sibling_test_file_drifts(tmp_path: Path) -> None:
    """In a multi-file test run, sibling test file drifts must not leak into unrelated test cases."""
    seed = tmp_path / "seed_sibling"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "src" / "output.ts").write_text("export const out = 1;\n", encoding="utf-8")
    (seed / "tests" / "helper.ts").write_text("export const h = 1;\n", encoding="utf-8")
    (seed / "tests" / "core.test.ts").write_text("// core\n", encoding="utf-8")
    (seed / "tests" / "output.test.ts").write_text("// output\n", encoding="utf-8")
    (seed / "tests" / "form.test.tsx").write_text("// form\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        # Multi-file npm test reads src/output.ts, shared helper, and all three test files.
        s1 = recorder.begin_activity("cd /app && npm test", ".")
        recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=(
                    "src/output.ts",
                    "tests/helper.ts",
                    "tests/core.test.ts",
                    "tests/output.test.ts",
                    "tests/form.test.tsx",
                ),
                exit_code=0,
            ),
            stdout=(
                " ✓ tests/core.test.ts  (10 tests) 12ms\n"
                " ✓ tests/output.test.ts  (8 tests) 10ms\n"
                " ✓ tests/form.test.tsx  (4 tests) 90ms\n"
                " Test Files  3 passed (3)\n"
                "   Duration  1.10s\n"
            ),
        )

        # 1) Edit BOTH src/output.ts AND tests/output.test.ts (mirrors TB4-R2-3.2-PF-002 w3/a76).
        _write_via_view(view, "src/output.ts", b"export const out = 2;\n")
        _write_via_view(view, "tests/output.test.ts", b"// output v2\n")

        rep1 = engine.analyze()
        by_id1 = {st.nodeid: st for st in rep1.stale_tests}
        assert set(by_id1) == {"tests/core.test.ts", "tests/output.test.ts", "tests/form.test.tsx"}
        assert {d.input_path for d in by_id1["tests/core.test.ts"].direct_drifts} == {"src/output.ts"}
        assert {d.input_path for d in by_id1["tests/form.test.tsx"].direct_drifts} == {"src/output.ts"}
        assert {d.input_path for d in by_id1["tests/output.test.ts"].direct_drifts} == {
            "src/output.ts",
            "tests/output.test.ts",
        }
        assert "tests/output.test.ts" not in by_id1["tests/core.test.ts"].format_compact()

        # Re-run tests/output.test.ts -> output.test.ts becomes fresh; core/form still blame only src/output.ts.
        s2 = recorder.begin_activity("cd /app && npx vitest run tests/output.test.ts", ".")
        recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("src/output.ts", "tests/helper.ts", "tests/output.test.ts"),
                exit_code=0,
            ),
            stdout=(
                " ✓ tests/output.test.ts  (8 tests) 10ms\n"
                " Test Files  1 passed (1)\n"
                "   Duration  0.80s\n"
            ),
        )
        rep2 = engine.analyze()
        by_id2 = {st.nodeid: st for st in rep2.stale_tests}
        assert set(by_id2) == {"tests/core.test.ts", "tests/form.test.tsx"}
        assert {d.input_path for d in by_id2["tests/core.test.ts"].direct_drifts} == {"src/output.ts"}
        assert {d.input_path for d in by_id2["tests/core.test.ts"].root_drifts} == {"src/output.ts"}

        # 2) impact() on fresh multi-file tests excludes sibling test files from via_paths.
        s3 = recorder.begin_activity("cd /app && npm test", ".")
        recorder.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=(
                    "src/output.ts",
                    "tests/helper.ts",
                    "tests/core.test.ts",
                    "tests/output.test.ts",
                    "tests/form.test.tsx",
                ),
                exit_code=0,
            ),
            stdout=(
                " ✓ tests/core.test.ts  (10 tests) 12ms\n"
                " ✓ tests/output.test.ts  (8 tests) 10ms\n"
                " ✓ tests/form.test.tsx  (4 tests) 90ms\n"
                " Test Files  3 passed (3)\n"
                "   Duration  1.10s\n"
            ),
        )
        imp = engine.impact(["src/output.ts", "tests/output.test.ts"])
        fresh_by_id = {ft.nodeid: ft for ft in imp.fresh_tests}
        assert set(fresh_by_id) == {"tests/core.test.ts", "tests/output.test.ts", "tests/form.test.tsx"}
        assert fresh_by_id["tests/core.test.ts"].via_paths == ("src/output.ts",)
        assert fresh_by_id["tests/output.test.ts"].via_paths == ("src/output.ts", "tests/output.test.ts")

        # 3) Editing two sibling test files (no source change) blames each test only for itself.
        _write_via_view(view, "tests/core.test.ts", b"// core v2\n")
        _write_via_view(view, "tests/output.test.ts", b"// output v3\n")
        rep3 = engine.analyze()
        by_id3 = {st.nodeid: st for st in rep3.stale_tests}
        assert set(by_id3) == {"tests/core.test.ts", "tests/output.test.ts"}
        assert {d.input_path for d in by_id3["tests/core.test.ts"].direct_drifts} == {"tests/core.test.ts"}
        assert {d.input_path for d in by_id3["tests/output.test.ts"].direct_drifts} == {"tests/output.test.ts"}

        # 4) Shared non-case helper file (tests/helper.ts) still invalidates all tests in the suite.
        _write_via_view(view, "tests/helper.ts", b"export const h = 2;\n")
        rep4 = engine.analyze()
        by_id4 = {st.nodeid: st for st in rep4.stale_tests}
        assert set(by_id4) == {"tests/core.test.ts", "tests/output.test.ts", "tests/form.test.tsx"}
        assert "tests/helper.ts" in {d.input_path for d in by_id4["tests/form.test.tsx"].direct_drifts}
        assert "tests/core.test.ts" not in {d.input_path for d in by_id4["tests/form.test.tsx"].direct_drifts}

