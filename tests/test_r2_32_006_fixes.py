"""Regression tests for TB4-R2-3.2-006 fixes:

1. Unfiltered partial-failure reruns (Vitest / Jest / Pytest) supersede stale earlier
   failing test cases from the same file that now pass silently in summary output,
   while filtered/early-bail runs (`-t`, `--testNamePattern`, `:line`, `-k`, `::case`,
   `-x`, `--bail`) preserve non-executed cases.
2. `pf status` truncates `RECENT DEAD-ENDS` target_paths to 3 paths + `(+N more)` in
   default compact view while expanding all paths under `--all` and keeping full arrays
   in `--json`.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import DEFAULT_STATUS_DEAD_END_PATHS_LIMIT, format_status_text
from pf_core.dead_ends import discard
from pf_core.observer import CommandObservation, ExecutionUnitSummary
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseContext, TestParseResult
from pf_core.staleness import StalenessEngine, StalenessReport
from pf_core.store import Store
from pf_core.validation import StatusReport, ValidationRunner
from pf_core.view import View
from pf_plugins.test_parsers.js_tests import JestParserPlugin, VitestParserPlugin
from pf_plugins.test_parsers.python_tests import PytestParserPlugin


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def _make_ts_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "src" / "payload.ts").write_text("export const v = 1;\n", encoding="utf-8")
    (seed / "tests" / "pipeline.test.ts").write_text("// pipeline tests\n", encoding="utf-8")
    (seed / "tests" / "test_py.py").write_text("# py tests\n", encoding="utf-8")
    return seed


# ---------------------------------------------------------------------------
# 1. Partial-failure rerun superseding in Vitest / Jest / Pytest
# ---------------------------------------------------------------------------


def test_vitest_unfiltered_partial_failure_supersedes_fixed_cases(tmp_path: Path) -> None:
    """Reproduces PF-006 a77 (4 fails) -> a85 (1 fail, 28 passed) -> edit src -> only 1 stale."""
    seed = _make_ts_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w2", worker_id="w2")
        view = View(store, "w2")
        rec = ActivityRecorder(store, "w2", boundary=view)
        eng = StalenessEngine(store, "w2")

        # a1 (mirrors PF-006 a77): 4 failing cases out of 29 in tests/pipeline.test.ts.
        out_4_fails = (
            "⎯⎯⎯⎯⎯⎯⎯ Failed Tests 4 ⎯⎯⎯⎯⎯⎯⎯\n"
            " FAIL  tests/pipeline.test.ts > suite > preserves customer text\n"
            "AssertionError: expected trimmed to be untrimmed\n"
            " FAIL  tests/pipeline.test.ts > suite > promotes incomplete lead\n"
            "AssertionError: expected false to be true\n"
            " FAIL  tests/pipeline.test.ts > suite > preserves custom sources\n"
            "AssertionError: expected [] to have length 1\n"
            " FAIL  tests/pipeline.test.ts > suite > applies batch atomically\n"
            "AssertionError: expected false to be true\n"
            "      Tests  4 failed | 25 passed (29)\n"
        )
        s1 = rec.begin_activity("cd /app && npx vitest run tests/pipeline.test.ts", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/payload.ts", "tests/pipeline.test.ts"),
                exit_code=1,
            ),
            stdout=out_4_fails,
        )

        # Edit src/payload.ts -> v2 (fixes 3 of the 4 failures).
        _write_via_view(view, "src/payload.ts", b"export const v = 2;\n")
        assert len(eng.analyze().stale_tests) == 4

        # a2 (mirrors PF-006 a85): unfiltered full-file rerun -> only 1 failure left.
        out_1_fail = (
            "⎯⎯⎯⎯⎯⎯⎯ Failed Tests 1 ⎯⎯⎯⎯⎯⎯⎯\n"
            " FAIL  tests/pipeline.test.ts > suite > preserves customer text\n"
            "AssertionError: expected trimmed to be untrimmed\n"
            "      Tests  1 failed | 28 passed (29)\n"
        )
        s2 = rec.begin_activity("cd /app && npx vitest run tests/pipeline.test.ts", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("src/payload.ts", "tests/pipeline.test.ts"),
                exit_code=1,
            ),
            stdout=out_1_fail,
        )

        # Immediately after a2, workspace is fresh (all 3 fixed cases were superseded!).
        rep_after_a2 = eng.analyze()
        assert rep_after_a2.stale_tests == ()
        assert rep_after_a2.is_fresh

        # Edit src/payload.ts -> v3: ONLY the 1 remaining failing case becomes stale (NOT the 3 fixed ones!).
        _write_via_view(view, "src/payload.ts", b"export const v = 3;\n")
        rep_after_v3 = eng.analyze()
        assert [(t.nodeid, t.act_id, t.last_status) for t in rep_after_v3.stale_tests] == [
            ("tests/pipeline.test.ts::suite > preserves customer text", "a2", TestCaseStatus.FAIL),
        ]

        # Re-read from store to confirm `file_complete` persisted round-trip.
        loaded_a2 = store.get_activity_test_cases("a2")
        assert loaded_a2 is not None
        assert len(loaded_a2.cases) == 1
        assert loaded_a2.cases[0].file_complete is True


def test_vitest_filtered_partial_rerun_preserves_other_failing_cases(tmp_path: Path) -> None:
    """Filtered runs (`-t`, `--testNamePattern`, `--bail`, `file:line`) do NOT drop unexecuted cases."""
    seed = _make_ts_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w2", worker_id="w2")
        view = View(store, "w2")
        rec = ActivityRecorder(store, "w2", boundary=view)
        eng = StalenessEngine(store, "w2")

        s1 = rec.begin_activity("npx vitest run tests/pipeline.test.ts", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/payload.ts", "tests/pipeline.test.ts"),
                exit_code=1,
            ),
            stdout=(
                " FAIL  tests/pipeline.test.ts > suite > alpha\n"
                " FAIL  tests/pipeline.test.ts > suite > beta\n"
                "      Tests  2 failed (2)\n"
            ),
        )

        _write_via_view(view, "src/payload.ts", b"export const v = 2;\n")

        # Re-run ONLY `alpha` via `-t alpha`: `beta` was never re-run and must remain stale from a1!
        s2 = rec.begin_activity('npx vitest run tests/pipeline.test.ts -t "alpha"', ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("src/payload.ts", "tests/pipeline.test.ts"),
                exit_code=1,
            ),
            stdout=(
                " FAIL  tests/pipeline.test.ts > suite > alpha\n"
                "      Tests  1 failed | 1 skipped (2)\n"
            ),
        )
        rep = eng.analyze()
        assert [(t.nodeid, t.act_id) for t in rep.stale_tests] == [
            ("tests/pipeline.test.ts::suite > beta", "a1"),
        ]

        # Parser flag matrix: unit-level and command-level filter detection.
        vitest = VitestParserPlugin()
        sample_out = (
            " FAIL  tests/pipeline.test.ts > suite > alpha\n"
            " Test Files  1 failed (1)\n"
            "      Tests  1 failed (1)\n"
            "   Duration  0.50s\n"
        )
        for filtered_cmd in (
            'npx vitest run tests/pipeline.test.ts -t "alpha"',
            "npx vitest run --testNamePattern=alpha tests/pipeline.test.ts",
            "npx vitest run --bail 1 tests/pipeline.test.ts",
            "npx vitest run tests/pipeline.test.ts:42",
            "npm test -- -t alpha",
        ):
            res = vitest.parse(TestParseContext(act_id="f1", cmd=filtered_cmd, stdout=sample_out))
            assert res is not None and res.cases[0].file_complete is False, filtered_cmd

        unit_unfiltered = ExecutionUnitSummary(
            unit_id=1,
            exec_path="/usr/bin/node",
            argv=("node", "/app/node_modules/.bin/vitest", "run", "tests/pipeline.test.ts"),
            is_terminal=True,
        )
        res_u1 = vitest.parse_unit(unit_unfiltered, TestParseContext(act_id="u1", cmd="npm test", stdout=sample_out))
        assert res_u1 is not None and res_u1.cases[0].file_complete is True

        unit_filtered = ExecutionUnitSummary(
            unit_id=2,
            exec_path="/usr/bin/node",
            argv=("node", "/app/node_modules/.bin/vitest", "run", "-t", "alpha", "tests/pipeline.test.ts"),
            is_terminal=True,
        )
        res_u2 = vitest.parse_unit(unit_filtered, TestParseContext(act_id="u2", cmd="npm test", stdout=sample_out))
        assert res_u2 is not None and res_u2.cases[0].file_complete is False


def test_jest_and_pytest_file_complete_superseding_and_filtering(tmp_path: Path) -> None:
    """Jest and Pytest mirror the same unfiltered-supersedes / filtered-preserves contract."""
    jest = JestParserPlugin()
    jest_out = (
        "FAIL tests/pipeline.test.ts\n"
        "  Suite\n"
        "    ✕ fails one (5 ms)\n"
        "Test Suites: 1 failed, 1 total\n"
        "Tests:       1 failed, 1 total\n"
    )
    assert jest.parse(TestParseContext(act_id="j1", cmd="npx jest tests/pipeline.test.ts", stderr=jest_out)).cases[
        0
    ].file_complete is True
    assert jest.parse(
        TestParseContext(act_id="j2", cmd="npx jest tests/pipeline.test.ts -t fails", stderr=jest_out)
    ).cases[0].file_complete is False

    py = PytestParserPlugin()
    py_out = "FAILED tests/test_py.py::test_alpha - AssertionError: boom\n"
    assert py.parse(TestParseContext(act_id="p1", cmd="pytest tests/test_py.py", stdout=py_out)).cases[
        0
    ].file_complete is True
    for filtered_py in (
        "pytest -k test_alpha tests/test_py.py",
        "pytest -m slow tests/test_py.py",
        "pytest -x tests/test_py.py",
        "pytest -qx tests/test_py.py",
        "pytest --maxfail=1 tests/test_py.py",
        "pytest tests/test_py.py::test_alpha",
    ):
        res = py.parse(TestParseContext(act_id="p2", cmd=filtered_py, stdout=py_out))
        assert res is not None and res.cases[0].file_complete is False, filtered_py

    # End-to-end pytest partial failure -> fix 1 -> rerun unfiltered -> only remaining failure tracked.
    seed = _make_ts_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("pytest tests/test_py.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("tests/test_py.py",), exit_code=1),
            stdout=(
                "FAILED tests/test_py.py::test_alpha - assert 1 == 2\n"
                "FAILED tests/test_py.py::test_beta - assert 3 == 4\n"
            ),
        )
        _write_via_view(view, "tests/test_py.py", b"# fixed beta\n")

        s2 = rec.begin_activity("pytest tests/test_py.py", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("tests/test_py.py",), exit_code=1),
            stdout="FAILED tests/test_py.py::test_alpha - assert 1 == 2\n",
        )
        assert eng.analyze().stale_tests == ()

        _write_via_view(view, "tests/test_py.py", b"# edit again\n")
        assert [t.nodeid for t in eng.analyze().stale_tests] == ["tests/test_py.py::test_alpha"]


# ---------------------------------------------------------------------------
# 2. `pf status` RECENT DEAD-ENDS path list truncation
# ---------------------------------------------------------------------------


def test_pf_status_recent_dead_ends_truncates_paths_in_default_view() -> None:
    """Default `pf status` caps dead-end paths at 3 + `(+N more)`; `--all` expands full list."""
    fifteen_paths = [f".w3scratch/file_{i:02d}.json" for i in range(15)]
    three_paths = ["src/a.ts", "src/b.ts", "src/c.ts"]
    report = StatusReport(
        session_id="w2",
        basis=4,
        trunk_head=4,
        drafts=(),
        staleness=StalenessReport(session_id="w2", stale_artifacts=(), stale_tests=()),
        recent_dead_ends=(
            {
                "dead_end_id": "d1",
                "author_label": "w3",
                "target_paths": fifteen_paths,
                "last_exit_code": None,
                "note": "w3 CLI test scratch outputs; verified, no longer needed",
                "auto_silenced": False,
                "eligible_for_passive_notice": True,
            },
            {
                "dead_end_id": "d2",
                "author_label": "w1",
                "target_paths": three_paths,
                "last_exit_code": 1,
                "note": "three files fits inline",
                "auto_silenced": False,
                "eligible_for_passive_notice": True,
            },
        ),
    )

    default_txt = format_status_text(report, show_all=False)
    expected_prefix = ", ".join(fifteen_paths[:DEFAULT_STATUS_DEAD_END_PATHS_LIMIT])
    assert f"d1 [w3] {expected_prefix} (+{15 - DEFAULT_STATUS_DEAD_END_PATHS_LIMIT} more):" in default_txt
    assert ".w3scratch/file_03.json" not in default_txt
    assert ".w3scratch/file_14.json" not in default_txt
    # Exactly 3 paths stays untruncated without `(+0 more)`.
    assert "d2 [w1] src/a.ts, src/b.ts, src/c.ts exit=1:" in default_txt
    assert "(+0 more)" not in default_txt

    all_txt = format_status_text(report, show_all=True)
    assert ", ".join(fifteen_paths) in all_txt
    assert "(+12 more)" not in all_txt


def test_pf_status_cli_dead_end_paths_truncation_and_json_lossless(tmp_path: Path) -> None:
    """End-to-end CLI check: compact text truncates, `--all` expands, `--json` stays full."""
    seed = _make_ts_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        paths = [f"scratch_{i:02d}.txt" for i in range(8)]
        for p in paths:
            _write_via_view(v1, p, b"temp\n")
        discard(store, "w1", paths, note="discarded scratch batch", boundary=v1)

        cli = PFCliDispatcher(ValidationRunner(store, "w2", tmp_path / "ws_w2", boundary=v2))
        r_default = cli.dispatch(["status"])
        assert r_default.exit_code == 0
        assert "scratch_00.txt, scratch_01.txt, scratch_02.txt (+5 more)" in r_default.stdout
        assert "scratch_07.txt" not in r_default.stdout

        r_all = cli.dispatch(["status", "--all"])
        assert r_all.exit_code == 0
        assert "scratch_07.txt" in r_all.stdout
        assert "(+5 more)" not in r_all.stdout

        r_json = cli.dispatch(["status", "--json"])
        assert r_json.exit_code == 0
        payload = json.loads(r_json.stdout)
        assert len(payload["recent_dead_ends"]) == 1
        assert len(payload["recent_dead_ends"][0]["target_paths"]) == 8


def test_multi_unit_single_activity_supersedes_earlier_unit_failures(tmp_path: Path) -> None:
    """Within one compound activity, a later file-complete unit supersedes earlier unit failures."""
    seed = _make_ts_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w2", worker_id="w2")
        view = View(store, "w2")
        rec = ActivityRecorder(store, "w2", boundary=view)
        eng = StalenessEngine(store, "w2")

        s1 = rec.begin_activity("npx vitest run tests/pipeline.test.ts; npx vitest run tests/pipeline.test.ts", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/payload.ts", "tests/pipeline.test.ts"), exit_code=1),
        )
        # Deliberately insert u2's surviving failure before u1's older failures to test chronological ordering.
        store.record_activity_test_cases(
            "a1",
            TestParseResult(
                act_id="a1",
                framework="vitest",
                cases=(
                    TestCaseOutcome(
                        nodeid="tests/pipeline.test.ts::suite > still_fails",
                        status=TestCaseStatus.FAIL,
                        file_path="tests/pipeline.test.ts",
                        test_group="u2",
                        test_ended_ns=2000,
                        framework="vitest",
                        file_complete=True,
                    ),
                    TestCaseOutcome(
                        nodeid="tests/pipeline.test.ts::suite > fixed_before_u2",
                        status=TestCaseStatus.FAIL,
                        file_path="tests/pipeline.test.ts",
                        test_group="u1",
                        test_ended_ns=1000,
                        framework="vitest",
                        file_complete=True,
                    ),
                ),
            ),
        )

        _write_via_view(view, "src/payload.ts", b"export const v = 2;\n")
        rep = eng.analyze()
        assert [(t.nodeid, t.act_id) for t in rep.stale_tests] == [
            ("tests/pipeline.test.ts::suite > still_fails", "a1"),
        ]

