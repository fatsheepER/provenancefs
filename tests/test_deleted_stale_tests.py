"""Tests for excluding deleted/discarded test files from `stale_tests` and `impact`."""

from __future__ import annotations

import contextlib
import os
import stat
from pathlib import Path

from pf_core.activity import ActivityRecorder
from pf_core.dead_ends import discard
from pf_core.observer import CommandObservation
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseResult
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.view import View


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def _mkdir_p(view: View, relpath: str) -> None:
    parts = [p for p in relpath.strip("/").split("/") if p]
    cur = ""
    for part in parts:
        cur = f"{cur}/{part}" if cur else part
        with contextlib.suppress(OSError):
            view.create(cur, stat.S_IFDIR | 0o755, pid=100)


def _make_ts_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "src" / "submit.ts").write_text("export const v = 1;\n", encoding="utf-8")
    (seed / "tsconfig.json").write_text('{"compilerOptions": {}}\n', encoding="utf-8")
    (seed / "tests" / "live.test.ts").write_text("// live test\n", encoding="utf-8")
    return seed


def test_unlinked_local_test_file_not_reported_stale_and_resumes_if_recreated(tmp_path: Path) -> None:
    """Deleting a local test file removes it from stale_tests and impact; recreating resumes tracking."""
    seed = _make_ts_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        _mkdir_p(view, "verify")
        _write_via_view(view, "verify/form.test.tsx", b"// scratch form test v1\n")

        s1 = rec.begin_activity("npx vitest run verify/form.test.tsx", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/submit.ts", "verify/form.test.tsx"),
                exit_code=0,
            ),
            stdout=(
                " ✓ verify/form.test.tsx  (3 tests) 42ms\n"
                " Test Files  1 passed (1)\n"
                "   Duration  0.80s\n"
            ),
        )
        assert eng.analyze().stale_tests == ()

        # Unlink the test file itself (mirrors w3 `rm -rf verify && pf status`).
        view.unlink("verify/form.test.tsx", pid=100)
        assert eng.analyze().stale_tests == ()

        imp_src_before_edit = eng.impact(["src/submit.ts"])
        assert imp_src_before_edit.stale_tests == ()
        assert imp_src_before_edit.fresh_tests == ()

        imp_deleted = eng.impact(["verify/form.test.tsx"])
        assert imp_deleted.stale_tests == ()
        assert imp_deleted.fresh_tests == ()

        # Even after upstream source changes, the deleted test file must stay absent.
        _write_via_view(view, "src/submit.ts", b"export const v = 2;\n")
        assert eng.analyze().stale_tests == ()
        imp_src_after_edit = eng.impact(["src/submit.ts"])
        assert imp_src_after_edit.stale_tests == ()
        assert imp_src_after_edit.fresh_tests == ()

        # Recreating the test file starts a fresh incarnation (new unverified target; does not
        # inherit pre-deletion `a1`), and running tests on it establishes fresh lineage.
        _write_via_view(view, "verify/form.test.tsx", b"// recreated form test v2\n")
        rep_recreated = eng.analyze()
        assert rep_recreated.stale_tests == ()
        assert eng.impact(["verify/form.test.tsx"]).coverage_status == "unverified"

        s2 = rec.begin_activity("npx vitest run verify/form.test.tsx", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("src/submit.ts", "verify/form.test.tsx"),
                exit_code=0,
            ),
            stdout=(
                " ✓ verify/form.test.tsx  (3 tests) 42ms\n"
                " Test Files  1 passed (1)\n"
                "   Duration  0.80s\n"
            ),
        )
        assert eng.impact(["verify/form.test.tsx"]).coverage_status == "verified_clean"
        _write_via_view(view, "src/submit.ts", b"export const v = 3;\n")
        rep_after_rerun = eng.analyze()
        assert [t.nodeid for t in rep_after_rerun.stale_tests] == ["verify/form.test.tsx"]
        assert {d.input_path for d in rep_after_rerun.stale_tests[0].direct_drifts} == {
            "src/submit.ts",
        }


def test_discarded_scratch_test_file_not_reported_stale_while_reverted_trunk_test_is(tmp_path: Path) -> None:
    """Discarding a new local scratch test removes it; discarding edits to a live trunk test keeps tracking."""
    seed = _make_ts_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # 1) New local scratch test file created, executed, and discarded via `pf discard`.
        _write_via_view(view, "tests/_w2_scratch.test.tsx", b"// scratch\n")
        s1 = rec.begin_activity("npx vitest run tests/_w2_scratch.test.tsx", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/submit.ts", "tests/_w2_scratch.test.tsx"),
                exit_code=0,
            ),
            stdout=(
                " ✓ tests/_w2_scratch.test.tsx  (2 tests) 18ms\n"
                " Test Files  1 passed (1)\n"
                "   Duration  0.40s\n"
            ),
        )

        discard(store, "w1", ["tests/_w2_scratch.test.tsx"], boundary=view)
        _write_via_view(view, "src/submit.ts", b"export const v = 2;\n")

        assert eng.analyze().stale_tests == ()
        imp = eng.impact(["src/submit.ts"])
        assert imp.stale_tests == ()
        assert imp.fresh_tests == ()

        # 2) Existing trunk test file edited locally, executed at v2, then discarded back to trunk v1 ->
        #    file STILL exists in `live`, so drift from tested v2 -> live v1 must still be reported!
        _write_via_view(view, "tests/live.test.ts", b"// live test v2\n")
        s2 = rec.begin_activity("npx vitest run tests/live.test.ts", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("src/submit.ts", "tests/live.test.ts"),
                exit_code=0,
            ),
            stdout=(
                " ✓ tests/live.test.ts  (1 test) 10ms\n"
                " Test Files  1 passed (1)\n"
                "   Duration  0.30s\n"
            ),
        )
        assert eng.analyze().stale_tests == ()

        discard(store, "w1", ["tests/live.test.ts"], boundary=view)
        rep = eng.analyze()
        assert [t.nodeid for t in rep.stale_tests] == ["tests/live.test.ts"]
        assert [(d.input_path, d.deleted) for d in rep.stale_tests[0].direct_drifts] == [
            ("tests/live.test.ts", False),
        ]


def test_live_test_and_none_file_path_test_remain_tracked(tmp_path: Path) -> None:
    """Live tests and parser cases with `file_path=None` (e.g. go_test) are never dropped."""
    seed = _make_ts_seed(tmp_path)
    (seed / "pkg").mkdir()
    (seed / "pkg" / "add.go").write_text("package pkg\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # Live file-backed test.
        s1 = rec.begin_activity("npx vitest run tests/live.test.ts", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/submit.ts", "tests/live.test.ts"),
                exit_code=0,
            ),
            stdout=(
                " ✓ tests/live.test.ts  (2 tests) 10ms\n"
                " Test Files  1 passed (1)\n"
                "   Duration  0.30s\n"
            ),
        )

        # Go test case with `file_path=None`.
        s2 = rec.begin_activity("go test -v ./pkg", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("pkg/add.go",),
                exit_code=0,
            ),
            stdout=(
                "=== RUN   TestAdd\n"
                "--- PASS: TestAdd (0.01s)\n"
                "PASS\n"
                "ok  \texample.com/pkg\t0.02s\n"
            ),
        )

        assert [t.nodeid for t in eng.impact(["src/submit.ts"]).fresh_tests] == ["tests/live.test.ts"]
        assert [t.nodeid for t in eng.impact(["pkg/add.go"]).fresh_tests] == ["example.com/pkg::TestAdd"]

        # Mutate both upstreams -> both tests become stale.
        _write_via_view(view, "src/submit.ts", b"export const v = 2;\n")
        _write_via_view(view, "pkg/add.go", b"package pkg // v2\n")

        rep = eng.analyze()
        assert {(t.framework, t.nodeid, t.file_path) for t in rep.stale_tests} == {
            ("vitest", "tests/live.test.ts", "tests/live.test.ts"),
            ("go_test", "example.com/pkg::TestAdd", None),
        }
        assert [t.nodeid for t in eng.impact(["src/submit.ts"]).stale_tests] == ["tests/live.test.ts"]
        assert [t.nodeid for t in eng.impact(["pkg/add.go"]).stale_tests] == ["example.com/pkg::TestAdd"]


def test_multifile_run_deleting_one_test_file_keeps_live_sibling_clean(tmp_path: Path) -> None:
    """In a multi-file run, deleting one test file omits it without falsely tainting live siblings."""
    seed = _make_ts_seed(tmp_path)
    (seed / "tests" / "scratch.test.ts").write_text("// temporary test\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("npm test", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/submit.ts", "tests/live.test.ts", "tests/scratch.test.ts"),
                exit_code=0,
            ),
            stdout=(
                " ✓ tests/live.test.ts  (5 tests) 15ms\n"
                " ✓ tests/scratch.test.ts  (2 tests) 10ms\n"
                " Test Files  2 passed (2)\n"
                "   Duration  0.60s\n"
            ),
        )
        assert eng.analyze().stale_tests == ()

        # Delete only tests/scratch.test.ts -> neither test should be stale!
        view.unlink("tests/scratch.test.ts", pid=100)
        assert eng.analyze().stale_tests == ()

        imp_fresh = eng.impact(["src/submit.ts"])
        assert imp_fresh.stale_tests == ()
        assert [t.nodeid for t in imp_fresh.fresh_tests] == ["tests/live.test.ts"]

        imp_deleted = eng.impact(["tests/scratch.test.ts"])
        assert imp_deleted.stale_tests == ()
        assert imp_deleted.fresh_tests == ()

        # Now edit src/submit.ts -> only tests/live.test.ts becomes stale, citing ONLY src/submit.ts.
        _write_via_view(view, "src/submit.ts", b"export const v = 2;\n")
        rep_stale = eng.analyze()
        assert [t.nodeid for t in rep_stale.stale_tests] == ["tests/live.test.ts"]
        assert {d.input_path for d in rep_stale.stale_tests[0].direct_drifts} == {"src/submit.ts"}

        imp_stale = eng.impact(["src/submit.ts"])
        assert [t.nodeid for t in imp_stale.stale_tests] == ["tests/live.test.ts"]
        assert imp_stale.fresh_tests == ()


def test_pf_005_three_deleted_scratch_tests_reproduction(tmp_path: Path) -> None:
    """Reproduce PF-005's 3 deleted scratch tests across w1/w2/w3 and confirm 0 false positives."""
    seed = tmp_path / "seed_pf005"
    (seed / "src" / "components").mkdir(parents=True)
    (seed / "src" / "lib").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "src" / "components" / "LeadForm.tsx").write_text("export default function LeadForm() {}\n", encoding="utf-8")
    (seed / "src" / "lib" / "submitLead.ts").write_text("export const submitLead = () => 1;\n", encoding="utf-8")
    (seed / "tsconfig.json").write_text("{}\n", encoding="utf-8")
    (seed / "vite.config.ts").write_text("export default {};\n", encoding="utf-8")
    (seed / "tests" / "leadForm.test.tsx").write_text("// real form tests\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        for wid in ("w1", "w2", "w3"):
            store.dispatch(wid, worker_id=wid)

        # w1: creates + runs scratch/verify/form.test.tsx in same command, deletes it, upstream changes.
        v1 = View(store, "w1")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        _mkdir_p(v1, "scratch/verify")
        s_w1 = r1.begin_activity("cat > scratch/verify/form.test.tsx && npx vitest run", ".")
        _write_via_view(v1, "scratch/verify/form.test.tsx", b"// w1 scratch\n")
        r1.finish_activity(
            s_w1,
            observation=CommandObservation(
                read_paths=("src/components/LeadForm.tsx", "src/lib/submitLead.ts", "tsconfig.json"),
                write_paths=("scratch/verify/form.test.tsx",),
                exit_code=0,
            ),
            stdout=(
                " ✓ scratch/verify/form.test.tsx  (3 tests) 55ms\n"
                " Test Files  1 passed (1)\n"
                "   Duration  1.00s\n"
            ),
        )
        v1.unlink("scratch/verify/form.test.tsx", pid=100)
        _write_via_view(v1, "src/lib/submitLead.ts", b"export const submitLead = () => 2;\n")

        # w2: creates + runs tests/_w2_scratch.test.tsx, discards it, upstream changes.
        v2 = View(store, "w2")
        r2 = ActivityRecorder(store, "w2", boundary=v2)
        s_w2 = r2.begin_activity("cat > tests/_w2_scratch.test.tsx && npx vitest run tests/_w2_scratch.test.tsx", ".")
        _write_via_view(v2, "tests/_w2_scratch.test.tsx", b"// w2 scratch\n")
        r2.finish_activity(
            s_w2,
            observation=CommandObservation(
                read_paths=("src/components/LeadForm.tsx", "tsconfig.json", "vite.config.ts"),
                write_paths=("tests/_w2_scratch.test.tsx",),
                exit_code=0,
            ),
            stdout=(
                " ✓ tests/_w2_scratch.test.tsx  (4 tests) 60ms\n"
                " Test Files  1 passed (1)\n"
                "   Duration  0.90s\n"
            ),
        )
        discard(store, "w2", ["tests/_w2_scratch.test.tsx"], boundary=v2)
        _write_via_view(v2, "tsconfig.json", b'{"strict": true}\n')

        # w3: runs verify/form.test.tsx (created earlier) and tests/leadForm.test.tsx, then removes verify/.
        v3 = View(store, "w3")
        r3 = ActivityRecorder(store, "w3", boundary=v3)
        _mkdir_p(v3, "verify")
        _write_via_view(v3, "verify/form.test.tsx", b"// w3 scratch\n")
        s_w3_scratch = r3.begin_activity("npx vitest run verify/form.test.tsx", ".")
        r3.finish_activity(
            s_w3_scratch,
            observation=CommandObservation(
                read_paths=("src/components/LeadForm.tsx", "verify/form.test.tsx"),
                exit_code=0,
            ),
            stdout=(
                " ✓ verify/form.test.tsx  (3 tests) 40ms\n"
                " Test Files  1 passed (1)\n"
                "   Duration  0.70s\n"
            ),
        )
        s_w3_real = r3.begin_activity("npx vitest run tests/leadForm.test.tsx", ".")
        r3.finish_activity(
            s_w3_real,
            observation=CommandObservation(
                read_paths=("src/components/LeadForm.tsx", "tests/leadForm.test.tsx"),
                exit_code=0,
            ),
            stdout=(
                " ✓ tests/leadForm.test.tsx  (6 tests) 50ms\n"
                " Test Files  1 passed (1)\n"
                "   Duration  0.75s\n"
            ),
        )
        v3.unlink("verify/form.test.tsx", pid=100)

        for wid in ("w1", "w2", "w3"):
            eng = StalenessEngine(store, wid)
            assert eng.analyze().stale_tests == ()

        imp_w3 = StalenessEngine(store, "w3").impact(["src/components/LeadForm.tsx"])
        assert imp_w3.stale_tests == ()
        assert [t.nodeid for t in imp_w3.fresh_tests] == ["tests/leadForm.test.tsx"]


def test_liveness_filter_runs_after_latest_case_superseding(tmp_path: Path) -> None:
    """A newer case with `file_path` supersedes an older `file_path=None` record before liveness filtering."""
    seed = _make_ts_seed(tmp_path)
    (seed / "tests" / "ephemeral.py").write_text("def test_x(): pass\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # Older record without file_path.
        s1 = rec.begin_activity("pytest tests/ephemeral.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/submit.ts", "tests/ephemeral.py"), exit_code=0),
        )
        store.record_activity_test_cases(
            s1.act_id,
            TestParseResult(
                act_id=s1.act_id,
                framework="pytest",
                cases=(
                    TestCaseOutcome(
                        nodeid="tests/ephemeral.py::test_x",
                        status=TestCaseStatus.PASS,
                        file_path=None,
                    ),
                ),
            ),
        )

        # Newer record for the same (framework, nodeid) WITH file_path set.
        s2 = rec.begin_activity("pytest tests/ephemeral.py", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/submit.ts", "tests/ephemeral.py"), exit_code=0),
        )
        store.record_activity_test_cases(
            s2.act_id,
            TestParseResult(
                act_id=s2.act_id,
                framework="pytest",
                cases=(
                    TestCaseOutcome(
                        nodeid="tests/ephemeral.py::test_x",
                        status=TestCaseStatus.PASS,
                        file_path="tests/ephemeral.py",
                    ),
                ),
            ),
        )

        # Delete tests/ephemeral.py and edit upstream -> must NOT fall back to older file_path=None record.
        view.unlink("tests/ephemeral.py", pid=100)
        _write_via_view(view, "src/submit.ts", b"export const v = 2;\n")
        assert eng.analyze().stale_tests == ()
        assert eng.impact(["src/submit.ts"]).stale_tests == ()
        assert eng.impact(["src/submit.ts"]).fresh_tests == ()
