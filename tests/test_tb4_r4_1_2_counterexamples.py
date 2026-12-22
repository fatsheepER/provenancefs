"""TB4-R4-1.2 cross-language counterexamples and paired control cases.

This suite freezes benchmark-agnostic, minimal reproductions of the baseline
defects observed in TB4-R4-1.1 (NOTE-615) alongside paired non-regression
control cases across Go, Python (`pytest`), TypeScript (`vitest`), Rust
(`cargo test`), and test-framework-free shell/C artifact pipelines.

Conventions:
- `test_ce_*`: Baseline failure counterexamples marked with
  `@pytest.mark.xfail(strict=True, ...)`. On the pre-fix baseline, every
  counterexample MUST genuinely fail (producing `XFAIL`; any accidental pass
  raises `XPASS` under `strict=True`). Passing `--runxfail` exposes the exact
  baseline assertion failure for every item. As TB4-R4-2.1 through TB4-R4-4.4
  land, each resolved item should have its `xfail` removed and become a
  permanent regression guard.
- `test_ctl_*`: Paired opposite / control cases that MUST pass both before and
  after fixes so fixes cannot cheat via path/name/size filtering, blanket
  silencing, or private-draft leakage.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder, get_activity
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import PF_TRACE_SCHEMA_VERSION, TraceEventFrame, TraceEventKind
from pf_core.observer import CommandObservation
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseResult
from pf_core.publication import publish, sync
from pf_core.queries import FileQueries
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.validation import ValidationRunner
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
    cur = ""
    for part in (p for p in relpath.strip("/").split("/") if p):
        cur = f"{cur}/{part}" if cur else part
        with contextlib.suppress(OSError):
            view.create(cur, stat.S_IFDIR | 0o755, pid=100)


def _make_minimal_go_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_go"
    (seed / "pkg" / "calc").mkdir(parents=True)
    (seed / "go.mod").write_text("module example.com/demo\n\ngo 1.22\n", encoding="utf-8")
    (seed / "pkg" / "calc" / "calc.go").write_text(
        "package calc\n\nfunc Add(a, b int) int { return a + b }\n",
        encoding="utf-8",
    )
    (seed / "pkg" / "calc" / "keep_test.go").write_text(
        "package calc\n\nimport \"testing\"\n\nfunc TestKeep(t *testing.T) {}\n",
        encoding="utf-8",
    )
    return seed


def _make_minimal_py_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_py"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "docs").mkdir(parents=True)
    (seed / "src" / "lib.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (seed / "src" / "config.py").write_text("RATE = 1\n", encoding="utf-8")
    (seed / "src" / "never_tested.py").write_text("UNUSED = True\n", encoding="utf-8")
    (seed / "tests" / "test_math.py").write_text(
        "from src.lib import add\n\ndef test_add():\n    assert add(1, 2) == 3\n\n"
        "def test_sub():\n    assert add(2, -1) == 1\n",
        encoding="utf-8",
    )
    (seed / "tests" / "test_cfg.py").write_text(
        "from src.config import RATE\n\ndef test_rate():\n    assert RATE == 1\n",
        encoding="utf-8",
    )
    (seed / "docs" / "notes.txt").write_text("doc v1\n", encoding="utf-8")
    return seed


def _make_minimal_c_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_c"
    (seed / "src").mkdir(parents=True)
    (seed / "out").mkdir(parents=True)
    (seed / "src" / "a.c").write_text("int a(void) { return 1; }\n", encoding="utf-8")
    (seed / "src" / "b.c").write_text("int b(void) { return 1; }\n", encoding="utf-8")
    (seed / "src" / "in.txt").write_text("input v1\n", encoding="utf-8")
    return seed


# ===========================================================================
# Scenario 1: Definition Deletion vs Live Draft / Unknown Definition
# ===========================================================================


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-2.2): go_test parser leaves "
        "file_path=None and _is_live_test_case keeps deleted Go test definitions alive forever."
    ),
)
def test_ce_01a_deleted_go_test_definition_exits_stale_reminders(tmp_path: Path) -> None:
    """CE-01a (Go): Deleted test definition file must exit current stale_tests while history stays queryable.

    Observation points: `StalenessEngine.analyze()`, `StalenessEngine.impact(["pkg/calc/calc.go"])`,
    and `get_activity(store, act_id)`.
    Baseline phenomenon: `go_test` emits `file_path=None`; after `pkg/calc/probe_test.go` is deleted
    and `pkg/calc/calc.go` changes, `example.com/demo/pkg/calc::TestProbe` stays in `stale_tests`
    and `impact`.
    Post-fix expectation: Proven-deleted definition exits current `stale_tests` / `impact` while
    historical `a1` remains queryable.
    Paired controls: `test_ctl_01a_unpublished_draft_test_still_warns`,
    `test_ctl_01b_vitest_deleted_test_exits_while_live_sibling_warns`.
    """
    seed = _make_minimal_go_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        _write_via_view(
            view,
            "pkg/calc/probe_test.go",
            b'package calc\n\nimport "testing"\n\nfunc TestProbe(t *testing.T) {}\n',
        )
        s1 = rec.begin_activity("go test -v ./pkg/calc -run TestProbe", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/calc/calc.go", "pkg/calc/probe_test.go"),
                exit_code=0,
            ),
            stdout=(
                "=== RUN   TestProbe\n"
                "--- PASS: TestProbe (0.01s)\n"
                "PASS\n"
                "ok  \texample.com/demo/pkg/calc\t0.02s\n"
            ),
        )

        # Delete the test definition file and mutate upstream source.
        view.unlink("pkg/calc/probe_test.go", pid=100)
        _write_via_view(
            view,
            "pkg/calc/calc.go",
            b"package calc\n\nfunc Add(a, b int) int { return a + b + 1 }\n",
        )

        # Historical activity must remain intact.
        hist = get_activity(store, s1.act_id)
        assert hist is not None and hist.test_result is not None

        # Deleted definition must exit active reminders & impact.
        assert eng.analyze().stale_tests == ()
        imp = eng.impact(["pkg/calc/calc.go"])
        assert imp.stale_tests == ()
        assert imp.fresh_tests == ()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-2.2 / TB4-R4-3.2): test cases "
        "whose definition location is genuinely unknown are reported as ordinary live "
        "stale tests rather than surfaced via an explicit uncertainty / coverage-gap summary."
    ),
)
def test_ce_01b_unknown_definition_location_reports_uncertainty_not_specific_deleted_test(
    tmp_path: Path,
) -> None:
    """CE-01b (cross-language unknown definition): Unknown definition location must not masquerade as proven live test.

    Observation points: `StalenessReport.to_dict()` / `ImpactReport.to_dict()`.
    Baseline phenomenon: A record with `file_path=None` (definition location genuinely unresolvable)
    is emitted as an ordinary `stale_tests` entry with zero `unknown`/`uncertain` coverage field.
    Post-fix expectation: Report explicitly carries an uncertainty / unknown-coverage section
    instead of claiming a specific proven-live test definition.
    Paired controls: `test_ctl_01a_unpublished_draft_test_still_warns`.
    """
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("custom-runner --suite dynamic", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py",), exit_code=0),
        )
        store.record_activity_test_cases(
            s1.act_id,
            TestParseResult(
                act_id=s1.act_id,
                framework="custom",
                cases=(
                    TestCaseOutcome(
                        nodeid="dynamic::generated_case_1",
                        status=TestCaseStatus.PASS,
                        file_path=None,
                    ),
                ),
            ),
        )
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 1\n")

        payload = eng.analyze().to_dict()
        # Post-fix contract: must expose explicit uncertainty/unknown coverage metadata rather
        # than silently flattening unknown definition locations into ordinary live stale_tests.
        assert any(
            k in payload for k in ("uncertain_tests", "unknown_coverage", "coverage_gaps")
        ), f"Expected explicit uncertainty field in report, got keys={sorted(payload)}"


def test_ctl_01a_unpublished_draft_test_still_warns(tmp_path: Path) -> None:
    """CTL-01a (control): Unpublished draft test with live definition MUST still trigger stale warning.

    Also deliberately uses a `tmp`/`scratch`-like filename to guard against forbidden
    path/filename heuristic filtering, and verifies isolation from peer `w2`.
    """
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        r1 = ActivityRecorder(store, "w1", boundary=v1)

        _write_via_view(
            v1,
            "tests/tmp_scratch_draft_test.py",
            b"from src.lib import add\ndef test_draft_live(): assert add(1, 1) == 2\n",
        )
        s1 = r1.begin_activity("pytest -v tests/tmp_scratch_draft_test.py", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/lib.py", "tests/tmp_scratch_draft_test.py"),
                exit_code=0,
            ),
            stdout="tests/tmp_scratch_draft_test.py::test_draft_live PASSED [100%]\n1 passed in 0.02s\n",
        )
        _write_via_view(v1, "src/lib.py", b"def add(a, b):\n    return a + b + 99\n")

        rep_w1 = StalenessEngine(store, "w1").analyze()
        assert [t.nodeid for t in rep_w1.stale_tests] == ["tests/tmp_scratch_draft_test.py::test_draft_live"]

        # Peer w2 must NOT see w1's unpublished draft test.
        rep_w2 = StalenessEngine(store, "w2").analyze()
        assert rep_w2.stale_tests == ()


def test_ctl_01b_vitest_deleted_test_exits_while_live_sibling_warns(tmp_path: Path) -> None:
    """CTL-01b (control, TypeScript/vitest): Known deleted test exits; live sibling still reports upstream drift."""
    seed = tmp_path / "seed_ts"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "src" / "core.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (seed / "tests" / "keep.test.ts").write_text("// keep\n", encoding="utf-8")
    (seed / "tests" / "drop.test.ts").write_text("// drop\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("npx vitest run", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/core.ts", "tests/keep.test.ts", "tests/drop.test.ts"),
                exit_code=0,
            ),
            stdout=(
                " ✓ tests/keep.test.ts  (2 tests) 10ms\n"
                " ✓ tests/drop.test.ts  (1 test) 8ms\n"
                " Test Files  2 passed (2)\n"
                "   Duration  0.30s\n"
            ),
        )
        view.unlink("tests/drop.test.ts", pid=100)
        _write_via_view(view, "src/core.ts", b"export const x = 2;\n")

        rep = eng.analyze()
        assert [t.nodeid for t in rep.stale_tests] == ["tests/keep.test.ts"]


# ===========================================================================
# Scenario 2: Upstream Input Deletion & Non-Test Artifact Lineage Ambiguity
# ===========================================================================


def test_ctl_02a_upstream_input_deleted_while_test_stays_live_reports_deleted_drift(
    tmp_path: Path,
) -> None:
    """CTL-02a (control, Python/pytest): Deleting an upstream input while test stays live MUST warn with deleted=True."""
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("pytest -v tests/test_cfg.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/config.py", "tests/test_cfg.py"),
                exit_code=0,
            ),
            stdout="tests/test_cfg.py::test_rate PASSED [100%]\n1 passed in 0.01s\n",
        )
        # Delete upstream config file, keep test file intact.
        view.unlink("src/config.py", pid=100)

        rep = eng.analyze()
        assert [t.nodeid for t in rep.stale_tests] == ["tests/test_cfg.py::test_rate"]
        drifts = rep.stale_tests[0].direct_drifts
        assert len(drifts) == 1
        assert drifts[0].input_path == "src/config.py"
        assert drifts[0].deleted is True


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-2.3): identical artifact bytes "
        "produced from different inputs collapse to a single _select_best_producer winner, "
        "silently hiding ambiguity and returning 0 impacted artifacts for the earlier input."
    ),
)
def test_ce_02a_identical_artifact_bytes_from_distinct_inputs_preserves_producer_ambiguity(
    tmp_path: Path,
) -> None:
    """CE-02a (C/shell non-test artifact): Byte-identical outputs from distinct inputs must not hide earlier producer.

    Observation points: `StalenessEngine.impact(["src/a.c"])`, `StalenessEngine.analyze()`.
    Baseline phenomenon: `a1` reads `src/a.c` -> writes `build/out.bin` (`b"IDENTICAL"`), then `a2`
    reads `src/b.c` -> writes byte-identical `build/out.bin` (`b"IDENTICAL"`). After `src/a.c`
    changes, `_select_best_producer()` picks only `a2` (zero drift, newer) and drops `a1` entirely,
    so `impact(["src/a.c"])` reports 0 stale and 0 fresh artifacts and exposes no ambiguity.
    Post-fix expectation: Candidate ambiguity / alternate producer lineage for `src/a.c` -> `build/out.bin`
    is preserved and queryable instead of silently disappearing.
    Paired control: `test_ctl_02b_deleted_intermediate_artifact_exits_while_downstream_stays_stale`.
    """
    seed = _make_minimal_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # Producer 1: reads src/a.c -> writes out/same.elf
        s1 = rec.begin_activity("sh -c 'cc src/a.c -o out/same.elf'", ".")
        _write_via_view(view, "out/same.elf", b"\x7fELF-IDENTICAL-PAYLOAD")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/a.c",),
                write_paths=("out/same.elf",),
                exit_code=0,
            ),
        )

        # Producer 2: reads src/b.c -> writes byte-identical out/same.elf
        s2 = rec.begin_activity("sh -c 'cc src/b.c -o out/same.elf'", ".")
        _write_via_view(view, "out/same.elf", b"\x7fELF-IDENTICAL-PAYLOAD")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("src/b.c",),
                write_paths=("out/same.elf",),
                exit_code=0,
            ),
        )

        # Mutate src/a.c: provenance ambiguity must remain visible to impact/analyze.
        _write_via_view(view, "src/a.c", b"int a(void) { return 2; }\n")
        imp = eng.impact(["src/a.c"])
        payload = imp.to_dict()
        has_artifact_or_ambiguity = (
            bool(imp.stale_artifacts)
            or bool(imp.fresh_artifacts)
            or bool(payload.get("ambiguous_artifacts"))
            or bool(payload.get("producer_candidates"))
        )
        assert has_artifact_or_ambiguity


def test_ctl_02b_deleted_intermediate_artifact_exits_while_downstream_stays_stale(
    tmp_path: Path,
) -> None:
    """CTL-02b (control, C/shell pipeline): Deleted intermediate artifact exits, but live downstream retains risk."""
    seed = _make_minimal_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # Step 1: src/in.txt -> out/mid.a
        s1 = rec.begin_activity("sh -c 'pack src/in.txt > out/mid.a'", ".")
        _write_via_view(view, "out/mid.a", b"!<arch>\nMID-V1")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/in.txt",),
                write_paths=("out/mid.a",),
                exit_code=0,
            ),
        )

        # Step 2: out/mid.a -> out/app.elf
        s2 = rec.begin_activity("sh -c 'link out/mid.a -o out/app.elf'", ".")
        _write_via_view(view, "out/app.elf", b"\x7fELF-BIN-V1")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("out/mid.a",),
                write_paths=("out/app.elf",),
                exit_code=0,
            ),
        )

        # Delete intermediate out/mid.a and edit src/in.txt.
        view.unlink("out/mid.a", pid=100)
        _write_via_view(view, "src/in.txt", b"input v2\n")

        rep = eng.analyze()
        stale_paths = [a.artifact_path for a in rep.stale_artifacts]
        assert "out/mid.a" not in stale_paths
        assert "out/app.elf" in stale_paths


# ===========================================================================
# Scenario 3: Foreign-Tree Same-Name Overwrite & Unverified vs Clean Coverage
# ===========================================================================


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-3.1): _latest_test_cases overwrites "
        "in-tree Go test evidence with a later foreign-tree 0-input run of the same nodeid."
    ),
)
def test_ce_03a_foreign_tree_zero_input_go_run_does_not_mask_in_tree_evidence(
    tmp_path: Path,
) -> None:
    """CE-03a (Go, Case C minimal): Foreign-tree 0-input run must not overwrite in-tree input lineage.

    Observation points: `StalenessEngine.impact(["go.mod"])`, `StalenessEngine.analyze()`.
    Baseline phenomenon: `a1` runs `go test ./...` in workspace (reads `go.mod`, `pkg/calc/calc.go`);
    `a2` runs `go test ./...` in `/tmp/clean_copy` (0 workspace reads). `_latest_test_cases()` replaces
    `a1` with `a2`, dropping `impact(["go.mod"])` from 1 test to 0 tests and hiding subsequent drift.
    Post-fix expectation: `impact(["go.mod"])` still sees `example.com/demo/pkg/calc`, and mutating
    `go.mod` still reports it stale.
    Paired controls: `test_ctl_03a_in_tree_full_rerun_clears_staleness`,
    `test_ctl_03b_partial_rerun_and_new_failure_preserve_exact_state`.
    """
    seed = _make_minimal_go_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # In-tree run with real workspace inputs.
        s1 = rec.begin_activity("go test ./...", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/calc/calc.go", "pkg/calc/keep_test.go"),
                exit_code=0,
            ),
            stdout="ok  \texample.com/demo/pkg/calc\t0.02s\n",
        )
        assert [t.nodeid for t in eng.impact(["go.mod"]).fresh_tests] == ["example.com/demo/pkg/calc"]

        # Foreign-tree run in /tmp/clean_copy with 0 workspace reads.
        s2 = rec.begin_activity("cd /tmp/clean_copy && go test ./...", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout="ok  \texample.com/demo/pkg/calc\t0.02s\n",
        )

        # In-tree lineage must NOT be masked by the foreign-tree 0-input run.
        imp_before_edit = eng.impact(["go.mod"])
        assert "example.com/demo/pkg/calc" in {
            *(t.nodeid for t in imp_before_edit.fresh_tests),
            *(t.nodeid for t in imp_before_edit.stale_tests),
        }

        _write_via_view(view, "go.mod", b"module example.com/demo\n\ngo 1.23\n")
        assert "example.com/demo/pkg/calc" in {t.nodeid for t in eng.analyze().stale_tests}


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-3.1 / TB4-R4-3.2): foreign-tree "
        "pytest run masks in-tree evidence AND impact() cannot distinguish unverified files "
        "from verified-clean files."
    ),
)
def test_ce_03b_pytest_foreign_tree_masking_and_unverified_vs_clean_distinction(
    tmp_path: Path,
) -> None:
    """CE-03b (Python/pytest): Same contract across languages + explicit unverified vs verified-clean distinction.

    Observation points: `StalenessEngine.impact(["src/lib.py"])` vs `impact(["src/never_tested.py"])`.
    Baseline phenomenon: Foreign-tree pytest with 0 workspace reads masks `a1`'s dependency on
    `src/lib.py`, making `impact(["src/lib.py"])` indistinguishable from completely unverified
    `src/never_tested.py` (both return empty stale/fresh with no coverage-status field).
    Post-fix expectation: `src/lib.py` keeps its valid in-tree dependency, AND `impact` distinguishes
    unverified files (`src/never_tested.py`) from verified-clean files (`src/lib.py`).
    """
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/lib.py", "tests/test_math.py"),
                exit_code=0,
            ),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        s2 = rec.begin_activity("pytest -v /tmp/other_checkout/tests/test_math.py", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )

        imp_lib = eng.impact(["src/lib.py"])
        imp_unverified = eng.impact(["src/never_tested.py"])
        assert [t.nodeid for t in imp_lib.fresh_tests] == ["tests/test_math.py::test_add"]
        assert imp_unverified.to_dict().get("coverage_status") != imp_lib.to_dict().get("coverage_status")


def test_ctl_03a_in_tree_full_rerun_clears_staleness(tmp_path: Path) -> None:
    """CTL-03a (control, Python/pytest): Real in-tree rerun reading updated input MUST clear staleness."""
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 0\n")
        assert [t.nodeid for t in eng.analyze().stale_tests] == ["tests/test_math.py::test_add"]

        s2 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert eng.analyze().stale_tests == ()
        assert [t.nodeid for t in eng.impact(["src/lib.py"]).fresh_tests] == ["tests/test_math.py::test_add"]


def test_ctl_03b_partial_rerun_and_new_failure_preserve_exact_state(tmp_path: Path) -> None:
    """CTL-03b (control, Python/pytest): Subset rerun clears only covered case; new FAIL exposes failure."""
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout=(
                "tests/test_math.py::test_add PASSED [ 50%]\n"
                "tests/test_math.py::test_sub PASSED [100%]\n"
                "2 passed in 0.02s\n"
            ),
        )
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 1\n")

        # Partial filtered rerun of test_add (FAIL): test_sub MUST remain stale, test_add shows FAIL.
        s2 = rec.begin_activity("pytest -v tests/test_math.py -k test_add", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=1),
            stdout="tests/test_math.py::test_add FAILED [100%]\n1 failed in 0.01s\n",
        )
        assert [t.nodeid for t in eng.analyze().stale_tests] == ["tests/test_math.py::test_sub"]
        imp = eng.impact(["src/lib.py"])
        fresh_by_id = {t.nodeid: t.status for t in imp.fresh_tests}
        assert fresh_by_id.get("tests/test_math.py::test_add") == TestCaseStatus.FAIL


# ===========================================================================
# Scenario 4: Compound Command Partial Inputs & 4-State Observation Semantics
# ===========================================================================


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-2.1): without per-unit test_inputs, "
        "unrelated earlier reads in a compound shell command pollute the test case."
    ),
)
def test_ce_04a_compound_command_unrelated_read_does_not_pollute_subcommand_test(
    tmp_path: Path,
) -> None:
    """CE-04a (compound shell + pytest): Unrelated subcommand reads must not fabricate per-test dependencies.

    Observation points: `StalenessEngine.analyze()`, `StalenessEngine.impact(["docs/notes.txt"])`.
    Baseline phenomenon: `cat docs/notes.txt >/dev/null && pytest -v tests/test_math.py` without
    per-unit separation assigns `docs/notes.txt` directly to `tests/test_math.py::test_add`, so
    editing `docs/notes.txt` falsely marks `test_add` stale as a proven direct dependency.
    Post-fix expectation: Unseparated sub-operations keep dependency at command/partial level rather
    than attributing unrelated compound-command reads as proven direct test inputs.
    Paired control: `test_ctl_04a_write_then_read_in_same_command_not_falsely_stale`.
    """
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("cat docs/notes.txt >/dev/null && pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("docs/notes.txt", "src/lib.py", "tests/test_math.py"),
                exit_code=0,
            ),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        _write_via_view(view, "docs/notes.txt", b"doc v2\n")

        # Unrelated compound-command read without per-unit attribution must not create a direct
        # proven test staleness edge.
        assert eng.analyze().stale_tests == ()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-2.1): store/activity lacks explicit "
        "4-state input completeness distinguishing unobserved vs confirmed_empty."
    ),
)
def test_ce_04b_distinguish_unobserved_from_confirmed_empty_inputs(tmp_path: Path) -> None:
    """CE-04b (cross-language): Activity persistence must distinguish unobserved vs confirmed-empty inputs.

    Observation points: `ActivityRecord.to_dict()` for an untraced 0-read command vs a fully traced
    `pf.trace.v3` 0-read command.
    Baseline phenomenon: Neither `ActivityRecord` nor SQLite exposes a 4-state completeness field
    (`observed` / `confirmed_empty` / `partial` / `unobserved`); both 0-read activities serialize
    without completeness distinction and behave identically in `StalenessEngine`.
    Post-fix expectation: Untraced 0-read is tagged `unobserved` while cleanly traced 0-read is
    tagged `confirmed_empty`.
    """
    seed = _make_minimal_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)

        # Activity 1: untraced (no trace stream, read_evidence=None)
        s1 = rec.begin_activity("true", ".")
        a1 = rec.finish_activity(s1, observation=CommandObservation(read_paths=(), exit_code=0))

        # Activity 2: cleanly traced v3 lifecycle with zero workspace reads
        s2 = rec.begin_activity("true", ".")
        a2 = rec.finish_activity(
            s2,
            events=(
                TraceEventFrame(
                    schema_version=PF_TRACE_SCHEMA_VERSION,
                    ts_ns=1_000,
                    pid=200,
                    ppid=1,
                    kind=TraceEventKind.CMD_START,
                    cmd="true",
                ),
                TraceEventFrame(
                    schema_version=PF_TRACE_SCHEMA_VERSION,
                    ts_ns=2_000,
                    pid=200,
                    ppid=1,
                    kind=TraceEventKind.CMD_END,
                    exit_code=0,
                ),
            ),
            observation=CommandObservation(read_paths=(), exit_code=0),
        )

        d1 = a1.to_dict()
        d2 = a2.to_dict()
        assert d1.get("input_completeness") == "unobserved"
        assert d2.get("input_completeness") == "confirmed_empty"


def test_ctl_04a_write_then_read_in_same_command_not_falsely_stale(tmp_path: Path) -> None:
    """CTL-04a (control, C/shell): Same-command write-then-read does not mark output self-stale."""
    seed = _make_minimal_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("sh -c 'pack src/in.txt > out/tmp.a && link out/tmp.a -o out/final.elf'", ".")
        _write_via_view(view, "out/tmp.a", b"!<arch>\nTMP")
        _write_via_view(view, "out/final.elf", b"\x7fELF-FINAL")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/in.txt", "out/tmp.a"),
                write_paths=("out/tmp.a", "out/final.elf"),
                exit_code=0,
            ),
        )
        assert eng.analyze().stale_artifacts == ()


# ===========================================================================
# Scenario 5: Rerun, Repeat Reminder Noise & AXI Output Budgets
# ===========================================================================


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-4.1): pf publish / pf sync re-emit "
        "unchanged STALE TESTS on every unrelated mutation with zero recipient/delta dedupe."
    ),
)
def test_ce_05a_unrelated_publish_and_sync_do_not_reemit_unchanged_stale_tests(
    tmp_path: Path,
) -> None:
    """CE-05a (Case B minimal): Unrelated `pf publish` / `pf sync` must not spam identical unchanged STALE TESTS.

    Observation points: `PFCliDispatcher.dispatch(["publish", ...])` and `dispatch(["sync"])`.
    Baseline phenomenon: Once `test_add` is stale from editing `src/lib.py`, publishing two unrelated
    files `docs/a.md` and `docs/b.md` and syncing peer `w2`'s unrelated `docs/c.md` re-emits the exact
    same `STALE TESTS` notice every single time.
    Post-fix expectation: At most 1 automatic delivery per unchanged stale risk; subsequent unrelated
    `publish` and `sync` calls emit 0 repeated `STALE TESTS` for that unchanged item.
    Paired controls: `test_ctl_05a_explicit_status_always_shows_current_unresolved_summary`,
    `test_ctl_05b_rerun_then_new_drift_retriggers_stale`.
    """
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        cli1 = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1))

        s1 = r1.begin_activity("pytest -v tests/test_math.py", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        # Mutate src/lib.py so test_add becomes stale.
        _write_via_view(v1, "src/lib.py", b"def add(a, b):\n    return a + b + 1\n")

        # First unrelated publish: may surface the newly-stale risk once (<=1).
        _write_via_view(v1, "docs/a.md", b"unrelated a\n")
        resp_pub1 = cli1.dispatch(["publish", "-m", "unrelated doc a", "docs/a.md"])
        assert resp_pub1.exit_code == 0

        # Second unrelated publish: MUST NOT re-emit the unchanged stale test.
        _write_via_view(v1, "docs/b.md", b"unrelated b\n")
        resp_pub2 = cli1.dispatch(["publish", "-m", "unrelated doc b", "docs/b.md"])
        assert resp_pub2.exit_code == 0
        assert "STALE TESTS" not in resp_pub2.stdout

        # Unrelated peer publish + w1 sync: MUST NOT re-emit the unchanged stale test.
        _write_via_view(v2, "docs/c.md", b"peer unrelated c\n")
        pub_w2 = publish(store, "w2", "peer doc c", ["docs/c.md"], boundary=v2)
        assert pub_w2.state == "published"
        resp_sync = cli1.dispatch(["sync"])
        assert resp_sync.exit_code == 0
        assert "STALE TESTS" not in resp_sync.stdout


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-4.3): StaleTestRecord.format_compact "
        "concatenates unbounded drift lists into single 1000+ char lines, breaking the "
        "provisional AXI budgets (600 chars auto-notice / 1200 chars explicit status risk summary)."
    ),
)
def test_ce_05b_many_drifts_bound_receipt_size_within_axi_budget(tmp_path: Path) -> None:
    """CE-05b (Case B `rec #839` minimal): Large drift fan-out must respect AXI budgets and keep handle expansion.

    Observation points: `PFCliDispatcher.dispatch(["publish", ...])` and `dispatch(["status"])`.
    Baseline phenomenon: A single test with 25 modified inputs renders a >1,300-char single line in
    both `publish` and `status` outputs (no bound, no `+N more` collapse inside drift reason list).
    Post-fix expectation: Auto-reminder block in `publish` <= 600 chars and default `STALE TESTS`
    summary in `status` <= 1,200 chars, while preserving short handle for full expansion.
    """
    seed = _make_minimal_py_seed(tmp_path)
    for idx in range(25):
        (seed / "src" / f"module_long_component_{idx:02d}.py").write_text(f"V = {idx}\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=view))

        inputs = tuple(f"src/module_long_component_{idx:02d}.py" for idx in range(25))
        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=(*inputs, "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        for idx, rel in enumerate(inputs):
            _write_via_view(view, rel, f"V = {idx + 100}\n".encode())

        _write_via_view(view, "docs/trigger.md", b"pub\n")
        resp_pub = cli.dispatch(["publish", "-m", "trigger", "docs/trigger.md"])
        resp_status = cli.dispatch(["status"])

        pub_stale_idx = resp_pub.stdout.find("STALE TESTS")
        pub_stale_block = resp_pub.stdout[pub_stale_idx:] if pub_stale_idx >= 0 else ""
        st_stale_idx = resp_status.stdout.find("STALE TESTS")
        st_stale_block = resp_status.stdout[st_stale_idx:] if st_stale_idx >= 0 else ""

        assert len(pub_stale_block) <= 600, f"Auto stale block {len(pub_stale_block)} > 600 chars"
        assert len(st_stale_block) <= 1200, f"Status stale summary {len(st_stale_block)} > 1200 chars"


def test_ctl_05a_explicit_status_always_shows_current_unresolved_summary(tmp_path: Path) -> None:
    """CTL-05a (control): Repeated explicit `pf status` MUST keep returning current unresolved stale summary."""
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=view))

        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 1\n")

        r_first = cli.dispatch(["status"])
        r_second = cli.dispatch(["status"])
        assert "STALE TESTS" in r_first.stdout and "tests/test_math.py::test_add" in r_first.stdout
        assert "STALE TESTS" in r_second.stdout and "tests/test_math.py::test_add" in r_second.stdout


def test_ctl_05b_rerun_then_new_drift_retriggers_stale(tmp_path: Path) -> None:
    """CTL-05b (control): Clearing staleness via valid rerun and editing again MUST re-trigger staleness."""
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 1\n")
        assert len(eng.analyze().stale_tests) == 1

        # Re-verify -> clears
        s2 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert eng.analyze().stale_tests == ()

        # Mutate again -> MUST re-trigger
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 2\n")
        assert [t.nodeid for t in eng.analyze().stale_tests] == ["tests/test_math.py::test_add"]


# ===========================================================================
# Scenario 6: Peer Re-Verification, Private Isolation & In-Flight Lifecycle
# ===========================================================================


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-3.3): _latest_test_cases ignores "
        "shareable peer test runs on the exact same synced trunk publication."
    ),
)
def test_ce_06a_peer_reverification_on_same_trunk_updates_synced_member(tmp_path: Path) -> None:
    """CE-06a (peer re-verification): Shareable peer pass on identical trunk version should satisfy synced member.

    Observation points: `StalenessEngine(store, "w1").analyze()` after `sync(store, "w1")`.
    Baseline phenomenon: `w1` runs `test_add` on pub #1; `w2` publishes `src/lib.py` (pub #2) and
    re-runs `test_add` cleanly on pub #2; `w1` syncs to pub #2 with clean workspace, yet `w1` still
    reports `test_add` stale because `_latest_test_cases` only reads `self.session` activities.
    Post-fix expectation: Identical trunk version + shareable scope + matching inputs from `w2` clears
    `w1`'s stale risk once `w1` is synced to pub #2 with no divergent draft.
    Paired controls: `test_ctl_06a_peer_unpublished_draft_run_never_clears_or_leaks`,
    `test_ctl_06b_in_flight_metadata_never_leaks_draft_bytes`.
    """
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)

        # w1 runs pytest on trunk v1.
        s1 = r1.begin_activity("pytest -v tests/test_math.py", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )

        # w2 edits src/lib.py, publishes pub #2, then runs pytest cleanly on pub #2.
        _write_via_view(v2, "src/lib.py", b"def add(a, b):\n    return a + b + 0\n")
        pub_res = publish(store, "w2", "clean refactor", ["src/lib.py"], boundary=v2)
        assert pub_res.state == "published"

        s2 = r2.begin_activity("pytest -v tests/test_math.py", ".")
        r2.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )

        # w1 syncs cleanly to pub #2 -> peer's shareable pass on pub #2 should cover w1.
        sync_res = sync(store, "w1", boundary=v1)
        assert sync_res.state == "synced"
        assert StalenessEngine(store, "w1").analyze().stale_tests == ()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-4.2): in-flight dedupe key "
        "`f'{peer.session_id}:{peer.path}'` has no edit-cycle generation, so after peer "
        "publishes and starts a new draft cycle, in-flight notices are silenced forever."
    ),
)
def test_ce_06b_in_flight_rearms_after_peer_publishes_and_edits_again(tmp_path: Path) -> None:
    """CE-06b (Case D `in-flight` lifecycle): In-flight awareness must re-arm on a new edit cycle after publish.

    Observation points: `FileQueries(store, "w1").on_file_touch("src/lib.py", op="read")` across
    two distinct draft -> publish cycles by `w2`.
    Baseline phenomenon: Cycle 1 delivers `in-flight` and stores permanent key `w2:src/lib.py`; after
    `w2` publishes Cycle 1 and opens a brand-new unpublished draft in Cycle 2, `w1` receives 0 notices.
    Post-fix expectation: Cycle 1 dedupes within the cycle, and Cycle 2 delivers a fresh `in-flight`
    notice for the new edit cycle.
    """
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q1 = FileQueries(store, "w1")

        # Cycle 1: w2 edits src/lib.py -> w1 gets 1 in-flight notice; second read in same cycle dedupes.
        _write_via_view(v2, "src/lib.py", b"def add(a, b):\n    return a + b + 1\n")
        c1_first = q1.on_file_touch("src/lib.py", op="read")
        assert any(n.kind.value == "in_flight" for n in c1_first.notices)
        c1_second = q1.on_file_touch("src/lib.py", op="read")
        assert not any(n.kind.value == "in_flight" for n in c1_second.notices)

        # w2 finishes Cycle 1 via publish; w1 syncs.
        assert publish(store, "w2", "cycle 1 done", ["src/lib.py"], boundary=v2).state == "published"
        assert sync(store, "w1", boundary=v1).state == "synced"

        # Cycle 2: w2 starts a brand new unpublished edit on src/lib.py -> MUST notify again!
        _write_via_view(v2, "src/lib.py", b"def add(a, b):\n    return a + b + 2\n")
        c2_first = q1.on_file_touch("src/lib.py", op="read")
        assert any(n.kind.value == "in_flight" for n in c2_first.notices)


def test_ctl_06a_peer_unpublished_draft_run_never_clears_or_leaks(tmp_path: Path) -> None:
    """CTL-06a (control): Peer pass on unpublished draft MUST NOT clear w1 staleness or leak private paths."""
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)

        s1 = r1.begin_activity("pytest -v tests/test_math.py", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        _write_via_view(v1, "src/lib.py", b"def add(a, b):\n    return a + b + 5\n")

        # w2 edits private draft + secret helper and passes pytest locally without publishing.
        _mkdir_p(v2, "private_w2")
        _write_via_view(v2, "private_w2/secret_helper.py", b"SECRET_TOKEN = 'DO_NOT_LEAK'\n")
        _write_via_view(v2, "src/lib.py", b"def add(a, b):\n    return a + b + 5\n")
        s2 = r2.begin_activity("pytest -v tests/test_math.py", ".")
        r2.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("src/lib.py", "tests/test_math.py", "private_w2/secret_helper.py"),
                exit_code=0,
            ),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )

        rep_w1 = StalenessEngine(store, "w1").analyze()
        assert [t.nodeid for t in rep_w1.stale_tests] == ["tests/test_math.py::test_add"]
        serialized = json.dumps(rep_w1.to_dict(), ensure_ascii=False)
        assert "private_w2" not in serialized
        assert "DO_NOT_LEAK" not in serialized


def test_ctl_06b_in_flight_metadata_never_leaks_draft_bytes(tmp_path: Path) -> None:
    """CTL-06b (control): In-flight notice must remain pure metadata with zero draft content leakage."""
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v2 = View(store, "w2")
        q1 = FileQueries(store, "w1")

        _write_via_view(v2, "src/lib.py", b"SECRET_UNPUBLISHED_MARKER_XYZ = 42\n")
        ctx = q1.on_file_touch("src/lib.py", op="read")
        in_flight = [n for n in ctx.notices if n.kind.value == "in_flight"]
        assert len(in_flight) == 1
        dumped = json.dumps([n.to_dict() for n in in_flight], ensure_ascii=False)
        assert "SECRET_UNPUBLISHED_MARKER_XYZ" not in dumped


# ===========================================================================
# Scenario 7: Resume / Restart Persistence, Event Delivery IDs & Legacy DBs
# ===========================================================================


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-4.1): pf_stale_notice_events stores "
        "only aggregate integer counts with no per-notice event_id or delivery-state tracking "
        "(generated vs selected_for_request vs delivered), breaking resume/audit reconciliation."
    ),
)
def test_ce_07a_stale_notice_events_persist_event_id_and_delivery_state_across_restart(
    tmp_path: Path,
) -> None:
    """CE-07a (resume & delivery audit): Stale notices must persist verifiable event IDs and delivery states.

    Observation points: SQLite `pf_stale_notice_events` schema & rows after reopening `Store`.
    Baseline phenomenon: Table has only `(session_id, command, attempt_id, stale_artifacts_count,
    stale_tests_count, ts_ns)` — zero stable `event_id`, zero target/reason fingerprint, and zero
    delivery state separating CLI generation from model receipt across restarts.
    Post-fix expectation: Persisted notice records include stable `event_id` and delivery status so
    crash/resume reuses the same ID and separates generated vs delivered notices.
    Paired control: `test_ctl_07a_staleness_and_impact_identical_across_store_reopen`.
    """
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=view))

        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 1\n")
        resp = cli.dispatch(["status"])
        assert resp.exit_code == 0

    # Reopen store (simulating process restart / --resume).
    with Store(db_path) as reopened:
        cols = {
            str(r["name"])
            for r in reopened.db.execute("PRAGMA table_info(pf_stale_notice_events)").fetchall()
        }
        assert "event_id" in cols, f"Missing stable event_id column in pf_stale_notice_events: {sorted(cols)}"
        assert any(c in cols for c in ("delivery_state", "delivered_at_ns", "delivery_status")), (
            f"Missing delivery-state column in pf_stale_notice_events: {sorted(cols)}"
        )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "TB4-R4-1.2 baseline failure (target: TB4-R4-2.1 / TB4-R4-3.1): legacy activity rows "
        "missing completeness/read_evidence are silently treated as verified-clean instead of unknown."
    ),
)
def test_ce_07b_legacy_row_missing_evidence_reports_unknown_not_verified_clean(
    tmp_path: Path,
) -> None:
    """CE-07b (legacy DB compatibility): Missing evidence fields after reopen must surface as unknown, not clean.

    Observation points: `StalenessEngine.impact(["src/lib.py"])` and `analyze()` on a reopened DB
    containing a legacy test activity with `read_evidence=NULL` and 0 recorded inputs.
    Baseline phenomenon: Reopened legacy record yields `stale_tests=(), fresh_tests=()` with no
    indication that evidence was missing/unknown.
    Post-fix expectation: Report explicitly surfaces unknown/unobserved test evidence without
    fabricating inputs or treating missing evidence as verified-clean.
    """
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)

        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        # Ensure legacy NULL read_evidence in SQLite.
        store.db.execute("UPDATE activities SET read_evidence = NULL WHERE act_id = ?", (s1.act_id,))
        store.db.commit()

    with Store(db_path) as reopened:
        rep_dict = StalenessEngine(reopened, "w1").analyze().to_dict()
        assert any(
            k in rep_dict for k in ("unknown_tests", "uncertain_tests", "unknown_coverage", "coverage_gaps")
        ), f"Expected explicit unknown-evidence section for legacy NULL row, got {sorted(rep_dict)}"


def test_ctl_07a_staleness_and_impact_identical_across_store_reopen(tmp_path: Path) -> None:
    """CTL-07a (control): Persisted staleness and impact conclusions MUST match identically before and after reopen."""
    seed = _make_minimal_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)

        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 7\n")

        eng_before = StalenessEngine(store, "w1")
        before_analyze = eng_before.analyze().to_dict()
        before_impact = eng_before.impact(["src/lib.py"]).to_dict()

    with Store(db_path) as reopened:
        eng_after = StalenessEngine(reopened, "w1")
        after_analyze = eng_after.analyze().to_dict()
        after_impact = eng_after.impact(["src/lib.py"]).to_dict()

    assert after_analyze == before_analyze
    assert after_impact == before_impact
