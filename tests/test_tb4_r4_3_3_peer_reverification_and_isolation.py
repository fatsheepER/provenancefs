"""TB4-R4-3.3 unit and integration tests for 5-condition peer re-verification
sharing, explainable evidence (`peer wN` + `pf show`), partial coverage,
local-draft/merge/conflict divergence, unknown non-promotion, and strict
cross-session private-view isolation.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    PF_TRACE_SCHEMA_VERSION,
    CoverageStatus,
    DefinitionResolution,
    InputCompleteness,
    TraceEventFrame,
    TraceEventKind,
)
from pf_core.dead_ends import discard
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


def _clean_empty_v4_trace(cmd: str) -> tuple[TraceEventFrame, ...]:
    return (
        TraceEventFrame(
            schema_version=PF_TRACE_SCHEMA_VERSION,
            ts_ns=1_000,
            pid=200,
            ppid=1,
            kind=TraceEventKind.CMD_START,
            cmd=cmd,
        ),
        TraceEventFrame(
            schema_version=PF_TRACE_SCHEMA_VERSION,
            ts_ns=2_000,
            pid=200,
            ppid=1,
            kind=TraceEventKind.CMD_END,
            exit_code=0,
        ),
    )


def _make_py_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_py"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "docs").mkdir(parents=True)
    (seed / "out").mkdir(parents=True)
    (seed / "src" / "lib.py").write_text(
        "LINE1 = 1\nLINE2 = 2\nLINE3 = 3\nLINE4 = 4\n"
        "def add(a, b):\n    return a + b\n"
        "LINE7 = 7\nLINE8 = 8\nLINE9 = 9\nLINE10 = 10\n",
        encoding="utf-8",
    )
    (seed / "src" / "config.py").write_text("RATE = 1\n", encoding="utf-8")
    (seed / "src" / "a.c").write_text("int a(void) { return 1; }\n", encoding="utf-8")
    (seed / "tests" / "test_math.py").write_text(
        "from src.lib import add\n\n"
        "def test_add():\n    assert add(1, 2) == 3\n\n"
        "def test_sub():\n    assert add(2, -1) == 1\n",
        encoding="utf-8",
    )
    (seed / "docs" / "notes.txt").write_text("doc v1\n", encoding="utf-8")
    return seed


def _make_go_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_go"
    (seed / "pkg" / "calc").mkdir(parents=True)
    (seed / "go.mod").write_text("module example.com/demo\n\ngo 1.22\n", encoding="utf-8")
    (seed / "pkg" / "calc" / "calc.go").write_text(
        "package calc\n\nfunc Add(a, b int) int { return a + b }\n",
        encoding="utf-8",
    )
    (seed / "pkg" / "calc" / "calc_test.go").write_text(
        'package calc\n\nimport "testing"\n\nfunc TestAdd(t *testing.T) {}\n',
        encoding="utf-8",
    )
    return seed


def _make_ts_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_ts"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "src" / "core.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (seed / "tests" / "core.test.ts").write_text("// test\n", encoding="utf-8")
    return seed


# ---------------------------------------------------------------------------
# 1. Exact match across languages, verify-then-publish, out-of-order clock, & pf show
# ---------------------------------------------------------------------------


def test_peer_reverification_exact_match_explainable_and_pf_show_across_languages(
    tmp_path: Path,
) -> None:
    """Matching shareable peer pass clears stale reminders across Python, Go, and TypeScript,
    exposes explainable peer metadata (`peer w2`), allows `pf show aN` ONLY after sync,
    handles verify-then-publish & out-of-order wall clocks, and re-triggers on local edits."""
    # A. Python/pytest: post-publish, verify-then-publish, out-of-order clock, & local re-edit
    py_seed = _make_py_seed(tmp_path)
    py_db = tmp_path / "py_state" / "store.sqlite3"
    with Store.initialize(py_db, py_seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)
        cli1 = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1))
        q1 = FileQueries(store, "w1")

        # w1 passes on pub #1
        s1 = r1.begin_activity("pytest -v tests/test_math.py", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )

        # w2 publishes pub #2 and runs pytest cleanly on pub #2
        _write_via_view(v2, "src/lib.py", b"def add(a, b):\n    return a + b + 0\n")
        assert publish(store, "w2", "pub 2", ["src/lib.py"], boundary=v2).state == "published"
        s2 = r2.begin_activity("pytest -v tests/test_math.py", ".")
        a2 = r2.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )

        # Before w1 syncs: pub #2 > w1.max_pub -> w1 keeps its own pub #1 state and CANNOT `pf show a2`.
        with pytest.raises(ValueError, match=rf"^unknown activity handle: '{a2.act_id}'$"):
            q1.show(a2.act_id)
        imp_before_sync = StalenessEngine(store, "w1").impact(["src/lib.py"])
        assert [t.act_id for t in imp_before_sync.fresh_tests] == [s1.act_id]

        # w1 syncs via CLI -> ZERO spurious `STALE TESTS`, explainable peer evidence, `pf show a2` works!
        sync_resp = cli1.dispatch(["sync"])
        assert sync_resp.exit_code == 0
        assert "STALE TESTS" not in sync_resp.stdout

        eng1 = StalenessEngine(store, "w1")
        rep1 = eng1.analyze()
        assert rep1.stale_tests == ()
        assert rep1.coverage_status == str(CoverageStatus.VERIFIED_CLEAN)

        imp1 = eng1.impact(["src/lib.py"])
        assert imp1.stale_tests == ()
        assert imp1.coverage_status == str(CoverageStatus.VERIFIED_CLEAN)
        assert len(imp1.fresh_tests) == 1
        ft = imp1.fresh_tests[0]
        assert ft.act_id == a2.act_id
        assert ft.session_id == "w2"
        assert ft.peer_verified is True
        assert ft.author_label == "w2"
        assert f"[pass, {a2.act_id}, peer w2]" in ft.format_compact()
        assert ft.last_trusted_evidence is not None
        assert ft.last_trusted_evidence.session_id == "w2"
        ft_dict = ft.to_dict()
        assert ft_dict["peer_verified"] is True
        assert ft_dict["session_id"] == "w2"

        show_resp = cli1.dispatch(["show", a2.act_id])
        assert show_resp.exit_code == 0
        assert a2.act_id in show_resp.stdout
        assert "src/lib.py@v2" in show_resp.stdout

        # Workflow B (verify-then-publish): w2 edits src/lib.py, tests BEFORE publish, then publishes pub #3.
        _write_via_view(v2, "src/lib.py", b"def add(a, b):\n    return a + b + 0  # v3\n")
        s3 = r2.begin_activity("pytest -v tests/test_math.py", ".")
        a3 = r2.finish_activity(
            s3,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        # Before publish: strictly invisible to w1.
        with pytest.raises(ValueError, match=rf"^unknown activity handle: '{a3.act_id}'$"):
            q1.show(a3.act_id)
        assert publish(store, "w2", "pub 3", ["src/lib.py"], boundary=v2).state == "published"
        assert sync(store, "w1", boundary=v1).state == "synced"
        assert eng1.analyze().stale_tests == ()
        assert [t.act_id for t in eng1.impact(["src/lib.py"]).fresh_tests] == [a3.act_id]
        assert q1.show(a3.act_id)[0] == "activity"

        # Workflow C (out-of-order wall clock): w2 publishes pub #4 & passes a4 BEFORE w1 runs a5 on pub #3!
        _write_via_view(v2, "src/lib.py", b"def add(a, b):\n    return a + b + 0  # v4\n")
        assert publish(store, "w2", "pub 4", ["src/lib.py"], boundary=v2).state == "published"
        s4 = r2.begin_activity("pytest -v tests/test_math.py", ".")
        a4 = r2.finish_activity(
            s4,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        # w1 (still at pub #3!) runs pytest AFTER a4 finished
        s5 = r1.begin_activity("pytest -v tests/test_math.py", ".")
        r1.finish_activity(
            s5,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        # w1 syncs to pub #4 -> w2's clean a4 (pub #4) must supersede w1's drifted a5 (pub #3)!
        assert sync(store, "w1", boundary=v1).state == "synced"
        assert eng1.analyze().stale_tests == ()
        assert [t.act_id for t in eng1.impact(["src/lib.py"]).fresh_tests] == [a4.act_id]

        # Workflow D: w1 edits src/lib.py locally -> peer pass immediately stops applying; w1's a5 becomes stale!
        _write_via_view(v1, "src/lib.py", b"def add(a, b):\n    return a + b + 777\n")
        rep_local = eng1.analyze()
        assert rep_local.coverage_status == str(CoverageStatus.STALE)
        assert [t.nodeid for t in rep_local.stale_tests] == ["tests/test_math.py::test_add"]
        assert rep_local.stale_tests[0].act_id == s5.act_id

    # B. Go (`go test -v ./pkg/calc` with unique_build_resolved)
    go_seed = _make_go_seed(tmp_path)
    go_db = tmp_path / "go_state" / "store.sqlite3"
    with Store.initialize(go_db, go_seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)

        s1 = r1.begin_activity("go test -v ./pkg/calc", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/calc/calc.go", "pkg/calc/calc_test.go"),
                exit_code=0,
            ),
            stdout=(
                "=== RUN   TestAdd\n"
                "--- PASS: TestAdd (0.01s)\n"
                "PASS\n"
                "ok  \texample.com/demo/pkg/calc\t0.02s\n"
            ),
        )
        _write_via_view(
            v2,
            "pkg/calc/calc.go",
            b"package calc\n\nfunc Add(a, b int) int { return a + b + 0 }\n",
        )
        assert publish(store, "w2", "go refactor", ["pkg/calc/calc.go"], boundary=v2).state == "published"
        s2 = r2.begin_activity("go test -v ./pkg/calc", ".")
        a2 = r2.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/calc/calc.go", "pkg/calc/calc_test.go"),
                exit_code=0,
            ),
            stdout=(
                "=== RUN   TestAdd\n"
                "--- PASS: TestAdd (0.01s)\n"
                "PASS\n"
                "ok  \texample.com/demo/pkg/calc\t0.02s\n"
            ),
        )
        assert a2.test_result is not None
        assert a2.test_result.cases[0].definition_resolution == DefinitionResolution.UNIQUE_BUILD_RESOLVED

        assert sync(store, "w1", boundary=v1).state == "synced"
        eng1 = StalenessEngine(store, "w1")
        assert eng1.analyze().stale_tests == ()
        imp_go = eng1.impact(["pkg/calc/calc.go"])
        assert imp_go.coverage_status == str(CoverageStatus.VERIFIED_CLEAN)
        assert [t.nodeid for t in imp_go.fresh_tests] == ["example.com/demo/pkg/calc::TestAdd"]
        assert imp_go.fresh_tests[0].peer_verified is True
        assert FileQueries(store, "w1").show(a2.act_id)[0] == "activity"

    # C. TypeScript (`vitest run`, file-scoped)
    ts_seed = _make_ts_seed(tmp_path)
    ts_db = tmp_path / "ts_state" / "store.sqlite3"
    with Store.initialize(ts_db, ts_seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)

        s1 = r1.begin_activity("npx vitest run tests/core.test.ts", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/core.ts", "tests/core.test.ts"), exit_code=0),
            stdout=" ✓ tests/core.test.ts  (1 test) 8ms\n Test Files  1 passed (1)\n",
        )
        _write_via_view(v2, "src/core.ts", b"export const x = 2;\n")
        assert publish(store, "w2", "ts update", ["src/core.ts"], boundary=v2).state == "published"
        s2 = r2.begin_activity("npx vitest run tests/core.test.ts", ".")
        a2 = r2.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/core.ts", "tests/core.test.ts"), exit_code=0),
            stdout=" ✓ tests/core.test.ts  (1 test) 8ms\n Test Files  1 passed (1)\n",
        )
        assert sync(store, "w1", boundary=v1).state == "synced"
        eng1 = StalenessEngine(store, "w1")
        assert eng1.analyze().stale_tests == ()
        imp_ts = eng1.impact(["src/core.ts"])
        assert [t.act_id for t in imp_ts.fresh_tests] == [a2.act_id]
        assert imp_ts.fresh_tests[0].peer_verified is True


# ---------------------------------------------------------------------------
# 2. Local drafts, 3-way auto-merge, conflicts, unrelated drafts, & stale artifact
# ---------------------------------------------------------------------------


def test_local_drafts_three_way_merge_and_conflicts_block_peer_clearance_until_resolved(
    tmp_path: Path,
) -> None:
    """Divergent local draft, byte-identical local draft, 3-way auto-merged local draft,
    sync conflict, and locally stale derived artifact all block peer clearance; resolving
    cleanly to trunk or editing only an unrelated file permits peer clearance."""
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)
        eng1 = StalenessEngine(store, "w1")

        # w1 baseline run on pub #1
        s1 = r1.begin_activity("pytest -v tests/test_math.py", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )

        # A. 3-way auto-merge: w2 edits top, publishes pub #2 & passes; w1 edits bottom and syncs.
        v2_pub2_bytes = (
            b"LINE1 = 100\nLINE2 = 2\nLINE3 = 3\nLINE4 = 4\n"
            b"def add(a, b):\n    return a + b\n"
            b"LINE7 = 7\nLINE8 = 8\nLINE9 = 9\nLINE10 = 10\n"
        )
        _write_via_view(v2, "src/lib.py", v2_pub2_bytes)
        assert publish(store, "w2", "top edit", ["src/lib.py"], boundary=v2).state == "published"
        s2 = r2.begin_activity("pytest -v tests/test_math.py", ".")
        r2.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )

        _write_via_view(
            v1,
            "src/lib.py",
            b"LINE1 = 1\nLINE2 = 2\nLINE3 = 3\nLINE4 = 4\n"
            b"def add(a, b):\n    return a + b\n"
            b"LINE7 = 7\nLINE8 = 8\nLINE9 = 9\nLINE10 = 999\n",
        )
        res_merge = sync(store, "w1", boundary=v1)
        assert res_merge.state == "synced" and len(res_merge.merged) == 1
        # w1 now holds a merged local draft combining LINE1=100 and LINE10=999 -> MUST stay stale!
        assert [t.nodeid for t in eng1.analyze().stale_tests] == ["tests/test_math.py::test_add"]

        # B. Byte-identical local draft (w1 writes exact pub #2 bytes into its local draft without discarding):
        # still a local draft in `changes` -> Condition 3 still blocks peer clearance!
        _write_via_view(v1, "src/lib.py", v2_pub2_bytes)
        assert [t.nodeid for t in eng1.analyze().stale_tests] == ["tests/test_math.py::test_add"]

        # Discard w1's local draft on src/lib.py -> cleanly at pub #2 -> peer pass now clears!
        discard(store, "w1", ["src/lib.py"], boundary=v1)
        assert eng1.analyze().stale_tests == ()

        # C. Unrelated local draft on docs/notes.txt does NOT block peer clearance for test_add!
        _write_via_view(v1, "docs/notes.txt", b"unrelated local edit\n")
        assert eng1.analyze().stale_tests == ()
        assert [t.act_id for t in eng1.impact(["src/lib.py"]).fresh_tests] == [s2.act_id]
        discard(store, "w1", ["docs/notes.txt"], boundary=v1)

        # D. Conflict on `pf sync`, then resolution via `force_theirs`:
        _write_via_view(v2, "src/lib.py", b"CONFLICT_W2 = 1\ndef add(a, b):\n    return a + b\n")
        assert publish(store, "w2", "pub 3 conflict", ["src/lib.py"], boundary=v2).state == "published"
        s3 = r2.begin_activity("pytest -v tests/test_math.py", ".")
        r2.finish_activity(
            s3,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        _write_via_view(v1, "src/lib.py", b"CONFLICT_W1 = 2\ndef add(a, b):\n    return a + b\n")
        res_conf = sync(store, "w1", boundary=v1)
        assert res_conf.state == "conflict"
        assert [t.nodeid for t in eng1.analyze().stale_tests] == ["tests/test_math.py::test_add"]

        # Resolve conflict by adopting pub #3 (`--theirs`): now w2's pub #3 pass clears w1!
        cli1 = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1))
        resp_theirs = cli1.dispatch(["sync", "--theirs", "src/lib.py"])
        assert resp_theirs.exit_code == 0
        assert "STALE TESTS" not in resp_theirs.stdout
        assert eng1.analyze().stale_tests == ()
        assert [t.act_id for t in eng1.impact(["src/lib.py"]).fresh_tests] == [s3.act_id]

        # E. Peer pass reading a derived artifact that is locally stale in w1 MUST NOT clear w1!
        sb = r2.begin_activity("sh -c 'cc src/a.c -o out/app.elf'", ".")
        _write_via_view(v2, "out/app.elf", b"\x7fELF-V1")
        r2.finish_activity(
            sb,
            observation=CommandObservation(read_paths=("src/a.c",), write_paths=("out/app.elf",), exit_code=0),
        )
        assert publish(store, "w2", "pub artifact", ["out/app.elf"], boundary=v2).state == "published"
        assert sync(store, "w1", boundary=v1).state == "synced"
        st_w1 = r1.begin_activity("pytest -v tests/test_math.py -k test_sub", ".")
        r1.finish_activity(
            st_w1,
            observation=CommandObservation(read_paths=("out/app.elf", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_sub PASSED [100%]\n1 passed in 0.01s\n",
        )
        st_w2 = r2.begin_activity("pytest -v tests/test_math.py -k test_sub", ".")
        r2.finish_activity(
            st_w2,
            observation=CommandObservation(read_paths=("out/app.elf", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_sub PASSED [100%]\n1 passed in 0.01s\n",
        )
        # w1 mutates src/a.c -> out/app.elf becomes stale in w1 -> w2's st_w2 MUST NOT mask test_sub staleness!
        _write_via_view(v1, "src/a.c", b"int a(void) { return 99; }\n")
        rep_art = eng1.analyze()
        assert "out/app.elf" in {a.artifact_path for a in rep_art.stale_artifacts}
        assert "tests/test_math.py::test_sub" in {t.nodeid for t in rep_art.stale_tests}


# ---------------------------------------------------------------------------
# 3. Partial peer coverage & protection of w1's local unpublished tests
# ---------------------------------------------------------------------------


def test_peer_partial_coverage_and_local_unpublished_tests_never_over_cleared(
    tmp_path: Path,
) -> None:
    """Filtered peer subset (`-k test_add`) clears only `test_add` while keeping `test_sub` stale;
    peer full-suite runs clear covered trunk tests without pruning w1's local unpublished test files."""
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)
        cli1 = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1))
        eng1 = StalenessEngine(store, "w1")

        # w1 creates an unpublished local test file and runs both trunk test_math.py and local test
        _write_via_view(
            v1,
            "tests/test_local_only.py",
            b"from src.lib import add\ndef test_local(): assert add(1, 1) == 2\n",
        )
        s1 = r1.begin_activity("pytest -v", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/lib.py", "tests/test_math.py", "tests/test_local_only.py"),
                exit_code=0,
            ),
            stdout=(
                "tests/test_math.py::test_add PASSED [ 33%]\n"
                "tests/test_math.py::test_sub PASSED [ 66%]\n"
                "tests/test_local_only.py::test_local PASSED [100%]\n"
                "3 passed in 0.02s\n"
            ),
        )

        # w2 edits src/lib.py, publishes pub #2, and runs ONLY `-k test_add` (partial coverage)
        _write_via_view(v2, "src/lib.py", b"def add(a, b):\n    return a + b + 0\n")
        assert publish(store, "w2", "pub 2", ["src/lib.py"], boundary=v2).state == "published"
        s2 = r2.begin_activity("pytest -v tests/test_math.py -k test_add", ".")
        r2.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )

        # w1 syncs: test_add cleared; test_sub and local test_local MUST stay stale!
        sync_resp = cli1.dispatch(["sync"])
        assert sync_resp.exit_code == 0
        assert "tests/test_math.py::test_add" not in sync_resp.stdout
        assert "tests/test_math.py::test_sub" in sync_resp.stdout

        stale_nids = {t.nodeid for t in eng1.analyze().stale_tests}
        assert stale_nids == {
            "tests/test_math.py::test_sub",
            "tests/test_local_only.py::test_local",
        }
        fresh_nids = {t.nodeid for t in eng1.impact(["src/lib.py"]).fresh_tests}
        assert fresh_nids == {"tests/test_math.py::test_add"}

        # Now w2 runs full unfiltered suite (`pytest`, suite-level summary) on trunk:
        # clears test_sub (trunk test_math.py was in w2's inputs), MUST NOT prune w1's local test_local_only.py!
        s3 = r2.begin_activity("pytest", ".")
        r2.finish_activity(
            s3,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="2 passed in 0.02s\n",
        )
        assert {t.nodeid for t in eng1.analyze().stale_tests} == {"tests/test_local_only.py::test_local"}

    # Go package-suite case: w1 has local unpublished `pkg/calc/local_test.go`, w2 runs `go test ./...`
    go_seed = _make_go_seed(tmp_path)
    go_db = tmp_path / "go_local_state" / "store.sqlite3"
    with Store.initialize(go_db, go_seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)

        _write_via_view(
            v1,
            "pkg/calc/local_test.go",
            b'package calc\n\nimport "testing"\n\nfunc TestLocal(t *testing.T) {}\n',
        )
        s1 = r1.begin_activity("go test ./...", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/calc/calc.go", "pkg/calc/calc_test.go", "pkg/calc/local_test.go"),
                exit_code=0,
            ),
            stdout="ok  \texample.com/demo/pkg/calc\t0.02s\n",
        )
        _write_via_view(v2, "pkg/calc/calc.go", b"package calc\n\nfunc Add(a, b int) int { return a + b + 0 }\n")
        assert publish(store, "w2", "go pub 2", ["pkg/calc/calc.go"], boundary=v2).state == "published"
        s2 = r2.begin_activity("go test ./...", ".")
        r2.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/calc/calc.go", "pkg/calc/calc_test.go"),
                exit_code=0,
            ),
            stdout="ok  \texample.com/demo/pkg/calc\t0.02s\n",
        )
        assert sync(store, "w1", boundary=v1).state == "synced"
        # w1 still has live local `pkg/calc/local_test.go` uncovered by w2 -> MUST stay stale!
        assert [t.nodeid for t in StalenessEngine(store, "w1").analyze().stale_tests] == [
            "example.com/demo/pkg/calc"
        ]


# ---------------------------------------------------------------------------
# 4. Private view isolation & zero leakage (partial publish, compound, writes, obs)
# ---------------------------------------------------------------------------


def test_peer_unpublished_partial_publish_compound_private_and_zero_leakage(
    tmp_path: Path,
) -> None:
    """Partial publish, compound command reading a private file, unpublished writes, and
    unpublished read observations are all rejected for BOTH sharing and `pf show`, with zero leakage."""
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)
        eng1 = StalenessEngine(store, "w1")
        q1 = FileQueries(store, "w1")
        cli1 = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1))

        s1 = r1.begin_activity("pytest -v tests/test_math.py", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )

        # Case A: Partial publish (w2 edits src/lib.py + src/config.py, tests reading both, publishes ONLY src/lib.py)
        _write_via_view(v2, "src/lib.py", b"def add(a, b):\n    return a + b + 0\n")
        _write_via_view(v2, "src/config.py", b"RATE = 999  # SECRET_CONFIG_DRAFT\n")
        s_partial = r2.begin_activity("pytest -v tests/test_math.py", ".")
        a_partial = r2.finish_activity(
            s_partial,
            observation=CommandObservation(
                read_paths=("src/lib.py", "src/config.py", "tests/test_math.py"),
                exit_code=0,
            ),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert publish(store, "w2", "only lib", ["src/lib.py"], boundary=v2).state == "published"
        assert sync(store, "w1", boundary=v1).state == "synced"
        assert [t.nodeid for t in eng1.analyze().stale_tests] == ["tests/test_math.py::test_add"]
        with pytest.raises(ValueError, match=rf"^unknown activity handle: '{a_partial.act_id}'$"):
            q1.show(a_partial.act_id)

        # Case B: Compound command with private read in act.reads + clean trunk test_inputs
        _mkdir_p(v2, "private_w2")
        _write_via_view(v2, "private_w2/secret.txt", b"TOP_SECRET_MARKER_B\n")
        s_comp = r2.begin_activity("cat private_w2/secret.txt && pytest -v tests/test_math.py", ".")
        a_comp = r2.finish_activity(
            s_comp,
            observation=CommandObservation(
                read_paths=("private_w2/secret.txt", "src/lib.py", "tests/test_math.py"),
                exit_code=0,
            ),
            stdout="TOP_SECRET_MARKER_B\ntests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        # Even if test_inputs for a unit only lists trunk files, act.reads has private_w2/secret.txt!
        lib_row = store.db.execute(
            "SELECT version FROM nodes WHERE session = 'w2' AND path = 'src/lib.py'"
        ).fetchone()
        test_row = store.db.execute(
            "SELECT version FROM nodes WHERE session = 'w2' AND path = 'tests/test_math.py'"
        ).fetchone()
        assert lib_row is not None and test_row is not None
        lib_vid = int(lib_row["version"])
        test_vid = int(test_row["version"])
        store.db.execute(
            "UPDATE activities SET input_completeness = ? WHERE act_id = ?",
            (str(InputCompleteness.OBSERVED), a_comp.act_id),
        )
        store.db.execute(
            "UPDATE pf_activity_test_cases SET test_group = 'u2', input_completeness = ? WHERE act_id = ?",
            (str(InputCompleteness.OBSERVED), a_comp.act_id),
        )
        store.db.execute(
            "INSERT OR IGNORE INTO pf_test_inputs(act_id, test_group, input_path, input_version) VALUES(?, 'u2', ?, ?)",
            (a_comp.act_id, "src/lib.py", int(lib_vid)),
        )
        store.db.execute(
            "INSERT OR IGNORE INTO pf_test_inputs(act_id, test_group, input_path, input_version) VALUES(?, 'u2', ?, ?)",
            (a_comp.act_id, "tests/test_math.py", int(test_vid)),
        )
        store.db.commit()

        assert [t.nodeid for t in eng1.analyze().stale_tests] == ["tests/test_math.py::test_add"]
        with pytest.raises(ValueError, match=rf"^unknown activity handle: '{a_comp.act_id}'$"):
            q1.show(a_comp.act_id)

        # Case C: Peer test activity that wrote an unpublished file in act.writes
        s_write = r2.begin_activity("pytest -v tests/test_math.py", ".")
        _write_via_view(v2, "private_w2/test_dump.txt", b"SECRET_DUMP_C\n")
        a_write = r2.finish_activity(
            s_write,
            observation=CommandObservation(
                read_paths=("src/lib.py", "tests/test_math.py"),
                write_paths=("private_w2/test_dump.txt",),
                exit_code=0,
            ),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert [t.nodeid for t in eng1.analyze().stale_tests] == ["tests/test_math.py::test_add"]
        with pytest.raises(ValueError, match=rf"^unknown activity handle: '{a_write.act_id}'$"):
            q1.show(a_write.act_id)

        # Case D: Peer test activity with unpublished OPEN_ONLY read observation
        s_obs = r2.begin_activity("pytest -v tests/test_math.py", ".")
        a_obs = r2.finish_activity(
            s_obs,
            observation=CommandObservation(
                read_paths=("src/lib.py", "tests/test_math.py"),
                exit_code=0,
            ),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        store.db.execute(
            """
            INSERT INTO pf_activity_read_observations(act_id, path, version, kind, first_ts_ns)
            VALUES(?, 'private_w2/secret.txt', NULL, 'open_only', 1000)
            """,
            (a_obs.act_id,),
        )
        store.db.commit()
        assert [t.nodeid for t in eng1.analyze().stale_tests] == ["tests/test_math.py::test_add"]
        with pytest.raises(ValueError, match=rf"^unknown activity handle: '{a_obs.act_id}'$"):
            q1.show(a_obs.act_id)

        # Zero leakage across every CLI & JSON query surface for w1
        for argv in (["status"], ["impact", "src/lib.py", "--json"], ["check", "--json"]):
            resp = cli1.dispatch(argv)
            assert resp.exit_code == 0
            assert "private_w2" not in resp.stdout
            assert "SECRET_CONFIG_DRAFT" not in resp.stdout
            assert "TOP_SECRET_MARKER_B" not in resp.stdout
            assert "SECRET_DUMP_C" not in resp.stdout

        # In `status --json`, staleness/lineage/activities must contain zero private peer paths,
        # and the entire payload (including Tier B in-flight metadata) must contain zero draft bytes!
        status_json_resp = cli1.dispatch(["status", "--json"])
        assert status_json_resp.exit_code == 0
        assert "SECRET_CONFIG_DRAFT" not in status_json_resp.stdout
        assert "TOP_SECRET_MARKER_B" not in status_json_resp.stdout
        assert "SECRET_DUMP_C" not in status_json_resp.stdout
        status_payload = json.loads(status_json_resp.stdout)
        status_payload.pop("in_flight_peers", None)
        assert "private_w2" not in json.dumps(status_payload, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 5. Unknown/unobserved/partial/foreign/fail never turns into pass or erases live FAIL
# ---------------------------------------------------------------------------


def test_peer_unknown_unobserved_partial_foreign_fail_never_turns_into_pass_or_erases_live_fail(
    tmp_path: Path,
) -> None:
    """Peer FAIL, foreign_tree, snapshot_isolated, unobserved, confirmed_empty, partial,
    and unknown-definition runs never clear w1 or turn unknown into pass; w1's own live FAIL
    on pub #2 is never silently erased by w2's pass on the same pub #2, whereas w1's drifted
    FAIL on pub #1 IS cleared after w2 fixes pub #2 and passes."""
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)
        eng1 = StalenessEngine(store, "w1")
        q1 = FileQueries(store, "w1")

        # w1 baseline pass on pub #1
        s1 = r1.begin_activity("pytest -v tests/test_math.py", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        # w2 publishes pub #2 and w1 syncs -> w1 is stale on test_add
        _write_via_view(v2, "src/lib.py", b"def add(a, b):\n    return a + b + 0\n")
        assert publish(store, "w2", "pub 2", ["src/lib.py"], boundary=v2).state == "published"
        assert sync(store, "w1", boundary=v1).state == "synced"
        assert [t.nodeid for t in eng1.analyze().stale_tests] == ["tests/test_math.py::test_add"]

        # 1. Peer FAIL on pub #2 -> rejected
        s_fail = r2.begin_activity("pytest -v tests/test_math.py", ".")
        a_fail = r2.finish_activity(
            s_fail,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=1),
            stdout="tests/test_math.py::test_add FAILED [100%]\n1 failed in 0.01s\n",
        )
        assert [t.nodeid for t in eng1.analyze().stale_tests] == ["tests/test_math.py::test_add"]
        with pytest.raises(ValueError, match=rf"^unknown activity handle: '{a_fail.act_id}'$"):
            q1.show(a_fail.act_id)

        # 2. Peer foreign_tree & snapshot_isolated PASS -> rejected
        s_for = r2.begin_activity("cd /tmp/clean && pytest -v tests/test_math.py", ".")
        r2.finish_activity(
            s_for,
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        s_iso = r2.begin_activity("pf run --at-base -- pytest -v tests/test_math.py", ".")
        r2.finish_activity(
            s_iso,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert [t.nodeid for t in eng1.analyze().stale_tests] == ["tests/test_math.py::test_add"]

        # 3. Peer unobserved, confirmed_empty, and partial (unseparated compound) PASS -> rejected
        s_unobs = r2.begin_activity("pytest -v tests/test_math.py", ".")
        r2.finish_activity(
            s_unobs,
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        s_empty = r2.begin_activity("pytest -v tests/test_math.py", ".")
        r2.finish_activity(
            s_empty,
            events=_clean_empty_v4_trace("pytest -v tests/test_math.py"),
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        s_part = r2.begin_activity("cat docs/notes.txt >/dev/null && pytest -v tests/test_math.py", ".")
        r2.finish_activity(
            s_part,
            observation=CommandObservation(
                read_paths=("docs/notes.txt", "src/lib.py", "tests/test_math.py"),
                exit_code=0,
            ),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert [t.nodeid for t in eng1.analyze().stale_tests] == ["tests/test_math.py::test_add"]

        # 4. Peer unknown-definition dynamic case -> NEVER turns unknown into pass
        s_dyn = r2.begin_activity("custom-runner --suite dyn", ".")
        r2.finish_activity(
            s_dyn,
            observation=CommandObservation(read_paths=("src/lib.py",), exit_code=0),
        )
        store.record_activity_test_cases(
            s_dyn.act_id,
            TestParseResult(
                act_id=s_dyn.act_id,
                framework="custom",
                cases=(
                    TestCaseOutcome(
                        nodeid="dyn::case_1",
                        status=TestCaseStatus.PASS,
                        file_path=None,
                        definition_resolution=str(DefinitionResolution.UNKNOWN),
                    ),
                ),
            ),
        )
        assert "dyn::case_1" not in {t.nodeid for t in eng1.impact(["src/lib.py"]).fresh_tests}

        # 5. w1's OWN non-drifted FAIL on pub #2 MUST NOT be erased by w2's PASS on pub #2!
        s_w1_fail = r1.begin_activity("pytest -v tests/test_math.py", ".")
        r1.finish_activity(
            s_w1_fail,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=1),
            stdout="tests/test_math.py::test_add FAILED [100%]\n1 failed in 0.01s\n",
        )
        s_w2_pass2 = r2.begin_activity("pytest -v tests/test_math.py", ".")
        r2.finish_activity(
            s_w2_pass2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        rep_live_fail = eng1.analyze()
        assert rep_live_fail.coverage_status == str(CoverageStatus.FAILED)
        assert [t.act_id for t in rep_live_fail.failed_tests] == [s_w1_fail.act_id]

        # 6. Contrast: w2 fixes bug, publishes pub #3, passes on pub #3, w1 syncs -> drifted FAIL IS cleared!
        _write_via_view(v2, "src/lib.py", b"def add(a, b):\n    return a + b + 0  # fixed\n")
        assert publish(store, "w2", "fix bug", ["src/lib.py"], boundary=v2).state == "published"
        s_w2_pass3 = r2.begin_activity("pytest -v tests/test_math.py", ".")
        r2.finish_activity(
            s_w2_pass3,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert sync(store, "w1", boundary=v1).state == "synced"
        rep_fixed = eng1.analyze()
        assert rep_fixed.stale_tests == ()
        assert rep_fixed.failed_tests == ()
        assert rep_fixed.coverage_status == str(CoverageStatus.VERIFIED_CLEAN)
        assert [t.act_id for t in eng1.impact(["src/lib.py"]).fresh_tests] == [s_w2_pass3.act_id]

        # 7. Delete + recreate test file on trunk with identical bytes -> brand-new unverified incarnation!
        orig_test = (seed / "tests" / "test_math.py").read_bytes()
        v2.unlink("tests/test_math.py", pid=100)
        assert publish(store, "w2", "delete test", ["tests/test_math.py"], boundary=v2).state == "published"
        _write_via_view(v2, "tests/test_math.py", orig_test)
        assert publish(store, "w2", "recreate test", ["tests/test_math.py"], boundary=v2).state == "published"
        assert sync(store, "w1", boundary=v1).state == "synced"
        assert eng1.analyze().stale_tests == ()
        assert eng1.impact(["tests/test_math.py"]).coverage_status == str(CoverageStatus.UNVERIFIED)
        assert eng1.impact(["src/lib.py"]).fresh_tests == ()

    # 8. Ambiguous Go test definition (same func name in two *_test.go files -> definition_resolution=unknown)
    go_seed = _make_go_seed(tmp_path)
    (go_seed / "pkg" / "calc" / "dup_a_test.go").write_text(
        'package calc\n\nimport "testing"\n\nfunc TestDup(t *testing.T) {}\n',
        encoding="utf-8",
    )
    (go_seed / "pkg" / "calc" / "dup_b_test.go").write_text(
        'package calc\n\nimport "testing"\n\nfunc TestDup(t *testing.T) {}\n',
        encoding="utf-8",
    )
    go_db = tmp_path / "go_ambig_state" / "store.sqlite3"
    with Store.initialize(go_db, go_seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v2 = View(store, "w2")
        r2 = ActivityRecorder(store, "w2", boundary=v2)

        s_amb = r2.begin_activity("go test -v ./pkg/calc -run TestDup", ".")
        a_amb = r2.finish_activity(
            s_amb,
            observation=CommandObservation(
                read_paths=(
                    "go.mod",
                    "pkg/calc/calc.go",
                    "pkg/calc/dup_a_test.go",
                    "pkg/calc/dup_b_test.go",
                ),
                exit_code=0,
            ),
            stdout=(
                "=== RUN   TestDup\n"
                "--- PASS: TestDup (0.01s)\n"
                "PASS\n"
                "ok  \texample.com/demo/pkg/calc\t0.02s\n"
            ),
        )
        assert a_amb.test_result is not None
        assert a_amb.test_result.cases[0].definition_resolution == DefinitionResolution.UNKNOWN
        # w1 must NOT treat w2's ambiguous unknown-definition case as verified_clean!
        imp_w1 = StalenessEngine(store, "w1").impact(["pkg/calc/calc.go"])
        assert imp_w1.fresh_tests == ()
        assert imp_w1.coverage_status == str(CoverageStatus.UNVERIFIED)


# ---------------------------------------------------------------------------
# 6. Persistence across reopen & legacy read-only DB zero-write safety
# ---------------------------------------------------------------------------


def test_peer_reverification_persistence_reopen_and_legacy_readonly_compat(tmp_path: Path) -> None:
    """Peer re-verification results match identically before & after reopen; legacy NULL
    workspace_scope rows from peers stay non-promotable under read-only open with zero writes."""
    seed = _make_py_seed(tmp_path)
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
        _write_via_view(v2, "src/lib.py", b"def add(a, b):\n    return a + b + 0\n")
        assert publish(store, "w2", "pub 2", ["src/lib.py"], boundary=v2).state == "published"
        s2 = r2.begin_activity("pytest -v tests/test_math.py", ".")
        a2 = r2.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert sync(store, "w1", boundary=v1).state == "synced"

        eng_before = StalenessEngine(store, "w1")
        before_analyze = eng_before.analyze().to_dict()
        before_impact = eng_before.impact(["src/lib.py"]).to_dict()

    with Store(db_path) as reopened:
        eng_after = StalenessEngine(reopened, "w1")
        assert eng_after.analyze().to_dict() == before_analyze
        assert eng_after.impact(["src/lib.py"]).to_dict() == before_impact

        # Simulate legacy NULL workspace_scope on w2's activity -> must NOT promote under read-only open!
        reopened.db.execute(
            "UPDATE activities SET workspace_scope = NULL WHERE act_id = ?",
            (a2.act_id,),
        )
        reopened.db.execute(
            "UPDATE pf_activity_test_cases SET workspace_scope = NULL WHERE act_id = ?",
            (a2.act_id,),
        )
        reopened.db.commit()

    # Checkpoint & record hash before read-only open
    with Store(db_path) as ck:
        ck.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for suffix in ("-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()
    hash_before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    with Store(db_path, read_only=True) as ro_store:
        rep_ro = StalenessEngine(ro_store, "w1").analyze()
        assert [t.nodeid for t in rep_ro.stale_tests] == ["tests/test_math.py::test_add"]
        with pytest.raises(ValueError, match=rf"^unknown activity handle: '{a2.act_id}'$"):
            FileQueries(ro_store, "w1").show(a2.act_id)

    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == hash_before
    wal_path = Path(f"{db_path}-wal")
    assert (not wal_path.exists()) or wal_path.stat().st_size == 0
