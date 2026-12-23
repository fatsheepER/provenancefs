"""TB4-R4-3.1 unit and integration tests for non-masking supersession, 7-state
coverage status, `latest_attempt` vs `last_trusted_evidence`, concurrent
completion ordering, delete-then-recreate incarnations, partial non-degradation,
and legacy read-only compatibility.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import struct
from pathlib import Path

from pf_core.active_trace import ActiveTraceEntry
from pf_core.activity import ActivityRecorder, get_activity
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    PF_TRACE_SCHEMA_VERSION,
    CoverageStatus,
    InputCompleteness,
    TraceEventFrame,
    TraceEventKind,
    WorkspaceScope,
)
from pf_core.dead_ends import discard
from pf_core.observer import PF_STDIO_MAGIC, CommandObservation
from pf_core.plugin_api import TestCaseStatus
from pf_core.shell_syntax import extract_cd_target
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


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_trace_jsonl(path: Path, frames: tuple[TraceEventFrame, ...]) -> None:
    path.write_text("".join(f.to_jsonl() for f in frames), encoding="utf-8")


def _write_stdio_frames(path: Path, entries: tuple[tuple[int, int, int, int, int, bytes], ...]) -> None:
    hdr = struct.Struct("<IB3xQQqI")
    buf = bytearray(PF_STDIO_MAGIC)
    for unit_seq, fd, dev, ino, ts_ns, payload in entries:
        buf.extend(hdr.pack(unit_seq, fd, dev, ino, ts_ns, len(payload)))
        buf.extend(payload)
    path.write_bytes(bytes(buf))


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
    (seed / "tools").mkdir(parents=True)
    (seed / "src" / "lib.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (seed / "src" / "never_tested.py").write_text("UNUSED = True\n", encoding="utf-8")
    (seed / "tests" / "test_math.py").write_text(
        "from src.lib import add\n\ndef test_add():\n    assert add(1, 2) == 3\n\n"
        "def test_sub():\n    assert add(2, -1) == 1\n",
        encoding="utf-8",
    )
    (seed / "docs" / "notes.txt").write_text("doc v1\n", encoding="utf-8")
    (seed / "tools" / "run.sh").write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    os.chmod(seed / "tools" / "run.sh", 0o644)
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
# 1. Foreign-tree & snapshot-isolated non-masking across languages & trace modes
# ---------------------------------------------------------------------------


def test_foreign_tree_and_snapshot_isolated_never_mask_in_tree_across_languages(tmp_path: Path) -> None:
    """Foreign-tree (`cd /tmp/...`, `su -c 'cd /tmp/...'`, `/tmp/...` target, clean v4 confirmed_empty)
    and `snapshot_isolated` (`pf run --at-base`) never overwrite in-tree lineage while history stays intact."""
    # Verify POSIX `su -c` cd extraction without benchmark hardcoding.
    assert extract_cd_target("su builder -c 'cd /tmp/cleanrepo && go test ./...'") == "/tmp/cleanrepo"

    # A. Go with `su builder -c 'cd /tmp/cleanrepo && go test ./...'` AND clean v4 confirmed_empty trace
    go_seed = _make_go_seed(tmp_path)
    go_db = tmp_path / "go_state" / "store.sqlite3"
    with Store.initialize(go_db, go_seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("go test ./...", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/calc/calc.go", "pkg/calc/calc_test.go"),
                exit_code=0,
            ),
            stdout="ok  \texample.com/demo/pkg/calc\t0.02s\n",
        )

        # Foreign-tree via `su` + clean v4 trace (`confirmed_empty`, 0 workspace reads)
        su_cmd = "su builder -c 'cd /tmp/cleanrepo && go test ./...'"
        s2 = rec.begin_activity(su_cmd, ".")
        a2 = rec.finish_activity(
            s2,
            events=_clean_empty_v4_trace(su_cmd),
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout="ok  \texample.com/demo/pkg/calc\t0.02s\n",
        )
        assert a2.workspace_scope == str(WorkspaceScope.FOREIGN_TREE)
        assert a2.input_completeness == str(InputCompleteness.CONFIRMED_EMPTY)

        # Snapshot-isolated (`pf run --at-base`)
        s3 = rec.begin_activity("pf run --at-base -- go test ./...", ".")
        a3 = rec.finish_activity(
            s3,
            observation=CommandObservation(read_paths=(), exit_code=1),
            stdout="FAIL\texample.com/demo/pkg/calc\t0.02s\n",
        )
        assert a3.workspace_scope == str(WorkspaceScope.SNAPSHOT_ISOLATED)

        # In-tree evidence survives intact, and historical a2/a3 remain queryable.
        imp = eng.impact(["go.mod"])
        assert [t.nodeid for t in imp.fresh_tests] == ["example.com/demo/pkg/calc"]
        assert imp.failed_tests == ()
        assert get_activity(store, a2.act_id) is not None
        assert get_activity(store, a3.act_id) is not None

        _write_via_view(view, "go.mod", b"module example.com/demo\n\ngo 1.23\n")
        assert [t.nodeid for t in eng.analyze().stale_tests] == ["example.com/demo/pkg/calc"]

    # B. Python pytest with foreign absolute target AND clean v4 confirmed_empty trace
    py_seed = _make_py_seed(tmp_path)
    py_db = tmp_path / "py_state" / "store.sqlite3"
    with Store.initialize(py_db, py_seed, origin="unit") as store:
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

        # Clean v4 trace (`confirmed_empty`) targeting external checkout while cwd="."
        ext_cmd = "pytest -v /tmp/other_checkout/tests/test_math.py"
        s2 = rec.begin_activity(ext_cmd, ".")
        a2 = rec.finish_activity(
            s2,
            events=_clean_empty_v4_trace(ext_cmd),
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert a2.test_result is not None
        assert a2.test_result.cases[0].workspace_scope == str(WorkspaceScope.FOREIGN_TREE)

        imp_lib = eng.impact(["src/lib.py"])
        assert [t.nodeid for t in imp_lib.fresh_tests] == ["tests/test_math.py::test_add"]
        assert imp_lib.coverage_status == str(CoverageStatus.VERIFIED_CLEAN)
        assert eng.impact(["src/never_tested.py"]).coverage_status == str(CoverageStatus.UNVERIFIED)

        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 1\n")
        assert [t.nodeid for t in eng.analyze().stale_tests] == ["tests/test_math.py::test_add"]

    # C. TypeScript vitest: foreign-tree PASS never clears an active in-tree FAIL
    ts_seed = _make_ts_seed(tmp_path)
    ts_db = tmp_path / "ts_state" / "store.sqlite3"
    with Store.initialize(ts_db, ts_seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("npx vitest run tests/core.test.ts", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/core.ts", "tests/core.test.ts"), exit_code=0),
            stdout=" ✓ tests/core.test.ts  (1 test) 8ms\n Test Files  1 passed (1)\n",
        )
        _write_via_view(view, "src/core.ts", b"export const x = 2;\n")
        s2 = rec.begin_activity("npx vitest run tests/core.test.ts", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/core.ts", "tests/core.test.ts"), exit_code=1),
            stdout=" ❯ tests/core.test.ts  (1 test | 1 failed) 8ms\n Test Files  1 failed (1)\n",
        )

        # Foreign-tree passing run in /tmp/copy must NOT clear the in-tree FAIL!
        s3 = rec.begin_activity("cd /tmp/copy && npx vitest run tests/core.test.ts", ".")
        rec.finish_activity(
            s3,
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout=" ✓ tests/core.test.ts  (1 test) 8ms\n Test Files  1 passed (1)\n",
        )

        rep = eng.analyze()
        assert rep.coverage_status == str(CoverageStatus.FAILED)
        assert len(rep.failed_tests) == 1
        assert rep.failed_tests[0].act_id == s2.act_id
        assert rep.failed_tests[0].last_trusted_evidence is not None
        assert rep.failed_tests[0].last_trusted_evidence.act_id == s1.act_id


# ---------------------------------------------------------------------------
# 2. Honest FAIL/ERROR exposure, subset reruns & last_trusted_evidence
# ---------------------------------------------------------------------------


def test_new_failure_exposes_failed_status_and_preserves_last_trusted_evidence(tmp_path: Path) -> None:
    """In-tree FAIL exposes `failed_tests` + `coverage_status=failed` + `last_trusted_evidence`;
    full-file rerun where sibling fails still carries prior `last_trusted_evidence`; CLI formats `FAILED TESTS`."""
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws", boundary=view))

        # a1: Full suite passes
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
        assert eng.analyze().coverage_status == str(CoverageStatus.VERIFIED_CLEAN)

        # Edit src/lib.py -> both stale
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 1\n")
        assert eng.analyze().coverage_status == str(CoverageStatus.STALE)

        # a2: Full file rerun where test_add PASSES and test_sub FAILS (tests prior_trusted_by_key across Rule A!)
        s2 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=1),
            stdout=(
                "tests/test_math.py::test_add PASSED [ 50%]\n"
                "tests/test_math.py::test_sub FAILED [100%]\n"
                "1 failed, 1 passed in 0.02s\n"
            ),
        )
        rep = eng.analyze()
        assert rep.coverage_status == str(CoverageStatus.FAILED)
        assert rep.stale_tests == ()
        assert len(rep.failed_tests) == 1
        ft = rep.failed_tests[0]
        assert ft.nodeid == "tests/test_math.py::test_sub"
        assert ft.act_id == s2.act_id
        assert ft.status == TestCaseStatus.FAIL
        assert ft.last_trusted_evidence is not None
        assert ft.last_trusted_evidence.act_id == s1.act_id

        # CLI status / check / impact expose FAILED TESTS & JSON coverage_status="failed"
        for argv in (["status"], ["check"], ["impact", "src/lib.py"]):
            resp_txt = cli.dispatch(argv)
            assert resp_txt.exit_code == 0
            assert "FAILED TESTS" in resp_txt.stdout
            assert "[fail, a2]" in resp_txt.stdout
            resp_json = cli.dispatch([*argv, "--json"])
            payload = json.loads(resp_json.stdout)
            assert payload["coverage_status"] == "failed"
            assert payload["failed_test_count"] == 1

        # Edit src/lib.py again -> test_sub moves to stale_tests (still carrying last_trusted=a1)
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b\n")
        rep_stale = eng.analyze()
        assert rep_stale.coverage_status == str(CoverageStatus.STALE)
        assert rep_stale.failed_tests == ()
        by_nid = {t.nodeid: t for t in rep_stale.stale_tests}
        assert by_nid["tests/test_math.py::test_sub"].last_status == TestCaseStatus.FAIL
        assert by_nid["tests/test_math.py::test_sub"].last_trusted_evidence is not None
        assert by_nid["tests/test_math.py::test_sub"].last_trusted_evidence.act_id == s1.act_id


# ---------------------------------------------------------------------------
# 3. Revert to identical bytes vs chmod +x vs delete-then-recreate incarnations
# ---------------------------------------------------------------------------


def test_revert_to_old_bytes_vs_delete_then_recreate_same_name(tmp_path: Path) -> None:
    """Reverting in-place to byte+exec-identical content returns `verified_clean`;
    deleting (unlink or discard) and recreating with identical OR different bytes starts
    a brand-new `unverified` incarnation without inheriting retired runs."""
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        orig_test_bytes = (seed / "tests" / "test_math.py").read_bytes()
        orig_lib_bytes = (seed / "src" / "lib.py").read_bytes()

        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/lib.py", "tests/test_math.py", "tools/run.sh"),
                exit_code=0,
            ),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert eng.impact(["src/lib.py"]).coverage_status == str(CoverageStatus.VERIFIED_CLEAN)

        # A. Edit src/lib.py then revert to exact original bytes (same incarnation) -> verified_clean!
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return 0\n")
        assert eng.impact(["src/lib.py"]).coverage_status == str(CoverageStatus.STALE)
        _write_via_view(view, "src/lib.py", orig_lib_bytes)
        assert eng.analyze().stale_tests == ()
        assert eng.impact(["src/lib.py"]).coverage_status == str(CoverageStatus.VERIFIED_CLEAN)

        # B. chmod +x on tools/run.sh (identical bytes, different exec bit) -> still stale!
        view.metadata("tools/run.sh", pid=100, permissions=0o755)
        assert [t.nodeid for t in eng.analyze().stale_tests] == ["tests/test_math.py::test_add"]
        view.metadata("tools/run.sh", pid=100, permissions=0o644)
        assert eng.analyze().stale_tests == ()

        # C. Delete tests/test_math.py -> retired!
        view.unlink("tests/test_math.py", pid=100)
        assert eng.analyze().stale_tests == ()
        assert eng.impact(["tests/test_math.py"]).coverage_status == str(CoverageStatus.RETIRED)
        assert get_activity(store, s1.act_id) is not None

        # D. Recreate tests/test_math.py with IDENTICAL bytes -> brand-new incarnation (`unverified`, NOT clean!)
        _write_via_view(view, "tests/test_math.py", orig_test_bytes)
        assert eng.analyze().stale_tests == ()
        assert eng.impact(["tests/test_math.py"]).coverage_status == str(CoverageStatus.UNVERIFIED)
        assert eng.impact(["src/lib.py"]).fresh_tests == ()

        # E. Delete again and recreate with DIFFERENT bytes -> still `unverified` (NOT falsely stale from a1!)
        view.unlink("tests/test_math.py", pid=100)
        _write_via_view(view, "tests/test_math.py", b"def test_brand_new(): assert True\n")
        assert eng.analyze().stale_tests == ()
        assert eng.impact(["tests/test_math.py"]).coverage_status == str(CoverageStatus.UNVERIFIED)

        # F. Run pytest on the brand-new incarnation -> fresh tracking starts cleanly
        s2 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_brand_new PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert eng.impact(["tests/test_math.py"]).coverage_status == str(CoverageStatus.VERIFIED_CLEAN)

        # G. Discard of newly-created local test + recreate with identical bytes -> also brand-new `unverified`!
        _write_via_view(view, "tests/test_ephemeral.py", b"def test_e(): assert True\n")
        s3 = rec.begin_activity("pytest -v tests/test_ephemeral.py", ".")
        rec.finish_activity(
            s3,
            observation=CommandObservation(read_paths=("tests/test_ephemeral.py",), exit_code=0),
            stdout="tests/test_ephemeral.py::test_e PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert eng.impact(["tests/test_ephemeral.py"]).coverage_status == str(CoverageStatus.VERIFIED_CLEAN)
        discard(store, "w1", ["tests/test_ephemeral.py"], boundary=view)
        assert eng.impact(["tests/test_ephemeral.py"]).coverage_status == str(CoverageStatus.RETIRED)
        _write_via_view(view, "tests/test_ephemeral.py", b"def test_e(): assert True\n")
        assert eng.impact(["tests/test_ephemeral.py"]).coverage_status == str(CoverageStatus.UNVERIFIED)


# ---------------------------------------------------------------------------
# 4. Coverage-shrinking PARTIAL non-degradation (PASS and FAIL)
# ---------------------------------------------------------------------------


def test_partial_coverage_shrink_preserves_proven_dependencies_and_surfaces_gaps_and_failures(
    tmp_path: Path,
) -> None:
    """A coverage-shrinking `partial` run preserves incumbent `observed` dependencies,
    updates `latest_attempt`, emits `unknown_coverage`, and exposes `partial` FAIL immediately."""
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # a1: clean observed run reading src/lib.py and tests/test_math.py
        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )

        # a2: unseparated compound command (partial, narrowed to tests/test_math.py only) PASS
        s2 = rec.begin_activity("cat docs/notes.txt >/dev/null && pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("docs/notes.txt", "src/lib.py", "tests/test_math.py"),
                exit_code=0,
            ),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )

        # Coverage shrunk: a1's dependency on src/lib.py is preserved AND a2 gap is surfaced.
        imp_before = eng.impact(["src/lib.py"])
        assert [t.nodeid for t in imp_before.fresh_tests] == ["tests/test_math.py::test_add"]
        assert imp_before.fresh_tests[0].act_id == s1.act_id
        assert imp_before.fresh_tests[0].latest_attempt is not None
        assert imp_before.fresh_tests[0].latest_attempt.act_id == s2.act_id
        assert any(u.act_id == s2.act_id and u.reason == "unseparated_compound" for u in imp_before.unknown_coverage)
        assert imp_before.coverage_status == str(CoverageStatus.PARTIAL)

        # Mutating src/lib.py STILL marks test_add stale!
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 5\n")
        rep_stale = eng.analyze()
        assert [t.nodeid for t in rep_stale.stale_tests] == ["tests/test_math.py::test_add"]
        assert rep_stale.stale_tests[0].act_id == s1.act_id

        # a3: unseparated compound command FAILS -> failure is exposed while src/lib.py link remains!
        s3 = rec.begin_activity("cat docs/notes.txt >/dev/null && pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("docs/notes.txt", "src/lib.py", "tests/test_math.py"),
                exit_code=1,
            ),
            stdout="tests/test_math.py::test_add FAILED [100%]\n1 failed in 0.01s\n",
        )
        rep_fail = eng.analyze()
        assert rep_fail.coverage_status == str(CoverageStatus.FAILED)
        assert len(rep_fail.failed_tests) == 1
        assert rep_fail.failed_tests[0].act_id == s3.act_id
        assert rep_fail.failed_tests[0].last_trusted_evidence is not None
        assert rep_fail.failed_tests[0].last_trusted_evidence.act_id == s1.act_id

        imp_fail = eng.impact(["src/lib.py"])
        assert imp_fail.coverage_status == str(CoverageStatus.FAILED)
        assert [t.act_id for t in imp_fail.failed_tests] == [s3.act_id]


# ---------------------------------------------------------------------------
# 5. Concurrent completion ordering
# ---------------------------------------------------------------------------


def test_concurrent_overlapping_completion_never_lets_stale_slow_run_overwrite_newer_run(
    tmp_path: Path,
) -> None:
    """When slow `a1` started on v1 and finishes AFTER fast `a2` started on v2,
    `a1` must NEVER overwrite `a2` (neither masking `a2` PASS with false staleness nor
    hiding `a2` FAIL)."""
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1")
        eng = StalenessEngine(store, "w1")
        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        # Edit src/lib.py to v2 while a1 is still running.
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 1\n")
        # Fast a2 begins at t=300 against src/lib.py@v2 and finishes FIRST at t=400 (PASS).
        s2 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        # Slow a1 finishes AFTER a2 at t=500 (PASS on stale v1).
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        # Pin explicit overlapping timestamps in SQLite to guarantee deterministic overlap window.
        store.db.execute(
            "UPDATE activities SET started_ns = 1000, ended_ns = 5000 WHERE act_id = ?", (s1.act_id,)
        )
        store.db.execute(
            "UPDATE activities SET started_ns = 3000, ended_ns = 4000 WHERE act_id = ?", (s2.act_id,)
        )
        store.db.commit()

        rep_pass = eng.analyze()
        assert rep_pass.stale_tests == ()
        assert rep_pass.coverage_status == str(CoverageStatus.VERIFIED_CLEAN)
        imp_pass = eng.impact(["src/lib.py"])
        assert [t.act_id for t in imp_pass.fresh_tests] == [s2.act_id]

        # Same overlap with a3 FAIL on v3 while slow a4 started on v2 finishes later with PASS:
        s4_slow = rec.begin_activity("pytest -v tests/test_math.py", ".")
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 2\n")
        s3_fast = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s3_fast,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=1),
            stdout="tests/test_math.py::test_add FAILED [100%]\n1 failed in 0.01s\n",
        )
        rec.finish_activity(
            s4_slow,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        store.db.execute(
            "UPDATE activities SET started_ns = 10000, ended_ns = 15000 WHERE act_id = ?", (s4_slow.act_id,)
        )
        store.db.execute(
            "UPDATE activities SET started_ns = 12000, ended_ns = 14000 WHERE act_id = ?", (s3_fast.act_id,)
        )
        store.db.commit()

        rep_fail = eng.analyze()
        assert rep_fail.coverage_status == str(CoverageStatus.FAILED)
        assert [t.act_id for t in rep_fail.failed_tests] == [s3_fast.act_id]


# ---------------------------------------------------------------------------
# 6. Legacy NULL-column DB (Case C pattern), read-only zero writes & in-flight parity
# ---------------------------------------------------------------------------


def test_legacy_null_db_case_c_pattern_read_only_and_inflight_parity(tmp_path: Path) -> None:
    """Legacy pre-R4 rows with NULL `input_completeness`/`workspace_scope` (Case C: observed `a1`
    followed by 0-read `a2`) preserve `a1` on read-only open with zero file mutation;
    and in-flight overlay matches committed and reopened snapshots identically."""
    seed = _make_go_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)

        # Simulate legacy a235 (read_evidence='syscall', observed reads) -> a285 (read_evidence='syscall', 0 reads)
        s1 = rec.begin_activity("go test ./...", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/calc/calc.go", "pkg/calc/calc_test.go"),
                exit_code=0,
            ),
            stdout="ok  \texample.com/demo/pkg/calc\t0.02s\n",
        )
        s2 = rec.begin_activity("cd /tmp/cleanrepo && go test ./...", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout="ok  \texample.com/demo/pkg/calc\t0.02s\n",
        )
        # Wipe new R4 columns to simulate pre-R4 legacy DB rows verbatim.
        store.db.execute(
            "UPDATE activities SET read_evidence = 'syscall', input_completeness = NULL, workspace_scope = NULL"
        )
        store.db.execute(
            "UPDATE pf_activity_test_cases SET input_completeness = NULL, definition_resolution = NULL, workspace_scope = NULL"
        )
        store.db.commit()

    # Copy to isolated path and verify read-only open mutates zero bytes AND preserves a1.
    ro_copy = tmp_path / "ro_copy.sqlite3"
    shutil.copy2(db_path, ro_copy)
    before_hash = _sha256_file(ro_copy)
    with Store(ro_copy, read_only=True) as ro_store:
        eng_ro = StalenessEngine(ro_store, "w1")
        imp_ro = eng_ro.impact(["go.mod"])
        assert [t.nodeid for t in imp_ro.fresh_tests] == ["example.com/demo/pkg/calc"]
        assert imp_ro.fresh_tests[0].act_id == s1.act_id
    assert _sha256_file(ro_copy) == before_hash

    # In-flight overlay vs committed vs reopened parity for a foreign-tree trace after in-tree run
    py_seed = _make_py_seed(tmp_path)
    py_db = tmp_path / "parity" / "store.sqlite3"
    ws_root = "/ws"
    with Store.initialize(py_db, py_seed, origin="unit") as store:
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

        # Now start an in-flight foreign-tree pytest run with exited unit in trace+stdio.
        cmd_foreign = "cd /tmp/copy && pytest -v tests/test_math.py"
        s2 = rec.begin_activity(cmd_foreign, ".")
        trace_path = tmp_path / "t2.jsonl"
        stdio_path = tmp_path / "t2.stdio"
        frames = (
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                ts_ns=10_000,
                pid=300,
                ppid=1,
                kind=TraceEventKind.CMD_START,
                cmd=cmd_foreign,
                cwd=ws_root,
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                ts_ns=11_000,
                pid=301,
                ppid=300,
                tgid=301,
                kind=TraceEventKind.EXEC,
                path="/usr/bin/pytest",
                cwd="/tmp/copy",
                extra={"argv": ["pytest", "-v", "tests/test_math.py"], "unit_seq": 1},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                ts_ns=12_000,
                pid=301,
                ppid=300,
                tgid=301,
                kind=TraceEventKind.PROC_EXIT,
                exit_code=0,
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                ts_ns=13_000,
                pid=300,
                ppid=1,
                kind=TraceEventKind.CMD_END,
                exit_code=0,
            ),
        )
        _write_trace_jsonl(trace_path, frames)
        _write_stdio_frames(
            stdio_path,
            ((1, 1, 0, 0, 11_500, b"tests/test_math.py::test_add FAILED [100%]\n1 failed in 0.01s\n"),),
        )
        active = ActiveTraceEntry(
            store_path=py_db,
            session_id="w1",
            act_id=s2.act_id,
            cmd=cmd_foreign,
            cwd=".",
            workspace_root=ws_root,
            host_trace_path=trace_path,
            host_stdio_path=stdio_path,
            started_ns=s2.started_ns,
            pre_snapshot=s2.pre_snapshot,
        )
        inflight_analyze = eng.analyze(active_trace=active).to_dict()
        inflight_impact = eng.impact(["src/lib.py"], active_trace=active).to_dict()

        rec.finish_activity(
            s2,
            events=frames,
            workspace_root=ws_root,
            stdio_frames=((1, 1, 0, 0, 11_500, b""),) if False else (),
            observation=CommandObservation(read_paths=(), exit_code=1),
            stdout="tests/test_math.py::test_add FAILED [100%]\n1 failed in 0.01s\n",
        )
        committed_analyze = eng.analyze().to_dict()
        committed_impact = eng.impact(["src/lib.py"]).to_dict()
        assert inflight_analyze == committed_analyze
        assert inflight_impact == committed_impact
        assert committed_impact["coverage_status"] == str(CoverageStatus.VERIFIED_CLEAN)
        assert [t["act_id"] for t in committed_impact["fresh_tests"]] == [s1.act_id]

    with Store(py_db) as reopened:
        eng2 = StalenessEngine(reopened, "w1")
        assert eng2.analyze().to_dict() == committed_analyze
        assert eng2.impact(["src/lib.py"]).to_dict() == committed_impact


def test_unknown_coverage_status_for_legacy_null_row_not_verified_clean(tmp_path: Path) -> None:
    """A standalone legacy row with NULL `read_evidence` and 0 inputs reports `coverage_status == 'unknown'`."""
    seed = _make_py_seed(tmp_path)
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
        store.db.execute(
            "UPDATE activities SET read_evidence = NULL, input_completeness = NULL, workspace_scope = NULL"
        )
        store.db.execute(
            "UPDATE pf_activity_test_cases SET input_completeness = NULL, workspace_scope = NULL"
        )
        store.db.commit()

    with Store(db_path, read_only=True) as ro:
        eng = StalenessEngine(ro, "w1")
        rep = eng.analyze()
        assert rep.coverage_status == str(CoverageStatus.UNKNOWN)
        assert any(u.reason == "legacy_missing_evidence" for u in rep.unknown_coverage)
        imp = eng.impact(["src/lib.py"])
        assert imp.coverage_status == str(CoverageStatus.UNKNOWN)


def test_deleted_then_recreated_artifact_not_falsely_verified_clean(tmp_path: Path) -> None:
    """C/shell non-test artifact deleted then recreated with identical bytes is `unverified`, not `verified_clean`."""
    seed = tmp_path / "seed_c"
    (seed / "src").mkdir(parents=True)
    (seed / "out").mkdir(parents=True)
    (seed / "src" / "a.c").write_text("int main(void) { return 0; }\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("sh -c 'cc src/a.c -o out/app.elf'", ".")
        _write_via_view(view, "out/app.elf", b"\x7fELF-BIN-V1", mode=0o755)
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/a.c",), write_paths=("out/app.elf",), exit_code=0),
        )
        assert eng.impact(["src/a.c"]).coverage_status == str(CoverageStatus.VERIFIED_CLEAN)

        view.unlink("out/app.elf", pid=100)
        assert eng.impact(["out/app.elf"]).coverage_status == str(CoverageStatus.RETIRED)

        _write_via_view(view, "out/app.elf", b"\x7fELF-BIN-V1", mode=0o755)
        assert eng.impact(["out/app.elf"]).coverage_status == str(CoverageStatus.UNVERIFIED)
        assert eng.impact(["src/a.c"]).fresh_artifacts == ()
        assert eng.analyze().stale_artifacts == ()
