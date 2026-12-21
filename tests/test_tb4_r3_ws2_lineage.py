"""WS-2 acceptance & regression tests (NOTE-550 §3 & §7.3):

1. Contract 1: Pre-warmed `__pycache__/*.pyc` + real `pf-trace` + `unittest -v` -> 100% non-null `file_path`
   (both committed `ActivityRecorder` and `StalenessEngine` in-flight overlay).
2. Contract 2: Primary framework ownership hard boundary (`claimed_unit_ids` + subtrees + whole-command fallback)
   prevents `StandaloneTestScriptPlugin` from hijacking matched framework units (including `Ran 0 tests`).
3. Contract 3: Three-granularity model (`scope`: `case | file | suite`, `suite_key`) & deterministic override
   algebra across all 6 test frameworks (`unittest`, `pytest`, `go_test`, `cargo_test`, `jest`, `vitest`) +
   negative safety guards (`-k`/`-m`/`-run`/`-skip`/`-f`/`--exact`/single-method, `Ran 0 tests`, `FAIL`/`ERROR`,
   non-superset/uncovered scopes).
4. Contract 4: `pf-trace` kernel `/proc/<tid>/exe` ground truth (`exe_realpath` -> `ExecutionUnitSummary.exec_realpath`),
   merging non-framework custom commands across symlink aliases (`python` vs `python3`) with zero heuristics,
   and graceful omission on `chmod 111` / unreadable `/proc/<tid>/exe`.
5. Legacy `store.sqlite3` migration compatibility (`Store._migrate_schema()` + read-only legacy store reads).
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.contracts import TraceEventKind
from pf_core.observer import (
    CommandObservation,
    ExecutionUnitSummary,
    TimeoutBudget,
    run_observed_command,
)
from pf_core.plugin_api import (
    BaseTestParserPlugin,
    PluginRegistry,
    TestCaseOutcome,
    TestCaseStatus,
    TestParseContext,
    TestParseResult,
)
from pf_core.staleness import ActiveTraceEntry, StalenessEngine
from pf_core.store import Store
from pf_core.view import View
from pf_plugins import build_default_registry
from pf_plugins.test_parsers.cargo_test import CargoTestParserPlugin
from pf_plugins.test_parsers.go_test import GoTestParserPlugin
from pf_plugins.test_parsers.js_tests import JestParserPlugin, VitestParserPlugin
from pf_plugins.test_parsers.python_tests import PytestParserPlugin, UnittestParserPlugin
from pf_plugins.test_parsers.standalone_script import StandaloneTestScriptPlugin

pytestmark = pytest.mark.real_stack


def _trace_bin() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    native_dir = repo_root / "native"
    binary = native_dir / "build" / "pf-trace"
    if not binary.is_file():
        if shutil.which("gcc") is None:
            pytest.skip("pf-trace binary and gcc unavailable")
        res = subprocess.run(["make", "-C", str(native_dir), "all"], capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stderr
    assert binary.is_file()
    return binary


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def _make_python_project(root: Path) -> None:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "src" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "calc.py").write_text(
        "def add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return a * b\n",
        encoding="utf-8",
    )
    (root / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (root / "tests" / "test_alpha.py").write_text(
        "import unittest\n"
        "from src.calc import add\n\n"
        "class TestAlpha(unittest.TestCase):\n"
        "    def test_add_pos(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n\n"
        "    def test_add_zero(self):\n"
        "        self.assertEqual(add(0, 7), 7)\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_beta.py").write_text(
        "import unittest\n"
        "from src.calc import mul\n\n"
        "class TestBeta(unittest.TestCase):\n"
        "    def test_mul(self):\n"
        "        self.assertEqual(mul(3, 4), 12)\n",
        encoding="utf-8",
    )


def _make_python_shims(shim_dir: Path) -> tuple[Path, Path, str]:
    """Create `python` and `python3` symlinks pointing to the real interpreter executable."""
    shim_dir.mkdir(parents=True, exist_ok=True)
    real_exe = os.path.realpath(sys.executable)
    py_link = shim_dir / "python"
    py3_link = shim_dir / "python3"
    if py_link.exists() or py_link.is_symlink():
        py_link.unlink()
    if py3_link.exists() or py3_link.is_symlink():
        py3_link.unlink()
    py_link.symlink_to(sys.executable)
    py3_link.symlink_to(sys.executable)
    return py_link, py3_link, real_exe


# ---------------------------------------------------------------------------
# 1. Contract 1: Pre-warmed __pycache__/*.pyc + real pf-trace + unittest -v
# ---------------------------------------------------------------------------


def test_ws2_contract1_prewarmed_pyc_real_pf_trace_unittest_non_null_file_path(tmp_path: Path) -> None:
    """Pre-warmed `.pyc` reads pre-resolve to `.py` before `parse_test_activity` in both recorder and overlay."""
    trace_bin = _trace_bin()
    ws = tmp_path / "ws"
    _make_python_project(ws)

    # Pre-warm `__pycache__/*.pyc` so subsequent unittest runs read `.pyc` instead of `.py` source files.
    warm = subprocess.run(
        [sys.executable, "-m", "compileall", "-q", str(ws / "src"), str(ws / "tests")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert warm.returncode == 0, warm.stderr
    assert list((ws / "tests" / "__pycache__").glob("test_alpha.*.pyc"))
    assert list((ws / "tests" / "__pycache__").glob("test_beta.*.pyc"))

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, ws, origin="ws2") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        trace_path = tmp_path / "unittest_warm.jsonl"
        obs_res = run_observed_command(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            host_trace_path=trace_path,
            trace_bin=trace_bin,
            cwd=ws,
            workspace_root=ws,
            budget=TimeoutBudget(command_timeout_sec=15.0),
        )
        assert obs_res.returncode == 0, obs_res.stderr.decode("utf-8", "replace")
        assert obs_res.stdio_path is not None

        # Verify real `pf-trace` captured `.pyc` reads on the unittest execution unit.
        ut_units = [u for u in obs_res.observation.exec_units if u.is_terminal and "unittest" in u.argv]
        assert len(ut_units) == 1
        assert any(p.endswith(".pyc") and "test_alpha" in p for p in ut_units[0].causal_read_paths)

        # (a) Committed ActivityRecorder path: 100% non-null `file_path` on all cases.
        scope = rec.begin_activity("python3 -m unittest discover -s tests -v", ".")
        act_rec = rec.finish_activity(
            scope,
            observation=obs_res.observation,
            events=obs_res.events,
            stdio_frames=obs_res.stdio_frames,
            stdout=obs_res.stdout.decode("utf-8", "replace"),
            stderr=obs_res.stderr.decode("utf-8", "replace"),
            workspace_root=ws,
        )
        assert act_rec.test_result is not None
        assert act_rec.test_result.framework == "unittest"
        assert len(act_rec.test_result.cases) == 3
        by_nid = {c.nodeid: c for c in act_rec.test_result.cases}
        assert all(c.file_path is not None for c in act_rec.test_result.cases)
        assert all(c.scope == "case" for c in act_rec.test_result.cases)
        assert all(c.file_complete is True for c in act_rec.test_result.cases)
        assert all(c.suite_key == "discover:tests" for c in act_rec.test_result.cases)
        alpha_paths = {c.file_path for nid, c in by_nid.items() if "test_alpha" in nid}
        beta_paths = {c.file_path for nid, c in by_nid.items() if "test_beta" in nid}
        assert alpha_paths == {"tests/test_alpha.py"}
        assert beta_paths == {"tests/test_beta.py"}

        # (b) In-flight StalenessEngine overlay path: mutate `src/calc.py`, run a fresh real `pf-trace`
        # with pre-warmed `.pyc`, and verify in-flight overlay pre-resolves `.pyc -> .py` so every
        # overlaid case has non-null `file_path` and clears all stale tests before `finish_activity()`.
        _write_via_view(view, "src/calc.py", b"def add(a, b):\n    return a + b + 0\n\ndef mul(a, b):\n    return a * b\n")
        assert len(eng.analyze().stale_tests) == 3

        scope2 = rec.begin_activity("python3 -m unittest discover -s tests -v", ".")
        trace_path2 = tmp_path / "unittest_warm_overlay.jsonl"
        obs_res2 = run_observed_command(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            host_trace_path=trace_path2,
            trace_bin=trace_bin,
            cwd=ws,
            workspace_root=ws,
            budget=TimeoutBudget(command_timeout_sec=15.0),
        )
        assert obs_res2.returncode == 0
        assert obs_res2.stdio_path is not None
        active_entry = ActiveTraceEntry(
            store_path=db_path,
            session_id="w1",
            act_id=scope2.act_id,
            cmd=scope2.cmd,
            cwd=scope2.cwd,
            host_trace_path=trace_path2,
            host_stdio_path=obs_res2.stdio_path,
            workspace_root=ws,
            pre_snapshot=scope2.pre_snapshot,
            started_ns=scope2.started_ns,
        )
        _, overlaid_acts, *_ = eng._load_graph_state(active_trace=active_entry, attempt_id=scope2.act_id)
        overlaid = overlaid_acts[scope2.act_id]
        assert len(overlaid.test_cases) == 3
        assert all(c.file_path is not None for c in overlaid.test_cases)
        assert {c.file_path for c in overlaid.test_cases} == {"tests/test_alpha.py", "tests/test_beta.py"}

        overlay_rep = eng.analyze(active_trace=active_entry, attempt_id=scope2.act_id)
        assert overlay_rep.stale_tests == ()
        rec.finish_activity(scope2, exit_code=0)


# ---------------------------------------------------------------------------
# 2. Contract 2 + Contract 3: unittest -v <-> pf run --check discover <-> python discover -v
# ---------------------------------------------------------------------------


def test_ws2_unittest_three_way_real_pf_trace_zero_stale_zero_script(tmp_path: Path) -> None:
    """`unittest -v` <-> `pf run --check -- python3 -m unittest discover -s tests` <-> `python -m unittest discover -v`."""
    trace_bin = _trace_bin()
    ws = tmp_path / "ws"
    _make_python_project(ws)
    py_link, py3_link, _real_exe = _make_python_shims(tmp_path / "shims")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, ws, origin="ws2") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # Run 1: `python3 -m unittest discover -s tests -v` (case-level, suite_key="discover:tests")
        r1 = run_observed_command(
            [str(py3_link), "-m", "unittest", "discover", "-s", "tests", "-v"],
            host_trace_path=tmp_path / "t1.jsonl",
            trace_bin=trace_bin,
            cwd=ws,
            workspace_root=ws,
            budget=TimeoutBudget(command_timeout_sec=15.0),
        )
        assert r1.returncode == 0
        s1 = rec.begin_activity("python3 -m unittest discover -s tests -v", ".")
        a1 = rec.finish_activity(
            s1,
            observation=r1.observation,
            events=r1.events,
            stdio_frames=r1.stdio_frames,
            stdout=r1.stdout.decode("utf-8", "replace"),
            stderr=r1.stderr.decode("utf-8", "replace"),
            workspace_root=ws,
        )
        assert a1.test_result is not None
        assert a1.test_result.framework == "unittest"
        assert len(a1.test_result.cases) == 3

        # Edit src/calc.py -> all 3 cases become stale.
        _write_via_view(view, "src/calc.py", b"def add(a, b):\n    return a + b + 0\n\ndef mul(a, b):\n    return a * b\n")
        assert len(eng.analyze().stale_tests) == 3

        # Run 2: `pf run --check -- python3 -m unittest discover -s tests` (non-verbose -> scope="suite")
        r2 = run_observed_command(
            [str(py3_link), "-m", "unittest", "discover", "-s", "tests"],
            host_trace_path=tmp_path / "t2.jsonl",
            trace_bin=trace_bin,
            cwd=ws,
            workspace_root=ws,
            budget=TimeoutBudget(command_timeout_sec=15.0),
        )
        assert r2.returncode == 0
        # The same partial success text on a cancelled invocation cannot clear stale cases.
        aborted = rec.finish_activity(
            rec.begin_activity("pf run --check -- python3 -m unittest discover -s tests", "."),
            observation=r2.observation,
            events=r2.events,
            stdio_frames=r2.stdio_frames,
            stdout=r2.stdout.decode("utf-8", "replace"),
            stderr=r2.stderr.decode("utf-8", "replace"),
            workspace_root=ws,
            extra={"explicit_check": True, "cancelled": True},
        )
        assert aborted.test_result is None
        assert len(eng.analyze().stale_tests) == 3
        s2 = rec.begin_activity("pf run --check -- python3 -m unittest discover -s tests", ".")
        a2 = rec.finish_activity(
            s2,
            observation=r2.observation,
            events=r2.events,
            stdio_frames=r2.stdio_frames,
            stdout=r2.stdout.decode("utf-8", "replace"),
            stderr=r2.stderr.decode("utf-8", "replace"),
            workspace_root=ws,
            extra={"explicit_check": True},
        )
        assert a2.test_result is not None
        assert a2.test_result.framework == "unittest"
        assert [(c.framework, c.scope, c.suite_key, c.file_complete, c.status) for c in a2.test_result.cases] == [
            ("unittest", "suite", "discover:tests", True, TestCaseStatus.PASS)
        ]
        # Zero stale tests and zero `script` nodes!
        assert eng.analyze().stale_tests == ()
        script_rows = store.db.execute(
            "SELECT * FROM pf_activity_test_cases WHERE framework = 'script'"
        ).fetchall()
        assert script_rows == []

        # Edit src/calc.py again -> suite `discover:tests` becomes stale.
        _write_via_view(view, "src/calc.py", b"def add(a, b):\n    return a + b + 0 + 0\n\ndef mul(a, b):\n    return a * b\n")
        stale_mid = eng.analyze().stale_tests
        assert [(st.framework, st.nodeid) for st in stale_mid] == [("unittest", "discover:tests")]

        # Run 3: `python -m unittest discover -v` (parent scope `discover:.`, case-level, covers all live files under tests/)
        r3 = run_observed_command(
            [str(py_link), "-m", "unittest", "discover", "-v"],
            host_trace_path=tmp_path / "t3.jsonl",
            trace_bin=trace_bin,
            cwd=ws,
            workspace_root=ws,
            budget=TimeoutBudget(command_timeout_sec=15.0),
        )
        assert r3.returncode == 0
        s3 = rec.begin_activity("python -m unittest discover -v", ".")
        a3 = rec.finish_activity(
            s3,
            observation=r3.observation,
            events=r3.events,
            stdio_frames=r3.stdio_frames,
            stdout=r3.stdout.decode("utf-8", "replace"),
            stderr=r3.stderr.decode("utf-8", "replace"),
            workspace_root=ws,
        )
        assert a3.test_result is not None
        assert a3.test_result.framework == "unittest"
        assert len(a3.test_result.cases) == 3
        assert all(c.suite_key == "discover:." and c.scope == "case" and c.file_complete for c in a3.test_result.cases)
        # Rule B parent-scope superset (`discover:.` contains `discover:tests` and covers all live files in tests/) -> 0 stale!
        assert eng.analyze().stale_tests == ()
        assert store.db.execute("SELECT * FROM pf_activity_test_cases WHERE framework = 'script'").fetchall() == []


def test_ws2_contract2_primary_ownership_hard_boundary_blocks_fallback() -> None:
    """Primary framework `match_unit`/`matches` blocks fallback script parser even when 0 cases are parsed."""
    reg = build_default_registry()

    # (a) Unit-level: `pf run --check -- python3 -m unittest discover -s tests` returning `Ran 0 tests`
    # MUST NOT be hijacked by StandaloneTestScriptPlugin.
    units_direct = (
        ExecutionUnitSummary(
            unit_id=1,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "run", "--check", "--", "python3", "-m", "unittest", "discover", "-s", "tests"),
            is_terminal=False,
        ),
        ExecutionUnitSummary(
            unit_id=2,
            exec_path="/usr/bin/python3",
            argv=("python3", "-m", "unittest", "discover", "-s", "tests"),
            replaces_unit_id=1,
            exit_code=0,
            is_terminal=True,
            stdio_stderr="\n----------------------------------------------------------------------\nRan 0 tests in 0.000s\n\nOK\n",
        ),
    )
    res_direct = reg.parse_test_activity(
        TestParseContext(
            act_id="c2a",
            cmd="pf run --check -- python3 -m unittest discover -s tests",
            exec_units=units_direct,
            has_stdio_capture=True,
        )
    )
    assert res_direct is None

    # (b) Subtree boundary: `pf run --check --timeout 5 -- sh -c "python3 -m unittest discover"` with Ran 0 tests
    # MUST skip the parent `sh` unit via `_has_matched_descendant(claimed_unit_ids)` AND child helpers via ancestor.
    units_subtree = (
        ExecutionUnitSummary(
            unit_id=1,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "run", "--check", "--timeout", "5", "--", "sh", "-c", "python3 -m unittest discover"),
            is_terminal=True,
        ),
        ExecutionUnitSummary(
            unit_id=2,
            exec_path="/bin/sh",
            argv=("sh", "-c", "python3 -m unittest discover"),
            parent_unit_id=1,
            exit_code=0,
            is_terminal=True,
        ),
        ExecutionUnitSummary(
            unit_id=3,
            exec_path="/usr/bin/python3",
            argv=("python3", "-m", "unittest", "discover"),
            parent_unit_id=2,
            exit_code=0,
            is_terminal=True,
            stdio_stderr="Ran 0 tests in 0.000s\n\nOK\n",
        ),
        ExecutionUnitSummary(
            unit_id=4,
            exec_path="/usr/bin/python3",
            argv=("python3", "tests/helper_check.py"),
            parent_unit_id=3,
            exit_code=0,
            is_terminal=True,
        ),
    )
    res_subtree = reg.parse_test_activity(
        TestParseContext(
            act_id="c2b",
            cmd='pf run --check --timeout 5 -- sh -c "python3 -m unittest discover"',
            exec_units=units_subtree,
            has_stdio_capture=True,
            extra={"is_policy_test_path": lambda p: p == "tests/helper_check.py"},
        )
    )
    assert res_subtree is None

    # (c) Legacy whole-command fallback path (no `exec_units`): primary `matches(ctx) == True` forbids fallback!
    res_legacy = reg.parse_test_activity(
        TestParseContext(
            act_id="c2c",
            cmd="python3 -m unittest discover -s tests",
            exit_code=0,
            stderr="Ran 0 tests in 0.000s\n\nOK\n",
            extra={"explicit_check": True},
        )
    )
    assert res_legacy is None

    # (d) Custom matches-only primary plugin with empty parse result also blocks fallback.
    class _EmptyPrimary(BaseTestParserPlugin):
        name = "empty_primary"

        def matches(self, ctx: TestParseContext) -> bool:
            return "my_framework" in ctx.cmd

        def parse(self, ctx: TestParseContext) -> TestParseResult | None:
            return None

    custom_reg = PluginRegistry(test_parsers=[_EmptyPrimary(), StandaloneTestScriptPlugin()])
    assert (
        custom_reg.parse_test_activity(
            TestParseContext(
                act_id="c2d",
                cmd="my_framework --quiet",
                exit_code=0,
                extra={"explicit_check": True},
            )
        )
        is None
    )


# ---------------------------------------------------------------------------
# 3. Cross-granularity overrides across all 6 test frameworks -> 0 stale
# ---------------------------------------------------------------------------


def test_ws2_pytest_cross_overrides_verbose_default_quiet(tmp_path: Path) -> None:
    """`pytest -v` <-> `pytest` (progress lines) <-> `pytest -q` (summary only) -> 0 stale."""
    seed = tmp_path / "seed"
    _make_python_project(seed)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="ws2") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # 1. `pytest -v` -> scope="case"
        s1 = rec.begin_activity("pytest -v", ".")
        a1 = rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/calc.py", "tests/test_alpha.py", "tests/test_beta.py"),
                exit_code=0,
            ),
            stdout=(
                "tests/test_alpha.py::test_add_pos PASSED [ 33%]\n"
                "tests/test_alpha.py::test_add_zero PASSED [ 66%]\n"
                "tests/test_beta.py::test_mul PASSED [100%]\n"
                "============================== 3 passed in 0.02s ===============================\n"
            ),
        )
        assert a1.test_result is not None
        assert len(a1.test_result.cases) == 3
        assert all(c.scope == "case" and c.suite_key == "pytest:." and c.file_complete for c in a1.test_result.cases)

        # Edit src/calc.py -> 3 stale cases
        _write_via_view(view, "src/calc.py", b"def add(a, b): return a + b + 0\n")
        assert len(eng.analyze().stale_tests) == 3

        # 2. Default non-`-v` `pytest` -> progress lines produce scope="file" -> overrides all 3 cases (0 stale!)
        s2 = rec.begin_activity("pytest", ".")
        a2 = rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("src/calc.py", "tests/test_alpha.py", "tests/test_beta.py"),
                exit_code=0,
            ),
            stdout=(
                "tests/test_alpha.py ..                                                   [ 66%]\n"
                "tests/test_beta.py .                                                     [100%]\n"
                "============================== 3 passed in 0.02s ===============================\n"
            ),
        )
        assert a2.test_result is not None
        assert {(c.nodeid, c.scope, c.file_path, c.file_complete) for c in a2.test_result.cases} == {
            ("tests/test_alpha.py", "file", "tests/test_alpha.py", True),
            ("tests/test_beta.py", "file", "tests/test_beta.py", True),
        }
        assert eng.analyze().stale_tests == ()

        # Edit src/calc.py -> 2 stale files
        _write_via_view(view, "src/calc.py", b"def add(a, b): return a + b + 0 + 0\n")
        assert {st.nodeid for st in eng.analyze().stale_tests} == {"tests/test_alpha.py", "tests/test_beta.py"}

        # 3. `pytest -q` (summary only) -> scope="suite" -> overrides both files (0 stale!)
        s3 = rec.begin_activity("pytest -q", ".")
        a3 = rec.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("src/calc.py", "tests/test_alpha.py", "tests/test_beta.py"),
                exit_code=0,
            ),
            stdout="...\n3 passed in 0.01s\n",
        )
        assert a3.test_result is not None
        assert [(c.nodeid, c.scope, c.suite_key, c.file_complete) for c in a3.test_result.cases] == [
            ("pytest:.", "suite", "pytest:.", True)
        ]
        assert eng.analyze().stale_tests == ()

        # Edit src/calc.py -> 1 stale suite -> re-run `python3 -m pytest -v` -> overrides suite (0 stale!)
        _write_via_view(view, "src/calc.py", b"def add(a, b): return a + b + 0 + 0 + 0\n")
        assert [st.nodeid for st in eng.analyze().stale_tests] == ["pytest:."]
        s4 = rec.begin_activity("python3 -m pytest -v", ".")
        rec.finish_activity(
            s4,
            observation=CommandObservation(
                read_paths=("src/calc.py", "tests/test_alpha.py", "tests/test_beta.py"),
                exit_code=0,
            ),
            stdout=(
                "tests/test_alpha.py::test_add_pos PASSED [ 33%]\n"
                "tests/test_alpha.py::test_add_zero PASSED [ 66%]\n"
                "tests/test_beta.py::test_mul PASSED [100%]\n"
            ),
        )
        assert eng.analyze().stale_tests == ()


def test_ws2_real_pf_trace_pytest_and_unittest_single_file_cross_overrides(tmp_path: Path) -> None:
    """Real `pf-trace` + real `pytest` (`-v` <-> default <-> `-q`) and single-file `unittest` (`-v` <-> summary)."""
    trace_bin = _trace_bin()
    ws = tmp_path / "ws"
    _make_python_project(ws)

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, ws, origin="ws2") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # Real pytest `-v` -> edit -> real pytest default -> edit -> real pytest `-q` -> edit -> real pytest `-v`
        for idx, (args, expected_scope) in enumerate(
            [
                (["-m", "pytest", "-v"], "case"),
                (["-m", "pytest"], "file"),
                (["-m", "pytest", "-q"], "suite"),
                (["-m", "pytest", "-v"], "case"),
            ],
            start=1,
        ):
            if idx > 1:
                _write_via_view(
                    view,
                    "src/calc.py",
                    f"# rev {idx}\ndef add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return a * b\n".encode(),
                )
                assert len(eng.analyze().stale_tests) >= 1
            r = run_observed_command(
                [sys.executable, *args],
                host_trace_path=tmp_path / f"pt_{idx}.jsonl",
                trace_bin=trace_bin,
                cwd=ws,
                workspace_root=ws,
                budget=TimeoutBudget(command_timeout_sec=15.0),
            )
            assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
            sc = rec.begin_activity("python3 " + " ".join(args), ".")
            act = rec.finish_activity(
                sc,
                observation=r.observation,
                events=r.events,
                stdio_frames=r.stdio_frames,
                stdout=r.stdout.decode("utf-8", "replace"),
                stderr=r.stderr.decode("utf-8", "replace"),
                workspace_root=ws,
            )
            assert act.test_result is not None
            assert act.test_result.framework == "pytest"
            assert all(c.scope == expected_scope for c in act.test_result.cases)
            assert eng.analyze().stale_tests == ()

        # Real single-file `unittest tests/test_alpha.py -v` <-> `unittest tests/test_alpha.py` (`scope="file"`)
        r_u1 = run_observed_command(
            [sys.executable, "-m", "unittest", "tests/test_alpha.py", "-v"],
            host_trace_path=tmp_path / "ut_sf1.jsonl",
            trace_bin=trace_bin,
            cwd=ws,
            workspace_root=ws,
            budget=TimeoutBudget(command_timeout_sec=15.0),
        )
        assert r_u1.returncode == 0
        su1 = rec.begin_activity("python3 -m unittest tests/test_alpha.py -v", ".")
        au1 = rec.finish_activity(
            su1,
            observation=r_u1.observation,
            events=r_u1.events,
            stdio_frames=r_u1.stdio_frames,
            stdout=r_u1.stdout.decode("utf-8", "replace"),
            stderr=r_u1.stderr.decode("utf-8", "replace"),
            workspace_root=ws,
        )
        assert au1.test_result is not None
        assert len(au1.test_result.cases) == 2
        assert all(c.scope == "case" and c.file_path == "tests/test_alpha.py" for c in au1.test_result.cases)

        _write_via_view(view, "tests/test_alpha.py", (ws / "tests" / "test_alpha.py").read_bytes() + b"\n")
        assert {st.framework for st in eng.analyze().stale_tests} >= {"unittest"}

        r_u2 = run_observed_command(
            [sys.executable, "-m", "unittest", "tests/test_alpha.py"],
            host_trace_path=tmp_path / "ut_sf2.jsonl",
            trace_bin=trace_bin,
            cwd=ws,
            workspace_root=ws,
            budget=TimeoutBudget(command_timeout_sec=15.0),
        )
        assert r_u2.returncode == 0
        su2 = rec.begin_activity("python3 -m unittest tests/test_alpha.py", ".")
        au2 = rec.finish_activity(
            su2,
            observation=r_u2.observation,
            events=r_u2.events,
            stdio_frames=r_u2.stdio_frames,
            stdout=r_u2.stdout.decode("utf-8", "replace"),
            stderr=r_u2.stderr.decode("utf-8", "replace"),
            workspace_root=ws,
        )
        assert au2.test_result is not None
        assert [(c.nodeid, c.scope, c.file_path, c.file_complete) for c in au2.test_result.cases] == [
            ("tests/test_alpha.py", "file", "tests/test_alpha.py", True)
        ]
        # Zero unittest stale tests remain!
        assert [st for st in eng.analyze().stale_tests if st.framework == "unittest"] == []


def test_ws2_go_cargo_jest_vitest_cross_overrides_zero_stale(tmp_path: Path) -> None:
    """`go test -v` <-> `go test`, `cargo test` <-> `cargo test -q`, `jest`/`vitest` cross-overrides -> 0 stale."""
    seed = tmp_path / "seed"
    (seed / "pkg").mkdir(parents=True)
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "pkg" / "math.go").write_text("package pkg\n", encoding="utf-8")
    (seed / "pkg" / "math_test.go").write_text("package pkg\n", encoding="utf-8")
    (seed / "src" / "lib.rs").write_text("pub fn f() {}\n", encoding="utf-8")
    (seed / "src" / "app.js").write_text("export const x = 1;\n", encoding="utf-8")
    (seed / "tests" / "app.test.js").write_text("// jest\n", encoding="utf-8")
    (seed / "tests" / "app.test.ts").write_text("// vitest\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="ws2") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # --- Go: `go test -v ./...` <-> `go test ./...` ---
        s_g1 = rec.begin_activity("go test -v ./...", ".")
        a_g1 = rec.finish_activity(
            s_g1,
            observation=CommandObservation(read_paths=("pkg/math.go", "pkg/math_test.go"), exit_code=0),
            stdout="=== RUN   TestAdd\n--- PASS: TestAdd (0.01s)\nok  \texample.com/app/pkg\t0.015s\n",
        )
        assert a_g1.test_result is not None
        assert a_g1.test_result.cases[0].scope == "case"
        assert a_g1.test_result.cases[0].suite_key == "example.com/app/pkg"
        assert a_g1.test_result.cases[0].file_complete is True

        _write_via_view(view, "pkg/math.go", b"package pkg // v2\n")
        assert [st.nodeid for st in eng.analyze().stale_tests] == ["example.com/app/pkg::TestAdd"]

        s_g2 = rec.begin_activity("go test ./...", ".")
        a_g2 = rec.finish_activity(
            s_g2,
            observation=CommandObservation(read_paths=("pkg/math.go", "pkg/math_test.go"), exit_code=0),
            stdout="ok  \texample.com/app/pkg\t0.012s\n",
        )
        assert a_g2.test_result is not None
        assert a_g2.test_result.cases[0].scope == "suite"
        assert a_g2.test_result.cases[0].suite_key == "example.com/app/pkg"
        assert a_g2.test_result.cases[0].file_complete is True
        assert eng.analyze().stale_tests == ()

        _write_via_view(view, "pkg/math.go", b"package pkg // v3\n")
        assert [st.nodeid for st in eng.analyze().stale_tests] == ["example.com/app/pkg"]

        s_g3 = rec.begin_activity("go test -v ./...", ".")
        rec.finish_activity(
            s_g3,
            observation=CommandObservation(read_paths=("pkg/math.go", "pkg/math_test.go"), exit_code=0),
            stdout="=== RUN   TestAdd\n--- PASS: TestAdd (0.01s)\nok  \texample.com/app/pkg\t0.015s\n",
        )
        assert eng.analyze().stale_tests == ()

        # --- Cargo: `cargo test` <-> `cargo test -q` ---
        s_c1 = rec.begin_activity("cargo test", ".")
        a_c1 = rec.finish_activity(
            s_c1,
            observation=CommandObservation(read_paths=("src/lib.rs",), exit_code=0),
            stdout=(
                "     Running unittests src/lib.rs (target/debug/deps/app-123)\n\n"
                "running 2 tests\n"
                "test tests::t1 ... ok\n"
                "test tests::t2 ... ok\n\n"
                "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s\n"
            ),
        )
        assert a_c1.test_result is not None
        assert len(a_c1.test_result.cases) == 2
        assert all(c.scope == "case" and c.suite_key == "src/lib.rs" and c.file_complete for c in a_c1.test_result.cases)

        _write_via_view(view, "src/lib.rs", b"pub fn f() { /* v2 */ }\n")
        assert len(eng.analyze().stale_tests) == 2

        s_c2 = rec.begin_activity("cargo test -q", ".")
        a_c2 = rec.finish_activity(
            s_c2,
            observation=CommandObservation(read_paths=("src/lib.rs",), exit_code=0),
            stdout=(
                "     Running unittests src/lib.rs (target/debug/deps/app-123)\n\n"
                "running 2 tests\n"
                "..\n"
                "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n"
            ),
        )
        assert a_c2.test_result is not None
        assert [(c.nodeid, c.scope, c.file_path, c.suite_key, c.file_complete) for c in a_c2.test_result.cases] == [
            ("src/lib.rs", "file", "src/lib.rs", "src/lib.rs", True)
        ]
        assert eng.analyze().stale_tests == ()

        _write_via_view(view, "src/lib.rs", b"pub fn f() { /* v3 */ }\n")
        assert [st.nodeid for st in eng.analyze().stale_tests] == ["src/lib.rs"]

        s_c3 = rec.begin_activity("cargo test", ".")
        rec.finish_activity(
            s_c3,
            observation=CommandObservation(read_paths=("src/lib.rs",), exit_code=0),
            stdout=(
                "     Running unittests src/lib.rs (target/debug/deps/app-123)\n"
                "test tests::t1 ... ok\n"
                "test tests::t2 ... ok\n"
            ),
        )
        assert eng.analyze().stale_tests == ()

        # --- Jest: verbose case <-> file-level <-> quiet summary suite ---
        s_j1 = rec.begin_activity("npx jest --verbose", ".")
        rec.finish_activity(
            s_j1,
            observation=CommandObservation(read_paths=("src/app.js", "tests/app.test.js"), exit_code=0),
            stderr="PASS tests/app.test.js\n  App\n    ✓ works (3 ms)\nTest Suites: 1 passed, 1 total\nTests:       1 passed, 1 total\n",
        )
        _write_via_view(view, "src/app.js", b"export const x = 2;\n")
        assert [st.nodeid for st in eng.analyze().stale_tests] == ["tests/app.test.js::App > works"]

        s_j2 = rec.begin_activity("npx jest", ".")
        a_j2 = rec.finish_activity(
            s_j2,
            observation=CommandObservation(read_paths=("src/app.js", "tests/app.test.js"), exit_code=0),
            stderr="Test Suites: 1 passed, 1 total\nTests:       1 passed, 1 total\n",
        )
        assert a_j2.test_result is not None
        assert [(c.scope, c.suite_key, c.file_complete) for c in a_j2.test_result.cases] == [("suite", "jest:.", True)]
        assert eng.analyze().stale_tests == ()

        _write_via_view(view, "src/app.js", b"export const x = 3;\n")
        assert [st.nodeid for st in eng.analyze().stale_tests] == ["jest:."]

        s_j3 = rec.begin_activity("npx jest", ".")
        a_j3 = rec.finish_activity(
            s_j3,
            observation=CommandObservation(read_paths=("src/app.js", "tests/app.test.js"), exit_code=0),
            stderr="PASS tests/app.test.js\nTest Suites: 1 passed, 1 total\nTests:       1 passed, 1 total\n",
        )
        assert a_j3.test_result is not None
        assert a_j3.test_result.cases[0].scope == "file"
        assert eng.analyze().stale_tests == ()

        # --- Vitest: case <-> quiet summary suite <-> file-level ---
        s_v1 = rec.begin_activity("npx vitest run", ".")
        rec.finish_activity(
            s_v1,
            observation=CommandObservation(read_paths=("src/app.js", "tests/app.test.ts"), exit_code=0),
            stdout=" ✓ tests/app.test.ts > App > works 2ms\n Test Files  1 passed (1)\n      Tests  1 passed (1)\n   Duration  0.10s\n",
        )
        _write_via_view(view, "src/app.js", b"export const x = 4;\n")
        # Both jest file and vitest case are stale; clear jest first via quiet summary and vitest via quiet summary.
        s_j4 = rec.begin_activity("npx jest", ".")
        rec.finish_activity(
            s_j4,
            observation=CommandObservation(read_paths=("src/app.js", "tests/app.test.js"), exit_code=0),
            stderr="Test Suites: 1 passed, 1 total\nTests:       1 passed, 1 total\n",
        )
        s_v2 = rec.begin_activity("npx vitest run", ".")
        a_v2 = rec.finish_activity(
            s_v2,
            observation=CommandObservation(read_paths=("src/app.js", "tests/app.test.ts"), exit_code=0),
            stdout=" Test Files  1 passed (1)\n      Tests  1 passed (1)\n   Duration  0.10s\n",
        )
        assert a_v2.test_result is not None
        assert [(c.scope, c.suite_key, c.file_complete) for c in a_v2.test_result.cases] == [("suite", "vitest:.", True)]
        assert eng.analyze().stale_tests == ()


# ---------------------------------------------------------------------------
# 4. Contract 4: real pf-trace `/proc/<tid>/exe` ground truth + `chmod 111`
# ---------------------------------------------------------------------------


def test_ws2_contract4_real_pf_trace_exe_realpath_merges_python_symlinks(tmp_path: Path) -> None:
    """Non-framework custom command `python -c ...` vs `python3 -c ...` merges via kernel `exe_realpath`."""
    trace_bin = _trace_bin()
    ws = tmp_path / "ws"
    _make_python_project(ws)
    py_link, py3_link, real_exe = _make_python_shims(tmp_path / "shims")
    expected_exe_name = PurePosixPath(real_exe).name

    inline_code = "from src.calc import add; assert add(2, 3) == 5"
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, ws, origin="ws2") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # Run 1 via `python` symlink
        r1 = run_observed_command(
            [str(py_link), "-c", inline_code],
            host_trace_path=tmp_path / "py1.jsonl",
            trace_bin=trace_bin,
            cwd=ws,
            workspace_root=ws,
            budget=TimeoutBudget(command_timeout_sec=15.0),
        )
        assert r1.returncode == 0
        u1 = next(u for u in r1.observation.exec_units if u.is_terminal)
        assert u1.exec_realpath == real_exe

        s1 = rec.begin_activity(f"pf run --check -- python -c {inline_code!r}", ".")
        a1 = rec.finish_activity(
            s1,
            observation=r1.observation,
            events=r1.events,
            stdio_frames=r1.stdio_frames,
            workspace_root=ws,
            extra={"explicit_check": True},
        )
        assert a1.test_result is not None
        assert a1.test_result.framework == "script"
        nid1 = a1.test_result.cases[0].nodeid
        assert nid1.startswith(f"{expected_exe_name} -c ")

        # Edit src/calc.py -> custom check becomes stale
        _write_via_view(view, "src/calc.py", b"def add(a, b):\n    return a + b + 0\n")
        assert [st.nodeid for st in eng.analyze().stale_tests] == [nid1]

        # Run 2 via `python3` symlink -> same kernel `exe_realpath` -> exact same nodeid -> 0 stale!
        r2 = run_observed_command(
            [str(py3_link), "-c", inline_code],
            host_trace_path=tmp_path / "py2.jsonl",
            trace_bin=trace_bin,
            cwd=ws,
            workspace_root=ws,
            budget=TimeoutBudget(command_timeout_sec=15.0),
        )
        assert r2.returncode == 0
        u2 = next(u for u in r2.observation.exec_units if u.is_terminal)
        assert u2.exec_realpath == real_exe

        s2 = rec.begin_activity(f"pf run --check -- python3 -c {inline_code!r}", ".")
        a2 = rec.finish_activity(
            s2,
            observation=r2.observation,
            events=r2.events,
            stdio_frames=r2.stdio_frames,
            workspace_root=ws,
            extra={"explicit_check": True},
        )
        assert a2.test_result is not None
        assert a2.test_result.cases[0].nodeid == nid1
        assert eng.analyze().stale_tests == ()


def test_ws2_contract4_chmod_111_gracefully_omits_exe_realpath(tmp_path: Path) -> None:
    """Unreadable `/proc/<tid>/exe` (`chmod 111` non-dumpable binary) gracefully omits `exe_realpath`."""
    if os.geteuid() == 0:
        pytest.skip("root can read /proc/<tid>/exe on chmod 111 binaries")
    trace_bin = _trace_bin()
    true_src = shutil.which("true") or "/bin/true"
    exec_only = tmp_path / "exec_only_true"
    shutil.copy2(true_src, exec_only)
    exec_only.chmod(0o111)

    trace_path = tmp_path / "chmod111.jsonl"
    res = run_observed_command(
        [str(exec_only)],
        host_trace_path=trace_path,
        trace_bin=trace_bin,
        cwd=tmp_path,
        budget=TimeoutBudget(command_timeout_sec=10.0),
    )
    assert res.returncode == 0
    exec_events = [ev for ev in res.events if ev.kind == TraceEventKind.EXEC]
    assert len(exec_events) >= 1
    target_ev = next(ev for ev in exec_events if ev.path == str(exec_only))
    assert "exe_realpath" not in target_ev.extra

    target_unit = next(u for u in res.observation.exec_units if u.exec_path == str(exec_only))
    assert target_unit.exec_realpath is None

    # StandaloneTestScriptPlugin falls back smoothly to `exec_path` basename when `exec_realpath` is None.
    plugin = StandaloneTestScriptPlugin()
    parsed = plugin.parse_unit(
        target_unit,
        TestParseContext(
            act_id="chmod111",
            cmd=str(exec_only),
            exit_code=0,
            exec_units=(target_unit,),
            extra={"explicit_check": True},
        ),
    )
    assert parsed is not None
    assert parsed.cases[0].nodeid == "exec_only_true"


# ---------------------------------------------------------------------------
# 5. Negative safety guards: filters, Ran 0 tests, failing runs, non-superset
# ---------------------------------------------------------------------------


def test_ws2_negative_guards_filters_zero_tests_and_failures_never_clear_stale(tmp_path: Path) -> None:
    """`-k`/`-m`/`-run`/`-skip`/`-f`/`--exact`/single-method, `Ran 0 tests`, and FAIL/ERROR never clear unrelated cases."""
    ut = UnittestParserPlugin()
    py = PytestParserPlugin()
    go = GoTestParserPlugin()
    cargo = CargoTestParserPlugin()
    jest = JestParserPlugin()
    vitest = VitestParserPlugin()

    # Parser-level filter matrix -> MUST set `file_complete=False`.
    ut_v = "test_add_pos (tests.test_alpha.TestAlpha.test_add_pos) ... ok\n\nRan 1 test in 0.001s\n\nOK\n"
    for filtered_ut in (
        "python3 -m unittest discover -s tests -k test_add_pos -v",
        "python3 -m unittest discover -s tests -f -v",
        "python3 -m unittest discover -s tests --failfast -v",
        "python3 -m unittest -vf tests/test_alpha.py",
        "python3 -m unittest tests.test_alpha.TestAlpha.test_add_pos -v",
    ):
        res = ut.parse(
            TestParseContext(
                act_id="f_ut",
                cmd=filtered_ut,
                exit_code=0,
                stderr=ut_v,
                read_paths=("tests/test_alpha.py",),
            )
        )
        assert res is not None and res.cases[0].file_complete is False, filtered_ut

    # Unittest `Ran 0 tests` -> returns None!
    assert (
        ut.parse(
            TestParseContext(
                act_id="ut_zero",
                cmd="python3 -m unittest discover -s tests",
                exit_code=0,
                stderr="\n----------------------------------------------------------------------\nRan 0 tests in 0.000s\n\nOK\n",
            )
        )
        is None
    )

    # Pytest `-q` with deselected or 0 passed -> returns None!
    assert py.parse(TestParseContext(act_id="py0", cmd="pytest -q", exit_code=5, stdout="no tests ran in 0.01s\n")) is None
    assert (
        py.parse(
            TestParseContext(
                act_id="py_desel",
                cmd="pytest -q -k add",
                exit_code=0,
                stdout=".\n1 passed, 2 deselected in 0.01s\n",
            )
        )
        is None
    )

    # Go `-run`, `-skip`, `-failfast` -> `file_complete=False`; `[no tests to run]` -> None!
    for filtered_go in ("go test -run TestAdd ./...", "go test -skip TestSlow ./...", "go test -failfast ./..."):
        res_go = go.parse(TestParseContext(act_id="g_f", cmd=filtered_go, exit_code=0, stdout="ok  \texample.com/pkg\t0.01s\n"))
        assert res_go is not None and res_go.cases[0].file_complete is False, filtered_go
    assert (
        go.parse(
            TestParseContext(
                act_id="g_0",
                cmd="go test -run None ./...",
                exit_code=0,
                stdout="testing: warning: no tests to run\nPASS\nok  \texample.com/pkg\t0.001s [no tests to run]\n",
            )
        )
        is None
    )

    # Cargo filter args & `--exact` -> `file_complete=False`; 0 passed -> None!
    cargo_q = (
        "     Running unittests src/lib.rs (target/debug/deps/app-123)\n"
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out; finished in 0.00s\n"
    )
    for filtered_cargo in ("cargo test test_add -q", "cargo test -q -- --exact test_add", "cargo test -q -- --skip slow"):
        res_c = cargo.parse(TestParseContext(act_id="c_f", cmd=filtered_cargo, exit_code=0, stdout=cargo_q))
        assert res_c is not None and res_c.cases[0].file_complete is False, filtered_cargo
    assert (
        cargo.parse(
            TestParseContext(
                act_id="c_0",
                cmd="cargo test -q",
                exit_code=0,
                stdout="     Running unittests src/lib.rs (target/debug/deps/app-123)\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n",
            )
        )
        is None
    )

    # Jest / Vitest quiet summary with `-t` filter or 0 passed -> returns None!
    assert jest.parse(TestParseContext(act_id="j_f", cmd="npx jest -t foo", exit_code=0, stderr="Tests: 1 passed, 1 total\n")) is None
    assert vitest.parse(TestParseContext(act_id="v_f", cmd="npx vitest run -t foo", exit_code=0, stdout="Tests  1 passed (1)\n")) is None

    # End-to-end StalenessEngine negative guard checks:
    seed = tmp_path / "seed"
    _make_python_project(seed)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="ws2") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # Baseline: 2 failing cases in tests/test_alpha.py + 1 passing case in tests/test_beta.py.
        s1 = rec.begin_activity("python3 -m unittest discover -s tests -v", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/calc.py", "tests/test_alpha.py", "tests/test_beta.py"),
                exit_code=1,
            ),
            stderr=(
                "test_add_pos (tests.test_alpha.TestAlpha.test_add_pos) ... FAIL\n"
                "test_add_zero (tests.test_alpha.TestAlpha.test_add_zero) ... FAIL\n"
                "test_mul (tests.test_beta.TestBeta.test_mul) ... ok\n"
                "Ran 3 tests in 0.010s\nFAILED (failures=2)\n"
            ),
        )
        _write_via_view(view, "src/calc.py", b"def add(a, b): return a + b + 0\n")
        assert len(eng.analyze().stale_tests) == 3

        # 1) Filtered `-k test_add_pos` passing run MUST NOT clear `test_add_zero` or `test_mul`!
        s2 = rec.begin_activity("python3 -m unittest discover -s tests -k test_add_pos -v", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/calc.py", "tests/test_alpha.py"), exit_code=0),
            stderr="test_add_pos (tests.test_alpha.TestAlpha.test_add_pos) ... ok\nRan 1 test in 0.001s\nOK\n",
        )
        stale_after_k = {st.nodeid for st in eng.analyze().stale_tests}
        assert "tests.test_alpha.TestAlpha::test_add_pos" not in stale_after_k
        assert "tests.test_alpha.TestAlpha::test_add_zero" in stale_after_k
        assert "tests.test_beta.TestBeta::test_mul" in stale_after_k

        # 2) `Ran 0 tests` MUST NOT clear remaining stale cases!
        s3 = rec.begin_activity("python3 -m unittest discover -s tests -k does_not_exist", ".")
        rec.finish_activity(
            s3,
            observation=CommandObservation(read_paths=("src/calc.py", "tests/test_alpha.py", "tests/test_beta.py"), exit_code=0),
            stderr="Ran 0 tests in 0.000s\nOK\n",
        )
        assert len(eng.analyze().stale_tests) == 2

        # 3) Loader/import ERROR (`unittest.loader._FailedTest`) MUST NOT erase prior failing case `test_add_zero`!
        s4 = rec.begin_activity("python3 -m unittest tests/test_alpha.py -v", ".")
        rec.finish_activity(
            s4,
            observation=CommandObservation(read_paths=("src/calc.py", "tests/test_alpha.py"), exit_code=1),
            stderr=(
                "test_alpha (unittest.loader._FailedTest.test_alpha) ... ERROR\n"
                "======================================================================\n"
                "ERROR: test_alpha (unittest.loader._FailedTest.test_alpha)\n"
                "----------------------------------------------------------------------\n"
                "ImportError: SyntaxError in calc.py\n"
                "Ran 1 test in 0.001s\nFAILED (errors=1)\n"
            ),
        )
        stale_after_err = {st.nodeid for st in eng.analyze().stale_tests}
        assert "tests.test_alpha.TestAlpha::test_add_zero" in stale_after_err
        assert "tests.test_beta.TestBeta::test_mul" in stale_after_err

        # 4) Uncovered suite superset guard: `discover:.` that did NOT read `tests/test_beta.py`
        #    or used a different `-p` pattern MUST NOT override `discover:tests`!
        s5 = rec.begin_activity("python3 -m unittest discover -s tests", ".")
        rec.finish_activity(
            s5,
            observation=CommandObservation(
                read_paths=("src/calc.py", "tests/test_alpha.py", "tests/test_beta.py"),
                exit_code=0,
            ),
            stderr="...\nRan 3 tests in 0.005s\nOK\n",
        )
        assert eng.analyze().stale_tests == ()

        _write_via_view(view, "src/calc.py", b"def add(a, b): return a + b + 0 + 0\n")
        assert [st.nodeid for st in eng.analyze().stale_tests] == ["discover:tests"]

        # Different pattern `-p "test_alpha*.py"` must NOT override `discover:tests`!
        s6 = rec.begin_activity("python3 -m unittest discover -s . -p test_alpha*.py -v", ".")
        rec.finish_activity(
            s6,
            observation=CommandObservation(read_paths=("src/calc.py", "tests/test_alpha.py"), exit_code=0),
            stderr="test_add_pos (tests.test_alpha.TestAlpha.test_add_pos) ... ok\nRan 1 test in 0.001s\nOK\n",
        )
        assert "discover:tests" in {st.nodeid for st in eng.analyze().stale_tests}

        # Same default pattern `discover:.` but missing `tests/test_beta.py` in reads must NOT override `discover:tests`!
        s7 = rec.begin_activity("python3 -m unittest discover -v", ".")
        rec.finish_activity(
            s7,
            observation=CommandObservation(read_paths=("src/calc.py", "tests/test_alpha.py"), exit_code=0),
            stderr="test_add_pos (tests.test_alpha.TestAlpha.test_add_pos) ... ok\nRan 1 test in 0.001s\nOK\n",
        )
        assert "discover:tests" in {st.nodeid for st in eng.analyze().stale_tests}


# ---------------------------------------------------------------------------
# 6. Legacy `store.sqlite3` migration compatibility (`Store._migrate_schema()`)
# ---------------------------------------------------------------------------


def test_ws2_legacy_store_migration_and_readonly_compat(tmp_path: Path) -> None:
    """Legacy `store.sqlite3` without `scope`/`suite_key` columns loads read-only and migrates cleanly."""
    seed = tmp_path / "seed"
    _make_python_project(seed)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="legacy") as store:
        store.dispatch("w1", worker_id="w1")
        now_ns = time.time_ns()
        with store.transaction():
            store.db.execute(
                """
                INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns)
                VALUES('a1', 'w1', 'pytest tests/test_alpha.py', '.', 0, 50, ?, ?)
                """,
                (now_ns - 50_000_000, now_ns),
            )
            # Recreate `pf_activity_test_cases` with the pre-WS-2 schema (no `scope` / `suite_key`).
            store.db.execute("DROP TABLE pf_activity_test_cases")
            store.db.execute(
                """
                CREATE TABLE pf_activity_test_cases(
                    act_id TEXT NOT NULL REFERENCES activities(act_id),
                    framework TEXT NOT NULL,
                    nodeid TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pass', 'fail', 'skip', 'error', 'xfail', 'xpass')),
                    duration_ms INTEGER,
                    message_head TEXT,
                    file_path TEXT,
                    test_group TEXT,
                    test_ended_ns INTEGER,
                    file_complete INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY(act_id, nodeid)
                )
                """
            )
            store.db.execute(
                """
                INSERT INTO pf_activity_test_cases(
                    act_id, framework, nodeid, status, duration_ms, message_head, file_path,
                    test_group, test_ended_ns, file_complete
                ) VALUES
                    ('a1', 'pytest', 'tests/test_alpha.py::test_add_pos', 'pass', 10, NULL, 'tests/test_alpha.py', 'u1', ?, 1),
                    ('a1', 'jest', 'tests/test_beta.py', 'pass', 15, NULL, 'tests/test_beta.py', 'u2', ?, 1)
                """,
                (now_ns, now_ns),
            )

    # 1) Read-only open on unmigrated legacy DB works without error.
    with Store(db_path, read_only=True) as ro_store:
        cols_ro = {str(r["name"]) for r in ro_store.db.execute("PRAGMA table_info(pf_activity_test_cases)").fetchall()}
        assert "scope" not in cols_ro
        assert "suite_key" not in cols_ro
        loaded_ro = ro_store.get_activity_test_cases("a1")
        assert loaded_ro is not None
        assert len(loaded_ro.cases) == 2
        assert all(c.scope == "case" and c.suite_key is None for c in loaded_ro.cases)
        # StalenessEngine also loads legacy rows cleanly without crashing.
        ro_eng = StalenessEngine(ro_store, "w1")
        assert ro_eng.analyze().stale_tests == ()

    # 2) Writable open runs `Store._migrate_schema()`, adds `scope` & `suite_key`, preserves legacy rows,
    #    and persists new `scope="suite"` + `suite_key` rows cleanly.
    with Store(db_path) as rw_store:
        cols_rw = {str(r["name"]) for r in rw_store.db.execute("PRAGMA table_info(pf_activity_test_cases)").fetchall()}
        assert "scope" in cols_rw
        assert "suite_key" in cols_rw
        # Idempotent second call to `_migrate_schema()`.
        rw_store._migrate_schema()

        legacy_after = rw_store.get_activity_test_cases("a1")
        assert legacy_after is not None
        assert len(legacy_after.cases) == 2
        assert all(c.scope == "case" and c.suite_key is None for c in legacy_after.cases)

        # Write a new activity with `scope="suite"` and `suite_key="discover:tests"`.
        now_ns2 = time.time_ns()
        with rw_store.transaction():
            rw_store.db.execute(
                """
                INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns)
                VALUES('a2', 'w1', 'python3 -m unittest discover -s tests', '.', 0, 20, ?, ?)
                """,
                (now_ns2 - 20_000_000, now_ns2),
            )
        rw_store.record_activity_test_cases(
            "a2",
            TestParseResult(
                framework="unittest",
                act_id="a2",
                cases=(
                    TestCaseOutcome(
                        nodeid="discover:tests",
                        status=TestCaseStatus.PASS,
                        duration_ms=20,
                        file_path=None,
                        test_group="u1",
                        test_ended_ns=now_ns2,
                        framework="unittest",
                        file_complete=True,
                        scope="suite",
                        suite_key="discover:tests",
                    ),
                ),
            ),
        )
        loaded_a2 = rw_store.get_activity_test_cases("a2")
        assert loaded_a2 is not None
        assert len(loaded_a2.cases) == 1
        assert loaded_a2.cases[0].scope == "suite"
        assert loaded_a2.cases[0].suite_key == "discover:tests"
        assert loaded_a2.cases[0].file_complete is True
