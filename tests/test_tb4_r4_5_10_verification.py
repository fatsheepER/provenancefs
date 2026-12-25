"""TB4-R4-5.10–5.12 regressions: effective config binding, multi-condition failures, and mixed-tree attribution."""

from __future__ import annotations

import json
import os
import shlex
from dataclasses import replace

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.cli import stale_test_target_spec
from pf_core.cli_format import format_impact_text
from pf_core.contracts import AccessMode, TraceEventFrame, TraceEventKind, WorkspaceScope
from pf_core.observer import CommandObservation, ExecutionUnitSummary, summarize_trace
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseContext
from pf_core.publication import publish, sync
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.view import View
from pf_plugins import build_default_registry

PKG = "example.org/m/p"
FILES = ("go.mod", "p/p.go")
TEST = "p/p_test.go"
NO_FILES = f"?   \t{PKG}\t[no test files]\n"
FAILED_BUILD = f"FAIL\t{PKG} [build failed]\n"
FAIL_CASE = f"--- FAIL: TestF (0.01s)\nFAIL\t{PKG}\t0.01s\n"
PASS_CASE = f"--- PASS: TestF (0.01s)\nok\t{PKG}\t0.01s\n"
PASS_SUITE = f"ok\t{PKG}\t0.01s\n"


@pytest.fixture
def go_store(tmp_path):
    seed = tmp_path / "seed"
    (seed / "p").mkdir(parents=True)
    (seed / "go.mod").write_text("module example.org/m\n")
    (seed / "p/p.go").write_text("package p\nvar enabled = false\n")
    (seed / "p/feature.go").write_text("//go:build green\n\npackage p\nfunc init(){enabled=false}\n")
    (seed / TEST).write_text('package p\nimport "testing"\nfunc TestF(t *testing.T){}\n')
    with Store.initialize(tmp_path / "db/store.sqlite3", seed, origin="unit") as db:
        db.dispatch("w1", worker_id="w1")
        db.dispatch("w2", worker_id="w2")
        yield db


@pytest.fixture
def py_store(tmp_path):
    seed = tmp_path / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src/numberlib.py").write_text("def value(): return 0\n")
    (seed / "test_value.py").write_text("import numberlib\ndef test_value(): assert numberlib.value() == 1\n")
    with Store.initialize(tmp_path / "db/store.sqlite3", seed, origin="unit") as db:
        db.dispatch("w1", worker_id="w1")
        db.dispatch("w2", worker_id="w2")
        yield db


def _edit(store: Store, path: str, data: bytes, *, worker: str = "w1") -> None:
    view = View(store, worker)
    fd = view.open(path, os.O_WRONLY | os.O_TRUNC, pid=9)
    view.write(fd, data, 0, pid=9)
    view.flush(fd, pid=9)
    view.release(fd, pid=9)


def _go(
    output: str,
    *,
    uid: int = 1,
    cwd: str = ".",
    reads: tuple[str, ...] = (*FILES, TEST),
    upstream: tuple[str, ...] | None = None,
    ext_reads: tuple[str, ...] | None = (),
    args: tuple[str, ...] = ("-count=1", "-v", "./p"),
    code: int = 0,
    parent_uid: int | None = None,
) -> ExecutionUnitSummary:
    return ExecutionUnitSummary(
        unit_id=uid,
        parent_unit_id=parent_uid,
        exec_path="/usr/local/go/bin/go",
        exec_realpath="/usr/local/go/bin/go",
        argv=("go", "test", *args),
        cwd=cwd,
        causal_read_paths=reads if upstream is None else upstream,
        direct_read_paths=reads,
        subtree_read_paths=reads,
        subtree_external_read_paths=ext_reads,
        exit_code=code,
        stdio_stdout=output,
        ended_ns=100 + uid,
    )


def _vet(code: int = 0, *, uid: int = 2, parent_uid: int = 1, flags: tuple[str, ...] = ("-printf",)):
    return ExecutionUnitSummary(
        unit_id=uid,
        parent_unit_id=parent_uid,
        exec_path="/usr/local/go/pkg/tool/linux_amd64/vet",
        cwd="p",
        argv=("vet", *flags, "/tmp/vet.cfg"),
        exit_code=code,
        ended_ns=90 + uid,
    )


def _record(
    store: Store,
    *units: ExecutionUnitSummary,
    worker: str = "w1",
    cmd: str = "sh run",
    ws_root: str = "/ws",
    truncated: bool = False,
):
    rec = ActivityRecorder(store, worker, boundary=View(store, worker))
    scope = rec.begin_activity(cmd, ".")
    reads = tuple(sorted({p for u in units for p in u.causal_read_paths}))
    return rec.finish_activity(
        scope,
        workspace_root=ws_root,
        observation=CommandObservation(
            read_paths=reads,
            exec_units=units,
            has_stdio_capture=True,
            truncated=truncated,
            exit_code=0,
        ),
    )


# ---------------------------------------------------------------------------
# 1. Effective configuration binding across redirects, pipes, wrappers & repeats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "alt_cmd",
    [
        "GOFLAGS=-tags=green go test -count=1 -v ./p",
        "GOFLAGS=-tags=green go test -count=1 -v ./p >/tmp/alt 2>&1",
        "GOFLAGS=-tags=green go test -count=1 -v ./p >/tmp/out",
        ">/tmp/out GOFLAGS=-tags=green go test -count=1 -v ./p",
        "GOFLAGS=-tags=green go test -count=1 -v ./p 2>&1 | tee /tmp/out",
        "GOFLAGS=-tags=green go test -count=1 -v ./p | head -5",
        "env GOFLAGS=-tags=green go test -count=1 -v ./p >/tmp/alt 2>&1",
        "GOFLAGS=-tags=green sh -c 'go test -count=1 -v ./p >/tmp/alt 2>&1'",
        "export GOFLAGS=-tags=green; go test -count=1 -v ./p >/tmp/alt 2>&1",
        "SECRET_TOKEN=supersecret GOFLAGS=-tags=green go test -count=1 -v ./p >/tmp/alt",
    ],
)
def test_goflags_preserved_across_redirects_pipes_wrappers_and_privacy(go_store, alt_cmd):
    eng = StalenessEngine(go_store, "w1")
    default_fail = _record(go_store, _go(FAIL_CASE, code=1), cmd="go test -count=1 -v ./p")
    alt_pass = _record(go_store, _go(PASS_CASE, code=0), cmd=alt_cmd)

    assert [f.act_id for f in eng.analyze().failed_tests] == [default_fail.act_id]
    impact = eng.impact(["p/p.go"])
    assert [f.act_id for f in impact.failed_tests] == [default_fail.act_id]
    assert "verified_clean" not in format_impact_text(impact)

    # Privacy: unrelated env values like SECRET_TOKEN must never be persisted into SQLite verification metadata.
    rows = go_store.db.execute(
        "SELECT verification FROM pf_activity_test_cases WHERE act_id = ?", (alt_pass.act_id,)
    ).fetchall()
    assert rows and all("supersecret" not in (r["verification"] or "") for r in rows)

    with Store(go_store.path, read_only=True) as reopened:
        re = StalenessEngine(reopened, "w1")
        assert [f.act_id for f in re.analyze().failed_tests] == [default_fail.act_id]
        old_eval = [e for e in re.inspect_activity(default_fail.act_id)["test_evaluations"] if e["stage"] == "test"][0]
        assert old_eval.get("superseded_by") is None
        alt_eval = [e for e in re.inspect_activity(alt_pass.act_id)["test_evaluations"] if e["stage"] == "test"][0]
        assert alt_eval["evidence_role"] == "retained_history"
        assert alt_eval["selection_reason"] == "different_verification"


def test_uncertain_config_preserves_existing_and_new_failures(go_store):
    eng = StalenessEngine(go_store, "w1")
    default_fail = _record(go_store, _go(FAIL_CASE, code=1), cmd="go test -count=1 -v ./p")

    # 1. Ambiguous repeat with identical argv, alias, dynamic variable, and opaque wrapper script
    #    must never clear an existing confirmed failure.
    wrapper_parent = ExecutionUnitSummary(
        unit_id=10,
        exec_path="/bin/sh",
        argv=("sh", "./run_tests.sh"),
        cwd=".",
        is_terminal=False,
        ended_ns=200,
    )
    for cmd, units in (
        ("go test -count=1 -v ./p >/tmp/1; GOFLAGS=-tags=green go test -count=1 -v ./p >/tmp/2", (_go(PASS_CASE),)),
        ("alias gt='GOFLAGS=-tags=green go test'; gt -count=1 -v ./p", (_go(PASS_CASE),)),
        ('GOFLAGS="$CUSTOM_FLAGS" go test -count=1 -v ./p', (_go(PASS_CASE),)),
        ("sh ./run_tests.sh", (wrapper_parent, _go(PASS_CASE, uid=11, parent_uid=10))),
    ):
        _record(go_store, *units, cmd=cmd)
        assert [f.act_id for f in eng.analyze().failed_tests] == [default_fail.act_id]

    # 2. Same-command distinct argv binds each invocation cleanly.
    _record(
        go_store,
        _go(PASS_CASE, code=0),
        cmd="GOFLAGS=-tags=green go test -count=1 -v ./q >/tmp/1; go test -count=1 -v ./p >/tmp/2",
    )
    assert not eng.analyze().failed_tests
    assert eng.analyze().coverage_status == "verified_clean"

    # 3. An unconfirmed failure retains risk and is not cleared by an unrelated confirmed pass.
    uncertain_fail = _record(
        go_store,
        wrapper_parent,
        _go(FAIL_CASE, uid=11, parent_uid=10, code=1),
        cmd="sh ./run_tests.sh",
    )
    assert any(f.act_id == uncertain_fail.act_id for f in eng.analyze().failed_tests)
    _record(go_store, _go(PASS_CASE, code=0), cmd="go test -count=1 -v ./p")
    assert any(f.act_id == uncertain_fail.act_id for f in eng.analyze().failed_tests)


# ---------------------------------------------------------------------------
# 2. Multi-condition failure retention across status, impact, show, peer & notices
# ---------------------------------------------------------------------------


def test_independent_condition_failures_partial_and_full_repair_across_reopen(go_store):
    eng = StalenessEngine(go_store, "w1")
    f_default = _record(go_store, _go(FAIL_CASE, code=1), cmd="go test -count=1 -v ./p")
    f_green = _record(
        go_store,
        _go(FAIL_CASE, args=("-count=1", "-v", "-tags=green", "./p"), code=1, reads=(*FILES, "p/feature.go", TEST)),
        cmd="go test -count=1 -v -tags=green ./p",
    )

    # Both failures are preserved simultaneously.
    assert {f.act_id for f in eng.analyze().failed_tests} == {f_default.act_id, f_green.act_id}
    assert {f.act_id for f in eng.impact(["p/p.go"]).failed_tests} == {f_default.act_id, f_green.act_id}

    # Fix only default config: green failure MUST remain visible (as stale failed test on p/p.go).
    _edit(go_store, "p/p.go", b"package p\nvar enabled = true\n")
    p_default = _record(go_store, _go(PASS_CASE, code=0), cmd="go test -count=1 -v ./p")

    with Store(go_store.path, read_only=True) as reopened:
        re = StalenessEngine(reopened, "w1")
        rep = re.analyze()
        assert rep.coverage_status != "verified_clean"
        assert [s.act_id for s in rep.stale_tests] == [f_green.act_id]
        assert rep.stale_tests[0].last_status == TestCaseStatus.FAIL

        imp = re.impact(["p/p.go"])
        assert imp.coverage_status != "verified_clean"
        assert [s.act_id for s in imp.stale_tests] == [f_green.act_id]

        # History distinguishes superseded default failure vs still-governing green failure.
        d_ev = [e for e in re.inspect_activity(f_default.act_id)["test_evaluations"] if e["stage"] == "test"][0]
        g_ev = [e for e in re.inspect_activity(f_green.act_id)["test_evaluations"] if e["stage"] == "test"][0]
        assert d_ev["evidence_role"] == "superseded" and d_ev["superseded_by"] == p_default.act_id
        assert g_ev["evidence_role"] == "governing" and g_ev["coverage_status"] == "stale"

        # Notice target keys keep distinct conditions separate even for the same nodeid.
        t_key_green = stale_test_target_spec(rep.stale_tests[0])[0]
        assert t_key_green.startswith("test:go_test:") and "#" in t_key_green

    # Re-run green still failing -> updates green slot, default remains passing.
    f_green2 = _record(
        go_store,
        _go(FAIL_CASE, args=("-count=1", "-v", "-tags=green", "./p"), code=1, reads=(*FILES, "p/feature.go", TEST)),
        cmd="go test -count=1 -v -tags=green ./p",
    )
    assert [f.act_id for f in eng.analyze().failed_tests] == [f_green2.act_id]
    assert [f.act_id for f in eng.impact(["p/p.go"]).failed_tests] == [f_green2.act_id]

    # Suite-level broad pass under default condition must NOT prune green failure.
    _record(go_store, _go(PASS_SUITE, args=("./p",), code=0), cmd="go test ./p")
    assert [f.act_id for f in eng.analyze().failed_tests] == [f_green2.act_id]
    # Re-running detailed default pass supersedes the coarser suite summary under default condition.
    p_default2 = _record(go_store, _go(PASS_CASE, code=0), cmd="go test -count=1 -v ./p")

    # Fix green and re-verify under green -> all resolved, verified_clean.
    _edit(go_store, "p/feature.go", b"//go:build green\n\npackage p\nfunc init(){enabled=true}\n")
    p_green = _record(
        go_store,
        _go(PASS_CASE, args=("-count=1", "-v", "-tags=green", "./p"), code=0, reads=(*FILES, "p/feature.go", TEST)),
        cmd="go test -count=1 -v -tags=green ./p",
    )
    with Store(go_store.path, read_only=True) as reopened:
        re = StalenessEngine(reopened, "w1")
        assert not re.analyze().failed_tests and not re.analyze().stale_tests
        assert re.analyze().coverage_status == "verified_clean"
        g2_ev = [e for e in re.inspect_activity(f_green2.act_id)["test_evaluations"] if e["stage"] == "test"][0]
        assert g2_ev["superseded_by"] == p_green.act_id
        # `inspect_path` returns live tests defined in TEST without collapsing conditions.
        path_info = re.inspect_path(TEST, next(r["version_id"] for r in reopened.snapshot("w1") if r["path"] == TEST))
        assert {t["act_id"] for t in path_info["defined_tests"]} == {p_default2.act_id, p_green.act_id}


def test_multi_condition_build_failures_and_peer_reverification(go_store):
    eng = StalenessEngine(go_store, "w1")
    b_def = _record(go_store, _go(FAILED_BUILD, args=("./p",), reads=FILES, code=1), _vet(1), cmd="go test ./p")
    b_grn = _record(
        go_store,
        _go(FAILED_BUILD, args=("-tags=green", "./p"), reads=(*FILES, "p/feature.go"), code=1),
        _vet(1),
        cmd="go test -tags=green ./p",
    )
    assert {f.act_id for f in eng.analyze().failed_tests} == {b_def.act_id, b_grn.act_id}

    # Publish fix so peer w2 can verify published inputs.
    _edit(go_store, "p/p.go", b"package p\nvar enabled = true\n")
    assert publish(go_store, "w1", "fix p", ["p/p.go"], boundary=View(go_store, "w1")).state == "published"
    assert sync(go_store, "w2", boundary=View(go_store, "w2")).state == "synced"

    # Disabled vet check or skip under default must NOT clear either build failure.
    _record(go_store, _go(NO_FILES, args=("-vet=off", "./p"), reads=FILES), worker="w2", cmd="go test -vet=off ./p")
    assert {s.act_id for s in eng.analyze().stale_tests} == {b_def.act_id, b_grn.act_id}

    # Peer verifies default build -> clears ONLY default, keeps green build failure.
    peer_def = _record(
        go_store,
        _go(NO_FILES, args=("./p",), reads=FILES),
        _vet(0),
        worker="w2",
        cmd="go test ./p",
    )
    assert [s.act_id for s in eng.analyze().stale_tests] == [b_grn.act_id]
    assert eng.analyze().builds_without_tests == 0

    # Peer verifies green build -> clears green; package counts once in builds_without_tests.
    peer_grn = _record(
        go_store,
        _go(NO_FILES, args=("-tags=green", "./p"), reads=(*FILES, "p/feature.go")),
        _vet(0),
        worker="w2",
        cmd="go test -tags=green ./p",
    )
    rep = eng.analyze()
    assert not rep.failed_tests and not rep.stale_tests
    assert rep.builds_without_tests == 1
    assert eng.inspect_activity(b_def.act_id)["test_evaluations"][0]["superseded_by"] == peer_def.act_id
    assert eng.inspect_activity(b_grn.act_id)["test_evaluations"][0]["superseded_by"] == peer_grn.act_id


def test_same_activity_two_condition_units_have_distinct_notice_keys(go_store):
    eng = StalenessEngine(go_store, "w1")
    u1 = _go(FAIL_CASE, uid=1, args=("./p",), code=1)
    u2 = _go(FAIL_CASE, uid=3, args=("-tags=green", "./p"), reads=(*FILES, "p/feature.go", TEST), code=1)
    _record(go_store, u1, u2, cmd="go test ./p; go test -tags=green ./p")
    _edit(go_store, "p/p.go", b"package p\nvar enabled = true\n")
    stale = eng.analyze().stale_tests
    assert len(stale) == 2
    keys = [stale_test_target_spec(s)[0] for s in stale]
    assert len(set(keys)) == 2


# ---------------------------------------------------------------------------
# 3. Mixed implementation vs normal external dependencies (pytest, unittest, Go)
# ---------------------------------------------------------------------------


def _py_unit(
    stdout: str,
    *,
    argv: tuple[str, ...],
    cwd: str = ".",
    reads: tuple[str, ...] = ("test_value.py", "src/numberlib.py"),
    upstream: tuple[str, ...] | None = None,
    ext_reads: tuple[str, ...] | None = (
        "/home/user/.venv/lib/python3.13/site-packages/_pytest/main.py",
        "/home/user/.local/share/uv/python/cpython-3.13/lib/python3.13/json/__init__.py",
        "/usr/lib/x86_64-linux-gnu/libc.so.6",
    ),
    code: int = 0,
    uid: int = 1,
) -> ExecutionUnitSummary:
    return ExecutionUnitSummary(
        unit_id=uid,
        exec_path="/home/user/.venv/bin/python",
        exec_realpath="/home/user/.local/share/uv/python/cpython-3.13/bin/python3.13",
        argv=argv,
        cwd=cwd,
        causal_read_paths=reads if upstream is None else upstream,
        direct_read_paths=reads,
        subtree_read_paths=reads,
        subtree_external_read_paths=ext_reads,
        exit_code=code,
        stdio_stdout=stdout,
        ended_ns=100 + uid,
    )


@pytest.mark.parametrize(
    "mixed_stdout,argv,cmd",
    [
        # Verbose pytest with PYTHONPATH pointing to external implementation
        (
            "test_value.py::test_value PASSED [100%]\n",
            ("/home/user/.venv/bin/python", "-m", "pytest", "-v", "test_value.py"),
            "PYTHONPATH=../old/src python -m pytest -v test_value.py",
        ),
        # Default non-verbose progress dots
        (
            "test_value.py . [100%]\n1 passed in 0.01s\n",
            ("/home/user/.venv/bin/python", "-m", "pytest", "test_value.py"),
            "PYTHONPATH=../old/src python -m pytest test_value.py",
        ),
        # Quiet summary-only mode
        (
            "1 passed in 0.01s\n",
            ("/home/user/.venv/bin/python", "-m", "pytest", "-q", "test_value.py"),
            "PYTHONPATH=../old/src python -m pytest -q test_value.py",
        ),
        # No PYTHONPATH at all (e.g. test mutated sys.path to load external implementation)
        (
            "test_value.py::test_value PASSED [100%]\n",
            ("/home/user/.venv/bin/python", "-m", "pytest", "-v", "test_value.py"),
            "python -m pytest -v test_value.py",
        ),
    ],
)
def test_pytest_mixed_implementation_preserves_failure_and_upstream_source(py_store, mixed_stdout, argv, cmd):
    eng = StalenessEngine(py_store, "w1")
    fail = _record(
        py_store,
        _py_unit(
            "test_value.py::test_value FAILED [100%]\nFAILED test_value.py::test_value - assert 0 == 1\n",
            argv=("/home/user/.venv/bin/python", "-m", "pytest", "-v", "test_value.py"),
            code=1,
        ),
        cmd="PYTHONPATH=src python -m pytest -v test_value.py",
    )
    assert [f.act_id for f in eng.analyze().failed_tests] == [fail.act_id]

    # Mixed run reads current test_value.py plus external /old/src/numberlib.py.
    mixed = _record(
        py_store,
        _py_unit(
            mixed_stdout,
            argv=argv,
            reads=("test_value.py",),
            ext_reads=(
                "/home/user/.venv/lib/python3.13/site-packages/_pytest/main.py",
                "/old/src/numberlib.py",
            ),
            code=0,
        ),
        cmd=cmd,
    )
    assert all(c.workspace_scope == WorkspaceScope.UNKNOWN for c in mixed.test_result.cases)

    # Reopen read-only: original failure stays governing; mixed run stays traceable in history with test_value.py input.
    with Store(py_store.path, read_only=True) as reopened:
        re = StalenessEngine(reopened, "w1")
        assert re.analyze().coverage_status == "failed"
        assert [f.act_id for f in re.analyze().failed_tests] == [fail.act_id]
        assert re.inspect_activity(fail.act_id)["test_evaluations"][0].get("superseded_by") is None
        m_ev = re.inspect_activity(mixed.act_id)["test_evaluations"][0]
        assert m_ev["evidence_role"] == "retained_history"
        assert m_ev["workspace_scope"] == "unknown"
        assert [e["path"] for e in m_ev["causal_inputs"]] == ["test_value.py"]

    # Peer running mixed implementation cannot clear local failure either.
    assert sync(py_store, "w2", boundary=View(py_store, "w2")).state == "synced"
    _record(
        py_store,
        _py_unit(
            mixed_stdout,
            argv=argv,
            reads=("test_value.py",),
            ext_reads=("/old/src/numberlib.py",),
            code=0,
        ),
        worker="w2",
        cmd=cmd,
    )
    assert [f.act_id for f in eng.analyze().failed_tests] == [fail.act_id]

    # Genuine in-tree re-verification with normal venv/stdlib dependencies clears the failure.
    _edit(py_store, "src/numberlib.py", b"def value(): return 1\n")
    repaired = _record(
        py_store,
        _py_unit(
            "test_value.py::test_value PASSED [100%]\n",
            argv=("/home/user/.venv/bin/python", "-m", "pytest", "-v", "test_value.py"),
            code=0,
        ),
        cmd="PYTHONPATH=src python -m pytest -v test_value.py",
    )
    assert eng.analyze().coverage_status == "verified_clean"
    assert eng.inspect_activity(fail.act_id)["test_evaluations"][0]["superseded_by"] == repaired.act_id


def test_unittest_mixed_implementation_and_external_launch_of_active_tree(py_store):
    eng = StalenessEngine(py_store, "w1")
    fail = _record(
        py_store,
        _py_unit(
            "test_value (test_value.TestVal.test_value) ... FAIL\nRan 1 test in 0.001s\nFAILED (failures=1)\n",
            argv=("/home/user/.venv/bin/python", "-m", "unittest", "-v", "test_value.py"),
            code=1,
        ),
        cmd="PYTHONPATH=src python -m unittest -v test_value.py",
    )
    assert [f.act_id for f in eng.analyze().failed_tests] == [fail.act_id]

    # Mixed unittest loading external numberlib.py does not clear failure.
    _record(
        py_store,
        _py_unit(
            "test_value (test_value.TestVal.test_value) ... ok\nRan 1 test in 0.001s\nOK\n",
            argv=("/home/user/.venv/bin/python", "-m", "unittest", "-v", "test_value.py"),
            reads=("test_value.py",),
            ext_reads=("/old/src/numberlib.py",),
            code=0,
        ),
        cmd="PYTHONPATH=../old/src python -m unittest -v test_value.py",
    )
    assert [f.act_id for f in eng.analyze().failed_tests] == [fail.act_id]

    # Launching pytest from external cwd targeting active tree:
    # 1) If it loads external implementation from /old, it stays UNKNOWN and does NOT clear failure.
    fail_pt = _record(
        py_store,
        _py_unit(
            "test_value.py::test_value FAILED [100%]\n",
            argv=("/home/user/.venv/bin/python", "-m", "pytest", "-v", "test_value.py"),
            code=1,
        ),
        cmd="PYTHONPATH=src python -m pytest -v test_value.py",
    )
    _record(
        py_store,
        _py_unit(
            "test_value.py::test_value PASSED [100%]\n",
            argv=("/home/user/.venv/bin/python", "-m", "pytest", "-v", "/ws/test_value.py"),
            cwd="/old",
            reads=("test_value.py",),
            ext_reads=("/old/numberlib.py",),
            code=0,
        ),
        cmd="cd /old && python -m pytest -v /ws/test_value.py",
    )
    assert any(f.act_id == fail_pt.act_id for f in eng.analyze().failed_tests)

    # 2) If it explicitly targets /ws/test_value.py and loads only in-tree + stdlib/venv, it governs and clears.
    _record(
        py_store,
        _py_unit(
            "test_value.py::test_value PASSED [100%]\n",
            argv=("/home/user/.venv/bin/python", "-m", "pytest", "-v", "/ws/test_value.py"),
            cwd="/old",
            reads=("test_value.py", "src/numberlib.py"),
            code=0,
        ),
        cmd="cd /old && PYTHONPATH=/ws/src python -m pytest -v /ws/test_value.py",
    )
    assert not any(f.act_id == fail_pt.act_id for f in eng.analyze().failed_tests)


def test_go_mixed_external_source_vs_gomodcache(go_store):
    eng = StalenessEngine(go_store, "w1")
    fail = _record(go_store, _go(FAIL_CASE, code=1), cmd="go test -count=1 -v ./p")
    assert [f.act_id for f in eng.analyze().failed_tests] == [fail.act_id]

    # Reading an external non-GOROOT, non-pkg/mod .go file (e.g. local replace outside workspace) -> UNKNOWN.
    mixed = _record(
        go_store,
        _go(PASS_CASE, code=0, ext_reads=("/old/p/p.go",)),
        cmd="go test -count=1 -v ./p",
    )
    assert all(c.workspace_scope == WorkspaceScope.UNKNOWN for c in mixed.test_result.cases)
    assert [f.act_id for f in eng.analyze().failed_tests] == [fail.act_id]

    # Normal external Go dependencies (GOROOT + /go/pkg/mod) remain in_tree and clear the failure.
    clean = _record(
        go_store,
        _go(
            PASS_CASE,
            code=0,
            ext_reads=(
                "/usr/local/go/src/testing/testing.go",
                "/go/pkg/mod/github.com/stretchr/testify@v1.9.0/assert/assertions.go",
            ),
        ),
        cmd="go test -count=1 -v ./p",
    )
    assert all(c.workspace_scope == WorkspaceScope.IN_TREE for c in clean.test_result.cases)
    assert not eng.analyze().failed_tests


def test_observer_excludes_self_written_external_tmp_files_but_keeps_preexisting_external_reads():
    events = [
        TraceEventFrame(
            kind=TraceEventKind.CMD_START,
            ts_ns=10,
            pid=100,
            ppid=1,
            tgid=100,
            cmd="pytest test_a.py",
            cwd="/ws",
        ),
        TraceEventFrame(
            kind=TraceEventKind.EXEC,
            ts_ns=20,
            pid=101,
            ppid=100,
            tgid=101,
            path="/usr/bin/python3",
            cwd="/ws",
            extra={"unit_seq": 1, "argv": ["python3", "-m", "pytest", "test_a.py"]},
        ),
        # Test writes and reads back its own tmp_path helper file -> NOT an external preexisting implementation.
        TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=30,
            pid=101,
            ppid=100,
            tgid=101,
            path="/tmp/pytest-of-u/test_x0/helper.py",
            mode=AccessMode.TRUNCATE,
        ),
        TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=40,
            pid=101,
            ppid=100,
            tgid=101,
            path="/tmp/pytest-of-u/test_x0/helper.py",
            mode=AccessMode.READ,
        ),
        # Test reads a preexisting external module -> MUST be captured in subtree_external_read_paths.
        TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=50,
            pid=101,
            ppid=100,
            tgid=101,
            path="/old/src/numberlib.py",
            mode=AccessMode.READ,
        ),
        TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=60,
            pid=101,
            ppid=100,
            tgid=101,
            path="/ws/test_a.py",
            mode=AccessMode.READ,
        ),
        TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=70, pid=101, ppid=100, tgid=101, exit_code=0),
        TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=80, pid=100, ppid=1, tgid=100, exit_code=0),
    ]
    obs = summarize_trace(events, workspace_root="/ws")
    unit = next(u for u in obs.exec_units if u.exec_path == "/usr/bin/python3")
    assert unit.subtree_read_paths == ("test_a.py",)
    assert unit.subtree_external_read_paths == ("/old/src/numberlib.py",)
    # Also verify plugin_api does not treat self-written tmp_path alone as mixed when preexisting external is absent.
    clean_unit = replace(unit, subtree_external_read_paths=())
    ctx = TestParseContext(
        "a1",
        "python3 -m pytest test_a.py",
        read_paths=("test_a.py",),
        exec_units=(clean_unit,),
        stdout="test_a.py::test_x PASSED [100%]\n",
        extra={"workspace_root": "/ws"},
    )
    res = build_default_registry().parse_test_activity(ctx)
    assert res is not None and res.cases[0].workspace_scope == WorkspaceScope.IN_TREE
    assert isinstance(res.cases[0], TestCaseOutcome)


# TB4-R4-5.11: the parent shell, actual binary and loaded module are part of the proof.
@pytest.mark.parametrize(
    "outer,inner,expected",
    [
        ("GOFLAGS=-tags=green sh -c", "", "green"),
        ("export GOFLAGS=-tags=green; bash -c", "", "green"),
        ("GOFLAGS=-tags=green sh -c", "export GOFLAGS=-tags=blue; ", "blue"),
        ("GOFLAGS=-tags=green sh -c", "GOFLAGS=-tags=blue ", "blue"),
        ("GOFLAGS=-tags=green sh -c", "unset GOFLAGS; ", ""),
        ("GOFLAGS=-tags=green sh -c", "env -u GOFLAGS ", ""),
        ("GOFLAGS=-tags=green sh -c", "env -i ", ""),
        ("GOFLAGS=$FLAGS sh -c", "", None),
        ("su builder -c", "", ""),
    ],
)
def test_nested_go_conditions_with_observed_parents(go_store, outer, inner, expected):
    command = "go test -count=1 -v ./p"
    script = inner + command + " >/tmp/out 2>&1; cat /tmp/out"
    invocation = f"{outer} '{script}'"
    parent = ExecutionUnitSummary(unit_id=1, exec_path="/bin/bash", argv=("bash", "-c", invocation), is_terminal=False)
    child = replace(parent, unit_id=2, parent_unit_id=1, exec_path="/bin/sh", argv=("sh", "-c", script))
    if outer.startswith("su "):
        child = replace(child, exec_path="/bin/su", argv=("su", "builder", "-c", script))
    failure = _record(go_store, _go(FAIL_CASE, code=1), cmd=command)
    result = _record(go_store, parent, child, _go(PASS_CASE, uid=3, parent_uid=2), cmd=invocation)
    eng = StalenessEngine(go_store, "w1")
    case = next(c for c in result.test_result.cases if c.scope == "case")
    if expected is None:
        assert case.verification.conditions is None
    else:
        prefix = f"GOFLAGS=-tags={expected} " if expected else ""
        direct = _record(go_store, _go(PASS_CASE), cmd=prefix + command)
        control = next(c for c in direct.test_result.cases if c.scope == "case")
        assert case.verification.conditions == control.verification.conditions
    assert [f.act_id for f in eng.analyze().failed_tests] == ([] if expected == "" else [failure.act_id])


def test_nested_exports_do_not_leak_and_ambiguous_repeats_do_not_clear(go_store):
    command = "go test -count=1 -v ./p"
    fail = _record(go_store, _go(FAIL_CASE, code=1), cmd=command)
    repeat = f"GOFLAGS=-tags=green sh -c '{command}'; {command}"
    _record(go_store, _go(PASS_CASE), _go(PASS_CASE, uid=2), cmd=repeat)
    eng = StalenessEngine(go_store, "w1")
    assert [f.act_id for f in eng.analyze().failed_tests] == [fail.act_id]
    _record(go_store, _go(PASS_CASE), cmd=f"sh -c 'export GOFLAGS=-tags=green; true'; {command}")
    assert eng.analyze().coverage_status == "verified_clean"


@pytest.mark.parametrize("flag", ["ldflags", "gcflags", "asmflags"])
def test_binary_options_are_private_and_independent_across_reopen(go_store, flag):
    def run(code, *flags):
        args = (*flags, "./p")
        return _record(
            go_store,
            _go(FAIL_CASE if code else PASS_CASE, code=code, args=args),
            _vet(0),
            cmd="go test " + shlex.join(args),
        )

    value = "-X example.org/m/p.key=private-value"
    base = run(1)
    alt = run(1, f"-{flag}", value)
    for scope in ("case", "build"):
        proofs = [next(c for c in r.test_result.cases if c.scope == scope).verification for r in (base, alt)]
        assert proofs[0].conditions and proofs[1].conditions and proofs[0].conditions != proofs[1].conditions
        assert "private-value" not in proofs[1].conditions
    run(0, "-json", f"-{flag}={value}")
    with Store(go_store.path, read_only=True) as reopened:
        eng = StalenessEngine(reopened, "w1")
        assert {f.act_id for f in eng.analyze().failed_tests} == {base.act_id}
        assert {f.act_id for f in eng.impact(["p/p.go"]).failed_tests} == {base.act_id}
        assert not any(e.get("superseded_by") for e in eng.inspect_activity(base.act_id)["test_evaluations"])
    run(0, "-v", "-count=1")
    assert not StalenessEngine(go_store, "w1").analyze().failed_tests


@pytest.mark.parametrize(
    "installed",
    [
        "site-packages/numberlib.py",
        "dist-packages/numberlib/__init__.py",
        "site-packages/__pycache__/numberlib.cpython-313.pyc",
        "site-packages/numberlib.cpython-313-x86_64-linux-gnu.so",
    ],
)
def test_installed_project_cannot_replace_local_or_peer_evidence(py_store, installed):
    cmd = "python -m pytest -v test_value.py"
    argv = tuple(cmd.split())
    fail = _record(py_store, _py_unit("test_value.py::test_value FAILED [100%]\n", argv=argv, code=1), cmd=cmd)
    external = "/home/user/.venv/lib/python3.13/" + installed
    passed = _py_unit(
        "test_value.py::test_value PASSED [100%]\n", argv=argv, reads=("test_value.py",), ext_reads=(external,)
    )
    for worker in ("w1", "w2"):
        other = _record(py_store, passed, worker=worker, cmd=cmd)
        with Store(py_store.path, read_only=True) as db:
            eng = StalenessEngine(db, "w1")
            assert [f.act_id for f in eng.analyze().failed_tests] == [fail.act_id]
            row = StalenessEngine(db, worker).inspect_activity(other.act_id)["test_evaluations"][0]
            assert row["workspace_scope"] == "unknown" and row["evidence_role"] != "governing"
            assert [v["path"] for v in row["causal_inputs"]] == ["test_value.py"]
            assert external not in str(row)
    # A different qualified module with the same basename is an ordinary dependency.
    clean = replace(
        passed,
        subtree_external_read_paths=("/venv/lib/site-packages/tools/numberlib.py",),
        subtree_read_paths=("test_value.py", "src/numberlib.py"),
        causal_read_paths=("test_value.py", "src/numberlib.py"),
        direct_read_paths=("test_value.py", "src/numberlib.py"),
    )
    _record(py_store, clean, cmd=cmd)
    assert StalenessEngine(py_store, "w1").analyze().coverage_status == "verified_clean"


def test_missing_external_observations_do_not_certify_a_pass(py_store):
    argv = ("python", "-m", "pytest", "-v", "test_value.py")
    cmd = shlex.join(argv)
    failure = _record(py_store, _py_unit("test_value.py::test_value FAILED [100%]\n", argv=argv, code=1), cmd=cmd)
    incomplete = _py_unit(
        "test_value.py::test_value PASSED [100%]\n", argv=argv, reads=("test_value.py",), ext_reads=None
    )
    _record(py_store, incomplete, cmd=cmd)
    assert [f.act_id for f in StalenessEngine(py_store, "w1").analyze().failed_tests] == [failure.act_id]


def test_inherited_tag_replaced_by_explicit_same_condition(go_store):
    failure = _record(go_store, _go(FAIL_CASE, code=1), cmd="GOFLAGS=-tags=green sh -c 'go test -count=1 -v ./p'")
    repaired = _record(go_store, _go(PASS_CASE, args=("-tags=green", "./p")), cmd="go test -tags=green ./p")
    rows = StalenessEngine(go_store, "w1").inspect_activity(failure.act_id)["test_evaluations"]
    assert [r.get("superseded_by") for r in rows if r["stage"] == "test"] == [repaired.act_id]


@pytest.mark.parametrize(
    ("arch", "setting", "tag", "enabled"),
    [
        ("amd64", "GOAMD64=v1", "amd64.v2", False),
        ("amd64", "GOAMD64=v4", "amd64.v2", True),
        ("amd64", "", "amd64.v2", None),
        ("amd64", "GOAMD64=v9", "amd64.v2", None),
        ("amd64", "GOAMD64=v3", "arm64.v8.1", False),
        ("386", "GO386=softfloat", "386.sse2", False),
        ("arm", "GOARM=7,softfloat", "arm.6", True),
        ("arm64", "GOARM64=v9.1,crypto", "arm64.v8.6", True),
        ("arm64", "GOARM64=v9.1,lse", "arm64.v8.7", False),
        ("arm64", "GOARM64=v8.9", "arm64.v9.0", False),
        ("ppc64le", "GOPPC64=power10", "ppc64le.power8", True),
        ("ppc64", "GOPPC64=power8", "ppc64.power9", False),
        ("mipsle", "GOMIPS=hardfloat", "mipsle.softfloat", False),
        ("mips64le", "GOMIPS64=softfloat", "mips64le.softfloat", True),
        ("riscv64", "GORISCV64=rva23u64", "riscv64.rva22u64", True),
        ("wasm", "GOWASM=signext,satconv", "wasm.satconv", True),
    ],
)
def test_arch_features_select_only_proven_definitions(arch, setting, tag, enabled):
    files = {
        "go.mod": "module example.org/m\n",
        TEST: f"//go:build {tag}\n\npackage p\nfunc TestF(t *testing.T) {{}}\n",
        "p/base_test.go": f"// +build !{tag}\n\npackage p\nfunc TestF(t *testing.T) {{}}\n",
    }
    ctx = TestParseContext(
        act_id="a1",
        cmd=f"GOARCH={arch} {setting} go test -v ./p",
        read_paths=tuple(files),
        stdout=PASS_CASE,
        extra={"read_observed_file": files.get},
    )
    result = build_default_registry().parse_test_activity(ctx)
    case = next(c for c in result.cases if c.scope == "case")
    assert case.file_path == {True: TEST, False: "p/base_test.go", None: None}[enabled]


@pytest.mark.parametrize(
    ("outer", "inner", "effective"),
    [
        ("GOARCH=amd64 GOAMD64=v2", "", "GOARCH=amd64 GOAMD64=v2"),
        ("GOARCH=amd64 GOAMD64=v2", "export GOAMD64=v1; ", "GOARCH=amd64 GOAMD64=v1"),
        ("GOARCH=amd64 GOAMD64=v2", "env -u GOAMD64 ", "GOARCH=amd64"),
        ("GOARCH=amd64 GOAMD64=v2", "GOARCH=arm GOARM=5 ", "GOARCH=arm GOARM=5,softfloat"),
        ("GOARCH=arm64 GOARM64=v9.1,crypto,lse", "", "GOARCH=arm64 GOARM64=v9.1,crypto"),
        ("GOARCH=wasm GOWASM=signext,satconv", "", "GOARCH=wasm GOWASM=satconv,signext"),
        ("GOARCH=amd64 GOAMD64=$LEVEL", "", None),
        ("GOARCH=amd64 GOAMD64=private-value", "", None),
    ],
)
def test_arch_conditions_cover_cases_and_packages(go_store, outer, inner, effective):
    command = "go test -count=1 -v ./p"

    def proofs(cmd):
        r = _record(go_store, _go(PASS_CASE), _vet(), cmd=cmd)
        return {c.scope: c.verification.conditions for c in r.test_result.cases}

    nested = proofs(f"UNRELATED=private-value {outer} sh -c '{inner}{command} >/tmp/out 2>&1'")
    assert "private-value" not in str(nested)
    if effective is None:
        assert nested == {"case": None, "build": None}
    else:
        assert nested == proofs(f"{effective} {command}")
        assert json.loads(nested["build"])[2:] == json.loads(nested["case"])


def test_arch_failures_survive_other_levels_and_reopen(go_store):
    command = "GOARCH=amd64 GOAMD64={} go test -count=1 -v ./p"
    v1 = _record(go_store, _go(FAIL_CASE, code=1), cmd=command.format("v1"))
    v2 = _record(go_store, _go(FAIL_CASE, code=1), cmd=command.format("v2"))
    eng = StalenessEngine(go_store, "w1")
    assert {f.act_id for f in eng.analyze().failed_tests} == {v1.act_id, v2.act_id}
    for level in ("v2", "$UNKNOWN", "v5"):
        _record(go_store, _go(PASS_CASE), cmd=command.format(level))
        assert [f.act_id for f in eng.impact(["p/p.go"]).failed_tests] == [v1.act_id]
    with Store(go_store.path, read_only=True) as reopened:
        eng = StalenessEngine(reopened, "w1")
        assert [f.act_id for f in eng.analyze().failed_tests] == [v1.act_id]
        assert not any(x.get("superseded_by") for x in eng.inspect_activity(v1.act_id)["test_evaluations"])
    _record(go_store, _go(PASS_CASE), cmd=command.format("v1"))
    assert not StalenessEngine(go_store, "w1").analyze().failed_tests


def test_peer_build_only_clears_matching_float_mode(go_store):
    cmd = "GOARCH=arm GOARM=7,{} go test ./p"
    failure = _record(go_store, _go(FAILED_BUILD, args=("./p",), reads=FILES, code=1), _vet(1), cmd=cmd.format("softfloat"))
    _edit(go_store, "p/p.go", b"package p\nvar enabled = true\n")
    assert publish(go_store, "w1", "fix p", ["p/p.go"], boundary=View(go_store, "w1")).state == "published"
    assert sync(go_store, "w2", boundary=View(go_store, "w2")).state == "synced"
    eng = StalenessEngine(go_store, "w1")
    for mode in ("hardfloat", "softfloat"):
        peer = _record(go_store, _go(NO_FILES, args=("./p",), reads=FILES), _vet(), worker="w2", cmd=cmd.format(mode))
        assert [s.act_id for s in eng.analyze().stale_tests] == ([failure.act_id] if mode == "hardfloat" else [])
    assert eng.inspect_activity(failure.act_id)["test_evaluations"][0]["superseded_by"] == peer.act_id


def test_legacy_go_failure_without_arch_slot_is_not_reclassified(go_store):
    cmd = "GOOS=linux GOARCH=amd64 go test -count=1 -v ./p"
    old = _record(go_store, _go(FAIL_CASE, code=1), cmd=cmd)
    legacy = '["linux","amd64",null,false,null]'
    with go_store.transaction():
        go_store.db.execute(
            "UPDATE pf_activity_test_cases SET verification=json_set(verification, '$.conditions', ?) WHERE act_id=? AND scope='case'",
            (legacy, old.act_id),
        )
    for prefix in ("", "GOAMD64=v1 "):
        _record(go_store, _go(PASS_CASE), cmd=prefix + cmd)
    with Store(go_store.path, read_only=True) as reopened:
        eng = StalenessEngine(reopened, "w1")
        assert [f.act_id for f in eng.analyze().failed_tests] == [old.act_id]
        prior = next(x for x in eng.inspect_activity(old.act_id)["test_evaluations"] if x["stage"] == "test")
        assert prior["verification"]["conditions"] == legacy and not prior.get("superseded_by")
