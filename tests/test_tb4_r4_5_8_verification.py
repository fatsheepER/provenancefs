"""Phase evidence, target ownership and preservation through storage and selection."""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.cli_format import format_impact_text
from pf_core.contracts import WorkspaceScope
from pf_core.observer import CommandObservation, ExecutionUnitSummary
from pf_core.plugin_api import TestParseContext
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.view import View
from pf_plugins import build_default_registry

PKG = "example.org/m/p"
FILES = ("go.mod", "p/p.go")
TEST = "p/p_test.go"
NO_FILES = f"?   \t{PKG}\t[no test files]\n"
FAILED = f"FAIL\t{PKG} [build failed]\n"


@pytest.fixture
def store(tmp_path):
    seed = tmp_path / "seed"
    (seed / "p").mkdir(parents=True)
    (seed / "go.mod").write_text("module example.org/m\n")
    (seed / "p/p.go").write_text("package p\n")
    (seed / TEST).write_text('package p\nimport "testing"\nfunc TestF(t *testing.T){}\n')
    with Store.initialize(tmp_path / "db/store.sqlite3", seed, origin="unit") as db:
        db.dispatch("w1", worker_id="w1")
        db.dispatch("w2", worker_id="w2")
        yield db


def change(store, path="p/p.go", data=b"package p\nconst K = 1\n"):
    view = View(store, "w1")
    fd = view.open(path, os.O_WRONLY | os.O_TRUNC, pid=9)
    view.write(fd, data, 0, pid=9)
    view.flush(fd, pid=9)
    view.release(fd, pid=9)


def go(output, *, uid=1, cwd=".", reads=FILES, upstream=None, args=("./p",), code=0):
    return ExecutionUnitSummary(
        unit_id=uid,
        exec_path="/bin/go",
        argv=("go", "test", *args),
        cwd=cwd,
        causal_read_paths=reads if upstream is None else upstream,
        direct_read_paths=reads,
        subtree_read_paths=reads,
        exit_code=code,
        stdio_stdout=output,
        ended_ns=100 + uid,
    )


def vet(code=0, flags=("-printf",)):
    return ExecutionUnitSummary(
        unit_id=2,
        parent_unit_id=1,
        exec_path="/bin/vet",
        cwd="p",
        argv=("vet", *flags, "/tmp/vet.cfg"),
        exit_code=code,
        ended_ns=90,
    )


def record(store, *units, worker="w1", truncated=False, cmd="sh run"):
    rec = ActivityRecorder(store, worker, boundary=View(store, worker))
    scope = rec.begin_activity(cmd, ".")
    reads = tuple(sorted({p for u in units for p in u.causal_read_paths}))
    return rec.finish_activity(
        scope,
        workspace_root="/ws",
        observation=CommandObservation(
            read_paths=reads, exec_units=units, has_stdio_capture=True, truncated=truncated, exit_code=0
        ),
    )


def test_build_repair_and_history(store):
    eng = StalenessEngine(store, "w1")
    old = record(store, go(FAILED, code=1), vet(1))
    assert [c.nodeid for c in eng.analyze().failed_tests] == [f"build {PKG}"]
    change(store)
    assert eng.analyze().stale_tests[0].act_id == old.act_id
    for attempt in (
        (go(NO_FILES, args=("-vet=off", "./p")),),
        (go(NO_FILES), vet(0, ("-atomic",))),
        (go(NO_FILES, args=("-tags=other", "./p")), vet()),
        (go(NO_FILES.replace(PKG, "example.org/m/q")), vet()),
        (go(NO_FILES, code=137), vet()),
        (go(NO_FILES, reads=("go.mod",)), vet()),
        (go(NO_FILES),),
        (go(f"ok\t{PKG}\t(cached)\n"), vet()),
    ):
        record(store, *attempt)
        assert eng.analyze().stale_tests[0].act_id == old.act_id
    record(store, go(NO_FILES), vet(), truncated=True)
    assert eng.analyze().stale_tests[0].act_id == old.act_id
    repaired = record(store, go(NO_FILES), vet())
    assert repaired.test_result.total_count == repaired.test_result.passed_count == 0
    assert repaired.test_result.to_dict()["builds"] == 1
    with Store(store.path, read_only=True) as reopened:
        engine = StalenessEngine(reopened, "w1")
        report = engine.analyze()
        assert not report.stale_tests and not report.failed_tests
        assert report.verified_test_count == 0 and report.builds_without_tests == 1
        impact = engine.impact(["p/p.go"])
        assert impact.verified_test_count == 0 and "0 cases run" in format_impact_text(impact)
        detail = engine.inspect_activity(old.act_id)["test_evaluations"][0]
        assert detail["stage"] == "build" and detail["superseded_by"] == repaired.act_id
    change(store, data=b"package p\nconst K=2\n")
    assert eng.inspect_activity(old.act_id)["test_evaluations"][0]["superseded_by"] == repaired.act_id
    again = record(store, go(FAILED, code=1), vet(1))
    assert eng.analyze().failed_tests[0].act_id == again.act_id


def test_json_mixed_and_truncated_packages(store):
    def stream(*events):
        return "\n".join(json.dumps({"Package": PKG, **e}) for e in events)

    old = record(store, go(stream({"Action": "fail", "FailedBuild": PKG}), code=1), vet(1))
    change(store)
    partial = stream({"Action": "output", "Output": NO_FILES})
    assert record(store, go(partial), vet()).test_result is None
    assert StalenessEngine(store, "w1").analyze().stale_tests[0].act_id == old.act_id
    completed = (
        partial + "\n" + stream({"Action": "skip"}, {"Action": "fail", "Package": "other", "FailedBuild": "other"})
    )
    result = record(store, go(completed, code=1), vet()).test_result
    assert {(c.nodeid, str(c.status)) for c in result.cases} == {(f"build {PKG}", "pass"), ("build other", "fail")}
    assert not StalenessEngine(store, "w1").analyze().stale_tests


def test_case_failure_survives_no_files_filter_tags_skip_and_foreign_pass(store):
    eng = StalenessEngine(store, "w1")
    reads = (*FILES, TEST)
    fail = f"--- FAIL: TestF (0.01s)\nFAIL\t{PKG}\t0.01s\n"
    success = f"--- PASS: TestF (0.01s)\nok\t{PKG}\t0.01s\n"
    old = record(store, go(fail, code=1, reads=reads))
    for u in (
        go(NO_FILES),
        go(f"ok\t{PKG}\t0.01s\n", args=("-run=Other", "./p"), reads=reads),
        go(success, args=("-tags=custom", "./p"), reads=reads),
        go(success.replace("PASS", "SKIP"), reads=reads),
        go(success, cwd="/old", reads=(), upstream=(TEST,)),
    ):
        record(store, u, vet())
        assert eng.analyze().failed_tests[0].act_id == old.act_id
    record(store, go(success, reads=reads), truncated=True)
    assert eng.analyze().failed_tests[0].act_id == old.act_id
    record(store, go(success, cwd="/old", args=("-C", "/ws", "./p"), reads=reads))
    assert not eng.analyze().failed_tests and eng.analyze().verified_test_count == 1
    record(store, go(fail, code=1, reads=reads))
    View(store, "w1").unlink(TEST, pid=9)
    assert not eng.analyze().failed_tests


def test_same_command_keeps_both_trees_and_upstream(store):
    good = go(f"--- PASS: TestF (0.01s)\nok\t{PKG}\t0.01s\n", reads=(*FILES, TEST))
    bad = go(f"--- FAIL: TestF (0.01s)\nFAIL\t{PKG}\t0.01s\n", uid=3, cwd="/old", reads=(), upstream=(TEST,), code=1)
    act = record(store, good, bad)
    with Store(store.path, read_only=True) as reopened:
        cases = reopened.get_activity_test_cases(act.act_id).cases
        rows = [c for c in cases if c.scope == "case"]
        assert [(c.workspace_scope, c.file_path) for c in rows] == [("in_tree", TEST), ("foreign_tree", None)]
        engine = StalenessEngine(reopened, "w1")
        assert engine.analyze().verified_test_count == 1
        history = [e for e in engine.inspect_activity(act.act_id)["test_evaluations"] if e["stage"] == "test"]
        assert len(history) == 2
        external = next(e for e in history if e["test_group"] == "u3")
        assert external["selection_reason"] == "foreign_tree_non_governing"
        assert [e["path"] for e in external["causal_inputs"]] == [TEST]
    change(store, TEST, b"package p\n")
    assert {c.last_status for c in StalenessEngine(store, "w1").analyze().stale_tests} == {"pass"}


@pytest.mark.parametrize(
    "cwd,reads,scope", [("/old", (), "foreign_tree"), ("/old", (TEST,), "unknown"), (".", (), "unknown")]
)
def test_no_ancestor_or_sibling_definition_borrowing(cwd, reads, scope):
    unit = go(f"--- PASS: TestF (0.01s)\nok\t{PKG}\t0.01s\n", cwd=cwd, reads=reads, upstream=(TEST,))
    ctx = TestParseContext(
        "a1",
        "sh",
        read_paths=(*FILES, TEST),
        exec_units=(unit,),
        extra={"workspace_root": "/ws", "read_observed_file": lambda p: "package p\nfunc TestF(){}"},
    )
    case = build_default_registry().parse_test_activity(ctx).cases[0]
    assert case.workspace_scope == scope and case.file_path is None
    ctx = replace(ctx, exec_units=(replace(unit, causal_read_paths=(), subtree_read_paths=()),))
    assert build_default_registry().parse_test_activity(ctx).cases[0].file_path is None


def test_python_copy_and_explicit_external_target(store):
    external = ExecutionUnitSummary(
        unit_id=1,
        exec_path="/bin/pytest",
        argv=("pytest", "-v", "test_f.py"),
        cwd="/old",
        causal_read_paths=(TEST,),
        direct_read_paths=(),
        subtree_read_paths=(),
        stdio_stdout="test_f.py::test_f FAILED [100%]\n",
        exit_code=1,
    )
    for u in (external, replace(external, cwd=".", argv=("pytest", "-v", "/old/test_f.py"), subtree_read_paths=FILES)):
        act = record(store, u)
        assert act.test_result.cases[0].workspace_scope == WorkspaceScope.FOREIGN_TREE
        assert not StalenessEngine(store, "w1").analyze().failed_tests


def test_peer_build_needs_published_equivalent_inputs(store):
    from pf_core.publication import publish, sync

    eng = StalenessEngine(store, "w1")
    old = record(store, go(FAILED, code=1), vet(1))
    change(store)
    record(store, go(NO_FILES), vet(), worker="w2")
    assert eng.analyze().stale_tests[0].act_id == old.act_id
    assert publish(store, "w1", "repair", ["p/p.go"], boundary=View(store, "w1")).state == "published"
    assert eng.analyze().stale_tests[0].act_id == old.act_id
    assert sync(store, "w2", boundary=View(store, "w2")).state == "synced"
    record(store, go(NO_FILES, cwd="/old", reads=(), upstream=FILES), vet(), worker="w2")
    assert eng.analyze().stale_tests[0].act_id == old.act_id
    peer = record(store, go(NO_FILES), vet(), worker="w2")
    assert eng.analyze().builds_without_tests == 1
    assert eng.inspect_activity(old.act_id)["test_evaluations"][0]["superseded_by"] == peer.act_id


def test_build_changed_after_repair_is_not_a_test_or_a_resurrected_failure(store):
    record(store, go(FAILED, code=1), vet(1))
    change(store)
    fixed = record(store, go(NO_FILES), vet())
    change(store, data=b"package p\nconst Next=2\n")
    eng = StalenessEngine(store, "w1")
    for report in (eng.analyze(), eng.impact(), eng.impact(["p/p.go"])):
        assert report.builds_without_tests == report.verified_test_count == 0
        assert not report.stale_tests and not report.failed_tests
        assert report.changed_builds[0].act_id == fixed.act_id
    assert "BUILD INPUTS CHANGED" in format_impact_text(eng.impact())


def test_prior_write_is_an_input_of_later_unit_only(store):
    view = View(store, "w1")
    generated = "p/generated_test.go"
    rec = ActivityRecorder(store, "w1", boundary=view)
    scope = rec.begin_activity("generate && go test -v ./p", ".")
    view.create(generated, 0o100644, pid=9)
    fd = view.open(generated, os.O_WRONLY, pid=9)
    view.write(fd, b"package p\nfunc TestF(){}\n", 0, pid=9)
    view.flush(fd, pid=9)
    view.release(fd, pid=9)
    u = go(f"--- PASS: TestF (0.01s)\nok\t{PKG}\t0.01s\n", reads=(*FILES, generated))
    start = time.time_ns()
    act = rec.finish_activity(
        scope,
        workspace_root="/ws",
        observation=CommandObservation(
            read_paths=u.causal_read_paths,
            write_paths=(generated,),
            read_first_ns=((generated, start + 1),),
            write_done_ns=((generated, start + 5),),
            exec_units=(replace(u, started_ns=start, ended_ns=start + 5),),
            has_stdio_capture=True,
            exit_code=0,
        ),
    )
    assert store.get_test_inputs(act.act_id)["u1"][generated] == next(
        w.version_id for w in act.writes if w.path == generated
    )
    assert generated not in {r.path for r in act.reads}
    change(store, generated, b"package p\nfunc TestF(){println(1)}\n")
    assert StalenessEngine(store, "w1").analyze().stale_tests[0].act_id == act.act_id


def test_mixed_pytest_targets_cannot_govern(store):
    u = ExecutionUnitSummary(
        unit_id=1,
        exec_path="/bin/pytest",
        argv=("pytest", "test_f.py", "/old/test_f.py"),
        cwd=".",
        causal_read_paths=FILES,
        subtree_read_paths=FILES,
        stdio_stdout="test_f.py::test_f FAILED [100%]\n",
        exit_code=1,
    )
    act = record(store, u)
    assert act.test_result.cases[0].workspace_scope == WorkspaceScope.UNKNOWN
    assert not StalenessEngine(store, "w1").analyze().failed_tests


def test_platform_and_inline_flags_are_bound_to_matching_invocation(store):
    eng = StalenessEngine(store, "w1")
    old = record(store, go(FAILED, code=1), vet(1), cmd="GOOS=linux go test ./p")
    for cmd in (
        "GOOS=darwin go test ./p",
        "env GOOS=linux GOFLAGS=-tags=other go test ./p",
        "GOOS=darwin go test ./p; GOOS=linux go test ./p",
    ):
        record(store, go(NO_FILES), vet(), cmd=cmd)
        assert eng.analyze().failed_tests[0].act_id == old.act_id
    record(store, go(NO_FILES, args=("./...",)), vet(), cmd="GOOS=darwin go test ./q; GOOS=linux go test ./...")
    assert eng.analyze().builds_without_tests == 1
