"""Unit tests for Stage 2 Wave 1 Part 3 (`ExecutionUnitSummary`, explicit check helper, 2-pass registry, and `StandaloneTestScriptPlugin`)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from pf_core.contracts import PF_TRACE_LEGACY_SCHEMA_VERSION, AccessMode, TraceEventFrame, TraceEventKind
from pf_core.observer import ExecutionUnitSummary, TimeoutBudget, run_observed_command, summarize_trace
from pf_core.plugin_api import (
    BaseTestParserPlugin,
    PluginRegistry,
    TestCaseStatus,
    TestParseContext,
    TestParseResult,
    extract_explicit_check_unit_ids,
)
from pf_plugins import build_default_registry
from pf_plugins.test_parsers import StandaloneTestScriptPlugin, default_test_parsers

pytestmark = pytest.mark.real_stack


def _ev(
    kind: TraceEventKind,
    ts_ns: int,
    pid: int,
    *,
    ppid: int | None = None,
    tgid: int | None = None,
    path: str | None = None,
    dst_path: str | None = None,
    cwd: str | None = None,
    mode: AccessMode | None = None,
    flags: int | None = None,
    exit_code: int | None = None,
    signal: int | None = None,
    extra: dict[str, object] | None = None,
) -> TraceEventFrame:
    return TraceEventFrame(
        schema_version=PF_TRACE_LEGACY_SCHEMA_VERSION,
        kind=kind,
        ts_ns=ts_ns,
        pid=pid,
        ppid=ppid,
        tgid=tgid if tgid is not None else pid,
        cmd="cmd" if kind == TraceEventKind.CMD_START else None,
        path=path,
        dst_path=dst_path,
        cwd=cwd,
        mode=mode,
        flags=flags,
        exit_code=exit_code,
        signal=signal,
        extra=extra or {},
    )


class _DummyPolicy:
    """Duck-typed policy object mirroring `PolicyEngine.is_test_script` & `.is_derived`."""

    def __init__(
        self,
        *,
        test_paths: set[str] | None = None,
        derived_paths: set[str] | None = None,
    ) -> None:
        self._tests = set(test_paths or ())
        self._derived = set(derived_paths or ())

    def is_test_script(self, path: str, mode: int = 0o100644) -> bool:
        _ = mode
        return path in self._tests

    def is_derived(self, path: str, mode: int = 0o100644) -> bool:
        _ = mode
        return path in self._derived


# ---------------------------------------------------------------------------
# 1. ExecutionUnitSummary hierarchy, replacement chain, and writes closure
# ---------------------------------------------------------------------------


def test_execution_unit_summary_parent_skips_non_exec_subshell_and_tracks_replaces_and_writes() -> None:
    events = [
        _ev(TraceEventKind.CMD_START, 10, 100, ppid=1),
        _ev(
            TraceEventKind.EXEC,
            20,
            100,
            ppid=1,
            path="/bin/sh",
            cwd="/ws",
            extra={"unit_seq": 1, "argv": ["/bin/sh", "-c", "build && (pf run --check -- ./verify.py)"]},
        ),
        # Unit 1 spawns build (pid 101) writing tmp/build.o and renaming build/app.tmp -> bin/app.so
        _ev(
            TraceEventKind.EXEC,
            30,
            101,
            ppid=100,
            path="/usr/bin/python3",
            cwd="/ws",
            extra={"unit_seq": 2, "argv": ["python3", "build.py"]},
        ),
        _ev(TraceEventKind.OPEN, 35, 101, ppid=100, path="/ws/db/probe.sqlite", mode=AccessMode.READ_WRITE),
        _ev(TraceEventKind.OPEN, 40, 101, ppid=100, path="/ws/tmp/build.o", mode=AccessMode.TRUNCATE),
        _ev(TraceEventKind.RENAME, 45, 101, ppid=100, path="/ws/tmp/build.o", dst_path="/ws/bin/app.so"),
        # Forked non-exec helper of build.py writes a child artifact too (descendant write union)
        _ev(TraceEventKind.OPEN, 50, 102, ppid=101, path="/ws/out/helper.txt", mode=AccessMode.WRITE),
        _ev(TraceEventKind.PROC_EXIT, 55, 102, ppid=101, exit_code=0),
        _ev(TraceEventKind.PROC_EXIT, 60, 101, ppid=100, exit_code=0),
        # Non-exec subshell (pid 103, ppid 100) touches /dev/null then forks pid 104 for `pf run --check`
        _ev(TraceEventKind.OPEN, 70, 103, ppid=100, path="/dev/null", mode=AccessMode.READ_WRITE),
        _ev(
            TraceEventKind.EXEC,
            80,
            104,
            ppid=103,
            path="/e2e_workspace/bin/pf",
            cwd="/ws",
            extra={"unit_seq": 3, "argv": ["pf", "run", "--check", "--", "./verify.py"]},
        ),
        # In-place execvp -> shebang ./verify.py -> /usr/bin/env -> /usr/bin/python3
        _ev(
            TraceEventKind.EXEC,
            90,
            104,
            ppid=103,
            path="/ws/verify.py",
            cwd="/ws",
            extra={"unit_seq": 4, "argv": ["./verify.py"]},
        ),
        _ev(
            TraceEventKind.EXEC,
            95,
            104,
            ppid=103,
            path="/usr/bin/env",
            cwd="/ws",
            extra={"unit_seq": 5, "argv": ["/usr/bin/env", "python3", "./verify.py"]},
        ),
        _ev(
            TraceEventKind.EXEC,
            100,
            104,
            ppid=103,
            path="/usr/bin/python3",
            cwd="/ws",
            extra={"unit_seq": 6, "argv": ["python3", "./verify.py"]},
        ),
        _ev(TraceEventKind.OPEN, 110, 104, ppid=103, path="/ws/tmp/verify.log", mode=AccessMode.TRUNCATE),
        _ev(TraceEventKind.PROC_EXIT, 120, 104, ppid=103, exit_code=0),
        _ev(TraceEventKind.PROC_EXIT, 130, 103, ppid=100, exit_code=0),
        _ev(TraceEventKind.PROC_EXIT, 140, 100, ppid=1, exit_code=0),
    ]

    obs = summarize_trace(events, workspace_root="/ws")
    units = obs.exec_units
    assert len(units) == 6

    u_sh, u_build, u_pf, u_shebang, u_env, u_py = units
    assert u_sh.parent_unit_id is None
    assert u_sh.replaces_unit_id is None

    assert u_build.parent_unit_id == u_sh.unit_id
    assert u_build.replaces_unit_id is None
    assert u_build.written_paths == ("bin/app.so", "db/probe.sqlite", "out/helper.txt", "tmp/build.o")
    assert u_build.explicit_written_paths == ("bin/app.so", "out/helper.txt", "tmp/build.o")

    # Non-exec subshell pid 103 was skipped so parent_unit_id points straight to enclosing `/bin/sh`!
    assert u_pf.parent_unit_id == u_sh.unit_id
    assert u_pf.is_terminal is False
    assert u_pf.replaces_unit_id is None

    assert u_shebang.parent_unit_id == u_sh.unit_id
    assert u_shebang.replaces_unit_id == u_pf.unit_id
    assert u_shebang.is_terminal is False

    assert u_env.parent_unit_id == u_sh.unit_id
    assert u_env.replaces_unit_id == u_shebang.unit_id
    assert u_env.is_terminal is False

    assert u_py.parent_unit_id == u_sh.unit_id
    assert u_py.replaces_unit_id == u_env.unit_id
    assert u_py.is_terminal is True
    assert u_py.written_paths == ("tmp/verify.log",)
    assert u_py.explicit_written_paths == ("tmp/verify.log",)

    # Root shell unions descendant writes too; serializes cleanly in to_dict().
    assert "bin/app.so" in u_sh.written_paths
    assert "tmp/verify.log" in u_sh.written_paths
    d = u_py.to_dict()
    assert d["parent_unit_id"] == u_sh.unit_id
    assert d["replaces_unit_id"] == u_env.unit_id
    assert d["written_paths"] == ["tmp/verify.log"]
    assert d["explicit_written_paths"] == ["tmp/verify.log"]


def test_execution_unit_summary_excludes_dev_null_without_workspace_root() -> None:
    events = [
        _ev(TraceEventKind.EXEC, 10, 10, ppid=1, path="/usr/bin/python3", extra={"argv": ["python3", "a.py"]}),
        _ev(TraceEventKind.OPEN, 20, 10, ppid=1, path="/dev/null", mode=AccessMode.WRITE),
        _ev(TraceEventKind.OPEN, 25, 10, ppid=1, path="/ws/out.txt", mode=AccessMode.TRUNCATE),
        _ev(TraceEventKind.PROC_EXIT, 30, 10, ppid=1, exit_code=0),
    ]
    obs = summarize_trace(events)
    assert obs.exec_units[0].written_paths == ("/ws/out.txt",)
    assert obs.exec_units[0].explicit_written_paths == ("/ws/out.txt",)


# ---------------------------------------------------------------------------
# 2. extract_explicit_check_unit_ids
# ---------------------------------------------------------------------------


def test_extract_explicit_check_unit_ids_variants_and_isolation() -> None:
    units = (
        # Compound shell root
        ExecutionUnitSummary(unit_id=1, exec_path="/bin/sh", argv=("/bin/sh", "-c", "..."), parent_unit_id=None),
        # Unrelated sibling build command
        ExecutionUnitSummary(
            unit_id=2,
            exec_path="/usr/bin/python3",
            argv=("python3", "build.py"),
            parent_unit_id=1,
        ),
        # 1) In-place execvp replacement chain: pf --cwd sub --json run --check -- ./verify.py -> env -> python3
        ExecutionUnitSummary(
            unit_id=3,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "--cwd", "sub", "--json", "run", "--check", "--", "./verify.py"),
            parent_unit_id=1,
            is_terminal=False,
        ),
        ExecutionUnitSummary(
            unit_id=4,
            exec_path="/usr/bin/env",
            argv=("env", "python3", "./verify.py"),
            parent_unit_id=1,
            replaces_unit_id=3,
            is_terminal=False,
        ),
        ExecutionUnitSummary(
            unit_id=5,
            exec_path="/usr/bin/python3",
            argv=("python3", "./verify.py"),
            parent_unit_id=1,
            replaces_unit_id=4,
            is_terminal=True,
        ),
        # 2) `--timeout` fork + shebang replacement
        ExecutionUnitSummary(
            unit_id=6,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "run", "--check", "--timeout", "10", "--", "./timed.py"),
            parent_unit_id=1,
            is_terminal=True,
        ),
        ExecutionUnitSummary(
            unit_id=7,
            exec_path="/ws/timed.py",
            argv=("./timed.py",),
            parent_unit_id=6,
            is_terminal=False,
        ),
        ExecutionUnitSummary(
            unit_id=8,
            exec_path="/usr/bin/python3",
            argv=("python3", "./timed.py"),
            parent_unit_id=6,
            replaces_unit_id=7,
            is_terminal=True,
        ),
        # 3) Non-check / rejected pf invocations that MUST NOT match
        ExecutionUnitSummary(
            unit_id=9,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "run", "--", "python3", "other.py", "--check"),
            parent_unit_id=1,
            is_terminal=False,
        ),
        ExecutionUnitSummary(
            unit_id=10,
            exec_path="/usr/bin/python3",
            argv=("python3", "other.py", "--check"),
            parent_unit_id=1,
            replaces_unit_id=9,
            is_terminal=True,
        ),
        ExecutionUnitSummary(
            unit_id=11,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "run", "--check", "--at-base", "--", "python3", "base.py"),
            parent_unit_id=1,
            is_terminal=True,
        ),
        ExecutionUnitSummary(
            unit_id=12,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "run", "--check", "--at", "1", "--", "python3", "at1.py"),
            parent_unit_id=1,
            is_terminal=True,
        ),
        ExecutionUnitSummary(
            unit_id=13,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "run", "--check", "--help"),
            parent_unit_id=1,
            is_terminal=True,
        ),
        ExecutionUnitSummary(
            unit_id=14,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "status", "--check"),
            parent_unit_id=1,
            is_terminal=True,
        ),
        # 4) Unrelated sibling cleanup
        ExecutionUnitSummary(
            unit_id=15,
            exec_path="/usr/bin/python3",
            argv=("python3", "cleanup.py"),
            parent_unit_id=1,
            is_terminal=True,
        ),
    )

    assert extract_explicit_check_unit_ids(units) == frozenset({5, 8})
    assert extract_explicit_check_unit_ids(()) == frozenset()


# ---------------------------------------------------------------------------
# 3. 2-pass PluginRegistry.parse_test_activity (no double-counting)
# ---------------------------------------------------------------------------


def test_default_registry_places_standalone_script_last_and_is_fallback() -> None:
    parsers = default_test_parsers()
    assert isinstance(parsers[-1], StandaloneTestScriptPlugin)
    assert parsers[-1].name == "script"
    assert parsers[-1].is_fallback_parser is True
    assert all(not getattr(p, "is_fallback_parser", False) for p in parsers[:-1])


def test_two_pass_registry_prevents_double_counting_with_primary_and_children() -> None:
    reg = build_default_registry()
    policy = _DummyPolicy(test_paths={"tests/helper.py", "tests/w1_e2e.py"})

    # (a) `pf run --check -- pytest tests/test_a.py` -> ONLY pytest matches, never script fallback.
    units_a = (
        ExecutionUnitSummary(
            unit_id=1,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "run", "--check", "--", "pytest", "tests/test_a.py"),
            is_terminal=False,
        ),
        ExecutionUnitSummary(
            unit_id=2,
            exec_path="/usr/bin/pytest",
            argv=("pytest", "tests/test_a.py"),
            replaces_unit_id=1,
            exit_code=0,
            is_terminal=True,
            stdio_stdout="tests/test_a.py::test_one PASSED [100%]\n",
        ),
    )
    res_a = reg.parse_test_activity(
        TestParseContext(act_id="a1", cmd="pf run --check -- pytest tests/test_a.py", exec_units=units_a, has_stdio_capture=True)
    )
    assert res_a is not None
    assert res_a.framework == "pytest"
    assert [(c.framework, c.nodeid) for c in res_a.cases] == [("pytest", "tests/test_a.py::test_one")]

    # (b) `pf run --check --timeout 5 -- sh -c "pytest tests/test_a.py"` -> Pass 1 matches pytest child;
    #     Pass 2 skips sh parent via `_has_matched_descendant`.
    units_b = (
        ExecutionUnitSummary(
            unit_id=1,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "run", "--check", "--timeout", "5", "--", "sh", "-c", "pytest tests/test_a.py"),
            is_terminal=True,
        ),
        ExecutionUnitSummary(
            unit_id=2,
            exec_path="/bin/sh",
            argv=("sh", "-c", "pytest tests/test_a.py"),
            parent_unit_id=1,
            exit_code=0,
            is_terminal=True,
        ),
        ExecutionUnitSummary(
            unit_id=3,
            exec_path="/usr/bin/pytest",
            argv=("pytest", "tests/test_a.py"),
            parent_unit_id=2,
            exit_code=0,
            is_terminal=True,
            stdio_stdout="tests/test_a.py::test_two PASSED [100%]\n",
        ),
    )
    res_b = reg.parse_test_activity(
        TestParseContext(
            act_id="a2",
            cmd='pf run --check --timeout 5 -- sh -c "pytest tests/test_a.py"',
            exec_units=units_b,
            has_stdio_capture=True,
        )
    )
    assert res_b is not None
    assert [(c.framework, c.nodeid) for c in res_b.cases] == [("pytest", "tests/test_a.py::test_two")]

    # (c) `pytest` spawns a `[tests]` helper script -> Pass 2 skips child via `_has_matched_ancestor`.
    units_c = (
        ExecutionUnitSummary(
            unit_id=1,
            exec_path="/usr/bin/pytest",
            argv=("pytest", "tests/test_a.py"),
            exit_code=0,
            is_terminal=True,
            stdio_stdout="tests/test_a.py::test_three PASSED [100%]\n",
        ),
        ExecutionUnitSummary(
            unit_id=2,
            exec_path="/usr/bin/python3",
            argv=("python3", "tests/helper.py"),
            parent_unit_id=1,
            exit_code=0,
            is_terminal=True,
        ),
    )
    res_c = reg.parse_test_activity(
        TestParseContext(
            act_id="a3",
            cmd="pytest tests/test_a.py",
            exec_units=units_c,
            has_stdio_capture=True,
            extra={"policy": policy},
        )
    )
    assert res_c is not None
    assert [(c.framework, c.nodeid) for c in res_c.cases] == [("pytest", "tests/test_a.py::test_three")]

    # (d) `pf run --check -- ./run_all.sh` spawning child `[tests]` script -> child skipped via ancestor.
    units_d = (
        ExecutionUnitSummary(
            unit_id=1,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "run", "--check", "--", "./run_all.sh"),
            is_terminal=False,
        ),
        ExecutionUnitSummary(
            unit_id=2,
            exec_path="/ws/run_all.sh",
            argv=("./run_all.sh",),
            replaces_unit_id=1,
            exit_code=0,
            is_terminal=True,
        ),
        ExecutionUnitSummary(
            unit_id=3,
            exec_path="/usr/bin/python3",
            argv=("python3", "tests/helper.py"),
            parent_unit_id=2,
            exit_code=0,
            is_terminal=True,
        ),
    )
    res_d = reg.parse_test_activity(
        TestParseContext(
            act_id="a4",
            cmd="pf run --check -- ./run_all.sh",
            exec_units=units_d,
            has_stdio_capture=True,
            extra={"policy": policy, "workspace_root": "/ws"},
        )
    )
    assert res_d is not None
    assert [(c.framework, c.nodeid) for c in res_d.cases] == [("script", "run_all.sh")]

    # (e) Sibling compound command `pytest && python3 tests/w1_e2e.py` captures BOTH independently.
    units_e = (
        ExecutionUnitSummary(unit_id=1, exec_path="/bin/sh", argv=("sh", "-c", "..."), is_terminal=True),
        ExecutionUnitSummary(
            unit_id=2,
            exec_path="/usr/bin/pytest",
            argv=("pytest", "tests/test_a.py"),
            parent_unit_id=1,
            exit_code=0,
            is_terminal=True,
            stdio_stdout="tests/test_a.py::test_four PASSED [100%]\n",
        ),
        ExecutionUnitSummary(
            unit_id=3,
            exec_path="/usr/bin/python3",
            argv=("python3", "tests/w1_e2e.py"),
            parent_unit_id=1,
            exit_code=0,
            is_terminal=True,
        ),
    )
    res_e = reg.parse_test_activity(
        TestParseContext(
            act_id="a5",
            cmd="pytest tests/test_a.py && python3 tests/w1_e2e.py",
            exec_units=units_e,
            has_stdio_capture=True,
            extra={"policy": policy},
        )
    )
    assert res_e is not None
    assert [(c.framework, c.nodeid) for c in res_e.cases] == [
        ("pytest", "tests/test_a.py::test_four"),
        ("script", "tests/w1_e2e.py"),
    ]


def test_two_pass_registry_supports_custom_primary_matches_only_plugin() -> None:
    class _CustomPrimary(BaseTestParserPlugin):
        name = "custom_primary"

        def matches(self, ctx: TestParseContext) -> bool:
            return "custom_runner" in ctx.cmd

        def parse(self, ctx: TestParseContext) -> TestParseResult | None:
            return TestParseResult(
                framework=self.name,
                act_id=ctx.act_id,
                cases=(),
            )

    class _CustomPrimaryHit(BaseTestParserPlugin):
        name = "custom_hit"

        def matches(self, ctx: TestParseContext) -> bool:
            return "custom_runner" in ctx.cmd

        def parse(self, ctx: TestParseContext) -> TestParseResult | None:
            from pf_core.plugin_api import TestCaseOutcome

            return TestParseResult(
                framework=self.name,
                act_id=ctx.act_id,
                cases=(TestCaseOutcome(nodeid="custom::one", status=TestCaseStatus.PASS),),
            )

    reg = PluginRegistry(test_parsers=[_CustomPrimary(), _CustomPrimaryHit(), StandaloneTestScriptPlugin()])
    units = (
        ExecutionUnitSummary(unit_id=1, exec_path="/e2e_workspace/bin/pf", argv=("pf", "run", "--check", "--", "custom_runner"), is_terminal=False),
        ExecutionUnitSummary(unit_id=2, exec_path="/usr/bin/custom_runner", argv=("custom_runner",), replaces_unit_id=1, exit_code=0, is_terminal=True),
    )
    res = reg.parse_test_activity(
        TestParseContext(act_id="a1", cmd="pf run --check -- custom_runner", exec_units=units)
    )
    assert res is not None
    assert res.framework == "custom_hit"
    assert [c.nodeid for c in res.cases] == ["custom::one"]


def test_inflight_overlay_precomputed_explicit_check_ids_work_after_filtering_non_terminal() -> None:
    reg = build_default_registry()
    all_units = (
        ExecutionUnitSummary(
            unit_id=1,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "run", "--check", "--", "python3", "verify.py"),
            is_terminal=False,
        ),
        ExecutionUnitSummary(
            unit_id=2,
            exec_path="/usr/bin/python3",
            argv=("python3", "verify.py"),
            replaces_unit_id=1,
            exit_code=0,
            started_ns=1_000_000,
            ended_ns=5_000_000,
            is_terminal=True,
        ),
    )
    explicit_ids = extract_explicit_check_unit_ids(all_units)
    assert explicit_ids == frozenset({2})

    # Simulate Wave 2 filtering out non-terminal `u_pf` before calling `parse_test_activity`.
    filtered_units = (all_units[1],)
    res = reg.parse_test_activity(
        TestParseContext(
            act_id="overlay",
            cmd="pf run --check -- python3 verify.py",
            exec_units=filtered_units,
            extra={"explicit_check_unit_ids": explicit_ids},
        )
    )
    assert res is not None
    assert len(res.cases) == 1
    c = res.cases[0]
    assert c.framework == "script"
    assert c.nodeid == "verify.py"
    assert c.file_path == "verify.py"
    assert c.file_complete is True
    assert c.duration_ms == 4


# ---------------------------------------------------------------------------
# 4. StandaloneTestScriptPlugin contracts & redlines
# ---------------------------------------------------------------------------


def test_standalone_script_zero_heuristics_without_opt_in() -> None:
    reg = build_default_registry()
    for argv in (
        ("python3", "verify.py"),
        ("python3", "tests/test_custom.py"),
        ("python3", "run_sim.py", "--gait", "walk"),
        ("./scripts/check.sh",),
        ("./test_bin", "--strict"),
    ):
        unit = ExecutionUnitSummary(unit_id=1, exec_path="/ws/script", argv=argv, exit_code=0)
        res = reg.parse_test_activity(
            TestParseContext(
                act_id="z0",
                cmd=" ".join(argv),
                exec_units=(unit,),
                stdout="ALL PASSED\n",
                extra={"workspace_root": "/ws"},
            )
        )
        assert res is None, f"Heuristic match leaked for {argv}"


def test_standalone_script_strict_single_key_no_cli_args_redline_2() -> None:
    reg = build_default_registry()
    policy = _DummyPolicy(test_paths={"tests/w1_e2e.py"})

    # Two runs with different CLI args MUST produce the exact same canonical nodeid == script_rel.
    for extra_args in (["40", "40"], ["41", "40"]):
        u_policy = ExecutionUnitSummary(
            unit_id=10,
            exec_path="/usr/bin/python3",
            argv=("python3", "tests/w1_e2e.py", *extra_args),
            exit_code=0,
            started_ns=10_000_000,
            ended_ns=22_000_000,
        )
        res_p = reg.parse_test_activity(
            TestParseContext(
                act_id=f"p_{extra_args[0]}",
                cmd=f"python3 tests/w1_e2e.py {' '.join(extra_args)}",
                exec_units=(u_policy,),
                extra={"policy": policy},
            )
        )
        assert res_p is not None
        assert len(res_p.cases) == 1
        case_p = res_p.cases[0]
        assert case_p.framework == "script"
        assert case_p.nodeid == "tests/w1_e2e.py"
        assert case_p.file_path == "tests/w1_e2e.py"
        assert case_p.file_complete is True
        assert case_p.duration_ms == 12

        # Same exact canonical single-key guarantee under `pf run --check` too!
        u_pf = ExecutionUnitSummary(
            unit_id=1,
            exec_path="/e2e_workspace/bin/pf",
            argv=("pf", "run", "--check", "--", "python3", "tests/w1_e2e.py", *extra_args),
            is_terminal=False,
        )
        u_cmd = ExecutionUnitSummary(
            unit_id=2,
            exec_path="/usr/bin/python3",
            argv=("python3", "tests/w1_e2e.py", *extra_args),
            replaces_unit_id=1,
            exit_code=0,
        )
        res_c = reg.parse_test_activity(
            TestParseContext(
                act_id=f"c_{extra_args[0]}",
                cmd=f"pf run --check -- python3 tests/w1_e2e.py {' '.join(extra_args)}",
                exec_units=(u_pf, u_cmd),
            )
        )
        assert res_c is not None
        assert [(c.framework, c.nodeid, c.file_path, c.file_complete) for c in res_c.cases] == [
            ("script", "tests/w1_e2e.py", "tests/w1_e2e.py", True)
        ]

    # When both invocations occur in the same command, `parse_test_activity` overwrites the single key.
    u_first = ExecutionUnitSummary(
        unit_id=1,
        exec_path="/usr/bin/python3",
        argv=("python3", "tests/w1_e2e.py", "40", "40"),
        exit_code=1,
        stdio_stderr="AssertionError: 40 failed\n",
    )
    u_second = ExecutionUnitSummary(
        unit_id=2,
        exec_path="/usr/bin/python3",
        argv=("python3", "tests/w1_e2e.py", "41", "40"),
        exit_code=0,
    )
    res_folded = reg.parse_test_activity(
        TestParseContext(
            act_id="folded",
            cmd="python3 tests/w1_e2e.py 40 40 && python3 tests/w1_e2e.py 41 40",
            exec_units=(u_first, u_second),
            has_stdio_capture=True,
            extra={"is_policy_test_path": lambda p: p == "tests/w1_e2e.py"},
        )
    )
    assert res_folded is not None
    assert len(res_folded.cases) == 1
    assert res_folded.cases[0].nodeid == "tests/w1_e2e.py"
    assert res_folded.cases[0].status == TestCaseStatus.PASS


def test_standalone_script_refuses_derived_deliverables_and_build_units() -> None:
    reg = build_default_registry()
    policy = _DummyPolicy(
        test_paths={"archive-clone", "build.py", "tests/verify.py"},
        derived_paths={"archive-clone", "lib/core.so", "out/report.sqlite"},
    )

    # 1. Refuses executing a `[derived]` deliverable directly even with `--check` or `[tests]`.
    u_pf_bin = ExecutionUnitSummary(
        unit_id=1,
        exec_path="/e2e_workspace/bin/pf",
        argv=("pf", "run", "--check", "--", "./archive-clone", "--help"),
        is_terminal=False,
    )
    u_bin = ExecutionUnitSummary(
        unit_id=2,
        exec_path="/ws/archive-clone",
        argv=("./archive-clone", "--help"),
        replaces_unit_id=1,
        exit_code=0,
    )
    assert (
        reg.parse_test_activity(
            TestParseContext(
                act_id="d1",
                cmd="pf run --check -- ./archive-clone --help",
                exec_units=(u_pf_bin, u_bin),
                extra={"policy": policy, "workspace_root": "/ws"},
            )
        )
        is None
    )

    # 2. Refuses build unit writing a `[derived]` artifact:
    #    (a) explicit WRITE/TRUNCATE/RENAME (`explicit_written_paths`), even without `ctx.write_paths`
    #    (b) in-place O_RDWR derived write alongside an unrelated O_WRONLY log (`written_paths` + `ctx.write_paths`)
    #    (c) O_RDWR-only derived write confirmed in `ctx.write_paths`
    for unit_kwargs, ctx_writes in (
        ({"explicit_written_paths": ("lib/core.so",), "written_paths": ("lib/core.so",)}, ()),
        (
            {
                "explicit_written_paths": ("tmp/build.log",),
                "written_paths": ("archive-clone", "tmp/build.log"),
            },
            ("archive-clone", "tmp/build.log"),
        ),
        ({"written_paths": ("archive-clone",)}, ("archive-clone",)),
    ):
        u_build = ExecutionUnitSummary(
            unit_id=3,
            exec_path="/usr/bin/python3",
            argv=("python3", "build.py"),
            exit_code=0,
            **unit_kwargs,
        )
        assert (
            reg.parse_test_activity(
                TestParseContext(
                    act_id="d2",
                    cmd="python3 build.py",
                    write_paths=ctx_writes,
                    exec_units=(u_build,),
                    extra={"policy": policy, "explicit_check": True},
                )
            )
            is None
        )

    # 3. Allows a test script reading `archive-clone` (not writing it), and preserves read-only
    #    O_RDWR probes to `[derived]` files (`ctx.write_paths` omits unchanged probes), both with
    #    and without unrelated `explicit_written_paths`.
    for unit_kwargs, ctx_writes in (
        (
            {
                "written_paths": ("out/report.sqlite", "tmp/test.log"),
                "explicit_written_paths": ("tmp/test.log",),
            },
            ("tmp/test.log",),
        ),
        (
            {
                "written_paths": ("out/report.sqlite",),
                "explicit_written_paths": (),
            },
            (),
        ),
    ):
        u_verify = ExecutionUnitSummary(
            unit_id=4,
            exec_path="/usr/bin/python3",
            argv=("python3", "tests/verify.py"),
            exit_code=0,
            causal_read_paths=("archive-clone", "tests/verify.py"),
            **unit_kwargs,
        )
        res_ok = reg.parse_test_activity(
            TestParseContext(
                act_id="d3",
                cmd="python3 tests/verify.py",
                write_paths=ctx_writes,
                exec_units=(u_verify,),
                extra={"is_policy_test_path": policy.is_test_script, "is_derived_path": policy.is_derived},
            )
        )
        assert res_ok is not None
        assert [(c.nodeid, c.status) for c in res_ok.cases] == [("tests/verify.py", TestCaseStatus.PASS)]


@pytest.mark.parametrize(
    ("exec_path", "argv", "cwd", "expected_script"),
    [
        ("/usr/bin/python3", ("python3", "-u", "-B", "-W", "ignore", "tests/w1_e2e.py", "40"), ".", "tests/w1_e2e.py"),
        ("/usr/bin/pypy3", ("pypy3", "-O", "verify.py"), "tests", "tests/verify.py"),
        ("/bin/sh", ("sh", "-e", "-o", "pipefail", "scripts/check.sh"), ".", "scripts/check.sh"),
        ("/bin/bash", ("bash", "-euo", "pipefail", "../tests/check.sh", "--fast"), "src", "tests/check.sh"),
        ("/bin/dash", ("dash", "scripts/smoke.sh"), ".", "scripts/smoke.sh"),
        ("/bin/zsh", ("zsh", "scripts/z.sh"), ".", "scripts/z.sh"),
        ("/usr/local/bin/node", ("node", "-r", "./preload.js", "scripts/verify.mjs", "arg1"), ".", "scripts/verify.mjs"),
        ("/usr/bin/deno", ("deno", "run", "--allow-read", "--config", "deno.json", "tests/check.ts"), ".", "tests/check.ts"),
        ("/usr/bin/bun", ("bun", "run", "tests/check_bun.ts"), ".", "tests/check_bun.ts"),
        ("/usr/bin/ruby", ("ruby", "-I", "lib", "tests/check.rb"), ".", "tests/check.rb"),
        ("/usr/bin/perl", ("perl", "-I", "lib", "tests/check.pl"), ".", "tests/check.pl"),
        ("/usr/bin/Rscript", ("Rscript", "--vanilla", "tests/check.R"), ".", "tests/check.R"),
        ("/usr/bin/julia", ("julia", "--project=.", "-O", "2", "tests/check.jl"), ".", "tests/check.jl"),
        ("/usr/bin/lua5.4", ("lua5.4", "-l", "helper", "tests/check.lua"), ".", "tests/check.lua"),
        ("/usr/bin/php", ("php", "-d", "display_errors=1", "-f", "tests/check.php"), ".", "tests/check.php"),
        ("/ws/tests/check_bin", ("./tests/check_bin", "--strict"), ".", "tests/check_bin"),
        ("/usr/bin/python3", ("python3", "/ws/tests/abs_check.py"), "/tmp", "tests/abs_check.py"),
    ],
)
def test_standalone_script_interpreter_and_cwd_resolution(
    exec_path: str,
    argv: tuple[str, ...],
    cwd: str,
    expected_script: str,
) -> None:
    plugin = StandaloneTestScriptPlugin()
    unit = ExecutionUnitSummary(unit_id=1, exec_path=exec_path, argv=argv, cwd=cwd, exit_code=0)
    ctx = TestParseContext(
        act_id="i1",
        cmd=" ".join(argv),
        cwd=cwd,
        exec_units=(unit,),
        extra={
            "workspace_root": "/ws",
            "is_policy_test_path": lambda p: p == expected_script,
        },
    )
    res = plugin.parse_unit(unit, ctx)
    assert res is not None, f"Expected match for {argv}"
    assert len(res.cases) == 1
    assert res.cases[0].nodeid == expected_script
    assert res.cases[0].file_path == expected_script
    assert res.cases[0].file_complete is True


def test_standalone_script_ignores_inline_eval_info_flags_and_outside_paths() -> None:
    plugin = StandaloneTestScriptPlugin()
    allow_all = lambda _p: True  # noqa: E731

    # Inline / module / stdin / info flags / outside workspace must NEVER match policy `[tests]`.
    rejected = [
        ("/usr/bin/python3", ("python3", "-c", "print('tests/fake.py')"), "."),
        ("/usr/bin/python3", ("python3", "-m", "tests.w1_e2e"), "."),
        ("/bin/sh", ("sh", "-c", "python3 tests/w1_e2e.py"), "."),
        ("/bin/bash", ("bash", "-s"), "."),
        ("/usr/local/bin/node", ("node", "-e", "require('./tests/check.js')"), "."),
        ("/usr/bin/ruby", ("ruby", "-e", "puts 1"), "."),
        ("/usr/bin/perl", ("perl", "-pe", "s/a/b/"), "."),
        ("/usr/bin/php", ("php", "-r", "echo 1;"), "."),
        ("/usr/bin/python3", ("python3", "tests/w1_e2e.py", "--help"), "."),
        ("/usr/bin/python3", ("python3", "tests/w1_e2e.py", "-h"), "."),
        ("/usr/bin/python3", ("python3", "tests/w1_e2e.py", "--version"), "."),
        ("/usr/bin/python3", ("python3", "tests/w1_e2e.py", "-V"), "."),
        ("/usr/bin/python3", ("python3", "../../outside.py"), "sub"),
        ("/usr/bin/python3", ("python3", "verify.py"), "/tmp"),
        ("/usr/bin/python3", ("python3", "/tmp/outside.py"), "."),
        ("/usr/bin/make", ("make", "check"), "."),
    ]
    for exec_path, argv, cwd in rejected:
        unit = ExecutionUnitSummary(unit_id=1, exec_path=exec_path, argv=argv, cwd=cwd, exit_code=0)
        ctx = TestParseContext(
            act_id="rej",
            cmd=" ".join(argv),
            cwd=cwd,
            exec_units=(unit,),
            extra={"workspace_root": "/ws", "is_policy_test_path": allow_all},
        )
        assert not plugin.match_unit_in_context(unit, ctx), f"Should reject {argv} in cwd={cwd}"
        assert plugin.parse_unit(unit, ctx) is None


def test_standalone_script_outcomes_failure_messages_and_non_script_check_fallback() -> None:
    reg = build_default_registry()

    # 1. Failing script extracts last ANSI-stripped diagnostic line from stderr (preferring stderr over stdout)
    u_fail_stderr = ExecutionUnitSummary(
        unit_id=2,
        exec_path="/usr/bin/python3",
        argv=("python3", "verify.py"),
        replaces_unit_id=1,
        exit_code=1,
        started_ns=5_000_000,
        ended_ns=25_000_000,
        stdio_stdout="step 1 ok\n",
        stdio_stderr="Traceback:\n\x1b[31mAssertionError: expected 42, got 41\x1b[0m\n---\n",
    )
    u_pf1 = ExecutionUnitSummary(
        unit_id=1,
        exec_path="/e2e_workspace/bin/pf",
        argv=("pf", "run", "--check", "--", "python3", "verify.py"),
        is_terminal=False,
    )
    res_f1 = reg.parse_test_activity(
        TestParseContext(
            act_id="f1",
            cmd="pf run --check -- python3 verify.py",
            exec_units=(u_pf1, u_fail_stderr),
            has_stdio_capture=True,
        )
    )
    assert res_f1 is not None
    c1 = res_f1.cases[0]
    assert c1.status == TestCaseStatus.FAIL
    assert c1.duration_ms == 20
    assert c1.message_head == "AssertionError: expected 42, got 41"

    # 2. Failing script falls back to stdout, then `exit={rc}` when stdio empty (including signal kill)
    u_fail_stdout = ExecutionUnitSummary(
        unit_id=2,
        exec_path="/bin/sh",
        argv=("sh", "check.sh"),
        replaces_unit_id=1,
        exit_code=2,
        stdio_stdout="initializing\nFAIL: checksum mismatch\n",
    )
    u_pf2 = ExecutionUnitSummary(
        unit_id=1,
        exec_path="/e2e_workspace/bin/pf",
        argv=("pf", "run", "--check", "--", "sh", "check.sh"),
        is_terminal=False,
    )
    res_f2 = reg.parse_test_activity(
        TestParseContext(act_id="f2", cmd="pf run --check -- sh check.sh", exec_units=(u_pf2, u_fail_stdout), has_stdio_capture=True)
    )
    assert res_f2 is not None
    assert res_f2.cases[0].message_head == "FAIL: checksum mismatch"

    u_sig = ExecutionUnitSummary(
        unit_id=2,
        exec_path="/usr/bin/python3",
        argv=("python3", "verify.py"),
        replaces_unit_id=1,
        exit_code=None,
        signal=9,
    )
    res_sig = reg.parse_test_activity(
        TestParseContext(act_id="f3", cmd="pf run --check -- python3 verify.py", exec_units=(u_pf1, u_sig), has_stdio_capture=True)
    )
    assert res_sig is not None
    assert res_sig.cases[0].status == TestCaseStatus.FAIL
    assert res_sig.cases[0].message_head == "exit=137"

    # 3. `rc is None` (unfinished/missing exit code) skips emitting any outcome
    u_running = ExecutionUnitSummary(
        unit_id=2,
        exec_path="/usr/bin/python3",
        argv=("python3", "verify.py"),
        replaces_unit_id=1,
        exit_code=None,
        signal=None,
    )
    assert (
        reg.parse_test_activity(
            TestParseContext(act_id="r0", cmd="pf run --check -- python3 verify.py", exec_units=(u_pf1, u_running))
        )
        is None
    )

    # 4. Non-script command under `--check` (`make check` or long inline python `-c`) falls back to `compact_cmd`
    u_pf_make = ExecutionUnitSummary(
        unit_id=1,
        exec_path="/e2e_workspace/bin/pf",
        argv=("pf", "run", "--check", "--", "make", "check"),
        is_terminal=False,
    )
    u_make = ExecutionUnitSummary(
        unit_id=2,
        exec_path="/usr/bin/make",
        argv=("make", "check"),
        replaces_unit_id=1,
        exit_code=0,
    )
    res_make = reg.parse_test_activity(
        TestParseContext(
            act_id="m1",
            cmd="pf run --check -- make check",
            exec_units=(u_pf_make, u_make),
            extra={"workspace_root": "/ws"},
        )
    )
    assert res_make is not None
    cm = res_make.cases[0]
    assert cm.framework == "script"
    assert cm.nodeid == "make check"
    assert cm.file_path is None
    assert cm.file_complete is False

    long_code = "assert " + ("1 + " * 50) + "0 > 0"
    u_pf_inline = ExecutionUnitSummary(
        unit_id=1,
        exec_path="/e2e_workspace/bin/pf",
        argv=("pf", "run", "--check", "--", "python3", "-c", long_code),
        is_terminal=False,
    )
    u_inline = ExecutionUnitSummary(
        unit_id=2,
        exec_path="/usr/bin/python3",
        argv=("python3", "-c", long_code),
        replaces_unit_id=1,
        exit_code=0,
    )
    res_long = reg.parse_test_activity(
        TestParseContext(act_id="m2", cmd="pf run --check -- python3 -c ...", exec_units=(u_pf_inline, u_inline))
    )
    assert res_long is not None
    cl = res_long.cases[0]
    assert len(cl.nodeid) == 120
    assert cl.nodeid.endswith("...")
    assert cl.file_path is None
    assert cl.file_complete is False


def test_standalone_script_host_fallback_without_exec_units() -> None:
    reg = build_default_registry()
    res = reg.parse_test_activity(
        TestParseContext(
            act_id="host1",
            cmd="python3 verify.py --fast",
            cwd=".",
            exit_code=0,
            extra={"explicit_check": True},
        )
    )
    assert res is not None
    assert [(c.framework, c.nodeid, c.file_path, c.file_complete) for c in res.cases] == [
        ("script", "verify.py", "verify.py", True)
    ]


def test_real_pf_trace_shebang_subshell_writes_and_standalone_script_end_to_end(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    native_dir = repo_root / "native"
    trace_bin = native_dir / "build" / "pf-trace"
    if not trace_bin.is_file():
        if shutil.which("gcc") is None:
            pytest.skip("pf-trace binary and gcc unavailable")
        mk = subprocess.run(["make", "-C", str(native_dir), "all"], capture_output=True, text=True, check=False)
        assert mk.returncode == 0, mk.stderr
    assert trace_bin.is_file()

    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    (ws / "probe.db").write_bytes(b"sqlite-probe")
    (ws / "build.py").write_text(
        "open('out.so', 'wb').write(b'ELF')\n",
        encoding="utf-8",
    )
    script = ws / "sub" / "w1_e2e.py"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "fd = os.open('../probe.db', os.O_RDWR)\n"
        "os.read(fd, 16)\n"
        "os.close(fd)\n"
        "open('tmp.txt', 'w').write('ok\\n')\n"
        "os.replace('tmp.txt', 'final.txt')\n"
        "print('ARG=' + ','.join(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    script.chmod(0o755)

    cmd = "python3 build.py && (cd sub && ./w1_e2e.py 40 40) && true"
    obs_res = run_observed_command(
        ["/bin/sh", "-c", cmd],
        host_trace_path=tmp_path / "trace.jsonl",
        trace_bin=trace_bin,
        cwd=ws,
        workspace_root=ws,
        budget=TimeoutBudget(command_timeout_sec=15.0),
    )
    assert obs_res.returncode == 0, obs_res.stderr.decode("utf-8", "replace")
    units = obs_res.observation.exec_units

    sh_u = next(u for u in units if u.exec_path == "/bin/sh")
    build_u = next(u for u in units if u.is_terminal and "build.py" in u.argv)
    assert build_u.parent_unit_id == sh_u.unit_id
    assert build_u.explicit_written_paths == ("out.so",)
    assert build_u.written_paths == ("out.so",)

    # `(cd sub && ./w1_e2e.py 40 40) && true` forks a non-exec subshell, and `./w1_e2e.py`
    # triggers `#!/usr/bin/env python3` -> python3 replacement chain.
    py_u = next(
        u
        for u in units
        if u.is_terminal and "./w1_e2e.py" in u.argv and "sh" not in u.exec_path.rsplit("/", 1)[-1]
    )
    assert py_u.parent_unit_id == sh_u.unit_id
    assert py_u.replaces_unit_id is not None
    assert py_u.cwd == "sub"
    assert "probe.db" in py_u.written_paths
    assert "probe.db" not in py_u.explicit_written_paths
    assert "sub/final.txt" in py_u.explicit_written_paths

    policy = _DummyPolicy(test_paths={"build.py", "sub/w1_e2e.py"}, derived_paths={"out.so"})
    reg = build_default_registry()
    parsed = reg.parse_test_activity(
        TestParseContext(
            act_id="real1",
            cmd=cmd,
            cwd=".",
            exit_code=obs_res.returncode,
            exec_units=units,
            has_stdio_capture=obs_res.observation.has_stdio_capture,
            extra={"policy": policy, "workspace_root": ws},
        )
    )
    assert parsed is not None
    assert [(c.framework, c.nodeid, c.file_path, c.file_complete, c.status) for c in parsed.cases] == [
        ("script", "sub/w1_e2e.py", "sub/w1_e2e.py", True, TestCaseStatus.PASS)
    ]

