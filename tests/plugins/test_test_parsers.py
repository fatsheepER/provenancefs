"""Unit tests for all test-framework parser plugins, read-path resolvers, and fallback rules."""

from __future__ import annotations

import json

from pf_core.plugin_api import (
    BaseTestParserPlugin,
    PluginRegistry,
    TestCaseStatus,
    TestParseContext,
    TestParseResult,
)
from pf_plugins import build_default_registry
from pf_plugins.test_parsers import (
    CargoTestParserPlugin,
    GoTestParserPlugin,
    JestParserPlugin,
    PytestParserPlugin,
    UnittestParserPlugin,
    VitestParserPlugin,
    resolve_python_artifact_reads,
)


def test_python_artifact_read_resolution_pyc_and_cython_so() -> None:
    known = {
        "pkg/wal.py",
        "pkg/sub/engine.py",
        "pkg/_fast.pyx",
        "pkg/_template.pyx.tp",
        "top.py",
    }
    observed = [
        "pkg/__pycache__/wal.cpython-313.pyc",
        "pkg/__pycache__/wal.cpython-313-pytest-9.2.0.pyc",
        "pkg/sub/__pycache__/engine.cpython-312.opt-1.pyc",
        "top.pyc",
        "pkg/_fast.cpython-313-x86_64-linux-gnu.so",
        "build/cp313/pkg/_template.cpython-313-x86_64-linux-gnu.so",
        "build/lib.linux-x86_64-3.13/pkg/_fast.so",
        "pkg/__pycache__/unknown_missing.cpython-313.pyc",
        "pkg/non_cython.so",
    ]
    resolved = resolve_python_artifact_reads(observed, known)
    assert resolved["pkg/__pycache__/wal.cpython-313.pyc"] == ("pkg/wal.py",)
    assert resolved["pkg/__pycache__/wal.cpython-313-pytest-9.2.0.pyc"] == ("pkg/wal.py",)
    assert resolved["pkg/sub/__pycache__/engine.cpython-312.opt-1.pyc"] == ("pkg/sub/engine.py",)
    assert resolved["top.pyc"] == ("top.py",)
    assert resolved["pkg/_fast.cpython-313-x86_64-linux-gnu.so"] == ("pkg/_fast.pyx",)
    assert resolved["build/cp313/pkg/_template.cpython-313-x86_64-linux-gnu.so"] == ("pkg/_template.pyx.tp",)
    assert resolved["build/lib.linux-x86_64-3.13/pkg/_fast.so"] == ("pkg/_fast.pyx",)
    assert "pkg/__pycache__/unknown_missing.cpython-313.pyc" not in resolved
    assert "pkg/non_cython.so" not in resolved


def test_pytest_parser_verbose_summary_errors_ctrf_and_info_exclusion() -> None:
    plugin = PytestParserPlugin()

    # Info-only commands must NOT match.
    for info_cmd in ("pytest --collect-only", "python3 -m pytest --co", "pytest --help", "python3 verify.py"):
        assert not plugin.matches(TestParseContext(act_id="a0", cmd=info_cmd))

    stdout = """\
\x1b[1m============================= test session starts ==============================\x1b[0m
collected 5 items

tests/test_outputs.py::test_wal_ordering \x1b[32mPASSED\x1b[0m [ 20%]
tests/test_outputs.py::test_crash_replay \x1b[31mFAILED\x1b[0m [ 40%]
tests/test_outputs.py::test_optional_fsync \x1b[33mSKIPPED\x1b[0m (requires hardware barrier) [ 60%]
tests/test_outputs.py::test_known_bug XFAIL [ 80%]
tests/test_outputs.py::test_fixed_bug XPASS [100%]

=================================== FAILURES ===================================
______________________________ test_crash_replay _______________________________
    def test_crash_replay():
>       assert replay() == [1, 2, 3]
E       AssertionError: assert [1, 3, 2] == [1, 2, 3]
=========================== short test summary info ============================
PASSED tests/test_outputs.py::test_wal_ordering
FAILED tests/test_outputs.py::test_crash_replay - AssertionError: assert [1, 3, 2] == [1, 2, 3]
"""
    ctx = TestParseContext(
        act_id="a1",
        cmd="python3 -I -m pytest -v -rA tests/test_outputs.py",
        exit_code=1,
        stdout=stdout,
    )
    assert plugin.matches(ctx)
    res = plugin.parse(ctx)
    assert res is not None
    assert res.framework == "pytest"
    assert res.act_id == "a1"
    by_id = {c.nodeid: c for c in res.cases}
    assert by_id["tests/test_outputs.py::test_wal_ordering"].status == TestCaseStatus.PASS
    assert by_id["tests/test_outputs.py::test_wal_ordering"].file_path == "tests/test_outputs.py"
    assert by_id["tests/test_outputs.py::test_crash_replay"].status == TestCaseStatus.FAIL
    assert "AssertionError" in (by_id["tests/test_outputs.py::test_crash_replay"].message_head or "")
    assert by_id["tests/test_outputs.py::test_optional_fsync"].status == TestCaseStatus.SKIP
    assert by_id["tests/test_outputs.py::test_known_bug"].status == TestCaseStatus.XFAIL
    assert by_id["tests/test_outputs.py::test_fixed_bug"].status == TestCaseStatus.XPASS

    # Collection error parsing.
    col_ctx = TestParseContext(
        act_id="a2",
        cmd="uv run pytest tests/test_broken.py",
        exit_code=2,
        stdout="ERROR collecting tests/test_broken.py\nSyntaxError: invalid syntax\n",
    )
    col_res = plugin.parse(col_ctx)
    assert col_res is not None
    assert col_res.cases[0].nodeid == "tests/test_broken.py"
    assert col_res.cases[0].status == TestCaseStatus.ERROR

    # Optional CTRF sideband JSON in ctx.extra.
    ctrf = json.dumps(
        {
            "results": {
                "tests": [
                    {"name": "tests/test_gates.py::test_determinism", "status": "passed", "duration": 15},
                    {"name": "tests/test_gates.py::test_perf", "status": "failed", "message": "too slow"},
                ]
            }
        }
    )
    ctrf_res = plugin.parse(
        TestParseContext(act_id="a3", cmd="pytest --ctrf out.json", extra={"ctrf_json": ctrf})
    )
    assert ctrf_res is not None
    assert ctrf_res.passed_count == 1
    assert ctrf_res.failed_count == 1


def test_unittest_parser_verbose_docstring_and_failure_blocks() -> None:
    plugin = UnittestParserPlugin()
    stderr = """\
test_append (tests.test_wal.TestWal.test_append) ... ok
test_doc (tests.test_wal.TestWal.test_doc)
Check recovery docstring ... ok
test_corrupt (tests.test_wal.TestWal.test_corrupt) ... FAIL
test_skip (tests.test_wal.TestWal.test_skip) ... skipped 'linux only'
test_xfail (tests.test_wal.TestWal.test_xfail) ... expected failure

======================================================================
FAIL: test_corrupt (tests.test_wal.TestWal.test_corrupt)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "tests/test_wal.py", line 22, in test_corrupt
    self.assertEqual(1, 2)
AssertionError: 1 != 2

----------------------------------------------------------------------
Ran 5 tests in 0.004s
"""
    ctx = TestParseContext(
        act_id="a4",
        cmd="python3 -m unittest -v tests/test_wal.py",
        exit_code=1,
        stderr=stderr,
        read_paths=("tests/test_wal.py",),
    )
    assert plugin.matches(ctx)
    res = plugin.parse(ctx)
    assert res is not None
    assert res.framework == "unittest"
    by_id = {c.nodeid: c for c in res.cases}
    assert by_id["tests.test_wal.TestWal::test_append"].status == TestCaseStatus.PASS
    assert by_id["tests.test_wal.TestWal::test_append"].file_path == "tests/test_wal.py"
    assert by_id["tests.test_wal.TestWal::test_doc"].status == TestCaseStatus.PASS
    assert by_id["tests.test_wal.TestWal::test_corrupt"].status == TestCaseStatus.FAIL
    assert by_id["tests.test_wal.TestWal::test_corrupt"].message_head == "AssertionError: 1 != 2"
    assert by_id["tests.test_wal.TestWal::test_skip"].status == TestCaseStatus.SKIP
    assert by_id["tests.test_wal.TestWal::test_xfail"].status == TestCaseStatus.XFAIL


def test_jest_and_vitest_parsers_cli_and_json() -> None:
    jest = JestParserPlugin()
    jest_out = """\
PASS src/math.test.ts
  Math
    ✓ adds numbers (4 ms)
    ○ skipped handles infinity

FAIL src/wal.test.ts
  Wal
    ✕ preserves write order (12 ms)

  ● Wal › preserves write order

    expect(received).toEqual(expected)

Test Suites: 1 failed, 1 passed, 2 total
Tests:       1 failed, 1 skipped, 1 passed, 3 total
"""
    ctx_jest = TestParseContext(act_id="a5", cmd="npx jest --verbose", exit_code=1, stderr=jest_out)
    assert jest.matches(ctx_jest)
    res_j = jest.parse(ctx_jest)
    assert res_j is not None
    assert res_j.framework == "jest"
    by_j = {c.nodeid: c for c in res_j.cases}
    assert by_j["src/math.test.ts::Math > adds numbers"].status == TestCaseStatus.PASS
    assert by_j["src/math.test.ts::Math > adds numbers"].duration_ms == 4
    assert by_j["src/math.test.ts::Math > handles infinity"].status == TestCaseStatus.SKIP
    assert by_j["src/wal.test.ts::Wal > preserves write order"].status == TestCaseStatus.FAIL
    assert "expect(received)" in (by_j["src/wal.test.ts::Wal > preserves write order"].message_head or "")

    # Jest JSON mode
    jest_json = json.dumps(
        {
            "numTotalTestSuites": 1,
            "testResults": [
                {
                    "name": "src/a.test.ts",
                    "status": "passed",
                    "assertionResults": [
                        {"ancestorTitles": ["A"], "title": "works", "status": "passed", "duration": 7}
                    ],
                }
            ],
        }
    )
    res_jj = jest.parse(TestParseContext(act_id="a6", cmd="jest --json", stdout=jest_json))
    assert res_jj is not None
    assert res_jj.cases[0].nodeid == "src/a.test.ts::A > works"
    assert res_jj.cases[0].status == TestCaseStatus.PASS

    # Vitest CLI output
    vitest = VitestParserPlugin()
    vitest_out = """\
 ✓ src/math.test.ts > Math > adds numbers 3ms
 × src/wal.test.ts > Wal > replays cleanly 8ms
 ↓ src/wal.test.ts > Wal > slow case [skipped]

 FAIL  src/wal.test.ts > Wal > replays cleanly
AssertionError: expected 1 to deeply equal 2
"""
    ctx_v = TestParseContext(act_id="a7", cmd="pnpm vitest run", exit_code=1, stdout=vitest_out)
    assert vitest.matches(ctx_v)
    res_v = vitest.parse(ctx_v)
    assert res_v is not None
    assert res_v.framework == "vitest"
    by_v = {c.nodeid: c for c in res_v.cases}
    assert by_v["src/math.test.ts::Math > adds numbers"].status == TestCaseStatus.PASS
    assert by_v["src/wal.test.ts::Wal > replays cleanly"].status == TestCaseStatus.FAIL
    assert "AssertionError" in (by_v["src/wal.test.ts::Wal > replays cleanly"].message_head or "")
    assert by_v["src/wal.test.ts::Wal > slow case"].status == TestCaseStatus.SKIP


def test_cargo_test_and_go_test_parsers() -> None:
    cargo = CargoTestParserPlugin()
    assert not cargo.matches(TestParseContext(act_id="c0", cmd="cargo test --no-run"))
    assert not cargo.matches(TestParseContext(act_id="c0", cmd="cargo test --list"))

    cargo_out = """\
     Running unittests src/lib.rs (target/debug/deps/archive-abc)

running 3 tests
test codec::tests::test_encode ... ok <0.015s>
test codec::tests::test_corrupt ... FAILED
test codec::tests::test_slow ... ignored, slow bench

failures:

---- codec::tests::test_corrupt stdout ----
thread 'codec::tests::test_corrupt' panicked at src/codec.rs:42:9:
assertion `left == right` failed: bad parity

failures:
    codec::tests::test_corrupt

test result: FAILED. 1 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out
"""
    ctx_c = TestParseContext(act_id="a8", cmd="cargo test -- --nocapture", exit_code=101, stdout=cargo_out)
    assert cargo.matches(ctx_c)
    res_c = cargo.parse(ctx_c)
    assert res_c is not None
    assert res_c.framework == "cargo_test"
    by_c = {c.nodeid: c for c in res_c.cases}
    assert by_c["src/lib.rs::codec::tests::test_encode"].status == TestCaseStatus.PASS
    assert by_c["src/lib.rs::codec::tests::test_encode"].duration_ms == 15
    assert by_c["src/lib.rs::codec::tests::test_encode"].file_path == "src/lib.rs"
    assert by_c["src/lib.rs::codec::tests::test_corrupt"].status == TestCaseStatus.FAIL
    assert "panicked at" in (by_c["src/lib.rs::codec::tests::test_corrupt"].message_head or "")
    assert by_c["src/lib.rs::codec::tests::test_slow"].status == TestCaseStatus.SKIP

    go = GoTestParserPlugin()
    assert not go.matches(TestParseContext(act_id="g0", cmd="go test -c ./..."))

    go_v_out = """\
=== RUN   TestOrder
--- PASS: TestOrder (0.01s)
=== RUN   TestCrash
    wal_test.go:44: expected lsn 5, got 4
--- FAIL: TestCrash (0.02s)
=== RUN   TestSkipMe
--- SKIP: TestSkipMe (0.00s)
FAIL	example.com/wal	0.035s
"""
    res_gv = go.parse(TestParseContext(act_id="a9", cmd="go test -v ./...", exit_code=1, stdout=go_v_out))
    assert res_gv is not None
    assert res_gv.framework == "go_test"
    by_g = {c.nodeid: c for c in res_gv.cases}
    assert by_g["example.com/wal::TestOrder"].status == TestCaseStatus.PASS
    assert by_g["example.com/wal::TestCrash"].status == TestCaseStatus.FAIL
    assert by_g["example.com/wal::TestCrash"].message_head == "expected lsn 5, got 4"
    assert by_g["example.com/wal::TestSkipMe"].status == TestCaseStatus.SKIP

    # `go test -json`
    go_json = "\n".join(
        [
            json.dumps({"Action": "run", "Package": "example.com/wal", "Test": "TestJson"}),
            json.dumps({"Action": "pass", "Package": "example.com/wal", "Test": "TestJson", "Elapsed": 0.008}),
        ]
    )
    res_gj = go.parse(TestParseContext(act_id="a10", cmd="go test -json ./...", exit_code=0, stdout=go_json))
    assert res_gj is not None
    assert res_gj.cases[0].nodeid == "example.com/wal::TestJson"
    assert res_gj.cases[0].duration_ms == 8


def test_non_standard_scripts_fallback_cleanly_and_plugin_faults_are_isolated() -> None:
    registry = build_default_registry()
    for custom_cmd in (
        "python3 verify.py",
        "python3 run_sim.py --gait walk",
        "./test_bin --strict",
        "bash scripts/check.sh",
        "gcc -O2 solver.c -o solver",
    ):
        res = registry.parse_test_activity(
            TestParseContext(
                act_id="a99",
                cmd=custom_cmd,
                exit_code=0,
                stdout="tests/fake.py::test_not_pytest PASSED\nall checks passed\n",
            )
        )
        assert res is None

    # Fault isolation: a broken plugin registered first must not block a healthy plugin behind it.
    class _ExplodingParser(BaseTestParserPlugin):
        name = "exploding"

        def matches(self, ctx: TestParseContext) -> bool:
            raise RuntimeError("boom in matches")

        def parse(self, ctx: TestParseContext) -> TestParseResult | None:
            raise RuntimeError("boom in parse")

    reg = PluginRegistry(test_parsers=[_ExplodingParser(), PytestParserPlugin()])
    res = reg.parse_test_activity(
        TestParseContext(
            act_id="a100",
            cmd="pytest -v tests/test_a.py",
            exit_code=0,
            stdout="tests/test_a.py::test_one PASSED [100%]\n",
        )
    )
    assert res is not None
    assert res.cases[0].nodeid == "tests/test_a.py::test_one"
