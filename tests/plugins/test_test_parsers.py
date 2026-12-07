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
from pf_plugins.test_parsers._cmd_utils import (
    split_command_segments,
    split_command_tokens,
    unwrap_command_tokens,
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


def test_split_command_segments_wrappers_shell_c_and_fallback() -> None:
    segs = split_command_segments("cd /app && timeout 900 npm test 2>&1|tail -10 && npx tsc --noEmit")
    assert segs == [
        ["cd", "/app"],
        ["npm", "test"],
        ["tail", "-10"],
        ["npx", "tsc", "--noEmit"],
    ]

    # Semicolons, pipes, env/exec/uv/poetry/pipenv/pdm wrappers.
    segs2 = split_command_segments(
        "env CI=1 exec timeout -k 5 120 uv run --python 3.13 pytest -v tests/; "
        "poetry run pytest a.py && pipenv run pytest b.py || pdm run pytest c.py"
    )
    assert segs2 == [
        ["pytest", "-v", "tests/"],
        ["pytest", "a.py"],
        ["pytest", "b.py"],
        ["pytest", "c.py"],
    ]

    # Recursive sh/bash/dash/zsh -c/-lc/-ec expansion.
    nested = split_command_segments("bash -lc 'cd /app && sh -c \"dash -ec \\\"pytest tests/\\\"\" && echo ok'")
    assert nested == [["cd", "/app"], ["pytest", "tests/"], ["echo", "ok"]]

    # Max depth 4 cap stops expanding safely without infinite recursion.
    too_deep = (
        "sh -c \"bash -lc 'dash -ec \\\"zsh -c \\\\\\\"sh -c echo_inner\\\\\\\"\\\"'\""
    )
    deep_segs = split_command_segments(too_deep)
    assert deep_segs == [["sh", "-c", "echo_inner"]]

    # Heredoc bodies and shell comments are stripped cleanly.
    heredoc_cmd = (
        "cat > tests/a.test.ts <<'EOF'\n"
        "npm test\n"
        "pytest tests/\n"
        "EOF\n"
        "# go test ./...\n"
        "npx vitest run tests/a.test.ts\n"
    )
    assert split_command_segments(heredoc_cmd) == [
        ["cat"],
        ["npx", "vitest", "run", "tests/a.test.ts"],
    ]

    # Parse error (unbalanced quote) safely falls back instead of returning empty.
    fb = split_command_segments('echo "unterminated && timeout 60 pytest tests/test_a.py 2>&1 | tail -5')
    assert ["pytest", "tests/test_a.py"] in fb
    assert ["tail", "-5"] in fb

    # Backwards-compatible single-command helpers still work.
    assert split_command_tokens("sh -c 'cd /app && pytest -v tests/'") == ["pytest", "-v", "tests/"]
    assert unwrap_command_tokens(["env", "CI=1", "timeout", "90", "npm", "test"]) == ["npm", "test"]


def test_compound_command_matching_all_six_plugins() -> None:
    vitest_out = """\
 ✓ tests/pipeline.test.ts  (30 tests) 190ms

 Test Files  1 passed (1)
      Tests  30 passed (30)
   Duration  2.10s
"""
    jest_out = """\
PASS src/math.test.ts (1.2 s)
Test Suites: 1 passed, 1 total
Tests:       3 passed, 3 total
"""
    vitest = VitestParserPlugin()
    jest = JestParserPlugin()
    pytest_p = PytestParserPlugin()
    unittest_p = UnittestParserPlugin()
    go_p = GoTestParserPlugin()
    cargo_p = CargoTestParserPlugin()

    # Vitest compound commands, wrappers, semicolons, heredocs, npm/pnpm/yarn/bun equivalents, info-flag-first.
    for cmd in (
        "cd /app && timeout 900 npm test 2>&1|tail -10 && npx tsc --noEmit",
        'cd /app && npx tsc --noEmit 2>&1 | head -5; echo "TSC=$?"; npm test 2>&1 | tail -14',
        "npx vitest --version && npx vitest run",
        "cat > tests/a.test.ts <<'EOF'\nconsole.log('hi')\nEOF\nnpx vitest run tests/a.test.ts",
        "cd /app && npm t 2>&1 | tail -10",
        "cd /app && npm tst",
        "cd /app && npm run test -- --run",
        "cd /app && pnpm test",
        "cd /app && pnpm run test",
        "cd /app && yarn t",
        "cd /app && yarn run test",
        "cd /app && bun test",
        "cd /app && bun run test",
        "bash -lc 'cd /app && timeout 60 pnpm vitest run'",
    ):
        ctx = TestParseContext(act_id="v1", cmd=cmd, stdout=vitest_out)
        assert vitest.matches(ctx), f"Vitest should match: {cmd}"
        res = vitest.parse(ctx)
        assert res is not None and res.cases[0].nodeid == "tests/pipeline.test.ts"

    # Info-only Vitest still rejected.
    assert not vitest.matches(TestParseContext(act_id="v0", cmd="cd /app && npx vitest --version", stdout=vitest_out))

    # Jest compound commands & package-manager equivalents.
    for cmd in (
        "npx jest --version && npx jest --verbose",
        "cd /app && timeout 300 npm run test 2>&1 | tail -20",
        "cd /app && yarn t",
        "cd /app && pnpm tst",
        "cd /app && bun run test",
    ):
        ctx = TestParseContext(act_id="j1", cmd=cmd, stdout=jest_out)
        assert jest.matches(ctx), f"Jest should match: {cmd}"
        res = jest.parse(ctx)
        assert res is not None and res.cases[0].nodeid == "src/math.test.ts"

    # Pytest compound commands & info-flag-first.
    for cmd in (
        "pytest --help && pytest tests/",
        "python3 -m pytest --collect-only && python3 -m pytest -v tests/",
        "cd /app && uv run pytest -v tests/ 2>&1 | tail -20",
        "bash -lc 'cd /app && poetry run pytest tests/'",
    ):
        assert pytest_p.matches(TestParseContext(act_id="p1", cmd=cmd)), f"Pytest should match: {cmd}"
    assert not pytest_p.matches(TestParseContext(act_id="p0", cmd="cd /app && pytest --help"))

    # Unittest compound commands & info-flag-first.
    for cmd in (
        "python3 -m unittest --help && python3 -m unittest -v tests/test_wal.py",
        "cd /app && env CI=1 python3 -m unittest -v tests/test_wal.py 2>&1 | tail -20",
    ):
        assert unittest_p.matches(TestParseContext(act_id="u1", cmd=cmd)), f"Unittest should match: {cmd}"
    assert not unittest_p.matches(TestParseContext(act_id="u0", cmd="cd /app && python3 -m unittest --help"))

    # Go test compound commands & skip-flag-first.
    for cmd in (
        "go test -c ./... && go test -v ./...",
        "cd /app && timeout 120 go test -v ./... 2>&1 | tail -20",
    ):
        assert go_p.matches(TestParseContext(act_id="g1", cmd=cmd)), f"GoTest should match: {cmd}"
    assert not go_p.matches(TestParseContext(act_id="g0", cmd="cd /app && go test -c ./..."))

    # Cargo test compound commands & skip-flag-first.
    for cmd in (
        "cargo test --no-run && cargo test -- --nocapture",
        "cd /app && cargo +nightly test 2>&1 | tail -20",
    ):
        assert cargo_p.matches(TestParseContext(act_id="c1", cmd=cmd)), f"CargoTest should match: {cmd}"
    assert not cargo_p.matches(TestParseContext(act_id="c0", cmd="cd /app && cargo test --no-run"))


def test_board_and_echo_false_positive_guards() -> None:
    registry = build_default_registry()
    noisy_stdout = """\
 ✓ tests/pipeline.test.ts  (30 tests) 190ms
 Test Files  1 passed (1)
      Tests  30 passed (30)
   Duration  1.00s
tests/test_a.py::test_ok PASSED [100%]
PASS src/math.test.ts
Test Suites: 1 passed, 1 total
Tests:       1 passed, 1 total
"""
    for cmd in (
        'cd /app && board post "Core pipeline" --desc "Verify with npm test && npx vitest run && pytest tests/"',
        'cd /app && board note "All green: npm test 68/68, go test ./..., cargo test"',
        'echo "pytest tests/test_a.py"',
        "echo 'npx vitest run && npm test'",
        "cat <<'EOF'\nnpm test\npytest tests/\ngo test ./...\ncargo test\nEOF\necho done",
        "# npm test && pytest tests/\necho ok",
    ):
        res = registry.parse_test_activity(
            TestParseContext(act_id="fp0", cmd=cmd, exit_code=0, stdout=noisy_stdout)
        )
        assert res is None, f"False positive on non-test command: {cmd}"


def test_vitest_v130_summary_lossless_fail_and_compile_error() -> None:
    vitest = VitestParserPlugin()

    # 1) Non-whitelisted error classes + truncated FAIL block (no error line before EOF).
    fail_only_out = """\
 FAIL  tests/form.test.tsx > LeadForm > renders labeled inputs
TestingLibraryElementError: Unable to find a label with the text of: Full Name
 ❯ tests/form.test.tsx:24:18

⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯[1/4]⎯

 FAIL  tests/dom.test.tsx > DOM > handles storage
DOMException: The operation is insecure
 ❯ tests/dom.test.tsx:10:5

⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯[2/4]⎯

 FAIL  tests/custom.test.ts > Custom > throws custom error
CustomDomainError: quota exceeded

⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯[3/4]⎯

 FAIL  tests/truncated.test.ts > Truncated > cut off by tail
 Test Files  4 failed (4)
      Tests  4 failed (4)
   Duration  1.23s
"""
    ctx1 = TestParseContext(act_id="vf1", cmd="cd /app && timeout 900 npm test 2>&1 | tail -40", stdout=fail_only_out)
    assert vitest.matches(ctx1)
    res1 = vitest.parse(ctx1)
    assert res1 is not None
    by1 = {c.nodeid: c for c in res1.cases}
    assert set(by1) == {
        "tests/form.test.tsx::LeadForm > renders labeled inputs",
        "tests/dom.test.tsx::DOM > handles storage",
        "tests/custom.test.ts::Custom > throws custom error",
        "tests/truncated.test.ts::Truncated > cut off by tail",
    }
    assert all(c.status == TestCaseStatus.FAIL for c in by1.values())
    assert "TestingLibraryElementError" in (by1["tests/form.test.tsx::LeadForm > renders labeled inputs"].message_head or "")
    assert "DOMException" in (by1["tests/dom.test.tsx::DOM > handles storage"].message_head or "")
    assert "CustomDomainError" in (by1["tests/custom.test.ts::Custom > throws custom error"].message_head or "")
    assert by1["tests/truncated.test.ts::Truncated > cut off by tail"].message_head is None

    # 2) Vitest v1.3.0 default summary: file-level PASS + failing file with indented `❯` + `FAIL` block (deduped).
    mixed_out = """\
 ✓ tests/ledgers.test.ts  (13 tests) 89ms
 ❯ tests/pipeline.test.ts  (30 tests | 1 failed) 152ms
   ❯ tests/pipeline.test.ts > batch submissions > rejects contradictory array
     → ENOENT: no such file or directory
 ✓ tests/form.test.tsx  (6 tests) 811ms

⎯⎯⎯⎯⎯⎯⎯ Failed Tests 1 ⎯⎯⎯⎯⎯⎯⎯

 FAIL  tests/pipeline.test.ts > batch submissions > rejects contradictory array
Error: ENOENT: no such file or directory
 ❯ tests/pipeline.test.ts:368:12

 Test Files  1 failed | 2 passed (3)
      Tests  1 failed | 48 passed (49)
   Duration  33.59s
"""
    ctx2 = TestParseContext(act_id="vf2", cmd="cd /app && timeout 900 npm test 2>&1 | tail -30", stdout=mixed_out)
    res2 = vitest.parse(ctx2)
    assert res2 is not None
    by2 = {c.nodeid: c for c in res2.cases}
    assert set(by2) == {
        "tests/ledgers.test.ts",
        "tests/form.test.tsx",
        "tests/pipeline.test.ts::batch submissions > rejects contradictory array",
    }
    assert by2["tests/ledgers.test.ts"].status == TestCaseStatus.PASS
    assert by2["tests/ledgers.test.ts"].file_path == "tests/ledgers.test.ts"
    assert by2["tests/ledgers.test.ts"].duration_ms == 89
    assert by2["tests/form.test.tsx"].status == TestCaseStatus.PASS
    assert by2["tests/form.test.tsx"].duration_ms == 811
    assert by2["tests/pipeline.test.ts::batch submissions > rejects contradictory array"].status == TestCaseStatus.FAIL
    assert "ENOENT" in (
        by2["tests/pipeline.test.ts::batch submissions > rejects contradictory array"].message_head or ""
    )

    # 3) Indented `❯ <file> > <name>` + `→ <msg>` alone (without FAIL block) still parses cleanly.
    indented_only_out = """\
 ❯ tests/pipeline.audit.test.ts  (17 tests | 1 failed) 66ms
   ❯ tests/pipeline.audit.test.ts > output commit failures > rejects dir target
     → EISDIR: illegal operation on a directory, read
 Test Files  1 failed (1)
   Duration  1.20s
"""
    res3 = vitest.parse(TestParseContext(act_id="vf3", cmd="npm test", stdout=indented_only_out))
    assert res3 is not None
    assert len(res3.cases) == 1
    assert res3.cases[0].nodeid == "tests/pipeline.audit.test.ts::output commit failures > rejects dir target"
    assert res3.cases[0].status == TestCaseStatus.FAIL
    assert "EISDIR" in (res3.cases[0].message_head or "")

    # 4) Compile/import error (no case-level records) emits file-level FAIL.
    compile_err_out = """\
 × tests/broken.test.ts  (0 tests)
 ✓ tests/healthy.test.ts  (2 tests) 14ms
 Test Files  1 failed | 1 passed (2)
   Duration  2.00s
"""
    res4 = vitest.parse(TestParseContext(act_id="vf4", cmd="npm test", stdout=compile_err_out))
    assert res4 is not None
    by4 = {c.nodeid: c for c in res4.cases}
    assert by4["tests/broken.test.ts"].status == TestCaseStatus.FAIL
    assert by4["tests/broken.test.ts"].file_path == "tests/broken.test.ts"
    assert by4["tests/healthy.test.ts"].status == TestCaseStatus.PASS
    assert by4["tests/healthy.test.ts"].duration_ms == 14

    # 5) File header WITH tree child cases does NOT emit duplicate file-level PASS.
    tree_out = """\
 ✓ tests/tree.test.ts  (2 tests) 10ms
   ✓ adds numbers 4ms
   ✓ subtracts numbers 6ms
 Test Files  1 passed (1)
   Duration  1.00s
"""
    res5 = vitest.parse(TestParseContext(act_id="vf5", cmd="npx vitest run", stdout=tree_out))
    assert res5 is not None
    assert {c.nodeid for c in res5.cases} == {
        "tests/tree.test.ts::adds numbers",
        "tests/tree.test.ts::subtracts numbers",
    }


def test_jest_non_verbose_file_level_pass_and_suite_error() -> None:
    jest = JestParserPlugin()
    non_verbose_out = """\
PASS src/math.test.ts
PASS src/util.test.ts (1.5 s)
FAIL src/broken.test.ts
  ● Test suite failed to run

    Cannot find module './missing'

Test Suites: 1 failed, 2 passed, 3 total
Tests:       8 passed, 8 total
"""
    ctx = TestParseContext(act_id="jnv1", cmd="cd /app && npm test 2>&1 | tail -20", stderr=non_verbose_out)
    assert jest.matches(ctx)
    res = jest.parse(ctx)
    assert res is not None
    by_id = {c.nodeid: c for c in res.cases}
    assert set(by_id) == {"src/math.test.ts", "src/util.test.ts", "src/broken.test.ts"}
    assert by_id["src/math.test.ts"].status == TestCaseStatus.PASS
    assert by_id["src/math.test.ts"].file_path == "src/math.test.ts"
    assert by_id["src/util.test.ts"].status == TestCaseStatus.PASS
    assert by_id["src/util.test.ts"].duration_ms == 1500
    assert by_id["src/broken.test.ts"].status == TestCaseStatus.ERROR
    assert "Test suite failed to run" in (by_id["src/broken.test.ts"].message_head or "")
