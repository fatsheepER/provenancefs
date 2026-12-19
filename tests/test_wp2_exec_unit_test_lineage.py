"""WP-2 tests: execution-unit causal graph (Pass 0 tid_to_tgid, same-PID replacement chain),
POSIX `(dev, ino)` stdio stitching, OS-level `exec_units` test parser matching across all 4
language plugins, `pf_test_inputs` incremental satellite persistence, per-group / post-test-edit
staleness precision, legacy DB compat, and read-only replay of frozen PF-003/PF-004 traces.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.contracts import (
    PF_TRACE_LEGACY_SCHEMA_VERSION,
    STORE_REQUIRED_TABLES,
    AccessMode,
    TraceEventFrame,
    TraceEventKind,
)
from pf_core.mount import MountedSession
from pf_core.observer import (
    ExecutionUnitSummary,
    StdioWriteFrame,
    TimeoutBudget,
    load_command_observation,
    run_observed_command,
    summarize_trace,
)
from pf_core.plugin_api import (
    PluginRegistry,
    TestCaseStatus,
    TestParseContext,
    get_default_registry,
)
from pf_core.publication import sync
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.view import View
from pf_plugins import register_default_plugins
from pf_plugins.test_parsers.cargo_test import CargoTestParserPlugin
from pf_plugins.test_parsers.go_test import GoTestParserPlugin
from pf_plugins.test_parsers.js_tests import JestParserPlugin, VitestParserPlugin
from pf_plugins.test_parsers.python_tests import PytestParserPlugin, UnittestParserPlugin

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
PF_TRACE_BIN = NATIVE_DIR / "build" / "pf-trace"
HISTORICAL_RUNS_ROOT = Path("/home/feiyang/codes/provenancefs/runs")


@pytest.fixture(scope="module")
def built_pf_trace() -> Path:
    res = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"make failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert PF_TRACE_BIN.is_file()
    return PF_TRACE_BIN


def _make_registry() -> PluginRegistry:
    reg = PluginRegistry()
    register_default_plugins(reg)
    return reg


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


def _write_view_file(view: View, relpath: str, content: bytes) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, os.getpid())
    except OSError:
        fh = view.create(relpath, 0o100644, os.getpid())
    view.write(fh, content, 0, os.getpid())
    view.flush(fh, os.getpid())
    view.release(fh, os.getpid())


# ---------------------------------------------------------------------------
# 1. Shell fallback fixes (`npm exec -- vitest`, flags, `--version` exclusion)
#    and OS-level `match_unit()` across all 4 language plugins
# ---------------------------------------------------------------------------


def test_js_shell_fallback_npm_exec_and_flags() -> None:
    vitest = VitestParserPlugin()
    jest = JestParserPlugin()

    assert vitest.matches(TestParseContext(act_id="a1", cmd="npm exec -- vitest run src/lib/normalizeLead.test.ts"))
    assert vitest.matches(TestParseContext(act_id="a2", cmd="npm exec -y -p vitest -- vitest run"))
    assert vitest.matches(TestParseContext(act_id="a3", cmd="pnpm dlx --package vitest vitest run"))
    assert vitest.matches(
        TestParseContext(act_id="a4", cmd="TZ=America/Los_Angeles npm exec -- vitest run --config .t2-vitest.config.ts")
    )
    assert vitest.matches(
        TestParseContext(
            act_id="a5",
            cmd="npm --prefix /app run -s test",
            stdout=" ✓ a.test.ts (1 test) 2ms\n Test Files  1 passed (1)\n Duration  100ms\n",
        )
    )
    assert jest.matches(TestParseContext(act_id="a6", cmd="yarn exec -- jest --ci"))
    assert jest.matches(TestParseContext(act_id="a7", cmd="bun x -- jest"))

    # Info flags must NOT match.
    assert not vitest.matches(TestParseContext(act_id="a8", cmd="pf status && board list && npm exec -- vitest --version"))
    assert not vitest.matches(TestParseContext(act_id="a9", cmd="npm exec -- vitest --help"))
    assert not jest.matches(TestParseContext(act_id="a10", cmd="npm exec -- jest --listTests"))


def test_match_unit_across_all_four_language_plugins() -> None:
    jest = JestParserPlugin()
    vitest = VitestParserPlugin()
    pytest_p = PytestParserPlugin()
    unittest_p = UnittestParserPlugin()
    go_p = GoTestParserPlugin()
    cargo_p = CargoTestParserPlugin()

    # Vitest via node shebang & direct binary.
    assert vitest.match_unit(
        ExecutionUnitSummary(unit_id=1, exec_path="/usr/local/bin/node", argv=("node", "/app/node_modules/.bin/vitest", "run"))
    )
    assert vitest.match_unit(
        ExecutionUnitSummary(
            unit_id=2,
            exec_path="/usr/local/bin/node",
            argv=("node", "--max-old-space-size=4096", "/app/node_modules/vitest/vitest.mjs", "run"),
        )
    )
    assert vitest.match_unit(ExecutionUnitSummary(unit_id=3, exec_path="/app/node_modules/.bin/vitest", argv=("vitest", "run")))
    # Must NOT match npm launcher, vitest fork worker, or info args.
    assert not vitest.match_unit(
        ExecutionUnitSummary(unit_id=4, exec_path="/usr/local/bin/node", argv=("node", "/usr/local/bin/npm", "test"))
    )
    assert not vitest.match_unit(
        ExecutionUnitSummary(
            unit_id=5,
            exec_path="/usr/local/bin/node",
            argv=("node", "/app/node_modules/vitest/dist/workers/forks.js"),
        )
    )
    assert not vitest.match_unit(
        ExecutionUnitSummary(
            unit_id=6,
            exec_path="/usr/local/bin/node",
            argv=("node", "/app/node_modules/.bin/vitest", "--version"),
        )
    )
    assert not vitest.match_unit(
        ExecutionUnitSummary(
            unit_id=7,
            exec_path="/usr/local/bin/node",
            argv=("node", "/app/node_modules/.bin/vitest", "--listTests"),
        )
    )

    # Jest via node & direct binary; exclude jest-worker child & info flags.
    assert jest.match_unit(
        ExecutionUnitSummary(unit_id=8, exec_path="/usr/local/bin/node", argv=("node", "/app/node_modules/.bin/jest", "--ci"))
    )
    assert not jest.match_unit(
        ExecutionUnitSummary(
            unit_id=9,
            exec_path="/usr/local/bin/node",
            argv=("node", "/app/node_modules/jest-worker/build/workers/processChild.js"),
        )
    )
    assert not jest.match_unit(
        ExecutionUnitSummary(unit_id=10, exec_path="/usr/local/bin/jest", argv=("jest", "--help"))
    )

    # Pytest & Unittest.
    assert pytest_p.match_unit(
        ExecutionUnitSummary(unit_id=11, exec_path="/usr/bin/python3", argv=("python3", "-u", "-m", "pytest", "-q"))
    )
    assert pytest_p.match_unit(
        ExecutionUnitSummary(unit_id=12, exec_path="/app/.venv/bin/python3", argv=("python3", "/app/.venv/bin/pytest", "-v"))
    )
    assert not pytest_p.match_unit(
        ExecutionUnitSummary(unit_id=13, exec_path="/usr/bin/python3", argv=("python3", "-m", "pytest", "--collect-only"))
    )
    assert not pytest_p.match_unit(
        ExecutionUnitSummary(unit_id=14, exec_path="/usr/bin/uv", argv=("uv", "run", "pytest"))
    )
    assert unittest_p.match_unit(
        ExecutionUnitSummary(unit_id=15, exec_path="/usr/bin/python3.13", argv=("python3.13", "-m", "unittest", "-v"))
    )
    assert not unittest_p.match_unit(
        ExecutionUnitSummary(unit_id=16, exec_path="/usr/bin/python3", argv=("python3", "-m", "unittest", "--help"))
    )

    # Go test & Cargo test (exclude child test binaries and info/no-run flags).
    assert go_p.match_unit(ExecutionUnitSummary(unit_id=17, exec_path="/usr/local/go/bin/go", argv=("go", "test", "-json", "./...")))
    assert not go_p.match_unit(ExecutionUnitSummary(unit_id=18, exec_path="/usr/local/go/bin/go", argv=("go", "test", "-h")))
    assert not go_p.match_unit(ExecutionUnitSummary(unit_id=19, exec_path="/tmp/go-build123/b001/pkg.test", argv=("pkg.test",)))

    assert cargo_p.match_unit(ExecutionUnitSummary(unit_id=20, exec_path="/usr/bin/cargo", argv=("cargo", "test")))
    assert cargo_p.match_unit(ExecutionUnitSummary(unit_id=21, exec_path="/usr/bin/cargo", argv=("cargo", "+nightly", "test")))
    assert not cargo_p.match_unit(ExecutionUnitSummary(unit_id=22, exec_path="/usr/bin/cargo", argv=("cargo", "test", "--no-run")))
    assert not cargo_p.match_unit(ExecutionUnitSummary(unit_id=23, exec_path="/usr/bin/cargo", argv=("cargo", "test", "--list")))
    assert not cargo_p.match_unit(ExecutionUnitSummary(unit_id=24, exec_path="/usr/bin/cargo", argv=("cargo", "test", "--help")))
    assert not cargo_p.match_unit(
        ExecutionUnitSummary(unit_id=25, exec_path="/app/target/debug/deps/mycrate-abc123", argv=("mycrate-abc123",))
    )


def test_custom_npm_run_script_matches_via_exec_unit() -> None:
    """Custom script name (`npm run test:unit`) fails shell matching but succeeds via OS-level `exec_units`."""
    reg = _make_registry()
    vitest_out = " ✓ tests/math.test.ts > adds numbers 2ms\n\n Test Files  1 passed (1)\n Tests  1 passed (1)\n Duration  42ms\n"
    units = (
        ExecutionUnitSummary(
            unit_id=1,
            unit_seq=1,
            exec_path="/usr/local/bin/node",
            argv=("node", "/usr/local/bin/npm", "run", "test:unit"),
            cwd=".",
            exit_code=0,
            started_ns=100,
            ended_ns=500,
            is_terminal=True,
        ),
        ExecutionUnitSummary(
            unit_id=2,
            unit_seq=2,
            exec_path="/app/node_modules/.bin/vitest",
            argv=("/app/node_modules/.bin/vitest", "run"),
            cwd=".",
            started_ns=200,
            ended_ns=201,
            is_terminal=False,
        ),
        ExecutionUnitSummary(
            unit_id=3,
            unit_seq=3,
            exec_path="/usr/local/bin/node",
            argv=("node", "/app/node_modules/.bin/vitest", "run"),
            cwd=".",
            exit_code=0,
            started_ns=201,
            ended_ns=480,
            is_terminal=True,
            causal_read_paths=("src/math.ts", "tests/math.test.ts"),
            stdio_stdout=vitest_out,
        ),
    )
    ctx = TestParseContext(
        act_id="a1",
        cmd="npm run test:unit",
        cwd=".",
        exit_code=0,
        stdout="",  # Even if outer stdout is truncated/empty, unit stdio is used!
        exec_units=units,
        has_stdio_capture=True,
    )
    parsed = reg.parse_test_activity(ctx)
    assert parsed is not None
    assert parsed.framework == "vitest"
    assert len(parsed.cases) == 1
    c = parsed.cases[0]
    assert c.nodeid == "tests/math.test.ts::adds numbers"
    assert c.status == TestCaseStatus.PASS
    assert c.test_group == "u3"
    assert c.test_ended_ns == 480
    assert c.framework == "vitest"


# ---------------------------------------------------------------------------
# 2. POSIX `(dev, ino)` stdio stitching for `cargo test`, `go test -json`,
#    and internal pipe exclusion
# ---------------------------------------------------------------------------


def test_cargo_test_and_go_test_json_dev_ino_stdio_stitching() -> None:
    # --- cargo test ---
    # Parent `cargo` writes `Running ...` to fd=2 (dev=1, ino=200).
    # Internal `rustc` writes noise to internal pipe (dev=1, ino=999).
    # Two child test binaries write test results to inherited fd=1 (dev=1, ino=100).
    cargo_events = [
        _ev(TraceEventKind.CMD_START, 10, 100, ppid=1),
        _ev(TraceEventKind.EXEC, 20, 100, ppid=1, path="/usr/bin/cargo", cwd="/app", extra={"unit_seq": 1, "argv": ["cargo", "test"]}),
        _ev(TraceEventKind.EXEC, 30, 101, ppid=100, path="/usr/bin/rustc", cwd="/app", extra={"unit_seq": 2, "argv": ["rustc", "--crate-name", "demo"]}),
        _ev(TraceEventKind.PROC_EXIT, 40, 101, ppid=100, exit_code=0),
        _ev(TraceEventKind.EXEC, 50, 102, ppid=100, path="/app/target/debug/deps/demo-111", cwd="/app", extra={"unit_seq": 3, "argv": ["demo-111"]}),
        _ev(TraceEventKind.OPEN, 55, 102, ppid=100, path="/app/src/lib.rs", mode=AccessMode.READ),
        _ev(TraceEventKind.PROC_EXIT, 70, 102, ppid=100, exit_code=0),
        _ev(TraceEventKind.EXEC, 80, 103, ppid=100, path="/app/target/debug/deps/int-222", cwd="/app", extra={"unit_seq": 4, "argv": ["int-222"]}),
        _ev(TraceEventKind.OPEN, 85, 103, ppid=100, path="/app/tests/int.rs", mode=AccessMode.READ),
        _ev(TraceEventKind.PROC_EXIT, 100, 103, ppid=100, exit_code=0),
        _ev(TraceEventKind.PROC_EXIT, 110, 100, ppid=1, exit_code=0),
    ]
    cargo_stdio = [
        StdioWriteFrame(unit_seq=2, fd=1, dev=1, ino=999, ts_ns=35, data=b"test fake_rustc_noise ... FAILED\n"),
        StdioWriteFrame(unit_seq=2, fd=2, dev=1, ino=999, ts_ns=36, data=b"warning: unused\n"),
        StdioWriteFrame(unit_seq=1, fd=2, dev=1, ino=200, ts_ns=48, data=b"     Running unittests src/lib.rs (target/debug/deps/demo-111)\n"),
        StdioWriteFrame(unit_seq=3, fd=1, dev=1, ino=100, ts_ns=60, data=b"\nrunning 1 test\ntest unit_ok ... ok\n\ntest result: ok. 1 passed;\n"),
        StdioWriteFrame(unit_seq=1, fd=2, dev=1, ino=200, ts_ns=78, data=b"     Running tests/int.rs (target/debug/deps/int-222)\n"),
        StdioWriteFrame(unit_seq=4, fd=1, dev=1, ino=100, ts_ns=90, data=b"\nrunning 1 test\ntest integration_ok ... ok\n\ntest result: ok. 1 passed;\n"),
    ]
    cargo_obs = summarize_trace(cargo_events, workspace_root="/app", stdio_frames=cargo_stdio)
    cargo_unit = next(u for u in cargo_obs.exec_units if u.exec_path == "/usr/bin/cargo")
    assert "fake_rustc_noise" not in cargo_unit.stdio_stdout
    assert "unit_ok" in cargo_unit.stdio_stdout
    assert "integration_ok" in cargo_unit.stdio_stdout
    assert "Running unittests src/lib.rs" in cargo_unit.stdio_stderr
    assert {"src/lib.rs", "tests/int.rs"}.issubset(set(cargo_unit.causal_read_paths))

    reg = _make_registry()
    cargo_parsed = reg.parse_test_activity(
        TestParseContext(
            act_id="a1",
            cmd="cargo test | tail -2",
            cwd=".",
            stdout="test result: ok.",
            exec_units=cargo_obs.exec_units,
            has_stdio_capture=cargo_obs.has_stdio_capture,
        )
    )
    assert cargo_parsed is not None
    assert cargo_parsed.framework == "cargo_test"
    by_nid = {c.nodeid: c for c in cargo_parsed.cases}
    assert set(by_nid) == {"src/lib.rs::unit_ok", "tests/int.rs::integration_ok"}
    assert by_nid["src/lib.rs::unit_ok"].file_path == "src/lib.rs"
    assert by_nid["tests/int.rs::integration_ok"].file_path == "tests/int.rs"

    # --- go test -json ---
    # Parent `go` writes NDJSON to fd=1 (dev=2, ino=500).
    # Child `pkg.test` writes raw output to internal capture pipe (dev=2, ino=777) on BOTH fd=1 and fd=2.
    go_events = [
        _ev(TraceEventKind.CMD_START, 10, 200, ppid=1),
        _ev(TraceEventKind.EXEC, 20, 200, ppid=1, path="/usr/local/go/bin/go", cwd="/app", extra={"unit_seq": 1, "argv": ["go", "test", "-json", "./pkg"]}),
        _ev(TraceEventKind.EXEC, 30, 201, ppid=200, path="/tmp/go-build/pkg.test", cwd="/app", extra={"unit_seq": 2, "argv": ["pkg.test", "-test.v=true"]}),
        _ev(TraceEventKind.OPEN, 35, 201, ppid=200, path="/app/pkg/calc.go", mode=AccessMode.READ),
        _ev(TraceEventKind.PROC_EXIT, 60, 201, ppid=200, exit_code=0),
        _ev(TraceEventKind.PROC_EXIT, 80, 200, ppid=1, exit_code=0),
    ]
    go_stdio = [
        StdioWriteFrame(unit_seq=2, fd=1, dev=2, ino=777, ts_ns=40, data=b"=== RUN   TestAdd\n--- PASS: TestAdd (0.00s)\n"),
        StdioWriteFrame(unit_seq=2, fd=2, dev=2, ino=777, ts_ns=41, data=b"internal stderr capture\n"),
        StdioWriteFrame(
            unit_seq=1,
            fd=1,
            dev=2,
            ino=500,
            ts_ns=50,
            data=(
                b'{"Action":"run","Package":"example/pkg","Test":"TestAdd"}\n'
                b'{"Action":"pass","Package":"example/pkg","Test":"TestAdd","Elapsed":0.01}\n'
            ),
        ),
    ]
    go_obs = summarize_trace(go_events, workspace_root="/app", stdio_frames=go_stdio)
    go_unit = next(u for u in go_obs.exec_units if u.exec_path == "/usr/local/go/bin/go")
    assert "=== RUN" not in go_unit.stdio_stdout
    assert go_unit.stdio_stderr == ""
    assert '"TestAdd"' in go_unit.stdio_stdout
    assert go_unit.causal_read_paths == ("pkg/calc.go",)

    go_parsed = reg.parse_test_activity(
        TestParseContext(
            act_id="a2",
            cmd="go test -json ./pkg | tail -1",
            cwd=".",
            stdout="",
            exec_units=go_obs.exec_units,
            has_stdio_capture=go_obs.has_stdio_capture,
        )
    )
    assert go_parsed is not None
    assert go_parsed.framework == "go_test"
    assert [c.nodeid for c in go_parsed.cases] == ["example/pkg::TestAdd"]


# ---------------------------------------------------------------------------
# 3. REAL `pf-trace`: shebang dual-exec (`#!/usr/bin/env ...`),
#    Vitest-like worker thread `fork+exec` (Pass 0 `tid_to_tgid`),
#    and multi-thread leader exit_code / ended_ns
# ---------------------------------------------------------------------------


def test_real_pf_trace_shebang_dual_exec_and_worker_thread_fork_exec(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "src").mkdir()
    (ws / "src" / "worker_dep.py").write_text("VALUE = 42\n", encoding="utf-8")
    (ws / "node_modules" / ".bin").mkdir(parents=True)

    # Executable shebang script (`#!/usr/bin/env python3`) triggering same-PID dual-exec.
    script = ws / "node_modules" / ".bin" / "pytest"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import subprocess, sys, threading\n"
        "def _worker():\n"
        "    # Worker thread never opens workspace files itself; it forks+execs a child that does.\n"
        "    subprocess.run([sys.executable, '-c', \"open('src/worker_dep.py').read()\"], check=True)\n"
        "t = threading.Thread(target=_worker)\n"
        "t.start()\n"
        "t.join()\n"
        "print('tests/test_w.py::test_worker PASSED')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)

    trace_path = tmp_path / "trace.jsonl"
    res = run_observed_command(
        ["/bin/sh", "-c", "./node_modules/.bin/pytest -v"],
        host_trace_path=trace_path,
        trace_bin=built_pf_trace,
        cwd=ws,
        workspace_root=ws,
        budget=TimeoutBudget(command_timeout_sec=15.0),
    )
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    obs = res.observation

    # Shebang script exec should be non-terminal; final python3 exec should be terminal.
    non_terminal = [u for u in obs.exec_units if not u.is_terminal]
    terminal_py = [
        u
        for u in obs.exec_units
        if u.is_terminal and any("node_modules/.bin/pytest" in a for a in u.argv)
    ]
    assert len(non_terminal) >= 1
    assert len(terminal_py) == 1
    runner_u = terminal_py[0]
    assert runner_u.exit_code == 0
    assert runner_u.ended_ns >= runner_u.started_ns > 0
    # Pass 0 tid_to_tgid connected the worker-thread-spawned child back to `runner_u`!
    assert "src/worker_dep.py" in runner_u.causal_read_paths
    assert "tests/test_w.py::test_worker PASSED" in runner_u.stdio_stdout


def test_multithread_leader_exit_code_and_ended_ns() -> None:
    """Worker thread exits early with exit_code=0; leader exits later with exit_code=1."""
    events = [
        _ev(TraceEventKind.CMD_START, 100, 500, ppid=1),
        _ev(
            TraceEventKind.EXEC,
            110,
            500,
            ppid=1,
            tgid=500,
            path="/usr/local/bin/node",
            cwd="/app",
            extra={"unit_seq": 1, "argv": ["node", "/app/node_modules/.bin/vitest", "run"]},
        ),
        # Worker thread 501 (tgid=500) never opened a file; it forks+execs child 502, then exits 0 early.
        _ev(TraceEventKind.EXEC, 150, 502, ppid=501, tgid=502, path="/usr/bin/cat", cwd="/app", extra={"unit_seq": 2, "argv": ["cat", "src/a.ts"]}),
        _ev(TraceEventKind.OPEN, 160, 502, ppid=501, tgid=502, path="/app/src/a.ts", mode=AccessMode.READ),
        _ev(TraceEventKind.PROC_EXIT, 180, 502, ppid=501, tgid=502, exit_code=0),
        _ev(TraceEventKind.PROC_EXIT, 200, 501, ppid=1, tgid=500, exit_code=0),
        # Leader thread 500 exits later with exit_code=1!
        _ev(TraceEventKind.PROC_EXIT, 500, 500, ppid=1, tgid=500, exit_code=1),
    ]
    obs = summarize_trace(events, workspace_root="/app")
    node_u = next(u for u in obs.exec_units if u.exec_path == "/usr/local/bin/node")
    assert node_u.is_terminal
    assert node_u.exit_code == 1
    assert node_u.ended_ns == 500
    assert "src/a.ts" in node_u.causal_read_paths


# ---------------------------------------------------------------------------
# 4. REAL `pf-trace` + `ActivityRecorder` + `StalenessEngine`:
#    - `| tail -8` full parsing + `_sibling_case_files()` precision
#    - `pytest > test.log` redirection capture
#    - `tsc && vitest && npm run submit` Rule 4 transitive closure + isolating `output/*.json`
#    - `pytest && npm test` multi-framework in one command
#    - `npm test && sed -i` post-test edit staleness vs `sed -i && npm test` fresh
#    - `pf sync && npm test && edit` mid-command transition resolution
# ---------------------------------------------------------------------------


def test_real_pipe_tail_full_parsing_and_sibling_case_precision(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    """`pytest -v | tail -8` truncates outer stdout, yet WP-2 stitches full output via `(dev, ino)`
    and `_sibling_case_files()` pinpoints only the edited test file."""
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "src").mkdir()
    (seed / "tests").mkdir()
    (seed / "src" / "lib.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
    (seed / "tests" / "test_alpha.py").write_text("from src.lib import add\ndef test_a(): assert add(1, 2) == 3\n", encoding="utf-8")
    (seed / "tests" / "test_beta.py").write_text("from src.lib import add\ndef test_b(): assert add(2, 3) == 5\n", encoding="utf-8")
    # Real runner script named `pytest` that reads both test files, spawns an internal pipe
    # (`cat /proc/cpuinfo | wc`), and emits >12 lines so `| tail -8` drops `test_alpha.py` from outer stdout!
    bin_dir = seed / "bin"
    bin_dir.mkdir()
    fake_pytest = bin_dir / "pytest"
    fake_pytest.write_text(
        f"#!{sys.executable}\n"
        "import subprocess\n"
        "open('src/lib.py').read()\n"
        "open('tests/test_alpha.py').read()\n"
        "open('tests/test_beta.py').read()\n"
        "subprocess.run(['/bin/sh', '-c', 'printf \"tests/test_internal.py::test_noise FAILED\\n\" | cat'], capture_output=True, check=True)\n"
        "print('tests/test_alpha.py::test_a PASSED')\n"
        "for i in range(10):\n"
        "    print(f'filler line {i}')\n"
        "print('tests/test_beta.py::test_b PASSED')\n",
        encoding="utf-8",
    )
    fake_pytest.chmod(0o755)

    db_path = tmp_path / "pf-state" / "store.sqlite3"
    reg = _make_registry()
    with Store.initialize(db_path, seed, origin="wp2-tail", plugins=reg) as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view, plugins=reg)

        scope = rec.begin_activity("./bin/pytest -v | tail -8", ".")
        obs_res = run_observed_command(
            ["/bin/sh", "-c", "./bin/pytest -v | tail -8"],
            host_trace_path=tmp_path / "t1.jsonl",
            trace_bin=built_pf_trace,
            cwd=seed,
            workspace_root=seed,
            budget=TimeoutBudget(command_timeout_sec=15.0),
        )
        assert obs_res.returncode == 0
        outer_stdout = obs_res.stdout.decode("utf-8", "replace")
        assert "test_alpha.py" not in outer_stdout  # Confirmed truncated by `| tail -8`!
        assert "test_beta.py" in outer_stdout

        act_rec = rec.finish_activity(
            scope,
            observation=obs_res.observation,
            events=obs_res.events,
            exit_code=obs_res.returncode,
            workspace_root=seed,
            stdout=outer_stdout,
            stderr=obs_res.stderr.decode("utf-8", "replace"),
        )
        assert act_rec.test_result is not None
        nodeids = {c.nodeid for c in act_rec.test_result.cases}
        assert nodeids == {"tests/test_alpha.py::test_a", "tests/test_beta.py::test_b"}
        assert "tests/test_internal.py::test_noise" not in nodeids  # Internal pipe strictly excluded!

        # Edit ONLY `tests/test_alpha.py` -> ONLY `test_a` becomes stale; `test_b` stays FRESH!
        _write_view_file(view, "tests/test_alpha.py", b"from src.lib import add\ndef test_a(): assert add(1, 3) == 4\n")
        rep = StalenessEngine(store, "w1").analyze()
        assert [t.nodeid for t in rep.stale_tests] == ["tests/test_alpha.py::test_a"]


def test_real_pytest_redirect_to_file_captured(built_pf_trace: Path, tmp_path: Path) -> None:
    """`pytest > test.log` leaves outer stdout empty; `(dev, ino)` captures full output from fd=1."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "tests").mkdir()
    (ws / "tests" / "test_red.py").write_text("def test_r(): assert True\n", encoding="utf-8")
    (ws / "pytest").write_text(
        f"#!{sys.executable}\n"
        "open('tests/test_red.py').read()\n"
        "print('tests/test_red.py::test_r PASSED')\n",
        encoding="utf-8",
    )
    (ws / "pytest").chmod(0o755)

    obs_res = run_observed_command(
        ["/bin/sh", "-c", "./pytest > test.log"],
        host_trace_path=tmp_path / "redir.jsonl",
        trace_bin=built_pf_trace,
        cwd=ws,
        workspace_root=ws,
        budget=TimeoutBudget(command_timeout_sec=15.0),
    )
    assert obs_res.returncode == 0
    assert obs_res.stdout == b""  # Redirected to file!
    parsed = _make_registry().parse_test_activity(
        TestParseContext(
            act_id="a1",
            cmd="./pytest > test.log",
            cwd=".",
            stdout="",
            exec_units=obs_res.observation.exec_units,
            has_stdio_capture=obs_res.observation.has_stdio_capture,
        )
    )
    assert parsed is not None
    assert [c.nodeid for c in parsed.cases] == ["tests/test_red.py::test_r"]


def test_real_build_vitest_and_submit_isolation_with_rule4_closure(
    built_pf_trace: Path,
) -> None:
    """Real `libfuse3` + `pf-trace`: `build && vitest && submit` transitively includes `src/app.ts`
    (via Rule 4 from `build/app.js`) in `pf_test_inputs`, stays fresh after `submit` / `output/leads.json`
    edits, and becomes stale immediately when `src/app.ts` is edited."""
    if not (shutil.which("fusermount3") and Path("/dev/fuse").exists()):
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")

    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pf-wp2-submit-", dir=base))
    try:
        seed = work / "seed"
        seed.mkdir()
        (seed / "src").mkdir()
        (seed / "build").mkdir()
        (seed / "tests").mkdir()
        (seed / "output").mkdir()
        (seed / "node_modules" / ".bin").mkdir(parents=True)
        (seed / "src" / "app.ts").write_text("export const x = 1;\n", encoding="utf-8")
        (seed / "build" / "app.js").write_text("exports.x = 0;\n", encoding="utf-8")
        (seed / "tests" / "app.test.ts").write_text("// test\n", encoding="utf-8")
        (seed / "output" / "leads.json").write_text('{"leads": []}\n', encoding="utf-8")

        tsc = seed / "node_modules" / ".bin" / "tsc"
        tsc.write_text(
            f"#!{sys.executable}\n"
            "src = open('src/app.ts').read()\n"
            "open('build/app.js', 'w').write('// compiled\\n' + src)\n",
            encoding="utf-8",
        )
        tsc.chmod(0o755)

        vitest = seed / "node_modules" / ".bin" / "vitest"
        if shutil.which("node") is not None:
            vitest.write_text(
                "#!/usr/bin/env node\n"
                "const fs = require('fs');\n"
                "fs.readFileSync('build/app.js', 'utf8');\n"
                "fs.readFileSync('tests/app.test.ts', 'utf8');\n"
                "console.log(' ✓ tests/app.test.ts > works 2ms');\n"
                "console.log(' Test Files  1 passed (1)');\n"
                "console.log(' Duration  15ms');\n",
                encoding="utf-8",
            )
        else:
            vitest.write_text(
                f"#!{sys.executable}\n"
                "open('build/app.js').read()\n"
                "open('tests/app.test.ts').read()\n"
                "print(' ✓ tests/app.test.ts > works 2ms')\n"
                "print(' Test Files  1 passed (1)')\n"
                "print(' Duration  15ms')\n",
                encoding="utf-8",
            )
        vitest.chmod(0o755)

        submit = seed / "node_modules" / ".bin" / "submit"
        submit.write_text(
            f"#!{sys.executable}\n"
            "open('output/leads.json').read()\n"
            "print('submitted')\n",
            encoding="utf-8",
        )
        submit.chmod(0o755)

        db_path = work / "pf-state" / "store.sqlite3"
        mountpoint = work / "mnt"
        reg = _make_registry()
        with Store.initialize(db_path, seed, origin="wp2-submit", plugins=reg) as store:
            store.dispatch("w1", worker_id="w1")

        with MountedSession(db_path, "w1", mountpoint) as mounted, Store(db_path, plugins=reg) as store:
            rec = ActivityRecorder(store, "w1", boundary=mounted, plugins=reg)

            cmd = "./node_modules/.bin/tsc && ./node_modules/.bin/vitest run && ./node_modules/.bin/submit"
            scope = rec.begin_activity(cmd, ".")
            obs_res = run_observed_command(
                ["/bin/sh", "-c", cmd],
                host_trace_path=work / "submit.jsonl",
                trace_bin=built_pf_trace,
                cwd=mountpoint,
                workspace_root=mountpoint,
                budget=TimeoutBudget(command_timeout_sec=15.0),
            )
            assert obs_res.returncode == 0, obs_res.stderr.decode("utf-8", "replace")

            act_rec = rec.finish_activity(
                scope,
                observation=obs_res.observation,
                events=obs_res.events,
                exit_code=obs_res.returncode,
                workspace_root=mountpoint,
                stdout=obs_res.stdout.decode("utf-8", "replace"),
                stderr=obs_res.stderr.decode("utf-8", "replace"),
            )
            assert act_rec.test_result is not None
            assert len(act_rec.test_result.cases) == 1
            tg = act_rec.test_result.cases[0].test_group
            assert tg is not None

            ti = store.get_test_inputs(act_rec.act_id)
            assert tg in ti
            assert "src/app.ts" in ti[tg]  # Transitive Rule 4 closure from tsc!
            assert "tests/app.test.ts" in ti[tg]
            assert "output/leads.json" not in ti[tg]  # Strictly isolated from submit!

            # 1. Editing `output/leads.json` MUST NOT make vitest stale or show up in `pf impact`!
            (mountpoint / "output" / "leads.json").write_text('{"leads": [{"id": 1}]}\n', encoding="utf-8")
            engine = StalenessEngine(store, "w1")
            rep1 = engine.analyze()
            assert rep1.stale_tests == ()
            imp1 = engine.impact(["output/leads.json"])
            assert imp1.stale_tests == ()
            assert imp1.fresh_tests == ()

            # 2. Editing `src/app.ts` MUST immediately make vitest stale!
            (mountpoint / "src" / "app.ts").write_text("export const x = 2;\n", encoding="utf-8")
            rep2 = engine.analyze()
            assert [t.nodeid for t in rep2.stale_tests] == ["tests/app.test.ts::works"]
            assert {d.input_path for d in rep2.stale_tests[0].direct_drifts} == {"src/app.ts"}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_real_multi_framework_pytest_and_vitest_in_one_command(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    """`pytest && vitest` in ONE command persists two separate `test_group`s and two frameworks."""
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "src").mkdir()
    (seed / "tests").mkdir()
    (seed / "bin").mkdir()
    (seed / "src" / "py_mod.py").write_text("A = 1\n", encoding="utf-8")
    (seed / "tests" / "test_py.py").write_text("# py test\n", encoding="utf-8")
    (seed / "src" / "js_mod.ts").write_text("export const B = 1;\n", encoding="utf-8")
    (seed / "tests" / "js.test.ts").write_text("// js test\n", encoding="utf-8")

    py_bin = seed / "bin" / "pytest"
    py_bin.write_text(
        f"#!{sys.executable}\n"
        "open('src/py_mod.py').read()\n"
        "open('tests/test_py.py').read()\n"
        "print('tests/test_py.py::test_one PASSED')\n",
        encoding="utf-8",
    )
    py_bin.chmod(0o755)

    js_bin = seed / "bin" / "vitest"
    if shutil.which("node") is not None:
        js_bin.write_text(
            "#!/usr/bin/env node\n"
            "const fs = require('fs');\n"
            "fs.readFileSync('src/js_mod.ts', 'utf8');\n"
            "fs.readFileSync('tests/js.test.ts', 'utf8');\n"
            "console.log(' ✓ tests/js.test.ts > handles js 1ms');\n"
            "console.log(' Test Files  1 passed (1)');\n"
            "console.log(' Duration  10ms');\n",
            encoding="utf-8",
        )
    else:
        js_bin.write_text(
            f"#!{sys.executable}\n"
            "open('src/js_mod.ts').read()\n"
            "open('tests/js.test.ts').read()\n"
            "print(' ✓ tests/js.test.ts > handles js 1ms')\n"
            "print(' Test Files  1 passed (1)')\n"
            "print(' Duration  10ms')\n",
            encoding="utf-8",
        )
    js_bin.chmod(0o755)

    db_path = tmp_path / "pf-state" / "store.sqlite3"
    reg = _make_registry()
    with Store.initialize(db_path, seed, origin="wp2-multi-fw", plugins=reg) as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view, plugins=reg)

        cmd = "./bin/pytest -v && ./bin/vitest run"
        scope = rec.begin_activity(cmd, ".")
        obs_res = run_observed_command(
            ["/bin/sh", "-c", cmd],
            host_trace_path=tmp_path / "multi.jsonl",
            trace_bin=built_pf_trace,
            cwd=seed,
            workspace_root=seed,
            budget=TimeoutBudget(command_timeout_sec=15.0),
        )
        assert obs_res.returncode == 0
        act_rec = rec.finish_activity(
            scope,
            observation=obs_res.observation,
            events=obs_res.events,
            exit_code=obs_res.returncode,
            workspace_root=seed,
            stdout=obs_res.stdout.decode("utf-8", "replace"),
            stderr=obs_res.stderr.decode("utf-8", "replace"),
        )
        assert act_rec.test_result is not None
        by_nid = {c.nodeid: c for c in act_rec.test_result.cases}
        assert set(by_nid) == {"tests/test_py.py::test_one", "tests/js.test.ts::handles js"}
        assert by_nid["tests/test_py.py::test_one"].framework == "pytest"
        assert by_nid["tests/js.test.ts::handles js"].framework == "vitest"
        assert by_nid["tests/test_py.py::test_one"].test_group != by_nid["tests/js.test.ts::handles js"].test_group

        # Edit ONLY `src/js_mod.ts` -> ONLY vitest test is stale; pytest test stays FRESH!
        _write_view_file(view, "src/js_mod.ts", b"export const B = 2;\n")
        rep1 = StalenessEngine(store, "w1").analyze()
        assert [(t.framework, t.nodeid) for t in rep1.stale_tests] == [("vitest", "tests/js.test.ts::handles js")]

        # Edit `src/py_mod.py` -> NOW both are stale with their respective frameworks!
        _write_view_file(view, "src/py_mod.py", b"A = 2\n")
        rep2 = StalenessEngine(store, "w1").analyze()
        assert {(t.framework, t.nodeid) for t in rep2.stale_tests} == {
            ("pytest", "tests/test_py.py::test_one"),
            ("vitest", "tests/js.test.ts::handles js"),
        }


def test_real_post_test_same_command_edit_staleness_vs_pre_test_edit(
    built_pf_trace: Path,
) -> None:
    """Real `libfuse3` + `pf-trace`: `test && sed -i` marks STALE; `sed -i && test` stays FRESH."""
    if not (shutil.which("fusermount3") and Path("/dev/fuse").exists()):
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")

    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pf-wp2-post-edit-", dir=base))
    try:
        seed = work / "seed"
        seed.mkdir()
        (seed / "src").mkdir()
        (seed / "tests").mkdir()
        (seed / "bin").mkdir()
        (seed / "src" / "app.py").write_text("VER = 'v1'\n", encoding="utf-8")
        (seed / "tests" / "test_app.py").write_text("# test\n", encoding="utf-8")
        py_bin = seed / "bin" / "pytest"
        py_bin.write_text(
            f"#!{sys.executable}\n"
            "open('src/app.py').read()\n"
            "open('tests/test_app.py').read()\n"
            "print('tests/test_app.py::test_ver PASSED')\n",
            encoding="utf-8",
        )
        py_bin.chmod(0o755)

        db_path = work / "pf-state" / "store.sqlite3"
        mountpoint = work / "mnt"
        reg = _make_registry()
        with Store.initialize(db_path, seed, origin="wp2-post-edit", plugins=reg) as store:
            store.dispatch("w1", worker_id="w1")

        with MountedSession(db_path, "w1", mountpoint) as mounted, Store(db_path, plugins=reg) as store:
            rec = ActivityRecorder(store, "w1", boundary=mounted, plugins=reg)

            # Case 1: test FIRST, THEN `sed -i` edits `src/app.py` in the SAME command -> STALE!
            cmd1 = "./bin/pytest -v && sleep 0.02 && sed -i 's/v1/v2/' src/app.py"
            s1 = rec.begin_activity(cmd1, ".")
            obs1 = run_observed_command(
                ["/bin/sh", "-c", cmd1],
                host_trace_path=work / "post_edit.jsonl",
                trace_bin=built_pf_trace,
                cwd=mountpoint,
                workspace_root=mountpoint,
                budget=TimeoutBudget(command_timeout_sec=15.0),
            )
            assert obs1.returncode == 0, obs1.stderr.decode("utf-8", "replace")
            rec.finish_activity(
                s1,
                observation=obs1.observation,
                events=obs1.events,
                exit_code=obs1.returncode,
                workspace_root=mountpoint,
                stdout=obs1.stdout.decode("utf-8", "replace"),
                stderr=obs1.stderr.decode("utf-8", "replace"),
            )
            rep1 = StalenessEngine(store, "w1").analyze()
            assert [t.nodeid for t in rep1.stale_tests] == ["tests/test_app.py::test_ver"]
            assert [
                (d.input_path, d.built_from_version, d.built_from_is_draft, d.current_version, d.is_draft)
                for d in rep1.stale_tests[0].direct_drifts
            ] == [("src/app.py", 1, False, 1, True)]

            # Case 2: `sed -i` edits `src/app.py` FIRST, THEN test runs in the SAME command -> FRESH!
            cmd2 = "sed -i 's/v2/v3/' src/app.py && sleep 0.02 && ./bin/pytest -v"
            s2 = rec.begin_activity(cmd2, ".")
            obs2 = run_observed_command(
                ["/bin/sh", "-c", cmd2],
                host_trace_path=work / "pre_edit.jsonl",
                trace_bin=built_pf_trace,
                cwd=mountpoint,
                workspace_root=mountpoint,
                budget=TimeoutBudget(command_timeout_sec=15.0),
            )
            assert obs2.returncode == 0, obs2.stderr.decode("utf-8", "replace")
            rec.finish_activity(
                s2,
                observation=obs2.observation,
                events=obs2.events,
                exit_code=obs2.returncode,
                workspace_root=mountpoint,
                stdout=obs2.stdout.decode("utf-8", "replace"),
                stderr=obs2.stderr.decode("utf-8", "replace"),
            )
            rep2 = StalenessEngine(store, "w1").analyze()
            assert rep2.stale_tests == ()
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_mid_command_pf_sync_then_test_then_edit_version_resolution(tmp_path: Path) -> None:
    """`pf sync && npm test && edit`: `pf_test_inputs` resolves `src/shared.ts` to the synced v2
    at `unit.ended_ns`, so the post-test edit to v3 reports drift `v2 -> v3`!"""
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "src").mkdir()
    (seed / "tests").mkdir()
    (seed / "src" / "shared.ts").write_text("export const V = 1;\n", encoding="utf-8")
    (seed / "tests" / "shared.test.ts").write_text("// test\n", encoding="utf-8")

    db_path = tmp_path / "pf-state" / "store.sqlite3"
    reg = _make_registry()
    with Store.initialize(db_path, seed, origin="wp2-sync", plugins=reg) as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        view1 = View(store, "w1")
        view2 = View(store, "w2")

        # Peer w2 publishes src/shared.ts@v2 to trunk.
        _write_view_file(view2, "src/shared.ts", b"export const V = 2;\n")
        store.publish_trunk("w2", "peer update v2")

        rec1 = ActivityRecorder(store, "w1", boundary=view1, plugins=reg)
        scope = rec1.begin_activity("pf sync && npx vitest run && sed -i 's/2/3/' src/shared.ts", ".")

        # Step 1 (mid-command): w1 syncs -> pulls src/shared.ts@v2!
        time.sleep(0.01)
        sync(store, "w1", boundary=view1)
        t_after_sync = time.time_ns()

        # Step 2 (mid-command): vitest runs AFTER sync, reading src/shared.ts (v2) and exiting at t_test_end.
        time.sleep(0.01)
        t_test_start = time.time_ns()
        t_test_read = t_test_start + 1_000_000
        t_test_end = t_test_start + 5_000_000

        # Step 3 (mid-command): sed edits src/shared.ts to v3 AFTER vitest exited!
        time.sleep(0.02)
        t_sed_start = max(time.time_ns(), t_test_end + 10_000_000)
        _write_view_file(view1, "src/shared.ts", b"export const V = 3;\n")
        t_sed_end = max(time.time_ns(), t_sed_start + 5_000_000)

        events = [
            _ev(TraceEventKind.CMD_START, t_after_sync - 1_000_000, 100, ppid=1),
            _ev(
                TraceEventKind.EXEC,
                t_test_start,
                101,
                ppid=100,
                path="/usr/local/bin/node",
                cwd="/app",
                extra={"unit_seq": 1, "argv": ["node", "/app/node_modules/.bin/vitest", "run"]},
            ),
            _ev(TraceEventKind.OPEN, t_test_read, 101, ppid=100, path="/app/src/shared.ts", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, t_test_read + 100, 101, ppid=100, path="/app/tests/shared.test.ts", mode=AccessMode.READ),
            _ev(TraceEventKind.PROC_EXIT, t_test_end, 101, ppid=100, exit_code=0),
            _ev(
                TraceEventKind.EXEC,
                t_sed_start,
                102,
                ppid=100,
                path="/usr/bin/sed",
                cwd="/app",
                extra={"unit_seq": 2, "argv": ["sed", "-i", "s/2/3/", "src/shared.ts"]},
            ),
            _ev(TraceEventKind.OPEN, t_sed_start + 500_000, 102, ppid=100, path="/app/src/shared.ts", mode=AccessMode.READ_WRITE),
            _ev(TraceEventKind.PROC_EXIT, t_sed_end, 102, ppid=100, exit_code=0),
            _ev(TraceEventKind.PROC_EXIT, t_sed_end + 100, 100, ppid=1, exit_code=0),
        ]
        stdio = [
            StdioWriteFrame(
                unit_seq=1,
                fd=1,
                dev=1,
                ino=10,
                ts_ns=t_test_read + 500,
                data=b" \xe2\x9c\x93 tests/shared.test.ts > reads v2 2ms\n Test Files  1 passed (1)\n Duration  5ms\n",
            )
        ]
        obs = summarize_trace(events, workspace_root="/app", stdio_frames=stdio)
        act_rec = rec1.finish_activity(
            scope,
            observation=obs,
            events=events,
            exit_code=0,
            workspace_root="/app",
        )
        assert act_rec.test_result is not None
        case = act_rec.test_result.cases[0]
        assert case.test_group is not None
        assert case.test_ended_ns == t_test_end

        # Verify `pf_test_inputs` recorded version 2 (synced version), NOT v1 and NOT v3!
        ti = store.get_test_inputs(act_rec.act_id)
        v2_id = store.db.execute("SELECT id FROM versions WHERE path='src/shared.ts' AND version=2").fetchone()[0]
        assert ti[case.test_group]["src/shared.ts"] == v2_id

        # StalenessEngine reports exact drift `v2 -> v3`!
        rep = StalenessEngine(store, "w1").analyze()
        assert [t.nodeid for t in rep.stale_tests] == ["tests/shared.test.ts::reads v2"]
        assert [
            (d.input_path, d.built_from_version, d.built_from_is_draft, d.current_version, d.is_draft)
            for d in rep.stale_tests[0].direct_drifts
        ] == [("src/shared.ts", 2, False, 1, True)]


# ---------------------------------------------------------------------------
# 5. Schema contract, legacy DB read-only fallback & idempotent migration
# ---------------------------------------------------------------------------


def test_pf_test_inputs_not_in_required_tables_and_legacy_db_compat(tmp_path: Path) -> None:
    assert "pf_test_inputs" not in STORE_REQUIRED_TABLES
    assert set(STORE_REQUIRED_TABLES) == {"events", "versions", "activities", "pf_dead_ends"}

    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "app.py").write_text("X = 1\n", encoding="utf-8")
    (seed / "test_app.py").write_text("def test_x(): assert True\n", encoding="utf-8")

    db_path = tmp_path / "pf-state" / "store.sqlite3"
    reg = _make_registry()
    with Store.initialize(db_path, seed, origin="wp2-legacy", plugins=reg) as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view, plugins=reg)
        scope = rec.begin_activity("pytest -v", ".")
        from pf_core.observer import CommandObservation

        rec.finish_activity(
            scope,
            observation=CommandObservation(read_paths=("app.py", "test_app.py"), exit_code=0),
            stdout="test_app.py::test_x PASSED\n",
        )
        _write_view_file(view, "app.py", b"X = 2\n")

    # Simulate legacy DB pre-WP-2 (drop pf_test_inputs, recreate pf_activity_test_cases without new cols).
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("DROP TABLE pf_test_inputs")
        conn.execute(
            """
            CREATE TABLE pf_activity_test_cases_old(
                act_id TEXT NOT NULL REFERENCES activities(act_id),
                framework TEXT NOT NULL,
                nodeid TEXT NOT NULL,
                status TEXT NOT NULL,
                duration_ms INTEGER,
                message_head TEXT,
                file_path TEXT,
                PRIMARY KEY(act_id, nodeid)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO pf_activity_test_cases_old
            SELECT act_id, framework, nodeid, status, duration_ms, message_head, file_path
            FROM pf_activity_test_cases
            """
        )
        conn.execute("DROP TABLE pf_activity_test_cases")
        conn.execute("ALTER TABLE pf_activity_test_cases_old RENAME TO pf_activity_test_cases")
        conn.commit()
    finally:
        conn.close()

    # 1. Read-only open on legacy DB works cleanly and falls back to `pf_activity_reads`.
    with Store(db_path, read_only=True) as ro:
        tables = {r[0] for r in ro.db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "pf_test_inputs" not in tables
        res = ro.get_activity_test_cases("a1")
        assert res is not None and [c.nodeid for c in res.cases] == ["test_app.py::test_x"]
        rep = StalenessEngine(ro, "w1").analyze()
        assert [t.nodeid for t in rep.stale_tests] == ["test_app.py::test_x"]

    # 2. Writable reopen idempotently creates `pf_test_inputs` and adds `test_group` & `test_ended_ns`.
    with Store(db_path) as rw:
        tables = {r[0] for r in rw.db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "pf_test_inputs" in tables
        cols = {str(r["name"]) for r in rw.db.execute("PRAGMA table_info(pf_activity_test_cases)").fetchall()}
        assert {"test_group", "test_ended_ns"}.issubset(cols)
        rep2 = StalenessEngine(rw, "w1").analyze()
        assert [t.nodeid for t in rep2.stale_tests] == ["test_app.py::test_x"]


# ---------------------------------------------------------------------------
# 6. Read-only offline replay against frozen PF-003 & PF-004 traces (if present)
# ---------------------------------------------------------------------------


def test_readonly_offline_replay_frozen_pf003_and_pf004() -> None:
    pf003 = HISTORICAL_RUNS_ROOT / "TB4-R2-3.2-PF-003"
    pf004 = HISTORICAL_RUNS_ROOT / "TB4-R2-3.2-PF-004"
    if not pf003.is_dir() and not pf004.is_dir():
        pytest.skip("frozen PF-003 and PF-004 runs not present on host")

    reg = get_default_registry()

    if pf003.is_dir():
        a31_matches = sorted((pf003 / "workers" / "w2" / "pf-trace").glob("a31-*.jsonl"))
        if a31_matches:
            obs = load_command_observation(a31_matches[0], workspace_root="/app")
            # Shebang dual-exec on `/app/node_modules/.bin/vitest` -> `/usr/local/bin/node` must mark
            # the `.bin/vitest` exec non-terminal and `/usr/local/bin/node` terminal!
            vitest_shim = [u for u in obs.exec_units if u.exec_path.endswith("/node_modules/.bin/vitest")]
            assert vitest_shim and all(not u.is_terminal for u in vitest_shim)
            terminal_nodes = [u for u in obs.exec_units if u.is_terminal and u.exec_path.endswith("/node")]
            assert terminal_nodes
            # At least one terminal node unit (vitest) should have workspace test reads in its causal closure.
            assert any(any("tests/" in p for p in u.causal_read_paths) for u in terminal_nodes)

        db3 = pf003 / "pf-state" / "store.sqlite3"
        if db3.is_file():
            with Store(db3, read_only=True) as ro:
                for row in ro.db.execute("SELECT id FROM sessions").fetchall():
                    rep = StalenessEngine(ro, str(row["id"])).analyze()
                    assert isinstance(rep.stale_tests, tuple)

    if pf004.is_dir():
        a31_matches = sorted((pf004 / "workers" / "w2" / "pf-trace").glob("a31-*.jsonl"))
        if a31_matches:
            obs4 = load_command_observation(a31_matches[0], workspace_root="/app")
            assert obs4.exec_units
            # Legacy pre-WP-1 trace has no argv -> fallback shell matching with fixed `npm exec --` still parses!
            vitest_sample = (
                " ✓ src/lib/normalizeLead.test.ts (10 tests) 12ms\n"
                " Test Files  1 passed (1)\n"
                " Duration  200ms\n"
            )
            parsed4 = reg.parse_test_activity(
                TestParseContext(
                    act_id="a31",
                    cmd="npm exec -- vitest run src/lib/normalizeLead.test.ts --maxWorkers=2 --minWorkers=1; pf status",
                    cwd=".",
                    stdout=vitest_sample,
                    exec_units=obs4.exec_units,
                    has_stdio_capture=False,
                )
            )
            assert parsed4 is not None
            assert parsed4.framework == "vitest"
            assert any(c.nodeid == "src/lib/normalizeLead.test.ts" for c in parsed4.cases)

        db4 = pf004 / "pf-state" / "store.sqlite3"
        if db4.is_file():
            with Store(db4, read_only=True) as ro:
                for row in ro.db.execute("SELECT id FROM sessions").fetchall():
                    rep = StalenessEngine(ro, str(row["id"])).analyze()
                    assert isinstance(rep.stale_tests, tuple)
