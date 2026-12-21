"""WP-3 Part 2 tests: read-only in-flight exited test unit overlay in StalenessEngine.

Covers:
1. Real `libfuse3` (`MountedSession`) + real `pf-trace` + real C11 `pf` binary + real
   `PFRpcServer` AF_UNIX RPC + dual `ValidationRunner` (`tool_runner` + `rpc_runner`) E2E:
   - `pytest ... && pf check && pf status`: immediate fresh overlay, 0 SQLite rows during RPC,
     0 false `pf_stale_notice_events`, exact committed rows after shell exit.
   - Real multi-threaded `node` Vitest-like runner + `pf check`.
   - `pytest ... && <edit src> && pf check` (post-test edit stays STALE) &
     `<edit src> && pytest ... && pf check` (pre-test edit is FRESH).
   - `failing_pytest || pf check` (both case-level FAIL and collection ERROR: never treated as fresh pass).
   - `pf sync && pytest ... && pf check` (mid-command sync -> FRESH) &
     `pytest ... && pf sync && pf check` (post-test sync -> STALE).
2. Unit & edge cases:
   - Still-running units (including multi-threaded worker-thread exit with leader still alive)
     are NEVER overlaid.
   - Committed DB rows (`ended_ns IS NOT NULL`) always win over `active_trace`.
   - Untraced / missing-trace enclosing in-flight activity emits `(in-flight)` +
     `note: enclosing activity aN is still running`; traced activity omits the note.
   - Truncated/partial trailing JSONL line (including broken UTF-8) & partial `.stdio` tail
     frame parse gracefully with zero crashes, including against a `read_only=True` Store.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from pf_core.active_trace import ActiveTraceEntry, active_trace_scope
from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import format_check_text, format_status_text
from pf_core.contracts import PF_TRACE_SCHEMA_VERSION, AccessMode, RpcRequestFrame, RpcResponseFrame, TraceEventKind
from pf_core.mount import MountedSession
from pf_core.observer import _STDIO_FRAME_HEADER, PF_STDIO_MAGIC, parse_trace_lines
from pf_core.plugin_api import TestCaseStatus
from pf_core.publication import publish
from pf_core.rpc import PFRpcServer
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_runner.host_loop import _run_traced_shell

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
PF_BIN = NATIVE_DIR / "build" / "pf"
PF_TRACE_BIN = NATIVE_DIR / "build" / "pf-trace"
NODE_BIN = shutil.which("node")


@pytest.fixture(scope="module")
def built_native_bins() -> tuple[Path, Path]:
    if not (PF_BIN.is_file() and PF_TRACE_BIN.is_file()):
        res = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"make failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert PF_BIN.is_file()
    assert PF_TRACE_BIN.is_file()
    return PF_BIN, PF_TRACE_BIN


def _make_seed_project(root: Path) -> Path:
    seed = root / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "src" / "__init__.py").write_text("", encoding="utf-8")
    (seed / "src" / "math_ops.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (seed / "tests" / "test_math.py").write_text(
        "from src.math_ops import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    return seed


def _make_node_vitest_seed(root: Path) -> Path:
    seed = root / "seed_js"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "node_modules" / ".bin").mkdir(parents=True)
    (seed / "src" / "calc.js").write_text("module.exports = { mul: (a, b) => a * b };\n", encoding="utf-8")
    (seed / "tests" / "calc.test.js").write_text(
        "const { mul } = require('../src/calc.js');\n"
        "if (mul(3, 4) !== 12) process.exit(1);\n",
        encoding="utf-8",
    )
    vitest_script = seed / "node_modules" / ".bin" / "vitest"
    vitest_script.write_text(
        "const fs = require('fs');\n"
        "const path = require('path');\n"
        "const src = fs.readFileSync(path.join(process.cwd(), 'src/calc.js'), 'utf8');\n"
        "const testPath = path.join(process.cwd(), 'tests/calc.test.js');\n"
        "fs.readFileSync(testPath, 'utf8');\n"
        "require(testPath);\n"
        "process.stdout.write(' ✓ tests/calc.test.js > multiplies numbers 2ms\\n\\n"
        " Test Files  1 passed (1)\\n Tests  1 passed (1)\\n Duration  12ms\\n');\n",
        encoding="utf-8",
    )
    return seed


class _SpyRpcDispatcher:
    """Wraps `PFCliDispatcher` to capture SQLite state and responses DURING live RPC calls."""

    def __init__(self, inner: PFCliDispatcher, inspect_store: Store) -> None:
        self.inner = inner
        self.inspect_store = inspect_store
        self.calls: list[dict[str, Any]] = []

    def dispatch_request(
        self,
        req: RpcRequestFrame,
        *,
        cancel_event: Any = None,
    ) -> RpcResponseFrame:
        resp = self.inner.dispatch_request(req, cancel_event=cancel_event)
        tc_count = 0
        ti_count = 0
        if req.attempt_id:
            tc_count = int(
                self.inspect_store.db.execute(
                    "SELECT COUNT(*) FROM pf_activity_test_cases WHERE act_id = ?",
                    (req.attempt_id,),
                ).fetchone()[0]
            )
            ti_count = int(
                self.inspect_store.db.execute(
                    "SELECT COUNT(*) FROM pf_test_inputs WHERE act_id = ?",
                    (req.attempt_id,),
                ).fetchone()[0]
            )
        self.calls.append(
            {
                "argv": req.argv,
                "attempt_id": req.attempt_id,
                "exit_code": resp.exit_code,
                "stdout": resp.stdout,
                "stderr": resp.stderr,
                "db_test_cases_during_rpc": tc_count,
                "db_test_inputs_during_rpc": ti_count,
            }
        )
        return resp


@contextmanager
def _dual_runner_fuse_env(
    tmp_path: Path,
    seed: Path,
    *,
    extra_sessions: tuple[str, ...] = (),
) -> Iterator[dict[str, Any]]:
    """Mount a real libfuse3 session with separate `tool_runner` + `rpc_runner` and real `PFRpcServer`."""
    db_path = tmp_path / "state" / "store.sqlite3"
    mp = tmp_path / "mnt"
    trace_dir = tmp_path / "traces"
    sock_path = tmp_path / "rpc" / "pf.sock"

    with Store.initialize(db_path, seed, origin="wp3-e2e") as init_store:
        init_store.dispatch("w1", worker_id="w1")
        for sess in extra_sessions:
            init_store.dispatch(sess, worker_id=sess)

    tool_store = Store(db_path)
    rpc_store = Store(db_path)
    try:
        with MountedSession(db_path, "w1", mp) as mounted:
            tool_runner = ValidationRunner(tool_store, "w1", mp, boundary=mounted, trace_dir=trace_dir)
            rpc_runner = ValidationRunner(rpc_store, "w1", mp, boundary=mounted, trace_dir=trace_dir)
            cli = PFCliDispatcher(rpc_runner)
            spy = _SpyRpcDispatcher(cli, rpc_store)
            with PFRpcServer(sock_path, dispatcher=spy):
                yield {
                    "db_path": db_path,
                    "mp": mp,
                    "trace_dir": trace_dir,
                    "sock_path": sock_path,
                    "mounted": mounted,
                    "tool_store": tool_store,
                    "rpc_store": rpc_store,
                    "tool_runner": tool_runner,
                    "rpc_runner": rpc_runner,
                    "cli": cli,
                    "spy": spy,
                }
    finally:
        tool_store.close()
        rpc_store.close()


def _run_shell_in_env(
    env: dict[str, Any],
    pf_trace_bin: Path,
    command: str,
) -> dict[str, Any]:
    exports = (
        f"export PF_RPC_SOCK={shlex.quote(str(env['sock_path']))} "
        f"PF_SESSION_ID=w1 PF_WORKER_ID=w1 "
        f"PYTHONPATH={shlex.quote(str(env['mp']))}"
    )
    return _run_traced_shell(
        (),
        "/bin/sh",
        f"{exports}; {command}",
        trace_bin=str(pf_trace_bin),
        host_trace_dir=env["trace_dir"],
        container_trace_dir=None,
        workspace_root=str(env["mp"]),
        cwd=env["mp"],
        activity_recorder=env["tool_runner"].recorder,
        expose_act_id=True,
    )


def _write_view_file(view: View, relpath: str, content: bytes) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, os.getpid())
    except OSError:
        fh = view.create(relpath, 0o100644, os.getpid())
    view.write(fh, content, 0, os.getpid())
    view.flush(fh, os.getpid())
    view.release(fh, os.getpid())


def _pack_stdio_frame(unit_seq: int, fd: int, dev: int, ino: int, ts_ns: int, data: bytes) -> bytes:
    return _STDIO_FRAME_HEADER.pack(unit_seq, fd, dev, ino, ts_ns, len(data)) + data


# ---------------------------------------------------------------------------
# 1. Real libfuse3 + pf-trace + C11 pf + PFRpcServer + dual ValidationRunner E2E
# ---------------------------------------------------------------------------


def test_e2e_dual_runner_pytest_and_pf_check_status_live_overlay(
    built_native_bins: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """`pytest && pf check && pf status` sees fresh tests immediately with 0 SQLite writes during RPC."""
    pf_bin, pf_trace_bin = built_native_bins
    seed = _make_seed_project(tmp_path)

    with _dual_runner_fuse_env(tmp_path, seed) as env:
        mp: Path = env["mp"]
        rpc_runner: ValidationRunner = env["rpc_runner"]
        rpc_store: Store = env["rpc_store"]
        spy: _SpyRpcDispatcher = env["spy"]

        # 1. Baseline passing test run (`a1`).
        r1 = _run_shell_in_env(env, pf_trace_bin, f"{shlex.quote(sys.executable)} -m pytest -v tests/test_math.py")
        assert r1["exit_code"] == 0, r1
        assert rpc_runner.check().is_fresh

        # 2. Modify `src/math_ops.py` -> `test_add` becomes STALE.
        (mp / "src" / "math_ops.py").write_text("def add(a, b):\n    return (a + b) + 0\n", encoding="utf-8")
        stale_rep = rpc_runner.check()
        assert [t.nodeid for t in stale_rep.staleness.stale_tests] == ["tests/test_math.py::test_add"]

        # 3. Compound traced shell: `pytest ... && pf check && pf status`.
        spy.calls.clear()
        cmd = (
            f"{shlex.quote(sys.executable)} -m pytest -v tests/test_math.py "
            f"&& {shlex.quote(str(pf_bin))} check "
            f"&& {shlex.quote(str(pf_bin))} status"
        )
        r2 = _run_shell_in_env(env, pf_trace_bin, cmd)
        assert r2["exit_code"] == 0, r2
        act_id = r2["act_id"]

        assert len(spy.calls) == 2
        check_call, status_call = spy.calls

        # Both RPC calls arrived with enclosing `attempt_id == act_id`.
        assert check_call["attempt_id"] == act_id
        assert status_call["attempt_id"] == act_id
        assert check_call["exit_code"] == 0
        assert status_call["exit_code"] == 0

        # Fresh immediately during live RPC, without enclosing-activity warning clutter!
        assert "check: fresh" in check_call["stdout"]
        assert "stale_tests: 0" in check_call["stdout"]
        assert f"note: enclosing activity {act_id} is still running" not in check_call["stdout"]
        assert "stale_tests: 0" in status_call["stdout"]
        assert f"note: enclosing activity {act_id} is still running" not in status_call["stdout"]

        # CRITICAL (VISION.md single source of truth): 0 rows written to SQLite DURING RPC!
        assert check_call["db_test_cases_during_rpc"] == 0
        assert check_call["db_test_inputs_during_rpc"] == 0
        assert status_call["db_test_cases_during_rpc"] == 0
        assert status_call["db_test_inputs_during_rpc"] == 0

        # Zero false stale notices recorded for `act_id`!
        notice_cnt = int(
            rpc_store.db.execute(
                "SELECT COUNT(*) FROM pf_stale_notice_events WHERE attempt_id = ?",
                (act_id,),
            ).fetchone()[0]
        )
        assert notice_cnt == 0

        # AFTER shell exit, `finish_activity()` committed exact test cases & test inputs to SQLite!
        committed_cases = rpc_store.get_activity_test_cases(act_id)
        assert committed_cases is not None
        assert [(c.nodeid, c.status) for c in committed_cases.cases] == [
            ("tests/test_math.py::test_add", TestCaseStatus.PASS)
        ]
        committed_ti = rpc_store.get_test_inputs(act_id)
        assert committed_ti
        assert any("src/math_ops.py" in paths for paths in committed_ti.values())
        assert rpc_runner.check().is_fresh

        # 4. Also verify `ValidationRunner.run()` registration path across dual runners!
        tool_runner: ValidationRunner = env["tool_runner"]
        (mp / "src" / "math_ops.py").write_text("def add(a, b):\n    return (a + b) + 0 + 0\n", encoding="utf-8")
        assert len(rpc_runner.check().staleness.stale_tests) == 1
        spy.calls.clear()
        run_res = tool_runner.run(
            f"{shlex.quote(sys.executable)} -m pytest -v tests/test_math.py && {shlex.quote(str(pf_bin))} check",
            extra_env={
                "PF_RPC_SOCK": str(env["sock_path"]),
                "PF_SESSION_ID": "w1",
                "PF_WORKER_ID": "w1",
                "PYTHONPATH": str(mp),
            },
        )
        assert run_res.returncode == 0
        assert len(spy.calls) == 1
        assert spy.calls[0]["attempt_id"] == run_res.act_id
        assert "check: fresh" in spy.calls[0]["stdout"]
        assert spy.calls[0]["db_test_cases_during_rpc"] == 0
        assert spy.calls[0]["db_test_inputs_during_rpc"] == 0
        assert rpc_store.get_activity_test_cases(run_res.act_id) is not None


@pytest.mark.skipif(NODE_BIN is None, reason="node binary not installed")
def test_e2e_dual_runner_vitest_node_wrapper_and_pf_check(
    built_native_bins: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Real multi-threaded `node` Vitest-like runner + `pf check` overlays fresh results immediately."""
    assert NODE_BIN is not None
    pf_bin, pf_trace_bin = built_native_bins
    seed = _make_node_vitest_seed(tmp_path)

    with _dual_runner_fuse_env(tmp_path, seed) as env:
        mp: Path = env["mp"]
        rpc_runner: ValidationRunner = env["rpc_runner"]
        rpc_store: Store = env["rpc_store"]
        spy: _SpyRpcDispatcher = env["spy"]

        r1 = _run_shell_in_env(env, pf_trace_bin, f"{shlex.quote(NODE_BIN)} node_modules/.bin/vitest run")
        assert r1["exit_code"] == 0, r1
        assert rpc_runner.check().is_fresh

        (mp / "src" / "calc.js").write_text("module.exports = { mul: (a, b) => (a * b) * 1 };\n", encoding="utf-8")
        stale = rpc_runner.check()
        assert len(stale.staleness.stale_tests) == 1
        assert stale.staleness.stale_tests[0].framework == "vitest"

        spy.calls.clear()
        cmd = f"{shlex.quote(NODE_BIN)} node_modules/.bin/vitest run && {shlex.quote(str(pf_bin))} check"
        r2 = _run_shell_in_env(env, pf_trace_bin, cmd)
        assert r2["exit_code"] == 0, r2
        act_id = r2["act_id"]

        assert len(spy.calls) == 1
        call = spy.calls[0]
        assert call["attempt_id"] == act_id
        assert "check: fresh" in call["stdout"]
        assert "stale_tests: 0" in call["stdout"]
        assert call["db_test_cases_during_rpc"] == 0
        assert call["db_test_inputs_during_rpc"] == 0

        committed = rpc_store.get_activity_test_cases(act_id)
        assert committed is not None and committed.framework == "vitest"
        assert len(committed.cases) == 1


def test_e2e_dual_runner_post_test_edit_stale_and_pre_test_edit_fresh(
    built_native_bins: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """`pytest && edit && pf check` stays STALE; `edit && pytest && pf check` is FRESH."""
    pf_bin, pf_trace_bin = built_native_bins
    seed = _make_seed_project(tmp_path)

    with _dual_runner_fuse_env(tmp_path, seed) as env:
        rpc_runner: ValidationRunner = env["rpc_runner"]
        spy: _SpyRpcDispatcher = env["spy"]

        # 1. `pytest && edit src/math_ops.py && pf check --json` -> MUST stay STALE!
        spy.calls.clear()
        edit_after = (
            f"{shlex.quote(sys.executable)} -m pytest -v tests/test_math.py "
            f"&& {shlex.quote(sys.executable)} -c "
            f"\"open('src/math_ops.py', 'w').write('def add(a, b):\\n    return a + b + 0\\n')\" "
            f"&& {shlex.quote(str(pf_bin))} check --json"
        )
        r1 = _run_shell_in_env(env, pf_trace_bin, edit_after)
        assert r1["exit_code"] == 0, r1
        assert len(spy.calls) == 1
        payload1 = json.loads(spy.calls[0]["stdout"])
        assert payload1["fresh"] is False
        assert payload1["stale_test_count"] == 1
        assert payload1["stale_tests"][0]["nodeid"] == "tests/test_math.py::test_add"
        assert [
            (d["input_path"], d["built_from_version"], d["built_from_is_draft"], d["current_version"], d["is_draft"])
            for d in payload1["stale_tests"][0]["direct_drifts"]
        ] == [("src/math_ops.py", 1, False, None, True)]
        assert payload1["stale_tests"][0]["direct_drifts"][0]["pending"] is True
        assert spy.calls[0]["db_test_cases_during_rpc"] == 0

        # 2. `edit src/math_ops.py && pytest && pf check --json` -> MUST be FRESH!
        spy.calls.clear()
        edit_before = (
            f"{shlex.quote(sys.executable)} -c "
            f"\"open('src/math_ops.py', 'w').write('def add(a, b):\\n    return b + a\\n')\" "
            f"&& {shlex.quote(sys.executable)} -m pytest -v tests/test_math.py "
            f"&& {shlex.quote(str(pf_bin))} check --json"
        )
        r2 = _run_shell_in_env(env, pf_trace_bin, edit_before)
        assert r2["exit_code"] == 0, r2
        assert len(spy.calls) == 1
        payload2 = json.loads(spy.calls[0]["stdout"])
        assert payload2["fresh"] is True
        assert payload2["stale_test_count"] == 0
        assert spy.calls[0]["db_test_cases_during_rpc"] == 0
        assert rpc_runner.check().is_fresh


def test_e2e_dual_runner_failing_pytest_never_treated_as_fresh_pass(
    built_native_bins: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """`failing_pytest || pf check` records FAIL (never PASS), and collection crash keeps prior test STALE."""
    pf_bin, pf_trace_bin = built_native_bins
    seed = _make_seed_project(tmp_path)

    with _dual_runner_fuse_env(tmp_path, seed) as env:
        mp: Path = env["mp"]
        rpc_store: Store = env["rpc_store"]
        spy: _SpyRpcDispatcher = env["spy"]

        # Initial passing run (`a1`).
        r1 = _run_shell_in_env(env, pf_trace_bin, f"{shlex.quote(sys.executable)} -m pytest -v tests/test_math.py")
        assert r1["exit_code"] == 0, r1

        # Case A: Break logic (different byte size avoids same-second .pyc hit) -> `pytest` fails with case-level FAIL;
        # `pf impact` must show status='fail', NOT 'pass'.
        (mp / "src" / "math_ops.py").write_text("def add(a, b):\n    return (a - b) - 999\n", encoding="utf-8")
        spy.calls.clear()
        cmd_fail = (
            f"{shlex.quote(sys.executable)} -m pytest -v tests/test_math.py "
            f"|| {shlex.quote(str(pf_bin))} impact --json src/math_ops.py"
        )
        r2 = _run_shell_in_env(env, pf_trace_bin, cmd_fail)
        assert r2["exit_code"] == 0, r2
        assert len(spy.calls) == 1
        imp_payload = json.loads(spy.calls[0]["stdout"])
        assert spy.calls[0]["db_test_cases_during_rpc"] == 0
        assert [(t["nodeid"], t["status"]) for t in imp_payload["fresh_tests"]] == [
            ("tests/test_math.py::test_add", "fail")
        ]
        assert not any(t["status"] == "pass" for t in imp_payload["fresh_tests"])

        # After exit, committed DB also records `fail`.
        committed_fail = rpc_store.get_activity_test_cases(r2["act_id"])
        assert committed_fail is not None
        assert [(c.nodeid, c.status) for c in committed_fail.cases] == [
            ("tests/test_math.py::test_add", TestCaseStatus.FAIL)
        ]

        # Case B: SyntaxError -> `pytest` fails with collection ERROR; earlier case-level `test_add` MUST stay STALE!
        (mp / "src" / "math_ops.py").write_text("def add(a, b):\n    return (\n", encoding="utf-8")
        spy.calls.clear()
        cmd_err = (
            f"{shlex.quote(sys.executable)} -m pytest -v tests/test_math.py "
            f"|| {shlex.quote(str(pf_bin))} check --json"
        )
        r3 = _run_shell_in_env(env, pf_trace_bin, cmd_err)
        assert r3["exit_code"] == 0, r3
        assert len(spy.calls) == 1
        chk_payload = json.loads(spy.calls[0]["stdout"])
        assert spy.calls[0]["db_test_cases_during_rpc"] == 0
        assert chk_payload["fresh"] is False
        assert chk_payload["stale_test_count"] == 1
        assert chk_payload["stale_tests"][0]["nodeid"] == "tests/test_math.py::test_add"
        assert chk_payload["stale_tests"][0]["last_status"] == "fail"


def test_e2e_dual_runner_mid_command_pf_sync_version_resolution(
    built_native_bins: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """`pf sync && pytest && pf check` resolves synced version (FRESH); `pytest && pf sync && pf check` stays STALE."""
    pf_bin, pf_trace_bin = built_native_bins
    seed = _make_seed_project(tmp_path)

    with _dual_runner_fuse_env(tmp_path, seed, extra_sessions=("w2",)) as env:
        db_path: Path = env["db_path"]
        spy: _SpyRpcDispatcher = env["spy"]

        # 1. w1 runs initial test on v1.
        r1 = _run_shell_in_env(env, pf_trace_bin, f"{shlex.quote(sys.executable)} -m pytest -v tests/test_math.py")
        assert r1["exit_code"] == 0, r1

        # 2. Peer w2 updates `src/math_ops.py` -> v2, adds new `src/extra.py` -> v1, and publishes pub #2.
        with Store(db_path) as peer_store:
            peer_view = View(peer_store, "w2")
            _write_view_file(peer_view, "src/extra.py", b"BIAS = 0\n")
            _write_view_file(
                peer_view,
                "src/math_ops.py",
                b"from src.extra import BIAS\ndef add(a, b):\n    return a + b + BIAS\n",
            )
            pub2 = publish(peer_store, "w2", "peer update v2", boundary=peer_view)
            assert pub2.state == "published"

        # 3. w1 runs `pf sync && pytest && pf check --json` in ONE compound command -> FRESH!
        spy.calls.clear()
        cmd_sync_first = (
            f"{shlex.quote(str(pf_bin))} sync "
            f"&& {shlex.quote(sys.executable)} -m pytest -v tests/test_math.py "
            f"&& {shlex.quote(str(pf_bin))} check --json"
        )
        r2 = _run_shell_in_env(env, pf_trace_bin, cmd_sync_first)
        assert r2["exit_code"] == 0, r2
        check_calls = [c for c in spy.calls if c["argv"] and c["argv"][0] == "check"]
        assert len(check_calls) == 1
        payload_sync_first = json.loads(check_calls[0]["stdout"])
        assert payload_sync_first["fresh"] is True
        assert payload_sync_first["stale_test_count"] == 0
        assert check_calls[0]["db_test_cases_during_rpc"] == 0

        # 4. Peer w2 publishes pub #3 (`src/math_ops.py` -> v3).
        with Store(db_path) as peer_store:
            peer_view = View(peer_store, "w2")
            _write_view_file(
                peer_view,
                "src/math_ops.py",
                b"from src.extra import BIAS\ndef add(a, b):\n    return (b + a) + BIAS\n",
            )
            pub3 = publish(peer_store, "w2", "peer update v3", boundary=peer_view)
            assert pub3.state == "published"

        # 5. w1 runs `pytest && pf sync && pf check --json` (test ran BEFORE sync!) -> STALE (v2 -> v3)!
        spy.calls.clear()
        cmd_test_first = (
            f"{shlex.quote(sys.executable)} -m pytest -v tests/test_math.py "
            f"&& {shlex.quote(str(pf_bin))} sync "
            f"&& {shlex.quote(str(pf_bin))} check --json"
        )
        r3 = _run_shell_in_env(env, pf_trace_bin, cmd_test_first)
        assert r3["exit_code"] == 0, r3
        check_calls3 = [c for c in spy.calls if c["argv"] and c["argv"][0] == "check"]
        assert len(check_calls3) == 1
        payload_test_first = json.loads(check_calls3[0]["stdout"])
        assert payload_test_first["fresh"] is False
        assert payload_test_first["stale_test_count"] == 1
        assert [
            (d["input_path"], d["built_from_version"], d["current_version"])
            for d in payload_test_first["stale_tests"][0]["direct_drifts"]
        ] == [("src/math_ops.py", 2, 3)]


# ---------------------------------------------------------------------------
# 2. Unit & edge-case tests
# ---------------------------------------------------------------------------


def _write_trace_frames(path: Path, frames: list[dict[str, Any]], *, trailing_garbage: bytes = b"") -> None:
    raw = "".join(json.dumps(f) + "\n" for f in frames).encode("utf-8") + trailing_garbage
    path.write_bytes(raw)


def _setup_stale_unit_store(tmp_path: Path) -> tuple[Path, Path, Store, View, ActivityRecorder]:
    seed = _make_seed_project(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="unit")
    store.dispatch("w1", worker_id="w1")
    store.dispatch("w2", worker_id="w2")
    view = View(store, "w1")
    rec = ActivityRecorder(store, "w1", boundary=view)

    t0 = time.time_ns()
    s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
    ws_root = "/ws"

    init_frames = parse_trace_lines(
        [
            json.dumps(
                {
                    "v": PF_TRACE_SCHEMA_VERSION,
                    "kind": TraceEventKind.CMD_START,
                    "ts_ns": t0,
                    "pid": 100,
                    "ppid": 1,
                    "tgid": 100,
                    "cmd": "pytest -v tests/test_math.py",
                }
            ),
            json.dumps(
                {
                    "v": PF_TRACE_SCHEMA_VERSION,
                    "kind": TraceEventKind.EXEC,
                    "ts_ns": t0 + 10,
                    "pid": 101,
                    "ppid": 100,
                    "tgid": 101,
                    "path": "/usr/bin/python3",
                    "cwd": ws_root,
                    "extra": {"unit_seq": 1, "argv": ["python3", "-m", "pytest", "-v", "tests/test_math.py"]},
                }
            ),
            json.dumps(
                {
                    "v": PF_TRACE_SCHEMA_VERSION,
                    "kind": TraceEventKind.OPEN,
                    "ts_ns": t0 + 20,
                    "pid": 101,
                    "ppid": 100,
                    "tgid": 101,
                    "path": f"{ws_root}/src/math_ops.py",
                    "mode": AccessMode.READ,
                }
            ),
            json.dumps(
                {
                    "v": PF_TRACE_SCHEMA_VERSION,
                    "kind": TraceEventKind.OPEN,
                    "ts_ns": t0 + 25,
                    "pid": 101,
                    "ppid": 100,
                    "tgid": 101,
                    "path": f"{ws_root}/tests/test_math.py",
                    "mode": AccessMode.READ,
                }
            ),
            json.dumps(
                {
                    "v": PF_TRACE_SCHEMA_VERSION,
                    "kind": TraceEventKind.PROC_EXIT,
                    "ts_ns": t0 + 50,
                    "pid": 101,
                    "ppid": 100,
                    "tgid": 101,
                    "exit_code": 0,
                }
            ),
        ]
    ).events
    rec.finish_activity(
        s1,
        events=init_frames,
        exit_code=0,
        workspace_root=ws_root,
        stdout="tests/test_math.py::test_add PASSED\n",
    )

    # Edit `src/math_ops.py` -> v2 so `tests/test_math.py::test_add` becomes STALE.
    _write_view_file(view, "src/math_ops.py", b"def add(a, b):\n    return a + b + 0\n")
    return db_path, seed, store, view, rec


def test_still_running_unit_and_worker_thread_exit_never_overlaid(tmp_path: Path) -> None:
    """Still-running units (even after a worker thread exits) must NOT be overlaid until leader exits."""
    db_path, _seed, store, view, rec = _setup_stale_unit_store(tmp_path)
    try:
        eng = StalenessEngine(store, "w1")
        assert [t.nodeid for t in eng.analyze().stale_tests] == ["tests/test_math.py::test_add"]

        scope = rec.begin_activity("pytest -v tests/test_math.py && pf check", ".")
        trace_path = tmp_path / "live.jsonl"
        stdio_path = tmp_path / "live.stdio"
        base_ns = scope.started_ns + 1_000_000

        # Emit EXEC + opens + stdout + a WORKER THREAD exit (pid=202, tgid=201), while leader 201 is STILL RUNNING!
        frames: list[dict[str, Any]] = [
            {"v": PF_TRACE_SCHEMA_VERSION, "kind": "cmd_start", "ts_ns": base_ns, "pid": 200, "ppid": 1, "tgid": 200},
            {
                "v": PF_TRACE_SCHEMA_VERSION,
                "kind": "exec",
                "ts_ns": base_ns + 10,
                "pid": 201,
                "ppid": 200,
                "tgid": 201,
                "path": "/usr/bin/python3",
                "cwd": "/ws",
                "extra": {"unit_seq": 1, "argv": ["python3", "-m", "pytest", "-v", "tests/test_math.py"]},
            },
            {
                "v": PF_TRACE_SCHEMA_VERSION,
                "kind": "open",
                "ts_ns": base_ns + 20,
                "pid": 201,
                "ppid": 200,
                "tgid": 201,
                "path": "/ws/src/math_ops.py",
                "mode": "r",
            },
            {
                "v": PF_TRACE_SCHEMA_VERSION,
                "kind": "open",
                "ts_ns": base_ns + 25,
                "pid": 201,
                "ppid": 200,
                "tgid": 201,
                "path": "/ws/tests/test_math.py",
                "mode": "r",
            },
            # Worker thread exits while main thread 201 is STILL running!
            {
                "v": PF_TRACE_SCHEMA_VERSION,
                "kind": "proc_exit",
                "ts_ns": base_ns + 40,
                "pid": 202,
                "ppid": 200,
                "tgid": 201,
                "exit_code": 0,
            },
        ]
        _write_trace_frames(trace_path, frames)
        stdio_path.write_bytes(
            PF_STDIO_MAGIC + _pack_stdio_frame(1, 1, 10, 99, base_ns + 35, b"tests/test_math.py::test_add PASSED\n")
        )

        entry = ActiveTraceEntry(
            store_path=db_path,
            session_id="w1",
            act_id=scope.act_id,
            cmd=scope.cmd,
            cwd=scope.cwd,
            host_trace_path=trace_path,
            host_stdio_path=stdio_path,
            workspace_root="/ws",
            pre_snapshot=scope.pre_snapshot,
            started_ns=scope.started_ns,
        )

        # Leader has NOT exited -> MUST NOT overlay; test stays stale!
        rep_running = eng.analyze(active_trace=entry, attempt_id=scope.act_id)
        assert [t.nodeid for t in rep_running.stale_tests] == ["tests/test_math.py::test_add"]
        assert rep_running.enclosing_in_flight_act_id is None

        # Now leader 201 exits -> immediately overlaid as FRESH!
        frames.append(
            {
                "v": PF_TRACE_SCHEMA_VERSION,
                "kind": "proc_exit",
                "ts_ns": base_ns + 60,
                "pid": 201,
                "ppid": 200,
                "tgid": 201,
                "exit_code": 0,
            }
        )
        _write_trace_frames(trace_path, frames)
        rep_exited = eng.analyze(active_trace=entry, attempt_id=scope.act_id)
        assert rep_exited.is_fresh
        assert rep_exited.stale_tests == ()
        assert rep_exited.enclosing_in_flight_act_id is None

        # Verify SQLite was NEVER mutated during analyze()!
        assert (
            store.db.execute(
                "SELECT COUNT(*) FROM pf_activity_test_cases WHERE act_id = ?",
                (scope.act_id,),
            ).fetchone()[0]
            == 0
        )
    finally:
        store.close()


def test_committed_db_rows_preferred_over_overlay_after_finish(tmp_path: Path) -> None:
    """Once `finish_activity()` commits `ended_ns IS NOT NULL`, DB rows win over `active_trace`."""
    db_path, _seed, store, _view, rec = _setup_stale_unit_store(tmp_path)
    try:
        scope = rec.begin_activity("echo noop", ".")
        # Finish with NO test cases (so `a1` test remains stale in DB).
        rec.finish_activity(scope, exit_code=0, stdout="noop\n")

        # Craft a trace file claiming `pytest` passed under the same `act_id` (`a2`).
        trace_path = tmp_path / "stale_entry.jsonl"
        stdio_path = tmp_path / "stale_entry.stdio"
        base_ns = scope.started_ns + 1_000_000
        _write_trace_frames(
            trace_path,
            [
                {"v": PF_TRACE_SCHEMA_VERSION, "kind": "cmd_start", "ts_ns": base_ns, "pid": 300, "ppid": 1, "tgid": 300},
                {
                    "v": PF_TRACE_SCHEMA_VERSION,
                    "kind": "exec",
                    "ts_ns": base_ns + 10,
                    "pid": 301,
                    "ppid": 300,
                    "tgid": 301,
                    "path": "/usr/bin/python3",
                    "cwd": "/ws",
                    "extra": {"unit_seq": 1, "argv": ["python3", "-m", "pytest", "-v", "tests/test_math.py"]},
                },
                {
                    "v": PF_TRACE_SCHEMA_VERSION,
                    "kind": "open",
                    "ts_ns": base_ns + 20,
                    "pid": 301,
                    "ppid": 300,
                    "tgid": 301,
                    "path": "/ws/src/math_ops.py",
                    "mode": "r",
                },
                {
                    "v": PF_TRACE_SCHEMA_VERSION,
                    "kind": "proc_exit",
                    "ts_ns": base_ns + 50,
                    "pid": 301,
                    "ppid": 300,
                    "tgid": 301,
                    "exit_code": 0,
                },
            ],
        )
        stdio_path.write_bytes(
            PF_STDIO_MAGIC + _pack_stdio_frame(1, 1, 10, 99, base_ns + 35, b"tests/test_math.py::test_add PASSED\n")
        )
        entry = ActiveTraceEntry(
            store_path=db_path,
            session_id="w1",
            act_id=scope.act_id,
            cmd=scope.cmd,
            cwd=scope.cwd,
            host_trace_path=trace_path,
            host_stdio_path=stdio_path,
            workspace_root="/ws",
            pre_snapshot=scope.pre_snapshot,
            started_ns=scope.started_ns,
        )

        # Because `a2` is already committed (`ended_ns IS NOT NULL`), committed DB rows MUST win!
        rep = StalenessEngine(store, "w1").analyze(active_trace=entry, attempt_id=scope.act_id)
        assert [t.nodeid for t in rep.stale_tests] == ["tests/test_math.py::test_add"]
        assert rep.enclosing_in_flight_act_id is None
    finally:
        store.close()


def test_unregistered_and_missing_trace_enclosing_activity_note(tmp_path: Path) -> None:
    """Untraced / missing-trace enclosing in-flight activity emits `(in-flight)` + concise objective note."""
    db_path, seed, store, view, rec = _setup_stale_unit_store(tmp_path)
    try:
        runner = ValidationRunner(store, "w1", seed, boundary=view)
        scope = rec.begin_activity("pytest && pf check", ".")

        # 1. Unregistered in-flight activity (`attempt_id=scope.act_id`, no ActiveTraceEntry).
        chk = runner.check(attempt_id=scope.act_id)
        st = runner.status(attempt_id=scope.act_id)
        assert chk.enclosing_in_flight_act_id == scope.act_id
        assert st.enclosing_in_flight_act_id == scope.act_id
        assert chk.to_dict()["enclosing_in_flight_act_id"] == scope.act_id
        assert st.to_dict()["enclosing_in_flight_act_id"] == scope.act_id

        chk_txt = format_check_text(chk)
        st_txt = format_status_text(st)
        assert f"{scope.act_id}: pytest && pf check (in-flight)" in chk_txt
        assert f"note: enclosing activity {scope.act_id} is still running" in chk_txt
        assert f"note: enclosing activity {scope.act_id} is still running" in st_txt

        # Path-scoped `pf check src/math_ops.py` also carries the note when untraced.
        chk_scoped = runner.check(["src/math_ops.py"], attempt_id=scope.act_id)
        assert chk_scoped.enclosing_in_flight_act_id == scope.act_id
        assert f"note: enclosing activity {scope.act_id} is still running" in format_check_text(chk_scoped)

        # 2. Registered ActiveTraceEntry whose trace file is MISSING on disk -> STILL emits note!
        missing_entry = ActiveTraceEntry(
            store_path=db_path,
            session_id="w1",
            act_id=scope.act_id,
            cmd=scope.cmd,
            cwd=scope.cwd,
            host_trace_path=tmp_path / "does-not-exist.jsonl",
            host_stdio_path=tmp_path / "does-not-exist.stdio",
            workspace_root="/ws",
            pre_snapshot=scope.pre_snapshot,
            started_ns=scope.started_ns,
        )
        with active_trace_scope(missing_entry):
            chk_missing = runner.check(attempt_id=scope.act_id)
            assert chk_missing.enclosing_in_flight_act_id == scope.act_id
            assert f"note: enclosing activity {scope.act_id} is still running" in format_check_text(chk_missing)

        # 3. Registered ActiveTraceEntry WITH a readable trace file -> NO note clutter!
        readable_trace = tmp_path / "readable.jsonl"
        readable_trace.write_text("", encoding="utf-8")
        live_entry = ActiveTraceEntry(
            store_path=db_path,
            session_id="w1",
            act_id=scope.act_id,
            cmd=scope.cmd,
            cwd=scope.cwd,
            host_trace_path=readable_trace,
            host_stdio_path=None,
            workspace_root="/ws",
            pre_snapshot=scope.pre_snapshot,
            started_ns=scope.started_ns,
        )
        with active_trace_scope(live_entry):
            chk_covered = runner.check(attempt_id=scope.act_id)
            st_covered = runner.status(attempt_id=scope.act_id)
            assert chk_covered.enclosing_in_flight_act_id is None
            assert st_covered.enclosing_in_flight_act_id is None
            assert "enclosing_in_flight_act_id" not in chk_covered.to_dict()
            assert "enclosing_in_flight_act_id" not in st_covered.to_dict()
            assert "note: enclosing activity" not in format_check_text(chk_covered)
            assert "note: enclosing activity" not in format_status_text(st_covered)

        # 4. Cross-session isolation: w2 ignores w1's ActiveTraceEntry.
        rep_w2 = StalenessEngine(store, "w2").analyze(active_trace=live_entry)
        assert rep_w2.enclosing_in_flight_act_id is None
    finally:
        store.close()


def test_truncated_partial_trailing_jsonl_and_stdio_frames_and_readonly_store(tmp_path: Path) -> None:
    """Partial trailing JSONL line (broken JSON / UTF-8) + partial `.stdio` frame parse cleanly on read-only DB."""
    db_path, _seed, store, _view, rec = _setup_stale_unit_store(tmp_path)
    try:
        scope = rec.begin_activity("pytest -v tests/test_math.py && pf check", ".")
        trace_path = tmp_path / "partial.jsonl"
        stdio_path = tmp_path / "partial.stdio"
        base_ns = scope.started_ns + 1_000_000

        complete_frames: list[dict[str, Any]] = [
            {"v": PF_TRACE_SCHEMA_VERSION, "kind": "cmd_start", "ts_ns": base_ns, "pid": 400, "ppid": 1, "tgid": 400},
            {
                "v": PF_TRACE_SCHEMA_VERSION,
                "kind": "exec",
                "ts_ns": base_ns + 10,
                "pid": 401,
                "ppid": 400,
                "tgid": 401,
                "path": "/usr/bin/python3",
                "cwd": "/ws",
                "extra": {"unit_seq": 1, "argv": ["python3", "-m", "pytest", "-v", "tests/test_math.py"]},
            },
            {
                "v": PF_TRACE_SCHEMA_VERSION,
                "kind": "open",
                "ts_ns": base_ns + 20,
                "pid": 401,
                "ppid": 400,
                "tgid": 401,
                "path": "/ws/src/math_ops.py",
                "mode": "r",
            },
            {
                "v": PF_TRACE_SCHEMA_VERSION,
                "kind": "open",
                "ts_ns": base_ns + 25,
                "pid": 401,
                "ppid": 400,
                "tgid": 401,
                "path": "/ws/tests/test_math.py",
                "mode": "r",
            },
            {
                "v": PF_TRACE_SCHEMA_VERSION,
                "kind": "proc_exit",
                "ts_ns": base_ns + 50,
                "pid": 401,
                "ppid": 400,
                "tgid": 401,
                "exit_code": 0,
            },
        ]
        # Append a half-written JSONL line with broken UTF-8 bytes at EOF.
        _write_trace_frames(
            trace_path,
            complete_frames,
            trailing_garbage=b'{"v":1,"kind":"open","ts_ns":999,"path":"/ws/\xe4\xb8',
        )

        # Complete stdio frame + truncated trailing stdio frame claiming 100 bytes with only 5 present.
        good_frame = _pack_stdio_frame(1, 1, 10, 42, base_ns + 35, b"tests/test_math.py::test_add PASSED\n")
        partial_tail_hdr = _STDIO_FRAME_HEADER.pack(2, 1, 10, 42, base_ns + 60, 100) + b"trunc"
        stdio_path.write_bytes(PF_STDIO_MAGIC + good_frame + partial_tail_hdr)

        entry = ActiveTraceEntry(
            store_path=db_path,
            session_id="w1",
            act_id=scope.act_id,
            cmd=scope.cmd,
            cwd=scope.cwd,
            host_trace_path=trace_path,
            host_stdio_path=stdio_path,
            workspace_root="/ws",
            pre_snapshot=scope.pre_snapshot,
            started_ns=scope.started_ns,
        )

        # Prove 100% read-only execution by opening SQLite with `read_only=True`!
        with Store(db_path, read_only=True) as ro_store:
            rep = StalenessEngine(ro_store, "w1").analyze(active_trace=entry, attempt_id=scope.act_id)
            assert rep.is_fresh
            assert rep.stale_tests == ()
            assert rep.enclosing_in_flight_act_id is None

        # Also test a truncated partial stdio header (< header size) and truncated magic header.
        stdio_path.write_bytes(PF_STDIO_MAGIC + good_frame + struct.pack("<IB", 2, 1))
        rep2 = StalenessEngine(store, "w1").analyze(active_trace=entry, attempt_id=scope.act_id)
        assert rep2.is_fresh

        stdio_path.write_bytes(b"PFST")
        rep3 = StalenessEngine(store, "w1").analyze(active_trace=entry, attempt_id=scope.act_id)
        assert [t.nodeid for t in rep3.stale_tests] == ["tests/test_math.py::test_add"]
    finally:
        store.close()
