"""Tests for Stage 2 `pf run --check -- <cmd...>` across C11 `native/pf` and host CLI/validation."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from pf_core.active_trace import ActiveTraceEntry, get_active_trace
from pf_core.cli import _SUB_HELP, _TOP_HELP, PFCliDispatcher
from pf_core.contracts import (
    PF_TRACE_ACTIVE_ENV,
    PF_WORKSPACE_ROOT_ENV,
    RpcCancelFrame,
    RpcRequestFrame,
    RpcResponseFrame,
    TraceEventKind,
)
from pf_core.observer import CommandObservation, ObservedCommandResult
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from tests.native.test_c11_cli import StubRpcServer

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "native"
BUILD_DIR = NATIVE_DIR / "build"
PF_BIN = BUILD_DIR / "pf"
PF_TRACE_BIN = BUILD_DIR / "pf-trace"

DIAG_LINE = "pf run: already inside traced shell; executing directly under active trace\n"


@pytest.fixture(scope="module", autouse=True)
def built_native_binaries() -> None:
    proc = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"make failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 1. C11 `native/pf` `--check` passthrough & mutual exclusion
# ---------------------------------------------------------------------------


def test_c11_pf_run_check_suppresses_diag_and_propagates_exit_and_stdio(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    sub = ws / "sub"
    sub.mkdir(parents=True)

    env = {
        **os.environ,
        PF_TRACE_ACTIVE_ENV: "1",
        PF_WORKSPACE_ROOT_ENV: str(ws),
        "PF_RPC_SOCK": str(tmp_path / "nonexistent.sock"),
    }

    # --check suppresses DIAG_LINE on stderr while preserving command stdout/stderr & exit code.
    r_ok = subprocess.run(
        [str(PF_BIN), "run", "--check", "--", "/bin/sh", "-c", "echo OUT_OK; echo ERR_OK >&2; exit 0"],
        cwd=ws,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_ok.returncode == 0
    assert r_ok.stdout == "OUT_OK\n"
    assert r_ok.stderr == "ERR_OK\n"
    assert DIAG_LINE not in r_ok.stderr

    r_fail = subprocess.run(
        [str(PF_BIN), "run", "--check", "--", "/bin/sh", "-c", "echo FAIL_OUT; exit 7"],
        cwd=ws,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_fail.returncode == 7
    assert r_fail.stdout == "FAIL_OUT\n"
    assert r_fail.stderr == ""

    # Baseline non-`--check` passthrough still emits DIAG_LINE on stderr.
    r_plain = subprocess.run(
        [str(PF_BIN), "run", "--", "/bin/sh", "-c", "echo PLAIN_OK"],
        cwd=ws,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_plain.returncode == 0
    assert r_plain.stdout == "PLAIN_OK\n"
    assert r_plain.stderr == DIAG_LINE

    # --cwd and global --cwd= work alongside --check with clean stderr.
    r_cwd = subprocess.run(
        [str(PF_BIN), "run", "--check", "--cwd", "sub", "--", "pwd"],
        cwd=ws,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_cwd.returncode == 0
    assert r_cwd.stdout.strip() == str(sub.resolve())
    assert r_cwd.stderr == ""

    r_gcwd = subprocess.run(
        [str(PF_BIN), "--cwd=sub", "run", "--check", "--", "pwd"],
        cwd=ws,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_gcwd.returncode == 0
    assert r_gcwd.stdout.strip() == str(sub.resolve())
    assert r_gcwd.stderr == ""


def test_c11_pf_run_check_with_timeout_and_missing_cmd(tmp_path: Path) -> None:
    env = {
        **os.environ,
        PF_TRACE_ACTIVE_ENV: "1",
        "PF_RPC_SOCK": str(tmp_path / "nonexistent.sock"),
    }

    r_rc = subprocess.run(
        [str(PF_BIN), "run", "--check", "--timeout", "5", "--", "/bin/sh", "-c", "echo TO_OK; exit 3"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_rc.returncode == 3
    assert r_rc.stdout == "TO_OK\n"
    assert r_rc.stderr == ""

    pid_file = tmp_path / "gc.pid"
    t0 = time.monotonic()
    r_to = subprocess.run(
        [
            str(PF_BIN),
            "run",
            "--check",
            "--timeout=0.3",
            "--",
            "/bin/sh",
            "-c",
            f"sleep 30 & echo $! > {pid_file}; wait",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - t0
    assert r_to.returncode == 124
    assert r_to.stderr == ""
    assert elapsed < 3.0
    gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
    time.sleep(0.1)
    with pytest.raises(ProcessLookupError):
        os.kill(gc_pid, 0)

    # Missing command with --check reports usage error including --check in help.
    for argv in (["run", "--check"], ["run", "--check", "--"]):
        r_miss = subprocess.run([str(PF_BIN), *argv], env=env, capture_output=True, text=True, check=False)
        assert r_miss.returncode == 2
        assert "missing command to execute" in r_miss.stdout
        assert "--check" in r_miss.stdout
        assert r_miss.stderr == ""

    # --json inside traced shell with --check still fails cleanly with exit 2.
    r_json = subprocess.run(
        [str(PF_BIN), "run", "--check", "--json", "--", "echo", "hi"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_json.returncode == 2
    assert r_json.stderr == ""
    assert json.loads(r_json.stdout)["error"] == "`pf run --json` is not supported inside an already-traced shell"


@pytest.mark.parametrize("use_timeout", [False, True])
def test_c11_pf_run_check_under_real_pf_trace_preserves_exec_argv(tmp_path: Path, use_timeout: bool) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    script = ws / "verify.sh"
    script.write_text("#!/bin/sh\necho VERIFY_OK\nexit 0\n", encoding="utf-8")
    script.chmod(0o755)
    trace_file = tmp_path / ("trace_to.jsonl" if use_timeout else "trace_execvp.jsonl")

    env = {
        **os.environ,
        PF_WORKSPACE_ROOT_ENV: str(ws),
        "PF_RPC_SOCK": str(tmp_path / "nonexistent.sock"),
    }
    env.pop(PF_TRACE_ACTIVE_ENV, None)

    timeout_part = "--timeout 5 " if use_timeout else ""
    shell_cmd = f'"{PF_BIN}" run --check {timeout_part}-- "{script}" arg1'
    proc = subprocess.run(
        [str(PF_TRACE_BIN), "--out", str(trace_file), "--attempt-id", "att-check-1", "--", "/bin/sh", "-c", shell_cmd],
        cwd=ws,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"
    assert proc.stdout == "VERIFY_OK\n"
    assert proc.stderr == ""

    events = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    exec_events = [ev for ev in events if ev.get("kind") == TraceEventKind.EXEC]
    pf_execs = [ev for ev in exec_events if Path(str(ev.get("path", ""))).name == "pf"]
    assert len(pf_execs) == 1
    pf_argv = pf_execs[0].get("extra", {}).get("argv")
    assert isinstance(pf_argv, list)
    assert pf_argv[1:3] == ["run", "--check"]
    assert "--" in pf_argv
    assert str(script) in pf_argv

    script_execs = [ev for ev in exec_events if str(script) in str(ev.get("path", ""))]
    assert script_execs, f"expected exec event for {script} in {exec_events}"
    if not use_timeout:
        # In-place execvp keeps the same PID as the `pf` exec unit.
        assert script_execs[0]["pid"] == pf_execs[0]["pid"]
    else:
        # Timeout fork executes in a child process of `pf`.
        assert script_execs[0]["pid"] != pf_execs[0]["pid"]
        assert script_execs[0]["ppid"] == pf_execs[0]["pid"]


@pytest.mark.parametrize("trace_active", [False, True])
@pytest.mark.parametrize(
    "bad_argv",
    [
        ["run", "--check", "--at-base", "--", "echo", "hi"],
        ["run", "--at-base", "--check", "--", "echo", "hi"],
        ["run", "--check", "--at", "1", "--", "echo", "hi"],
        ["run", "--at", "1", "--check", "--", "echo", "hi"],
        ["run", "--check", "--at=2", "--", "echo", "hi"],
        ["run", "--check", "--at-base"],
    ],
)
def test_c11_pf_run_check_rejects_at_base_and_at_before_rpc(
    tmp_path: Path,
    trace_active: bool,
    bad_argv: list[str],
) -> None:
    sock_path = tmp_path / "pf.sock"

    def handler(*_args: Any) -> RpcResponseFrame:
        raise AssertionError("RPC server must not be called when --check is combined with --at-base/--at")

    env = {
        **os.environ,
        "PF_RPC_SOCK": str(sock_path),
    }
    if trace_active:
        env[PF_TRACE_ACTIVE_ENV] = "1"
    else:
        env.pop(PF_TRACE_ACTIVE_ENV, None)

    with StubRpcServer(sock_path, handler) as srv:
        proc = subprocess.run([str(PF_BIN), *bad_argv], env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 2
        assert proc.stderr == ""
        assert "error: cannot combine --check with --at-base or --at" in proc.stdout
        assert "usage: pf run [--check | --at-base | --at PUB]" in proc.stdout
        assert "flags: --check," in proc.stdout

        json_argv = ["--json", *bad_argv]
        proc_json = subprocess.run([str(PF_BIN), *json_argv], env=env, capture_output=True, text=True, check=False)
        assert proc_json.returncode == 2
        assert proc_json.stderr == ""
        payload = json.loads(proc_json.stdout)
        assert payload["kind"] == "usage"
        assert payload["error"] == "cannot combine --check with --at-base or --at"
        assert "--check" in payload["help"]

        assert srv.requests == []


def test_c11_pf_run_check_double_dash_and_help_precedence(tmp_path: Path) -> None:
    sock_path = tmp_path / "pf.sock"

    def handler(
        req: RpcRequestFrame,
        _cancel: threading.Event,
        _cfs: list[RpcCancelFrame],
        _c: Any,
    ) -> RpcResponseFrame:
        return RpcResponseFrame(exit_code=0, stdout=json.dumps({"argv": list(req.argv)}) + "\n")

    env_traced = {
        **os.environ,
        PF_TRACE_ACTIVE_ENV: "1",
        "PF_RPC_SOCK": str(sock_path),
    }

    # `--at-base` AFTER `--` belongs to the target command, not `pf run`.
    with StubRpcServer(sock_path, handler) as srv:
        r_dd = subprocess.run(
            [str(PF_BIN), "run", "--check", "--", "/bin/echo", "--at-base"],
            env=env_traced,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_dd.returncode == 0
        assert r_dd.stdout == "--at-base\n"
        assert r_dd.stderr == ""
        assert srv.requests == []

        # `--help` still forwards cleanly even if both `--check` and `--at-base` appear.
        r_help = subprocess.run(
            [str(PF_BIN), "run", "--check", "--at-base", "--help"],
            env=env_traced,
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(r_help.stdout)["argv"] == ["run", "--check", "--at-base", "--help"]
        assert len(srv.requests) == 1


# ---------------------------------------------------------------------------
# 2. Host `PFCliDispatcher._handle_run()`, `ActiveTraceEntry`, and `ValidationRunner.run()`
# ---------------------------------------------------------------------------


@dataclass
class _RecordingRunner:
    workspace_root: str = "/workspace"
    session: str = "w1"
    store: object | None = None
    boundary: object | None = None

    def __post_init__(self) -> None:
        self.run_calls: list[dict[str, Any]] = []
        self.at_base_calls: list[dict[str, Any]] = []

    def run(self, argv_or_cmd: Any, **kwargs: Any) -> Any:
        self.run_calls.append({"argv": list(argv_or_cmd), **kwargs})

        @dataclass
        class _Res:
            returncode: int = 0
            stdout: str = "RUN_OK\n"
            stderr: str = ""
            cancelled: bool = False

            def to_dict(self) -> dict[str, Any]:
                return {"exit_code": 0, "stdout": self.stdout, "stderr": self.stderr}

        return _Res()

    def run_at_base(self, argv_or_cmd: Any, **kwargs: Any) -> Any:
        self.at_base_calls.append({"argv": list(argv_or_cmd), **kwargs})
        raise AssertionError("run_at_base should not be invoked")


def test_host_cli_help_documents_check() -> None:
    assert "--check" in _TOP_HELP
    assert "pf run --check --" in _TOP_HELP
    assert "usage: pf run [--check | --at-base | --at PUB]" in _SUB_HELP["run"]
    assert "flags: --check," in _SUB_HELP["run"]
    assert "pf run --check --" in _SUB_HELP["run"]

    disp = PFCliDispatcher(_RecordingRunner())
    assert disp.dispatch(["run", "--help"]).stdout == _SUB_HELP["run"]
    assert disp.dispatch(["help", "run"]).stdout == _SUB_HELP["run"]


def test_host_cli_handle_run_parses_check_and_rejects_at_base() -> None:
    runner = _RecordingRunner()
    disp = PFCliDispatcher(runner)

    r1 = disp.dispatch(["run", "--check", "--cwd", "sub", "--timeout", "12", "--", "python3", "verify.py", "--at-base"])
    assert r1.exit_code == 0
    assert r1.stdout == "RUN_OK\n"
    assert len(runner.run_calls) == 1
    assert runner.run_calls[0]["argv"] == ["python3", "verify.py", "--at-base"]
    assert runner.run_calls[0]["cwd"] == "sub"
    assert runner.run_calls[0]["timeout"] == 12.0
    assert runner.run_calls[0]["explicit_check"] is True

    r2 = disp.dispatch(["run", "--", "echo", "plain"])
    assert r2.exit_code == 0
    assert runner.run_calls[1]["explicit_check"] is False

    r3 = disp.dispatch(["run", "--check", "--json", "--", "python3", "verify.py"])
    assert r3.exit_code == 0
    assert json.loads(r3.stdout)["exit_code"] == 0
    assert runner.run_calls[2]["explicit_check"] is True

    for bad in (
        ["run", "--check", "--at-base", "--", "echo", "hi"],
        ["run", "--at-base", "--check", "--", "echo", "hi"],
        ["run", "--check", "--at", "1", "--", "echo", "hi"],
        ["run", "--check", "--at=2", "--", "echo", "hi"],
        ["run", "--check", "--at-base"],
    ):
        resp = disp.dispatch(bad)
        assert resp.exit_code == 2
        assert resp.stderr == ""
        assert "cannot combine --check with --at-base or --at" in resp.stdout
        assert "usage: pf run [--check | --at-base | --at PUB]" in resp.stdout

        resp_j = disp.dispatch(["--json", *bad])
        assert resp_j.exit_code == 2
        payload = json.loads(resp_j.stdout)
        assert payload["kind"] == "usage"
        assert payload["error"] == "cannot combine --check with --at-base or --at"

    # --help takes precedence cleanly.
    r_help = disp.dispatch(["run", "--check", "--at-base", "--help"])
    assert r_help.exit_code == 0
    assert r_help.stdout == _SUB_HELP["run"]

    assert runner.at_base_calls == []
    assert len(runner.run_calls) == 3


def test_active_trace_entry_and_validation_runner_propagate_explicit_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "verify.py").write_text("print('ok')\n", encoding="utf-8")
    db_path = tmp_path / "store.sqlite3"
    store = Store.initialize(db_path, ws)
    try:
        store.dispatch("w1", worker_id="w1")
        default_entry = ActiveTraceEntry(
            store_path=db_path,
            session_id="w1",
            act_id="a0",
            cmd="echo hi",
            cwd=".",
            host_trace_path=tmp_path / "a0.jsonl",
            host_stdio_path=None,
            workspace_root=str(ws),
            pre_snapshot={},
            started_ns=1,
        )
        assert default_entry.explicit_check is False

        check_entry = ActiveTraceEntry(
            store_path=db_path,
            session_id="w1",
            act_id="a0",
            cmd="python3 verify.py",
            cwd=".",
            host_trace_path=tmp_path / "a0.jsonl",
            host_stdio_path=None,
            workspace_root=str(ws),
            pre_snapshot={},
            started_ns=1,
            explicit_check=True,
        )
        assert check_entry.explicit_check is True

        runner = ValidationRunner(store, "w1", ws, trace_dir=tmp_path / "traces")
        seen_entries: list[ActiveTraceEntry | None] = []
        seen_extras: list[Any] = []
        orig_finish = runner.recorder.finish_activity

        def _fake_run_observed(*_args: Any, **kwargs: Any) -> ObservedCommandResult:
            aid = kwargs["attempt_id"]
            seen_entries.append(get_active_trace(db_path, "w1", aid))
            return ObservedCommandResult(
                returncode=0,
                stdout=b"ok\n",
                stderr=b"",
                observation=CommandObservation(attempt_id=aid, cmd=kwargs.get("cmd_label"), exit_code=0, duration_ms=4),
                events=(),
                host_timed_out=False,
                cancelled=False,
            )

        def _spy_finish(scope: Any, *args: Any, **kwargs: Any) -> Any:
            seen_extras.append(kwargs.get("extra"))
            return orig_finish(scope, *args, **kwargs)

        monkeypatch.setattr("pf_core.validation.run_observed_command", _fake_run_observed)
        monkeypatch.setattr(runner.recorder, "finish_activity", _spy_finish)

        # Plain run -> explicit_check=False, extra=None
        runner.run(["python3", "verify.py"])
        assert seen_entries[-1] is not None and seen_entries[-1].explicit_check is False
        assert seen_extras[-1] is None

        # Explicit check via ValidationRunner.run(..., explicit_check=True)
        runner.run(["python3", "verify.py"], explicit_check=True)
        assert seen_entries[-1] is not None and seen_entries[-1].explicit_check is True
        assert seen_extras[-1] == {"explicit_check": True}

        # End-to-end via PFCliDispatcher._handle_run()
        disp = PFCliDispatcher(runner)
        resp = disp.dispatch(["run", "--check", "--", "python3", "verify.py"])
        assert resp.exit_code == 0
        assert seen_entries[-1] is not None and seen_entries[-1].explicit_check is True
        assert seen_extras[-1] == {"explicit_check": True}
    finally:
        store.close()
