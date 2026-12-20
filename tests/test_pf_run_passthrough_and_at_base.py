"""Comprehensive unit, native C11, and real Docker/FUSE integration tests for:
1. WP-A: `pf run` nested command-window local passthrough (`PF_TRACE_ACTIVE`, `PF_WORKSPACE_ROOT`,
   `--cwd`, `--timeout`, `--json`, strict flag validation, signal forwarding, zero-Python container).
2. Plan B: Full container-side `at_base_runner` in `PFRuntime` (`pf run --at-base` & `--at <PUB>`
   with real libfuse3 `MountedSnapshot` + isolated ephemeral Docker containers, working even while
   an active `pf-trace` command window is open on the worker container, in both `allow_other` and
   `rslave` host-user fallback modes).
3. Host CLI AXI `RuntimeError` formatting, updated help/hints, and `swe-milestone-watch` container
   label/cleanup compatibility.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pf_core.cli import _SUB_HELP, _TOP_HELP, PFCliDispatcher
from pf_core.cli_format import format_status_text
from pf_core.contracts import (
    CONTAINER_BIN_DIR,
    PF_TRACE_ACTIVE_ENV,
    PF_WORKSPACE_ROOT_ENV,
    RpcCancelFrame,
    RpcRequestFrame,
    RpcResponseFrame,
    Tier,
)
from pf_core.mount import is_user_allow_other_enabled
from pf_core.staleness import StalenessReport
from pf_core.validation import DraftEntry, StatusReport
from pf_plugins.harbor.adapter import HarborAdapter
from pf_runner.board import BoardService
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    DOCKER_LABEL_ARM,
    DOCKER_LABEL_RUN_ID,
    DOCKER_LABEL_SESSION_ID,
    DOCKER_LABEL_WORKER_ID,
)
from pf_runner.pf_runtime import PFRuntime, _at_base_container_name
from tests.native.test_c11_cli import StubRpcServer

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
BUILD_DIR = NATIVE_DIR / "build"
PF_BIN = BUILD_DIR / "pf"
PF_TRACE_BIN = BUILD_DIR / "pf-trace"

PYTHONLESS_IMAGE = "swe-milestone-preflight/busybox:1.37.0"
TB4_TASKS_ROOT = Path.home() / "codes" / "terminal-bench" / "tasks"
WAL_TASK_DIR = TB4_TASKS_ROOT / "wal-recovery-ordering"
WAL_AGENT_IMAGE = "pf-harbor-agent/wal-recovery-ordering:7ff066cdfb41"

DIAG_LINE = "pf run: already inside traced shell; executing directly under active trace\n"


def _has_docker() -> bool:
    return bool(shutil.which("docker")) and subprocess.run(["docker", "info"], capture_output=True, check=False).returncode == 0


def _has_docker_image(image: str) -> bool:
    if not _has_docker():
        return False
    return subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False).returncode == 0


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


def _containers_for_run(run_id: str) -> list[dict[str, str]]:
    proc = subprocess.run(
        [
            "docker",
            "ps",
            "-a",
            "--filter",
            f"label={DOCKER_LABEL_RUN_ID}={run_id}",
            "--format",
            "{{.ID}}\t{{.Names}}\t{{.Status}}\t{{.Labels}}",
        ],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    rows: list[dict[str, str]] = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 4:
            rows.append({"id": parts[0], "name": parts[1], "status": parts[2], "labels": parts[3]})
    return rows


def _active_mounts_under(root: Path) -> list[str]:
    prefix = str(root.resolve())
    found: list[str] = []
    with Path("/proc/self/mountinfo").open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 5 and parts[4].startswith(prefix):
                found.append(parts[4])
    return found


@pytest.fixture(scope="module", autouse=True)
def built_native_binaries() -> None:
    proc = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"make failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 1. Contracts, CLI error handling, help text, and stale command hint
# ---------------------------------------------------------------------------


def test_contracts_env_constants() -> None:
    assert PF_TRACE_ACTIVE_ENV == "PF_TRACE_ACTIVE"
    assert PF_WORKSPACE_ROOT_ENV == "PF_WORKSPACE_ROOT"


def test_cli_handle_run_catches_runtime_error_with_axi_format() -> None:
    @dataclass
    class _FailingRunner:
        workspace_root: str = "/app"
        session: str = "w1"
        store: object | None = None
        boundary: object | None = None

        def run(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("command window already active for session w1")

        def run_at_base(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("snapshot mount failed: boom")

    disp = PFCliDispatcher(_FailingRunner())

    r_text = disp.dispatch(["run", "--", "echo", "hi"])
    assert r_text.exit_code == 1
    assert r_text.stderr == ""
    assert "error: command window already active" in r_text.stdout
    assert "help:" in r_text.stdout
    assert "pf run --at-base" in r_text.stdout
    assert "internal error" not in r_text.stdout

    r_json = disp.dispatch(["run", "--json", "--", "echo", "hi"])
    assert r_json.exit_code == 1
    payload = json.loads(r_json.stdout)
    assert payload["kind"] == "error"
    assert "command window already active" in payload["error"]
    assert "help" in payload

    ab_text = disp.dispatch(["run", "--at-base", "--", "echo", "hi"])
    assert ab_text.exit_code == 1
    assert "error: snapshot mount failed: boom" in ab_text.stdout
    assert "internal error" not in ab_text.stdout

    ab_json = disp.dispatch(["--json", "run", "--at-base", "--", "echo", "hi"])
    assert ab_json.exit_code == 1
    ab_payload = json.loads(ab_json.stdout)
    assert ab_payload["kind"] == "error"
    assert ab_payload["error"] == "snapshot mount failed: boom"


def test_cli_help_and_stale_hint_updated() -> None:
    assert "--at-base" in _TOP_HELP
    assert "--at PUB" in _TOP_HELP
    assert "already traced" in _TOP_HELP
    assert "pf run --at-base --" in _TOP_HELP

    run_help = _SUB_HELP["run"]
    assert "already lineage-traced" in run_help
    assert "passes through" in run_help
    assert "--at-base" in run_help
    assert "--at PUB" in run_help

    # Stale hint in `pf status` must guide direct rebuild/re-run, not `pf run --`.
    stale_test = SimpleNamespace(
        format_compact=lambda: "tests/test_app.py::test_ok [pass, a1] (from app.py@v1, now @v2)",
    )
    report = StatusReport(
        session_id="w1",
        basis=1,
        trunk_head=1,
        drafts=(DraftEntry(path="app.py", version=2, tier=Tier.SOURCE, mode=0o100644, size=10, base_version=1),),
        staleness=StalenessReport(
            session_id="w1",
            stale_artifacts=(),
            stale_tests=(stale_test,),  # type: ignore[arg-type]
        ),
    )
    rendered = format_status_text(report)
    assert "Rebuild stale artifacts or re-run stale tests directly to refresh lineage" in rendered
    assert "Run `pf run -- <cmd>`" not in rendered


def test_at_base_container_name_length_and_format() -> None:
    short_name = _at_base_container_name("TB4-R1-4.2-PF-001", "worker-1")
    assert short_name.startswith("tb4-r1-pf-")
    assert "-worker-1-atbase-" in short_name
    assert len(short_name) <= 63

    long_name = _at_base_container_name("TB4-R1-VERY-LONG-RUN-IDENTIFIER-1234567890-ABCDEF", "worker-long-name")
    assert long_name.startswith("tb4-r1-pf-")
    assert "-atbase-" in long_name
    assert len(long_name) <= 63


# ---------------------------------------------------------------------------
# 2. C11 `pf-trace` env propagation & `pf run` local passthrough (host)
# ---------------------------------------------------------------------------


def test_pf_trace_sets_trace_active_and_attempt_id_and_passthrough_inherits_lineage(tmp_path: Path) -> None:
    trace_file = tmp_path / "trace.jsonl"
    ws = tmp_path / "ws"
    ws.mkdir()
    src = ws / "input.txt"
    src.write_text("hello-lineage\n", encoding="utf-8")
    dst = ws / "output.txt"

    # Point PF_RPC_SOCK to a nonexistent path to prove nested `pf run` NEVER calls RPC.
    env = {
        **os.environ,
        "PF_RPC_SOCK": str(tmp_path / "nonexistent.sock"),
        PF_WORKSPACE_ROOT_ENV: str(ws),
    }
    env.pop(PF_TRACE_ACTIVE_ENV, None)
    env.pop("PF_ATTEMPT_ID", None)

    cmd = (
        f'printf "TA=%s AID=%s\\n" "$PF_TRACE_ACTIVE" "$PF_ATTEMPT_ID"; '
        f'"{PF_BIN}" run -- sh -c \'cat "{src}" > "{dst}"; echo "INNER_OK"; exit 0\''
    )
    proc = subprocess.run(
        [str(PF_TRACE_BIN), "--out", str(trace_file), "--attempt-id", "att-nested-1", "--", "/bin/sh", "-c", cmd],
        cwd=ws,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"
    assert proc.stdout == "TA=1 AID=att-nested-1\nINNER_OK\n"
    assert proc.stderr == DIAG_LINE
    assert dst.read_text(encoding="utf-8") == "hello-lineage\n"

    # Verify outer pf-trace recorded both input.txt read and output.txt write!
    events = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    open_paths = {ev.get("path") for ev in events if ev.get("kind") == "open"}
    assert str(src.resolve()) in open_paths
    assert str(dst.resolve()) in open_paths
    assert any(ev.get("kind") == "cmd_start" and ev.get("attempt_id") == "att-nested-1" for ev in events)


def test_pf_run_passthrough_validation_json_and_cwd(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    sub_a = ws / "sub_a"
    sub_b = ws / "sub_b" / "deep"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)

    base_env = {
        **os.environ,
        PF_TRACE_ACTIVE_ENV: "1",
        PF_WORKSPACE_ROOT_ENV: str(ws),
        "PF_RPC_SOCK": str(tmp_path / "missing.sock"),
    }

    # Unknown flag -> AXI usage error, exit 2
    r_unk = subprocess.run(
        [str(PF_BIN), "run", "--bogus", "--", "echo", "hi"],
        cwd=ws,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_unk.returncode == 2
    assert "error: unknown flag '--bogus' for `run`" in r_unk.stdout
    assert "usage: pf run" in r_unk.stdout

    # Invalid --timeout values -> AXI usage error, exit 2
    for bad_t in ("0", "-5", "abc", "nan", "inf"):
        r_t = subprocess.run(
            [str(PF_BIN), "run", "--timeout", bad_t, "--", "echo", "hi"],
            cwd=ws,
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_t.returncode == 2, f"timeout={bad_t!r} should fail with exit 2"
        assert "invalid --timeout value" in r_t.stdout

    # Missing <cmd> -> AXI usage error, exit 2
    for argv in (["run"], ["run", "--"], ["run", "--timeout", "5"]):
        r_miss = subprocess.run([str(PF_BIN), *argv], cwd=ws, env=base_env, capture_output=True, text=True, check=False)
        assert r_miss.returncode == 2
        assert "missing command to execute" in r_miss.stdout

    # --json inside traced shell -> exact single-line AXI JSON error, exit 2
    expected_json = {
        "error": "`pf run --json` is not supported inside an already-traced shell",
        "hint": "run the command directly without `pf run`",
    }
    for argv in (["run", "--json", "--", "echo", "hi"], ["--json", "run", "--", "echo", "hi"]):
        r_json = subprocess.run([str(PF_BIN), *argv], cwd=ws, env=base_env, capture_output=True, text=True, check=False)
        assert r_json.returncode == 2
        assert r_json.stderr == ""
        assert len(r_json.stdout.splitlines()) == 1
        assert json.loads(r_json.stdout) == expected_json

    # --cwd resolves relative to PF_WORKSPACE_ROOT, NOT current shell cwd (sub_a)!
    r_cwd = subprocess.run(
        [str(PF_BIN), "run", "--cwd", "sub_b/deep", "--", "pwd"],
        cwd=sub_a,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_cwd.returncode == 0
    assert r_cwd.stdout.strip() == str(sub_b.resolve())
    assert r_cwd.stderr == DIAG_LINE

    # --cwd . resolves to workspace root even when shell cwd is sub_a
    r_dot = subprocess.run(
        [str(PF_BIN), "run", "--cwd", ".", "--", "pwd"],
        cwd=sub_a,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_dot.returncode == 0
    assert r_dot.stdout.strip() == str(ws.resolve())

    # Global --cwd before `run` and normalized internal `..` within root
    r_gcwd = subprocess.run(
        [str(PF_BIN), "--cwd=sub_a/../sub_b/deep", "run", "pwd"],
        cwd=sub_a,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_gcwd.returncode == 0
    assert r_gcwd.stdout.strip() == str(sub_b.resolve())

    # Absolute path and `..` escape rejected -> AXI error on stdout, exit 1
    for bad_cwd in ("/etc", "..", "../ws", "sub_a/../../etc"):
        r_bad = subprocess.run(
            [str(PF_BIN), "run", "--cwd", bad_cwd, "--", "pwd"],
            cwd=sub_a,
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_bad.returncode == 1, f"bad_cwd={bad_cwd!r} should exit 1"
        assert "cwd must stay within workspace root" in r_bad.stdout
        assert r_bad.stderr == ""

    # Missing target subdir -> AXI error, exit 1
    r_enoent = subprocess.run(
        [str(PF_BIN), "run", "--cwd", "does_not_exist", "--", "pwd"],
        cwd=ws,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_enoent.returncode == 1
    assert "cannot change directory" in r_enoent.stdout

    # Fallback to current cwd when PF_WORKSPACE_ROOT is unset
    no_root_env = dict(base_env)
    no_root_env.pop(PF_WORKSPACE_ROOT_ENV, None)
    r_fb = subprocess.run(
        [str(PF_BIN), "run", "--cwd", "sub_a", "--", "pwd"],
        cwd=ws,
        env=no_root_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_fb.returncode == 0
    assert r_fb.stdout.strip() == str(sub_a.resolve())


def test_pf_run_passthrough_timeout_and_signal_forwarding(tmp_path: Path) -> None:
    env = {
        **os.environ,
        PF_TRACE_ACTIVE_ENV: "1",
        "PF_RPC_SOCK": str(tmp_path / "missing.sock"),
    }

    # Propagates non-zero child exit code under --timeout
    r_rc = subprocess.run(
        [str(PF_BIN), "run", "--timeout", "5", "--", "/bin/sh", "-c", "echo out; exit 7"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_rc.returncode == 7
    assert r_rc.stdout == "out\n"
    assert r_rc.stderr == DIAG_LINE

    # Timeout triggers SIGTERM -> exit 124 and kills grandchildren
    pid_file = tmp_path / "grandchild.pid"
    t0 = time.monotonic()
    r_to = subprocess.run(
        [
            str(PF_BIN),
            "run",
            "--timeout",
            "0.4",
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
    assert elapsed < 3.0
    assert pid_file.is_file()
    gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
    time.sleep(0.1)
    with pytest.raises(ProcessLookupError):
        os.kill(gc_pid, 0)

    # Outer pf-trace timeout forwards SIGTERM to `pf` which forwards to -child_pid!
    trace_file = tmp_path / "outer_cancel.jsonl"
    gc_pid_file2 = tmp_path / "grandchild2.pid"
    t1 = time.monotonic()
    r_outer = subprocess.run(
        [
            str(PF_TRACE_BIN),
            "--out",
            str(trace_file),
            "--timeout-ms",
            "400",
            "--kill-grace-ms",
            "400",
            "--",
            str(PF_BIN),
            "run",
            "--timeout",
            "30",
            "--",
            "/bin/sh",
            "-c",
            f"sleep 30 & echo $! > {gc_pid_file2}; wait",
        ],
        env={**os.environ, "PF_RPC_SOCK": str(tmp_path / "missing.sock")},
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed2 = time.monotonic() - t1
    assert r_outer.returncode == 124
    assert elapsed2 < 3.0
    assert gc_pid_file2.is_file()
    gc_pid2 = int(gc_pid_file2.read_text(encoding="utf-8").strip())
    time.sleep(0.1)
    with pytest.raises(ProcessLookupError):
        os.kill(gc_pid2, 0)


def test_pf_run_help_and_at_base_still_use_rpc_under_trace_active(tmp_path: Path) -> None:
    sock_path = tmp_path / "pf.sock"

    def handler(
        req: RpcRequestFrame,
        _cancel: threading.Event,
        _cfs: list[RpcCancelFrame],
        _c: socket.socket,
    ) -> RpcResponseFrame:
        return RpcResponseFrame(
            exit_code=0,
            stdout=json.dumps({"argv": list(req.argv), "stdin": (req.decode_stdin() or b"").decode()}) + "\n",
        )

    env = {
        **os.environ,
        PF_TRACE_ACTIVE_ENV: "1",
        "PF_RPC_SOCK": str(sock_path),
    }
    with StubRpcServer(sock_path, handler) as srv:
        r_help = subprocess.run([str(PF_BIN), "run", "--help"], env=env, capture_output=True, text=True, check=True)
        assert json.loads(r_help.stdout)["argv"] == ["run", "--help"]

        r_ab = subprocess.run(
            [str(PF_BIN), "run", "--at-base", "--", "cat"],
            input="hello-at-base",
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        ab_data = json.loads(r_ab.stdout)
        assert ab_data["argv"] == ["run", "--at-base", "--", "cat"]
        assert ab_data["stdin"] == "hello-at-base"

        r_at = subprocess.run(
            [str(PF_BIN), "run", "--at", "2", "--", "cat"],
            input="hello-pub2",
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        at_data = json.loads(r_at.stdout)
        assert at_data["argv"] == ["run", "--at", "2", "--", "cat"]
        assert at_data["stdin"] == "hello-pub2"

        assert len(srv.requests) == 3


# ---------------------------------------------------------------------------
# 3. Zero-Python BusyBox container test for nested `pf-trace` + `pf run`
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_docker_image(PYTHONLESS_IMAGE), reason=f"Docker image {PYTHONLESS_IMAGE} unavailable")
def test_busybox_zero_python_nested_pf_run_passthrough(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    (app_dir / "sub").mkdir(parents=True)
    (app_dir / "sub" / "data.txt").write_text("busybox-data\n", encoding="utf-8")
    trace_dir = tmp_path / "trace"
    trace_dir.mkdir()
    os.chmod(tmp_path, 0o755)
    os.chmod(app_dir, 0o777)
    os.chmod(app_dir / "sub", 0o777)
    os.chmod(trace_dir, 0o777)

    script = r"""
set -eu
/e2e_workspace/bin/pf-trace --out /trace/out.jsonl --attempt-id att-bb-nested -- sh -c '
  set -eu
  echo "===ENV==="
  printf "%s|%s\n" "$PF_TRACE_ACTIVE" "$PF_ATTEMPT_ID"
  echo "===CWD_AND_READ==="
  /e2e_workspace/bin/pf run --cwd sub -- sh -c "pwd; cat data.txt"
  echo "===TIMEOUT==="
  if /e2e_workspace/bin/pf run --timeout 0.3 -- sleep 10; then
    echo "UNEXPECTED_OK"
    exit 99
  else
    echo "TO_RC=$?"
  fi
  echo "===JSON_ERR==="
  if /e2e_workspace/bin/pf run --json -- echo hi; then
    echo "UNEXPECTED_JSON_OK"
    exit 98
  else
    echo "JSON_RC=$?"
  fi
'
"""
    proc = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--cap-add",
            "SYS_PTRACE",
            "--security-opt",
            "seccomp=unconfined",
            "-v",
            f"{BUILD_DIR}:{CONTAINER_BIN_DIR}:ro",
            "-v",
            f"{app_dir}:/app",
            "-v",
            f"{trace_dir}:/trace",
            "-w",
            "/app",
            "-e",
            "PF_WORKSPACE_ROOT=/app",
            "-e",
            "PF_RPC_SOCK=/nonexistent/pf.sock",
            PYTHONLESS_IMAGE,
            "sh",
            "-c",
            script,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "1|att-bb-nested\n" in proc.stdout
    assert "/app/sub\nbusybox-data\n" in proc.stdout
    assert "TO_RC=124\n" in proc.stdout
    assert "JSON_RC=2\n" in proc.stdout
    assert "`pf run --json` is not supported inside an already-traced shell" in proc.stdout
    assert DIAG_LINE.strip() in proc.stderr

    events = [json.loads(line) for line in (trace_dir / "out.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    open_paths = {ev.get("path") for ev in events if ev.get("kind") == "open"}
    assert "/app/sub/data.txt" in open_paths


# ---------------------------------------------------------------------------
# 4. Plan B: Real PFRuntime container `at_base_runner` E2E tests
# ---------------------------------------------------------------------------


def _run_pf_runtime_at_base_e2e(host_user_fallback: bool) -> None:
    """Full real-Docker + real-libfuse3 + real-pf-trace test for `PFRuntime` Plan B & nested `pf run`."""
    run_id = f"TB4-R1-ATBASE-{uuid.uuid4().hex[:6]}"
    with tempfile.TemporaryDirectory(prefix="pf-atbase-e2e-") as td:
        run_dir = Path(td) / "run"
        run_dir.mkdir(mode=0o755)
        adapter = HarborAdapter()
        spec = adapter.load_task(WAL_TASK_DIR)
        board = BoardService(run_dir / BOARD_DB_FILENAME)
        board_rpc_dir = run_dir / "runtime" / "board-rpc"
        board_rpc_dir.mkdir(parents=True, exist_ok=True)

        rt = PFRuntime(
            run_dir=run_dir,
            run_id=run_id,
            spec=spec,
            adapter=adapter,
            board=board,
            board_rpc_dir=board_rpc_dir,
            allow_internet=False,
            host_user_fallback=host_user_fallback,
            native_bin_dir=BUILD_DIR,
            agent_image=WAL_AGENT_IMAGE,
        )
        try:
            rt.prepare(["w1"])
            handle = rt.start_worker("w1")
            ws = handle.workspace

            # 1. Verify PF_WORKSPACE_ROOT and PF_TRACE_ACTIVE inside traced bash tool call.
            r_env = ws.call(
                "bash",
                {"command": 'printf "WS=%s TA=%s\\n" "$PF_WORKSPACE_ROOT" "$PF_TRACE_ACTIVE"'},
            )
            assert r_env["exit_code"] == 0, r_env
            assert f"WS={spec.workdir} TA=1" in r_env["output"]

            # 2. Create a subdir + file, publish as pub #2, then edit in draft (uncommitted).
            r_pub = ws.call(
                "bash",
                {
                    "command": (
                        "mkdir -p probe_dir && "
                        'printf "pub2-version\\n" > probe_dir/marker.txt && '
                        'pf publish probe_dir/marker.txt -m "add marker pub2"'
                    )
                },
            )
            assert r_pub["exit_code"] == 0, r_pub
            assert "published: #2" in r_pub["output"]

            r_draft = ws.call("bash", {"command": 'printf "draft-dirty-version\\n" > probe_dir/marker.txt'})
            assert r_draft["exit_code"] == 0, r_draft

            # 3. Inside an ACTIVE traced bash window, run `pf run --at-base` and `pf run --at 1`!
            #    - `--at-base` must see pub #2 (basis), NOT draft-dirty-version.
            #    - `--at 1` must see seed (where probe_dir/marker.txt does not exist!).
            #    - COW write inside `--at-base` succeeds and must NOT pollute live drafts.
            r_ab = ws.call(
                "bash",
                {
                    "command": (
                        'pf run --at-base --cwd probe_dir -- sh -c '
                        '\'printf "WS=%s CONTENT=%s\\n" "$PF_WORKSPACE_ROOT" "$(cat marker.txt)"; '
                        'echo "ephemeral-cow" > cow_only.txt; cat cow_only.txt\''
                    )
                },
            )
            assert r_ab["exit_code"] == 0, r_ab
            assert f"WS={spec.workdir} CONTENT=pub2-version" in r_ab["output"]
            assert "ephemeral-cow" in r_ab["output"]
            assert "draft-dirty-version" not in r_ab["output"]

            # Confirm live draft is completely untouched and cow_only.txt did NOT leak into live workspace!
            r_live = ws.call("bash", {"command": "cat probe_dir/marker.txt && test ! -e probe_dir/cow_only.txt"})
            assert r_live["exit_code"] == 0, r_live
            assert "draft-dirty-version" in r_live["output"]

            # 4. `--at 1` sees seed publication #1 (probe_dir does not exist yet).
            r_at1 = ws.call("bash", {"command": "pf run --at 1 -- test ! -e probe_dir/marker.txt && echo SEED_CLEAN"})
            assert r_at1["exit_code"] == 0, r_at1
            assert "SEED_CLEAN" in r_at1["output"]

            # 5. `--at-base` with stdin pipe + `--json` works cleanly.
            r_stdin = ws.call("bash", {"command": 'printf "stdin-payload-42" | pf run --at-base --json -- cat'})
            assert r_stdin["exit_code"] == 0, r_stdin
            ab_json = json.loads(r_stdin["output"].strip())
            assert ab_json["publication"] == 2
            assert ab_json["stdout"] == "stdin-payload-42"
            assert ab_json["exit_code"] == 0
            assert ab_json["timed_out"] is False
            assert ab_json["cancelled"] is False

            # 6. `--at-base` with invalid --cwd returns clean AXI error (exit 1, no internal error).
            r_badcwd = ws.call("bash", {"command": "pf run --at-base --cwd no_such_dir -- pwd"})
            assert r_badcwd["exit_code"] == 1
            assert "error:" in r_badcwd["output"]
            assert "internal error" not in r_badcwd["output"]

            # 7. `--at-base` with --timeout triggers exit 124 and leaves zero leaked containers/mounts.
            r_to = ws.call("bash", {"command": "pf run --at-base --timeout 1 --json -- sleep 30"})
            assert r_to["exit_code"] == 124, r_to
            to_json = json.loads(r_to["output"].strip())
            assert to_json["timed_out"] is True
            assert to_json["exit_code"] == 124

            # 8. Inspect live ephemeral container labels while `--at-base` is running + test SIGTERM cancellation!
            observed_atbase_ctrs: list[dict[str, str]] = []
            cancel_done = threading.Event()
            cancel_res: dict[str, Any] = {}

            def _run_cancel_call() -> None:
                cancel_res.update(
                    ws.call(
                        "bash",
                        {
                            "command": (
                                "pf run --at-base -- sleep 30 & "
                                "PID=$!; sleep 2; kill -TERM $PID; wait $PID"
                            )
                        },
                    )
                )
                cancel_done.set()

            th = threading.Thread(target=_run_cancel_call, daemon=True)
            th.start()
            deadline = time.monotonic() + 8.0
            while not cancel_done.is_set() and time.monotonic() < deadline:
                for c in _containers_for_run(run_id):
                    if "org.provenancefs.role=at-base" in c["labels"]:
                        observed_atbase_ctrs.append(c)
                        break
                if observed_atbase_ctrs:
                    break
                time.sleep(0.1)
            th.join(timeout=15.0)
            assert cancel_done.is_set()
            assert cancel_res["exit_code"] == 143, cancel_res

            # Verify ephemeral container labels match swe-milestone-watch expectations!
            assert observed_atbase_ctrs, "expected to observe live ephemeral at-base container"
            lbls = observed_atbase_ctrs[0]["labels"]
            assert observed_atbase_ctrs[0]["name"].startswith("tb4-r1-pf-")
            assert f"{DOCKER_LABEL_RUN_ID}={run_id}" in lbls
            assert f"{DOCKER_LABEL_ARM}=pf" in lbls
            assert f"{DOCKER_LABEL_SESSION_ID}=w1" in lbls
            assert "org.provenancefs.role=at-base" in lbls
            assert "org.provenancefs.parent-worker-id=w1" in lbls
            # Crucial: must NOT set org.provenancefs.worker-id so swe-watch live_ctr_by_worker stays on w1!
            assert f"{DOCKER_LABEL_WORKER_ID}=" not in lbls

            # 9. Nested `pf run -- <cmd>` inside traced bash passes through cleanly and records lineage!
            r_nested = ws.call(
                "bash",
                {"command": "pf run -- sh -c 'cat probe_dir/marker.txt > probe_dir/copied.txt; echo NESTED_OK'"},
            )
            assert r_nested["exit_code"] == 0, r_nested
            assert "NESTED_OK" in r_nested["output"]
            assert "command window already active" not in r_nested["output"]
            assert DIAG_LINE.strip() in r_nested["output"]
            assert r_nested.get("act_id")
            r_show = ws.call("bash", {"command": f"pf show {r_nested['act_id']}"})
            assert r_show["exit_code"] == 0, r_show
            assert "probe_dir/marker.txt" in r_show["output"]
            assert "probe_dir/copied.txt" in r_show["output"]

            # 10. Zero leaked ephemeral containers and zero leaked snapshot mounts!
            remaining = _containers_for_run(run_id)
            assert len(remaining) == 1, f"expected only worker w1 container, got: {remaining}"
            assert remaining[0]["name"] == handle.container_name
            snap_tmp = rt.pf_state_dir / "snapshots-tmp"
            assert _active_mounts_under(snap_tmp) == []
            if snap_tmp.exists():
                assert list(snap_tmp.iterdir()) == []
        finally:
            rt.close()
            board.close()

        assert _containers_for_run(run_id) == []
        assert _active_mounts_under(run_dir) == []


@pytest.mark.skipif(
    not (_has_docker_image(WAL_AGENT_IMAGE) and _has_fuse3() and WAL_TASK_DIR.is_dir()),
    reason="Real Docker wal-recovery-ordering agent image + libfuse3 required",
)
@pytest.mark.parametrize(
    "host_user_fallback",
    [
        pytest.param(
            False,
            marks=pytest.mark.skipif(
                not is_user_allow_other_enabled(),
                reason="/etc/fuse.conf user_allow_other not enabled",
            ),
            id="allow_other",
        ),
        pytest.param(True, id="rslave_host_user_fallback"),
    ],
)
def test_pf_runtime_real_container_at_base_and_nested_pf_run(host_user_fallback: bool) -> None:
    _run_pf_runtime_at_base_e2e(host_user_fallback=host_user_fallback)
