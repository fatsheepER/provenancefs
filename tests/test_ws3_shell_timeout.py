"""WS-3 tests: default shell timeout convergence (120s), optional `timeout_sec`, and readable timeout receipts."""

from __future__ import annotations

import copy
import os
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from pf_core.cli import PFCliDispatcher
from pf_core.contracts import CONTAINER_BIN_DIR, PF_TRACE_DIR
from pf_core.observer import DEFAULT_COMMAND_TIMEOUT_SEC, TimeoutBudget
from pf_runner.contracts import DOCKER_LABEL_RUN_ID
from pf_runner.host_loop import (
    DEFAULT_BASH_TIMEOUT_SEC,
    DEFAULT_HOST_NATIVE_BIN_DIR,
    MAX_BASH_TIMEOUT_SEC,
    SYSTEM,
    ContainerToolWorkspace,
    LocalToolWorkspace,
    ToolCancelled,
    _format_timeout_notice,
    _run_direct_shell,
    _run_traced_shell,
    validate_tool_args,
)
from pf_runner.host_provider import (
    RESPONSES_TOOLS,
    TOOL_SCHEMAS,
    TOOLS,
    Provider,
    _strictify_schema,
    responses_tools,
)

pytestmark = pytest.mark.real_stack

ZERO_PYTHON_IMAGE = "swe-milestone-preflight/busybox:1.37.0"


def _docker_has_image(image: str) -> bool:
    if not shutil.which("docker"):
        return False
    proc = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    return proc.returncode == 0


# ---------------------------------------------------------------------------
# 1. Default timeout constants, `pf run --timeout` precedence, & SYSTEM prompt
# ---------------------------------------------------------------------------


def test_ws3_default_timeout_constants_and_system_prompt() -> None:
    assert DEFAULT_BASH_TIMEOUT_SEC == 120.0
    assert MAX_BASH_TIMEOUT_SEC == 600.0
    assert DEFAULT_COMMAND_TIMEOUT_SEC == 120.0
    assert TimeoutBudget().command_timeout_sec == 120.0
    assert "bash(command, timeout_sec)" in SYSTEM


def test_ws3_pf_run_default_and_explicit_timeout_precedence() -> None:
    captured_timeouts: list[float | None] = []

    class _FakeRunner:
        store = MagicMock()
        session = "s1"
        workspace_root = "/app"

        def run(self, argv: list[str], *, cwd: str = ".", timeout: float | None = None, **_kw: Any) -> Any:
            _ = (argv, cwd)
            captured_timeouts.append(timeout)
            return SimpleNamespace(returncode=0, stdout="ok\n", stderr="", cancelled=False)

    dispatcher = PFCliDispatcher(_FakeRunner())

    # Default `pf run` uses DEFAULT_COMMAND_TIMEOUT_SEC (120.0).
    resp_default = dispatcher.dispatch(["run", "--", "echo", "hi"], cwd=".")
    assert resp_default.exit_code == 0
    assert captured_timeouts[-1] == 120.0

    # Explicit `--timeout <val>` and `--timeout=<val>` take precedence over default 120.0.
    resp_flag = dispatcher.dispatch(["run", "--timeout", "300", "--", "echo", "hi"], cwd=".")
    assert resp_flag.exit_code == 0
    assert captured_timeouts[-1] == 300.0

    resp_eq = dispatcher.dispatch(["run", "--timeout=45.5", "--", "echo", "hi"], cwd=".")
    assert resp_eq.exit_code == 0
    assert captured_timeouts[-1] == 45.5


# ---------------------------------------------------------------------------
# 2. `TOOL_SCHEMAS["bash"]` & `_strictify_schema()` OpenAI Responses validation
# ---------------------------------------------------------------------------


def test_ws3_bash_tool_schema_and_responses_strictify() -> None:
    bash_spec = TOOL_SCHEMAS["bash"]
    assert bash_spec["required"] == ["command"]
    assert "timeout_sec" in bash_spec["properties"]
    assert bash_spec["properties"]["timeout_sec"]["type"] == "integer"
    assert "120" in bash_spec["properties"]["timeout_sec"]["description"]
    assert "600" in bash_spec["properties"]["timeout_sec"]["description"]

    # Chat Completions schema: `timeout_sec` is optional integer.
    chat_bash = next(t for t in TOOLS if t["function"]["name"] == "bash")
    chat_params = chat_bash["function"]["parameters"]
    assert chat_params["required"] == ["command"]
    assert chat_params["additionalProperties"] is False
    assert chat_params["properties"]["timeout_sec"]["type"] == "integer"

    # Direct `_strictify_schema()` check on deep copy of bash parameters.
    strict_params = _strictify_schema(copy.deepcopy(chat_params))
    assert strict_params["additionalProperties"] is False
    assert strict_params["required"] == ["command", "timeout_sec"]
    assert strict_params["properties"]["command"]["type"] == "string"
    assert strict_params["properties"]["timeout_sec"]["type"] == ["integer", "null"]
    # OpenAI Responses strict mode forbids unsupported numeric range keywords in schema.
    assert "minimum" not in strict_params["properties"]["timeout_sec"]
    assert "maximum" not in strict_params["properties"]["timeout_sec"]

    # `RESPONSES_TOOLS` & `responses_tools(TOOLS)` agree and remain strict.
    for tool_list in (RESPONSES_TOOLS, responses_tools(TOOLS)):
        resp_bash = next(t for t in tool_list if t["name"] == "bash")
        assert resp_bash["strict"] is True
        assert resp_bash["parameters"]["additionalProperties"] is False
        assert set(resp_bash["parameters"]["required"]) == {"command", "timeout_sec"}
        assert resp_bash["parameters"]["properties"]["command"]["type"] == "string"
        assert resp_bash["parameters"]["properties"]["timeout_sec"]["type"] == ["integer", "null"]

    # Both provider request payloads expose the symmetric `timeout_sec` property.
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]
    chat_body = Provider.opencode_deepseek_v41_flash().body(msgs, TOOLS)
    resp_body = Provider.openai_gpt_62_sol().body(msgs, TOOLS)
    chat_body_bash = next(t for t in chat_body["tools"] if t["function"]["name"] == "bash")
    resp_body_bash = next(t for t in resp_body["tools"] if t["name"] == "bash")
    assert "timeout_sec" in chat_body_bash["function"]["parameters"]["properties"]
    assert resp_body_bash["parameters"]["properties"]["timeout_sec"]["type"] == ["integer", "null"]


# ---------------------------------------------------------------------------
# 3. `validate_tool_args()` boundary cases
# ---------------------------------------------------------------------------


def test_ws3_validate_tool_args_timeout_sec_boundaries() -> None:
    # Omitted and None both map to default (key absent in cleaned args).
    assert validate_tool_args("bash", {"command": "echo hi"}) == {"command": "echo hi"}
    assert validate_tool_args("bash", {"command": "echo hi", "timeout_sec": None}) == {"command": "echo hi"}

    # Valid inclusive bounds: 1, 120, 600.
    for valid_val in (1, 120, 600):
        assert validate_tool_args("bash", {"command": "echo hi", "timeout_sec": valid_val}) == {
            "command": "echo hi",
            "timeout_sec": valid_val,
        }

    # Out-of-range integers rejected cleanly.
    for bad_range in (0, -1, -60, 601, 10_000):
        with pytest.raises(ValueError, match=r"timeout_sec.*between 1 and 600"):
            validate_tool_args("bash", {"command": "echo hi", "timeout_sec": bad_range})

    # Booleans, strings, floats, containers rejected cleanly.
    for bad_type in (True, False, "10", 12.5, [10], {"sec": 10}):
        with pytest.raises(ValueError, match=r"timeout_sec.*must be an integer"):
            validate_tool_args("bash", {"command": "echo hi", "timeout_sec": bad_type})


# ---------------------------------------------------------------------------
# 4. `LocalToolWorkspace` & `ContainerToolWorkspace` timeout selection & clamping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trace_enabled", [False, True])
def test_ws3_local_workspace_timeout_selection_and_wall_clamping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trace_enabled: bool,
) -> None:
    captured: list[float] = []

    def _fake_direct(_prefix: Any, _shell: str, _cmd: str, *, timeout_sec: float, **_kw: Any) -> dict[str, Any]:
        captured.append(timeout_sec)
        return {"exit_code": 0, "output": "ok", "bytes": 2, "truncated": False, "duration_ms": 1}

    def _fake_traced(_prefix: Any, _shell: str, _cmd: str, *, timeout_sec: float, **_kw: Any) -> dict[str, Any]:
        captured.append(timeout_sec)
        return {"exit_code": 0, "output": "ok", "bytes": 2, "truncated": False, "duration_ms": 1}

    monkeypatch.setattr("pf_runner.host_loop._run_direct_shell", _fake_direct)
    monkeypatch.setattr("pf_runner.host_loop._run_traced_shell", _fake_traced)

    # Default instance timeout is DEFAULT_BASH_TIMEOUT_SEC (120.0).
    ws_default = LocalToolWorkspace(tmp_path, trace_enabled=trace_enabled)
    assert ws_default._bash_timeout_sec == 120.0

    # Custom instance timeout preserved when `timeout_sec` omitted or None.
    ws = LocalToolWorkspace(tmp_path, trace_enabled=trace_enabled, bash_timeout_sec=17.5)
    ws.call("bash", {"command": "echo 1"})
    assert captured[-1] == pytest.approx(17.5)

    ws.call("bash", {"command": "echo 2", "timeout_sec": None})
    assert captured[-1] == pytest.approx(17.5)

    # Explicit `timeout_sec` overrides instance default (both shorter and longer).
    ws.call("bash", {"command": "echo 3", "timeout_sec": 5})
    assert captured[-1] == pytest.approx(5.0)

    ws.call("bash", {"command": "echo 4", "timeout_sec": 300})
    assert captured[-1] == pytest.approx(300.0)

    # `wall_deadline` clamps explicit `timeout_sec` when remaining wall time is smaller.
    ws.configure_cancellation(cancel_event=threading.Event(), wall_deadline=time.monotonic() + 8.0)
    ws.call("bash", {"command": "echo 5", "timeout_sec": 300})
    assert 1.0 <= captured[-1] <= 8.5

    # When explicit `timeout_sec` is smaller than remaining wall time, explicit value wins.
    ws.configure_cancellation(cancel_event=threading.Event(), wall_deadline=time.monotonic() + 200.0)
    ws.call("bash", {"command": "echo 6", "timeout_sec": 12})
    assert captured[-1] == pytest.approx(12.0)

    # Past `wall_deadline` aborts before launching the shell (`ToolCancelled`, TB4-R3-7.1).
    ws.configure_cancellation(cancel_event=threading.Event(), wall_deadline=time.monotonic() - 5.0)
    with pytest.raises(ToolCancelled):
        ws.call("bash", {"command": "echo 7", "timeout_sec": 120})

    # Invalid `timeout_sec` returns structured error without invoking shell.
    before_len = len(captured)
    err = ws.call("bash", {"command": "echo 8", "timeout_sec": 601})
    assert "error" in err
    assert "timeout_sec" in err["error"]
    assert len(captured) == before_len


@pytest.mark.parametrize("trace_enabled", [False, True])
def test_ws3_container_workspace_timeout_selection_and_wall_clamping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trace_enabled: bool,
) -> None:
    captured: list[float] = []

    def _fake_direct(_prefix: Any, _shell: str, _cmd: str, *, timeout_sec: float, **_kw: Any) -> dict[str, Any]:
        captured.append(timeout_sec)
        return {"exit_code": 0, "output": "ok", "bytes": 2, "truncated": False, "duration_ms": 1}

    def _fake_traced(_prefix: Any, _shell: str, _cmd: str, *, timeout_sec: float, **_kw: Any) -> dict[str, Any]:
        captured.append(timeout_sec)
        return {"exit_code": 0, "output": "ok", "bytes": 2, "truncated": False, "duration_ms": 1}

    monkeypatch.setattr("pf_runner.host_loop._run_direct_shell", _fake_direct)
    monkeypatch.setattr("pf_runner.host_loop._run_traced_shell", _fake_traced)

    cws = object.__new__(ContainerToolWorkspace)
    cws._container_id = "cid-ws3"
    cws._workdir = "/workspace"
    cws._user = None
    cws._shell_bin = "/bin/sh"
    cws._fsop_bin = "/e2e_workspace/bin/pf-fsop"
    cws._trace_bin = "/e2e_workspace/bin/pf-trace"
    cws._trace_enabled = trace_enabled
    cws._trace_channel = None
    cws._host_trace_dir = tmp_path / "traces"
    cws._container_trace_dir = PF_TRACE_DIR
    cws._trace_skip_prefixes = ()
    cws._bash_timeout_sec = 25.0
    cws._fsop_timeout_sec = 60.0
    cws._activity_recorder = None
    cws._boundary = None
    cws._expose_act_id = False
    cws._cancel_event = None
    cws._wall_deadline = None
    cws.exec_prefix = ["docker", "exec", "-i", "-w", "/workspace", "cid-ws3"]

    # Omitted and None respect instance `_bash_timeout_sec`.
    cws.call("bash", {"command": "echo 1"})
    assert captured[-1] == pytest.approx(25.0)
    cws.call("bash", {"command": "echo 2", "timeout_sec": None})
    assert captured[-1] == pytest.approx(25.0)

    # Explicit `timeout_sec` overrides instance default.
    cws.call("bash", {"command": "echo 3", "timeout_sec": 4})
    assert captured[-1] == pytest.approx(4.0)
    cws.call("bash", {"command": "echo 4", "timeout_sec": 450})
    assert captured[-1] == pytest.approx(450.0)

    # Clamped by `wall_deadline`.
    cws.configure_cancellation(cancel_event=threading.Event(), wall_deadline=time.monotonic() + 7.0)
    cws.call("bash", {"command": "echo 5", "timeout_sec": 450})
    assert 1.0 <= captured[-1] <= 7.5

    cws.configure_cancellation(cancel_event=threading.Event(), wall_deadline=time.monotonic() - 3.0)
    with pytest.raises(ToolCancelled):
        cws.call("bash", {"command": "echo 6", "timeout_sec": 450})


# ---------------------------------------------------------------------------
# 5. Timeout receipt formatting & local direct / traced shell behavior
# ---------------------------------------------------------------------------


def test_ws3_format_timeout_notice() -> None:
    assert _format_timeout_notice(120.0) == "[command timed out after 120s and was terminated]"
    assert _format_timeout_notice(2.0) == "[command timed out after 2s and was terminated]"
    assert _format_timeout_notice(1.5) == "[command timed out after 1.5s and was terminated]"
    assert _format_timeout_notice(0.24) == "[command timed out after 0.2s and was terminated]"


def test_ws3_direct_and_traced_shell_timeout_receipt_readability(tmp_path: Path) -> None:
    trace_bin = DEFAULT_HOST_NATIVE_BIN_DIR / "pf-trace"
    if not trace_bin.is_file():
        pytest.skip(f"Missing compiled native binary {trace_bin}")
    trace_dir = tmp_path / "traces"

    # Normal non-timeout command omits `timeout` and `timeout_sec`.
    ok_direct = _run_direct_shell((), "/bin/sh", "echo hello", cwd=tmp_path, timeout_sec=5.0)
    assert ok_direct["exit_code"] == 0
    assert "timeout" not in ok_direct
    assert "timeout_sec" not in ok_direct

    ok_traced = _run_traced_shell(
        (),
        "/bin/sh",
        "echo hello",
        trace_bin=str(trace_bin),
        host_trace_dir=trace_dir,
        container_trace_dir=None,
        workspace_root=str(tmp_path),
        cwd=tmp_path,
        timeout_sec=5.0,
    )
    assert ok_traced["exit_code"] == 0
    assert "timeout" not in ok_traced
    assert "timeout_sec" not in ok_traced

    # Direct shell: empty output -> attaches readable timeout notice.
    to_empty = _run_direct_shell((), "/bin/sh", "sleep 10", cwd=tmp_path, timeout_sec=0.5)
    assert to_empty["exit_code"] == 124
    assert to_empty["timeout"] is True
    assert to_empty["timeout_sec"] == 0.5
    assert to_empty["output"] == "[command timed out after 0.5s and was terminated]"
    assert to_empty["bytes"] == 0

    # Direct shell: whitespace-only output -> attaches readable timeout notice.
    to_ws = _run_direct_shell((), "/bin/sh", "printf '  \\n\\t\\n'; sleep 10", cwd=tmp_path, timeout_sec=1.0)
    assert to_ws["exit_code"] == 124
    assert to_ws["timeout"] is True
    assert to_ws["timeout_sec"] == 1.0
    assert to_ws["output"] == "[command timed out after 1s and was terminated]"

    # Direct shell: non-empty partial output -> preserved verbatim, still sets timeout fields.
    to_partial = _run_direct_shell((), "/bin/sh", "printf 'partial-line\\n'; sleep 10", cwd=tmp_path, timeout_sec=1.0)
    assert to_partial["exit_code"] == 124
    assert to_partial["timeout"] is True
    assert to_partial["timeout_sec"] == 1.0
    assert "partial-line" in to_partial["output"]
    assert "[command timed out" not in to_partial["output"]

    # Traced shell: empty output -> attaches readable timeout notice + exit_code 124.
    traced_empty = _run_traced_shell(
        (),
        "/bin/sh",
        "sleep 10",
        trace_bin=str(trace_bin),
        host_trace_dir=trace_dir,
        container_trace_dir=None,
        workspace_root=str(tmp_path),
        cwd=tmp_path,
        timeout_sec=1.0,
    )
    assert traced_empty["exit_code"] == 124
    assert traced_empty["timeout"] is True
    assert traced_empty["timeout_sec"] == 1.0
    assert traced_empty["output"] == "[command timed out after 1s and was terminated]"

    # Traced shell: partial output -> preserved verbatim + timeout fields.
    traced_partial = _run_traced_shell(
        (),
        "/bin/sh",
        "printf 'traced-partial\\n'; sleep 10",
        trace_bin=str(trace_bin),
        host_trace_dir=trace_dir,
        container_trace_dir=None,
        workspace_root=str(tmp_path),
        cwd=tmp_path,
        timeout_sec=1.0,
    )
    assert traced_partial["exit_code"] == 124
    assert traced_partial["timeout"] is True
    assert traced_partial["timeout_sec"] == 1.0
    assert "traced-partial" in traced_partial["output"]
    assert "[command timed out" not in traced_partial["output"]


# ---------------------------------------------------------------------------
# 6. Real Docker container timeout + explicit `timeout_sec` + process tree reap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trace_enabled", [False, True])
@pytest.mark.skipif(not _docker_has_image(ZERO_PYTHON_IMAGE), reason=f"Docker image {ZERO_PYTHON_IMAGE} unavailable")
def test_ws3_real_container_explicit_timeout_sec_and_process_tree_reap(
    tmp_path: Path,
    trace_enabled: bool,
) -> None:
    """Real Docker container test verifying explicit `timeout_sec`, readable notice, and full process tree reaping."""
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool_bin in ("pf-fsop", "pf-trace"):
        src = DEFAULT_HOST_NATIVE_BIN_DIR / tool_bin
        assert src.is_file(), f"Missing compiled binary {src}; run `make -C native`"
        shutil.copy2(src, bin_dir / tool_bin)
        os.chmod(bin_dir / tool_bin, 0o755)

    trace_dir = tmp_path / "pf-trace"
    trace_dir.mkdir(mode=0o777)

    run_id = f"ws3-timeout-{uuid.uuid4().hex[:8]}"
    cname = f"tb4-r3-ws3-{run_id}"
    uid_gid = f"{os.getuid()}:{os.getgid()}"

    proc = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            cname,
            "--user",
            uid_gid,
            "--cap-add=SYS_PTRACE",
            "--security-opt",
            "seccomp=unconfined",
            "--label",
            f"{DOCKER_LABEL_RUN_ID}={run_id}",
            "-v",
            f"{ws_dir}:/workspace:rw",
            "-v",
            f"{bin_dir}:{CONTAINER_BIN_DIR}:ro",
            "-v",
            f"{trace_dir}:{PF_TRACE_DIR}:rw",
            "-w",
            "/workspace",
            ZERO_PYTHON_IMAGE,
            "/bin/sh",
            "-c",
            "trap 'exit 0' TERM INT; while true; do sleep 60; done",
        ],
        capture_output=True,
        text=True,
        timeout=30.0,
        check=True,
    )
    cid = proc.stdout.strip() or cname

    try:
        workspace = ContainerToolWorkspace(
            cid,
            workdir="/workspace",
            user=uid_gid,
            trace_enabled=trace_enabled,
            host_trace_dir=trace_dir if trace_enabled else None,
            container_trace_dir=PF_TRACE_DIR,
        )
        assert workspace._bash_timeout_sec == 120.0

        # 1. Blocking command with nested normal + SIGTERM-trapped children + empty output.
        t0 = time.monotonic()
        res = workspace.call(
            "bash",
            {
                "command": "sleep 30 & (trap '' TERM; exec sleep 31) & wait",
                "timeout_sec": 2,
            },
        )
        elapsed = time.monotonic() - t0
        assert 1.5 <= elapsed <= 12.0, f"Expected ~2s timeout, took {elapsed:.2f}s (res={res})"
        assert res["exit_code"] == 124
        assert res["timeout"] is True
        assert res["timeout_sec"] == 2.0
        assert res["output"] == "[command timed out after 2s and was terminated]"

        # Verify full process tree reaping inside the container (neither sleeper survives).
        time.sleep(0.2)
        ps_out = subprocess.run(["docker", "exec", cid, "ps"], capture_output=True, text=True, check=True).stdout
        assert "sleep 30" not in ps_out, f"sleep 30 leaked inside container:\n{ps_out}"
        assert "sleep 31" not in ps_out, f"SIGTERM-trapped sleep 31 leaked inside container:\n{ps_out}"

        # 2. Blocking command that prints partial output before hanging: preserves output + reaps child.
        res2 = workspace.call(
            "bash",
            {
                "command": "echo before-hang; sleep 32",
                "timeout_sec": 2,
            },
        )
        assert res2["exit_code"] == 124
        assert res2["timeout"] is True
        assert res2["timeout_sec"] == 2.0
        assert "before-hang" in res2["output"]
        assert "[command timed out" not in res2["output"]

        time.sleep(0.2)
        ps_out2 = subprocess.run(["docker", "exec", cid, "ps"], capture_output=True, text=True, check=True).stdout
        assert "sleep 32" not in ps_out2, f"sleep 32 leaked inside container:\n{ps_out2}"
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True, check=False)
