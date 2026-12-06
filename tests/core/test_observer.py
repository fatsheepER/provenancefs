"""Unit tests for pf_core.observer."""

from __future__ import annotations

from pathlib import Path

import pytest

from pf_core.contracts import (
    CONTAINER_TRACE_BIN,
    AccessMode,
    TraceEventFrame,
    TraceEventKind,
)
from pf_core.observer import (
    RenameRecord,
    TimeoutBudget,
    build_pf_trace_argv,
    load_command_observation,
    parse_trace_file,
    parse_trace_lines,
    summarize_trace,
)


def test_timeout_budget_layering_and_validation() -> None:
    budget = TimeoutBudget(command_timeout_sec=120.0, kill_grace_ms=1500, host_buffer_sec=10.0)
    assert budget.command_timeout_ms == 120_000
    assert budget.host_hard_timeout_sec == pytest.approx(131.5)
    assert budget.host_hard_timeout_sec > budget.command_timeout_sec + (budget.kill_grace_ms / 1000.0)

    unbounded = TimeoutBudget(command_timeout_sec=None)
    assert unbounded.command_timeout_ms is None
    assert unbounded.host_hard_timeout_sec is None

    with pytest.raises(ValueError):
        TimeoutBudget(command_timeout_sec=0)
    with pytest.raises(ValueError):
        TimeoutBudget(command_timeout_sec=-5.0)
    with pytest.raises(ValueError):
        TimeoutBudget(kill_grace_ms=-1)
    with pytest.raises(ValueError):
        TimeoutBudget(kill_grace_ms=60_001)
    with pytest.raises(ValueError):
        TimeoutBudget(host_buffer_sec=0)


def test_build_pf_trace_argv() -> None:
    argv = build_pf_trace_argv(
        ["/bin/sh", "-c", "echo --flag"],
        out_path="/e2e_workspace/pf-trace/att_1.jsonl",
        attempt_id="att_1",
        timeout_sec=1.5,
        kill_grace_ms=500,
        cmd_label="echo --flag",
    )
    assert argv == [
        CONTAINER_TRACE_BIN,
        "--out",
        "/e2e_workspace/pf-trace/att_1.jsonl",
        "--attempt-id",
        "att_1",
        "--timeout-ms",
        "1500",
        "--kill-grace-ms",
        "500",
        "--cmd-label",
        "echo --flag",
        "--",
        "/bin/sh",
        "-c",
        "echo --flag",
    ]

    argv_dir = build_pf_trace_argv(
        ["python3", "solve.py"],
        trace_bin="/tmp/pf-trace",
        trace_dir="/tmp/traces",
        timeout_ms=2500,
    )
    assert argv_dir == [
        "/tmp/pf-trace",
        "--trace-dir",
        "/tmp/traces",
        "--timeout-ms",
        "2500",
        "--",
        "python3",
        "solve.py",
    ]

    with pytest.raises(ValueError):
        build_pf_trace_argv([])
    with pytest.raises(ValueError):
        build_pf_trace_argv(["echo"], timeout_sec=1.0, timeout_ms=1000)
    with pytest.raises(ValueError):
        build_pf_trace_argv(["echo"], attempt_id="../bad")
    with pytest.raises(ValueError):
        build_pf_trace_argv(["echo"], timeout_ms=-10)


def test_parse_trace_lines_resilience_to_malformed_and_partial_lines(tmp_path: Path) -> None:
    valid_start = TraceEventFrame(
        kind=TraceEventKind.CMD_START,
        ts_ns=100,
        pid=42,
        attempt_id="att_resilience",
        cmd="python3 solve.py",
        cwd="/app",
    ).to_jsonl()
    valid_open = TraceEventFrame(
        kind=TraceEventKind.OPEN,
        ts_ns=200,
        pid=42,
        syscall="openat",
        path="/app/solve.py",
        mode=AccessMode.READ,
        flags=0,
    ).to_jsonl()
    unexpected_schema = (
        '{"schema_version":"pf.trace.v99","kind":"unlink","ts_ns":250,"pid":42,"path":"/app/old.tmp"}\n'
    )
    partial_tail = '{"schema_version":"pf.trace.v2","kind":"open","ts_ns":300,"pid":42,"path":"/app/cut'

    raw_lines: list[str | bytes] = [
        "\n",
        valid_start,
        b"\xff\xfe\x00invalid-utf8\n",
        '{"kind":"open","ts_ns":150,"pid":42}\n',  # missing required path
        valid_open,
        unexpected_schema,
        partial_tail,
    ]
    parsed = parse_trace_lines(raw_lines)
    assert len(parsed.events) == 3
    assert parsed.malformed_lines == 3
    assert len(parsed.warnings) == 4  # 3 malformed + 1 unexpected schema_version
    assert parsed.events[0].kind == TraceEventKind.CMD_START
    assert parsed.events[1].kind == TraceEventKind.OPEN
    assert parsed.events[2].kind == TraceEventKind.UNLINK

    trace_file = tmp_path / "trace.jsonl"
    trace_file.write_bytes(
        valid_start.encode("utf-8") + b"\xffbad\n" + valid_open.encode("utf-8") + partial_tail.encode("utf-8")
    )
    file_parsed = parse_trace_file(trace_file)
    assert len(file_parsed.events) == 2
    assert file_parsed.malformed_lines == 2


def test_summarize_trace_full_and_workspace_scoped(tmp_path: Path) -> None:
    frames = [
        TraceEventFrame(
            kind=TraceEventKind.CMD_START,
            ts_ns=1_000,
            pid=500,
            attempt_id="att_summary",
            cmd="bash -c build",
            cwd="/app",
        ),
        TraceEventFrame(
            kind=TraceEventKind.EXEC,
            ts_ns=1_100,
            pid=500,
            syscall="execve",
            path="/usr/bin/gcc",
            mode=AccessMode.EXEC,
        ),
        TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=1_200,
            pid=501,
            ppid=500,
            syscall="openat",
            path="/etc/ld.so.cache",
            mode=AccessMode.READ,
            flags=0,
        ),
        TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=1_300,
            pid=501,
            ppid=500,
            syscall="openat",
            path="/app/src/main.c",
            mode=AccessMode.READ,
            flags=0,
        ),
        TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=1_350,
            pid=501,
            ppid=500,
            syscall="openat",
            path="/app/src/main.c",
            mode=AccessMode.READ,
            flags=0,
        ),
        TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=1_400,
            pid=501,
            ppid=500,
            syscall="openat",
            path="/app/state.db",
            mode=AccessMode.READ_WRITE,
            flags=2,
        ),
        TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=1_500,
            pid=501,
            ppid=500,
            syscall="openat2",
            path="/app/bin/tool.tmp",
            mode=AccessMode.TRUNCATE,
            flags=0x241,
        ),
        TraceEventFrame(
            kind=TraceEventKind.RENAME,
            ts_ns=1_600,
            pid=501,
            ppid=500,
            syscall="renameat2",
            path="/app/bin/tool.tmp",
            dst_path="/app/bin/tool",
        ),
        TraceEventFrame(
            kind=TraceEventKind.EXEC,
            ts_ns=1_700,
            pid=502,
            ppid=500,
            syscall="execve",
            path="/app/bin/tool",
            mode=AccessMode.EXEC,
        ),
        TraceEventFrame(
            kind=TraceEventKind.UNLINK,
            ts_ns=1_800,
            pid=502,
            ppid=500,
            syscall="unlinkat",
            path="/app/tmp/scratch.o",
        ),
        TraceEventFrame(
            kind=TraceEventKind.TRUNCATED,
            ts_ns=1_900,
            pid=500,
            signal=15,
            duration_ms=400,
            extra={"reason": "timeout", "timeout_ms": 400},
        ),
        TraceEventFrame(
            kind=TraceEventKind.CMD_END,
            ts_ns=2_000,
            pid=500,
            signal=9,
            duration_ms=650,
        ),
    ]

    full_obs = summarize_trace(frames)
    assert full_obs.attempt_id == "att_summary"
    assert full_obs.cmd == "bash -c build"
    assert full_obs.cwd == "/app"
    assert full_obs.root_pid == 500
    assert full_obs.read_paths == ("/etc/ld.so.cache", "/app/src/main.c", "/app/state.db")
    assert full_obs.write_paths == ("/app/state.db", "/app/bin/tool.tmp")
    assert full_obs.renamed_paths == (RenameRecord(src="/app/bin/tool.tmp", dst="/app/bin/tool"),)
    assert full_obs.unlinked_paths == ("/app/tmp/scratch.o",)
    assert full_obs.exec_paths == ("/usr/bin/gcc", "/app/bin/tool")
    assert full_obs.exit_code is None
    assert full_obs.signal == 9
    assert full_obs.effective_exit_code == 137
    assert full_obs.duration_ms == 650
    assert full_obs.truncated is True
    assert full_obs.truncation_reason == "timeout"
    assert full_obs.all_mutated_paths == (
        "/app/state.db",
        "/app/bin/tool.tmp",
        "/app/bin/tool",
        "/app/tmp/scratch.o",
    )
    as_dict = full_obs.to_dict()
    assert as_dict["effective_exit_code"] == 137
    assert as_dict["renamed_paths"] == [{"src": "/app/bin/tool.tmp", "dst": "/app/bin/tool"}]

    trace_file = tmp_path / "full.jsonl"
    trace_file.write_text("".join(f.to_jsonl() for f in frames), encoding="utf-8")
    scoped = load_command_observation(trace_file, workspace_root="/app")
    assert scoped.read_paths == ("src/main.c", "state.db")
    assert scoped.write_paths == ("state.db", "bin/tool.tmp")
    assert scoped.renamed_paths == (RenameRecord(src="bin/tool.tmp", dst="bin/tool"),)
    assert scoped.unlinked_paths == ("tmp/scratch.o",)
    assert scoped.exec_paths == ("bin/tool",)
