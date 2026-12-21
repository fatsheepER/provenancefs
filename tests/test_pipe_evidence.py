import subprocess
from pathlib import Path

import pytest

from pf_core.observer import build_pf_trace_argv, parse_trace_file, read_stdio_frames, summarize_trace

pytestmark = pytest.mark.real_stack


@pytest.mark.parametrize(
    "command,expected",
    [
        ("(cat left; sleep 0.1; cat left) >/dev/null & cat right >output; wait", "B"),
        ("cat left >/dev/null; cat right >output", "B"),
        ("cat left | cat right - >output", "BA"),
        ("cat left | cat | cat right - >output", "BA"),
        ("cat left | cat right >output", "B"),
    ],
)
def test_observer_pipe(tmp_path, command, expected):
    (tmp_path / "left").write_text("A")
    (tmp_path / "right").write_text("B")
    trace = tmp_path / "trace"
    stdio = tmp_path / "stdio"
    args = build_pf_trace_argv(
        ["bash", "-c", command],
        trace_bin=Path("native/build/pf-trace").resolve(),
        out_path=trace,
        stdio_out_path=stdio,
        workspace_root=tmp_path,
    )
    subprocess.run(args, cwd=tmp_path, check=True)
    parsed = parse_trace_file(trace)
    assert not parsed.malformed_lines
    result = summarize_trace(parsed, workspace_root=tmp_path, stdio_frames=read_stdio_frames(stdio))
    assert result == summarize_trace(
        parsed, workspace_root=tmp_path, stdio_frames=read_stdio_frames(stdio), reference=True
    )
    assert (tmp_path / "output").read_text() == expected
    assert set(result.artifact_causal_inputs_map["output"]) == ({"left", "right"} if expected == "BA" else {"right"})


@pytest.mark.parametrize(
    "command,expected,uncertain",
    [
        ("(cat left; cat right) | cat >output", "AB", True),
        ("cat left | head -c 1 >output", "A", False),
        ("cat left | cat >/dev/null; cat right | cat >output", "B", False),
        ("cat left | (exec 7<&0; cat <&7 >output)", "ABC", False),
    ],
)
def test_observer_pipe_consumption(tmp_path, command, expected, uncertain):
    (tmp_path / "left").write_text("A" if uncertain else "ABC")
    (tmp_path / "right").write_text("B")
    trace = tmp_path / "trace"
    args = build_pf_trace_argv(
        ["bash", "-c", command],
        trace_bin=Path("native/build/pf-trace").resolve(),
        out_path=trace,
        stdio_out_path=tmp_path / "stdio",
        workspace_root=tmp_path,
    )
    subprocess.run(args, cwd=tmp_path, check=True)
    parsed = parse_trace_file(trace)
    assert not parsed.malformed_lines
    affected = set()
    result = summarize_trace(parsed, workspace_root=tmp_path, uncertain_artifacts=affected)
    assert (tmp_path / "output").read_text() == expected
    assert ("output" in affected) == uncertain
    if uncertain:
        assert "unresolved_pipe_transfer" in result.warnings
        assert not result.artifact_causal_inputs_map["output"]
    else:
        assert result.artifact_causal_inputs_map["output"] == ("right" if expected == "B" else "left",)


@pytest.mark.parametrize("hops", [1, 2])
def test_pipe_to_pipe_splice(tmp_path, hops):
    # A single splice consumes one pipe and produces another in the same syscall.
    # Unlike cat, this relay has no intermediate read/write syscall pair.
    relay = tmp_path / "relay"
    subprocess.run(
        ["gcc", "-std=c11", "-static", "-O2", "-Wall", "-Wextra", "-Werror", "-x", "c", "-", "-o", relay],
        input=b"#define _GNU_SOURCE\n#include <fcntl.h>\nint main(void) { return splice(0,0,1,0,4096,0) != 3; }\n",
        check=True,
    )
    (tmp_path / "left").write_bytes(b"ABC")
    (tmp_path / "right").write_bytes(b"D")
    trace = tmp_path / "trace"
    args = build_pf_trace_argv(
        ["bash", "-o", "pipefail", "-c", "cat left | " + "./relay | " * hops + "cat right - >output"],
        trace_bin=Path("native/build/pf-trace").resolve(),
        out_path=trace,
        stdio_out_path=tmp_path / "stdio",
        workspace_root=tmp_path,
    )
    subprocess.run(args, cwd=tmp_path, check=True)
    assert (tmp_path / "output").read_bytes() == b"DABC"
    parsed = parse_trace_file(trace)
    assert not parsed.malformed_lines
    affected = set()
    result = summarize_trace(parsed, workspace_root=tmp_path, uncertain_artifacts=affected)
    assert "output" not in affected
    assert set(result.artifact_causal_inputs_map["output"]) == {"left", "relay", "right"}
    assert result == summarize_trace(parsed, workspace_root=tmp_path, reference=True)
