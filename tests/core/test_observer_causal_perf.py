"""Exact causal equivalence, grouped output deduplication, and performance regression tests for pf_core.observer."""

from __future__ import annotations

import os
import stat
import time
from pathlib import Path

import pytest

from pf_core.contracts import AccessMode, TraceEventFrame, TraceEventKind
from pf_core.observer import (
    CommandObservation,
    parse_trace_file,
    run_observed_command,
    summarize_trace,
)

REAL_A388_TRACE = Path(
    "/home/feiyang/codes/provenancefs/runs/TB4-R2-3.4-rs-PF-002/workers/w1/pf-trace/a388-422d5dc4.jsonl"
)


def _ev_start(ts: int, pid: int, cmd: str = "sh -c build", cwd: str = "/app") -> TraceEventFrame:
    return TraceEventFrame(
        kind=TraceEventKind.CMD_START,
        ts_ns=ts,
        pid=pid,
        ppid=pid - 1,
        tgid=pid,
        attempt_id="a_perf",
        cmd=cmd,
        cwd=cwd,
    )


def _ev_exec(
    ts: int,
    pid: int,
    ppid: int,
    path: str,
    *,
    spawn_ns: int | None = None,
    unit_seq: int | None = None,
    argv: list[str] | None = None,
) -> TraceEventFrame:
    extra: dict[str, object] = {}
    if spawn_ns is not None:
        extra["spawn_ns"] = spawn_ns
    if unit_seq is not None:
        extra["unit_seq"] = unit_seq
    if argv is not None:
        extra["argv"] = argv
    return TraceEventFrame(
        kind=TraceEventKind.EXEC,
        ts_ns=ts,
        pid=pid,
        ppid=ppid,
        tgid=pid,
        syscall="execve",
        path=path,
        mode=AccessMode.EXEC,
        cwd="/app",
        extra=extra,
    )


def _ev_open(
    ts: int,
    pid: int,
    ppid: int,
    path: str,
    mode: AccessMode,
    *,
    tgid: int | None = None,
    flags: int = 0o2000000,  # O_CLOEXEC
) -> TraceEventFrame:
    return TraceEventFrame(
        kind=TraceEventKind.OPEN,
        ts_ns=ts,
        pid=pid,
        ppid=ppid,
        tgid=pid if tgid is None else tgid,
        syscall="openat",
        path=path,
        mode=mode,
        flags=flags,
    )


def _ev_rename(ts: int, pid: int, ppid: int, src: str, dst: str, *, tgid: int | None = None) -> TraceEventFrame:
    return TraceEventFrame(
        kind=TraceEventKind.RENAME,
        ts_ns=ts,
        pid=pid,
        ppid=ppid,
        tgid=pid if tgid is None else tgid,
        syscall="renameat2",
        path=src,
        dst_path=dst,
    )


def _ev_exit(ts: int, pid: int, ppid: int, *, tgid: int | None = None, exit_code: int = 0) -> TraceEventFrame:
    return TraceEventFrame(
        kind=TraceEventKind.PROC_EXIT,
        ts_ns=ts,
        pid=pid,
        ppid=ppid,
        tgid=pid if tgid is None else tgid,
        exit_code=exit_code,
    )


def _ev_end(ts: int, pid: int, *, exit_code: int = 0, duration_ms: int = 10) -> TraceEventFrame:
    return TraceEventFrame(
        kind=TraceEventKind.CMD_END,
        ts_ns=ts,
        pid=pid,
        exit_code=exit_code,
        duration_ms=duration_ms,
    )


def test_multi_process_sequential_build_distinct_groups() -> None:
    """Sequential `gcc a.c -o a.o && gcc b.c -o b.o && python3 smoke.py` isolates groups cleanly."""
    events = [
        _ev_start(100, 10, cmd="gcc a.c -o a.o && gcc b.c -o b.o && python3 smoke.py"),
        _ev_exec(110, 10, 9, "/bin/sh", spawn_ns=100, unit_seq=1),
        # Step 1: gcc a.c + common.h -> a.o
        _ev_exec(200, 11, 10, "/usr/bin/gcc", spawn_ns=190, unit_seq=2),
        _ev_open(210, 11, 10, "/app/src/a.c", AccessMode.READ),
        _ev_open(220, 11, 10, "/app/src/common.h", AccessMode.READ),
        _ev_open(230, 11, 10, "/app/build/a.o", AccessMode.TRUNCATE),
        _ev_exit(240, 11, 10),
        # Step 2: gcc b.c + common.h -> b.o (strictly after pid 11 exited)
        _ev_exec(300, 12, 10, "/usr/bin/gcc", spawn_ns=290, unit_seq=3),
        _ev_open(310, 12, 10, "/app/src/b.c", AccessMode.READ),
        _ev_open(320, 12, 10, "/app/src/common.h", AccessMode.READ),
        _ev_open(330, 12, 10, "/app/build/b.o", AccessMode.TRUNCATE),
        _ev_exit(340, 12, 10),
        # Step 3: smoke test reading unrelated smoke.py
        _ev_exec(400, 13, 10, "/usr/bin/python3", spawn_ns=390, unit_seq=4),
        _ev_open(410, 13, 10, "/app/smoke.py", AccessMode.READ),
        _ev_exit(420, 13, 10),
        _ev_exit(430, 10, 9),
        _ev_end(440, 10),
    ]

    obs = summarize_trace(events, workspace_root="/app")
    groups = obs.artifact_input_groups_map
    to_group = obs.artifact_to_input_group_map
    causal = obs.artifact_causal_inputs_map

    assert len(groups) == 2
    assert to_group["build/a.o"] != to_group["build/b.o"]
    assert causal == {
        "build/a.o": ("src/a.c", "src/common.h"),
        "build/b.o": ("src/b.c", "src/common.h"),
    }
    assert groups[to_group["build/a.o"]] == ("src/a.c", "src/common.h")
    assert groups[to_group["build/b.o"]] == ("src/b.c", "src/common.h")

    dumped = obs.to_dict()
    assert dumped["artifact_causal_inputs"] == {
        "build/a.o": ["src/a.c", "src/common.h"],
        "build/b.o": ["src/b.c", "src/common.h"],
    }
    assert dumped["artifact_to_input_group"] == to_group
    assert dumped["artifact_input_groups"] == {gid: list(paths) for gid, paths in groups.items()}


def test_rename_chains_and_overwrite_reset() -> None:
    """Multi-hop atomic rename chains preserve transitive inputs and direct sources; overwrite resets history."""
    events = [
        _ev_start(100, 10),
        _ev_exec(110, 10, 9, "/bin/sh", spawn_ns=100, unit_seq=1),
        # Step 1: stale write to final.bin from old.txt (will be overwritten by rename)
        _ev_exec(150, 11, 10, "/usr/bin/python3", spawn_ns=140, unit_seq=2),
        _ev_open(160, 11, 10, "/app/old.txt", AccessMode.READ),
        _ev_open(170, 11, 10, "/app/final.bin", AccessMode.TRUNCATE),
        _ev_exit(180, 11, 10),
        # Step 2: producer reads real.in -> writes /tmp/stage1.tmp -> renames to stage2.tmp
        _ev_exec(200, 12, 10, "/usr/bin/python3", spawn_ns=190, unit_seq=3),
        _ev_open(210, 12, 10, "/app/real.in", AccessMode.READ),
        _ev_open(220, 12, 10, "/tmp/stage1.tmp", AccessMode.TRUNCATE),
        _ev_rename(230, 12, 10, "/tmp/stage1.tmp", "/app/stage2.tmp"),
        _ev_exit(240, 12, 10),
        # Step 3: separate process atomically renames stage2.tmp -> final.bin
        _ev_exec(300, 13, 10, "/bin/mv", spawn_ns=290, unit_seq=4),
        _ev_rename(310, 13, 10, "/app/stage2.tmp", "/app/final.bin"),
        _ev_exit(320, 13, 10),
        # Step 4: rename pre-existing file with no prior write in trace
        _ev_exec(400, 14, 10, "/bin/mv", spawn_ns=390, unit_seq=5),
        _ev_rename(410, 14, 10, "/app/preexisting.txt", "/app/moved.txt"),
        _ev_exit(420, 14, 10),
        _ev_exit(430, 10, 9),
        _ev_end(440, 10),
    ]

    obs = summarize_trace(events, workspace_root="/app")
    causal = obs.artifact_causal_inputs_map

    assert causal["stage2.tmp"] == ("real.in",)
    assert causal["final.bin"] == ("real.in", "stage2.tmp")
    assert "old.txt" not in causal["final.bin"]
    assert causal["moved.txt"] == ("preexisting.txt",)


def test_concurrent_pipeline_and_non_exec_children() -> None:
    """Concurrent pipeline peers merge while sequential siblings stay isolated; non-exec fork inherits by bound."""
    events = [
        _ev_start(100, 10),
        _ev_exec(110, 10, 9, "/bin/sh", spawn_ns=100, unit_seq=1),
        # Concurrent pipeline: pid 20 and pid 21 overlap in [200, 260] vs [210, 270]
        _ev_exec(200, 20, 10, "/bin/cat", spawn_ns=195, unit_seq=2),
        _ev_exec(210, 21, 10, "/bin/sed", spawn_ns=205, unit_seq=3),
        _ev_open(220, 20, 10, "/app/pipe_in.txt", AccessMode.READ),
        _ev_open(240, 21, 10, "/app/pipe_out.bin", AccessMode.TRUNCATE),
        _ev_exit(260, 20, 10),
        _ev_exit(270, 21, 10),
        # Strictly sequential sibling pid 22
        _ev_exec(300, 22, 10, "/usr/bin/python3", spawn_ns=290, unit_seq=4),
        _ev_open(310, 22, 10, "/app/parent_cfg.txt", AccessMode.READ),
        # Forked non-exec child pid 23 (no EXEC, tgid=23, ppid=22)
        _ev_open(320, 23, 22, "/app/worker_data.txt", AccessMode.READ),
        _ev_open(330, 23, 22, "/app/child_out.bin", AccessMode.TRUNCATE),
        _ev_exit(340, 23, 22),
        # Parent pid 22 writes combined.bin and later reads post_child.txt
        _ev_open(350, 22, 10, "/app/combined.bin", AccessMode.TRUNCATE),
        _ev_open(360, 22, 10, "/app/late_parent_read.txt", AccessMode.READ),
        _ev_exit(370, 22, 10),
        _ev_exit(380, 10, 9),
        _ev_end(390, 10),
    ]

    obs = summarize_trace(events, workspace_root="/app")
    causal = obs.artifact_causal_inputs_map

    assert causal["pipe_out.bin"] == ("pipe_in.txt",)
    # Child exited at 340 before parent read late_parent_read.txt at 360.
    assert causal["child_out.bin"] == ("parent_cfg.txt", "worker_data.txt")
    # Parent inherits non-exec child's reads AND its own reads up to exit (370).
    assert causal["combined.bin"] == ("late_parent_read.txt", "parent_cfg.txt", "worker_data.txt")
    assert "pipe_in.txt" not in causal["combined.bin"]


def test_empty_input_sets_and_self_read_overlap_grouping() -> None:
    """Empty and self-only causal sets map to ''; self-read multi-writes share one compact group."""
    events = [
        _ev_start(100, 10),
        _ev_exec(110, 10, 9, "/bin/sh", spawn_ns=100, unit_seq=1),
        # Unit 2: pure write with zero reads -> empty group ""
        _ev_exec(200, 11, 10, "/bin/sh", spawn_ns=190, unit_seq=2),
        _ev_open(210, 11, 10, "/app/empty_inputs.bin", AccessMode.TRUNCATE),
        _ev_exit(220, 11, 10),
        # Unit 3: O_RDWR touching only itself -> self-only excluded -> empty group ""
        _ev_exec(300, 12, 10, "/usr/bin/python3", spawn_ns=290, unit_seq=3),
        _ev_open(310, 12, 10, "/app/self_only.bin", AccessMode.READ_WRITE),
        _ev_exit(320, 12, 10),
        # Unit 4: reads shared.cfg, writes f1.bin and f2.bin, AND reads both back
        _ev_exec(400, 13, 10, "/usr/bin/python3", spawn_ns=390, unit_seq=4),
        _ev_open(410, 13, 10, "/app/shared.cfg", AccessMode.READ),
        _ev_open(420, 13, 10, "/app/f1.bin", AccessMode.TRUNCATE),
        _ev_open(430, 13, 10, "/app/f2.bin", AccessMode.TRUNCATE),
        _ev_open(440, 13, 10, "/app/f1.bin", AccessMode.READ),
        _ev_open(450, 13, 10, "/app/f2.bin", AccessMode.READ),
        _ev_exit(460, 13, 10),
        _ev_exit(470, 10, 9),
        _ev_end(480, 10),
    ]

    obs = summarize_trace(events, workspace_root="/app")
    to_group = obs.artifact_to_input_group_map
    groups = obs.artifact_input_groups_map

    assert to_group["empty_inputs.bin"] == ""
    assert to_group["self_only.bin"] == ""
    assert to_group["f1.bin"] == to_group["f2.bin"] != ""
    assert len(groups) == 1

    causal = obs.artifact_causal_inputs_map
    assert causal["empty_inputs.bin"] == ()
    assert causal["self_only.bin"] == ()
    assert causal["f1.bin"] == ("f2.bin", "shared.cfg")
    assert causal["f2.bin"] == ("f1.bin", "shared.cfg")


def test_shared_group_reuses_immutable_tuple_and_backward_compat() -> None:
    """Targets sharing a non-overlapping group reuse the exact same tuple object; manual construction still works."""
    events = [
        _ev_start(100, 10),
        _ev_exec(110, 10, 9, "/usr/bin/python3", spawn_ns=100, unit_seq=1),
        _ev_open(120, 10, 9, "/app/in_a.txt", AccessMode.READ),
        _ev_open(130, 10, 9, "/app/in_b.txt", AccessMode.READ),
        *[_ev_open(200 + i, 10, 9, f"/app/out_{i}.bin", AccessMode.TRUNCATE) for i in range(10)],
        _ev_exit(300, 10, 9),
        _ev_end(310, 10),
    ]

    obs = summarize_trace(events, workspace_root="/app")
    # Before accessing .artifact_causal_inputs, the slot stays empty (lazy materialization).
    assert object.__getattribute__(obs, "artifact_causal_inputs") == ()
    assert obs.artifact_input_groups == (("g1", ("in_a.txt", "in_b.txt")),)
    assert len(obs.artifact_to_input_group) == 10
    assert all(gid == "g1" for _, gid in obs.artifact_to_input_group)

    group_tuple = obs.artifact_input_groups[0][1]
    materialized = obs.artifact_causal_inputs
    assert len(materialized) == 10
    # Every target shares the exact same immutable tuple object (zero redundant copies).
    assert all(vals is group_tuple for _, vals in materialized)

    # Manual CommandObservation construction remains 100% backward compatible.
    manual = CommandObservation(artifact_causal_inputs=(("a.o", ("a.c",)),))
    assert manual.artifact_causal_inputs == (("a.o", ("a.c",)),)
    assert manual.artifact_causal_inputs_map == {"a.o": ("a.c",)}
    assert manual.artifact_input_groups == ()
    assert manual.artifact_to_input_group == ()
    assert manual.to_dict()["artifact_causal_inputs"] == {"a.o": ["a.c"]}


def test_compute_causal_false_in_summarize_trace_and_run_observed_command(tmp_path: Path) -> None:
    """`compute_causal=False` skips Pass 4/5 causal graph while preserving flat paths, timestamps, and metadata."""
    events = [
        _ev_start(100, 10, cmd="python3 gen.py"),
        _ev_exec(110, 10, 9, "/usr/bin/python3", spawn_ns=100, unit_seq=1),
        _ev_open(120, 10, 9, "/app/in.txt", AccessMode.READ),
        _ev_open(130, 10, 9, "/app/out.bin", AccessMode.TRUNCATE),
        _ev_exit(140, 10, 9),
        _ev_end(150, 10, exit_code=0, duration_ms=42),
    ]

    full_obs = summarize_trace(events, workspace_root="/app", compute_causal=True)
    fast_obs = summarize_trace(events, workspace_root="/app", compute_causal=False)

    assert fast_obs.read_paths == full_obs.read_paths == ("in.txt",)
    assert fast_obs.write_paths == full_obs.write_paths == ("out.bin",)
    assert fast_obs.read_first_ns == full_obs.read_first_ns
    assert fast_obs.write_done_ns == full_obs.write_done_ns
    assert fast_obs.exit_code == 0
    assert fast_obs.duration_ms == 42
    assert fast_obs.artifact_causal_inputs == ()
    assert fast_obs.artifact_input_groups == ()
    assert fast_obs.artifact_to_input_group == ()
    assert fast_obs.exec_units == ()

    # Verify `run_observed_command(..., compute_causal=False)` forwards cleanly via a fake trace binary.
    trace_payload = "".join(ev.to_jsonl() for ev in events)
    fake_trace_bin = tmp_path / "fake-pf-trace.sh"
    fake_trace_bin.write_text(
        "#!/bin/sh\n"
        'out=""\n'
        'while [ $# -gt 0 ]; do\n'
        '  if [ "$1" = "--out" ]; then out="$2"; shift 2; continue; fi\n'
        '  if [ "$1" = "--" ]; then shift; break; fi\n'
        "  shift\n"
        "done\n"
        f"cat <<'EOF' > \"$out\"\n{trace_payload}EOF\n"
        "exit 0\n",
        encoding="utf-8",
    )
    os.chmod(fake_trace_bin, fake_trace_bin.stat().st_mode | stat.S_IXUSR)

    res_fast = run_observed_command(
        ["true"],
        host_trace_path=tmp_path / "run_fast.jsonl",
        trace_bin=fake_trace_bin,
        workspace_root="/app",
        compute_causal=False,
    )
    assert res_fast.returncode == 0
    assert len(res_fast.events) == len(events)
    assert res_fast.observation.read_paths == ("in.txt",)
    assert res_fast.observation.write_paths == ("out.bin",)
    assert res_fast.observation.artifact_causal_inputs == ()
    assert res_fast.observation.artifact_input_groups == ()
    assert res_fast.observation.artifact_to_input_group == ()
    assert res_fast.observation.exec_units == ()

    res_full = run_observed_command(
        ["true"],
        host_trace_path=tmp_path / "run_full.jsonl",
        trace_bin=fake_trace_bin,
        workspace_root="/app",
        compute_causal=True,
    )
    assert res_full.observation.artifact_causal_inputs_map == {"out.bin": ("in.txt",)}
    assert res_full.observation.artifact_input_groups == (("g1", ("in.txt",)),)
    assert res_full.observation.artifact_to_input_group == (("out.bin", "g1"),)


def test_scale_perf_2100_writes_x_400_reads_single_unit() -> None:
    """2,100 writes x 400 reads in 1 unit runs well under 1.0s with 1 shared group and zero tuple duplication."""
    events: list[TraceEventFrame] = [
        _ev_start(1_000, 100, cmd="python3 bulk_test.py"),
        _ev_exec(1_010, 100, 99, "/usr/bin/python3", spawn_ns=1_000, unit_seq=1),
    ]
    ts = 2_000
    for i in range(400):
        events.append(_ev_open(ts, 100, 99, f"/app/inputs/in_{i:04d}.txt", AccessMode.READ))
        ts += 10
    for j in range(2_100):
        events.append(_ev_open(ts, 100, 99, f"/app/outputs/out_{j:04d}.bin", AccessMode.TRUNCATE))
        ts += 10
    events.append(_ev_exit(ts + 100, 100, 99))
    events.append(_ev_end(ts + 200, 100))

    t0 = time.perf_counter()
    obs = summarize_trace(events, workspace_root="/app")
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.0, f"summarize_trace took {elapsed:.3f}s (expected < 1.0s)"
    assert len(obs.artifact_input_groups) == 1
    assert obs.artifact_input_groups[0][0] == "g1"
    assert len(obs.artifact_input_groups[0][1]) == 400
    assert len(obs.artifact_to_input_group) == 2_100
    assert all(gid == "g1" for _, gid in obs.artifact_to_input_group)

    # Lazy backward-compatible materialization reuses the single immutable 400-tuple across all 2,100 targets.
    causal_map = obs.artifact_causal_inputs_map
    assert len(causal_map) == 2_100
    assert len({id(v) for v in causal_map.values()}) == 1
    assert next(iter(causal_map.values())) is obs.artifact_input_groups[0][1]


@pytest.mark.skipif(not REAL_A388_TRACE.is_file(), reason="real TB4-R2-3.4-rs-PF-002 a388 trace absent")
def test_real_a388_trace_replay_perf_and_minimal_groups() -> None:
    """Replay real a388 trace (7,259 events, 2,121 writes): < 1.0s and compact grouped representation."""
    parsed = parse_trace_file(REAL_A388_TRACE)
    assert len(parsed.events) == 7_259

    t0 = time.perf_counter()
    obs = summarize_trace(parsed, workspace_root="/app")
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.0, f"real a388 summarize_trace took {elapsed:.3f}s (expected < 1.0s)"
    assert len(obs.artifact_to_input_group) == 2_121
    assert len(obs.artifact_input_groups) <= 150

    group_counts: dict[str, int] = {}
    for _, gid in obs.artifact_to_input_group:
        group_counts[gid] = group_counts.get(gid, 0) + 1
    assert max(group_counts.values()) >= 1_800

    t_fast0 = time.perf_counter()
    fast_obs = summarize_trace(parsed, workspace_root="/app", compute_causal=False)
    elapsed_fast = time.perf_counter() - t_fast0
    assert elapsed_fast < 0.25, f"compute_causal=False took {elapsed_fast:.3f}s"
    assert fast_obs.artifact_input_groups == ()
    assert fast_obs.artifact_to_input_group == ()
    assert fast_obs.artifact_causal_inputs == ()
    assert fast_obs.exec_units == ()
