"""Regression tests for R3 PF lineage & staleness fixes (TB4-R1-4.1-PF-005 defects).

Covers:
1. Defect 1: OS-level happens-before causality (`first_read_ns <= write_done_ns`)
   for `STALE ARTIFACTS` and artifact `impact`, keeping `STALE COMMANDS` lossless:
   - Real `a52` compound shell command (`make_trajectories.py && ls && check_traj.py`)
     including `.pyc -> .py` resolved read timestamp propagation and transitive isolation.
   - Concurrent pipelines (`gen.py | transform.py > out.npz`) via overlapping job
     intervals AND via real-clock FUSE `versions.mtime_ns` write completion.
   - Multi-step chained intermediates (`step1 a.py > mid.dat && step2 mid.dat b.py > out.npz`).
   - Atomic `tmp -> rename -> target` writes followed by a sibling verifier command.
   - Post-write self/sibling reads vs genuine read-modify-write.
   - Legacy `NULL` timestamp backward compatibility (both read-only pre-migration DBs
     and idempotent writable `ALTER TABLE` migration + synthetic no-trace activities).
2. Defect 2: Orthogonality of `STALE ARTIFACTS` and `STALE COMMANDS`:
   - Heredoc / inline-script / in-place source-mutation producers (`a72` & `a77` patterns)
     are excluded from `STALE COMMANDS` / `fresh_commands` while their Tier-2 artifacts
     stay 100% tracked in `STALE ARTIFACTS` and lossless DB edges.
   - Clean repeatable build/sim/test producers (`python`, `gcc && mv`, `sim | tee`, `pytest`)
     remain eligible in `STALE COMMANDS`.
3. Offline read-only + temp-copy migration replay on `TB4-R1-4.1-PF-005/pf-state/store.sqlite3`
   and real `w2/pf-trace/a52-a3387319.jsonl`.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import time
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder, get_activity
from pf_core.contracts import AccessMode, TraceEventFrame, TraceEventKind
from pf_core.observer import CommandObservation, load_command_observation, parse_trace_file, summarize_trace
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.view import View

OFFLINE_PF005_DB = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-005/pf-state/store.sqlite3")
OFFLINE_PF005_A52_TRACE = Path(
    "/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-005/workers/w2/pf-trace/a52-a3387319.jsonl"
)


def _make_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed"
    (seed / "submission").mkdir(parents=True)
    (seed / "tools").mkdir(parents=True)
    (seed / "configs").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)
    (seed / "work").mkdir(parents=True)
    (seed / "make_trajectories.py").write_text("TRAJ = 1\n", encoding="utf-8")
    (seed / "biped_model.py").write_text("MODEL = 1\n", encoding="utf-8")
    (seed / "planar_walker.urdf").write_text("<robot name='w'/>\n", encoding="utf-8")
    (seed / "configs" / "visible.json").write_text('{"v": 1}\n', encoding="utf-8")
    (seed / "tools" / "check_traj.py").write_text("CHECK = 1\n", encoding="utf-8")
    (seed / "submission" / "biped_core.py").write_text("CORE = 1\n", encoding="utf-8")
    (seed / "submission" / "gen_walk.py").write_text("GEN = 1\n", encoding="utf-8")
    (seed / "work" / "proto2.py").write_text("PROTO = 1\n", encoding="utf-8")
    (seed / "work" / "data.csv").write_text("1,2,3\n", encoding="utf-8")
    return seed


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


# ---------------------------------------------------------------------------
# Defect 1: OS-level happens-before causality on compound shell commands
# ---------------------------------------------------------------------------


def test_a52_compound_command_prevents_false_stale_artifacts_while_keeping_stale_command(
    tmp_path: Path,
) -> None:
    """Replay the `a52` pattern (`make_trajectories.py && ls && check_traj.py`).

    - `pid=342` reads `make_trajectories.py` and `__pycache__/biped_model.cpython-312.pyc`
      (resolved to `biped_model.py`) and writes `results/walk.npz` and `results/jump.npz`.
    - Strictly later, `pid=367` reads `tools/check_traj.py`, `configs/visible.json`,
      `planar_walker.urdf`, and `results/walk.npz`.
    - Editing `tools/check_traj.py` must NOT mark `walk.npz`/`jump.npz` stale, while
      `a52` itself MUST become stale in `STALE COMMANDS`.
    - Editing `make_trajectories.py` or `biped_model.py` MUST mark both `.npz` artifacts
      and `a52` stale.
    """
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    cmd = (
        "cd /app && python make_trajectories.py && ls -la results && "
        "time python tools/check_traj.py --config configs/visible.json --dir results 2>&1 | tail -60"
    )
    events = (
        TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=1_000, pid=341, ppid=335, cmd=cmd, cwd="/app"),
        TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=1_100, pid=341, ppid=335, path="/bin/bash", mode=AccessMode.EXEC),
        # Step 1: make_trajectories.py (pid=342)
        TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=2_000, pid=342, ppid=341, path="/usr/bin/python", mode=AccessMode.EXEC),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=2_100, pid=342, ppid=341, path="/app/make_trajectories.py", mode=AccessMode.READ),
        TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=2_200,
            pid=342,
            ppid=341,
            path="/app/__pycache__/biped_model.cpython-312.pyc",
            mode=AccessMode.READ,
        ),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=2_500, pid=342, ppid=341, path="/app/results/walk.npz", mode=AccessMode.TRUNCATE),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=2_600, pid=342, ppid=341, path="/app/results/jump.npz", mode=AccessMode.TRUNCATE),
        # Step 2: ls (pid=366)
        TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=3_000, pid=366, ppid=341, path="/usr/bin/ls", mode=AccessMode.EXEC),
        # Step 3: check_traj.py | tail (pid=367 & pid=368 overlapping)
        TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=4_000, pid=367, ppid=341, path="/usr/bin/python", mode=AccessMode.EXEC),
        TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=4_050, pid=368, ppid=341, path="/usr/bin/tail", mode=AccessMode.EXEC),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=4_100, pid=367, ppid=341, path="/app/tools/check_traj.py", mode=AccessMode.READ),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=4_200, pid=367, ppid=341, path="/app/configs/visible.json", mode=AccessMode.READ),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=4_300, pid=367, ppid=341, path="/app/planar_walker.urdf", mode=AccessMode.READ),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=4_400, pid=367, ppid=341, path="/app/results/walk.npz", mode=AccessMode.READ),
        TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=5_000, pid=341, exit_code=0, duration_ms=4),
    )

    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w2", worker_id="w2")
        view = View(store, "w2")
        recorder = ActivityRecorder(store, "w2", boundary=view)
        engine = StalenessEngine(store, "w2")

        scope = recorder.begin_activity(cmd, ".")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v1")
        obs = summarize_trace(events, workspace_root="/app")
        rec = recorder.finish_activity(scope, observation=obs, events=events, workspace_root="/app")

        # Persisted timestamps verify happens-before separation AND .pyc -> .py propagation.
        read_ts = {r.path: r.causal_ts_ns for r in rec.reads}
        write_ts = {w.path: w.causal_ts_ns for w in rec.writes}
        assert read_ts["make_trajectories.py"] == 2_100
        assert read_ts["biped_model.py"] == 2_200
        assert read_ts["tools/check_traj.py"] == 4_100
        assert write_ts["results/walk.npz"] == 2_600
        assert write_ts["results/jump.npz"] == 2_600
        assert engine.analyze().is_fresh

        # 1. Edit `tools/check_traj.py` (read strictly AFTER .npz writes):
        #    artifacts MUST remain fresh; compound command `a1` MUST be stale.
        _write_via_view(view, "tools/check_traj.py", b"CHECK = 2\n")
        rep = engine.analyze()
        assert rep.stale_artifacts == ()
        assert [c.act_id for c in rep.stale_commands] == [rec.act_id]

        imp_check = engine.impact(["tools/check_traj.py"])
        assert imp_check.stale_artifacts == ()
        assert imp_check.fresh_artifacts == ()
        assert [c.act_id for c in imp_check.stale_commands] == [rec.act_id]

        # 2. Edit `biped_model.py` (resolved from `.pyc`, read BEFORE .npz writes):
        #    BOTH `.npz` artifacts MUST become stale.
        _write_via_view(view, "biped_model.py", b"MODEL = 2\n")
        rep_model = engine.analyze()
        assert {a.artifact_path for a in rep_model.stale_artifacts} == {"results/walk.npz", "results/jump.npz"}
        for art in rep_model.stale_artifacts:
            assert {d.input_path for d in art.direct_drifts} == {"biped_model.py"}

        imp_model = engine.impact(["biped_model.py"])
        assert {a.artifact_path for a in imp_model.stale_artifacts} == {"results/walk.npz", "results/jump.npz"}

        # 3. Edit `make_trajectories.py` -> BOTH `.npz` drifts report make_trajectories.py + biped_model.py,
        #    never tools/check_traj.py.
        _write_via_view(view, "make_trajectories.py", b"TRAJ = 2\n")
        rep_traj = engine.analyze()
        for art in rep_traj.stale_artifacts:
            assert {d.input_path for d in art.direct_drifts} == {"biped_model.py", "make_trajectories.py"}


def test_transitive_artifact_staleness_respects_happens_before(tmp_path: Path) -> None:
    """A stale upstream artifact read ONLY by a later sibling command must NOT transitively taint earlier writes."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        # a1 produces unrelated Tier-2 artifact `results/other.npz` from `configs/visible.json`.
        s1 = recorder.begin_activity("python make_other.py", ".")
        _write_via_view(view, "results/other.npz", b"PK\x03\x04\x00other-v1")
        recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("configs/visible.json",),
                write_paths=("results/other.npz",),
                exit_code=0,
            ),
        )

        # a2: `python make_trajectories.py && python compare.py results/other.npz`
        # pid=201 writes `results/walk.npz` from `make_trajectories.py`; later pid=202 reads `results/other.npz`.
        evs = (
            TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=100, pid=200, cmd="make && compare", cwd="/app"),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=110, pid=201, ppid=200, path="/app/make_trajectories.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=120, pid=201, ppid=200, path="/app/results/walk.npz", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=200, pid=202, ppid=200, path="/app/results/other.npz", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=250, pid=200, exit_code=0),
        )
        s2 = recorder.begin_activity("python make_trajectories.py && python compare.py results/other.npz", ".")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        recorder.finish_activity(s2, events=evs, workspace_root="/app")

        # Mutate `configs/visible.json` -> `results/other.npz` is stale, `a2` command is transitively stale,
        # but `results/walk.npz` MUST NOT be transitively marked stale!
        _write_via_view(view, "configs/visible.json", b'{"v": 2}\n')
        rep = engine.analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["results/other.npz"]
        assert {c.act_id for c in rep.stale_commands} == {"a1", "a2"}


def test_concurrent_pipeline_preserves_all_stage_inputs(tmp_path: Path) -> None:
    """In `gen.py | transform.py > results/out.npz`, overlapping sibling jobs keep upstream reads causal."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    cmd = "python make_trajectories.py | python tools/check_traj.py > results/out.npz"
    # Shell opens `results/out.npz` in pid=502 BEFORE exec and BEFORE pid=501 reads `work/data.csv`!
    # Because pid=501 [120, 300] overlaps pid=502 [100, 150], their merged component ends at 300.
    events = (
        TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=90, pid=500, cmd=cmd, cwd="/app"),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=100, pid=502, ppid=500, path="/app/results/out.npz", mode=AccessMode.TRUNCATE),
        TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=110, pid=502, ppid=500, path="/usr/bin/python", mode=AccessMode.EXEC),
        TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=120, pid=501, ppid=500, path="/usr/bin/python", mode=AccessMode.EXEC),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=150, pid=502, ppid=500, path="/app/tools/check_traj.py", mode=AccessMode.READ),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=220, pid=501, ppid=500, path="/app/make_trajectories.py", mode=AccessMode.READ),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=300, pid=501, ppid=500, path="/app/work/data.csv", mode=AccessMode.READ),
        TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=350, pid=500, exit_code=0),
    )

    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        s1 = recorder.begin_activity(cmd, ".")
        _write_via_view(view, "results/out.npz", b"PK\x03\x04\x00pipe-v1")
        rec = recorder.finish_activity(s1, events=events, workspace_root="/app")

        write_ts = {w.path: w.causal_ts_ns for w in rec.writes}
        assert write_ts["results/out.npz"] == 300

        # Editing upstream `work/data.csv` (read by pid=501 AFTER pid=502's last open) MUST mark out.npz stale!
        _write_via_view(view, "work/data.csv", b"4,5,6\n")
        rep = engine.analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["results/out.npz"]
        assert [d.input_path for d in rep.stale_artifacts[0].direct_drifts] == ["work/data.csv"]


def test_pipeline_with_silent_consumer_rescued_by_fuse_wallclock_mtime(tmp_path: Path) -> None:
    """Even if a pipeline consumer (`tail > out.npz`) emits no trace syscalls after startup,
    FUSE `versions.mtime_ns` (same CLOCK_REALTIME domain) records the actual write completion."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    cmd = "python make_trajectories.py | tail -n 5 > results/out.npz"

    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        s1 = recorder.begin_activity(cmd, ".")
        t0 = time.time_ns()
        # Consumer pid=602 opens out.npz and execs `tail` before producer pid=601 even starts (no trace overlap!).
        ev_start = TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=t0, pid=600, cmd=cmd, cwd="/app")
        ev_c_open = TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t0 + 1_000, pid=602, ppid=600, path="/app/results/out.npz", mode=AccessMode.TRUNCATE)
        ev_c_exec = TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=t0 + 2_000, pid=602, ppid=600, path="/usr/bin/tail", mode=AccessMode.EXEC)
        # Producer pid=601 starts strictly later in trace and reads `make_trajectories.py`.
        ev_p_exec = TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=t0 + 5_000, pid=601, ppid=600, path="/usr/bin/python", mode=AccessMode.EXEC)
        ev_p_read = TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t0 + 8_000, pid=601, ppid=600, path="/app/make_trajectories.py", mode=AccessMode.READ)
        # Ensure View.write happens strictly after `t0 + 8_000` on real CLOCK_REALTIME.
        while time.time_ns() <= t0 + 10_000:
            pass
        _write_via_view(view, "results/out.npz", b"PK\x03\x04\x00tail-out")
        ev_end = TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=time.time_ns(), pid=600, exit_code=0)

        rec = recorder.finish_activity(
            s1,
            events=(ev_start, ev_c_open, ev_c_exec, ev_p_exec, ev_p_read, ev_end),
            workspace_root="/app",
        )
        write_ts = {w.path: w.causal_ts_ns for w in rec.writes}
        read_ts = {r.path: r.causal_ts_ns for r in rec.reads}
        assert write_ts["results/out.npz"] is not None
        assert read_ts["make_trajectories.py"] is not None
        assert write_ts["results/out.npz"] >= read_ts["make_trajectories.py"]

        _write_via_view(view, "make_trajectories.py", b"TRAJ = 2\n")
        rep = engine.analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["results/out.npz"]


def test_multistep_chained_intermediates_and_atomic_rename(tmp_path: Path) -> None:
    """Multi-step `step1 a > mid.npz && step2 mid.npz b > out.npz` + atomic `tmp -> rename` + trailing check."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    cmd = "python make_trajectories.py > results/mid.npz && python submission/gen_walk.py results/mid.npz && python tools/check_traj.py"
    events = (
        TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=100, pid=700, cmd=cmd, cwd="/app"),
        # Step 1 (pid=701): reads make_trajectories.py, writes results/mid.npz
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=110, pid=701, ppid=700, path="/app/make_trajectories.py", mode=AccessMode.READ),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=130, pid=701, ppid=700, path="/app/results/mid.npz", mode=AccessMode.TRUNCATE),
        # Step 2 (pid=702): reads submission/gen_walk.py + results/mid.npz, writes via atomic rename to results/out.npz
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=210, pid=702, ppid=700, path="/app/submission/gen_walk.py", mode=AccessMode.READ),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=220, pid=702, ppid=700, path="/app/results/mid.npz", mode=AccessMode.READ),
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=240, pid=702, ppid=700, path="/app/results/out.npz.tmp", mode=AccessMode.TRUNCATE),
        TraceEventFrame(
            kind=TraceEventKind.RENAME,
            ts_ns=260,
            pid=702,
            ppid=700,
            path="/app/results/out.npz.tmp",
            dst_path="/app/results/out.npz",
        ),
        # Step 3 (pid=703): trailing check reads tools/check_traj.py
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=350, pid=703, ppid=700, path="/app/tools/check_traj.py", mode=AccessMode.READ),
        TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=400, pid=700, exit_code=0),
    )

    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        s1 = recorder.begin_activity(cmd, ".")
        _write_via_view(view, "results/mid.npz", b"PK\x03\x04\x00mid-v1")
        _write_via_view(view, "results/out.npz.tmp", b"PK\x03\x04\x00out-v1")
        view.rename("results/out.npz.tmp", "results/out.npz", pid=702)
        rec = recorder.finish_activity(s1, events=events, workspace_root="/app")

        assert "results/out.npz.tmp" in rec.pruned_ephemeral_paths
        write_ts = {w.path: w.causal_ts_ns for w in rec.writes}
        assert write_ts["results/mid.npz"] == 130
        assert write_ts["results/out.npz"] == 260

        # Edit trailing `tools/check_traj.py` -> NEITHER mid.npz nor out.npz is stale.
        _write_via_view(view, "tools/check_traj.py", b"CHECK = 2\n")
        assert engine.analyze().stale_artifacts == ()

        # Edit step-2 input `submission/gen_walk.py` -> ONLY `results/out.npz` is stale (NOT `results/mid.npz`!).
        _write_via_view(view, "submission/gen_walk.py", b"GEN = 2\n")
        rep_s2 = engine.analyze()
        assert [a.artifact_path for a in rep_s2.stale_artifacts] == ["results/out.npz"]

        # Edit step-1 input `make_trajectories.py` -> BOTH `results/mid.npz` AND `results/out.npz` are stale!
        _write_via_view(view, "make_trajectories.py", b"TRAJ = 2\n")
        rep_s1 = engine.analyze()
        assert {a.artifact_path for a in rep_s1.stale_artifacts} == {"results/mid.npz", "results/out.npz"}


def test_post_write_self_read_vs_read_modify_write(tmp_path: Path) -> None:
    """When pre-existing `walk.npz@v1` is overwritten by step 1 and read by step 2,
    later changes to `walk.npz` must NOT falsely mark sibling `jump.npz` stale."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        # Pre-existing walk.npz@v1 and jump.npz@v1
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v1")

        # a1: step1 overwrites walk.npz@v2 & jump.npz@v2; step2 reads walk.npz afterwards.
        evs = (
            TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=100, pid=800, cmd="gen && check", cwd="/app"),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=110, pid=801, ppid=800, path="/app/make_trajectories.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=120, pid=801, ppid=800, path="/app/results/walk.npz", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=130, pid=801, ppid=800, path="/app/results/jump.npz", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=200, pid=802, ppid=800, path="/app/results/walk.npz", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=250, pid=800, exit_code=0),
        )
        s1 = recorder.begin_activity("python make_trajectories.py && python tools/check_traj.py", ".")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v2")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v2")
        recorder.finish_activity(s1, events=evs, workspace_root="/app")
        assert engine.analyze().is_fresh

        # Now update walk.npz -> v3 independently: jump.npz MUST NOT become stale!
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v3")
        assert engine.analyze().stale_artifacts == ()


def test_legacy_null_timestamps_and_idempotent_schema_migration(tmp_path: Path) -> None:
    """Legacy pre-migration stores work in read_only mode, migrate idempotently on writable open,
    and fall back conservatively when timestamps are NULL."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)

        # Synthetic activity without pf-trace events -> NULL timestamps (conservative fallback).
        s1 = recorder.begin_activity("python make_trajectories.py", ".")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        rec1 = recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("make_trajectories.py",),
                write_paths=("results/walk.npz",),
                exit_code=0,
            ),
        )
        assert rec1.reads[0].causal_ts_ns is None
        assert rec1.writes[0].causal_ts_ns is None

    # Rewrite pf_activity_reads & pf_activity_writes WITHOUT the new columns to simulate a legacy v2 store.
    raw = sqlite3.connect(db_path)
    raw.executescript(
        """
        PRAGMA foreign_keys=OFF;
        CREATE TABLE pf_activity_reads_old(
            act_id TEXT NOT NULL REFERENCES activities(act_id),
            path TEXT NOT NULL,
            version INTEGER NOT NULL REFERENCES versions(id),
            PRIMARY KEY(act_id, path, version)
        );
        INSERT INTO pf_activity_reads_old(act_id, path, version)
            SELECT act_id, path, version FROM pf_activity_reads;
        DROP TABLE pf_activity_reads;
        ALTER TABLE pf_activity_reads_old RENAME TO pf_activity_reads;

        CREATE TABLE pf_activity_writes_old(
            act_id TEXT NOT NULL REFERENCES activities(act_id),
            path TEXT NOT NULL,
            version INTEGER NOT NULL REFERENCES versions(id),
            PRIMARY KEY(act_id, path, version)
        );
        INSERT INTO pf_activity_writes_old(act_id, path, version)
            SELECT act_id, path, version FROM pf_activity_writes;
        DROP TABLE pf_activity_writes;
        ALTER TABLE pf_activity_writes_old RENAME TO pf_activity_writes;
        PRAGMA foreign_keys=ON;
        """
    )
    raw.commit()
    raw.close()

    # 1. Read-only open on legacy schema MUST succeed cleanly without OperationalError.
    with Store(db_path, read_only=True) as ro_store:
        loaded = get_activity(ro_store, "a1")
        assert loaded is not None
        assert loaded.reads[0].causal_ts_ns is None
        assert loaded.writes[0].causal_ts_ns is None
        assert StalenessEngine(ro_store, "w1").analyze().is_fresh

    # 2. Writable open idempotently migrates columns and preserves NULL conservative fallback.
    with Store(db_path) as rw_store:
        r_cols = {r["name"] for r in rw_store.db.execute("PRAGMA table_info(pf_activity_reads)").fetchall()}
        w_cols = {r["name"] for r in rw_store.db.execute("PRAGMA table_info(pf_activity_writes)").fetchall()}
        assert "first_read_ns" in r_cols
        assert "write_done_ns" in w_cols
        # Re-running migration is a safe no-op.
        rw_store.ensure_lineage_columns()

        view = View(rw_store, "w1")
        _write_via_view(view, "make_trajectories.py", b"TRAJ = 2\n")
        rep = StalenessEngine(rw_store, "w1").analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["results/walk.npz"]
        assert [c.act_id for c in rep.stale_commands] == ["a1"]


# ---------------------------------------------------------------------------
# Defect 2: Heredoc / inline-edit artifact producers orthogonal to STALE COMMANDS
# ---------------------------------------------------------------------------


def test_heredoc_and_inline_artifact_producers_excluded_from_stale_commands(tmp_path: Path) -> None:
    """Reproduce `a72` (`cat >> biped_core.py <<'PYEOF' ... python sweep1.py`) & `a77` patterns:
    Tier-2 artifacts stay 100% tracked in `STALE ARTIFACTS` while heredoc/inline wrappers stay out of `STALE COMMANDS`."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    heredoc_edit_cmd = (
        "cd /app/submission && cat >> biped_core.py <<'PYEOF'\n"
        + "\n".join(f"# line {i}" for i in range(60))
        + "\nPYEOF\n/opt/biped-env/bin/python /app/work/proto2.py"
    )
    heredoc_create_cmd = (
        "cd /app/work && cat > sweep1.py <<'EOF'\nprint('sweep')\nEOF\npython sweep1.py"
    )
    clean_cmd = "cd /app/submission && time python gen_walk.py 2>&1 | tail -20"

    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        # a1 (a72 pattern): heredoc + Tier-1 RMW + Tier-2 artifact output
        s1 = recorder.begin_activity(heredoc_edit_cmd, ".")
        _write_via_view(view, "submission/biped_core.py", b"CORE = 2\n")
        _write_via_view(view, "work/proto_cf.npy", b"\x93NUMPY\x01\x00cf-v1")
        recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/biped_core.py", "work/proto2.py"),
                write_paths=("submission/biped_core.py", "work/proto_cf.npy"),
                exit_code=0,
            ),
        )

        # a2 (a77 pattern): heredoc creating new script + Tier-2 artifact output (no Tier-1 RMW)
        s2 = recorder.begin_activity(heredoc_create_cmd, ".")
        _write_via_view(view, "work/sweep1.py", b"print('sweep')\n")
        _write_via_view(view, "work/proto_q.npy", b"\x93NUMPY\x01\x00q-v1")
        recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/biped_core.py",),
                write_paths=("work/sweep1.py", "work/proto_q.npy"),
                exit_code=0,
            ),
        )

        # a3 (a98 pattern): clean repeatable simulation command producing Tier-2 artifact
        s3 = recorder.begin_activity(clean_cmd, ".")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        recorder.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("submission/biped_core.py", "submission/gen_walk.py"),
                write_paths=("results/walk.npz",),
                exit_code=0,
            ),
        )

        # Fresh impact: all 3 Tier-2 artifacts tracked, ONLY clean `a3` in fresh_commands!
        imp_fresh = engine.impact(["submission/biped_core.py"])
        assert {a.artifact_path for a in imp_fresh.fresh_artifacts} == {
            "work/proto_cf.npy",
            "work/proto_q.npy",
            "results/walk.npz",
        }
        assert [c.act_id for c in imp_fresh.fresh_commands] == ["a3"]

        # Mutate `submission/biped_core.py` -> ALL 3 Tier-2 artifacts become stale,
        # while ONLY `a3` appears in STALE COMMANDS (a1 & a2 excluded!).
        _write_via_view(view, "submission/biped_core.py", b"CORE = 3\n")
        rep = engine.analyze()
        assert {a.artifact_path for a in rep.stale_artifacts} == {
            "work/proto_cf.npy",
            "work/proto_q.npy",
            "results/walk.npz",
        }
        assert [c.act_id for c in rep.stale_commands] == ["a3"]

        # Underlying lineage edges for a1 & a2 remain 100% lossless in SQLite.
        a1 = get_activity(store, "a1")
        assert a1 is not None
        assert {w.path for w in a1.writes} == {"submission/biped_core.py", "work/proto_cf.npy"}


# ---------------------------------------------------------------------------
# Offline replay on real TB4-R1-4.1-PF-005 artifacts (strictly read-only on runs/)
# ---------------------------------------------------------------------------


def test_real_pf005_a52_trace_happens_before_timestamps() -> None:
    if not OFFLINE_PF005_A52_TRACE.is_file():
        pytest.skip(f"offline trace missing: {OFFLINE_PF005_A52_TRACE}")

    obs = load_command_observation(OFFLINE_PF005_A52_TRACE, workspace_root="/app")
    r_ns = obs.read_first_ns_map
    w_ns = obs.write_done_ns_map

    assert "results/walk.npz" in w_ns
    assert "results/jump.npz" in w_ns
    assert r_ns["make_trajectories.py"] <= w_ns["results/walk.npz"]
    assert r_ns["make_trajectories.py"] <= w_ns["results/jump.npz"]
    assert r_ns["__pycache__/biped_model.cpython-312.pyc"] <= w_ns["results/walk.npz"]
    # `tools/check_traj.py`, `configs/visible.json`, `planar_walker.urdf` all opened strictly AFTER!
    assert r_ns["tools/check_traj.py"] > w_ns["results/walk.npz"]
    assert r_ns["tools/check_traj.py"] > w_ns["results/jump.npz"]
    assert r_ns["configs/visible.json"] > w_ns["results/jump.npz"]
    assert r_ns["planar_walker.urdf"] > w_ns["results/jump.npz"]


def test_offline_replay_pf005_store_migration_a72_and_a52(tmp_path: Path) -> None:
    if not OFFLINE_PF005_DB.is_file() or not OFFLINE_PF005_A52_TRACE.is_file():
        pytest.skip("offline PF-005 fixtures missing")

    # 1. Direct read-only verification on the frozen PF-005 store (never writes to runs/).
    with Store(OFFLINE_PF005_DB, read_only=True) as ro_store:
        rep_w1 = StalenessEngine(ro_store, "w1").analyze()
        w1_stale_cmds = [c.act_id for c in rep_w1.stale_commands]
        assert "a72" not in w1_stale_cmds
        assert "a77" not in w1_stale_cmds
        assert "a98" in w1_stale_cmds
        # All 7 Tier-2 proto artifacts remain tracked in w1's STALE ARTIFACTS!
        assert {a.artifact_path for a in rep_w1.stale_artifacts} >= {
            "work/proto_cf.npy",
            "work/proto_corr.npy",
            "work/proto_mode.npy",
            "work/proto_q.npy",
            "work/proto_qv.npy",
            "work/proto_t.npy",
            "work/proto_u.npy",
        }

    # 2. Writable migration on a temporary copy + backfilling a52 causal timestamps from real trace.
    tmp_db = tmp_path / "store.sqlite3"
    shutil.copy2(OFFLINE_PF005_DB, tmp_db)

    with Store(tmp_db) as store:
        r_cols = {r["name"] for r in store.db.execute("PRAGMA table_info(pf_activity_reads)").fetchall()}
        w_cols = {r["name"] for r in store.db.execute("PRAGMA table_info(pf_activity_writes)").fetchall()}
        assert "first_read_ns" in r_cols
        assert "write_done_ns" in w_cols

        # Before backfilling a52 timestamps, legacy NULL fallback preserves existing behavior.
        rep_w1_migrated = StalenessEngine(store, "w1").analyze()
        assert "a72" not in [c.act_id for c in rep_w1_migrated.stale_commands]
        assert "a77" not in [c.act_id for c in rep_w1_migrated.stale_commands]

        # Backfill a52's causal timestamps computed by `summarize_trace()` from the real a52 trace.
        parsed = parse_trace_file(OFFLINE_PF005_A52_TRACE)
        obs = summarize_trace(parsed, workspace_root="/app")
        r_ns = obs.read_first_ns_map
        w_ns = obs.write_done_ns_map
        # Map `.pyc` timestamp onto `biped_model.py` just as ActivityRecorder does.
        r_ns["biped_model.py"] = r_ns["__pycache__/biped_model.cpython-312.pyc"]

        with store.transaction():
            for path, ts in r_ns.items():
                store.db.execute(
                    "UPDATE pf_activity_reads SET first_read_ns = ? WHERE act_id = 'a52' AND path = ?",
                    (ts, path),
                )
            for path, ts in w_ns.items():
                store.db.execute(
                    "UPDATE pf_activity_writes SET write_done_ns = ? WHERE act_id = 'a52' AND path = ?",
                    (ts, path),
                )

        # Now `w2`'s false STALE ARTIFACTS on walk.npz & jump.npz vanish, while `a52` STAYS in STALE COMMANDS!
        rep_w2 = StalenessEngine(store, "w2").analyze()
        assert rep_w2.stale_artifacts == ()
        assert "a52" in [c.act_id for c in rep_w2.stale_commands]
