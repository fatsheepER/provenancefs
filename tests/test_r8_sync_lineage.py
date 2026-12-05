"""Regression tests for R8 mid-command sync/discard/write read-lineage resolution (Bug 1).

Covers:
1. `pf sync && <build> && <verify>` (exact replay of TB4-R1-4.2-PF-004 `a463`):
   - Existing files advanced by `pf sync` + brand-new files pulled by `pf sync` are recorded
     at their synced versions in `pf_activity_reads` (both with wall-clock `pf-trace` events
     and without trace timestamps via FUSE write anchors).
   - Zero false `STALE ARTIFACTS` or `STALE COMMANDS` in `pf status` / `StalenessEngine`.
2. `.pyc` read-path resolution (`resolve_read_paths`) for brand-new `.py` modules pulled
   mid-command by `pf sync`.
3. Reverse ordering (`<build> && pf sync`):
   - Reads occurring before `pf sync` stay bound to the pre-sync version and accurately mark
     the built artifact stale against the newly pulled upstream version.
4. Multiple reads of the same file spanning `pf sync`:
   - `cat src && pf sync && build` binds to post-sync version (fresh).
   - `build && pf sync && cat src` binds to pre-sync version (stale).
5. Self-created & self-read files inside a single command (including `.pyc` resolution) are
   NOT falsely recorded as external read dependencies.
6. Same-command edit-then-read vs read-then-edit on an existing file (r6 compatibility).
7. `pf sync` silent 3-way merge (`pf_merge_parents`) resolves reads to the merged session
   version, while a keep-ours Tier-2 binary conflict keeps reads bound to `ours`.
8. `pf discard && <build>` vs `<build> && pf discard` chronological read binding.
9. `O_RDWR` read-only probe on a mid-command synced file does NOT emit a spurious write edge.
10. Real `libfuse3` `MountedSession` + `ControlSockBoundary` + `PFCliDispatcher` +
    `StalenessEngine` end-to-end verification.
"""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder, get_activity
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import AccessMode, TraceEventFrame, TraceEventKind
from pf_core.dead_ends import discard
from pf_core.mount import MountedSession
from pf_core.observer import CommandObservation, summarize_trace
from pf_core.publication import publish, sync
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View


def _make_store(tmp_path: Path, files: dict[str, bytes | str]) -> tuple[Store, Path]:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dst = seed / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            dst.write_bytes(content)
        else:
            dst.write_text(content, encoding="utf-8")
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="test:r8-sync-lineage")
    return store, db_path


def _write_via_view(view: View, relpath: str, payload: bytes | str, *, mode: int = 0o644) -> None:
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
    pid = os.getpid()
    try:
        view.node(relpath)
        exists = True
    except OSError:
        exists = False
    if not exists:
        parts = relpath.split("/")[:-1]
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            try:
                view.node(cur)
            except OSError:
                view.create(cur, stat.S_IFDIR | 0o755, pid)
        fh = view.create(relpath, stat.S_IFREG | mode, pid)
    else:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
    view.write(fh, raw, 0, pid)
    view.flush(fh, pid)
    view.release(fh, pid)


@pytest.mark.parametrize("with_trace_events", [True, False])
def test_pf_sync_then_build_records_synced_versions_and_new_files_fresh(
    tmp_path: Path,
    with_trace_events: bool,
) -> None:
    """Replay TB4-R1-4.2-PF-004 `a463`: `pf sync && solve.py && verify.py` records synced versions with zero false stale."""
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": "SOLVE = 1\n",
            "submission/jump_gait.py": "JUMP = 1\n",
            "submission/run_gait.py": "RUN = 1\n",
            "tools/verify.py": "VERIFY = 1\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w3", worker_id="w3")
        v1 = View(store, "w1")
        v3 = View(store, "w3")
        r3 = ValidationRunner(store, "w3", tmp_path / "ws3", boundary=v3)
        cli3 = PFCliDispatcher(r3)

        # w3 produces initial results/run.npz@v1 at basis #1.
        s1 = r3.recorder.begin_activity("python submission/solve.py --output /app/results", ".")
        _write_via_view(v3, "results/run.npz", b"PK\x03\x04\x00RUN-V1")
        r3.recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py", "submission/jump_gait.py", "submission/run_gait.py"),
                write_paths=("results/run.npz",),
                exit_code=0,
            ),
        )
        assert publish(store, "w3", "initial run", boundary=v3).state == "published"

        # Peer w1 updates jump_gait.py -> v2, run_gait.py -> v2, and adds brand-new submission/new_helper.py@v1.
        assert sync(store, "w1", boundary=v1).state == "synced"
        _write_via_view(v1, "submission/jump_gait.py", "JUMP = 2\n")
        _write_via_view(v1, "submission/run_gait.py", "RUN = 2\n")
        _write_via_view(v1, "submission/new_helper.py", "HELPER = 1\n")
        pub_peer = publish(store, "w1", "update gaits and add helper", boundary=v1)
        assert pub_peer.state == "published"

        # w3 (still at basis #2!) runs compound `pf sync && python submission/solve.py && python tools/verify.py`.
        cmd = (
            "cd /app && pf sync 2>&1 | tail -3 "
            "&& python submission/solve.py --output /app/results "
            "&& python tools/verify.py --dir /app/results"
        )
        s2 = r3.recorder.begin_activity(cmd, ".")

        # Step 1 inside compound command: `pf sync` pulls jump_gait.py@v2, run_gait.py@v2, new_helper.py@v1.
        sync_resp = cli3.dispatch(["sync", "--json"])
        assert sync_resp.exit_code == 0
        assert json.loads(sync_resp.stdout)["state"] == "synced"

        time.sleep(0.002)
        t_solve_read = time.time_ns()
        _write_via_view(v3, "results/run.npz", b"PK\x03\x04\x00RUN-V2")
        t_solve_write = time.time_ns()
        time.sleep(0.002)
        t_verify_read = time.time_ns()

        if with_trace_events:
            events = (
                TraceEventFrame(
                    kind=TraceEventKind.OPEN,
                    ts_ns=t_solve_read,
                    pid=20,
                    ppid=1,
                    path="/app/submission/solve.py",
                    mode=AccessMode.READ,
                ),
                TraceEventFrame(
                    kind=TraceEventKind.OPEN,
                    ts_ns=t_solve_read,
                    pid=20,
                    ppid=1,
                    path="/app/submission/jump_gait.py",
                    mode=AccessMode.READ,
                ),
                TraceEventFrame(
                    kind=TraceEventKind.OPEN,
                    ts_ns=t_solve_read,
                    pid=20,
                    ppid=1,
                    path="/app/submission/run_gait.py",
                    mode=AccessMode.READ,
                ),
                TraceEventFrame(
                    kind=TraceEventKind.OPEN,
                    ts_ns=t_solve_read,
                    pid=20,
                    ppid=1,
                    path="/app/submission/new_helper.py",
                    mode=AccessMode.READ,
                ),
                TraceEventFrame(
                    kind=TraceEventKind.OPEN,
                    ts_ns=t_solve_write,
                    pid=20,
                    ppid=1,
                    path="/app/results/run.npz",
                    mode=AccessMode.TRUNCATE,
                ),
                TraceEventFrame(
                    kind=TraceEventKind.OPEN,
                    ts_ns=t_verify_read,
                    pid=21,
                    ppid=1,
                    path="/app/tools/verify.py",
                    mode=AccessMode.READ,
                ),
                TraceEventFrame(
                    kind=TraceEventKind.OPEN,
                    ts_ns=t_verify_read,
                    pid=21,
                    ppid=1,
                    path="/app/results/run.npz",
                    mode=AccessMode.READ,
                ),
            )
            obs = summarize_trace(events, workspace_root="/app")
            rec2 = r3.recorder.finish_activity(s2, observation=obs, events=events, workspace_root="/app")
        else:
            obs = CommandObservation(
                read_paths=(
                    "submission/solve.py",
                    "submission/jump_gait.py",
                    "submission/run_gait.py",
                    "submission/new_helper.py",
                    "tools/verify.py",
                ),
                write_paths=("results/run.npz",),
                exit_code=0,
            )
            rec2 = r3.recorder.finish_activity(s2, observation=obs)

        read_by_path = {r.path: r.handle for r in rec2.reads}
        assert read_by_path["submission/solve.py"] == "submission/solve.py@v1"
        assert read_by_path["submission/jump_gait.py"] == "submission/jump_gait.py@v2"
        assert read_by_path["submission/run_gait.py"] == "submission/run_gait.py@v2"
        assert read_by_path["submission/new_helper.py"] == "submission/new_helper.py@v1"
        if with_trace_events:
            assert read_by_path["results/run.npz"] == "results/run.npz@v2"

        # Verify persisted DB rows and StalenessEngine / `pf status` report 100% fresh!
        loaded = get_activity(store, rec2.act_id)
        assert loaded is not None
        assert {r.path: r.handle for r in loaded.reads} == read_by_path

        report = StalenessEngine(store, "w3").analyze()
        assert report.is_fresh
        assert report.stale_artifacts == ()
        assert report.stale_commands == ()

        st_resp = cli3.dispatch(["status"])
        assert st_resp.exit_code == 0
        assert "STALE ARTIFACTS: none" in st_resp.stdout
        assert "STALE COMMANDS: none" in st_resp.stdout

        # Subsequent edit to the newly synced file MUST accurately mark results/run.npz stale!
        _write_via_view(v3, "submission/new_helper.py", "HELPER = 2\n")
        after_edit = StalenessEngine(store, "w3").analyze()
        assert [a.artifact_path for a in after_edit.stale_artifacts] == ["results/run.npz"]
        assert after_edit.stale_artifacts[0].direct_drifts[0].format_short() == (
            "from submission/new_helper.py@v1, now @v2"
        )
    finally:
        store.close()


def test_pyc_read_path_resolution_for_newly_synced_module(tmp_path: Path) -> None:
    """`.pyc` reads of a brand-new `.py` file pulled mid-command by `pf sync` must map back to the `.py` source."""
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": "import fresh_mod\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r2 = ValidationRunner(store, "w2", tmp_path / "ws2", boundary=v2)

        # w1 adds a brand-new module submission/fresh_mod.py@v1.
        _write_via_view(v1, "submission/fresh_mod.py", "FACTOR = 42\n")
        assert publish(store, "w1", "add fresh_mod", boundary=v1).state == "published"

        # w2 runs `pf sync && python submission/solve.py`; pf-trace observes `.pyc` instead of `.py`.
        s1 = r2.recorder.begin_activity("pf sync && python submission/solve.py", ".")
        assert sync(store, "w2", boundary=v2).state == "synced"
        time.sleep(0.002)
        t_read = time.time_ns()
        _write_via_view(v2, "results/out.npz", b"PK\x03\x04\x00OUT-V1")
        t_write = time.time_ns()

        events = (
            TraceEventFrame(
                kind=TraceEventKind.OPEN,
                ts_ns=t_read,
                pid=30,
                ppid=1,
                path="/app/submission/solve.py",
                mode=AccessMode.READ,
            ),
            TraceEventFrame(
                kind=TraceEventKind.OPEN,
                ts_ns=t_read,
                pid=30,
                ppid=1,
                path="/app/submission/__pycache__/fresh_mod.cpython-313.pyc",
                mode=AccessMode.READ,
            ),
            TraceEventFrame(
                kind=TraceEventKind.OPEN,
                ts_ns=t_write,
                pid=30,
                ppid=1,
                path="/app/results/out.npz",
                mode=AccessMode.TRUNCATE,
            ),
        )
        obs = summarize_trace(events, workspace_root="/app")
        rec = r2.recorder.finish_activity(s1, observation=obs, events=events, workspace_root="/app")

        assert "submission/fresh_mod.py" in rec.resolved_read_paths
        assert {r.handle for r in rec.reads} == {"submission/solve.py@v1", "submission/fresh_mod.py@v1"}
        assert "submission/__pycache__/fresh_mod.cpython-313.pyc" in rec.excluded_scratch_paths
        assert StalenessEngine(store, "w2").analyze().is_fresh

        # Editing submission/fresh_mod.py must now propagate staleness to results/out.npz!
        _write_via_view(v2, "submission/fresh_mod.py", "FACTOR = 99\n")
        rep = StalenessEngine(store, "w2").analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["results/out.npz"]
        assert rep.stale_artifacts[0].direct_drifts[0].format_short() == (
            "from submission/fresh_mod.py@v1, now @v2"
        )
    finally:
        store.close()


@pytest.mark.parametrize("with_trace_events", [True, False])
def test_read_old_version_then_pf_sync_preserves_old_read_and_marks_stale(
    tmp_path: Path,
    with_trace_events: bool,
) -> None:
    """`<build> && pf sync`: reading BEFORE `pf sync` must bind to pre-sync version and report STALE."""
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": "SOLVE = 1\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r2 = ValidationRunner(store, "w2", tmp_path / "ws2", boundary=v2)

        # Peer w1 publishes solve.py@v2 while w2 is still at basis #1 (solve.py@v1).
        _write_via_view(v1, "submission/solve.py", "SOLVE = 2\n")
        assert publish(store, "w1", "peer solve update", boundary=v1).state == "published"

        # w2 builds results/out.npz FIRST (reading solve.py@v1), THEN runs `pf sync`!
        s1 = r2.recorder.begin_activity("python submission/solve.py && pf sync", ".")
        t_read = time.time_ns()
        _write_via_view(v2, "results/out.npz", b"PK\x03\x04\x00OUT-FROM-V1")
        t_write = time.time_ns()
        time.sleep(0.002)
        assert sync(store, "w2", boundary=v2).state == "synced"

        if with_trace_events:
            events = (
                TraceEventFrame(
                    kind=TraceEventKind.OPEN,
                    ts_ns=t_read,
                    pid=40,
                    ppid=1,
                    path="/app/submission/solve.py",
                    mode=AccessMode.READ,
                ),
                TraceEventFrame(
                    kind=TraceEventKind.OPEN,
                    ts_ns=t_write,
                    pid=40,
                    ppid=1,
                    path="/app/results/out.npz",
                    mode=AccessMode.TRUNCATE,
                ),
            )
            obs = summarize_trace(events, workspace_root="/app")
            rec = r2.recorder.finish_activity(s1, observation=obs, events=events, workspace_root="/app")
        else:
            rec = r2.recorder.finish_activity(
                s1,
                observation=CommandObservation(
                    read_paths=("submission/solve.py",),
                    write_paths=("results/out.npz",),
                    exit_code=0,
                ),
            )

        assert rec.read_handles == ("submission/solve.py@v1",)
        rep = StalenessEngine(store, "w2").analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["results/out.npz"]
        assert rep.stale_artifacts[0].direct_drifts[0].format_short() == (
            "from submission/solve.py@v1, now @v2"
        )
    finally:
        store.close()


def test_multiple_reads_spanning_pf_sync_resolves_causal_version(tmp_path: Path) -> None:
    """`cat src && pf sync && build` binds to post-sync; `build && pf sync && cat src` binds to pre-sync."""
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": "SOLVE = 1\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r2 = ValidationRunner(store, "w2", tmp_path / "ws2", boundary=v2)

        # Peer publishes solve.py@v2.
        _write_via_view(v1, "submission/solve.py", "SOLVE = 2\n")
        assert publish(store, "w1", "v2", boundary=v1).state == "published"

        # Case A: `cat solve.py && pf sync && python solve.py` -> artifact built from @v2 -> FRESH!
        s_a = r2.recorder.begin_activity("cat submission/solve.py && pf sync && python submission/solve.py", ".")
        t_cat_before = time.time_ns()
        time.sleep(0.002)
        assert sync(store, "w2", boundary=v2).state == "synced"
        time.sleep(0.002)
        t_solve_after = time.time_ns()
        _write_via_view(v2, "results/out_a.npz", b"PK\x03\x04\x00A")
        t_write_a = time.time_ns()

        ev_a = (
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_cat_before, pid=50, ppid=1, path="/app/submission/solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_solve_after, pid=51, ppid=1, path="/app/submission/solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_write_a, pid=51, ppid=1, path="/app/results/out_a.npz", mode=AccessMode.TRUNCATE),
        )
        rec_a = r2.recorder.finish_activity(s_a, observation=summarize_trace(ev_a, workspace_root="/app"), events=ev_a, workspace_root="/app")
        assert rec_a.read_handles == ("submission/solve.py@v2",)
        assert StalenessEngine(store, "w2").analyze().is_fresh

        # Peer publishes solve.py@v3.
        _write_via_view(v1, "submission/solve.py", "SOLVE = 3\n")
        assert publish(store, "w1", "v3", boundary=v1).state == "published"

        # Case B: `python solve.py && pf sync && cat solve.py` -> artifact built from @v2 before sync -> STALE!
        s_b = r2.recorder.begin_activity("python submission/solve.py && pf sync && cat submission/solve.py", ".")
        t_solve_before = time.time_ns()
        _write_via_view(v2, "results/out_b.npz", b"PK\x03\x04\x00B")
        t_write_b = time.time_ns()
        time.sleep(0.002)
        assert sync(store, "w2", boundary=v2).state == "synced"
        time.sleep(0.002)
        t_cat_after = time.time_ns()

        ev_b = (
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_solve_before, pid=60, ppid=1, path="/app/submission/solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_write_b, pid=60, ppid=1, path="/app/results/out_b.npz", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_cat_after, pid=61, ppid=1, path="/app/submission/solve.py", mode=AccessMode.READ),
        )
        rec_b = r2.recorder.finish_activity(s_b, observation=summarize_trace(ev_b, workspace_root="/app"), events=ev_b, workspace_root="/app")
        assert rec_b.read_handles == ("submission/solve.py@v2",)
        stale_by_path = {a.artifact_path: a for a in StalenessEngine(store, "w2").analyze().stale_artifacts}
        assert "results/out_b.npz" in stale_by_path
        assert stale_by_path["results/out_b.npz"].direct_drifts[0].format_short() == (
            "from submission/solve.py@v2, now @v3"
        )
    finally:
        store.close()


def test_self_created_and_self_read_file_produces_no_spurious_read_dependency(tmp_path: Path) -> None:
    """Creating a new file and reading it (or its `.pyc`) inside the same command must NOT record a read edge."""
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": "SOLVE = 1\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=v1)

        s1 = recorder.begin_activity(
            "echo 'CFG = 1' > submission/gen_cfg.py && python submission/solve.py", "."
        )
        _write_via_view(v1, "submission/gen_cfg.py", "CFG = 1\n")
        t_cfg_write = time.time_ns()
        time.sleep(0.002)
        t_read = time.time_ns()
        _write_via_view(v1, "results/out.npz", b"PK\x03\x04\x00OUT")
        t_out_write = time.time_ns()

        events = (
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_cfg_write, pid=70, ppid=1, path="/app/submission/gen_cfg.py", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=71, ppid=1, path="/app/submission/solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=71, ppid=1, path="/app/submission/gen_cfg.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=71, ppid=1, path="/app/submission/__pycache__/gen_cfg.cpython-313.pyc", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_out_write, pid=71, ppid=1, path="/app/results/out.npz", mode=AccessMode.TRUNCATE),
        )
        obs = summarize_trace(events, workspace_root="/app")
        rec = recorder.finish_activity(s1, observation=obs, events=events, workspace_root="/app")

        # `submission/gen_cfg.py` is self-created: appears in writes, NEVER in reads or resolved_read_paths!
        assert rec.read_handles == ("submission/solve.py@v1",)
        assert "submission/gen_cfg.py" not in rec.resolved_read_paths
        assert set(rec.write_handles) == {"submission/gen_cfg.py@v1", "results/out.npz@v1"}
        assert StalenessEngine(store, "w1").analyze().is_fresh
    finally:
        store.close()


def test_self_created_and_self_read_without_boundary_does_not_leak_read_edge(tmp_path: Path) -> None:
    """With `boundary=None`, `events.command_id` is NULL: self-created files must still NOT become read edges."""
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": "SOLVE = 1\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        recorder = ActivityRecorder(store, "w2", boundary=None)

        # Peer publishes a genuinely new file submission/synced_mod.py@v1.
        _write_via_view(v1, "submission/synced_mod.py", "SYNCED = 1\n")
        assert publish(store, "w1", "add synced_mod", boundary=v1).state == "published"

        # Without a CPR boundary (`scope.boundary_opened == False`), run sync + self-create + self-read + build.
        s1 = recorder.begin_activity(
            "pf sync && echo 'LOCAL = 1' > submission/local_gen.py && python submission/solve.py", "."
        )
        assert sync(store, "w2", boundary=v2).state == "synced"
        time.sleep(0.002)
        _write_via_view(v2, "submission/local_gen.py", "LOCAL = 1\n")
        t_gen_write = time.time_ns()
        time.sleep(0.002)
        t_read = time.time_ns()
        _write_via_view(v2, "results/out.npz", b"PK\x03\x04\x00OUT-NOBOUNDARY")
        t_out_write = time.time_ns()

        events = (
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_gen_write, pid=75, ppid=1, path="/app/submission/local_gen.py", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=76, ppid=1, path="/app/submission/solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=76, ppid=1, path="/app/submission/synced_mod.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=76, ppid=1, path="/app/submission/local_gen.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_out_write, pid=76, ppid=1, path="/app/results/out.npz", mode=AccessMode.TRUNCATE),
        )
        rec = recorder.finish_activity(s1, observation=summarize_trace(events, workspace_root="/app"), events=events, workspace_root="/app")

        # Externally synced `synced_mod.py@v1` IS in reads; self-created `local_gen.py` is ONLY in writes!
        assert set(rec.read_handles) == {"submission/solve.py@v1", "submission/synced_mod.py@v1"}
        assert set(rec.write_handles) == {"submission/local_gen.py@v1", "results/out.npz@v1"}
        assert StalenessEngine(store, "w2").analyze().is_fresh
    finally:
        store.close()


def test_same_command_edit_existing_file_then_subprocess_read_vs_reverse(tmp_path: Path) -> None:
    """Writing an existing file then reading it in a later subprocess records the new version (r6 preserved)."""
    store, _ = _make_store(
        tmp_path,
        {
            "a_solve.py": "V = 1\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=v1)

        # Case A: Edit a_solve.py@v1 -> @v2 FIRST, then subprocess reads a_solve.py and builds results/out.npz.
        s1 = recorder.begin_activity("echo 'V = 2' > a_solve.py && python a_solve.py", ".")
        _write_via_view(v1, "a_solve.py", "V = 2\n")
        t_src = time.time_ns()
        time.sleep(0.002)
        t_read = time.time_ns()
        _write_via_view(v1, "results/out.npz", b"PK\x03\x04\x00OUT-V2")
        t_art = time.time_ns()

        ev1 = (
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_src, pid=80, ppid=1, path="/app/a_solve.py", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=81, ppid=1, path="/app/a_solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_art, pid=81, ppid=1, path="/app/results/out.npz", mode=AccessMode.TRUNCATE),
        )
        rec1 = recorder.finish_activity(s1, observation=summarize_trace(ev1, workspace_root="/app"), events=ev1, workspace_root="/app")
        assert rec1.read_handles == ("a_solve.py@v2",)
        assert set(rec1.write_handles) == {"a_solve.py@v2", "results/out.npz@v1"}
        assert StalenessEngine(store, "w1").analyze().is_fresh

        # Later edit a_solve.py -> @v3 must report drift accurately from @v2 (not @v1)!
        _write_via_view(v1, "a_solve.py", "V = 3\n")
        rep = StalenessEngine(store, "w1").analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["results/out.npz"]
        assert rep.stale_artifacts[0].direct_drifts[0].format_short() == "from a_solve.py@v2, now @v3"

        # Case B: Read a_solve.py@v3 and build results/out.npz FIRST, THEN edit a_solve.py -> @v4!
        s2 = recorder.begin_activity("python a_solve.py && echo 'V = 4' > a_solve.py", ".")
        t_read2 = time.time_ns()
        _write_via_view(v1, "results/out.npz", b"PK\x03\x04\x00OUT-V3")
        t_art2 = time.time_ns()
        time.sleep(0.002)
        _write_via_view(v1, "a_solve.py", "V = 4\n")
        t_src2 = time.time_ns()

        ev2 = (
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read2, pid=90, ppid=1, path="/app/a_solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_art2, pid=90, ppid=1, path="/app/results/out.npz", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_src2, pid=91, ppid=1, path="/app/a_solve.py", mode=AccessMode.TRUNCATE),
        )
        rec2 = recorder.finish_activity(s2, observation=summarize_trace(ev2, workspace_root="/app"), events=ev2, workspace_root="/app")
        assert rec2.read_handles == ("a_solve.py@v3",)
        rep2 = StalenessEngine(store, "w1").analyze()
        assert [a.artifact_path for a in rep2.stale_artifacts] == ["results/out.npz"]
        assert rep2.stale_artifacts[0].direct_drifts[0].format_short() == "from a_solve.py@v3, now @v4"
    finally:
        store.close()


def test_pf_sync_three_way_merge_and_binary_conflict_keep_ours(tmp_path: Path) -> None:
    """Silent 3-way merge binds reads to merged version; binary conflict keeping ours binds reads to ours."""
    base_src = "line1 = 1\nline2 = 2\nline3 = 3\nline4 = 4\nline5 = 5\nline6 = 6\n"
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": base_src,
            "results/data.npz": b"PK\x03\x04\x00DATA-BASE",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r2 = ValidationRunner(store, "w2", tmp_path / "ws2", boundary=v2)

        # w1 edits bottom of solve.py and updates results/data.npz; publishes pub #2.
        _write_via_view(v1, "submission/solve.py", base_src.replace("line6 = 6", "line6 = 60"))
        _write_via_view(v1, "results/data.npz", b"PK\x03\x04\x00DATA-PEER")
        assert publish(store, "w1", "peer bottom edit + data", boundary=v1).state == "published"

        # w2 edits top of solve.py (non-overlapping -> silent 3-way merge!) AND updates data.npz (binary conflict!).
        _write_via_view(v2, "submission/solve.py", base_src.replace("line1 = 1", "line1 = 10"))
        _write_via_view(v2, "results/data.npz", b"PK\x03\x04\x00DATA-OURS")

        s1 = r2.recorder.begin_activity("pf sync; python submission/solve.py", ".")
        sync_res = sync(store, "w2", boundary=v2)
        assert sync_res.state == "conflict"
        assert [c["path"] for c in sync_res.conflicts] == ["results/data.npz"]
        assert [m["path"] for m in sync_res.merged] == ["submission/solve.py"]

        time.sleep(0.002)
        t_read = time.time_ns()
        _write_via_view(v2, "results/out.npz", b"PK\x03\x04\x00OUT-MERGED")
        t_write = time.time_ns()

        events = (
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=100, ppid=1, path="/app/submission/solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=100, ppid=1, path="/app/results/data.npz", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_write, pid=100, ppid=1, path="/app/results/out.npz", mode=AccessMode.TRUNCATE),
        )
        rec = r2.recorder.finish_activity(s1, observation=summarize_trace(events, workspace_root="/app"), events=events, workspace_root="/app")

        live = {row["path"]: row for row in store.snapshot("w2")}
        read_vid_by_path = {r.path: r.version_id for r in rec.reads}
        # solve.py must bind to the newly merged live version (NOT pre-sync draft and NOT unmerged peer)!
        assert read_vid_by_path["submission/solve.py"] == int(live["submission/solve.py"]["version_id"])
        # results/data.npz kept `ours` on conflict -> must bind to `ours` (live), NOT peer!
        assert read_vid_by_path["results/data.npz"] == int(live["results/data.npz"]["version_id"])
        assert StalenessEngine(store, "w2").analyze().stale_artifacts == ()
    finally:
        store.close()


def test_pf_discard_before_vs_after_build_in_same_command(tmp_path: Path) -> None:
    """`pf discard && build` binds to reverted version (fresh); `build && pf discard` binds to draft (stale)."""
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": "V = 1\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        r1 = ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1)

        # Case A: `pf discard submission/solve.py && python submission/solve.py` -> reads @v1 -> FRESH!
        _write_via_view(v1, "submission/solve.py", "V = 2\n")
        s1 = r1.recorder.begin_activity("pf discard submission/solve.py && python submission/solve.py", ".")
        disc1 = discard(store, "w1", ["submission/solve.py"], note="revert bad edit", boundary=v1)
        assert disc1.discarded
        time.sleep(0.002)
        t_read = time.time_ns()
        _write_via_view(v1, "results/out.npz", b"PK\x03\x04\x00OUT-V1")
        t_write = time.time_ns()
        ev1 = (
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=110, ppid=1, path="/app/submission/solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_write, pid=110, ppid=1, path="/app/results/out.npz", mode=AccessMode.TRUNCATE),
        )
        rec1 = r1.recorder.finish_activity(s1, observation=summarize_trace(ev1, workspace_root="/app"), events=ev1, workspace_root="/app")
        assert rec1.read_handles == ("submission/solve.py@v1",)
        assert StalenessEngine(store, "w1").analyze().is_fresh

        # Case B: `python submission/solve.py && pf discard submission/solve.py` -> reads @v3 -> STALE!
        _write_via_view(v1, "submission/solve.py", "V = 3\n")
        s2 = r1.recorder.begin_activity("python submission/solve.py && pf discard submission/solve.py", ".")
        t_read2 = time.time_ns()
        _write_via_view(v1, "results/out.npz", b"PK\x03\x04\x00OUT-V3")
        t_write2 = time.time_ns()
        time.sleep(0.002)
        disc2 = discard(store, "w1", ["submission/solve.py"], note="revert v3", boundary=v1)
        assert disc2.discarded
        ev2 = (
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read2, pid=111, ppid=1, path="/app/submission/solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_write2, pid=111, ppid=1, path="/app/results/out.npz", mode=AccessMode.TRUNCATE),
        )
        rec2 = r1.recorder.finish_activity(s2, observation=summarize_trace(ev2, workspace_root="/app"), events=ev2, workspace_root="/app")
        assert rec2.read_handles == ("submission/solve.py@v3",)
        rep = StalenessEngine(store, "w1").analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["results/out.npz"]
        assert rep.stale_artifacts[0].direct_drifts[0].format_short() == "from submission/solve.py@v3, now @v1"
    finally:
        store.close()


def test_rdwr_probe_on_mid_command_synced_file_does_not_emit_spurious_write(tmp_path: Path) -> None:
    """An `O_RDWR` read-only probe on a file updated by mid-command `pf sync` must stay read-only."""
    store, _ = _make_store(tmp_path, {"configs/visible.json": '{"v": 1}\n'})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        recorder2 = ActivityRecorder(store, "w2", boundary=v2)

        _write_via_view(v1, "configs/visible.json", '{"v": 2}\n')
        assert publish(store, "w1", "update config", boundary=v1).state == "published"

        s1 = recorder2.begin_activity("pf sync && probe configs/visible.json", ".")
        assert sync(store, "w2", boundary=v2).state == "synced"
        time.sleep(0.002)
        t_open = time.time_ns()

        events = (
            TraceEventFrame(
                kind=TraceEventKind.OPEN,
                ts_ns=t_open,
                pid=120,
                ppid=1,
                path="/app/configs/visible.json",
                mode=AccessMode.READ_WRITE,
            ),
        )
        rec = recorder2.finish_activity(s1, observation=summarize_trace(events, workspace_root="/app"), events=events, workspace_root="/app")
        assert rec.read_handles == ("configs/visible.json@v2",)
        assert rec.write_handles == ()
    finally:
        store.close()


def test_real_fuse_mounted_pf_sync_then_build_end_to_end(tmp_path: Path) -> None:
    """Real `libfuse3` `MountedSession` + `ControlSockBoundary` + `PFCliDispatcher` + `StalenessEngine` e2e."""
    store, db_path = _make_store(
        tmp_path,
        {
            "submission/solve.py": "SOLVE = 1\n",
            "submission/jump_gait.py": "JUMP = 1\n",
            "results/.keep": "",
        },
    )
    store.dispatch("w1", worker_id="w1")
    store.dispatch("w2", worker_id="w2")

    # Peer w1 publishes jump_gait.py@v2 and new file submission/extra.py@v1.
    v1 = View(store, "w1")
    _write_via_view(v1, "submission/jump_gait.py", "JUMP = 2\n")
    _write_via_view(v1, "submission/extra.py", "EXTRA = 1\n")
    assert publish(store, "w1", "peer gait update", boundary=v1).state == "published"
    store.close()

    mp = tmp_path / "mnt-w2"
    mp.mkdir()
    ctl_sock = tmp_path / "mount-w2-ctl.sock"

    with MountedSession(db_path, "w2", mp, control_sock=ctl_sock, allow_other=False), Store(db_path) as store2:
        runner = ValidationRunner(store2, "w2", mp, boundary=ctl_sock)
        cli = PFCliDispatcher(runner)

        # Before sync: w2 still sees JUMP = 1 and no submission/extra.py.
        assert (mp / "submission" / "jump_gait.py").read_text(encoding="utf-8") == "JUMP = 1\n"
        assert not (mp / "submission" / "extra.py").exists()

        # Compound command over real FUSE: `pf sync && python submission/solve.py && pf status`.
        s1 = runner.recorder.begin_activity(
            "cd /app && pf sync && python submission/solve.py --output /app/results && pf status",
            ".",
        )
        sync_resp = cli.dispatch(["sync", "--json"])
        assert sync_resp.exit_code == 0
        assert json.loads(sync_resp.stdout)["state"] == "synced"

        # Immediately verify FUSE reflects synced files!
        time.sleep(0.002)
        t_read = time.time_ns()
        assert (mp / "submission" / "jump_gait.py").read_text(encoding="utf-8") == "JUMP = 2\n"
        assert (mp / "submission" / "extra.py").read_text(encoding="utf-8") == "EXTRA = 1\n"
        (mp / "results" / "run.npz").write_bytes(b"PK\x03\x04\x00FUSE-RUN-V2")
        t_write = time.time_ns()

        # Mid-command `pf status` must report fresh.
        mid_st = cli.dispatch(["status"])
        assert mid_st.exit_code == 0
        assert "STALE ARTIFACTS: none" in mid_st.stdout

        events = (
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=200, ppid=1, path="/app/submission/solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=200, ppid=1, path="/app/submission/jump_gait.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=200, ppid=1, path="/app/submission/extra.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_write, pid=200, ppid=1, path="/app/results/run.npz", mode=AccessMode.TRUNCATE),
        )
        rec = runner.recorder.finish_activity(
            s1,
            observation=summarize_trace(events, workspace_root="/app"),
            events=events,
            workspace_root="/app",
        )
        assert set(rec.read_handles) == {
            "submission/solve.py@v1",
            "submission/jump_gait.py@v2",
            "submission/extra.py@v1",
        }
        assert rec.write_handles == ("results/run.npz@v1",)

        # Post-command `StalenessEngine` & `pf status` must BOTH report fresh!
        assert StalenessEngine(store2, "w2").analyze().is_fresh
        post_st = cli.dispatch(["status"])
        assert post_st.exit_code == 0
        assert "STALE ARTIFACTS: none" in post_st.stdout
        assert "STALE COMMANDS: none" in post_st.stdout
