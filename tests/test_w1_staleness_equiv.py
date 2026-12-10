"""Tests for Wave 1 W1-1: StalenessEngine content sha256 & exec-bit equivalence."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

from pf_core.active_trace import ActiveTraceEntry
from pf_core.activity import ActivityRecorder
from pf_core.contracts import PF_TRACE_SCHEMA_VERSION, Tier
from pf_core.observer import _STDIO_FRAME_HEADER, PF_STDIO_MAGIC, CommandObservation
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseResult
from pf_core.publication import publish, sync
from pf_core.staleness import LiveFileNode, StalenessEngine
from pf_core.store import Store
from pf_core.view import View


def _make_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed"
    (seed / "submission").mkdir(parents=True)
    (seed / "tools").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "submission" / "solve.py").write_text("VALUE = 1\n", encoding="utf-8")
    (seed / "tools" / "run.sh").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    os.chmod(seed / "tools" / "run.sh", 0o644)
    (seed / "tests" / "test_s.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (seed / "config.toml").write_text("dt = 0.01\n", encoding="utf-8")
    return seed


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def _pack_stdio_frame(unit_seq: int, fd: int, dev: int, ino: int, ts_ns: int, data: bytes) -> bytes:
    return _STDIO_FRAME_HEADER.pack(unit_seq, fd, dev, ino, ts_ns, len(data)) + data


def _write_trace_frames(trace_path: Path, frames: list[dict[str, Any]]) -> None:
    trace_path.write_text(
        "\n".join(json.dumps(frame, separators=(",", ":")) for frame in frames) + "\n",
        encoding="utf-8",
    )


def test_same_content_conflict_merge_version_bump_not_stale(tmp_path: Path) -> None:
    """A conflict merge / resolution that bumps version_id with identical sha256 & exec bits stays fresh."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        rec1 = ActivityRecorder(store, "w1", boundary=v1)
        eng1 = StalenessEngine(store, "w1")

        # w1 edits submission/solve.py to VALUE = 2, then builds a Tier-2 artifact and runs a passing test.
        _write_via_view(v1, "submission/solve.py", b"VALUE = 2\n")
        node_before = v1.node("submission/solve.py")
        vid_before = int(node_before["id"])
        sha_before = node_before["sha256"]

        s1 = rec1.begin_activity("python3 build.py", ".")
        _write_via_view(v1, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        rec1.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/walk.npz",),
                exit_code=0,
            ),
        )
        s2 = rec1.begin_activity("pytest tests/test_s.py", ".")
        rec1.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/solve.py", "tests/test_s.py"),
                exit_code=0,
            ),
        )
        store.record_activity_test_cases(
            s2.act_id,
            TestParseResult(
                act_id=s2.act_id,
                framework="pytest",
                cases=(
                    TestCaseOutcome(
                        nodeid="tests/test_s.py::test_ok",
                        status=TestCaseStatus.PASS,
                        file_path="tests/test_s.py",
                    ),
                ),
            ),
        )
        assert eng1.analyze().is_fresh

        # w2 makes a conflicting edit to submission/solve.py and publishes to trunk.
        _write_via_view(v2, "submission/solve.py", b"VALUE = 999\n")
        pub2 = publish(store, "w2", "peer conflicting edit", boundary=v2)
        assert pub2.state == "published"

        # w1 syncs -> conflict; then w1 resolves by keeping its exact prior content (`+0/-0` net diff).
        sync_res = sync(store, "w1", boundary=v1)
        assert sync_res.state == "conflict"
        _write_via_view(v1, "submission/solve.py", b"VALUE = 2\n")

        node_after = v1.node("submission/solve.py")
        assert int(node_after["id"]) != vid_before
        assert node_after["sha256"] == sha_before
        assert (int(node_after["mode"]) & 0o111) == (int(node_before["mode"]) & 0o111)

        rep = eng1.analyze()
        assert rep.is_fresh
        assert rep.stale_artifacts == ()
        assert rep.stale_tests == ()

        imp = eng1.impact(["submission/solve.py"])
        assert imp.stale_artifacts == ()
        assert imp.stale_tests == ()
        assert [a.artifact_path for a in imp.fresh_artifacts] == ["results/walk.npz"]
        assert [t.nodeid for t in imp.fresh_tests] == ["tests/test_s.py::test_ok"]


def test_in_place_self_write_then_same_content_version_bump_not_stale(tmp_path: Path) -> None:
    """In-place self-write exemption (direct L2129 & transitive L2371) survives same-content version bumps,
    while producer binding (L1982) stays exact `version_id` match."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # Part A: Activity `a1` reads submission/solve.py@v1 (`VALUE = 1`), rewrites it in-place to
        # `@v2` (`VALUE = 2`), and writes Tier-2 artifact `results/walk.npz` plus a passing test.
        s1 = rec.begin_activity("python3 edit_and_build.py", ".")
        _write_via_view(view, "submission/solve.py", b"VALUE = 2\n")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py", "tests/test_s.py"),
                write_paths=("submission/solve.py", "results/walk.npz"),
                exit_code=0,
            ),
        )
        store.record_activity_test_cases(
            s1.act_id,
            TestParseResult(
                act_id=s1.act_id,
                framework="pytest",
                cases=(
                    TestCaseOutcome(
                        nodeid="tests/test_s.py::test_inplace",
                        status=TestCaseStatus.PASS,
                        file_path="tests/test_s.py",
                    ),
                ),
            ),
        )
        vid_v2 = int(view.node("submission/solve.py")["id"])
        assert eng.analyze().is_fresh

        # Bump submission/solve.py to a new version_id with identical content & mode as v2
        # (different from pre-edit read v1!). Only Site 1 (in-place self-write exemption) keeps a1 fresh.
        _write_via_view(view, "submission/solve.py", b"VALUE = 999\n")
        _write_via_view(view, "submission/solve.py", b"VALUE = 2\n")
        vid_v3 = int(view.node("submission/solve.py")["id"])
        assert vid_v3 != vid_v2

        rep_same = eng.analyze()
        assert rep_same.is_fresh
        assert rep_same.stale_artifacts == ()
        assert rep_same.stale_tests == ()

        # Part B: Transitive self-write exemption (Site 3, L2371) + exact producer binding (L1982).
        # Create `results/mid.npz@v1`, then test activity `a2` reads `results/mid.npz@v1` and rewrites
        # it in-place to `@v2` (`mid-v2`) with a passing test.
        _write_via_view(view, "results/mid.npz", b"PK\x03\x04\x00mid-v1")
        s2 = rec.begin_activity("pytest --rewrite-mid tests/test_s.py", ".")
        _write_via_view(view, "results/mid.npz", b"PK\x03\x04\x00mid-v2")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("results/mid.npz", "tests/test_s.py"),
                write_paths=("results/mid.npz",),
                exit_code=0,
            ),
        )
        store.record_activity_test_cases(
            s2.act_id,
            TestParseResult(
                act_id=s2.act_id,
                framework="pytest",
                cases=(
                    TestCaseOutcome(
                        nodeid="tests/test_s.py::test_trans_self",
                        status=TestCaseStatus.PASS,
                        file_path="tests/test_s.py",
                    ),
                ),
            ),
        )
        mid_vid_v2 = int(view.node("results/mid.npz")["id"])

        # Another activity `a3` reads `config.toml@v1` and writes `results/mid.npz@v4` with IDENTICAL
        # bytes & mode as `@v2` (after an intermediate bump so a new version_id is minted).
        # Then `config.toml` changes, making `results/mid.npz@v4` stale under `a3`.
        _write_via_view(view, "results/mid.npz", b"PK\x03\x04\x00mid-tmp")
        s3 = rec.begin_activity("python3 rebuild_mid.py", ".")
        _write_via_view(view, "results/mid.npz", b"PK\x03\x04\x00mid-v2")
        rec.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("config.toml",),
                write_paths=("results/mid.npz",),
                exit_code=0,
            ),
        )
        mid_vid_v3 = int(view.node("results/mid.npz")["id"])
        assert mid_vid_v3 != mid_vid_v2

        _write_via_view(view, "config.toml", b"dt = 0.02\n")
        rep_trans = eng.analyze()
        # Producer binding at L1982 MUST remain exact version_id match (`a3` owns v3, not `a2` which wrote v2).
        assert [a.artifact_path for a in rep_trans.stale_artifacts] == ["results/mid.npz"]
        assert rep_trans.stale_artifacts[0].producer_act_id == s3.act_id
        # `a2` wrote content-equivalent `results/mid.npz@v2`, so transitive self-write exemption at L2371
        # exempts `test_trans_self` from inheriting `results/mid.npz`'s staleness.
        assert [t.nodeid for t in rep_trans.stale_tests] == []

        # Changing submission/solve.py to genuinely different content STILL invalidates a1.
        _write_via_view(view, "submission/solve.py", b"VALUE = 3\n")
        rep_diff = eng.analyze()
        assert "results/walk.npz" in [a.artifact_path for a in rep_diff.stale_artifacts]
        assert "tests/test_s.py::test_inplace" in [t.nodeid for t in rep_diff.stale_tests]


def test_identical_content_chmod_exec_bit_change_still_reports_stale(tmp_path: Path) -> None:
    """Identical sha256 with chmod +x executable-bit change STILL reports stale; non-exec mode change does not."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        node_v1 = view.node("tools/run.sh")
        vid_v1 = int(node_v1["id"])
        sha_v1 = node_v1["sha256"]
        assert (int(node_v1["mode"]) & 0o111) == 0

        s1 = rec.begin_activity("sh tools/run.sh && build", ".")
        _write_via_view(view, "results/out.npz", b"PK\x03\x04\x00out-v1")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("tools/run.sh", "tests/test_s.py"),
                write_paths=("results/out.npz",),
                exit_code=0,
            ),
        )
        store.record_activity_test_cases(
            s1.act_id,
            TestParseResult(
                act_id=s1.act_id,
                framework="pytest",
                cases=(
                    TestCaseOutcome(
                        nodeid="tests/test_s.py::test_exec",
                        status=TestCaseStatus.PASS,
                        file_path="tests/test_s.py",
                    ),
                ),
            ),
        )
        assert eng.analyze().is_fresh

        # Non-exec permission change (0o644 -> 0o640): same sha256, same S_IFMT, same (mode & 0o111) == 0 -> fresh.
        view.metadata("tools/run.sh", pid=100, permissions=0o640)
        node_v2 = view.node("tools/run.sh")
        assert int(node_v2["id"]) != vid_v1
        assert node_v2["sha256"] == sha_v1
        assert eng.analyze().is_fresh

        # chmod +x (0o755) with identical content sha256 -> MUST STILL report stale!
        view.metadata("tools/run.sh", pid=100, permissions=0o755)
        node_v3 = view.node("tools/run.sh")
        assert int(node_v3["id"]) != vid_v1
        assert node_v3["sha256"] == sha_v1
        assert (int(node_v3["mode"]) & 0o111) == 0o111

        rep_exec = eng.analyze()
        assert [a.artifact_path for a in rep_exec.stale_artifacts] == ["results/out.npz"]
        assert [t.nodeid for t in rep_exec.stale_tests] == ["tests/test_s.py::test_exec"]

        # chmod u+x only (0o744) also differs in exec bits from 0o644 -> MUST STILL report stale!
        view.metadata("tools/run.sh", pid=100, permissions=0o744)
        rep_ux = eng.analyze()
        assert [a.artifact_path for a in rep_ux.stale_artifacts] == ["results/out.npz"]
        assert [t.nodeid for t in rep_ux.stale_tests] == ["tests/test_s.py::test_exec"]

        # File-type change (S_IFMT mismatch) with identical sha256 & exec bits is NOT equivalent.
        reg_node = LiveFileNode(
            path="tools/run.sh",
            version_id=999_999,
            version=99,
            tier=Tier.SOURCE,
            mode=stat.S_IFLNK | 0o644,
            sha256=sha_v1,
        )
        assert eng._is_content_and_exec_equivalent(reg_node, vid_v1, {}) is False


def test_in_flight_overlay_missing_version_id_uses_fallback_lookup(tmp_path: Path) -> None:
    """In-flight overlay version_id absent from initial graph state triggers `_version_meta_for_id` fallback."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        view = View(store, "w1")
        v2 = View(store, "w2")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # No completed activities exist in SQLite at all, so `submission/solve.py@v1` is NOT loaded
        # by any of the 5 completed-activity JOIN queries in `_load_graph_state()`.
        node_v1 = view.node("submission/solve.py")
        vid_v1 = int(node_v1["id"])
        sha_v1 = node_v1["sha256"]
        mode_v1 = int(node_v1["mode"])

        scope = rec.begin_activity("pytest tests/test_s.py && pf sync && pf check", ".")
        base_ns = scope.started_ns + 100
        trace_path = tmp_path / "inflight.jsonl"
        stdio_path = tmp_path / "inflight.stdio"
        _write_trace_frames(
            trace_path,
            [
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
                    "extra": {"unit_seq": 1, "argv": ["python3", "-m", "pytest", "-v", "tests/test_s.py"]},
                },
                {
                    "v": PF_TRACE_SCHEMA_VERSION,
                    "kind": "open",
                    "ts_ns": base_ns + 20,
                    "pid": 401,
                    "ppid": 400,
                    "tgid": 401,
                    "path": "/ws/submission/solve.py",
                    "mode": "r",
                },
                {
                    "v": PF_TRACE_SCHEMA_VERSION,
                    "kind": "open",
                    "ts_ns": base_ns + 25,
                    "pid": 401,
                    "ppid": 400,
                    "tgid": 401,
                    "path": "/ws/tests/test_s.py",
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
            ],
        )
        stdio_path.write_bytes(
            PF_STDIO_MAGIC + _pack_stdio_frame(1, 1, 10, 99, base_ns + 35, b"tests/test_s.py::test_ok PASSED\n")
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

        # Peer w2 publishes an edit and then publishes a revert back to identical bytes & mode;
        # w1 runs mid-command `sync()` AFTER the test unit exited, moving w1's live file to
        # a new `version_id` (`vid_v2 != vid_v1`) with identical sha256 & exec bits.
        _write_via_view(v2, "submission/solve.py", b"VALUE = 999\n")
        assert publish(store, "w2", "peer temporary edit", boundary=v2).state == "published"
        _write_via_view(v2, "submission/solve.py", b"VALUE = 1\n")
        assert publish(store, "w2", "peer revert to same content", boundary=v2).state == "published"
        assert sync(store, "w1", boundary=view).state == "synced"

        live_after_sync = {str(r["path"]): r for r in store.snapshot("w1")}["submission/solve.py"]
        vid_v2 = int(live_after_sync["version_id"])
        assert vid_v2 != vid_v1
        assert live_after_sync["sha256"] == sha_v1
        assert (int(live_after_sync["mode"]) & 0o111) == (mode_v1 & 0o111)

        # Confirm `vid_v1` is genuinely absent from the initial `version_meta` built by `_load_graph_state()`.
        *_, initial_version_meta = eng._load_graph_state(active_trace=entry, attempt_id=scope.act_id)
        assert vid_v1 not in initial_version_meta

        # Spy on `_version_meta_for_id` to prove fallback DB lookup runs and caches `(sha_v1, mode_v1)`.
        lookup_events: list[tuple[int, bool, tuple[str | None, int]]] = []
        orig_lookup = eng._version_meta_for_id

        def _spy_lookup(vid: int, version_meta: dict[int, tuple[str | None, int]]) -> tuple[str | None, int]:
            was_cached = vid in version_meta
            res = orig_lookup(vid, version_meta)
            lookup_events.append((vid, was_cached, res))
            return res

        eng._version_meta_for_id = _spy_lookup  # type: ignore[method-assign]
        rep_same = eng.analyze(active_trace=entry, attempt_id=scope.act_id)
        assert rep_same.is_fresh
        assert rep_same.stale_tests == ()
        assert (vid_v1, False, (sha_v1, mode_v1)) in lookup_events

        # Now peer w2 does `chmod +x` (0o755) on `submission/solve.py` (same sha256, different exec bits)
        # and w1 syncs -> fallback lookup sees `mode_v1` lacks exec bits and reports the overlaid test STALE.
        lookup_events.clear()
        v2.metadata("submission/solve.py", pid=100, permissions=0o755)
        assert publish(store, "w2", "chmod +x", boundary=v2).state == "published"
        assert sync(store, "w1", boundary=view).state == "synced"
        rep_exec = eng.analyze(active_trace=entry, attempt_id=scope.act_id)
        assert [t.nodeid for t in rep_exec.stale_tests] == ["tests/test_s.py::test_ok"]
        assert (vid_v1, False, (sha_v1, mode_v1)) in lookup_events

        # Verify direct caching behavior and unknown version_id safety on `_version_meta_for_id`.
        cache: dict[int, tuple[str | None, int]] = {}
        assert orig_lookup(vid_v1, cache) == (sha_v1, mode_v1)
        assert cache[vid_v1] == (sha_v1, mode_v1)
        assert orig_lookup(999_999_999, cache) == (None, 0)
        assert cache[999_999_999] == (None, 0)
        dummy_live = LiveFileNode(
            path="submission/solve.py",
            version_id=vid_v2,
            version=2,
            tier=Tier.SOURCE,
            mode=mode_v1,
            sha256=sha_v1,
        )
        assert eng._is_content_and_exec_equivalent(dummy_live, 999_999_999, cache) is False
