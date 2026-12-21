"""Regression tests for R6 compound-command mid-flight lineage & staleness (TB4-R1-4.2-PF-002 P2).

Covers:
1. Byte-identical artifact regeneration inside a compound command (`python solve.py && pf publish && pf status`),
   both via direct `O_WRONLY | O_TRUNC` overwrite and via atomic `.tmp -> rename` replacement:
   - Zero false `STALE ARTIFACTS` at `pf publish` tail and `pf status` / `pf check` / `pf impact`.
   - Zero spurious version bumps or draft changes on byte-identical files.
   - Old pure producer command is superseded in `STALE COMMANDS`.
   - Complete lossless lineage persisted when `finish_activity()` runs at command exit.
2. Content-changed artifact regeneration inside `python solve.py && pf status` (without `pf publish`):
   - `status` / `check` / `impact` flush buffered CPR writes before querying drafts & staleness.
   - `prior_flushes` merge cleanly on `finish_activity()`.
3. Untouched genuinely stale artifacts remain accurately reported as stale.
4. Ordering sensitivity inside a single compound command:
   - Artifact written FIRST, then upstream source edited LATER -> MUST report stale (both
     byte-identical and content-changed, single-flush and double-flush, and post-exit).
   - Upstream source edited FIRST, then artifact rebuilt LATER -> MUST be fresh.
5. Metadata-only operations (`touch` / `chmod`) do NOT clear staleness.
6. Multi-worker peer publications:
   - Peer update pulled via `pf sync` / `pf publish` AFTER rebuild -> MUST report stale.
   - Pre-synced or `pf sync && rebuild` -> MUST be fresh.
   - `--ours` Tier-2 conflict resolution on freshly rebuilt artifact -> MUST be fresh.
7. Transitive chains (`src -> mid -> final`):
   - Rebuilding `final` without rebuilding stale `mid` preserves transitive staleness on `final`.
   - Rebuilding `mid && final` clears both; rebuilding `final && mid` (wrong order) keeps `final` stale.
8. Post-rebuild deletion (`rm`) or `pf discard` of upstream input marks artifact stale.
9. Real `libfuse3` `MountedSession` + `ControlSockBoundary` end-to-end verification.
"""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path

import pytest

from pf_core.activity import get_activity
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import AccessMode, TraceEventFrame, TraceEventKind
from pf_core.mount import MountedSession
from pf_core.observer import CommandObservation, RenameRecord, summarize_trace
from pf_core.publication import publish
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View

pytestmark = pytest.mark.real_stack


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
    store = Store.initialize(db_path, seed, origin="test:r6-compound-lineage")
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


def _atomic_replace_via_view(view: View, relpath: str, payload: bytes) -> None:
    tmp_rel = f"{relpath}.tmp"
    _write_via_view(view, tmp_rel, payload)
    view.rename(tmp_rel, relpath, pid=os.getpid())


def test_compound_byte_identical_rebuild_publish_and_status_no_false_stale(tmp_path: Path) -> None:
    """Replay TB4-R1-4.2-PF-002 w2 r#244/r#266: byte-identical rebuild + `&& pf publish && pf status`."""
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": "SOLVE = 1\n",
            "results/.keep": "",
        },
    )
    walk_bytes = b"PK\x03\x04\x00" + b"WALK-PAYLOAD" * 8
    jump_bytes = b"PK\x03\x04\x00" + b"JUMP-PAYLOAD" * 8
    run_bytes = b"PK\x03\x04\x00" + b"RUN-PAYLOAD" * 8

    try:
        store.dispatch("w2", worker_id="w2")
        view = View(store, "w2")
        runner = ValidationRunner(store, "w2", tmp_path / "ws", boundary=view)
        cli = PFCliDispatcher(runner)

        # a1: initial generation of 3 Tier-2 .npz artifacts from submission/solve.py@v1.
        s1 = runner.recorder.begin_activity("python submission/solve.py --output /app/results", ".")
        _write_via_view(view, "results/walk.npz", walk_bytes)
        _write_via_view(view, "results/jump.npz", jump_bytes)
        _write_via_view(view, "results/run.npz", run_bytes)
        runner.recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/walk.npz", "results/jump.npz", "results/run.npz"),
                exit_code=0,
            ),
        )
        assert runner.status().is_fresh

        # Publish initial artifacts so w2 starts clean, then edit submission/solve.py -> @v2.
        assert publish(store, "w2", "initial artifacts", boundary=view).state == "published"
        _write_via_view(view, "submission/solve.py", "SOLVE = 2  # refactor\n")

        # Sanity check: before rebuilding, all 3 artifacts are genuinely stale.
        before = runner.status()
        assert {a.artifact_path for a in before.staleness.stale_artifacts} == {
            "results/walk.npz",
            "results/jump.npz",
            "results/run.npz",
        }

        # a2: compound bash command regenerates all 3 artifacts with IDENTICAL bytes
        # (mixing O_TRUNC overwrite and .tmp -> rename), then runs `pf publish` & `pf status`.
        cmd2 = (
            "python submission/solve.py --output /app/results "
            "&& pf publish --ours -m 'refactor solve.py' && pf status"
        )
        s2 = runner.recorder.begin_activity(cmd2, ".")
        _write_via_view(view, "results/walk.npz", walk_bytes)
        _atomic_replace_via_view(view, "results/jump.npz", jump_bytes)
        _write_via_view(view, "results/run.npz", run_bytes)

        # Mid-command `pf publish`: must publish solve.py@v2 with 0 spurious version bumps on .npz
        # and report ZERO stale artifacts at its tail!
        pub_resp = cli.dispatch(["publish", "--ours", "-m", "refactor solve.py", "--json"])
        assert pub_resp.exit_code == 0
        pub_data = json.loads(pub_resp.stdout)
        assert pub_data["state"] == "published"
        assert [c["path"] for c in pub_data["changes"]] == ["submission/solve.py"]
        assert pub_data["stale_artifacts"] == []

        # Also check text output of `pf status`, `pf check`, and `pf impact` while a2 is STILL open!
        st_resp = cli.dispatch(["status"])
        assert st_resp.exit_code == 0
        assert "STALE ARTIFACTS: none" in st_resp.stdout
        assert "STALE COMMANDS" not in st_resp.stdout

        chk = runner.check()
        assert chk.is_fresh

        imp = runner.impact(["submission/solve.py"])
        assert imp.stale_artifacts == ()
        assert {a.artifact_path for a in imp.fresh_artifacts} == {
            "results/walk.npz",
            "results/jump.npz",
            "results/run.npz",
        }

        # Confirm zero spurious version bumps occurred on the 3 byte-identical .npz files.
        for p in ("results/walk.npz", "results/jump.npz", "results/run.npz"):
            assert len(store.versions_for_path(p)) == 1

        # Outer bash command exits -> finish_activity() persists full reads/writes cleanly.
        rec2 = runner.recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/walk.npz", "results/jump.npz.tmp", "results/run.npz"),
                renamed_paths=(RenameRecord(src="results/jump.npz.tmp", dst="results/jump.npz"),),
                exit_code=0,
            ),
        )
        assert rec2.read_handles == ("submission/solve.py@v2",)
        assert set(rec2.write_handles) == {
            "results/walk.npz@v1",
            "results/jump.npz@v1",
            "results/run.npz@v1",
        }
        assert rec2.freeze_result is not None
        assert set(rec2.freeze_result["rewritten_versions"]) == {
            "results/walk.npz",
            "results/jump.npz",
            "results/run.npz",
        }

        loaded = get_activity(store, rec2.act_id)
        assert loaded is not None
        assert set(loaded.write_handles) == {
            "results/walk.npz@v1",
            "results/jump.npz@v1",
            "results/run.npz@v1",
        }
        assert runner.status().is_fresh
    finally:
        store.close()


def test_compound_content_changed_rebuild_status_without_publish(tmp_path: Path) -> None:
    """Verify `python solve.py && pf status` (no `pf publish`) flushes CPR writes and reports fresh."""
    store, _ = _make_store(tmp_path, {"submission/solve.py": "V = 1\n", "results/.keep": ""})
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        runner = ValidationRunner(store, "w1", tmp_path / "ws", boundary=view)
        cli = PFCliDispatcher(runner)

        s1 = runner.recorder.begin_activity("python submission/solve.py", ".")
        _write_via_view(view, "results/out.npz", b"PK\x03\x04\x00OUT-V1")
        runner.recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/out.npz",),
                exit_code=0,
            ),
        )
        _write_via_view(view, "submission/solve.py", "V = 2\n")
        assert [a.artifact_path for a in runner.status().staleness.stale_artifacts] == ["results/out.npz"]

        # Compound command: rebuild with NEW bytes, then immediately run `pf status` (no `pf publish`).
        s2 = runner.recorder.begin_activity("python submission/solve.py && pf status", ".")
        _write_via_view(view, "results/out.npz", b"PK\x03\x04\x00OUT-V2-CHANGED")

        # Status sees pending bytes without materializing the draft.
        st_json = json.loads(cli.dispatch(["status", "--json"]).stdout)
        assert st_json["fresh"] is True
        assert st_json["stale_artifacts"] == []
        assert "stale_commands" not in st_json
        assert "submission/solve.py@~1" in {d["handle"] for d in st_json["drafts"]}
        assert any(d["path"] == "results/out.npz" and d["pending"] for d in st_json["drafts"])

        # Command finishes cleanly and merges prior_flushes.
        rec2 = runner.recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/out.npz",),
                exit_code=0,
            ),
        )
        assert rec2.write_handles == ("results/out.npz@~2",)
        assert rec2.freeze_result is not None
        assert rec2.freeze_result["modified_versions"] == {"results/out.npz": 2}
        assert runner.status().is_fresh
    finally:
        store.close()


def test_compound_untouched_stale_artifact_remains_stale(tmp_path: Path) -> None:
    """Rebuilding only one of two stale artifacts must keep the untouched artifact stale."""
    store, _ = _make_store(tmp_path, {"submission/solve.py": "V = 1\n", "results/.keep": ""})
    a_bytes = b"PK\x03\x04\x00ART-A"
    b_bytes = b"PK\x03\x04\x00ART-B"
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        runner = ValidationRunner(store, "w1", tmp_path / "ws", boundary=view)
        cli = PFCliDispatcher(runner)

        s1 = runner.recorder.begin_activity("python submission/solve.py", ".")
        _write_via_view(view, "results/a.npz", a_bytes)
        _write_via_view(view, "results/b.npz", b_bytes)
        runner.recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/a.npz", "results/b.npz"),
                exit_code=0,
            ),
        )

        _write_via_view(view, "submission/solve.py", "V = 2\n")

        # Rebuild ONLY results/a.npz (byte-identical) and run pf publish + pf status.
        s2 = runner.recorder.begin_activity("python submission/solve.py --only a && pf publish -m 'a' && pf status", ".")
        _write_via_view(view, "results/a.npz", a_bytes)

        pub_data = json.loads(cli.dispatch(["publish", "-m", "update solve", "--json"]).stdout)
        assert pub_data["state"] == "published"
        assert [a["artifact_path"] for a in pub_data["stale_artifacts"]] == ["results/b.npz"]

        st = runner.status()
        assert [a.artifact_path for a in st.staleness.stale_artifacts] == ["results/b.npz"]

        runner.recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/a.npz",),
                exit_code=0,
            ),
        )
        assert [a.artifact_path for a in runner.status().staleness.stale_artifacts] == ["results/b.npz"]
    finally:
        store.close()


@pytest.mark.parametrize("same_bytes", [True, False])
@pytest.mark.parametrize("mid_publish", [False, True])
def test_compound_write_artifact_then_edit_upstream_reports_stale(
    tmp_path: Path,
    same_bytes: bool,
    mid_publish: bool,
) -> None:
    """Writing an artifact FIRST and editing upstream source LATER in the same command MUST stay stale.

    Uses reversed alphabetical order (`a_solve.py` vs `z_out.npz`) to ensure chronological
    `write_ts_ns` ordering is used rather than alphabetical flush order in `end_command()`.
    """
    store, _ = _make_store(tmp_path, {"a_solve.py": "V = 1\n", "results/.keep": ""})
    v1_bytes = b"PK\x03\x04\x00Z-OUT-V1"
    v2_bytes = v1_bytes if same_bytes else b"PK\x03\x04\x00Z-OUT-V2-NEW"
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        runner = ValidationRunner(store, "w1", tmp_path / "ws", boundary=view)
        cli = PFCliDispatcher(runner)

        s1 = runner.recorder.begin_activity("python a_solve.py", ".")
        _write_via_view(view, "z_out.npz", v1_bytes)
        runner.recorder.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("a_solve.py",), write_paths=("z_out.npz",), exit_code=0),
        )
        _write_via_view(view, "a_solve.py", "V = 2\n")

        cmd = "python a_solve.py && echo 'V = 3' > a_solve.py && pf status"
        s2 = runner.recorder.begin_activity(cmd, ".")

        t_read = time.time_ns()
        _write_via_view(view, "z_out.npz", v2_bytes)
        t_art = time.time_ns()

        if mid_publish:
            pub_data = json.loads(cli.dispatch(["publish", "-m", "mid-pub", "--json"]).stdout)
            assert pub_data["stale_artifacts"] == []

        time.sleep(0.002)
        _write_via_view(view, "a_solve.py", "V = 3\n")
        t_src = time.time_ns()
        assert t_src > t_art

        # Mid-command `pf status` MUST report z_out.npz stale (a_solve.py changed from v2 -> v3 after z_out.npz).
        mid_st = runner.status()
        assert [a.artifact_path for a in mid_st.staleness.stale_artifacts] == ["z_out.npz"]
        assert "@~0" not in json.dumps(mid_st.to_dict())
        drifts = mid_st.staleness.stale_artifacts[0].direct_drifts
        assert len(drifts) == 1
        assert drifts[0].input_path == "a_solve.py"
        if mid_publish:
            assert drifts[0].built_from_version == 2
            assert drifts[0].built_from_is_draft is False
        else:
            assert drifts[0].built_from_version == 1
            assert drifts[0].built_from_is_draft is True
        assert drifts[0].to_dict()["pending"] and drifts[0].to_dict()["current_version"] is None
        assert drifts[0].is_draft is True

        # Post-exit: finish_activity with real wall-clock trace events MUST ALSO report z_out.npz stale!
        events = (
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=t_read, pid=10, ppid=1, path="/usr/bin/python", mode=AccessMode.EXEC),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=10, ppid=1, path="/app/a_solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_art, pid=10, ppid=1, path="/app/z_out.npz", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_src, pid=11, ppid=1, path="/app/a_solve.py", mode=AccessMode.TRUNCATE),
        )
        obs = summarize_trace(events, workspace_root="/app")
        runner.recorder.finish_activity(s2, observation=obs, events=events, workspace_root="/app")

        post_st = runner.status()
        assert [a.artifact_path for a in post_st.staleness.stale_artifacts] == ["z_out.npz"]
    finally:
        store.close()


@pytest.mark.parametrize("same_bytes", [True, False])
def test_compound_edit_upstream_then_rebuild_in_same_command_is_fresh(
    tmp_path: Path,
    same_bytes: bool,
) -> None:
    """Editing upstream source FIRST and rebuilding artifact LATER in the same command MUST be fresh."""
    store, _ = _make_store(tmp_path, {"a_solve.py": "V = 1\n"})
    v1_bytes = b"PK\x03\x04\x00Z-OUT-V1"
    v2_bytes = v1_bytes if same_bytes else b"PK\x03\x04\x00Z-OUT-V2"
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        runner = ValidationRunner(store, "w1", tmp_path / "ws", boundary=view)

        s1 = runner.recorder.begin_activity("python a_solve.py", ".")
        _write_via_view(view, "z_out.npz", v1_bytes)
        runner.recorder.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("a_solve.py",), write_paths=("z_out.npz",), exit_code=0),
        )

        # Single compound command: edit a_solve.py FIRST, THEN rebuild z_out.npz, THEN pf status!
        s2 = runner.recorder.begin_activity("echo 'V = 2' > a_solve.py && python a_solve.py && pf status", ".")
        _write_via_view(view, "a_solve.py", "V = 2\n")
        t_src = time.time_ns()
        time.sleep(0.002)
        t_read = time.time_ns()
        _write_via_view(view, "z_out.npz", v2_bytes)
        t_art = time.time_ns()
        assert t_art > t_src

        assert runner.status().is_fresh

        events = (
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_src, pid=10, ppid=1, path="/app/a_solve.py", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_read, pid=11, ppid=1, path="/app/a_solve.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_art, pid=11, ppid=1, path="/app/z_out.npz", mode=AccessMode.TRUNCATE),
        )
        obs = summarize_trace(events, workspace_root="/app")
        runner.recorder.finish_activity(s2, observation=obs, events=events, workspace_root="/app")
        assert runner.status().is_fresh
    finally:
        store.close()


def test_compound_touch_or_chmod_does_not_clear_stale_artifact(tmp_path: Path) -> None:
    """Metadata-only `touch` / `chmod` in a compound command must NOT masquerade as artifact regeneration."""
    store, _ = _make_store(tmp_path, {"submission/solve.py": "V = 1\n", "results/.keep": ""})
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        runner = ValidationRunner(store, "w1", tmp_path / "ws", boundary=view)

        s1 = runner.recorder.begin_activity("python submission/solve.py", ".")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00WALK")
        runner.recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/walk.npz",),
                exit_code=0,
            ),
        )
        _write_via_view(view, "submission/solve.py", "V = 2\n")

        s2 = runner.recorder.begin_activity("touch results/walk.npz && pf status", ".")
        view.metadata("results/walk.npz", pid=os.getpid(), mtime=time.time_ns() + 1_000_000)

        st = runner.status()
        assert [a.artifact_path for a in st.staleness.stale_artifacts] == ["results/walk.npz"]

        rec2 = runner.recorder.finish_activity(s2, observation=CommandObservation(exit_code=0))
        assert rec2.freeze_result is not None
        assert rec2.freeze_result["rewritten_versions"] == {}
        assert [a.artifact_path for a in runner.status().staleness.stale_artifacts] == ["results/walk.npz"]
    finally:
        store.close()


def test_compound_peer_update_pulled_after_rebuild_vs_pre_synced_and_ours(tmp_path: Path) -> None:
    """Peer update pulled AFTER rebuild MUST stay stale; pre-synced & `--ours` rebuild MUST be fresh."""
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": "V = 1\n",
            "notes.txt": "base\n",
            "results/.keep": "",
        },
    )
    walk_v1 = b"PK\x03\x04\x00WALK-V1"
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r2 = ValidationRunner(store, "w2", tmp_path / "ws2", boundary=v2)
        cli2 = PFCliDispatcher(r2)

        # w2 builds results/walk.npz from solve.py@v1 and publishes pub #2.
        s1 = r2.recorder.begin_activity("python submission/solve.py", ".")
        _write_via_view(v2, "results/walk.npz", walk_v1)
        r2.recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/walk.npz",),
                exit_code=0,
            ),
        )
        assert publish(store, "w2", "initial walk", boundary=v2).state == "published"

        # w1 updates submission/solve.py -> @v2 and publishes pub #3 (w2 is still at basis=2!).
        _write_via_view(v1, "submission/solve.py", "V = 2  # peer edit\n")
        assert publish(store, "w1", "peer solve update", boundary=v1).state == "published"

        # Case A: w2 (still at basis=2 with solve.py@v1) rebuilds walk.npz BEFORE syncing,
        # then runs `pf publish` (which pulls w1's solve.py@v2!). walk.npz MUST be STALE!
        s2 = r2.recorder.begin_activity("python submission/solve.py && pf publish -m 'notes' && pf status", ".")
        _write_via_view(v2, "results/walk.npz", walk_v1)
        _write_via_view(v2, "notes.txt", "w2 note\n")

        pub_a = json.loads(cli2.dispatch(["publish", "-m", "update notes", "--json"]).stdout)
        assert pub_a["state"] == "published"
        assert [a["artifact_path"] for a in pub_a["stale_artifacts"]] == ["results/walk.npz"]
        assert [a.artifact_path for a in r2.status().staleness.stale_artifacts] == ["results/walk.npz"]

        r2.recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/walk.npz", "notes.txt"),
                exit_code=0,
            ),
        )
        assert [a.artifact_path for a in r2.status().staleness.stale_artifacts] == ["results/walk.npz"]

        # Case B: Now w2 IS synced (basis=4, has solve.py@v2).
        # Meanwhile w1 publishes a competing results/walk.npz (pub #5) WITHOUT touching solve.py.
        # w2 rebuilds results/walk.npz (new bytes) and runs `pf publish --ours -m 'keep ours' && pf status`.
        _write_via_view(v1, "results/walk.npz", b"PK\x03\x04\x00WALK-PEER")
        assert publish(store, "w1", "peer walk", boundary=v1).state == "published"

        s3 = r2.recorder.begin_activity("python submission/solve.py && pf publish --ours -m 'ours' && pf status", ".")
        _write_via_view(v2, "results/walk.npz", b"PK\x03\x04\x00WALK-W2-NEW")

        pub_b = json.loads(cli2.dispatch(["publish", "--ours", "-m", "keep w2 walk", "--json"]).stdout)
        assert pub_b["state"] == "published"
        assert pub_b["stale_artifacts"] == []
        # Walk artifact itself is fresh; s2 remains a stale command because it also wrote Tier-1 `notes.txt`.
        assert r2.status().staleness.stale_artifacts == ()

        r2.recorder.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/walk.npz",),
                exit_code=0,
            ),
        )
        assert r2.status().staleness.stale_artifacts == ()
    finally:
        store.close()


def test_compound_transitive_staleness_preserved_and_cleared_in_order(tmp_path: Path) -> None:
    """Verify transitive chain `solve.py -> mid.npz -> final.npz` under partial, ordered, and misordered rebuilds."""
    store, _ = _make_store(tmp_path, {"submission/solve.py": "V = 1\n", "results/.keep": ""})
    mid_v1 = b"PK\x03\x04\x00MID-V1"
    final_v1 = b"PK\x03\x04\x00FINAL-V1"
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        runner = ValidationRunner(store, "w1", tmp_path / "ws", boundary=view)

        s1 = runner.recorder.begin_activity("python build_mid.py", ".")
        _write_via_view(view, "results/mid.npz", mid_v1)
        runner.recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/mid.npz",),
                exit_code=0,
            ),
        )
        s2 = runner.recorder.begin_activity("python build_final.py", ".")
        _write_via_view(view, "results/final.npz", final_v1)
        runner.recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("results/mid.npz",),
                write_paths=("results/final.npz",),
                exit_code=0,
            ),
        )
        assert runner.status().is_fresh

        _write_via_view(view, "submission/solve.py", "V = 2\n")

        # Subcase A: Rebuild ONLY final.npz while mid.npz is still stale -> BOTH stay stale!
        s3 = runner.recorder.begin_activity("python build_final.py && pf status", ".")
        _write_via_view(view, "results/final.npz", final_v1)
        st_a = runner.status()
        by_art_a = {a.artifact_path: a for a in st_a.staleness.stale_artifacts}
        assert set(by_art_a) == {"results/mid.npz", "results/final.npz"}
        assert by_art_a["results/final.npz"].is_transitive
        assert by_art_a["results/final.npz"].transitive_via == ("results/mid.npz",)
        runner.recorder.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("results/mid.npz",),
                write_paths=("results/final.npz",),
                exit_code=0,
            ),
        )

        # Subcase B: Wrong order in one compound command: build final.npz FIRST, THEN mid.npz (new bytes)!
        s4 = runner.recorder.begin_activity("python build_final.py && python build_mid.py && pf status", ".")
        _write_via_view(view, "results/final.npz", final_v1)
        time.sleep(0.002)
        _write_via_view(view, "results/mid.npz", b"PK\x03\x04\x00MID-V2")
        st_b = runner.status()
        assert [a.artifact_path for a in st_b.staleness.stale_artifacts] == ["results/final.npz"]
        runner.recorder.finish_activity(
            s4,
            observation=CommandObservation(
                read_paths=("submission/solve.py", "results/mid.npz"),
                write_paths=("results/final.npz", "results/mid.npz"),
                exit_code=0,
            ),
        )

        # Subcase C: Correct order in one compound command: build mid.npz THEN final.npz!
        _write_via_view(view, "submission/solve.py", "V = 3\n")
        s5 = runner.recorder.begin_activity("python build_mid.py && python build_final.py && pf status", ".")
        _write_via_view(view, "results/mid.npz", b"PK\x03\x04\x00MID-V3")
        time.sleep(0.002)
        _write_via_view(view, "results/final.npz", b"PK\x03\x04\x00FINAL-V2")
        assert runner.status().staleness.stale_artifacts == ()
        runner.recorder.finish_activity(
            s5,
            observation=CommandObservation(
                read_paths=("submission/solve.py", "results/mid.npz"),
                write_paths=("results/mid.npz", "results/final.npz"),
                exit_code=0,
            ),
        )
        assert runner.status().staleness.stale_artifacts == ()
    finally:
        store.close()


def test_compound_upstream_deleted_or_discarded_after_rebuild_reports_stale(tmp_path: Path) -> None:
    """Deleting or discarding an upstream input AFTER rebuilding in the same command MUST report stale."""
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": "V = 1\n",
            "config.toml": "dt = 0.01\n",
            "results/.keep": "",
        },
    )
    out_bytes = b"PK\x03\x04\x00OUT"
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        runner = ValidationRunner(store, "w1", tmp_path / "ws", boundary=view)
        cli = PFCliDispatcher(runner)

        s1 = runner.recorder.begin_activity("python submission/solve.py", ".")
        _write_via_view(view, "results/out.npz", out_bytes)
        runner.recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py", "config.toml"),
                write_paths=("results/out.npz",),
                exit_code=0,
            ),
        )
        assert publish(store, "w1", "seed out", boundary=view).state == "published"

        # Subcase A: rebuild from draft solve.py@v2, then `pf discard submission/solve.py` back to v1!
        _write_via_view(view, "submission/solve.py", "V = 2\n")
        s2 = runner.recorder.begin_activity(
            "python submission/solve.py && pf discard submission/solve.py && pf status", "."
        )
        _write_via_view(view, "results/out.npz", out_bytes)
        time.sleep(0.002)
        disc_resp = cli.dispatch(["discard", "submission/solve.py", "-m", "bad idea"])
        assert disc_resp.exit_code == 0

        st_disc = runner.status()
        assert [a.artifact_path for a in st_disc.staleness.stale_artifacts] == ["results/out.npz"]
        assert st_disc.staleness.stale_artifacts[0].direct_drifts[0].format_short() == (
            "from submission/solve.py@~1, now @v1"
        )
        runner.recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/solve.py", "config.toml"),
                write_paths=("results/out.npz",),
                exit_code=0,
            ),
        )

        # Subcase B: rebuild out.npz, then delete config.toml in the same command!
        s3 = runner.recorder.begin_activity("python submission/solve.py && rm config.toml && pf status", ".")
        _write_via_view(view, "results/out.npz", out_bytes)
        time.sleep(0.002)
        view.unlink("config.toml", pid=os.getpid())

        st_del = runner.status()
        assert [a.artifact_path for a in st_del.staleness.stale_artifacts] == ["results/out.npz"]
        assert st_del.staleness.stale_artifacts[0].direct_drifts[0].deleted is True
        assert st_del.staleness.stale_artifacts[0].direct_drifts[0].input_path == "config.toml"
        runner.recorder.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("submission/solve.py", "config.toml"),
                write_paths=("results/out.npz",),
                unlinked_paths=("config.toml",),
                exit_code=0,
            ),
        )
    finally:
        store.close()


def test_real_fuse_mounted_compound_command_publish_and_status(tmp_path: Path) -> None:
    """End-to-end verification on a real libfuse3 `MountedSession` + `ControlSockBoundary`."""
    store, db_path = _make_store(
        tmp_path,
        {
            "submission/solve.py": "SOLVE = 1\n",
            "results/.keep": "",
        },
    )
    store.dispatch("w1", worker_id="w1")
    store.close()

    mp = tmp_path / "mnt"
    mp.mkdir()
    ctl_sock = tmp_path / "mount-ctl.sock"
    walk_bytes = b"PK\x03\x04\x00FUSE-WALK-PAYLOAD"

    with MountedSession(db_path, "w1", mp, control_sock=ctl_sock, allow_other=False), Store(db_path) as store2:
        runner = ValidationRunner(store2, "w1", mp, boundary=ctl_sock)
        cli = PFCliDispatcher(runner)

        # a1: produce results/walk.npz over real FUSE mount.
        s1 = runner.recorder.begin_activity("python submission/solve.py", ".")
        (mp / "results" / "walk.npz").write_bytes(walk_bytes)
        runner.recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/walk.npz",),
                exit_code=0,
            ),
        )
        assert runner.status().is_fresh

        # Edit source over real FUSE mount -> walk.npz becomes stale.
        (mp / "submission" / "solve.py").write_text("SOLVE = 2\n", encoding="utf-8")
        assert [a.artifact_path for a in runner.status().staleness.stale_artifacts] == ["results/walk.npz"]

        # a2: compound command rewrites walk.npz byte-identically over real FUSE mount,
        # then invokes `pf publish` & `pf status` BEFORE `finish_activity()`.
        s2 = runner.recorder.begin_activity(
            "python submission/solve.py && pf publish -m 'fuse compound' && pf status", "."
        )
        (mp / "results" / "walk.npz").write_bytes(walk_bytes)

        pub_data = json.loads(cli.dispatch(["publish", "-m", "fuse compound", "--json"]).stdout)
        assert pub_data["state"] == "published"
        assert pub_data["stale_artifacts"] == []

        st_resp = cli.dispatch(["status"])
        assert st_resp.exit_code == 0
        assert "STALE ARTIFACTS: none" in st_resp.stdout
        assert "STALE COMMANDS" not in st_resp.stdout

        # Finish activity -> full lineage persisted and still fresh.
        rec2 = runner.recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("results/walk.npz",),
                exit_code=0,
            ),
        )
        assert rec2.write_handles == ("results/walk.npz@v1",)
        assert StalenessEngine(store2, "w1").analyze().is_fresh
