"""Regression tests for R8 Bug 2: deleting unpublished local drafts must not leave ghost `[deleted]` rows.

Covers:
1. CPR command windows: create unpublished local files/dirs/Tier-2 artifacts in cmd 1,
   delete them in cmd 2 (or `rm -rf && pf status` mid-command flush) -> zero residual
   `changes` rows, `pf status` shows `drafts == 0`, `pf publish` publishes nothing
   (`no_changes`), CAS GC reclaims deleted Tier 2 objects, and `in_flight_peers` / `pf diff` /
   `pf discard` stay clean while `versions`/`events` retain audit history.
2. Non-CPR direct operations: `create` + `unlink`, `mkdir` + `rmdir`, symlinks,
   recreate-after-delete, and detached open-handle unlink.
3. Renames (both CPR and non-CPR):
   - `rename(local_a, local_b)` and directory-tree `rename(local_dir_a, local_dir_b)`:
     source leaves no ghost `[deleted]` draft; destination is tracked as a new draft.
   - `rename(trunk_a, local_b)`: trunk source retains deletion change and `pf publish`
     deletes `trunk_a` and adds `local_b` on trunk.
   - `rename(local_a, scratch_path)`: demoting unpublished file to Tier 3 scratch leaves
     no ghost `[deleted]` draft.
4. Trunk deletions (both CPR and non-CPR):
   - Deleting an unmodified or locally edited trunk file (Tier 1 or Tier 2) or trunk dir
     retains the deletion in `changes`, shows up in `pf status`, and `pf publish` deletes
     it on trunk (and peers see the deletion after `pf sync`).
5. Trunk-previously-deleted path:
   - Path existed at pub #1, deleted on trunk at pub #2 (`<= basis`), recreated locally,
     then deleted locally (both CPR and non-CPR) -> net state matches trunk (`absent`),
     no ghost draft left in `changes`.
6. Multi-session `pf sync`, partial publish skew, and `delete/modify` conflict interaction.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from pf_core.cli import PFCliDispatcher
from pf_core.dead_ends import discard
from pf_core.publication import publish, sync
from pf_core.queries import FileQueries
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
    store = Store.initialize(db_path, seed, origin="test:r8-deleted-drafts")
    return store, db_path


def _write_file(view: View, relpath: str, payload: bytes | str) -> None:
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
        fh = view.create(relpath, stat.S_IFREG | 0o644, pid)
    else:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
    view.write(fh, raw, 0, pid)
    view.flush(fh, pid)
    view.release(fh, pid)


def _status_json(store: Store, session: str, view: View) -> dict:
    cli = PFCliDispatcher(ValidationRunner(store, session, store.state_dir, boundary=view))
    resp = cli.dispatch(["status", "--json"])
    assert resp.exit_code == 0, resp.stderr
    return json.loads(resp.stdout)


def _status_text(store: Store, session: str, view: View) -> str:
    cli = PFCliDispatcher(ValidationRunner(store, session, store.state_dir, boundary=view))
    resp = cli.dispatch(["status"])
    assert resp.exit_code == 0, resp.stderr
    return resp.stdout


# ---------------------------------------------------------------------------
# 1. CPR command windows: cross-command create + delete (TB4-R1-4.2-PF-004 w2 r#256)
# ---------------------------------------------------------------------------


def test_cpr_delete_unpublished_local_dirs_and_artifacts_leaves_no_ghost_drafts(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "tools/helper.py": "def ok():\n    return 1\n",
            "results/walk.npz": b"PK\x03\x04\x00trunk-walk",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v2 = View(store, "w2", auto_gc=True)

        # Command 1: create nested temp directories, Tier 1 script, and Tier 2 `.npz` artifacts.
        cid1 = v2.begin_command("cmd-create-temps")
        _write_file(v2, "tools/_dt5/jump.npz", b"PK\x03\x04\x00temp-jump-artifact")
        _write_file(v2, "tools/_out_int/walk.npz", b"PK\x03\x04\x00temp-walk-artifact")
        _write_file(v2, "tools/_rep/notes.txt", "temporary experiment notes\n")
        res1 = v2.end_command(cid1)
        assert "tools/_dt5/jump.npz" in res1.created_versions
        assert "tools/_out_int/walk.npz" in res1.created_versions
        assert "tools/_rep/notes.txt" in res1.created_versions

        jump_sha = store.versions_for_path("tools/_dt5/jump.npz")[-1]["sha256"]
        assert jump_sha is not None and store.cas.contains(jump_sha)
        assert len(store.drafts("w2")) == 6  # 3 dirs + 3 files

        # Command 2: remove all temporary files and directories (`rm -rf tools/_dt5 tools/_out_int tools/_rep`).
        cid2 = v2.begin_command("cmd-rm-temps")
        pid = os.getpid()
        v2.unlink("tools/_dt5/jump.npz", pid)
        v2.unlink("tools/_dt5", pid, directory=True)
        v2.unlink("tools/_out_int/walk.npz", pid)
        v2.unlink("tools/_out_int", pid, directory=True)
        v2.unlink("tools/_rep/notes.txt", pid)
        v2.unlink("tools/_rep", pid, directory=True)
        res2 = v2.end_command(cid2)

        # Audit trail in versions/events and CommandFreezeResult stays intact.
        assert res2.deleted_versions["tools/_dt5/jump.npz"] == 2
        assert res2.deleted_versions["tools/_rep/notes.txt"] == 2
        assert store.versions_for_path("tools/_dt5/jump.npz")[-1]["mode"] == 0

        # Core fix: `changes` has zero residual rows!
        assert store.drafts("w2") == []
        assert store.db.execute("SELECT COUNT(*) FROM changes WHERE session='w2'").fetchone()[0] == 0

        # Tier 2 CAS blob for deleted unpublished artifact was garbage-collected.
        assert not store.cas.contains(jump_sha)

        # `pf status` (JSON & text) reports 0 drafts and no `[deleted]` ghosts.
        st_json = _status_json(store, "w2", v2)
        assert st_json["drafts"] == []
        st_text = _status_text(store, "w2", v2)
        assert "tools/_dt5" not in st_text
        assert "deleted" not in st_text

        # Peer sees no phantom in-flight "deleting" notices for w2's removed temp files.
        q1 = FileQueries(store, "w1")
        assert q1.in_flight_peers(include_artifacts=True) == []

        # `pf diff` and `pf discard` see clean workspace.
        q2 = FileQueries(store, "w2")
        assert q2.diff_drafts()["changes"] == []
        assert discard(store, "w2").discarded is False

        # Full `pf publish` sees no changes and writes nothing to trunk `history`.
        pub_res = publish(store, "w2", "Attempt publish after cleanup", boundary=v2)
        assert pub_res.state == "no_changes"
        assert store.history("tools/_dt5/jump.npz") == []
        assert store.history("tools/_rep/notes.txt") == []

        v2.destroy()
    finally:
        store.close()


def test_cpr_mid_command_status_projects_unpublished_deletions_without_freezing(tmp_path: Path) -> None:
    """`rm -rf tmpdir && pf status` inside one CPR window flushes cleanly with 0 drafts."""
    store, _ = _make_store(tmp_path, {"app.py": "X = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")

        cid1 = v1.begin_command("c1")
        _write_file(v1, "scratch_dir/tmp.npz", b"PK\x03\x04\x00tmp")
        v1.end_command(cid1)
        assert len(store.drafts("w1")) == 2

        cid2 = v1.begin_command("c2-rm-and-status")
        pid = os.getpid()
        v1.unlink("scratch_dir/tmp.npz", pid)
        v1.unlink("scratch_dir", pid, directory=True)
        # Status projects pending deletions without committing the outer command.
        st_json = _status_json(store, "w1", v1)
        assert st_json["drafts"] == []
        assert len(store.drafts("w1")) == 2
        v1.end_command(cid2)

        assert store.drafts("w1") == []
        assert publish(store, "w1", "nothing to publish", boundary=v1).state == "no_changes"
        v1.destroy()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Non-CPR direct POSIX operations: create/unlink, mkdir/rmdir, symlink, detached
# ---------------------------------------------------------------------------


def test_non_cpr_create_unlink_mkdir_rmdir_symlink_and_recreate(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"main.py": "print('hi')\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1", auto_gc=True)
        pid = os.getpid()

        # File + dir + symlink created outside any CPR command window.
        v1.create("tmp_dir", stat.S_IFDIR | 0o755, pid)
        fh = v1.create("tmp_dir/data.txt", stat.S_IFREG | 0o644, pid)
        v1.write(fh, b"ephemeral text", 0, pid)
        v1.release(fh, pid)
        v1.create("tmp_dir/link.txt", stat.S_IFLNK | 0o777, pid, b"data.txt")
        assert {d["path"] for d in store.drafts("w1")} == {
            "tmp_dir",
            "tmp_dir/data.txt",
            "tmp_dir/link.txt",
        }

        # Delete symlink, file, and dir directly.
        v1.unlink("tmp_dir/link.txt", pid)
        v1.unlink("tmp_dir/data.txt", pid)
        v1.unlink("tmp_dir", pid, directory=True)
        assert store.drafts("w1") == []
        assert _status_json(store, "w1", v1)["drafts"] == []

        # Recreating the same path works cleanly, then deleting again clears cleanly.
        _write_file(v1, "tmp_dir/data.txt", "second incarnation\n")
        assert {d["path"] for d in store.drafts("w1")} == {"tmp_dir", "tmp_dir/data.txt"}
        v1.unlink("tmp_dir/data.txt", pid)
        v1.unlink("tmp_dir", pid, directory=True)
        assert store.drafts("w1") == []

        # Open-handle unlink (detached inode) must not leave a ghost draft even after write+release.
        dfh = v1.create("detached.txt", stat.S_IFREG | 0o644, pid)
        v1.write(dfh, b"initial", 0, pid)
        v1.flush(dfh, pid)
        v1.unlink("detached.txt", pid)
        assert store.drafts("w1") == []
        v1.write(dfh, b"-more", 7, pid)
        v1.release(dfh, pid)
        assert store.drafts("w1") == []

        # Direct `store.publish_trunk()` also sees zero changes (no ghost publish).
        with pytest.raises(ValueError, match="no changes to publish"):
            store.publish_trunk("w1", "should fail with no changes")

        v1.destroy()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Renames: unpublished vs trunk files & directory trees (CPR & non-CPR)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_cpr", [False, True])
def test_rename_unpublished_file_and_dir_clears_source_draft(tmp_path: Path, use_cpr: bool) -> None:
    store, _ = _make_store(tmp_path, {"seed.py": "A = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        pid = os.getpid()

        # Create unpublished local_a and local_dir_a/sub.txt first (persisted in SQLite).
        if use_cpr:
            cid1 = v1.begin_command("create")
            _write_file(v1, "local_a.py", "VAL = 42\n")
            _write_file(v1, "local_dir_a/nested.txt", "nested payload\n")
            v1.end_command(cid1)
        else:
            _write_file(v1, "local_a.py", "VAL = 42\n")
            _write_file(v1, "local_dir_a/nested.txt", "nested payload\n")

        assert {d["path"] for d in store.drafts("w1")} == {
            "local_a.py",
            "local_dir_a",
            "local_dir_a/nested.txt",
        }

        # Rename file and directory tree.
        if use_cpr:
            cid2 = v1.begin_command("rename")
            v1.rename("local_a.py", "local_b.py", pid)
            v1.rename("local_dir_a", "local_dir_b", pid)
            v1.end_command(cid2)
        else:
            v1.rename("local_a.py", "local_b.py", pid)
            v1.rename("local_dir_a", "local_dir_b", pid)

        draft_paths = {d["path"] for d in store.drafts("w1")}
        assert draft_paths == {"local_b.py", "local_dir_b", "local_dir_b/nested.txt"}
        assert "local_a.py" not in draft_paths
        assert "local_dir_a" not in draft_paths
        assert "local_dir_a/nested.txt" not in draft_paths

        st_json = _status_json(store, "w1", v1)
        assert {d["path"] for d in st_json["drafts"]} == {"local_b.py", "local_dir_b", "local_dir_b/nested.txt"}
        assert all(not d["deleted"] for d in st_json["drafts"])

        # Publishing publishes ONLY the destinations, never ghost deletions for sources.
        pub = publish(store, "w1", "Publish renamed local files", boundary=v1)
        assert pub.state == "published"
        published_paths = {c.path for c in pub.changes}
        assert "local_b.py" in published_paths
        assert "local_dir_b/nested.txt" in published_paths
        assert "local_a.py" not in published_paths
        assert store.history("local_a.py") == []
        assert store.history("local_dir_a") == []
        assert store.history("local_dir_a/nested.txt") == []
        assert store.drafts("w1") == []

        v1.destroy()
    finally:
        store.close()


@pytest.mark.parametrize("use_cpr", [False, True])
def test_rename_trunk_file_retains_source_deletion_and_publishes_move(tmp_path: Path, use_cpr: bool) -> None:
    store, _ = _make_store(tmp_path, {"trunk_a.py": "def f():\n    return 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        pid = os.getpid()

        if use_cpr:
            cid = v1.begin_command("mv-trunk")
            v1.rename("trunk_a.py", "local_b.py", pid)
            v1.end_command(cid)
        else:
            v1.rename("trunk_a.py", "local_b.py", pid)

        drafts = {d["path"]: d for d in store.drafts("w1")}
        assert set(drafts) == {"trunk_a.py", "local_b.py"}
        assert drafts["trunk_a.py"]["mode"] == 0
        assert drafts["trunk_a.py"]["base_version_id"] is not None
        assert drafts["local_b.py"]["mode"] != 0
        assert drafts["local_b.py"]["base_version_id"] is None

        pub = publish(store, "w1", "Rename trunk_a to local_b", boundary=v1)
        assert pub.state == "published"
        by_path = {c.path: c for c in pub.changes}
        assert by_path["trunk_a.py"].action == "delete"
        assert by_path["local_b.py"].action == "add"
        assert store.drafts("w1") == []

        # Trunk snapshot reflects the rename accurately, and peer syncs it cleanly.
        snap = {r["path"] for r in store.publication_snapshot(pub.publication)}  # type: ignore[arg-type]
        assert "trunk_a.py" not in snap
        assert "local_b.py" in snap

        s2 = sync(store, "w2")
        assert s2.state == "synced"
        w2_paths = {r["path"] for r in store.snapshot("w2")}
        assert "trunk_a.py" not in w2_paths
        assert "local_b.py" in w2_paths

        v1.destroy()
    finally:
        store.close()


def test_rename_unpublished_to_scratch_leaves_no_ghost_draft(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"app.py": "X = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        pid = os.getpid()

        _write_file(v1, "temp_work.txt", "demote me")
        assert {d["path"] for d in store.drafts("w1")} == {"temp_work.txt"}

        # `.swp` is classified as Tier 3 scratch by default policy.
        v1.rename("temp_work.txt", ".temp_work.txt.swp", pid)
        assert store.drafts("w1") == []
        assert _status_json(store, "w1", v1)["drafts"] == []

        v1.destroy()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Deleting trunk files (unmodified or locally edited, Tier 1 & Tier 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_cpr", [False, True])
def test_delete_trunk_files_unmodified_and_edited_retains_deletion_and_publishes(
    tmp_path: Path,
    use_cpr: bool,
) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "keep.py": "KEEP = True\n",
            "unmodified.py": "U = 1\n",
            "edited_first.py": "E = 1\n",
            "results/old.npz": b"PK\x03\x04\x00old-artifact",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        pid = os.getpid()

        # First edit `edited_first.py` locally so it already has a row in `changes`.
        if use_cpr:
            cid_edit = v1.begin_command("edit")
            _write_file(v1, "edited_first.py", "E = 999\n")
            v1.end_command(cid_edit)
        else:
            _write_file(v1, "edited_first.py", "E = 999\n")

        # Now delete unmodified, edited-first, and Tier 2 trunk files.
        if use_cpr:
            cid_del = v1.begin_command("delete-trunk")
            v1.unlink("unmodified.py", pid)
            v1.unlink("edited_first.py", pid)
            v1.unlink("results/old.npz", pid)
            v1.end_command(cid_del)
        else:
            v1.unlink("unmodified.py", pid)
            v1.unlink("edited_first.py", pid)
            v1.unlink("results/old.npz", pid)

        drafts = {d["path"]: d for d in store.drafts("w1")}
        assert set(drafts) == {"unmodified.py", "edited_first.py", "results/old.npz"}
        for d in drafts.values():
            assert d["mode"] == 0
            assert d["base_version_id"] is not None

        st_json = _status_json(store, "w1", v1)
        assert {d["path"] for d in st_json["drafts"]} == {
            "unmodified.py",
            "edited_first.py",
            "results/old.npz",
        }

        pub = publish(store, "w1", "Delete obsolete trunk files", boundary=v1)
        assert pub.state == "published"
        assert {c.path: c.action for c in pub.changes} == {
            "unmodified.py": "delete",
            "edited_first.py": "delete",
            "results/old.npz": "delete",
        }
        assert store.drafts("w1") == []

        snap_paths = {r["path"] for r in store.publication_snapshot(pub.publication)}  # type: ignore[arg-type]
        assert "keep.py" in snap_paths
        assert "unmodified.py" not in snap_paths
        assert "edited_first.py" not in snap_paths
        assert "results/old.npz" not in snap_paths

        # Peer sync removes all three files cleanly.
        s2 = sync(store, "w2")
        assert s2.state == "synced"
        w2_paths = {r["path"] for r in store.snapshot("w2")}
        assert "keep.py" in w2_paths
        assert "unmodified.py" not in w2_paths
        assert "edited_first.py" not in w2_paths
        assert "results/old.npz" not in w2_paths

        v1.destroy()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. Path previously existed on trunk, deleted at pub <= basis, recreated & deleted locally
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_cpr", [False, True])
def test_recreate_and_delete_previously_trunk_deleted_path_leaves_no_ghost_draft(
    tmp_path: Path,
    use_cpr: bool,
) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "keep.py": "K = 1\n",
            "former.py": "OLD = 1\n",
        },
    )
    try:
        # w1 deletes `former.py` and publishes pub #2 so trunk latest at pub #2 is mode == 0.
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        v1.unlink("former.py", os.getpid())
        pub2 = publish(store, "w1", "Delete former.py on trunk", boundary=v1)
        assert pub2.state == "published"
        assert pub2.publication == 2
        v1.destroy()

        # w2 dispatches at basis #2 (where `former.py` has a history row with mode == 0!).
        store.dispatch("w2", worker_id="w2")
        v2 = View(store, "w2")
        pid = os.getpid()

        # Recreate `former.py` locally -> shows as draft.
        if use_cpr:
            cid1 = v2.begin_command("recreate")
            _write_file(v2, "former.py", "REBORN = 2\n")
            v2.end_command(cid1)
        else:
            _write_file(v2, "former.py", "REBORN = 2\n")

        drafts_after_create = store.drafts("w2")
        assert [d["path"] for d in drafts_after_create] == ["former.py"]
        # Note: `base_version_id` is non-NULL (points to trunk tombstone at pub #2)!
        assert drafts_after_create[0]["base_version_id"] is not None

        # Delete `former.py` locally -> net state matches trunk at basis #2 (`absent`)!
        if use_cpr:
            cid2 = v2.begin_command("delete-reborn")
            v2.unlink("former.py", pid)
            v2.end_command(cid2)
        else:
            v2.unlink("former.py", pid)

        assert store.drafts("w2") == []
        assert _status_json(store, "w2", v2)["drafts"] == []
        assert publish(store, "w2", "No ghost delete", boundary=v2).state == "no_changes"

        v2.destroy()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 6. Interaction with `pf sync`, partial publish skew, and `delete/modify` conflict
# ---------------------------------------------------------------------------


def test_sync_and_status_interaction_after_deleting_unpublished_drafts(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"a.py": "A = 1\n", "b.py": "B = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        pid = os.getpid()

        # w2 creates and deletes unpublished temp file, while keeping a real edit to b.py.
        cid1 = v2.begin_command("w2-work")
        _write_file(v2, "tmp/probe.npz", b"PK\x03\x04\x00probe")
        _write_file(v2, "b.py", "B = 2\n")
        v2.end_command(cid1)

        cid2 = v2.begin_command("w2-clean-tmp")
        v2.unlink("tmp/probe.npz", pid)
        v2.unlink("tmp", pid, directory=True)
        v2.end_command(cid2)

        assert {d["path"] for d in store.drafts("w2")} == {"b.py"}

        # w1 publishes an update to a.py on trunk.
        _write_file(v1, "a.py", "A = 10\n")
        pub1 = publish(store, "w1", "Update a.py", boundary=v1)
        assert pub1.state == "published"

        # w2 syncs: pulls a.py, keeps b.py draft, zero ghost drafts.
        s2 = sync(store, "w2", boundary=v2)
        assert s2.state == "synced"
        assert {p["path"] for p in s2.pulled} == {"a.py"}
        assert store.live_content("w2", "a.py") == b"A = 10\n"
        assert {d["path"] for d in store.drafts("w2")} == {"b.py"}
        assert {d["path"] for d in _status_json(store, "w2", v2)["drafts"]} == {"b.py"}

        v1.destroy()
        v2.destroy()
    finally:
        store.close()


def test_partial_publish_skew_peer_created_file_preserved_on_local_delete_and_sync(tmp_path: Path) -> None:
    """If peer published `shared.py` before our partial publish advanced basis, deleting our
    local `shared.py` must NOT lose peer's `shared.py` on subsequent `pf sync`."""
    store, _ = _make_store(tmp_path, {"a.py": "A = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        pid = os.getpid()

        # Both w1 and w2 independently create `shared.py` at basis #1.
        _write_file(v1, "shared.py", "FROM_W1 = True\n")
        _write_file(v1, "a.py", "A = 2\n")
        _write_file(v2, "shared.py", "FROM_W2 = True\n")

        # w2 publishes `shared.py` -> pub #2.
        pub2 = publish(store, "w2", "Add shared.py from w2", boundary=v2)
        assert pub2.state == "published"
        assert pub2.publication == 2

        # w1 partially publishes ONLY `a.py` -> pub #3, advancing w1.basis to 3 while leaving
        # `shared.py` unreconciled in w1's `changes` (base=NULL).
        pub3 = publish(store, "w1", "Partial publish a.py", ["a.py"], boundary=v1)
        assert pub3.state == "published"
        assert pub3.publication == 3

        # Now w1 deletes its local `shared.py`. Because `shared.py` EXISTS on trunk at basis #3,
        # `changes` retains the deletion record with base=NULL so `pf sync` restores w2's version!
        v1.unlink("shared.py", pid)
        assert {d["path"] for d in store.drafts("w1")} == {"shared.py"}

        s1 = sync(store, "w1", boundary=v1)
        assert s1.state == "synced"
        assert store.live_content("w1", "shared.py") == b"FROM_W2 = True\n"
        assert store.drafts("w1") == []

        v1.destroy()
        v2.destroy()
    finally:
        store.close()


def test_delete_modify_conflict_resolved_by_local_unlink_and_resolve_flag(tmp_path: Path) -> None:
    """When peer deleted a trunk file causing delete/modify conflict, deleting locally and
    passing `--resolve` cleanly resolves the conflict with zero ghost drafts."""
    store, _ = _make_store(tmp_path, {"target.py": "V = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        pid = os.getpid()

        # w1 deletes `target.py` and publishes; w2 edits `target.py` concurrently.
        v1.unlink("target.py", pid)
        pub2 = publish(store, "w1", "Remove target.py", boundary=v1)
        assert pub2.state == "published"

        _write_file(v2, "target.py", "V = 2\n")
        s2_conf = sync(store, "w2", boundary=v2)
        assert s2_conf.state == "conflict"
        assert s2_conf.conflicts[0]["kind"] == "delete/modify"

        # w2 accepts peer's deletion by deleting `target.py` locally and resolving.
        v2.unlink("target.py", pid)
        assert store.drafts("w2") == []

        s2_ok = sync(store, "w2", resolved=["target.py"], boundary=v2)
        assert s2_ok.state == "synced"
        assert store.drafts("w2") == []
        assert _status_json(store, "w2", v2)["conflicts"] == []
        assert _status_json(store, "w2", v2)["drafts"] == []

        v1.destroy()
        v2.destroy()
    finally:
        store.close()
