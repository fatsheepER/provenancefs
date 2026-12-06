"""Tests for Store v2 schema, View 3-tier semantics, CAS GC, CPR folding, and EphemeralSnapshotView."""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

import pytest

from pf_core.contracts import STORE_REQUIRED_TABLES, STORE_SCHEMA_VERSION, Tier
from pf_core.mount import ensure_private_mount_parent, resolve_allow_other, validate_mountpoint
from pf_core.snapshot_view import EphemeralSnapshotView
from pf_core.store import Store
from pf_core.view import View


def _make_seed_workspace(root: Path) -> Path:
    seed = root / "seed"
    (seed / "submission").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)
    (seed / "__pycache__").mkdir(parents=True)
    (seed / "submission" / "solve.py").write_text("def solve():\n    return 1\n", encoding="utf-8")
    (seed / "results" / "init.npz").write_bytes(b"PK\x03\x04\x00\x01initial-npz-payload")
    # Tier 3 files in seed MUST be ignored on initialize.
    (seed / "__pycache__" / "solve.cpython-313.pyc").write_bytes(b"\x00\x00compiled-pyc")
    (seed / "submission" / ".solve.py.swp").write_bytes(b"vim-swap")
    return seed


def test_store_v2_schema_contracts_and_three_tier_seed(tmp_path: Path) -> None:
    seed = _make_seed_workspace(tmp_path)
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-test")
    try:
        # Verify WAL mode, user_version=2, and STORE_REQUIRED_TABLES contracts.
        assert store.db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert store.db.execute("PRAGMA user_version").fetchone()[0] == 2
        meta = dict(store.db.execute("SELECT key, value FROM store_meta").fetchall())
        assert meta["schema_version"] == STORE_SCHEMA_VERSION

        for table, required_cols in STORE_REQUIRED_TABLES.items():
            cols = {row[1] for row in store.db.execute(f"PRAGMA table_info({table})").fetchall()}
            assert required_cols <= cols, f"table {table} missing columns: {required_cols - cols}"

        # Seeded Tier 1 source stored in blobs/chunks; Tier 2 npz stored in CAS with zero blobs/chunks!
        snap = {r["path"]: r for r in store.publication_snapshot(1)}
        assert "submission/solve.py" in snap
        assert snap["submission/solve.py"]["tier"] == int(Tier.SOURCE)
        assert "results/init.npz" in snap
        assert snap["results/init.npz"]["tier"] == int(Tier.ARTIFACT)

        # Tier 3 completely absent from versions & history!
        all_paths = {r[0] for r in store.db.execute("SELECT path FROM versions").fetchall()}
        assert not any("__pycache__" in p or p.endswith(".pyc") or p.endswith(".swp") for p in all_paths)

        npz_sha = snap["results/init.npz"]["sha256"]
        assert store.cas.contains(npz_sha)
        assert store.db.execute("SELECT COUNT(*) FROM blobs WHERE sha256=?", (npz_sha,)).fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM chunks WHERE sha256=?", (npz_sha,)).fetchone()[0] == 0
    finally:
        store.close()


def test_cpr_folding_100_writes_unlink_tmp_rename_and_tier3_isolation(tmp_path: Path) -> None:
    seed = _make_seed_workspace(tmp_path)
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="cpr-test")
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")

        # Confirm pre-command state of results/init.npz is v1.
        v_before = store.versions_for_path("results/init.npz")
        assert len(v_before) == 1
        v1_id = v_before[0]["id"]

        cid = view.begin_command("compiler-step-1")

        # 100 writes + O_TRUNC overwrites to results/init.npz
        for i in range(100):
            fh = view.open("/results/init.npz", os.O_WRONLY | os.O_TRUNC, pid=1001)
            view.write(fh, f"NPZ-ITER-{i}\x00".encode(), 0, pid=1001)
            view.release(fh, pid=1001)

        # Unlink and recreate via .tmp -> rename atomic replacement
        view.unlink("/results/init.npz", pid=1001)
        with pytest.raises(OSError) as exc_info:
            view.node("/results/init.npz")
        assert exc_info.value.errno == errno.ENOENT

        tmp_fh = view.create("/results/init.npz.tmp", stat.S_IFREG | 0o644, pid=1001)
        final_payload = b"PK\x03\x04\x00FINAL-COMPILED-NPZ-PAYLOAD"
        view.write(tmp_fh, final_payload, 0, pid=1001)
        view.release(tmp_fh, pid=1001)
        view.rename("/results/init.npz.tmp", "/results/init.npz", pid=1001)

        # Ephemeral mktemp + unlink in same command
        eph_fh = view.create("/results/ephemeral.scratch", stat.S_IFREG | 0o644, pid=1001)
        view.write(eph_fh, b"ephemeral-temp-data", 0, pid=1001)
        view.release(eph_fh, pid=1001)
        view.unlink("/results/ephemeral.scratch", pid=1001)

        # Seeded Tier 3 subtree (`/__pycache__`) is preserved in session scratch with zero SQLite rows.
        assert "__pycache__" in view.children("/")
        seed_pyc_fh = view.open("/__pycache__/solve.cpython-313.pyc", os.O_RDONLY, pid=1001)
        assert view.read(seed_pyc_fh, 64, 0, pid=1001) == b"\x00\x00compiled-pyc"
        view.release(seed_pyc_fh, pid=1001)

        # Tier 3 scratch files written inside command: must remain visible in View, zero SQLite rows!
        view.create("/submission/__pycache__", stat.S_IFDIR | 0o755, pid=1001)
        pyc_fh = view.create("/submission/__pycache__/solve.cpython-313.pyc", stat.S_IFREG | 0o644, pid=1001)
        view.write(pyc_fh, b"\x00bytecode", 0, pid=1001)
        view.release(pyc_fh, pid=1001)
        swp_fh = view.create("/submission/solve.py.swp", stat.S_IFREG | 0o644, pid=1001)
        view.write(swp_fh, b"swap-bytes", 0, pid=1001)
        view.release(swp_fh, pid=1001)

        res = view.end_command(cid)
        assert res.command_id == cid
        assert res.folded_ops_count >= 105
        assert res.modified_versions == {"results/init.npz": 2}
        assert "results/init.npz.tmp" in res.ephemeral_pruned_paths
        assert "results/ephemeral.scratch" in res.ephemeral_pruned_paths

        # Verify EXACTLY 1 new version created for results/init.npz with unbroken previous chain!
        v_after = store.versions_for_path("results/init.npz")
        assert [v["version"] for v in v_after] == [1, 2]
        assert v_after[1]["previous"] == v1_id
        assert v_after[1]["tier"] == int(Tier.ARTIFACT)
        assert store.live_content("w1", "results/init.npz") == final_payload

        # Ephemeral and Tier 3 paths have ZERO rows in versions or events!
        for absent in (
            "results/init.npz.tmp",
            "results/ephemeral.scratch",
            "__pycache__",
            "__pycache__/solve.cpython-313.pyc",
            "submission/__pycache__",
            "submission/__pycache__/solve.cpython-313.pyc",
            "submission/solve.py.swp",
        ):
            assert store.versions_for_path(absent) == []
            assert store.db.execute("SELECT COUNT(*) FROM events WHERE path=?", (absent,)).fetchone()[0] == 0

        # Tier 3 files remain readable through View!
        assert "__pycache__" in view.children("/")
        assert "__pycache__" in view.children("/submission")
        assert "solve.py.swp" in view.children("/submission")
        rfh = view.open("/submission/__pycache__/solve.cpython-313.pyc", os.O_RDONLY, pid=1002)
        assert view.read(rfh, 64, 0, pid=1002) == b"\x00bytecode"
        view.release(rfh, pid=1002)

        view.destroy()
    finally:
        store.close()


def test_tier2_cas_gc_retains_trunk_and_active_draft_only(tmp_path: Path) -> None:
    seed = _make_seed_workspace(tmp_path)
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="gc-test")
    try:
        seed_npz_sha = store.versions_for_path("results/init.npz")[0]["sha256"]
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1", auto_gc=True)

        # Draft v2 (unpublished)
        fh = view.open("/results/init.npz", os.O_WRONLY | os.O_TRUNC, pid=10)
        view.write(fh, b"PK\x00draft-v2", 0, pid=10)
        view.release(fh, pid=10)
        v2_sha = store.versions_for_path("results/init.npz")[-1]["sha256"]
        assert store.cas.contains(seed_npz_sha)  # trunk published
        assert store.cas.contains(v2_sha)  # active draft

        # Draft v3 supersedes unpublished draft v2 -> v2 auto-GC'd, seed & v3 kept!
        fh = view.open("/results/init.npz", os.O_WRONLY | os.O_TRUNC, pid=10)
        view.write(fh, b"PK\x00draft-v3", 0, pid=10)
        view.release(fh, pid=10)
        v3_sha = store.versions_for_path("results/init.npz")[-1]["sha256"]
        assert store.cas.contains(seed_npz_sha)
        assert not store.cas.contains(v2_sha)
        assert store.cas.contains(v3_sha)

        # Publish v3 to trunk -> v3 is now permanently pinned in trunk history.
        pub2 = store.publish_trunk("w1", "publish v3 artifact")
        assert pub2 == 2
        assert store.cas.contains(v3_sha)

        # Create unpublished draft v4, then mark session done -> v4 GC'd, trunk v1 & v3 remain!
        fh = view.open("/results/init.npz", os.O_WRONLY | os.O_TRUNC, pid=10)
        view.write(fh, b"PK\x00draft-v4-unpub", 0, pid=10)
        view.release(fh, pid=10)
        v4_sha = store.versions_for_path("results/init.npz")[-1]["sha256"]
        assert store.cas.contains(v4_sha)

        view.destroy()
        gc_res = store.set_session_status("w1", "done", run_gc=True)
        assert gc_res is not None
        assert gc_res.removed_objects == 1
        assert not store.cas.contains(v4_sha)
        assert store.cas.contains(seed_npz_sha)
        assert store.cas.contains(v3_sha)
    finally:
        store.close()


def test_ephemeral_snapshot_view_isolated_from_session_drafts(tmp_path: Path) -> None:
    seed = _make_seed_workspace(tmp_path)
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="snap-test")
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        # Dirty uncommitted draft changes in session w1
        fh = view.open("/submission/solve.py", os.O_WRONLY | os.O_TRUNC, pid=20)
        view.write(fh, b"def solve():\n    return 999  # dirty draft\n", 0, pid=20)
        view.release(fh, pid=20)
        fh2 = view.open("/results/init.npz", os.O_WRONLY | os.O_TRUNC, pid=20)
        view.write(fh2, b"PK\x00dirty-draft-npz", 0, pid=20)
        view.release(fh2, pid=20)

        # Open snapshot at publication 1 (base) -> must see clean base, NOT dirty draft!
        with EphemeralSnapshotView(store, 1) as snap:
            rfh = snap.open("/submission/solve.py", os.O_RDONLY)
            assert snap.read(rfh, 1024, 0) == b"def solve():\n    return 1\n"
            snap.release(rfh)

            nfh = snap.open("/results/init.npz", os.O_RDONLY)
            assert snap.read(nfh, 1024, 0) == b"PK\x03\x04\x00\x01initial-npz-payload"
            snap.release(nfh)

            # Mutate both Tier 1 & Tier 2 inside ephemeral COW upper -> store & session unaffected!
            wfh = snap.open("/submission/solve.py", os.O_WRONLY | os.O_TRUNC)
            snap.write(wfh, b"ephemeral-override", 0)
            snap.release(wfh)
            new_fh = snap.create("/ephemeral.txt", 0o644)
            snap.write(new_fh, b"temp", 0)
            snap.release(new_fh)
            assert "ephemeral.txt" in snap.children("/")
            upper_dir = snap.upper_dir

        # Upper directory cleaned up and session w1 draft completely intact!
        assert not upper_dir.exists()
        assert store.live_content("w1", "submission/solve.py") == b"def solve():\n    return 999  # dirty draft\n"
        assert store.live_content("w1", "results/init.npz") == b"PK\x00dirty-draft-npz"
        assert store.versions_for_path("ephemeral.txt") == []
        view.destroy()
    finally:
        store.close()


def test_allow_other_resolution_and_0700_parent_enforcement(tmp_path: Path) -> None:
    conf_disabled = tmp_path / "fuse_off.conf"
    conf_disabled.write_text("# user_allow_other\n", encoding="utf-8")
    conf_enabled = tmp_path / "fuse_on.conf"
    conf_enabled.write_text("user_allow_other\n", encoding="utf-8")

    # Disabled: fallback returns False + warning; strict raises PermissionError
    eff, warn = resolve_allow_other(True, fallback_to_private=True, fuse_conf=conf_disabled)
    assert eff is False
    assert warn is not None and "user_allow_other" in warn
    with pytest.raises(PermissionError):
        resolve_allow_other(True, fallback_to_private=False, fuse_conf=conf_disabled)

    # Enabled: returns True + no warning
    assert resolve_allow_other(True, fallback_to_private=False, fuse_conf=conf_enabled) == (True, None)
    assert resolve_allow_other(None, fuse_conf=conf_enabled) == (True, None)
    assert resolve_allow_other(False, fuse_conf=conf_enabled) == (False, None)

    # Parent directory 0700 validation when allow_other=True
    seed = _make_seed_workspace(tmp_path)
    store = Store.initialize(tmp_path / "pf-state" / "store.sqlite3", seed, origin="mp-test")
    try:
        loose_parent = tmp_path / "loose"
        loose_parent.mkdir(mode=0o755)
        os.chmod(loose_parent, 0o755)
        mp = loose_parent / "mnt"
        mp.mkdir()
        with pytest.raises(PermissionError, match="0700"):
            validate_mountpoint(store, mp, allow_other=True)

        ensure_private_mount_parent(mp)
        assert stat.S_IMODE(loose_parent.stat().st_mode) == 0o700
        assert validate_mountpoint(store, mp, allow_other=True) == mp.resolve()
    finally:
        store.close()
