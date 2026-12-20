"""Tests for FUSE getattr `st_blocks` and `st_blksize` (Wave 1 W1-2).

Covers:
1. Pure unit tests for `compute_st_blocks()` across dirs, symlinks, empty files,
   4 KiB boundary sizes, and `raw_blocks` passthrough.
2. Direct `View.getattr_info()` and `Workspace.getattr()` tests for Tier 1/2,
   CPR overlay, and Tier 3 scratch nodes (path & open fh).
3. Real `libfuse3` `MountedSession` tests verifying `os.stat()`, `os.lstat()`,
   `os.fstat()`, `du -k`, `du -sh`, `st_blksize == 4096`, and Tier 3 scratch
   sparse file real `st_blocks` passthrough.
4. Real `libfuse3` `MountedSnapshot` tests verifying lower-layer and ephemeral
   COW upper-layer `st_blocks`, `st_blksize == 4096`, `du -k`, and `du -sh`.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from pf_core.mount import MountedSession, Workspace
from pf_core.snapshot_view import MountedSnapshot
from pf_core.store import Store
from pf_core.view import View, compute_st_blocks

pytestmark = pytest.mark.real_stack


def _require_fuse3() -> None:
    if not (bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()):
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")


def _du_k(path: Path) -> int:
    proc = subprocess.run(["du", "-k", "-s", str(path)], capture_output=True, text=True, check=True)
    return int(proc.stdout.split()[0])


def _du_sh(path: Path) -> str:
    proc = subprocess.run(["du", "-sh", str(path)], capture_output=True, text=True, check=True)
    return proc.stdout.split()[0]


def test_compute_st_blocks_pure() -> None:
    reg = stat.S_IFREG | 0o644
    directory = stat.S_IFDIR | 0o755
    symlink = stat.S_IFLNK | 0o777

    # Directories and symlinks always report 0 blocks, even if size/raw_blocks are non-zero.
    assert compute_st_blocks(directory, 0) == 0
    assert compute_st_blocks(directory, 4096) == 0
    assert compute_st_blocks(directory, 4096, raw_blocks=8) == 0
    assert compute_st_blocks(symlink, 0) == 0
    assert compute_st_blocks(symlink, 128) == 0
    assert compute_st_blocks(symlink, 128, raw_blocks=8) == 0

    # Empty or non-positive regular files report 0 blocks.
    assert compute_st_blocks(reg, 0) == 0
    assert compute_st_blocks(reg, -1) == 0

    # Regular files align to 4 KiB in 512-byte POSIX block units.
    assert compute_st_blocks(reg, 1) == 8
    assert compute_st_blocks(reg, 512) == 8
    assert compute_st_blocks(reg, 4095) == 8
    assert compute_st_blocks(reg, 4096) == 8
    assert compute_st_blocks(reg, 4097) == 16
    assert compute_st_blocks(reg, 8192) == 16
    assert compute_st_blocks(reg, 1024 * 1024) == 2048

    # Raw host st_blocks passthrough preserves sparse file block counts.
    assert compute_st_blocks(reg, 1024 * 1024, raw_blocks=0) == 0
    assert compute_st_blocks(reg, 1024 * 1024, raw_blocks=8) == 8


def test_view_getattr_info_and_workspace_getattr_direct(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    (seed / "pkg").mkdir(parents=True)
    (seed / "pkg" / "mod.py").write_bytes(b"x" * 5000)
    (seed / "pkg" / "empty.py").write_bytes(b"")

    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="w1-blocks-direct")
    store.dispatch("w1", worker_id="w1")
    view = View(store, "w1")
    ws = Workspace(view, os.getuid(), os.getgid())
    try:
        # Tier 1 non-empty file: no host stat -> raw st_blocks is None, computed is 16.
        row, nlink = view.getattr_info("pkg/mod.py")
        assert row["st_blocks"] is None
        assert nlink == 1
        attr = ws.getattr("/pkg/mod.py")
        assert attr["st_blocks"] == 16
        assert attr["st_blksize"] == 4096

        # Tier 1 empty file & directory -> 0 blocks, st_blksize == 4096.
        empty_attr = ws.getattr("/pkg/empty.py")
        assert empty_attr["st_blocks"] == 0
        assert empty_attr["st_blksize"] == 4096
        dir_attr = ws.getattr("/pkg")
        assert dir_attr["st_blocks"] == 0
        assert dir_attr["st_blksize"] == 4096

        # CPR overlay file also passes st_blocks=None and computes 4 KiB-aligned blocks.
        cid = view.begin_command("cpr-blocks")
        fh = view.create("pkg/cpr_new.py", stat.S_IFREG | 0o644, pid=100, data=b"a" * 100)
        cpr_row, _ = view.getattr_info(fh=fh)
        assert cpr_row["st_blocks"] is None
        cpr_attr = ws.getattr("/pkg/cpr_new.py", fh=fh)
        assert cpr_attr["st_blocks"] == 8
        assert cpr_attr["st_blksize"] == 4096
        view.release(fh, pid=100)
        view.end_command(cid)

        # Tier 3 scratch sparse file passes through real host st_blocks via both path and fh.
        view.create("pkg/__pycache__", stat.S_IFDIR | 0o755, pid=100)
        sfh = view.create("pkg/__pycache__/sparse.pyc", stat.S_IFREG | 0o644, pid=100)
        view.truncate("pkg/__pycache__/sparse.pyc", 1024 * 1024, pid=100, fh=sfh)
        host_sparse = store.scratch_file_path("w1", "pkg/__pycache__/sparse.pyc")
        host_blocks = os.lstat(host_sparse).st_blocks

        fh_row, _ = view.getattr_info(fh=sfh)
        assert fh_row["st_blocks"] == host_blocks
        assert ws.getattr("", fh=sfh)["st_blocks"] == host_blocks
        assert ws.getattr("", fh=sfh)["st_blksize"] == 4096
        view.release(sfh, pid=100)

        path_row, _ = view.getattr_info("pkg/__pycache__/sparse.pyc")
        assert path_row["st_blocks"] == host_blocks
        assert ws.getattr("/pkg/__pycache__/sparse.pyc")["st_blocks"] == host_blocks
        assert ws.getattr("/pkg/__pycache__/sparse.pyc")["st_blksize"] == 4096
    finally:
        view.destroy()
        store.close()


def _create_seed_tree(seed: Path) -> None:
    (seed / "src").mkdir(parents=True)
    (seed / "empty_dir").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)
    (seed / "src" / "small.py").write_bytes(b"print('hello')\n")
    (seed / "src" / "exact_4k.txt").write_bytes(b"a" * 4096)
    (seed / "src" / "over_4k.txt").write_bytes(b"b" * 4097)
    (seed / "src" / "empty.txt").write_bytes(b"")
    os.symlink("small.py", seed / "src" / "link.py")
    (seed / "results" / "artifact.bin").write_bytes(b"\x01" * (20 * 1024))


def test_real_fuse3_mounted_session_st_blocks_blksize_du_and_sparse_scratch(tmp_path: Path) -> None:
    _require_fuse3()

    seed = tmp_path / "seed"
    _create_seed_tree(seed)

    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="w1-fuse-session-blocks")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = tmp_path / "mnt-session"
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted:
        # 1. Non-empty Tier 1 & Tier 2 regular files report expected st_blocks, st_blksize, and du.
        small = mnt / "src" / "small.py"
        exact_4k = mnt / "src" / "exact_4k.txt"
        over_4k = mnt / "src" / "over_4k.txt"
        artifact = mnt / "results" / "artifact.bin"

        for path, expected_blocks, expected_kib in (
            (small, 8, 4),
            (exact_4k, 8, 4),
            (over_4k, 16, 8),
            (artifact, 40, 20),
        ):
            st = os.stat(path)
            assert st.st_blocks == expected_blocks
            assert st.st_blksize == 4096
            assert _du_k(path) == expected_kib
            assert _du_sh(path) != "0"

        # 2. Empty file, symlink, and directories report 0 blocks and st_blksize == 4096.
        empty_file = mnt / "src" / "empty.txt"
        empty_st = os.stat(empty_file)
        assert empty_st.st_blocks == 0
        assert empty_st.st_blksize == 4096
        assert _du_k(empty_file) == 0

        link_st = os.lstat(mnt / "src" / "link.py")
        assert stat.S_ISLNK(link_st.st_mode)
        assert link_st.st_blocks == 0
        assert link_st.st_blksize == 4096

        for dpath in (mnt, mnt / "src", mnt / "empty_dir"):
            dst = os.stat(dpath)
            assert stat.S_ISDIR(dst.st_mode)
            assert dst.st_blocks == 0
            assert dst.st_blksize == 4096
        assert _du_k(mnt / "empty_dir") == 0

        # Directory du -k sums its children (small 4K + exact_4k 4K + over_4k 8K = 16K).
        assert _du_k(mnt / "src") == 16
        assert _du_sh(mnt / "src") != "0"

        # 3. Live writes inside a CPR command window report updated st_blocks via fstat & stat.
        mounted.begin_command("write-blocks")
        live_file = mnt / "src" / "live.dat"
        with live_file.open("wb") as fp:
            fp.write(b"z" * 10_000)
            fp.flush()
            fst = os.fstat(fp.fileno())
            assert fst.st_blocks == 24
            assert fst.st_blksize == 4096
        assert os.stat(live_file).st_blocks == 24
        assert _du_k(live_file) == 12
        mounted.end_command("write-blocks")
        assert os.stat(live_file).st_blocks == 24

        # 4. Tier 3 scratch sparse files preserve true host st_blocks (not apparent-size blocks).
        pycache = mnt / "src" / "__pycache__"
        pycache.mkdir()
        pycache_st = os.stat(pycache)
        assert pycache_st.st_blocks == 0
        assert pycache_st.st_blksize == 4096

        sparse_zero = pycache / "sparse_zero.pyc"
        with sparse_zero.open("wb") as fp:
            fp.truncate(1024 * 1024)
            fp.flush()
            open_st = os.fstat(fp.fileno())
            assert open_st.st_size == 1024 * 1024
            assert open_st.st_blocks == 0
            assert open_st.st_blksize == 4096

        with Store(db_path, read_only=True) as ro:
            host_zero = ro.scratch_file_path("w1", "src/__pycache__/sparse_zero.pyc")
            host_zero_st = os.lstat(host_zero)

        fuse_zero_st = os.stat(sparse_zero)
        assert fuse_zero_st.st_size == 1024 * 1024
        assert fuse_zero_st.st_blksize == 4096
        assert fuse_zero_st.st_blocks == host_zero_st.st_blocks == 0
        assert fuse_zero_st.st_blocks < compute_st_blocks(stat.S_IFREG | 0o644, 1024 * 1024)
        assert _du_k(sparse_zero) == 0

        # Sparse file with a single trailing byte written at 1 MiB - 1 keeps real sparse count.
        sparse_tail = pycache / "sparse_tail.pyc"
        with sparse_tail.open("wb") as fp:
            fp.seek(1024 * 1024 - 1)
            fp.write(b"\xff")

        with Store(db_path, read_only=True) as ro:
            host_tail = ro.scratch_file_path("w1", "src/__pycache__/sparse_tail.pyc")
            host_tail_st = os.lstat(host_tail)

        fuse_tail_st = os.stat(sparse_tail)
        assert fuse_tail_st.st_size == 1024 * 1024
        assert fuse_tail_st.st_blksize == 4096
        assert fuse_tail_st.st_blocks == host_tail_st.st_blocks
        assert 0 < fuse_tail_st.st_blocks < compute_st_blocks(stat.S_IFREG | 0o644, 1024 * 1024)
        assert _du_k(sparse_tail) == host_tail_st.st_blocks // 2


def test_real_fuse3_mounted_snapshot_st_blocks_blksize_and_du(tmp_path: Path) -> None:
    _require_fuse3()

    seed = tmp_path / "seed"
    _create_seed_tree(seed)

    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="w1-fuse-snapshot-blocks")
    store.close()

    mnt_snap = tmp_path / "mnt-snapshot"
    with MountedSnapshot(db_path, 1, mnt_snap, allow_other=False):
        # 1. Immutable lower layer files report non-zero st_blocks, st_blksize == 4096, and non-zero du.
        for rel, expected_blocks, expected_kib in (
            ("src/small.py", 8, 4),
            ("src/exact_4k.txt", 8, 4),
            ("src/over_4k.txt", 16, 8),
            ("results/artifact.bin", 40, 20),
        ):
            target = mnt_snap / rel
            st = os.stat(target)
            assert st.st_blocks == expected_blocks
            assert st.st_blksize == 4096
            assert _du_k(target) == expected_kib
            assert _du_sh(target) != "0"

        # 2. Empty files, symlinks, and directories report 0 blocks and st_blksize == 4096.
        empty_st = os.stat(mnt_snap / "src" / "empty.txt")
        assert empty_st.st_blocks == 0
        assert empty_st.st_blksize == 4096
        assert _du_k(mnt_snap / "src" / "empty.txt") == 0

        link_st = os.lstat(mnt_snap / "src" / "link.py")
        assert stat.S_ISLNK(link_st.st_mode)
        assert link_st.st_blocks == 0
        assert link_st.st_blksize == 4096

        for dpath in (mnt_snap, mnt_snap / "src", mnt_snap / "empty_dir"):
            dst = os.stat(dpath)
            assert stat.S_ISDIR(dst.st_mode)
            assert dst.st_blocks == 0
            assert dst.st_blksize == 4096
        assert _du_k(mnt_snap / "empty_dir") == 0
        assert _du_k(mnt_snap / "src") == 16
        assert _du_sh(mnt_snap / "src") != "0"

        # 3. Ephemeral COW upper layer writes update st_blocks & st_blksize accurately.
        cow_file = mnt_snap / "cow_new.bin"
        cow_file.write_bytes(b"c" * 12_288)
        cow_st = os.stat(cow_file)
        assert cow_st.st_blocks == 24
        assert cow_st.st_blksize == 4096
        assert _du_k(cow_file) == 12
        assert _du_sh(cow_file) != "0"

        # Truncating to 0 resets st_blocks to 0.
        with cow_file.open("r+b") as fp:
            fp.truncate(0)
        assert os.stat(cow_file).st_blocks == 0
        assert _du_k(cow_file) == 0

        cow_dir = mnt_snap / "cow_dir"
        cow_dir.mkdir()
        assert os.stat(cow_dir).st_blocks == 0
        assert os.stat(cow_dir).st_blksize == 4096

        cow_link = mnt_snap / "cow_link"
        os.symlink("cow_new.bin", cow_link)
        assert os.lstat(cow_link).st_blocks == 0
        assert os.lstat(cow_link).st_blksize == 4096
