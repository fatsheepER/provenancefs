"""Unit and real Btrfs FICLONE tests for pf_core.cas."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from pf_core.cas import (
    CasStore,
    files_share_physical_extents,
    stream_sha256,
)
from pf_core.contracts import cas_relpath_for_sha256


def _is_btrfs(path: Path) -> bool:
    proc = subprocess.run(["stat", "-f", "-c", "%T", str(path)], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and proc.stdout.strip().lower() == "btrfs"


@pytest.fixture
def btrfs_tmpdir() -> Iterator[Path]:
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    if not _is_btrfs(base):
        pytest.skip(f"{base} is not on a Btrfs filesystem")
    work = Path(tempfile.mkdtemp(prefix="pf-cas-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_cas_btrfs_ficlone_20mib_extents_and_cow_isolation(btrfs_tmpdir: Path) -> None:
    cas = CasStore(btrfs_tmpdir / "pf-state")
    cas.ensure_initialized()

    # Build a 20 MiB simulated binary artifact on Btrfs.
    src = btrfs_tmpdir / "walk.npz"
    block = (b"NPZ-SIM-TRAJECTORY-BLOCK-" + bytes(range(256))) * 256
    total_target = 20 * 1024 * 1024
    expected_hash = hashlib.sha256()
    written = 0
    with src.open("wb") as fh:
        while written < total_target:
            chunk = block[: min(len(block), total_target - written)]
            fh.write(chunk)
            expected_hash.update(chunk)
            written += len(chunk)
    expected_sha = expected_hash.hexdigest()

    # Single-pass put via Btrfs FICLONE.
    put = cas.put_file(src)
    assert put.sha256 == expected_sha
    assert put.size == total_target
    assert put.deduplicated is False
    assert put.method == "ficlone"
    assert put.path == cas.state_dir / cas_relpath_for_sha256(expected_sha)
    assert cas.stats.ficlone_puts == 1
    assert cas.stats.copy_puts == 0

    # Verify Linux FIEMAP confirms physical extent sharing (true zero-copy reflink!).
    assert files_share_physical_extents(src, put.path) is True

    # Deduplication hit on second put.
    put2 = cas.put_file(src)
    assert put2.deduplicated is True
    assert put2.method == "existing"
    assert cas.stats.dedup_hits == 1

    # Verify CoW isolation: mutating source does NOT alter immutable CAS object!
    with src.open("r+b") as fh:
        fh.seek(0)
        fh.write(b"MUTATED-SOURCE-HEADER")
    cas_sha_after, cas_size_after = stream_sha256(put.path)
    assert cas_sha_after == expected_sha
    assert cas_size_after == total_target

    # Materialize out of CAS via FICLONE on Btrfs.
    out = btrfs_tmpdir / "materialized.npz"
    mat_method = cas.materialize(expected_sha, out, writable=True)
    assert mat_method == "ficlone"
    assert files_share_physical_extents(put.path, out) is True
    assert stream_sha256(out) == (expected_sha, total_target)


def test_cas_fallbacks_and_cross_fs_copy(btrfs_tmpdir: Path, tmp_path: Path) -> None:
    cas = CasStore(btrfs_tmpdir / "pf-state")
    cas.ensure_initialized()

    # Cross-filesystem put (/tmp tmpfs -> Btrfs CAS): FICLONE fails with EXDEV and falls back cleanly to copy.
    tmp_src = tmp_path / "cross_fs.bin"
    payload = b"\x89PNG\r\n\x1a\n" + b"x" * 16384
    tmp_src.write_bytes(payload)
    put_xdev = cas.put_file(tmp_src)
    assert put_xdev.method == "copy"
    assert cas.read_bytes(put_xdev.sha256) == payload

    # Same-fs fallback with prefer_reflink=False: immutable_src uses hardlink, mutable uses copy.
    imm = btrfs_tmpdir / "immutable.bin"
    imm.write_bytes(b"immutable-artifact-bytes")
    put_hl = cas.put_file(imm, immutable_src=True, prefer_reflink=False)
    assert put_hl.method == "hardlink"
    assert imm.stat().st_ino == put_hl.path.stat().st_ino

    mut = btrfs_tmpdir / "mutable.bin"
    mut.write_bytes(b"mutable-artifact-bytes")
    put_cp = cas.put_file(mut, immutable_src=False, prefer_reflink=False)
    assert put_cp.method == "copy"
    assert mut.stat().st_ino != put_cp.path.stat().st_ino

    # Materialize fallback to tmpfs (cross-fs) falls back cleanly to copy.
    out_tmp = tmp_path / "out.bin"
    assert cas.materialize(put_xdev.sha256, out_tmp, writable=True) == "copy"
    assert out_tmp.read_bytes() == payload


def test_cas_gc_retains_referenced_and_frees_unreferenced(btrfs_tmpdir: Path) -> None:
    cas = CasStore(btrfs_tmpdir / "pf-state")
    cas.ensure_initialized()

    r1 = cas.put_bytes(b"trunk-published-artifact" * 100)
    r2 = cas.put_bytes(b"active-draft-artifact" * 100)
    r3 = cas.put_bytes(b"superseded-old-draft" * 100)
    assert set(cas.list_hashes()) == {r1.sha256, r2.sha256, r3.sha256}

    gc_res = cas.gc({r1.sha256, r2.sha256})
    assert gc_res.kept_objects == 2
    assert gc_res.removed_objects == 1
    assert gc_res.bytes_freed == r3.size
    assert set(cas.list_hashes()) == {r1.sha256, r2.sha256}
    assert cas.contains(r1.sha256)
    assert cas.contains(r2.sha256)
    assert not cas.contains(r3.sha256)
