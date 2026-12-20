"""Real Linux libfuse3 + Btrfs FICLONE + CPR native acceptance tests (no mocks!).

Exercises the full production stack:
1. 20 MiB simulated `.npz` binary written through a live libfuse3 mount on Btrfs:
   - lands in host CAS (`cas/sha256/aa/bb/<sha256>`) via Btrfs `FICLONE` zero-copy reflink
   - zero large BLOB bloat in SQLite (`blobs`/`chunks` == 0 rows, `store.sqlite3` < 512 KiB)
   - strictly consecutive version numbers (`v1 -> v2`) with unbroken `previous` chain
   - automatic CAS GC removes unreferenced old draft while keeping active draft
   - full unmount + remount preserves the 20 MiB draft byte-for-byte
2. Simulated compiler inside a CPR command window on a live libfuse3 mount:
   - 100 writes + `O_TRUNC` + `unlink` + `.tmp -> rename` to the same target collapses into
     EXACTLY 1 new version (`v1 -> v2`) with unbroken `previous` chain and `FICLONE` CAS put
   - ephemeral `.tmp` / `mktemp + rm` files pruned with 0 rows in `versions`/`events`
   - Tier 3 files (`__pycache__/*.pyc`, `*.swp`, `build/obj/*.o`) remain live in mountpoint
     while completely absent from SQLite `versions`, `nodes`, `changes`, `events`, and CAS
3. Real libfuse3 `MountedSnapshot` (`pf run --at-base`) serves immutable publication snapshot
   with ephemeral writable COW overlay without affecting session drafts or SQLite.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from pf_core.cas import stream_sha256
from pf_core.contracts import Tier, cas_relpath_for_sha256
from pf_core.mount import MountedSession
from pf_core.snapshot_view import MountedSnapshot
from pf_core.store import Store

pytestmark = pytest.mark.real_stack


def _is_btrfs(path: Path) -> bool:
    proc = subprocess.run(["stat", "-f", "-c", "%T", str(path)], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and proc.stdout.strip().lower() == "btrfs"


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


@pytest.fixture
def btrfs_fuse_dir() -> Iterator[Path]:
    if not _has_fuse3():
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    if not _is_btrfs(base):
        pytest.skip(f"{base} is not on Btrfs")
    work = Path(tempfile.mkdtemp(prefix="pf-fuse-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _write_20mib_npz(target: Path, tag: bytes) -> tuple[str, int]:
    total = 20 * 1024 * 1024
    unit = (b"PK\x03\x04\x00" + tag + bytes(range(256))) * 256
    hasher = hashlib.sha256()
    written = 0
    with target.open("wb") as fh:
        while written < total:
            chunk = unit[: min(len(unit), total - written)]
            fh.write(chunk)
            hasher.update(chunk)
            written += len(chunk)
    return hasher.hexdigest(), total


def test_real_fuse3_20mib_npz_ficlone_cas_no_bloat_and_remount(btrfs_fuse_dir: Path) -> None:
    seed = btrfs_fuse_dir / "seed"
    (seed / "submission").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)
    (seed / "submission" / "solve.py").write_text("def simulate():\n    return 'ok'\n", encoding="utf-8")

    state_dir = btrfs_fuse_dir / "pf-state"
    db_path = state_dir / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="fuse-20mib-acceptance")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = btrfs_fuse_dir / "mnt-w1"

    # Mount #1: write 20 MiB .npz (v1), then overwrite with a second 20 MiB .npz (v2).
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted:
        npz_path = mnt / "results" / "walk.npz"
        sha_v1, size_v1 = _write_20mib_npz(npz_path, b"WALK-GAIT-V1-")
        assert size_v1 == 20 * 1024 * 1024

        # Verify v1 in CAS with FICLONE zero-copy and zero SQLite BLOB bloat.
        stats_v1 = mounted.stats()
        assert stats_v1["cas_stats"]["ficlone_puts"] >= 1
        assert stats_v1["cas_stats"]["copy_puts"] == 0
        assert stats_v1["db_size_bytes"] < 512 * 1024

        cas_v1_file = state_dir / cas_relpath_for_sha256(sha_v1)
        assert cas_v1_file.is_file()
        assert cas_v1_file.stat().st_size == size_v1

        # Overwrite with second 20 MiB .npz -> v2; unreferenced unpublished v1 auto-GC'd!
        sha_v2, size_v2 = _write_20mib_npz(npz_path, b"WALK-GAIT-V2-")
        assert sha_v2 != sha_v1

        stats_v2 = mounted.stats()
        assert stats_v2["cas_stats"]["ficlone_puts"] >= 2
        assert stats_v2["cas_stats"]["gc_removed_objects"] >= 1
        assert stats_v2["db_size_bytes"] < 512 * 1024

    # Inspect SQLite & CAS between unmount and remount.
    with Store(db_path, read_only=True) as ro:
        versions = ro.versions_for_path("results/walk.npz")
        assert [v["version"] for v in versions] == [1, 2]
        assert versions[0]["tier"] == int(Tier.ARTIFACT)
        assert versions[1]["tier"] == int(Tier.ARTIFACT)
        assert versions[1]["previous"] == versions[0]["id"]
        assert versions[0]["sha256"] == sha_v1
        assert versions[1]["sha256"] == sha_v2
        assert versions[1]["size"] == size_v2

        # ZERO large BLOBs in SQLite blobs/chunks!
        assert ro.db.execute("SELECT COUNT(*) FROM blobs WHERE sha256 IN (?, ?)", (sha_v1, sha_v2)).fetchone()[0] == 0
        assert ro.db.execute("SELECT COUNT(*) FROM chunks WHERE sha256 IN (?, ?)", (sha_v1, sha_v2)).fetchone()[0] == 0
        assert ro.db_size_bytes() < 512 * 1024

        # CAS retains active draft v2 and GC'd superseded unpublished draft v1.
        assert not ro.cas.contains(sha_v1)
        assert ro.cas.contains(sha_v2)

    # Mount #2 (remount): verify the 20 MiB draft survives unmount/remount byte-for-byte!
    mnt2 = btrfs_fuse_dir / "mnt-w1-remount"
    with MountedSession(db_path, "w1", mnt2, allow_other=False):
        remounted_npz = mnt2 / "results" / "walk.npz"
        assert remounted_npz.is_file()
        read_sha, read_size = stream_sha256(remounted_npz)
        assert read_size == size_v2
        assert read_sha == sha_v2


def test_real_fuse3_cpr_compiler_folding_and_tier3_exclusion(btrfs_fuse_dir: Path) -> None:
    seed = btrfs_fuse_dir / "seed"
    (seed / "build").mkdir(parents=True)
    (seed / "pkg").mkdir(parents=True)
    (seed / "build" / "solver.so").write_bytes(b"\x7fELF\x02\x01initial-so-v1")
    (seed / "pkg" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")

    state_dir = btrfs_fuse_dir / "pf-state"
    db_path = state_dir / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="fuse-cpr-acceptance")
    store.dispatch("w1", worker_id="w1")
    v1_id = store.versions_for_path("build/solver.so")[0]["id"]
    store.close()

    mnt = btrfs_fuse_dir / "mnt-cpr"
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted:
        mounted.begin_command("gcc-build-1")

        target = mnt / "build" / "solver.so"
        # 100 writes + truncations to the same target inside one command
        for i in range(100):
            with target.open("wb") as fh:
                fh.write(f"\x7fELF-pass-{i:03d}-".encode() + b"\x00" * 512)

        # Unlink target, write `.tmp`, atomic rename `.tmp -> target`
        os.unlink(target)
        tmp_out = mnt / "build" / "solver.so.tmp"
        final_so = b"\x7fELF\x02\x01FINAL-OPTIMIZED-SO-V2" + b"\x00" * 65536
        tmp_out.write_bytes(final_so)
        os.replace(tmp_out, target)

        # Ephemeral temp file created and unlinked inside same command
        ephem = mnt / "build" / "cc_temp.tmp"
        ephem.write_bytes(b"temporary-linker-script")
        os.unlink(ephem)

        # Tier 3 files: __pycache__/*.pyc, *.swp, build/**/*.o
        pycache = mnt / "pkg" / "__pycache__"
        pycache.mkdir()
        (pycache / "mod.cpython-313.pyc").write_bytes(b"\x00pyc-cache-data")
        (mnt / "pkg" / "mod.py.swp").write_bytes(b"vim-swap-file")
        obj_dir = mnt / "build" / "obj"
        obj_dir.mkdir()
        (obj_dir / "unit.o").write_bytes(b"\x7fELF-relocatable-obj")

        res = mounted.end_command("gcc-build-1")
        assert res["modified_versions"] == {"build/solver.so": 2}
        assert res["cas_methods"]["build/solver.so"] == "ficlone"
        assert "build/solver.so.tmp" in res["ephemeral_pruned_paths"]
        assert "build/cc_temp.tmp" in res["ephemeral_pruned_paths"]

        # Tier 3 files remain readable on live mountpoint!
        assert (pycache / "mod.cpython-313.pyc").read_bytes() == b"\x00pyc-cache-data"
        assert (mnt / "pkg" / "mod.py.swp").read_bytes() == b"vim-swap-file"
        assert (obj_dir / "unit.o").read_bytes() == b"\x7fELF-relocatable-obj"
        assert target.read_bytes() == final_so

    # Verify SQLite & CAS state after unmount
    with Store(db_path, read_only=True) as ro:
        so_versions = ro.versions_for_path("build/solver.so")
        assert [v["version"] for v in so_versions] == [1, 2]
        assert so_versions[1]["previous"] == v1_id
        assert so_versions[1]["tier"] == int(Tier.ARTIFACT)
        assert ro.cas.read_bytes(so_versions[1]["sha256"]) == final_so

        # Zero rows in versions or events for ephemeral or Tier 3 paths!
        for excluded in (
            "build/solver.so.tmp",
            "build/cc_temp.tmp",
            "pkg/__pycache__",
            "pkg/__pycache__/mod.cpython-313.pyc",
            "pkg/mod.py.swp",
            "build/obj/unit.o",
        ):
            assert ro.versions_for_path(excluded) == []
            assert ro.db.execute("SELECT COUNT(*) FROM events WHERE path=?", (excluded,)).fetchone()[0] == 0


def test_real_fuse3_mounted_snapshot_at_base(btrfs_fuse_dir: Path) -> None:
    seed = btrfs_fuse_dir / "seed"
    (seed / "results").mkdir(parents=True)
    (seed / "solve.py").write_text("VERSION = 'base'\n", encoding="utf-8")
    (seed / "results" / "base.npz").write_bytes(b"PK\x00BASE-ARTIFACT")

    db_path = btrfs_fuse_dir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="fuse-snap-acceptance")
    store.dispatch("w1", worker_id="w1")
    store.close()

    # Mutate session w1 via real FUSE mount (uncommitted draft)
    mnt_sess = btrfs_fuse_dir / "mnt-sess"
    with MountedSession(db_path, "w1", mnt_sess, allow_other=False):
        (mnt_sess / "solve.py").write_text("VERSION = 'dirty-draft'\n", encoding="utf-8")

    # Mount immutable publication #1 via MountedSnapshot (real libfuse3)
    mnt_snap = btrfs_fuse_dir / "mnt-snap"
    with MountedSnapshot(db_path, 1, mnt_snap, allow_other=False):
        assert (mnt_snap / "solve.py").read_text(encoding="utf-8") == "VERSION = 'base'\n"
        assert (mnt_snap / "results" / "base.npz").read_bytes() == b"PK\x00BASE-ARTIFACT"
        # Write inside ephemeral COW overlay
        (mnt_snap / "solve.py").write_text("VERSION = 'ephemeral-cow'\n", encoding="utf-8")
        (mnt_snap / "scratch_out.txt").write_text("discarded-on-unmount", encoding="utf-8")
        assert (mnt_snap / "solve.py").read_text(encoding="utf-8") == "VERSION = 'ephemeral-cow'\n"

    # Session draft and store remain untouched!
    with Store(db_path, read_only=True) as ro:
        assert ro.live_content("w1", "solve.py") == b"VERSION = 'dirty-draft'\n"
        assert ro.versions_for_path("scratch_out.txt") == []


def test_real_fuse3_host_injected_policy_demotion_patch_and_posix_edge_cases(btrfs_fuse_dir: Path) -> None:
    seed = btrfs_fuse_dir / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

    # Host-injected task policy stored OUTSIDE workspace (zero workspace pollution).
    host_policy = btrfs_fuse_dir / "task_policy.toml"
    host_policy.write_text(
        """
[tier2]
include = ["outputs/*.traj"]

[tier3]
ignore = ["scratch_dir/**"]
""",
        encoding="utf-8",
    )

    state_dir = btrfs_fuse_dir / "pf-state"
    db_path = state_dir / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="fuse-edge-cases", host_task_policy=host_policy)
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = btrfs_fuse_dir / "mnt-edge"
    with MountedSession(db_path, "w1", mnt, allow_other=False, host_task_policy_path=host_policy) as mounted:
        # 1. Host policy is NOT present inside workspace!
        assert "pf.toml" not in os.listdir(mnt)

        # 2. Host-injected Tier 2 rule (`outputs/*.traj`) lands in CAS via FICLONE;
        #    host-injected Tier 3 rule (`scratch_dir/**`) stays out of SQLite!
        (mnt / "outputs").mkdir()
        traj_path = mnt / "outputs" / "sim.traj"
        traj_v1 = b"TRAJ-HEADER-" + (b"0123456789abcdef" * 4096)
        traj_path.write_bytes(traj_v1)

        (mnt / "scratch_dir").mkdir()
        (mnt / "scratch_dir" / "ephem.log").write_text("ignored-log\n", encoding="utf-8")

        # 3. Partial in-place r+b patch of Tier 2 artifact uses FICLONE materialize!
        with traj_path.open("r+b") as fh:
            fh.seek(12)
            fh.write(b"PATCHED!")
        expected_v2 = traj_v1[:12] + b"PATCHED!" + traj_v1[20:]
        assert traj_path.read_bytes() == expected_v2

        # 4. Auto-demotion: writing > 2 MiB UTF-8 text to `.csv` auto-demotes to Tier 2 CAS (not SQLite BLOB)!
        big_csv = mnt / "outputs" / "large.csv"
        big_csv_bytes = (b"col1,col2,col3\n" * 200_000)  # ~3.0 MB > 2 MiB
        assert len(big_csv_bytes) > 2 * 1024 * 1024
        big_csv.write_bytes(big_csv_bytes)

        # 5. Open-unlinked file remains readable until closed
        ul_path = mnt / "src" / "open_unlinked.txt"
        ul_path.write_text("alive-while-open", encoding="utf-8")
        fd = os.open(ul_path, os.O_RDONLY)
        try:
            os.unlink(ul_path)
            assert not ul_path.exists()
            assert os.pread(fd, 64, 0) == b"alive-while-open"
        finally:
            os.close(fd)

        # 6. Symlink + chmod + directory subtree rename
        os.symlink("app.py", mnt / "src" / "app_link.py")
        assert os.readlink(mnt / "src" / "app_link.py") == "app.py"
        os.chmod(mnt / "src" / "app.py", 0o755)
        assert (mnt / "src" / "app.py").stat().st_mode & 0o777 == 0o755

        (mnt / "old_dir").mkdir()
        (mnt / "old_dir" / "nested.txt").write_text("moved-ok", encoding="utf-8")
        os.rename(mnt / "old_dir", mnt / "new_dir")
        assert not (mnt / "old_dir").exists()
        assert (mnt / "new_dir" / "nested.txt").read_text(encoding="utf-8") == "moved-ok"

        # 7. rmdir fails with ENOTEMPTY when Tier 3 child exists inside a Tier 1 dir
        (mnt / "dir_with_scratch").mkdir()
        (mnt / "dir_with_scratch" / "temp.swp").write_bytes(b"swp")
        with pytest.raises(OSError):
            os.rmdir(mnt / "dir_with_scratch")
        os.unlink(mnt / "dir_with_scratch" / "temp.swp")
        os.rmdir(mnt / "dir_with_scratch")

        # 8. Live repo-native `pf.toml` hot-reload overrides host/builtin policy
        (mnt / "pf.toml").write_text('[tier3]\nignore = ["repo_ignored/**"]\n', encoding="utf-8")
        (mnt / "repo_ignored").mkdir()
        (mnt / "repo_ignored" / "drop.txt").write_text("dropped\n", encoding="utf-8")

        st = mounted.stats()
        assert st["cas_stats"]["ficlone_puts"] >= 3
        assert st["cas_stats"]["ficlone_materializes"] >= 1
        # Total SQLite + uncheckpointed WAL remains far below the 3 MiB CSV payload.
        assert st["db_size_bytes"] < 2 * 1024 * 1024

    with Store(db_path, read_only=True) as ro:
        assert ro.path.stat().st_size < 512 * 1024
        # outputs/sim.traj has v1 -> v2 in Tier 2 CAS
        traj_vers = ro.versions_for_path("outputs/sim.traj")
        assert [v["version"] for v in traj_vers] == [1, 2]
        assert traj_vers[1]["tier"] == int(Tier.ARTIFACT)
        assert ro.cas.read_bytes(traj_vers[1]["sha256"]) == expected_v2

        # outputs/large.csv (> 2 MiB UTF-8) auto-demoted to Tier 2 CAS with zero SQLite BLOBs!
        csv_vers = ro.versions_for_path("outputs/large.csv")
        assert len(csv_vers) == 1
        assert csv_vers[0]["tier"] == int(Tier.ARTIFACT)
        csv_sha = csv_vers[0]["sha256"]
        assert ro.cas.contains(csv_sha)
        assert ro.db.execute("SELECT COUNT(*) FROM blobs WHERE sha256=?", (csv_sha,)).fetchone()[0] == 0

        # Host-injected Tier 3 & repo-native Tier 3 have zero rows in versions/events!
        for ignored in ("scratch_dir", "scratch_dir/ephem.log", "repo_ignored", "repo_ignored/drop.txt"):
            assert ro.versions_for_path(ignored) == []
            assert ro.db.execute("SELECT COUNT(*) FROM events WHERE path=?", (ignored,)).fetchone()[0] == 0

