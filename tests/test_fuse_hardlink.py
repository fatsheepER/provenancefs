"""Unit and real libfuse3 tests for POSIX hard-link (`link(2)`) support across tiers."""

from __future__ import annotations

import errno
import os
import shutil
import stat
from pathlib import Path

import pytest

from pf_core.mount import MountedSession
from pf_core.snapshot_view import EphemeralSnapshotView
from pf_core.store import Store
from pf_core.view import View

pytestmark = pytest.mark.real_stack

_HAS_FUSE = shutil.which("fusermount3") is not None and Path("/dev/fuse").exists()


def _init_store(tmp_path: Path, *, policy: str = "") -> tuple[Store, Path]:
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "README.md").write_text("hello\n", encoding="utf-8")
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    policy_path: Path | None = None
    if policy:
        policy_path = tmp_path / "host_policy.toml"
        policy_path.write_text(policy, encoding="utf-8")
    store = Store.initialize(db_path, seed, origin="hardlink-test", host_task_policy=policy_path)
    return store, db_path


def test_view_link_tier1_tier2_scratch_shared_and_errors(tmp_path: Path) -> None:
    policy = """\
[derived]
include = ["artifacts/**"]

[ignore]
patterns = ["scratch/**"]

[shared]
paths = ["shared/*.txt", "shared/*.hard"]
"""
    store, _ = _init_store(tmp_path, policy=policy)
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")

        # 1. Tier 1 outside CPR: create file, link, verify mode/bytes/mtime and error cases.
        view.create("output", stat.S_IFDIR | 0o755, pid=1)
        fh = view.create("output/reconciliation.json", stat.S_IFREG | 0o640, pid=1, data=b'{"v":1}\n')
        view.release(fh, pid=1)
        src_row = view.node("output/reconciliation.json")

        view.link("output/reconciliation.backup", "output/reconciliation.json", pid=1)
        dst_row = view.node("output/reconciliation.backup")
        assert stat.S_IMODE(dst_row["mode"]) == 0o640
        assert dst_row["mtime_ns"] == src_row["mtime_ns"]
        assert store.read_version_bytes(int(dst_row["id"])) == b'{"v":1}\n'
        assert dst_row["sha256"] == src_row["sha256"]

        # EEXIST when target already exists or source == target.
        with pytest.raises(OSError) as exc_exists:
            view.link("output/reconciliation.backup", "output/reconciliation.json", pid=1)
        assert exc_exists.value.errno == errno.EEXIST

        with pytest.raises(OSError) as exc_self:
            view.link("output/reconciliation.json", "output/reconciliation.json", pid=1)
        assert exc_self.value.errno == errno.EEXIST

        # EPERM on directory hard link.
        with pytest.raises(OSError) as exc_dir:
            view.link("output-link", "output", pid=1)
        assert exc_dir.value.errno == errno.EPERM

        # ENOENT when source missing.
        with pytest.raises(OSError) as exc_missing:
            view.link("output/dst", "output/missing", pid=1)
        assert exc_missing.value.errno == errno.ENOENT

        # 2. Tier 2 derived CAS reuse.
        view.create("artifacts", stat.S_IFDIR | 0o755, pid=1)
        fh2 = view.create("artifacts/app.bin", stat.S_IFREG | 0o755, pid=1, data=b"\x00\x01\x02binary" * 32)
        view.release(fh2, pid=1)
        t2_src = view.node("artifacts/app.bin")
        view.link("artifacts/app.bin.bak", "artifacts/app.bin", pid=1)
        t2_dst = view.node("artifacts/app.bin.bak")
        assert t2_dst["tier"] == t2_src["tier"]
        assert t2_dst["sha256"] == t2_src["sha256"]
        assert stat.S_IMODE(t2_dst["mode"]) == 0o755

        # 3. Tier 3 Scratch -> Scratch true host hard link (st_nlink == 2, shared content).
        view.create("scratch", stat.S_IFDIR | 0o755, pid=1)
        fh3 = view.create("scratch/a.tmp", stat.S_IFREG | 0o644, pid=1, data=b"initial")
        view.release(fh3, pid=1)
        view.link("scratch/b.tmp", "scratch/a.tmp", pid=1)
        _, nlink_a = view.getattr_info("scratch/a.tmp")
        _, nlink_b = view.getattr_info("scratch/b.tmp")
        assert nlink_a == 2
        assert nlink_b == 2

        # 4. Shared -> Shared and Cross-tier (Shared -> Tier 1, Tier 1 -> Shared).
        view.create("shared", stat.S_IFDIR | 0o755, pid=1)
        fh4 = view.create("shared/item.txt", stat.S_IFREG | 0o644, pid=1, data=b"shared-data")
        view.release(fh4, pid=1)
        view.link("shared/item.hard", "shared/item.txt", pid=1)
        shared_src = store.shared_file_path("shared/item.txt")
        shared_dst = store.shared_file_path("shared/item.hard")
        assert shared_src.lstat().st_ino == shared_dst.lstat().st_ino
        assert shared_src.lstat().st_nlink == 2

        view.link("output/from_shared.txt", "shared/item.txt", pid=1)
        assert store.read_version_bytes(int(view.node("output/from_shared.txt")["id"])) == b"shared-data"

        view.link("shared/from_tier1.txt", "output/reconciliation.json", pid=1)
        assert store.shared_file_path("shared/from_tier1.txt").read_bytes() == b'{"v":1}\n'

        # 5. Symlink hard link.
        view.create("output/sym", stat.S_IFLNK | 0o777, pid=1, data=b"reconciliation.json")
        view.link("output/sym2", "output/sym", pid=1)
        assert view.readlink("output/sym2") == "reconciliation.json"
    finally:
        store.close()


def test_view_link_cpr_ephemeral_transactional_backup_and_dirty_link(tmp_path: Path) -> None:
    store, _ = _init_store(tmp_path)
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")

        # Seed an existing output file committed before the CPR command window.
        view.create("output", stat.S_IFDIR | 0o755, pid=1)
        fh = view.create("output/reconciliation.json", stat.S_IFREG | 0o640, pid=1, data=b'{"run":1}\n')
        view.release(fh, pid=1)

        # Simulate react-lead-form transactional backup inside a CPR command window:
        # link existing -> backup, stage new -> rename over target, then unlink backup!
        view.begin_command("cmd-txn-commit")
        view.create("output/.txn", stat.S_IFDIR | 0o700, pid=1)
        view.link("output/.txn/old-0", "output/reconciliation.json", pid=1)
        # Also test linking a file modified inside the SAME command window.
        fh_new = view.create("output/.txn/new-0", stat.S_IFREG | 0o640, pid=1, data=b'{"run":2}\n')
        view.release(fh_new, pid=1)
        view.link("output/dirty_copy.json", "output/.txn/new-0", pid=1)
        view.rename("output/.txn/new-0", "output/reconciliation.json", pid=1)
        view.unlink("output/.txn/old-0", pid=1)
        view.unlink("output/.txn", pid=1, directory=True)
        stats = view.end_command("cmd-txn-commit")

        # Ephemeral backup & temp dir must be pruned with zero leftover versions!
        assert stats.ephemeral_pruned_count >= 2
        assert store.versions_for_path("output/.txn/old-0") == []
        assert store.read_version_bytes(int(view.node("output/reconciliation.json")["id"])) == b'{"run":2}\n'
        assert store.read_version_bytes(int(view.node("output/dirty_copy.json")["id"])) == b'{"run":2}\n'
    finally:
        store.close()


def test_snapshot_view_link(tmp_path: Path) -> None:
    store, _ = _init_store(tmp_path)
    try:
        snap = EphemeralSnapshotView(store, publication=1)
        try:
            # Link lower-layer seed file.
            snap.link("README.bak", "README.md")
            fh = snap.open("README.bak", os.O_RDONLY)
            assert snap.read(fh, 100, 0) == b"hello\n"
            snap.release(fh)

            # Link upper-layer newly created file.
            fh_w = snap.create("fresh.txt", stat.S_IFREG | 0o640)
            snap.write(fh_w, b"upper-data", 0)
            snap.release(fh_w)
            snap.link("fresh.bak", "fresh.txt")
            fh_r = snap.open("fresh.bak", os.O_RDONLY)
            assert snap.read(fh_r, 100, 0) == b"upper-data"
            snap.release(fh_r)

            with pytest.raises(OSError) as exc_exists:
                snap.link("fresh.bak", "fresh.txt")
            assert exc_exists.value.errno == errno.EEXIST

            snap.mkdir("sub", 0o755)
            with pytest.raises(OSError) as exc_dir:
                snap.link("sub.bak", "sub")
            assert exc_dir.value.errno == errno.EPERM
        finally:
            snap.destroy()
    finally:
        store.close()


@pytest.mark.skipif(not _HAS_FUSE, reason="fusermount3 or /dev/fuse unavailable")
def test_real_libfuse3_hardlink_transactional_backup_and_rollback(tmp_path: Path) -> None:
    policy = """\
[ignore]
patterns = ["scratch/**"]
"""
    store, db_path = _init_store(tmp_path, policy=policy)
    store.dispatch("w1", worker_id="w1")
    store.close()

    mountpoint = tmp_path / "mnt-w1"
    ctl_sock = tmp_path / "w1.ctl.sock"

    with MountedSession(
        db_path,
        "w1",
        mountpoint,
        control_sock=ctl_sock,
        allow_other=False,
        host_task_policy_path=tmp_path / "host_policy.toml",
    ) as sess:
        out_dir = mountpoint / "output"
        out_dir.mkdir(mode=0o755)
        target = out_dir / "reconciliation.json"
        target.write_text('{"run": 1}\n', encoding="utf-8")
        os.chmod(target, 0o640)

        # 1. Real POSIX link(2) transactional backup + rollback over libfuse3 inside CPR window.
        sess.begin_command("cpr-rollback")
        txn = out_dir / ".lead-transaction-test"
        txn.mkdir(mode=0o700)
        backup = txn / "old-0"
        staged = txn / "new-0"
        os.link(target, backup)
        assert backup.read_text(encoding="utf-8") == '{"run": 1}\n'
        assert stat.S_IMODE(backup.lstat().st_mode) == 0o640

        # Duplicate hard link to same target must fail with EEXIST.
        with pytest.raises(FileExistsError):
            os.link(target, backup)

        # Hard link on a directory must fail with EPERM.
        with pytest.raises(PermissionError):
            os.link(out_dir, mountpoint / "output-hardlink")

        # Apply staged write, then simulate rollback by renaming backup back over target.
        staged.write_text('{"run": 2}\n', encoding="utf-8")
        os.replace(staged, target)
        assert target.read_text(encoding="utf-8") == '{"run": 2}\n'
        os.replace(backup, target)
        assert target.read_text(encoding="utf-8") == '{"run": 1}\n'
        assert stat.S_IMODE(target.lstat().st_mode) == 0o640
        txn.rmdir()
        sess.end_command("cpr-rollback")

        # 2. Successful commit with hard-link backup cleaned up afterwards.
        sess.begin_command("cpr-commit")
        txn2 = out_dir / ".lead-transaction-ok"
        txn2.mkdir(mode=0o700)
        backup2 = txn2 / "old-0"
        staged2 = txn2 / "new-0"
        os.link(target, backup2)
        staged2.write_text('{"run": 3}\n', encoding="utf-8")
        os.chmod(staged2, 0o640)
        os.replace(staged2, target)
        backup2.unlink()
        txn2.rmdir()
        sess.end_command("cpr-commit")
        assert target.read_text(encoding="utf-8") == '{"run": 3}\n'

        # 3. Scratch hard link over real libfuse3 preserves true shared inode / st_nlink == 2.
        scratch = mountpoint / "scratch"
        scratch.mkdir()
        sa = scratch / "a.txt"
        sb = scratch / "b.txt"
        sa.write_text("v1", encoding="utf-8")
        os.link(sa, sb)
        assert sa.lstat().st_nlink == 2
        assert sb.lstat().st_nlink == 2
        sa.write_text("v2", encoding="utf-8")
        assert sb.read_text(encoding="utf-8") == "v2"

    # Verify Store recorded clean state with no ephemeral backup versions.
    with Store(db_path) as check_store:
        assert check_store.versions_for_path("output/.lead-transaction-ok/old-0") == []
        versions = check_store.versions_for_path("output/reconciliation.json")
        assert check_store.read_version_bytes(int(versions[-1]["id"])) == b'{"run": 3}\n'
