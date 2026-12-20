"""Real Linux libfuse3 tests for Wave 2 Stage B `[shared]` virtual symlink redirection (W2-3).

Covers:
1. Two concurrent real `MountedSession`s (`w1`, `w2`) sharing `store.shared_dir`:
   - SQLite WAL true concurrency (persistent open connections, interleaved `BEGIN IMMEDIATE`
     + `INSERT`/`SELECT`, immediate cross-mount visibility, `journal_mode == "wal"`,
     `integrity_check == "ok"`, zero `disk I/O error`, zero deadlock).
   - Concurrent `O_APPEND` log writes from both mounts -> zero lost or corrupted lines.
2. Non-existent `[shared]` paths return `ENOENT` (never dangling symlinks), `O_CREAT|O_EXCL`
   succeeds once then fails with `EEXIST`, GNU `cp` (new & overwrite) succeeds cleanly,
   active `create()` window exposes `S_IFREG` (`SHARED_CREATE_INODE_BASE`) with zero `EIO`
   and transitions cleanly to `S_IFLNK` (`SHARED_INODE_BASE`) after `close()`.
3. All 4 `rename` quadrants (`shared->shared`, `shared->non_shared`, `non_shared->shared`
   from Tier 1 SQLite / CPR `_cmd` / Tier 3 scratch, `non_shared->non_shared`).
4. `unlink` on shared files vs refusing deletion of non-empty shared directories, plus safe
   `metadata()` (`utimens(AT_SYMLINK_NOFOLLOW)`, `chmod`) without SQLite queries.
5. Unpublished draft `pf.toml` adding `[shared]` during `begin_command`/`end_command` does
   NOT prematurely activate `[shared]`, late-promote guard skips promoted paths in
   `end_command()`, and `reload_policy()` / `PRAGMA data_version` invalidates caches.
6. `shared_target_prefix` plumbing (`View`, `MountedSession`, `--shared-target-prefix`) and
   world-writable `store.shared_dir` permission helper (`0o777` dirs, `| 0o666` files).
"""

from __future__ import annotations

import errno
import os
import shutil
import sqlite3
import stat
import subprocess
import threading
from pathlib import Path

import pytest

from pf_core.mount import MountedSession
from pf_core.publication import publish
from pf_core.store import Store
from pf_core.view import SHARED_CREATE_INODE_BASE, SHARED_INODE_BASE, View

pytestmark = pytest.mark.real_stack


def _assert_fuse3_available() -> None:
    assert shutil.which("fusermount3"), "fusermount3 must be installed for real libfuse3 tests"
    assert Path("/dev/fuse").exists(), "/dev/fuse must exist for real libfuse3 tests"


def _init_shared_store(tmp_path: Path, pf_toml: str, seed_files: dict[str, bytes] | None = None) -> Path:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    (seed / "pf.toml").write_text(pf_toml, encoding="utf-8")
    (seed / "src").mkdir(exist_ok=True)
    (seed / "src" / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (seed / "output").mkdir(exist_ok=True)
    for rel, content in (seed_files or {}).items():
        target = seed / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="w2-fuse-shared-test")
    store.dispatch("w1", worker_id="w1")
    store.dispatch("w2", worker_id="w2")
    store.close()
    return db_path


def test_real_fuse3_dual_mount_sqlite_wal_true_concurrency(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_shared_store(
        tmp_path,
        '[shared]\npaths = ["data/"]\n',
    )

    mnt1 = tmp_path / "mnt-w1"
    mnt2 = tmp_path / "mnt-w2"
    with (
        MountedSession(db_path, "w1", mnt1, allow_other=False),
        MountedSession(db_path, "w2", mnt2, allow_other=False),
    ):
        # Verify `data` is exposed as a virtual symlink with expected stat attributes on both mounts.
        for mnt in (mnt1, mnt2):
            data_link = mnt / "data"
            st = os.lstat(data_link)
            assert stat.S_ISLNK(st.st_mode)
            assert stat.S_IMODE(st.st_mode) == 0o777
            target = os.readlink(data_link)
            assert target == str(db_path.parent / "shared" / "data")
            assert st.st_size == len(os.fsencode(target))
            assert st.st_blocks == 0
            assert st.st_blksize == 4096
            assert SHARED_INODE_BASE <= st.st_ino < SHARED_CREATE_INODE_BASE

        # Both mounts open persistent SQLite connections without reconnecting.
        conn1 = sqlite3.connect(mnt1 / "data" / "erp.db", timeout=30.0, isolation_level=None)
        conn2 = sqlite3.connect(mnt2 / "data" / "erp.db", timeout=30.0, isolation_level=None)
        try:
            mode1 = conn1.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            assert str(mode1).lower() == "wal"
            conn1.execute("PRAGMA synchronous=NORMAL")
            conn2.execute("PRAGMA synchronous=NORMAL")
            conn1.execute("CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, writer TEXT NOT NULL, seq INTEGER NOT NULL)")

            # Verify conn2 sees WAL mode and schema immediately without reconnecting.
            mode2 = conn2.execute("PRAGMA journal_mode").fetchone()[0]
            assert str(mode2).lower() == "wal"
            assert conn2.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 0

            # Interleaved deterministic transactions across both persistent connections.
            for i in range(1, 21):
                conn1.execute("BEGIN IMMEDIATE")
                conn1.execute("INSERT INTO items(writer, seq) VALUES(?, ?)", ("w1", i))
                conn1.execute("COMMIT")

                # Immediately visible to w2 on its existing open connection!
                seen_by_w2 = conn2.execute("SELECT seq FROM items WHERE writer='w1' AND seq=?", (i,)).fetchone()
                assert seen_by_w2 == (i,)

                conn2.execute("BEGIN IMMEDIATE")
                conn2.execute("INSERT INTO items(writer, seq) VALUES(?, ?)", ("w2", i))
                conn2.execute("COMMIT")

                # Immediately visible to w1 on its existing open connection!
                seen_by_w1 = conn1.execute("SELECT seq FROM items WHERE writer='w2' AND seq=?", (i,)).fetchone()
                assert seen_by_w1 == (i,)

            # Also stress concurrent multi-threaded writers on separate mounts.
            errors: list[BaseException] = []

            def _worker_insert(path: Path, writer: str) -> None:
                c = sqlite3.connect(path, timeout=30.0, isolation_level=None)
                try:
                    c.execute("PRAGMA busy_timeout=30000")
                    for j in range(100, 150):
                        c.execute("BEGIN IMMEDIATE")
                        c.execute("INSERT INTO items(writer, seq) VALUES(?, ?)", (writer, j))
                        c.execute("COMMIT")
                except BaseException as exc:  # pragma: no cover - captured for assertion
                    errors.append(exc)
                finally:
                    c.close()

            t1 = threading.Thread(target=_worker_insert, args=(mnt1 / "data" / "erp.db", "t1"))
            t2 = threading.Thread(target=_worker_insert, args=(mnt2 / "data" / "erp.db", "t2"))
            t1.start()
            t2.start()
            t1.join(timeout=30.0)
            t2.join(timeout=30.0)
            assert not t1.is_alive() and not t2.is_alive()
            assert errors == []

            total_rows = conn1.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            assert total_rows == 40 + 100
            assert conn2.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 140
            assert conn1.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert conn2.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            conn1.close()
            conn2.close()

    # Zero SQLite rows in ProvenanceFS store for `[shared]` data/.
    with Store(db_path, read_only=True) as ro:
        assert ro.db.execute("SELECT COUNT(*) FROM nodes WHERE path = 'data' OR path LIKE 'data/%'").fetchone()[0] == 0
        assert ro.db.execute("SELECT COUNT(*) FROM changes WHERE path = 'data' OR path LIKE 'data/%'").fetchone()[0] == 0


def test_real_fuse3_dual_mount_concurrent_o_append_zero_lost_lines(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_shared_store(
        tmp_path,
        '[shared]\npaths = ["output/audit.log"]\n',
    )

    mnt1 = tmp_path / "mnt-w1"
    mnt2 = tmp_path / "mnt-w2"
    with (
        MountedSession(db_path, "w1", mnt1, allow_other=False),
        MountedSession(db_path, "w2", mnt2, allow_other=False),
    ):
        log1 = mnt1 / "output" / "audit.log"
        log2 = mnt2 / "output" / "audit.log"

        # Before creation, neither mount exposes a dangling symlink.
        assert not log1.exists()
        assert not log2.exists()

        # Seed initial creation cleanly, then hammer concurrent O_APPEND from both mounts.
        errors: list[BaseException] = []
        barrier = threading.Barrier(2)
        per_worker = 200

        def _append_worker(target: Path, tag: str) -> None:
            try:
                barrier.wait(timeout=10.0)
                for i in range(per_worker):
                    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
                    try:
                        os.write(fd, f"{tag}:{i:04d}\n".encode("ascii"))
                    finally:
                        os.close(fd)
            except BaseException as exc:  # pragma: no cover - captured for assertion
                errors.append(exc)

        t1 = threading.Thread(target=_append_worker, args=(log1, "w1"))
        t2 = threading.Thread(target=_append_worker, args=(log2, "w2"))
        t1.start()
        t2.start()
        t1.join(timeout=30.0)
        t2.join(timeout=30.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert errors == []

        lines1 = log1.read_text(encoding="utf-8").splitlines()
        lines2 = log2.read_text(encoding="utf-8").splitlines()
        host_lines = (db_path.parent / "shared" / "output" / "audit.log").read_text(encoding="utf-8").splitlines()
        assert lines1 == lines2 == host_lines
        expected = {f"w1:{i:04d}" for i in range(per_worker)} | {f"w2:{i:04d}" for i in range(per_worker)}
        assert len(lines1) == 2 * per_worker
        assert set(lines1) == expected


def test_real_fuse3_enoent_no_dangling_excl_cp_and_create_to_symlink_transition(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_shared_store(
        tmp_path,
        '[shared]\npaths = ["output/*.log"]\n',
    )

    mnt1 = tmp_path / "mnt-w1"
    mnt2 = tmp_path / "mnt-w2"
    with (
        MountedSession(db_path, "w1", mnt1, allow_other=False),
        MountedSession(db_path, "w2", mnt2, allow_other=False),
    ):
        target1 = mnt1 / "output" / "new.log"
        target2 = mnt2 / "output" / "new.log"

        # 1. Non-existent `[shared]` path returns ENOENT (never dangling symlink) & absent from readdir.
        with pytest.raises(FileNotFoundError) as exc_info:
            os.lstat(target1)
        assert exc_info.value.errno == errno.ENOENT
        with pytest.raises(FileNotFoundError):
            os.readlink(target1)
        assert "new.log" not in os.listdir(mnt1 / "output")

        # 2. O_CREAT | O_EXCL succeeds once; during open window it is S_IFREG with SHARED_CREATE_INODE_BASE (zero EIO).
        fd = os.open(target1, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
        try:
            os.write(fd, b"hello-create-window\n")
            lst_open = os.lstat(target1)
            fst_open = os.fstat(fd)
            assert stat.S_ISREG(lst_open.st_mode)
            assert lst_open.st_ino >= SHARED_CREATE_INODE_BASE
            assert fst_open.st_ino == lst_open.st_ino
            assert lst_open.st_size == len(b"hello-create-window\n")
            assert fst_open.st_size == len(b"hello-create-window\n")
            assert "new.log" in os.listdir(mnt1 / "output")

            # Opening a second fd on the same mount while still in create window shares refcnt cleanly.
            fd2 = os.open(target1, os.O_RDONLY)
            try:
                assert os.pread(fd2, 64, 0) == b"hello-create-window\n"
            finally:
                os.close(fd2)

            # Still S_IFREG while creator fd remains open.
            assert stat.S_ISREG(os.lstat(target1).st_mode)
        finally:
            os.close(fd)

        # 3. After close(), entry immediately transitions to S_IFLNK with SHARED_INODE_BASE (disjoint inode!).
        lst_after = os.lstat(target1)
        assert stat.S_ISLNK(lst_after.st_mode)
        assert stat.S_IMODE(lst_after.st_mode) == 0o777
        assert SHARED_INODE_BASE <= lst_after.st_ino < SHARED_CREATE_INODE_BASE
        assert lst_after.st_ino != lst_open.st_ino
        assert lst_after.st_blocks == 0
        assert lst_after.st_blksize == 4096
        link_target = os.readlink(target1)
        assert link_target == str(db_path.parent / "shared" / "output" / "new.log")
        assert lst_after.st_size == len(os.fsencode(link_target))
        assert target2.read_bytes() == b"hello-create-window\n"

        # 4. Second O_CREAT | O_EXCL fails with EEXIST on both mounts.
        for candidate in (target1, target2):
            with pytest.raises(FileExistsError) as exist_err:
                os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            assert exist_err.value.errno == errno.EEXIST

        # 5. GNU `cp` into non-existent shared path AND overwrite `cp` onto existing shared path both succeed.
        src_v1 = tmp_path / "src_v1.txt"
        src_v2 = tmp_path / "src_v2.txt"
        src_v1.write_text("gnu-cp-v1\n", encoding="utf-8")
        src_v2.write_text("gnu-cp-v2-overwrite\n", encoding="utf-8")
        cp_dst1 = mnt1 / "output" / "copied.log"
        cp_dst2 = mnt2 / "output" / "copied.log"

        res1 = subprocess.run(["cp", str(src_v1), str(cp_dst1)], capture_output=True, text=True, check=False)
        assert res1.returncode == 0, res1.stderr
        assert stat.S_ISLNK(os.lstat(cp_dst1).st_mode)
        assert cp_dst2.read_text(encoding="utf-8") == "gnu-cp-v1\n"

        res2 = subprocess.run(["cp", str(src_v2), str(cp_dst1)], capture_output=True, text=True, check=False)
        assert res2.returncode == 0, res2.stderr
        assert stat.S_ISLNK(os.lstat(cp_dst1).st_mode)
        assert cp_dst2.read_text(encoding="utf-8") == "gnu-cp-v2-overwrite\n"


def test_real_fuse3_four_quadrant_rename(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_shared_store(
        tmp_path,
        '[shared]\npaths = ["output/*.log"]\n',
        seed_files={
            "output/initial.log": b"seed-shared\n",
            "output/from_t1.txt": b"tier1-payload\n",
            "src/a.txt": b"normal-a\n",
        },
    )

    mnt1 = tmp_path / "mnt-w1"
    mnt2 = tmp_path / "mnt-w2"
    with (
        MountedSession(db_path, "w1", mnt1, allow_other=False) as mounted1,
        MountedSession(db_path, "w2", mnt2, allow_other=False),
    ):
        # Quadrant 1: shared -> shared
        os.replace(mnt1 / "output" / "initial.log", mnt1 / "output" / "moved.log")
        assert not (mnt1 / "output" / "initial.log").exists()
        assert stat.S_ISLNK(os.lstat(mnt1 / "output" / "moved.log").st_mode)
        assert (mnt2 / "output" / "moved.log").read_bytes() == b"seed-shared\n"

        # Quadrant 2: shared -> non_shared
        os.replace(mnt1 / "output" / "moved.log", mnt1 / "output" / "moved.bak")
        assert not (mnt1 / "output" / "moved.log").exists()
        assert not (db_path.parent / "shared" / "output" / "moved.log").exists()
        assert stat.S_ISREG(os.lstat(mnt1 / "output" / "moved.bak").st_mode)
        assert (mnt1 / "output" / "moved.bak").read_bytes() == b"seed-shared\n"
        # Not shared anymore, so w2 does not see w1's private tracked draft.
        assert not (mnt2 / "output" / "moved.bak").exists()

        # Quadrant 3a: non_shared (Tier 1 SQLite) -> shared
        os.replace(mnt1 / "output" / "from_t1.txt", mnt1 / "output" / "from_t1.log")
        assert not (mnt1 / "output" / "from_t1.txt").exists()
        assert stat.S_ISLNK(os.lstat(mnt1 / "output" / "from_t1.log").st_mode)
        assert (mnt2 / "output" / "from_t1.log").read_bytes() == b"tier1-payload\n"

        # Quadrant 3b: non_shared (CPR `_cmd` overlay, e.g. sed -i / atomic temp replace) -> shared
        mounted1.begin_command("cmd-atomic-shared")
        cpr_tmp = mnt1 / "output" / "atomic.tmp"
        cpr_tmp.write_bytes(b"cpr-atomic-payload\n")
        os.chmod(cpr_tmp, 0o755)
        os.replace(cpr_tmp, mnt1 / "output" / "from_t1.log")
        res = mounted1.end_command("cmd-atomic-shared")
        assert not cpr_tmp.exists()
        assert "output/from_t1.log" not in res["created_versions"]
        assert "output/from_t1.log" not in res["modified_versions"]
        assert stat.S_ISLNK(os.lstat(mnt1 / "output" / "from_t1.log").st_mode)
        assert (mnt2 / "output" / "from_t1.log").read_bytes() == b"cpr-atomic-payload\n"
        assert stat.S_IMODE(os.stat(db_path.parent / "shared" / "output" / "from_t1.log").st_mode) & 0o111

        # Quadrant 3c: non_shared (Tier 3 scratch) -> shared
        scratch_src = mnt1 / "output" / "scratch.swp"
        scratch_src.write_bytes(b"scratch-payload\n")
        os.replace(scratch_src, mnt1 / "output" / "from_scratch.log")
        assert not scratch_src.exists()
        assert stat.S_ISLNK(os.lstat(mnt1 / "output" / "from_scratch.log").st_mode)
        assert (mnt2 / "output" / "from_scratch.log").read_bytes() == b"scratch-payload\n"

        # Quadrant 4: non_shared -> non_shared
        os.replace(mnt1 / "src" / "a.txt", mnt1 / "src" / "b.txt")
        assert not (mnt1 / "src" / "a.txt").exists()
        assert stat.S_ISREG(os.lstat(mnt1 / "src" / "b.txt").st_mode)
        assert (mnt1 / "src" / "b.txt").read_bytes() == b"normal-a\n"


def test_real_fuse3_unlink_refuses_nonempty_shared_dir_and_metadata_safe(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_shared_store(
        tmp_path,
        '[shared]\npaths = ["data/", "output/*.log"]\n',
        seed_files={
            "data/keep.txt": b"do-not-lose\n",
            "output/temp.log": b"delete-me\n",
            "output/meta.log": b"touch-me\n",
        },
    )

    mnt1 = tmp_path / "mnt-w1"
    mnt2 = tmp_path / "mnt-w2"
    with (
        MountedSession(db_path, "w1", mnt1, allow_other=False),
        MountedSession(db_path, "w2", mnt2, allow_other=False),
    ):
        # 1. Unlinking a shared regular file works and disappears on both mounts.
        os.unlink(mnt1 / "output" / "temp.log")
        assert not (mnt1 / "output" / "temp.log").exists()
        assert not (mnt2 / "output" / "temp.log").exists()
        assert not (db_path.parent / "shared" / "output" / "temp.log").exists()

        # 2. Attempting to unlink or `rm -rf` a non-empty shared directory is refused!
        with pytest.raises(IsADirectoryError) as isdir_err:
            os.unlink(mnt1 / "data")
        assert isdir_err.value.errno == errno.EISDIR
        assert (db_path.parent / "shared" / "data" / "keep.txt").read_bytes() == b"do-not-lose\n"

        rm_res = subprocess.run(["rm", "-rf", str(mnt1 / "data")], capture_output=True, text=True, check=False)
        assert rm_res.returncode != 0
        assert (mnt2 / "data" / "keep.txt").read_bytes() == b"do-not-lose\n"

        # On Linux VFS, `rmdir` on a symlink (with or without trailing slash) fails with ENOTDIR,
        # leaving the shared directory and its contents untouched.
        for rmdir_target in (str(mnt1 / "data"), str(mnt1 / "data") + "/"):
            with pytest.raises(NotADirectoryError) as rmdir_err:
                os.rmdir(rmdir_target)
            assert rmdir_err.value.errno == errno.ENOTDIR
        assert (mnt2 / "data" / "keep.txt").read_bytes() == b"do-not-lose\n"

        # 3. `metadata()` (`utimens` with AT_SYMLINK_NOFOLLOW, `chmod`) succeeds cleanly on shared paths.
        meta_path = mnt1 / "output" / "meta.log"
        target_ns = 1_700_000_000_000_000_000
        os.utime(meta_path, ns=(target_ns, target_ns), follow_symlinks=False)
        os.chmod(meta_path, 0o640)
        assert stat.S_IMODE(os.stat(db_path.parent / "shared" / "output" / "meta.log").st_mode) == 0o640

    # 4. Direct View.unlink(directory=True) refuses non-empty shared dir and allows empty shared dir.
    with Store(db_path) as store:
        view = View(store, "w1")
        try:
            with pytest.raises(OSError) as direct_err:
                view.unlink("data", pid=100, directory=True)
            assert direct_err.value.errno == errno.ENOTEMPTY

            os.unlink(store.shared_file_path("data/keep.txt"))
            view.unlink("data", pid=100, directory=True)
            assert not store.shared_file_path("data").exists()
        finally:
            view.destroy()


def test_real_fuse3_draft_pf_toml_cannot_activate_shared_and_late_promote_guard(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_shared_store(
        tmp_path,
        '[tier3]\nignore = ["scratch_init/"]\n',
    )

    mnt1 = tmp_path / "mnt-w1"
    with MountedSession(db_path, "w1", mnt1, allow_other=False) as mounted1:
        # 1. Unpublished draft `pf.toml` adding `[shared]` during begin_command/end_command
        #    MUST NOT prematurely activate `[shared]`!
        mounted1.begin_command("cmd-draft-toml")
        (mnt1 / "pf.toml").write_text(
            '[tier3]\nignore = ["draft_tmp/"]\n\n[shared]\npaths = ["output/draft_shared.log"]\n',
            encoding="utf-8",
        )
        (mnt1 / "output" / "draft_shared.log").write_text("must-stay-tracked\n", encoding="utf-8")
        res = mounted1.end_command("cmd-draft-toml")

        assert "output/draft_shared.log" in res["created_versions"]
        assert stat.S_ISREG(os.lstat(mnt1 / "output" / "draft_shared.log").st_mode)
        assert not (db_path.parent / "shared" / "output" / "draft_shared.log").exists()

        # Subsequent writes to `output/draft_shared.log` ALSO remain tracked (not shared).
        (mnt1 / "output" / "draft_shared.log").write_text("still-tracked\n", encoding="utf-8")
        assert stat.S_ISREG(os.lstat(mnt1 / "output" / "draft_shared.log").st_mode)
        assert not (db_path.parent / "shared" / "output" / "draft_shared.log").exists()

        # 2. Late-promote guard: w1 begins a CPR command and writes `output/late.log`;
        #    peer w2 publishes trunk `pf.toml` promoting `output/late.log` to `[shared]`;
        #    when w1 calls end_command(), `output/late.log` MUST NOT be written to SQLite nodes/changes!
        mounted1.begin_command("cmd-late-promote")
        (mnt1 / "output" / "late.log").write_text("written-before-promote\n", encoding="utf-8")
        (mnt1 / "src" / "keep_tracked.py").write_text("OK = True\n", encoding="utf-8")

        with Store(db_path) as store:
            v2 = View(store, "w2")
            try:
                fh = v2.open("pf.toml", os.O_WRONLY | os.O_TRUNC, pid=200)
                v2.write(fh, b'[shared]\npaths = ["output/late.log"]\n', 0, pid=200)
                v2.release(fh, pid=200)
                v2.freeze_all()
                pub_res = publish(store, "w2", "promote output/late.log to [shared]")
                assert pub_res.state == "published"
            finally:
                v2.destroy()

        late_res = mounted1.end_command("cmd-late-promote")
        assert "src/keep_tracked.py" in late_res["created_versions"]
        assert "output/late.log" not in late_res["created_versions"]
        assert "output/late.log" not in late_res["modified_versions"]

        # After end_command, w1 sees `output/late.log` as `[shared]` (ENOENT until created in shared_dir).
        assert not (mnt1 / "output" / "late.log").exists()
        (mnt1 / "output" / "late.log").write_text("now-shared\n", encoding="utf-8")
        assert stat.S_ISLNK(os.lstat(mnt1 / "output" / "late.log").st_mode)
        assert (db_path.parent / "shared" / "output" / "late.log").read_text(encoding="utf-8") == "now-shared\n"

        # 3. Auto-refresh via PRAGMA data_version WITHOUT calling reload_policy():
        #    peer w2 publishes a new `[shared]` path `output/peer_promoted.log`;
        #    already-mounted w1 immediately sees it as a virtual symlink on the next lookup!
        with Store(db_path) as store:
            v2 = View(store, "w2")
            try:
                fh = v2.open("pf.toml", os.O_WRONLY | os.O_TRUNC, pid=201)
                v2.write(
                    fh,
                    b'[shared]\npaths = ["output/late.log", "output/peer_promoted.log"]\n',
                    0,
                    pid=201,
                )
                v2.release(fh, pid=201)
                v2.freeze_all()
                pub2 = publish(store, "w2", "add output/peer_promoted.log to [shared]")
                assert pub2.state == "published"
                peer_shared = store.shared_file_path("output/peer_promoted.log")
                peer_shared.parent.mkdir(parents=True, exist_ok=True)
                peer_shared.write_text("auto-refreshed-via-data-version\n", encoding="utf-8")
            finally:
                v2.destroy()

        # No mounted1.reload_policy() call — lookup must auto-refresh via _sync_cache()!
        assert stat.S_ISLNK(os.lstat(mnt1 / "output" / "peer_promoted.log").st_mode)
        assert (mnt1 / "output" / "peer_promoted.log").read_text(encoding="utf-8") == "auto-refreshed-via-data-version\n"

    with Store(db_path, read_only=True) as ro:
        assert (
            ro.db.execute("SELECT COUNT(*) FROM nodes WHERE session='w1' AND path='output/late.log'").fetchone()[0]
            == 0
        )
        assert (
            ro.db.execute("SELECT COUNT(*) FROM changes WHERE session='w1' AND path='output/late.log'").fetchone()[0]
            == 0
        )


def test_real_fuse3_shared_target_prefix_world_writable_and_reload_policy_invalidation(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_shared_store(
        tmp_path,
        '[shared]\npaths = ["data/", "output/*.log", "scripts/*.sh"]\n',
        seed_files={"output/prefixed.log": b"prefixed-data\n"},
    )

    # 1. `shared_target_prefix` plumbed through MountedSession -> CLI `--shared-target-prefix` -> serve -> View.
    mnt_prefixed = tmp_path / "mnt-prefix"
    container_prefix = "/e2e_workspace/pf-shared"
    with MountedSession(
        db_path,
        "w1",
        mnt_prefixed,
        allow_other=False,
        shared_target_prefix=container_prefix,
    ):
        link = mnt_prefixed / "output" / "prefixed.log"
        st = os.lstat(link)
        assert stat.S_ISLNK(st.st_mode)
        target = os.readlink(link)
        assert target == "/e2e_workspace/pf-shared/output/prefixed.log"
        assert st.st_size == len(b"/e2e_workspace/pf-shared/output/prefixed.log")
        assert st.st_blocks == 0
        assert st.st_blksize == 4096

        dir_link = mnt_prefixed / "data"
        assert os.readlink(dir_link) == "/e2e_workspace/pf-shared/data"

    # 2. World-writable `shared_dir` helper applies 0o777 to new subdirs and `| 0o666` to new files (preserving exec bits).
    shared_root = db_path.parent / "shared"
    os.chmod(shared_root, 0o777)

    mnt_perm = tmp_path / "mnt-perm"
    with MountedSession(db_path, "w1", mnt_perm, allow_other=False):
        (mnt_perm / "scripts").mkdir()
        # Non-executable shared file via create() -> 0o666
        fd1 = os.open(mnt_perm / "output" / "world.log", os.O_CREAT | os.O_RDWR, 0o640)
        os.write(fd1, b"world\n")
        os.close(fd1)
        assert stat.S_IMODE(os.stat(shared_root / "output" / "world.log").st_mode) == 0o666

        # Executable shared file via create() -> preserves exec bits (`(0o750 & 0o777) | 0o666 == 0o776` or `0o777` if 0o755)
        fd2 = os.open(mnt_perm / "scripts" / "run.sh", os.O_CREAT | os.O_RDWR, 0o755)
        os.write(fd2, b"#!/bin/sh\necho ok\n")
        os.close(fd2)
        assert stat.S_IMODE(os.stat(shared_root / "scripts").st_mode) == 0o777
        assert stat.S_IMODE(os.stat(shared_root / "scripts" / "run.sh").st_mode) == 0o777

        # Non-shared -> shared rename also applies world-writable helper
        tmp_sh = mnt_perm / "scripts" / "build.tmp"
        tmp_sh.write_bytes(b"#!/bin/sh\necho built\n")
        os.chmod(tmp_sh, 0o750)
        os.replace(tmp_sh, mnt_perm / "scripts" / "build.sh")
        assert stat.S_IMODE(os.stat(shared_root / "scripts" / "build.sh").st_mode) == 0o776

    # 3. `View.reload_policy()` clears caches and `_kernel_cached_version`, and PRAGMA data_version auto-refreshes.
    with Store(db_path) as store:
        view = View(store, "w1")
        try:
            row = view.node("src/app.py")
            view._kernel_cached_version[int(row["inode"])] = int(row["id"])
            assert "src/app.py" in view._node_by_path
            assert view._lookup_node_or_none("src/missing.py") is None
            assert "src/missing.py" in view._missing_paths

            view.reload_policy()
            assert view._node_by_path == {}
            assert view._missing_paths == set()
            assert view._kernel_cached_version == {}
        finally:
            view.destroy()
