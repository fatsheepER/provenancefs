"""Tests for WP-2 FUSE CPR O(N) performance, cache accuracy, ephemeral cap, and MountedSession logging."""

from __future__ import annotations

import errno
import inspect
import json
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from pf_core import publication as pub_mod
from pf_core.activity import ControlSockBoundary
from pf_core.mount import MountedSession, Workspace, send_control_request
from pf_core.store import Store
from pf_core.view import EPHEMERAL_PRUNED_CAP, MISSING_PATHS_CAP, View

pytestmark = pytest.mark.real_stack


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


@pytest.fixture
def fuse_work_dir() -> Iterator[Path]:
    if not _has_fuse3():
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pf-wp2-fuse-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _make_store_and_view(tmp_path: Path, seed_files: dict[str, str] | None = None) -> tuple[Store, View]:
    seed = tmp_path / "seed"
    seed.mkdir()
    files = seed_files or {
        "pkg/a.py": "x = 1\n",
        "pkg/d1/sub1/leaf/file.txt": "hello\n",
        "pkg/d1/sub2/other.txt": "world\n",
    }
    for rel, content in files.items():
        p = seed / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    db = tmp_path / "state" / "store.sqlite3"
    store = Store.initialize(db, seed, origin="test-wp2-fuse")
    store.dispatch("s1", worker_id="w1")
    return store, View(store, "s1")


def test_real_fuse3_cpr_500_ephemeral_dirs_linear_perf_and_o1_entries(fuse_work_dir: Path) -> None:
    """Real libfuse3 perf gate: 500x create+write(7 files)+rmtree temp dirs stays O(N) with O(1) _cmd.entries."""
    seed = fuse_work_dir / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")

    db_path = fuse_work_dir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="wp2-perf")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = fuse_work_dir / "mnt"
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted:
        cid = mounted.begin_command("cpr-perf-500")

        # Warm up FUSE mount & caches briefly (5 iterations) so cold startup noise does not skew first-100.
        for w in range(5):
            wdir = mnt / f"warmup-{w:02d}"
            wdir.mkdir()
            for j in range(7):
                (wdir / f"f{j}.txt").write_bytes(b"warm\n")
            shutil.rmtree(wdir)

        t_first_100 = 0.0
        t_last_100 = 0.0
        mid_cmd_entries = 0
        end_cmd_entries = 0

        for idx in range(500):
            t0 = time.perf_counter()
            case_dir = mnt / f"case-{idx:04d}"
            case_dir.mkdir()
            for j in range(7):
                (case_dir / f"file_{j}.txt").write_bytes(f"case-{idx}-file-{j}\n".encode())
            shutil.rmtree(case_dir)
            elapsed = time.perf_counter() - t0
            if idx < 100:
                t_first_100 += elapsed
            elif idx >= 400:
                t_last_100 += elapsed

            if idx == 250:
                mid_cmd_entries = mounted.stats()["cmd_entries"]
            elif idx == 499:
                end_cmd_entries = mounted.stats()["cmd_entries"]

        ratio = t_last_100 / max(t_first_100, 1e-9)
        assert mid_cmd_entries == 0, f"expected O(1) _cmd.entries mid-loop, got {mid_cmd_entries}"
        assert end_cmd_entries == 0, f"expected O(1) _cmd.entries end-loop, got {end_cmd_entries}"
        assert ratio < 1.5, (
            f"FUSE CPR O(N^2) regression: last_100={t_last_100:.4f}s vs first_100={t_first_100:.4f}s (ratio={ratio:.2f}x)"
        )

        res = mounted.end_command(cid)
        assert res["created_versions"] == {}
        assert res["modified_versions"] == {}
        assert res["deleted_versions"] == {}
        # 505 dirs * (1 dir + 7 files) = 4040 ephemeral paths (<= 4096 cap)
        assert res["ephemeral_pruned_count"] == 505 * 8
        assert len(res["ephemeral_pruned_paths"]) == min(505 * 8, EPHEMERAL_PRUNED_CAP)


def test_cpr_dir_rename_unlink_recreate_and_abort_cache_accuracy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _dir_links_by_path stays 100% accurate across CPR dir rename, descendant ops, recreate, cross-tier rename, and abort."""
    store, view = _make_store_and_view(tmp_path)
    try:
        # Warm caches for pkg, d1, d1/sub1, d1/sub1/leaf, d1/sub2.
        assert view.directory_links("/") == 3  # '.', '..', 'pkg'
        assert view.directory_links("pkg") == 3  # '.', '..', 'd1'
        assert view.directory_links("pkg/d1") == 4  # '.', '..', 'sub1', 'sub2'
        assert view.directory_links("pkg/d1/sub1") == 3  # '.', '..', 'leaf'
        assert view.directory_links("pkg/d1/sub1/leaf") == 2
        assert view.directory_links("pkg/d1/sub2") == 2
        assert view.children("pkg/d1") == ["sub1", "sub2"]
        assert len(view.children_entries("pkg/d1")) == 2

        cid = view.begin_command("cmd-dir-rename")

        # 1. Rename existing DB directory tree d1 -> d2 inside same parent.
        view.rename("pkg/d1", "pkg/d2", pid=100)
        assert view.directory_links("pkg") == 3
        assert view.directory_links("pkg/d2") == 4
        assert view.directory_links("pkg/d2/sub1") == 3
        assert view.directory_links("pkg/d2/sub1/leaf") == 2
        assert view.directory_links("pkg/d2/sub2") == 2
        with pytest.raises(OSError) as exc:
            view.directory_links("pkg/d1")
        assert exc.value.errno == errno.ENOENT

        # 2. Recreate mkdir(d1) at old path -> st_nlink must be 2, parent pkg must be 4!
        view.create("pkg/d1", stat.S_IFDIR | 0o755, pid=100)
        assert view.directory_links("pkg") == 4
        assert view.directory_links("pkg/d1") == 2
        assert view.children("pkg/d1") == []
        assert view.children_entries("pkg/d1") == []

        # 3. Create nested dir under recreated d1, move across parents to d2/sub2/moved.
        view.create("pkg/d1/inner", stat.S_IFDIR | 0o755, pid=100)
        assert view.directory_links("pkg/d1") == 3
        view.rename("pkg/d1/inner", "pkg/d2/sub2/moved", pid=100)
        assert view.directory_links("pkg/d1") == 2
        assert view.directory_links("pkg/d2/sub2") == 3
        assert view.directory_links("pkg/d2/sub2/moved") == 2

        # 4. Rename overwriting an existing empty directory in same parent -> parent nlink decrements by 1.
        view.create("pkg/d1/a", stat.S_IFDIR | 0o755, pid=100)
        view.create("pkg/d1/b", stat.S_IFDIR | 0o755, pid=100)
        assert view.directory_links("pkg/d1") == 4
        view.rename("pkg/d1/a", "pkg/d1/b", pid=100)
        assert view.directory_links("pkg/d1") == 3
        view.unlink("pkg/d1/b", pid=100, directory=True)
        assert view.directory_links("pkg/d1") == 2

        # 5. Cross-tier dir renames (Tier 1/2 -> Scratch and Scratch -> Tier 1/2) inside CPR.
        view.create("pkg/d1/t_dir", stat.S_IFDIR | 0o755, pid=100)
        assert view.directory_links("pkg/d1") == 3
        view.rename("pkg/d1/t_dir", "pkg/d1/__pycache__", pid=100)
        assert view.directory_links("pkg/d1") == 3  # now counts scratch __pycache__
        view.rename("pkg/d1/__pycache__", "pkg/d1/t_dir_back", pid=100)
        assert view.directory_links("pkg/d1") == 3
        view.unlink("pkg/d1/t_dir_back", pid=100, directory=True)
        assert view.directory_links("pkg/d1") == 2

        # 6. Verify getattr_info matches directory_links and detached files report st_nlink == 0.
        _, d2_nlink = view.getattr_info("pkg/d2")
        assert d2_nlink == 4
        fh = view.create("pkg/d1/detached.txt", stat.S_IFREG | 0o644, pid=100, data=b"keep-open")
        _, live_nlink = view.getattr_info(fh=fh)
        assert live_nlink == 1
        view.unlink("pkg/d1/detached.txt", pid=100)
        det_row, det_nlink = view.getattr_info(fh=fh)
        assert det_row["live_path"] is None
        assert det_nlink == 0
        ws = Workspace(view, os.getuid(), os.getgid())
        assert ws.getattr("", fh=fh)["st_nlink"] == 0
        view.release(fh, pid=100)

        view.end_command(cid)
        assert view._dir_links_by_path == {}
        assert view.directory_links("pkg") == 4
        assert view.directory_links("pkg/d1") == 2
        assert view.directory_links("pkg/d2") == 4
        assert view.directory_links("pkg/d2/sub2") == 3

        # 7. Step 2 abort in end_command() MUST clear _dir_links_by_path in finally: (no stale CPR cache!).
        assert view.directory_links("pkg") == 4
        cid2 = view.begin_command("cmd-abort")
        view.create("pkg/ghost_dir", stat.S_IFDIR | 0o755, pid=100)
        assert view.directory_links("pkg") == 5
        assert view._dir_links_by_path.get("pkg") == 5
        fh_t2 = view.create("pkg/fail.npz", stat.S_IFREG | 0o644, pid=100, data=b"PK\x00trigger-step2")
        view.release(fh_t2, pid=100)

        def _boom(*args: object, **kwargs: object) -> object:
            raise OSError(errno.ENOSPC, "simulated Step 2 CAS failure")

        monkeypatch.setattr(store, "ingest_tier2_file", _boom)
        with pytest.raises(OSError, match="simulated Step 2 CAS failure"):
            view.end_command(cid2)

        assert view.in_command is False
        assert view._dir_links_by_path == {}
        assert view.directory_links("pkg") == 4
    finally:
        view.destroy()
        store.close()


def test_ephemeral_pruned_cap_5000_files_and_bounded_uds_response(fuse_work_dir: Path) -> None:
    """5,000 create+unlink files in one command: pruned paths capped at 4096, exact count == 5000, UDS response bounded."""
    seed = fuse_work_dir / "seed"
    seed.mkdir()
    (seed / "base.txt").write_text("base\n", encoding="utf-8")

    db_path = fuse_work_dir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="wp2-ephem-cap")
    store.dispatch("w1", worker_id="w1")
    store.close()

    # In-process View test + real MountedSession UDS control response check.
    store_inproc = Store(db_path)
    try:
        view = View(store_inproc, "w1")
        try:
            cid = view.begin_command("ephem-5000-inproc")
            view.create("tmp_dir", stat.S_IFDIR | 0o755, pid=100)
            for i in range(5000):
                p = f"tmp_dir/f_{i:05d}.tmp"
                fh = view.create(p, stat.S_IFREG | 0o644, pid=100, data=b"x")
                view.release(fh, pid=100)
                view.unlink(p, pid=100)
            view.unlink("tmp_dir", pid=100, directory=True)

            assert view._cmd is not None
            assert len(view._cmd.entries) == 0
            assert len(view._cmd.children_by_parent) == 0
            assert len(view._cmd.pre) == 0

            res = view.end_command(cid)
            assert len(res.ephemeral_pruned_paths) == EPHEMERAL_PRUNED_CAP
            assert res.ephemeral_pruned_count == 5001  # 5000 files + tmp_dir
        finally:
            view.destroy()
    finally:
        store_inproc.close()

    # Real MountedSession UDS response check with 5,000 temp files created & deleted via libfuse3.
    mnt = fuse_work_dir / "mnt-cap"
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted:
        cid = mounted.begin_command("ephem-5000-fuse")
        for i in range(5000):
            p = mnt / f"e_{i:05d}.tmp"
            p.write_bytes(b"1")
            p.unlink()
        assert mounted.stats()["cmd_entries"] == 0
        raw_resp = send_control_request(mounted.control_sock, {"op": "end_command", "command_id": cid})
        assert raw_resp["ok"] is True
        result = raw_resp["result"]
        assert len(result["ephemeral_pruned_paths"]) == EPHEMERAL_PRUNED_CAP
        assert result["ephemeral_pruned_count"] == 5000
        encoded_bytes = len(json.dumps(raw_resp, ensure_ascii=False).encode("utf-8"))
        # Bounded well under 256 KiB even for 5,000+ ephemeral paths.
        assert encoded_bytes < 256 * 1024, f"UDS response too large: {encoded_bytes} bytes"


def test_mounted_session_over_128kib_stderr_zero_deadlock_and_mount_log(fuse_work_dir: Path) -> None:
    """Emit >128 KiB of logs/tracebacks in MountedSession daemon: zero pipe deadlock and full mount.log capture."""
    seed = fuse_work_dir / "seed"
    seed.mkdir()
    (seed / "hello.txt").write_text("hello\n", encoding="utf-8")

    db_path = fuse_work_dir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="wp2-stderr")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = fuse_work_dir / "mnt-log"
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted:
        assert mounted.log_path == db_path.parent / "sessions" / "w1" / "mount.log"
        assert mounted.log_path.exists()

        # Open a command and trigger 220 mismatched end_command calls -> logger.exception writes >160 KiB to mount.log.
        cid = mounted.begin_command("log-stress")
        pad = "Z" * 512
        for i in range(220):
            resp = send_control_request(
                mounted.control_sock,
                {"op": "end_command", "command_id": f"wrong-{i:04d}-{pad}"},
                timeout=5.0,
            )
            assert resp["ok"] is False
            assert "ValueError" in resp["error"]

        # Verify FUSE I/O and control socket remain completely responsive (zero 64 KiB pipe deadlock).
        out_file = mnt / "after_logs.txt"
        out_file.write_text("still alive after >128KiB stderr\n", encoding="utf-8")
        assert out_file.read_text(encoding="utf-8") == "still alive after >128KiB stderr\n"

        end_res = mounted.end_command(cid)
        assert end_res["created_versions"] == {"after_logs.txt": 1}

        log_size = mounted.log_path.stat().st_size
        assert log_size > 128 * 1024, f"expected >128 KiB in mount.log, got {log_size} bytes"
        log_text = mounted.log_path.read_text(encoding="utf-8", errors="replace")
        assert "Traceback (most recent call last):" in log_text
        assert "mismatched command_id" in log_text


def test_missing_paths_cap_open_handle_refcount_and_timeout_defaults(tmp_path: Path) -> None:
    """Verify _missing_paths cap, O(1) _open_file_handle_counts across remap, premature mount error tail, and timeout defaults."""
    # 1. Verify raised control socket timeout defaults.
    assert inspect.signature(send_control_request).parameters["timeout"].default == 120.0
    assert inspect.signature(ControlSockBoundary.__init__).parameters["timeout"].default == 120.0
    pub_src = inspect.getsource(pub_mod.freeze_boundary_if_possible)
    assert "timeout=60.0" in pub_src

    store, view = _make_store_and_view(tmp_path)
    try:
        # 2. _missing_paths cap at 16,384 via O(1) clear().
        for i in range(MISSING_PATHS_CAP + 250):
            assert view._lookup_node_or_none(f"nope_{i:05d}.txt") is None
        assert len(view._missing_paths) <= MISSING_PATHS_CAP
        assert len(view._missing_paths) == 250

        # 3. _open_file_handle_counts stays accurate across create, open, end_command remap, release.
        cid = view.begin_command("cmd-remap-fh")
        fh1 = view.create("pkg/live_open.txt", stat.S_IFREG | 0o644, pid=100, data=b"abc")
        temp_ino = view._handles[fh1].inode
        assert view._has_open_handles(temp_ino) is True
        fh2 = view.open("pkg/live_open.txt", os.O_RDONLY, pid=100)
        assert view._open_file_handle_counts[temp_ino] == 2

        view.end_command(cid)
        new_ino = view._handles[fh1].inode
        assert new_ino != temp_ino
        assert view._has_open_handles(temp_ino) is False
        assert view._has_open_handles(new_ino) is True
        assert view._open_file_handle_counts[new_ino] == 2

        view.release(fh1, pid=100)
        assert view._has_open_handles(new_ino) is True
        view.release(fh2, pid=100)
        assert view._has_open_handles(new_ino) is False
        assert new_ino not in view._open_file_handle_counts

        # 4. Single _sync_cache call per getattr_info.
        sync_calls = 0
        orig_sync = view._sync_cache

        def _count_sync() -> None:
            nonlocal sync_calls
            sync_calls += 1
            orig_sync()

        view._sync_cache = _count_sync  # type: ignore[method-assign]
        row, links = view.getattr_info("pkg")
        assert stat.S_ISDIR(row["mode"]) and links == 3
        assert sync_calls == 1
    finally:
        view.destroy()
        store.close()

    # 5. MountedSession premature startup failure reads mount.log tail into RuntimeError.
    bad_mnt = tmp_path / "bad_mnt"
    bad_sess = MountedSession(tmp_path / "state" / "store.sqlite3", "nonexistent_session", bad_mnt, allow_other=False)
    with pytest.raises(RuntimeError, match="exited prematurely") as exc_info:
        bad_sess.start()
    assert "mount.log" in str(exc_info.value)
    assert bad_sess.log_path.exists()
