"""Tests for EphemeralSnapshotView leak/cache fixes and MountedSnapshot log redirection."""

from __future__ import annotations

import os
import shutil
import stat
import sys
import threading
from pathlib import Path

import pytest

from pf_core.snapshot_view import EphemeralSnapshotView, MountedSnapshot
from pf_core.store import Store, child_path

pytestmark = pytest.mark.real_stack


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


def _brute_force_dir_links(snap: EphemeralSnapshotView, key: str) -> int:
    entry = snap._lookup(key)
    if not stat.S_ISDIR(entry.mode):
        return 1
    subdirs = 0
    for name in snap.children(key):
        c = snap._lookup_or_none(child_path(key, name))
        if c is not None and stat.S_ISDIR(c.mode):
            subdirs += 1
    return 2 + subdirs


def _init_seed_store(tmp_path: Path, files: dict[str, bytes]) -> Path:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = seed / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="snap-perf-log-test")
    store.close()
    return db_path


def test_ephemeral_snapshot_1000x_mkdir_rename_rmdir_zero_leaks_and_exact_links(tmp_path: Path) -> None:
    db_path = _init_seed_store(
        tmp_path,
        {
            "lower_dir/keep.txt": b"keep\n",
            "lower_dir/sub/deep.txt": b"deep\n",
            "root_file.txt": b"root\n",
        },
    )
    with Store(db_path, read_only=True) as store, EphemeralSnapshotView(store, 1) as snap:
        assert snap.directory_links("/") == _brute_force_dir_links(snap, "/") == 3
        assert snap.directory_links("lower_dir") == _brute_force_dir_links(snap, "lower_dir") == 3
        assert snap.directory_links("lower_dir/sub") == _brute_force_dir_links(snap, "lower_dir/sub") == 2

        for i in range(1000):
            a = f"tmp_a_{i}"
            a_nested = f"{a}/nested"
            a_file = f"{a_nested}/item.txt"
            b = f"tmp_b_{i}"
            b_nested = f"{b}/nested"

            snap.mkdir(a, 0o755)
            snap.mkdir(a_nested, 0o755)
            fh = snap.create(a_file, 0o644)
            snap.release(fh)
            snap.unlink(a_file)

            assert snap.directory_links("/") == 4
            assert snap.directory_links(a) == 3
            assert snap.directory_links(a_nested) == 2

            snap.rename(a, b)
            assert a not in snap._dir_links_cache
            assert a_nested not in snap._dir_links_cache
            with pytest.raises(FileNotFoundError):
                snap.directory_links(a)
            with pytest.raises(FileNotFoundError):
                snap.directory_links(a_nested)

            assert snap.directory_links("/") == 4
            assert snap.directory_links(b) == 3
            assert snap.directory_links(b_nested) == 2

            snap.rmdir(b_nested)
            assert b_nested not in snap._dir_links_cache
            assert snap.directory_links(b) == 2

            snap.rmdir(b)
            assert b not in snap._dir_links_cache
            assert snap.directory_links("/") == 3

            if i % 100 == 0:
                assert snap.directory_links("/") == _brute_force_dir_links(snap, "/")
                assert snap.directory_links("lower_dir") == _brute_force_dir_links(snap, "lower_dir")

        assert len(snap._whiteouts) == 0
        assert len(snap._opaque_dirs) == 0
        assert snap.directory_links("/") == _brute_force_dir_links(snap, "/") == 3
        assert snap.directory_links("lower_dir") == _brute_force_dir_links(snap, "lower_dir") == 3
        assert set(snap._dir_links_cache.keys()).issubset({"/", "lower_dir", "lower_dir/sub"})


def test_ephemeral_snapshot_lower_dir_rename_overwrite_recreate_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _init_seed_store(
        tmp_path,
        {
            "lower_dir/sub/old.txt": b"old\n",
            "lower_dir/sib/x.txt": b"x\n",
            "other_lower/a.txt": b"a\n",
            "lower_file.txt": b"file\n",
        },
    )
    with Store(db_path, read_only=True) as store, EphemeralSnapshotView(store, 1) as snap:
        # 1. Verify O(1) cache hit on directory_links() and non-caching for files.
        assert snap.directory_links("lower_file.txt") == 1
        assert "lower_file.txt" not in snap._dir_links_cache

        assert snap.directory_links("lower_dir") == 4
        children_calls = 0
        orig_children = snap.children

        def counted_children(path: str) -> list[str]:
            nonlocal children_calls
            children_calls += 1
            return orig_children(path)

        monkeypatch.setattr(snap, "children", counted_children)
        assert snap.directory_links("lower_dir") == 4
        assert children_calls == 0
        monkeypatch.setattr(snap, "children", orig_children)

        # Populate nested cache entries.
        assert snap.directory_links("/") == 4
        assert snap.directory_links("lower_dir/sub") == 2
        assert snap.directory_links("lower_dir/sib") == 2
        assert snap.directory_links("other_lower") == 2

        # 2. Rename a lower dir to a brand-new path (not in _lower).
        snap.rename("other_lower", "moved_lower")
        assert "other_lower" in snap._whiteouts
        assert "other_lower/a.txt" not in snap._whiteouts
        assert "moved_lower" not in snap._opaque_dirs
        assert "other_lower" not in snap._dir_links_cache
        with pytest.raises(FileNotFoundError):
            snap.directory_links("other_lower")
        assert snap.directory_links("moved_lower") == _brute_force_dir_links(snap, "moved_lower") == 2
        assert snap.directory_links("/") == _brute_force_dir_links(snap, "/") == 4

        # 3. Rename it back onto its original _lower path.
        snap.rename("moved_lower", "other_lower")
        assert "other_lower" in snap._opaque_dirs
        assert "other_lower" not in snap._whiteouts
        assert "moved_lower" not in snap._whiteouts
        assert "moved_lower" not in snap._opaque_dirs
        assert snap.children("other_lower") == ["a.txt"]
        assert snap.directory_links("other_lower") == _brute_force_dir_links(snap, "other_lower") == 2

        # 4. Empty a lower dir and rename a non-lower nested dir OVER it.
        snap.unlink("lower_dir/sub/old.txt")
        snap.mkdir("fresh", 0o755)
        snap.mkdir("fresh/inner", 0o755)
        fh = snap.create("fresh/inner/new.txt", 0o644)
        snap.release(fh)
        assert snap.directory_links("fresh") == 3
        assert snap.directory_links("fresh/inner") == 2

        snap.rename("fresh", "lower_dir/sub")
        assert "fresh" not in snap._whiteouts
        assert "fresh" not in snap._opaque_dirs
        assert "fresh" not in snap._dir_links_cache
        assert "fresh/inner" not in snap._dir_links_cache
        assert "lower_dir/sub" in snap._opaque_dirs
        assert snap._lookup_or_none("lower_dir/sub/old.txt") is None
        assert snap._lookup_or_none("lower_dir/sub/inner/new.txt") is not None
        assert snap.directory_links("lower_dir") == _brute_force_dir_links(snap, "lower_dir") == 4
        assert snap.directory_links("lower_dir/sub") == _brute_force_dir_links(snap, "lower_dir/sub") == 3
        assert snap.directory_links("lower_dir/sub/inner") == _brute_force_dir_links(snap, "lower_dir/sub/inner") == 2

        # 5. Move lower_dir/sub away -> must discard from _opaque_dirs, whiteout lower_dir/sub,
        #    and invalidate cached descendant lower_dir/sub/inner.
        snap.rename("lower_dir/sub", "relocated")
        assert "lower_dir/sub" not in snap._opaque_dirs
        assert "lower_dir/sub" in snap._whiteouts
        assert "relocated" not in snap._opaque_dirs
        assert "lower_dir/sub" not in snap._dir_links_cache
        assert "lower_dir/sub/inner" not in snap._dir_links_cache
        assert snap._lookup_or_none("lower_dir/sub/old.txt") is None
        with pytest.raises(FileNotFoundError):
            snap.directory_links("lower_dir/sub")
        with pytest.raises(FileNotFoundError):
            snap.directory_links("lower_dir/sub/inner")
        assert snap.directory_links("lower_dir") == _brute_force_dir_links(snap, "lower_dir") == 3
        assert snap.directory_links("relocated") == _brute_force_dir_links(snap, "relocated") == 3
        assert snap.directory_links("relocated/inner") == _brute_force_dir_links(snap, "relocated/inner") == 2

        # 6. Recreate lower_dir/sub via mkdir -> lower old.txt must stay hidden!
        snap.mkdir("lower_dir/sub", 0o755)
        assert "lower_dir/sub" in snap._opaque_dirs
        assert "lower_dir/sub" not in snap._whiteouts
        assert snap.children("lower_dir/sub") == []
        assert snap.directory_links("lower_dir/sub") == _brute_force_dir_links(snap, "lower_dir/sub") == 2
        assert snap.directory_links("lower_dir") == _brute_force_dir_links(snap, "lower_dir") == 4

        # 7. Unlink lower_file.txt, mkdir same name, then rmdir -> no stale _opaque_dirs.
        snap.unlink("lower_file.txt")
        assert "lower_file.txt" in snap._whiteouts
        snap.mkdir("lower_file.txt", 0o755)
        assert "lower_file.txt" in snap._opaque_dirs
        assert snap.directory_links("/") == _brute_force_dir_links(snap, "/") == 6
        snap.rmdir("lower_file.txt")
        assert "lower_file.txt" not in snap._opaque_dirs
        assert "lower_file.txt" in snap._whiteouts
        assert snap.directory_links("/") == _brute_force_dir_links(snap, "/") == 5


def _parent_open_fd_targets() -> set[Path]:
    targets: set[Path] = set()
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.exists():
        return targets
    for entry in fd_dir.iterdir():
        try:
            targets.add(Path(os.readlink(entry)).resolve())
        except OSError:
            continue
    return targets


def test_mounted_snapshot_large_stderr_no_deadlock_and_log_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _has_fuse3():
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")

    db_path = _init_seed_store(
        tmp_path,
        {
            "hello.txt": b"hello-from-base\n",
            "dir_a/sub/file.txt": b"nested-base\n",
        },
    )
    upper_root = tmp_path / "upper-root"
    mnt_snap = tmp_path / "mnt-snap"

    # Wrapper executable that delegates to the real Python interpreter and injects
    # >160 KiB of stderr writes inside EphemeralSnapshotView.read() (exceeding Linux's
    # 64 KiB pipe buffer by >2.5x inside the single-threaded FUSE read callback).
    real_python = sys.executable
    helper_py = tmp_path / "noisy_snapshot_launcher.py"
    helper_py.write_text(
        """
import os
import sys
from pf_core import snapshot_view

_orig_read = snapshot_view.EphemeralSnapshotView.read
_emitted = False

def _noisy_read(self, fh, size, offset):
    global _emitted
    if not _emitted:
        _emitted = True
        chunk = (b"[snap-stderr-stress] " + b"X" * 100 + b"\\n")
        # Emit >160 KiB directly to stderr (fd 2) inside FUSE callback.
        payload = chunk * 1400
        os.write(2, payload)
        sys.stderr.write("STDERR_BURST_COMPLETE\\n")
        sys.stderr.flush()
    return _orig_read(self, fh, size, offset)

snapshot_view.EphemeralSnapshotView.read = _noisy_read

# Expect argv: [helper.py, "-m", "pf_core.snapshot_view", ...]
assert sys.argv[1:3] == ["-m", "pf_core.snapshot_view"], sys.argv
raise SystemExit(snapshot_view.main(sys.argv[3:]))
""".lstrip(),
        encoding="utf-8",
    )
    wrapper = tmp_path / "python_wrapper.sh"
    wrapper.write_text(
        f'#!/bin/sh\nexec "{real_python}" "{helper_py}" "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(wrapper))

    recorded_log_path: Path | None = None
    with MountedSnapshot(db_path, 1, mnt_snap, allow_other=False, upper_root=upper_root) as mounted:
        assert mounted.log_path is not None
        recorded_log_path = mounted.log_path
        assert recorded_log_path.exists()
        assert recorded_log_path.parent == upper_root.resolve()
        # Parent must have closed its log FD right after Popen.
        assert recorded_log_path.resolve() not in _parent_open_fd_targets()

        # Perform FUSE I/O on a bounded worker thread so any pipe deadlock fails fast instead of hanging.
        io_result: dict[str, object] = {}

        def _exercise_fuse() -> None:
            try:
                content = (mnt_snap / "hello.txt").read_bytes()
                (mnt_snap / "cow.txt").write_bytes(b"ephemeral-ok\n")
                cow_read = (mnt_snap / "cow.txt").read_bytes()
                (mnt_snap / "d1").mkdir()
                (mnt_snap / "d1" / "nested").mkdir()
                nlink_d1 = os.stat(mnt_snap / "d1").st_nlink
                os.rename(mnt_snap / "d1", mnt_snap / "d2")
                nlink_d2 = os.stat(mnt_snap / "d2").st_nlink
                (mnt_snap / "d2" / "nested").rmdir()
                nlink_d2_after = os.stat(mnt_snap / "d2").st_nlink
                (mnt_snap / "d2").rmdir()
                io_result["ok"] = (content, cow_read, nlink_d1, nlink_d2, nlink_d2_after)
            except BaseException as exc:
                io_result["exc"] = exc

        worker = threading.Thread(target=_exercise_fuse, daemon=True)
        worker.start()
        worker.join(timeout=10.0)
        assert not worker.is_alive(), "FUSE I/O deadlocked while emitting >128 KiB stderr"
        assert "exc" not in io_result, repr(io_result.get("exc"))
        assert io_result["ok"] == (b"hello-from-base\n", b"ephemeral-ok\n", 3, 3, 2)

        log_bytes = recorded_log_path.read_bytes()
        assert len(log_bytes) > 128 * 1024
        assert b"[snap-stderr-stress]" in log_bytes
        assert b"STDERR_BURST_COMPLETE" in log_bytes

    assert mounted.log_path is None
    assert recorded_log_path is not None
    assert not recorded_log_path.exists()
    assert list(upper_root.glob("*.log")) == []


def test_mounted_snapshot_premature_exit_includes_log_tail_and_cleans_up(tmp_path: Path) -> None:
    db_path = _init_seed_store(tmp_path, {"hello.txt": b"base\n"})
    upper_root = tmp_path / "upper-fail"
    mnt_nonempty = tmp_path / "mnt-nonempty"
    mnt_nonempty.mkdir(parents=True)
    # Non-empty mountpoint causes pf_core.snapshot_view to fail immediately during mount_snapshot().
    (mnt_nonempty / "blocker.txt").write_text("not empty\n", encoding="utf-8")

    snap = MountedSnapshot(db_path, 1, mnt_nonempty, allow_other=False, upper_root=upper_root)
    with pytest.raises(RuntimeError) as exc_info:
        snap.start()

    msg = str(exc_info.value)
    assert "pf_core.snapshot_view exited prematurely" in msg
    assert "mountpoint must be an empty directory" in msg
    assert snap.log_path is None
    assert list(upper_root.glob("*.log")) == []
