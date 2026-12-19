"""P2 Dynamic Dependency Directory & Scratch I/O correctness and harness tests.

Covers:
1. Deterministic offline PEP 427 wheelhouse builder, non-Python awk commands, statistical
   optimization gate (`>=15%` median drop above noise, `<=5%` regression), Btrfs FIEMAP
   allocation accounting, and non-invasive `ViewProfiler` instrumentation.
2. Core dynamic scratch correctness (`View` + `Store` + `ActivityRecorder` + export):
   - Runtime `.venv` create, delete, and rebuild without EBUSY or SQLite/lineage pollution
     while explicitly tracked files are never missed.
   - Policy overrides (`pf.toml` negation `!.venv/tracked_manifest.txt`, `replace = true`,
     published `[shared]` precedence) and hot-reload invalidation.
   - Nested projects (`services/api/.venv`, `packages/web/node_modules`), symlinks (relative,
     dangling, dir), permissions (`0o755`, `0o644`, `0o600`, `0o444`), and exact manifest parity
     (content digests, modes, symlink targets) across `_copy_workspace_tree` & `materialize_pf_session`.
   - Cross-member (`w1` vs `w2`) isolation and `seed_scratch` COW isolation.
   - Multi-step snapshot immutability (old step-1 snapshots remain unchanged after step-2 mutations).
   - `--resume` session reattach preserving runtime-created `.venv` and tracked drafts.
3. Real Linux `libfuse3` + Btrfs verification (`test_real_fuse_*`).
4. Real offline Docker + `libfuse3` + `pf-trace` + Btrfs E2E verification (`test_real_docker_*`)
   for both Python offline venv and non-Python small-file containers.
"""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.cas import files_share_physical_extents, try_ficlone
from pf_core.contracts import Tier
from pf_core.mount import MountedSession, is_user_allow_other_enabled
from pf_core.observer import CommandObservation
from pf_core.publication import publish, sync
from pf_core.store import Store
from pf_core.view import View
from pf_runner.pf_runtime import copy_regular_file_reflink, materialize_pf_session
from pf_runner.single_agent import (
    _copy_workspace_tree,
    _init_git_single_workspace,
    _try_verified_fuse_scratch_ficlone,
)
from scripts.bench_dynamic_scratch import (
    DEFAULT_NONPYTHON_IMAGE_CANDIDATES,
    DEFAULT_PYTHON_IMAGE_CANDIDATES,
    build_nonpython_smallfile_commands,
    build_offline_wheelhouse,
    classify_sql_statement,
    collect_tree_manifest,
    count_sqlite_scratch_mentions,
    evaluate_optimization_gate,
    measure_pair_allocation,
    measure_tree_allocation,
    overlay_missing_seed_entries,
    resolve_local_image,
    run_single_workload_arm,
    summarize_samples,
    wrap_view_for_profiling,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
NATIVE_BIN_DIR = NATIVE_DIR / "build"


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


def _has_docker() -> bool:
    return (
        bool(shutil.which("docker"))
        and subprocess.run(["docker", "info"], capture_output=True, check=False).returncode == 0
    )


def _is_btrfs(path: Path) -> bool:
    proc = subprocess.run(["stat", "-f", "-c", "%T", str(path)], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and proc.stdout.strip().lower() == "btrfs"


def _has_local_image(candidates: tuple[str, ...]) -> bool:
    if not _has_docker():
        return False
    for img in candidates:
        if subprocess.run(["docker", "image", "inspect", img], capture_output=True, check=False).returncode == 0:
            return True
    return False


@pytest.fixture(scope="module")
def built_native_bins() -> Path:
    res = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"make failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    for name in ("pf", "board", "pf-fsop", "pf-trace"):
        assert (NATIVE_BIN_DIR / name).is_file(), f"missing built binary {name}"
    return NATIVE_BIN_DIR


@pytest.fixture
def btrfs_workdir() -> Iterator[Path]:
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pf-p2-dyn-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _write_view_file(view: View, relpath: str, data: str | bytes, *, mode: int = 0o644) -> None:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    pid = os.getpid()
    parts = relpath.split("/")[:-1]
    cur = ""
    for part in parts:
        cur = f"{cur}/{part}" if cur else part
        try:
            view.node(cur)
        except OSError:
            view.create(cur, stat.S_IFDIR | 0o755, pid)
    try:
        view.node(relpath)
        exists = True
    except OSError:
        exists = False
    if exists:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
        view.write(fh, raw, 0, pid)
        view.release(fh, pid)
        view.metadata(relpath, pid, permissions=mode)
    else:
        fh = view.create(relpath, stat.S_IFREG | mode, pid, raw)
        view.release(fh, pid)


def _read_view_file(view: View, relpath: str) -> bytes:
    pid = os.getpid()
    fh = view.open(relpath, os.O_RDONLY, pid)
    try:
        size = int(view.node(fh=fh)["size"])
        return view.read(fh, size, 0, pid)
    finally:
        view.release(fh, pid)


def _rmtree_view(view: View, rel_dir: str) -> None:
    pid = os.getpid()
    for child in list(view.children(rel_dir)):
        child_rel = f"{rel_dir}/{child}"
        row = view.node(child_rel)
        if stat.S_ISDIR(int(row["mode"])):
            _rmtree_view(view, child_rel)
        else:
            view.unlink(child_rel, pid, directory=False)
    view.unlink(rel_dir, pid, directory=True)


# ---------------------------------------------------------------------------
# 1. Measurement harness unit tests (offline wheelhouse, awk, stats, profiler)
# ---------------------------------------------------------------------------


def test_offline_wheelhouse_builder_is_deterministic_and_valid_pep427(tmp_path: Path) -> None:
    w1 = build_offline_wheelhouse(tmp_path / "wheels_a", scale="smoke")
    w2 = build_offline_wheelhouse(tmp_path / "wheels_b", scale="smoke")

    assert w1.package_count == 3
    assert w1.total_modules == 30
    assert w1.wheel_files == w2.wheel_files
    assert w1.wheelhouse_sha256 == w2.wheelhouse_sha256

    # Byte-for-byte deterministic wheel archives & valid PEP 427 RECORD digests.
    for name in w1.wheel_files:
        p1 = w1.wheel_dir / name
        p2 = w2.wheel_dir / name
        assert p1.read_bytes() == p2.read_bytes()

        with zipfile.ZipFile(p1, "r") as zf:
            names = set(zf.namelist())
            record_files = [n for n in names if n.endswith(".dist-info/RECORD")]
            assert len(record_files) == 1
            rec_text = zf.read(record_files[0]).decode("utf-8")
            rec_lines = [ln for ln in rec_text.splitlines() if ln.strip()]
            for ln in rec_lines:
                arc, digest_col, size_col = ln.split(",")
                assert arc in names
                if arc == record_files[0]:
                    assert digest_col == "" and size_col == ""
                    continue
                payload = zf.read(arc)
                expected_hash = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(
                    b"="
                ).decode("ascii")
                assert digest_col == expected_hash
                assert int(size_col) == len(payload)


def test_nonpython_awk_smallfile_commands_create_read_delete(tmp_path: Path) -> None:
    if not shutil.which("awk"):
        pytest.skip("host awk unavailable")
    cmds = build_nonpython_smallfile_commands(".cache/small_smoke", scale="smoke")
    assert cmds["expected_files"] == "500"

    p_create = subprocess.run(["/bin/sh", "-c", cmds["create"]], cwd=tmp_path, capture_output=True, text=True)
    assert p_create.returncode == 0, p_create.stderr
    assert "CREATED=500" in p_create.stdout

    p_read = subprocess.run(["/bin/sh", "-c", cmds["read"]], cwd=tmp_path, capture_output=True, text=True)
    assert p_read.returncode == 0, p_read.stderr
    assert "READ=500" in p_read.stdout

    p_del = subprocess.run(["/bin/sh", "-c", cmds["delete"]], cwd=tmp_path, capture_output=True, text=True)
    assert p_del.returncode == 0, p_del.stderr
    assert not (tmp_path / ".cache" / "small_smoke").exists()


def test_benchmark_stats_gate_and_allocation_accounting(btrfs_workdir: Path) -> None:
    s = summarize_samples([100.0, 102.0, 99.0, 101.0, 100.5])
    assert s["count"] == 5
    assert s["median"] == 100.5
    assert s["noise"] > 0.0

    # Target stage passing gate: >= 15% median drop, exceeds noise, >= 5 pairs.
    pass_target = evaluate_optimization_gate(
        [1000.0, 1010.0, 995.0, 1005.0, 1002.0],
        [800.0, 810.0, 795.0, 805.0, 802.0],
        is_target_stage=True,
    )
    assert pass_target["passed"] is True
    assert pass_target["speedup_pct"] >= 19.0
    assert pass_target["exceeds_noise"] is True

    # Target stage failing gate: < 15% speedup.
    fail_small = evaluate_optimization_gate(
        [1000.0, 1002.0, 998.0, 1001.0, 999.0],
        [920.0, 922.0, 918.0, 921.0, 919.0],
        is_target_stage=True,
    )
    assert fail_small["passed"] is False

    # Target stage failing gate: high run-to-run noise swamps 20% median drop.
    fail_noisy = evaluate_optimization_gate(
        [600.0, 800.0, 1000.0, 1300.0, 1500.0],
        [480.0, 640.0, 800.0, 1040.0, 1200.0],
        is_target_stage=True,
    )
    assert fail_noisy["passed"] is False
    assert fail_noisy["exceeds_noise"] is False

    # Target stage failing gate: fewer than 5 pairs.
    fail_few = evaluate_optimization_gate([1000.0, 1000.0, 1000.0], [700.0, 700.0, 700.0], is_target_stage=True)
    assert fail_few["passed"] is False

    # Non-target stage regression gate: <= 5% allowed, > 5% rejected.
    pass_nontarget = evaluate_optimization_gate(
        [100.0, 101.0, 99.0, 100.0, 100.0],
        [103.0, 104.0, 102.0, 103.0, 103.0],
        is_target_stage=False,
    )
    assert pass_nontarget["passed"] is True
    fail_nontarget = evaluate_optimization_gate(
        [100.0, 101.0, 99.0, 100.0, 100.0],
        [108.0, 109.0, 107.0, 108.0, 108.0],
        is_target_stage=False,
    )
    assert fail_nontarget["passed"] is False

    # Allocation & Btrfs FIEMAP extent-sharing accounting.
    src_dir = btrfs_workdir / "alloc_src"
    dst_copy = btrfs_workdir / "alloc_copy"
    dst_reflink = btrfs_workdir / "alloc_reflink"
    src_dir.mkdir()
    dst_copy.mkdir()
    dst_reflink.mkdir()
    payload = os.urandom(128 * 1024)
    (src_dir / "blob.bin").write_bytes(payload)
    shutil.copyfile(src_dir / "blob.bin", dst_copy / "blob.bin")

    alloc_single = measure_tree_allocation(src_dir, collect_extents=False)
    assert alloc_single["file_count"] == 1
    assert alloc_single["logical_bytes"] == 128 * 1024
    assert alloc_single["st_blocks_bytes"] >= 128 * 1024

    pair_copy = measure_pair_allocation(src_dir, dst_copy)
    assert pair_copy["shared_fiemap_bytes"] == 0

    with (src_dir / "blob.bin").open("rb") as f_s, (dst_reflink / "blob.bin").open("wb") as f_d:
        cloned = try_ficlone(f_s.fileno(), f_d.fileno())
    if _is_btrfs(btrfs_workdir) and cloned:
        pair_reflink = measure_pair_allocation(src_dir, dst_reflink)
        assert pair_reflink["shared_fiemap_bytes"] >= 128 * 1024
        assert pair_reflink["fiemap_dedup_ratio"] >= 0.99


def test_overlay_missing_seed_entries_restores_gitignored_venv_with_symlinks(tmp_path: Path) -> None:
    """Python 3.13 `venv` writes `.venv/.gitignore` = `*`; verify Git worktree gets identical seed `.venv`."""
    seed = tmp_path / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "app.py").write_text("X = 1\n", encoding="utf-8")
    (seed / ".venv" / "bin").mkdir(parents=True)
    (seed / ".venv" / ".gitignore").write_text("*\n", encoding="utf-8")
    py_real = seed / ".venv" / "bin" / "python3"
    py_real.write_text("#!/bin/sh\necho py\n", encoding="utf-8")
    os.chmod(py_real, 0o755)
    os.symlink("python3", seed / ".venv" / "bin" / "python")
    (seed / ".venv" / "lib").mkdir(parents=True)
    (seed / ".venv" / "lib" / "pkg.py").write_text("OK = True\n", encoding="utf-8")

    _, _, wt_dir = _init_git_single_workspace(tmp_path / "git-state", seed, slug="seed-overlay-test")
    # Without overlay, git add -A skips `.venv/` because `.venv/.gitignore` contains `*`.
    assert not (wt_dir / ".venv").exists()

    overlaid = overlay_missing_seed_entries(seed, wt_dir)
    assert ".venv" in overlaid
    assert (wt_dir / ".venv" / "bin" / "python").is_symlink()
    assert os.readlink(wt_dir / ".venv" / "bin" / "python") == "python3"
    assert (wt_dir / ".venv" / "lib" / "pkg.py").read_text(encoding="utf-8") == "OK = True\n"
    assert (wt_dir / "src" / "app.py").read_text(encoding="utf-8") == "X = 1\n"
    # Existing worktree `.git` metadata is untouched and manifest matches seed (minus `.git`).
    assert (wt_dir / ".git").exists()
    assert collect_tree_manifest(wt_dir, exclude_top_level_git=True) == collect_tree_manifest(seed)


def test_profiled_view_instrumentation_collects_lookup_and_sqlite_metrics(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

    db = tmp_path / "pf-state" / "store.sqlite3"
    with Store.initialize(db, seed, origin="p2-prof-unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        prof = wrap_view_for_profiling(view)
        prof.reset()

        _write_view_file(view, ".venv/lib/mod.py", "VAL = 42\n")
        assert _read_view_file(view, ".venv/lib/mod.py") == b"VAL = 42\n"
        assert "mod.py" in view.children(".venv/lib")

        snap = prof.snapshot()
        assert snap["view_methods"]["_lookup_node_or_none"]["count"] > 0
        assert snap["view_methods"]["_is_scratch_path"]["count"] > 0
        assert snap["sqlite"]["total_queries"] > 0
        assert snap["sqlite"]["by_category"].get("pragma_data_version", 0) > 0
        assert classify_sql_statement("PRAGMA data_version") == "pragma_data_version"
        assert classify_sql_statement("SELECT id FROM nodes WHERE path = ?") == "nodes_select"
        view.destroy()


# ---------------------------------------------------------------------------
# 2. Core dynamic scratch correctness tests (View + Store + Export)
# ---------------------------------------------------------------------------


def test_dynamic_scratch_delete_rebuild_and_zero_lineage_in_view(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "app.py").write_text("V = 1\n", encoding="utf-8")

    db = tmp_path / "pf-state" / "store.sqlite3"
    with Store.initialize(db, seed, origin="p2-dyn-del") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        pid = os.getpid()

        # Command 1: Create runtime `.venv/` (with executable, read-only, symlink) AND edit tracked `src/app.py`.
        s1 = rec.begin_activity("python3 -m venv .venv && edit src/app.py", ".")
        _write_view_file(view, ".venv/bin/python", "#!/bin/sh\necho py\n", mode=0o755)
        _write_view_file(view, ".venv/lib/pkg/mod.py", "X = 1\n", mode=0o644)
        _write_view_file(view, ".venv/lib/pkg/ro.txt", "readonly\n", mode=0o444)
        view.create(".venv/bin/python3", stat.S_IFLNK | 0o777, pid, b"python")
        _write_view_file(view, "src/app.py", "V = 2\n", mode=0o644)
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/app.py", ".venv/lib/pkg/mod.py"),
                write_paths=(".venv/bin/python", ".venv/lib/pkg/mod.py", "src/app.py"),
                exit_code=0,
            ),
        )

        # Command 2: Delete `.venv/` completely and rebuild with new content.
        s2 = rec.begin_activity("rm -rf .venv && rebuild .venv", ".")
        _rmtree_view(view, ".venv")
        assert ".venv" not in view.children("/")
        _write_view_file(view, ".venv/lib/pkg/mod.py", "X = 2\n", mode=0o644)
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=(".venv/lib/pkg/mod.py",),
                write_paths=(".venv/lib/pkg/mod.py",),
                exit_code=0,
            ),
        )

        assert _read_view_file(view, ".venv/lib/pkg/mod.py") == b"X = 2\n"
        assert _read_view_file(view, "src/app.py") == b"V = 2\n"

        # Scratch MUST NOT add versions, nodes, events, or activity lineage.
        assert count_sqlite_scratch_mentions(db, ".venv") == {}
        # Explicitly tracked file MUST NOT be missed.
        assert len(store.versions_for_path("src/app.py")) == 2
        writes = store.db.execute(
            "SELECT path FROM pf_activity_writes WHERE path = 'src/app.py'"
        ).fetchall()
        assert len(writes) == 1
        view.destroy()


def test_dynamic_scratch_policy_override_negation_shared_and_hot_reload(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

    db = tmp_path / "pf-state" / "store.sqlite3"
    with Store.initialize(db, seed, origin="p2-policy-override") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")

        # Initially `.venv/` is fully ignored (Tier 3 scratch).
        _write_view_file(view, ".venv/cache.txt", "scratch-1\n")
        assert view.policy.classify_path(".venv/cache.txt").tier == Tier.SCRATCH
        assert count_sqlite_scratch_mentions(db, ".venv") == {}

        # Override 1: Repo `pf.toml` un-ignores `.venv/` directory and explicitly tracks
        # `.venv/tracked_manifest.txt` while keeping siblings ignored (standard gitignore semantics).
        _write_view_file(
            view,
            "pf.toml",
            '[tier3]\nignore = ["!.venv/", ".venv/*", "!.venv/tracked_manifest.txt"]\n',
        )
        view.freeze_all()
        assert view.policy.classify_path(".venv/tracked_manifest.txt").tier == Tier.SOURCE
        assert view.policy.classify_path(".venv/other.py").tier == Tier.SCRATCH

        _write_view_file(view, ".venv/tracked_manifest.txt", "pinned==1.0.0\n")
        _write_view_file(view, ".venv/other.py", "not_tracked = True\n")
        view.freeze_all()

        # Negated file IS tracked in SQLite; sibling file in `.venv/` stays pure scratch.
        assert store.live_content("w1", ".venv/tracked_manifest.txt") == b"pinned==1.0.0\n"
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path = '.venv/other.py'").fetchone()[0] == 0

        # Override 2: Published trunk `[shared]` takes precedence over Tier 3 scratch!
        _write_view_file(
            view,
            "pf.toml",
            '[tier3]\nignore = ["!.venv/", ".venv/*", "!.venv/tracked_manifest.txt"]\n'
            '[shared]\npaths = [".venv/shared_cfg.json"]\n',
        )
        view.freeze_all()
        pub = publish(store, "w1", "Enable shared cfg inside .venv", boundary=view)
        assert pub.state == "published"
        view.reload_policy()

        assert view.policy.is_shared(".venv/shared_cfg.json") is True
        _write_view_file(view, ".venv/shared_cfg.json", '{"ok": true}\n')
        assert (store.shared_dir / ".venv" / "shared_cfg.json").read_text(encoding="utf-8") == '{"ok": true}\n'
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path = '.venv/shared_cfg.json'").fetchone()[0] == 0

        # Override 3: `replace = true` removes builtin `.venv/` ignore entirely.
        _write_view_file(view, "pf.toml", '[tier3]\nreplace = true\nignore = ["*.tmp"]\n')
        view.freeze_all()
        assert view.policy.classify_path(".venv/fully_tracked.py").tier == Tier.SOURCE
        _write_view_file(view, ".venv/fully_tracked.py", "TRACKED = 1\n")
        view.freeze_all()
        assert store.live_content("w1", ".venv/fully_tracked.py") == b"TRACKED = 1\n"

        # Override 4: Removing overrides in `pf.toml` restores default scratch behavior.
        _write_view_file(view, "pf.toml", "[tier3]\nignore = []\n")
        view.freeze_all()
        assert view.policy.classify_path(".venv/new_after_reset.py").tier == Tier.SCRATCH
        view.destroy()


def test_exclusive_scratch_guardrails_negation_tier2_preexisting_and_zero_fd_leaks(tmp_path: Path) -> None:
    """Guardrail #1 & #2: whole-subtree proof, negation/tier2/pre-existing fallback, and zero dir_fd leaks."""
    seed = tmp_path / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

    db = tmp_path / "pf-state" / "store.sqlite3"
    fd_dir = Path("/proc/self/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else 0

    with Store.initialize(db, seed, origin="p2-guardrails") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        pid = os.getpid()

        # 1. Default policy (no `!`, no `[shared]`): runtime `.venv/` IS admitted to `_exclusive_scratch_dirs`.
        _write_view_file(view, ".venv/lib/mod.py", "A = 1\n")
        assert ".venv" in view._exclusive_scratch_dirs
        assert ".venv/lib" in view._exclusive_scratch_dirs

        # 2. Negation + `[tier2] include` under `.venv`: fast-path MUST disable & never miss tracked/tier2 files!
        _write_view_file(
            view,
            "pf.toml",
            '[tier3]\nignore = ["!.venv/", ".venv/*", "!.venv/keep.txt", "!.venv/model.bin"]\n'
            '[tier2]\ninclude = [".venv/model.bin"]\n',
        )
        view.freeze_all()
        assert view._exclusive_scratch_dirs == {}
        assert view._can_use_exclusive_scratch() is False

        _write_view_file(view, ".venv/keep.txt", "explicit-tier1\n")
        _write_view_file(view, ".venv/model.bin", b"\x00\x01\x02MODEL\xff" * 64)
        _write_view_file(view, ".venv/junk.pyc", b"\x00junk")
        view.freeze_all()

        assert view._exclusive_scratch_dirs == {}
        assert store.live_content("w1", ".venv/keep.txt") == b"explicit-tier1\n"
        model_vers = store.versions_for_path(".venv/model.bin")
        assert model_vers and int(model_vers[-1]["tier"]) == int(Tier.ARTIFACT)
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path = '.venv/junk.pyc'").fetchone()[0] == 0

        # 3. Reset `pf.toml` to default: `.venv/` NOW has pre-existing tracked nodes (`.venv/keep.txt`, `.venv/model.bin`)
        #    so `.venv` MUST NOT be admitted to `_exclusive_scratch_dirs` (tracked files stay visible & tracked!).
        _write_view_file(view, "pf.toml", "[tier3]\nignore = []\n")
        view.freeze_all()
        assert not view.node(".venv/keep.txt").get("is_scratch")
        assert ".venv" not in view._exclusive_scratch_dirs

        # 4. Separate pure-scratch tree (`.cache/deep/...`) IS admitted, bounded by LRU cap, and evicted cleanly
        #    on rmdir/rename/_clear_cache/destroy with ZERO leaked file descriptors!
        for i in range(12):
            _write_view_file(view, f".cache/d{i:03d}/f.txt", f"v={i}\n")
        assert ".cache" in view._exclusive_scratch_dirs
        assert ".cache/d000" in view._exclusive_scratch_dirs

        # Rename & delete cached dirs must evict cached dir_fds without EBUSY.
        view.rename(".cache/d000", ".cache/d000_renamed", pid)
        assert ".cache/d000" not in view._exclusive_scratch_dirs
        _rmtree_view(view, ".cache")
        assert not any(k == ".cache" or k.startswith(".cache/") for k in view._exclusive_scratch_dirs)

        view.destroy()
        assert view._exclusive_scratch_dirs == {}

    if fd_dir.is_dir():
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after <= fds_before, f"leaked file descriptors: before={fds_before}, after={fds_after}"


def test_export_ficlone_cow_isolation_and_symlink_escape_verification(
    btrfs_workdir: Path,
    tmp_path: Path,
) -> None:
    """Guardrail #2: Btrfs FICLONE shares extents with COW isolation; symlink escape & mismatches fall back."""
    # Part A: Btrfs FICLONE on host tree & `materialize_pf_session` + COW isolation.
    src = btrfs_workdir / "host_src"
    src.mkdir()
    payload = b"BTRFS-EXPORT-PAYLOAD-" * 4096
    (src / "big.bin").write_bytes(payload)
    os.chmod(src / "big.bin", 0o755)
    dst = btrfs_workdir / "host_dst"
    _copy_workspace_tree(src, dst)
    assert (dst / "big.bin").read_bytes() == payload
    assert stat.S_IMODE((dst / "big.bin").stat().st_mode) == 0o755
    if _is_btrfs(btrfs_workdir):
        assert files_share_physical_extents(src / "big.bin", dst / "big.bin")
        # COW isolation: mutating source does not alter exported copy.
        (src / "big.bin").write_bytes(b"MUTATED-" * 4096)
        assert (dst / "big.bin").read_bytes() == payload

    # Part B: Non-Btrfs fallback (`prefer_reflink=False` & tmpfs `/tmp`) and `< 4 KiB` inline threshold stay lossless.
    tmp_src = tmp_path / "t_src.bin"
    tmp_dst = tmp_path / "t_dst.bin"
    tmp_src.write_bytes(payload)
    cloned = copy_regular_file_reflink(tmp_src, tmp_dst, mode=0o640, size_bytes=len(payload), prefer_reflink=False)
    assert cloned is False
    assert tmp_dst.read_bytes() == payload
    assert stat.S_IMODE(tmp_dst.stat().st_mode) == 0o640

    small_src = btrfs_workdir / "small_inline.txt"
    small_dst = btrfs_workdir / "small_inline_dst.txt"
    small_src.write_bytes(b"small-inline-file\n")
    assert copy_regular_file_reflink(small_src, small_dst, mode=0o644, size_bytes=18, prefer_reflink=True) is False
    assert small_dst.read_bytes() == b"small-inline-file\n"
    empty_src = btrfs_workdir / "empty.txt"
    empty_dst = btrfs_workdir / "empty_dst.txt"
    empty_src.write_bytes(b"")
    assert copy_regular_file_reflink(empty_src, empty_dst, mode=0o644, size_bytes=0, prefer_reflink=True) is False
    assert empty_dst.read_bytes() == b""

    # Part C: `_try_verified_fuse_scratch_ficlone` rejects non-scratch inodes, mismatches, and symlink escapes!
    scratch_root = btrfs_workdir / "fake_scratch"
    scratch_root.mkdir()
    outside = btrfs_workdir / "outside_secret.txt"
    outside.write_bytes(b"OUTSIDE-SECRET" * 1024)
    os.symlink(outside, scratch_root / "escape.txt")
    real_file = scratch_root / "ok.bin"
    real_file.write_bytes(payload)
    real_st = os.lstat(real_file)

    # Non-scratch inode (e.g. tracked SQLite node st_ino=42 < SCRATCH_INODE_BASE) -> MUST reject!
    out_reject = btrfs_workdir / "out_reject.bin"
    assert _try_verified_fuse_scratch_ficlone(real_file, real_st, out_reject, scratch_root.resolve()) is False
    assert not out_reject.exists()

    # Symlink escaping scratch_root -> MUST reject even with a scratch-range inode!
    from types import SimpleNamespace

    from pf_core.view import SCRATCH_INODE_BASE

    esc_st = os.stat(outside)
    fake_vis_esc = SimpleNamespace(
        st_ino=SCRATCH_INODE_BASE + 1,
        st_mode=esc_st.st_mode,
        st_size=esc_st.st_size,
        st_mtime_ns=esc_st.st_mtime_ns,
    )
    assert (
        _try_verified_fuse_scratch_ficlone(
            scratch_root / "escape.txt",
            fake_vis_esc,  # type: ignore[arg-type]
            out_reject,
            scratch_root.resolve(),
        )
        is False
    )

    # Size mismatch -> MUST reject!
    fake_vis_mismatch = SimpleNamespace(
        st_ino=SCRATCH_INODE_BASE + 2,
        st_mode=real_st.st_mode,
        st_size=real_st.st_size + 1,
        st_mtime_ns=real_st.st_mtime_ns,
    )
    assert (
        _try_verified_fuse_scratch_ficlone(
            real_file,
            fake_vis_mismatch,  # type: ignore[arg-type]
            out_reject,
            scratch_root.resolve(),
        )
        is False
    )

    # Exact verified match on Btrfs -> succeeds via FICLONE and shares physical extents!
    fake_vis_ok = SimpleNamespace(
        st_ino=SCRATCH_INODE_BASE + 3,
        st_mode=real_st.st_mode,
        st_size=real_st.st_size,
        st_mtime_ns=real_st.st_mtime_ns,
    )
    ok_dst = btrfs_workdir / "out_ok.bin"
    res = _try_verified_fuse_scratch_ficlone(
        real_file,
        fake_vis_ok,  # type: ignore[arg-type]
        ok_dst,
        scratch_root.resolve(),
    )
    if _is_btrfs(btrfs_workdir):
        assert res is True
        assert ok_dst.read_bytes() == payload
        assert files_share_physical_extents(real_file, ok_dst)


def test_dynamic_scratch_nested_projects_symlinks_modes_and_export_parity(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "main.py").write_text("print('root')\n", encoding="utf-8")

    db = tmp_path / "pf-state" / "store.sqlite3"
    with Store.initialize(db, seed, origin="p2-nested") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        pid = os.getpid()

        # Nested projects + mixed tracked & scratch trees + special modes + symlinks.
        _write_view_file(view, "services/api/app.py", "APP = 1\n", mode=0o644)
        _write_view_file(view, "services/api/.venv/bin/cli", "#!/bin/sh\necho ok\n", mode=0o755)
        _write_view_file(view, "services/api/.venv/lib/mod.py", "MOD = 1\n", mode=0o644)
        _write_view_file(view, "services/api/.venv/lib/secret.key", "k=1\n", mode=0o600)
        _write_view_file(view, "services/api/.venv/lib/ro.dat", b"\x00\x01\xff" * 64, mode=0o444)
        view.create("services/api/.venv/bin/cli-link", stat.S_IFLNK | 0o777, pid, b"cli")
        view.create("services/api/.venv/bin/dangling", stat.S_IFLNK | 0o777, pid, b"missing_target")
        _write_view_file(view, "packages/web/node_modules/pkg/index.js", "module.exports = 1;\n", mode=0o644)
        view.create("packages/web/node_modules/pkg_link", stat.S_IFLNK | 0o777, pid, b"pkg")
        view.freeze_all()

        # Materialize via production `materialize_pf_session` and re-export via `_copy_workspace_tree`.
        mat_dir = tmp_path / "export-mat"
        snap = materialize_pf_session(db, "w1", mat_dir, exclude_top_level_git=True)
        assert snap.file_count >= 9

        copy_dir = tmp_path / "export-copy"
        _copy_workspace_tree(mat_dir, copy_dir, exclude_top_level_git=True)

        m_mat = collect_tree_manifest(mat_dir)
        m_copy = collect_tree_manifest(copy_dir)
        assert m_mat == m_copy

        assert m_mat["services/api/app.py"]["sha256"] == hashlib.sha256(b"APP = 1\n").hexdigest()
        assert m_mat["services/api/.venv/bin/cli"]["mode"] == "0o755"
        assert m_mat["services/api/.venv/lib/secret.key"]["mode"] == "0o600"
        assert m_mat["services/api/.venv/lib/ro.dat"]["mode"] == "0o444"
        assert m_mat["services/api/.venv/bin/cli-link"] == {"type": "symlink", "target": "cli"}
        assert m_mat["services/api/.venv/bin/dangling"] == {"type": "symlink", "target": "missing_target"}
        assert m_mat["packages/web/node_modules/pkg_link"] == {"type": "symlink", "target": "pkg"}

        assert count_sqlite_scratch_mentions(db, ".venv") == {}
        assert count_sqlite_scratch_mentions(db, "node_modules") == {}
        assert store.live_content("w1", "services/api/app.py") == b"APP = 1\n"
        view.destroy()


def test_dynamic_scratch_cross_member_isolation_and_resume(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "lib.py").write_text("X = 0\n", encoding="utf-8")
    (seed / "node_modules" / "seedpkg").mkdir(parents=True)
    (seed / "node_modules" / "seedpkg" / "index.js").write_text("exports.v = 0;\n", encoding="utf-8")

    db = tmp_path / "pf-state" / "store.sqlite3"
    with Store.initialize(db, seed, origin="p2-iso") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")

        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # Both workers create runtime `.venv` with distinct content and mutate seed `node_modules`.
        _write_view_file(v1, ".venv/marker.txt", "from-w1\n")
        _write_view_file(v2, ".venv/marker.txt", "from-w2\n")
        _write_view_file(v1, "node_modules/seedpkg/index.js", "exports.v = 1;\n")
        _write_view_file(v1, "src/lib.py", "X = 1\n")
        v1.freeze_all()

        # Publish w1 -> sync w2: tracked `src/lib.py` propagates, `.venv` and `node_modules` stay isolated!
        assert publish(store, "w1", "update lib", boundary=v1).state == "published"
        assert sync(store, "w2", boundary=v2).state == "synced"

        assert _read_view_file(v1, ".venv/marker.txt") == b"from-w1\n"
        assert _read_view_file(v2, ".venv/marker.txt") == b"from-w2\n"
        assert _read_view_file(v2, "node_modules/seedpkg/index.js") == b"exports.v = 0;\n"
        assert (store.seed_scratch_dir / "node_modules" / "seedpkg" / "index.js").read_text() == "exports.v = 0;\n"
        assert store.live_content("w2", "src/lib.py") == b"X = 1\n"

        # Delete `.venv` in w1 -> w2's `.venv` completely unaffected!
        _rmtree_view(v1, ".venv")
        assert ".venv" not in v1.children("/")
        assert _read_view_file(v2, ".venv/marker.txt") == b"from-w2\n"

        v1.destroy()
        v2.destroy()

    # Simulate `--resume`: reopen Store & View on existing `pf-state/` without reinitializing.
    with Store(db) as resumed_store:
        v2_resumed = View(resumed_store, "w2")
        assert _read_view_file(v2_resumed, ".venv/marker.txt") == b"from-w2\n"
        assert resumed_store.live_content("w2", "src/lib.py") == b"X = 1\n"
        _rmtree_view(v2_resumed, ".venv")
        _write_view_file(v2_resumed, ".venv/marker.txt", "rebuilt-after-resume\n")
        assert _read_view_file(v2_resumed, ".venv/marker.txt") == b"rebuilt-after-resume\n"
        assert count_sqlite_scratch_mentions(db, ".venv") == {}
        v2_resumed.destroy()


def test_dynamic_scratch_old_step_snapshots_unchanged_after_later_mutations(btrfs_workdir: Path) -> None:
    seed = btrfs_workdir / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "app.py").write_text("STEP = 1\n", encoding="utf-8")

    db = btrfs_workdir / "pf-state" / "store.sqlite3"
    with Store.initialize(db, seed, origin="p2-step-snap") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")

        # Step 1: create runtime `.venv` with large-ish files (triggers real Btrfs extents).
        step1_blob = b"STEP1-PAYLOAD-" * 4096
        _write_view_file(view, ".venv/lib/pkg.bin", step1_blob, mode=0o644)
        _write_view_file(view, ".venv/bin/tool", "#!/bin/sh\necho s1\n", mode=0o755)
        view.create(".venv/bin/tool-alias", stat.S_IFLNK | 0o777, os.getpid(), b"tool")
        view.freeze_all()

        step1_mat = btrfs_workdir / "steps" / "step-1-mat"
        step1_copy = btrfs_workdir / "steps" / "step-1-copy"
        materialize_pf_session(db, "w1", step1_mat, exclude_top_level_git=True)
        _copy_workspace_tree(step1_mat, step1_copy, exclude_top_level_git=True)

        manifest_step1_before = collect_tree_manifest(step1_mat)
        manifest_copy1_before = collect_tree_manifest(step1_copy)
        assert manifest_step1_before == manifest_copy1_before

        # Step 2: overwrite, delete, and rebuild `.venv` + modify tracked `src/app.py`.
        _write_view_file(view, "src/app.py", "STEP = 2\n", mode=0o644)
        _write_view_file(view, ".venv/lib/pkg.bin", b"STEP2-MUTATED-" * 4096, mode=0o644)
        _rmtree_view(view, ".venv")
        _write_view_file(view, ".venv/lib/pkg.bin", b"STEP2-REBUILT-" * 4096, mode=0o644)
        _write_view_file(view, ".venv/bin/tool", "#!/bin/sh\necho s2\n", mode=0o755)
        view.freeze_all()

        step2_mat = btrfs_workdir / "steps" / "step-2-mat"
        materialize_pf_session(db, "w1", step2_mat, exclude_top_level_git=True)

        # Old step-1 snapshots MUST be 100% unchanged!
        assert collect_tree_manifest(step1_mat) == manifest_step1_before
        assert collect_tree_manifest(step1_copy) == manifest_copy1_before
        assert (step1_mat / ".venv" / "lib" / "pkg.bin").read_bytes() == step1_blob
        assert (step2_mat / "src" / "app.py").read_text(encoding="utf-8") == "STEP = 2\n"
        assert (step2_mat / ".venv" / "lib" / "pkg.bin").read_bytes() == b"STEP2-REBUILT-" * 4096
        view.destroy()


# ---------------------------------------------------------------------------
# 3. Real Linux libfuse3 + Btrfs tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_fuse3(), reason="requires Linux libfuse3")
def test_real_fuse_dynamic_scratch_delete_rebuild_overrides_export_and_resume(
    btrfs_workdir: Path,
) -> None:
    seed = btrfs_workdir / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "main.py").write_text("VER = 1\n", encoding="utf-8")

    db = btrfs_workdir / "pf-state" / "store.sqlite3"
    with Store.initialize(db, seed, origin="p2-real-fuse") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")

    mp1 = btrfs_workdir / "pf-state" / "mounts" / "w1"
    step1_export_copy = btrfs_workdir / "step1-copy"
    step1_export_mat = btrfs_workdir / "step1-mat"

    with MountedSession(db, "w1", mp1, allow_other=False) as mounted:
        # 1. Create runtime `.venv`, nested project `subproj/.venv`, symlinks, permissions, and tracked edit.
        cid = mounted.begin_command("cmd-create-venv")
        (mp1 / ".venv" / "bin").mkdir(parents=True)
        (mp1 / ".venv" / "lib").mkdir(parents=True)
        tool = mp1 / ".venv" / "bin" / "runner"
        tool.write_text("#!/bin/sh\necho v1\n", encoding="utf-8")
        os.chmod(tool, 0o755)
        os.symlink("runner", mp1 / ".venv" / "bin" / "runner-link")
        blob = mp1 / ".venv" / "lib" / "data.bin"
        blob.write_bytes(b"FUSE-V1-" * 4096)
        os.chmod(blob, 0o600)

        (mp1 / "subproj" / ".venv" / "pkg").mkdir(parents=True)
        (mp1 / "subproj" / ".venv" / "pkg" / "mod.py").write_text("SUB = 1\n", encoding="utf-8")
        (mp1 / "src" / "main.py").write_text("VER = 2\n", encoding="utf-8")
        mounted.end_command(cid)

        # 2. Delete & rebuild `.venv` via real shell `rm -rf` -> MUST succeed with zero EBUSY!
        cid2 = mounted.begin_command("cmd-del-rebuild")
        rm_proc = subprocess.run(["rm", "-rf", str(mp1 / ".venv")], capture_output=True, text=True, check=False)
        assert rm_proc.returncode == 0, rm_proc.stderr
        assert not (mp1 / ".venv").exists()

        (mp1 / ".venv" / "bin").mkdir(parents=True)
        (mp1 / ".venv" / "lib").mkdir(parents=True)
        tool.write_text("#!/bin/sh\necho v2\n", encoding="utf-8")
        os.chmod(tool, 0o755)
        os.symlink("runner", mp1 / ".venv" / "bin" / "runner-link")
        blob.write_bytes(b"FUSE-V2-" * 4096)
        os.chmod(blob, 0o644)
        mounted.end_command(cid2)

        assert count_sqlite_scratch_mentions(db, ".venv") == {}

        # 3. Export via BOTH `_copy_workspace_tree` (live FUSE mountpoint) and `materialize_pf_session`.
        mounted.freeze()
        visible_manifest_step1 = collect_tree_manifest(mp1)
        _copy_workspace_tree(mp1, step1_export_copy, exclude_top_level_git=False)
        materialize_pf_session(db, "w1", step1_export_mat, exclude_top_level_git=True)

        assert collect_tree_manifest(step1_export_copy) == visible_manifest_step1
        assert collect_tree_manifest(step1_export_mat) == visible_manifest_step1
        if _is_btrfs(btrfs_workdir):
            scratch_blob = btrfs_workdir / "pf-state" / "sessions" / "w1" / "scratch" / ".venv" / "lib" / "data.bin"
            assert files_share_physical_extents(scratch_blob, step1_export_copy / ".venv" / "lib" / "data.bin")
            assert files_share_physical_extents(scratch_blob, step1_export_mat / ".venv" / "lib" / "data.bin")

        # 4. Policy override inside live FUSE: `pf.toml` un-ignores `.venv/` & tracks `.venv/keep.txt`!
        cid3 = mounted.begin_command("cmd-policy-override")
        (mp1 / "pf.toml").write_text(
            '[tier3]\nignore = ["!.venv/", ".venv/*", "!.venv/keep.txt"]\n',
            encoding="utf-8",
        )
        mounted.end_command(cid3)

        cid4 = mounted.begin_command("cmd-write-override")
        (mp1 / ".venv").mkdir(exist_ok=True)
        (mp1 / ".venv" / "keep.txt").write_text("tracked-via-override\n", encoding="utf-8")
        (mp1 / ".venv" / "lib").mkdir(parents=True, exist_ok=True)
        (mp1 / ".venv" / "lib" / "data.bin").write_bytes(b"FUSE-V3-" * 4096)
        mounted.end_command(cid4)

    # Verify old step-1 exports are 100% untouched after step-2/3 mutations!
    assert collect_tree_manifest(step1_export_copy) == visible_manifest_step1
    assert collect_tree_manifest(step1_export_mat) == visible_manifest_step1

    # Verify `.venv/keep.txt` IS tracked in SQLite while `.venv/lib/data.bin` & `subproj/.venv` are NOT.
    with Store(db) as store:
        assert store.live_content("w1", ".venv/keep.txt") == b"tracked-via-override\n"
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path LIKE '%data.bin%'").fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path LIKE 'subproj/.venv%'").fetchone()[0] == 0
        # Cross-member isolation: w2 sees neither w1's `.venv` nor w1's unpublished `src/main.py`.
        assert not (store.session_scratch_dir("w2") / ".venv").exists()
        assert store.live_content("w2", "src/main.py") == b"VER = 1\n"

    # 5. Simulate `--resume` remount on same `db` + session `w1`.
    mp1_resumed = btrfs_workdir / "mnt-parent-resumed" / "w1"
    with MountedSession(db, "w1", mp1_resumed, allow_other=False):
        assert (mp1_resumed / ".venv" / "keep.txt").read_text(encoding="utf-8") == "tracked-via-override\n"
        assert (mp1_resumed / ".venv" / "lib" / "data.bin").read_bytes() == b"FUSE-V3-" * 4096
        assert os.readlink(mp1_resumed / ".venv" / "bin" / "runner-link") == "runner"
        assert (mp1_resumed / "src" / "main.py").read_text(encoding="utf-8") == "VER = 2\n"

        # If on Btrfs, verify copy isolation between step1 export and resumed live scratch.
        if _is_btrfs(btrfs_workdir):
            with Store(db) as store:
                live_blob = store.session_scratch_dir("w1") / ".venv" / "lib" / "data.bin"
                assert not files_share_physical_extents(live_blob, step1_export_mat / ".venv" / "lib" / "data.bin")


# ---------------------------------------------------------------------------
# 4. Real offline Docker + libfuse3 + pf-trace + Btrfs E2E tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (_has_fuse3() and _has_docker()), reason="requires Linux libfuse3 and Docker")
@pytest.mark.skipif(
    not _has_local_image(DEFAULT_PYTHON_IMAGE_CANDIDATES),
    reason="requires local offline Python Docker image",
)
def test_real_docker_offline_python_venv_lifecycle_and_export(
    btrfs_workdir: Path,
    built_native_bins: Path,
) -> None:
    """Real offline Python container smoke run for both Git and PF (including profiled breakdown)."""
    py_image = resolve_local_image(None, DEFAULT_PYTHON_IMAGE_CANDIDATES, label="Python")
    np_image = resolve_local_image(None, DEFAULT_NONPYTHON_IMAGE_CANDIDATES, label="non-Python")
    wheel_info = build_offline_wheelhouse(btrfs_workdir / "wheels", scale="smoke")
    allow_other = is_user_allow_other_enabled()

    git_res = run_single_workload_arm(
        arm="git",
        workload="python_runtime",
        scale="smoke",
        work_root=btrfs_workdir,
        wheel_dir=wheel_info.wheel_dir,
        seed_template_dir=None,
        python_image=py_image,
        nonpython_image=np_image,
        native_bin_dir=built_native_bins,
        cpus=2.0,
        memory_mb=2048,
        allow_other=allow_other,
        profiled=False,
    )
    pf_res = run_single_workload_arm(
        arm="pf",
        workload="python_runtime",
        scale="smoke",
        work_root=btrfs_workdir,
        wheel_dir=wheel_info.wheel_dir,
        seed_template_dir=None,
        python_image=py_image,
        nonpython_image=np_image,
        native_bin_dir=built_native_bins,
        cpus=2.0,
        memory_mb=2048,
        allow_other=allow_other,
        profiled=True,
    )

    for res in (git_res, pf_res):
        for st in (
            "venv_create",
            "wheel_install",
            "cold_import",
            "warm_import",
            "delete",
            "rebuild",
            "export_copy_tree",
            "export_materialize",
        ):
            assert st in res["stages"], f"missing stage {st} in {res['arm']}"
            if "exit_code" in res["stages"][st]:
                assert res["stages"][st]["exit_code"] == 0

    assert pf_res["sqlite_scratch_mentions"] == {}
    assert pf_res["stages"]["wheel_install"]["profile"]["total_fuse_ops"] > 0
    assert pf_res["stages"]["wheel_install"]["trace_bytes"] > 0


@pytest.mark.skipif(not (_has_fuse3() and _has_docker()), reason="requires Linux libfuse3 and Docker")
@pytest.mark.skipif(
    not _has_local_image(DEFAULT_NONPYTHON_IMAGE_CANDIDATES),
    reason="requires local offline non-Python Docker image",
)
def test_real_docker_nonpython_small_files_lifecycle_and_zero_lineage(
    btrfs_workdir: Path,
    built_native_bins: Path,
) -> None:
    """Real offline non-Python container smoke run verifying create/read/delete/rebuild/export + 0 SQLite rows."""
    py_image = resolve_local_image(None, DEFAULT_PYTHON_IMAGE_CANDIDATES, label="Python")
    np_image = resolve_local_image(None, DEFAULT_NONPYTHON_IMAGE_CANDIDATES, label="non-Python")
    wheel_info = build_offline_wheelhouse(btrfs_workdir / "wheels", scale="smoke")
    allow_other = is_user_allow_other_enabled()

    pf_res = run_single_workload_arm(
        arm="pf",
        workload="nonpython_20k_runtime",
        scale="smoke",
        work_root=btrfs_workdir,
        wheel_dir=wheel_info.wheel_dir,
        seed_template_dir=None,
        python_image=py_image,
        nonpython_image=np_image,
        native_bin_dir=built_native_bins,
        cpus=2.0,
        memory_mb=2048,
        allow_other=allow_other,
        profiled=True,
    )
    for st in (
        "create_20k",
        "cold_read_20k",
        "warm_read_20k",
        "delete_20k",
        "rebuild_20k",
        "export_copy_tree",
        "export_materialize",
    ):
        assert st in pf_res["stages"]
    assert pf_res["sqlite_scratch_mentions"] == {}
    assert pf_res["stages"]["create_20k"]["profile"]["total_fuse_ops"] > 0
    assert pf_res["stages"]["cold_read_20k"]["profile"]["total_fuse_ops"] > 0
