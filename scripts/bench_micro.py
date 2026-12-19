#!/usr/bin/env python3
"""TB4-R2-3.1 Deterministic Zero-LLM System Microbenchmark Suite.

Measures three core system pillars on the frozen TB4 Round 2 baseline:
1. FUSE I/O & Btrfs `FICLONE` CAS latency/throughput:
   - Source tree read/walk/write+publish (Bare Btrfs vs Git worktree vs PF FUSE)
   - Large incompressible binary artifacts (10–200 MB): pure CAS `FICLONE` vs copy,
     plus end-to-end Bare / Git worktree / PF FUSE publish, materialize & dedup
   - Seed Tier 3 (`react-lead-form` 175-package `node_modules`) session initialization
     across 1 / 2 / 4 / 8 sessions (Bare deep copy vs Git worktree vs PF `FICLONE`)
2. Concurrent `pf publish` & 3-way merge scalability across 2 / 4 / 8 / 16 sessions:
   - Disjoint Tier 1 concurrent publish throughput & latency
   - Shared-file non-overlapping 3-way auto-merge concurrent publish throughput & latency
   - Tier 1 overlapping conflict & Tier 2 binary conflict (with upstream freshness) detection latency
   - CAS deduplicated physical disk growth curve vs logical & Git worktree footprint
3. WP-2 OS Process-Tree Causal Lineage Precision & Recall (`pf-trace` + `libfuse3`):
   - All 6 core POSIX patterns (compound build+smoke, sequential shell script,
     concurrent pipeline & `< in > out` redirection, multi-threading & no-exec `fork`,
     cross-`/tmp` codegen/compile/link chain, pseudo-fs & Tier 3 scratch anti-collapse)
   - Extreme `argv`/`envp`-mediated cross-`execve` boundary cases (honestly quantified)
     and file-mediated control

Outputs structured JSON (`microbench_results.json`) and tidy CSV tables to `--out-dir`
(default: `runs/TB4-R2-3.1-microbench-001`), while verifying zero residual FUSE mounts,
`pf_core.mount` daemons, or Docker containers upon completion.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import fcntl
import json
import os
import platform
import random
import shutil
import socket
import sqlite3
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pf_core.activity import ActivityRecorder  # noqa: E402
from pf_core.cas import (  # noqa: E402
    FIEMAP_EXTENT_LAST,
    FIEMAP_FLAG_SYNC,
    FS_IOC_FIEMAP,
    CasStore,
    files_share_physical_extents,
    try_ficlone,
)
from pf_core.contracts import (  # noqa: E402
    CONTAINER_TRACE_BIN,
    PF_TRACE_DIR,
    TraceEventKind,
)
from pf_core.mount import MountedSession  # noqa: E402
from pf_core.observer import TimeoutBudget, parse_trace_file, run_observed_command  # noqa: E402
from pf_core.publication import publish, sync  # noqa: E402
from pf_core.staleness import StalenessEngine  # noqa: E402
from pf_core.store import Store  # noqa: E402
from pf_core.validation import ValidationRunner  # noqa: E402
from pf_core.view import View  # noqa: E402
from pf_plugins.harbor.adapter import HarborAdapter  # noqa: E402

SCHEMA_VERSION = "pf.microbench.v1"
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "TB4-R2-3.1-microbench-001"
NATIVE_BIN_DIR = REPO_ROOT / "native" / "build"
PF_TRACE_BIN = NATIVE_BIN_DIR / "pf-trace"
TB4_TASKS_ROOT = Path.home() / "codes" / "terminal-bench" / "tasks"
REACT_LEAD_FORM_TASK = TB4_TASKS_ROOT / "react-lead-form"
BUSYBOX_DOCKER_IMAGE = "swe-milestone-preflight/busybox:1.37.0"
MB = 1024 * 1024

_GIT_ENV_BASE = {
    "GIT_AUTHOR_NAME": "pf-bench",
    "GIT_AUTHOR_EMAIL": "bench@provenancefs.local",
    "GIT_COMMITTER_NAME": "pf-bench",
    "GIT_COMMITTER_EMAIL": "bench@provenancefs.local",
    "GIT_TERMINAL_PROMPT": "0",
}


# ---------------------------------------------------------------------------
# Generic helpers: timing, stats, deterministic payloads, Git & Btrfs FIEMAP
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _latency_summary(samples_ms: Sequence[float]) -> dict[str, float]:
    if not samples_ms:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(samples_ms),
        "mean_ms": round(statistics.fmean(samples_ms), 3),
        "p50_ms": round(_percentile(samples_ms, 50.0), 3),
        "p95_ms": round(_percentile(samples_ms, 95.0), 3),
        "min_ms": round(min(samples_ms), 3),
        "max_ms": round(max(samples_ms), 3),
    }


def _run_cmd(
    argv: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    check: bool = True,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        list(argv),
        cwd=str(cwd) if cwd is not None else None,
        env=merged_env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


def _git_info(repo: Path) -> dict[str, Any]:
    def _git_out(args: Sequence[str]) -> str | None:
        proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else None

    head_short = _git_out(["rev-parse", "--short=7", "HEAD"])
    branch = _git_out(["rev-parse", "--abbrev-ref", "HEAD"])
    main_short = _git_out(["rev-parse", "--short=7", "main"])
    dirty = bool(_git_out(["status", "--porcelain"]))
    core_diff = _git_out(["diff", "main", "--", "pf_core", "native", "pf_plugins", "pf_runner"])
    return {
        "repo_root": str(repo),
        "branch": branch,
        "git_commit_short": head_short,
        "main_commit_short": main_short,
        "git_dirty": dirty,
        "frozen_core_matches_main": core_diff == "",
    }


def _fs_type(path: Path) -> str:
    proc = subprocess.run(["stat", "-f", "-c", "%T", str(path)], capture_output=True, text=True, check=False)
    return proc.stdout.strip().lower() if proc.returncode == 0 else "unknown"


def _probe_btrfs_ficlone(work_root: Path) -> bool:
    src = work_root / ".ficlone_probe_src"
    dst = work_root / ".ficlone_probe_dst"
    try:
        src.write_bytes(b"PF_FICLONE_PROBE" * 512)
        with src.open("rb") as f_src, dst.open("wb") as f_dst:
            return try_ficlone(f_src.fileno(), f_dst.fileno())
    finally:
        src.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _mem_total_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024 * 1024), 2)
    except (OSError, ValueError):
        pass
    return 0.0


def _write_deterministic_binary(path: Path, size_mb: int, seed: int) -> None:
    """Write deterministic incompressible pseudo-random bytes of exact `size_mb` MiB."""
    rng = random.Random(seed)
    chunk_bytes = MB
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        for _ in range(size_mb):
            fh.write(rng.randbytes(chunk_bytes))
        fh.flush()
        os.fsync(fh.fileno())


def _all_file_extents(path: Path) -> list[tuple[int, int]]:
    """Return all `(physical_offset, length)` extents for a regular file via iterative FS_IOC_FIEMAP."""
    header_fmt = "<QQIIII"
    extent_fmt = "<QQQQQIIII"
    header_size = struct.calcsize(header_fmt)
    extent_size = struct.calcsize(extent_fmt)
    batch = 128
    extents: list[tuple[int, int]] = []
    start = 0
    try:
        with path.open("rb") as fh:
            while True:
                buf = bytearray(header_size + batch * extent_size)
                struct.pack_into(header_fmt, buf, 0, start, (1 << 64) - 1, FIEMAP_FLAG_SYNC, 0, batch, 0)
                fcntl.ioctl(fh.fileno(), FS_IOC_FIEMAP, buf, True)
                _, _, _, mapped_count, _, _ = struct.unpack_from(header_fmt, buf, 0)
                if mapped_count == 0:
                    break
                last_seen = False
                next_start = start
                for idx in range(min(mapped_count, batch)):
                    off = header_size + idx * extent_size
                    logical, physical, length, _, _, _, flags, _, _ = struct.unpack_from(extent_fmt, buf, off)
                    if physical != 0 and length > 0:
                        extents.append((physical, length))
                    next_start = max(next_start, logical + length)
                    if flags & FIEMAP_EXTENT_LAST:
                        last_seen = True
                if last_seen or mapped_count < batch or next_start <= start:
                    break
                start = next_start
    except OSError:
        return []
    return extents


@dataclass(frozen=True, slots=True)
class DiskUsageSnapshot:
    regular_files: int
    directories: int
    symlinks: int
    logical_bytes: int
    allocated_bytes: int
    unique_physical_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "regular_files": self.regular_files,
            "directories": self.directories,
            "symlinks": self.symlinks,
            "logical_bytes": self.logical_bytes,
            "allocated_bytes": self.allocated_bytes,
            "unique_physical_bytes": self.unique_physical_bytes,
            "logical_mb": round(self.logical_bytes / MB, 3),
            "allocated_mb": round(self.allocated_bytes / MB, 3),
            "unique_physical_mb": round(self.unique_physical_bytes / MB, 3),
        }


def measure_tree_disk_usage(roots: Sequence[Path], *, use_fiemap: bool = True) -> DiskUsageSnapshot:
    """Measure logical, standard allocated (`st_blocks`), and Btrfs FIEMAP unique physical bytes."""
    seen_inodes: set[tuple[int, int]] = set()
    unique_extents: set[tuple[int, int]] = set()
    reg_count = 0
    dir_count = 0
    sym_count = 0
    logical_bytes = 0
    allocated_bytes = 0
    inline_or_fallback_bytes = 0

    for root in roots:
        if not root.exists():
            continue
        if root.is_file() and not root.is_symlink():
            files_iter: Iterable[Path] = (root,)
        else:
            files_iter = _walk_all_entries(root)

        for entry in files_iter:
            try:
                st = entry.lstat()
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode):
                sym_count += 1
                continue
            if stat.S_ISDIR(st.st_mode):
                dir_count += 1
                continue
            if not stat.S_ISREG(st.st_mode):
                continue

            reg_count += 1
            logical_bytes += int(st.st_size)
            ino_key = (int(st.st_dev), int(st.st_ino))
            if ino_key in seen_inodes:
                continue
            seen_inodes.add(ino_key)
            allocated_bytes += int(st.st_blocks) * 512

            if st.st_size == 0:
                continue
            if use_fiemap:
                exts = _all_file_extents(entry)
                if exts:
                    unique_extents.update(exts)
                else:
                    # Small inline Btrfs files (<= ~2 KiB) have no external extent; count size once per inode.
                    inline_or_fallback_bytes += int(st.st_size)
            else:
                inline_or_fallback_bytes += int(st.st_blocks) * 512

    unique_physical_bytes = inline_or_fallback_bytes + sum(length for _phys, length in unique_extents)
    return DiskUsageSnapshot(
        regular_files=reg_count,
        directories=dir_count,
        symlinks=sym_count,
        logical_bytes=logical_bytes,
        allocated_bytes=allocated_bytes,
        unique_physical_bytes=unique_physical_bytes,
    )


def _walk_all_entries(root: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        yield dp
        for d in dirnames:
            p = dp / d
            if p.is_symlink():
                yield p
        for f in filenames:
            yield dp / f


def _count_sqlite_mentions(db_path: Path, needle: str) -> dict[str, int]:
    hits: dict[str, int] = {}
    conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        for tbl in tables:
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
            if not cols:
                continue
            where = " OR ".join(f"CAST({col} AS TEXT) LIKE ?" for col in cols)
            cnt = conn.execute(
                f"SELECT COUNT(*) FROM {tbl} WHERE {where}",
                tuple(f"%{needle}%" for _ in cols),
            ).fetchone()[0]
            if cnt:
                hits[tbl] = int(cnt)
    finally:
        conn.close()
    return hits


def _copy_tree_deep(src: Path, dst: Path) -> None:
    """Deep copy a directory tree with zero reflinks/hardlinks (`cp -a --reflink=never`)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run_cmd(["cp", "-a", "--reflink=never", str(src), str(dst)], timeout=300.0)


def _init_git_bare_and_worktrees(seed_dir: Path, git_state_dir: Path) -> tuple[Path, Path]:
    """Match `GitRuntime._init_bare_and_worktrees_repo` faithfully."""
    git_state_dir.mkdir(parents=True, exist_ok=True)
    bare_dir = git_state_dir / "bare.git"
    wt_repo_dir = git_state_dir / "worktrees.git"
    (git_state_dir / "worktrees").mkdir(parents=True, exist_ok=True)

    _run_cmd(["git", "init", "--quiet", "--bare", "--initial-branch=main", str(bare_dir)], cwd=git_state_dir)
    with tempfile.TemporaryDirectory(prefix="git-seed-", dir=git_state_dir) as tmp:
        tmp_dir = Path(tmp)
        _run_cmd(["git", "init", "--quiet", "--initial-branch=main"], cwd=tmp_dir)
        for item in seed_dir.iterdir():
            if item.name == ".git":
                continue
            target = tmp_dir / item.name
            if item.is_symlink():
                os.symlink(os.readlink(item), target)
            elif item.is_dir():
                shutil.copytree(item, target, symlinks=True)
            else:
                shutil.copy2(item, target)
        _run_cmd(["git", "add", "-A"], cwd=tmp_dir, env=_GIT_ENV_BASE, timeout=300.0)
        _run_cmd(
            ["git", "commit", "--quiet", "--allow-empty", "-m", "seed: benchmark init"],
            cwd=tmp_dir,
            env=_GIT_ENV_BASE,
            timeout=300.0,
        )
        _run_cmd(["git", "remote", "add", "origin", str(bare_dir)], cwd=tmp_dir)
        _run_cmd(["git", "push", "--quiet", "-u", "origin", "main"], cwd=tmp_dir, env=_GIT_ENV_BASE, timeout=300.0)

    _run_cmd(["git", "clone", "--quiet", "--bare", str(bare_dir), str(wt_repo_dir)], cwd=git_state_dir, timeout=300.0)
    _run_cmd(["git", "config", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*"], cwd=wt_repo_dir)
    _run_cmd(["git", "fetch", "--quiet", "origin"], cwd=wt_repo_dir, timeout=300.0)
    _run_cmd(["git", "branch", "-f", "_worktree_base", "origin/main"], cwd=wt_repo_dir)
    _run_cmd(["git", "symbolic-ref", "HEAD", "refs/heads/_worktree_base"], cwd=wt_repo_dir)
    _run_cmd(["git", "branch", "-D", "main"], cwd=wt_repo_dir, check=False)
    _run_cmd(["git", "config", "pull.rebase", "false"], cwd=wt_repo_dir)
    _run_cmd(["git", "config", "push.default", "upstream"], cwd=wt_repo_dir)
    return bare_dir, wt_repo_dir


def _add_git_worktree(wt_repo_dir: Path, wt_dir: Path, worker_id: str) -> Path:
    branch = f"worker/{worker_id}"
    _run_cmd(["git", "worktree", "add", "--quiet", "-b", branch, str(wt_dir), "origin/main"], cwd=wt_repo_dir, timeout=300.0)
    _run_cmd(["git", "config", f"branch.{branch}.remote", "origin"], cwd=wt_dir)
    _run_cmd(["git", "config", f"branch.{branch}.merge", "refs/heads/main"], cwd=wt_dir)
    _run_cmd(["git", "config", "pull.rebase", "false"], cwd=wt_dir)
    _run_cmd(["git", "config", "push.default", "upstream"], cwd=wt_dir)
    return wt_dir


def _docker_image_available(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False).returncode == 0


def _build_synthetic_node_modules(dest_seed: Path, *, num_packages: int = 175, files_per_pkg: int = 8) -> None:
    """Create a realistic synthetic 175-package `node_modules` tree when Docker image is absent."""
    (dest_seed / "src").mkdir(parents=True, exist_ok=True)
    (dest_seed / "src" / "index.ts").write_text("export const version = '1.0.0';\n", encoding="utf-8")
    (dest_seed / "package.json").write_text('{"name":"synthetic-app","version":"1.0.0"}\n', encoding="utf-8")
    nm = dest_seed / "node_modules"
    (nm / ".bin").mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261207)
    for idx in range(num_packages):
        pkg = nm / f"pkg-{idx:03d}"
        (pkg / "lib").mkdir(parents=True, exist_ok=True)
        (pkg / "package.json").write_text(
            json.dumps({"name": f"pkg-{idx:03d}", "version": "1.0.0", "main": "lib/mod0.js"}) + "\n",
            encoding="utf-8",
        )
        for f_idx in range(files_per_pkg):
            payload = (
                f"// synthetic module pkg-{idx:03d}/mod{f_idx}\n"
                + f"export const id = '{idx}-{f_idx}';\n"
                + ("// " + rng.randbytes(48).hex() + "\n") * 60
            )
            (pkg / "lib" / f"mod{f_idx}.js").write_text(payload, encoding="utf-8")
        if idx < 15:
            os.symlink(f"../pkg-{idx:03d}/lib/mod0.js", nm / ".bin" / f"tool-{idx:02d}")


# ---------------------------------------------------------------------------
# Suite 1: FUSE I/O & Btrfs FICLONE CAS Latency & Throughput
# ---------------------------------------------------------------------------


def run_suite1_source_io(work_root: Path, *, quick: bool) -> dict[str, Any]:
    """(1a) Source tree batch read, directory walk/stat, and multi-file write + publish/commit."""
    sdir = work_root / "s1a"
    sdir.mkdir(parents=True, exist_ok=True)

    num_files = 40 if quick else 100
    edit_files = 10 if quick else 20
    read_iters = 5 if quick else 15
    write_iters = 3 if quick else 8

    seed = sdir / "seed"
    for idx in range(num_files):
        pkg = seed / f"pkg_{idx // 10:02d}"
        pkg.mkdir(parents=True, exist_ok=True)
        lines = [f"# module {idx} line {ln}: def fn_{idx}_{ln}(x: int) -> int: return x + {ln}" for ln in range(60)]
        (pkg / f"mod_{idx:03d}.py").write_text("\n".join(lines) + "\n", encoding="utf-8")

    rel_paths = sorted(p.relative_to(seed).as_posix() for p in seed.rglob("*.py"))
    total_read_bytes = sum((seed / rel).stat().st_size for rel in rel_paths)
    edit_subset = rel_paths[:edit_files]

    def _bench_read_and_walk(root_dir: Path) -> tuple[list[float], list[float]]:
        # Warmup once
        for rel in rel_paths[:5]:
            _ = (root_dir / rel).read_bytes()
        read_ms: list[float] = []
        walk_ms: list[float] = []
        for _ in range(read_iters):
            t0 = time.perf_counter()
            acc = 0
            for rel in rel_paths:
                acc += len((root_dir / rel).read_bytes())
            assert acc == total_read_bytes
            read_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            seen = 0
            for dp, _dns, fns in os.walk(root_dir):
                if ".git" in dp.split(os.sep):
                    continue
                for fn in fns:
                    os.lstat(os.path.join(dp, fn))
                    seen += 1
            assert seen >= num_files
            walk_ms.append((time.perf_counter() - t1) * 1000.0)
        return read_ms, walk_ms

    results: dict[str, Any] = {
        "config": {
            "num_source_files": num_files,
            "total_source_bytes": total_read_bytes,
            "edit_batch_files": edit_files,
            "read_walk_iterations": read_iters,
            "write_publish_iterations": write_iters,
        },
        "arms": {},
    }

    # --- Bare Btrfs ---
    bare_dir = sdir / "bare"
    shutil.copytree(seed, bare_dir)
    bare_read, bare_walk = _bench_read_and_walk(bare_dir)
    bare_write: list[float] = []
    for r in range(write_iters):
        t0 = time.perf_counter()
        for rel in edit_subset:
            p = bare_dir / rel
            p.write_text(p.read_text(encoding="utf-8") + f"# edit round {r}\n", encoding="utf-8")
        bare_write.append((time.perf_counter() - t0) * 1000.0)

    results["arms"]["bare_btrfs"] = {
        "batch_read": {
            **_latency_summary(bare_read),
            "throughput_mb_s": round((total_read_bytes / MB) / (statistics.fmean(bare_read) / 1000.0), 2),
        },
        "dir_walk_stat": _latency_summary(bare_walk),
        "batch_write_only": _latency_summary(bare_write),
        "publish_or_commit_push": None,
        "end_to_end_write_publish": _latency_summary(bare_write),
    }

    # --- Git worktree ---
    git_state = sdir / "git-state"
    _bare_repo, wt_repo = _init_git_bare_and_worktrees(seed, git_state)
    wt_w1 = _add_git_worktree(wt_repo, git_state / "worktrees" / "w1", "w1")
    git_read, git_walk = _bench_read_and_walk(wt_w1)
    git_write_only: list[float] = []
    git_commit_push: list[float] = []
    git_e2e: list[float] = []
    for r in range(write_iters):
        t0 = time.perf_counter()
        for rel in edit_subset:
            p = wt_w1 / rel
            p.write_text(p.read_text(encoding="utf-8") + f"# git edit round {r}\n", encoding="utf-8")
        t1 = time.perf_counter()
        _run_cmd(["git", "add", *edit_subset], cwd=wt_w1, env=_GIT_ENV_BASE)
        _run_cmd(["git", "commit", "--quiet", "-m", f"bench edit {r}"], cwd=wt_w1, env=_GIT_ENV_BASE)
        _run_cmd(["git", "push", "--quiet", "origin", "HEAD:main"], cwd=wt_w1, env=_GIT_ENV_BASE)
        t2 = time.perf_counter()
        git_write_only.append((t1 - t0) * 1000.0)
        git_commit_push.append((t2 - t1) * 1000.0)
        git_e2e.append((t2 - t0) * 1000.0)

    results["arms"]["git_worktree"] = {
        "batch_read": {
            **_latency_summary(git_read),
            "throughput_mb_s": round((total_read_bytes / MB) / (statistics.fmean(git_read) / 1000.0), 2),
        },
        "dir_walk_stat": _latency_summary(git_walk),
        "batch_write_only": _latency_summary(git_write_only),
        "publish_or_commit_push": _latency_summary(git_commit_push),
        "end_to_end_write_publish": _latency_summary(git_e2e),
    }

    # --- PF FUSE (real libfuse3 MountedSession) ---
    pf_db = sdir / "pf-state" / "store.sqlite3"
    with Store.initialize(pf_db, seed, origin="bench-s1-source") as init_store:
        init_store.dispatch("w1", worker_id="w1")

    mnt = sdir / "mnt-w1"
    with MountedSession(pf_db, "w1", mnt, allow_other=False) as mounted, Store(pf_db) as host_store:
        pf_read, pf_walk = _bench_read_and_walk(mnt)
        pf_write_only: list[float] = []
        pf_publish_only: list[float] = []
        pf_e2e: list[float] = []
        for r in range(write_iters):
            t0 = time.perf_counter()
            for rel in edit_subset:
                p = mnt / rel
                p.write_text(p.read_text(encoding="utf-8") + f"# pf edit round {r}\n", encoding="utf-8")
            t1 = time.perf_counter()
            res = publish(host_store, "w1", f"bench edit {r}", boundary=mounted, run_gc=False)
            assert res.state == "published", res
            t2 = time.perf_counter()
            pf_write_only.append((t1 - t0) * 1000.0)
            pf_publish_only.append((t2 - t1) * 1000.0)
            pf_e2e.append((t2 - t0) * 1000.0)

    results["arms"]["pf_fuse"] = {
        "batch_read": {
            **_latency_summary(pf_read),
            "throughput_mb_s": round((total_read_bytes / MB) / (statistics.fmean(pf_read) / 1000.0), 2),
        },
        "dir_walk_stat": _latency_summary(pf_walk),
        "batch_write_only": _latency_summary(pf_write_only),
        "publish_or_commit_push": _latency_summary(pf_publish_only),
        "end_to_end_write_publish": _latency_summary(pf_e2e),
    }

    shutil.rmtree(sdir, ignore_errors=True)
    return results


def run_suite1_large_binary(work_root: Path, *, sizes_mb: Sequence[int]) -> dict[str, Any]:
    """(1b) Large incompressible binary artifacts (10–200 MB): CAS FICLONE vs copy & E2E Bare/Git/PF."""
    sdir = work_root / "s1b"
    sdir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for size_mb in sizes_mb:
        case_dir = sdir / f"b{size_mb}"
        case_dir.mkdir(parents=True, exist_ok=True)
        src_bin = case_dir / "payload.bin"
        _write_deterministic_binary(src_bin, size_mb, seed=10_000 + size_mb)
        exact_bytes = src_bin.stat().st_size

        # 1. Bare Btrfs reference: raw copy (--reflink=never) vs reflink (--reflink=auto)
        bare_copy = case_dir / "bare_deep_copy.bin"
        t0 = time.perf_counter()
        _run_cmd(["cp", "--reflink=never", str(src_bin), str(bare_copy)], timeout=180.0)
        bare_deep_copy_ms = (time.perf_counter() - t0) * 1000.0

        bare_reflink = case_dir / "bare_reflink.bin"
        t0 = time.perf_counter()
        _run_cmd(["cp", "--reflink=always", str(src_bin), str(bare_reflink)], timeout=60.0)
        bare_reflink_ms = (time.perf_counter() - t0) * 1000.0
        bare_reflink_shared = files_share_physical_extents(src_bin, bare_reflink)

        # 2. Pure CasStore micro-benchmark: FICLONE vs forced copy (put_file & materialize)
        cas_ref = CasStore(case_dir / "cas_reflink_state")
        cas_ref.ensure_initialized()
        t0 = time.perf_counter()
        put_ref_cold = cas_ref.put_file(src_bin, prefer_reflink=True)
        cas_put_ficlone_with_hash_ms = (time.perf_counter() - t0) * 1000.0
        assert put_ref_cold.method == "ficlone", put_ref_cold
        cas_put_ficlone_shared = files_share_physical_extents(src_bin, put_ref_cold.path)

        # Warm known_sha256 FICLONE put (isolates pure O(1) ioctl(FICLONE) without SHA-256)
        cas_ref2 = CasStore(case_dir / "cas_reflink_known_sha")
        cas_ref2.ensure_initialized()
        t0 = time.perf_counter()
        put_ref_known = cas_ref2.put_file(
            src_bin,
            known_sha256=put_ref_cold.sha256,
            known_size=exact_bytes,
            prefer_reflink=True,
        )
        cas_put_ficlone_known_sha_ms = (time.perf_counter() - t0) * 1000.0
        assert put_ref_known.method == "ficlone", put_ref_known

        # Dedup hit latency
        t0 = time.perf_counter()
        put_dedup = cas_ref.put_file(
            src_bin,
            known_sha256=put_ref_cold.sha256,
            known_size=exact_bytes,
            prefer_reflink=True,
        )
        cas_dedup_hit_ms = (time.perf_counter() - t0) * 1000.0
        assert put_dedup.deduplicated is True

        # Materialize FICLONE
        mat_ref_path = case_dir / "mat_reflink.bin"
        t0 = time.perf_counter()
        mat_ref_method = cas_ref.materialize(put_ref_cold.sha256, mat_ref_path, prefer_reflink=True)
        cas_mat_ficlone_ms = (time.perf_counter() - t0) * 1000.0
        assert mat_ref_method == "ficlone", mat_ref_method
        cas_mat_ficlone_shared = files_share_physical_extents(put_ref_cold.path, mat_ref_path)

        # Forced copy CAS put & materialize (for O(N) baseline comparison)
        cas_copy = CasStore(case_dir / "cas_copy_state")
        cas_copy.ensure_initialized()
        t0 = time.perf_counter()
        put_copy = cas_copy.put_file(
            src_bin,
            known_sha256=put_ref_cold.sha256,
            known_size=exact_bytes,
            prefer_reflink=False,
        )
        cas_put_copy_known_sha_ms = (time.perf_counter() - t0) * 1000.0
        assert put_copy.method == "copy", put_copy

        mat_copy_path = case_dir / "mat_copy.bin"
        t0 = time.perf_counter()
        mat_copy_method = cas_copy.materialize(put_copy.sha256, mat_copy_path, prefer_reflink=False)
        cas_mat_copy_ms = (time.perf_counter() - t0) * 1000.0
        assert mat_copy_method == "copy", mat_copy_method

        # Cleanup pure CAS temp files before E2E tests
        for p in (bare_copy, bare_reflink, mat_ref_path, mat_copy_path):
            p.unlink(missing_ok=True)
        for d in (case_dir / "cas_reflink_state", case_dir / "cas_reflink_known_sha", case_dir / "cas_copy_state"):
            shutil.rmtree(d, ignore_errors=True)

        # 3. End-to-End Git worktree publish + peer pull (2 sessions)
        seed = case_dir / "seed"
        (seed / "build").mkdir(parents=True)
        (seed / "build" / ".gitkeep").write_text("", encoding="utf-8")
        (seed / "README.md").write_text("# large binary bench\n", encoding="utf-8")

        git_state = case_dir / "git-state"
        _bare_repo, wt_repo = _init_git_bare_and_worktrees(seed, git_state)
        wt_w1 = _add_git_worktree(wt_repo, git_state / "worktrees" / "w1", "w1")
        wt_w2 = _add_git_worktree(wt_repo, git_state / "worktrees" / "w2", "w2")

        t0 = time.perf_counter()
        _run_cmd(["cp", "--reflink=never", str(src_bin), str(wt_w1 / "build" / "model.bin")], timeout=180.0)
        git_write_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        _run_cmd(["git", "add", "build/model.bin"], cwd=wt_w1, env=_GIT_ENV_BASE, timeout=180.0)
        _run_cmd(["git", "commit", "--quiet", "-m", f"add {size_mb}MB bin"], cwd=wt_w1, env=_GIT_ENV_BASE, timeout=180.0)
        _run_cmd(["git", "push", "--quiet", "origin", "HEAD:main"], cwd=wt_w1, env=_GIT_ENV_BASE, timeout=180.0)
        git_publish_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        _run_cmd(["git", "pull", "--quiet", "origin", "main"], cwd=wt_w2, env=_GIT_ENV_BASE, timeout=180.0)
        git_peer_sync_ms = (time.perf_counter() - t2) * 1000.0
        assert (wt_w2 / "build" / "model.bin").stat().st_size == exact_bytes

        git_disk = measure_tree_disk_usage([git_state])
        shutil.rmtree(git_state, ignore_errors=True)

        # 4. End-to-End PF FUSE + Btrfs CAS publish + peer sync + dedup republish (2 sessions)
        pf_state = case_dir / "pf-state"
        pf_db = pf_state / "store.sqlite3"
        with Store.initialize(pf_db, seed, origin=f"bench-bin-{size_mb}") as init_store:
            init_store.dispatch("w1", worker_id="w1")
            init_store.dispatch("w2", worker_id="w2")

        mnt_w1 = case_dir / "mnt-w1"
        mnt_w2 = case_dir / "mnt-w2"
        with (
            MountedSession(pf_db, "w1", mnt_w1, allow_other=False) as m1,
            MountedSession(pf_db, "w2", mnt_w2, allow_other=False) as m2,
            Store(pf_db) as host_store,
        ):
            # Write binary into FUSE mount (streams through libfuse3 into session staging file)
            t0 = time.perf_counter()
            with src_bin.open("rb") as fin, (mnt_w1 / "build" / "model.bin").open("wb") as fout:
                shutil.copyfileobj(fin, fout, length=MB)
            pf_fuse_write_ms = (time.perf_counter() - t0) * 1000.0

            # Freeze + atomic publish (triggers single-pass streaming SHA-256 + FICLONE into CAS)
            t1 = time.perf_counter()
            pub_res = publish(host_store, "w1", f"publish {size_mb}MB bin", boundary=m1, run_gc=True)
            pf_publish_ms = (time.perf_counter() - t1) * 1000.0
            assert pub_res.state == "published", pub_res

            # Peer w2 syncs metadata (O(1) trunk pointer update, zero data copy!)
            t2 = time.perf_counter()
            sync_res = sync(host_store, "w2", boundary=m2)
            pf_peer_sync_ms = (time.perf_counter() - t2) * 1000.0
            assert sync_res.state == "synced", sync_res
            assert (mnt_w2 / "build" / "model.bin").stat().st_size == exact_bytes

            # Peer w2 sequential read verification through FUSE (first 4 MiB + tail check)
            t3 = time.perf_counter()
            with (mnt_w2 / "build" / "model.bin").open("rb") as f_verify:
                head_chunk = f_verify.read(4 * MB)
                f_verify.seek(exact_bytes - 4096)
                tail_chunk = f_verify.read(4096)
            pf_peer_spot_read_ms = (time.perf_counter() - t3) * 1000.0
            assert len(head_chunk) == min(4 * MB, exact_bytes) and len(tail_chunk) == 4096

            # Check CAS object physical count
            cas_objects = list((pf_state / "cas" / "sha256").rglob("*"))
            cas_files = [p for p in cas_objects if p.is_file()]
            assert len(cas_files) == 1, f"expected 1 CAS file, got {len(cas_files)}"

        pf_disk = measure_tree_disk_usage([pf_state])
        shutil.rmtree(case_dir, ignore_errors=True)

        rows.append(
            {
                "size_mb": size_mb,
                "size_bytes": exact_bytes,
                "bare_deep_copy_ms": round(bare_deep_copy_ms, 3),
                "bare_reflink_ms": round(bare_reflink_ms, 3),
                "bare_reflink_shared_extents": bare_reflink_shared,
                "cas_put_ficlone_with_hash_ms": round(cas_put_ficlone_with_hash_ms, 3),
                "cas_put_ficlone_known_sha_ms": round(cas_put_ficlone_known_sha_ms, 3),
                "cas_put_ficlone_shared_extents": cas_put_ficlone_shared,
                "cas_put_copy_known_sha_ms": round(cas_put_copy_known_sha_ms, 3),
                "cas_dedup_hit_ms": round(cas_dedup_hit_ms, 3),
                "cas_materialize_ficlone_ms": round(cas_mat_ficlone_ms, 3),
                "cas_materialize_ficlone_shared_extents": cas_mat_ficlone_shared,
                "cas_materialize_copy_ms": round(cas_mat_copy_ms, 3),
                "cas_materialize_speedup_x": round(cas_mat_copy_ms / max(cas_mat_ficlone_ms, 0.001), 1),
                "git_write_ms": round(git_write_ms, 3),
                "git_publish_add_commit_push_ms": round(git_publish_ms, 3),
                "git_peer_pull_ms": round(git_peer_sync_ms, 3),
                "git_unique_physical_mb": round(git_disk.unique_physical_bytes / MB, 3),
                "git_logical_mb": round(git_disk.logical_bytes / MB, 3),
                "pf_fuse_write_ms": round(pf_fuse_write_ms, 3),
                "pf_publish_ms": round(pf_publish_ms, 3),
                "pf_peer_sync_ms": round(pf_peer_sync_ms, 3),
                "pf_peer_spot_read_ms": round(pf_peer_spot_read_ms, 3),
                "pf_unique_physical_mb": round(pf_disk.unique_physical_bytes / MB, 3),
                "pf_logical_mb": round(pf_disk.logical_bytes / MB, 3),
                "disk_ratio_git_over_pf": round(
                    git_disk.unique_physical_bytes / max(pf_disk.unique_physical_bytes, 1),
                    2,
                ),
            }
        )
        print(
            f"  [Suite 1b] {size_mb:>3d} MB: CAS mat FICLONE={cas_mat_ficlone_ms:.2f}ms vs copy={cas_mat_copy_ms:.1f}ms "
            f"| Git pub={git_publish_ms:.0f}ms pull={git_peer_sync_ms:.0f}ms ({git_disk.unique_physical_bytes / MB:.1f}MB) "
            f"| PF pub={pf_publish_ms:.0f}ms sync={pf_peer_sync_ms:.2f}ms ({pf_disk.unique_physical_bytes / MB:.1f}MB)",
            flush=True,
        )

    shutil.rmtree(sdir, ignore_errors=True)
    return {"sizes_mb": list(sizes_mb), "rows": rows}


def run_suite1_seed_tier3(
    work_root: Path,
    *,
    session_counts: Sequence[int],
    synthetic_seed: bool,
    quick: bool,
) -> dict[str, Any]:
    """(1c) Seed Tier 3 (`react-lead-form` 175-package `node_modules`) init across 1..8 sessions."""
    sdir = work_root / "s1c"
    sdir.mkdir(parents=True, exist_ok=True)
    seed_dir = sdir / "seed"
    seed_source = "synthetic_175_pkg"

    if not synthetic_seed and REACT_LEAD_FORM_TASK.is_dir() and shutil.which("docker") is not None:
        try:
            adapter = HarborAdapter()
            spec = adapter.load_task(REACT_LEAD_FORM_TASK)
            info = adapter.extract_seed_workspace(spec, seed_dir)
            seed_source = f"harbor_real:{spec.slug} ({info.image})"
        except Exception as exc:
            print(f"  [Suite 1c] Harbor react-lead-form extraction unavailable ({exc}); falling back to synthetic 175-pkg tree")
            shutil.rmtree(seed_dir, ignore_errors=True)
            _build_synthetic_node_modules(seed_dir, num_packages=175, files_per_pkg=3 if quick else 8)
    else:
        _build_synthetic_node_modules(seed_dir, num_packages=175, files_per_pkg=3 if quick else 8)

    nm_dir = seed_dir / "node_modules"
    nm_top_entries = sorted(os.listdir(nm_dir)) if nm_dir.is_dir() else []
    seed_usage = measure_tree_disk_usage([seed_dir])
    nm_usage = measure_tree_disk_usage([nm_dir])

    max_n = max(session_counts)
    rows: list[dict[str, Any]] = []

    # --- Arm 1: Bare deep copy (`cp -a --reflink=never`) ---
    bare_root = sdir / "bare_sessions"
    bare_root.mkdir(parents=True, exist_ok=True)
    bare_per_session_ms: list[float] = []
    bare_snapshots: dict[int, dict[str, Any]] = {}
    bare_cum_ms = 0.0
    for i in range(1, max_n + 1):
        t0 = time.perf_counter()
        _copy_tree_deep(seed_dir, bare_root / f"w{i}")
        dt = (time.perf_counter() - t0) * 1000.0
        bare_per_session_ms.append(dt)
        bare_cum_ms += dt
        if i in session_counts:
            usage = measure_tree_disk_usage([bare_root])
            bare_snapshots[i] = {
                "cumulative_ms": round(bare_cum_ms, 2),
                "per_session_mean_ms": round(statistics.fmean(bare_per_session_ms), 2),
                **usage.to_dict(),
            }
    shutil.rmtree(bare_root, ignore_errors=True)

    # --- Arm 2: Git worktree (matches GitRuntime: bare.git + worktrees.git + N worktrees) ---
    git_state = sdir / "git-state"
    t_git_init0 = time.perf_counter()
    _bare_repo, wt_repo = _init_git_bare_and_worktrees(seed_dir, git_state)
    git_init_ms = (time.perf_counter() - t_git_init0) * 1000.0
    git_per_session_ms: list[float] = []
    git_snapshots: dict[int, dict[str, Any]] = {}
    git_wt_cum_ms = 0.0
    for i in range(1, max_n + 1):
        t0 = time.perf_counter()
        _add_git_worktree(wt_repo, git_state / "worktrees" / f"w{i}", f"w{i}")
        dt = (time.perf_counter() - t0) * 1000.0
        git_per_session_ms.append(dt)
        git_wt_cum_ms += dt
        if i in session_counts:
            usage = measure_tree_disk_usage([git_state])
            git_snapshots[i] = {
                "repo_init_ms": round(git_init_ms, 2),
                "worktrees_cumulative_ms": round(git_wt_cum_ms, 2),
                "total_ms": round(git_init_ms + git_wt_cum_ms, 2),
                "per_session_mean_ms": round(statistics.fmean(git_per_session_ms), 2),
                **usage.to_dict(),
            }
    shutil.rmtree(git_state, ignore_errors=True)

    # --- Arm 3: PF Store.initialize + N x Store.dispatch (Btrfs FICLONE seed_scratch) ---
    pf_state = sdir / "pf-state"
    pf_db = pf_state / "store.sqlite3"
    t_pf_init0 = time.perf_counter()
    store = Store.initialize(pf_db, seed_dir, origin="bench-seed-tier3")
    pf_init_ms = (time.perf_counter() - t_pf_init0) * 1000.0
    pf_per_session_ms: list[float] = []
    pf_snapshots: dict[int, dict[str, Any]] = {}
    pf_dispatch_cum_ms = 0.0
    extent_sample_checked = 0
    extent_sample_shared = 0
    try:
        for i in range(1, max_n + 1):
            t0 = time.perf_counter()
            store.dispatch(f"w{i}", worker_id=f"w{i}")
            dt = (time.perf_counter() - t0) * 1000.0
            pf_per_session_ms.append(dt)
            pf_dispatch_cum_ms += dt

            if i == 1:
                # Verify FIEMAP physical extent sharing across up to 100 regular files >= 4 KiB
                seed_sc = pf_state / "seed_scratch" / "node_modules"
                w1_sc = pf_state / "sessions" / "w1" / "scratch" / "node_modules"
                for candidate in sorted(seed_sc.rglob("*")):
                    if extent_sample_checked >= 100:
                        break
                    if not candidate.is_file() or candidate.is_symlink():
                        continue
                    if candidate.stat().st_size < 4096:
                        continue
                    rel = candidate.relative_to(seed_sc)
                    peer = w1_sc / rel
                    if peer.is_file():
                        extent_sample_checked += 1
                        if files_share_physical_extents(candidate, peer):
                            extent_sample_shared += 1

            if i in session_counts:
                store.sync(truncate=True)
                usage = measure_tree_disk_usage([pf_state])
                pf_snapshots[i] = {
                    "store_init_ms": round(pf_init_ms, 2),
                    "dispatch_cumulative_ms": round(pf_dispatch_cum_ms, 2),
                    "total_ms": round(pf_init_ms + pf_dispatch_cum_ms, 2),
                    "per_session_mean_ms": round(statistics.fmean(pf_per_session_ms), 2),
                    **usage.to_dict(),
                }
        store.sync(truncate=True)
    finally:
        store.close()

    sqlite_nm_mentions = _count_sqlite_mentions(pf_db, "node_modules")
    assert sqlite_nm_mentions == {}, f"unexpected node_modules rows in store.sqlite3: {sqlite_nm_mentions}"
    sqlite_size_bytes = sum(
        Path(f"{pf_db}{suf}").stat().st_size for suf in ("", "-wal", "-shm") if Path(f"{pf_db}{suf}").exists()
    )

    for n in session_counts:
        b = bare_snapshots[n]
        g = git_snapshots[n]
        p = pf_snapshots[n]
        rows.append(
            {
                "sessions": n,
                "bare_cumulative_ms": b["cumulative_ms"],
                "bare_per_session_ms": b["per_session_mean_ms"],
                "bare_unique_physical_mb": b["unique_physical_mb"],
                "git_repo_init_ms": g["repo_init_ms"],
                "git_worktrees_cumulative_ms": g["worktrees_cumulative_ms"],
                "git_total_ms": g["total_ms"],
                "git_per_session_ms": g["per_session_mean_ms"],
                "git_unique_physical_mb": g["unique_physical_mb"],
                "pf_store_init_ms": p["store_init_ms"],
                "pf_dispatch_cumulative_ms": p["dispatch_cumulative_ms"],
                "pf_total_ms": p["total_ms"],
                "pf_per_session_ms": p["per_session_mean_ms"],
                "pf_unique_physical_mb": p["unique_physical_mb"],
                "pf_logical_mb": p["logical_mb"],
                "disk_ratio_git_over_pf": round(
                    g["unique_physical_bytes"] / max(p["unique_physical_bytes"], 1),
                    2,
                ),
                "disk_ratio_bare_over_pf": round(
                    b["unique_physical_bytes"] / max(p["unique_physical_bytes"], 1),
                    2,
                ),
            }
        )
        print(
            f"  [Suite 1c] N={n}: Bare={b['unique_physical_mb']:.1f}MB ({b['per_session_mean_ms']:.0f}ms/s) "
            f"| Git={g['unique_physical_mb']:.1f}MB ({g['per_session_mean_ms']:.0f}ms/s, init={g['repo_init_ms']:.0f}ms) "
            f"| PF={p['unique_physical_mb']:.1f}MB ({p['per_session_mean_ms']:.0f}ms/s, init={p['store_init_ms']:.0f}ms, "
            f"logical={p['logical_mb']:.1f}MB)",
            flush=True,
        )

    shutil.rmtree(sdir, ignore_errors=True)
    return {
        "seed_source": seed_source,
        "node_modules_top_entries": len(nm_top_entries),
        "seed_tree": seed_usage.to_dict(),
        "node_modules_tree": nm_usage.to_dict(),
        "pf_sqlite_node_modules_rows": sqlite_nm_mentions,
        "pf_sqlite_size_kb": round(sqlite_size_bytes / 1024.0, 2),
        "fiemap_extent_sharing_sample": {
            "checked_files_ge_4kb": extent_sample_checked,
            "shared_extents_files": extent_sample_shared,
            "sharing_ratio": round(extent_sample_shared / max(extent_sample_checked, 1), 4),
        },
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Suite 2: Concurrent `pf publish`, 3-way Merge & CAS Disk Growth (2/4/8/16)
# ---------------------------------------------------------------------------


def _write_session_file_direct(store: Store, session_id: str, relpath: str, data: bytes) -> None:
    """Write a file into a session via `View` (bypasses FUSE daemon overhead to stress core Store/WAL)."""
    view = View(store, session_id)
    pid = os.getpid()
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
    except OSError:
        fh = view.create(relpath, 0o100644, pid)
    try:
        view.write(fh, data, 0, pid)
        view.flush(fh, pid)
    finally:
        view.release(fh, pid)
    view.freeze_all()


def run_suite2_concurrency(
    work_root: Path,
    *,
    levels: Sequence[int],
    quick: bool,
) -> dict[str, Any]:
    """Benchmark 2/4/8/16 concurrent sessions on disjoint publish, 3-way merge, conflicts, and disk growth."""
    sdir = work_root / "s2"
    sdir.mkdir(parents=True, exist_ok=True)
    disjoint_rounds = 2 if quick else 5
    disk_artifact_mb = 4 if quick else 16

    concurrency_rows: list[dict[str, Any]] = []
    disk_growth_rows: list[dict[str, Any]] = []

    for n in levels:
        lvl_dir = sdir / f"n_{n}"
        lvl_dir.mkdir(parents=True, exist_ok=True)

        # ---- 2a. Disjoint Tier 1 concurrent publish ----
        seed_disj = lvl_dir / "seed_disj"
        (seed_disj / "src").mkdir(parents=True)
        for i in range(n):
            (seed_disj / "src" / f"mod_{i:02d}.py").write_text(f"VAL = {i}\n", encoding="utf-8")

        db_disj = lvl_dir / "pf_disj" / "store.sqlite3"
        with Store.initialize(db_disj, seed_disj, origin=f"conc-disj-{n}") as st:
            for i in range(n):
                st.dispatch(f"w{i}", worker_id=f"w{i}")

        disj_latencies: list[float] = []
        disj_errors = 0
        disj_total_pubs = 0
        t_disj_wall0 = time.perf_counter()
        for r in range(disjoint_rounds):
            # Pre-stage each worker's disjoint edit before barrier so we strictly measure concurrent publish contention
            with Store(db_disj) as stage_store:
                for i in range(n):
                    _write_session_file_direct(
                        stage_store,
                        f"w{i}",
                        f"src/mod_{i:02d}.py",
                        f"VAL = {i}\nROUND = {r}\n".encode(),
                    )
            barrier = threading.Barrier(n)

            def _pub_disj(
                idx: int,
                rnd: int = r,
                bar: threading.Barrier = barrier,
                db: Path = db_disj,
            ) -> tuple[float, str]:
                with Store(db) as s:
                    bar.wait()
                    t0 = time.perf_counter()
                    res = publish(s, f"w{idx}", f"disjoint r{rnd} w{idx}", run_gc=False)
                    dt = (time.perf_counter() - t0) * 1000.0
                    return dt, res.state

            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
                futs = [pool.submit(_pub_disj, i) for i in range(n)]
                for fut in futs:
                    dt, state = fut.result()
                    disj_latencies.append(dt)
                    if state == "published":
                        disj_total_pubs += 1
                    else:
                        disj_errors += 1
        disj_wall_s = time.perf_counter() - t_disj_wall0
        assert disj_errors == 0 and disj_total_pubs == n * disjoint_rounds

        # ---- 2b. Shared-file non-overlapping 3-way auto-merge concurrent publish ----
        seed_merge = lvl_dir / "seed_merge"
        seed_merge.mkdir(parents=True)
        # Leave 5 blank separator lines between every worker's section so 3-way merge hunks never overlap!
        sections = [
            f"# --- section {i:02d} ---\nSECTION_{i:02d} = 'base'\n\n\n\n\n"
            for i in range(n)
        ]
        base_shared_text = "".join(sections)
        (seed_merge / "shared.py").write_text(base_shared_text, encoding="utf-8")

        db_merge = lvl_dir / "pf_merge" / "store.sqlite3"
        with Store.initialize(db_merge, seed_merge, origin=f"conc-merge-{n}") as st:
            for i in range(n):
                st.dispatch(f"w{i}", worker_id=f"w{i}")
            for i in range(n):
                edited = base_shared_text.replace(
                    f"SECTION_{i:02d} = 'base'",
                    f"SECTION_{i:02d} = 'updated_by_w{i}'",
                )
                _write_session_file_direct(st, f"w{i}", "shared.py", edited.encode("utf-8"))

        barrier_m = threading.Barrier(n)
        merge_latencies: list[float] = []
        auto_merged_count = 0
        merge_errors = 0

        def _pub_merge(
            idx: int,
            db: Path = db_merge,
            bar: threading.Barrier = barrier_m,
        ) -> tuple[float, str, int]:
            with Store(db) as s:
                bar.wait()
                t0 = time.perf_counter()
                res = publish(s, f"w{idx}", f"3way merge w{idx}", run_gc=False)
                dt = (time.perf_counter() - t0) * 1000.0
                return dt, res.state, len(res.merged)

        t_m0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            for dt, state, m_cnt in (f.result() for f in [pool.submit(_pub_merge, i) for i in range(n)]):
                merge_latencies.append(dt)
                if state == "published":
                    auto_merged_count += m_cnt
                else:
                    merge_errors += 1
        merge_wall_s = time.perf_counter() - t_m0
        assert merge_errors == 0
        assert auto_merged_count == n - 1, f"expected {n - 1} auto-merges, got {auto_merged_count}"
        # Verify final trunk content preserves ALL N workers' edits!
        with Store(db_merge, read_only=True) as ro:
            head_row = ro.db.execute(
                "SELECT v.* FROM history h JOIN versions v ON v.id=h.version "
                "WHERE h.path='shared.py' ORDER BY h.publication DESC LIMIT 1"
            ).fetchone()
            assert head_row is not None
            final_text = ro.read_version_bytes(int(head_row["id"])).decode("utf-8")
            for i in range(n):
                assert f"SECTION_{i:02d} = 'updated_by_w{i}'" in final_text

        # ---- 2c. Overlapping Tier 1 conflict detection latency ----
        seed_t1c = lvl_dir / "seed_t1_conflict"
        seed_t1c.mkdir(parents=True)
        (seed_t1c / "hot.py").write_text("VALUE = 0\n", encoding="utf-8")
        db_t1c = lvl_dir / "pf_t1_conflict" / "store.sqlite3"
        with Store.initialize(db_t1c, seed_t1c, origin=f"conc-t1c-{n}") as st:
            for i in range(n):
                st.dispatch(f"w{i}", worker_id=f"w{i}")
                _write_session_file_direct(st, f"w{i}", "hot.py", f"VALUE = {i + 1}\n".encode())

        barrier_t1c = threading.Barrier(n)
        t1c_detect_latencies: list[float] = []
        t1c_wins = 0

        def _pub_t1c(
            idx: int,
            db: Path = db_t1c,
            bar: threading.Barrier = barrier_t1c,
        ) -> tuple[float, str, int]:
            with Store(db) as s:
                bar.wait()
                t0 = time.perf_counter()
                res = publish(s, f"w{idx}", f"t1 conflict w{idx}", run_gc=False)
                dt = (time.perf_counter() - t0) * 1000.0
                return dt, res.state, len(res.conflicts)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            for dt, state, c_cnt in (f.result() for f in [pool.submit(_pub_t1c, i) for i in range(n)]):
                if state == "published":
                    t1c_wins += 1
                else:
                    assert state == "conflict" and c_cnt == 1
                    t1c_detect_latencies.append(dt)
        assert t1c_wins == 1 and len(t1c_detect_latencies) == n - 1

        # ---- 2d. Concurrent Tier 2 binary conflict detection latency (with upstream freshness) ----
        seed_t2c = lvl_dir / "seed_t2_conflict"
        (seed_t2c / "build").mkdir(parents=True)
        (seed_t2c / "src.c").write_text("int f(void) { return 1; }\n", encoding="utf-8")
        db_t2c = lvl_dir / "pf_t2_conflict" / "store.sqlite3"
        with Store.initialize(db_t2c, seed_t2c, origin=f"conc-t2c-{n}") as st:
            for i in range(n):
                st.dispatch(f"w{i}", worker_id=f"w{i}")
                view = View(st, f"w{i}")
                rec = ActivityRecorder(st, f"w{i}", boundary=view)
                scope = rec.begin_activity(f"gcc -O{i % 4} src.c -o build/out.so", ".")
                fh = view.create("build/out.so", 0o100755, os.getpid())
                # Distinct binary payloads per worker (with NUL header -> Tier 2 artifact)
                view.write(fh, b"\x7fELF\x00" + f"worker-{i}-".encode() + bytes(range(256)) * 64, 0, os.getpid())
                view.flush(fh, os.getpid())
                view.release(fh, os.getpid())
                view.freeze_all()
                from pf_core.observer import CommandObservation

                rec.finish_activity(
                    scope,
                    observation=CommandObservation(
                        read_paths=("src.c",),
                        write_paths=("build/out.so",),
                        artifact_causal_inputs=(("build/out.so", ("src.c",)),),
                        exit_code=0,
                    ),
                )

        barrier_t2c = threading.Barrier(n)
        t2c_detect_latencies: list[float] = []
        t2c_wins = 0
        t2c_freshness_ok = 0

        def _pub_t2c(
            idx: int,
            db: Path = db_t2c,
            bar: threading.Barrier = barrier_t2c,
        ) -> tuple[float, str, tuple[dict[str, Any], ...]]:
            with Store(db) as s:
                bar.wait()
                t0 = time.perf_counter()
                res = publish(s, f"w{idx}", f"t2 conflict w{idx}", run_gc=False)
                dt = (time.perf_counter() - t0) * 1000.0
                return dt, res.state, res.conflicts

        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            for dt, state, conflicts in (f.result() for f in [pool.submit(_pub_t2c, i) for i in range(n)]):
                if state == "published":
                    t2c_wins += 1
                else:
                    assert state == "conflict" and len(conflicts) == 1
                    c0 = conflicts[0]
                    assert c0.get("kind") == "artifact" and c0.get("is_tier2") is True, c0
                    fc = c0.get("freshness_comparison") or {}
                    if isinstance(fc.get("ours"), dict) and isinstance(fc.get("peer"), dict):
                        t2c_freshness_ok += 1
                    t2c_detect_latencies.append(dt)
        assert t2c_wins == 1 and len(t2c_detect_latencies) == n - 1 and t2c_freshness_ok == n - 1

        # ---- 2e. CAS deduplicated disk growth curve (N sessions, identical 16 MB binary + per-worker source) ----
        seed_disk = lvl_dir / "seed_disk"
        (seed_disk / "build").mkdir(parents=True)
        (seed_disk / "src").mkdir(parents=True)
        shared_art_path = seed_disk / "build" / "shared_artifact.bin"
        _write_deterministic_binary(shared_art_path, disk_artifact_mb, seed=55_555)
        (seed_disk / "src" / "base.py").write_text("BASE = True\n", encoding="utf-8")

        # PF side: initialize with shared binary + N sessions each editing a 20 KB source & publishing identical binary
        pf_disk_dir = lvl_dir / "pf_disk"
        pf_disk_db = pf_disk_dir / "store.sqlite3"
        repro_bin = lvl_dir / "repro_artifact.bin"
        _write_deterministic_binary(repro_bin, disk_artifact_mb, seed=66_666)
        repro_bytes = repro_bin.read_bytes()

        with Store.initialize(pf_disk_db, seed_disk, origin=f"disk-growth-{n}") as st:
            for i in range(n):
                st.dispatch(f"w{i}", worker_id=f"w{i}")
            for i in range(n):
                _write_session_file_direct(
                    st,
                    f"w{i}",
                    f"src/worker_{i:02d}.py",
                    (f"# worker {i}\n" + ("x = 1234567890\n" * 1300)).encode("utf-8"),
                )
                # Every worker writes the identical reproducible build output into its session
                _write_session_file_direct(st, f"w{i}", f"build/repro_w{i:02d}.bin", repro_bytes)
                res = publish(st, f"w{i}", f"publish repro w{i}", run_gc=True)
                assert res.state == "published", res
            st.sync(truncate=True)

        pf_usage = measure_tree_disk_usage([pf_disk_dir])
        cas_obj_count = len([p for p in (pf_disk_dir / "cas" / "sha256").rglob("*") if p.is_file()])
        assert cas_obj_count == 2, f"expected exactly 2 deduplicated CAS objects (seed + repro), got {cas_obj_count}"

        # Git worktree side for exact same workload: N worktrees each holding seed binary + repro_w{i}.bin + source
        git_disk_dir = lvl_dir / "git_disk"
        _gb, gwt_repo = _init_git_bare_and_worktrees(seed_disk, git_disk_dir)
        for i in range(n):
            wt = _add_git_worktree(gwt_repo, git_disk_dir / "worktrees" / f"w{i}", f"w{i}")
            (wt / "src" / f"worker_{i:02d}.py").write_text(f"# worker {i}\n" + ("x = 1234567890\n" * 1300), encoding="utf-8")
            shutil.copy2(repro_bin, wt / "build" / f"repro_w{i:02d}.bin")
            _run_cmd(["git", "add", "-A"], cwd=wt, env=_GIT_ENV_BASE, timeout=180.0)
            _run_cmd(["git", "commit", "--quiet", "-m", f"w{i} repro"], cwd=wt, env=_GIT_ENV_BASE, timeout=180.0)
            if i > 0:
                _run_cmd(["git", "pull", "--quiet", "--no-edit", "origin", "main"], cwd=wt, env=_GIT_ENV_BASE, timeout=180.0)
            _run_cmd(["git", "push", "--quiet", "origin", "HEAD:main"], cwd=wt, env=_GIT_ENV_BASE, timeout=180.0)
        git_usage = measure_tree_disk_usage([git_disk_dir])
        git_obj_usage = measure_tree_disk_usage([git_disk_dir / "bare.git", git_disk_dir / "worktrees.git"])
        git_wt_usage = measure_tree_disk_usage([git_disk_dir / "worktrees"])

        # Naive logical bytes if all N sessions hold seed + N repro binaries
        logical_repro_mb = round((1 + n) * disk_artifact_mb, 2)

        disj_sum = _latency_summary(disj_latencies)
        merge_sum = _latency_summary(merge_latencies)
        t1c_sum = _latency_summary(t1c_detect_latencies)
        t2c_sum = _latency_summary(t2c_detect_latencies)

        concurrency_rows.append(
            {
                "sessions": n,
                "disjoint_publishes": disj_total_pubs,
                "disjoint_wall_ms": round(disj_wall_s * 1000.0, 2),
                "disjoint_throughput_ops_s": round(disj_total_pubs / max(disj_wall_s, 1e-6), 2),
                "disjoint_p50_ms": disj_sum["p50_ms"],
                "disjoint_p95_ms": disj_sum["p95_ms"],
                "disjoint_max_ms": disj_sum["max_ms"],
                "merge3way_publishes": n,
                "merge3way_auto_merges": auto_merged_count,
                "merge3way_wall_ms": round(merge_wall_s * 1000.0, 2),
                "merge3way_throughput_ops_s": round(n / max(merge_wall_s, 1e-6), 2),
                "merge3way_p50_ms": merge_sum["p50_ms"],
                "merge3way_p95_ms": merge_sum["p95_ms"],
                "merge3way_max_ms": merge_sum["max_ms"],
                "t1_conflict_p50_ms": t1c_sum["p50_ms"],
                "t1_conflict_p95_ms": t1c_sum["p95_ms"],
                "t1_conflict_max_ms": t1c_sum["max_ms"],
                "t2_binary_conflict_p50_ms": t2c_sum["p50_ms"],
                "t2_binary_conflict_p95_ms": t2c_sum["p95_ms"],
                "t2_binary_conflict_max_ms": t2c_sum["max_ms"],
                "t2_freshness_verified_ratio": round(t2c_freshness_ok / max(n - 1, 1), 4),
                "errors": disj_errors + merge_errors,
            }
        )
        disk_growth_rows.append(
            {
                "sessions": n,
                "artifact_size_mb": disk_artifact_mb,
                "cas_unique_objects": cas_obj_count,
                "logical_artifacts_mb": logical_repro_mb,
                "pf_unique_physical_mb": pf_usage.to_dict()["unique_physical_mb"],
                "pf_allocated_mb": pf_usage.to_dict()["allocated_mb"],
                "git_object_store_unique_mb": git_obj_usage.to_dict()["unique_physical_mb"],
                "git_worktrees_unique_mb": git_wt_usage.to_dict()["unique_physical_mb"],
                "git_unique_physical_mb": git_usage.to_dict()["unique_physical_mb"],
                "git_logical_mb": git_usage.to_dict()["logical_mb"],
                "disk_ratio_git_over_pf": round(
                    git_usage.unique_physical_bytes / max(pf_usage.unique_physical_bytes, 1),
                    2,
                ),
            }
        )
        print(
            f"  [Suite 2] N={n:>2d}: disj={disj_total_pubs / max(disj_wall_s, 1e-6):.1f} pub/s (p50={disj_sum['p50_ms']:.1f}ms) "
            f"| 3way={n / max(merge_wall_s, 1e-6):.1f} pub/s (merges={auto_merged_count}, p50={merge_sum['p50_ms']:.1f}ms) "
            f"| t2_conflict p50={t2c_sum['p50_ms']:.1f}ms "
            f"| disk PF={pf_usage.unique_physical_bytes / MB:.1f}MB vs Git={git_usage.unique_physical_bytes / MB:.1f}MB",
            flush=True,
        )

        shutil.rmtree(lvl_dir, ignore_errors=True)

    shutil.rmtree(sdir, ignore_errors=True)
    return {
        "levels": list(levels),
        "disjoint_rounds": disjoint_rounds,
        "disk_artifact_mb": disk_artifact_mb,
        "concurrency_rows": concurrency_rows,
        "disk_growth_rows": disk_growth_rows,
    }


# ---------------------------------------------------------------------------
# Suite 3: WP-2 OS Process-Tree Causal Lineage Precision / Recall Benchmark
# ---------------------------------------------------------------------------


def _artifact_inputs_in_db(store: Store, act_id: str, artifact_path: str) -> set[str]:
    out: set[str] = set()
    try:
        g_rows = store.db.execute(
            """
            SELECT g.input_path
            FROM pf_activity_writes w
            JOIN pf_artifact_input_groups g
              ON g.act_id = w.act_id AND g.input_group = w.input_group
            WHERE w.act_id = ? AND w.path = ? AND w.input_group IS NOT NULL
              AND g.input_path != w.path
            """,
            (act_id, artifact_path),
        ).fetchall()
        out.update(str(r["input_path"]) for r in g_rows)
    except sqlite3.OperationalError:
        pass
    try:
        rows = store.db.execute(
            """
            SELECT input_path
            FROM pf_artifact_inputs
            WHERE act_id = ? AND artifact_path = ? AND input_path != ?
            """,
            (act_id, artifact_path, artifact_path),
        ).fetchall()
        out.update(str(r["input_path"]) for r in rows)
    except sqlite3.OperationalError:
        pass
    return out


def _score_case(
    *,
    case_id: str,
    category: str,
    group: str,
    description: str,
    artifact_path: str,
    expected_inputs: set[str],
    distractor_inputs: set[str],
    observed_inputs: set[str],
    mutation_tp: int,
    mutation_fn: int,
    mutation_tn: int,
    mutation_fp: int,
    traced_ms: float,
    untraced_ms: float | None,
    event_count: int,
    malformed_lines: int,
    boundary_note: str = "",
) -> dict[str, Any]:
    tp_set = expected_inputs & observed_inputs
    fn_set = expected_inputs - observed_inputs
    fp_set = observed_inputs - expected_inputs
    tn_set = distractor_inputs - observed_inputs

    tp, fn, fp, tn = len(tp_set), len(fn_set), len(fp_set), len(tn_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    overhead_pct = (
        round(((traced_ms - untraced_ms) / max(untraced_ms, 0.001)) * 100.0, 1)
        if untraced_ms is not None
        else None
    )
    return {
        "case_id": case_id,
        "category": category,
        "group": group,
        "description": description,
        "artifact_path": artifact_path,
        "expected_inputs": sorted(expected_inputs),
        "distractor_inputs": sorted(distractor_inputs),
        "observed_inputs": sorted(observed_inputs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "missing_fn": sorted(fn_set),
        "spurious_fp": sorted(fp_set),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mutation_tp": mutation_tp,
        "mutation_fn": mutation_fn,
        "mutation_tn": mutation_tn,
        "mutation_fp": mutation_fp,
        "traced_ms": round(traced_ms, 2),
        "untraced_ms": round(untraced_ms, 2) if untraced_ms is not None else None,
        "trace_overhead_pct": overhead_pct,
        "event_count": event_count,
        "malformed_lines": malformed_lines,
        "boundary_note": boundary_note,
    }


def _verify_staleness_mutations(
    mnt: Path,
    host_store: Store,
    session_id: str,
    artifact_path: str,
    expected_inputs: Sequence[str],
    distractor_inputs: Sequence[str],
) -> tuple[int, int, int, int]:
    """Mutate distractors first (expect 0 FP), then each true input individually (expect TP)."""
    mut_tn = mut_fp = mut_tp = mut_fn = 0

    # Save originals so each single-file mutation is independent!
    originals: dict[str, bytes] = {}
    for rel in (*expected_inputs, *distractor_inputs):
        p = mnt / rel
        if p.is_file():
            originals[rel] = p.read_bytes()

    for rel in distractor_inputs:
        p = mnt / rel
        if not p.is_file():
            continue
        p.write_bytes(originals[rel] + b"\n# distractor mutation\n")
        stale_paths = {a.artifact_path for a in StalenessEngine(host_store, session_id).analyze().stale_artifacts}
        if artifact_path in stale_paths:
            mut_fp += 1
        else:
            mut_tn += 1
        p.write_bytes(originals[rel])

    for rel in expected_inputs:
        p = mnt / rel
        if not p.is_file():
            continue
        # Restore baseline state? Writing original bytes creates a new version, so check drift directly
        # after mutating ONLY this input while all others remain at version recorded in pf_artifact_inputs!
        p.write_bytes(originals[rel] + b"\n/* input mutation */\n" if rel.endswith(".c") else originals[rel] + b"\n# mut\n")
        st = StalenessEngine(host_store, session_id).analyze()
        hit = any(
            a.artifact_path == artifact_path and any(d.input_path == rel for d in a.direct_drifts)
            for a in st.stale_artifacts
        )
        if hit:
            mut_tp += 1
        else:
            mut_fn += 1

    return mut_tp, mut_fn, mut_tn, mut_fp


def run_suite3_posix_lineage(work_root: Path) -> dict[str, Any]:
    """Benchmark WP-2 exact causal lineage over real `libfuse3` + static C11 `pf-trace`."""
    assert PF_TRACE_BIN.is_file(), f"missing static pf-trace binary at {PF_TRACE_BIN}"
    sdir = work_root / "s3"
    sdir.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    case_seq = 0

    def _run_traced_case(
        slug: str,
        seed_builder: Any,
        cmd_argv: Sequence[str],
        cmd_label: str,
        artifact_specs: Sequence[tuple[str, str, str, str, set[str], set[str], str]],
    ) -> None:
        nonlocal case_seq
        case_seq += 1
        cdir = sdir / f"c{case_seq:02d}"
        seed = cdir / "seed"
        seed.mkdir(parents=True, exist_ok=True)
        seed_builder(seed)
        if not (seed / "pf.toml").exists():
            (seed / "pf.toml").write_text('[derived]\ninclude = ["*.bin"]\n', encoding="utf-8")

        # Untraced baseline timing on bare copy
        bare_dir = cdir / "bare_timing"
        shutil.copytree(seed, bare_dir)
        t_u0 = time.perf_counter()
        u_proc = _run_cmd(cmd_argv, cwd=bare_dir, check=True)
        untraced_ms = (time.perf_counter() - t_u0) * 1000.0
        assert u_proc.returncode == 0
        shutil.rmtree(bare_dir, ignore_errors=True)

        db_path = cdir / "pf-state" / "store.sqlite3"
        with Store.initialize(db_path, seed, origin=f"bench-lineage-{slug}") as st:
            st.dispatch("w1", worker_id="w1")

        mnt = cdir / "mnt"
        with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted, Store(db_path) as host_store:
            runner = ValidationRunner(host_store, "w1", mnt, boundary=mounted, trace_bin=PF_TRACE_BIN)
            t0 = time.perf_counter()
            res = runner.run(list(cmd_argv), cmd_label=cmd_label)
            traced_ms = (time.perf_counter() - t0) * 1000.0
            assert res.returncode == 0, f"{slug} failed: stdout={res.stdout}\nstderr={res.stderr}"
            trace_file = next(runner.trace_dir.glob(f"{res.act_id}-*.jsonl"), None)
            parsed_trace = parse_trace_file(trace_file) if trace_file is not None and trace_file.is_file() else None
            ev_count = len(parsed_trace.events) if parsed_trace is not None else 0
            malformed = parsed_trace.malformed_lines if parsed_trace is not None else 0

            for case_id, category, group, desc, art_path, expected, distractors, note in artifact_specs:
                observed = _artifact_inputs_in_db(host_store, res.activity.act_id, art_path)
                mut_tp, mut_fn, mut_tn, mut_fp = _verify_staleness_mutations(
                    mnt,
                    host_store,
                    "w1",
                    art_path,
                    sorted(expected),
                    sorted(distractors),
                )
                scored = _score_case(
                    case_id=case_id,
                    category=category,
                    group=group,
                    description=desc,
                    artifact_path=art_path,
                    expected_inputs=expected,
                    distractor_inputs=distractors,
                    observed_inputs=observed,
                    mutation_tp=mut_tp,
                    mutation_fn=mut_fn,
                    mutation_tn=mut_tn,
                    mutation_fp=mut_fp,
                    traced_ms=traced_ms,
                    untraced_ms=untraced_ms,
                    event_count=ev_count,
                    malformed_lines=malformed,
                    boundary_note=note,
                )
                cases.append(scored)
                print(
                    f"  [Suite 3] {case_id:<26s} [{group:<8s}] P={scored['precision']:.2f} R={scored['recall']:.2f} "
                    f"(TP={scored['tp']} FP={scored['fp']} FN={scored['fn']} TN={scored['tn']}) "
                    f"mut(TP={mut_tp}/FN={mut_fn}/FP={mut_fp}) {traced_ms:.0f}ms",
                    flush=True,
                )

        shutil.rmtree(cdir, ignore_errors=True)

    # --- Category 1: Build + smoke-test compound command (`&&`) ---
    def _seed_cat1(seed: Path) -> None:
        (seed / "pkg").mkdir(parents=True)
        (seed / "pkg" / "__init__.py").write_text("PKG_VER = 1\n", encoding="utf-8")
        (seed / "pkg" / "pure_py.py").write_text("def pure(x): return x + 1\n", encoding="utf-8")
        (seed / "pkg" / "ext.c").write_text("int fast_add(int a, int b) { return a + b; }\n", encoding="utf-8")
        (seed / "pkg" / "_iso_build.py").write_text(
            "import subprocess\n"
            "import pkg.pure_py\n"
            "assert pkg.pure_py.pure(1) == 2\n"
            "subprocess.run(['gcc', '-shared', '-fPIC', 'pkg/ext.c', '-o', 'pkg/ext.so'], check=True)\n",
            encoding="utf-8",
        )
        (seed / "pkg" / "bench.py").write_text(
            "import ctypes\n"
            "lib = ctypes.CDLL('./pkg/ext.so')\n"
            "assert lib.fast_add(2, 3) == 5\n",
            encoding="utf-8",
        )

    _run_traced_case(
        "cat1_compound_build_smoke",
        _seed_cat1,
        ["/bin/sh", "-c", "python3 -m pkg._iso_build && python3 pkg/bench.py"],
        "python3 -m pkg._iso_build && python3 pkg/bench.py",
        [
            (
                "cat1_compound_build_smoke",
                "Cat1: Build+Smoke (&&)",
                "core",
                "Compound python build spawning gcc + sequential smoke test (4.4-PF-001 a61)",
                "pkg/ext.so",
                {"pkg/ext.c"},
                {"pkg/__init__.py", "pkg/pure_py.py", "pkg/_iso_build.py", "pkg/bench.py"},
                "",
            )
        ],
    )

    # --- Category 2: Sequential shell script (`sh build_so.sh`) ---
    def _seed_cat2(seed: Path) -> None:
        (seed / "src").mkdir(parents=True)
        (seed / "build").mkdir(parents=True)
        (seed / "src" / "kern.c").write_text("int mul(int a, int b) { return a * b; }\n", encoding="utf-8")
        (seed / "smoke.py").write_text(
            "import ctypes\n"
            "lib = ctypes.CDLL('./build/libkern.so')\n"
            "assert lib.mul(3, 4) == 12\n",
            encoding="utf-8",
        )
        (seed / "build_so.sh").write_text(
            "#!/bin/sh\nset -e\ngcc -shared -fPIC src/kern.c -o build/libkern.so\npython3 smoke.py\n",
            encoding="utf-8",
        )

    _run_traced_case(
        "cat2_sequential_script",
        _seed_cat2,
        ["/bin/sh", "build_so.sh"],
        "sh build_so.sh",
        [
            (
                "cat2_sequential_script",
                "Cat2: Sequential Script",
                "core",
                "Sequential gcc compile then python smoke inside shell script (4.4-PF-002 a654)",
                "build/libkern.so",
                {"src/kern.c"},
                {"smoke.py", "build_so.sh"},
                "",
            )
        ],
    )

    # --- Category 3a: Concurrent shell pipeline (`cat | python3 > out`) ---
    def _seed_cat3(seed: Path) -> None:
        (seed / "out").mkdir(parents=True)
        (seed / "in_pipe.txt").write_text("hello pipe\n", encoding="utf-8")
        (seed / "in_redir.txt").write_text("hello redir\n", encoding="utf-8")
        (seed / "unrelated.txt").write_text("ignore me\n", encoding="utf-8")
        (seed / "tr.py").write_text(
            "import sys\n"
            "data = sys.stdin.buffer.read().upper()\n"
            "sys.stdout.buffer.write(b'\\x00BIN:' + data)\n",
            encoding="utf-8",
        )

    _run_traced_case(
        "cat3a_pipeline",
        _seed_cat3,
        [
            "/bin/sh",
            "-c",
            "cat in_pipe.txt | python3 tr.py > out/pipe.bin && cat unrelated.txt > /dev/null",
        ],
        "cat in_pipe.txt | python3 tr.py > out/pipe.bin && cat unrelated.txt > /dev/null",
        [
            (
                "cat3a_concurrent_pipeline",
                "Cat3: Pipeline & Redir",
                "core",
                "Concurrent sibling shell pipeline `cat in | python3 tr.py > out` + distractor",
                "out/pipe.bin",
                {"in_pipe.txt", "tr.py"},
                {"unrelated.txt", "in_redir.txt"},
                "",
            )
        ],
    )

    # --- Category 3b: Non-O_CLOEXEC `< in > out` redirection ---
    _run_traced_case(
        "cat3b_redirection",
        _seed_cat3,
        [
            "/bin/sh",
            "-c",
            "python3 tr.py < in_redir.txt > out/redir.bin && cat unrelated.txt > /dev/null",
        ],
        "python3 tr.py < in_redir.txt > out/redir.bin && cat unrelated.txt > /dev/null",
        [
            (
                "cat3b_stdin_stdout_redir",
                "Cat3: Pipeline & Redir",
                "core",
                "Cross-execve non-O_CLOEXEC `< in > out` shell redirection + distractor",
                "out/redir.bin",
                {"in_redir.txt", "tr.py"},
                {"unrelated.txt", "in_pipe.txt"},
                "",
            )
        ],
    )

    # --- Category 4a: Multi-threading (`CLONE_THREAD` via ThreadPoolExecutor) ---
    def _seed_cat4_thread(seed: Path) -> None:
        (seed / "out").mkdir(parents=True)
        (seed / "in_thread_a.txt").write_text("TA", encoding="utf-8")
        (seed / "in_thread_b.txt").write_text("TB", encoding="utf-8")
        (seed / "unrelated_later.txt").write_text("UL", encoding="utf-8")
        (seed / "run_threaded.py").write_text(
            "from concurrent.futures import ThreadPoolExecutor\n"
            "from pathlib import Path\n"
            "def read_a(): return Path('in_thread_a.txt').read_bytes()\n"
            "def read_b(): return Path('in_thread_b.txt').read_bytes()\n"
            "def write_out(payload): Path('out/threaded.bin').write_bytes(b'\\x00TH:' + payload)\n"
            "with ThreadPoolExecutor(max_workers=3) as ex:\n"
            "    fa = ex.submit(read_a)\n"
            "    fb = ex.submit(read_b)\n"
            "    ex.submit(write_out, fa.result() + fb.result()).result()\n",
            encoding="utf-8",
        )

    _run_traced_case(
        "cat4a_multithreading",
        _seed_cat4_thread,
        ["/bin/sh", "-c", "python3 run_threaded.py && cat unrelated_later.txt > /dev/null"],
        "python3 run_threaded.py && cat unrelated_later.txt > /dev/null",
        [
            (
                "cat4a_clone_thread",
                "Cat4: Threads & Fork",
                "core",
                "Multi-threaded reader/writer sharing tgid (CLONE_THREAD)",
                "out/threaded.bin",
                {"run_threaded.py", "in_thread_a.txt", "in_thread_b.txt"},
                {"unrelated_later.txt"},
                "",
            )
        ],
    )

    # --- Category 4b: No-exec `os.fork()` (child writes & pipe-back to parent) ---
    def _seed_cat4_fork_child(seed: Path) -> None:
        (seed / "out").mkdir(parents=True)
        (seed / "in_fork_parent.txt").write_text("FP", encoding="utf-8")
        (seed / "in_fork_child.txt").write_text("FC", encoding="utf-8")
        (seed / "unrelated_later.txt").write_text("UL", encoding="utf-8")
        (seed / "run_fork_child.py").write_text(
            "import os\nfrom pathlib import Path\n"
            "parent_data = Path('in_fork_parent.txt').read_bytes()\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    child_data = Path('in_fork_child.txt').read_bytes()\n"
            "    Path('out/fork_child.bin').write_bytes(b'\\x00FK:' + parent_data + child_data)\n"
            "    os._exit(0)\n"
            "os.waitpid(pid, 0)\n",
            encoding="utf-8",
        )

    _run_traced_case(
        "cat4b_no_exec_fork_child",
        _seed_cat4_fork_child,
        ["/bin/sh", "-c", "python3 run_fork_child.py && cat unrelated_later.txt > /dev/null"],
        "python3 run_fork_child.py && cat unrelated_later.txt > /dev/null",
        [
            (
                "cat4b_no_exec_fork_child",
                "Cat4: Threads & Fork",
                "core",
                "No-exec os.fork() child inheriting parent memory read + own read",
                "out/fork_child.bin",
                {"run_fork_child.py", "in_fork_parent.txt", "in_fork_child.txt"},
                {"unrelated_later.txt"},
                "",
            )
        ],
    )

    def _seed_cat4_fork_pool(seed: Path) -> None:
        (seed / "out").mkdir(parents=True)
        (seed / "in_pool_worker.txt").write_text("PW", encoding="utf-8")
        (seed / "unrelated_later.txt").write_text("UL", encoding="utf-8")
        (seed / "run_fork_pool.py").write_text(
            "import os\nfrom pathlib import Path\n"
            "r_fd, w_fd = os.pipe()\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    os.close(r_fd)\n"
            "    os.write(w_fd, Path('in_pool_worker.txt').read_bytes())\n"
            "    os.close(w_fd)\n"
            "    os._exit(0)\n"
            "os.close(w_fd)\n"
            "got = os.read(r_fd, 64)\n"
            "os.close(r_fd)\n"
            "os.waitpid(pid, 0)\n"
            "Path('out/fork_pool.bin').write_bytes(b'\\x00PL:' + got)\n",
            encoding="utf-8",
        )

    _run_traced_case(
        "cat4c_no_exec_fork_pool",
        _seed_cat4_fork_pool,
        ["/bin/sh", "-c", "python3 run_fork_pool.py && cat unrelated_later.txt > /dev/null"],
        "python3 run_fork_pool.py && cat unrelated_later.txt > /dev/null",
        [
            (
                "cat4c_no_exec_fork_pool",
                "Cat4: Threads & Fork",
                "core",
                "No-exec multiprocessing-style fork worker returning data via pipe to parent writer",
                "out/fork_pool.bin",
                {"run_fork_pool.py", "in_pool_worker.txt"},
                {"unrelated_later.txt"},
                "",
            )
        ],
    )

    # --- Category 5: Cross-`/tmp/a.o` codegen -> compile -> link chain ---
    def _seed_cat5(seed: Path) -> None:
        (seed / "build").mkdir(parents=True)
        (seed / "spec.txt").write_text("42\n", encoding="utf-8")
        (seed / "codegen.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            "val = int(Path(sys.argv[1]).read_text().strip())\n"
            "Path(sys.argv[2]).write_text(f'int answer(void) {{ return {val}; }}\\n')\n",
            encoding="utf-8",
        )
        (seed / "smoke_gen.py").write_text(
            "import ctypes\nlib = ctypes.CDLL('./build/libgen.so')\nassert lib.answer() == 42\n",
            encoding="utf-8",
        )

    _run_traced_case(
        "cat5_cross_tmp_chain",
        _seed_cat5,
        [
            "/bin/sh",
            "-c",
            "GEN=/tmp/pf_bench_gen_$$.c; OBJ=/tmp/pf_bench_a_$$.o; "
            'python3 codegen.py spec.txt "$GEN" && '
            'gcc -c -fPIC "$GEN" -o "$OBJ" && '
            'gcc -shared "$OBJ" -o build/libgen.so && '
            'rm -f "$GEN" "$OBJ" && '
            "python3 smoke_gen.py",
        ],
        "codegen -> /tmp/gen.c -> /tmp/a.o -> build/libgen.so && smoke",
        [
            (
                "cat5_cross_tmp_chain",
                "Cat5: Cross-/tmp Chain",
                "core",
                "Multi-stage codegen -> /tmp/gen.c -> /tmp/a.o -> libgen.so + smoke test",
                "build/libgen.so",
                {"codegen.py", "spec.txt"},
                {"smoke_gen.py"},
                "",
            )
        ],
    )

    # --- Category 6: Pseudo-fs & Tier 3 scratch (`__pycache__/*.pyc`) anti-collapse ---
    def _seed_cat6(seed: Path) -> None:
        (seed / "pkg").mkdir(parents=True)
        (seed / "out").mkdir(parents=True)
        # Non-empty package init so Python performs a positive-byte read (0-byte EOF reads
        # are observational only under TB4-R3-7.7).
        (seed / "pkg" / "__init__.py").write_text("# pkg\n", encoding="utf-8")
        (seed / "pkg" / "shared_util.py").write_text("def tag(b): return b'\\x00U:' + b\n", encoding="utf-8")
        (seed / "in_a.txt").write_text("AAA", encoding="utf-8")
        (seed / "in_b.txt").write_text("BBB", encoding="utf-8")
        (seed / "job_a.py").write_text(
            "from pathlib import Path\nfrom pkg.shared_util import tag\n"
            "Path('/dev/null').write_bytes(b'noise')\n"
            "_ = Path('/proc/self/stat').read_text()\n"
            "Path('out/art_a.bin').write_bytes(tag(Path('in_a.txt').read_bytes()))\n",
            encoding="utf-8",
        )
        (seed / "job_b.py").write_text(
            "from pathlib import Path\nfrom pkg.shared_util import tag\n"
            "_ = Path('/dev/null').read_bytes()\n"
            "_ = Path('/proc/self/stat').read_text()\n"
            "Path('out/art_b.bin').write_bytes(tag(Path('in_b.txt').read_bytes()))\n",
            encoding="utf-8",
        )

    _run_traced_case(
        "cat6a_pseudo_fs_scratch_art_a",
        _seed_cat6,
        [
            "/bin/sh",
            "-c",
            "env -u PYTHONDONTWRITEBYTECODE python3 job_a.py && env -u PYTHONDONTWRITEBYTECODE python3 job_b.py",
        ],
        "job_a && job_b (shared /dev/null, /proc/self/stat, __pycache__/*.pyc)",
        [
            (
                "cat6a_pseudo_fs_art_a",
                "Cat6: Pseudo-FS & Scratch",
                "core",
                "Shared /dev/null, /proc/self/stat & __pycache__/*.pyc must not collapse job_b into art_a",
                "out/art_a.bin",
                {"in_a.txt", "job_a.py", "pkg/__init__.py", "pkg/shared_util.py"},
                {"in_b.txt", "job_b.py"},
                "",
            )
        ],
    )
    _run_traced_case(
        "cat6b_pseudo_fs_scratch_art_b",
        _seed_cat6,
        [
            "/bin/sh",
            "-c",
            "env -u PYTHONDONTWRITEBYTECODE python3 job_a.py && env -u PYTHONDONTWRITEBYTECODE python3 job_b.py",
        ],
        "job_a && job_b (shared /dev/null, /proc/self/stat, __pycache__/*.pyc)",
        [
            (
                "cat6b_pseudo_fs_art_b",
                "Cat6: Pseudo-FS & Scratch",
                "core",
                "Shared /dev/null, /proc/self/stat & __pycache__/*.pyc must not collapse job_a into art_b",
                "out/art_b.bin",
                {"in_b.txt", "job_b.py", "pkg/__init__.py", "pkg/shared_util.py"},
                {"in_a.txt", "job_a.py"},
                "",
            )
        ],
    )

    # --- Optional bonus real no-Python BusyBox container check (if image available) ---
    busybox_verified: dict[str, Any] = {"available": False}
    if _docker_image_available(BUSYBOX_DOCKER_IMAGE):
        bb_dir = sdir / "busybox_bonus"
        seed = bb_dir / "seed"
        seed.mkdir(parents=True)
        (seed / "in_pipe.txt").write_text("alpha\n", encoding="utf-8")
        (seed / "in_r1.txt").write_text("beta\n", encoding="utf-8")
        (seed / "smoke.txt").write_text("smoke\n", encoding="utf-8")
        (seed / "pipeline.sh").write_text(
            "#!/bin/sh\nset -e\ncat in_pipe.txt | sed 's/a/A/g' > out_pipe.bin\n"
            "tr a-z A-Z < in_r1.txt > out_r1.bin\ncat smoke.txt > /dev/null\n",
            encoding="utf-8",
        )
        trace_dir = bb_dir / "pf-trace"
        trace_dir.mkdir()
        work_dir = bb_dir / "work"
        shutil.copytree(seed, work_dir)
        docker_prefix = [
            "docker",
            "run",
            "--rm",
            "--label",
            "org.provenancefs.bench=tb4-r2-3.1",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            f"{PF_TRACE_BIN}:{CONTAINER_TRACE_BIN}:ro",
            "-v",
            f"{trace_dir}:{PF_TRACE_DIR}",
            "-v",
            f"{work_dir}:/work",
            "-w",
            "/work",
            BUSYBOX_DOCKER_IMAGE,
        ]
        t_bb0 = time.perf_counter()
        traced_bb = run_observed_command(
            ["/bin/sh", "pipeline.sh"],
            host_trace_path=trace_dir / "bb.jsonl",
            container_trace_path=f"{PF_TRACE_DIR}/bb.jsonl",
            trace_bin=CONTAINER_TRACE_BIN,
            exec_prefix=docker_prefix,
            attempt_id="bench_bb_01",
            budget=TimeoutBudget(command_timeout_sec=30.0),
            workspace_root="/work",
        )
        bb_ms = (time.perf_counter() - t_bb0) * 1000.0
        assert traced_bb.returncode == 0
        bb_causal = traced_bb.observation.artifact_causal_inputs_map
        busybox_verified = {
            "available": True,
            "image": BUSYBOX_DOCKER_IMAGE,
            "returncode": traced_bb.returncode,
            "wall_ms": round(bb_ms, 2),
            "malformed_lines": traced_bb.observation.malformed_lines,
            "has_proc_exit": any(ev.kind == TraceEventKind.PROC_EXIT for ev in traced_bb.events),
            "out_pipe_inputs": list(bb_causal.get("out_pipe.bin", ())),
            "out_r1_inputs": list(bb_causal.get("out_r1.bin", ())),
            "exact_match": (
                bb_causal.get("out_pipe.bin") == ("in_pipe.txt",)
                and bb_causal.get("out_r1.bin") == ("in_r1.txt",)
                and all("smoke.txt" not in v for v in bb_causal.values())
            ),
        }
        shutil.rmtree(bb_dir, ignore_errors=True)

    # --- Extreme Boundary Suite: `argv` / `envp`-mediated implicit edges ---
    # Boundary B1: Shell command substitution `VAL=$(cat cfg.txt); gcc -DVAL="$VAL" ...`
    def _seed_b1_shell_argv(seed: Path) -> None:
        (seed / "src").mkdir(parents=True)
        (seed / "build").mkdir(parents=True)
        (seed / "cfg.txt").write_text("42\n", encoding="utf-8")
        (seed / "unrelated.txt").write_text("noise\n", encoding="utf-8")
        (seed / "src" / "val.c").write_text("int get_val(void) { return VAL; }\n", encoding="utf-8")

    _run_traced_case(
        "boundary_b1_shell_cmdsub_argv",
        _seed_b1_shell_cmdsub := _seed_b1_shell_argv,
        [
            "/bin/sh",
            "-c",
            'VAL=$(cat cfg.txt); gcc -DVAL="$VAL" -shared -fPIC src/val.c -o build/libval.so && cat unrelated.txt > /dev/null',
        ],
        'VAL=$(cat cfg.txt); gcc -DVAL="$VAL" -shared -fPIC src/val.c -o build/libval.so',
        [
            (
                "boundary_b1_shell_argv",
                "Boundary: argv $(cat)",
                "boundary",
                "Shell `VAL=$(cat cfg.txt); gcc -DVAL=$VAL src/val.c`: cfg.txt crosses execve solely via argv",
                "build/libval.so",
                {"src/val.c", "cfg.txt"},
                {"unrelated.txt"},
                "Known OS execve-barrier boundary: `sh` captures `$(cat cfg.txt)` into memory and passes `-DVAL=42` via argv; `pf-trace` intentionally does not parse arbitrary argv strings.",
            )
        ],
    )
    del _seed_b1_shell_cmdsub

    # Boundary B2: Python driver reads `params.json`, passes via `argv` & `env` to `subprocess.run`
    def _seed_b2_py_argv_env(seed: Path) -> None:
        (seed / "out").mkdir(parents=True)
        (seed / "params.json").write_text('{"k": 7}\n', encoding="utf-8")
        (seed / "unrelated.txt").write_text("noise\n", encoding="utf-8")
        (seed / "emit.py").write_text(
            "import os, sys\nfrom pathlib import Path\n"
            "payload = (sys.argv[1] + ':' + os.environ.get('PARAM_ENV', '')).encode()\n"
            "Path('out/argv_art.bin').write_bytes(b'\\x00AR:' + payload)\n",
            encoding="utf-8",
        )
        (seed / "driver.py").write_text(
            "import json, os, subprocess\nfrom pathlib import Path\n"
            "k = str(json.loads(Path('params.json').read_text())['k'])\n"
            "env = dict(os.environ, PARAM_ENV=k)\n"
            "subprocess.run(['python3', 'emit.py', k], env=env, check=True)\n",
            encoding="utf-8",
        )

    _run_traced_case(
        "boundary_b2_py_argv_env",
        _seed_b2_py_argv_env,
        ["/bin/sh", "-c", "python3 driver.py && cat unrelated.txt > /dev/null"],
        "python3 driver.py (argv + envp cross-execve)",
        [
            (
                "boundary_b2_py_argv_env",
                "Boundary: argv/envp",
                "boundary",
                "Python driver reads params.json and passes scalar via argv/envp across subprocess execve",
                "out/argv_art.bin",
                {"emit.py", "params.json", "driver.py"},
                {"unrelated.txt"},
                "Known OS execve-barrier boundary: parent reads `params.json` and transmits scalar via argv/envp without any shared file, pipe, or inherited non-O_CLOEXEC fd.",
            )
        ],
    )

    # Boundary B3 (Control): Same Python driver passing parameters via `/tmp` file -> 100% Recall!
    def _seed_b3_file_control(seed: Path) -> None:
        (seed / "out").mkdir(parents=True)
        (seed / "params.json").write_text('{"k": 7}\n', encoding="utf-8")
        (seed / "unrelated.txt").write_text("noise\n", encoding="utf-8")
        (seed / "emit_file.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            "data = Path(sys.argv[1]).read_bytes()\n"
            "Path('out/file_art.bin').write_bytes(b'\\x00FL:' + data)\n",
            encoding="utf-8",
        )
        (seed / "driver_file.py").write_text(
            "import json, os, subprocess\nfrom pathlib import Path\n"
            "tmp = Path(f'/tmp/pf_bench_cfg_{os.getpid()}.json')\n"
            "tmp.write_text(json.dumps(json.loads(Path('params.json').read_text())))\n"
            "try:\n"
            "    subprocess.run(['python3', 'emit_file.py', str(tmp)], check=True)\n"
            "finally:\n"
            "    tmp.unlink(missing_ok=True)\n",
            encoding="utf-8",
        )

    _run_traced_case(
        "boundary_b3_file_control",
        _seed_b3_file_control,
        ["/bin/sh", "-c", "python3 driver_file.py && cat unrelated.txt > /dev/null"],
        "python3 driver_file.py (file-mediated control)",
        [
            (
                "boundary_b3_file_control",
                "Boundary Control: /tmp File",
                "boundary_control",
                "Control: same driver passing params via /tmp JSON file recovers 100% recall via Rule 2(d)",
                "out/file_art.bin",
                {"emit_file.py", "params.json", "driver_file.py"},
                {"unrelated.txt"},
                "Passing structured data via file or stdin restores 100% OS-level dataflow recall without parsing argv.",
            )
        ],
    )

    def _aggregate(subset: Sequence[dict[str, Any]]) -> dict[str, Any]:
        tp = sum(c["tp"] for c in subset)
        fp = sum(c["fp"] for c in subset)
        fn = sum(c["fn"] for c in subset)
        tn = sum(c["tn"] for c in subset)
        mut_tp = sum(c["mutation_tp"] for c in subset)
        mut_fn = sum(c["mutation_fn"] for c in subset)
        mut_tn = sum(c["mutation_tn"] for c in subset)
        mut_fp = sum(c["mutation_fp"] for c in subset)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "case_count": len(subset),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "mutation_tp": mut_tp,
            "mutation_fn": mut_fn,
            "mutation_tn": mut_tn,
            "mutation_fp": mut_fp,
            "malformed_lines": sum(c["malformed_lines"] for c in subset),
        }

    core_cases = [c for c in cases if c["group"] == "core"]
    boundary_cases = [c for c in cases if c["group"] == "boundary"]
    control_cases = [c for c in cases if c["group"] == "boundary_control"]

    shutil.rmtree(sdir, ignore_errors=True)
    return {
        "core_summary": _aggregate(core_cases),
        "boundary_argv_summary": _aggregate(boundary_cases),
        "boundary_control_summary": _aggregate(control_cases),
        "overall_summary": _aggregate(cases),
        "busybox_no_python_container": busybox_verified,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Cleanup verification & CSV export
# ---------------------------------------------------------------------------


def verify_host_cleanliness(work_root: Path) -> dict[str, Any]:
    """Verify zero residual FUSE mounts, `pf_core.mount` daemons, or benchmark Docker containers."""
    mounts_found: list[str] = []
    try:
        for line in Path("/proc/mounts").read_text(encoding="utf-8", errors="replace").splitlines():
            if str(work_root) in line or "fuse.pf" in line.lower():
                mounts_found.append(line)
    except OSError:
        pass

    ps_proc = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=False)
    mount_procs = [
        line.strip()
        for line in ps_proc.stdout.splitlines()
        if "pf_core.mount" in line and "bench_micro.py" not in line
    ]

    docker_containers: list[str] = []
    if shutil.which("docker") is not None:
        d_proc = subprocess.run(
            ["docker", "ps", "-a", "--filter", "label=org.provenancefs.bench=tb4-r2-3.1", "--format", "{{.ID}} {{.Names}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        docker_containers = [ln.strip() for ln in d_proc.stdout.splitlines() if ln.strip()]

    return {
        "residual_fuse_mounts": mounts_found,
        "residual_mount_processes": mount_procs,
        "residual_bench_containers": docker_containers,
        "clean": not mounts_found and not mount_procs and not docker_containers,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = {
                k: (";".join(str(x) for x in v) if isinstance(v, list) else v)
                for k, v in row.items()
            }
            writer.writerow(flat)


def export_csv_tables(out_dir: Path, payload: Mapping[str, Any]) -> list[str]:
    written: list[str] = []
    s1 = payload.get("suite1_fuse_cas") or {}
    if "source_io" in s1:
        s1a_rows = []
        for arm_name, arm_data in s1["source_io"]["arms"].items():
            s1a_rows.append(
                {
                    "arm": arm_name,
                    "read_mean_ms": arm_data["batch_read"]["mean_ms"],
                    "read_p50_ms": arm_data["batch_read"]["p50_ms"],
                    "read_p95_ms": arm_data["batch_read"]["p95_ms"],
                    "read_throughput_mb_s": arm_data["batch_read"]["throughput_mb_s"],
                    "walk_stat_mean_ms": arm_data["dir_walk_stat"]["mean_ms"],
                    "walk_stat_p50_ms": arm_data["dir_walk_stat"]["p50_ms"],
                    "write_only_mean_ms": arm_data["batch_write_only"]["mean_ms"],
                    "publish_or_commit_push_mean_ms": (
                        arm_data["publish_or_commit_push"]["mean_ms"]
                        if arm_data["publish_or_commit_push"] is not None
                        else ""
                    ),
                    "e2e_write_publish_mean_ms": arm_data["end_to_end_write_publish"]["mean_ms"],
                }
            )
        p = out_dir / "suite1_source_io.csv"
        _write_csv(p, s1a_rows)
        written.append(p.name)

    if "large_binary" in s1:
        p = out_dir / "suite1_large_binary.csv"
        _write_csv(p, s1["large_binary"]["rows"])
        written.append(p.name)

    if "seed_tier3_init" in s1:
        p = out_dir / "suite1_seed_tier3.csv"
        _write_csv(p, s1["seed_tier3_init"]["rows"])
        written.append(p.name)

    s2 = payload.get("suite2_concurrency") or {}
    if "concurrency_rows" in s2:
        p = out_dir / "suite2_concurrency.csv"
        _write_csv(p, s2["concurrency_rows"])
        written.append(p.name)
    if "disk_growth_rows" in s2:
        p = out_dir / "suite2_disk_growth.csv"
        _write_csv(p, s2["disk_growth_rows"])
        written.append(p.name)

    s3 = payload.get("suite3_posix_lineage") or {}
    if "cases" in s3:
        p = out_dir / "suite3_posix_lineage.csv"
        _write_csv(p, s3["cases"])
        written.append(p.name)

    return written


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TB4-R2-3.1 deterministic zero-LLM system microbenchmark suite.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for JSON and CSV artifacts (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--suites",
        type=str,
        default="all",
        help="Comma-separated suites to run: fuse_cas,concurrency,lineage or 'all' (default: all)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast scaled-down smoke pass for automated tests",
    )
    parser.add_argument(
        "--binary-sizes-mb",
        type=str,
        default="",
        help="Comma-separated binary sizes in MiB (default: 10,50,100,200; quick: 1,4)",
    )
    parser.add_argument(
        "--concurrency-levels",
        type=str,
        default="",
        help="Comma-separated concurrency session counts (default: 2,4,8,16; quick: 2,4)",
    )
    parser.add_argument(
        "--seed-session-counts",
        type=str,
        default="",
        help="Comma-separated session counts for Seed Tier 3 init (default: 1,2,4,8; quick: 1,2)",
    )
    parser.add_argument(
        "--synthetic-seed",
        action="store_true",
        help="Force synthetic 175-package node_modules tree instead of Harbor react-lead-form image",
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=None,
        help="Scratch working directory (must be on Btrfs for FICLONE; default: ~/.cache/provenancefs-bench/...)",
    )
    return parser.parse_args(argv)


def _parse_int_list(raw: str, default: Sequence[int]) -> list[int]:
    if not raw.strip():
        return list(default)
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    requested = {tok.strip().lower() for tok in args.suites.split(",") if tok.strip()}
    if "all" in requested:
        suites = {"fuse_cas", "concurrency", "lineage"}
    else:
        invalid = requested - {"fuse_cas", "concurrency", "lineage"}
        if invalid:
            raise ValueError(f"unknown suites: {sorted(invalid)}")
        suites = requested

    sizes_mb = _parse_int_list(args.binary_sizes_mb, (1, 4) if args.quick else (10, 50, 100, 200))
    conc_levels = _parse_int_list(args.concurrency_levels, (2, 4) if args.quick else (2, 4, 8, 16))
    seed_counts = _parse_int_list(args.seed_session_counts, (1, 2) if args.quick else (1, 2, 4, 8))

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.work_root is not None:
        work_root = args.work_root.resolve()
        work_root.mkdir(parents=True, exist_ok=True)
        cleanup_work_root = False
    else:
        cache_base = Path.home() / ".cache" / "pfb"
        cache_base.mkdir(parents=True, exist_ok=True)
        work_root = Path(tempfile.mkdtemp(prefix="r-", dir=cache_base))
        cleanup_work_root = True

    started_at = _utc_now_iso()
    t_all0 = time.perf_counter()

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "started_at": started_at,
        "metadata": {
            "hostname": socket.gethostname(),
            "kernel": platform.release(),
            "python_version": platform.python_version(),
            "cpu_model": _cpu_model(),
            "cpu_count": os.cpu_count(),
            "mem_total_gib": _mem_total_gib(),
            "work_root": str(work_root),
            "work_root_fs": _fs_type(work_root),
            "btrfs_ficlone_supported": _probe_btrfs_ficlone(work_root),
            "quick_mode": bool(args.quick),
            "suites": sorted(suites),
            **_git_info(REPO_ROOT),
        },
    }

    print(
        f"=== TB4-R2-3.1 Zero-LLM System Microbenchmark ===\n"
        f"  repo={payload['metadata']['git_commit_short']} (main={payload['metadata']['main_commit_short']}, "
        f"core_matches_main={payload['metadata']['frozen_core_matches_main']})\n"
        f"  work_root={work_root} (fs={payload['metadata']['work_root_fs']}, ficlone={payload['metadata']['btrfs_ficlone_supported']})\n"
        f"  out_dir={out_dir}",
        flush=True,
    )

    try:
        if "fuse_cas" in suites:
            print("\n[Suite 1] FUSE I/O & Btrfs FICLONE CAS ...", flush=True)
            s1a = run_suite1_source_io(work_root, quick=args.quick)
            print(
                f"  [Suite 1a] Source Read(p50): Bare={s1a['arms']['bare_btrfs']['batch_read']['p50_ms']}ms "
                f"| Git={s1a['arms']['git_worktree']['batch_read']['p50_ms']}ms "
                f"| PF FUSE={s1a['arms']['pf_fuse']['batch_read']['p50_ms']}ms",
                flush=True,
            )
            s1b = run_suite1_large_binary(work_root, sizes_mb=sizes_mb)
            s1c = run_suite1_seed_tier3(
                work_root,
                session_counts=seed_counts,
                synthetic_seed=args.synthetic_seed or args.quick,
                quick=args.quick,
            )
            payload["suite1_fuse_cas"] = {
                "source_io": s1a,
                "large_binary": s1b,
                "seed_tier3_init": s1c,
            }

        if "concurrency" in suites:
            print("\n[Suite 2] Concurrent pf publish & 3-way Merge Scalability ...", flush=True)
            payload["suite2_concurrency"] = run_suite2_concurrency(work_root, levels=conc_levels, quick=args.quick)

        if "lineage" in suites:
            print("\n[Suite 3] WP-2 OS Process-Tree Causal Lineage Precision/Recall ...", flush=True)
            payload["suite3_posix_lineage"] = run_suite3_posix_lineage(work_root)
    finally:
        if cleanup_work_root:
            shutil.rmtree(work_root, ignore_errors=True)

    payload["finished_at"] = _utc_now_iso()
    payload["total_wall_sec"] = round(time.perf_counter() - t_all0, 2)
    payload["cleanup_verification"] = verify_host_cleanliness(work_root)

    json_path = out_dir / "microbench_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    csv_files = export_csv_tables(out_dir, payload)

    print(
        f"\n=== Completed in {payload['total_wall_sec']}s ===\n"
        f"  JSON: {json_path}\n"
        f"  CSVs: {', '.join(csv_files)}\n"
        f"  Cleanliness: {payload['cleanup_verification']['clean']}",
        flush=True,
    )
    if not payload["cleanup_verification"]["clean"]:
        print(f"  WARNING: residual resources detected: {payload['cleanup_verification']}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
