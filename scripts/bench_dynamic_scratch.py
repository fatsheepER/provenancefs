#!/usr/bin/env python3
"""P2 Dynamic Dependency Directory & Scratch I/O Measurement Harness.

Measures ordinary Git worktree vs baseline PF vs candidate PF across:
1. Python offline venv lifecycle (same base image, UID, CPU/memory quota, and deterministic
   offline PEP 427 wheelhouse; zero internet access, never reusing prior installed envs):
   - `python_runtime`: runtime-created `.venv` -> `venv_create`, `wheel_install`, `cold_import`,
     `warm_import`, `delete` (asserting 0 EBUSY), `rebuild`, `export_copy_tree`, `export_materialize`.
   - `python_seed`: pre-existing (seed) `.venv` (seeded offline before startup, exercising kernel
     bind-mount passthrough + `pf-trace --skip-prefix` on PF) -> `cold_import`, `warm_import`,
     `export_copy_tree`, `export_materialize`.
2. Non-Python 20,000 small-file workload (pure non-Python container, single `awk` process):
   - `nonpython_20k_runtime`: runtime-created Tier 3 `.cache/small20k/` (FUSE + `pf-trace`).
   - `nonpython_20k_seed_fuse`: pre-existing seed `.cache/small20k/` (FUSE, trace-skipped).
   - `nonpython_20k_seed_passthrough`: pre-existing seed `node_modules/small20k/` (passthrough + trace-skipped).

Clean alternating-pair timing runs use unmodified `pf_core.mount` / `ContainerToolWorkspace` /
`single_agent._copy_workspace_tree` / `pf_runtime.materialize_pf_session` / `snapshot_workspace_clean`.
A separate instrumented breakdown pass (`--_serve-profiled-mount`) attributes userspace FUSE ops,
`View` path resolution & `PolicyEngine` cache hits/misses, SQLite query counts by category,
`pf-trace` bytes/events, host FUSE + runner CPU, container cgroup CPU, export copy time, and real
allocated blocks (`st_blocks` + Btrfs `FIEMAP` unique/shared extents).
"""

from __future__ import annotations

import argparse
import base64
import csv
import fcntl
import hashlib
import json
import logging
import os
import platform
import posixpath
import resource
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
import uuid
import zipfile
from collections.abc import Mapping, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_EFFECTIVE_REPO_ROOT = Path(os.environ.get("PF_BENCH_REPO_ROOT") or REPO_ROOT).resolve()
if str(_EFFECTIVE_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_EFFECTIVE_REPO_ROOT))

import pf_core  # noqa: E402
from pf_core.activity import ActivityRecorder  # noqa: E402
from pf_core.cas import (  # noqa: E402
    FIEMAP_EXTENT_LAST,
    FIEMAP_FLAG_SYNC,
    FS_IOC_FIEMAP,
    try_ficlone,
)
from pf_core.contracts import (  # noqa: E402
    CONTAINER_BIN_DIR,
    CONTAINER_FSOP_BIN,
    CONTAINER_TRACE_BIN,
    PF_TRACE_DIR,
    STORE_DB_FILENAME,
)
from pf_core.mount import (  # noqa: E402
    Driver,
    MountedSession,
    Workspace,
    _ControlServer,
    ensure_private_mount_parent,
    is_user_allow_other_enabled,
    resolve_allow_other,
    send_control_request,
    validate_mountpoint,
)
from pf_core.policy import PolicyLayer  # noqa: E402
from pf_core.store import Store  # noqa: E402
from pf_core.view import View  # noqa: E402
from pf_plugins.harbor.artifacts import snapshot_workspace_clean  # noqa: E402
from pf_plugins.harbor.docker import AgentContainer, ContainerRunConfig, MountSpec  # noqa: E402
from pf_runner.contracts import Arm  # noqa: E402
from pf_runner.git_runtime import (  # noqa: E402
    _chown_container_paths_best_effort,
    _chown_worktree_owner_best_effort,
)
from pf_runner.host_loop import ContainerToolWorkspace  # noqa: E402
from pf_runner.ledger import collect_container_cpu_ms  # noqa: E402
from pf_runner.pf_runtime import (  # noqa: E402
    _chown_root_owned_best_effort,
    _short_control_sock_path,
    build_trace_skip_prefixes,
    materialize_pf_session,
    select_passthrough_dep_entries,
)
from pf_runner.single_agent import (  # noqa: E402
    _copy_workspace_tree,
    _init_git_single_workspace,
    _prepare_git_single_bin_dir,
    _prepare_pf_single_bin_dir,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "pf.p2_dynamic_scratch.v1"
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "checks" / "p2-dynamic-scratch"
DEFAULT_WORK_ROOT = Path.home() / ".cache" / "provenancefs-p2-bench"
CONTAINER_WHEELS_DIR = "/e2e_workspace/offline-wheels"
DEFAULT_WORKDIR = "/app"
DEFAULT_CPUS = 2.0
DEFAULT_MEMORY_MB = 2048

DEFAULT_PYTHON_IMAGE_CANDIDATES: tuple[str, ...] = (
    "pf-harbor-agent/production-planning:9140c362f8ee",
    "pf-harbor-agent/session-window-debug:b7ed04912c1d",
    "pf-harbor-agent/batched-eval-parity:8290c2fe2608",
    "pf-harbor-agent/21-py-packaging-to-lockfiles:615319ac4c47",
)
DEFAULT_NONPYTHON_IMAGE_CANDIDATES: tuple[str, ...] = (
    "swe-milestone-preflight/busybox:1.37.0",
    "debian:bookworm-slim",
)

ALL_WORKLOADS: tuple[str, ...] = (
    "python_runtime",
    "python_seed",
    "nonpython_20k_runtime",
    "nonpython_20k_seed_fuse",
    "nonpython_20k_seed_passthrough",
)

WHEEL_SCALES: dict[str, dict[str, int]] = {
    "smoke": {"packages": 3, "modules_per_pkg": 10, "blobs_per_pkg": 1, "blob_bytes": 4096},
    "full": {"packages": 16, "modules_per_pkg": 80, "blobs_per_pkg": 2, "blob_bytes": 8192},
}

SMALLFILE_SCALES: dict[str, dict[str, int]] = {
    "smoke": {"dirs": 10, "files_per_dir": 50, "line_bytes": 256},
    "full": {"dirs": 200, "files_per_dir": 100, "line_bytes": 256},
}

_FUSE_WORKSPACE_OPS: tuple[str, ...] = (
    "getattr",
    "readdir",
    "opendir",
    "releasedir",
    "create",
    "open",
    "read",
    "write",
    "truncate",
    "unlink",
    "rename",
    "mkdir",
    "rmdir",
    "readlink",
    "symlink",
    "link",
    "chmod",
    "chown",
    "utimens",
    "flush",
    "release",
    "fsync",
    "statfs",
)

_VIEW_PROFILED_METHODS: tuple[str, ...] = (
    "_sync_cache",
    "_lookup_node_or_none",
    "_db_node_by_path_or_none",
    "_is_scratch_path",
    "_is_shared_path",
    "_scratch_stat_row",
    "_scratch_children",
    "children_entries",
)


# ---------------------------------------------------------------------------
# Generic timing, statistics, gate evaluation, and environment helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_samples(samples: Sequence[float]) -> dict[str, float]:
    """Return robust summary statistics including median, IQR, and MAD-based noise."""
    vals = [float(x) for x in samples]
    if not vals:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "p25": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "min": 0.0,
            "max": 0.0,
            "iqr": 0.0,
            "mad_sigma": 0.0,
            "noise": 0.0,
        }
    med = float(statistics.median(vals))
    p25 = _percentile(vals, 25.0)
    p75 = _percentile(vals, 75.0)
    iqr = max(0.0, p75 - p25)
    mad = float(statistics.median([abs(x - med) for x in vals]))
    mad_sigma = mad * 1.4826
    noise = max(iqr, mad_sigma)
    return {
        "count": len(vals),
        "mean": round(statistics.fmean(vals), 3),
        "median": round(med, 3),
        "p25": round(p25, 3),
        "p75": round(p75, 3),
        "p95": round(_percentile(vals, 95.0), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
        "iqr": round(iqr, 3),
        "mad_sigma": round(mad_sigma, 3),
        "noise": round(noise, 3),
    }


def evaluate_optimization_gate(
    baseline_samples_ms: Sequence[float],
    candidate_samples_ms: Sequence[float],
    *,
    is_target_stage: bool = True,
    min_pairs: int = 5,
    min_speedup_pct: float = 15.0,
    max_regression_pct: float = 5.0,
) -> dict[str, Any]:
    """Evaluate P2 Spec #5 acceptance gate on alternating-pair samples."""
    n_pairs = min(len(baseline_samples_ms), len(candidate_samples_ms))
    base_stats = summarize_samples(baseline_samples_ms)
    cand_stats = summarize_samples(candidate_samples_ms)
    base_med = base_stats["median"]
    cand_med = cand_stats["median"]
    delta_ms = round(cand_med - base_med, 3)
    pct_change = round(((cand_med - base_med) / base_med) * 100.0, 3) if base_med > 0 else 0.0
    speedup_pct = round(-pct_change, 3)
    combined_noise_ms = round(max(base_stats["noise"], cand_stats["noise"]), 3)
    exceeds_noise = abs(delta_ms) > combined_noise_ms
    improved_pairs = sum(
        1 for b, c in zip(baseline_samples_ms[:n_pairs], candidate_samples_ms[:n_pairs], strict=False) if c < b
    )

    if is_target_stage:
        passed = (
            n_pairs >= min_pairs
            and speedup_pct >= min_speedup_pct
            and (base_med - cand_med) > combined_noise_ms
            and improved_pairs > (n_pairs // 2)
        )
    else:
        passed = n_pairs >= min_pairs and pct_change <= max_regression_pct

    return {
        "is_target_stage": is_target_stage,
        "pairs": n_pairs,
        "baseline_median_ms": base_med,
        "candidate_median_ms": cand_med,
        "delta_ms": delta_ms,
        "pct_change": pct_change,
        "speedup_pct": speedup_pct,
        "combined_noise_ms": combined_noise_ms,
        "exceeds_noise": exceeds_noise,
        "improved_pairs": improved_pairs,
        "passed": passed,
    }


def _git_info(repo: Path) -> dict[str, Any]:
    def _git_out(args: Sequence[str]) -> str | None:
        proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else None

    return {
        "repo_root": str(repo),
        "branch": _git_out(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_commit_short": _git_out(["rev-parse", "--short=7", "HEAD"]),
        "git_dirty": bool(_git_out(["status", "--porcelain"])),
    }


def _fs_type(path: Path) -> str:
    proc = subprocess.run(["stat", "-f", "-c", "%T", str(path)], capture_output=True, text=True, check=False)
    return proc.stdout.strip().lower() if proc.returncode == 0 else "unknown"


def _probe_btrfs_ficlone(work_root: Path) -> bool:
    work_root.mkdir(parents=True, exist_ok=True)
    src = work_root / f".ficlone_probe_src_{os.getpid()}"
    dst = work_root / f".ficlone_probe_dst_{os.getpid()}"
    try:
        src.write_bytes(b"PF_P2_FICLONE" * 512)
        with src.open("rb") as f_src, dst.open("wb") as f_dst:
            return try_ficlone(f_src.fileno(), f_dst.fileno())
    finally:
        src.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)


def _proc_cpu_ms(pid: int | None) -> float | None:
    """Read cumulative user+system CPU milliseconds for a Linux PID from `/proc/<pid>/stat`."""
    if pid is None or pid <= 0:
        return None
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rparen = raw.rfind(")")
        if rparen < 0:
            return None
        fields = raw[rparen + 2 :].split()
        # After comm (field 2), index 0 is state (field 3), so utime (14) -> 11, stime (15) -> 12.
        utime = int(fields[11])
        stime = int(fields[12])
        hz = os.sysconf("SC_CLK_TCK")
        return ((utime + stime) / float(hz)) * 1000.0
    except (OSError, IndexError, ValueError):
        return None


def _self_cpu_ms() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return (ru.ru_utime + ru.ru_stime) * 1000.0


def _docker_image_exists(image: str, *, docker_bin: str = "docker") -> bool:
    proc = subprocess.run(
        [docker_bin, "image", "inspect", image],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def resolve_local_image(requested: str | None, candidates: Sequence[str], *, label: str) -> str:
    if requested:
        if not _docker_image_exists(requested):
            raise RuntimeError(f"Requested {label} Docker image not found locally: {requested}")
        return requested
    for cand in candidates:
        if _docker_image_exists(cand):
            return cand
    raise RuntimeError(f"No local {label} Docker image found among candidates: {list(candidates)}")


def ensure_native_bins(native_bin_dir: Path | None = None) -> Path:
    bin_dir = Path(native_bin_dir).resolve() if native_bin_dir is not None else (REPO_ROOT / "native" / "build")
    required = ("pf", "board", "pf-fsop", "pf-trace")
    if all((bin_dir / name).is_file() for name in required):
        return bin_dir
    native_dir = REPO_ROOT / "native"
    res = subprocess.run(["make", "-C", str(native_dir), "all"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"make -C native all failed:\n{res.stdout}\n{res.stderr}")
    return native_dir / "build"


# ---------------------------------------------------------------------------
# Deterministic offline PEP 427 wheelhouse & non-Python small-file commands
# ---------------------------------------------------------------------------


def _pep427_record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _write_deterministic_wheel(
    wheel_path: Path,
    *,
    dist_name: str,
    version: str,
    files: Mapping[str, bytes],
    requires: Sequence[str] = (),
    entry_points: str | None = None,
) -> Path:
    """Create a byte-deterministic PEP 427 pure-Python `.whl` archive offline."""
    norm_dist = dist_name.replace("-", "_")
    dist_info = f"{norm_dist}-{version}.dist-info"

    metadata_lines = [
        "Metadata-Version: 2.1",
        f"Name: {dist_name}",
        f"Version: {version}",
        "Summary: Deterministic offline benchmark package for ProvenanceFS P2",
        "Requires-Python: >=3.9",
    ]
    for req in requires:
        metadata_lines.append(f"Requires-Dist: {req}")
    metadata_bytes = ("\n".join(metadata_lines) + "\n").encode("utf-8")

    wheel_bytes = (
        b"Wheel-Version: 1.0\n"
        b"Generator: pf-offline-wheelgen\n"
        b"Root-Is-Purelib: true\n"
        b"Tag: py3-none-any\n"
    )

    all_entries: dict[str, bytes] = dict(files)
    all_entries[f"{dist_info}/METADATA"] = metadata_bytes
    all_entries[f"{dist_info}/WHEEL"] = wheel_bytes
    if entry_points is not None:
        all_entries[f"{dist_info}/entry_points.txt"] = entry_points.encode("utf-8")

    record_lines: list[str] = []
    for arcname in sorted(all_entries):
        raw = all_entries[arcname]
        record_lines.append(f"{arcname},{_pep427_record_hash(raw)},{len(raw)}")
    record_path = f"{dist_info}/RECORD"
    record_lines.append(f"{record_path},,")
    all_entries[record_path] = ("\n".join(record_lines) + "\n").encode("utf-8")

    wheel_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname in sorted(all_entries):
            info = zipfile.ZipInfo(filename=arcname, date_time=(2025, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, all_entries[arcname])
    return wheel_path


def _generate_module_source(pkg_idx: int, mod_idx: int) -> bytes:
    """Generate deterministic ~2 KiB Python module source so compilation & import do real work."""
    seed_val = (pkg_idx * 1009 + mod_idx * 37) % 9973
    lines = [
        f'"""Deterministic offline module pkg={pkg_idx} mod={mod_idx}."""',
        "",
        f"PKG_ID = {pkg_idx}",
        f"MOD_ID = {mod_idx}",
        f"SEED = {seed_val}",
        f"TABLE = tuple((i * {seed_val + 1} + {mod_idx}) % 65521 for i in range(64))",
        "",
        "class Transform:",
        "    def __init__(self, scale: int = 1) -> None:",
        "        self.scale = scale",
        "",
        "    def apply(self, value: int) -> int:",
        "        acc = (value + SEED) * self.scale",
        "        for item in TABLE[:8]:",
        "            acc = (acc ^ item) & 0xFFFFFFFF",
        "        return acc",
        "",
        "def compute(x: int = 1) -> int:",
        "    return Transform(scale=3).apply(x + PKG_ID + MOD_ID)",
        "",
        "PAYLOAD = " + repr(f"pfbench-p{pkg_idx:02d}-m{mod_idx:03d}-" + ("abcdefghij" * 110)),
        "",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


@dataclass(frozen=True, slots=True)
class OfflineWheelhouseInfo:
    wheel_dir: Path
    scale: str
    package_count: int
    total_modules: int
    wheel_files: tuple[str, ...]
    expected_import_count: int
    wheelhouse_sha256: str


def build_offline_wheelhouse(dest_dir: Path, *, scale: str = "full") -> OfflineWheelhouseInfo:
    """Build a deterministic, self-contained offline PEP 427 wheelhouse with zero internet use."""
    if scale not in WHEEL_SCALES:
        raise ValueError(f"Unsupported wheel scale {scale!r}; expected one of {sorted(WHEEL_SCALES)}")
    cfg = WHEEL_SCALES[scale]
    n_pkgs = cfg["packages"]
    n_mods = cfg["modules_per_pkg"]
    n_blobs = cfg["blobs_per_pkg"]
    blob_bytes = cfg["blob_bytes"]

    out_dir = Path(dest_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    version = "1.0.0"
    dep_dists: list[str] = []
    wheel_names: list[str] = []
    lib_pkg_count = max(1, n_pkgs - 1)

    for p_idx in range(lib_pkg_count):
        dist_name = f"pfbench-pkg{p_idx:02d}"
        pkg_name = f"pfbench_pkg{p_idx:02d}"
        files: dict[str, bytes] = {}
        init_lines = [
            "import importlib",
            f"MOD_COUNT = {n_mods}",
            "def load_all() -> int:",
            "    total = 0",
            "    for i in range(MOD_COUNT):",
            f"        m = importlib.import_module(f'{pkg_name}.mod_{{i:03d}}')",
            "        total += m.compute(i)",
            "    return total",
            "",
        ]
        files[f"{pkg_name}/__init__.py"] = "\n".join(init_lines).encode("utf-8")
        for m_idx in range(n_mods):
            files[f"{pkg_name}/mod_{m_idx:03d}.py"] = _generate_module_source(p_idx, m_idx)
        for b_idx in range(n_blobs):
            # Incompressible-ish deterministic non-UTF-8 binary payload (exercises binary files inside .venv).
            chunk = hashlib.sha256(f"blob-{p_idx}-{b_idx}".encode()).digest()
            raw_blob = bytearray()
            counter = 0
            while len(raw_blob) < blob_bytes:
                raw_blob.extend(hashlib.sha256(chunk + counter.to_bytes(4, "big")).digest())
                counter += 1
            files[f"{pkg_name}/data/blob_{b_idx:02d}.bin"] = bytes(raw_blob[:blob_bytes])

        reqs = (f"pfbench-pkg{p_idx - 1:02d}=={version}",) if p_idx > 0 else ()
        whl_name = f"{pkg_name}-{version}-py3-none-any.whl"
        _write_deterministic_wheel(
            out_dir / whl_name,
            dist_name=dist_name,
            version=version,
            files=files,
            requires=reqs,
        )
        dep_dists.append(dist_name)
        wheel_names.append(whl_name)

    # Top-level app package depending on all library packages.
    app_files: dict[str, bytes] = {}
    for m_idx in range(n_mods):
        app_files[f"pfbench_app/mod_{m_idx:03d}.py"] = _generate_module_source(lib_pkg_count, m_idx)
    app_init = [
        "import importlib",
        f"LIB_PACKAGES = {[f'pfbench_pkg{i:02d}' for i in range(lib_pkg_count)]!r}",
        f"APP_MOD_COUNT = {n_mods}",
        "",
        "def run_smoke() -> dict:",
        "    checksum = 0",
        "    imported_modules = 0",
        "    for pkg_name in LIB_PACKAGES:",
        "        pkg = importlib.import_module(pkg_name)",
        "        checksum = (checksum + pkg.load_all()) & 0xFFFFFFFF",
        "        imported_modules += pkg.MOD_COUNT",
        "    for i in range(APP_MOD_COUNT):",
        "        m = importlib.import_module(f'pfbench_app.mod_{i:03d}')",
        "        checksum = (checksum + m.compute(i)) & 0xFFFFFFFF",
        "        imported_modules += 1",
        "    return {'packages': len(LIB_PACKAGES) + 1, 'modules': imported_modules, 'checksum': checksum}",
        "",
        "def main() -> int:",
        "    res = run_smoke()",
        "    print(f\"OK packages={res['packages']} modules={res['modules']} checksum={res['checksum']}\")",
        "    return 0",
        "",
    ]
    app_files["pfbench_app/__init__.py"] = "\n".join(app_init).encode("utf-8")
    app_whl = f"pfbench_app-{version}-py3-none-any.whl"
    _write_deterministic_wheel(
        out_dir / app_whl,
        dist_name="pfbench-app",
        version=version,
        files=app_files,
        requires=tuple(f"{d}=={version}" for d in dep_dists),
        entry_points="[console_scripts]\npfbench-cli = pfbench_app:main\n",
    )
    wheel_names.append(app_whl)

    hasher = hashlib.sha256()
    for name in sorted(wheel_names):
        hasher.update(name.encode("utf-8"))
        hasher.update(b":")
        hasher.update(hashlib.sha256((out_dir / name).read_bytes()).digest())
        hasher.update(b"\n")

    total_modules = (lib_pkg_count + 1) * n_mods
    return OfflineWheelhouseInfo(
        wheel_dir=out_dir,
        scale=scale,
        package_count=lib_pkg_count + 1,
        total_modules=total_modules,
        wheel_files=tuple(sorted(wheel_names)),
        expected_import_count=total_modules,
        wheelhouse_sha256=hasher.hexdigest()[:16],
    )


def build_nonpython_smallfile_commands(
    rel_root: str,
    *,
    scale: str = "full",
) -> dict[str, str]:
    """Build POSIX `sh` + `awk` commands (zero Python) to create/read/delete N small files."""
    if scale not in SMALLFILE_SCALES:
        raise ValueError(f"Unsupported smallfile scale {scale!r}; expected one of {sorted(SMALLFILE_SCALES)}")
    cfg = SMALLFILE_SCALES[scale]
    n_dirs = cfg["dirs"]
    n_files = cfg["files_per_dir"]
    line_bytes = cfg["line_bytes"]
    total = n_dirs * n_files
    pad_len = max(16, line_bytes - 32)
    payload_pad = "x" * pad_len

    create_cmd = (
        f"rm -rf {rel_root} && mkdir -p {rel_root} && "
        f"awk -v root='{rel_root}' -v nd={n_dirs} 'BEGIN {{ "
        f'for (d=0; d<nd; d++) printf "%s/d%03d\\n", root, d '
        f"}}' | xargs mkdir -p && "
        f"awk -v root='{rel_root}' -v nd={n_dirs} -v nf={n_files} -v pad='{payload_pad}' 'BEGIN {{ "
        f"cnt=0; "
        f"for (d=0; d<nd; d++) {{ "
        f'  dir=sprintf("%s/d%03d", root, d); '
        f"  for (f=0; f<nf; f++) {{ "
        f'    p=sprintf("%s/f%03d.txt", dir, f); '
        f'    printf "d=%03d f=%03d %s\\n", d, f, pad > p; '
        f"    close(p); cnt++; "
        f"  }} "
        f"}} "
        f'printf "CREATED=%d\\n", cnt '
        f"}}'"
    )
    read_cmd = (
        f"awk -v root='{rel_root}' -v nd={n_dirs} -v nf={n_files} 'BEGIN {{ "
        f"cnt=0; bytes=0; "
        f"for (d=0; d<nd; d++) {{ "
        f'  dir=sprintf("%s/d%03d", root, d); '
        f"  for (f=0; f<nf; f++) {{ "
        f'    p=sprintf("%s/f%03d.txt", dir, f); '
        f"    if ((getline line < p) > 0) {{ cnt++; bytes += length(line) + 1; }} "
        f"    close(p); "
        f"  }} "
        f"}} "
        f'printf "READ=%d BYTES=%d\\n", cnt, bytes; '
        f"if (cnt != {total}) exit 2; "
        f"}}'"
    )
    delete_cmd = f"rm -rf {rel_root} && test ! -e {rel_root}"
    return {
        "create": create_cmd,
        "read": read_cmd,
        "delete": delete_cmd,
        "expected_files": str(total),
    }


# ---------------------------------------------------------------------------
# Tree manifest, Btrfs FIEMAP & allocated blocks accounting, SQLite checks
# ---------------------------------------------------------------------------


def collect_tree_manifest(
    root: Path,
    *,
    exclude_top_level_git: bool = False,
) -> dict[str, dict[str, Any]]:
    """Collect exact per-entry type, mode, size/symlink target, and SHA-256 content digest."""
    root_path = Path(root).resolve()
    manifest: dict[str, dict[str, Any]] = {}
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = cur.relative_to(root_path)
        if exclude_top_level_git and rel_dir == Path("."):
            dirnames[:] = [d for d in dirnames if d != ".git"]
            filenames[:] = [f for f in filenames if f != ".git"]

        kept_dirs: list[str] = []
        for dname in dirnames:
            sp = cur / dname
            rel = (rel_dir / dname).as_posix() if rel_dir != Path(".") else dname
            st = os.lstat(sp)
            if stat.S_ISLNK(st.st_mode):
                manifest[rel] = {"type": "symlink", "target": os.readlink(sp)}
            else:
                manifest[rel] = {"type": "dir", "mode": oct(stat.S_IMODE(st.st_mode))}
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            sp = cur / fname
            rel = (rel_dir / fname).as_posix() if rel_dir != Path(".") else fname
            st = os.lstat(sp)
            if stat.S_ISLNK(st.st_mode):
                manifest[rel] = {"type": "symlink", "target": os.readlink(sp)}
            elif stat.S_ISREG(st.st_mode):
                h = hashlib.sha256()
                with sp.open("rb") as fh:
                    while True:
                        buf = fh.read(65536)
                        if not buf:
                            break
                        h.update(buf)
                manifest[rel] = {
                    "type": "file",
                    "mode": oct(stat.S_IMODE(st.st_mode)),
                    "size": int(st.st_size),
                    "sha256": h.hexdigest(),
                }
    return manifest


def _all_file_extents(path: Path) -> list[tuple[int, int]]:
    """Query `(physical_offset, length)` extents for a regular file via Linux `FS_IOC_FIEMAP`."""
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
                        extents.append((int(physical), int(length)))
                    next_start = max(next_start, int(logical) + int(length))
                    if flags & FIEMAP_EXTENT_LAST:
                        last_seen = True
                if last_seen or next_start <= start:
                    break
                start = next_start
    except OSError:
        return []
    return extents


def measure_tree_allocation(root: Path, *, collect_extents: bool = True) -> dict[str, Any]:
    """Measure regular file count, logical bytes, `st_blocks * 512`, and FIEMAP unique bytes."""
    root_path = Path(root).resolve()
    file_count = 0
    logical_bytes = 0
    st_blocks_bytes = 0
    seen_inodes: set[tuple[int, int]] = set()
    extents: set[tuple[int, int]] = set()

    if root_path.is_dir():
        for dirpath, _dirnames, filenames in os.walk(root_path, followlinks=False):
            cur = Path(dirpath)
            for fname in filenames:
                fp = cur / fname
                try:
                    st = os.lstat(fp)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                file_count += 1
                logical_bytes += int(st.st_size)
                ino_key = (int(st.st_dev), int(st.st_ino))
                if ino_key not in seen_inodes:
                    seen_inodes.add(ino_key)
                    st_blocks_bytes += int(st.st_blocks) * 512
                if collect_extents and st.st_size > 0:
                    extents.update(_all_file_extents(fp))

    fiemap_unique_bytes = sum(length for _phys, length in extents)
    out: dict[str, Any] = {
        "file_count": file_count,
        "logical_bytes": logical_bytes,
        "st_blocks_bytes": st_blocks_bytes,
        "fiemap_unique_bytes": fiemap_unique_bytes,
    }
    if collect_extents:
        out["_extents"] = extents
    return out


def measure_pair_allocation(src_root: Path, dst_root: Path) -> dict[str, Any]:
    """Measure real allocated blocks and Btrfs FIEMAP extent sharing between source and export trees."""
    src_m = measure_tree_allocation(src_root, collect_extents=True)
    dst_m = measure_tree_allocation(dst_root, collect_extents=True)
    src_ext: set[tuple[int, int]] = src_m.pop("_extents")
    dst_ext: set[tuple[int, int]] = dst_m.pop("_extents")
    combined_ext = src_ext | dst_ext
    combined_bytes = sum(length for _phys, length in combined_ext)
    shared_bytes = max(0, src_m["fiemap_unique_bytes"] + dst_m["fiemap_unique_bytes"] - combined_bytes)
    dedup_ratio = round(shared_bytes / src_m["fiemap_unique_bytes"], 4) if src_m["fiemap_unique_bytes"] > 0 else 0.0
    return {
        "src": src_m,
        "dst": dst_m,
        "combined_fiemap_unique_bytes": combined_bytes,
        "shared_fiemap_bytes": shared_bytes,
        "fiemap_dedup_ratio": dedup_ratio,
    }


def count_sqlite_scratch_mentions(db_path: Path, needle: str) -> dict[str, int]:
    """Count rows mentioning `needle` in lineage/version/node tables (excluding stdout text table)."""
    if not db_path.is_file():
        return {}
    checked_tables = (
        "versions",
        "nodes",
        "changes",
        "events",
        "pf_activity_reads",
        "pf_activity_writes",
        "pf_artifact_inputs",
        "pf_artifact_input_groups",
    )
    hits: dict[str, int] = {}
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        existing = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        for tbl in checked_tables:
            if tbl not in existing:
                continue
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


# ---------------------------------------------------------------------------
# In-script profiled FUSE mount & View / SQLite profiler (zero pf_core edits!)
# ---------------------------------------------------------------------------


def classify_sql_statement(sql: str) -> str:
    """Categorize a SQLite statement for path-resolution & metadata attribution."""
    upper = " ".join(sql.strip().upper().split())
    if upper.startswith("PRAGMA DATA_VERSION"):
        return "pragma_data_version"
    if upper.startswith(("BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE")):
        return "tx_control"
    if upper.startswith(("INSERT", "UPDATE", "DELETE", "REPLACE")):
        return "write_dml"
    if "FROM NODES" in upper:
        return "nodes_select"
    if "FROM VERSIONS" in upper:
        return "versions_select"
    if "FROM SESSIONS" in upper:
        return "sessions_select"
    return "other"


class ViewProfiler:
    """Thread-safe collector for FUSE ops, View lookups, SQLite queries, and Policy cache deltas."""

    def __init__(self, view: View) -> None:
        self._view = view
        self._lock = threading.Lock()
        self._fuse_ops: dict[str, list[int]] = {}
        self._view_methods: dict[str, list[int]] = {}
        self._sql_counts: dict[str, int] = {}
        self._policy_baseline: tuple[int, int] = self._read_policy_hits_misses()

    def _read_policy_hits_misses(self) -> tuple[int, int]:
        try:
            ci = self._view.policy.classify_cache_info()
            return int(ci.hits), int(ci.misses)
        except Exception:
            return 0, 0

    def record_fuse_op(self, name: str, elapsed_ns: int) -> None:
        with self._lock:
            slot = self._fuse_ops.get(name)
            if slot is None:
                self._fuse_ops[name] = [1, elapsed_ns]
            else:
                slot[0] += 1
                slot[1] += elapsed_ns

    def record_view_method(self, name: str, elapsed_ns: int) -> None:
        with self._lock:
            slot = self._view_methods.get(name)
            if slot is None:
                self._view_methods[name] = [1, elapsed_ns]
            else:
                slot[0] += 1
                slot[1] += elapsed_ns

    def record_sql(self, sql: str) -> None:
        cat = classify_sql_statement(sql)
        with self._lock:
            self._sql_counts[cat] = self._sql_counts.get(cat, 0) + 1

    def reset(self) -> None:
        with self._lock:
            self._fuse_ops.clear()
            self._view_methods.clear()
            self._sql_counts.clear()
            self._policy_baseline = self._read_policy_hits_misses()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            fuse_ops = {
                k: {"count": v[0], "total_ms": round(v[1] / 1_000_000.0, 3)}
                for k, v in sorted(self._fuse_ops.items())
            }
            total_fuse_ops = sum(v[0] for v in self._fuse_ops.values())
            total_fuse_ms = round(sum(v[1] for v in self._fuse_ops.values()) / 1_000_000.0, 3)

            view_methods = {
                k: {"count": v[0], "total_ms": round(v[1] / 1_000_000.0, 3)}
                for k, v in sorted(self._view_methods.items())
            }
            sql_by_cat = dict(sorted(self._sql_counts.items()))
            sql_total = sum(self._sql_counts.values())

            cur_hits, cur_misses = self._read_policy_hits_misses()
            base_hits, base_misses = self._policy_baseline
            try:
                ci = self._view.policy.classify_cache_info()
                cache_currsize = int(ci.currsize)
                cache_maxsize = int(ci.maxsize or 0)
            except Exception:
                cache_currsize = 0
                cache_maxsize = 0

            return {
                "total_fuse_ops": total_fuse_ops,
                "total_fuse_ms": total_fuse_ms,
                "fuse_ops": fuse_ops,
                "view_methods": view_methods,
                "sqlite": {
                    "total_queries": sql_total,
                    "by_category": sql_by_cat,
                },
                "policy_cache": {
                    "delta_hits": max(0, cur_hits - base_hits),
                    "delta_misses": max(0, cur_misses - base_misses),
                    "currsize": cache_currsize,
                    "maxsize": cache_maxsize,
                },
            }


def wrap_view_for_profiling(view: View) -> ViewProfiler:
    """Attach non-invasive profiling hooks to a live `View` and its `Store.db`."""
    profiler = ViewProfiler(view)
    view.store.db.set_trace_callback(profiler.record_sql)

    for meth_name in _VIEW_PROFILED_METHODS:
        orig = getattr(view, meth_name, None)
        if orig is None or not callable(orig):
            continue

        def _make_wrapper(fn: Any, label: str) -> Any:
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                t0 = time.perf_counter_ns()
                try:
                    return fn(*args, **kwargs)
                finally:
                    profiler.record_view_method(label, time.perf_counter_ns() - t0)

            return _wrapped

        setattr(view, meth_name, _make_wrapper(orig, meth_name))
    return profiler


class _ProfiledWorkspace(Workspace):
    """`pf_core.mount.Workspace` subclass timing every userspace FUSE callback."""

    def __init__(self, view: View, uid: int, gid: int, profiler: ViewProfiler) -> None:
        super().__init__(view, uid, gid)
        self._profiler = profiler


def _install_fuse_op_wrappers() -> None:
    for op_name in _FUSE_WORKSPACE_OPS:
        base_fn = getattr(Workspace, op_name, None)
        if base_fn is None or not callable(base_fn):
            continue

        def _make_op(fn: Any, label: str) -> Any:
            def _wrapped(self: _ProfiledWorkspace, *args: Any, **kwargs: Any) -> Any:
                t0 = time.perf_counter_ns()
                try:
                    return fn(self, *args, **kwargs)
                finally:
                    self._profiler.record_fuse_op(label, time.perf_counter_ns() - t0)

            return _wrapped

        setattr(_ProfiledWorkspace, op_name, _make_op(base_fn, op_name))


_install_fuse_op_wrappers()


class _ProfiledDriver(Driver):
    """`pf_core.mount.Driver` subclass timing libfuse3-specific callbacks."""

    def rename_fuse_3(self, old: bytes, new: bytes, flags: int) -> int:
        t0 = time.perf_counter_ns()
        try:
            return super().rename_fuse_3(old, new, flags)
        finally:
            self.operations._profiler.record_fuse_op("rename_fuse_3", time.perf_counter_ns() - t0)

    def chmod_fuse_3(self, path: bytes | None, mode: int, fip: Any) -> int:
        t0 = time.perf_counter_ns()
        try:
            return super().chmod_fuse_3(path, mode, fip)
        finally:
            self.operations._profiler.record_fuse_op("chmod_fuse_3", time.perf_counter_ns() - t0)

    def utimens_fuse_3(self, path: bytes | None, buf: Any, fip: Any) -> int:
        t0 = time.perf_counter_ns()
        try:
            return super().utimens_fuse_3(path, buf, fip)
        finally:
            self.operations._profiler.record_fuse_op("utimens_fuse_3", time.perf_counter_ns() - t0)

    def truncate_fuse_3(self, path: bytes | None, length: int, fip: Any) -> int:
        t0 = time.perf_counter_ns()
        try:
            return super().truncate_fuse_3(path, length, fip)
        finally:
            self.operations._profiler.record_fuse_op("truncate_fuse_3", time.perf_counter_ns() - t0)


class _ProfiledControlServer(_ControlServer):
    """Extends `pf_core.mount._ControlServer` with `profile_reset` and `profile_snapshot`."""

    def __init__(self, view: View, sock_path: Path, profiler: ViewProfiler) -> None:
        super().__init__(view, sock_path)
        self._profiler = profiler

    def _handle_conn(self, conn: socket.socket) -> None:
        op: Any = None
        try:
            raw = b""
            while b"\n" not in raw and len(raw) < 65536:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                raw += chunk
            if not raw.strip():
                return
            req = json.loads(raw.decode("utf-8"))
            op = req.get("op")
            if op == "profile_reset":
                self._profiler.reset()
                resp: dict[str, Any] = {"ok": True}
            elif op == "profile_snapshot":
                resp = {"ok": True, "profile": self._profiler.snapshot()}
            elif op == "ping":
                resp = {"ok": True, "session": self.view.session}
            elif op == "begin_command":
                cid = self.view.begin_command(req.get("command_id"))
                resp = {"ok": True, "command_id": cid}
            elif op == "end_command":
                res = self.view.end_command(req.get("command_id"))
                resp = {"ok": True, "result": res.to_dict()}
            elif op == "freeze":
                self.view.freeze_all()
                resp = {"ok": True}
            elif op == "reload_policy":
                self.view.reload_policy()
                resp = {"ok": True}
            elif op == "stats":
                resp = {"ok": True, "stats": self.view.stats()}
            else:
                resp = {"ok": False, "error": f"unknown control op: {op!r}"}
        except Exception as exc:
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        with suppress(OSError):
            conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))


def _serve_profiled_mount(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="bench_dynamic_scratch.py --_serve-profiled-mount")
    parser.add_argument("database")
    parser.add_argument("session")
    parser.add_argument("mountpoint")
    parser.add_argument("--uid", type=int, default=os.getuid())
    parser.add_argument("--gid", type=int, default=os.getgid())
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--allow-other", dest="allow_other", action="store_true", default=False)
    group.add_argument("--no-allow-other", dest="allow_other", action="store_false")
    parser.add_argument("--policy-file", type=Path, default=None)
    parser.add_argument("--control-sock", type=Path, required=True)
    args = parser.parse_args(argv)

    effective_allow, _ = resolve_allow_other(args.allow_other, fallback_to_private=True)
    host_policy: PolicyLayer | Path | None = args.policy_file
    store = Store(args.database, host_task_policy=host_policy)
    with closing(store):
        mp = validate_mountpoint(store, args.mountpoint, allow_other=effective_allow)
        view = View(store, args.session, auto_gc=True, prefer_reflink=True)
        profiler = wrap_view_for_profiling(view)
        ctl = _ProfiledControlServer(view, Path(args.control_sock), profiler)
        lock_path = store.mount_lock_path(args.session)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                ctl.start()
                _ProfiledDriver(
                    _ProfiledWorkspace(view, int(args.uid), int(args.gid), profiler),
                    str(mp),
                    raw_fi=True,
                    foreground=True,
                    nothreads=True,
                    default_permissions=True,
                    allow_other=effective_allow,
                    nosuid=True,
                    nodev=True,
                )
            finally:
                ctl.stop()
                view.destroy()
    return 0


class ProfiledMountedSession(MountedSession):
    """`MountedSession` variant launching this script's `--_serve-profiled-mount` daemon."""

    def start(self) -> ProfiledMountedSession:
        effective_allow, _ = resolve_allow_other(self.allow_other, fallback_to_private=self.fallback_to_private)
        if effective_allow:
            ensure_private_mount_parent(self.mountpoint)
        self.mountpoint.mkdir(mode=0o755, parents=True, exist_ok=True)
        parent_dev = os.stat(self.mountpoint.parent).st_dev

        cmd: list[str] = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_serve-profiled-mount",
            str(self.database),
            self.session,
            str(self.mountpoint),
            "--uid",
            str(self.uid),
            "--gid",
            str(self.gid),
            "--control-sock",
            str(self.control_sock),
            "--allow-other" if effective_allow else "--no-allow-other",
        ]
        if self.host_task_policy_path is not None:
            cmd.extend(["--policy-file", str(self.host_task_policy_path)])

        self.log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.log_path.open("ab") as log_fh:
            log_offset = log_fh.tell()
            self._proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

        try:
            deadline = time.monotonic() + self.ready_timeout
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    rc = self._proc.returncode
                    tail = self._read_log_tail(start_offset=log_offset)
                    self._proc = None
                    raise RuntimeError(
                        f"profiled mount exited prematurely (rc={rc}): log={self.log_path} output={tail!r}"
                    )
                try:
                    cur_dev = os.stat(self.mountpoint).st_dev
                except OSError:
                    cur_dev = parent_dev
                if cur_dev != parent_dev and self.control_sock.exists():
                    try:
                        ping = send_control_request(self.control_sock, {"op": "ping"}, timeout=1.0)
                        if ping.get("ok"):
                            return self
                    except OSError:
                        pass
                time.sleep(0.05)

            tail = self._read_log_tail(start_offset=log_offset)
            self.stop()
            raise TimeoutError(
                f"Timed out waiting for profiled libfuse3 mount at {self.mountpoint}"
                + (f": output={tail!r}" if tail else "")
            )
        except BaseException:
            if self._proc is not None:
                self.stop()
            raise

    def profile_reset(self) -> None:
        self._ctl({"op": "profile_reset"})

    def profile_snapshot(self) -> dict[str, Any]:
        return dict(self._ctl({"op": "profile_snapshot"})["profile"])


# ---------------------------------------------------------------------------
# Seed preparation (offline, fresh per invocation) & workload execution
# ---------------------------------------------------------------------------


def _prepare_base_seed(seed_dir: Path) -> None:
    if seed_dir.exists():
        shutil.rmtree(seed_dir)
    (seed_dir / "src").mkdir(parents=True, exist_ok=True)
    (seed_dir / "src" / "app.py").write_text(
        '"""Tracked source module."""\n\nVERSION = 1\n\ndef greet() -> str:\n    return "hello"\n',
        encoding="utf-8",
    )
    (seed_dir / "README.md").write_text("# P2 Benchmark Workspace\n", encoding="utf-8")


def prepare_python_seed_workspace(
    seed_dir: Path,
    *,
    python_image: str,
    wheel_dir: Path,
    cpus: float,
    memory_mb: int,
    allow_other: bool,
) -> None:
    """Create a fresh offline-installed `.venv` inside `seed_dir` using the exact base image."""
    _prepare_base_seed(seed_dir)
    uid = os.getuid()
    gid = os.getgid()
    eff_user = "0:0" if allow_other else f"{uid}:{gid}"
    cname = f"tb4-p2-bench-seedprep-{uuid.uuid4().hex[:8]}"
    cfg = ContainerRunConfig(
        image=python_image,
        container_name=cname,
        workdir=DEFAULT_WORKDIR,
        workspace_mount=seed_dir.resolve(),
        allow_internet=False,
        user=eff_user,
        cpus=cpus,
        memory_mb=memory_mb,
        env={"PIP_DISABLE_PIP_VERSION_CHECK": "1", "HOME": "/tmp"},
        extra_mounts=(MountSpec(source=str(wheel_dir.resolve()), target=CONTAINER_WHEELS_DIR, read_only=True),),
        extra_labels={"org.provenancefs.bench": "p2-dynamic-scratch"},
    )
    ctr = AgentContainer(cfg)
    try:
        ctr.start()
        cmd = (
            f"python3 -m venv .venv && "
            f".venv/bin/pip install --no-index --no-build-isolation --disable-pip-version-check "
            f"--find-links {CONTAINER_WHEELS_DIR} pfbench-app"
        )
        res = ctr.exec(["/bin/sh", "-c", cmd], timeout_sec=300.0)
        if res.exit_code != 0:
            raise RuntimeError(f"Offline seed venv build failed (rc={res.exit_code}):\n{res.stdout}\n{res.stderr}")
        if allow_other and uid != 0:
            ctr.exec(["chown", "-Rh", f"{uid}:{gid}", DEFAULT_WORKDIR], user="0:0", timeout_sec=30.0)
    finally:
        with suppress(Exception):
            ctr.remove(force=True)


def prepare_nonpython_seed_workspace(
    seed_dir: Path,
    *,
    rel_root: str,
    scale: str,
) -> None:
    """Populate `seed_dir / rel_root` with deterministic small files before startup."""
    _prepare_base_seed(seed_dir)
    cfg = SMALLFILE_SCALES[scale]
    n_dirs = cfg["dirs"]
    n_files = cfg["files_per_dir"]
    pad = "x" * max(16, cfg["line_bytes"] - 32)
    base = seed_dir / rel_root
    base.mkdir(parents=True, exist_ok=True)
    for d in range(n_dirs):
        ddir = base / f"d{d:03d}"
        ddir.mkdir(parents=True, exist_ok=True)
        for f in range(n_files):
            (ddir / f"f{f:03d}.txt").write_text(f"d={d:03d} f={f:03d} {pad}\n", encoding="utf-8")


def overlay_missing_seed_entries(seed_dir: Path, wt_dir: Path) -> list[str]:
    """Copy seed entries absent from a Git worktree (e.g. git-ignored `.venv/` with `*` .gitignore).

    Ensures the ordinary Git arm starts from the exact same pre-existing scratch content as the PF
    arm's seed Tier 3. Symlinks are preserved verbatim; top-level `.git` is never touched; existing
    worktree entries are never overwritten. Returns the sorted list of overlaid top-most relpaths.
    """
    src_root = Path(seed_dir).resolve()
    dst_root = Path(wt_dir).resolve()
    overlaid: list[str] = []
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(src_root)
        if rel_dir == Path("."):
            dirnames[:] = [d for d in dirnames if d != ".git"]
            filenames[:] = [f for f in filenames if f != ".git"]
        dirnames.sort()
        filenames.sort()
        kept: list[str] = []
        for dname in dirnames:
            sp = cur / dname
            dp = dst_root / rel_dir / dname
            if os.path.lexists(dp):
                if not sp.is_symlink() and dp.is_dir() and not dp.is_symlink():
                    kept.append(dname)
                continue
            dp.parent.mkdir(parents=True, exist_ok=True)
            if sp.is_symlink():
                os.symlink(os.readlink(sp), dp)
            else:
                shutil.copytree(sp, dp, symlinks=True)
            overlaid.append((rel_dir / dname).as_posix())
        dirnames[:] = kept
        for fname in filenames:
            sp = cur / fname
            dp = dst_root / rel_dir / fname
            if os.path.lexists(dp):
                continue
            dp.parent.mkdir(parents=True, exist_ok=True)
            if sp.is_symlink():
                os.symlink(os.readlink(sp), dp)
            else:
                shutil.copy2(sp, dp)
            overlaid.append((rel_dir / fname).as_posix())
    return sorted(overlaid)


WORKLOAD_PREFLIGHT: dict[str, tuple[str, ...]] = {
    "python_runtime": ("test ! -e .venv",),
    "python_seed": ("test -x .venv/bin/python", "test -d .venv/lib"),
    "nonpython_20k_runtime": ("test ! -e .cache/small20k",),
    "nonpython_20k_seed_fuse": ("test -f .cache/small20k/d000/f000.txt",),
    "nonpython_20k_seed_passthrough": ("test -f node_modules/small20k/d000/f000.txt",),
}


def _preflight_workload(ctr: AgentContainer, workload: str, *, user: str) -> None:
    """Untimed in-container existence assertions so every arm starts from identical seed state."""
    for check in WORKLOAD_PREFLIGHT.get(workload, ()):
        res = ctr.exec(["/bin/sh", "-c", check], cwd=DEFAULT_WORKDIR, user=user, timeout_sec=30.0)
        if res.exit_code != 0:
            raise RuntimeError(
                f"Preflight failed for workload={workload}: `{check}` rc={res.exit_code} "
                f"stdout={res.stdout[-400:]!r} stderr={res.stderr[-400:]!r}"
            )


def _new_trace_stats(trace_dir: Path, before_files: set[str]) -> tuple[int, int, list[str]]:
    if not trace_dir.is_dir():
        return 0, 0, []
    total_bytes = 0
    total_events = 0
    new_names: list[str] = []
    for entry in sorted(trace_dir.iterdir()):
        if entry.name in before_files or not entry.name.endswith(".jsonl"):
            continue
        new_names.append(entry.name)
        try:
            st = entry.stat()
            total_bytes += int(st.st_size)
            with entry.open("rb") as fh:
                total_events += sum(1 for _ in fh)
        except OSError:
            pass
    return total_bytes, total_events, new_names


def _lookup_trace_overhead_ms(store: Store | None, act_id: str | None) -> int | None:
    if store is None or not act_id:
        return None
    with suppress(sqlite3.Error):
        row = store.db.execute(
            "SELECT trace_overhead_ms FROM pf_activities WHERE id = ?",
            (act_id,),
        ).fetchone()
        if row is not None and row[0] is not None:
            return int(row[0])
    return None


def _run_stage_bash(
    ws: ContainerToolWorkspace,
    command: str,
    *,
    container_id: str,
    fuse_pid: int | None,
    trace_dir: Path | None,
    store: Store | None,
    mounted: MountedSession | ProfiledMountedSession | None,
    profiled: bool,
    timeout_sec: int = 300,
) -> dict[str, Any]:
    before_traces = {p.name for p in trace_dir.iterdir()} if (trace_dir is not None and trace_dir.is_dir()) else set()
    if profiled and isinstance(mounted, ProfiledMountedSession):
        mounted.profile_reset()

    fuse_cpu_before = _proc_cpu_ms(fuse_pid)
    runner_cpu_before = _self_cpu_ms()
    ctr_cpu_before = collect_container_cpu_ms(container_id)

    t0 = time.perf_counter()
    receipt = ws.call("bash", {"command": command, "timeout_sec": int(timeout_sec)})
    wall_ms = (time.perf_counter() - t0) * 1000.0

    ctr_cpu_after = collect_container_cpu_ms(container_id)
    runner_cpu_after = _self_cpu_ms()
    fuse_cpu_after = _proc_cpu_ms(fuse_pid)

    profile_data = mounted.profile_snapshot() if (profiled and isinstance(mounted, ProfiledMountedSession)) else None
    trace_bytes, trace_events, trace_files = (
        _new_trace_stats(trace_dir, before_traces) if trace_dir is not None else (0, 0, [])
    )
    act_id = receipt.get("act_id") if isinstance(receipt, dict) else None
    trace_overhead_ms = _lookup_trace_overhead_ms(store, str(act_id) if act_id else None)

    tool_error = receipt.get("error") if isinstance(receipt, dict) else None
    exit_code = int(receipt.get("exit_code", -1)) if isinstance(receipt, dict) else -1
    inner_ms = float(receipt.get("duration_ms", 0)) if isinstance(receipt, dict) else 0.0
    if tool_error is not None or exit_code != 0:
        err_part = f"error={tool_error!r} " if tool_error is not None else ""
        out_snip = str(receipt.get("output") or "")[-800:] if isinstance(receipt, dict) else str(receipt)
        raise RuntimeError(
            f"Benchmark stage failed ({err_part}rc={exit_code}) cmd={command[:120]!r}:\n{out_snip}"
        )

    rec: dict[str, Any] = {
        "wall_ms": round(wall_ms, 3),
        "inner_duration_ms": round(inner_ms, 3),
        "exit_code": exit_code,
        "trace_bytes": trace_bytes,
        "trace_events": trace_events,
        "trace_files": len(trace_files),
        "trace_overhead_ms": trace_overhead_ms,
        "host_fuse_cpu_ms": (
            round(max(0.0, fuse_cpu_after - fuse_cpu_before), 3)
            if (fuse_cpu_before is not None and fuse_cpu_after is not None)
            else None
        ),
        "host_runner_cpu_ms": round(max(0.0, runner_cpu_after - runner_cpu_before), 3),
        "container_cpu_ms": (
            max(0, ctr_cpu_after - ctr_cpu_before)
            if (ctr_cpu_before is not None and ctr_cpu_after is not None)
            else None
        ),
    }
    if profile_data is not None:
        rec["profile"] = profile_data
    return rec


def run_single_workload_arm(
    *,
    arm: str,
    workload: str,
    scale: str,
    work_root: Path,
    wheel_dir: Path,
    seed_template_dir: Path | None,
    python_image: str,
    nonpython_image: str,
    native_bin_dir: Path,
    cpus: float,
    memory_mb: int,
    allow_other: bool,
    profiled: bool = False,
) -> dict[str, Any]:
    """Execute one complete workload run on `git` or `pf` and return per-stage measurements."""
    if arm not in ("git", "pf"):
        raise ValueError(f"Unsupported arm: {arm!r}")
    if workload not in ALL_WORKLOADS:
        raise ValueError(f"Unsupported workload: {workload!r}")

    is_python = workload.startswith("python_")
    image = python_image if is_python else nonpython_image
    run_id = f"p2-{arm}-{workload}-{uuid.uuid4().hex[:8]}"
    run_dir = Path(tempfile.mkdtemp(prefix=f"{run_id}-", dir=work_root))

    host_uid = os.getuid()
    host_gid = os.getgid()
    eff_user = "0:0" if allow_other else f"{host_uid}:{host_gid}"
    fuse_uid = 0 if allow_other else host_uid
    fuse_gid = 0 if allow_other else host_gid
    runs_as_root = allow_other and fuse_uid == 0

    # Prepare clean per-run seed directory (copying offline template for seed workloads).
    seed_dir = run_dir / "seed"
    if seed_template_dir is not None:
        shutil.copytree(seed_template_dir, seed_dir, symlinks=True)
    else:
        _prepare_base_seed(seed_dir)

    bin_dir = run_dir / "runtime" / "bin"
    trace_dir = run_dir / "runtime" / "pf-trace"
    trace_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(trace_dir, 0o777 if allow_other else 0o755)

    mounted: MountedSession | ProfiledMountedSession | None = None
    store: Store | None = None
    ctr: AgentContainer | None = None
    ctl_tmp_dir: Path | None = None
    passthrough_targets: tuple[str, ...] = ()
    trace_skip_prefixes: tuple[str, ...] = ()
    active_export_root: Path | None = None
    store_db_path: Path | None = None
    scratch_root: Path | None = None
    stages: dict[str, Any] = {}
    git_seed_overlay: list[str] = []

    try:
        extra_mounts: list[MountSpec] = [
            MountSpec(source=str(bin_dir), target=CONTAINER_BIN_DIR, read_only=True),
        ]
        if is_python:
            extra_mounts.append(
                MountSpec(source=str(wheel_dir.resolve()), target=CONTAINER_WHEELS_DIR, read_only=True)
            )

        if arm == "pf":
            _prepare_pf_single_bin_dir(bin_dir, native_bin_dir)
            pf_state_dir = run_dir / "pf-state"
            pf_state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            store_db_path = pf_state_dir / STORE_DB_FILENAME
            init_t0 = time.perf_counter()
            init_store = Store.initialize(store_db_path, seed_dir, origin=f"p2:{workload}")
            try:
                init_store.dispatch("w1", worker_id="w1")
            finally:
                init_store.close()
            init_ms = (time.perf_counter() - init_t0) * 1000.0

            store = Store(store_db_path)
            seed_scratch_entries = store.seed_scratch_entries()
            scratch_root = store.session_scratch_dir("w1")
            trace_skip_prefixes = build_trace_skip_prefixes(DEFAULT_WORKDIR, seed_scratch_entries)

            passthrough_mounts: list[MountSpec] = []
            passthrough_target_list: list[str] = []
            if allow_other and seed_scratch_entries:
                for rel, host_src in select_passthrough_dep_entries(seed_scratch_entries, scratch_root):
                    target = posixpath.join(DEFAULT_WORKDIR, rel)
                    passthrough_mounts.append(MountSpec(source=str(host_src), target=target, read_only=False))
                    passthrough_target_list.append(target)
            passthrough_targets = tuple(passthrough_target_list)

            extra_mounts.append(MountSpec(source=str(trace_dir), target=PF_TRACE_DIR, read_only=False))
            extra_mounts.extend(passthrough_mounts)

            mountpoint = pf_state_dir / "mounts" / "w1"
            ensure_private_mount_parent(mountpoint)
            mountpoint.mkdir(mode=0o755, parents=True, exist_ok=True)
            ctl_sock, ctl_tmp_dir = _short_control_sock_path(pf_state_dir / "sessions" / "w1" / "mount-ctl.sock")

            mount_cls = ProfiledMountedSession if profiled else MountedSession
            mounted = mount_cls(
                store_db_path,
                "w1",
                mountpoint,
                uid=fuse_uid,
                gid=fuse_gid,
                allow_other=allow_other,
                fallback_to_private=True,
                control_sock=ctl_sock,
            )

            cname = f"tb4-p2-bench-pf-{workload[:16]}-{uuid.uuid4().hex[:8]}"
            cfg = ContainerRunConfig(
                image=image,
                container_name=cname,
                workdir=DEFAULT_WORKDIR,
                workspace_mount=mountpoint,
                workspace_bind_propagation=None if allow_other else "rslave",
                allow_internet=False,
                user=eff_user,
                cpus=cpus,
                memory_mb=memory_mb,
                env={"HOME": "/tmp", "PIP_DISABLE_PIP_VERSION_CHECK": "1"},
                extra_mounts=tuple(extra_mounts),
                arm=Arm.PF,
                run_id=run_id,
                worker_id="w1",
                session_id="w1",
                cap_add=("SYS_PTRACE",),
                security_opt=("seccomp=unconfined",),
                extra_labels={"org.provenancefs.bench": "p2-dynamic-scratch"},
            )
            ctr = AgentContainer(cfg)
            if allow_other:
                mounted.start()
                ctr.start()
            else:
                ctr.start()
                mounted.start()

            assert ctr.container_id is not None
            recorder = ActivityRecorder(store, "w1", boundary=mounted)
            ws = ContainerToolWorkspace(
                ctr.container_id,
                workdir=DEFAULT_WORKDIR,
                user=eff_user,
                home="/tmp",
                fsop_bin=CONTAINER_FSOP_BIN,
                trace_bin=CONTAINER_TRACE_BIN,
                trace_enabled=True,
                host_trace_dir=trace_dir,
                container_trace_dir=PF_TRACE_DIR,
                trace_skip_prefixes=trace_skip_prefixes,
                bash_timeout_sec=300.0,
                activity_recorder=recorder,
                boundary=mounted,
                expose_act_id=True,
                allowed_bind_mounts=(CONTAINER_BIN_DIR, PF_TRACE_DIR, CONTAINER_WHEELS_DIR),
            )
            active_export_root = mountpoint
            fuse_pid = mounted._proc.pid if mounted._proc is not None else None
        else:
            _prepare_git_single_bin_dir(bin_dir, native_bin_dir, install_git_shim=False)
            git_state_dir = run_dir / "git-state"
            init_t0 = time.perf_counter()
            _, _, wt_dir = _init_git_single_workspace(git_state_dir, seed_dir, slug=f"p2-{workload}")
            # Harness symmetry: Git skips git-ignored seed content (e.g. `.venv/.gitignore` = `*`).
            git_seed_overlay = overlay_missing_seed_entries(seed_dir, wt_dir)
            init_ms = (time.perf_counter() - init_t0) * 1000.0

            cname = f"tb4-p2-bench-git-{workload[:16]}-{uuid.uuid4().hex[:8]}"
            cfg = ContainerRunConfig(
                image=image,
                container_name=cname,
                workdir=DEFAULT_WORKDIR,
                workspace_mount=wt_dir,
                allow_internet=False,
                user=eff_user,
                cpus=cpus,
                memory_mb=memory_mb,
                env={"HOME": "/tmp", "PIP_DISABLE_PIP_VERSION_CHECK": "1"},
                extra_mounts=tuple(extra_mounts),
                arm=Arm.GIT,
                run_id=run_id,
                worker_id="w1",
                session_id="w1",
                extra_labels={"org.provenancefs.bench": "p2-dynamic-scratch"},
            )
            ctr = AgentContainer(cfg)
            ctr.start()
            assert ctr.container_id is not None
            ws = ContainerToolWorkspace(
                ctr.container_id,
                workdir=DEFAULT_WORKDIR,
                user=eff_user,
                home="/tmp",
                fsop_bin=CONTAINER_FSOP_BIN,
                trace_enabled=False,
                bash_timeout_sec=300.0,
                allowed_bind_mounts=(CONTAINER_BIN_DIR, CONTAINER_WHEELS_DIR),
            )
            active_export_root = wt_dir
            fuse_pid = None

        _preflight_workload(ctr, workload, user=eff_user)

        stage_kw: dict[str, Any] = {
            "container_id": ctr.container_id,
            "fuse_pid": fuse_pid,
            "trace_dir": trace_dir if arm == "pf" else None,
            "store": store,
            "mounted": mounted,
            "profiled": profiled and arm == "pf",
        }

        if workload == "python_runtime":
            venv_cmd = "umask 022 && python3 -m venv .venv"
            install_cmd = (
                f"umask 022 && .venv/bin/pip install --no-index --no-build-isolation --disable-pip-version-check "
                f"--find-links {CONTAINER_WHEELS_DIR} pfbench-app"
            )
            import_cmd = ".venv/bin/python -c 'import pfbench_app; r = pfbench_app.run_smoke(); print(r)'"
            delete_cmd = "rm -rf .venv && test ! -e .venv"
            rebuild_cmd = f"{venv_cmd} && {install_cmd}"

            stages["venv_create"] = _run_stage_bash(ws, venv_cmd, **stage_kw)
            stages["wheel_install"] = _run_stage_bash(ws, install_cmd, **stage_kw)
            stages["cold_import"] = _run_stage_bash(ws, import_cmd, **stage_kw)
            stages["warm_import"] = _run_stage_bash(ws, import_cmd, **stage_kw)
            stages["delete"] = _run_stage_bash(ws, delete_cmd, **stage_kw)
            stages["rebuild"] = _run_stage_bash(ws, rebuild_cmd, **stage_kw)
            scratch_needle = ".venv"
        elif workload == "python_seed":
            import_cmd = ".venv/bin/python -c 'import pfbench_app; r = pfbench_app.run_smoke(); print(r)'"
            stages["cold_import"] = _run_stage_bash(ws, import_cmd, **stage_kw)
            stages["warm_import"] = _run_stage_bash(ws, import_cmd, **stage_kw)
            scratch_needle = ".venv"
        elif workload == "nonpython_20k_runtime":
            cmds = build_nonpython_smallfile_commands(".cache/small20k", scale=scale)
            stages["create_20k"] = _run_stage_bash(ws, cmds["create"], **stage_kw)
            stages["cold_read_20k"] = _run_stage_bash(ws, cmds["read"], **stage_kw)
            stages["warm_read_20k"] = _run_stage_bash(ws, cmds["read"], **stage_kw)
            stages["delete_20k"] = _run_stage_bash(ws, cmds["delete"], **stage_kw)
            stages["rebuild_20k"] = _run_stage_bash(ws, cmds["create"], **stage_kw)
            scratch_needle = ".cache/small20k"
        elif workload == "nonpython_20k_seed_fuse":
            cmds = build_nonpython_smallfile_commands(".cache/small20k", scale=scale)
            stages["cold_read_20k"] = _run_stage_bash(ws, cmds["read"], **stage_kw)
            stages["warm_read_20k"] = _run_stage_bash(ws, cmds["read"], **stage_kw)
            scratch_needle = ".cache/small20k"
        elif workload == "nonpython_20k_seed_passthrough":
            cmds = build_nonpython_smallfile_commands("node_modules/small20k", scale=scale)
            stages["cold_read_20k"] = _run_stage_bash(ws, cmds["read"], **stage_kw)
            stages["warm_read_20k"] = _run_stage_bash(ws, cmds["read"], **stage_kw)
            scratch_needle = "node_modules"
        else:
            raise AssertionError(f"unhandled workload: {workload}")

        # Quiescent teardown of container before host-side export (mirrors single_agent.py:2634-2645).
        if arm == "pf":
            _chown_container_paths_best_effort(ctr, (PF_TRACE_DIR,), runs_as_root=runs_as_root, timeout_sec=5.0)
            if passthrough_targets:
                _chown_root_owned_best_effort(ctr, passthrough_targets, runs_as_root=runs_as_root, timeout_sec=10.0)
        elif runs_as_root and host_uid != 0:
            _chown_worktree_owner_best_effort(
                ctr,
                DEFAULT_WORKDIR,
                host_uid,
                host_gid,
                only_uid=0,
                timeout_sec=15.0,
            )

        with suppress(Exception):
            ctr.remove(force=True)
        ctr = None

        # Export stage A: `single_agent._copy_workspace_tree` (exact single-agent final export path!).
        assert active_export_root is not None
        final_copy_dir = run_dir / "export-copy-tree"
        if arm == "pf" and mounted is not None:
            mounted.freeze()
            if profiled and isinstance(mounted, ProfiledMountedSession):
                mounted.profile_reset()
        fuse_cpu_b = _proc_cpu_ms(fuse_pid)
        runner_cpu_b = _self_cpu_ms()
        t_exp1 = time.perf_counter()
        _copy_workspace_tree(active_export_root, final_copy_dir, exclude_top_level_git=(arm == "git"))
        exp1_ms = (time.perf_counter() - t_exp1) * 1000.0
        runner_cpu_a = _self_cpu_ms()
        fuse_cpu_a = _proc_cpu_ms(fuse_pid)
        exp1_profile = (
            mounted.profile_snapshot() if (profiled and isinstance(mounted, ProfiledMountedSession)) else None
        )
        src_alloc_root = scratch_root if (arm == "pf" and scratch_root is not None) else active_export_root
        exp1_alloc = measure_pair_allocation(src_alloc_root, final_copy_dir)
        stages["export_copy_tree"] = {
            "wall_ms": round(exp1_ms, 3),
            "host_fuse_cpu_ms": (
                round(max(0.0, fuse_cpu_a - fuse_cpu_b), 3)
                if (fuse_cpu_b is not None and fuse_cpu_a is not None)
                else None
            ),
            "host_runner_cpu_ms": round(max(0.0, runner_cpu_a - runner_cpu_b), 3),
            "allocation": exp1_alloc,
        }
        if exp1_profile is not None:
            stages["export_copy_tree"]["profile"] = exp1_profile

        # Export stage B: `materialize_pf_session` (PF) vs `snapshot_workspace_clean` (Git) (step snapshot path!).
        final_mat_dir = run_dir / "export-materialize"
        if arm == "pf" and mounted is not None and profiled and isinstance(mounted, ProfiledMountedSession):
            mounted.profile_reset()
        fuse_cpu_b2 = _proc_cpu_ms(fuse_pid)
        runner_cpu_b2 = _self_cpu_ms()
        t_exp2 = time.perf_counter()
        if arm == "pf":
            assert store_db_path is not None
            snap_res = materialize_pf_session(store_db_path, "w1", final_mat_dir, exclude_top_level_git=True)
        else:
            snap_res = snapshot_workspace_clean(active_export_root, final_mat_dir, exclude_top_level_git=True)
        exp2_ms = (time.perf_counter() - t_exp2) * 1000.0
        runner_cpu_a2 = _self_cpu_ms()
        fuse_cpu_a2 = _proc_cpu_ms(fuse_pid)
        exp2_profile = (
            mounted.profile_snapshot() if (profiled and isinstance(mounted, ProfiledMountedSession)) else None
        )
        exp2_alloc = measure_pair_allocation(src_alloc_root, final_mat_dir)
        stages["export_materialize"] = {
            "wall_ms": round(exp2_ms, 3),
            "file_count": snap_res.file_count,
            "total_bytes": snap_res.total_bytes,
            "manifest_digest": snap_res.manifest_digest,
            "host_fuse_cpu_ms": (
                round(max(0.0, fuse_cpu_a2 - fuse_cpu_b2), 3)
                if (fuse_cpu_b2 is not None and fuse_cpu_a2 is not None)
                else None
            ),
            "host_runner_cpu_ms": round(max(0.0, runner_cpu_a2 - runner_cpu_b2), 3),
            "allocation": exp2_alloc,
        }
        if exp2_profile is not None:
            stages["export_materialize"]["profile"] = exp2_profile

        # Verify zero SQLite scratch leakage on PF arm.
        sqlite_mentions = (
            count_sqlite_scratch_mentions(store_db_path, scratch_needle)
            if (arm == "pf" and store_db_path is not None)
            else {}
        )
        end_to_end_ms = round(sum(float(s["wall_ms"]) for s in stages.values()), 3)

        return {
            "arm": arm,
            "workload": workload,
            "scale": scale,
            "image": image,
            "user": eff_user,
            "cpus": cpus,
            "memory_mb": memory_mb,
            "allow_other": allow_other,
            "profiled": profiled,
            "imported_pf_core_file": str(Path(pf_core.__file__).resolve()),
            "init_ms": round(init_ms, 3),
            "passthrough_targets": list(passthrough_targets),
            "trace_skip_prefixes": list(trace_skip_prefixes),
            "git_seed_overlay": git_seed_overlay,
            "sqlite_scratch_mentions": sqlite_mentions,
            "end_to_end_ms": end_to_end_ms,
            "stages": stages,
        }
    finally:
        if ctr is not None:
            if arm == "pf":
                with suppress(Exception):
                    _chown_container_paths_best_effort(ctr, (PF_TRACE_DIR,), runs_as_root=runs_as_root, timeout_sec=3.0)
                if passthrough_targets:
                    with suppress(Exception):
                        _chown_root_owned_best_effort(
                            ctr, passthrough_targets, runs_as_root=runs_as_root, timeout_sec=5.0
                        )
            elif runs_as_root and host_uid != 0:
                with suppress(Exception):
                    _chown_worktree_owner_best_effort(
                        ctr,
                        DEFAULT_WORKDIR,
                        host_uid,
                        host_gid,
                        only_uid=0,
                        timeout_sec=5.0,
                    )
            with suppress(Exception):
                ctr.remove(force=True)
        if mounted is not None:
            with suppress(Exception):
                mounted.stop()
        if store is not None:
            with suppress(Exception):
                store.close()
        if ctl_tmp_dir is not None:
            shutil.rmtree(ctl_tmp_dir, ignore_errors=True)
        shutil.rmtree(run_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Subprocess-isolated worker mode (for clean baseline vs candidate repo pairs)
# ---------------------------------------------------------------------------


def _run_single_arm_subprocess(
    *,
    repo_root: Path,
    arm: str,
    workload: str,
    scale: str,
    work_root: Path,
    wheel_dir: Path,
    seed_template_dir: Path | None,
    python_image: str,
    nonpython_image: str,
    native_bin_dir: Path,
    cpus: float,
    memory_mb: int,
    allow_other: bool,
    profiled: bool,
) -> dict[str, Any]:
    """Run one `(arm, workload)` inside a fresh Python process with `PYTHONPATH=repo_root`."""
    with tempfile.NamedTemporaryFile(prefix="p2-arm-res-", suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_run-single-arm",
            "--arm",
            arm,
            "--workload",
            workload,
            "--scale",
            scale,
            "--work-root",
            str(work_root),
            "--wheel-dir",
            str(wheel_dir),
            "--python-image",
            python_image,
            "--nonpython-image",
            nonpython_image,
            "--native-bin-dir",
            str(native_bin_dir),
            "--cpus",
            str(cpus),
            "--memory-mb",
            str(memory_mb),
            "--result-json",
            str(out_json),
        ]
        if seed_template_dir is not None:
            cmd.extend(["--seed-template-dir", str(seed_template_dir)])
        if allow_other:
            cmd.append("--allow-other")
        else:
            cmd.append("--no-allow-other")
        if profiled:
            cmd.append("--profiled")

        env = os.environ.copy()
        resolved_repo = str(repo_root.resolve())
        env["PF_BENCH_REPO_ROOT"] = resolved_repo
        env["PYTHONPATH"] = resolved_repo + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        proc = subprocess.run(cmd, cwd=resolved_repo, env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Subprocess arm={arm} repo={repo_root} workload={workload} failed (rc={proc.returncode}):\n"
                f"stdout={proc.stdout[-1500:]}\nstderr={proc.stderr[-1500:]}"
            )
        return dict(json.loads(out_json.read_text(encoding="utf-8")))
    finally:
        out_json.unlink(missing_ok=True)


def _check_residual_containers() -> list[str]:
    proc = subprocess.run(
        ["docker", "ps", "-a", "--filter", "label=org.provenancefs.bench=p2-dynamic-scratch", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# Aggregation, CSV/Markdown reporting, and CLI entrypoint
# ---------------------------------------------------------------------------


def aggregate_results(
    runs_by_label: Mapping[str, Mapping[str, list[dict[str, Any]]]],
    breakdowns: Mapping[str, Mapping[str, dict[str, Any]]],
    *,
    workloads: Sequence[str],
    labels: Sequence[str],
) -> dict[str, Any]:
    """Aggregate alternating-pair runs by workload, stage, and arm label."""
    summary: dict[str, Any] = {}
    for wl in workloads:
        stage_names: list[str] = []
        for lbl in labels:
            for rec in runs_by_label.get(lbl, {}).get(wl, []):
                for st in rec.get("stages", {}):
                    if st not in stage_names:
                        stage_names.append(st)

        wl_summary: dict[str, Any] = {"stages": {}, "end_to_end": {}}
        for lbl in labels:
            recs = runs_by_label.get(lbl, {}).get(wl, [])
            wl_summary["end_to_end"][lbl] = summarize_samples([r["end_to_end_ms"] for r in recs])

        for st in stage_names:
            st_entry: dict[str, Any] = {}
            for lbl in labels:
                recs = runs_by_label.get(lbl, {}).get(wl, [])
                st_recs = [r["stages"][st] for r in recs if st in r.get("stages", {})]
                if not st_recs:
                    continue
                wall_stats = summarize_samples([x["wall_ms"] for x in st_recs])
                trace_bytes_vals = [x.get("trace_bytes", 0) for x in st_recs if "trace_bytes" in x]
                trace_events_vals = [x.get("trace_events", 0) for x in st_recs if "trace_events" in x]
                fuse_cpu_vals = [x["host_fuse_cpu_ms"] for x in st_recs if x.get("host_fuse_cpu_ms") is not None]
                runner_cpu_vals = [x["host_runner_cpu_ms"] for x in st_recs if x.get("host_runner_cpu_ms") is not None]
                ctr_cpu_vals = [x["container_cpu_ms"] for x in st_recs if x.get("container_cpu_ms") is not None]
                item: dict[str, Any] = {
                    "wall_ms": wall_stats,
                    "trace_bytes_median": round(statistics.median(trace_bytes_vals), 1) if trace_bytes_vals else 0,
                    "trace_events_median": round(statistics.median(trace_events_vals), 1) if trace_events_vals else 0,
                    "host_fuse_cpu_ms_median": round(statistics.median(fuse_cpu_vals), 3) if fuse_cpu_vals else None,
                    "host_runner_cpu_ms_median": (
                        round(statistics.median(runner_cpu_vals), 3) if runner_cpu_vals else None
                    ),
                    "container_cpu_ms_median": round(statistics.median(ctr_cpu_vals), 3) if ctr_cpu_vals else None,
                }
                if "allocation" in st_recs[-1]:
                    item["allocation_last"] = st_recs[-1]["allocation"]
                st_entry[lbl] = item

            # Attach ratios vs git (if present) and candidate vs baseline gate (if present).
            if "git" in st_entry:
                git_med = st_entry["git"]["wall_ms"]["median"]
                for other_lbl in ("baseline_pf", "pf", "candidate_pf"):
                    if other_lbl in st_entry and git_med > 0:
                        st_entry[f"{other_lbl}_over_git_ratio"] = round(
                            st_entry[other_lbl]["wall_ms"]["median"] / git_med, 3
                        )
            if "baseline_pf" in st_entry and "candidate_pf" in st_entry:
                base_vals = [
                    r["stages"][st]["wall_ms"]
                    for r in runs_by_label.get("baseline_pf", {}).get(wl, [])
                    if st in r.get("stages", {})
                ]
                cand_vals = [
                    r["stages"][st]["wall_ms"]
                    for r in runs_by_label.get("candidate_pf", {}).get(wl, [])
                    if st in r.get("stages", {})
                ]
                st_entry["gate_as_target"] = evaluate_optimization_gate(base_vals, cand_vals, is_target_stage=True)
                st_entry["gate_as_nontarget"] = evaluate_optimization_gate(base_vals, cand_vals, is_target_stage=False)

            # Attach breakdown metrics from profiled pass (if present).
            for bd_lbl, bd_map in breakdowns.items():
                bd_wl = bd_map.get(wl)
                if bd_wl and st in bd_wl.get("stages", {}) and "profile" in bd_wl["stages"][st]:
                    st_entry.setdefault("breakdown", {})[bd_lbl] = bd_wl["stages"][st]["profile"]

            wl_summary["stages"][st] = st_entry

        if "baseline_pf" in wl_summary["end_to_end"] and "candidate_pf" in wl_summary["end_to_end"]:
            base_e2e = [r["end_to_end_ms"] for r in runs_by_label.get("baseline_pf", {}).get(wl, [])]
            cand_e2e = [r["end_to_end_ms"] for r in runs_by_label.get("candidate_pf", {}).get(wl, [])]
            wl_summary["end_to_end_gate"] = evaluate_optimization_gate(base_e2e, cand_e2e, is_target_stage=False)

        summary[wl] = wl_summary
    return summary


def write_reports(out_dir: Path, payload: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "dynamic_scratch_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # CSV summary
    csv_path = out_dir / "stage_summary.csv"
    labels: list[str] = list(payload["config"]["labels"])
    fieldnames = [
        "workload",
        "stage",
        "arm",
        "pairs",
        "median_ms",
        "p95_ms",
        "noise_ms",
        "trace_bytes",
        "trace_events",
        "host_fuse_cpu_ms",
        "host_runner_cpu_ms",
        "container_cpu_ms",
        "fuse_ops",
        "fuse_ms",
        "sqlite_queries",
        "pragma_dv",
        "nodes_select",
        "dst_st_blocks_bytes",
        "shared_fiemap_bytes",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for wl, wl_data in payload["summary"].items():
            for st, st_data in wl_data["stages"].items():
                bd_map = st_data.get("breakdown", {})
                for lbl in labels:
                    item = st_data.get(lbl)
                    if not item:
                        continue
                    bd = bd_map.get(lbl) or {}
                    alloc = item.get("allocation_last") or {}
                    writer.writerow(
                        {
                            "workload": wl,
                            "stage": st,
                            "arm": lbl,
                            "pairs": item["wall_ms"]["count"],
                            "median_ms": item["wall_ms"]["median"],
                            "p95_ms": item["wall_ms"]["p95"],
                            "noise_ms": item["wall_ms"]["noise"],
                            "trace_bytes": item.get("trace_bytes_median", 0),
                            "trace_events": item.get("trace_events_median", 0),
                            "host_fuse_cpu_ms": item.get("host_fuse_cpu_ms_median", ""),
                            "host_runner_cpu_ms": item.get("host_runner_cpu_ms_median", ""),
                            "container_cpu_ms": item.get("container_cpu_ms_median", ""),
                            "fuse_ops": bd.get("total_fuse_ops", ""),
                            "fuse_ms": bd.get("total_fuse_ms", ""),
                            "sqlite_queries": bd.get("sqlite", {}).get("total_queries", ""),
                            "pragma_dv": bd.get("sqlite", {}).get("by_category", {}).get("pragma_data_version", ""),
                            "nodes_select": bd.get("sqlite", {}).get("by_category", {}).get("nodes_select", ""),
                            "dst_st_blocks_bytes": alloc.get("dst", {}).get("st_blocks_bytes", ""),
                            "shared_fiemap_bytes": alloc.get("shared_fiemap_bytes", ""),
                        }
                    )

    # Human-readable Markdown summary
    md_lines = [
        "# P2 Dynamic Dependency Directory & Scratch I/O Benchmark Summary",
        "",
        f"- Generated: `{payload['generated_at']}`",
        f"- Scale: `{payload['config']['scale']}`, Pairs: `{payload['config']['pairs']}`",
        f"- Python image: `{payload['config']['python_image']}`",
        f"- Non-Python image: `{payload['config']['nonpython_image']}`",
        f"- Offline wheelhouse: `{payload['wheelhouse']['package_count']}` packages, "
        f"`{payload['wheelhouse']['total_modules']}` modules (`sha256={payload['wheelhouse']['wheelhouse_sha256']}`)",
        f"- Host FS: `{payload['environment']['work_root_fs']}`, Btrfs FICLONE: `{payload['environment']['btrfs_ficlone']}`, "
        f"`allow_other={payload['config']['allow_other']}`",
        "",
    ]
    for wl, wl_data in payload["summary"].items():
        md_lines.append(f"## Workload: `{wl}`")
        md_lines.append("")
        header_cols = ["Stage"] + [f"{lbl} med (ms)" for lbl in labels] + [
            "PF/Git",
            "Trace B",
            "FUSE ops",
            "FUSE ms",
            "SQLite Q",
            "Host FUSE CPU ms",
            "Ctr CPU ms",
            "Dst Blocks B",
            "Shared FIEMAP B",
        ]
        md_lines.append("| " + " | ".join(header_cols) + " |")
        md_lines.append("|" + "|".join("---" for _ in header_cols) + "|")
        pf_lbl = "candidate_pf" if "candidate_pf" in labels else ("baseline_pf" if "baseline_pf" in labels else "pf")
        for st, st_data in wl_data["stages"].items():
            row = [f"`{st}`"]
            for lbl in labels:
                if lbl in st_data:
                    row.append(f"{st_data[lbl]['wall_ms']['median']:.1f} ± {st_data[lbl]['wall_ms']['noise']:.1f}")
                else:
                    row.append("-")
            ratio = st_data.get(f"{pf_lbl}_over_git_ratio")
            row.append(f"{ratio:.2f}x" if isinstance(ratio, (int, float)) else "-")
            pf_item = st_data.get(pf_lbl) or {}
            bd = (st_data.get("breakdown") or {}).get(pf_lbl) or {}
            alloc = pf_item.get("allocation_last") or {}
            row.append(str(int(pf_item.get("trace_bytes_median", 0))))
            row.append(str(bd.get("total_fuse_ops", "-")))
            row.append(str(bd.get("total_fuse_ms", "-")))
            row.append(str(bd.get("sqlite", {}).get("total_queries", "-")))
            fcpu = pf_item.get("host_fuse_cpu_ms_median")
            ccpu = pf_item.get("container_cpu_ms_median")
            row.append(f"{fcpu:.1f}" if isinstance(fcpu, (int, float)) else "-")
            row.append(f"{ccpu:.1f}" if isinstance(ccpu, (int, float)) else "-")
            row.append(str(alloc.get("dst", {}).get("st_blocks_bytes", "-")))
            row.append(str(alloc.get("shared_fiemap_bytes", "-")))
            md_lines.append("| " + " | ".join(row) + " |")
        md_lines.append("")

        # Append per-stage FUSE/View/SQLite breakdown details when available.
        bd_rows: list[str] = []
        for st, st_data in wl_data["stages"].items():
            bd = (st_data.get("breakdown") or {}).get(pf_lbl)
            if not bd:
                continue
            top_ops = sorted(
                bd.get("fuse_ops", {}).items(),
                key=lambda kv: kv[1].get("total_ms", 0.0),
                reverse=True,
            )[:5]
            top_ops_str = ", ".join(f"{k}:{v['count']}({v['total_ms']:.1f}ms)" for k, v in top_ops) or "-"
            vm = bd.get("view_methods", {})
            lookup_str = ", ".join(
                f"{k}:{vm[k]['count']}({vm[k]['total_ms']:.1f}ms)"
                for k in ("_sync_cache", "_lookup_node_or_none", "_db_node_by_path_or_none", "_is_scratch_path")
                if k in vm
            ) or "-"
            sql_cats = bd.get("sqlite", {}).get("by_category", {})
            sql_str = ", ".join(f"{k}:{v}" for k, v in sorted(sql_cats.items())) or "0"
            pc = bd.get("policy_cache", {})
            pc_str = f"hits={pc.get('delta_hits', 0)},misses={pc.get('delta_misses', 0)}"
            bd_rows.append(f"| `{st}` | {top_ops_str} | {lookup_str} | {sql_str} | {pc_str} |")
        if bd_rows:
            md_lines.append(f"### Breakdown (`{wl}` / `{pf_lbl}`)")
            md_lines.append("")
            md_lines.append("| Stage | Top FUSE Ops | View Path/Lookup | SQLite Queries | Policy Cache |")
            md_lines.append("|---|---|---|---|---|")
            md_lines.extend(bd_rows)
            md_lines.append("")

    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def _main_single_arm(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="bench_dynamic_scratch.py --_run-single-arm")
    parser.add_argument("--arm", required=True, choices=("git", "pf"))
    parser.add_argument("--workload", required=True, choices=ALL_WORKLOADS)
    parser.add_argument("--scale", required=True, choices=tuple(WHEEL_SCALES))
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--wheel-dir", type=Path, required=True)
    parser.add_argument("--seed-template-dir", type=Path, default=None)
    parser.add_argument("--python-image", required=True)
    parser.add_argument("--nonpython-image", required=True)
    parser.add_argument("--native-bin-dir", type=Path, required=True)
    parser.add_argument("--cpus", type=float, default=DEFAULT_CPUS)
    parser.add_argument("--memory-mb", type=int, default=DEFAULT_MEMORY_MB)
    parser.add_argument("--allow-other", dest="allow_other", action="store_true", default=False)
    parser.add_argument("--no-allow-other", dest="allow_other", action="store_false")
    parser.add_argument("--profiled", action="store_true", default=False)
    parser.add_argument("--result-json", type=Path, required=True)
    args = parser.parse_args(argv)

    res = run_single_workload_arm(
        arm=args.arm,
        workload=args.workload,
        scale=args.scale,
        work_root=args.work_root,
        wheel_dir=args.wheel_dir,
        seed_template_dir=args.seed_template_dir,
        python_image=args.python_image,
        nonpython_image=args.nonpython_image,
        native_bin_dir=args.native_bin_dir,
        cpus=args.cpus,
        memory_mb=args.memory_mb,
        allow_other=args.allow_other,
        profiled=args.profiled,
    )
    args.result_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "--_serve-profiled-mount":
        return _serve_profiled_mount(raw_argv[1:])
    if raw_argv and raw_argv[0] == "--_run-single-arm":
        return _main_single_arm(raw_argv[1:])

    parser = argparse.ArgumentParser(
        prog="scripts/bench_dynamic_scratch.py",
        description="P2 dynamic dependency directory & scratch I/O measurement harness.",
    )
    parser.add_argument(
        "--mode",
        choices=("profile", "compare"),
        default="profile",
        help="'profile': Git vs PF baseline + breakdown; 'compare': alternating baseline PF vs candidate PF (+ Git).",
    )
    parser.add_argument("--pairs", type=int, default=5, help="Number of alternating pairs (default: 5).")
    parser.add_argument("--scale", choices=("smoke", "full"), default="full", help="Workload size (default: full).")
    parser.add_argument(
        "--workloads",
        default=",".join(ALL_WORKLOADS),
        help=f"Comma-separated workloads (default: {','.join(ALL_WORKLOADS)}).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory for JSON/CSV/MD outputs.")
    parser.add_argument(
        "--work-root",
        type=Path,
        default=DEFAULT_WORK_ROOT,
        help="Temporary Btrfs work directory (cleaned after run).",
    )
    parser.add_argument("--python-image", default=None, help="Local Python 3 Docker image (offline).")
    parser.add_argument("--nonpython-image", default=None, help="Local non-Python Docker image (offline).")
    parser.add_argument("--cpus", type=float, default=DEFAULT_CPUS, help="Container CPU quota (default: 2.0).")
    parser.add_argument(
        "--memory-mb",
        type=int,
        default=DEFAULT_MEMORY_MB,
        help="Container memory quota in MiB (default: 2048).",
    )
    parser.add_argument(
        "--baseline-repo",
        type=Path,
        default=None,
        help="Path to baseline PF repo (59c547e) for --mode compare.",
    )
    parser.add_argument(
        "--candidate-repo",
        type=Path,
        default=REPO_ROOT,
        help="Path to candidate PF repo for --mode compare (default: current repo).",
    )
    parser.add_argument("--include-git", action="store_true", default=True, help="Include ordinary Git arm.")
    parser.add_argument("--no-git", dest="include_git", action="store_false", help="Skip ordinary Git arm.")
    parser.add_argument(
        "--no-breakdown",
        dest="with_breakdown",
        action="store_false",
        default=True,
        help="Skip instrumented FUSE/SQLite breakdown pass.",
    )
    parser.add_argument("--native-bin-dir", type=Path, default=None, help="Path to built native C11 static binaries.")
    args = parser.parse_args(raw_argv)

    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    for w in workloads:
        if w not in ALL_WORKLOADS:
            parser.error(f"Unknown workload {w!r}; valid choices: {', '.join(ALL_WORKLOADS)}")

    if args.mode == "compare" and args.baseline_repo is None:
        parser.error("--mode compare requires --baseline-repo <path-to-59c547e-checkout>")

    python_image = resolve_local_image(args.python_image, DEFAULT_PYTHON_IMAGE_CANDIDATES, label="Python")
    nonpython_image = resolve_local_image(args.nonpython_image, DEFAULT_NONPYTHON_IMAGE_CANDIDATES, label="non-Python")
    native_bin_dir = ensure_native_bins(args.native_bin_dir)
    allow_other = is_user_allow_other_enabled()

    work_root = args.work_root.resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    session_tmp = Path(tempfile.mkdtemp(prefix="p2-session-", dir=work_root))
    os.chmod(session_tmp, 0o755)

    try:
        wheel_info = build_offline_wheelhouse(session_tmp / "offline-wheels", scale=args.scale)

        # Prepare fresh offline seed templates for seed workloads (never reusing host envs).
        seed_templates: dict[str, Path | None] = {wl: None for wl in workloads}
        if "python_seed" in workloads:
            py_seed = session_tmp / "seed-python"
            prepare_python_seed_workspace(
                py_seed,
                python_image=python_image,
                wheel_dir=wheel_info.wheel_dir,
                cpus=args.cpus,
                memory_mb=args.memory_mb,
                allow_other=allow_other,
            )
            seed_templates["python_seed"] = py_seed
        if "nonpython_20k_seed_fuse" in workloads:
            np_fuse = session_tmp / "seed-np-fuse"
            prepare_nonpython_seed_workspace(np_fuse, rel_root=".cache/small20k", scale=args.scale)
            seed_templates["nonpython_20k_seed_fuse"] = np_fuse
        if "nonpython_20k_seed_passthrough" in workloads:
            np_pt = session_tmp / "seed-np-passthrough"
            prepare_nonpython_seed_workspace(np_pt, rel_root="node_modules/small20k", scale=args.scale)
            seed_templates["nonpython_20k_seed_passthrough"] = np_pt

        # Determine arm plan: list of `(label, arm_kind, repo_root)`
        arm_specs: list[tuple[str, str, Path]] = []
        if args.include_git:
            arm_specs.append(("git", "git", args.candidate_repo.resolve()))
        if args.mode == "compare":
            assert args.baseline_repo is not None
            arm_specs.append(("baseline_pf", "pf", args.baseline_repo.resolve()))
            arm_specs.append(("candidate_pf", "pf", args.candidate_repo.resolve()))
        else:
            arm_specs.append(("pf", "pf", args.candidate_repo.resolve()))

        labels = [spec[0] for spec in arm_specs]
        runs_by_label: dict[str, dict[str, list[dict[str, Any]]]] = {
            lbl: {wl: [] for wl in workloads} for lbl in labels
        }
        breakdowns: dict[str, dict[str, dict[str, Any]]] = {}
        out_dir = args.out_dir.resolve()
        env_info = {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "work_root_fs": _fs_type(work_root),
            "btrfs_ficlone": _probe_btrfs_ficlone(session_tmp),
            "candidate_git": _git_info(args.candidate_repo.resolve()),
            "baseline_git": _git_info(args.baseline_repo.resolve()) if args.baseline_repo else None,
        }
        wheel_meta = {
            "scale": wheel_info.scale,
            "package_count": wheel_info.package_count,
            "total_modules": wheel_info.total_modules,
            "wheel_count": len(wheel_info.wheel_files),
            "wheelhouse_sha256": wheel_info.wheelhouse_sha256,
        }
        config_meta = {
            "mode": args.mode,
            "scale": args.scale,
            "pairs": args.pairs,
            "workloads": workloads,
            "labels": labels,
            "python_image": python_image,
            "nonpython_image": nonpython_image,
            "cpus": args.cpus,
            "memory_mb": args.memory_mb,
            "allow_other": allow_other,
            "with_breakdown": args.with_breakdown,
        }

        def _flush_reports(*, completed: bool, error: str | None = None) -> list[str]:
            summary = aggregate_results(runs_by_label, breakdowns, workloads=workloads, labels=labels)
            residual = _check_residual_containers()
            payload: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "generated_at": _utc_now_iso(),
                "completed": completed,
                "error": error,
                "config": config_meta,
                "environment": env_info,
                "wheelhouse": wheel_meta,
                "summary": summary,
                "raw_runs": runs_by_label,
                "breakdowns": breakdowns,
                "residual_containers": residual,
            }
            write_reports(out_dir, payload)
            return residual

        # 1. Clean uninstrumented alternating pairs (persisting after each workload).
        try:
            for wl in workloads:
                for pair_idx in range(args.pairs):
                    ordered = list(arm_specs) if (pair_idx % 2 == 0) else list(reversed(arm_specs))
                    for lbl, arm_kind, repo_path in ordered:
                        print(
                            f"[p2-bench] workload={wl} pair={pair_idx + 1}/{args.pairs} arm={lbl} ...",
                            flush=True,
                        )
                        res = _run_single_arm_subprocess(
                            repo_root=repo_path,
                            arm=arm_kind,
                            workload=wl,
                            scale=args.scale,
                            work_root=session_tmp,
                            wheel_dir=wheel_info.wheel_dir,
                            seed_template_dir=seed_templates[wl],
                            python_image=python_image,
                            nonpython_image=nonpython_image,
                            native_bin_dir=native_bin_dir,
                            cpus=args.cpus,
                            memory_mb=args.memory_mb,
                            allow_other=allow_other,
                            profiled=False,
                        )
                        res["pair_idx"] = pair_idx
                        res["label"] = lbl
                        runs_by_label[lbl][wl].append(res)
                _flush_reports(completed=False)
                print(f"[p2-bench] checkpointed partial results after workload={wl} -> {out_dir}", flush=True)

            # 2. Dedicated instrumented breakdown pass on PF arm(s).
            if args.with_breakdown:
                for lbl, arm_kind, repo_path in arm_specs:
                    if arm_kind != "pf":
                        continue
                    breakdowns[lbl] = {}
                    for wl in workloads:
                        print(f"[p2-bench] breakdown workload={wl} arm={lbl} ...", flush=True)
                        bd = _run_single_arm_subprocess(
                            repo_root=repo_path,
                            arm="pf",
                            workload=wl,
                            scale=args.scale,
                            work_root=session_tmp,
                            wheel_dir=wheel_info.wheel_dir,
                            seed_template_dir=seed_templates[wl],
                            python_image=python_image,
                            nonpython_image=nonpython_image,
                            native_bin_dir=native_bin_dir,
                            cpus=args.cpus,
                            memory_mb=args.memory_mb,
                            allow_other=allow_other,
                            profiled=True,
                        )
                        breakdowns[lbl][wl] = bd
                        _flush_reports(completed=False)
        except Exception as exc:
            with suppress(Exception):
                _flush_reports(completed=False, error=f"{type(exc).__name__}: {exc}")
            raise

        residual = _flush_reports(completed=True)
        print(f"[p2-bench] wrote reports to {out_dir}", flush=True)
        if residual:
            print(f"[p2-bench] WARNING: residual containers detected: {residual}", file=sys.stderr)
            return 1
        return 0
    finally:
        shutil.rmtree(session_tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
