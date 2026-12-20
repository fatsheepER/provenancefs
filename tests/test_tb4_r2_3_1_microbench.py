"""TB4-R2-3.1 automated verification test for `scripts/bench_micro.py` (`--quick` mode)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_SCRIPT = REPO_ROOT / "scripts" / "bench_micro.py"
PF_TRACE_BIN = REPO_ROOT / "native" / "build" / "pf-trace"


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


def _has_gcc() -> bool:
    return shutil.which("gcc") is not None


@pytest.fixture
def bench_out_dir() -> Iterator[Path]:
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="pf-r2-31-out-", dir=base))
    try:
        yield out
    finally:
        shutil.rmtree(out, ignore_errors=True)


@pytest.mark.skipif(not (_has_fuse3() and _has_gcc()), reason="requires libfuse3 and gcc")
def test_bench_micro_quick_e2e_reproducible_and_clean(bench_out_dir: Path) -> None:
    """Run all three microbenchmark suites in `--quick` mode and assert schema, accuracy, and cleanliness."""
    assert BENCH_SCRIPT.is_file()
    assert PF_TRACE_BIN.is_file()

    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--quick",
            "--out-dir",
            str(bench_out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    json_path = bench_out_dir / "microbench_results.json"
    assert json_path.is_file()
    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert data["schema_version"] == "pf.microbench.v1"
    assert data["cleanup_verification"]["clean"] is True
    assert data["metadata"]["quick_mode"] is True

    # All 6 CSV tables generated
    for csv_name in (
        "suite1_source_io.csv",
        "suite1_large_binary.csv",
        "suite1_seed_tier3.csv",
        "suite2_concurrency.csv",
        "suite2_disk_growth.csv",
        "suite3_posix_lineage.csv",
    ):
        csv_file = bench_out_dir / csv_name
        assert csv_file.is_file() and csv_file.stat().st_size > 0, csv_name

    # Suite 1 assertions
    s1 = data["suite1_fuse_cas"]
    assert set(s1["source_io"]["arms"]) == {"bare_btrfs", "git_worktree", "pf_fuse"}
    assert len(s1["large_binary"]["rows"]) == 2
    if data["metadata"]["btrfs_ficlone_supported"]:
        for row in s1["large_binary"]["rows"]:
            assert row["cas_put_ficlone_shared_extents"] is True
            assert row["cas_materialize_ficlone_shared_extents"] is True
        assert s1["seed_tier3_init"]["fiemap_extent_sharing_sample"]["sharing_ratio"] == 1.0
    assert s1["seed_tier3_init"]["pf_sqlite_node_modules_rows"] == {}
    assert s1["seed_tier3_init"]["node_modules_top_entries"] >= 175

    # Suite 2 assertions
    s2 = data["suite2_concurrency"]
    for row in s2["concurrency_rows"]:
        assert row["errors"] == 0
        assert row["merge3way_auto_merges"] == row["sessions"] - 1
        assert row["t2_freshness_verified_ratio"] == 1.0
    for row in s2["disk_growth_rows"]:
        assert row["cas_unique_objects"] == 2

    # Suite 3 assertions: 100% precision & recall on all 6 core POSIX categories,
    # honest FN quantification on argv/envp boundaries, 100% recovery on file-mediated control.
    s3 = data["suite3_posix_lineage"]
    core = s3["core_summary"]
    assert core["case_count"] == 10
    assert core["precision"] == 1.0, s3["cases"]
    assert core["recall"] == 1.0, s3["cases"]
    assert core["fp"] == 0 and core["fn"] == 0
    assert core["mutation_fp"] == 0 and core["mutation_fn"] == 0
    assert core["malformed_lines"] == 0
    assert all(c["event_count"] > 0 for c in s3["cases"])

    boundary = s3["boundary_argv_summary"]
    assert boundary["case_count"] == 2
    assert boundary["fp"] == 0
    assert boundary["fn"] > 0

    control = s3["boundary_control_summary"]
    assert control["case_count"] == 1
    assert control["precision"] == 1.0 and control["recall"] == 1.0
