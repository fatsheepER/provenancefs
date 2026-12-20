"""TB4-R2-2.1 acceptance & regression tests:
1. Seed-Time Tier 3 zero-copy init (Btrfs `FICLONE` reflink + non-reflink fallback, zero SQLite pollution).
2. `_tier1_spec` dead-code fix (`explicit_tier1`, preserved 2 MiB / UTF-8 safety valve, LogGC Rule 2 guard)
   plus `BUILTIN_TIER3_IGNORE` additions (`build/lib.*/`, `build/temp.*/`, `build/bdist.*/`, `dist/`).
3. Orthogonal `[derived] include` policy (Tier 1 text storage / diff / 3-way merge + `STALE ARTIFACTS` tracking).
4. Deterministic, zero-leak `host_task` policy auto-generator (`run_dir/effective_policy.toml`).
5. Real offline Docker container + `libfuse3` verification on `react-lead-form` & `production-planning`.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.cas import files_share_physical_extents
from pf_core.contracts import PolicySource, Tier
from pf_core.observer import CommandObservation
from pf_core.policy import PolicyEngine, load_pf_toml_file, parse_pf_toml
from pf_core.publication import publish, sync
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.view import View
from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.spec import load_task_spec
from pf_runner.board import BoardRpcServer, BoardService
from pf_runner.pf_runtime import PFRuntime
from pf_runner.policy_gen import (
    EFFECTIVE_POLICY_FILENAME,
    generate_auto_derived_patterns,
    write_effective_policy,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
NATIVE_BIN_DIR = NATIVE_DIR / "build"
TB4_TASKS_ROOT = Path.home() / "codes" / "terminal-bench" / "tasks"
REACT_LEAD_FORM_TASK = TB4_TASKS_ROOT / "react-lead-form"
PRODUCTION_PLANNING_TASK = TB4_TASKS_ROOT / "production-planning"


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


def _count_sqlite_mentions(db_path: Path, needle: str) -> dict[str, int]:
    """Count rows across EVERY user table in `store.sqlite3` whose text columns contain `needle`."""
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


@pytest.fixture(scope="module")
def built_native_bins() -> Path:
    res = subprocess.run(
        ["make", "-C", str(NATIVE_DIR), "all"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"make failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    for name in ("pf", "board", "pf-fsop", "pf-trace"):
        assert (NATIVE_BIN_DIR / name).is_file(), f"missing built binary {name}"
    return NATIVE_BIN_DIR


@pytest.fixture
def btrfs_workdir() -> Iterator[Path]:
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pf-r2-21-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1. BUILTIN_TIER3_IGNORE additions & `_tier1_spec` fix
# ---------------------------------------------------------------------------


def test_builtin_tier3_build_and_dist_ignore() -> None:
    engine = PolicyEngine()

    for ignored in (
        "build/lib.linux-x86_64-cpython-313/pkg/ext.so",
        "build/temp.linux-x86_64-cpython-313/pkg/ext.o",
        "build/bdist.linux-x86_64/wheel/pkg/mod.py",
        "dist/assets/index-abc123.js",
        "dist/pkg-0.1.0-py3-none-any.whl",
        "frontend/dist/bundle.js",
    ):
        dec = engine.classify_path(ignored)
        assert dec.tier == Tier.SCRATCH, f"expected SCRATCH for {ignored}, got {dec}"

    # Direct compiled artifacts under `build/` (not inside `build/{lib,temp,bdist}.*/`) remain Tier 2.
    assert engine.classify_path("build/libfast.so").tier == Tier.ARTIFACT
    assert engine.classify_path("build/solver.bin").tier == Tier.ARTIFACT


def test_tier1_include_wires_explicit_tier1_while_preserving_safety_valve_and_tier_immutability(
    tmp_path: Path,
) -> None:
    toml = """
[limits]
max_text_bytes = 64

[tier1]
include = ["outputs/*.dat", "custom.raw"]
"""
    engine = PolicyEngine(host_task=parse_pf_toml(toml, source=PolicySource.HOST_TASK))

    # Path classification marks `explicit_tier1=True` AND keeps `needs_content_check=True`!
    dec = engine.classify_path("outputs/report.dat")
    assert dec.tier == Tier.SOURCE
    assert dec.source == PolicySource.HOST_TASK
    assert dec.reason == "tier1_include"
    assert dec.needs_content_check is True
    assert dec.explicit_tier1 is True

    # Valid UTF-8 <= 64 B stays Tier 1 with `explicit_tier1=True`.
    dec_txt = engine.classify_content("outputs/report.dat", b"hello utf8\n")
    assert dec_txt.tier == Tier.SOURCE
    assert dec_txt.source == PolicySource.HOST_TASK
    assert dec_txt.explicit_tier1 is True
    assert dec_txt.needs_content_check is False

    # Binary NUL payload STILL demotes to Tier 2 via safety valve!
    dec_bin = engine.classify_content("outputs/report.dat", b"bin\x00payload")
    assert dec_bin.tier == Tier.ARTIFACT
    assert dec_bin.reason == "content_safety_valve_demotion"
    assert dec_bin.explicit_tier1 is False

    # Oversized UTF-8 (> max_text_bytes) STILL demotes to Tier 2 via safety valve!
    big = tmp_path / "custom.raw"
    big.write_text("x" * 128, encoding="utf-8")
    dec_big = engine.classify_file("custom.raw", big)
    assert dec_big.tier == Tier.ARTIFACT
    assert dec_big.reason == "exceeds_max_text_bytes"
    assert dec_big.explicit_tier1 is False

    # Axis 1: Neither `[tier1] include` nor unpinned UTF-8 intermediates promote across commands (`promoted_to_tier2 == ()`).
    seed_dir = tmp_path / "seed_tier1"
    (seed_dir / "outputs").mkdir(parents=True)
    (seed_dir / "other").mkdir(parents=True)
    (seed_dir / "src.txt").write_text("seed\n", encoding="utf-8")
    host_toml_path = tmp_path / "host_tier1.toml"
    host_toml_path.write_text(toml, encoding="utf-8")
    with Store.initialize(
        tmp_path / "state_tier1" / "store.sqlite3",
        seed_dir,
        origin="tier1-immutability",
        host_task_policy=host_toml_path,
    ) as t1_store:
        t1_store.dispatch("w1", worker_id="w1")
        v1 = View(t1_store, "w1")
        rec = ActivityRecorder(t1_store, "w1", boundary=v1)
        s1 = rec.begin_activity("gen intermediates", ".")
        for rel, payload in (
            ("outputs/report.dat", b"hello utf8\n"),
            ("other/intermediate.dat", b"mid utf8\n"),
        ):
            fh = v1.create(rel, stat.S_IFREG | 0o644, pid=101)
            v1.write(fh, payload, 0, pid=101)
            v1.flush(fh, pid=101)
            v1.release(fh, pid=101)
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src.txt",),
                write_paths=("outputs/report.dat", "other/intermediate.dat"),
                exit_code=0,
            ),
        )
        s2 = rec.begin_activity("consume intermediates", ".")
        r2 = rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("outputs/report.dat", "other/intermediate.dat"),
                exit_code=0,
            ),
        )
        assert r2.promoted_to_tier2 == ()
        assert t1_store.versions_for_path("outputs/report.dat")[-1]["tier"] == int(Tier.SOURCE)
        assert t1_store.versions_for_path("other/intermediate.dat")[-1]["tier"] == int(Tier.SOURCE)
        v1.destroy()

    # Tier 3 ignore and Tier 2 include still outrank `[tier1] include`.
    conflict_engine = PolicyEngine(
        host_task=parse_pf_toml(
            """
[tier1]
include = ["a.dat", "b.dat"]
[tier2]
include = ["a.dat"]
[tier3]
ignore = ["b.dat"]
""",
            source=PolicySource.HOST_TASK,
        )
    )
    assert conflict_engine.classify_path("a.dat").tier == Tier.ARTIFACT
    assert conflict_engine.classify_path("a.dat").explicit_tier1 is False
    assert conflict_engine.classify_path("b.dat").tier == Tier.SCRATCH
    assert conflict_engine.classify_path("b.dat").explicit_tier1 is False


# ---------------------------------------------------------------------------
# 2. Orthogonal `[derived] include` policy: Tier 1 storage + STALE ARTIFACTS + 3-way merge
# ---------------------------------------------------------------------------


def test_orthogonal_derived_policy_stays_tier1_and_tracks_staleness_and_merge(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    (seed / "scripts").mkdir(parents=True)
    (seed / "output").mkdir(parents=True)
    (seed / "scripts" / "gen.py").write_text("VALUE = 1\n", encoding="utf-8")

    host_policy = tmp_path / "host_policy.toml"
    host_policy.write_text(
        """
[derived]
include = [
  "output/erp_writeback.sql",
  "output/report.dat",
]
""",
        encoding="utf-8",
    )

    engine = PolicyEngine.from_sources(host_task_path=host_policy)
    dec = engine.classify_content("output/erp_writeback.sql", b"INSERT INTO t VALUES (1);\n")
    assert dec.tier == Tier.SOURCE
    assert dec.is_derived is True
    assert engine.is_derived("output/erp_writeback.sql") is True
    assert engine.is_derived("scripts/gen.py") is False
    # Tier 3 still overrides `[derived]`.
    t3_override = engine.with_repo_toml('[tier3]\nignore = ["output/erp_writeback.sql"]\n')
    assert t3_override.classify_path("output/erp_writeback.sql").tier == Tier.SCRATCH
    assert t3_override.is_derived("output/erp_writeback.sql") is False
    # Repo `pf.toml` can negate or replace `[derived]`.
    neg_engine = engine.with_repo_toml('[derived]\ninclude = ["!output/report.dat"]\n')
    assert neg_engine.is_derived("output/erp_writeback.sql") is True
    assert neg_engine.is_derived("output/report.dat") is False

    # End-to-end Store + View + ActivityRecorder + StalenessEngine + 3-way merge.
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="derived-test", host_task_policy=host_policy) as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        view1 = View(store, "w1")
        rec1 = ActivityRecorder(store, "w1", boundary=view1)

        # Activity a1 reads scripts/gen.py and produces both `.sql` and `.dat` derived text outputs.
        s1 = rec1.begin_activity("python3 scripts/gen.py")
        fh_sql = view1.create("/output/erp_writeback.sql", stat.S_IFREG | 0o644, pid=101)
        view1.write(fh_sql, b"line1\nline2\nline3\nline4\n", 0, pid=101)
        view1.release(fh_sql, pid=101)
        fh_dat = view1.create("/output/report.dat", stat.S_IFREG | 0o644, pid=101)
        view1.write(fh_dat, b"derived-text-dat\n", 0, pid=101)
        view1.release(fh_dat, pid=101)
        rec1.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("scripts/gen.py",),
                write_paths=("output/erp_writeback.sql", "output/report.dat"),
                exit_code=0,
            ),
        )

        # Even if another command reads `output/report.dat` (non-source extension), `[derived]` keeps it Tier 1!
        s2 = rec1.begin_activity("cat output/report.dat")
        rec1.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("output/report.dat",), exit_code=0),
        )

        sql_ver = store.versions_for_path("output/erp_writeback.sql")[-1]
        dat_ver = store.versions_for_path("output/report.dat")[-1]
        assert int(sql_ver["tier"]) == int(Tier.SOURCE)
        assert int(dat_ver["tier"]) == int(Tier.SOURCE)

        # Publish initial derived `.sql` so w1 & w2 can test Tier 1 3-way merge!
        pub_res = publish(store, "w1", reason="initial derived outputs")
        assert pub_res.state == "published"
        sync(store, "w2")

        # Concurrent non-overlapping edits on `[derived]` Tier 1 `.sql` clean-merge via 3-way text merge!
        view2 = View(store, "w2")
        fh1 = view1.open("/output/erp_writeback.sql", os.O_WRONLY | os.O_TRUNC, pid=102)
        view1.write(fh1, b"line1-w1\nline2\nline3\nline4\n", 0, pid=102)
        view1.release(fh1, pid=102)
        assert publish(store, "w1", reason="w1 edit top").state == "published"

        fh2 = view2.open("/output/erp_writeback.sql", os.O_WRONLY | os.O_TRUNC, pid=202)
        view2.write(fh2, b"line1\nline2\nline3\nline4-w2\n", 0, pid=202)
        view2.release(fh2, pid=202)
        sync_res = sync(store, "w2")
        assert sync_res.state == "synced"
        assert store.live_content("w2", "output/erp_writeback.sql") == b"line1-w1\nline2\nline3\nline4-w2\n"

        # Now regenerate in w1 so w1's live version has a clean producer, then edit `scripts/gen.py`!
        s3 = rec1.begin_activity("python3 scripts/gen.py")
        fh1_regen = view1.open("/output/erp_writeback.sql", os.O_WRONLY | os.O_TRUNC, pid=103)
        view1.write(fh1_regen, b"INSERT INTO erp VALUES (1);\n", 0, pid=103)
        view1.release(fh1_regen, pid=103)
        rec1.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("scripts/gen.py",),
                write_paths=("output/erp_writeback.sql",),
                exit_code=0,
            ),
        )
        assert StalenessEngine(store, "w1").analyze().is_fresh

        # Modify upstream `scripts/gen.py` -> both derived Tier 1 files become `STALE ARTIFACTS`!
        fh_gen = view1.open("/scripts/gen.py", os.O_WRONLY | os.O_TRUNC, pid=104)
        view1.write(fh_gen, b"VALUE = 2\n", 0, pid=104)
        view1.release(fh_gen, pid=104)

        report = StalenessEngine(store, "w1").analyze()
        stale_paths = {a.artifact_path for a in report.stale_artifacts}
        assert stale_paths == {"output/erp_writeback.sql", "output/report.dat"}
        for detail in report.stale_artifacts:
            assert detail.artifact_tier == Tier.SOURCE
            assert any(d.input_path == "scripts/gen.py" for d in detail.direct_drifts)

        # Impact query also surfaces derived Tier 1 outputs.
        impact = StalenessEngine(store, "w1").impact(["scripts/gen.py"])
        assert {a.artifact_path for a in impact.stale_artifacts} == {
            "output/erp_writeback.sql",
            "output/report.dat",
        }

        view1.destroy()
        view2.destroy()


# ---------------------------------------------------------------------------
# 3. Seed-Time Tier 3 zero-copy init (Btrfs FICLONE + non-reflink fallback)
# ---------------------------------------------------------------------------


def test_seed_tier3_zero_copy_ficlone_isolation_and_fallback(
    btrfs_workdir: Path,
    tmp_path: Path,
) -> None:
    def _build_seed(root: Path) -> Path:
        seed = root / "seed"
        (seed / "src").mkdir(parents=True)
        (seed / "src" / "index.ts").write_text("export const x = 1;\n", encoding="utf-8")
        (seed / "node_modules" / "pkg-a").mkdir(parents=True)
        (seed / "node_modules" / ".bin").mkdir(parents=True)
        pkg_js = seed / "node_modules" / "pkg-a" / "cli.js"
        pkg_js.write_bytes(b"#!/usr/bin/env node\n" + b"A" * 65536)
        os.chmod(pkg_js, 0o755)
        os.symlink("../pkg-a/cli.js", seed / "node_modules" / ".bin" / "pkg-a")
        (seed / ".venv" / "bin").mkdir(parents=True)
        (seed / ".venv" / "bin" / "python").write_bytes(b"#!/bin/sh\n" + b"B" * 32768)
        os.chmod(seed / ".venv" / "bin" / "python", 0o755)
        # Nested `.git` in seed must be excluded (matching Git arm `_copy_seed_without_git`).
        (seed / ".git").mkdir(parents=True)
        (seed / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        return seed

    # Part A: Btrfs zero-copy FICLONE (on `/home` Btrfs workdir).
    seed_btrfs = _build_seed(btrfs_workdir)
    db_btrfs = btrfs_workdir / "pf-state" / "store.sqlite3"
    with Store.initialize(db_btrfs, seed_btrfs, origin="btrfs-seed-t3") as store:
        assert set(store.seed_scratch_entries()) == {".venv", "node_modules"}
        # Even if original `seed_btrfs` is deleted, `dispatch` still clones from `pf-state/seed_scratch`.
        shutil.rmtree(seed_btrfs)

        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")

        w1_cli = store.session_scratch_dir("w1") / "node_modules" / "pkg-a" / "cli.js"
        w2_cli = store.session_scratch_dir("w2") / "node_modules" / "pkg-a" / "cli.js"
        seed_cli = store.seed_scratch_dir / "node_modules" / "pkg-a" / "cli.js"
        assert w1_cli.is_file() and w2_cli.is_file()
        assert stat.S_IMODE(w1_cli.stat().st_mode) == 0o755
        w1_bin = store.session_scratch_dir("w1") / "node_modules" / ".bin" / "pkg-a"
        assert w1_bin.is_symlink() and os.readlink(w1_bin) == "../pkg-a/cli.js"
        assert not (store.session_scratch_dir("w1") / ".git").exists()

        if _is_btrfs(btrfs_workdir):
            assert files_share_physical_extents(seed_cli, w1_cli)
            assert files_share_physical_extents(w1_cli, w2_cli)

        # Copy-on-write isolation: mutating w1 scratch does NOT touch w2 or seed_scratch!
        w1_cli.write_bytes(b"MUTATED-IN-W1")
        assert w2_cli.read_bytes().startswith(b"#!/usr/bin/env node\n")
        assert seed_cli.read_bytes().startswith(b"#!/usr/bin/env node\n")

        # Zero rows referencing `node_modules` or `.venv` anywhere in `store.sqlite3`!
        assert _count_sqlite_mentions(db_btrfs, "node_modules") == {}
        assert _count_sqlite_mentions(db_btrfs, ".venv") == {}

        # View sees `node_modules` and `.venv` seamlessly.
        view2 = View(store, "w2")
        assert "node_modules" in view2.children("/")
        assert ".venv" in view2.children("/")
        assert ".git" not in view2.children("/")
        assert view2.readlink("/node_modules/.bin/pkg-a") == "../pkg-a/cli.js"
        view2.destroy()

    # Part B: Non-reflink fallback (`prefer_reflink=False` and/or `/tmp` tmpfs).
    seed_tmp = _build_seed(tmp_path)
    db_tmp = tmp_path / "pf-state" / "store.sqlite3"
    with Store.initialize(db_tmp, seed_tmp, origin="fallback-seed-t3", prefer_reflink=False) as store:
        store.dispatch("w1", worker_id="w1", prefer_reflink=False)
        w1_cli = store.session_scratch_dir("w1") / "node_modules" / "pkg-a" / "cli.js"
        assert w1_cli.read_bytes().startswith(b"#!/usr/bin/env node\n")
        assert stat.S_IMODE(w1_cli.stat().st_mode) == 0o755
        assert _count_sqlite_mentions(db_tmp, "node_modules") == {}


# ---------------------------------------------------------------------------
# 4. Deterministic, zero-leak `host_task` policy auto-generator unit tests
# ---------------------------------------------------------------------------


def test_policy_gen_deterministic_zero_leak_rules_and_user_merge(tmp_path: Path) -> None:
    task_dir = tmp_path / "demo-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "environment" / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        """
schema_version = "2.0"
artifacts = [
  "/app/",
  "/app/src/",
  "/app/existing_dir",
  "/app/existing.json",
  "/app/requirements.txt",
  "/app/sub/apt-packages.txt",
  "/app/output/b.sql",
  "/app/output/a.sql",
  "/results/outside_workdir.csv",
  { source = "/app/generated_dir", exclude = ["node_modules"] },
]
[task]
name = "demo/task"
""",
        encoding="utf-8",
    )
    spec = load_task_spec(task_dir)

    seed = tmp_path / "seed"
    (seed / "existing_dir").mkdir(parents=True)
    (seed / "existing.json").write_text("{}\n", encoding="utf-8")
    (seed / "output").mkdir(parents=True)

    # Pure auto-derived: ONLY non-dir, inside WORKDIR, absent from seed, not dependency manifest.
    patterns = generate_auto_derived_patterns(spec, seed)
    assert patterns == ("output/a.sql", "output/b.sql")

    out_policy = write_effective_policy(tmp_path / "run1" / EFFECTIVE_POLICY_FILENAME, spec=spec, seed_dir=seed)
    assert out_policy.is_file()
    layer = load_pf_toml_file(out_policy, source=PolicySource.HOST_TASK)
    assert layer.derived_include == ("output/a.sql", "output/b.sql")

    # Deterministic byte-for-byte output across repeated generations.
    out_policy_2 = write_effective_policy(tmp_path / "run2" / EFFECTIVE_POLICY_FILENAME, spec=spec, seed_dir=seed)
    assert out_policy.read_text(encoding="utf-8") == out_policy_2.read_text(encoding="utf-8")

    # Merging with user `--policy` preserves user rules and allows `!negation`.
    user_policy = tmp_path / "user.toml"
    user_policy.write_text(
        """
[limits]
max_text_bytes = 524288

[tier3]
ignore = ["scratch_custom/**"]

[derived]
include = ["!output/b.sql", "output/extra.json"]
""",
        encoding="utf-8",
    )
    merged_path = write_effective_policy(
        tmp_path / "run3" / EFFECTIVE_POLICY_FILENAME,
        spec=spec,
        seed_dir=seed,
        user_policy_path=user_policy,
    )
    eng = PolicyEngine.from_sources(host_task_path=merged_path)
    assert eng.max_text_bytes == 524288
    assert eng.is_scratch("scratch_custom/x.tmp") is True
    assert eng.is_derived("output/a.sql") is True
    assert eng.is_derived("output/b.sql") is False  # negated by user policy!
    assert eng.is_derived("output/extra.json") is True

    # `replace = true` in user policy replaces auto-derived entries completely.
    user_replace = tmp_path / "user_replace.toml"
    user_replace.write_text(
        '[derived]\nreplace = true\ninclude = ["custom/only.sql"]\n',
        encoding="utf-8",
    )
    replaced_path = write_effective_policy(
        tmp_path / "run4" / EFFECTIVE_POLICY_FILENAME,
        spec=spec,
        seed_dir=seed,
        user_policy_path=user_replace,
    )
    rep_eng = PolicyEngine.from_sources(host_task_path=replaced_path)
    assert rep_eng.is_derived("output/a.sql") is False
    assert rep_eng.is_derived("custom/only.sql") is True


@pytest.mark.skipif(not _has_fuse3(), reason="requires libfuse3")
def test_fuse_readdir_nonzero_d_ino_and_scratch_dir_scandir(btrfs_workdir: Path) -> None:
    """Verify libfuse3 `readdir` emits non-zero `d_ino` (required by glibc 2.36 containers)
    and supports `opendir`/`readdir` on seeded Tier 3 scratch directories."""
    from pf_core.mount import MountedSession

    seed = btrfs_workdir / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "main.py").write_text("x = 1\n", encoding="utf-8")
    (seed / "node_modules" / "pkg-x").mkdir(parents=True)
    (seed / "node_modules" / "pkg-x" / "index.js").write_text("module.exports = 1\n", encoding="utf-8")

    db = btrfs_workdir / "pf-state" / "store.sqlite3"
    with Store.initialize(db, seed, origin="d-ino-test") as store:
        store.dispatch("w1", worker_id="w1")

    mnt = btrfs_workdir / "mnt-parent" / "w1"
    with MountedSession(db, "w1", mnt, allow_other=False):
        root_entries = {e.name: e.inode() for e in os.scandir(mnt)}
        assert {"src", "node_modules"} <= set(root_entries)
        assert all(ino > 0 for ino in root_entries.values()), root_entries

        nm_entries = {e.name: e.inode() for e in os.scandir(mnt / "node_modules")}
        assert nm_entries.keys() == {"pkg-x"}
        assert nm_entries["pkg-x"] > 0


# ---------------------------------------------------------------------------
# 5. Real offline container + libfuse3 verification: `react-lead-form`
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (_has_fuse3() and _has_docker()), reason="requires libfuse3 and Docker")
@pytest.mark.skipif(not REACT_LEAD_FORM_TASK.is_dir(), reason="terminal-bench react-lead-form task unavailable")
def test_real_offline_container_react_lead_form_seed_node_modules(
    btrfs_workdir: Path,
    built_native_bins: Path,
) -> None:
    """Real offline PFRuntime container on `react-lead-form`:
    - `/app/node_modules/` (175 packages) intact via Btrfs FICLONE zero-copy init.
    - `npm test`, `npm run build`, and `npm run submit` succeed offline (rc=0).
    - `effective_policy.toml` has empty `[derived] include = []` (zero false hits on seed files).
    - `store.sqlite3` has 0 rows referencing `node_modules` across all tables.
    """
    adapter = HarborAdapter()
    spec = adapter.load_task(REACT_LEAD_FORM_TASK)

    run_dir = btrfs_workdir / "run-react"
    run_id = f"tb4-r2-21-react-{uuid.uuid4().hex[:6]}"
    board_dir = run_dir / "runtime" / "board-rpc"
    board_dir.mkdir(parents=True, exist_ok=True)
    board = BoardService(run_dir / "board.sqlite3")
    board_rpc = BoardRpcServer(board, board_dir / "board.sock", socket_mode=0o666).start()

    rt = PFRuntime(
        run_dir=run_dir,
        run_id=run_id,
        spec=spec,
        adapter=adapter,
        board=board,
        board_rpc_dir=board_dir,
        allow_internet=False,
        native_bin_dir=built_native_bins,
    )
    try:
        rt.prepare(["w1"])

        # Auto-generated `effective_policy.toml` is frozen before running with 0 false hits.
        assert rt.effective_policy_path.is_file()
        eff_layer = load_pf_toml_file(rt.effective_policy_path, source=PolicySource.HOST_TASK)
        assert eff_layer.derived_include == ()

        handle = rt.start_worker("w1")
        ws = handle.workspace

        # 1. Verify `/app/node_modules/` packages intact inside the live FUSE container.
        nm_check = handle.container.exec(
            "node -e 'const fs=require(\"fs\"); "
            "const all=fs.readdirSync(\"/app/node_modules\"); "
            "const pkgs=all.filter(x=>!x.startsWith(\".\")); "
            "console.log(\"ALL_COUNT=\"+all.length+\" PKG_COUNT=\"+pkgs.length); "
            "if (all.length < 175) process.exit(2);'",
            timeout_sec=30.0,
        )
        assert nm_check.exit_code == 0, nm_check
        assert "ALL_COUNT=175" in nm_check.stdout, nm_check

        # 2. Add a real Vitest test file so `npm test` exercises vitest end-to-end offline.
        write_test = ws.call(
            "write_file",
            {
                "path": "/app/tests/smoke.test.ts",
                "content": (
                    "import { describe, it, expect } from 'vitest'\n"
                    "import { submitLead } from '../src/lib/submitLead'\n"
                    "import leadInput from '../src/data/lead_input.json'\n\n"
                    "describe('lead smoke', () => {\n"
                    "  it('accepts fixture lead', async () => {\n"
                    "    const res = await submitLead(leadInput)\n"
                    "    expect(res.status).toBe('accepted')\n"
                    "  })\n"
                    "})\n"
                ),
            },
        )
        assert "error" not in write_test, write_test

        # 3. Run `npm test`, `npm run build`, and `npm run submit` completely offline!
        res_test = ws.call("bash", {"command": "npm test"})
        assert res_test["exit_code"] == 0, res_test

        res_build = ws.call("bash", {"command": "npm run build"})
        assert res_build["exit_code"] == 0, res_build

        res_submit = ws.call("bash", {"command": "npm run submit"})
        assert res_submit["exit_code"] == 0, res_submit
        assert "Submission written to /app/output/submission.json" in res_submit["output"], res_submit

        # 4. Verify Btrfs FICLONE zero-copy extent sharing between seed_scratch and w1 scratch.
        if _is_btrfs(run_dir):
            seed_vite = rt.pf_state_dir / "seed_scratch" / "node_modules" / "vite" / "package.json"
            w1_vite = rt.pf_state_dir / "sessions" / "w1" / "scratch" / "node_modules" / "vite" / "package.json"
            assert seed_vite.is_file() and w1_vite.is_file()
            assert files_share_physical_extents(seed_vite, w1_vite)

        # 5. Verify `store.sqlite3` has ZERO rows referencing `node_modules` across ALL tables,
        #    and ZERO path/lineage rows referencing `dist/` (only vite stdout text mentions `dist/`).
        rt.checkpoint_state()
        assert _count_sqlite_mentions(rt.store_db_path, "node_modules") == {}
        dist_hits = _count_sqlite_mentions(rt.store_db_path, "dist/")
        dist_hits.pop("pf_activity_outputs", None)
        assert dist_hits == {}
    finally:
        rt.close()
        board_rpc.close()
        board.close()


# ---------------------------------------------------------------------------
# 6. Real offline container + libfuse3 verification: `production-planning`
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (_has_fuse3() and _has_docker()), reason="requires libfuse3 and Docker")
@pytest.mark.skipif(
    not PRODUCTION_PLANNING_TASK.is_dir(),
    reason="terminal-bench production-planning task unavailable",
)
def test_real_offline_container_production_planning_auto_derived_staleness(
    btrfs_workdir: Path,
    built_native_bins: Path,
) -> None:
    """Real offline PFRuntime container on `production-planning`:
    - Auto-generated `effective_policy.toml` matches exact 3 `.sql` deliverables with zero false hits.
    - Generating the 3 `.sql` deliverables keeps them Tier 1 (UTF-8 text).
    - Editing the upstream generator script causes `pf status` to accurately report `STALE ARTIFACTS`
      for all 3 `.sql` files; re-running clears `STALE ARTIFACTS` to `none`.
    """
    adapter = HarborAdapter()
    spec = adapter.load_task(PRODUCTION_PLANNING_TASK)

    run_dir = btrfs_workdir / "run-prodplan"
    run_id = f"tb4-r2-21-pp-{uuid.uuid4().hex[:6]}"
    board_dir = run_dir / "runtime" / "board-rpc"
    board_dir.mkdir(parents=True, exist_ok=True)
    board = BoardService(run_dir / "board.sqlite3")
    board_rpc = BoardRpcServer(board, board_dir / "board.sock", socket_mode=0o666).start()

    rt = PFRuntime(
        run_dir=run_dir,
        run_id=run_id,
        spec=spec,
        adapter=adapter,
        board=board,
        board_rpc_dir=board_dir,
        allow_internet=False,
        native_bin_dir=built_native_bins,
    )
    try:
        rt.prepare(["w1"])

        # 1. Verify frozen `effective_policy.toml` exact `[derived] include` entries & zero false hits.
        assert rt.effective_policy_path.is_file()
        eff_text = rt.effective_policy_path.read_text(encoding="utf-8")
        eff_layer = load_pf_toml_file(rt.effective_policy_path, source=PolicySource.HOST_TASK)
        expected_sqls = (
            "output/erp_writeback.sql",
            "output/mes_writeback.sql",
            "output/wms_writeback.sql",
        )
        assert eff_layer.derived_include == expected_sqls, eff_text

        eng = PolicyEngine.from_sources(host_task_path=rt.effective_policy_path)
        for p in expected_sqls:
            assert eng.is_derived(p) is True
        for existing in ("data/dbgw.py", "data/README_DBGW.md", "data/erp.db"):
            assert eng.is_derived(existing) is False

        handle = rt.start_worker("w1")
        ws = handle.workspace

        # 2. Write an upstream generator script and execute it via traced `bash`.
        gen_v1 = (
            "from pathlib import Path\n"
            "TAG = 'v1'\n"
            "Path('output').mkdir(exist_ok=True)\n"
            "for name in ('erp', 'mes', 'wms'):\n"
            "    Path(f'output/{name}_writeback.sql').write_text(\n"
            "        f'-- {name} {TAG}\\nBEGIN TRANSACTION;\\nCOMMIT;\\n',\n"
            "        encoding='utf-8',\n"
            "    )\n"
        )
        wr1 = ws.call("write_file", {"path": "/app/generate_plan.py", "content": gen_v1})
        assert "error" not in wr1, wr1

        run1 = ws.call("bash", {"command": "python3 /app/generate_plan.py"})
        assert run1["exit_code"] == 0, run1

        # Verify all 3 `.sql` deliverables are stored as Tier 1 (`Tier.SOURCE`)!
        for rel in expected_sqls:
            vers = handle.tool_store.versions_for_path(rel)
            assert vers, f"missing version for {rel}"
            assert int(vers[-1]["tier"]) == int(Tier.SOURCE)

        # Fresh immediately after generation.
        st_fresh = ws.call("bash", {"command": "pf status"})
        assert st_fresh["exit_code"] == 0, st_fresh
        assert "STALE ARTIFACTS: none" in st_fresh["output"], st_fresh["output"]

        # 3. Modify upstream `generate_plan.py` -> `pf status` MUST report all 3 `.sql` deliverables stale!
        gen_v2 = gen_v1.replace("TAG = 'v1'", "TAG = 'v2'")
        wr2 = ws.call("write_file", {"path": "/app/generate_plan.py", "content": gen_v2})
        assert "error" not in wr2, wr2

        st_stale = ws.call("bash", {"command": "pf status"})
        assert st_stale["exit_code"] == 0, st_stale
        assert "STALE ARTIFACTS (3):" in st_stale["output"], st_stale["output"]
        for rel in expected_sqls:
            assert rel in st_stale["output"], st_stale["output"]
            assert "generate_plan.py@~1, now @~2" in st_stale["output"], st_stale["output"]

        st_stale_json = ws.call("bash", {"command": "pf --json status"})
        assert st_stale_json["exit_code"] == 0, st_stale_json
        parsed_status = json.loads(st_stale_json["output"])
        stale_art_paths = {
            a["artifact_path"] for a in parsed_status["stale_artifacts"]
        }
        assert stale_art_paths == set(expected_sqls)

        # 4. Re-run `generate_plan.py` -> `STALE ARTIFACTS` clears cleanly to `none`!
        run2 = ws.call("bash", {"command": "python3 /app/generate_plan.py"})
        assert run2["exit_code"] == 0, run2

        st_cleared = ws.call("bash", {"command": "pf status"})
        assert st_cleared["exit_code"] == 0, st_cleared
        assert "STALE ARTIFACTS: none" in st_cleared["output"], st_cleared["output"]
    finally:
        rt.close()
        board_rpc.close()
        board.close()
