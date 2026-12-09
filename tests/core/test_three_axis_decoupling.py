"""Comprehensive unit tests for Three-Axis Decoupling (Axis 1 Tier, Axis 2 Derived, Axis 3 Scope).

Covers:
1. Axis 1: `Tier` is an immutable storage axis (no LogGC Rule 2 Tier 1 -> Tier 2 promotion,
   `ActivityRecord.promoted_to_tier2 == ()`, Rule 4 intra-command lineage preserved).
2. Axis 2 Policy: `BUILTIN_TIER2_INCLUDE` (CAS storage only) vs `BUILTIN_DERIVED_INCLUDE`
   (unambiguous derived outputs), bidirectional `pf.toml` (`!pattern`, `replace = true`),
   Tier 3 override precedence, and `PolicyEngine` predicates (`is_explicit_derived`,
   `is_explicit_not_derived`, `is_builtin_derived`, `is_derived`).
3. Axis 2 Single Source of Truth: canonical `is_tracked_derived()` (exclusion, explicit Tier 1/2,
   builtin derived, ELF/WebAssembly executable magic, published trunk Tier 2, missing CAS fallback).
4. Axis 3 Scope & APIs: `StaleArtifactDetail.is_explicit_derived`, `compute_scope_rank` /
   `scope_rank` (Rank 0..3 / Tier A vs Tier B), `live_artifact_upstream_reads(tier_a_only=...)`,
   and `live_artifact_upstream_details()`.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.contracts import AccessMode, PolicySource, Tier, TraceEventFrame, TraceEventKind
from pf_core.observer import CommandObservation, summarize_trace
from pf_core.policy import (
    BUILTIN_DERIVED_INCLUDE,
    BUILTIN_TIER2_INCLUDE,
    PolicyEngine,
    parse_pf_toml,
)
from pf_core.publication import publish
from pf_core.staleness import (
    LiveFileNode,
    StaleArtifactDetail,
    StalenessEngine,
    compute_scope_rank,
    is_tracked_derived,
)
from pf_core.store import Store
from pf_core.view import View


def _make_store(
    tmp_path: Path,
    files: dict[str, bytes | str],
    *,
    host_toml: str | None = None,
) -> tuple[Store, Path]:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dst = seed / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            dst.write_bytes(content)
        else:
            dst.write_text(content, encoding="utf-8")
    host_policy = None
    if host_toml is not None:
        host_policy = tmp_path / "effective_policy.toml"
        host_policy.write_text(host_toml, encoding="utf-8")
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(
        db_path,
        seed,
        origin="test:three-axis-decoupling",
        host_task_policy=host_policy,
    )
    return store, db_path


def _write_via_view(
    view: View,
    relpath: str,
    payload: bytes | str,
    *,
    mode: int = 0o644,
) -> None:
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
    pid = os.getpid()
    try:
        view.node(relpath)
        exists = True
    except OSError:
        exists = False
    if not exists:
        parts = relpath.split("/")[:-1]
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            try:
                view.node(cur)
            except OSError:
                view.create(cur, stat.S_IFDIR | 0o755, pid)
        fh = view.create(relpath, stat.S_IFREG | mode, pid)
    else:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
    view.write(fh, raw, 0, pid)
    view.flush(fh, pid)
    view.release(fh, pid)


# ---------------------------------------------------------------------------
# Axis 1: Immutable Tier & Rule 4 Intra-Command Lineage Preservation
# ---------------------------------------------------------------------------


def test_axis1_tier_immutable_across_commands_and_rule4_preserved(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "src/spec.txt": "42\n",
            "src/gen.py": "print('gen')\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)

        # Command 1 creates UTF-8 extensionless script, UTF-8 `.dat`, and `.bin` binary.
        s1 = rec.begin_activity("build step1", ".")
        _write_via_view(view, "bin/runner", b"#!/bin/sh\necho ok\n", mode=0o755)
        _write_via_view(view, "work/mid.dat", b"row1,10\n")
        _write_via_view(view, "work/cache.bin", b"\x00\x01\x02cache")
        r1 = rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/gen.py",),
                write_paths=("bin/runner", "work/mid.dat", "work/cache.bin"),
                exit_code=0,
            ),
        )
        assert r1.promoted_to_tier2 == ()
        assert {w.path: w.tier for w in r1.writes} == {
            "bin/runner": Tier.SOURCE,
            "work/mid.dat": Tier.SOURCE,
            "work/cache.bin": Tier.ARTIFACT,
        }

        # Command 2 executes `bin/runner` and reads `work/mid.dat`: Tier NEVER mutates!
        s2 = rec.begin_activity("./bin/runner", ".")
        _write_via_view(view, "results/out.npz", b"PK\x03\x04\x00out")
        r2 = rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("work/mid.dat",),
                exec_paths=("bin/runner",),
                write_paths=("results/out.npz",),
                exit_code=0,
            ),
        )
        assert r2.promoted_to_tier2 == ()
        assert r2.to_dict()["promoted_to_tier2"] == []
        assert store.versions_for_path("bin/runner")[-1]["tier"] == int(Tier.SOURCE)
        assert store.versions_for_path("work/mid.dat")[-1]["tier"] == int(Tier.SOURCE)
        assert store.versions_for_path("work/cache.bin")[-1]["tier"] == int(Tier.ARTIFACT)

        # Intra-command Rule 4 transitive lineage (gen.c -> a.o -> out.so) remains untouched!
        events = (
            TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=100, pid=1, cmd="chain", cwd="/app"),
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=110, pid=10, ppid=1, path="/usr/bin/python3", mode=AccessMode.EXEC),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=120, pid=10, ppid=1, path="/app/src/spec.txt", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=130, pid=10, ppid=1, path="/tmp/gen.c", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=200, pid=11, ppid=1, path="/usr/bin/gcc", mode=AccessMode.EXEC),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=210, pid=11, ppid=1, path="/tmp/gen.c", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=220, pid=11, ppid=1, path="/app/results/libout.so", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=250, pid=1, exit_code=0),
        )
        obs_chain = summarize_trace(events, workspace_root="/app")
        assert obs_chain.artifact_causal_inputs_map["results/libout.so"] == ("src/spec.txt",)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Axis 2 Policy: Storage vs Derived Split & Bidirectional pf.toml Control
# ---------------------------------------------------------------------------


def test_axis2_builtin_tier2_vs_builtin_derived_split() -> None:
    engine = PolicyEngine()

    expected_derived = (
        "build/libfast.so",
        "build/libfast.so.1.2",
        "build/libfast.dylib",
        "build/fast.dll",
        "build/libfast.a",
        "build/fast.lib",
        "build/mod.wasm",
        "build/prog.elf",
        "build/prog.exe",
        "dist_custom/pkg-1.0-py3-none-any.whl",
        "java/app.jar",
        "java/Main.class",
        "cad/part.FCStd",
        "models/w.pt",
        "models/w.pth",
        "models/w.ckpt",
        "models/w.onnx",
        "models/w.safetensors",
        "results/walk.npz",
        "results/walk.npy",
        "data/out.h5",
        "data/out.hdf5",
        "data/table.parquet",
        "data/table.feather",
        "data/table.arrow",
    )
    for rel in expected_derived:
        assert engine.classify_path(rel).tier == Tier.ARTIFACT, rel
        assert engine.is_builtin_derived(rel) is True, rel
        assert engine.is_derived(rel) is True, rel
        assert engine.is_explicit_derived(rel) is False, rel
        assert engine.is_explicit_not_derived(rel) is False, rel

    # Generic binary/archive/media/db formats stay Tier 2 CAS storage ONLY, excluded from BUILTIN_DERIVED_INCLUDE.
    generic_tier2_only = (
        "blob.bin",
        "pkg.zip",
        "pkg.tar",
        "pkg.gz",
        "pkg.tgz",
        "pkg.bz2",
        "pkg.xz",
        "pkg.zst",
        "data.sqlite",
        "data.sqlite3",
        "data.db",
        "plot.png",
        "plot.jpg",
        "plot.jpeg",
        "anim.gif",
        "img.webp",
        "report.pdf",
    )
    for rel in generic_tier2_only:
        assert rel not in BUILTIN_DERIVED_INCLUDE
        assert engine.classify_path(rel).tier == Tier.ARTIFACT, rel
        assert engine.is_builtin_derived(rel) is False, rel
        assert engine.is_explicit_derived(rel) is False, rel
        assert engine.is_explicit_not_derived(rel) is False, rel
        assert engine.is_derived(rel) is False, rel

    # Confirm `BUILTIN_TIER2_INCLUDE` still retains generic formats as CAS hints.
    assert "*.bin" in BUILTIN_TIER2_INCLUDE
    assert "*.zip" in BUILTIN_TIER2_INCLUDE
    assert "*.sqlite" in BUILTIN_TIER2_INCLUDE
    assert "*.png" in BUILTIN_TIER2_INCLUDE
    assert "*.pdf" in BUILTIN_TIER2_INCLUDE


def test_axis2_policy_bidirectional_precedence_negation_replace_and_mode_compat() -> None:
    host_toml = """
[derived]
include = [
  "output/report.sql",
  "archive-clone",
  "vendor/host_bin.bin",
  "!vendor/*.so",
]
"""
    repo_toml = """
[derived]
include = [
  "vendor/keep.so",
  "!output/scratch_report.sql",
  "!results/debug.npz",
  "!docs/ignored_pub.bin",
  "custom/out.bin",
]

[tier3]
ignore = ["ignored_t3/**"]
"""
    engine = PolicyEngine.from_sources(host_task_toml=host_toml, repo_toml_bytes=repo_toml)

    # Positive explicit HOST_TASK rules (Tier 1 & Tier 2).
    assert engine.classify_path("output/report.sql").tier == Tier.SOURCE
    assert engine.is_explicit_derived("output/report.sql") is True
    assert engine.is_builtin_derived("output/report.sql") is False
    assert engine.is_derived("output/report.sql") is True
    assert engine.is_explicit_not_derived("output/report.sql") is False

    assert engine.is_explicit_derived("archive-clone") is True
    assert engine.is_derived("archive-clone") is True

    # Positive explicit REPO_PF_TOML on generic `.bin`.
    assert engine.classify_path("custom/out.bin").tier == Tier.ARTIFACT
    assert engine.is_explicit_derived("custom/out.bin") is True
    assert engine.is_builtin_derived("custom/out.bin") is False
    assert engine.is_derived("custom/out.bin") is True

    # Negation `!vendor/*.so` in HOST_TASK overrides BUILTIN `*.so`; REPO_PF_TOML re-includes `vendor/keep.so`.
    assert engine.is_explicit_not_derived("vendor/other.so") is True
    assert engine.is_derived("vendor/other.so") is False
    assert engine.is_builtin_derived("vendor/other.so") is False
    assert engine.is_explicit_derived("vendor/other.so") is False

    assert engine.is_explicit_derived("vendor/keep.so") is True
    assert engine.is_explicit_not_derived("vendor/keep.so") is False
    assert engine.is_derived("vendor/keep.so") is True

    # Negation of builtin `.npz` and generic `.bin`.
    assert engine.is_explicit_not_derived("results/debug.npz") is True
    assert engine.is_derived("results/debug.npz") is False
    assert engine.is_explicit_not_derived("docs/ignored_pub.bin") is True
    assert engine.is_derived("docs/ignored_pub.bin") is False

    # Tier 3 ignore beats everything and sets `is_explicit_not_derived=True`.
    assert engine.is_explicit_not_derived("ignored_t3/model.pt") is True
    assert engine.is_derived("ignored_t3/model.pt") is False
    assert engine.is_builtin_derived("ignored_t3/model.pt") is False
    assert engine.is_explicit_derived("ignored_t3/model.pt") is False

    # Builtin `dist/` Tier 3 ignore beats builtin `*.whl`.
    assert engine.is_explicit_not_derived("dist/app-0.1-py3-none-any.whl") is True
    assert engine.is_derived("dist/app-0.1-py3-none-any.whl") is False

    # Directory negation `!vendor/` also negates nested files unless re-included.
    dir_neg = PolicyEngine.from_sources(
        host_task_toml='[derived]\ninclude = ["!vendor/"]\n',
        repo_toml_bytes='[derived]\ninclude = ["vendor/sub/only.so"]\n',
    )
    assert dir_neg.is_explicit_not_derived("vendor/a.so") is True
    assert dir_neg.is_explicit_not_derived("vendor/sub/other.so") is True
    assert dir_neg.is_explicit_derived("vendor/sub/only.so") is True
    assert dir_neg.is_explicit_not_derived("vendor/sub/only.so") is False

    # `replace = true` clears BUILTIN_DERIVED_INCLUDE and lower HOST_TASK rules.
    rep_engine = engine.with_repo_toml('[derived]\nreplace = true\ninclude = ["only/this.txt"]\n')
    assert rep_engine.is_builtin_derived("results/walk.npz") is False
    assert rep_engine.is_derived("results/walk.npz") is False
    assert rep_engine.is_explicit_not_derived("results/walk.npz") is False
    assert rep_engine.is_explicit_derived("output/report.sql") is False
    assert rep_engine.is_explicit_derived("only/this.txt") is True
    assert rep_engine.is_derived("only/this.txt") is True

    # Non-regular files and `pf.toml` stay non-derived; positional & keyword `mode` both work.
    exec_mode = stat.S_IFREG | 0o755
    dir_mode = stat.S_IFDIR | 0o755
    assert engine.is_builtin_derived("results/walk.npz", exec_mode) is True
    assert engine.is_builtin_derived("results/walk.npz", mode=exec_mode) is True
    assert engine.is_derived("results/walk.npz", dir_mode) is False
    assert engine.is_derived("pf.toml") is False
    assert engine.is_explicit_not_derived("pf.toml") is False

    # Content safety valve demotion preserves `[derived]` flags.
    demoted = engine.classify_content("output/report.sql", b"bin\x00sql")
    assert demoted.tier == Tier.ARTIFACT
    assert demoted.is_derived is True
    assert demoted.derived_source == PolicySource.HOST_TASK
    assert demoted.explicit_not_derived is False


# ---------------------------------------------------------------------------
# Axis 2 Single Source of Truth: Canonical `is_tracked_derived`
# ---------------------------------------------------------------------------


def test_is_tracked_derived_canonical_conditions_and_exclusions(tmp_path: Path) -> None:
    host_toml = """
[derived]
include = ["output/report.sql", "archive-clone", "!results/excluded.npz", "!trunk_excluded.bin"]

[tier3]
ignore = ["scratch_dir/**"]
"""
    store, _ = _make_store(
        tmp_path,
        {
            "src/app.py": "V = 1\n",
            "trunk_pub.bin": b"\x00TRUNKBIN",
            "trunk_excluded.bin": b"\x00EXCLBIN",
        },
        host_toml=host_toml,
    )
    try:
        policy = store.resolve_policy()

        elf_sha = store.ingest_tier2_bytes(b"\x7fELF\x02\x01\x01\x00native").sha256
        wasm_sha = store.ingest_tier2_bytes(b"\x00asm\x01\x00\x00\x00module").sha256
        non_magic_sha = store.ingest_tier2_bytes(b"\x00NOT_ELF_OR_WASM").sha256
        missing_sha = "a" * 64

        # Non-regular files (dir / symlink) -> False even if path looks like `.so`.
        assert not is_tracked_derived(
            LiveFileNode("build/lib.so", 1, 1, Tier.SOURCE, stat.S_IFLNK | 0o777, None),
            policy,
            in_trunk=True,
            store=store,
        )

        # Highest priority exclude: Tier 3 or `!pattern` beats Condition 1/2/3/4.
        assert not is_tracked_derived(
            LiveFileNode("scratch_dir/out.npz", 2, 1, Tier.ARTIFACT, stat.S_IFREG | 0o755, elf_sha),
            policy,
            in_trunk=True,
            store=store,
        )
        assert not is_tracked_derived(
            LiveFileNode("results/excluded.npz", 3, 1, Tier.ARTIFACT, stat.S_IFREG | 0o644, non_magic_sha),
            policy,
            in_trunk=True,
            store=store,
        )
        assert not is_tracked_derived(
            LiveFileNode("trunk_excluded.bin", 4, 1, Tier.ARTIFACT, stat.S_IFREG | 0o755, elf_sha),
            policy,
            in_trunk=True,
            store=store,
        )

        # Condition 1: explicit `[derived]` (both Tier 1 and Tier 2).
        assert is_tracked_derived(
            LiveFileNode("output/report.sql", 5, 1, Tier.SOURCE, stat.S_IFREG | 0o644, "b" * 64),
            policy,
            in_trunk=False,
            store=store,
        )
        assert is_tracked_derived(
            LiveFileNode("archive-clone", 6, 1, Tier.SOURCE, stat.S_IFREG | 0o755, "c" * 64),
            policy,
            in_trunk=False,
            store=store,
        )

        # Condition 2: builtin derived extension.
        assert is_tracked_derived(
            LiveFileNode("results/walk.npz", 7, 1, Tier.ARTIFACT, stat.S_IFREG | 0o644, non_magic_sha),
            policy,
            in_trunk=False,
            store=store,
        )

        # Condition 3: Tier 2 + exec bit + ELF / WebAssembly magic; missing CAS -> False gracefully.
        assert is_tracked_derived(
            LiveFileNode("solver", 8, 1, Tier.ARTIFACT, stat.S_IFREG | 0o755, elf_sha),
            policy,
            in_trunk=False,
            store=store,
        )
        assert is_tracked_derived(
            LiveFileNode("mod_exec", 9, 1, Tier.ARTIFACT, stat.S_IFREG | 0o711, wasm_sha),
            policy,
            in_trunk=False,
            store=store,
        )
        # Missing exec bit -> False.
        assert not is_tracked_derived(
            LiveFileNode("solver_noexec", 10, 1, Tier.ARTIFACT, stat.S_IFREG | 0o644, elf_sha),
            policy,
            in_trunk=False,
            store=store,
        )
        # Non-ELF/wasm binary with exec bit -> False.
        assert not is_tracked_derived(
            LiveFileNode("random_exec.bin", 11, 1, Tier.ARTIFACT, stat.S_IFREG | 0o755, non_magic_sha),
            policy,
            in_trunk=False,
            store=store,
        )
        # Tier 1 script with exec bit -> False.
        assert not is_tracked_derived(
            LiveFileNode("run.sh", 12, 1, Tier.SOURCE, stat.S_IFREG | 0o755, "d" * 64),
            policy,
            in_trunk=False,
            store=store,
        )
        # Missing CAS file -> False without raising.
        assert not is_tracked_derived(
            LiveFileNode("missing_cas_exec", 13, 1, Tier.ARTIFACT, stat.S_IFREG | 0o755, missing_sha),
            policy,
            in_trunk=False,
            store=store,
        )

        # Condition 4: published trunk Tier 2 artifact.
        assert not is_tracked_derived(
            LiveFileNode("local_only.bin", 14, 1, Tier.ARTIFACT, stat.S_IFREG | 0o644, non_magic_sha),
            policy,
            in_trunk=False,
            store=store,
        )
        assert is_tracked_derived(
            LiveFileNode("trunk_pub.bin", 15, 1, Tier.ARTIFACT, stat.S_IFREG | 0o644, non_magic_sha),
            policy,
            in_trunk=True,
            store=store,
        )
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Axis 3: Scope Rank, Tier 1 Explicit Derived Staleness & Upstream APIs
# ---------------------------------------------------------------------------


def test_axis3_scope_rank_and_upstream_reads_tier1_explicit_and_tier_a_filter(tmp_path: Path) -> None:
    host_toml = """
[derived]
include = ["output/report.sql", "!private_dir/ignored.npz"]
"""
    store, _ = _make_store(
        tmp_path,
        {
            "src/gen.py": "V = 1\n",
            "results/.keep": "",
            "trunk_data.bin": b"\x00TRUNK-DATA",
        },
        host_toml=host_toml,
    )
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # Note: `output/` is NOT on trunk (`in_trunk_dir=False`), yet `output/report.sql` is
        # `[derived]` (Tier 1!) -> must get `scope_rank == 1` (Tier A), NOT Tier B!
        # Meanwhile `private_dir/tmp.npz` is builtin derived in unpublished subdir -> `scope_rank == 3` (Tier B).
        # `private_dir/ignored.npz` is negated by `!private_dir/ignored.npz` -> excluded completely.
        # `private_dir/cache.bin` is unpublished generic `.bin` -> excluded completely.
        # `root_out.npz` is unpublished root-level builtin derived -> `scope_rank == 2` (Tier A).
        # `trunk_data.bin` is on trunk (`in_trunk=True`, Condition 4) -> `scope_rank == 0` (Tier A).
        s1 = rec.begin_activity("python3 src/gen.py", ".")
        _write_via_view(view, "output/report.sql", "SELECT 1;\n")
        _write_via_view(view, "results/main.npz", b"PK\x03\x04\x00main")
        _write_via_view(view, "root_out.npz", b"PK\x03\x04\x00root")
        _write_via_view(view, "private_dir/tmp.npz", b"PK\x03\x04\x00priv")
        _write_via_view(view, "private_dir/ignored.npz", b"PK\x03\x04\x00ign")
        _write_via_view(view, "private_dir/cache.bin", b"\x00CACHE")
        _write_via_view(view, "trunk_data.bin", b"\x00TRUNK-V2")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/gen.py",),
                write_paths=(
                    "output/report.sql",
                    "results/main.npz",
                    "root_out.npz",
                    "private_dir/tmp.npz",
                    "private_dir/ignored.npz",
                    "private_dir/cache.bin",
                    "trunk_data.bin",
                ),
                exit_code=0,
            ),
        )

        # Verify Tier 1 storage preserved for `output/report.sql`.
        assert store.versions_for_path("output/report.sql")[-1]["tier"] == int(Tier.SOURCE)

        # Verify `live_artifact_upstream_reads` & `live_artifact_upstream_details` BEFORE mutating `src/gen.py`.
        all_up = eng.live_artifact_upstream_reads()
        assert list(all_up) == [
            "trunk_data.bin",
            "output/report.sql",
            "results/main.npz",
            "root_out.npz",
            "private_dir/tmp.npz",
        ]
        assert all_up["output/report.sql"] == ("src/gen.py",)
        assert "private_dir/ignored.npz" not in all_up
        assert "private_dir/cache.bin" not in all_up

        tier_a_up = eng.live_artifact_upstream_reads(tier_a_only=True)
        assert list(tier_a_up) == [
            "trunk_data.bin",
            "output/report.sql",
            "results/main.npz",
            "root_out.npz",
        ]
        assert "private_dir/tmp.npz" not in tier_a_up

        details = eng.live_artifact_upstream_details()
        assert details["trunk_data.bin"].scope_rank == 0
        assert details["output/report.sql"].scope_rank == 1
        assert details["output/report.sql"].is_explicit_derived is True
        assert details["output/report.sql"].in_trunk_dir is False
        assert details["output/report.sql"].tier == "A"
        assert details["results/main.npz"].scope_rank == 1
        assert details["results/main.npz"].is_explicit_derived is False
        assert details["root_out.npz"].scope_rank == 2
        assert details["private_dir/tmp.npz"].scope_rank == 3
        assert details["private_dir/tmp.npz"].tier == "B"

        # Now mutate upstream `src/gen.py` and verify StalenessEngine report + scope_rank + to_dict().
        _write_via_view(view, "src/gen.py", "V = 2\n")
        rep = eng.analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == [
            "trunk_data.bin",
            "output/report.sql",
            "results/main.npz",
            "root_out.npz",
            "private_dir/tmp.npz",
        ]
        by_path = {a.artifact_path: a for a in rep.stale_artifacts}
        assert by_path["trunk_data.bin"].scope_rank == 0
        assert by_path["output/report.sql"].scope_rank == 1
        assert by_path["output/report.sql"].tier == "A"
        assert by_path["output/report.sql"].is_explicit_derived is True
        assert by_path["output/report.sql"].in_trunk_dir is False
        assert by_path["output/report.sql"].artifact_tier == Tier.SOURCE
        assert by_path["output/report.sql"].to_dict()["is_explicit_derived"] is True
        assert by_path["results/main.npz"].scope_rank == 1
        assert by_path["root_out.npz"].scope_rank == 2
        assert by_path["private_dir/tmp.npz"].scope_rank == 3
        assert by_path["private_dir/tmp.npz"].tier == "B"

        # Publish `output/report.sql` -> moves from Rank 1 to Rank 0 (`in_trunk=True`).
        assert publish(store, "w1", "publish report", ["output/report.sql"], boundary=view).state == "published"
        rep_pub = eng.analyze()
        pub_sql = next(a for a in rep_pub.stale_artifacts if a.artifact_path == "output/report.sql")
        assert pub_sql.in_trunk is True
        assert pub_sql.scope_rank == 0

        # Direct unit check of `compute_scope_rank` & `StaleArtifactDetail` defaults.
        assert compute_scope_rank("x/y.bin", in_trunk=True, in_trunk_dir=True, is_explicit_derived=False) == 0
        assert compute_scope_rank("output/r.sql", in_trunk=False, in_trunk_dir=False, is_explicit_derived=True) == 1
        assert compute_scope_rank("root.sql", in_trunk=False, in_trunk_dir=True, is_explicit_derived=True) == 1
        assert compute_scope_rank("results/x.npz", in_trunk=False, in_trunk_dir=True, is_explicit_derived=False) == 1
        assert compute_scope_rank("root.npz", in_trunk=False, in_trunk_dir=True, is_explicit_derived=False) == 2
        assert compute_scope_rank("priv/x.npz", in_trunk=False, in_trunk_dir=False, is_explicit_derived=False) == 3

        detail_explicit = StaleArtifactDetail(
            artifact_path="output/r.sql",
            artifact_version_id=1,
            artifact_version=1,
            artifact_tier=Tier.SOURCE,
            producer_act_id="a1",
            producer_cmd="gen",
            producer_exit_code=0,
            in_trunk=False,
            in_trunk_dir=False,
            is_explicit_derived=True,
        )
        assert detail_explicit.scope_rank == 1
        assert detail_explicit.tier == "A"
    finally:
        store.close()


@pytest.mark.parametrize(
    "toml_text,expected_explicit,expected_builtin,expected_not_derived",
    [
        ('[derived]\ninclude = ["*.bin"]\n', True, False, False),
        ('[derived]\ninclude = ["!custom.bin"]\n', False, False, True),
        ('[derived]\nreplace = true\ninclude = []\n', False, False, False),
    ],
)
def test_axis2_parse_pf_toml_derived_variants(
    toml_text: str,
    expected_explicit: bool,
    expected_builtin: bool,
    expected_not_derived: bool,
) -> None:
    layer = parse_pf_toml(toml_text, source=PolicySource.REPO_PF_TOML)
    eng = PolicyEngine(repo_pf_toml=layer)
    assert eng.is_explicit_derived("custom.bin") is expected_explicit
    assert eng.is_builtin_derived("custom.bin") is expected_builtin
    assert eng.is_explicit_not_derived("custom.bin") is expected_not_derived
