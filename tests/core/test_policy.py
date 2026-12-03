"""Unit tests for pf_core.policy (3-Tier classification, pf.toml layers, content safety valve)."""

from __future__ import annotations

import io
import stat
from pathlib import Path

import pytest

from pf_core.contracts import DEFAULT_MAX_TEXT_BYTES, PolicySource, Tier
from pf_core.policy import (
    PolicyEngine,
    parse_pf_toml,
    passes_text_safety_valve,
)


def test_builtin_three_tier_classification() -> None:
    engine = PolicyEngine()

    # Tier 3 Scratch / Ignored
    for scratch_path in (
        "__pycache__/mod.cpython-313.pyc",
        "pkg/__pycache__/a.pyc",
        "foo.pyc",
        ".pytest_cache/v/cache/lastfailed",
        "node_modules/pkg/index.js",
        "build/src/kernel.o",
        "target/debug/deps/libfoo.rlib",
        "solve.py.swp",
        ".git/HEAD",
    ):
        dec = engine.classify_path(scratch_path)
        assert dec.tier == Tier.SCRATCH, f"expected SCRATCH for {scratch_path}, got {dec}"
        assert dec.needs_content_check is False

    # Tier 2 Artifact (built-in)
    for art_path in (
        "results/walk.npz",
        "results/jump.npy",
        "models/weights.pt",
        "build/libfast.so",
        "build/libfast.so.1.2",
        "cad/part.FCStd",
    ):
        dec = engine.classify_path(art_path)
        assert dec.tier == Tier.ARTIFACT, f"expected ARTIFACT for {art_path}, got {dec}"
        assert dec.needs_content_check is False

    # Tier 1 Source candidates (require content check for regular files)
    for src_path in ("submission/solve.py", "src/main.cpp", "README.md", "Makefile"):
        dec = engine.classify_path(src_path)
        assert dec.tier == Tier.SOURCE
        assert dec.needs_content_check is True

    # `pf.toml` itself is always Tier 1 config
    pf_dec = engine.classify_path("pf.toml")
    assert pf_dec.tier == Tier.SOURCE
    assert pf_dec.needs_content_check is False

    # Directories and symlinks outside Tier 3 remain Tier 1 metadata
    dir_dec = engine.classify_path("results", mode=stat.S_IFDIR | 0o755)
    assert dir_dec.tier == Tier.SOURCE
    assert dir_dec.needs_content_check is False
    scratch_dir_dec = engine.classify_path("pkg/__pycache__", mode=stat.S_IFDIR | 0o755)
    assert scratch_dir_dec.tier == Tier.SCRATCH


def test_layer_precedence_and_host_injection_without_workspace_pollution(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    host_policy_file = tmp_path / "host_task_pf.toml"
    host_policy_file.write_text(
        """
[limits]
max_text_bytes = 1024

[tier2]
include = ["outputs/*.dat", "data/*.csv"]

[tier3]
ignore = ["scratch_host/**", "!build/keep.o"]
""",
        encoding="utf-8",
    )

    # Host policy injected from outside workspace; workspace itself remains clean (no pf.toml inside).
    engine_host = PolicyEngine.from_sources(host_task_path=host_policy_file, repo_root=workspace)
    assert not (workspace / "pf.toml").exists()
    assert engine_host.max_text_bytes == 1024
    assert engine_host.classify_path("outputs/sim.dat").tier == Tier.ARTIFACT
    assert engine_host.classify_path("outputs/sim.dat").source == PolicySource.HOST_TASK
    assert engine_host.classify_path("scratch_host/tmp.txt").tier == Tier.SCRATCH
    assert engine_host.classify_path("scratch_host/tmp.txt").source == PolicySource.HOST_TASK
    # Negation in host layer un-ignores build/keep.o from builtin `build/**/*.o`.
    assert engine_host.classify_path("build/keep.o").tier == Tier.SOURCE

    # Repo-native `pf.toml` overrides host task policy (`BUILTIN < HOST_TASK < REPO_PF_TOML`).
    repo_toml = """
[limits]
max_text_bytes = 4096

[tier2]
include = ["custom/*.binout"]

[tier3]
ignore = ["!scratch_host/important.txt", "repo_junk/**"]
"""
    engine_repo = engine_host.with_repo_toml(repo_toml)
    assert engine_repo.max_text_bytes == 4096
    assert engine_repo.classify_path("custom/a.binout").tier == Tier.ARTIFACT
    assert engine_repo.classify_path("custom/a.binout").source == PolicySource.REPO_PF_TOML
    assert engine_repo.classify_path("repo_junk/x.log").tier == Tier.SCRATCH
    assert engine_repo.classify_path("repo_junk/x.log").source == PolicySource.REPO_PF_TOML
    # Host layer rules still apply unless negated or replaced.
    assert engine_repo.classify_path("outputs/sim.dat").tier == Tier.ARTIFACT


def test_tier_conflict_resolution_tier3_beats_tier2_beats_tier1() -> None:
    toml = """
[tier1]
include = ["conflict/data.bin", "conflict/junk.npz"]

[tier2]
include = ["conflict/data.bin", "conflict/junk.npz"]

[tier3]
ignore = ["conflict/junk.npz"]
"""
    engine = PolicyEngine(host_task=parse_pf_toml(toml, source=PolicySource.HOST_TASK))

    # Matches Tier 1, Tier 2, AND Tier 3 -> Tier 3 ignore wins!
    assert engine.classify_path("conflict/junk.npz").tier == Tier.SCRATCH
    # Matches Tier 1 AND Tier 2 (not Tier 3) -> Tier 2 include wins!
    assert engine.classify_path("conflict/data.bin").tier == Tier.ARTIFACT


def test_content_safety_valve_demotes_oversized_nul_and_non_utf8_to_tier2(tmp_path: Path) -> None:
    engine = PolicyEngine()
    assert engine.max_text_bytes == DEFAULT_MAX_TEXT_BYTES

    # Normal UTF-8 text <= 2 MiB -> Tier 1
    assert engine.classify_content("solve.py", b"def step():\n    return 42\n").tier == Tier.SOURCE

    # NUL byte in first 8 KiB -> Tier 2
    assert engine.classify_content("blob.dat", b"hello\x00world").tier == Tier.ARTIFACT

    # NUL byte AFTER 8 KiB sample boundary -> still caught and demoted to Tier 2!
    late_nul = b"a" * 16384 + b"\x00" + b"b" * 100
    assert passes_text_safety_valve(late_nul) is False
    assert passes_text_safety_valve(io.BytesIO(late_nul)) is False
    assert engine.classify_content("late_nul.txt", late_nul).tier == Tier.ARTIFACT

    # Invalid UTF-8 -> Tier 2
    assert engine.classify_content("raw.dat", b"\xff\xfe\x80\x81").tier == Tier.ARTIFACT
    assert passes_text_safety_valve(io.BytesIO(b"\xff\xfe\x80\x81")) is False

    # Oversized UTF-8 (> max_text_bytes) -> Tier 2 (NOT discarded!)
    small_limit_engine = PolicyEngine(
        host_task=parse_pf_toml("[limits]\nmax_text_bytes = 64\n", source=PolicySource.HOST_TASK)
    )
    big_csv = tmp_path / "big.csv"
    big_csv.write_text("x" * 128, encoding="utf-8")
    dec = small_limit_engine.classify_file("big.csv", big_csv)
    assert dec.tier == Tier.ARTIFACT
    assert dec.reason == "exceeds_max_text_bytes"

    # Tier 3 ignore still beats content check (never demoted to Tier 2).
    assert engine.classify_content("cache.pyc", b"\x00\xff\xfe").tier == Tier.SCRATCH


def test_parse_pf_toml_rejects_invalid_types() -> None:
    with pytest.raises(ValueError, match="max_text_bytes"):
        parse_pf_toml("[limits]\nmax_text_bytes = 'big'\n", source=PolicySource.HOST_TASK)
    with pytest.raises(ValueError, match="tier3.ignore"):
        parse_pf_toml("[tier3]\nignore = 'not-a-list'\n", source=PolicySource.HOST_TASK)
