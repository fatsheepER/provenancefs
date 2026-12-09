"""Unit tests for optional `[tests]` policy section & `effective_policy.toml` round-trip.

Covers:
1. Zero built-in heuristics (`BUILTIN_TESTS_INCLUDE == ()`, default `PolicyEngine` matches nothing).
2. `parse_pf_toml` parsing of `[tests]` (`include`, `replace`) and top-level `tests_include` alias,
   plus schema validation errors.
3. Three-layer priority merging (`BUILTIN < HOST_TASK < REPO_PF_TOML`), `!negation` within and
   across layers (files & directories), and `replace = true`.
4. Precedence invariants: Tier 3 ignore beats `[tests]`, non-regular files & `pf.toml` excluded.
5. Preservation of `PolicyDecision.is_test_script` across Tier 1/Tier 2 rules, `classify_content()`
   (UTF-8 and binary safety-valve demotion), and `classify_file()` (small and oversized).
6. `pf_runner.policy_gen` (`build_effective_policy_layer`, `render_effective_policy_toml`,
   `write_effective_policy`) default omission & round-trip preservation for `[tests]`.
"""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from pf_core.contracts import PolicySource, Tier
from pf_core.policy import (
    BUILTIN_TESTS_INCLUDE,
    PolicyEngine,
    PolicyLayer,
    builtin_policy_layer,
    load_pf_toml_file,
    parse_pf_toml,
)
from pf_plugins.harbor.spec import load_task_spec
from pf_runner.policy_gen import (
    EFFECTIVE_POLICY_FILENAME,
    build_effective_policy_layer,
    render_effective_policy_toml,
    write_effective_policy,
)


def _make_demo_task_and_seed(tmp_path: Path) -> tuple[Path, Path]:
    task_dir = tmp_path / "demo-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "environment" / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        """
schema_version = "2.0"
artifacts = ["/app/output/report.sql"]
[task]
name = "demo/tests-policy"
""",
        encoding="utf-8",
    )
    seed_dir = tmp_path / "seed"
    (seed_dir / "output").mkdir(parents=True)
    return task_dir, seed_dir


def test_default_empty_tests_section_zero_builtin_heuristics() -> None:
    assert BUILTIN_TESTS_INCLUDE == ()
    assert builtin_policy_layer().tests_include == ()
    assert builtin_policy_layer().replace_tests_include is False

    engine = PolicyEngine()
    assert engine.tests_patterns == ()

    # Common test-looking paths MUST NOT be auto-matched by built-in heuristics.
    for candidate in (
        "tests/test_app.py",
        "test/check.py",
        "test_main.py",
        "verify.py",
        "check.sh",
        "probe/w3_check.py",
        "spec/unit.spec.ts",
        "src/app.py",
    ):
        dec = engine.classify_path(candidate)
        assert dec.is_test_script is False, candidate
        assert engine.is_test_script(candidate) is False, candidate


def test_parse_pf_toml_tests_section_alias_and_validation() -> None:
    layer = parse_pf_toml(
        """
tests_include = ["probe/w3_*.py"]

[tests]
include = ["tests/*.py", "!tests/conftest.py"]
replace = true
""",
        source=PolicySource.REPO_PF_TOML,
    )
    assert layer.tests_include == ("probe/w3_*.py", "tests/*.py", "!tests/conftest.py")
    assert layer.replace_tests_include is True

    with pytest.raises(ValueError, match=r"\[tests\] must be a table"):
        parse_pf_toml('tests = "invalid"\n', source=PolicySource.REPO_PF_TOML)

    with pytest.raises(ValueError, match="tests.include"):
        parse_pf_toml('[tests]\ninclude = "tests/*.py"\n', source=PolicySource.REPO_PF_TOML)

    with pytest.raises(ValueError, match="tests.replace"):
        parse_pf_toml('[tests]\nreplace = "yes"\n', source=PolicySource.REPO_PF_TOML)

    with pytest.raises(ValueError, match="tests_include"):
        parse_pf_toml("tests_include = 123\n", source=PolicySource.REPO_PF_TOML)


def test_tests_include_patterns_and_negation_within_and_across_layers() -> None:
    host_toml = """
[tests]
include = [
  "tests/*.py",
  "probe/w3_*.py",
  "checks/**/*.py",
  "!probe/w3_helper.py",
]
"""
    repo_toml = """
[tests]
include = [
  "!tests/conftest.py",
  "!checks/fixtures/",
  "checks/fixtures/smoke.py",
  "probe/w3_helper.py",
]
"""
    engine = PolicyEngine.from_sources(host_task_toml=host_toml, repo_toml_bytes=repo_toml)
    assert engine.tests_patterns == (
        "tests/*.py",
        "probe/w3_*.py",
        "checks/**/*.py",
        "!probe/w3_helper.py",
        "!tests/conftest.py",
        "!checks/fixtures/",
        "checks/fixtures/smoke.py",
        "probe/w3_helper.py",
    )

    # Direct matches from HOST_TASK.
    assert engine.is_test_script("tests/test_core.py") is True
    assert engine.is_test_script("/tests/test_core.py") is True
    assert engine.is_test_script("probe/w3_verify.py") is True
    assert engine.is_test_script("checks/sub/verify.py") is True

    # Non-matching paths.
    assert engine.is_test_script("tests/sub/nested.py") is False  # `tests/*.py` is single-level
    assert engine.is_test_script("probe/w2_verify.py") is False
    assert engine.is_test_script("src/main.py") is False

    # Cross-layer negation: REPO_PF_TOML negates HOST_TASK file & directory patterns.
    assert engine.is_test_script("tests/conftest.py") is False
    assert engine.is_test_script("checks/fixtures/data.py") is False

    # Re-inclusion in higher layer overrides earlier negation.
    assert engine.is_test_script("checks/fixtures/smoke.py") is True
    assert engine.is_test_script("probe/w3_helper.py") is True

    # Intra-layer negation works on HOST_TASK alone too (before repo re-inclusion).
    host_only = PolicyEngine.from_sources(host_task_toml=host_toml)
    assert host_only.is_test_script("probe/w3_verify.py") is True
    assert host_only.is_test_script("probe/w3_helper.py") is False


def test_tests_replace_true_and_three_layer_precedence() -> None:
    custom_builtin = PolicyLayer(
        source=PolicySource.BUILTIN,
        tests_include=("builtin_checks/*.py",),
    )
    host_layer = parse_pf_toml(
        '[tests]\ninclude = ["tests/*.py", "probe/w3_*.py"]\n',
        source=PolicySource.HOST_TASK,
    )
    repo_replace = parse_pf_toml(
        '[tests]\nreplace = true\ninclude = ["custom/verify.py"]\n',
        source=PolicySource.REPO_PF_TOML,
    )

    # Without replace, all 3 layers merge in order BUILTIN < HOST_TASK < REPO_PF_TOML.
    merged = PolicyEngine(builtin=custom_builtin, host_task=host_layer)
    assert merged.tests_patterns == ("builtin_checks/*.py", "tests/*.py", "probe/w3_*.py")
    assert merged.is_test_script("builtin_checks/a.py") is True
    assert merged.is_test_script("tests/a.py") is True
    assert merged.is_test_script("probe/w3_a.py") is True

    # REPO_PF_TOML `replace = true` clears BUILTIN + HOST_TASK patterns.
    replaced = PolicyEngine(builtin=custom_builtin, host_task=host_layer, repo_pf_toml=repo_replace)
    assert replaced.tests_patterns == ("custom/verify.py",)
    assert replaced.is_test_script("builtin_checks/a.py") is False
    assert replaced.is_test_script("tests/a.py") is False
    assert replaced.is_test_script("probe/w3_a.py") is False
    assert replaced.is_test_script("custom/verify.py") is True

    # `with_repo_toml` with `replace = true` and empty `include = []` clears everything.
    cleared = merged.with_repo_toml("[tests]\nreplace = true\ninclude = []\n")
    assert cleared.tests_patterns == ()
    assert cleared.is_test_script("tests/a.py") is False
    assert cleared.is_test_script("builtin_checks/a.py") is False

    # HOST_TASK `replace = true` clears custom BUILTIN while still letting REPO_PF_TOML append.
    host_replace = parse_pf_toml(
        '[tests]\nreplace = true\ninclude = ["host_only/*.py"]\n',
        source=PolicySource.HOST_TASK,
    )
    repo_append = parse_pf_toml(
        '[tests]\ninclude = ["repo_extra/*.py"]\n',
        source=PolicySource.REPO_PF_TOML,
    )
    eng = PolicyEngine(builtin=custom_builtin, host_task=host_replace, repo_pf_toml=repo_append)
    assert eng.tests_patterns == ("host_only/*.py", "repo_extra/*.py")
    assert eng.is_test_script("builtin_checks/a.py") is False
    assert eng.is_test_script("host_only/a.py") is True
    assert eng.is_test_script("repo_extra/b.py") is True


def test_tier3_ignore_and_non_regular_files_beat_tests() -> None:
    engine = PolicyEngine.from_sources(
        host_task_toml="""
[tier3]
ignore = ["ignored_tests/**"]

[tests]
include = [
  "tests/*.py",
  "ignored_tests/*.py",
  "__pycache__/*.py",
  "dist/*.py",
  "pf.toml",
]
""",
    )

    # Custom Tier 3 ignore beats `[tests]`.
    dec_t3 = engine.classify_path("ignored_tests/check.py")
    assert dec_t3.tier == Tier.SCRATCH
    assert dec_t3.is_test_script is False
    assert engine.is_test_script("ignored_tests/check.py") is False

    # Built-in Tier 3 ignore (`__pycache__/`, `dist/`) beats `[tests]`.
    assert engine.classify_path("__pycache__/check.py").tier == Tier.SCRATCH
    assert engine.is_test_script("__pycache__/check.py") is False
    assert engine.classify_path("dist/check.py").tier == Tier.SCRATCH
    assert engine.is_test_script("dist/check.py") is False

    # Non-regular entries (dir, symlink, fifo) ALWAYS return False; positional & keyword mode work.
    assert engine.is_test_script("tests/check.py", stat.S_IFREG | 0o755) is True
    assert engine.is_test_script("tests/check.py", mode=stat.S_IFREG | 0o644) is True
    assert engine.is_test_script("tests/check.py", stat.S_IFDIR | 0o755) is False
    assert engine.is_test_script("tests/check.py", mode=stat.S_IFLNK | 0o777) is False
    assert engine.is_test_script("tests/check.py", mode=stat.S_IFIFO | 0o644) is False

    # Root `/` and `pf.toml` are never test scripts.
    assert engine.is_test_script("/", mode=stat.S_IFDIR | 0o755) is False
    assert engine.is_test_script("pf.toml") is False


def test_classify_content_and_classify_file_preserve_is_test_script(tmp_path: Path) -> None:
    engine = PolicyEngine.from_sources(
        host_task_toml="""
[limits]
max_text_bytes = 64

[tier1]
include = ["tests/pinned.py"]

[tier2]
include = ["tests/runner.bin"]

[tests]
include = ["tests/*"]
""",
    )

    # Default text candidate -> UTF-8 text pass preserves `is_test_script=True`.
    dec_utf8 = engine.classify_content("tests/check.py", b"assert 1 == 1\n")
    assert dec_utf8.tier == Tier.SOURCE
    assert dec_utf8.reason == "utf8_text"
    assert dec_utf8.is_test_script is True

    # Explicit `[tier1]` -> UTF-8 text pass preserves `is_test_script=True` & `explicit_tier1=True`.
    dec_t1 = engine.classify_content("tests/pinned.py", b"assert True\n")
    assert dec_t1.tier == Tier.SOURCE
    assert dec_t1.reason == "tier1_include"
    assert dec_t1.explicit_tier1 is True
    assert dec_t1.is_test_script is True

    # Content safety-valve demotion (NUL byte) preserves `is_test_script=True`.
    dec_demoted = engine.classify_content("tests/check.py", b"bin\x00payload")
    assert dec_demoted.tier == Tier.ARTIFACT
    assert dec_demoted.reason == "content_safety_valve_demotion"
    assert dec_demoted.is_test_script is True

    # Explicit `[tier2]` (needs_content_check=False) preserves `is_test_script=True`.
    dec_t2 = engine.classify_content("tests/runner.bin", b"\x7fELF\x00")
    assert dec_t2.tier == Tier.ARTIFACT
    assert dec_t2.reason == "tier2_include"
    assert dec_t2.is_test_script is True

    # `classify_file` preserves `is_test_script=True` for both small text and oversized files.
    small_file = tmp_path / "small.py"
    small_file.write_text("print('ok')\n", encoding="utf-8")
    dec_small = engine.classify_file("tests/small.py", small_file)
    assert dec_small.tier == Tier.SOURCE
    assert dec_small.is_test_script is True

    big_file = tmp_path / "big.py"
    big_file.write_text("x" * 128, encoding="utf-8")
    dec_big = engine.classify_file("tests/big.py", big_file)
    assert dec_big.tier == Tier.ARTIFACT
    assert dec_big.reason == "exceeds_max_text_bytes"
    assert dec_big.is_test_script is True

    # Non-matching path stays `is_test_script=False` through both paths.
    assert engine.classify_content("src/main.py", b"x = 1\n").is_test_script is False
    assert engine.classify_file("src/big.py", big_file).is_test_script is False


def test_policy_gen_effective_policy_toml_tests_round_trip(tmp_path: Path) -> None:
    task_dir, seed_dir = _make_demo_task_and_seed(tmp_path)
    spec = load_task_spec(task_dir)

    # 1. Default without `--policy`: `[tests]` is omitted so default output stays unchanged.
    default_layer, auto_derived = build_effective_policy_layer(spec, seed_dir)
    assert auto_derived == ("output/report.sql",)
    assert default_layer.tests_include == ()
    assert default_layer.replace_tests_include is False

    default_rendered = render_effective_policy_toml(
        default_layer,
        task_slug=spec.slug,
        workdir=spec.workdir,
    )
    assert "[tests]" not in default_rendered

    default_path = write_effective_policy(
        tmp_path / "run_default" / EFFECTIVE_POLICY_FILENAME,
        spec=spec,
        seed_dir=seed_dir,
    )
    reloaded_default = load_pf_toml_file(default_path, source=PolicySource.HOST_TASK)
    assert reloaded_default.tests_include == ()
    assert reloaded_default.replace_tests_include is False

    # 2. User `--policy` declaring `[tests]` with positive & `!negation` rules round-trips cleanly.
    user_policy = tmp_path / "user_tests.toml"
    user_policy.write_text(
        """
[tests]
include = ["tests/*.py", "probe/w3_*.py", "!tests/conftest.py"]
""",
        encoding="utf-8",
    )
    eff_path = write_effective_policy(
        tmp_path / "run_tests" / EFFECTIVE_POLICY_FILENAME,
        spec=spec,
        seed_dir=seed_dir,
        user_policy_path=user_policy,
    )
    eff_text = eff_path.read_text(encoding="utf-8")
    assert "[tests]" in eff_text
    assert "replace = true" not in eff_text

    reloaded = load_pf_toml_file(eff_path, source=PolicySource.HOST_TASK)
    assert reloaded.tests_include == ("tests/*.py", "probe/w3_*.py", "!tests/conftest.py")
    assert reloaded.replace_tests_include is False
    assert reloaded.derived_include == ("output/report.sql",)

    eng = PolicyEngine.from_sources(host_task_path=eff_path)
    assert eng.is_test_script("tests/test_unit.py") is True
    assert eng.is_test_script("probe/w3_check.py") is True
    assert eng.is_test_script("tests/conftest.py") is False
    assert eng.is_derived("output/report.sql") is True

    # 3. User `--policy` with `[tests] replace = true` and empty `include = []` also round-trips.
    user_replace = tmp_path / "user_tests_replace.toml"
    user_replace.write_text("[tests]\nreplace = true\ninclude = []\n", encoding="utf-8")
    eff_rep_path = write_effective_policy(
        tmp_path / "run_replace" / EFFECTIVE_POLICY_FILENAME,
        spec=spec,
        seed_dir=seed_dir,
        user_policy_path=user_replace,
    )
    eff_rep_text = eff_rep_path.read_text(encoding="utf-8")
    assert "[tests]\nreplace = true\ninclude = []" in eff_rep_text

    reloaded_rep = load_pf_toml_file(eff_rep_path, source=PolicySource.HOST_TASK)
    assert reloaded_rep.tests_include == ()
    assert reloaded_rep.replace_tests_include is True
