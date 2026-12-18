"""Model-free unit tests for TB4-R3-4.2 core Harbor multi-step contracts.

Covers:
- GAP-4.1-01 & GAP-4.1-05: AgentSpec.network_mode, effective network mode inheritance,
  resolve_allow_internet policy safety, step lookup helpers, and 69-chain Multi-step-SWE parse.
- GAP-4.1-02: overlay_step_workdir isolation/overwrite/traversal/symlink guards,
  snapshot_workspace_clean immutability + .git exclusion + deterministic manifest_digest,
  and UNC-03 out-of-workdir artifact rejection.
- GAP-4.1-04 (part 1): optional step<NN>-detail.json parsing into reward_details["step_detail"]
  without altering primary reward or single-step CTRF behavior.
"""

from __future__ import annotations

import json
import os
import stat
import tarfile
from pathlib import Path

import pytest

from pf_plugins.harbor.artifacts import (
    build_artifacts_tar,
    compute_workspace_manifest_digest,
    extract_artifacts,
    overlay_step_workdir,
    snapshot_workspace_clean,
    validate_workdir_artifacts,
)
from pf_plugins.harbor.results import parse_step_detail, parse_verifier_logs
from pf_plugins.harbor.spec import (
    DEFAULT_NETWORK_POLICY,
    AgentSpec,
    ArtifactSpec,
    HarborStepSpec,
    MultiStepSpec,
    load_task_spec,
    resolve_spec_allow_internet,
    resolve_spec_network_mode,
)

TB4_TASKS_ROOT = Path("/home/feiyang/codes/terminal-bench/tasks")
MSS_TASKS_ROOT = Path("/home/feiyang/codes/Multi-step-SWE/tasks")


def _make_synthetic_multistep_task(
    root: Path,
    *,
    env_network_mode: str | None = "public",
    agent_network_mode: str | None = None,
    verifier_network_mode: str | None = None,
    env_allow_internet: bool | None = None,
    verifier_allow_internet: bool | None = None,
    steps: tuple[str, ...] = ("01-alpha", "02-beta"),
) -> Path:
    task_dir = root / "demo-chain"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine:3.20\nWORKDIR /app\n", encoding="utf-8")

    lines = [
        'schema_version = "1.4"',
        'multi_step_reward_strategy = "mean"',
        'artifacts = [{ source = "/app", destination = "workspace", exclude = ["build"] }]',
        "",
        "[task]",
        'name = "harbor/demo-chain"',
        'version = "1.0.0"',
        "",
        "[environment]",
        "cpus = 2",
        "memory_mb = 2048",
        'workdir = "/app"',
    ]
    if env_network_mode is not None:
        lines.append(f'network_mode = "{env_network_mode}"')
    if env_allow_internet is not None:
        lines.append(f"allow_internet = {'true' if env_allow_internet else 'false'}")

    lines.extend(["", "[agent]", "timeout_sec = 1200.0"])
    if agent_network_mode is not None:
        lines.append(f'network_mode = "{agent_network_mode}"')

    lines.extend(["", "[verifier]", 'environment_mode = "separate"', "timeout_sec = 600.0"])
    if verifier_network_mode is not None or verifier_allow_internet is not None:
        lines.extend(["", "[verifier.environment]", "cpus = 2", "memory_mb = 2048"])
        if verifier_network_mode is not None:
            lines.append(f'network_mode = "{verifier_network_mode}"')
        if verifier_allow_internet is not None:
            lines.append(f"allow_internet = {'true' if verifier_allow_internet else 'false'}")

    for step_name in steps:
        sdir = task_dir / "steps" / step_name
        (sdir / "workdir").mkdir(parents=True)
        (sdir / "tests").mkdir(parents=True)
        (sdir / "solution").mkdir(parents=True)
        (sdir / "instruction.md").write_text(f"# Step {step_name}\n", encoding="utf-8")
        (sdir / "tests" / "Dockerfile").write_text("FROM alpine:3.20\nCOPY . /tests/\n", encoding="utf-8")
        (sdir / "solution" / "solve.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        lines.extend(
            [
                "",
                "[[steps]]",
                f'name = "{step_name}"',
                "[steps.agent]",
                "timeout_sec = 1800.0",
                "[steps.verifier]",
                "timeout_sec = 900.0",
            ]
        )

    (task_dir / "task.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return task_dir


# ---------------------------------------------------------------------------
# GAP-4.1-01 & GAP-4.1-05: AgentSpec, network resolution, step lookup, 69 chains
# ---------------------------------------------------------------------------


def test_agent_spec_network_mode_and_backward_compat() -> None:
    default_agent = AgentSpec()
    assert default_agent.timeout_sec == 3600.0
    assert default_agent.network_mode is None
    assert default_agent.to_dict() == {"timeout_sec": 3600.0, "network_mode": None}

    parsed_empty = AgentSpec.from_toml(None)
    assert parsed_empty.network_mode is None

    parsed_allowlist = AgentSpec.from_toml({"timeout_sec": 7200, "network_mode": "  AllowList  "})
    assert parsed_allowlist.timeout_sec == 7200.0
    assert parsed_allowlist.network_mode == "allowlist"
    assert parsed_allowlist.to_dict()["network_mode"] == "allowlist"

    parsed_no_net = AgentSpec.from_toml({"network_mode": "no-network"})
    assert parsed_no_net.network_mode == "no-network"

    parsed_blank = AgentSpec.from_toml({"network_mode": "   "})
    assert parsed_blank.network_mode is None


def test_network_mode_inheritance_and_resolve_allow_internet(tmp_path: Path) -> None:
    assert DEFAULT_NETWORK_POLICY == "task"

    # Case 1: agent omits network_mode -> inherits [environment].network_mode = "public"
    t_inherit = _make_synthetic_multistep_task(
        tmp_path / "c1",
        env_network_mode="public",
        agent_network_mode=None,
        verifier_network_mode=None,
    )
    spec = load_task_spec(t_inherit)
    assert spec.agent.network_mode is None
    assert spec.agent_network_mode == "public"
    assert spec.verifier_network_mode == "public"
    assert spec.effective_network_mode("agent") == "public"
    assert spec.effective_network_mode("verifier") == "public"
    assert spec.to_dict()["agent_network_mode"] == "public"
    assert spec.to_dict()["verifier_network_mode"] == "public"

    # Default policy is "task", which enables internet for "public".
    assert spec.resolve_allow_internet("agent") is True
    assert spec.resolve_allow_internet("verifier") is True
    assert spec.resolve_allow_internet("agent", network_policy="task") is True
    assert spec.resolve_allow_internet("verifier", network_policy="task") is True

    # Explicit policy "none" keeps containers offline even on "public" tasks.
    assert spec.resolve_allow_internet("agent", network_policy="none") is False
    assert spec.resolve_allow_internet("verifier", network_policy="none") is False

    # Explicit allow_internet override always wins.
    assert spec.resolve_allow_internet("agent", network_policy="none", allow_internet=True) is True
    assert spec.resolve_allow_internet("agent", network_policy="public", allow_internet=False) is False
    assert spec.resolve_allow_internet("agent", network_policy="task", allow_internet=False) is False

    # Case 2: agent declares "allowlist" (host-driven LLM -> container offline), verifier declares "no-network"
    t_mixed = _make_synthetic_multistep_task(
        tmp_path / "c2",
        env_network_mode="public",
        agent_network_mode="allowlist",
        verifier_network_mode="no-network",
    )
    spec_mixed = load_task_spec(t_mixed)
    assert spec_mixed.agent.network_mode == "allowlist"
    assert spec_mixed.agent_network_mode == "allowlist"
    assert spec_mixed.verifier_network_mode == "no-network"
    assert spec_mixed.resolve_allow_internet("agent", network_policy="none") is False
    assert spec_mixed.resolve_allow_internet("agent", network_policy="task") is False
    assert spec_mixed.resolve_allow_internet("verifier", network_policy="task") is False
    assert spec_mixed.resolve_allow_internet("agent", network_policy="public") is True
    assert spec_mixed.resolve_allow_internet("verifier", network_policy="public") is True
    assert spec_mixed.resolve_allow_internet("agent", network_policy="task", allow_internet=True) is True

    # Case 3: agent declares "no-network", verifier declares "public"
    t_nonet = _make_synthetic_multistep_task(
        tmp_path / "c3",
        env_network_mode="public",
        agent_network_mode="no-network",
        verifier_network_mode="public",
    )
    spec_nonet = load_task_spec(t_nonet)
    assert spec_nonet.agent_network_mode == "no-network"
    assert spec_nonet.verifier_network_mode == "public"
    assert spec_nonet.resolve_allow_internet("agent", network_policy="task") is False
    assert spec_nonet.resolve_allow_internet("verifier", network_policy="task") is True

    # Case 4: undeclared network_mode falls back to EnvironmentSpec.allow_internet, then Harbor default True
    t_omitted = _make_synthetic_multistep_task(
        tmp_path / "c4_omitted",
        env_network_mode=None,
        agent_network_mode=None,
        verifier_network_mode=None,
        env_allow_internet=None,
        verifier_allow_internet=None,
    )
    spec_omitted = load_task_spec(t_omitted)
    assert spec_omitted.agent_network_mode is None
    assert spec_omitted.verifier_network_mode is None
    assert spec_omitted.resolve_allow_internet("agent", network_policy="task") is True
    assert spec_omitted.resolve_allow_internet("verifier", network_policy="task") is True
    assert spec_omitted.resolve_allow_internet("agent", network_policy="none") is False
    assert spec_omitted.resolve_allow_internet("verifier", network_policy="none") is False

    t_env_false = _make_synthetic_multistep_task(
        tmp_path / "c4_env_false",
        env_network_mode=None,
        agent_network_mode=None,
        verifier_network_mode=None,
        env_allow_internet=False,
        verifier_allow_internet=None,
    )
    spec_env_false = load_task_spec(t_env_false)
    assert spec_env_false.resolve_allow_internet("agent", network_policy="task") is False
    assert spec_env_false.resolve_allow_internet("verifier", network_policy="task") is False

    t_fallback = _make_synthetic_multistep_task(
        tmp_path / "c4_ver_false",
        env_network_mode=None,
        agent_network_mode=None,
        verifier_network_mode=None,
        env_allow_internet=None,
        verifier_allow_internet=False,
    )
    spec_fb = load_task_spec(t_fallback)
    assert spec_fb.agent_network_mode is None
    assert spec_fb.verifier_network_mode is None
    assert spec_fb.resolve_allow_internet("agent", network_policy="none") is False
    assert spec_fb.resolve_allow_internet("agent", network_policy="task") is True
    assert spec_fb.resolve_allow_internet("verifier", network_policy="task") is False

    # Case 5: Role-specific [verifier.environment].allow_internet MUST beat [environment].network_mode
    t_ver_prec = _make_synthetic_multistep_task(
        tmp_path / "c5_prec",
        env_network_mode="public",
        agent_network_mode=None,
        verifier_network_mode=None,
        env_allow_internet=None,
        verifier_allow_internet=False,
    )
    spec_prec = load_task_spec(t_ver_prec)
    assert spec_prec.resolve_allow_internet("agent", network_policy="task") is True
    assert spec_prec.resolve_allow_internet("verifier", network_policy="task") is False

    t_ver_prec_true = _make_synthetic_multistep_task(
        tmp_path / "c5_prec_true",
        env_network_mode="no-network",
        agent_network_mode=None,
        verifier_network_mode=None,
        env_allow_internet=None,
        verifier_allow_internet=True,
    )
    spec_prec_true = load_task_spec(t_ver_prec_true)
    assert spec_prec_true.resolve_allow_internet("agent", network_policy="task") is False
    assert spec_prec_true.resolve_allow_internet("verifier", network_policy="task") is True

    # Case 6: Public duck-typed helpers match HarborTaskSpec directly
    from types import SimpleNamespace

    duck_omitted = SimpleNamespace(
        environment=SimpleNamespace(network_mode=None, allow_internet=None),
        agent=SimpleNamespace(network_mode=None),
        verifier=SimpleNamespace(environment=SimpleNamespace(network_mode=None, allow_internet=False)),
    )
    assert resolve_spec_network_mode(duck_omitted, "agent") is None
    assert resolve_spec_network_mode(duck_omitted, "verifier") is None
    assert resolve_spec_allow_internet(duck_omitted, "agent") is True
    assert resolve_spec_allow_internet(duck_omitted, "verifier") is False
    assert resolve_spec_allow_internet(duck_omitted, "agent", network_policy="none") is False

    duck_allowlist = SimpleNamespace(
        environment=SimpleNamespace(network_mode="public"),
        agent=SimpleNamespace(network_mode="allowlist"),
        verifier=SimpleNamespace(environment=SimpleNamespace(network_mode="public")),
    )
    assert resolve_spec_network_mode(duck_allowlist, "agent") == "allowlist"
    assert resolve_spec_network_mode(duck_allowlist, "verifier") == "public"
    assert resolve_spec_allow_internet(duck_allowlist, "agent", network_policy="task") is False
    assert resolve_spec_allow_internet(duck_allowlist, "verifier", network_policy="task") is True

    # Case 7: invalid role or policy raises ValueError
    with pytest.raises(ValueError, match="unsupported role"):
        spec.effective_network_mode("worker")
    with pytest.raises(ValueError, match="unsupported role"):
        spec.resolve_allow_internet("worker")
    with pytest.raises(ValueError, match="unsupported network_policy"):
        spec.resolve_allow_internet("agent", network_policy="allowlist")
    with pytest.raises(ValueError, match="unsupported role"):
        resolve_spec_network_mode(duck_omitted, "worker")
    with pytest.raises(ValueError, match="unsupported network_policy"):
        resolve_spec_allow_internet(duck_omitted, "agent", network_policy="invalid")


def test_step_lookup_helpers_ergonomic_and_unambiguous(tmp_path: Path) -> None:
    task_dir = _make_synthetic_multistep_task(tmp_path, steps=("01-alpha", "02-beta", "03-gamma"))
    spec = load_task_spec(task_dir)
    assert spec.multi_step is not None
    assert len(spec.multi_step) == 3
    assert spec.multi_step.step_names == ("01-alpha", "02-beta", "03-gamma")

    s1 = spec.get_step("01-alpha")
    assert isinstance(s1, HarborStepSpec)
    assert s1.index == 1
    assert s1.solution_script == task_dir / "steps" / "01-alpha" / "solution" / "solve.sh"
    assert spec.get_step(step_index=1) == s1
    assert spec.get_step_by_index(2).name == "02-beta"
    assert spec.get_step("03-gamma", step_index=3).name == "03-gamma"

    # Error cases
    with pytest.raises(ValueError, match="ambiguous step lookup"):
        spec.get_step("01-alpha", step_index=2)
    with pytest.raises(ValueError, match="at least one"):
        spec.get_step()
    with pytest.raises(KeyError):
        spec.get_step("99-missing")
    with pytest.raises(IndexError):
        spec.get_step_by_index(0)
    with pytest.raises(IndexError):
        spec.get_step_by_index(4)
    with pytest.raises(TypeError):
        spec.get_step_by_index(True)  # type: ignore[arg-type]

    # Single-step task rejects step lookup cleanly
    single_dir = tmp_path / "single-task"
    (single_dir / "environment").mkdir(parents=True)
    (single_dir / "environment" / "Dockerfile").write_text("FROM alpine:3.20\nWORKDIR /app\n", encoding="utf-8")
    (single_dir / "task.toml").write_text('schema_version = "1.0"\nartifacts = ["/app"]\n', encoding="utf-8")
    single_spec = load_task_spec(single_dir)
    with pytest.raises(ValueError, match="not a multi-step task"):
        single_spec.get_step("01-alpha")
    with pytest.raises(ValueError, match="not a multi-step task"):
        single_spec.get_step_by_index(1)


@pytest.mark.skipif(not MSS_TASKS_ROOT.is_dir(), reason="Multi-step-SWE repo not present")
def test_parse_all_69_multi_step_swe_tasks() -> None:
    task_dirs = sorted(p for p in MSS_TASKS_ROOT.iterdir() if p.is_dir() and (p / "task.toml").is_file())
    assert len(task_dirs) == 69

    parsed = {}
    for tdir in task_dirs:
        spec = load_task_spec(tdir)
        assert spec.is_multi_step is True
        assert spec.multi_step is not None
        assert len(spec.multi_step) >= 1
        parsed[spec.slug] = spec

    # Verify representative network_mode combinations from real benchmark tasks
    py_pkg = parsed["21-py-packaging-to-lockfiles"]
    assert py_pkg.agent.network_mode is None
    assert py_pkg.agent_network_mode == "public"
    assert py_pkg.verifier_network_mode == "public"
    assert py_pkg.resolve_allow_internet("agent") is True
    assert py_pkg.resolve_allow_internet("verifier") is True
    assert py_pkg.resolve_allow_internet("agent", network_policy="none") is False
    assert py_pkg.resolve_allow_internet("agent", network_policy="task") is True

    arrow = parsed["arrow-parquet-column-simd"]
    assert arrow.agent.network_mode == "allowlist"
    assert arrow.agent_network_mode == "allowlist"
    assert arrow.verifier_network_mode == "public"
    assert arrow.resolve_allow_internet("agent", network_policy="task") is False
    assert arrow.resolve_allow_internet("verifier", network_policy="task") is True

    css = parsed["css-layout-engine-chain"]
    assert css.agent.network_mode == "no-network"
    assert css.agent_network_mode == "no-network"
    assert css.verifier_network_mode == "public"
    assert css.resolve_allow_internet("agent", network_policy="task") is False
    assert css.resolve_allow_internet("verifier", network_policy="task") is True

    go_chain = parsed["go-compiler-version-chain"]
    assert go_chain.agent_network_mode == "no-network"
    assert go_chain.verifier_network_mode == "no-network"
    assert go_chain.resolve_allow_internet("agent", network_policy="task") is False
    assert go_chain.resolve_allow_internet("verifier", network_policy="task") is False

    avisynth = parsed["avisynthplus-video-filters-simd"]
    assert avisynth.agent_network_mode == "allowlist"
    assert avisynth.verifier_network_mode == "no-network"
    assert avisynth.resolve_allow_internet("agent", network_policy="task") is False
    assert avisynth.resolve_allow_internet("verifier", network_policy="task") is False

    # Aggregate distribution across all 69 Multi-step-SWE chains under default policy="task"
    agent_true = sum(1 for s in parsed.values() if s.resolve_allow_internet("agent"))
    ver_true = sum(1 for s in parsed.values() if s.resolve_allow_internet("verifier"))
    assert agent_true == 13
    assert ver_true == 63


@pytest.mark.skipif(not TB4_TASKS_ROOT.is_dir(), reason="terminal-bench repo not present")
def test_resolve_all_51_tb4_tasks_readonly() -> None:
    task_dirs = sorted(p for p in TB4_TASKS_ROOT.iterdir() if p.is_dir() and (p / "task.toml").is_file())
    assert len(task_dirs) == 51

    parsed = {tdir.name: load_task_spec(tdir) for tdir in task_dirs}

    # satb-audio-transcription omits network fields -> Harbor native default True for agent & verifier
    satb = parsed["satb-audio-transcription"]
    assert satb.agent_network_mode is None
    assert satb.verifier_network_mode is None
    assert satb.resolve_allow_internet("agent") is True
    assert satb.resolve_allow_internet("verifier") is True
    assert satb.resolve_allow_internet("agent", network_policy="none") is False
    assert satb.resolve_allow_internet("verifier", allow_internet=False) is False

    # lake-temp-glm & batched-eval-parity explicitly set [verifier.environment].allow_internet = false
    for offline_ver_slug in ("lake-temp-glm", "batched-eval-parity"):
        sp = parsed[offline_ver_slug]
        assert sp.resolve_allow_internet("agent") is True
        assert sp.resolve_allow_internet("verifier") is False
        assert sp.resolve_allow_internet("verifier", allow_internet=True) is True

    agent_true = sum(1 for s in parsed.values() if s.resolve_allow_internet("agent"))
    ver_true = sum(1 for s in parsed.values() if s.resolve_allow_internet("verifier"))
    ver_false = [slug for slug, s in sorted(parsed.items()) if not s.resolve_allow_internet("verifier")]
    assert agent_true == 51
    assert ver_true == 49
    assert ver_false == ["batched-eval-parity", "lake-temp-glm"]


# ---------------------------------------------------------------------------
# GAP-4.1-02: overlay_step_workdir, snapshot_workspace_clean, UNC-03 boundary
# ---------------------------------------------------------------------------


def test_overlay_step_workdir_preserve_overwrite_perms_and_isolation(tmp_path: Path) -> None:
    task_dir = _make_synthetic_multistep_task(tmp_path, steps=("01-alpha", "02-beta"))
    step1_dir = task_dir / "steps" / "01-alpha"
    step2_dir = task_dir / "steps" / "02-beta"

    # Populate step 1 workdir: doc, handoff, executable helper, .gitkeep
    (step1_dir / "workdir" / "DOCS").mkdir(parents=True)
    (step1_dir / "workdir" / "DOCS" / "01-guide.md").write_text("step1 guide\n", encoding="utf-8")
    (step1_dir / "workdir" / "WORKSPACE_HANDOFF.md").write_text("handoff v1\n", encoding="utf-8")
    (step1_dir / "workdir" / ".gitkeep").write_text("", encoding="utf-8")
    script = step1_dir / "workdir" / "bin" / "check.sh"
    script.parent.mkdir(parents=True)
    script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    os.chmod(script, 0o755)

    # Populate step 2 workdir + secret solution/tests files that must NEVER leak
    (step2_dir / "workdir" / "DOCS").mkdir(parents=True)
    (step2_dir / "workdir" / "DOCS" / "02-future.md").write_text("future doc\n", encoding="utf-8")
    (step2_dir / "workdir" / "WORKSPACE_HANDOFF.md").write_text("handoff v2\n", encoding="utf-8")
    (step1_dir / "solution" / "secret.txt").write_text("do not leak\n", encoding="utf-8")
    (step1_dir / "tests" / "test_secret.py").write_text("assert True\n", encoding="utf-8")

    spec = load_task_spec(task_dir)
    step1 = spec.get_step("01-alpha")
    step2 = spec.get_step("02-beta")

    ws = tmp_path / "live_ws"
    ws.mkdir()
    (ws / "existing.py").write_text("print('keep me')\n", encoding="utf-8")
    ro_file = ws / "WORKSPACE_HANDOFF.md"
    ro_file.write_text("old handoff\n", encoding="utf-8")
    os.chmod(ro_file, 0o444)

    res1 = overlay_step_workdir(step1, ws)
    assert res1.step_name == "01-alpha"
    assert set(res1.applied_files) == {"DOCS/01-guide.md", "WORKSPACE_HANDOFF.md", "bin/check.sh"}
    assert res1.skipped_files == (".gitkeep",)
    assert res1.overwritten_files == ("WORKSPACE_HANDOFF.md",)
    assert (ws / "existing.py").read_text(encoding="utf-8") == "print('keep me')\n"
    assert (ws / "DOCS" / "01-guide.md").read_text(encoding="utf-8") == "step1 guide\n"
    assert (ws / "WORKSPACE_HANDOFF.md").read_text(encoding="utf-8") == "handoff v1\n"
    assert stat.S_IMODE((ws / "bin" / "check.sh").stat().st_mode) & 0o111
    assert not (ws / ".gitkeep").exists()

    # Zero leakage from sibling steps, solution/, tests/, or instruction.md
    assert not (ws / "DOCS" / "02-future.md").exists()
    assert not (ws / "secret.txt").exists()
    assert not (ws / "solve.sh").exists()
    assert not (ws / "test_secret.py").exists()
    assert not (ws / "instruction.md").exists()

    # Overlay step 2 preserves step 1 artifacts while overwriting colliding handoff
    res2 = overlay_step_workdir(step2, ws)
    assert res2.applied_files == ("DOCS/02-future.md", "WORKSPACE_HANDOFF.md")
    assert res2.overwritten_files == ("WORKSPACE_HANDOFF.md",)
    assert (ws / "DOCS" / "01-guide.md").read_text(encoding="utf-8") == "step1 guide\n"
    assert (ws / "DOCS" / "02-future.md").read_text(encoding="utf-8") == "future doc\n"
    assert (ws / "WORKSPACE_HANDOFF.md").read_text(encoding="utf-8") == "handoff v2\n"
    assert res2.to_dict()["overwritten_files"] == ["WORKSPACE_HANDOFF.md"]

    # skip_gitkeep=False copies .gitkeep
    ws_keep = tmp_path / "ws_keep"
    res_keep = overlay_step_workdir(step1, ws_keep, skip_gitkeep=False)
    assert ".gitkeep" in res_keep.applied_files
    assert (ws_keep / ".gitkeep").is_file()


def test_overlay_step_workdir_missing_or_empty_is_noop(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "keep.txt").write_text("ok", encoding="utf-8")

    step_none = MultiStepSpec(index=1, name="01-none", step_dir=tmp_path / "s1", workdir_dir=None)
    res_none = overlay_step_workdir(step_none, ws)
    assert res_none.applied_files == ()
    assert res_none.skipped_files == ()
    assert res_none.overwritten_files == ()

    empty_wd = tmp_path / "s2" / "workdir"
    empty_wd.mkdir(parents=True)
    step_empty = MultiStepSpec(index=2, name="02-empty", step_dir=tmp_path / "s2", workdir_dir=empty_wd)
    res_empty = overlay_step_workdir(step_empty, ws)
    assert res_empty.applied_files == ()
    assert (ws / "keep.txt").read_text(encoding="utf-8") == "ok"


def test_overlay_step_workdir_rejects_traversal_and_escaping_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("TOP SECRET", encoding="utf-8")

    ws = tmp_path / "ws"
    ws.mkdir()

    # 1. workdir_dir escaping step_dir via '..'
    step_dir = tmp_path / "steps" / "01-step"
    step_dir.mkdir(parents=True)
    bad_step = MultiStepSpec(
        index=1,
        name="01-step",
        step_dir=step_dir,
        workdir_dir=step_dir / ".." / ".." / "outside",
    )
    with pytest.raises(ValueError, match="escapes step directory"):
        overlay_step_workdir(bad_step, ws)

    # 2. Relative symlink inside workdir escaping step workdir (e.g. pointing to ../solution/solve.sh)
    (step_dir / "solution").mkdir()
    (step_dir / "solution" / "solve.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    wd = step_dir / "workdir"
    wd.mkdir()
    (wd / "leak.sh").symlink_to("../solution/solve.sh")
    step_rel_sym = MultiStepSpec(index=1, name="01-step", step_dir=step_dir, workdir_dir=wd)
    with pytest.raises(ValueError, match="escapes step workdir"):
        overlay_step_workdir(step_rel_sym, ws)
    (wd / "leak.sh").unlink()

    # 3. Absolute symlink inside workdir
    (wd / "abs_leak.txt").symlink_to(outside / "secret.txt")
    with pytest.raises(ValueError, match="absolute symlink rejected"):
        overlay_step_workdir(step_rel_sym, ws)
    (wd / "abs_leak.txt").unlink()

    # 4. Target workspace directory symlink escaping target_workspace
    (wd / "DOCS").mkdir()
    (wd / "DOCS" / "note.md").write_text("hello", encoding="utf-8")
    (ws / "DOCS").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes workspace root"):
        overlay_step_workdir(step_rel_sym, ws)
    assert not (outside / "note.md").exists()
    (ws / "DOCS").unlink()

    # 5. Safe internal relative symlink inside workdir is allowed
    (wd / "DOCS" / "alias.md").symlink_to("note.md")
    res_ok = overlay_step_workdir(step_rel_sym, ws)
    assert "DOCS/alias.md" in res_ok.applied_files
    assert (ws / "DOCS" / "alias.md").is_symlink()
    assert (ws / "DOCS" / "alias.md").read_text(encoding="utf-8") == "hello"


@pytest.mark.skipif(not MSS_TASKS_ROOT.is_dir(), reason="Multi-step-SWE repo not present")
def test_overlay_real_multi_step_swe_workdirs_read_only(tmp_path: Path) -> None:
    py_spec = load_task_spec(MSS_TASKS_ROOT / "21-py-packaging-to-lockfiles")
    ws = tmp_path / "py_ws"
    r1 = overlay_step_workdir(py_spec.get_step_by_index(1), ws)
    assert set(r1.applied_files) == {"DOCS/01-pep517-packaging.md", "WORKSPACE_HANDOFF.md"}
    assert (ws / "DOCS" / "01-pep517-packaging.md").is_file()
    assert not (ws / "DOCS" / "02-layout-and-extensions.md").exists()

    react_spec = load_task_spec(MSS_TASKS_ROOT / "react-classes-to-19")
    ws_react = tmp_path / "react_ws"
    r_react = overlay_step_workdir(react_spec.get_step_by_index(1), ws_react)
    assert r_react.applied_files == ()
    assert r_react.skipped_files == (".gitkeep",)


def test_snapshot_workspace_clean_immutability_git_exclusion_and_digest(tmp_path: Path) -> None:
    src = tmp_path / "live"
    (src / "src").mkdir(parents=True)
    (src / "src" / "app.py").write_text("v1\n", encoding="utf-8")
    exe = src / "run.sh"
    exe.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    os.chmod(exe, 0o755)
    (src / "link.py").symlink_to("src/app.py")

    # Top-level .git directory + nested fixture .git
    (src / ".git").mkdir()
    (src / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (src / "fixtures" / "mini_repo" / ".git").mkdir(parents=True)
    (src / "fixtures" / "mini_repo" / ".git" / "HEAD").write_text("fixture\n", encoding="utf-8")
    (src / "build").mkdir()
    (src / "build" / "tmp.o").write_bytes(b"\x00\x01\x02")

    snap1_dir = tmp_path / "snap1"
    snap1 = snapshot_workspace_clean(src, snap1_dir, exclude_top_level_git=True, exclude_patterns=("build",))
    assert snap1.snapshot_dir == snap1_dir.resolve()
    assert snap1.excluded_top_level_git is True
    assert snap1.manifest_digest.startswith("sha256:")
    assert len(snap1.manifest_digest) == len("sha256:") + 64
    assert not (snap1_dir / ".git").exists()
    assert not (snap1_dir / "build").exists()
    assert (snap1_dir / "fixtures" / "mini_repo" / ".git" / "HEAD").read_text(encoding="utf-8") == "fixture\n"
    assert stat.S_IMODE((snap1_dir / "run.sh").stat().st_mode) & 0o111
    assert (snap1_dir / "link.py").is_symlink()
    assert snap1.manifest_digest == compute_workspace_manifest_digest(snap1_dir)

    # Identical tree at a different path with different mtime produces identical manifest_digest.
    snap2_dir = tmp_path / "snap2"
    snap2 = snapshot_workspace_clean(src, snap2_dir, exclude_top_level_git=True, exclude_patterns=("build",))
    os.utime(snap2_dir / "src" / "app.py", (1_700_000_000, 1_700_000_000))
    assert snap2.manifest_digest == snap1.manifest_digest
    assert compute_workspace_manifest_digest(snap2_dir) == snap1.manifest_digest

    # MT-05: Mutating/deleting files in source_dir NEVER affects snap1_dir.
    (src / "src" / "app.py").write_text("MUTATED BY STEP 2\n", encoding="utf-8")
    (src / "run.sh").unlink()
    (src / "step2_only.txt").write_text("new", encoding="utf-8")
    assert (snap1_dir / "src" / "app.py").read_text(encoding="utf-8") == "v1\n"
    assert (snap1_dir / "run.sh").is_file()
    assert not (snap1_dir / "step2_only.txt").exists()
    assert compute_workspace_manifest_digest(snap1_dir) == snap1.manifest_digest

    # Top-level .git FILE (git worktree layout) is also excluded.
    wt_src = tmp_path / "worktree_src"
    wt_src.mkdir()
    (wt_src / ".git").write_text("gitdir: /some/repo/.git/worktrees/w1\n", encoding="utf-8")
    (wt_src / "a.txt").write_text("hello", encoding="utf-8")
    wt_snap = snapshot_workspace_clean(wt_src, tmp_path / "wt_snap", exclude_top_level_git=True)
    assert wt_snap.excluded_top_level_git is True
    assert not (tmp_path / "wt_snap" / ".git").exists()
    assert wt_snap.file_count == 1
    assert wt_snap.total_bytes == 5

    # Keeping top-level .git when exclude_top_level_git=False
    wt_keep = snapshot_workspace_clean(wt_src, tmp_path / "wt_keep", exclude_top_level_git=False)
    assert wt_keep.excluded_top_level_git is False
    assert (tmp_path / "wt_keep" / ".git").is_file()

    # No top-level .git -> excluded_top_level_git is False
    clean_src = tmp_path / "clean_src"
    clean_src.mkdir()
    (clean_src / "x.txt").write_text("x", encoding="utf-8")
    clean_snap = snapshot_workspace_clean(clean_src, tmp_path / "clean_snap", exclude_top_level_git=True)
    assert clean_snap.excluded_top_level_git is False

    # Overlapping source and dest rejected
    with pytest.raises(ValueError, match="overlaps"):
        snapshot_workspace_clean(clean_src, clean_src / "nested_snap")


def test_artifacts_multistep_object_and_unc03_out_of_workdir_rejection(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "main.py").write_text("print(1)\n", encoding="utf-8")
    (ws / "build").mkdir()
    (ws / "build" / "out.o").write_bytes(b"obj")
    (ws / "ccache").mkdir()
    (ws / "ccache" / "c1").write_bytes(b"cache")

    ms_spec = ArtifactSpec.from_toml({"source": "/app", "destination": "workspace", "exclude": ["build", "ccache"]})
    validate_workdir_artifacts([ms_spec], "/app")

    extracted = extract_artifacts(ws, "/app", [ms_spec], tmp_path / "stage")
    assert len(extracted) == 1
    assert extracted[0].exists is True
    assert extracted[0].file_count == 1
    tar_path = tmp_path / "out.tar"
    build_artifacts_tar(extracted, tar_path)
    with tarfile.open(tar_path, "r") as tf:
        names = set(tf.getnames())
    assert "app/src/main.py" in names
    assert not any("build" in n or "ccache" in n for n in names)

    # UNC-03: out-of-workdir artifacts.source rejected cleanly by default
    outside_spec = ArtifactSpec.from_toml({"source": "/var/lib/mysql", "exclude": []})
    prefix_trick_spec = ArtifactSpec.from_toml("/app_other/data.txt")

    with pytest.raises(ValueError, match="outside workdir"):
        validate_workdir_artifacts([outside_spec], "/app")
    with pytest.raises(ValueError, match="outside workdir"):
        validate_workdir_artifacts([prefix_trick_spec], "/app")
    with pytest.raises(ValueError, match="outside workdir"):
        extract_artifacts(ws, "/app", [outside_spec], tmp_path / "stage_bad")

    # When extra_source_root is provided, out-of-workdir artifacts resolve against it safely
    extra = tmp_path / "extra_root"
    (extra / "var" / "lib" / "mysql").mkdir(parents=True)
    (extra / "var" / "lib" / "mysql" / "db.dat").write_bytes(b"SQL")
    extracted_extra = extract_artifacts(ws, "/app", [outside_spec], tmp_path / "stage_extra", extra_source_root=extra)
    assert extracted_extra[0].exists is True
    assert extracted_extra[0].file_count == 1


# ---------------------------------------------------------------------------
# GAP-4.1-04 part 1: step<NN>-detail.json parsing in results.py
# ---------------------------------------------------------------------------


def test_parse_verifier_logs_step_detail_py_packaging_schema_and_reward_isolation(tmp_path: Path) -> None:
    # Real 21-py-packaging-to-lockfiles schema: reward.json holds binary 0.0 while step04-detail.json has summary
    (tmp_path / "reward.json").write_text('{"reward": 0.000000}\n', encoding="utf-8")
    (tmp_path / "step04-detail.json").write_text(
        json.dumps(
            {
                "step": "04",
                "results01": [
                    {"label": "build.ok", "ok": True, "detail": ""},
                    {"label": "meta.ok", "ok": True, "detail": ""},
                ],
                "results04": [
                    {"label": "wheel.abi3", "ok": True, "detail": ""},
                    {"label": "wheel.freethreaded", "ok": False, "detail": "missing cp313t"},
                ],
                "summary": {
                    "own_total": 2,
                    "own_failed": 1,
                    "inherited_total": 2,
                    "inherited_failed": 0,
                },
            }
        ),
        encoding="utf-8",
    )

    res = parse_verifier_logs(tmp_path, exit_code=0, step_name="04-wheels-abi3-freethreaded")
    assert res.verified is True
    assert res.reward == 0.0
    assert res.reward_source == "reward.json"

    sd = res.reward_details["step_detail"]
    assert sd["file"] == "step04-detail.json"
    assert sd["step"] == "04"
    assert sd["own_total"] == 2
    assert sd["own_failed"] == 1
    assert sd["inherited_total"] == 2
    assert sd["inherited_failed"] == 0
    assert sd["result_groups"] == {
        "results01": {"total": 2, "failed": 0},
        "results04": {"total": 2, "failed": 1},
    }


def test_parse_verifier_logs_step_detail_ise_and_react_schemas_do_not_override_reward(tmp_path: Path) -> None:
    # 1. ise-cpp98-to-cpp26 layout: results00 + results01 + results02 without summary block, reward=0.85 inside detail
    ise_dir = tmp_path / "ise"
    ise_dir.mkdir()
    (ise_dir / "reward.json").write_text('{"reward": 0.0}\n', encoding="utf-8")
    (ise_dir / "step02-detail.json").write_text(
        json.dumps(
            {
                "step": "02",
                "reward": 0.85,
                "formula": "step_gates * (behaviour and inherited_gates)",
                "t1_migrated": 0.85,
                "t2_preserved": 1.0,
                "results00": [{"name": "b1", "ok": True}, {"name": "b2", "ok": True}],
                "results01": [{"name": "g1", "ok": True}],
                "results02": [{"name": "g2", "ok": True}, {"name": "g3", "ok": False}],
            }
        ),
        encoding="utf-8",
    )
    res_ise = parse_verifier_logs(ise_dir, exit_code=0)
    # Primary reward MUST come from reward.json, NOT step02-detail.json!
    assert res_ise.reward == 0.0
    assert res_ise.reward_source == "reward.json"
    sd_ise = res_ise.reward_details["step_detail"]
    assert sd_ise["file"] == "step02-detail.json"
    assert sd_ise["own_total"] == 2
    assert sd_ise["own_failed"] == 1
    assert sd_ise["inherited_total"] == 3
    assert sd_ise["inherited_failed"] == 0
    assert sd_ise["t1_migrated"] == 0.85
    assert sd_ise["t2_preserved"] == 1.0
    assert sd_ise["reward"] == 0.85

    # 2. react-classes-to-19 layout: families + problems, no summary or results<NN>
    react_dir = tmp_path / "react"
    react_dir.mkdir()
    (react_dir / "reward.json").write_text('{"reward": 1.0}\n', encoding="utf-8")
    (react_dir / "step01-detail.json").write_text(
        json.dumps(
            {
                "step": "01",
                "reward": 1.0,
                "formula": "gates x behavior",
                "families": {
                    "behavior": {"score": 1.0, "passed": 12, "total": 12, "failed": []},
                    "gates": {"score": 1.0, "checks": [{"id": "no-classes", "weight": 1, "score": 1}]},
                },
                "problems": [],
            }
        ),
        encoding="utf-8",
    )
    res_react = parse_verifier_logs(react_dir, exit_code=0)
    assert res_react.reward == 1.0
    sd_react = res_react.reward_details["step_detail"]
    assert sd_react["file"] == "step01-detail.json"
    assert sd_react["own_total"] is None
    assert sd_react["formula"] == "gates x behavior"
    assert sd_react["problems"] == []
    assert "families" in sd_react


def test_parse_verifier_logs_single_step_unchanged_and_malformed_detail_safe(tmp_path: Path) -> None:
    # Single-step logs without step*-detail.json must NOT get a "step_detail" key.
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    (single_dir / "reward.json").write_text('{"reward": 1.0}\n', encoding="utf-8")
    (single_dir / "ctrf.json").write_text(
        json.dumps({"results": {"summary": {"tests": 1, "passed": 1, "failed": 0}, "tests": [{"name": "t1", "status": "passed"}]}}),
        encoding="utf-8",
    )
    res_single = parse_verifier_logs(single_dir, exit_code=0)
    assert res_single.reward == 1.0
    assert res_single.ctrf_passed == 1
    assert "step_detail" not in res_single.reward_details

    # Multiple detail files: step_name selects matching step file.
    multi_dir = tmp_path / "multi"
    multi_dir.mkdir()
    (multi_dir / "reward.json").write_text('{"reward": 1.0}\n', encoding="utf-8")
    (multi_dir / "step01-detail.json").write_text(
        json.dumps({"step": "01", "summary": {"own_total": 1, "own_failed": 0, "inherited_total": 0, "inherited_failed": 0}}),
        encoding="utf-8",
    )
    (multi_dir / "step02-detail.json").write_text(
        json.dumps({"step": "02", "summary": {"own_total": 5, "own_failed": 2, "inherited_total": 1, "inherited_failed": 0}}),
        encoding="utf-8",
    )
    picked = parse_step_detail(multi_dir, step_name="01-pep517-build")
    assert picked is not None and picked["file"] == "step01-detail.json" and picked["own_total"] == 1

    # Malformed detail file does not crash primary reward parsing.
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "reward.txt").write_text("1.0\n", encoding="utf-8")
    (bad_dir / "step01-detail.json").write_text("{not valid json", encoding="utf-8")
    res_bad = parse_verifier_logs(bad_dir, exit_code=0)
    assert res_bad.reward == 1.0
    assert res_bad.verified is True
    assert "step_detail" not in res_bad.reward_details
