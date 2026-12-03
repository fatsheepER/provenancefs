"""Unit tests for the self-contained Harbor adapter (`pf_plugins.harbor`)."""

from __future__ import annotations

import json
import os
import stat
import tarfile
from pathlib import Path

import pytest

from pf_plugins.harbor import (
    ArtifactSpec,
    ContainerRunConfig,
    HarborAdapter,
    MountSpec,
    agent_image_tag,
    build_artifacts_tar,
    build_docker_labels,
    build_docker_run_args,
    classify_protected_entries,
    compute_build_context_hash,
    extract_artifacts,
    is_excluded,
    load_task_spec,
    parse_dockerfile,
    parse_verifier_logs,
    verifier_image_tag,
)
from pf_plugins.harbor.cli import main as harbor_cli_main
from pf_runner.contracts import (
    DOCKER_LABEL_ARM,
    DOCKER_LABEL_RUN_ID,
    DOCKER_LABEL_SESSION_ID,
    DOCKER_LABEL_WORKER_ID,
    Arm,
)

TB4_TASKS_ROOT = Path("/home/feiyang/codes/terminal-bench/tasks")
MSS_TASKS_ROOT = Path("/home/feiyang/codes/Multi-step-SWE/tasks")


# ---------------------------------------------------------------------------
# task.toml & Dockerfile parsing tests (TB4 pilot tasks + Multi-step-SWE 1.4)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not TB4_TASKS_ROOT.is_dir(), reason="terminal-bench repo not present")
def test_parse_tb4_pilot_tasks() -> None:
    # 1. biped-contact-dynamics
    biped = load_task_spec(TB4_TASKS_ROOT / "biped-contact-dynamics")
    assert biped.slug == "biped-contact-dynamics"
    assert biped.name == "terminal-bench/biped-contact-dynamics"
    assert biped.schema_version == "1.0"
    assert biped.workdir == "/app"
    assert [a.source for a in biped.artifacts] == [
        "/app/submission",
        "/app/results/walk.npz",
        "/app/results/jump.npz",
        "/app/results/run.npz",
    ]
    assert biped.environment.cpus == 4.0
    assert biped.environment.memory_mb == 8192
    assert biped.environment.storage_mb == 20480
    assert biped.verifier.environment_mode == "separate"
    assert biped.verifier.timeout_sec == 2640.0
    assert biped.agent.timeout_sec == 28800.0
    assert biped.verifier_dockerfile is not None and biped.verifier_dockerfile.is_file()
    assert biped.solution_script is not None and biped.solution_script.is_file()
    assert biped.instruction_text.strip() != ""
    assert biped.is_multi_step is False

    # 2. wal-recovery-ordering
    wal = load_task_spec(TB4_TASKS_ROOT / "wal-recovery-ordering")
    assert wal.schema_version == "2.0"
    assert [a.source for a in wal.artifacts] == ["/app"]
    assert wal.artifacts[0].trailing_slash is True
    assert wal.environment.cpus == 2.0
    assert wal.environment.memory_mb == 4096
    assert wal.verifier.timeout_sec == 1800.0
    assert wal.workdir == "/app"
    assert wal.dockerfile_meta.user is None

    # 3. vf2-speedup-networkx
    vf2 = load_task_spec(TB4_TASKS_ROOT / "vf2-speedup-networkx")
    assert vf2.name == "terminal-bench/vf2-speedup-networkx"
    assert [a.source for a in vf2.artifacts] == ["/app"]
    assert vf2.environment.cpus == 2.0
    assert vf2.environment.memory_mb == 8192
    assert vf2.verifier.timeout_sec == 900.0
    assert vf2.workdir == "/app"

    # 4. rs-archive-clone (non-root USER agent UID 10001 + chmod 111 anti-cheat binary)
    rs = load_task_spec(TB4_TASKS_ROOT / "rs-archive-clone")
    assert rs.name == "terminal-bench/rs-archive-clone"
    assert [a.source for a in rs.artifacts] == ["/app/archive-clone"]
    assert rs.environment.cpus == 4.0
    assert rs.environment.memory_mb == 4096
    assert rs.workdir == "/app"
    assert rs.dockerfile_meta.user == "agent"
    assert rs.dockerfile_meta.user_uid == 10001
    assert "/app/artifacts/archive-tool" in rs.dockerfile_meta.restricted_paths


@pytest.mark.skipif(not MSS_TASKS_ROOT.is_dir(), reason="Multi-step-SWE repo not present")
def test_parse_multi_step_swe_schema_v1_4() -> None:
    task_dir = MSS_TASKS_ROOT / "21-py-packaging-to-lockfiles"
    spec = load_task_spec(task_dir)

    assert spec.slug == "21-py-packaging-to-lockfiles"
    assert spec.name == "harbor/21-py-packaging-to-lockfiles"
    assert spec.schema_version == "1.4"
    assert spec.is_multi_step is True
    assert spec.workdir == "/app"

    # Object-form artifact `{source, destination, exclude}`.
    assert len(spec.artifacts) == 1
    art = spec.artifacts[0]
    assert art.source == "/app"
    assert art.destination == "workspace"
    assert art.target_path == "/app"
    assert art.staging_relpath == "workspace"
    assert art.exclude == ()

    # `[verifier.environment]` parsed distinctly from `[environment]`.
    assert spec.verifier.environment is not None
    assert spec.verifier.environment.cpus == 7.0
    assert spec.verifier.environment.memory_mb == 8192
    assert spec.effective_verifier_environment == spec.verifier.environment
    assert spec.environment.network_mode == "public"

    # All 6 steps parsed cleanly.
    assert spec.multi_step is not None
    assert spec.multi_step.reward_strategy == "mean"
    assert [s.name for s in spec.multi_step.steps] == [
        "01-pep517-build",
        "02-pep621-src-layout",
        "03-uv-workspace-lock",
        "04-wheels-abi3-freethreaded",
        "05-reproducible-builds",
        "06-standards-closure",
    ]
    step1 = spec.multi_step.get_step("01-pep517-build")
    assert step1.index == 1
    assert step1.agent_timeout_sec == 7200.0
    assert step1.verifier_timeout_sec == 3600.0
    assert step1.instruction_path is not None and step1.instruction_path.is_file()
    assert step1.tests_dockerfile is not None and step1.tests_dockerfile.is_file()
    assert step1.read_instruction().strip() != ""

    # Verifier image tag supports step-specific Dockerfile contexts.
    step1_tag = verifier_image_tag(spec, step_name="01-pep517-build")
    assert step1_tag.startswith("pf-harbor-verifier/21-py-packaging-to-lockfiles-01-pep517-build:")


def test_parse_dockerfile_multistage_and_relative_workdir(tmp_path: Path) -> None:
    df = tmp_path / "Dockerfile"
    df.write_text(
        """
        FROM python:3.12 AS builder
        WORKDIR /build
        USER 2000:2000

        FROM ubuntu:24.04
        RUN useradd -m --uid 10042 --gid 10042 runner \\
            && chmod 0111 /srv/work/secret-bin
        WORKDIR /srv
        WORKDIR work
        USER runner
        """,
        encoding="utf-8",
    )
    meta = parse_dockerfile(df)
    assert meta.base_image == "ubuntu:24.04"
    assert meta.workdir == "/srv/work"
    assert meta.user == "runner"
    assert meta.user_uid == 10042
    assert meta.user_gid == 10042
    assert meta.restricted_paths == ("/srv/work/secret-bin",)


def test_artifact_spec_string_and_object_variants() -> None:
    a_str = ArtifactSpec.from_toml("/app/results/walk.npz")
    assert a_str.source == "/app/results/walk.npz"
    assert a_str.target_path == "/app/results/walk.npz"
    assert a_str.destination is None
    assert a_str.exclude == ()

    a_rel_dest = ArtifactSpec.from_toml(
        {"source": "/app", "destination": "workspace", "exclude": ["build", "*.pyc"]}
    )
    assert a_rel_dest.source == "/app"
    assert a_rel_dest.destination == "workspace"
    assert a_rel_dest.target_path == "/app"
    assert a_rel_dest.staging_relpath == "workspace"
    assert a_rel_dest.exclude == ("build", "*.pyc")

    a_abs_dest = ArtifactSpec.from_toml(
        {"source": "/app/out.json", "destination": "/verifier/in.json", "service": "api"}
    )
    assert a_abs_dest.target_path == "/verifier/in.json"
    assert a_abs_dest.service == "api"

    with pytest.raises(ValueError):
        ArtifactSpec.from_toml("relative/path.txt")
    with pytest.raises(ValueError):
        ArtifactSpec.from_toml({"destination": "workspace"})


# ---------------------------------------------------------------------------
# Artifact extraction, exclude matching, and tar staging tests
# ---------------------------------------------------------------------------


def test_exclude_matching_patterns() -> None:
    patterns = [
        "node_modules",
        "__pycache__",
        "*.pyc",
        "./megatron_parallel.py",
        "build/**",
        "boringssl/build",
        "**/*.test",
    ]
    assert is_excluded("node_modules", patterns, is_dir=True) is True
    assert is_excluded("sub/node_modules/pkg/index.js", patterns) is True
    assert is_excluded("pkg/__pycache__/mod.cpython-313.pyc", patterns) is True
    assert is_excluded("megatron_parallel.py", patterns) is True
    assert is_excluded("build/output.o", patterns) is True
    assert is_excluded("boringssl/build/libcrypto.a", patterns) is True
    assert is_excluded("cmd/app/foo.test", patterns) is True
    assert is_excluded("src/main.py", patterns) is False
    assert is_excluded("boringssl/src/crypto.c", patterns) is False


def test_extract_artifacts_and_tar_staging(tmp_path: Path) -> None:
    ws = tmp_path / "trunk"
    (ws / "submission").mkdir(parents=True)
    solve_py = ws / "submission" / "solve.py"
    solve_py.write_text("#!/usr/bin/env python3\nprint('ok')\n", encoding="utf-8")
    os.chmod(solve_py, 0o755)

    (ws / "submission" / "__pycache__").mkdir()
    (ws / "submission" / "__pycache__" / "solve.pyc").write_bytes(b"\x00\x01")
    (ws / "submission" / "link.py").symlink_to("solve.py")

    (ws / "results").mkdir()
    (ws / "results" / "walk.npz").write_bytes(b"NPZDATA")
    (ws / "secret_unlisted.txt").write_text("do not ship", encoding="utf-8")

    specs = [
        ArtifactSpec.from_toml(
            {"source": "/app/submission", "destination": "sub", "exclude": ["__pycache__", "*.pyc"]}
        ),
        ArtifactSpec.from_toml("/app/results/walk.npz"),
        ArtifactSpec.from_toml("/app/results/missing.npz"),
    ]

    staging = tmp_path / "staging"
    extracted = extract_artifacts(ws, "/app", specs, staging)
    assert len(extracted) == 3

    # Directory artifact extracted with excludes honored and symlinks preserved.
    assert extracted[0].exists is True
    assert extracted[0].is_dir is True
    assert (extracted[0].staged_path / "solve.py").is_file()
    assert stat.S_IMODE((extracted[0].staged_path / "solve.py").stat().st_mode) & 0o111
    assert (extracted[0].staged_path / "link.py").is_symlink()
    assert not (extracted[0].staged_path / "__pycache__").exists()

    # Single file artifact extracted.
    assert extracted[1].exists is True
    assert extracted[1].is_dir is False
    assert extracted[1].staged_path.read_bytes() == b"NPZDATA"

    # Missing artifact recorded cleanly without raising.
    assert extracted[2].exists is False
    assert extracted[2].file_count == 0

    # Tar staging packs only declared existing artifacts at container-relative paths.
    tar_path = tmp_path / "artifacts.tar"
    count = build_artifacts_tar(extracted, tar_path)
    assert count == 3  # solve.py, link.py, walk.npz
    with tarfile.open(tar_path, "r") as tf:
        members = {m.name: m for m in tf.getmembers()}
    assert set(members.keys()) == {
        "app/submission/solve.py",
        "app/submission/link.py",
        "app/results/walk.npz",
    }
    assert members["app/submission/solve.py"].uid == 0
    assert members["app/submission/solve.py"].mode & 0o111
    assert members["app/submission/link.py"].issym()
    assert "app/secret_unlisted.txt" not in members


# ---------------------------------------------------------------------------
# Reward & CTRF result parsing tests
# ---------------------------------------------------------------------------


def test_parse_verifier_logs_rewardkit_and_ctrf(tmp_path: Path) -> None:
    (tmp_path / "reward.json").write_text('{"reward": 1.0}\n', encoding="utf-8")
    (tmp_path / "reward.txt").write_text("1\n", encoding="utf-8")
    (tmp_path / "reward-details.json").write_text(
        json.dumps(
            {
                "reward": {
                    "value": 1.0,
                    "criteria": [
                        {"name": "walk_check", "value": 1},
                        {"name": "jump_check", "value": 1},
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "ctrf.json").write_text(
        json.dumps(
            {
                "results": {
                    "tool": {"name": "rewardkit"},
                    "summary": {"tests": 2, "passed": 2, "failed": 0, "skipped": 0, "pending": 0, "other": 0},
                    "tests": [
                        {"name": "walk_check", "status": "passed", "duration": 120},
                        {"name": "jump_check", "status": "passed", "duration": 150},
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    res = parse_verifier_logs(tmp_path, exit_code=0, duration_ms=500)
    assert res.verified is True
    assert res.reward == 1.0
    assert res.reward_source == "reward.json"
    assert res.ctrf_total == 2
    assert res.ctrf_passed == 2
    assert res.ctrf_failed == 0
    assert len(res.ctrf_tests) == 2
    assert "reward" in res.reward_details

    outcome = res.to_outcome_metrics()
    assert outcome.reward == 1.0
    assert outcome.verified is True
    assert outcome.ctrf_passed == 2
    assert outcome.ctrf_total == 2


def test_parse_verifier_logs_reward_txt_fallback_and_ctrf_recompute(tmp_path: Path) -> None:
    (tmp_path / "reward.txt").write_text("0.5\n", encoding="utf-8")
    # CTRF file named `ctrf_10.json` without a `summary` block.
    (tmp_path / "ctrf_10.json").write_text(
        json.dumps(
            {
                "results": {
                    "tests": [
                        {"name": "t1", "status": "passed"},
                        {"name": "t2", "status": "failed", "message": "assertion error"},
                        {"name": "t3", "status": "skipped"},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    res = parse_verifier_logs(tmp_path, exit_code=1)
    assert res.verified is True
    assert res.reward == 0.5
    assert res.reward_source == "reward.txt"
    assert (res.ctrf_passed, res.ctrf_failed, res.ctrf_skipped, res.ctrf_total) == (1, 1, 1, 3)

    # Timed out verifier is marked unverified.
    timed = parse_verifier_logs(tmp_path, exit_code=124, timed_out=True)
    assert timed.verified is False


# ---------------------------------------------------------------------------
# Docker CLI arg construction, labels, and anti-cheat classification tests
# ---------------------------------------------------------------------------


def test_build_docker_run_args_network_user_resources_labels(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    # Default: --network=none, native USER (no --user flag), resource limits, PF labels, overlay after workspace.
    cfg_default = ContainerRunConfig(
        image="pf-harbor-agent/rs-archive-clone:abc123",
        container_name="pf-agent-rs-1",
        workdir="/app",
        workspace_mount=ws,
        allow_internet=False,
        user=None,
        cpus=4.0,
        memory_mb=4096,
        run_id="TB4-R1-4.2-PF-001",
        arm=Arm.PF,
        worker_id="w1",
        session_id="s1",
        extra_mounts=(MountSpec(source="pf-ac-vol", target="/app/artifacts", read_only=True, is_volume=True),),
    )
    args = build_docker_run_args(cfg_default)
    assert "--network=none" in args
    assert "--user" not in args
    assert args[args.index("--cpus") + 1] == "4"
    assert args[args.index("--memory") + 1] == "4096m"
    assert args[args.index("-w") + 1] == "/app"

    labels = build_docker_labels(cfg_default)
    assert labels[DOCKER_LABEL_RUN_ID] == "TB4-R1-4.2-PF-001"
    assert labels[DOCKER_LABEL_ARM] == "pf"
    assert labels[DOCKER_LABEL_WORKER_ID] == "w1"
    assert labels[DOCKER_LABEL_SESSION_ID] == "s1"

    # Workspace mount MUST precede anti-cheat overlay mount so overlay sits on top.
    ws_flag = f"{ws.resolve()}:/app"
    ac_flag = "pf-ac-vol:/app/artifacts:ro"
    assert args.index(ws_flag) < args.index(ac_flag)

    # Explicit symmetric allow_internet + host_user_fallback override.
    cfg_net = ContainerRunConfig(
        image="img:1",
        container_name="pf-agent-net",
        workdir="/app",
        allow_internet=True,
        user="1000:1000",
    )
    args_net = build_docker_run_args(cfg_net)
    assert "--network=none" not in args_net
    assert args_net[args_net.index("--user") + 1] == "1000:1000"


def test_classify_protected_entries_anti_cheat() -> None:
    entries = [
        # rs-archive-clone pattern: 0111 binary inside 0555 root-owned subdir -> ro_volume_dir
        ("/app/artifacts/archive-tool", 0o111, 0, 0, 0o555, 0, 0),
        # Execute-only binary directly in 1777 /app -> ro_file_bind
        ("/app/oracle-bin", 0o111, 0, 0, 0o1777, 0, 0),
        # Normal world-readable file -> ignored
        ("/app/examples/note.txt", 0o644, 0, 0, 0o755, 0, 0),
        # Private 0700 file owned by native user 10001 -> readable by native user, NOT anti-cheat
        ("/app/agent-private.sh", 0o700, 10001, 10001, 0o1777, 0, 0),
    ]
    protected = classify_protected_entries(entries, workdir="/app", native_uid=10001, native_gid=10001)
    assert len(protected) == 2

    by_path = {p.path: p for p in protected}
    assert by_path["/app/artifacts/archive-tool"].strategy == "ro_volume_dir"
    assert by_path["/app/artifacts/archive-tool"].mount_target == "/app/artifacts"
    assert by_path["/app/oracle-bin"].strategy == "ro_file_bind"
    assert by_path["/app/oracle-bin"].mount_target == "/app/oracle-bin"


def test_deterministic_build_context_hash_and_cli_inspect(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    task_dir = tmp_path / "demo-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        'schema_version = "1.0"\nartifacts = ["/app/out.txt"]\n[environment]\ncpus = 2\nmemory_mb = 2048\n',
        encoding="utf-8",
    )
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine:3.20\nWORKDIR /app\n", encoding="utf-8")
    (task_dir / "tests" / "Dockerfile").write_text("FROM alpine:3.20\nCOPY . /tests/\n", encoding="utf-8")

    spec = HarborAdapter().load_task(task_dir)
    h1 = compute_build_context_hash(spec.agent_dockerfile.parent)
    h2 = compute_build_context_hash(spec.agent_dockerfile.parent)
    assert h1 == h2
    assert len(h1) == 12
    assert agent_image_tag(spec) == f"pf-harbor-agent/demo-task:{h1}"

    # Mutating a context file changes the hash.
    (task_dir / "environment" / "extra.txt").write_text("v2", encoding="utf-8")
    assert compute_build_context_hash(spec.agent_dockerfile.parent) != h1

    rc = harbor_cli_main(["inspect", str(task_dir)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["slug"] == "demo-task"
    assert out["artifacts"][0]["source"] == "/app/out.txt"
