"""Model-free tests for TB4-R3-4.2 multi-step Harbor Oracle, isolated step verification, network policy, and CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_plugins.harbor.adapter as harbor_adapter_mod
from pf_plugins.harbor import (
    DEFAULT_NETWORK_POLICY,
    VALID_NETWORK_MODES,
    VALID_NETWORK_POLICIES,
    ContainerRunConfig,
    ExecResult,
    HarborAdapter,
    ImageRuntimeInfo,
    MultiStepOracleResult,
    StepOracleResult,
    StepWorkdirOverlayResult,
    WorkspaceSnapshotResult,
    build_docker_run_args,
    compute_workspace_manifest_digest,
    load_task_spec,
    overlay_step_workdir,
    parse_step_detail,
    resolve_spec_allow_internet,
    resolve_spec_network_mode,
    snapshot_workspace_clean,
)
from pf_plugins.harbor.cli import main as harbor_cli_main

MSS_TASKS_ROOT = Path("/home/feiyang/codes/Multi-step-SWE/tasks")


# ---------------------------------------------------------------------------
# Synthetic multi-step task fixture & realistic in-process Docker test harness
# ---------------------------------------------------------------------------


def _create_multi_step_task(
    task_root: Path,
    *,
    env_network_mode: str = "public",
    agent_network_mode: str | None = None,
    verifier_network_mode: str | None = "public",
    step_configs: list[dict[str, Any]] | None = None,
) -> Path:
    """Create a realistic schema_version=1.4 Multi-step-SWE task directory."""
    if step_configs is None:
        step_configs = [
            {
                "name": "01-foundation",
                "agent_timeout_sec": 120.0,
                "verifier_timeout_sec": 60.0,
                "min_reward": None,
                "workdir_files": {
                    "DOCS/01-spec.md": "step 1 spec\n",
                    "WORKSPACE_HANDOFF.md": "# Handoff step 1\n",
                    ".gitkeep": "",
                },
                "solve_script": (
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    "cat \"$SOLUTION_DIR/helper.txt\" > step1_from_helper.txt\n"
                    "printf 'v1\\n' > shared.txt\n"
                    "printf 'only_step1\\n' > delete_in_step2.txt\n"
                    "cp DOCS/01-spec.md step1_seen_spec.txt\n"
                ),
                "solution_extra_files": {"helper.txt": "step1-secret-helper\n"},
            },
            {
                "name": "02-extension",
                "agent_timeout_sec": 240.0,
                "verifier_timeout_sec": 90.0,
                "min_reward": None,
                "workdir_files": {
                    "DOCS/02-spec.md": "step 2 spec\n",
                    "WORKSPACE_HANDOFF.md": "# Handoff step 2 (updated)\n",
                },
                "solve_script": (
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    "test -f step1_from_helper.txt\n"
                    "printf 'v2\\n' > shared.txt\n"
                    "rm -f delete_in_step2.txt\n"
                    "printf 'step2_done\\n' > step2_out.txt\n"
                    "cp DOCS/02-spec.md step2_seen_spec.txt\n"
                ),
            },
        ]

    (task_root / "environment").mkdir(parents=True, exist_ok=True)
    (task_root / "environment" / "Dockerfile").write_text(
        "FROM python:3.11-slim\nWORKDIR /app\n",
        encoding="utf-8",
    )

    toml_lines = [
        'schema_version = "1.4"',
        'multi_step_reward_strategy = "mean"',
        'artifacts = [{ source = "/app", destination = "workspace", exclude = [] }]',
        "",
        "[task]",
        f'name = "harbor/{task_root.name}"',
        'version = "1.0.0"',
        "",
        "[environment]",
        "cpus = 2",
        "memory_mb = 2048",
        'workdir = "/app"',
        f'network_mode = "{env_network_mode}"',
        "",
        "[agent]",
        "timeout_sec = 900.0",
    ]
    if agent_network_mode is not None:
        toml_lines.append(f'network_mode = "{agent_network_mode}"')

    toml_lines.extend(
        [
            "",
            "[verifier]",
            'environment_mode = "separate"',
            "timeout_sec = 300.0",
            "",
            "[verifier.environment]",
            "cpus = 2",
            "memory_mb = 2048",
            'workdir = "/app"',
        ]
    )
    if verifier_network_mode is not None:
        toml_lines.append(f'network_mode = "{verifier_network_mode}"')

    for sc in step_configs:
        step_name = sc["name"]
        toml_lines.extend(["", "[[steps]]", f'name = "{step_name}"'])
        if sc.get("min_reward") is not None:
            toml_lines.append(f"min_reward = {sc['min_reward']}")
        if sc.get("agent_timeout_sec") is not None:
            toml_lines.extend(["[steps.agent]", f"timeout_sec = {sc['agent_timeout_sec']}"])
        if sc.get("verifier_timeout_sec") is not None:
            toml_lines.extend(["[steps.verifier]", f"timeout_sec = {sc['verifier_timeout_sec']}"])

        step_dir = task_root / "steps" / step_name
        (step_dir / "solution").mkdir(parents=True, exist_ok=True)
        (step_dir / "tests").mkdir(parents=True, exist_ok=True)
        (step_dir / "workdir").mkdir(parents=True, exist_ok=True)

        (step_dir / "instruction.md").write_text(f"# Instruction for {step_name}\n", encoding="utf-8")
        (step_dir / "tests" / "Dockerfile").write_text(
            f"FROM python:3.11-slim\n# verifier for {step_name}\nWORKDIR /app\nCOPY . /tests\n",
            encoding="utf-8",
        )
        (step_dir / "tests" / "test.sh").write_text("#!/usr/bin/env bash\necho test\n", encoding="utf-8")

        solve_path = step_dir / "solution" / "solve.sh"
        solve_path.write_text(sc["solve_script"], encoding="utf-8")
        os.chmod(solve_path, 0o755)
        for rel, content in (sc.get("solution_extra_files") or {}).items():
            extra_path = step_dir / "solution" / rel
            extra_path.parent.mkdir(parents=True, exist_ok=True)
            extra_path.write_text(content, encoding="utf-8")

        for rel, content in (sc.get("workdir_files") or {}).items():
            wf = step_dir / "workdir" / rel
            wf.parent.mkdir(parents=True, exist_ok=True)
            wf.write_text(content, encoding="utf-8")

    (task_root / "task.toml").write_text("\n".join(toml_lines) + "\n", encoding="utf-8")
    return task_root


class FakeDockerHarness:
    """In-process Docker mock executing real tar/filesystem ops with zero Docker daemon calls."""

    def __init__(
        self,
        tmp_root: Path,
        *,
        seed_files: dict[str, str] | None = None,
        seed_git_dir: bool = True,
        verifier_grader: Callable[[str, Path, Path], tuple[int, bool]] | None = None,
        raise_on_step_verify: str | None = None,
    ) -> None:
        self.tmp_root = tmp_root / "_fake_docker"
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        self.seed_files = seed_files if seed_files is not None else {"seed.txt": "initial seed\n"}
        self.seed_git_dir = seed_git_dir
        self.verifier_grader = verifier_grader or self._default_grader
        self.raise_on_step_verify = raise_on_step_verify

        self.built_images: list[tuple[Path, str]] = []
        self.containers: list[FakeDockerHarness._FakeContainer] = []
        self.exec_records: list[dict[str, Any]] = []
        self.solution_tar_snapshots: list[dict[str, Any]] = []
        self.workspace_snapshots_at_solve: list[dict[str, Any]] = []
        self.verifier_runs: list[dict[str, Any]] = []

    @staticmethod
    def _default_grader(image: str, staged_app_dir: Path, verifier_logs_dir: Path) -> tuple[int, bool]:
        if "01-foundation" in image:
            ok = (
                (staged_app_dir / "seed.txt").is_file()
                and (staged_app_dir / "shared.txt").is_file()
                and (staged_app_dir / "shared.txt").read_text(encoding="utf-8").strip() == "v1"
                and (staged_app_dir / "delete_in_step2.txt").is_file()
                and (staged_app_dir / "step1_from_helper.txt").read_text(encoding="utf-8").strip()
                == "step1-secret-helper"
                and not (staged_app_dir / "DOCS" / "02-spec.md").exists()
                and not (staged_app_dir / ".git").exists()
            )
            reward = 1.0 if ok else 0.0
            (verifier_logs_dir / "reward.json").write_text(json.dumps({"reward": reward}), encoding="utf-8")
            (verifier_logs_dir / "step01-detail.json").write_text(
                json.dumps(
                    {
                        "step": "01",
                        "reward": reward,
                        "summary": {
                            "own_total": 5,
                            "own_failed": 0 if ok else 5,
                            "inherited_total": 0,
                            "inherited_failed": 0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            return (0 if ok else 1), False

        if "02-extension" in image:
            ok = (
                (staged_app_dir / "seed.txt").is_file()
                and (staged_app_dir / "shared.txt").read_text(encoding="utf-8").strip() == "v2"
                and not (staged_app_dir / "delete_in_step2.txt").exists()
                and (staged_app_dir / "step2_out.txt").is_file()
                and (staged_app_dir / "DOCS" / "02-spec.md").is_file()
                and not (staged_app_dir / ".git").exists()
            )
            reward = 1.0 if ok else 0.0
            (verifier_logs_dir / "reward.json").write_text(json.dumps({"reward": reward}), encoding="utf-8")
            (verifier_logs_dir / "step02-detail.json").write_text(
                json.dumps(
                    {
                        "step": "02",
                        "reward": reward,
                        "summary": {
                            "own_total": 4,
                            "own_failed": 0 if ok else 4,
                            "inherited_total": 5,
                            "inherited_failed": 0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            return (0 if ok else 1), False

        (verifier_logs_dir / "reward.json").write_text(json.dumps({"reward": 1.0}), encoding="utf-8")
        return 0, False

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        harness = self

        def fake_build_docker_image(
            dockerfile: Path,
            context_dir: Path,
            tag: str,
            *,
            rebuild: bool = False,
            timeout_sec: float = 1800.0,
            docker_bin: str = "docker",
        ) -> str:
            harness.built_images.append((dockerfile, tag))
            return tag

        def fake_inspect_image_runtime(
            image: str,
            workdir_fallback: str = "/app",
            *,
            docker_bin: str = "docker",
        ) -> ImageRuntimeInfo:
            return ImageRuntimeInfo(
                image=image,
                workdir=workdir_fallback,
                user_spec="",
                uid=0,
                gid=0,
                username="root",
            )

        def fake_prepare_anti_cheat_mounts(
            runtime_info: ImageRuntimeInfo,
            *,
            cache_dir: Path | None = None,
            docker_bin: str = "docker",
        ) -> tuple[Any, ...]:
            return ()

        def fake_extract_seed_workspace(
            image: str,
            workdir: str,
            dest_dir: Path,
            *,
            runtime_info: ImageRuntimeInfo | None = None,
            docker_bin: str = "docker",
        ) -> tuple[int, tuple[str, ...]]:
            dest_dir.mkdir(parents=True, exist_ok=True)
            count = 0
            for rel, content in harness.seed_files.items():
                p = dest_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                count += 1
            if harness.seed_git_dir:
                git_dir = dest_dir / ".git"
                git_dir.mkdir(exist_ok=True)
                (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
                count += 1
            return count, ()

        class _FakeContainer:
            def __init__(self, config: ContainerRunConfig, *, docker_bin: str = "docker") -> None:
                self.config = config
                self.docker_bin = docker_bin
                self.container_id: str | None = None
                self._running = False
                self.removed = False
                self.docker_run_args = build_docker_run_args(config, docker_bin=docker_bin)
                self.rootfs = harness.tmp_root / f"ctr_{len(harness.containers)}_{config.container_name}"
                self.rootfs.mkdir(parents=True, exist_ok=True)
                (self.rootfs / "logs" / "verifier").mkdir(parents=True, exist_ok=True)
                harness.containers.append(self)

            @property
            def name(self) -> str:
                return self.config.container_name

            @property
            def is_verifier(self) -> bool:
                return self.config.extra_labels.get("org.provenancefs.role") == "verifier"

            def start(self) -> str:
                self.container_id = f"fake-{self.config.container_name}"
                self._running = True
                return self.container_id

            def copy_to(self, tar_path: Path, container_dest: str = "/") -> None:
                assert container_dest == "/"
                with tarfile.open(tar_path, "r") as tf:
                    names = sorted(m.name for m in tf.getmembers())
                    if not self.is_verifier:
                        harness.solution_tar_snapshots.append(
                            {
                                "container": self.name,
                                "members": names,
                            }
                        )
                    tf.extractall(self.rootfs, filter="tar")

            def copy_from(self, container_src: str, host_dest_dir: Path) -> bool:
                host_dest_dir.mkdir(parents=True, exist_ok=True)
                rel = container_src.lstrip("/").removesuffix("/.")
                src_path = self.rootfs / rel
                if not src_path.exists():
                    return False
                if src_path.is_dir():
                    for item in src_path.iterdir():
                        dst = host_dest_dir / item.name
                        if item.is_dir():
                            shutil.copytree(item, dst, dirs_exist_ok=True)
                        else:
                            shutil.copy2(item, dst)
                else:
                    shutil.copy2(src_path, host_dest_dir / src_path.name)
                return True

            def exec(
                self,
                cmd: str | list[str] | tuple[str, ...],
                *,
                cwd: str | None = None,
                env: dict[str, str] | None = None,
                user: str | None = None,
                timeout_sec: float | None = None,
            ) -> ExecResult:
                harness.exec_records.append(
                    {
                        "container": self.name,
                        "is_verifier": self.is_verifier,
                        "image": self.config.image,
                        "cmd": list(cmd) if not isinstance(cmd, str) else cmd,
                        "cwd": cwd,
                        "user": user,
                        "timeout_sec": timeout_sec,
                    }
                )

                # Handle cleanup `rm -rf /solution` or `/tmp/harbor-solve-...`
                if isinstance(cmd, (list, tuple)) and len(cmd) == 3 and cmd[:2] == ["rm", "-rf"]:
                    target_rel = str(cmd[2]).lstrip("/")
                    shutil.rmtree(self.rootfs / target_rel, ignore_errors=True)
                    return ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1)

                # Handle verifier mkdir -p
                if isinstance(cmd, str) and cmd.startswith("mkdir -p "):
                    return ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1)

                # Handle verifier `/bin/bash /tests/test.sh`
                if self.is_verifier and list(cmd) == ["/bin/bash", "/tests/test.sh"]:
                    if harness.raise_on_step_verify and harness.raise_on_step_verify in self.config.image:
                        raise RuntimeError(f"simulated verifier crash on {self.config.image}")
                    staged_app = self.rootfs / self.config.workdir.lstrip("/")
                    logs_dir = self.rootfs / "logs" / "verifier"
                    logs_dir.mkdir(parents=True, exist_ok=True)
                    harness.verifier_runs.append(
                        {
                            "image": self.config.image,
                            "allow_internet": self.config.allow_internet,
                            "docker_run_args": list(self.docker_run_args),
                            "timeout_sec": timeout_sec,
                            "staged_files": sorted(
                                p.relative_to(staged_app).as_posix()
                                for p in staged_app.rglob("*")
                                if staged_app.exists() and p.is_file()
                            ),
                        }
                    )
                    rc, timed_out = harness.verifier_grader(self.config.image, staged_app, logs_dir)
                    return ExecResult(exit_code=rc, stdout="verifier ran\n", stderr="", duration_ms=12, timed_out=timed_out)

                # Handle agent solve execution `["/bin/bash", "<remote>/solve.sh"]`
                if isinstance(cmd, (list, tuple)) and len(cmd) == 2 and cmd[0] == "/bin/bash":
                    script_rel = str(cmd[1]).lstrip("/")
                    host_script = self.rootfs / script_rel
                    assert host_script.is_file(), f"expected staged solve script at {host_script}"
                    assert self.config.workspace_mount is not None
                    ws = self.config.workspace_mount

                    # Record exact live workspace view seen by step k before running solve.sh
                    visible_files = sorted(
                        p.relative_to(ws).as_posix()
                        for p in ws.rglob("*")
                        if p.is_file() and ".git" not in p.relative_to(ws).parts
                    )
                    harness.workspace_snapshots_at_solve.append(
                        {
                            "script": str(cmd[1]),
                            "timeout_sec": timeout_sec,
                            "visible_files": visible_files,
                            "solution_dir_exists": host_script.parent.is_dir(),
                        }
                    )

                    run_env = os.environ.copy()
                    run_env.update(self.config.env)
                    if env:
                        run_env.update(env)
                    run_env["SOLUTION_DIR"] = str(host_script.parent)
                    proc = subprocess.run(
                        ["/bin/bash", str(host_script)],
                        cwd=str(ws),
                        env=run_env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    return ExecResult(
                        exit_code=proc.returncode,
                        stdout=proc.stdout,
                        stderr=proc.stderr,
                        duration_ms=15,
                        timed_out=False,
                    )

                return ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1)

            def remove(self, *, force: bool = True) -> None:
                self._running = False
                self.removed = True

            def __enter__(self) -> _FakeContainer:
                self.start()
                return self

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                self.remove(force=True)

        self._FakeContainer = _FakeContainer  # type: ignore[attr-defined]
        monkeypatch.setattr(harbor_adapter_mod, "build_docker_image", fake_build_docker_image)
        monkeypatch.setattr(harbor_adapter_mod, "inspect_image_runtime", fake_inspect_image_runtime)
        monkeypatch.setattr(harbor_adapter_mod, "prepare_anti_cheat_mounts", fake_prepare_anti_cheat_mounts)
        monkeypatch.setattr(harbor_adapter_mod, "extract_seed_workspace", fake_extract_seed_workspace)
        monkeypatch.setattr(harbor_adapter_mod, "AgentContainer", _FakeContainer)


# ---------------------------------------------------------------------------
# MT-01, MT-05, MT-06 tests for cumulative multi-step Oracle
# ---------------------------------------------------------------------------


def test_multi_step_oracle_mt01_isolation_and_mt05_immutable_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _create_multi_step_task(tmp_path / "demo-chain")
    task_digest_before = compute_workspace_manifest_digest(task_dir)

    harness = FakeDockerHarness(tmp_path)
    harness.install(monkeypatch)

    adapter = HarborAdapter()
    spec = adapter.load_task(task_dir)
    out_dir = tmp_path / "oracle_out"

    res = adapter.run_multi_step_oracle(spec, output_dir=out_dir)

    assert isinstance(res, MultiStepOracleResult)
    assert res.task_slug == "demo-chain"
    assert res.reward_strategy == "mean"
    assert res.total_steps == 2
    assert res.completed_steps == 2
    assert res.full_chain_pass is True
    assert res.chain_mean_reward == pytest.approx(1.0)
    assert res.partial_mean_reward == pytest.approx(1.0)
    assert res.stopped_early is False
    assert res.stop_reason is None

    # External / fixture benchmark directory must NEVER be mutated.
    assert compute_workspace_manifest_digest(task_dir) == task_digest_before

    # MT-01: Step 1 saw ONLY Step 1 workdir + seed (zero future docs, zero instruction/tests/solution).
    assert len(harness.workspace_snapshots_at_solve) == 2
    step1_visible = set(harness.workspace_snapshots_at_solve[0]["visible_files"])
    assert "seed.txt" in step1_visible
    assert "DOCS/01-spec.md" in step1_visible
    assert "WORKSPACE_HANDOFF.md" in step1_visible
    assert ".gitkeep" not in step1_visible
    assert "DOCS/02-spec.md" not in step1_visible
    assert not any("instruction.md" in f or "solve.sh" in f or "test.sh" in f for f in step1_visible)
    assert harness.workspace_snapshots_at_solve[0]["timeout_sec"] == 120.0

    # MT-01: Step 2 overlaid Step 2 workdir while preserving Step 1 outputs.
    step2_visible = set(harness.workspace_snapshots_at_solve[1]["visible_files"])
    assert "step1_from_helper.txt" in step2_visible
    assert "DOCS/01-spec.md" in step2_visible
    assert "DOCS/02-spec.md" in step2_visible
    assert harness.workspace_snapshots_at_solve[1]["timeout_sec"] == 240.0

    # MT-01: Solution staging was strictly outside /app (in /solution), per-step only, and cleaned up afterward.
    assert len(harness.solution_tar_snapshots) == 2
    assert "solution/solve.sh" in harness.solution_tar_snapshots[0]["members"]
    assert "solution/helper.txt" in harness.solution_tar_snapshots[0]["members"]
    assert not any(m.startswith("app/") for m in harness.solution_tar_snapshots[0]["members"])
    assert "solution/solve.sh" in harness.solution_tar_snapshots[1]["members"]
    assert "solution/helper.txt" not in harness.solution_tar_snapshots[1]["members"]

    # Agent container had zero extra host bind mounts for solution/tests/steps, cleaned /solution, and was removed.
    agent_ctrs = [c for c in harness.containers if not c.is_verifier]
    assert len(agent_ctrs) == 1
    assert agent_ctrs[0].removed is True
    assert agent_ctrs[0].config.extra_mounts == ()
    assert not (agent_ctrs[0].rootfs / "solution").exists()
    assert not (res.live_workspace_dir / "solve.sh").exists()
    assert not (res.live_workspace_dir / "helper.txt").exists()

    # MT-05: Step 1 snapshot remained byte-identical even though Step 2 overwrote shared.txt & deleted delete_in_step2.txt.
    s1, s2 = res.steps
    assert isinstance(s1, StepOracleResult)
    assert s1.snapshot.snapshot_dir == out_dir / "steps" / "01-foundation" / "workspace"
    assert s2.snapshot.snapshot_dir == out_dir / "steps" / "02-extension" / "workspace"
    assert (s1.snapshot.snapshot_dir / "shared.txt").read_text(encoding="utf-8").strip() == "v1"
    assert (s1.snapshot.snapshot_dir / "delete_in_step2.txt").is_file()
    assert (s2.snapshot.snapshot_dir / "shared.txt").read_text(encoding="utf-8").strip() == "v2"
    assert not (s2.snapshot.snapshot_dir / "delete_in_step2.txt").exists()
    assert not (s1.snapshot.snapshot_dir / ".git").exists()
    assert not (s2.snapshot.snapshot_dir / ".git").exists()
    assert s1.snapshot.excluded_top_level_git is True
    assert s2.snapshot.excluded_top_level_git is True
    assert s1.manifest_digest == compute_workspace_manifest_digest(s1.snapshot.snapshot_dir)
    assert s2.manifest_digest == compute_workspace_manifest_digest(s2.snapshot.snapshot_dir)
    assert s1.manifest_digest != s2.manifest_digest

    # Isolated per-step verification used distinct verifier images, step timeouts, and parsed step<NN>-detail.json.
    assert len(harness.verifier_runs) == 2
    assert "01-foundation" in harness.verifier_runs[0]["image"]
    assert harness.verifier_runs[0]["timeout_sec"] == 60.0
    assert "02-extension" in harness.verifier_runs[1]["image"]
    assert harness.verifier_runs[1]["timeout_sec"] == 90.0
    assert s1.verification.reward_details["step_detail"]["own_total"] == 5
    assert s2.verification.reward_details["step_detail"]["inherited_total"] == 5

    # Per-step verification.json and chain-level oracle_report.json persisted cleanly.
    assert (out_dir / "steps" / "01-foundation" / "verifier" / "verification.json").is_file()
    assert (out_dir / "steps" / "02-extension" / "verifier" / "verification.json").is_file()
    assert res.report_path == out_dir / "oracle_report.json"
    assert res.report_path.is_file()
    report_data = json.loads(res.report_path.read_text(encoding="utf-8"))
    assert report_data == res.to_dict()
    assert report_data["full_chain_pass"] is True
    assert report_data["chain_mean_reward"] == pytest.approx(1.0)


def test_multi_step_oracle_mt06_failure_continues_when_min_reward_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MT-06: Step 1 fails (solve non-zero + reward=0.0, min_reward=None) -> MUST continue to Step 2."""
    step_configs = [
        {
            "name": "01-failing",
            "min_reward": None,
            "workdir_files": {"DOCS/01.md": "s1\n"},
            "solve_script": "#!/usr/bin/env bash\necho 'step1 broke' >&2\nexit 1\n",
        },
        {
            "name": "02-passing",
            "min_reward": None,
            "workdir_files": {"DOCS/02.md": "s2\n"},
            "solve_script": "#!/usr/bin/env bash\nprintf 'ok\\n' > step2_ok.txt\n",
        },
    ]
    task_dir = _create_multi_step_task(tmp_path / "mt06-continue", step_configs=step_configs)

    def grader(image: str, staged_app: Path, logs_dir: Path) -> tuple[int, bool]:
        if "01-failing" in image:
            (logs_dir / "reward.json").write_text('{"reward": 0.0}', encoding="utf-8")
            return 1, False
        ok = (staged_app / "step2_ok.txt").is_file()
        (logs_dir / "reward.json").write_text(json.dumps({"reward": 1.0 if ok else 0.0}), encoding="utf-8")
        return (0 if ok else 1), False

    harness = FakeDockerHarness(tmp_path, verifier_grader=grader)
    harness.install(monkeypatch)

    adapter = HarborAdapter()
    spec = adapter.load_task(task_dir)
    res = adapter.run_multi_step_oracle(spec, output_dir=tmp_path / "out_mt06")

    assert res.total_steps == 2
    assert res.completed_steps == 2
    assert res.stopped_early is False
    assert res.steps[0].solve_result.exit_code == 1
    assert res.steps[0].verification.reward == 0.0
    assert res.steps[0].passed is False
    assert res.steps[1].solve_result.exit_code == 0
    assert res.steps[1].verification.reward == 1.0
    assert res.steps[1].passed is True
    assert res.full_chain_pass is False
    assert res.chain_mean_reward == pytest.approx(0.5)
    assert res.partial_mean_reward == pytest.approx(0.5)


def test_multi_step_oracle_min_reward_early_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When step.min_reward is set and violated, chain stops early with full_chain_pass=False."""
    step_configs = [
        {
            "name": "01-gated",
            "min_reward": 1.0,
            "workdir_files": {"DOCS/01.md": "s1\n"},
            "solve_script": "#!/usr/bin/env bash\nprintf 'partial\\n' > out1.txt\n",
        },
        {
            "name": "02-never-reached",
            "min_reward": None,
            "workdir_files": {"DOCS/02.md": "s2\n"},
            "solve_script": "#!/usr/bin/env bash\nprintf 'should_not_run\\n' > out2.txt\n",
        },
    ]
    task_dir = _create_multi_step_task(tmp_path / "mt06-gated", step_configs=step_configs)

    def grader(image: str, staged_app: Path, logs_dir: Path) -> tuple[int, bool]:
        (logs_dir / "reward.json").write_text('{"reward": 0.25}', encoding="utf-8")
        return 1, False

    harness = FakeDockerHarness(tmp_path, verifier_grader=grader)
    harness.install(monkeypatch)

    adapter = HarborAdapter()
    spec = adapter.load_task(task_dir)
    res = adapter.run_multi_step_oracle(spec, output_dir=tmp_path / "out_gated")

    assert res.total_steps == 2
    assert res.completed_steps == 1
    assert len(res.steps) == 1
    assert res.steps[0].stopped_after_step is True
    assert res.steps[0].min_reward == 1.0
    assert res.stopped_early is True
    assert res.stop_reason is not None and "min_reward" in res.stop_reason
    assert res.full_chain_pass is False
    assert res.chain_mean_reward is None
    assert res.partial_mean_reward == pytest.approx(0.25)
    assert not (res.live_workspace_dir / "DOCS" / "02.md").exists()


def test_multi_step_oracle_max_steps_partial_and_container_cleanup_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _create_multi_step_task(tmp_path / "partial-chain")
    harness = FakeDockerHarness(tmp_path)
    harness.install(monkeypatch)

    adapter = HarborAdapter()
    spec = adapter.load_task(task_dir)

    # 1. max_steps=1 produces partial run with full_chain_pass=None, chain_mean_reward=None.
    partial = adapter.run_multi_step_oracle(spec, output_dir=tmp_path / "out_partial", max_steps=1)
    assert partial.total_steps == 2
    assert partial.completed_steps == 1
    assert partial.stopped_early is True
    assert partial.full_chain_pass is None
    assert partial.chain_mean_reward is None
    assert partial.partial_mean_reward == pytest.approx(1.0)

    # 2. Exception mid-run still removes the agent container in finally.
    crash_harness = FakeDockerHarness(tmp_path / "crash", raise_on_step_verify="02-extension")
    crash_harness.install(monkeypatch)
    with pytest.raises(RuntimeError, match="simulated verifier crash"):
        adapter.run_multi_step_oracle(spec, output_dir=tmp_path / "out_crash")

    agent_ctrs = [c for c in crash_harness.containers if not c.is_verifier]
    assert len(agent_ctrs) == 1
    assert agent_ctrs[0].removed is True
    assert not (agent_ctrs[0].rootfs / "solution").exists()

    # 3. Single-step run_oracle() raises a clear ValueError when called on a multi-step task.
    with pytest.raises(ValueError, match="run_multi_step_oracle"):
        adapter.run_oracle(spec)


# ---------------------------------------------------------------------------
# GAP-4.1-05: Network policy passthrough & transparency tests
# ---------------------------------------------------------------------------


def test_network_policy_default_none_task_and_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Task with mixed declared network modes: agent="no-network", verifier="public"
    mixed_task = _create_multi_step_task(
        tmp_path / "mixed-net",
        env_network_mode="public",
        agent_network_mode="no-network",
        verifier_network_mode="public",
    )
    public_task = _create_multi_step_task(
        tmp_path / "public-net",
        env_network_mode="public",
        agent_network_mode=None,
        verifier_network_mode="public",
    )
    allowlist_task = _create_multi_step_task(
        tmp_path / "allowlist-net",
        env_network_mode="allowlist",
        agent_network_mode="allowlist",
        verifier_network_mode="no-network",
    )

    adapter = HarborAdapter()

    # 1. Default policy "task" honors task.toml ("public" -> True for both agent and verifier).
    h_default = FakeDockerHarness(tmp_path / "h_default")
    h_default.install(monkeypatch)
    res_default = adapter.run_multi_step_oracle(adapter.load_task(public_task), output_dir=tmp_path / "out_default")
    assert res_default.network_policy == "task"
    assert res_default.agent_network_mode == "public"
    assert res_default.verifier_network_mode == "public"
    assert res_default.agent_allow_internet is True
    assert res_default.verifier_allow_internet is True
    for ctr in h_default.containers:
        assert ctr.config.allow_internet is True
        assert "--network=none" not in ctr.docker_run_args
    assert all(s.verification.allow_internet is True for s in res_default.steps)
    assert all(s.verification.network_policy == "task" for s in res_default.steps)

    # 1b. Explicit policy "none" keeps BOTH agent and verifier offline (--network=none) even on "public" tasks.
    h_none = FakeDockerHarness(tmp_path / "h_none")
    h_none.install(monkeypatch)
    res_none = adapter.run_multi_step_oracle(
        adapter.load_task(public_task),
        output_dir=tmp_path / "out_none",
        network_policy="none",
    )
    assert res_none.network_policy == "none"
    assert res_none.agent_network_mode == "public"
    assert res_none.verifier_network_mode == "public"
    assert res_none.agent_allow_internet is False
    assert res_none.verifier_allow_internet is False
    for ctr in h_none.containers:
        assert ctr.config.allow_internet is False
        assert "--network=none" in ctr.docker_run_args
    assert all(s.verification.allow_internet is False for s in res_none.steps)
    assert all(s.verification.network_policy == "none" for s in res_none.steps)

    # 2. network_policy="task" on mixed task: agent="no-network" -> False, verifier="public" -> True.
    h_mixed = FakeDockerHarness(tmp_path / "h_mixed")
    h_mixed.install(monkeypatch)
    res_mixed = adapter.run_multi_step_oracle(
        adapter.load_task(mixed_task),
        output_dir=tmp_path / "out_mixed",
        network_policy="task",
    )
    assert res_mixed.agent_network_mode == "no-network"
    assert res_mixed.verifier_network_mode == "public"
    assert res_mixed.agent_allow_internet is False
    assert res_mixed.verifier_allow_internet is True
    agent_ctr = next(c for c in h_mixed.containers if not c.is_verifier)
    ver_ctrs = [c for c in h_mixed.containers if c.is_verifier]
    assert "--network=none" in agent_ctr.docker_run_args
    assert all("--network=none" not in vc.docker_run_args for vc in ver_ctrs)

    # 3. network_policy="task" on allowlist task: agent="allowlist" -> False (host-side LLM), verifier="no-network" -> False.
    h_allow = FakeDockerHarness(tmp_path / "h_allow")
    h_allow.install(monkeypatch)
    res_allow = adapter.run_multi_step_oracle(
        adapter.load_task(allowlist_task),
        output_dir=tmp_path / "out_allow",
        network_policy="task",
    )
    assert res_allow.agent_network_mode == "allowlist"
    assert res_allow.verifier_network_mode == "no-network"
    assert res_allow.agent_allow_internet is False
    assert res_allow.verifier_allow_internet is False
    assert all("--network=none" in c.docker_run_args for c in h_allow.containers)

    # 4. Explicit allow_internet=True overrides network_policy="none"; per-role overrides beat allow_internet.
    h_override = FakeDockerHarness(tmp_path / "h_override")
    h_override.install(monkeypatch)
    res_override = adapter.run_multi_step_oracle(
        adapter.load_task(mixed_task),
        output_dir=tmp_path / "out_override",
        network_policy="none",
        allow_internet=True,
    )
    assert res_override.agent_allow_internet is True
    assert res_override.verifier_allow_internet is True
    assert all("--network=none" not in c.docker_run_args for c in h_override.containers)

    h_split = FakeDockerHarness(tmp_path / "h_split")
    h_split.install(monkeypatch)
    res_split = adapter.run_multi_step_oracle(
        adapter.load_task(public_task),
        output_dir=tmp_path / "out_split",
        network_policy="task",
        allow_internet=True,
        agent_allow_internet=True,
        verifier_allow_internet=False,
    )
    assert res_split.agent_allow_internet is True
    assert res_split.verifier_allow_internet is False
    split_agent = next(c for c in h_split.containers if not c.is_verifier)
    split_vers = [c for c in h_split.containers if c.is_verifier]
    assert "--network=none" not in split_agent.docker_run_args
    assert all("--network=none" in vc.docker_run_args for vc in split_vers)


# ---------------------------------------------------------------------------
# CLI smoke tests (`inspect`, `oracle`, `verify`) & public exports
# ---------------------------------------------------------------------------


def test_cli_inspect_oracle_and_verify_multi_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task_dir = _create_multi_step_task(
        tmp_path / "cli-chain",
        env_network_mode="public",
        agent_network_mode="no-network",
        verifier_network_mode="public",
    )

    # 1. `inspect` includes network modes + multi-step details (steps, workdir_dir, timeouts).
    rc = harbor_cli_main(["inspect", str(task_dir)])
    assert rc == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["agent_network_mode"] == "no-network"
    assert inspected["verifier_network_mode"] == "public"
    assert inspected["multi_step"]["reward_strategy"] == "mean"
    assert len(inspected["multi_step"]["steps"]) == 2
    assert inspected["multi_step"]["steps"][0]["workdir_dir"].endswith("01-foundation/workdir")
    assert inspected["multi_step"]["steps"][0]["agent_timeout_sec"] == 120.0
    assert inspected["multi_step"]["steps"][0]["verifier_timeout_sec"] == 60.0

    # 2. `oracle` dispatches to multi-step runner with --output-dir, --network-policy, --max-steps, --report-json.
    harness = FakeDockerHarness(tmp_path / "cli_oracle")
    harness.install(monkeypatch)
    out_dir = tmp_path / "cli_oracle_out"
    extra_report = tmp_path / "extra_report.json"

    rc = harbor_cli_main(
        [
            "oracle",
            str(task_dir),
            "--output-dir",
            str(out_dir),
            "--network-policy",
            "task",
            "--report-json",
            str(extra_report),
        ]
    )
    assert rc == 0
    oracle_payload = json.loads(capsys.readouterr().out)
    assert oracle_payload["full_chain_pass"] is True
    assert oracle_payload["agent_allow_internet"] is False
    assert oracle_payload["verifier_allow_internet"] is True
    assert (out_dir / "oracle_report.json").is_file()
    assert extra_report.is_file()

    # 2b. `oracle --max-steps 1 --allow-internet` succeeds with exit 0 on passing step 1 and overrides internet.
    h_max = FakeDockerHarness(tmp_path / "cli_oracle_max")
    h_max.install(monkeypatch)
    rc_max = harbor_cli_main(
        [
            "oracle",
            str(task_dir),
            "--output-dir",
            str(tmp_path / "cli_oracle_max_out"),
            "--max-steps",
            "1",
            "--allow-internet",
        ]
    )
    assert rc_max == 0
    max_payload = json.loads(capsys.readouterr().out)
    assert max_payload["completed_steps"] == 1
    assert max_payload["full_chain_pass"] is None
    assert max_payload["agent_allow_internet"] is True
    assert max_payload["verifier_allow_internet"] is True

    # 2c. Independent CLI role flags `--agent-allow-internet --no-verifier-allow-internet` work on `oracle`.
    h_roles = FakeDockerHarness(tmp_path / "cli_oracle_roles")
    h_roles.install(monkeypatch)
    rc_roles = harbor_cli_main(
        [
            "oracle",
            str(task_dir),
            "--output-dir",
            str(tmp_path / "cli_oracle_roles_out"),
            "--max-steps",
            "1",
            "--agent-allow-internet",
            "--no-verifier-allow-internet",
        ]
    )
    assert rc_roles == 0
    roles_payload = json.loads(capsys.readouterr().out)
    assert roles_payload["agent_allow_internet"] is True
    assert roles_payload["verifier_allow_internet"] is False
    assert roles_payload["steps"][0]["verification"]["allow_internet"] is False

    # 3. `verify` defaults to network_policy="task" (honors verifier_network_mode="public").
    h_ver = FakeDockerHarness(tmp_path / "cli_verify")
    h_ver.install(monkeypatch)
    step1_snap = out_dir / "steps" / "01-foundation" / "workspace"
    rc_ver = harbor_cli_main(
        [
            "verify",
            str(task_dir),
            str(step1_snap),
            "--step-name",
            "01-foundation",
            "--log-dir",
            str(tmp_path / "cli_verify_logs"),
        ]
    )
    assert rc_ver == 0
    ver_payload = json.loads(capsys.readouterr().out)
    assert ver_payload["verified"] is True
    assert ver_payload["reward"] == 1.0
    assert ver_payload["allow_internet"] is True
    assert ver_payload["network_policy"] == "task"
    assert h_ver.verifier_runs[0]["allow_internet"] is True
    assert "01-foundation" in h_ver.verifier_runs[0]["image"]

    # `verify --network-policy none` and `verify --no-allow-internet` both force offline (--network=none).
    h_ver_off = FakeDockerHarness(tmp_path / "cli_verify_off")
    h_ver_off.install(monkeypatch)
    rc_ver_off = harbor_cli_main(
        [
            "verify",
            str(task_dir),
            str(step1_snap),
            "--step-name",
            "01-foundation",
            "--network-policy",
            "none",
            "--log-dir",
            str(tmp_path / "cli_verify_logs_off"),
        ]
    )
    assert rc_ver_off == 0
    ver_off_payload = json.loads(capsys.readouterr().out)
    assert ver_off_payload["allow_internet"] is False
    assert ver_off_payload["network_policy"] == "none"
    assert h_ver_off.verifier_runs[0]["allow_internet"] is False
    assert "--network=none" in h_ver_off.verifier_runs[0]["docker_run_args"]

    h_ver_no = FakeDockerHarness(tmp_path / "cli_verify_no")
    h_ver_no.install(monkeypatch)
    rc_ver_no = harbor_cli_main(
        [
            "verify",
            str(task_dir),
            str(step1_snap),
            "--step-name",
            "01-foundation",
            "--no-allow-internet",
            "--log-dir",
            str(tmp_path / "cli_verify_logs_no"),
        ]
    )
    assert rc_ver_no == 0
    ver_no_payload = json.loads(capsys.readouterr().out)
    assert ver_no_payload["allow_internet"] is False
    assert ver_no_payload["network_policy"] == "task"
    assert h_ver_no.verifier_runs[0]["allow_internet"] is False
    assert "--network=none" in h_ver_no.verifier_runs[0]["docker_run_args"]


@pytest.mark.skipif(not MSS_TASKS_ROOT.is_dir(), reason="Multi-step-SWE repo not present")
def test_cli_inspect_real_21_py_packaging_to_lockfiles_readonly(capsys: pytest.CaptureFixture[str]) -> None:
    task_dir = MSS_TASKS_ROOT / "21-py-packaging-to-lockfiles"
    rc = harbor_cli_main(["inspect", str(task_dir)])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["slug"] == "21-py-packaging-to-lockfiles"
    assert data["schema_version"] == "1.4"
    assert data["agent_network_mode"] == "public"
    assert data["verifier_network_mode"] == "public"
    assert data["multi_step"]["reward_strategy"] == "mean"
    assert len(data["multi_step"]["steps"]) == 6
    assert data["multi_step"]["steps"][0]["name"] == "01-pep517-build"
    assert data["multi_step"]["steps"][0]["agent_timeout_sec"] == 7200.0
    assert data["multi_step"]["steps"][0]["verifier_timeout_sec"] == 3600.0
    assert data["multi_step"]["steps"][0]["workdir_dir"] is not None


def test_cli_oracle_failure_exit_code_and_single_step_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Multi-step CLI `oracle` returns exit code 1 when full_chain_pass is False.
    failing_chain = _create_multi_step_task(
        tmp_path / "cli-fail-chain",
        step_configs=[
            {
                "name": "01-fail",
                "solve_script": "#!/usr/bin/env bash\nexit 1\n",
            },
            {
                "name": "02-ok",
                "solve_script": "#!/usr/bin/env bash\nprintf 'ok\\n' > ok.txt\n",
            },
        ],
    )

    def fail_step1_grader(image: str, staged_app: Path, logs_dir: Path) -> tuple[int, bool]:
        reward = 0.0 if "01-fail" in image else 1.0
        (logs_dir / "reward.json").write_text(json.dumps({"reward": reward}), encoding="utf-8")
        return (1 if reward == 0.0 else 0), False

    h_fail = FakeDockerHarness(tmp_path / "h_cli_fail", verifier_grader=fail_step1_grader)
    h_fail.install(monkeypatch)
    rc_fail = harbor_cli_main(["oracle", str(failing_chain), "--output-dir", str(tmp_path / "cli_fail_out")])
    assert rc_fail == 1
    fail_payload = json.loads(capsys.readouterr().out)
    assert fail_payload["completed_steps"] == 2
    assert fail_payload["full_chain_pass"] is False
    assert fail_payload["chain_mean_reward"] == pytest.approx(0.5)

    # 2. Single-step task `run_oracle` & CLI `oracle` stay 100% backward compatible with network_policy.
    single_dir = tmp_path / "single-task"
    (single_dir / "environment").mkdir(parents=True)
    (single_dir / "tests").mkdir(parents=True)
    (single_dir / "solution").mkdir(parents=True)
    (single_dir / "environment" / "Dockerfile").write_text("FROM alpine:3.20\nWORKDIR /app\n", encoding="utf-8")
    (single_dir / "tests" / "Dockerfile").write_text("FROM alpine:3.20\nCOPY . /tests\n", encoding="utf-8")
    (single_dir / "task.toml").write_text(
        'schema_version = "1.0"\n'
        'artifacts = ["/app/answer.txt"]\n'
        "[environment]\n"
        'network_mode = "public"\n',
        encoding="utf-8",
    )
    solve_sh = single_dir / "solution" / "solve.sh"
    solve_sh.write_text("#!/usr/bin/env bash\nprintf '42\\n' > answer.txt\n", encoding="utf-8")
    os.chmod(solve_sh, 0o755)

    def single_grader(image: str, staged_app: Path, logs_dir: Path) -> tuple[int, bool]:
        ok = (staged_app / "answer.txt").is_file() and (staged_app / "answer.txt").read_text(encoding="utf-8").strip() == "42"
        (logs_dir / "reward.json").write_text(json.dumps({"reward": 1.0 if ok else 0.0}), encoding="utf-8")
        return (0 if ok else 1), False

    h_single = FakeDockerHarness(tmp_path / "h_single", verifier_grader=single_grader)
    h_single.install(monkeypatch)
    # Single-step run_oracle mounts `/solution` via extra_mounts instead of copy_to; copy solve.sh into fake rootfs.
    orig_start = h_single._FakeContainer.start

    def start_with_mounts(self: Any) -> str:
        cid = orig_start(self)
        for m in self.config.extra_mounts:
            if not m.is_volume and Path(m.source).is_dir():
                dst = self.rootfs / m.target.lstrip("/")
                shutil.copytree(Path(m.source), dst, dirs_exist_ok=True)
        return cid

    monkeypatch.setattr(h_single._FakeContainer, "start", start_with_mounts)

    rc_single = harbor_cli_main(
        [
            "oracle",
            str(single_dir),
            "--work-dir",
            str(tmp_path / "single_out"),
            "--no-verifier-allow-internet",
        ]
    )
    assert rc_single == 0
    single_payload = json.loads(capsys.readouterr().out)
    assert single_payload["task_slug"] == "single-task"
    assert single_payload["verification"]["reward"] == 1.0
    assert single_payload["verification"]["allow_internet"] is False
    assert single_payload["verification"]["network_policy"] == "task"
    assert single_payload["agent_network_mode"] == "public"
    assert single_payload["agent_allow_internet"] is True
    assert single_payload["verifier_allow_internet"] is False
    assert single_payload["network"] == {
        "policy": "task",
        "agent_network_mode": "public",
        "verifier_network_mode": "public",
        "agent_allow_internet": True,
        "verifier_allow_internet": False,
    }


def test_single_step_tb4_omitted_and_verifier_offline_oracle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TB4 tasks omit [environment].allow_internet (-> True) and may set [verifier.environment].allow_internet=false."""

    def _make_tb4_task(root: Path, *, ver_allow_internet: bool | None) -> Path:
        (root / "environment").mkdir(parents=True)
        (root / "tests").mkdir(parents=True)
        (root / "solution").mkdir(parents=True)
        (root / "environment" / "Dockerfile").write_text("FROM alpine:3.20\nWORKDIR /app\n", encoding="utf-8")
        (root / "tests" / "Dockerfile").write_text("FROM alpine:3.20\nCOPY . /tests\n", encoding="utf-8")
        toml_lines = [
            'schema_version = "1.2"',
            'artifacts = ["/app/out.txt"]',
            "[verifier]",
            'environment_mode = "separate"',
            "timeout_sec = 300.0",
            "[agent]",
            "timeout_sec = 600.0",
            "[environment]",
            "cpus = 2",
            "memory_mb = 2048",
        ]
        if ver_allow_internet is not None:
            toml_lines.extend(
                [
                    "[verifier.environment]",
                    f"allow_internet = {'true' if ver_allow_internet else 'false'}",
                ]
            )
        (root / "task.toml").write_text("\n".join(toml_lines) + "\n", encoding="utf-8")
        solve_sh = root / "solution" / "solve.sh"
        solve_sh.write_text("#!/usr/bin/env bash\nprintf 'ok\\n' > out.txt\n", encoding="utf-8")
        os.chmod(solve_sh, 0o755)
        return root

    def _install_with_mounts(h: FakeDockerHarness) -> None:
        h.install(monkeypatch)
        orig_start = h._FakeContainer.start

        def start_with_mounts(self: Any) -> str:
            cid = orig_start(self)
            for m in self.config.extra_mounts:
                if not m.is_volume and Path(m.source).is_dir():
                    dst = self.rootfs / m.target.lstrip("/")
                    shutil.copytree(Path(m.source), dst, dirs_exist_ok=True)
            return cid

        monkeypatch.setattr(h._FakeContainer, "start", start_with_mounts)

    def _ok_grader(image: str, staged_app: Path, logs_dir: Path) -> tuple[int, bool]:
        ok = (staged_app / "out.txt").is_file()
        (logs_dir / "reward.json").write_text(json.dumps({"reward": 1.0 if ok else 0.0}), encoding="utf-8")
        return (0 if ok else 1), False

    adapter = HarborAdapter()

    # 1. satb-audio-transcription pattern (all network fields omitted): default task policy -> agent=True, verifier=True
    satb_dir = _make_tb4_task(tmp_path / "satb-like", ver_allow_internet=None)
    h1 = FakeDockerHarness(tmp_path / "h_satb", verifier_grader=_ok_grader)
    _install_with_mounts(h1)
    res1 = adapter.run_oracle(adapter.load_task(satb_dir), work_dir=tmp_path / "out_satb")
    assert res1.network_policy == "task"
    assert res1.agent_allow_internet is True
    assert res1.verifier_allow_internet is True
    assert res1.verification.allow_internet is True
    assert res1.verification.network_policy == "task"
    assert all("--network=none" not in c.docker_run_args for c in h1.containers)

    # 2. lake-temp-glm / batched-eval-parity pattern ([verifier.environment].allow_internet=false): agent=True, verifier=False
    lake_dir = _make_tb4_task(tmp_path / "lake-like", ver_allow_internet=False)
    h2 = FakeDockerHarness(tmp_path / "h_lake", verifier_grader=_ok_grader)
    _install_with_mounts(h2)
    res2 = adapter.run_oracle(adapter.load_task(lake_dir), work_dir=tmp_path / "out_lake")
    assert res2.network_policy == "task"
    assert res2.agent_allow_internet is True
    assert res2.verifier_allow_internet is False
    assert res2.verification.allow_internet is False
    agent_c = next(c for c in h2.containers if not c.is_verifier)
    ver_c = next(c for c in h2.containers if c.is_verifier)
    assert "--network=none" not in agent_c.docker_run_args
    assert "--network=none" in ver_c.docker_run_args


def test_duck_typed_simplenamespace_spec_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing acceptance/contract tests pass lightweight SimpleNamespace specs into HarborAdapter."""
    harness = FakeDockerHarness(tmp_path / "duck")
    harness.install(monkeypatch)

    ws = tmp_path / "duck_ws"
    ws.mkdir()
    (ws / "out.txt").write_text("hello\n", encoding="utf-8")

    duck_spec = SimpleNamespace(
        slug="duck-task",
        workdir="/app",
        artifacts=(),
        multi_step=None,
        environment=SimpleNamespace(cpus=2.0, memory_mb=2048, env={"FOO": "bar"}, network_mode="public"),
        verifier=SimpleNamespace(timeout_sec=30.0, env={}, environment=None),
        effective_verifier_environment=SimpleNamespace(cpus=1.0, memory_mb=1024),
    )

    adapter = HarborAdapter()

    # 1. Default policy "task" honors duck_spec.environment.network_mode == "public"
    cfg_default = adapter.build_agent_container_config(duck_spec, ws, image="img:1")  # type: ignore[arg-type]
    assert cfg_default.allow_internet is True

    # 2. Explicit network_policy="none" keeps it offline even when network_mode == "public"
    cfg_none = adapter.build_agent_container_config(
        duck_spec,
        ws,
        image="img:1",
        network_policy="none",
    )  # type: ignore[arg-type]
    assert cfg_none.allow_internet is False

    # 3. start_agent_container + verify_workspace work without AttributeError
    with adapter.start_agent_container(
        duck_spec,  # type: ignore[arg-type]
        ws,
        image="img:1",
        protect_anti_cheat=False,
        allow_internet=False,
    ) as ctr:
        assert ctr.config.allow_internet is False

    ver_res = adapter.verify_workspace(
        duck_spec,  # type: ignore[arg-type]
        ws,
        log_dir=tmp_path / "duck_vlogs",
        verifier_image="ver:1",
        network_policy="public",
    )
    assert ver_res.verified is True
    assert ver_res.allow_internet is True
    assert ver_res.network_policy == "public"
    assert harness.verifier_runs[-1]["allow_internet"] is True


def test_public_exports_present() -> None:
    assert DEFAULT_NETWORK_POLICY == "task"
    assert "none" in VALID_NETWORK_POLICIES
    assert "task" in VALID_NETWORK_POLICIES
    assert "public" in VALID_NETWORK_POLICIES
    assert "no-network" in VALID_NETWORK_MODES
    assert callable(load_task_spec)
    assert callable(overlay_step_workdir)
    assert callable(snapshot_workspace_clean)
    assert callable(parse_step_detail)
    assert callable(resolve_spec_allow_internet)
    assert callable(resolve_spec_network_mode)
    assert StepWorkdirOverlayResult is not None
    assert WorkspaceSnapshotResult is not None
