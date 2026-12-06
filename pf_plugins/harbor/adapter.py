"""Self-contained HarborAdapter: agent containers, separate verifier engine, and Oracle runner."""

from __future__ import annotations

import os
import shlex
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from pf_plugins.harbor.artifacts import build_artifacts_tar, extract_artifacts
from pf_plugins.harbor.docker import (
    DEFAULT_CACHE_DIR,
    AgentContainer,
    ContainerRunConfig,
    ExecResult,
    ImageRuntimeInfo,
    MountSpec,
    agent_image_tag,
    build_docker_image,
    extract_seed_workspace,
    generate_container_name,
    inspect_image_runtime,
    prepare_anti_cheat_mounts,
    verifier_image_tag,
)
from pf_plugins.harbor.results import VerificationResult, parse_verifier_logs
from pf_plugins.harbor.spec import HarborTaskSpec, load_task_spec
from pf_runner.contracts import Arm


@dataclass(frozen=True, slots=True)
class SeedWorkspaceInfo:
    """Summary returned after extracting a task's seed workspace from its agent image."""

    dest_dir: Path
    image: str
    workdir: str
    runtime_info: ImageRuntimeInfo
    extracted_entries: int
    skipped_protected_relpaths: tuple[str, ...]
    anti_cheat_mounts: tuple[MountSpec, ...]


@dataclass(frozen=True, slots=True)
class OracleRunResult:
    """End-to-end result of running `solution/solve.sh` + clean separate verifier."""

    task_slug: str
    agent_image: str
    verifier_image: str
    solve_result: ExecResult
    verification: VerificationResult
    trunk_dir: Path
    log_dir: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_slug": self.task_slug,
            "agent_image": self.agent_image,
            "verifier_image": self.verifier_image,
            "solve": {
                "exit_code": self.solve_result.exit_code,
                "timed_out": self.solve_result.timed_out,
                "duration_ms": self.solve_result.duration_ms,
                "stdout_tail": self.solve_result.stdout[-2000:],
                "stderr_tail": self.solve_result.stderr[-2000:],
            },
            "verification": self.verification.to_dict(),
            "outcome_metrics": self.verification.to_outcome_metrics().to_dict(),
            "trunk_dir": str(self.trunk_dir),
            "log_dir": str(self.log_dir),
        }


class HarborAdapter:
    """Self-contained Harbor benchmark adapter with zero external `harbor` CLI dependency."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        docker_bin: str = "docker",
    ) -> None:
        self.cache_dir = (cache_dir or DEFAULT_CACHE_DIR).resolve()
        self.docker_bin = docker_bin
        self._runtime_cache: dict[tuple[str, str], ImageRuntimeInfo] = {}

    def load_task(self, task_dir: Path | str) -> HarborTaskSpec:
        """Parse `task.toml`, Dockerfiles, instructions, and Multi-step-SWE steps."""
        return load_task_spec(task_dir)

    def ensure_agent_image(self, spec: HarborTaskSpec, *, rebuild: bool = False) -> str:
        """Build or reuse the cached agent Docker image for `spec`."""
        tag = agent_image_tag(spec)
        return build_docker_image(
            spec.agent_dockerfile,
            spec.agent_dockerfile.parent,
            tag,
            rebuild=rebuild,
            timeout_sec=spec.environment.build_timeout_sec,
            docker_bin=self.docker_bin,
        )

    def ensure_verifier_image(
        self,
        spec: HarborTaskSpec,
        *,
        step_name: str | None = None,
        rebuild: bool = False,
    ) -> str:
        """Build or reuse the cached separate verifier Docker image for `spec` (or a step)."""
        tag = verifier_image_tag(spec, step_name=step_name)
        if step_name is not None:
            assert spec.multi_step is not None
            step = spec.multi_step.get_step(step_name)
            assert step.tests_dockerfile is not None
            dockerfile = step.tests_dockerfile
        else:
            if spec.verifier_dockerfile is None:
                raise FileNotFoundError(f"task {spec.slug!r} has no tests/Dockerfile for separate verifier")
            dockerfile = spec.verifier_dockerfile

        ver_env = spec.effective_verifier_environment
        return build_docker_image(
            dockerfile,
            dockerfile.parent,
            tag,
            rebuild=rebuild,
            timeout_sec=ver_env.build_timeout_sec,
            docker_bin=self.docker_bin,
        )

    def inspect_agent_runtime(self, image: str, workdir: str = "/app", *, refresh: bool = False) -> ImageRuntimeInfo:
        """Inspect and cache image runtime identity (native USER + anti-cheat paths)."""
        key = (image, workdir)
        if not refresh and key in self._runtime_cache:
            return self._runtime_cache[key]
        info = inspect_image_runtime(image, workdir_fallback=workdir, docker_bin=self.docker_bin)
        self._runtime_cache[key] = info
        return info

    def prepare_anti_cheat_mounts(self, runtime_info: ImageRuntimeInfo) -> tuple[MountSpec, ...]:
        """Prepare read-only overlay volumes/bind mounts for detected anti-cheat paths."""
        return prepare_anti_cheat_mounts(
            runtime_info,
            cache_dir=self.cache_dir,
            docker_bin=self.docker_bin,
        )

    def extract_seed_workspace(
        self,
        spec: HarborTaskSpec,
        dest_dir: Path,
        *,
        image: str | None = None,
        rebuild: bool = False,
    ) -> SeedWorkspaceInfo:
        """Extract initial `WORKDIR` tree from the agent image to `dest_dir`."""
        img = image or self.ensure_agent_image(spec, rebuild=rebuild)
        runtime_info = self.inspect_agent_runtime(img, workdir=spec.workdir)
        count, skipped = extract_seed_workspace(
            img,
            spec.workdir,
            dest_dir,
            runtime_info=runtime_info,
            docker_bin=self.docker_bin,
        )
        ac_mounts = self.prepare_anti_cheat_mounts(runtime_info)
        return SeedWorkspaceInfo(
            dest_dir=dest_dir.resolve(),
            image=img,
            workdir=spec.workdir,
            runtime_info=runtime_info,
            extracted_entries=count,
            skipped_protected_relpaths=skipped,
            anti_cheat_mounts=ac_mounts,
        )

    def build_agent_container_config(
        self,
        spec: HarborTaskSpec,
        workspace_dir: Path,
        *,
        image: str,
        container_name: str | None = None,
        allow_internet: bool = False,
        host_user_fallback: bool = False,
        user_override: str | None = None,
        run_id: str | None = None,
        arm: Arm | str | None = None,
        worker_id: str | None = None,
        session_id: str | None = None,
        extra_mounts: Sequence[MountSpec] = (),
        extra_env: dict[str, str] | None = None,
        anti_cheat_mounts: Sequence[MountSpec] = (),
        cap_add: Sequence[str] = (),
        security_opt: Sequence[str] = (),
        workspace_bind_propagation: str | None = None,
    ) -> ContainerRunConfig:
        """Construct a `ContainerRunConfig` honoring Harbor resource limits, USER, network, and labels."""
        if user_override is not None:
            effective_user: str | None = user_override
        elif host_user_fallback:
            effective_user = f"{os.getuid()}:{os.getgid()}"
        else:
            effective_user = None  # Honor image native USER.

        merged_env = dict(spec.environment.env)
        if extra_env:
            merged_env.update(extra_env)

        all_mounts = tuple(anti_cheat_mounts) + tuple(extra_mounts)
        return ContainerRunConfig(
            image=image,
            container_name=container_name or generate_container_name("pf-agent", spec.slug),
            workdir=spec.workdir,
            workspace_mount=workspace_dir.resolve(),
            workspace_bind_propagation=workspace_bind_propagation,
            allow_internet=allow_internet,
            user=effective_user,
            cpus=spec.environment.cpus,
            memory_mb=spec.environment.memory_mb,
            env=merged_env,
            extra_mounts=all_mounts,
            run_id=run_id,
            arm=arm,
            worker_id=worker_id,
            session_id=session_id,
            cap_add=tuple(cap_add),
            security_opt=tuple(security_opt),
        )

    def start_agent_container(
        self,
        spec: HarborTaskSpec,
        workspace_dir: Path,
        *,
        container_name: str | None = None,
        allow_internet: bool = False,
        host_user_fallback: bool = False,
        user_override: str | None = None,
        run_id: str | None = None,
        arm: Arm | str | None = None,
        worker_id: str | None = None,
        session_id: str | None = None,
        extra_mounts: Sequence[MountSpec] = (),
        extra_env: dict[str, str] | None = None,
        protect_anti_cheat: bool = True,
        image: str | None = None,
        runtime_info: ImageRuntimeInfo | None = None,
        cap_add: Sequence[str] = (),
        security_opt: Sequence[str] = (),
        workspace_bind_propagation: str | None = None,
    ) -> AgentContainer:
        """Create and start an agent container with workspace mount and optional anti-cheat overlays."""
        img = image or self.ensure_agent_image(spec)
        ac_mounts: tuple[MountSpec, ...] = ()
        if protect_anti_cheat:
            info = runtime_info or self.inspect_agent_runtime(img, workdir=spec.workdir)
            ac_mounts = self.prepare_anti_cheat_mounts(info)

        cfg = self.build_agent_container_config(
            spec,
            workspace_dir,
            image=img,
            container_name=container_name,
            allow_internet=allow_internet,
            host_user_fallback=host_user_fallback,
            user_override=user_override,
            run_id=run_id,
            arm=arm,
            worker_id=worker_id,
            session_id=session_id,
            extra_mounts=extra_mounts,
            extra_env=extra_env,
            anti_cheat_mounts=ac_mounts,
            cap_add=cap_add,
            security_opt=security_opt,
            workspace_bind_propagation=workspace_bind_propagation,
        )
        ctr = AgentContainer(cfg, docker_bin=self.docker_bin)
        ctr.start()
        return ctr

    def verify_workspace(
        self,
        spec: HarborTaskSpec,
        trunk_workspace: Path,
        *,
        log_dir: Path | None = None,
        staging_dir: Path | None = None,
        allow_internet: bool = False,
        timeout_sec: float | None = None,
        step_name: str | None = None,
        run_id: str | None = None,
        arm: Arm | str | None = None,
        verifier_image: str | None = None,
        extra_source_root: Path | None = None,
        rebuild: bool = False,
    ) -> VerificationResult:
        """Extract ONLY declared `artifacts` from `trunk_workspace` and grade in a fresh verifier container."""
        ver_img = verifier_image or self.ensure_verifier_image(spec, step_name=step_name, rebuild=rebuild)
        ver_env = spec.effective_verifier_environment
        effective_timeout = timeout_sec if timeout_sec is not None else spec.verifier.timeout_sec
        if step_name is not None and spec.multi_step is not None:
            step = spec.multi_step.get_step(step_name)
            if timeout_sec is None and step.verifier_timeout_sec is not None:
                effective_timeout = step.verifier_timeout_sec

        owned_staging = staging_dir is None
        stage_root = Path(tempfile.mkdtemp(prefix=f"pf-harbor-stage-{spec.slug}-")) if owned_staging else staging_dir
        assert stage_root is not None
        stage_root.mkdir(parents=True, exist_ok=True)

        out_log_dir = (log_dir or Path(tempfile.mkdtemp(prefix=f"pf-harbor-vlogs-{spec.slug}-"))).resolve()
        out_log_dir.mkdir(parents=True, exist_ok=True)

        started = time.monotonic()
        try:
            extracted = extract_artifacts(
                trunk_workspace.resolve(),
                spec.workdir,
                spec.artifacts,
                stage_root / "extracted",
                extra_source_root=extra_source_root,
            )
            tar_path = stage_root / "artifacts.tar"
            added_entries = build_artifacts_tar(extracted, tar_path)

            ver_cfg = ContainerRunConfig(
                image=ver_img,
                container_name=generate_container_name("pf-verifier", spec.slug),
                workdir=spec.workdir,
                workspace_mount=None,
                allow_internet=allow_internet,
                user=None,  # Verifiers run as image native USER (root by default in TB4).
                cpus=ver_env.cpus,
                memory_mb=ver_env.memory_mb,
                env=dict(spec.verifier.env),
                run_id=run_id,
                arm=arm,
                extra_labels={"org.provenancefs.role": "verifier"},
            )

            with AgentContainer(ver_cfg, docker_bin=self.docker_bin) as vctr:
                # Ensure target parent directories exist before uploading extracted artifacts.
                parent_dirs: list[str] = []
                for item in extracted:
                    if not item.exists:
                        continue
                    parent = item.target_path if item.is_dir else str(PurePosixPath(item.target_path).parent)
                    if parent and parent != "/" and parent not in parent_dirs:
                        parent_dirs.append(parent)
                if parent_dirs:
                    mkdir_cmd = "mkdir -p " + " ".join(shlex.quote(p) for p in parent_dirs)
                    vctr.exec(mkdir_cmd, timeout_sec=30.0)

                if added_entries > 0:
                    vctr.copy_to(tar_path, "/")

                # Run official `/tests/test.sh` inside clean verifier container.
                # Note: `/logs/verifier` stays container-local (root-owned) so strict TB4
                # verifier ownership/chmod checks (`[ ! -O /logs/verifier ]`, `stat -c %u == 0`,
                # `chmod 700 /logs/verifier`) pass natively, then we copy outputs out via `docker cp`.
                exec_res = vctr.exec(
                    ["/bin/bash", "/tests/test.sh"],
                    env=dict(spec.verifier.env) if spec.verifier.env else None,
                    timeout_sec=effective_timeout,
                )

                # Copy `/logs/verifier/.` out to host `out_log_dir` before container teardown.
                vctr.copy_from("/logs/verifier/.", out_log_dir)

            duration_ms = int((time.monotonic() - started) * 1000)
            return parse_verifier_logs(
                out_log_dir,
                exit_code=exec_res.exit_code,
                timed_out=exec_res.timed_out,
                stdout=exec_res.stdout,
                stderr=exec_res.stderr,
                duration_ms=duration_ms,
                artifacts_extracted=[e.to_dict() for e in extracted],
            )
        finally:
            if owned_staging:
                shutil.rmtree(stage_root, ignore_errors=True)

    def run_oracle(
        self,
        spec: HarborTaskSpec,
        *,
        work_dir: Path | None = None,
        allow_internet: bool = False,
        host_user_fallback: bool = False,
        rebuild: bool = False,
        solve_timeout_sec: float | None = None,
        verifier_timeout_sec: float | None = None,
    ) -> OracleRunResult:
        """Execute official `solution/solve.sh` on a seed trunk workspace and verify in a clean verifier container."""
        if spec.solution_script is None or not spec.solution_script.is_file():
            raise FileNotFoundError(f"official solution/solve.sh not found for task {spec.slug!r}")

        base_dir = (work_dir or Path(tempfile.mkdtemp(prefix=f"pf-harbor-oracle-{spec.slug}-"))).resolve()
        trunk_dir = base_dir / "trunk"
        log_dir = base_dir / "verifier_logs"
        trunk_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)

        agent_img = self.ensure_agent_image(spec, rebuild=rebuild)
        verifier_img = self.ensure_verifier_image(spec, rebuild=rebuild)
        seed_info = self.extract_seed_workspace(spec, trunk_dir, image=agent_img)

        solution_mount = MountSpec(
            source=str(spec.solution_script.parent.resolve()),
            target="/solution",
            read_only=True,
            is_volume=False,
        )

        with self.start_agent_container(
            spec,
            trunk_dir,
            allow_internet=allow_internet,
            host_user_fallback=host_user_fallback,
            extra_mounts=(solution_mount,),
            image=agent_img,
            runtime_info=seed_info.runtime_info,
            extra_env={"ENV_AGENT_LOGS_PATH": "/tmp/agent-logs"},
        ) as agent_ctr:
            solve_res = agent_ctr.exec(
                ["/bin/bash", "/solution/solve.sh"],
                cwd=spec.workdir,
                timeout_sec=solve_timeout_sec or spec.agent.timeout_sec,
            )

        verification = self.verify_workspace(
            spec,
            trunk_dir,
            log_dir=log_dir,
            allow_internet=allow_internet,
            timeout_sec=verifier_timeout_sec,
            verifier_image=verifier_img,
        )

        return OracleRunResult(
            task_slug=spec.slug,
            agent_image=agent_img,
            verifier_image=verifier_img,
            solve_result=solve_res,
            verification=verification,
            trunk_dir=trunk_dir,
            log_dir=log_dir,
        )
