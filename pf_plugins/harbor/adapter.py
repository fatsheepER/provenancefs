"""Self-contained HarborAdapter: agent containers, separate verifier engine, and Oracle runner."""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import stat
import tarfile
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from pf_plugins.harbor.artifacts import (
    StepWorkdirOverlayResult,
    WorkspaceSnapshotResult,
    build_artifacts_tar,
    extract_artifacts,
    overlay_step_workdir,
    snapshot_workspace_clean,
)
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
    sanitize_tag_component,
    verifier_image_tag,
)
from pf_plugins.harbor.results import VerificationResult, parse_verifier_logs
from pf_plugins.harbor.spec import VALID_NETWORK_POLICIES, HarborTaskSpec, MultiStepSpec, load_task_spec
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
    network_policy: str = "none"
    agent_network_mode: str | None = None
    verifier_network_mode: str | None = None
    agent_allow_internet: bool = False
    verifier_allow_internet: bool = False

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
            "network_policy": self.network_policy,
            "agent_network_mode": self.agent_network_mode,
            "verifier_network_mode": self.verifier_network_mode,
            "agent_allow_internet": self.agent_allow_internet,
            "verifier_allow_internet": self.verifier_allow_internet,
        }


@dataclass(frozen=True, slots=True)
class StepOracleResult:
    """Result of executing and independently verifying one step in a multi-step Oracle chain."""

    step_index: int
    step_name: str
    verifier_image: str
    workdir_overlay: StepWorkdirOverlayResult
    solve_result: ExecResult
    snapshot: WorkspaceSnapshotResult
    verification: VerificationResult
    verifier_log_dir: Path
    passed: bool
    min_reward: float | None = None
    stopped_after_step: bool = False
    stop_reason: str | None = None

    @property
    def manifest_digest(self) -> str:
        return self.snapshot.manifest_digest

    @property
    def file_count(self) -> int:
        return self.snapshot.file_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "step_name": self.step_name,
            "verifier_image": self.verifier_image,
            "workdir_overlay": self.workdir_overlay.to_dict(),
            "solve": {
                "exit_code": self.solve_result.exit_code,
                "timed_out": self.solve_result.timed_out,
                "duration_ms": self.solve_result.duration_ms,
                "stdout_tail": self.solve_result.stdout[-2000:],
                "stderr_tail": self.solve_result.stderr[-2000:],
            },
            "snapshot": self.snapshot.to_dict(),
            "manifest_digest": self.snapshot.manifest_digest,
            "file_count": self.snapshot.file_count,
            "verification": self.verification.to_dict(),
            "outcome_metrics": self.verification.to_outcome_metrics().to_dict(),
            "verifier_log_dir": str(self.verifier_log_dir),
            "passed": self.passed,
            "min_reward": self.min_reward,
            "stopped_after_step": self.stopped_after_step,
            "stop_reason": self.stop_reason,
        }


@dataclass(frozen=True, slots=True)
class MultiStepOracleResult:
    """End-to-end result of a cumulative multi-step Oracle run with isolated per-step verification.

    Chain outcome semantics (aligned with TB4-R3-4.1 §5.2):
    - `full_chain_pass`:
      * `True` iff `completed_steps == total_steps` and every step is verified with
        `reward >= pass_threshold`.
      * `False` if `completed_steps == total_steps` and any step failed, OR if the chain
        terminated early due to a `min_reward` gate violation.
      * `None` if incomplete (`completed_steps < total_steps`) without a `min_reward`
        failure (e.g., truncated by `max_steps`).
    - `chain_mean_reward`: mean of all step rewards iff `completed_steps == total_steps`
      and every step produced a verified numeric reward; otherwise `None`.
    - `partial_mean_reward`: mean of verified numeric rewards across completed steps
      (or `None` if none produced a verified numeric reward).
    """

    task_slug: str
    agent_image: str
    output_dir: Path
    live_workspace_dir: Path
    report_path: Path
    reward_strategy: str
    total_steps: int
    completed_steps: int
    steps: tuple[StepOracleResult, ...]
    pass_threshold: float
    full_chain_pass: bool | None
    chain_mean_reward: float | None
    partial_mean_reward: float | None
    stopped_early: bool
    stop_reason: str | None
    network_policy: str
    agent_network_mode: str | None
    verifier_network_mode: str | None
    agent_allow_internet: bool
    verifier_allow_internet: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_slug": self.task_slug,
            "agent_image": self.agent_image,
            "output_dir": str(self.output_dir),
            "live_workspace_dir": str(self.live_workspace_dir),
            "report_path": str(self.report_path),
            "reward_strategy": self.reward_strategy,
            "total_steps": self.total_steps,
            "completed_steps": self.completed_steps,
            "pass_threshold": self.pass_threshold,
            "full_chain_pass": self.full_chain_pass,
            "chain_mean_reward": self.chain_mean_reward,
            "partial_mean_reward": self.partial_mean_reward,
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "network_policy": self.network_policy,
            "agent_network_mode": self.agent_network_mode,
            "verifier_network_mode": self.verifier_network_mode,
            "agent_allow_internet": self.agent_allow_internet,
            "verifier_allow_internet": self.verifier_allow_internet,
            "network": {
                "policy": self.network_policy,
                "agent_network_mode": self.agent_network_mode,
                "verifier_network_mode": self.verifier_network_mode,
                "agent_allow_internet": self.agent_allow_internet,
                "verifier_allow_internet": self.verifier_allow_internet,
            },
            "steps": [s.to_dict() for s in self.steps],
        }


def _resolve_spec_network_mode(spec: Any, role: str) -> str | None:
    """Safely read declared effective `network_mode` for `role` on real or duck-typed specs."""
    norm_role = role.strip().lower()
    if norm_role not in ("agent", "verifier"):
        raise ValueError(f"unsupported role for network resolution: {role!r} (expected 'agent' or 'verifier')")

    effective_fn = getattr(spec, "effective_network_mode", None)
    if callable(effective_fn):
        return effective_fn(norm_role)

    env = getattr(spec, "environment", None)
    env_mode = getattr(env, "network_mode", None) if env is not None else None
    if norm_role == "agent":
        direct = getattr(spec, "agent_network_mode", None)
        if direct is not None:
            return str(direct)
        agent_cfg = getattr(spec, "agent", None)
        agent_mode = getattr(agent_cfg, "network_mode", None) if agent_cfg is not None else None
        return str(agent_mode) if agent_mode is not None else (str(env_mode) if env_mode is not None else None)

    direct = getattr(spec, "verifier_network_mode", None)
    if direct is not None:
        return str(direct)
    ver_cfg = getattr(spec, "verifier", None)
    ver_env = getattr(ver_cfg, "environment", None) if ver_cfg is not None else None
    ver_mode = getattr(ver_env, "network_mode", None) if ver_env is not None else None
    return str(ver_mode) if ver_mode is not None else (str(env_mode) if env_mode is not None else None)


def _resolve_spec_allow_internet(
    spec: Any,
    role: str,
    *,
    network_policy: str = "none",
    allow_internet: bool | None = None,
) -> bool:
    """Resolve `allow_internet` for `role`, supporting both `HarborTaskSpec` and duck-typed specs."""
    resolver = getattr(spec, "resolve_allow_internet", None)
    if callable(resolver):
        return bool(resolver(role, network_policy=network_policy, allow_internet=allow_internet))

    norm_role = role.strip().lower()
    if norm_role not in ("agent", "verifier"):
        raise ValueError(f"unsupported role for network resolution: {role!r} (expected 'agent' or 'verifier')")

    norm_policy = network_policy.strip().lower()
    if norm_policy not in VALID_NETWORK_POLICIES:
        raise ValueError(
            f"unsupported network_policy: {network_policy!r} (expected one of {VALID_NETWORK_POLICIES})"
        )

    if allow_internet is not None:
        return bool(allow_internet)
    if norm_policy == "none":
        return False
    if norm_policy == "public":
        return True

    # network_policy == "task"
    mode = _resolve_spec_network_mode(spec, norm_role)
    if mode in ("public", "allowlist"):
        return True
    if mode == "no-network":
        return False
    if mode is None:
        env = getattr(spec, "environment", None)
        env_allow = getattr(env, "allow_internet", None) if env is not None else None
        if norm_role == "verifier":
            ver_cfg = getattr(spec, "verifier", None)
            ver_env = getattr(ver_cfg, "environment", None) if ver_cfg is not None else None
            ver_allow = getattr(ver_env, "allow_internet", None) if ver_env is not None else None
            if ver_allow is not None:
                return bool(ver_allow)
        return bool(env_allow) if env_allow is not None else False
    return False


def _resolve_remote_solution_dir(workdir: str, step: MultiStepSpec) -> str:
    """Return a container-side staging directory for a single step's solution outside `workdir`.

    Prefers `/solution` (standard Harbor Oracle location expected by Multi-step-SWE tasks
    that reference `/solution/files` or `/solution/app`), falling back to `/tmp/harbor-solve-...`
    only if `workdir` overlaps `/solution`.
    """
    norm_wd = workdir.rstrip("/") or "/"
    if norm_wd != "/solution" and not norm_wd.startswith("/solution/"):
        return "/solution"
    safe_name = sanitize_tag_component(step.name)
    return f"/tmp/harbor-solve-{step.index:02d}-{safe_name}"


def _build_step_solution_tar(solution_dir: Path, tar_path: Path, remote_dir: str) -> int:
    """Pack ONLY a single step's `solution/` directory into a tar archive targeting `remote_dir`."""
    src_root = solution_dir.resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"step solution directory not found: {src_root}")

    prefix = remote_dir.strip("/")
    if not prefix or ".." in PurePosixPath(prefix).parts:
        raise ValueError(f"invalid container solution directory: {remote_dir!r}")

    tar_path.parent.mkdir(parents=True, exist_ok=True)
    added = 0

    def _make_dir_info(arcname: str, mode: int = 0o755) -> tarfile.TarInfo:
        ti = tarfile.TarInfo(name=arcname)
        ti.type = tarfile.DIRTYPE
        ti.mode = (mode & 0o7777) | 0o555
        ti.uid = 0
        ti.gid = 0
        ti.uname = "root"
        ti.gname = "root"
        return ti

    with tarfile.open(tar_path, "w") as tf:
        # Ensure parent path components exist inside the archive.
        parts = PurePosixPath(prefix).parts
        for depth in range(1, len(parts) + 1):
            tf.addfile(_make_dir_info("/".join(parts[:depth]), 0o755))

        for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
            cur = Path(dirpath)
            rel_dir = cur.relative_to(src_root)
            rel_posix = "" if str(rel_dir) == "." else rel_dir.as_posix()

            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                sub = cur / dname
                arc = "/".join(p for p in (prefix, rel_posix, dname) if p)
                if sub.is_symlink():
                    link_target = os.readlink(sub)
                    resolved_target = (cur / link_target).resolve()
                    if resolved_target != src_root and src_root not in resolved_target.parents:
                        raise ValueError(f"solution symlink escapes step solution_dir: {sub}")
                    ti = tarfile.TarInfo(name=arc)
                    ti.type = tarfile.SYMTYPE
                    ti.linkname = link_target
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = "root"
                    ti.gname = "root"
                    tf.addfile(ti)
                    added += 1
                    continue
                st_mode = os.lstat(sub).st_mode
                tf.addfile(_make_dir_info(arc, st_mode))
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                fpath = cur / fname
                arc = "/".join(p for p in (prefix, rel_posix, fname) if p)
                st = os.lstat(fpath)
                if stat.S_ISLNK(st.st_mode):
                    link_target = os.readlink(fpath)
                    resolved_target = (cur / link_target).resolve()
                    if resolved_target != src_root and src_root not in resolved_target.parents:
                        raise ValueError(f"solution symlink escapes step solution_dir: {fpath}")
                    ti = tarfile.TarInfo(name=arc)
                    ti.type = tarfile.SYMTYPE
                    ti.linkname = link_target
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = "root"
                    ti.gname = "root"
                    tf.addfile(ti)
                    added += 1
                elif stat.S_ISREG(st.st_mode):
                    ti = tf.gettarinfo(str(fpath), arcname=arc)
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = "root"
                    ti.gname = "root"
                    base_mode = (ti.mode & 0o7777) | 0o444
                    if rel_posix == "" and fname == "solve.sh":
                        base_mode |= 0o755
                    ti.mode = base_mode
                    with fpath.open("rb") as fh:
                        tf.addfile(ti, fh)
                    added += 1

    return added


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
        allow_internet: bool | None = None,
        network_policy: str = "none",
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
        effective_allow_internet = _resolve_spec_allow_internet(
            spec,
            "agent",
            network_policy=network_policy,
            allow_internet=allow_internet,
        )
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
            allow_internet=effective_allow_internet,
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
        allow_internet: bool | None = None,
        network_policy: str = "none",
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
        effective_allow_internet = _resolve_spec_allow_internet(
            spec,
            "agent",
            network_policy=network_policy,
            allow_internet=allow_internet,
        )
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
            allow_internet=effective_allow_internet,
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
        allow_internet: bool | None = None,
        network_policy: str = "none",
        timeout_sec: float | None = None,
        step_name: str | None = None,
        run_id: str | None = None,
        arm: Arm | str | None = None,
        verifier_image: str | None = None,
        extra_source_root: Path | None = None,
        rebuild: bool = False,
    ) -> VerificationResult:
        """Extract ONLY declared `artifacts` from `trunk_workspace` and grade in a fresh verifier container."""
        effective_allow_internet = _resolve_spec_allow_internet(
            spec,
            "verifier",
            network_policy=network_policy,
            allow_internet=allow_internet,
        )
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
                allow_internet=effective_allow_internet,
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
                step_name=step_name,
            )
        finally:
            if owned_staging:
                shutil.rmtree(stage_root, ignore_errors=True)

    def run_oracle(
        self,
        spec: HarborTaskSpec,
        *,
        work_dir: Path | None = None,
        allow_internet: bool | None = None,
        network_policy: str = "none",
        host_user_fallback: bool = False,
        rebuild: bool = False,
        solve_timeout_sec: float | None = None,
        verifier_timeout_sec: float | None = None,
    ) -> OracleRunResult:
        """Execute official `solution/solve.sh` on a seed trunk workspace and verify in a clean verifier container."""
        if getattr(spec, "is_multi_step", False) and spec.solution_script is None:
            raise ValueError(
                f"task {spec.slug!r} is a multi-step task; use run_multi_step_oracle() instead of run_oracle()"
            )
        if spec.solution_script is None or not spec.solution_script.is_file():
            raise FileNotFoundError(f"official solution/solve.sh not found for task {spec.slug!r}")

        agent_allow = _resolve_spec_allow_internet(
            spec,
            "agent",
            network_policy=network_policy,
            allow_internet=allow_internet,
        )
        verifier_allow = _resolve_spec_allow_internet(
            spec,
            "verifier",
            network_policy=network_policy,
            allow_internet=allow_internet,
        )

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
            allow_internet=agent_allow,
            network_policy=network_policy,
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
            allow_internet=verifier_allow,
            network_policy=network_policy,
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
            network_policy=network_policy,
            agent_network_mode=_resolve_spec_network_mode(spec, "agent"),
            verifier_network_mode=_resolve_spec_network_mode(spec, "verifier"),
            agent_allow_internet=agent_allow,
            verifier_allow_internet=verifier_allow,
        )

    def _exec_step_solution(
        self,
        agent_ctr: AgentContainer,
        spec: HarborTaskSpec,
        step: MultiStepSpec,
        *,
        timeout_sec: float,
    ) -> ExecResult:
        """Inject ONLY step `k`'s `solution/` outside workspace, run `solve.sh`, and clean up immediately."""
        if step.solution_dir is None or step.solution_script is None or not step.solution_script.is_file():
            raise FileNotFoundError(
                f"official solution/solve.sh not found for step {step.name!r} of task {spec.slug!r}"
            )

        remote_dir = _resolve_remote_solution_dir(spec.workdir, step)
        remote_script = f"{remote_dir}/solve.sh"

        with tempfile.TemporaryDirectory(prefix=f"pf-harbor-sol-{spec.slug}-{step.index:02d}-") as tmp_stage:
            tar_path = Path(tmp_stage) / "solution.tar"
            _build_step_solution_tar(step.solution_dir, tar_path, remote_dir)
            # Clear any leftover staging directory before copying in step k's solution.
            agent_ctr.exec(["rm", "-rf", remote_dir], user="0:0", timeout_sec=30.0)
            try:
                agent_ctr.copy_to(tar_path, "/")
                return agent_ctr.exec(
                    ["/bin/bash", remote_script],
                    cwd=spec.workdir,
                    timeout_sec=timeout_sec,
                )
            finally:
                with contextlib.suppress(Exception):
                    agent_ctr.exec(["rm", "-rf", remote_dir], user="0:0", timeout_sec=30.0)

    def run_multi_step_oracle(
        self,
        spec: HarborTaskSpec,
        *,
        output_dir: Path | None = None,
        work_dir: Path | None = None,
        network_policy: str = "none",
        allow_internet: bool | None = None,
        agent_allow_internet: bool | None = None,
        verifier_allow_internet: bool | None = None,
        host_user_fallback: bool = False,
        rebuild: bool = False,
        max_steps: int | None = None,
        pass_threshold: float = 1.0,
        solve_timeout_sec: float | None = None,
        verifier_timeout_sec: float | None = None,
        run_id: str | None = None,
        arm: Arm | str | None = None,
    ) -> MultiStepOracleResult:
        """Execute a cumulative Multi-step-SWE Oracle chain with isolated per-step snapshots and verification.

        Guarantees:
        - MT-01: Step `k` receives ONLY `steps/<k>/workdir/` overlaid onto the live workspace;
          no future step files, `instruction.md`, `solution/`, or `tests/` are ever mounted
          into the agent container or workspace. Step `k`'s `solution/` is injected outside
          `spec.workdir` and deleted immediately after execution.
        - MT-05: After step `k` executes, a clean isolated snapshot (`exclude_top_level_git=True`)
          is captured under `<output_dir>/steps/<step_name>/workspace/` and verified independently
          so later steps can never mutate earlier snapshots.
        - MT-06: Step failures (`solve.sh` non-zero or `reward < pass_threshold`) continue to
          step `k+1` whenever `step.min_reward is None`. Only stops early when
          `step.min_reward is not None` and `(not verified or reward < step.min_reward)`.
        """
        if not spec.is_multi_step or spec.multi_step is None:
            raise ValueError(f"task {spec.slug!r} is not a multi-step task")
        if max_steps is not None and max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")

        eff_agent_allow = _resolve_spec_allow_internet(
            spec,
            "agent",
            network_policy=network_policy,
            allow_internet=agent_allow_internet if agent_allow_internet is not None else allow_internet,
        )
        eff_verifier_allow = _resolve_spec_allow_internet(
            spec,
            "verifier",
            network_policy=network_policy,
            allow_internet=verifier_allow_internet if verifier_allow_internet is not None else allow_internet,
        )

        effective_out = output_dir if output_dir is not None else work_dir
        base_dir = (
            effective_out or Path(tempfile.mkdtemp(prefix=f"pf-harbor-multistep-oracle-{spec.slug}-"))
        ).resolve()
        base_dir.mkdir(parents=True, exist_ok=True)
        live_workspace_dir = base_dir / "workspace"
        steps_out_dir = base_dir / "steps"
        live_workspace_dir.mkdir(parents=True, exist_ok=True)
        steps_out_dir.mkdir(parents=True, exist_ok=True)

        agent_img = self.ensure_agent_image(spec, rebuild=rebuild)
        seed_info = self.extract_seed_workspace(spec, live_workspace_dir, image=agent_img)

        all_steps = spec.multi_step.steps
        total_steps = len(all_steps)
        selected_steps = all_steps[:max_steps] if max_steps is not None else all_steps

        step_results: list[StepOracleResult] = []
        stopped_early = False
        stopped_by_min_reward = False
        stop_reason: str | None = None

        agent_ctr = self.start_agent_container(
            spec,
            live_workspace_dir,
            allow_internet=eff_agent_allow,
            network_policy=network_policy,
            host_user_fallback=host_user_fallback,
            run_id=run_id,
            arm=arm,
            image=agent_img,
            runtime_info=seed_info.runtime_info,
            extra_env={"ENV_AGENT_LOGS_PATH": "/tmp/agent-logs"},
        )
        try:
            for step in selected_steps:
                # 1. Step input delivery (MT-01): overlay ONLY step k's workdir/.
                workdir_overlay = overlay_step_workdir(step, live_workspace_dir)

                # 2. Step solution execution outside workspace with immediate cleanup.
                step_solve_timeout = (
                    solve_timeout_sec
                    if solve_timeout_sec is not None
                    else (step.agent_timeout_sec if step.agent_timeout_sec is not None else spec.agent.timeout_sec)
                )
                solve_res = self._exec_step_solution(
                    agent_ctr,
                    spec,
                    step,
                    timeout_sec=step_solve_timeout,
                )

                # 3. Clean immutable snapshot (MT-05) before later steps mutate live_workspace_dir.
                step_out_dir = steps_out_dir / step.name
                step_snapshot_dir = step_out_dir / "workspace"
                step_verifier_dir = step_out_dir / "verifier"
                step_out_dir.mkdir(parents=True, exist_ok=True)
                step_verifier_dir.mkdir(parents=True, exist_ok=True)

                snapshot = snapshot_workspace_clean(
                    live_workspace_dir,
                    step_snapshot_dir,
                    exclude_top_level_git=True,
                )

                # 4. Isolated per-step verification against the clean snapshot.
                verifier_img = self.ensure_verifier_image(spec, step_name=step.name, rebuild=rebuild)
                verification = self.verify_workspace(
                    spec,
                    snapshot.snapshot_dir,
                    log_dir=step_verifier_dir,
                    allow_internet=eff_verifier_allow,
                    network_policy=network_policy,
                    timeout_sec=verifier_timeout_sec,
                    step_name=step.name,
                    run_id=run_id,
                    arm=arm,
                    verifier_image=verifier_img,
                    rebuild=rebuild,
                )
                (step_verifier_dir / "verification.json").write_text(
                    json.dumps(verification.to_dict(), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )

                # 5. Failure-continue policy (MT-06).
                step_passed = bool(
                    verification.verified
                    and verification.reward is not None
                    and verification.reward >= pass_threshold
                )
                min_reward_failed = False
                step_stop_reason: str | None = None
                if step.min_reward is not None and (
                    (not verification.verified)
                    or (verification.reward is None)
                    or (verification.reward < step.min_reward)
                ):
                    min_reward_failed = True
                    step_stop_reason = (
                        f"step {step.name!r} failed min_reward gate "
                        f"(verified={verification.verified}, reward={verification.reward}, "
                        f"min_reward={step.min_reward})"
                    )

                step_results.append(
                    StepOracleResult(
                        step_index=step.index,
                        step_name=step.name,
                        verifier_image=verifier_img,
                        workdir_overlay=workdir_overlay,
                        solve_result=solve_res,
                        snapshot=snapshot,
                        verification=verification,
                        verifier_log_dir=step_verifier_dir,
                        passed=step_passed,
                        min_reward=step.min_reward,
                        stopped_after_step=min_reward_failed,
                        stop_reason=step_stop_reason,
                    )
                )

                if min_reward_failed:
                    stopped_early = True
                    stopped_by_min_reward = True
                    stop_reason = step_stop_reason
                    break
        finally:
            agent_ctr.remove(force=True)

        completed_steps = len(step_results)
        if not stopped_early and completed_steps < total_steps:
            stopped_early = True
            stop_reason = f"stopped after max_steps={max_steps} of {total_steps}"

        verified_rewards = [
            s.verification.reward
            for s in step_results
            if s.verification.verified and s.verification.reward is not None
        ]
        partial_mean_reward: float | None = (
            (sum(verified_rewards) / len(verified_rewards)) if verified_rewards else None
        )
        if completed_steps == total_steps and total_steps > 0 and len(verified_rewards) == total_steps:
            chain_mean_reward: float | None = sum(verified_rewards) / total_steps
        else:
            chain_mean_reward = None

        if completed_steps == total_steps and total_steps > 0:
            full_chain_pass: bool | None = all(s.passed for s in step_results)
        elif stopped_by_min_reward:
            full_chain_pass = False
        else:
            full_chain_pass = None

        report_path = base_dir / "oracle_report.json"
        result = MultiStepOracleResult(
            task_slug=spec.slug,
            agent_image=agent_img,
            output_dir=base_dir,
            live_workspace_dir=live_workspace_dir,
            report_path=report_path,
            reward_strategy=spec.multi_step.reward_strategy,
            total_steps=total_steps,
            completed_steps=completed_steps,
            steps=tuple(step_results),
            pass_threshold=pass_threshold,
            full_chain_pass=full_chain_pass,
            chain_mean_reward=chain_mean_reward,
            partial_mean_reward=partial_mean_reward,
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            network_policy=network_policy,
            agent_network_mode=_resolve_spec_network_mode(spec, "agent"),
            verifier_network_mode=_resolve_spec_network_mode(spec, "verifier"),
            agent_allow_internet=eff_agent_allow,
            verifier_allow_internet=eff_verifier_allow,
        )
        report_path.write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return result
