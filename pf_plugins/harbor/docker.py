"""Docker image build/caching, anti-cheat inspection, seed extraction, and container lifecycle."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import tarfile
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from pf_plugins.harbor.spec import HarborTaskSpec
from pf_runner.contracts import (
    DOCKER_LABEL_ARM,
    DOCKER_LABEL_RUN_ID,
    DOCKER_LABEL_SESSION_ID,
    DOCKER_LABEL_WORKER_ID,
    Arm,
)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "provenancefs" / "harbor"
_TAG_SAFE_RE = re.compile(r"[^a-z0-9._-]+")


class DockerCommandError(RuntimeError):
    """Raised when a Docker CLI invocation fails unexpectedly."""

    def __init__(self, cmd: Sequence[str], returncode: int, stdout: str, stderr: str) -> None:
        self.cmd = tuple(cmd)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        msg = f"Docker command failed (exit={returncode}): {' '.join(cmd)}"
        if stderr.strip():
            msg = f"{msg}\n{stderr.strip()}"
        super().__init__(msg)


@dataclass(frozen=True, slots=True)
class MountSpec:
    """Bind mount or Docker named volume mount specification."""

    source: str
    target: str
    read_only: bool = False
    is_volume: bool = False

    def to_docker_flag(self) -> str:
        mode = ":ro" if self.read_only else ""
        return f"{self.source}:{self.target}{mode}"


@dataclass(frozen=True, slots=True)
class ProtectedPath:
    """Anti-cheat execute-only or unreadable path detected inside an agent image's WORKDIR."""

    path: str
    relpath: str
    mode: int
    uid: int
    gid: int
    is_dir: bool
    parent_dir: str
    parent_mode: int | None
    parent_uid: int | None
    strategy: str  # "ro_volume_dir" | "ro_file_bind"

    @property
    def mount_target(self) -> str:
        return self.parent_dir if self.strategy == "ro_volume_dir" else self.path

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "relpath": self.relpath,
            "mode": oct(self.mode),
            "uid": self.uid,
            "gid": self.gid,
            "is_dir": self.is_dir,
            "parent_dir": self.parent_dir,
            "parent_mode": oct(self.parent_mode) if self.parent_mode is not None else None,
            "parent_uid": self.parent_uid,
            "strategy": self.strategy,
            "mount_target": self.mount_target,
        }


@dataclass(frozen=True, slots=True)
class ImageRuntimeInfo:
    """Live runtime identity and anti-cheat metadata inspected from a built Docker image."""

    image: str
    workdir: str
    user_spec: str
    uid: int
    gid: int
    username: str
    workdir_mode: int | None = None
    workdir_uid: int | None = None
    workdir_gid: int | None = None
    protected_paths: tuple[ProtectedPath, ...] = ()

    @property
    def is_non_root(self) -> bool:
        return self.uid != 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": self.image,
            "workdir": self.workdir,
            "user_spec": self.user_spec,
            "uid": self.uid,
            "gid": self.gid,
            "username": self.username,
            "workdir_mode": oct(self.workdir_mode) if self.workdir_mode is not None else None,
            "workdir_uid": self.workdir_uid,
            "workdir_gid": self.workdir_gid,
            "protected_paths": [p.to_dict() for p in self.protected_paths],
        }


@dataclass(frozen=True, slots=True)
class ContainerRunConfig:
    """Declarative specification for launching an agent or verifier container."""

    image: str
    container_name: str
    workdir: str = "/app"
    workspace_mount: Path | None = None
    workspace_bind_propagation: str | None = None
    allow_internet: bool = False
    user: str | None = None  # None honors image native USER; set e.g. "1000:1000" for host fallback
    cpus: float | None = None
    memory_mb: int | None = None
    env: dict[str, str] = field(default_factory=dict)
    extra_mounts: tuple[MountSpec, ...] = ()
    run_id: str | None = None
    arm: Arm | str | None = None
    worker_id: str | None = None
    session_id: str | None = None
    extra_labels: dict[str, str] = field(default_factory=dict)
    cap_add: tuple[str, ...] = ()
    security_opt: tuple[str, ...] = ()
    entrypoint: str | None = "/bin/sh"
    command: tuple[str, ...] = ("-c", 'trap "exit 0" TERM INT; while :; do sleep 60; done')


@dataclass(frozen=True, slots=True)
class ExecResult:
    """Result of executing a command inside a running Docker container."""

    exit_code: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool = False


def sanitize_tag_component(value: str) -> str:
    """Sanitize an arbitrary slug into a Docker repository/tag-safe lowercase string."""
    cleaned = _TAG_SAFE_RE.sub("-", value.lower()).strip(".-")
    return cleaned or "task"


def compute_build_context_hash(context_dir: Path) -> str:
    """Compute a deterministic 12-char SHA-256 hash over a Docker build context directory."""
    hasher = hashlib.sha256()
    root = context_dir.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        for dname in dirnames:
            sub = cur / dname
            rel = sub.relative_to(root).as_posix()
            if sub.is_symlink():
                hasher.update(f"SL:{rel}->{os.readlink(sub)}\n".encode())
            else:
                hasher.update(f"D:{rel}\n".encode())
        for fname in sorted(filenames):
            fpath = cur / fname
            rel = fpath.relative_to(root).as_posix()
            st = os.lstat(fpath)
            if stat.S_ISLNK(st.st_mode):
                hasher.update(f"SL:{rel}->{os.readlink(fpath)}\n".encode())
            elif stat.S_ISREG(st.st_mode):
                hasher.update(f"F:{rel}:{st.st_mode & 0o7777:o}:{st.st_size}\n".encode())
                with fpath.open("rb") as fh:
                    while chunk := fh.read(65536):
                        hasher.update(chunk)
    return hasher.hexdigest()[:12]


def agent_image_tag(spec: HarborTaskSpec) -> str:
    """Return deterministic content-addressed Docker tag for the task's agent image."""
    ctx_hash = compute_build_context_hash(spec.agent_dockerfile.parent)
    return f"pf-harbor-agent/{sanitize_tag_component(spec.slug)}:{ctx_hash}"


def verifier_image_tag(spec: HarborTaskSpec, *, step_name: str | None = None) -> str:
    """Return deterministic content-addressed Docker tag for the task's verifier image."""
    if step_name is not None:
        if spec.multi_step is None:
            raise ValueError(f"task {spec.slug!r} has no multi_step configuration for step {step_name!r}")
        step = spec.multi_step.get_step(step_name)
        if step.tests_dockerfile is None:
            raise FileNotFoundError(f"step {step_name!r} has no tests/Dockerfile in {step.step_dir}")
        ctx_hash = compute_build_context_hash(step.tests_dockerfile.parent)
        return f"pf-harbor-verifier/{sanitize_tag_component(spec.slug)}-{sanitize_tag_component(step_name)}:{ctx_hash}"

    if spec.verifier_dockerfile is None:
        raise FileNotFoundError(f"task {spec.slug!r} has no tests/Dockerfile")
    ctx_hash = compute_build_context_hash(spec.verifier_dockerfile.parent)
    return f"pf-harbor-verifier/{sanitize_tag_component(spec.slug)}:{ctx_hash}"


def build_docker_labels(config: ContainerRunConfig) -> dict[str, str]:
    """Assemble standard ProvenanceFS Docker labels from `pf_runner.contracts`."""
    labels = dict(config.extra_labels)
    if config.run_id is not None:
        labels[DOCKER_LABEL_RUN_ID] = config.run_id
    if config.arm is not None:
        labels[DOCKER_LABEL_ARM] = str(config.arm)
    if config.worker_id is not None:
        labels[DOCKER_LABEL_WORKER_ID] = config.worker_id
    if config.session_id is not None:
        labels[DOCKER_LABEL_SESSION_ID] = config.session_id
    return labels


def build_docker_run_args(config: ContainerRunConfig, *, docker_bin: str = "docker") -> list[str]:
    """Build deterministic `docker run -d ...` CLI arguments for a container."""
    args: list[str] = [docker_bin, "run", "-d", "--name", config.container_name]

    # Network isolation by default (`--network=none`), symmetric toggle via `allow_internet`.
    if not config.allow_internet:
        args.extend(["--network=none"])

    # Honor image native USER when `config.user` is None; allow explicit override (e.g. host UID).
    if config.user is not None:
        args.extend(["--user", config.user])

    if config.cpus is not None and config.cpus > 0:
        # Format cleanly (e.g. "2" or "1.5").
        cpus_str = f"{config.cpus:g}"
        args.extend(["--cpus", cpus_str])

    if config.memory_mb is not None and config.memory_mb > 0:
        args.extend(["--memory", f"{config.memory_mb}m"])

    if config.workdir:
        args.extend(["-w", config.workdir])

    for cap in config.cap_add:
        args.extend(["--cap-add", cap])

    for opt in config.security_opt:
        args.extend(["--security-opt", opt])

    for key, value in sorted(build_docker_labels(config).items()):
        args.extend(["--label", f"{key}={value}"])

    for key, value in sorted(config.env.items()):
        args.extend(["-e", f"{key}={value}"])

    # Mount main workspace first so overlay mounts (like anti-cheat `:ro` mounts) sit on top.
    if config.workspace_mount is not None:
        src_path = config.workspace_mount.resolve()
        if config.workspace_bind_propagation:
            args.extend(
                [
                    "--mount",
                    f"type=bind,source={src_path},target={config.workdir},"
                    f"bind-propagation={config.workspace_bind_propagation}",
                ]
            )
        else:
            args.extend(["-v", f"{src_path}:{config.workdir}"])

    for mount in config.extra_mounts:
        args.extend(["-v", mount.to_docker_flag()])

    if config.entrypoint is not None:
        args.extend(["--entrypoint", config.entrypoint])

    args.append(config.image)
    args.extend(config.command)
    return args


def _run_docker(
    args: Sequence[str],
    *,
    timeout_sec: float | None = None,
    input_bytes: bytes | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(
        list(args),
        input=input_bytes,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )
    if check and proc.returncode != 0:
        raise DockerCommandError(
            args,
            proc.returncode,
            proc.stdout.decode("utf-8", errors="replace"),
            proc.stderr.decode("utf-8", errors="replace"),
        )
    return proc


def docker_image_exists(image: str, *, docker_bin: str = "docker") -> bool:
    """Return True if a Docker image tag exists locally."""
    proc = _run_docker([docker_bin, "image", "inspect", image], check=False)
    return proc.returncode == 0


def build_docker_image(
    dockerfile: Path,
    context_dir: Path,
    tag: str,
    *,
    rebuild: bool = False,
    timeout_sec: float = 1800.0,
    docker_bin: str = "docker",
) -> str:
    """Build and cache a Docker image if not already present (or when `rebuild=True`)."""
    if not rebuild and docker_image_exists(tag, docker_bin=docker_bin):
        return tag

    cmd = [
        docker_bin,
        "build",
        "-t",
        tag,
        "-f",
        str(dockerfile.resolve()),
        str(context_dir.resolve()),
    ]
    _run_docker(cmd, timeout_sec=timeout_sec, check=True)
    return tag


def is_path_readable_by(mode: int, file_uid: int, file_gid: int, actor_uid: int, actor_gid: int) -> bool:
    """Return True if POSIX mode bits grant read access to `(actor_uid, actor_gid)`."""
    if actor_uid == 0:
        return True
    if file_uid == actor_uid:
        return bool(mode & 0o400)
    if file_gid == actor_gid:
        return bool(mode & 0o040)
    return bool(mode & 0o004)


def is_dir_writable_by(mode: int, dir_uid: int, dir_gid: int, actor_uid: int, actor_gid: int) -> bool:
    """Return True if POSIX mode bits grant write access to `(actor_uid, actor_gid)`."""
    if actor_uid == 0:
        return True
    if dir_uid == actor_uid:
        return bool(mode & 0o200)
    if dir_gid == actor_gid:
        return bool(mode & 0o020)
    return bool(mode & 0o002)


def classify_protected_entries(
    entries: Sequence[tuple[str, int, int, int, int | None, int | None, int | None]],
    *,
    workdir: str,
    native_uid: int,
    native_gid: int,
) -> tuple[ProtectedPath, ...]:
    """Classify candidate restricted file tuples into `ProtectedPath` protection specs.

    Each tuple is:
    `(abs_path, mode, uid, gid, parent_mode, parent_uid, parent_gid)`.
    """
    norm_wd = workdir.rstrip("/") or "/"
    wd_prefix = "/" if norm_wd == "/" else f"{norm_wd}/"
    protected: list[ProtectedPath] = []

    for abs_path, mode, uid, gid, parent_mode, parent_uid, parent_gid in entries:
        clean_path = "/" + "/".join(p for p in PurePosixPath(abs_path).parts if p not in ("/", "", "."))
        if not clean_path.startswith(wd_prefix):
            continue
        relpath = clean_path[len(wd_prefix) :]
        if not relpath:
            continue

        exec_only_all = ((mode & 0o444) == 0) and ((mode & 0o111) != 0)
        unreadable_native = (native_uid != 0) and (not is_path_readable_by(mode, uid, gid, native_uid, native_gid))
        if not (exec_only_all or unreadable_native):
            continue

        parent_dir = str(PurePosixPath(clean_path).parent)
        parent_inside_wd = parent_dir != norm_wd and parent_dir.startswith(wd_prefix)
        parent_readonly_for_native = (
            parent_inside_wd
            and parent_mode is not None
            and parent_uid is not None
            and parent_gid is not None
            and not is_dir_writable_by(parent_mode, parent_uid, parent_gid, native_uid, native_gid)
        )
        # Also if root owns a 0555 subdirectory inside workdir (e.g. /app/artifacts), protect the whole directory.
        parent_readonly_bits = parent_inside_wd and parent_mode is not None and ((parent_mode & 0o222) == 0)
        strategy = "ro_volume_dir" if (parent_readonly_for_native or parent_readonly_bits) else "ro_file_bind"

        protected.append(
            ProtectedPath(
                path=clean_path,
                relpath=relpath,
                mode=mode,
                uid=uid,
                gid=gid,
                is_dir=False,
                parent_dir=parent_dir,
                parent_mode=parent_mode,
                parent_uid=parent_uid,
                strategy=strategy,
            )
        )

    return tuple(sorted(protected, key=lambda p: p.path))


def inspect_image_runtime(image: str, workdir_fallback: str = "/app", *, docker_bin: str = "docker") -> ImageRuntimeInfo:
    """Inspect a built Docker image for native USER (UID/GID/name), WORKDIR, and anti-cheat paths."""
    inspect_proc = _run_docker([docker_bin, "image", "inspect", image], check=True)
    inspect_data = json.loads(inspect_proc.stdout.decode("utf-8"))
    if not inspect_data or not isinstance(inspect_data, list):
        raise RuntimeError(f"unexpected docker image inspect output for {image}")
    cfg = inspect_data[0].get("Config") or {}
    workdir = str(cfg.get("WorkingDir") or workdir_fallback or "/app").rstrip("/") or "/"
    user_spec = str(cfg.get("User") or "")

    # Resolve native UID, GID, and username directly under the image's default USER.
    id_proc = _run_docker(
        [
            docker_bin,
            "run",
            "--rm",
            "--network=none",
            "--entrypoint",
            "/bin/sh",
            image,
            "-c",
            'printf "%s\\n%s\\n%s\\n" "$(id -u)" "$(id -g)" "$(id -un 2>/dev/null || id -u)"',
        ],
        timeout_sec=30.0,
        check=True,
    )
    id_lines = [line.strip() for line in id_proc.stdout.decode("utf-8", errors="replace").splitlines()]
    uid = int(id_lines[0]) if len(id_lines) >= 1 and id_lines[0].isdigit() else 0
    gid = int(id_lines[1]) if len(id_lines) >= 2 and id_lines[1].isdigit() else uid
    username = id_lines[2] if len(id_lines) >= 3 and id_lines[2] else str(uid)

    # Scan WORKDIR as root for WORKDIR permissions and execute-only/unreadable anti-cheat files.
    probe_script = (
        'WD="$1"\n'
        'if [ -d "$WD" ]; then\n'
        '  stat -c "WD %a %u %g" "$WD" 2>/dev/null || true\n'
        '  find "$WD" -xdev -type f \\( ! -perm -004 \\) -print 2>/dev/null | while IFS= read -r f; do\n'
        '    fm=$(stat -c "%a %u %g" "$f" 2>/dev/null) || continue\n'
        '    pd=$(dirname "$f")\n'
        '    pm=$(stat -c "%a %u %g" "$pd" 2>/dev/null || echo "-1 -1 -1")\n'
        '    printf "FILE|%s|%s|%s\\n" "$fm" "$pm" "$f"\n'
        '  done\n'
        "fi\n"
    )
    scan_proc = _run_docker(
        [
            docker_bin,
            "run",
            "--rm",
            "--network=none",
            "--user",
            "0:0",
            "--entrypoint",
            "/bin/sh",
            image,
            "-c",
            probe_script,
            "_",
            workdir,
        ],
        timeout_sec=60.0,
        check=True,
    )

    workdir_mode: int | None = None
    workdir_uid: int | None = None
    workdir_gid: int | None = None
    candidate_entries: list[tuple[str, int, int, int, int | None, int | None, int | None]] = []

    for raw_line in scan_proc.stdout.decode("utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if line.startswith("WD "):
            parts = line.split()
            if len(parts) == 4:
                workdir_mode = int(parts[1], 8)
                workdir_uid = int(parts[2])
                workdir_gid = int(parts[3])
        elif line.startswith("FILE|"):
            segments = line.split("|", 3)
            if len(segments) == 4:
                f_parts = segments[1].split()
                p_parts = segments[2].split()
                abs_path = segments[3]
                if len(f_parts) == 3:
                    f_mode = int(f_parts[0], 8)
                    f_uid = int(f_parts[1])
                    f_gid = int(f_parts[2])
                    p_mode = int(p_parts[0], 8) if len(p_parts) == 3 and p_parts[0] != "-1" else None
                    p_uid = int(p_parts[1]) if len(p_parts) == 3 and p_parts[1] != "-1" else None
                    p_gid = int(p_parts[2]) if len(p_parts) == 3 and p_parts[2] != "-1" else None
                    candidate_entries.append((abs_path, f_mode, f_uid, f_gid, p_mode, p_uid, p_gid))

    protected = classify_protected_entries(
        candidate_entries,
        workdir=workdir,
        native_uid=uid,
        native_gid=gid,
    )

    return ImageRuntimeInfo(
        image=image,
        workdir=workdir,
        user_spec=user_spec,
        uid=uid,
        gid=gid,
        username=username,
        workdir_mode=workdir_mode,
        workdir_uid=workdir_uid,
        workdir_gid=workdir_gid,
        protected_paths=protected,
    )


def prepare_anti_cheat_mounts(
    runtime_info: ImageRuntimeInfo,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    docker_bin: str = "docker",
) -> tuple[MountSpec, ...]:
    """Create cached read-only overlay volumes / bind mounts preserving anti-cheat semantics."""
    if not runtime_info.protected_paths:
        return ()

    image_hash = hashlib.sha256(runtime_info.image.encode("utf-8")).hexdigest()[:12]
    mounts: list[MountSpec] = []
    seen_targets: set[str] = set()

    for prot in runtime_info.protected_paths:
        target = prot.mount_target
        if target in seen_targets:
            continue
        seen_targets.add(target)

        path_hash = hashlib.sha256(target.encode("utf-8")).hexdigest()[:12]
        if prot.strategy == "ro_volume_dir":
            vol_name = f"pf-ac-{image_hash}-{path_hash}"
            vol_exists = _run_docker([docker_bin, "volume", "inspect", vol_name], check=False).returncode == 0
            if not vol_exists:
                _run_docker([docker_bin, "volume", "create", vol_name], check=True)
                quoted_target = shlex.quote(target)
                copy_cmd = (
                    f"cp -a {quoted_target}/. /pf_ac_dst/ "
                    f'&& chmod "$(stat -c \'%a\' {quoted_target})" /pf_ac_dst '
                    f'&& chown "$(stat -c \'%u:%g\' {quoted_target})" /pf_ac_dst'
                )
                try:
                    _run_docker(
                        [
                            docker_bin,
                            "run",
                            "--rm",
                            "--network=none",
                            "--user",
                            "0:0",
                            "--entrypoint",
                            "/bin/sh",
                            "-v",
                            f"{vol_name}:/pf_ac_dst",
                            runtime_info.image,
                            "-c",
                            copy_cmd,
                        ],
                        timeout_sec=60.0,
                        check=True,
                    )
                except Exception:
                    _run_docker([docker_bin, "volume", "rm", "-f", vol_name], check=False)
                    raise
            mounts.append(MountSpec(source=vol_name, target=target, read_only=True, is_volume=True))
        else:
            # Single execute-only file inside a writable dir: extract to host cache & chmod exact mode.
            host_file = cache_dir / "anticheat" / image_hash / f"{path_hash}_{PurePosixPath(target).name}"
            host_file.parent.mkdir(parents=True, exist_ok=True)
            if not host_file.exists():
                tmp_cid = _run_docker(
                    [docker_bin, "create", "--entrypoint", "/bin/sh", runtime_info.image, "-c", "true"],
                    check=True,
                ).stdout.decode("utf-8").strip()
                try:
                    tar_bytes = _run_docker([docker_bin, "cp", f"{tmp_cid}:{target}", "-"], check=True).stdout
                finally:
                    _run_docker([docker_bin, "rm", "-f", tmp_cid], check=False)
                with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
                    member = next((m for m in tf.getmembers() if m.isfile()), None)
                    if member is None:
                        raise RuntimeError(f"failed to extract protected file {target} from {runtime_info.image}")
                    extracted_fh = tf.extractfile(member)
                    assert extracted_fh is not None
                    host_file.write_bytes(extracted_fh.read())
                os.chmod(host_file, prot.mode)
            mounts.append(MountSpec(source=str(host_file.resolve()), target=target, read_only=True, is_volume=False))

    return tuple(mounts)


def extract_seed_workspace(
    image: str,
    workdir: str,
    dest_dir: Path,
    *,
    runtime_info: ImageRuntimeInfo | None = None,
    docker_bin: str = "docker",
) -> tuple[int, tuple[str, ...]]:
    """Extract `workdir` contents from the initial agent image to `dest_dir`.

    Preserves file permissions, executable bits, and symlinks, while substituting clean
    mountpoint placeholders for anti-cheat protected paths so host Git/PF worktrees remain
    readable and anti-cheat overlays mount cleanly on top.

    Returns `(extracted_entry_count, skipped_protected_relpaths)`.
    """
    info = runtime_info or inspect_image_runtime(image, workdir_fallback=workdir, docker_bin=docker_bin)
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    norm_wd = workdir.rstrip("/") or "/"
    wd_prefix = "/" if norm_wd == "/" else f"{norm_wd}/"

    ro_dir_relpaths: set[str] = set()
    ro_file_relpaths: set[str] = set()
    for prot in info.protected_paths:
        if prot.strategy == "ro_volume_dir":
            if prot.parent_dir.startswith(wd_prefix):
                ro_dir_relpaths.add(prot.parent_dir[len(wd_prefix) :].strip("/"))
        else:
            ro_file_relpaths.add(prot.relpath.strip("/"))

    tmp_cid = _run_docker(
        [docker_bin, "create", "--entrypoint", "/bin/sh", image, "-c", "true"],
        check=True,
    ).stdout.decode("utf-8").strip()

    try:
        cp_proc = _run_docker([docker_bin, "cp", f"{tmp_cid}:{norm_wd}/.", "-"], check=False)
    finally:
        _run_docker([docker_bin, "rm", "-f", tmp_cid], check=False)

    if cp_proc.returncode != 0:
        # WORKDIR may not exist yet in a bare image; keep empty dest_root.
        return 0, ()

    extracted_count = 0
    skipped_protected: list[str] = []
    dir_modes: list[tuple[Path, int]] = []

    with tarfile.open(fileobj=io.BytesIO(cp_proc.stdout), mode="r:*") as tf:
        for member in tf.getmembers():
            raw_name = member.name
            parts = [p for p in PurePosixPath(raw_name).parts if p not in ("", ".")]
            if not parts:
                continue
            if any(p == ".." for p in parts):
                raise ValueError(f"unsafe path in image tar stream: {raw_name!r}")
            rel_posix = "/".join(parts)

            # Skip contents under a `ro_volume_dir` anti-cheat overlay (create empty mountpoint dir).
            if any(rel_posix == rd or rel_posix.startswith(f"{rd}/") for rd in ro_dir_relpaths):
                if rel_posix not in ro_dir_relpaths:
                    skipped_protected.append(rel_posix)
                continue

            # Skip unreadable `ro_file_bind` files (create empty placeholder file below).
            if rel_posix in ro_file_relpaths:
                skipped_protected.append(rel_posix)
                continue

            target = dest_root / rel_posix
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                # Ensure host owner retains rwx during extraction; apply final mode bottom-up later.
                dir_modes.append((target, member.mode & 0o7777))
                extracted_count += 1
            elif member.issym():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(member.linkname, target)
                extracted_count += 1
            elif member.islnk():
                # Hard link inside workspace.
                link_parts = [p for p in PurePosixPath(member.linkname).parts if p not in ("", ".")]
                if not link_parts or any(p == ".." for p in link_parts):
                    continue
                link_src = dest_root / "/".join(link_parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                if link_src.exists():
                    os.link(link_src, target)
                    extracted_count += 1
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted_fh = tf.extractfile(member)
                if extracted_fh is None:
                    continue
                with target.open("wb") as out_fh:
                    shutil.copyfileobj(extracted_fh, out_fh)
                # Keep host-readable bit on non-protected regular files while preserving executable bits.
                file_mode = (member.mode & 0o7777) | 0o400
                os.chmod(target, file_mode)
                extracted_count += 1

    # Ensure mountpoints exist for every anti-cheat overlay (works cleanly for both Git & FUSE).
    for rd in sorted(ro_dir_relpaths):
        (dest_root / rd).mkdir(parents=True, exist_ok=True)
    for rf in sorted(ro_file_relpaths):
        placeholder = dest_root / rf
        placeholder.parent.mkdir(parents=True, exist_ok=True)
        if not placeholder.exists():
            placeholder.write_bytes(b"")
            os.chmod(placeholder, 0o644)

    # Apply directory modes bottom-up (keeping owner rwx so host Git/PF can traverse cleanly).
    for dpath, dmode in sorted(dir_modes, key=lambda item: len(item[0].parts), reverse=True):
        safe_mode = dmode | 0o700
        with contextlib.suppress(OSError):
            os.chmod(dpath, safe_mode)

    # If the container runs as a non-root UID different from host UID and WORKDIR was writable
    # by that user in the image (e.g., `chmod 1777 /app` in `rs-archive-clone`), preserve
    # world-writability on `dest_root` so the container's native USER can write inside WORKDIR.
    host_uid = os.getuid()
    if info.is_non_root and info.uid != host_uid and info.workdir_mode is not None:
        wd_uid = info.workdir_uid if info.workdir_uid is not None else 0
        wd_gid = info.workdir_gid if info.workdir_gid is not None else 0
        if is_dir_writable_by(info.workdir_mode, wd_uid, wd_gid, info.uid, info.gid):
            target_mode = 0o1777 if (info.workdir_mode & 0o1000) else 0o777
            os.chmod(dest_root, target_mode)

    return extracted_count, tuple(sorted(skipped_protected))


class AgentContainer:
    """Managed lifecycle wrapper for a Harbor Docker container (start / exec / stop / remove)."""

    def __init__(self, config: ContainerRunConfig, *, docker_bin: str = "docker") -> None:
        self.config = config
        self.docker_bin = docker_bin
        self.container_id: str | None = None
        self._running = False

    @property
    def name(self) -> str:
        return self.config.container_name

    def start(self) -> str:
        if self._running and self.container_id is not None:
            return self.container_id
        cmd = build_docker_run_args(self.config, docker_bin=self.docker_bin)
        proc = _run_docker(cmd, timeout_sec=60.0, check=True)
        self.container_id = proc.stdout.decode("utf-8").strip()
        self._running = True
        return self.container_id

    def exec(
        self,
        cmd: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | None = None,
        timeout_sec: float | None = None,
    ) -> ExecResult:
        if not self._running or not self.container_id:
            raise RuntimeError(f"container {self.name!r} is not running")

        docker_cmd: list[str] = [self.docker_bin, "exec"]
        if cwd is not None:
            docker_cmd.extend(["-w", cwd])
        if user is not None:
            docker_cmd.extend(["-u", user])
        if env:
            for key, value in sorted(env.items()):
                docker_cmd.extend(["-e", f"{key}={value}"])
        docker_cmd.append(self.container_id)
        if isinstance(cmd, str):
            docker_cmd.extend(["/bin/sh", "-c", cmd])
        else:
            docker_cmd.extend(list(cmd))

        started = time.monotonic()
        try:
            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                timeout=timeout_sec,
                check=False,
            )
            elapsed_ms = int((time.monotonic() - started) * 1000)
            return ExecResult(
                exit_code=proc.returncode,
                stdout=proc.stdout.decode("utf-8", errors="replace"),
                stderr=proc.stderr.decode("utf-8", errors="replace"),
                duration_ms=elapsed_ms,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return ExecResult(
                exit_code=124,
                stdout=out,
                stderr=err,
                duration_ms=elapsed_ms,
                timed_out=True,
            )

    def copy_to(self, tar_path: Path, container_dest: str = "/") -> None:
        """Stream a tar archive into the container via `docker cp - <cid>:<dest>`."""
        if not self.container_id:
            raise RuntimeError(f"container {self.name!r} has not been created")
        with tar_path.open("rb") as fh:
            proc = subprocess.run(
                [self.docker_bin, "cp", "-", f"{self.container_id}:{container_dest}"],
                stdin=fh,
                capture_output=True,
                check=False,
            )
        if proc.returncode != 0:
            raise DockerCommandError(
                [self.docker_bin, "cp", "-", f"{self.container_id}:{container_dest}"],
                proc.returncode,
                proc.stdout.decode("utf-8", errors="replace"),
                proc.stderr.decode("utf-8", errors="replace"),
            )

    def copy_from(self, container_src: str, host_dest_dir: Path) -> bool:
        """Copy a directory or file out of the container; returns False if missing."""
        if not self.container_id:
            raise RuntimeError(f"container {self.name!r} has not been created")
        host_dest_dir.mkdir(parents=True, exist_ok=True)
        proc = _run_docker(
            [self.docker_bin, "cp", f"{self.container_id}:{container_src}", str(host_dest_dir)],
            check=False,
        )
        return proc.returncode == 0

    def stop(self, timeout_sec: int = 5) -> None:
        if not self.container_id:
            return
        _run_docker([self.docker_bin, "stop", "-t", str(timeout_sec), self.container_id], check=False)
        self._running = False

    def remove(self, *, force: bool = True) -> None:
        if not self.container_id:
            return
        cmd = [self.docker_bin, "rm"]
        if force:
            cmd.append("-f")
        cmd.append(self.container_id)
        _run_docker(cmd, check=False)
        self._running = False
        self.container_id = None

    def __enter__(self) -> AgentContainer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove(force=True)


def generate_container_name(prefix: str, slug: str) -> str:
    """Generate a unique Docker-safe container name."""
    return f"{sanitize_tag_component(prefix)}-{sanitize_tag_component(slug)}-{uuid.uuid4().hex[:8]}"
