"""Harbor task specification, Dockerfile, and Multi-step-SWE (v1.4) parsers."""

from __future__ import annotations

import re
import shlex
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_WORKDIR = "/app"
DEFAULT_VERIFIER_MODE = "separate"
VALID_NETWORK_MODES: tuple[str, ...] = ("no-network", "public", "allowlist")
VALID_NETWORK_POLICIES: tuple[str, ...] = ("none", "task", "public")
DEFAULT_NETWORK_POLICY = "task"


def _normalize_network_mode(raw: Any) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip().lower()
    return cleaned or None


def _network_mode_allows_internet(mode: str) -> bool:
    """Map a normalized Harbor `network_mode` string to container internet access.

    ProvenanceFS runs the LLM client on the host (not inside the container), so
    `allowlist` (which in native Harbor exists solely to let an in-container harness
    reach its inference API while blocking public internet) resolves to `False`.
    """
    return mode == "public"


def resolve_spec_network_mode(spec: Any, role: str) -> str | None:
    """Return declared effective `network_mode` for `role` on real or duck-typed specs."""
    norm_role = role.strip().lower()
    if norm_role not in ("agent", "verifier"):
        raise ValueError(f"unsupported role for network resolution: {role!r} (expected 'agent' or 'verifier')")

    if isinstance(spec, HarborTaskSpec):
        return spec.agent_network_mode if norm_role == "agent" else spec.verifier_network_mode

    effective_fn = getattr(spec, "effective_network_mode", None)
    if callable(effective_fn):
        return _normalize_network_mode(effective_fn(norm_role))

    env = getattr(spec, "environment", None)
    env_mode = _normalize_network_mode(getattr(env, "network_mode", None)) if env is not None else None
    if norm_role == "agent":
        direct = _normalize_network_mode(getattr(spec, "agent_network_mode", None))
        if direct is not None:
            return direct
        agent_cfg = getattr(spec, "agent", None)
        agent_mode = _normalize_network_mode(getattr(agent_cfg, "network_mode", None)) if agent_cfg is not None else None
        return agent_mode if agent_mode is not None else env_mode

    direct = _normalize_network_mode(getattr(spec, "verifier_network_mode", None))
    if direct is not None:
        return direct
    ver_cfg = getattr(spec, "verifier", None)
    ver_env = getattr(ver_cfg, "environment", None) if ver_cfg is not None else None
    ver_mode = _normalize_network_mode(getattr(ver_env, "network_mode", None)) if ver_env is not None else None
    return ver_mode if ver_mode is not None else env_mode


def resolve_spec_allow_internet(
    spec: Any,
    role: str,
    *,
    network_policy: str = DEFAULT_NETWORK_POLICY,
    allow_internet: bool | None = None,
) -> bool:
    """Resolve effective Docker `allow_internet` boolean for `role` (`"agent"` or `"verifier"`).

    Works identically on `HarborTaskSpec` and duck-typed `SimpleNamespace` test specs.

    Contract:
    - Explicit `allow_internet=True/False` always overrides `network_policy`.
    - `network_policy="none"` keeps containers offline (`False`).
    - `network_policy="public"` enables internet (`True`).
    - `network_policy="task"` follows Harbor's native role-aware declarations with
      `"public" -> True`, `"no-network" -> False`, `"allowlist" -> False`:
      * `role == "agent"`: `[agent].network_mode` -> `[environment].network_mode`
        -> `[environment].allow_internet` -> `True` (Harbor native default).
      * `role == "verifier"`: `[verifier.environment].network_mode`
        -> `[verifier.environment].allow_internet` -> `[environment].network_mode`
        -> `[environment].allow_internet` -> `True` (Harbor native default).
    """
    norm_role = role.strip().lower()
    if norm_role not in ("agent", "verifier"):
        raise ValueError(f"unsupported role for network resolution: {role!r} (expected 'agent' or 'verifier')")

    norm_policy = network_policy.strip().lower()
    if norm_policy not in VALID_NETWORK_POLICIES:
        raise ValueError(
            f"unsupported network_policy: {network_policy!r} (expected one of {VALID_NETWORK_POLICIES})"
        )

    if not isinstance(spec, HarborTaskSpec):
        custom_resolver = getattr(spec, "resolve_allow_internet", None)
        if callable(custom_resolver):
            return bool(custom_resolver(norm_role, network_policy=norm_policy, allow_internet=allow_internet))

    if allow_internet is not None:
        return bool(allow_internet)
    if norm_policy == "none":
        return False
    if norm_policy == "public":
        return True

    # network_policy == "task"
    env = getattr(spec, "environment", None)
    env_mode = _normalize_network_mode(getattr(env, "network_mode", None)) if env is not None else None
    env_allow = getattr(env, "allow_internet", None) if env is not None else None

    if norm_role == "agent":
        agent_cfg = getattr(spec, "agent", None)
        agent_mode = _normalize_network_mode(getattr(agent_cfg, "network_mode", None)) if agent_cfg is not None else None
        if agent_mode is not None:
            return _network_mode_allows_internet(agent_mode)
        if not isinstance(spec, HarborTaskSpec):
            direct_agent = _normalize_network_mode(getattr(spec, "agent_network_mode", None))
            if direct_agent is not None:
                return _network_mode_allows_internet(direct_agent)
        if env_mode is not None:
            return _network_mode_allows_internet(env_mode)
        if env_allow is not None:
            return bool(env_allow)
        return True

    # role == "verifier"
    ver_cfg = getattr(spec, "verifier", None)
    ver_env = getattr(ver_cfg, "environment", None) if ver_cfg is not None else None
    ver_mode = _normalize_network_mode(getattr(ver_env, "network_mode", None)) if ver_env is not None else None
    if ver_mode is not None:
        return _network_mode_allows_internet(ver_mode)
    ver_allow = getattr(ver_env, "allow_internet", None) if ver_env is not None else None
    if ver_allow is not None:
        return bool(ver_allow)
    if not isinstance(spec, HarborTaskSpec):
        direct_ver = _normalize_network_mode(getattr(spec, "verifier_network_mode", None))
        if direct_ver is not None:
            return _network_mode_allows_internet(direct_ver)
    if env_mode is not None:
        return _network_mode_allows_internet(env_mode)
    if env_allow is not None:
        return bool(env_allow)
    return True

_DOCKER_INSTRUCTION_RE = re.compile(r"^([A-Za-z]+)\s+(.*)$")
_USERADD_UID_RE = re.compile(r"(?:--uid|-u)\s*=?\s*(\d+)")
_USERADD_GID_RE = re.compile(r"(?:--gid|-g)\s*=?\s*(\d+)")
_CHMOD_RESTRICTED_RE = re.compile(
    r"\bchmod\s+(?:-[A-Za-z]+\s+)*"
    r"(?P<mode>0?[01][01][01]|0?[01][01][0-7]|a-r|o-r|go-r(?:wx)?)\s+"
    r"(?P<targets>[^\n&;|]+)"
)


def _normalize_posix_abs(path: str) -> str:
    """Normalize a POSIX absolute path without stripping the leading slash."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"invalid POSIX path: {path!r}")
    cleaned = path.strip()
    if not cleaned.startswith("/"):
        raise ValueError(f"expected absolute POSIX path, got: {path!r}")
    parts: list[str] = []
    for part in PurePosixPath(cleaned).parts:
        if part in ("/", "", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
        else:
            parts.append(part)
    return "/" + "/".join(parts)


@dataclass(frozen=True, slots=True)
class ArtifactSpec:
    """Single declared artifact in `task.toml` (supports string or object syntax)."""

    source: str
    destination: str | None = None
    exclude: tuple[str, ...] = ()
    service: str | None = None
    trailing_slash: bool = False

    def __post_init__(self) -> None:
        normalized = _normalize_posix_abs(self.source)
        object.__setattr__(self, "source", normalized)
        if self.destination is not None:
            dest = self.destination.strip()
            if not dest:
                object.__setattr__(self, "destination", None)
            elif dest.startswith("/"):
                object.__setattr__(self, "destination", _normalize_posix_abs(dest))
            else:
                # Relative staging path under host artifacts directory (e.g., "workspace").
                rel_parts = [p for p in PurePosixPath(dest).parts if p not in ("", ".")]
                if any(p == ".." for p in rel_parts):
                    raise ValueError(f"artifact destination escapes staging root: {self.destination!r}")
                object.__setattr__(self, "destination", "/".join(rel_parts))
        cleaned_excludes = tuple(str(p).strip() for p in self.exclude if str(p).strip())
        object.__setattr__(self, "exclude", cleaned_excludes)

    @property
    def target_path(self) -> str:
        """Absolute path where this artifact lands inside the verifier container."""
        if self.destination is not None and self.destination.startswith("/"):
            return self.destination
        return self.source

    @property
    def staging_relpath(self) -> str:
        """Relative path inside a host staging directory."""
        if self.destination is not None and not self.destination.startswith("/"):
            return self.destination
        stripped = self.target_path.lstrip("/")
        return stripped or "_root"

    @classmethod
    def from_toml(cls, entry: str | dict[str, Any]) -> ArtifactSpec:
        """Parse either a string path or `{source, destination, exclude, service}` object."""
        if isinstance(entry, str):
            raw = entry.strip()
            return cls(source=raw, trailing_slash=raw.endswith("/"))
        if isinstance(entry, dict):
            raw_source = entry.get("source")
            if not isinstance(raw_source, str) or not raw_source.strip():
                raise ValueError(f"artifact object requires non-empty string 'source': {entry!r}")
            raw_dest = entry.get("destination")
            if raw_dest is not None and not isinstance(raw_dest, str):
                raise ValueError(f"artifact 'destination' must be string or null: {entry!r}")
            raw_exclude = entry.get("exclude", ())
            if isinstance(raw_exclude, str):
                exclude_tuple = (raw_exclude,)
            elif isinstance(raw_exclude, (list, tuple)):
                exclude_tuple = tuple(str(x) for x in raw_exclude)
            else:
                raise ValueError(f"artifact 'exclude' must be list of strings: {entry!r}")
            raw_service = entry.get("service")
            service = str(raw_service) if raw_service is not None else None
            return cls(
                source=raw_source.strip(),
                destination=raw_dest,
                exclude=exclude_tuple,
                service=service,
                trailing_slash=raw_source.strip().endswith("/"),
            )
        raise ValueError(f"unsupported artifact entry type {type(entry).__name__}: {entry!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "destination": self.destination,
            "exclude": list(self.exclude),
            "service": self.service,
            "target_path": self.target_path,
        }


@dataclass(frozen=True, slots=True)
class EnvironmentSpec:
    """Resource and runtime configuration from `[environment]` or `[verifier.environment]`."""

    cpus: float = 1.0
    memory_mb: int = 2048
    storage_mb: int = 10240
    gpus: int = 0
    build_timeout_sec: float = 600.0
    allow_internet: bool | None = None
    network_mode: str | None = None
    workdir: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_toml(cls, data: dict[str, Any] | None) -> EnvironmentSpec:
        d = dict(data or {})
        raw_allow = d.get("allow_internet")
        allow_internet = bool(raw_allow) if raw_allow is not None else None
        raw_net = d.get("network_mode")
        network_mode = _normalize_network_mode(raw_net)
        raw_workdir = d.get("workdir")
        workdir = _normalize_posix_abs(str(raw_workdir)) if raw_workdir else None
        raw_env = d.get("env") or {}
        env = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, dict) else {}
        return cls(
            cpus=float(d.get("cpus", 1.0)),
            memory_mb=int(d.get("memory_mb", 2048)),
            storage_mb=int(d.get("storage_mb", 10240)),
            gpus=int(d.get("gpus", 0)),
            build_timeout_sec=float(d.get("build_timeout_sec", 600.0)),
            allow_internet=allow_internet,
            network_mode=network_mode,
            workdir=workdir,
            env=env,
            raw=d,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpus": self.cpus,
            "memory_mb": self.memory_mb,
            "storage_mb": self.storage_mb,
            "gpus": self.gpus,
            "build_timeout_sec": self.build_timeout_sec,
            "allow_internet": self.allow_internet,
            "network_mode": self.network_mode,
            "workdir": self.workdir,
            "env": dict(self.env),
        }


@dataclass(frozen=True, slots=True)
class VerifierSpec:
    """Verifier configuration from `[verifier]`."""

    timeout_sec: float = 600.0
    environment_mode: str = DEFAULT_VERIFIER_MODE
    env: dict[str, str] = field(default_factory=dict)
    environment: EnvironmentSpec | None = None

    @classmethod
    def from_toml(cls, data: dict[str, Any] | None) -> VerifierSpec:
        d = dict(data or {})
        raw_env = d.get("env") or {}
        env = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, dict) else {}
        raw_ver_env = d.get("environment")
        ver_env = EnvironmentSpec.from_toml(raw_ver_env) if isinstance(raw_ver_env, dict) else None
        return cls(
            timeout_sec=float(d.get("timeout_sec", 600.0)),
            environment_mode=str(d.get("environment_mode", DEFAULT_VERIFIER_MODE)),
            env=env,
            environment=ver_env,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "timeout_sec": self.timeout_sec,
            "environment_mode": self.environment_mode,
            "env": dict(self.env),
            "environment": self.environment.to_dict() if self.environment is not None else None,
        }


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """Agent runtime configuration from `[agent]`."""

    timeout_sec: float = 3600.0
    network_mode: str | None = None

    @classmethod
    def from_toml(cls, data: dict[str, Any] | None) -> AgentSpec:
        d = dict(data or {})
        return cls(
            timeout_sec=float(d.get("timeout_sec", 3600.0)),
            network_mode=_normalize_network_mode(d.get("network_mode")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "timeout_sec": self.timeout_sec,
            "network_mode": self.network_mode,
        }


@dataclass(frozen=True, slots=True)
class MultiStepSpec:
    """Single step definition for Multi-step-SWE (`schema_version = "1.4"`)."""

    index: int
    name: str
    step_dir: Path
    instruction_path: Path | None = None
    tests_dir: Path | None = None
    tests_dockerfile: Path | None = None
    solution_dir: Path | None = None
    workdir_dir: Path | None = None
    agent_timeout_sec: float | None = None
    verifier_timeout_sec: float | None = None
    min_reward: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def solution_script(self) -> Path | None:
        if self.solution_dir is None:
            return None
        candidate = self.solution_dir / "solve.sh"
        return candidate if candidate.is_file() else None

    def read_instruction(self) -> str:
        if self.instruction_path is not None and self.instruction_path.is_file():
            return self.instruction_path.read_text(encoding="utf-8")
        return ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "step_dir": str(self.step_dir),
            "instruction_path": str(self.instruction_path) if self.instruction_path else None,
            "tests_dir": str(self.tests_dir) if self.tests_dir else None,
            "tests_dockerfile": str(self.tests_dockerfile) if self.tests_dockerfile else None,
            "solution_dir": str(self.solution_dir) if self.solution_dir else None,
            "solution_script": str(self.solution_script) if self.solution_script else None,
            "workdir_dir": str(self.workdir_dir) if self.workdir_dir else None,
            "agent_timeout_sec": self.agent_timeout_sec,
            "verifier_timeout_sec": self.verifier_timeout_sec,
            "min_reward": self.min_reward,
        }


HarborStepSpec = MultiStepSpec


@dataclass(frozen=True, slots=True)
class MultiStepConfig:
    """Container for Multi-step-SWE (`schema_version = "1.4"`) multi-step configuration."""

    reward_strategy: str = "mean"
    steps: tuple[MultiStepSpec, ...] = ()

    def __len__(self) -> int:
        return len(self.steps)

    @property
    def step_names(self) -> tuple[str, ...]:
        return tuple(step.name for step in self.steps)

    def get_step(self, name: str) -> MultiStepSpec:
        for step in self.steps:
            if step.name == name:
                return step
        raise KeyError(f"step not found: {name!r}")

    def get_step_by_index(self, step_index: int) -> MultiStepSpec:
        """Return a step by its 1-based `index`."""
        if isinstance(step_index, bool) or not isinstance(step_index, int):
            raise TypeError(f"step_index must be an int, got {type(step_index).__name__}")
        if step_index < 1 or step_index > len(self.steps):
            raise IndexError(f"step_index out of range: {step_index} (valid: 1..{len(self.steps)})")
        for step in self.steps:
            if step.index == step_index:
                return step
        return self.steps[step_index - 1]

    def resolve_step(
        self,
        *,
        step_name: str | None = None,
        step_index: int | None = None,
    ) -> MultiStepSpec:
        """Unambiguously resolve a step by `step_name` and/or 1-based `step_index`."""
        if step_name is None and step_index is None:
            raise ValueError("must provide at least one of step_name or step_index")
        by_name = self.get_step(step_name) if step_name is not None else None
        by_index = self.get_step_by_index(step_index) if step_index is not None else None
        if by_name is not None and by_index is not None:
            if by_name.name != by_index.name or by_name.index != by_index.index:
                raise ValueError(
                    f"ambiguous step lookup: step_name={step_name!r} (index {by_name.index}) "
                    f"does not match step_index={step_index} ({by_index.name!r})"
                )
            return by_name
        return by_name if by_name is not None else by_index  # type: ignore[return-value]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward_strategy": self.reward_strategy,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass(frozen=True, slots=True)
class DockerfileMeta:
    """Static metadata extracted from the final build stage of a Dockerfile."""

    workdir: str = DEFAULT_WORKDIR
    user: str | None = None
    user_uid: int | None = None
    user_gid: int | None = None
    base_image: str | None = None
    restricted_paths: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "workdir": self.workdir,
            "user": self.user,
            "user_uid": self.user_uid,
            "user_gid": self.user_gid,
            "base_image": self.base_image,
            "restricted_paths": list(self.restricted_paths),
        }


def _join_dockerfile_lines(text: str) -> list[str]:
    """Join backslash-continued Dockerfile instructions and strip full-line comments."""
    logical_lines: list[str] = []
    buf: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if stripped.startswith("#"):
            # Comment inside a line continuation block is ignored by Dockerfile syntax.
            continue
        if stripped.endswith("\\"):
            buf.append(stripped[:-1].rstrip())
        else:
            buf.append(stripped)
            logical_lines.append(" ".join(part for part in buf if part))
            buf.clear()
    if buf:
        logical_lines.append(" ".join(part for part in buf if part))
    return logical_lines


def _parse_user_spec(raw_user: str) -> tuple[str, int | None, int | None]:
    """Parse Dockerfile USER argument (`name`, `uid`, `uid:gid`, `name:group`)."""
    spec = raw_user.strip().strip('"').strip("'")
    if ":" in spec:
        user_part, group_part = spec.split(":", 1)
    else:
        user_part, group_part = spec, None
    uid = int(user_part) if user_part.isdigit() else None
    gid = int(group_part) if group_part and group_part.isdigit() else None
    return spec, uid, gid


def parse_dockerfile(dockerfile_path: Path) -> DockerfileMeta:
    """Statically parse the final stage of a Dockerfile for WORKDIR, USER, and chmod hints."""
    text = dockerfile_path.read_text(encoding="utf-8")
    lines = _join_dockerfile_lines(text)

    workdir = DEFAULT_WORKDIR
    has_workdir = False
    user: str | None = None
    user_uid: int | None = None
    user_gid: int | None = None
    base_image: str | None = None
    known_user_ids: dict[str, tuple[int | None, int | None]] = {"root": (0, 0)}
    restricted_paths: list[str] = []

    for line in lines:
        match = _DOCKER_INSTRUCTION_RE.match(line)
        if not match:
            continue
        instr = match.group(1).upper()
        arg = match.group(2).strip()

        if instr == "FROM":
            # Multi-stage Dockerfile: reset final-stage state on every FROM.
            tokens = arg.split()
            image_token = next((t for t in tokens if not t.startswith("--")), None)
            base_image = image_token
            workdir = DEFAULT_WORKDIR
            has_workdir = False
            user = None
            user_uid = None
            user_gid = None
            known_user_ids = {"root": (0, 0)}
            restricted_paths = []
        elif instr == "WORKDIR":
            raw_dir = arg.strip().strip('"').strip("'")
            if raw_dir.startswith("/"):
                workdir = _normalize_posix_abs(raw_dir)
            else:
                base = workdir if has_workdir else "/"
                workdir = _normalize_posix_abs(f"{base.rstrip('/')}/{raw_dir}")
            has_workdir = True
        elif instr == "USER":
            parsed_user, uid, gid = _parse_user_spec(arg)
            user = parsed_user
            user_uid = uid
            user_gid = gid
            if user_uid is None:
                user_name = parsed_user.split(":", 1)[0]
                if user_name in known_user_ids:
                    known_uid, known_gid = known_user_ids[user_name]
                    user_uid = known_uid
                    if user_gid is None:
                        user_gid = known_gid
        elif instr == "RUN":
            # Detect `useradd`/`adduser` UID definitions for static resolution.
            for subcmd in re.split(r"&&|\|\||;", arg):
                subcmd_s = subcmd.strip()
                if re.search(r"\b(?:useradd|adduser)\b", subcmd_s):
                    uid_m = _USERADD_UID_RE.search(subcmd_s)
                    gid_m = _USERADD_GID_RE.search(subcmd_s)
                    if uid_m:
                        try:
                            toks = shlex.split(subcmd_s)
                        except ValueError:
                            toks = subcmd_s.split()
                        # Username is typically the final positional argument.
                        uname = next(
                            (t for t in reversed(toks) if not t.startswith("-") and not t.isdigit()),
                            None,
                        )
                        if uname and uname not in ("useradd", "adduser"):
                            known_user_ids[uname] = (
                                int(uid_m.group(1)),
                                int(gid_m.group(1)) if gid_m else int(uid_m.group(1)),
                            )
            # Detect static execute-only / unreadable anti-cheat chmod paths.
            for cm in _CHMOD_RESTRICTED_RE.finditer(arg):
                raw_targets = cm.group("targets").strip()
                try:
                    target_toks = shlex.split(raw_targets)
                except ValueError:
                    target_toks = raw_targets.split()
                for tok in target_toks:
                    if tok.startswith("/") and tok not in restricted_paths:
                        restricted_paths.append(_normalize_posix_abs(tok))

    return DockerfileMeta(
        workdir=workdir,
        user=user,
        user_uid=user_uid,
        user_gid=user_gid,
        base_image=base_image,
        restricted_paths=tuple(restricted_paths),
    )


@dataclass(frozen=True, slots=True)
class HarborTaskSpec:
    """Complete parsed Harbor task specification (TB 4.0 and Multi-step-SWE v1.4)."""

    task_dir: Path
    slug: str
    name: str
    version: str | None
    schema_version: str
    instruction_path: Path | None
    instruction_text: str
    artifacts: tuple[ArtifactSpec, ...]
    environment: EnvironmentSpec
    verifier: VerifierSpec
    agent: AgentSpec
    metadata: dict[str, Any]
    agent_dockerfile: Path
    verifier_dockerfile: Path | None
    solution_script: Path | None
    dockerfile_meta: DockerfileMeta
    workdir: str
    multi_step: MultiStepConfig | None = None

    @property
    def is_multi_step(self) -> bool:
        return self.multi_step is not None and len(self.multi_step.steps) > 0

    @property
    def effective_verifier_environment(self) -> EnvironmentSpec:
        return self.verifier.environment or self.environment

    @property
    def agent_network_mode(self) -> str | None:
        """Declared effective network mode for the agent container.

        Inherits `[environment].network_mode` when `[agent].network_mode` is omitted.
        """
        if self.agent.network_mode is not None:
            return self.agent.network_mode
        return self.environment.network_mode

    @property
    def verifier_network_mode(self) -> str | None:
        """Declared effective network mode for the verifier container.

        Inherits `[environment].network_mode` when `[verifier.environment].network_mode` is omitted.
        """
        if self.verifier.environment is not None and self.verifier.environment.network_mode is not None:
            return self.verifier.environment.network_mode
        return self.environment.network_mode

    def effective_network_mode(self, role: str) -> str | None:
        """Return declared effective `network_mode` for `role` (`"agent"` or `"verifier"`)."""
        norm_role = role.strip().lower()
        if norm_role == "agent":
            return self.agent_network_mode
        if norm_role == "verifier":
            return self.verifier_network_mode
        raise ValueError(f"unsupported role for network resolution: {role!r} (expected 'agent' or 'verifier')")

    def resolve_allow_internet(
        self,
        role: str,
        *,
        network_policy: str = DEFAULT_NETWORK_POLICY,
        allow_internet: bool | None = None,
    ) -> bool:
        """Resolve effective Docker `allow_internet` boolean for `role` (`"agent"` or `"verifier"`).

        Contract:
        - Explicit `allow_internet=True/False` always overrides `network_policy`.
        - `network_policy="none"` keeps containers offline (`False`), even on `"public"` tasks.
        - `network_policy="public"` enables internet (`True`).
        - Default `network_policy="task"` honors Harbor's native role-aware declarations:
          `"public" -> True`, `"no-network" -> False`, `"allowlist" -> False` (host-driven LLM);
          role-specific overrides take precedence over `[environment]`, and omitted fields default
          to `True` (Harbor's native default).
        """
        return resolve_spec_allow_internet(
            self,
            role,
            network_policy=network_policy,
            allow_internet=allow_internet,
        )

    def get_step(
        self,
        step_name: str | None = None,
        *,
        step_index: int | None = None,
    ) -> MultiStepSpec:
        """Resolve a step on a multi-step task by `step_name` and/or 1-based `step_index`."""
        if not self.is_multi_step or self.multi_step is None:
            raise ValueError(f"task {self.slug!r} is not a multi-step task")
        return self.multi_step.resolve_step(step_name=step_name, step_index=step_index)

    def get_step_by_index(self, step_index: int) -> MultiStepSpec:
        """Resolve a step on a multi-step task by its 1-based `step_index`."""
        if not self.is_multi_step or self.multi_step is None:
            raise ValueError(f"task {self.slug!r} is not a multi-step task")
        return self.multi_step.get_step_by_index(step_index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_dir": str(self.task_dir),
            "slug": self.slug,
            "name": self.name,
            "version": self.version,
            "schema_version": self.schema_version,
            "instruction_path": str(self.instruction_path) if self.instruction_path else None,
            "artifacts": [a.to_dict() for a in self.artifacts],
            "environment": self.environment.to_dict(),
            "verifier": self.verifier.to_dict(),
            "agent": self.agent.to_dict(),
            "agent_network_mode": self.agent_network_mode,
            "verifier_network_mode": self.verifier_network_mode,
            "metadata": dict(self.metadata),
            "agent_dockerfile": str(self.agent_dockerfile),
            "verifier_dockerfile": str(self.verifier_dockerfile) if self.verifier_dockerfile else None,
            "solution_script": str(self.solution_script) if self.solution_script else None,
            "dockerfile_meta": self.dockerfile_meta.to_dict(),
            "workdir": self.workdir,
            "multi_step": self.multi_step.to_dict() if self.multi_step else None,
        }


def parse_task_toml(task_toml_path: Path) -> dict[str, Any]:
    """Parse `task.toml` via stdlib `tomllib`."""
    with task_toml_path.open("rb") as fh:
        data = tomllib.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"task.toml did not decode to a table: {task_toml_path}")
    return data


def _parse_multi_step(task_dir: Path, toml_data: dict[str, Any]) -> MultiStepConfig | None:
    raw_steps = toml_data.get("steps")
    schema_version = str(toml_data.get("schema_version", "1.0"))
    if not raw_steps and schema_version != "1.4":
        return None
    steps_list = raw_steps if isinstance(raw_steps, list) else []
    parsed_steps: list[MultiStepSpec] = []
    steps_root = task_dir / "steps"

    for idx, entry in enumerate(steps_list, start=1):
        if not isinstance(entry, dict) or not entry.get("name"):
            raise ValueError(f"invalid [[steps]] entry #{idx} in {task_dir / 'task.toml'}: {entry!r}")
        step_name = str(entry["name"])
        step_dir = steps_root / step_name
        instr = step_dir / "instruction.md"
        tests_dir = step_dir / "tests"
        tests_df = tests_dir / "Dockerfile"
        sol_dir = step_dir / "solution"
        wd_dir = step_dir / "workdir"

        agent_cfg = entry.get("agent") if isinstance(entry.get("agent"), dict) else {}
        verifier_cfg = entry.get("verifier") if isinstance(entry.get("verifier"), dict) else {}
        agent_timeout = float(agent_cfg["timeout_sec"]) if "timeout_sec" in agent_cfg else None
        verifier_timeout = float(verifier_cfg["timeout_sec"]) if "timeout_sec" in verifier_cfg else None
        raw_min = entry.get("min_reward")
        min_reward = float(raw_min) if raw_min is not None else None

        parsed_steps.append(
            MultiStepSpec(
                index=idx,
                name=step_name,
                step_dir=step_dir,
                instruction_path=instr if instr.is_file() else None,
                tests_dir=tests_dir if tests_dir.is_dir() else None,
                tests_dockerfile=tests_df if tests_df.is_file() else None,
                solution_dir=sol_dir if sol_dir.is_dir() else None,
                workdir_dir=wd_dir if wd_dir.is_dir() else None,
                agent_timeout_sec=agent_timeout,
                verifier_timeout_sec=verifier_timeout,
                min_reward=min_reward,
                raw=dict(entry),
            )
        )

    strategy = str(toml_data.get("multi_step_reward_strategy", "mean"))
    return MultiStepConfig(reward_strategy=strategy, steps=tuple(parsed_steps))


def load_task_spec(task_dir: Path | str) -> HarborTaskSpec:
    """Load and validate a Harbor task directory (`task.toml`, Dockerfiles, instructions)."""
    root = Path(task_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Harbor task directory not found: {root}")

    task_toml_path = root / "task.toml"
    if not task_toml_path.is_file():
        raise FileNotFoundError(f"task.toml not found in {root}")

    data = parse_task_toml(task_toml_path)
    schema_version = str(data.get("schema_version", "1.0"))

    task_section = data.get("task") if isinstance(data.get("task"), dict) else {}
    slug = root.name
    name = str(task_section.get("name") or slug)
    raw_version = task_section.get("version")
    version = str(raw_version) if raw_version is not None else None

    raw_artifacts = data.get("artifacts", ())
    if not isinstance(raw_artifacts, list):
        raise ValueError(f"top-level 'artifacts' must be a list in {task_toml_path}")
    artifacts = tuple(ArtifactSpec.from_toml(item) for item in raw_artifacts)

    environment = EnvironmentSpec.from_toml(data.get("environment"))
    verifier = VerifierSpec.from_toml(data.get("verifier"))
    agent = AgentSpec.from_toml(data.get("agent"))
    metadata = dict(data.get("metadata") or {})

    agent_dockerfile = root / "environment" / "Dockerfile"
    if not agent_dockerfile.is_file():
        raise FileNotFoundError(f"agent Dockerfile not found: {agent_dockerfile}")
    dockerfile_meta = parse_dockerfile(agent_dockerfile)

    verifier_dockerfile_candidate = root / "tests" / "Dockerfile"
    verifier_dockerfile = verifier_dockerfile_candidate if verifier_dockerfile_candidate.is_file() else None

    solution_candidate = root / "solution" / "solve.sh"
    solution_script = solution_candidate if solution_candidate.is_file() else None

    instruction_candidate = root / "instruction.md"
    instruction_path = instruction_candidate if instruction_candidate.is_file() else None
    instruction_text = instruction_path.read_text(encoding="utf-8") if instruction_path else ""

    workdir = environment.workdir or dockerfile_meta.workdir or DEFAULT_WORKDIR
    multi_step = _parse_multi_step(root, data)

    return HarborTaskSpec(
        task_dir=root,
        slug=slug,
        name=name,
        version=version,
        schema_version=schema_version,
        instruction_path=instruction_path,
        instruction_text=instruction_text,
        artifacts=artifacts,
        environment=environment,
        verifier=verifier,
        agent=agent,
        metadata=metadata,
        agent_dockerfile=agent_dockerfile,
        verifier_dockerfile=verifier_dockerfile,
        solution_script=solution_script,
        dockerfile_meta=dockerfile_meta,
        workdir=workdir,
        multi_step=multi_step,
    )
