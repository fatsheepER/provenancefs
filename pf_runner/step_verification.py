"""Shared submission snapshot sealing, identity binding, isolated verification, and receipt ledger module.

Part of the A0/A2 shared step-lifecycle architecture (`TB4-R3-7.2` / NOTE-579):
- Unifies directory manifest & digest (`pf.manifest.v1`) across first export, resume,
  pre-verify, post-verify, and offline ledger auditing, while recognizing legacy
  `legacy.trunk_gate.v0` and `legacy.harbor_artifacts.v0` digests and distinguishing
  benign read-only sealing permission changes from tampering.
- Binds `(run_id, task_slug, step_index, step_name, submission_type, generation,
  manifest_algorithm, manifest_digest, verifier_image, verifier_config_digest)` (plus
  `bound_trunk_version` and `acceptance_epoch` for N=3) into a cryptographic identity.
- Publishes versioned immutable submission generations under `<step_root>/submissions/<NNN>/`
  via temp staging + manifest + post-write verification + fsync + atomic rename, while
  maintaining a backward-compatible read path (`<step_root>/workspace` or legacy export dir).
- Saves every verification attempt under `<verifier_root>/attempts/<AAA>/` (preserving all
  attempt logs), executes the verifier strictly against an isolated temporary copy so sealed
  artifacts are never mutated, and commits `<verifier_root>/current.json` atomically last.
- Enforces strict score reuse: reuse ONLY when BOTH identity and live snapshot files match;
  re-verify only when snapshot is intact but receipt is missing/mismatched; rebuild ONLY from
  a verifiable immutable original source (e.g., Git commit SHA / PF publication) when snapshot
  is corrupted; quarantine old score + emit Warning + mark pending/unverified when unrebuildable
  (NEVER backfill an earlier submission from a later workspace, and NEVER hard-block `--resume`).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import stat
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pf_plugins.harbor.artifacts import (
    LEGACY_MANIFEST_ALGORITHM_HARBOR_V0,
    LEGACY_MANIFEST_ALGORITHM_TRUNK_GATE_V0,
    MANIFEST_ALGORITHM_V1,
    MANIFEST_SCHEMA_VERSION,
    DirectoryManifest,
    DirectoryManifestEntry,
    ManifestVerificationResult,
    build_workspace_manifest,
    classify_permission_change,
    compute_legacy_harbor_manifest_digest,
    compute_legacy_trunk_gate_manifest_digest,
    compute_workspace_manifest_digest,
    rmtree_force,
    seal_tree_readonly,
    unseal_tree_writable,
    verify_workspace_manifest,
)
from pf_plugins.harbor.docker import verifier_image_tag
from pf_plugins.harbor.results import CtrfTestCase, VerificationResult
from pf_plugins.harbor.spec import DEFAULT_NETWORK_POLICY, HarborTaskSpec, MultiStepSpec
from pf_runner.contracts import (
    VERIFIER_DIRNAME,
    IntegrityWarning,
    SubmissionType,
    build_multi_step_summary,
    normalize_step_result,
    resolve_submission_type,
    step_submission_type,
    utc_now_iso,
    valid_step_reward,
)
from pf_runner.trunk_gate import diff_workspace_manifests

SUBMISSION_META_SCHEMA_VERSION = "pf.submission_meta.v1"
RECEIPT_SCHEMA_VERSION = "pf.verification_receipt.v1"
CURRENT_POINTER_SCHEMA_VERSION = "pf.verification_current.v1"
QUARANTINE_SCHEMA_VERSION = "pf.verification_quarantine.v1"

SUBMISSIONS_DIRNAME = "submissions"
ATTEMPTS_DIRNAME = "attempts"
QUARANTINED_DIRNAME = "quarantined"
MANIFEST_FILENAME = "manifest.json"
SUBMISSION_META_FILENAME = "submission.json"
RECEIPT_FILENAME = "receipt.json"
CURRENT_POINTER_FILENAME = "current.json"
VERIFICATION_JSON_FILENAME = "verification.json"
SUBMISSION_STAGING_PREFIX = ".submission.tmp."
VERIFICATION_PENDING_STATUS = "verification_pending"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_canonical(obj: Any) -> str:
    return f"sha256:{hashlib.sha256(_canonical_json(obj).encode('utf-8')).hexdigest()}"


def _fsync_dir(path: Path) -> None:
    if not path.is_dir():
        return
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    fd: int | None = None
    try:
        fd = os.open(path, flags)
        os.fsync(fd)
    except OSError:
        pass
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)


def _fsync_file(path: Path) -> None:
    if not path.is_file() or path.is_symlink():
        return
    fd: int | None = None
    try:
        fd = os.open(path, os.O_RDONLY)
        os.fsync(fd)
    except OSError:
        pass
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)


def _fsync_tree(root: Path) -> None:
    """Recursively fsync regular files and directories under `root` (best-effort on special FS)."""
    resolved = Path(root)
    if not resolved.exists():
        return
    if resolved.is_file() and not resolved.is_symlink():
        _fsync_file(resolved)
        return
    dirs: list[Path] = []
    for dirpath, _dirnames, filenames in os.walk(resolved, followlinks=False):
        cur = Path(dirpath)
        dirs.append(cur)
        for fname in filenames:
            _fsync_file(cur / fname)
    for d in reversed(dirs):
        _fsync_dir(d)


def _atomic_write_json_fsync(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            with contextlib.suppress(OSError):
                os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _parse_verification_result(raw: Mapping[str, Any] | None) -> VerificationResult | None:
    if not isinstance(raw, Mapping):
        return None
    if raw.get("reward") is not None and not valid_step_reward(True, raw["reward"]):
        return None
    try:
        ctrf_tests_raw = raw.get("ctrf_tests") or ()
        ctrf_tests = tuple(
            CtrfTestCase(
                name=str(tc.get("name") or ""),
                status=str(tc.get("status") or ""),
                duration_ms=float(tc["duration_ms"]) if tc.get("duration_ms") is not None else None,
                message=str(tc.get("message") or ""),
            )
            for tc in ctrf_tests_raw
            if isinstance(tc, Mapping)
        )
        return VerificationResult(
            reward=float(raw["reward"]) if raw.get("reward") is not None else None,
            verified=raw.get("verified") is True,
            exit_code=int(raw.get("exit_code") or 0),
            timed_out=bool(raw.get("timed_out")),
            ctrf_passed=int(raw.get("ctrf_passed") or 0),
            ctrf_failed=int(raw.get("ctrf_failed") or 0),
            ctrf_skipped=int(raw.get("ctrf_skipped") or 0),
            ctrf_pending=int(raw.get("ctrf_pending") or 0),
            ctrf_other=int(raw.get("ctrf_other") or 0),
            ctrf_total=int(raw.get("ctrf_total") or 0),
            ctrf_tests=ctrf_tests,
            reward_details=dict(raw.get("reward_details") or {}),
            reward_source=str(raw["reward_source"]) if raw.get("reward_source") is not None else None,
            duration_ms=int(raw.get("duration_ms") or 0),
            artifacts_extracted=tuple(raw.get("artifacts_extracted") or ()),
            log_dir=Path(str(raw["log_dir"])) if raw.get("log_dir") else None,
        )
    except (ValueError, TypeError, KeyError):
        return None


# ---------------------------------------------------------------------------
# Verifier & Submission Identity Binding (Requirement 2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VerifierIdentity:
    """Canonical identity of the verifier image and configuration used to grade a submission."""

    verifier_image: str
    verifier_config: dict[str, Any]
    verifier_config_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "verifier_image": self.verifier_image,
            "verifier_config": dict(self.verifier_config),
            "verifier_config_digest": self.verifier_config_digest,
        }


def compute_verifier_identity(
    spec: HarborTaskSpec | Any,
    *,
    step: MultiStepSpec | None = None,
    step_name: str | None = None,
    adapter: Any = None,
    verifier_allow_internet: bool = False,
    network_policy: str = DEFAULT_NETWORK_POLICY,
    verifier_image_override: str | None = None,
    verifier_fn: Any = None,
) -> VerifierIdentity:
    """Resolve deterministic verifier image & configuration digest without building Docker images."""
    slug = str(getattr(spec, "slug", "unknown"))
    resolved_step_name = step_name or (step.name if step is not None else None)
    eff_step = step
    if eff_step is None and resolved_step_name is not None:
        ms = getattr(spec, "multi_step", None)
        if ms is not None and callable(getattr(ms, "get_step", None)):
            with contextlib.suppress(Exception):
                eff_step = ms.get_step(resolved_step_name)

    # 1. Resolve verifier image identifier deterministically.
    ver_img = str(verifier_image_override or "").strip()
    if not ver_img and adapter is not None:
        resolver = getattr(adapter, "resolve_verifier_image_id", None)
        if callable(resolver):
            with contextlib.suppress(Exception):
                ver_img = str(resolver(spec, step_name=resolved_step_name) or "").strip()
        if not ver_img:
            raw_attr = getattr(adapter, "verifier_image", None)
            if isinstance(raw_attr, str) and raw_attr.strip():
                ver_img = raw_attr.strip()
    if not ver_img and isinstance(spec, HarborTaskSpec):
        with contextlib.suppress(Exception):
            ver_img = verifier_image_tag(spec, step_name=resolved_step_name)
    if not ver_img:
        suffix = f"-{resolved_step_name}" if resolved_step_name else ""
        ver_img = f"pf-harbor-verifier/{slug}{suffix}:untagged"

    # 2. Assemble canonical verifier configuration dict.
    ver_spec = getattr(spec, "verifier", None)
    ver_env = getattr(spec, "effective_verifier_environment", None)
    base_timeout = getattr(ver_spec, "timeout_sec", None)
    step_timeout = getattr(eff_step, "verifier_timeout_sec", None) if eff_step is not None else None
    eff_timeout = step_timeout if step_timeout is not None else base_timeout

    raw_env = getattr(ver_spec, "env", None) or {}
    env_sorted = {str(k): str(v) for k, v in sorted(dict(raw_env).items())} if isinstance(raw_env, Mapping) else {}

    raw_artifacts = getattr(spec, "artifacts", ()) or ()
    artifacts_cfg: list[dict[str, Any]] = []
    for art in raw_artifacts:
        if callable(getattr(art, "to_dict", None)):
            artifacts_cfg.append(art.to_dict())
        elif isinstance(art, Mapping):
            artifacts_cfg.append(dict(art))
        else:
            artifacts_cfg.append({"source": str(art)})

    tests_dir: Path | None = None
    if eff_step is not None and getattr(eff_step, "tests_dir", None) is not None:
        tests_dir = Path(eff_step.tests_dir)
    elif getattr(spec, "tests_dir", None) is not None:
        tests_dir = Path(spec.tests_dir)
    tests_dir_digest: str | None = None
    if tests_dir is not None and tests_dir.is_dir():
        with contextlib.suppress(OSError):
            tests_dir_digest = compute_workspace_manifest_digest(tests_dir)

    verifier_fn_id: str | None = None
    if verifier_fn is not None:
        explicit_id = getattr(verifier_fn, "verifier_config_id", None)
        if explicit_id is not None:
            verifier_fn_id = str(explicit_id)
        else:
            mod_name = getattr(verifier_fn, "__module__", "")
            qual_name = getattr(verifier_fn, "__qualname__", type(verifier_fn).__name__)
            verifier_fn_id = f"{mod_name}.{qual_name}".strip(".")

    config_payload: dict[str, Any] = {
        "environment_mode": str(getattr(ver_spec, "environment_mode", "separate")),
        "timeout_sec": float(eff_timeout) if eff_timeout is not None else None,
        "env": env_sorted,
        "allow_internet": bool(verifier_allow_internet),
        "network_policy": str(network_policy),
        "workdir": str(getattr(spec, "workdir", "/app")),
        "artifacts": artifacts_cfg,
        "cpus": float(getattr(ver_env, "cpus", 1.0)) if ver_env is not None else None,
        "memory_mb": int(getattr(ver_env, "memory_mb", 2048)) if ver_env is not None else None,
        "storage_mb": int(getattr(ver_env, "storage_mb", 10240)) if ver_env is not None else None,
        "gpus": int(getattr(ver_env, "gpus", 0)) if ver_env is not None else None,
        "tests_dir_digest": tests_dir_digest,
        "verifier_fn_id": verifier_fn_id,
    }
    return VerifierIdentity(
        verifier_image=ver_img,
        verifier_config=config_payload,
        verifier_config_digest=_sha256_canonical(config_payload),
    )


@dataclass(frozen=True, slots=True)
class SubmissionIdentity:
    """Cryptographic binding of a submission snapshot to its step, trunk, and verifier configuration."""

    run_id: str
    task_slug: str
    step_index: int
    step_name: str
    submission_type: str
    generation: int
    manifest_algorithm: str
    manifest_digest: str
    verifier_image: str
    verifier_config_digest: str
    bound_trunk_version: str | None = None
    acceptance_epoch: int | None = None

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "run_id": str(self.run_id),
            "task_slug": str(self.task_slug),
            "step_index": int(self.step_index),
            "step_name": str(self.step_name),
            "submission_type": str(self.submission_type),
            "generation": int(self.generation),
            "manifest_algorithm": str(self.manifest_algorithm),
            "manifest_digest": str(self.manifest_digest),
            "verifier_image": str(self.verifier_image),
            "verifier_config_digest": str(self.verifier_config_digest),
            "bound_trunk_version": str(self.bound_trunk_version) if self.bound_trunk_version else None,
            "acceptance_epoch": int(self.acceptance_epoch) if self.acceptance_epoch is not None else None,
        }

    @property
    def identity_digest(self) -> str:
        return _sha256_canonical(self.canonical_payload())

    def to_dict(self) -> dict[str, Any]:
        out = self.canonical_payload()
        out["identity_digest"] = self.identity_digest
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SubmissionIdentity:
        raw_ep = data.get("acceptance_epoch")
        ep = int(raw_ep) if isinstance(raw_ep, int) and not isinstance(raw_ep, bool) else None
        raw_ver = data.get("bound_trunk_version")
        return cls(
            run_id=str(data.get("run_id") or ""),
            task_slug=str(data.get("task_slug") or ""),
            step_index=int(data.get("step_index") or 1),
            step_name=str(data.get("step_name") or ""),
            submission_type=str(data.get("submission_type") or SubmissionType.LEGACY_UNKNOWN),
            generation=int(data.get("generation") or 0),
            manifest_algorithm=str(data.get("manifest_algorithm") or ""),
            manifest_digest=str(data.get("manifest_digest") or ""),
            verifier_image=str(data.get("verifier_image") or ""),
            verifier_config_digest=str(data.get("verifier_config_digest") or ""),
            bound_trunk_version=str(raw_ver) if isinstance(raw_ver, str) and raw_ver.strip() else None,
            acceptance_epoch=ep,
        )


# ---------------------------------------------------------------------------
# Atomic Staging, Publishing, Compat Links, and Isolated Copy (Req 2 & 3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PublishedSubmission:
    """Result of atomically publishing a versioned submission generation."""

    generation: int
    submission_dir: Path
    workspace_dir: Path
    manifest_path: Path
    meta_path: Path
    manifest: DirectoryManifest
    rebuilt_from: dict[str, str] | None = None


def cleanup_stale_submission_staging(step_root: Path) -> None:
    """Remove incomplete `.submission.tmp.*` staging directories under `submissions/`."""
    subs_root = step_root / SUBMISSIONS_DIRNAME
    if not subs_root.is_dir():
        return
    for child in subs_root.iterdir():
        if child.name.startswith((SUBMISSION_STAGING_PREFIX, ".compat.tmp.")):
            with contextlib.suppress(OSError):
                rmtree_force(child)


def _next_numbered_dir_index(parent: Path) -> int:
    if not parent.is_dir():
        return 1
    max_num = 0
    for child in parent.iterdir():
        if child.name.isdigit():
            max_num = max(max_num, int(child.name))
    return max_num + 1


def _list_submission_generations(step_root: Path) -> list[tuple[int, Path]]:
    subs_root = step_root / SUBMISSIONS_DIRNAME
    if not subs_root.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for child in subs_root.iterdir():
        if child.is_dir() and child.name.isdigit() and (child / "workspace").is_dir():
            found.append((int(child.name), child))
    found.sort(key=lambda item: item[0])
    return found


def atomic_switch_compat_symlink(target_path: Path, link_path: Path) -> Path:
    """Atomically point `link_path` to `target_path` using a relative symlink when possible."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    rel_target = os.path.relpath(target_path.resolve(), link_path.parent.resolve())
    tmp_link = link_path.parent / f".{link_path.name}.link.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    backup_dir: Path | None = None
    try:
        os.symlink(rel_target, tmp_link)
        if link_path.is_dir() and not link_path.is_symlink():
            backup_dir = link_path.parent / f".{link_path.name}.old.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            os.replace(link_path, backup_dir)
        os.replace(tmp_link, link_path)
        _fsync_dir(link_path.parent)
    except BaseException:
        tmp_link.unlink(missing_ok=True)
        if backup_dir is not None and backup_dir.exists() and not link_path.exists():
            with contextlib.suppress(OSError):
                os.replace(backup_dir, link_path)
        raise
    if backup_dir is not None:
        with contextlib.suppress(OSError):
            rmtree_force(backup_dir)
    return link_path


def _switch_compat_logs_symlink(attempt_logs_dir: Path, compat_logs_dir: Path, attempts_root: Path) -> None:
    """Point `<verifier_root>/logs` to `<attempts>/<AAA>/logs` while preserving any legacy logs dir."""
    if compat_logs_dir.is_dir() and not compat_logs_dir.is_symlink():
        has_files = any(compat_logs_dir.iterdir())
        if has_files:
            legacy_dst = attempts_root / "000-legacy" / "logs"
            if not legacy_dst.exists():
                legacy_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(compat_logs_dir), str(legacy_dst))
            else:
                rmtree_force(compat_logs_dir)
        else:
            rmtree_force(compat_logs_dir)
    atomic_switch_compat_symlink(attempt_logs_dir, compat_logs_dir)


def copy_workspace_isolated(src_dir: Path, dst_dir: Path) -> Path:
    """Create a writable isolated working copy of a sealed snapshot for verifier execution.

    Preserves regular files, exact executable bits, empty directories, and relative symlinks,
    while ensuring owner read/write bits on the copy so verifiers cannot mutate the sealed source
    and temporary copies can always be cleaned up.
    """
    src_root = Path(src_dir).resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"sealed workspace not found: {src_root}")
    dst_root = Path(dst_dir).resolve()
    if dst_root.exists() or dst_root.is_symlink():
        rmtree_force(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(src_root)
        rel_posix = "" if str(rel_dir) == "." else rel_dir.as_posix()

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            sub_rel = f"{rel_posix}/{dname}" if rel_posix else dname
            src_sub = cur / dname
            dst_sub = dst_root / sub_rel
            if src_sub.is_symlink():
                dst_sub.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(os.readlink(src_sub), dst_sub)
                continue
            dst_sub.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(dst_sub, (stat.S_IMODE(os.lstat(src_sub).st_mode)) | 0o700)
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            file_rel = f"{rel_posix}/{fname}" if rel_posix else fname
            src_file = cur / fname
            dst_file = dst_root / file_rel
            st = os.lstat(src_file)
            if stat.S_ISLNK(st.st_mode):
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(os.readlink(src_file), dst_file)
            elif stat.S_ISREG(st.st_mode):
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
                with contextlib.suppress(OSError):
                    # Preserve exact executable bits (0o111) while ensuring copy is owner-writable.
                    os.chmod(dst_file, stat.S_IMODE(st.st_mode) | 0o600)
    return dst_root


def publish_submission_generation(
    step_root: Path,
    *,
    export_fn: Callable[[Path], Any],
    run_id: str,
    task_slug: str,
    step_index: int,
    step_name: str,
    submission_type: SubmissionType | str,
    compat_workspace_path: Path | None = None,
    bound_trunk_version: str | None = None,
    acceptance_epoch: int | None = None,
    finalized_by: str | None = None,
    source_kind: str = "live_export",
    source_ref: str | None = None,
    rebuilt_from: Mapping[str, str] | None = None,
    exclude_top_level_git: bool = False,
    seal_readonly: bool = False,
) -> PublishedSubmission:
    """Stage a new submission snapshot + manifest, verify & fsync, and atomically publish `submissions/<NNN>`."""
    subs_root = step_root / SUBMISSIONS_DIRNAME
    subs_root.mkdir(parents=True, exist_ok=True)
    cleanup_stale_submission_staging(step_root)

    generation = _next_numbered_dir_index(subs_root)
    staging_dir = subs_root / f"{SUBMISSION_STAGING_PREFIX}{os.getpid()}.{uuid.uuid4().hex[:8]}"
    staging_ws = staging_dir / "workspace"
    staging_ws.mkdir(parents=True, exist_ok=True)

    try:
        export_fn(staging_ws)
        if seal_readonly:
            seal_tree_readonly(staging_ws)

        manifest = build_workspace_manifest(
            staging_ws,
            exclude_top_level_git=exclude_top_level_git,
            sealed_readonly=seal_readonly,
        )
        manifest_path_tmp = staging_dir / MANIFEST_FILENAME
        _atomic_write_json_fsync(manifest_path_tmp, manifest.to_dict())

        # Post-write self-verification BEFORE atomic publish.
        recheck = verify_workspace_manifest(
            staging_ws,
            expected_manifest=manifest,
            exclude_top_level_git=exclude_top_level_git,
        )
        if not recheck.valid:
            raise RuntimeError(
                f"Staged submission failed pre-publish manifest verification: {recheck.reason} "
                f"(expected={recheck.expected_digest}, actual={recheck.actual_digest})"
            )

        rebuilt_dict = {str(k): str(v) for k, v in rebuilt_from.items()} if isinstance(rebuilt_from, Mapping) else None
        meta_payload: dict[str, Any] = {
            "schema_version": SUBMISSION_META_SCHEMA_VERSION,
            "run_id": str(run_id),
            "task_slug": str(task_slug),
            "step_index": int(step_index),
            "step_name": str(step_name),
            "submission_type": str(submission_type),
            "generation": int(generation),
            "manifest_algorithm": manifest.algorithm,
            "manifest_digest": manifest.manifest_digest,
            "bound_trunk_version": str(bound_trunk_version) if bound_trunk_version else None,
            "acceptance_epoch": int(acceptance_epoch) if acceptance_epoch is not None else None,
            "finalized_by": str(finalized_by) if finalized_by else None,
            "source_kind": str(source_kind),
            "source_ref": str(source_ref) if source_ref else None,
            "rebuilt_from": rebuilt_dict,
            "sealed_readonly": bool(seal_readonly),
            "created_at": utc_now_iso(),
        }
        _atomic_write_json_fsync(staging_dir / SUBMISSION_META_FILENAME, meta_payload)
        _fsync_tree(staging_dir)

        final_sub_dir = subs_root / f"{generation:03d}"
        os.replace(staging_dir, final_sub_dir)
        _fsync_dir(subs_root)
    except BaseException:
        with contextlib.suppress(OSError):
            rmtree_force(staging_dir)
        raise

    final_ws_dir = final_sub_dir / "workspace"
    if compat_workspace_path is not None:
        atomic_switch_compat_symlink(final_ws_dir, compat_workspace_path)

    return PublishedSubmission(
        generation=generation,
        submission_dir=final_sub_dir,
        workspace_dir=final_ws_dir,
        manifest_path=final_sub_dir / MANIFEST_FILENAME,
        meta_path=final_sub_dir / SUBMISSION_META_FILENAME,
        manifest=manifest,
        rebuilt_from=rebuilt_dict,
    )


# ---------------------------------------------------------------------------
# Quarantine & Receipt Validation Helpers (Requirement 3 & 4)
# ---------------------------------------------------------------------------


def _write_quarantine_record(
    verifier_root: Path,
    *,
    reason: str,
    expected_identity: Mapping[str, Any] | None = None,
    old_receipt: Mapping[str, Any] | None = None,
    old_current: Mapping[str, Any] | None = None,
    old_verification_json: Mapping[str, Any] | None = None,
    manifest_check: ManifestVerificationResult | None = None,
    details: Mapping[str, Any] | None = None,
) -> Path:
    q_dir = verifier_root / QUARANTINED_DIRNAME
    q_dir.mkdir(parents=True, exist_ok=True)
    existing = [p for p in q_dir.iterdir() if p.is_file() and p.name.startswith("quarantine_")]
    seq = len(existing) + 1
    q_path = q_dir / f"quarantine_{seq:03d}.json"
    payload: dict[str, Any] = {
        "schema_version": QUARANTINE_SCHEMA_VERSION,
        "quarantined_at": utc_now_iso(),
        "reason": str(reason),
        "expected_identity": dict(expected_identity) if isinstance(expected_identity, Mapping) else None,
        "old_receipt": dict(old_receipt) if isinstance(old_receipt, Mapping) else None,
        "old_current": dict(old_current) if isinstance(old_current, Mapping) else None,
        "old_verification_json": dict(old_verification_json) if isinstance(old_verification_json, Mapping) else None,
        "manifest_check": manifest_check.to_dict() if manifest_check is not None else None,
        "details": dict(details) if isinstance(details, Mapping) else {},
    }
    return _atomic_write_json_fsync(q_path, payload)


def _mark_verifier_quarantined_pending(
    verifier_root: Path,
    *,
    step_index: int,
    step_name: str,
    quarantine_path: Path,
    reason: str,
    cap_reached: bool = False,
) -> None:
    """Atomically clear active score pointers so stale quarantined scores can NEVER be read back."""
    pending_current: dict[str, Any] = {
        "schema_version": CURRENT_POINTER_SCHEMA_VERSION,
        "status": VERIFICATION_PENDING_STATUS,
        "updated_at": utc_now_iso(),
        "step_index": int(step_index),
        "step_name": str(step_name),
        "quarantined": True,
        "quarantine_reason": str(reason),
        "quarantine_path": str(quarantine_path),
        "active_attempt_id": None,
        "active_receipt_path": None,
        "verification": None,
    }
    _atomic_write_json_fsync(verifier_root / CURRENT_POINTER_FILENAME, pending_current)

    pending_ver: dict[str, Any] = {
        "status": VERIFICATION_PENDING_STATUS,
        "step_index": int(step_index),
        "step_name": str(step_name),
        "quarantined": True,
        "quarantine_reason": str(reason),
        "quarantine_path": str(quarantine_path),
        "verification": None,
        "outcome_metrics": {
            "reward": None,
            "verified": False,
            "cap_reached": bool(cap_reached),
            "ctrf_passed": 0,
            "ctrf_failed": 0,
            "ctrf_skipped": 0,
            "ctrf_total": 0,
            "reward_details": {},
        },
    }
    _atomic_write_json_fsync(verifier_root / VERIFICATION_JSON_FILENAME, pending_ver)


def _inspect_candidate_receipt(
    verifier_root: Path,
    *,
    expected_run_id: str,
    expected_task_slug: str,
    expected_step_index: int,
    expected_step_name: str,
    expected_submission_type: SubmissionType,
    expected_generation: int | None,
    expected_manifest_algorithm: str,
    expected_manifest_digest: str,
    verifier_identity: VerifierIdentity,
    require_trunk_binding: bool,
    expected_trunk_version: str | None,
    expected_acceptance_epoch: int | None,
) -> tuple[bool, VerificationResult | None, dict[str, Any] | None, int | None, Path | None, str]:
    """Validate on-disk receipt (`current.json` -> `receipt.json` or legacy `verification.json`).

    Returns `(matched, verification, receipt_doc, attempt_id, receipt_path, mismatch_reason)`.
    """
    current_path = verifier_root / CURRENT_POINTER_FILENAME
    ver_json_path = verifier_root / VERIFICATION_JSON_FILENAME
    current_doc = _read_json_dict(current_path)
    ver_json_doc = _read_json_dict(ver_json_path)

    # Path A: Structured `current.json` -> `attempts/<AAA>/receipt.json`
    if current_doc is not None:
        if current_doc.get("status") == VERIFICATION_PENDING_STATUS or current_doc.get("quarantined"):
            return False, None, current_doc, None, current_path, "current_pointer_quarantined_pending"

        # If compat `verification.json` was removed or externally mutated to disagree, reject reuse!
        if not ver_json_path.is_file() or ver_json_doc is None:
            return False, None, current_doc, None, current_path, "compat_verification_json_missing"

        raw_receipt_rel = current_doc.get("active_receipt_path")
        if not isinstance(raw_receipt_rel, str) or not raw_receipt_rel.strip():
            return False, None, current_doc, None, current_path, "current_missing_receipt_path"
        receipt_path = Path(raw_receipt_rel)
        if not receipt_path.is_absolute():
            receipt_path = (verifier_root / receipt_path).resolve()
        receipt_doc = _read_json_dict(receipt_path)
        if receipt_doc is None:
            return False, None, current_doc, None, receipt_path, "receipt_file_missing_or_corrupt"

        raw_id = receipt_doc.get("identity")
        if not isinstance(raw_id, Mapping):
            return False, None, receipt_doc, None, receipt_path, "receipt_missing_identity"

        # Cross-check compat verification.json against receipt so edits to verification.json are caught.
        vj_id = ver_json_doc.get("identity")
        if isinstance(vj_id, Mapping) and vj_id.get("identity_digest") != raw_id.get("identity_digest"):
            return False, None, receipt_doc, None, receipt_path, "compat_verification_identity_mismatch"
        vj_fm = ver_json_doc.get("finalized_meta")
        if isinstance(vj_fm, Mapping):
            if expected_acceptance_epoch is not None and int(vj_fm.get("epoch") or 0) != int(expected_acceptance_epoch):
                return False, None, receipt_doc, None, receipt_path, "compat_verification_epoch_mismatch"
            if expected_trunk_version and str(vj_fm.get("bound_trunk_version") or "") != str(expected_trunk_version):
                return False, None, receipt_doc, None, receipt_path, "compat_verification_trunk_mismatch"

        saved_id = SubmissionIdentity.from_dict(raw_id)
        if str(raw_id.get("identity_digest") or "") != saved_id.identity_digest:
            return False, None, receipt_doc, None, receipt_path, "receipt_identity_digest_corrupt"

        expected_id = SubmissionIdentity(
            run_id=expected_run_id,
            task_slug=expected_task_slug,
            step_index=expected_step_index,
            step_name=expected_step_name,
            submission_type=str(expected_submission_type),
            generation=int(expected_generation or saved_id.generation),
            manifest_algorithm=expected_manifest_algorithm,
            manifest_digest=expected_manifest_digest,
            verifier_image=verifier_identity.verifier_image,
            verifier_config_digest=verifier_identity.verifier_config_digest,
            bound_trunk_version=(expected_trunk_version if require_trunk_binding else None),
            acceptance_epoch=(expected_acceptance_epoch if require_trunk_binding else None),
        )
        mismatches: list[str] = []
        if saved_id.run_id != expected_id.run_id:
            mismatches.append("run_id")
        if saved_id.task_slug != expected_id.task_slug:
            mismatches.append("task_slug")
        if saved_id.step_index != expected_id.step_index:
            mismatches.append("step_index")
        if saved_id.step_name != expected_id.step_name:
            mismatches.append("step_name")
        if saved_id.submission_type != expected_id.submission_type:
            mismatches.append("submission_type")
        if expected_generation is not None and saved_id.generation != expected_generation:
            mismatches.append("generation")
        if saved_id.manifest_algorithm != expected_id.manifest_algorithm:
            mismatches.append("manifest_algorithm")
        if saved_id.manifest_digest != expected_id.manifest_digest:
            mismatches.append("manifest_digest")
        if saved_id.verifier_image != expected_id.verifier_image:
            mismatches.append("verifier_image")
        if saved_id.verifier_config_digest != expected_id.verifier_config_digest:
            mismatches.append("verifier_config_digest")
        if require_trunk_binding:
            if saved_id.bound_trunk_version != expected_id.bound_trunk_version:
                mismatches.append("bound_trunk_version")
            if saved_id.acceptance_epoch != expected_id.acceptance_epoch:
                mismatches.append("acceptance_epoch")
        if str(receipt_doc.get("pre_verify_digest") or "") != expected_manifest_digest:
            mismatches.append("pre_verify_digest")
        if str(receipt_doc.get("post_verify_digest") or "") != expected_manifest_digest:
            mismatches.append("post_verify_digest")

        if mismatches:
            return (
                False,
                None,
                receipt_doc,
                int(receipt_doc.get("attempt_id") or 0) or None,
                receipt_path,
                "identity_mismatch:" + ",".join(mismatches),
            )

        ver_res = _parse_verification_result(receipt_doc.get("verification"))
        if ver_res is None:
            return False, None, receipt_doc, None, receipt_path, "receipt_verification_payload_invalid"

        attempt_id = int(receipt_doc.get("attempt_id") or current_doc.get("active_attempt_id") or 1)
        return True, ver_res, receipt_doc, attempt_id, receipt_path, "ok"

    # Path B: Legacy pre-7.2 `verification.json` without `current.json`
    if ver_json_doc is None:
        return False, None, None, None, None, "receipt_missing"

    if ver_json_doc.get("schema_version") == RECEIPT_SCHEMA_VERSION:
        return False, None, ver_json_doc, None, ver_json_path, "current_pointer_missing"
    if ver_json_doc.get("quarantined") or ver_json_doc.get("status") == VERIFICATION_PENDING_STATUS:
        return False, None, ver_json_doc, None, ver_json_path, "legacy_verification_quarantined"

    # Check step index & step name
    raw_sidx = ver_json_doc.get("step_index")
    if isinstance(raw_sidx, int) and not isinstance(raw_sidx, bool) and raw_sidx != int(expected_step_index):
        return False, None, ver_json_doc, None, ver_json_path, "legacy_step_index_mismatch"
    raw_sname = ver_json_doc.get("step_name")
    if isinstance(raw_sname, str) and raw_sname.strip() and raw_sname.strip() != expected_step_name:
        return False, None, ver_json_doc, None, ver_json_path, "legacy_step_name_mismatch"

    # Check submission type / cap_reached consistency
    om = ver_json_doc.get("outcome_metrics")
    if not (isinstance(om, Mapping) and isinstance(om.get("cap_reached"), bool)) and not ver_json_doc.get("closure_reason"):
        return False, None, ver_json_doc, None, ver_json_path, "legacy_submission_type_unknown"
    saved_was_cap = bool(isinstance(om, Mapping) and om.get("cap_reached"))
    if saved_was_cap != (expected_submission_type == SubmissionType.PROVISIONAL_CAP):
        return False, None, ver_json_doc, None, ver_json_path, "legacy_submission_type_mismatch"
    saved_was_timeout = bool(ver_json_doc.get("step_timeout_reached", False))
    if "step_timeout_reached" in ver_json_doc and saved_was_timeout != (
        expected_submission_type == SubmissionType.OFFICIAL_STEP_TIMEOUT
    ):
        return False, None, ver_json_doc, None, ver_json_path, "legacy_timeout_type_mismatch"

    # Check N=3 finalized_meta if present or required
    fm = ver_json_doc.get("finalized_meta")
    if isinstance(fm, Mapping):
        if expected_acceptance_epoch is not None and int(fm.get("epoch") or 0) != int(expected_acceptance_epoch):
            return False, None, ver_json_doc, None, ver_json_path, "legacy_epoch_mismatch"
        if (
            expected_step_index is not None
            and fm.get("step_index") is not None
            and int(fm.get("step_index") or 0) != int(expected_step_index)
        ):
            return False, None, ver_json_doc, None, ver_json_path, "legacy_fm_step_index_mismatch"
        if expected_trunk_version and str(fm.get("bound_trunk_version") or "") != str(expected_trunk_version):
            return False, None, ver_json_doc, None, ver_json_path, "legacy_trunk_version_mismatch"
        fm_dig = str(fm.get("export_manifest_digest") or "")
        if fm_dig and fm_dig != expected_manifest_digest:
            return False, None, ver_json_doc, None, ver_json_path, "legacy_fm_digest_mismatch"

    # Check legacy manifest_digest field (MUST be present and match verified live snapshot!)
    saved_dig = str(
        ver_json_doc.get("manifest_digest")
        or (fm.get("export_manifest_digest") if isinstance(fm, Mapping) else "")
        or ""
    )
    if not saved_dig:
        return False, None, ver_json_doc, None, ver_json_path, "legacy_missing_manifest_digest"
    if saved_dig != expected_manifest_digest:
        return False, None, ver_json_doc, None, ver_json_path, "legacy_manifest_digest_mismatch"

    # If verifier_image or verifier_config_digest WERE recorded on the legacy file, enforce them!
    if ver_json_doc.get("verifier_image") and str(ver_json_doc["verifier_image"]) != verifier_identity.verifier_image:
        return False, None, ver_json_doc, None, ver_json_path, "legacy_verifier_image_mismatch"
    if (
        ver_json_doc.get("verifier_config_digest")
        and str(ver_json_doc["verifier_config_digest"]) != verifier_identity.verifier_config_digest
    ):
        return False, None, ver_json_doc, None, ver_json_path, "legacy_verifier_config_mismatch"

    ver_res = _parse_verification_result(ver_json_doc.get("verification"))
    if ver_res is None:
        return False, None, ver_json_doc, None, ver_json_path, "legacy_verification_payload_invalid"

    return True, ver_res, ver_json_doc, None, ver_json_path, "ok_legacy"


# ---------------------------------------------------------------------------
# Main Converged Entrypoint: Resolve, Export, Rebuild, Isolate, Verify
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StepVerificationOutcome:
    """Complete auditable outcome of exporting/recovering and verifying a step submission."""

    verification: VerificationResult | None
    action: str
    export_dir: Path | None
    submission_dir: Path | None
    submission_generation: int | None
    attempt_id: int | None
    receipt_path: Path | None
    verification_path: Path | None
    manifest_algorithm: str | None
    manifest_digest: str | None
    identity: SubmissionIdentity | None
    verifier_identity: VerifierIdentity | None
    reuse_count: int = 0
    reverify_count: int = 0
    rebuild_count: int = 0
    rebuild_source: str | None = None
    legacy_digest_recognized: bool = False
    readonly_seal_mode_changes: tuple[dict[str, Any], ...] = ()
    score_quarantined: bool = False
    quarantine_path: Path | None = None
    verification_pending: bool = False
    manifest_mismatch: bool = False
    warnings: tuple[IntegrityWarning, ...] = field(default_factory=tuple)

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "export_dir": str(self.export_dir) if self.export_dir is not None else None,
            "submission_dir": str(self.submission_dir) if self.submission_dir is not None else None,
            "submission_generation": self.submission_generation,
            "attempt_id": self.attempt_id,
            "receipt_path": str(self.receipt_path) if self.receipt_path is not None else None,
            "verification_path": str(self.verification_path) if self.verification_path is not None else None,
            "manifest_algorithm": self.manifest_algorithm,
            "manifest_digest": self.manifest_digest,
            "identity_digest": self.identity.identity_digest if self.identity is not None else None,
            "verifier_image": self.verifier_identity.verifier_image if self.verifier_identity is not None else None,
            "verifier_config_digest": (
                self.verifier_identity.verifier_config_digest if self.verifier_identity is not None else None
            ),
            "reuse_count": int(self.reuse_count),
            "reverify_count": int(self.reverify_count),
            "rebuild_count": int(self.rebuild_count),
            "rebuild_source": self.rebuild_source,
            "legacy_digest_recognized": bool(self.legacy_digest_recognized),
            "readonly_seal_mode_changes": list(self.readonly_seal_mode_changes),
            "score_quarantined": bool(self.score_quarantined),
            "quarantine_path": str(self.quarantine_path) if self.quarantine_path is not None else None,
            "verification_pending": bool(self.verification_pending),
            "manifest_mismatch": bool(self.manifest_mismatch),
        }


def load_saved_chain_step_results(run_dir: Path) -> list[dict[str, Any]]:
    """Restore execution positions without treating cached scores as fresh evidence."""
    report = _read_json_dict(run_dir / "steps" / "chain_report.json") or {}
    rows = report.get("steps")
    if not isinstance(rows, list):
        return []
    restored = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        rec = normalize_step_result(row, report.get("pass_threshold", 1.0))
        if rec["score_eligible"]:
            # The resume audit below reopens the actual receipt before any advancement.
            rec.update(verified=False, reward=None, passed=False, min_reward_failed=False, score_eligible=False)
            if not rec.get("manifest_digest") or not rec.get("export_dir"):
                rec.update(
                    status=VERIFICATION_PENDING_STATUS, score_integrity="unverified", verification_status="pending"
                )
        restored.append(rec)
    return restored


def audited_step_result(
    rec: Mapping[str, Any],
    audit: StepVerificationOutcome,
    step: MultiStepSpec,
    pass_threshold: float,
) -> dict[str, Any]:
    """Recompute both the score and its gate from the same audited attempt."""
    av = audit.verification
    updated = dict(rec)
    updated.update(
        reward=av.reward if av else None,
        verified=bool(av and av.verified),
        status=VERIFICATION_PENDING_STATUS if audit.verification_pending else "completed",
        verification_status=None,
        score_integrity=None,
        min_reward=step.min_reward,
        identity_digest=audit.identity.identity_digest if audit.identity else None,
        submission_generation=audit.submission_generation,
        attempt_id=audit.attempt_id,
        manifest_digest=audit.manifest_digest or rec.get("manifest_digest"),
        manifest_algorithm=audit.manifest_algorithm,
        verification_path=str(audit.verification_path) if audit.verification_path else None,
        score_quarantined=audit.score_quarantined,
        quarantine_path=str(audit.quarantine_path) if audit.quarantine_path else None,
        verification_provenance=audit.to_provenance_dict(),
        reward_details=dict(av.reward_details) if av else {},
    )
    for key in ("ctrf_passed", "ctrf_failed", "ctrf_skipped", "ctrf_total"):
        updated[key] = getattr(av, key) if av else 0
    return normalize_step_result(updated, pass_threshold)


def run_isolated_verification(
    *,
    step_root: Path,
    verifier_root: Path,
    sealed_workspace_dir: Path,
    submission_dir: Path | None,
    submission_generation: int,
    manifest_algorithm: str,
    manifest_digest: str,
    expected_manifest: DirectoryManifest | None,
    identity: SubmissionIdentity,
    verifier_identity: VerifierIdentity,
    verify_fn: Callable[[Path, Path], VerificationResult | None],
    closure_reason: str,
    cap_reached: bool,
    step_timeout_reached: bool,
    compat_export_dir: Path,
    finalized_meta: Mapping[str, Any] | None = None,
    rebuilt_from: Mapping[str, str] | None = None,
    exclude_top_level_git: bool = False,
    emit_step_name_in_verification_json: bool = True,
) -> tuple[VerificationResult | None, int | None, Path | None, Path | None, list[IntegrityWarning]]:
    """Run `verify_fn` on an isolated temporary copy, verifying sealed digest before AND after."""
    warnings: list[IntegrityWarning] = []

    # Pre-verify sealed snapshot integrity check.
    pre_check = verify_workspace_manifest(
        sealed_workspace_dir,
        expected_digest=manifest_digest,
        expected_algorithm=manifest_algorithm,
        expected_manifest=expected_manifest,
        exclude_top_level_git=exclude_top_level_git,
    )
    if not pre_check.valid:
        raise RuntimeError(
            f"Sealed workspace failed pre-verify check ({pre_check.reason}): "
            f"expected={pre_check.expected_digest}, actual={pre_check.actual_digest}"
        )

    attempts_root = verifier_root / ATTEMPTS_DIRNAME
    attempts_root.mkdir(parents=True, exist_ok=True)
    attempt_id = _next_numbered_dir_index(attempts_root)
    attempt_dir = attempts_root / f"{attempt_id:03d}"
    attempt_logs_dir = attempt_dir / "logs"
    attempt_logs_dir.mkdir(parents=True, exist_ok=True)

    iso_root = Path(tempfile.mkdtemp(prefix=f"pf-verify-iso-{identity.step_name}-"))
    iso_ws = iso_root / "workspace"
    try:
        copy_workspace_isolated(sealed_workspace_dir, iso_ws)
        ver_result = verify_fn(iso_ws, attempt_logs_dir)
    finally:
        with contextlib.suppress(OSError):
            rmtree_force(iso_root)

    # Post-verify sealed snapshot integrity check (proves verifier NEVER mutated sealed artifact).
    post_check = verify_workspace_manifest(
        sealed_workspace_dir,
        expected_digest=manifest_digest,
        expected_algorithm=manifest_algorithm,
        expected_manifest=expected_manifest,
        exclude_top_level_git=exclude_top_level_git,
    )
    if not post_check.valid:
        warn = IntegrityWarning(
            code="sealed_snapshot_mutated_during_verify",
            message=(
                f"Sealed submission workspace for step {identity.step_name} changed during verification "
                f"({post_check.reason}); refusing to commit receipt."
            ),
            expected=manifest_digest,
            actual=str(post_check.actual_digest or "missing"),
        )
        warnings.append(warn)
        return None, attempt_id, None, None, warnings

    if ver_result is None:
        return None, attempt_id, None, None, warnings

    receipt_path = attempt_dir / RECEIPT_FILENAME
    ver_json_path = verifier_root / VERIFICATION_JSON_FILENAME
    current_path = verifier_root / CURRENT_POINTER_FILENAME

    outcome_metrics = ver_result.to_outcome_metrics(cap_reached=cap_reached).to_dict()
    receipt_payload: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "attempt_id": int(attempt_id),
        "verified_at": utc_now_iso(),
        "step_index": int(identity.step_index),
        "step_name": identity.step_name,
        "closure_reason": str(closure_reason),
        "step_timeout_reached": bool(step_timeout_reached),
        "manifest_algorithm": manifest_algorithm,
        "manifest_digest": manifest_digest,
        "pre_verify_digest": pre_check.actual_digest or manifest_digest,
        "post_verify_digest": post_check.actual_digest or manifest_digest,
        "sealed_integrity_verified": True,
        "export_dir": str(compat_export_dir),
        "submission_dir": str(submission_dir) if submission_dir is not None else None,
        "workspace_dir": str(sealed_workspace_dir),
        "manifest_path": str(submission_dir / MANIFEST_FILENAME) if submission_dir is not None else None,
        "logs_dir": str(attempt_logs_dir),
        "rebuilt_from": dict(rebuilt_from) if isinstance(rebuilt_from, Mapping) else None,
        "identity": identity.to_dict(),
        "verifier_image": verifier_identity.verifier_image,
        "verifier_config_digest": verifier_identity.verifier_config_digest,
        "verifier_config": dict(verifier_identity.verifier_config),
        "verification": ver_result.to_dict(),
        "outcome_metrics": outcome_metrics,
    }
    if finalized_meta is not None:
        receipt_payload["finalized_meta"] = dict(finalized_meta)

    # Commit order: 1) receipt.json, 2) backward-compat verification.json, 3) atomic current.json LAST!
    _atomic_write_json_fsync(receipt_path, receipt_payload)
    ver_json_payload = dict(receipt_payload)
    if not emit_step_name_in_verification_json:
        ver_json_payload.pop("step_name", None)
        if isinstance(ver_json_payload.get("finalized_meta"), Mapping):
            fm_copy = dict(ver_json_payload["finalized_meta"])
            fm_copy.pop("step_name", None)
            ver_json_payload["finalized_meta"] = fm_copy
    _atomic_write_json_fsync(ver_json_path, ver_json_payload)

    rel_receipt = os.path.relpath(receipt_path.resolve(), verifier_root.resolve())
    rel_ws = os.path.relpath(sealed_workspace_dir.resolve(), step_root.resolve())
    current_payload: dict[str, Any] = {
        "schema_version": CURRENT_POINTER_SCHEMA_VERSION,
        "status": "verified" if valid_step_reward(ver_result.verified, ver_result.reward) else VERIFICATION_PENDING_STATUS,
        "updated_at": utc_now_iso(),
        "step_index": int(identity.step_index),
        "step_name": identity.step_name,
        "submission_generation": int(submission_generation),
        "active_attempt_id": int(attempt_id),
        "active_receipt_path": rel_receipt,
        "workspace_relpath": rel_ws,
        "manifest_algorithm": manifest_algorithm,
        "manifest_digest": manifest_digest,
        "identity_digest": identity.identity_digest,
        "identity": identity.to_dict(),
        "quarantined": False,
        "rebuilt_from": dict(rebuilt_from) if isinstance(rebuilt_from, Mapping) else None,
    }
    _atomic_write_json_fsync(current_path, current_payload)
    _switch_compat_logs_symlink(attempt_logs_dir, verifier_root / "logs", attempts_root)

    return ver_result, attempt_id, receipt_path, ver_json_path, warnings


def resolve_or_verify_step_submission(
    *,
    step_root: Path,
    verifier_root: Path,
    compat_workspace_path: Path,
    run_id: str,
    task_slug: str,
    step_index: int,
    step_name: str,
    submission_type: SubmissionType,
    verifier_identity: VerifierIdentity,
    export_fn: Callable[[Path], Any] | None,
    verify_fn: Callable[[Path, Path], VerificationResult | None] | None,
    rebuild_source_fn: Callable[[Path], tuple[str, str] | None] | None = None,
    allow_saved_reuse: bool = False,
    skip_verifier: bool = False,
    saved_lifecycle: str = "",
    saved_export_digest: str = "",
    saved_manifest_algorithm: str | None = None,
    require_trunk_binding: bool = False,
    bound_trunk_version: str | None = None,
    acceptance_epoch: int | None = None,
    finalized_by: str | None = None,
    review_manifest_digest: str = "",
    host_review_dir: Path | None = None,
    closure_reason: str = "finalized",
    cap_reached: bool = False,
    step_timeout_reached: bool = False,
    exclude_top_level_git: bool = False,
    seal_readonly: bool = False,
    allow_fresh_export: bool = True,
    on_lifecycle: Callable[[str, dict[str, Any]], None] | None = None,
    extra_mismatch_paths: Sequence[Path] = (),
    emit_step_name_in_verification_json: bool = True,
    chain_step: bool = False,
) -> StepVerificationOutcome:
    """Unified submission export, integrity verification, reuse/re-verify/rebuild/quarantine state machine."""
    if chain_step and submission_type == SubmissionType.PROVISIONAL_CAP:
        # A segment cutoff leaves the official submission tree and recovery cursor untouched.
        if export_fn is None:
            raise ValueError("A diagnostic snapshot requires a live workspace")
        snapshot = publish_submission_generation(
            step_root / "diagnostics", export_fn=export_fn, run_id=run_id, task_slug=task_slug,
            step_index=step_index, step_name=step_name, submission_type=submission_type,
            bound_trunk_version=bound_trunk_version, source_ref=bound_trunk_version,
            exclude_top_level_git=exclude_top_level_git,
        )
        return StepVerificationOutcome(
            verification=None, action="diagnostic_snapshot", export_dir=snapshot.workspace_dir,
            submission_dir=snapshot.submission_dir, submission_generation=snapshot.generation,
            attempt_id=None, receipt_path=None, verification_path=None,
            manifest_algorithm=snapshot.manifest.algorithm, manifest_digest=snapshot.manifest.manifest_digest,
            identity=None, verifier_identity=None,
        )
    warnings: list[IntegrityWarning] = []
    step_root.mkdir(parents=True, exist_ok=True)
    verifier_root.mkdir(parents=True, exist_ok=True)
    cleanup_stale_submission_staging(step_root)

    def _emit_lc(state: str, **fields: Any) -> None:
        if on_lifecycle is not None:
            on_lifecycle(state, fields)

    current_doc = _read_json_dict(verifier_root / CURRENT_POINTER_FILENAME)
    ver_json_doc = _read_json_dict(verifier_root / VERIFICATION_JSON_FILENAME)
    generations = _list_submission_generations(step_root)

    # Identify active candidate submission (new `submissions/<NNN>` first, else backward-compat legacy dir).
    cand_sub_dir: Path | None = None
    cand_ws_dir: Path | None = None
    cand_gen: int | None = None
    cand_manifest: DirectoryManifest | None = None
    cand_sub_meta: dict[str, Any] | None = None

    if allow_saved_reuse:
        if current_doc is not None and isinstance(current_doc.get("submission_generation"), int):
            g_num = int(current_doc["submission_generation"])
            g_dir = step_root / SUBMISSIONS_DIRNAME / f"{g_num:03d}"
            g_meta = _read_json_dict(g_dir / SUBMISSION_META_FILENAME) if g_dir.is_dir() else None
            g_sub_type = str(g_meta.get("submission_type") or "") if isinstance(g_meta, Mapping) else ""
            # Prefer latest generation if current_doc still points to an older provisional_cap generation.
            is_stale_cap_ptr = (
                g_sub_type == str(SubmissionType.PROVISIONAL_CAP)
                and submission_type != SubmissionType.PROVISIONAL_CAP
            )
            if not is_stale_cap_ptr and (g_dir / "workspace").is_dir():
                cand_gen = g_num
                cand_sub_dir = g_dir
                cand_ws_dir = g_dir / "workspace"
        if cand_ws_dir is None and generations:
            cand_gen, cand_sub_dir = generations[-1]
            cand_ws_dir = cand_sub_dir / "workspace"
        if cand_sub_dir is not None:
            raw_m = _read_json_dict(cand_sub_dir / MANIFEST_FILENAME)
            if raw_m is not None:
                cand_manifest = DirectoryManifest.from_dict(raw_m)
            cand_sub_meta = _read_json_dict(cand_sub_dir / SUBMISSION_META_FILENAME)
        elif compat_workspace_path.is_dir():
            cand_ws_dir = compat_workspace_path
            cand_gen = 0

        # A provisional `cap_reached` snapshot MUST NEVER be reused to satisfy an official submission!
        cand_saved_sub_type = (
            str(cand_sub_meta.get("submission_type") or "")
            if isinstance(cand_sub_meta, Mapping)
            else ""
        )
        if (
            cand_saved_sub_type == str(SubmissionType.PROVISIONAL_CAP)
            and submission_type != SubmissionType.PROVISIONAL_CAP
        ):
            allow_saved_reuse = False
            cand_sub_dir = None
            cand_ws_dir = None
            cand_gen = None
            cand_manifest = None
            cand_sub_meta = None

    # Determine whether a prior export was previously committed (to distinguish fresh/W1/W2 from corruption).
    expected_digest = (
        (cand_manifest.manifest_digest if cand_manifest is not None else "")
        or (str(cand_sub_meta.get("manifest_digest") or "") if isinstance(cand_sub_meta, Mapping) else "")
        or str(saved_export_digest or "")
        or (str(current_doc.get("manifest_digest") or "") if isinstance(current_doc, Mapping) else "")
        or (str(ver_json_doc.get("manifest_digest") or "") if isinstance(ver_json_doc, Mapping) else "")
        or (
            str(ver_json_doc["finalized_meta"].get("export_manifest_digest") or "")
            if isinstance(ver_json_doc, Mapping) and isinstance(ver_json_doc.get("finalized_meta"), Mapping)
            else ""
        )
    )
    expected_alg = (
        (cand_manifest.algorithm if cand_manifest is not None else None)
        or (str(cand_sub_meta.get("manifest_algorithm") or "") if isinstance(cand_sub_meta, Mapping) else None)
        or saved_manifest_algorithm
        or (str(current_doc.get("manifest_algorithm") or "") if isinstance(current_doc, Mapping) else None)
        or (str(ver_json_doc.get("manifest_algorithm") or "") if isinstance(ver_json_doc, Mapping) else None)
        or None
    )
    if expected_alg == "":
        expected_alg = None

    interrupted_before_export_commit = bool(
        saved_lifecycle in ("running", "exporting", "closing_timeout")
        and not str(saved_export_digest or "").strip()
        and ver_json_doc is None
    )
    prior_export_committed = bool(
        allow_saved_reuse
        and not interrupted_before_export_commit
        and (
            saved_lifecycle in ("exported", "verifying", "verified", "reported", VERIFICATION_PENDING_STATUS)
            or bool(expected_digest)
            or cand_sub_dir is not None
            or (current_doc is not None and not current_doc.get("quarantined"))
            or (ver_json_doc is not None and ver_json_doc.get("verification") is not None)
        )
    )

    # Check if an existing candidate snapshot is intact.
    snapshot_valid = False
    snap_check: ManifestVerificationResult | None = None
    active_ws_dir: Path | None = None
    active_sub_dir: Path | None = None
    active_gen: int = 0
    active_manifest: DirectoryManifest | None = None
    active_alg: str = MANIFEST_ALGORITHM_V1
    active_digest: str = ""
    legacy_recognized = False
    readonly_changes: tuple[dict[str, Any], ...] = ()
    rebuild_source: str | None = None
    rebuilt_from_dict: dict[str, str] | None = None
    rebuild_count = 0
    reuse_count = 0
    reverify_count = 0
    score_quarantined = False
    quarantine_path: Path | None = None

    if allow_saved_reuse and prior_export_committed and cand_ws_dir is not None and expected_digest:
        snap_check = verify_workspace_manifest(
            cand_ws_dir,
            expected_digest=expected_digest,
            expected_algorithm=expected_alg,
            expected_manifest=cand_manifest,
            exclude_top_level_git=exclude_top_level_git,
        )
        # For N=3 finalized steps, live snapshot must ALSO match review_manifest_digest when recorded.
        review_ok = True
        if snap_check.valid and review_manifest_digest:
            rev_check = verify_workspace_manifest(
                cand_ws_dir,
                expected_digest=review_manifest_digest,
                expected_algorithm=None,
                exclude_top_level_git=exclude_top_level_git,
            )
            review_ok = rev_check.valid
        if snap_check.valid and review_ok:
            snapshot_valid = True
            active_ws_dir = cand_ws_dir
            active_sub_dir = cand_sub_dir
            active_gen = int(cand_gen or 0)
            active_manifest = cand_manifest
            active_alg = snap_check.matched_algorithm or MANIFEST_ALGORITHM_V1
            active_digest = snap_check.actual_digest or expected_digest
            legacy_recognized = bool(snap_check.is_legacy_algorithm)
            readonly_changes = snap_check.readonly_seal_mode_changes
            if legacy_recognized:
                warnings.append(
                    IntegrityWarning(
                        code="legacy_manifest_algorithm_verified",
                        message=(
                            f"Verified legacy submission snapshot for step {step_name} using "
                            f"{active_alg} ({active_digest})."
                        ),
                        expected=expected_digest,
                        actual=active_digest,
                    )
                )

    # Case 1: Snapshot exists and is valid -> check receipt reuse vs re-verify only.
    if snapshot_valid and active_ws_dir is not None:
        if skip_verifier:
            return StepVerificationOutcome(
                verification=None,
                action="skipped",
                export_dir=compat_workspace_path if compat_workspace_path.is_dir() else active_ws_dir,
                submission_dir=active_sub_dir,
                submission_generation=(active_gen if active_gen > 0 else None),
                attempt_id=None,
                receipt_path=None,
                verification_path=None,
                manifest_algorithm=active_alg,
                manifest_digest=active_digest,
                identity=None,
                verifier_identity=verifier_identity,
                legacy_digest_recognized=legacy_recognized,
                readonly_seal_mode_changes=readonly_changes,
                warnings=tuple(warnings),
            )

        receipt_ok, reused_ver, old_rec_doc, att_id, rec_path, rec_reason = _inspect_candidate_receipt(
            verifier_root,
            expected_run_id=run_id,
            expected_task_slug=task_slug,
            expected_step_index=step_index,
            expected_step_name=step_name,
            expected_submission_type=submission_type,
            expected_generation=(active_gen if active_gen > 0 else None),
            expected_manifest_algorithm=active_alg,
            expected_manifest_digest=active_digest,
            verifier_identity=verifier_identity,
            require_trunk_binding=require_trunk_binding,
            expected_trunk_version=bound_trunk_version,
            expected_acceptance_epoch=acceptance_epoch,
        )
        if receipt_ok and reused_ver is not None and valid_step_reward(reused_ver.verified, reused_ver.reward):
            reuse_count = 1
            reused_identity = SubmissionIdentity(
                run_id=run_id,
                task_slug=task_slug,
                step_index=step_index,
                step_name=step_name,
                submission_type=str(submission_type),
                generation=active_gen,
                manifest_algorithm=active_alg,
                manifest_digest=active_digest,
                verifier_image=verifier_identity.verifier_image,
                verifier_config_digest=verifier_identity.verifier_config_digest,
                bound_trunk_version=(bound_trunk_version if require_trunk_binding else None),
                acceptance_epoch=(acceptance_epoch if require_trunk_binding else None),
            )
            _emit_lc(
                "verified",
                export_dir=str(compat_workspace_path if compat_workspace_path.is_dir() else active_ws_dir),
                export_manifest_digest=active_digest,
                export_manifest_algorithm=active_alg,
                submission_generation=(active_gen if active_gen > 0 else None),
                verification_path=str(verifier_root / VERIFICATION_JSON_FILENAME),
            )
            return StepVerificationOutcome(
                verification=reused_ver,
                action="reused",
                export_dir=compat_workspace_path if compat_workspace_path.is_dir() else active_ws_dir,
                submission_dir=active_sub_dir,
                submission_generation=(active_gen if active_gen > 0 else None),
                attempt_id=att_id,
                receipt_path=rec_path,
                verification_path=verifier_root / VERIFICATION_JSON_FILENAME,
                manifest_algorithm=active_alg,
                manifest_digest=active_digest,
                identity=reused_identity,
                verifier_identity=verifier_identity,
                reuse_count=reuse_count,
                reverify_count=0,
                rebuild_count=0,
                legacy_digest_recognized=legacy_recognized,
                readonly_seal_mode_changes=readonly_changes,
                warnings=tuple(warnings),
            )

        # Snapshot valid, but receipt missing or mismatched -> quarantine mismatched receipt & re-verify ONLY!
        if old_rec_doc is not None and rec_reason != "receipt_missing":
            quarantine_path = _write_quarantine_record(
                verifier_root,
                reason=f"receipt_mismatch:{rec_reason}",
                old_receipt=old_rec_doc,
                old_current=current_doc,
                old_verification_json=ver_json_doc,
                manifest_check=snap_check,
            )
            score_quarantined = True
            warnings.append(
                IntegrityWarning(
                    code="verification_receipt_mismatched",
                    message=(
                        f"Saved verification receipt for step {step_name} did not match current submission/verifier "
                        f"identity ({rec_reason}); quarantined old receipt and re-verifying intact snapshot."
                    ),
                    expected=verifier_identity.verifier_config_digest,
                    actual=rec_reason,
                )
            )

        # If snapshot was legacy (no `submissions/<NNN>`), compute v1 digest for the new receipt while keeping files untouched.
        if active_gen == 0 and legacy_recognized:
            active_manifest = build_workspace_manifest(active_ws_dir, exclude_top_level_git=exclude_top_level_git)
            active_alg = active_manifest.algorithm
            active_digest = active_manifest.manifest_digest

        identity = SubmissionIdentity(
            run_id=run_id,
            task_slug=task_slug,
            step_index=step_index,
            step_name=step_name,
            submission_type=str(submission_type),
            generation=active_gen,
            manifest_algorithm=active_alg,
            manifest_digest=active_digest,
            verifier_image=verifier_identity.verifier_image,
            verifier_config_digest=verifier_identity.verifier_config_digest,
            bound_trunk_version=(bound_trunk_version if require_trunk_binding else None),
            acceptance_epoch=(acceptance_epoch if require_trunk_binding else None),
        )
        finalized_meta: dict[str, Any] | None = None
        if require_trunk_binding and acceptance_epoch is not None:
            finalized_meta = {
                "epoch": int(acceptance_epoch),
                "step_index": int(step_index),
                "step_name": step_name,
                "bound_trunk_version": bound_trunk_version or "",
                "export_manifest_digest": active_digest,
                "manifest_algorithm": active_alg,
            }
        assert verify_fn is not None
        _emit_lc(
            "verifying",
            export_manifest_digest=active_digest,
            export_manifest_algorithm=active_alg,
            submission_generation=(active_gen if active_gen > 0 else None),
        )
        ver_res, new_att_id, new_rec_path, new_ver_path, iso_warns = run_isolated_verification(
            step_root=step_root,
            verifier_root=verifier_root,
            sealed_workspace_dir=active_ws_dir,
            submission_dir=active_sub_dir,
            submission_generation=active_gen,
            manifest_algorithm=active_alg,
            manifest_digest=active_digest,
            expected_manifest=active_manifest,
            identity=identity,
            verifier_identity=verifier_identity,
            verify_fn=verify_fn,
            closure_reason=closure_reason,
            cap_reached=cap_reached,
            step_timeout_reached=step_timeout_reached,
            compat_export_dir=(compat_workspace_path if compat_workspace_path.is_dir() else active_ws_dir),
            finalized_meta=finalized_meta,
            exclude_top_level_git=exclude_top_level_git,
            emit_step_name_in_verification_json=emit_step_name_in_verification_json,
        )
        warnings.extend(iso_warns)
        reverify_count = 1
        if ver_res is not None:
            _emit_lc(
                "verified",
                export_dir=str(compat_workspace_path if compat_workspace_path.is_dir() else active_ws_dir),
                export_manifest_digest=active_digest,
                export_manifest_algorithm=active_alg,
                submission_generation=(active_gen if active_gen > 0 else None),
                verification_path=str(new_ver_path) if new_ver_path is not None else None,
            )
        return StepVerificationOutcome(
            verification=ver_res,
            action="reverified",
            export_dir=compat_workspace_path if compat_workspace_path.is_dir() else active_ws_dir,
            submission_dir=active_sub_dir,
            submission_generation=(active_gen if active_gen > 0 else None),
            attempt_id=new_att_id,
            receipt_path=new_rec_path,
            verification_path=new_ver_path,
            manifest_algorithm=active_alg,
            manifest_digest=active_digest,
            identity=identity,
            verifier_identity=verifier_identity,
            reuse_count=0,
            reverify_count=reverify_count,
            rebuild_count=0,
            legacy_digest_recognized=legacy_recognized,
            readonly_seal_mode_changes=readonly_changes,
            score_quarantined=score_quarantined,
            quarantine_path=quarantine_path,
            warnings=tuple(warnings),
        )

    # Case 2: Prior export existed, but snapshot is missing or corrupted (W5/W6 tampering or disk corruption)!
    if prior_export_committed and not snapshot_valid:
        old_rec_for_q: dict[str, Any] | None = None
        if current_doc is not None and isinstance(current_doc.get("active_receipt_path"), str):
            rp = Path(current_doc["active_receipt_path"])
            if not rp.is_absolute():
                rp = (verifier_root / rp).resolve()
            old_rec_for_q = _read_json_dict(rp)
        quarantine_path = _write_quarantine_record(
            verifier_root,
            reason=f"snapshot_corrupted:{snap_check.reason if snap_check else 'snapshot_missing'}",
            old_receipt=old_rec_for_q,
            old_current=current_doc,
            old_verification_json=ver_json_doc,
            manifest_check=snap_check,
        )
        score_quarantined = True
        warnings.append(
            IntegrityWarning(
                code="submission_snapshot_corrupted",
                message=(
                    f"Sealed submission snapshot for step {step_name} failed integrity verification "
                    f"({snap_check.reason if snap_check else 'missing'}); quarantined previous score at {quarantine_path}."
                ),
                expected=expected_digest or "intact_snapshot",
                actual=str(snap_check.actual_digest if snap_check else "missing"),
            )
        )

        # Attempt rebuild ONLY from a verifiable immutable original source (never from a later mutable workspace!).
        rebuilt_pub: PublishedSubmission | None = None
        if rebuild_source_fn is not None:
            rebuild_probe_root = Path(tempfile.mkdtemp(prefix=f"pf-rebuild-probe-{step_name}-"))
            rebuild_probe_ws = rebuild_probe_root / "workspace"
            rebuild_probe_ws.mkdir(parents=True, exist_ok=True)
            try:
                src_info = rebuild_source_fn(rebuild_probe_ws)
                if src_info is not None:
                    src_kind, src_ref = str(src_info[0]), str(src_info[1])
                    # Verify rebuilt tree matches the original recorded digest anchor!
                    anchor_digest = review_manifest_digest or expected_digest
                    anchor_alg = None if review_manifest_digest else expected_alg
                    probe_check = verify_workspace_manifest(
                        rebuild_probe_ws,
                        expected_digest=anchor_digest or None,
                        expected_algorithm=anchor_alg,
                        exclude_top_level_git=exclude_top_level_git,
                    )
                    if probe_check.valid:
                        rebuilt_from_dict = {"kind": src_kind, "ref": src_ref}
                        rebuild_source = f"{src_kind}:{src_ref}"
                        rebuilt_pub = publish_submission_generation(
                            step_root,
                            export_fn=lambda dst: copy_workspace_isolated(rebuild_probe_ws, dst),
                            run_id=run_id,
                            task_slug=task_slug,
                            step_index=step_index,
                            step_name=step_name,
                            submission_type=submission_type,
                            compat_workspace_path=compat_workspace_path,
                            bound_trunk_version=bound_trunk_version,
                            acceptance_epoch=acceptance_epoch,
                            finalized_by=finalized_by,
                            source_kind=src_kind,
                            source_ref=src_ref,
                            rebuilt_from=rebuilt_from_dict,
                            exclude_top_level_git=exclude_top_level_git,
                            seal_readonly=seal_readonly,
                        )
                        rebuild_count = 1
                        warnings.append(
                            IntegrityWarning(
                                code="submission_snapshot_rebuilt",
                                message=(
                                    f"Rebuilt corrupted submission snapshot for step {step_name} from verifiable "
                                    f"source {rebuild_source} into generation {rebuilt_pub.generation:03d}."
                                ),
                                expected=anchor_digest or rebuilt_pub.manifest.manifest_digest,
                                actual=rebuilt_pub.manifest.manifest_digest,
                            )
                        )
                    else:
                        warnings.append(
                            IntegrityWarning(
                                code="submission_rebuild_digest_mismatch",
                                message=(
                                    f"Candidate rebuild source {src_kind}:{src_ref} for step {step_name} did not "
                                    f"match original expected digest ({probe_check.reason}); refusing rebuild."
                                ),
                                expected=anchor_digest or "expected_digest",
                                actual=str(probe_check.actual_digest or "mismatch"),
                            )
                        )
            except Exception as exc:
                warnings.append(
                    IntegrityWarning(
                        code="submission_rebuild_failed",
                        message=f"Failed to rebuild corrupted submission for step {step_name}: {exc}",
                        expected=expected_digest or "verifiable_source",
                        actual=type(exc).__name__,
                    )
                )
            finally:
                with contextlib.suppress(OSError):
                    rmtree_force(rebuild_probe_root)

        if rebuilt_pub is None:
            # Unrebuildable: quarantine old score, mark pending/unverified, emit Warning, NEVER hard-block!
            _mark_verifier_quarantined_pending(
                verifier_root,
                step_index=step_index,
                step_name=step_name,
                quarantine_path=quarantine_path,
                reason="snapshot_corrupted_unrebuildable",
                cap_reached=cap_reached,
            )
            warnings.append(
                IntegrityWarning(
                    code="submission_snapshot_unrebuildable",
                    message=(
                        f"Submission snapshot for step {step_name} is corrupted and has no verifiable original "
                        f"source to rebuild; marked verification pending with null score (quarantined: {quarantine_path})."
                    ),
                    expected=expected_digest or "verifiable_source",
                    actual="unrebuildable",
                )
            )
            _emit_lc(
                VERIFICATION_PENDING_STATUS,
                export_dir=str(compat_workspace_path),
                export_manifest_digest=expected_digest,
                verification_path=None,
                quarantine_path=str(quarantine_path),
            )
            return StepVerificationOutcome(
                verification=None,
                action="quarantined_unrebuildable",
                export_dir=compat_workspace_path if compat_workspace_path.exists() else None,
                submission_dir=cand_sub_dir,
                submission_generation=(cand_gen if cand_gen and cand_gen > 0 else None),
                attempt_id=None,
                receipt_path=None,
                verification_path=None,
                manifest_algorithm=expected_alg,
                manifest_digest=expected_digest or None,
                identity=None,
                verifier_identity=verifier_identity,
                reuse_count=0,
                reverify_count=0,
                rebuild_count=0,
                rebuild_source=None,
                score_quarantined=True,
                quarantine_path=quarantine_path,
                verification_pending=True,
                warnings=tuple(warnings),
            )

        # Rebuild succeeded -> re-verify on isolated copy of the newly published generation!
        _emit_lc(
            "exported",
            export_dir=str(compat_workspace_path),
            export_manifest_digest=rebuilt_pub.manifest.manifest_digest,
            export_manifest_algorithm=rebuilt_pub.manifest.algorithm,
            submission_generation=rebuilt_pub.generation,
            rebuild_source=rebuild_source,
        )
        if skip_verifier:
            return StepVerificationOutcome(
                verification=None,
                action="rebuilt_skipped",
                export_dir=compat_workspace_path,
                submission_dir=rebuilt_pub.submission_dir,
                submission_generation=rebuilt_pub.generation,
                attempt_id=None,
                receipt_path=None,
                verification_path=None,
                manifest_algorithm=rebuilt_pub.manifest.algorithm,
                manifest_digest=rebuilt_pub.manifest.manifest_digest,
                identity=None,
                verifier_identity=verifier_identity,
                rebuild_count=rebuild_count,
                rebuild_source=rebuild_source,
                score_quarantined=score_quarantined,
                quarantine_path=quarantine_path,
                warnings=tuple(warnings),
            )

        identity = SubmissionIdentity(
            run_id=run_id,
            task_slug=task_slug,
            step_index=step_index,
            step_name=step_name,
            submission_type=str(submission_type),
            generation=rebuilt_pub.generation,
            manifest_algorithm=rebuilt_pub.manifest.algorithm,
            manifest_digest=rebuilt_pub.manifest.manifest_digest,
            verifier_image=verifier_identity.verifier_image,
            verifier_config_digest=verifier_identity.verifier_config_digest,
            bound_trunk_version=(bound_trunk_version if require_trunk_binding else None),
            acceptance_epoch=(acceptance_epoch if require_trunk_binding else None),
        )
        finalized_meta = None
        if require_trunk_binding and acceptance_epoch is not None:
            finalized_meta = {
                "epoch": int(acceptance_epoch),
                "step_index": int(step_index),
                "step_name": step_name,
                "bound_trunk_version": bound_trunk_version or "",
                "export_manifest_digest": rebuilt_pub.manifest.manifest_digest,
                "manifest_algorithm": rebuilt_pub.manifest.algorithm,
            }
        assert verify_fn is not None
        _emit_lc(
            "verifying",
            export_manifest_digest=rebuilt_pub.manifest.manifest_digest,
            export_manifest_algorithm=rebuilt_pub.manifest.algorithm,
            submission_generation=rebuilt_pub.generation,
        )
        ver_res, new_att_id, new_rec_path, new_ver_path, iso_warns = run_isolated_verification(
            step_root=step_root,
            verifier_root=verifier_root,
            sealed_workspace_dir=rebuilt_pub.workspace_dir,
            submission_dir=rebuilt_pub.submission_dir,
            submission_generation=rebuilt_pub.generation,
            manifest_algorithm=rebuilt_pub.manifest.algorithm,
            manifest_digest=rebuilt_pub.manifest.manifest_digest,
            expected_manifest=rebuilt_pub.manifest,
            identity=identity,
            verifier_identity=verifier_identity,
            verify_fn=verify_fn,
            closure_reason=closure_reason,
            cap_reached=cap_reached,
            step_timeout_reached=step_timeout_reached,
            compat_export_dir=compat_workspace_path,
            finalized_meta=finalized_meta,
            rebuilt_from=rebuilt_from_dict,
            exclude_top_level_git=exclude_top_level_git,
            emit_step_name_in_verification_json=emit_step_name_in_verification_json,
        )
        warnings.extend(iso_warns)
        reverify_count = 1
        if ver_res is not None:
            _emit_lc(
                "verified",
                export_dir=str(compat_workspace_path),
                export_manifest_digest=rebuilt_pub.manifest.manifest_digest,
                export_manifest_algorithm=rebuilt_pub.manifest.algorithm,
                submission_generation=rebuilt_pub.generation,
                verification_path=str(new_ver_path) if new_ver_path is not None else None,
            )
        return StepVerificationOutcome(
            verification=ver_res,
            action="rebuilt_and_reverified",
            export_dir=compat_workspace_path,
            submission_dir=rebuilt_pub.submission_dir,
            submission_generation=rebuilt_pub.generation,
            attempt_id=new_att_id,
            receipt_path=new_rec_path,
            verification_path=new_ver_path,
            manifest_algorithm=rebuilt_pub.manifest.algorithm,
            manifest_digest=rebuilt_pub.manifest.manifest_digest,
            identity=identity,
            verifier_identity=verifier_identity,
            reuse_count=0,
            reverify_count=reverify_count,
            rebuild_count=rebuild_count,
            rebuild_source=rebuild_source,
            score_quarantined=score_quarantined,
            quarantine_path=quarantine_path,
            warnings=tuple(warnings),
        )

    # Case 3: Fresh export (or W1/W2 where no prior export was ever committed).
    if not allow_fresh_export or export_fn is None:
        return StepVerificationOutcome(
            verification=None,
            action="quarantined_unrebuildable",
            export_dir=None,
            submission_dir=None,
            submission_generation=None,
            attempt_id=None,
            receipt_path=None,
            verification_path=None,
            manifest_algorithm=None,
            manifest_digest=None,
            identity=None,
            verifier_identity=verifier_identity,
            verification_pending=True,
            warnings=tuple(warnings),
        )

    _emit_lc("exporting", export_dir=str(compat_workspace_path))
    published = publish_submission_generation(
        step_root,
        export_fn=export_fn,
        run_id=run_id,
        task_slug=task_slug,
        step_index=step_index,
        step_name=step_name,
        submission_type=submission_type,
        compat_workspace_path=compat_workspace_path,
        bound_trunk_version=bound_trunk_version,
        acceptance_epoch=acceptance_epoch,
        finalized_by=finalized_by,
        source_kind="live_export",
        source_ref=bound_trunk_version,
        exclude_top_level_git=exclude_top_level_git,
        seal_readonly=seal_readonly,
    )

    # Check N=3 confirmed review snapshot manifest match before grading.
    if review_manifest_digest:
        rev_match = verify_workspace_manifest(
            published.workspace_dir,
            expected_digest=review_manifest_digest,
            expected_algorithm=None,
            exclude_top_level_git=exclude_top_level_git,
        )
        if not rev_match.valid:
            diffs: list[dict[str, Any]] = []
            if host_review_dir is not None and host_review_dir.is_dir():
                diffs = diff_workspace_manifests(host_review_dir, published.workspace_dir)
            mismatch_payload = {
                "epoch": acceptance_epoch,
                "step_index": int(step_index),
                "step_name": step_name,
                "bound_trunk_version": bound_trunk_version,
                "review_dir": str(host_review_dir) if host_review_dir is not None else None,
                "export_dir": str(compat_workspace_path),
                "submission_dir": str(published.submission_dir),
                "review_manifest_digest": review_manifest_digest,
                "export_manifest_digest": published.manifest.manifest_digest,
                "manifest_algorithm": published.manifest.algorithm,
                "diffs": diffs,
            }
            _atomic_write_json_fsync(verifier_root / "export_manifest_mismatch.json", mismatch_payload)
            for extra_p in extra_mismatch_paths:
                _atomic_write_json_fsync(extra_p, mismatch_payload)
            warnings.append(
                IntegrityWarning(
                    code="export_manifest_mismatch",
                    message=(
                        f"Exported trunk manifest ({published.manifest.manifest_digest}) did not match confirmed "
                        f"review snapshot manifest ({review_manifest_digest}) for step {step_name} epoch "
                        f"{acceptance_epoch} ({bound_trunk_version}); preserved evidence and refused grading."
                    ),
                    expected=review_manifest_digest,
                    actual=published.manifest.manifest_digest,
                )
            )
            _emit_lc(
                "manifest_mismatch",
                export_dir=str(compat_workspace_path),
                export_manifest_digest=published.manifest.manifest_digest,
                export_manifest_algorithm=published.manifest.algorithm,
                submission_generation=published.generation,
            )
            return StepVerificationOutcome(
                verification=None,
                action="manifest_mismatch",
                export_dir=compat_workspace_path,
                submission_dir=published.submission_dir,
                submission_generation=published.generation,
                attempt_id=None,
                receipt_path=None,
                verification_path=None,
                manifest_algorithm=published.manifest.algorithm,
                manifest_digest=published.manifest.manifest_digest,
                identity=None,
                verifier_identity=verifier_identity,
                manifest_mismatch=True,
                warnings=tuple(warnings),
            )

    _emit_lc(
        "exported",
        export_dir=str(compat_workspace_path),
        export_manifest_digest=published.manifest.manifest_digest,
        export_manifest_algorithm=published.manifest.algorithm,
        submission_generation=published.generation,
    )

    if skip_verifier:
        return StepVerificationOutcome(
            verification=None,
            action="skipped",
            export_dir=compat_workspace_path,
            submission_dir=published.submission_dir,
            submission_generation=published.generation,
            attempt_id=None,
            receipt_path=None,
            verification_path=None,
            manifest_algorithm=published.manifest.algorithm,
            manifest_digest=published.manifest.manifest_digest,
            identity=None,
            verifier_identity=verifier_identity,
            warnings=tuple(warnings),
        )

    identity = SubmissionIdentity(
        run_id=run_id,
        task_slug=task_slug,
        step_index=step_index,
        step_name=step_name,
        submission_type=str(submission_type),
        generation=published.generation,
        manifest_algorithm=published.manifest.algorithm,
        manifest_digest=published.manifest.manifest_digest,
        verifier_image=verifier_identity.verifier_image,
        verifier_config_digest=verifier_identity.verifier_config_digest,
        bound_trunk_version=(bound_trunk_version if require_trunk_binding else None),
        acceptance_epoch=(acceptance_epoch if require_trunk_binding else None),
    )
    finalized_meta = None
    if require_trunk_binding and acceptance_epoch is not None:
        finalized_meta = {
            "epoch": int(acceptance_epoch),
            "step_index": int(step_index),
            "step_name": step_name,
            "bound_trunk_version": bound_trunk_version or "",
            "export_manifest_digest": published.manifest.manifest_digest,
            "manifest_algorithm": published.manifest.algorithm,
        }
    assert verify_fn is not None
    _emit_lc(
        "verifying",
        export_manifest_digest=published.manifest.manifest_digest,
        export_manifest_algorithm=published.manifest.algorithm,
        submission_generation=published.generation,
    )
    ver_res, new_att_id, new_rec_path, new_ver_path, iso_warns = run_isolated_verification(
        step_root=step_root,
        verifier_root=verifier_root,
        sealed_workspace_dir=published.workspace_dir,
        submission_dir=published.submission_dir,
        submission_generation=published.generation,
        manifest_algorithm=published.manifest.algorithm,
        manifest_digest=published.manifest.manifest_digest,
        expected_manifest=published.manifest,
        identity=identity,
        verifier_identity=verifier_identity,
        verify_fn=verify_fn,
        closure_reason=closure_reason,
        cap_reached=cap_reached,
        step_timeout_reached=step_timeout_reached,
        compat_export_dir=compat_workspace_path,
        finalized_meta=finalized_meta,
        exclude_top_level_git=exclude_top_level_git,
        emit_step_name_in_verification_json=emit_step_name_in_verification_json,
    )
    warnings.extend(iso_warns)
    if ver_res is not None:
        _emit_lc(
            "verified",
            export_dir=str(compat_workspace_path),
            export_manifest_digest=published.manifest.manifest_digest,
            export_manifest_algorithm=published.manifest.algorithm,
            submission_generation=published.generation,
            verification_path=str(new_ver_path) if new_ver_path is not None else None,
        )
    return StepVerificationOutcome(
        verification=ver_res,
        action="verified_fresh",
        export_dir=compat_workspace_path,
        submission_dir=published.submission_dir,
        submission_generation=published.generation,
        attempt_id=new_att_id,
        receipt_path=new_rec_path,
        verification_path=new_ver_path,
        manifest_algorithm=published.manifest.algorithm,
        manifest_digest=published.manifest.manifest_digest,
        identity=identity,
        verifier_identity=verifier_identity,
        reuse_count=0,
        reverify_count=0,
        rebuild_count=0,
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# Offline Ledger Reconstruction from Valid Receipts (Requirement 3)
# ---------------------------------------------------------------------------


def load_verified_receipt_for_dir(
    step_root: Path,
    *,
    verifier_root: Path | None = None,
    compat_workspace_path: Path | None = None,
    verify_live_snapshot: bool = True,
) -> tuple[dict[str, Any] | None, VerificationResult | None, ManifestVerificationResult | None, str]:
    """Load an active receipt from `current.json` -> `receipt.json` (or legacy `verification.json`) and verify snapshot."""
    v_root = verifier_root or (step_root / VERIFIER_DIRNAME)
    current_doc = _read_json_dict(v_root / CURRENT_POINTER_FILENAME)
    ver_json_doc = _read_json_dict(v_root / VERIFICATION_JSON_FILENAME)

    receipt_doc: dict[str, Any] | None = None
    ws_dir: Path | None = None
    expected_manifest: DirectoryManifest | None = None
    expected_alg: str | None = None
    expected_dig: str | None = None

    if current_doc is not None:
        if current_doc.get("status") == VERIFICATION_PENDING_STATUS or current_doc.get("quarantined"):
            return current_doc, None, None, "quarantined_pending"
        raw_rp = current_doc.get("active_receipt_path")
        if isinstance(raw_rp, str) and raw_rp.strip():
            rp = Path(raw_rp)
            if not rp.is_absolute():
                rp = (v_root / rp).resolve()
            receipt_doc = _read_json_dict(rp)
        if receipt_doc is None:
            return current_doc, None, None, "receipt_missing"
        raw_id = receipt_doc.get("identity")
        if isinstance(raw_id, Mapping):
            try:
                parsed_id = SubmissionIdentity.from_dict(raw_id)
            except (ValueError, TypeError):
                return receipt_doc, None, None, "identity_invalid"
            if (current_doc.get("identity_digest") != parsed_id.identity_digest
                    or current_doc.get("active_attempt_id") != receipt_doc.get("attempt_id")
                    or current_doc.get("submission_generation") != parsed_id.generation):
                return receipt_doc, None, None, "pointer_mismatch"
            if str(raw_id.get("identity_digest") or "") != parsed_id.identity_digest:
                return receipt_doc, None, None, "identity_digest_corrupt"
            expected_alg = parsed_id.manifest_algorithm or None
            expected_dig = parsed_id.manifest_digest or None
        else:
            return receipt_doc, None, None, "identity_missing"
        raw_ws_rel = current_doc.get("workspace_relpath")
        if isinstance(raw_ws_rel, str) and raw_ws_rel.strip():
            cand = Path(raw_ws_rel)
            ws_dir = (step_root / cand).resolve() if not cand.is_absolute() else cand.resolve()
        elif isinstance(receipt_doc.get("workspace_dir"), str):
            ws_dir = Path(receipt_doc["workspace_dir"])
        raw_mp = receipt_doc.get("manifest_path")
        if isinstance(raw_mp, str) and raw_mp:
            mp = Path(raw_mp)
            raw_m = _read_json_dict(mp)
            if raw_m is not None:
                expected_manifest = DirectoryManifest.from_dict(raw_m)
    elif ver_json_doc is not None:
        if ver_json_doc.get("schema_version") == RECEIPT_SCHEMA_VERSION:
            return ver_json_doc, None, None, "current_pointer_missing"
        if ver_json_doc.get("quarantined") or ver_json_doc.get("status") == VERIFICATION_PENDING_STATUS:
            return ver_json_doc, None, None, "quarantined_pending"
        receipt_doc = ver_json_doc
        fm = ver_json_doc.get("finalized_meta")
        expected_dig = str(
            ver_json_doc.get("manifest_digest")
            or (fm.get("export_manifest_digest") if isinstance(fm, Mapping) else "")
            or ""
        ) or None
        expected_alg = str(ver_json_doc.get("manifest_algorithm") or "") or None
        raw_ed = ver_json_doc.get("export_dir")
        if isinstance(raw_ed, str) and raw_ed.strip():
            ws_dir = Path(raw_ed)
        elif compat_workspace_path is not None:
            ws_dir = compat_workspace_path
    else:
        return None, None, None, "no_receipt"

    if ws_dir is None and compat_workspace_path is not None:
        ws_dir = compat_workspace_path

    mcheck: ManifestVerificationResult | None = None
    if verify_live_snapshot and expected_dig:
        if ws_dir is None or not ws_dir.exists():
            return receipt_doc, None, None, "snapshot_missing"
        mcheck = verify_workspace_manifest(
            ws_dir,
            expected_digest=expected_dig,
            expected_algorithm=expected_alg,
            expected_manifest=expected_manifest,
        )
        if not mcheck.valid:
            return receipt_doc, None, mcheck, f"snapshot_mismatch:{mcheck.reason}"

    ver_res = _parse_verification_result(receipt_doc.get("verification"))
    if ver_res is None:
        return receipt_doc, None, mcheck, "verification_invalid"
    return receipt_doc, ver_res, mcheck, "ok"


def rebuild_chain_summary_from_receipts(
    run_dir: Path,
    *,
    pass_threshold: float = 1.0,
    total_steps: int | None = None,
    selected_steps: int | None = None,
    reward_strategy: str = "mean",
    verify_live_snapshots: bool = True,
    report: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, list[IntegrityWarning]]:
    """Reconstruct a multi-step chain summary strictly from verified per-step receipts on disk."""
    root = Path(run_dir).resolve()
    steps_root = root / "steps"
    report = report or {}
    chain_state = _read_json_dict(steps_root / "chain_state.json") or {}
    state_steps = chain_state.get("steps") if isinstance(chain_state.get("steps"), dict) else {}
    eff_total = (
        total_steps
        if total_steps is not None
        else int(chain_state.get("total_steps") or report.get("total_steps") or 0)
    )
    eff_selected = (
        selected_steps
        if selected_steps is not None
        else int(chain_state.get("selected_steps") or report.get("selected_steps") or eff_total)
    )
    step_records: list[dict[str, Any]] = []
    warnings: list[IntegrityWarning] = []
    cached = {r["step_name"]: r for r in report.get("steps") or [] if isinstance(r, dict) and r.get("step_name")}
    dirs = {d.name for d in steps_root.iterdir() if d.is_dir()} if steps_root.is_dir() else set()
    for name in sorted(dirs | cached.keys()):
        if Path(name).name != name or name in (".", ".."):
            continue
        child = steps_root / name
        v_root = child / VERIFIER_DIRNAME
        prior = cached.get(name, {})
        if prior and step_submission_type(prior) == SubmissionType.PROVISIONAL_CAP:
            # A crash can leave a newer official receipt committed before report replacement.
            pointer = _read_json_dict(v_root / CURRENT_POINTER_FILENAME) or {}
            binding = pointer.get("identity")
            if not isinstance(binding, Mapping) or binding.get("submission_type") not in (
                SubmissionType.OFFICIAL_FINALIZED,
                SubmissionType.OFFICIAL_STEP_TIMEOUT,
            ):
                step_records.append(dict(prior))
                continue
            prior = {}
        if (
            not prior
            and not (v_root / CURRENT_POINTER_FILENAME).is_file()
            and not (v_root / VERIFICATION_JSON_FILENAME).is_file()
        ):
            diagnostics = _list_submission_generations(child / "diagnostics")
            if diagnostics:
                generation, directory = diagnostics[-1]
                meta = _read_json_dict(directory / SUBMISSION_META_FILENAME) or {}
                if meta.get("submission_type") == SubmissionType.PROVISIONAL_CAP:
                    step_records.append(
                        {
                            "step_index": meta.get("step_index"),
                            "step_name": name,
                            "status": "cap_reached",
                            "closure_reason": "wall_timeout",
                            "submission_generation": generation,
                            "trunk_version": meta.get("bound_trunk_version"),
                            "manifest_digest": meta.get("manifest_digest"),
                            "export_dir": str(directory / "workspace"),
                        }
                    )
            continue

        rec_doc, ver_res, mcheck, status_reason = load_verified_receipt_for_dir(
            child,
            verifier_root=v_root,
            compat_workspace_path=child / "workspace",
            verify_live_snapshot=verify_live_snapshots,
        )
        raw_index = prior.get("step_index") or (rec_doc or {}).get("step_index")
        s_idx = raw_index if type(raw_index) is int else 0
        if s_idx <= 0:
            # Infer from chain_state.json by step_name if available
            raw_cs_steps = chain_state.get("steps")
            if isinstance(raw_cs_steps, Mapping):
                for k_str, v_ent in raw_cs_steps.items():
                    if isinstance(v_ent, Mapping) and str(v_ent.get("step_name") or "") == child.name:
                        with contextlib.suppress(ValueError):
                            s_idx = int(k_str)
                            break
        if s_idx <= 0:
            status_reason = "missing_step_index"

        doc = rec_doc or {}
        identity = doc["identity"] if isinstance(doc.get("identity"), Mapping) else {}
        om = doc["outcome_metrics"] if isinstance(doc.get("outcome_metrics"), Mapping) else {}
        state = state_steps.get(str(s_idx), {})
        if not isinstance(state, Mapping):
            state = {}
        floor = state.get("min_reward", prior.get("min_reward"))
        kind = (
            step_submission_type(
                {
                    "submission_type": identity.get("submission_type") or doc.get("submission_type"),
                    "closure_reason": doc.get("closure_reason"),
                    "step_timeout_reached": doc.get("step_timeout_reached"),
                    "cap_reached": om.get("cap_reached"),
                }
            )
            if doc
            else step_submission_type(prior)
        )
        if kind == SubmissionType.LEGACY_UNKNOWN and status_reason != "ok":
            kind = step_submission_type(prior)
        if (
            kind == SubmissionType.LEGACY_UNKNOWN
            and not identity
            and not doc.get("submission_type")
            and om.get("cap_reached") is False
            and doc.get("manifest_digest")
        ):
            kind = SubmissionType.OFFICIAL_FINALIZED
        if status_reason == "ok":
            if kind == SubmissionType.LEGACY_UNKNOWN:
                status_reason = "legacy_unknown"
            elif not mcheck and verify_live_snapshots:
                status_reason = "missing_manifest"
            elif identity and (
                identity.get("step_index") != s_idx
                or identity.get("step_name") != name
                or (prior.get("identity_digest") and identity.get("identity_digest") != prior["identity_digest"])
            ):
                status_reason = "step_identity_mismatch"
            elif not ver_res or not valid_step_reward(ver_res.verified, ver_res.reward):
                status_reason = "unverified"
        if status_reason != "ok" or ver_res is None or rec_doc is None:
            warnings.append(
                IntegrityWarning(
                    code="ledger_receipt_rejected",
                    message=(
                        f"Excluded invalid/unverified receipt for step {child.name} during ledger rebuild "
                        f"({status_reason}); score left null."
                    ),
                    expected="valid_verified_receipt",
                    actual=status_reason,
                )
            )
            step_records.append(
                {
                    **prior,
                    "submission_type": str(kind),
                    "step_index": s_idx,
                    "step_name": child.name,
                    "status": VERIFICATION_PENDING_STATUS,
                    "reward": None,
                    "verified": False,
                    "passed": False,
                    "cap_reached": False,
                    "min_reward": floor,
                    "min_reward_failed": False,
                    "score_quarantined": True,
                    "manifest_digest": (rec_doc or {}).get("manifest_digest"),
                    "manifest_algorithm": (rec_doc or {}).get("manifest_algorithm"),
                    "export_dir": str(child / "workspace"),
                    "verification_path": None,
                    "duration_ms": prior.get("duration_ms", 0),
                    "ctrf_passed": 0,
                    "ctrf_failed": 0,
                    "ctrf_skipped": 0,
                    "ctrf_total": 0,
                }
            )
            continue

        cap_reached = kind == SubmissionType.PROVISIONAL_CAP
        step_timeout_reached = bool(rec_doc.get("step_timeout_reached", False))
        closure_reason = str(
            rec_doc.get("closure_reason")
            or ("wall_timeout" if cap_reached else ("step_timeout" if step_timeout_reached else "finalized"))
        )
        step_status = "cap_reached" if cap_reached else ("step_timeout" if step_timeout_reached else "completed")
        reward = ver_res.reward
        verified = bool(ver_res.verified)
        passed = bool(verified and reward is not None and float(reward) >= float(pass_threshold))
        ident = rec_doc.get("identity") if isinstance(rec_doc.get("identity"), Mapping) else {}
        fm = rec_doc.get("finalized_meta") if isinstance(rec_doc.get("finalized_meta"), Mapping) else {}
        step_records.append(
            {
                **prior,
                "submission_type": str(kind),
                "verification_status": "verified",
                "score_integrity": "valid",
                "step_index": s_idx,
                "step_name": str(rec_doc.get("step_name") or child.name),
                "status": step_status,
                "closure_reason": closure_reason,
                "step_timeout_reached": step_timeout_reached,
                "reward": reward,
                "verified": verified,
                "passed": passed,
                "cap_reached": cap_reached,
                "min_reward": floor,
                "min_reward_failed": False,
                "manifest_digest": rec_doc.get("manifest_digest") or ident.get("manifest_digest"),
                "manifest_algorithm": (
                    (mcheck.matched_algorithm if mcheck is not None else None)
                    or rec_doc.get("manifest_algorithm")
                    or ident.get("manifest_algorithm")
                ),
                "identity_digest": ident.get("identity_digest"),
                "submission_generation": ident.get("generation"),
                "attempt_id": rec_doc.get("attempt_id"),
                "export_dir": str(child / "workspace"),
                "verification_path": str(v_root / VERIFICATION_JSON_FILENAME),
                "duration_ms": int(ver_res.duration_ms),
                "trunk_version": ident.get("bound_trunk_version") or fm.get("bound_trunk_version"),
                "acceptance_epoch": ident.get("acceptance_epoch") or fm.get("epoch"),
                "reward_details": dict(ver_res.reward_details),
                "ctrf_passed": int(ver_res.ctrf_passed),
                "ctrf_failed": int(ver_res.ctrf_failed),
                "ctrf_skipped": int(ver_res.ctrf_skipped),
                "ctrf_total": int(ver_res.ctrf_total),
                "rebuilt_from_receipt": True,
            }
        )

    # A lone chain_state may only contain RPC window metadata, even for a single task.
    if not step_records and not report:
        return None, warnings

    step_records.sort(key=lambda r: int(r.get("step_index") or 0))
    # Without the declared chain length, a prefix cannot prove full success.
    eff_selected = max(eff_selected, len(step_records))
    summary = build_multi_step_summary(
        step_records,
        total_steps=eff_total,
        selected_steps=eff_selected,
        reward_strategy=reward_strategy,
        pass_threshold=pass_threshold,
        stopped_early=bool(report.get("stopped_early", len(step_records) < eff_total)),
        stop_reason=report.get("stop_reason"),
    )
    summary["rebuilt_from_receipts"] = True
    return summary, warnings


__all__ = [
    "ATTEMPTS_DIRNAME",
    "CURRENT_POINTER_FILENAME",
    "CURRENT_POINTER_SCHEMA_VERSION",
    "LEGACY_MANIFEST_ALGORITHM_HARBOR_V0",
    "LEGACY_MANIFEST_ALGORITHM_TRUNK_GATE_V0",
    "MANIFEST_ALGORITHM_V1",
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA_VERSION",
    "QUARANTINED_DIRNAME",
    "QUARANTINE_SCHEMA_VERSION",
    "RECEIPT_FILENAME",
    "RECEIPT_SCHEMA_VERSION",
    "SUBMISSIONS_DIRNAME",
    "SUBMISSION_META_FILENAME",
    "SUBMISSION_META_SCHEMA_VERSION",
    "SUBMISSION_STAGING_PREFIX",
    "VERIFICATION_JSON_FILENAME",
    "VERIFICATION_PENDING_STATUS",
    "DirectoryManifest",
    "DirectoryManifestEntry",
    "ManifestVerificationResult",
    "PublishedSubmission",
    "StepVerificationOutcome",
    "SubmissionIdentity",
    "SubmissionType",
    "VerifierIdentity",
    "atomic_switch_compat_symlink",
    "build_workspace_manifest",
    "classify_permission_change",
    "cleanup_stale_submission_staging",
    "compute_legacy_harbor_manifest_digest",
    "compute_legacy_trunk_gate_manifest_digest",
    "compute_verifier_identity",
    "compute_workspace_manifest_digest",
    "copy_workspace_isolated",
    "load_verified_receipt_for_dir",
    "publish_submission_generation",
    "rebuild_chain_summary_from_receipts",
    "resolve_or_verify_step_submission",
    "resolve_submission_type",
    "rmtree_force",
    "run_isolated_verification",
    "seal_tree_readonly",
    "unseal_tree_writable",
    "verify_workspace_manifest",
]
