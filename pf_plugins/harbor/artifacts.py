"""Artifact extraction, exclude matching, and verifier tar-stream staging."""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import os
import shutil
import stat
import tarfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from pathspec import PathSpec

from pf_plugins.harbor.spec import ArtifactSpec, MultiStepSpec

MANIFEST_ALGORITHM_V1 = "pf.manifest.v1"
LEGACY_MANIFEST_ALGORITHM_TRUNK_GATE_V0 = "legacy.trunk_gate.v0"
LEGACY_MANIFEST_ALGORITHM_HARBOR_V0 = "legacy.harbor_artifacts.v0"
MANIFEST_SCHEMA_VERSION = "pf.submission_manifest.v1"


@dataclass(frozen=True, slots=True)
class DirectoryManifestEntry:
    """Single canonical entry in a versioned directory manifest (`pf.manifest.v1`)."""

    path: str
    kind: str  # "dir" | "file" | "symlink"
    size: int | None = None
    sha256: str | None = None
    exec_bits: str | None = None
    executable: bool | None = None
    raw_mode: str | None = None
    empty: bool | None = None
    target: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": self.path, "kind": self.kind}
        if self.kind == "file":
            out["size"] = int(self.size or 0)
            out["sha256"] = str(self.sha256 or "")
            out["exec_bits"] = str(self.exec_bits or "0")
            out["executable"] = bool(self.executable)
            if self.raw_mode is not None:
                out["raw_mode"] = self.raw_mode
        elif self.kind == "dir":
            out["empty"] = bool(self.empty)
            if self.raw_mode is not None:
                out["raw_mode"] = self.raw_mode
        elif self.kind == "symlink":
            out["target"] = str(self.target or "")
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DirectoryManifestEntry:
        kind = str(data.get("kind") or "")
        return cls(
            path=str(data.get("path") or ""),
            kind=kind,
            size=int(data["size"]) if data.get("size") is not None else None,
            sha256=str(data["sha256"]) if data.get("sha256") is not None else None,
            exec_bits=str(data["exec_bits"]) if data.get("exec_bits") is not None else None,
            executable=bool(data["executable"]) if data.get("executable") is not None else None,
            raw_mode=str(data["raw_mode"]) if data.get("raw_mode") is not None else None,
            empty=bool(data["empty"]) if data.get("empty") is not None else None,
            target=str(data["target"]) if data.get("target") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class DirectoryManifest:
    """Versioned directory manifest covering paths, types, bytes, exec bits, empty dirs, and symlinks."""

    schema_version: str
    algorithm: str
    manifest_digest: str
    entries: tuple[DirectoryManifestEntry, ...]
    file_count: int
    dir_count: int
    empty_dir_count: int
    symlink_count: int
    total_bytes: int
    exclude_top_level_git: bool = False
    sealed_readonly: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "algorithm": self.algorithm,
            "manifest_digest": self.manifest_digest,
            "file_count": int(self.file_count),
            "dir_count": int(self.dir_count),
            "empty_dir_count": int(self.empty_dir_count),
            "symlink_count": int(self.symlink_count),
            "total_bytes": int(self.total_bytes),
            "exclude_top_level_git": bool(self.exclude_top_level_git),
            "sealed_readonly": bool(self.sealed_readonly),
            "entries": [entry.to_dict() for entry in self.entries],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DirectoryManifest:
        raw_entries = data.get("entries") or ()
        entries = tuple(
            DirectoryManifestEntry.from_dict(item)
            for item in raw_entries
            if isinstance(item, Mapping)
        )
        return cls(
            schema_version=str(data.get("schema_version") or MANIFEST_SCHEMA_VERSION),
            algorithm=str(data.get("algorithm") or MANIFEST_ALGORITHM_V1),
            manifest_digest=str(data.get("manifest_digest") or ""),
            entries=entries,
            file_count=int(data.get("file_count") or 0),
            dir_count=int(data.get("dir_count") or 0),
            empty_dir_count=int(data.get("empty_dir_count") or 0),
            symlink_count=int(data.get("symlink_count") or 0),
            total_bytes=int(data.get("total_bytes") or 0),
            exclude_top_level_git=bool(data.get("exclude_top_level_git", False)),
            sealed_readonly=bool(data.get("sealed_readonly", False)),
        )


@dataclass(frozen=True, slots=True)
class ManifestVerificationResult:
    """Outcome of verifying a directory tree against a digest and/or versioned manifest."""

    valid: bool
    matched_algorithm: str | None
    expected_digest: str | None
    actual_digest: str | None
    is_legacy_algorithm: bool = False
    readonly_seal_mode_changes: tuple[dict[str, Any], ...] = ()
    unexpected_changes: tuple[dict[str, Any], ...] = ()
    reason: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "matched_algorithm": self.matched_algorithm,
            "expected_digest": self.expected_digest,
            "actual_digest": self.actual_digest,
            "is_legacy_algorithm": bool(self.is_legacy_algorithm),
            "readonly_seal_mode_changes": list(self.readonly_seal_mode_changes),
            "unexpected_changes": list(self.unexpected_changes),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class StepWorkdirOverlayResult:
    """Result of overlaying a single Multi-step-SWE step's `workdir/` onto a target workspace."""

    step_name: str
    source_dir: Path | None
    applied_files: tuple[str, ...] = ()
    skipped_files: tuple[str, ...] = ()
    overwritten_files: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_name": self.step_name,
            "source_dir": str(self.source_dir) if self.source_dir is not None else None,
            "applied_files": list(self.applied_files),
            "skipped_files": list(self.skipped_files),
            "overwritten_files": list(self.overwritten_files),
        }


@dataclass(frozen=True, slots=True)
class WorkspaceSnapshotResult:
    """Result of producing an isolated clean snapshot of a workspace tree."""

    snapshot_dir: Path
    file_count: int
    total_bytes: int
    manifest_digest: str
    excluded_top_level_git: bool
    manifest_algorithm: str = MANIFEST_ALGORITHM_V1

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_dir": str(self.snapshot_dir),
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "manifest_digest": self.manifest_digest,
            "manifest_algorithm": self.manifest_algorithm,
            "excluded_top_level_git": self.excluded_top_level_git,
        }


@dataclass(frozen=True, slots=True)
class ExtractedArtifact:
    """Result of extracting a single declared `ArtifactSpec` into a host staging directory."""

    spec: ArtifactSpec
    target_path: str
    staged_path: Path
    exists: bool
    is_dir: bool
    file_count: int
    total_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.spec.source,
            "destination": self.spec.destination,
            "exclude": list(self.spec.exclude),
            "target_path": self.target_path,
            "staged_path": str(self.staged_path),
            "exists": self.exists,
            "is_dir": self.is_dir,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
        }


def _normalize_exclude_pattern(raw: str) -> str:
    p = raw.strip()
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def is_excluded(relpath: str, patterns: Sequence[str], *, is_dir: bool = False) -> bool:
    """Evaluate Harbor `exclude` rules against a POSIX path relative to `ArtifactSpec.source`.

    Supports all patterns observed across Terminal-Bench 4.0 and Multi-step-SWE:
    - Bare directory or file names (`node_modules`, `__pycache__`, `build`, `ccache`)
    - Leading `./` patterns (`./megatron_parallel.py`)
    - Wildcards and globs (`*.pyc`, `**/*.test`, `.git/**`, `**/core.*`)
    - Relative subpaths (`boringssl/build`, `tests-public/**`)
    """
    if not patterns:
        return False

    clean_rel = relpath.strip("/")
    if not clean_rel or clean_rel == ".":
        return False

    parts = PurePosixPath(clean_rel).parts
    basename = parts[-1]
    normalized_patterns = [_normalize_exclude_pattern(p) for p in patterns if _normalize_exclude_pattern(p)]
    if not normalized_patterns:
        return False

    for pat in normalized_patterns:
        bare = pat.rstrip("/")
        if "/" not in bare:
            # Bare component/glob pattern (e.g. `node_modules`, `*.pyc`, `build`).
            if fnmatch.fnmatchcase(basename, bare) or any(fnmatch.fnmatchcase(part, bare) for part in parts):
                return True
        else:
            # Explicit relative path or recursive glob (e.g. `boringssl/build`, `build/**`, `**/*.o`).
            if clean_rel == bare or clean_rel.startswith(f"{bare}/"):
                return True
            if bare.endswith("/**"):
                prefix = bare[:-3].rstrip("/")
                if prefix and (clean_rel == prefix or clean_rel.startswith(f"{prefix}/")):
                    return True
            if bare.startswith("**/"):
                suffix = bare[3:]
                if "/" not in suffix:
                    if fnmatch.fnmatchcase(basename, suffix) or any(fnmatch.fnmatchcase(part, suffix) for part in parts):
                        return True
                elif fnmatch.fnmatchcase(clean_rel, suffix) or fnmatch.fnmatchcase(clean_rel, bare):
                    return True
            if fnmatch.fnmatchcase(clean_rel, bare):
                return True

    # Fallback to gitwildmatch semantics via `pathspec` for complex globs.
    spec = PathSpec.from_lines("gitignore", normalized_patterns)
    candidate = f"{clean_rel}/" if is_dir else clean_rel
    return spec.match_file(candidate) or spec.match_file(clean_rel)


def validate_workdir_artifacts(artifacts: Sequence[ArtifactSpec], workdir: str) -> None:
    """Validate that every declared `ArtifactSpec.source` resides within `workdir` (UNC-03 boundary)."""
    norm_wd = workdir.rstrip("/") or "/"
    prefix = "/" if norm_wd == "/" else f"{norm_wd}/"
    for spec in artifacts:
        src = spec.source.rstrip("/") or "/"
        if src != norm_wd and not src.startswith(prefix):
            raise ValueError(
                f"artifact source {spec.source!r} is outside workdir {norm_wd!r} "
                "(UNC-03: only artifacts within WORKDIR are supported without extra_source_root)"
            )


def _resolve_host_source(
    spec: ArtifactSpec,
    workspace_dir: Path,
    workdir: str,
    extra_source_root: Path | None,
    *,
    reject_out_of_workdir: bool = True,
) -> Path | None:
    """Resolve `ArtifactSpec.source` (container path) to a host path."""
    norm_wd = workdir.rstrip("/") or "/"
    src = spec.source.rstrip("/") or "/"

    if src == norm_wd:
        return workspace_dir

    prefix = "/" if norm_wd == "/" else f"{norm_wd}/"
    if src.startswith(prefix):
        rel = src[len(prefix) :]
        candidate = (workspace_dir / rel).resolve()
        ws_root = workspace_dir.resolve()
        if candidate != ws_root and ws_root not in candidate.parents:
            raise ValueError(f"artifact path escapes workspace root: {spec.source!r}")
        return workspace_dir / rel

    if extra_source_root is not None:
        rel = src.lstrip("/")
        candidate = (extra_source_root / rel).resolve()
        extra_root = extra_source_root.resolve()
        if candidate != extra_root and extra_root not in candidate.parents:
            raise ValueError(f"artifact path escapes extra source root: {spec.source!r}")
        return extra_source_root / rel

    if reject_out_of_workdir:
        raise ValueError(
            f"artifact source {spec.source!r} is outside workdir {norm_wd!r} "
            "(UNC-03: provide extra_source_root or restrict artifacts to WORKDIR)"
        )
    return None


def _is_within_root(candidate: Path, root: Path) -> bool:
    return candidate == root or root in candidate.parents


def _check_target_relpath(target_root: Path, rel_posix: str) -> Path:
    parts = [p for p in PurePosixPath(rel_posix).parts if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts) or rel_posix.startswith("/"):
        raise ValueError(f"unsafe relative path in step workdir: {rel_posix!r}")
    cur = target_root
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            resolved = cur.resolve()
            if not _is_within_root(resolved, target_root):
                raise ValueError(f"target workspace symlink escapes workspace root: {rel_posix!r} -> {resolved}")
    resolved_final = cur.resolve()
    if not _is_within_root(resolved_final, target_root):
        raise ValueError(f"target path escapes workspace root: {rel_posix!r}")
    return cur


def _hash_regular_file(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            total += len(chunk)
            hasher.update(chunk)
    return total, hasher.hexdigest()


def _finalize_manifest_digest(records: list[tuple[str, str]]) -> str:
    hasher = hashlib.sha256()
    for _, line in sorted(records, key=lambda item: item[0]):
        hasher.update(line.encode("utf-8"))
    return f"sha256:{hasher.hexdigest()}"


def overlay_step_workdir(
    step: MultiStepSpec,
    target_workspace: Path,
    *,
    skip_gitkeep: bool = True,
    skip_git: bool = True,
) -> StepWorkdirOverlayResult:
    """Overlay ONLY `step.workdir_dir` onto `target_workspace` (MT-01).

    Preserves unrelated existing files, overwrites colliding files, creates parent
    directories, preserves executable permissions, and rejects path traversal or
    symlinks escaping `step.workdir_dir` or `target_workspace`. When `skip_git=True`,
    any top-level `.git` entry inside `step.workdir_dir` is skipped so a Git
    worktree's `.git` file or repository metadata can never be clobbered.
    """
    raw_workdir = step.workdir_dir
    if raw_workdir is None or not (raw_workdir.exists() or raw_workdir.is_symlink()):
        return StepWorkdirOverlayResult(step_name=step.name, source_dir=raw_workdir)

    step_root = step.step_dir.resolve()
    source_root = raw_workdir.resolve()
    if not _is_within_root(source_root, step_root):
        raise ValueError(f"step workdir {raw_workdir!r} escapes step directory {step_root!r}")
    if not source_root.is_dir():
        raise ValueError(f"step workdir is not a directory: {raw_workdir!r}")

    target_root = target_workspace.resolve()
    target_root.mkdir(parents=True, exist_ok=True)

    applied: list[str] = []
    skipped: list[str] = []
    overwritten: list[str] = []

    for dirpath, dirnames, filenames in os.walk(source_root, followlinks=False):
        cur_dir = Path(dirpath)
        rel_dir = cur_dir.relative_to(source_root)
        rel_dir_posix = "" if str(rel_dir) == "." else rel_dir.as_posix()

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            sub_rel = f"{rel_dir_posix}/{dname}" if rel_dir_posix else dname
            if skip_git and not rel_dir_posix and dname == ".git":
                skipped.append(sub_rel)
                continue
            sub_path = cur_dir / dname
            if sub_path.is_symlink():
                link_target = os.readlink(sub_path)
                if os.path.isabs(link_target):
                    raise ValueError(f"absolute symlink rejected in step workdir: {sub_rel!r} -> {link_target!r}")
                resolved_src = (sub_path.parent / link_target).resolve()
                if not _is_within_root(resolved_src, source_root):
                    raise ValueError(f"symlink escapes step workdir: {sub_rel!r} -> {link_target!r}")
                dst_link = _check_target_relpath(target_root, sub_rel)
                resolved_dst_target = (dst_link.parent / link_target).resolve()
                if not _is_within_root(resolved_dst_target, target_root):
                    raise ValueError(f"symlink target escapes target workspace: {sub_rel!r} -> {link_target!r}")
                existed = dst_link.exists() or dst_link.is_symlink()
                dst_link.parent.mkdir(parents=True, exist_ok=True)
                if dst_link.is_symlink() or dst_link.is_file():
                    dst_link.unlink()
                elif dst_link.is_dir():
                    raise IsADirectoryError(f"cannot replace directory with symlink: {dst_link}")
                os.symlink(link_target, dst_link)
                applied.append(sub_rel)
                if existed:
                    overwritten.append(sub_rel)
                continue

            if not _is_within_root(sub_path.resolve(), source_root):
                raise ValueError(f"directory escapes step workdir: {sub_rel!r}")
            _check_target_relpath(target_root, sub_rel)
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            file_rel = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            src_file = cur_dir / fname

            if skip_git and not rel_dir_posix and fname == ".git":
                skipped.append(file_rel)
                continue
            if skip_gitkeep and fname == ".gitkeep":
                skipped.append(file_rel)
                continue

            dst_file = _check_target_relpath(target_root, file_rel)

            if src_file.is_symlink():
                link_target = os.readlink(src_file)
                if os.path.isabs(link_target):
                    raise ValueError(f"absolute symlink rejected in step workdir: {file_rel!r} -> {link_target!r}")
                resolved_src = (src_file.parent / link_target).resolve()
                if not _is_within_root(resolved_src, source_root):
                    raise ValueError(f"symlink escapes step workdir: {file_rel!r} -> {link_target!r}")
                resolved_dst_target = (dst_file.parent / link_target).resolve()
                if not _is_within_root(resolved_dst_target, target_root):
                    raise ValueError(f"symlink target escapes target workspace: {file_rel!r} -> {link_target!r}")
                existed = dst_file.exists() or dst_file.is_symlink()
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                if dst_file.is_symlink() or dst_file.is_file():
                    dst_file.unlink()
                elif dst_file.is_dir():
                    raise IsADirectoryError(f"cannot replace directory with symlink: {dst_file}")
                os.symlink(link_target, dst_file)
                applied.append(file_rel)
                if existed:
                    overwritten.append(file_rel)
                continue

            st = os.lstat(src_file)
            if not stat.S_ISREG(st.st_mode):
                skipped.append(file_rel)
                continue

            if not _is_within_root(src_file.resolve(), source_root):
                raise ValueError(f"file escapes step workdir: {file_rel!r}")

            existed = dst_file.exists() or dst_file.is_symlink()
            if dst_file.is_dir() and not dst_file.is_symlink():
                raise IsADirectoryError(f"cannot overwrite directory with file: {dst_file}")
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            if dst_file.is_symlink() or dst_file.is_file():
                dst_file.unlink()
            shutil.copy2(src_file, dst_file)
            applied.append(file_rel)
            if existed:
                overwritten.append(file_rel)

    return StepWorkdirOverlayResult(
        step_name=step.name,
        source_dir=source_root,
        applied_files=tuple(sorted(applied)),
        skipped_files=tuple(sorted(skipped)),
        overwritten_files=tuple(sorted(overwritten)),
    )


def classify_permission_change(
    expected_mode: int,
    actual_mode: int,
    *,
    is_dir: bool = False,
) -> str:
    """Classify a POSIX mode delta to distinguish read-only sealing from tampering.

    Returns one of:
    - ``"unchanged"``: exact permission bits match.
    - ``"readonly_seal"``: only write bits (`0o222`) were removed and/or read/dir-traverse
      bits (`0o444` on files, `0o555` on dirs) were added, while file executable bits
      (`0o111`) and special bits (`0o7000`) remained intact.
    - ``"exec_bit_changed"``: a regular file's executable bits (`0o111`) changed.
    - ``"mode_tampered"``: any other permission change (e.g., write bit newly added or
      special bits modified).
    """
    exp = int(expected_mode) & 0o7777
    act = int(actual_mode) & 0o7777
    if exp == act:
        return "unchanged"
    if (exp & 0o7000) != (act & 0o7000):
        return "mode_tampered"
    if not is_dir and (exp & 0o111) != (act & 0o111):
        return "exec_bit_changed"
    # Read-only seal / readability hardening never adds write bits (`0o222`) and never drops read bits (`0o444`).
    write_added = (act & 0o222) & ~(exp & 0o222)
    read_dropped = (exp & 0o444) & ~(act & 0o444)
    if write_added != 0 or read_dropped != 0:
        return "mode_tampered"
    if is_dir:
        exec_dropped = (exp & 0o111) & ~(act & 0o111)
        if exec_dropped != 0:
            return "mode_tampered"
    return "readonly_seal"


def seal_tree_readonly(root_dir: Path) -> None:
    """Seal a materialized workspace tree read-only while preserving exact file executable bits."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        return
    dirs_bottom_up: list[Path] = []
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        dirs_bottom_up.append(cur)
        for fname in filenames:
            fp = cur / fname
            if fp.is_symlink():
                continue
            with contextlib.suppress(OSError):
                st = os.lstat(fp)
                os.chmod(fp, (stat.S_IMODE(st.st_mode) & ~0o222) | 0o444)
    for dp in reversed(dirs_bottom_up):
        if dp.is_symlink():
            continue
        with contextlib.suppress(OSError):
            st = os.lstat(dp)
            os.chmod(dp, (stat.S_IMODE(st.st_mode) & ~0o222) | 0o555)


def unseal_tree_writable(root_dir: Path) -> None:
    """Restore owner write/traverse bits on a tree (e.g., before removing a sealed temporary copy)."""
    root = Path(root_dir)
    if not root.exists() or root.is_symlink():
        return
    if not root.is_dir():
        with contextlib.suppress(OSError):
            st = os.lstat(root)
            os.chmod(root, stat.S_IMODE(st.st_mode) | 0o600)
        return
    with contextlib.suppress(OSError):
        st = os.lstat(root)
        os.chmod(root, stat.S_IMODE(st.st_mode) | 0o700)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        for dname in dirnames:
            dp = cur / dname
            if dp.is_symlink():
                continue
            with contextlib.suppress(OSError):
                st = os.lstat(dp)
                os.chmod(dp, stat.S_IMODE(st.st_mode) | 0o700)
        for fname in filenames:
            fp = cur / fname
            if fp.is_symlink():
                continue
            with contextlib.suppress(OSError):
                st = os.lstat(fp)
                os.chmod(fp, stat.S_IMODE(st.st_mode) | 0o600)


def rmtree_force(path: Path) -> None:
    """Remove a directory tree or symlink cleanly, restoring owner write bits on read-only entries first."""
    target = Path(path)
    if target.is_symlink() or target.is_file():
        target.unlink(missing_ok=True)
        return
    if not target.exists():
        return
    unseal_tree_writable(target)
    shutil.rmtree(target, ignore_errors=False)


def _canonical_v1_digest_from_entries(entries: Sequence[DirectoryManifestEntry]) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"{MANIFEST_ALGORITHM_V1}\n".encode())
    for entry in sorted(entries, key=lambda e: e.path):
        if entry.kind == "dir":
            line = json.dumps(["D", entry.path], separators=(",", ":"), ensure_ascii=False) + "\n"
        elif entry.kind == "file":
            line = (
                json.dumps(
                    ["F", entry.path, str(entry.exec_bits or "0"), int(entry.size or 0), str(entry.sha256 or "")],
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                + "\n"
            )
        elif entry.kind == "symlink":
            line = json.dumps(["L", entry.path, str(entry.target or "")], separators=(",", ":"), ensure_ascii=False) + "\n"
        else:
            continue
        hasher.update(line.encode("utf-8", errors="surrogateescape"))
    return f"sha256:{hasher.hexdigest()}"


def build_workspace_manifest(
    root_dir: Path,
    *,
    exclude_top_level_git: bool = False,
    exclude_patterns: Sequence[str] = (),
    sealed_readonly: bool = False,
) -> DirectoryManifest:
    """Build a versioned `pf.manifest.v1` directory manifest and deterministic digest."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"directory not found for manifest: {root}")

    entries_by_path: dict[str, DirectoryManifestEntry] = {}
    dir_has_child: dict[str, bool] = {}
    file_count = 0
    dir_count = 0
    symlink_count = 0
    total_bytes = 0

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur_dir = Path(dirpath)
        rel_dir = cur_dir.relative_to(root)
        rel_dir_posix = "" if str(rel_dir) == "." else rel_dir.as_posix()

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            sub_rel = f"{rel_dir_posix}/{dname}" if rel_dir_posix else dname
            if exclude_top_level_git and not rel_dir_posix and dname == ".git":
                continue
            if exclude_patterns and is_excluded(sub_rel, exclude_patterns, is_dir=True):
                continue
            if rel_dir_posix:
                dir_has_child[rel_dir_posix] = True
            sub_path = cur_dir / dname
            st = os.lstat(sub_path)
            if stat.S_ISLNK(st.st_mode):
                symlink_count += 1
                entries_by_path[sub_rel] = DirectoryManifestEntry(
                    path=sub_rel,
                    kind="symlink",
                    target=os.readlink(sub_path),
                )
                continue
            if stat.S_ISDIR(st.st_mode):
                dir_count += 1
                dir_has_child.setdefault(sub_rel, False)
                entries_by_path[sub_rel] = DirectoryManifestEntry(
                    path=sub_rel,
                    kind="dir",
                    raw_mode=f"{stat.S_IMODE(st.st_mode):o}",
                    empty=True,
                )
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            file_rel = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            if exclude_top_level_git and not rel_dir_posix and fname == ".git":
                continue
            if exclude_patterns and is_excluded(file_rel, exclude_patterns, is_dir=False):
                continue
            if rel_dir_posix:
                dir_has_child[rel_dir_posix] = True
            fpath = cur_dir / fname
            st = os.lstat(fpath)
            if stat.S_ISLNK(st.st_mode):
                symlink_count += 1
                entries_by_path[file_rel] = DirectoryManifestEntry(
                    path=file_rel,
                    kind="symlink",
                    target=os.readlink(fpath),
                )
            elif stat.S_ISREG(st.st_mode):
                size, fhash = _hash_regular_file(fpath)
                exec_int = stat.S_IMODE(st.st_mode) & 0o111
                file_count += 1
                total_bytes += size
                entries_by_path[file_rel] = DirectoryManifestEntry(
                    path=file_rel,
                    kind="file",
                    size=size,
                    sha256=fhash,
                    exec_bits=f"{exec_int:o}",
                    executable=bool(exec_int != 0),
                    raw_mode=f"{stat.S_IMODE(st.st_mode):o}",
                )

    final_entries: list[DirectoryManifestEntry] = []
    empty_dir_count = 0
    for rel in sorted(entries_by_path):
        e = entries_by_path[rel]
        if e.kind == "dir":
            is_empty = not dir_has_child.get(rel, False)
            if is_empty:
                empty_dir_count += 1
            final_entries.append(
                DirectoryManifestEntry(
                    path=e.path,
                    kind="dir",
                    raw_mode=e.raw_mode,
                    empty=is_empty,
                )
            )
        else:
            final_entries.append(e)

    digest = _canonical_v1_digest_from_entries(final_entries)
    return DirectoryManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        algorithm=MANIFEST_ALGORITHM_V1,
        manifest_digest=digest,
        entries=tuple(final_entries),
        file_count=file_count,
        dir_count=dir_count,
        empty_dir_count=empty_dir_count,
        symlink_count=symlink_count,
        total_bytes=total_bytes,
        exclude_top_level_git=bool(exclude_top_level_git),
        sealed_readonly=bool(sealed_readonly),
    )


def compute_workspace_manifest_digest(
    root_dir: Path,
    *,
    exclude_top_level_git: bool = False,
    exclude_patterns: Sequence[str] = (),
) -> str:
    """Compute the unified canonical `pf.manifest.v1` `sha256:<hex>` digest for a directory tree."""
    return build_workspace_manifest(
        root_dir,
        exclude_top_level_git=exclude_top_level_git,
        exclude_patterns=exclude_patterns,
    ).manifest_digest


def compute_legacy_trunk_gate_manifest_digest(
    root_dir: Path,
    *,
    exclude_top_level_git: bool = False,
    exclude_patterns: Sequence[str] = (),
) -> str:
    """Compute legacy pre-7.2 `pf_runner.trunk_gate` digest (`legacy.trunk_gate.v0`) for backward verification."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"directory not found for legacy trunk_gate digest: {root}")
    manifest = hashlib.sha256()
    entries: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = cur.relative_to(root).as_posix()
        if rel_dir != ".":
            entries.append((rel_dir + "/", cur))
        kept_dirs: list[str] = []
        for dname in list(dirnames):
            sub_rel = dname if rel_dir == "." else f"{rel_dir}/{dname}"
            if exclude_top_level_git and rel_dir == "." and dname == ".git":
                continue
            if exclude_patterns and is_excluded(sub_rel, exclude_patterns, is_dir=True):
                continue
            dp = cur / dname
            if dp.is_symlink():
                entries.append((sub_rel, dp))
            else:
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            sub_rel = fname if rel_dir == "." else f"{rel_dir}/{fname}"
            if exclude_top_level_git and rel_dir == "." and fname == ".git":
                continue
            if exclude_patterns and is_excluded(sub_rel, exclude_patterns, is_dir=False):
                continue
            entries.append((sub_rel, cur / fname))
    entries.sort(key=lambda item: item[0])
    for rel, path in entries:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            target = os.readlink(path)
            manifest.update(f"L\t{rel}\t{target}\n".encode("utf-8", errors="surrogateescape"))
        elif stat.S_ISDIR(st.st_mode):
            manifest.update(f"D\t{rel}\n".encode("utf-8", errors="surrogateescape"))
        elif stat.S_ISREG(st.st_mode):
            size, fhash = _hash_regular_file(path)
            mode = stat.S_IMODE(st.st_mode) & 0o111
            manifest.update(
                f"F\t{rel}\t{mode:o}\t{size}\t{fhash}\n".encode("utf-8", errors="surrogateescape")
            )
    return f"sha256:{manifest.hexdigest()}"


def compute_legacy_harbor_manifest_digest(
    root_dir: Path,
    *,
    exclude_top_level_git: bool = False,
    exclude_patterns: Sequence[str] = (),
) -> str:
    """Compute legacy pre-7.2 `pf_plugins.harbor.artifacts` digest (`legacy.harbor_artifacts.v0`)."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"directory not found for legacy harbor digest: {root}")
    records: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur_dir = Path(dirpath)
        rel_dir = cur_dir.relative_to(root)
        rel_dir_posix = "" if str(rel_dir) == "." else rel_dir.as_posix()

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            sub_rel = f"{rel_dir_posix}/{dname}" if rel_dir_posix else dname
            if exclude_top_level_git and not rel_dir_posix and dname == ".git":
                continue
            if exclude_patterns and is_excluded(sub_rel, exclude_patterns, is_dir=True):
                continue
            sub_path = cur_dir / dname
            if sub_path.is_symlink():
                records.append((sub_rel, f"SL:{sub_rel}->{os.readlink(sub_path)}\n"))
                continue
            records.append((sub_rel, f"D:{sub_rel}\n"))
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            file_rel = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            if exclude_top_level_git and not rel_dir_posix and fname == ".git":
                continue
            if exclude_patterns and is_excluded(file_rel, exclude_patterns, is_dir=False):
                continue
            fpath = cur_dir / fname
            st = os.lstat(fpath)
            if stat.S_ISLNK(st.st_mode):
                records.append((file_rel, f"SL:{file_rel}->{os.readlink(fpath)}\n"))
            elif stat.S_ISREG(st.st_mode):
                size, fhash = _hash_regular_file(fpath)
                records.append((file_rel, f"F:{file_rel}:{st.st_mode & 0o7777:o}:{size}:{fhash}\n"))

    return _finalize_manifest_digest(records)


def verify_workspace_manifest(
    root_dir: Path,
    *,
    expected_digest: str | None = None,
    expected_algorithm: str | None = None,
    expected_manifest: DirectoryManifest | Mapping[str, Any] | None = None,
    exclude_top_level_git: bool = False,
    exclude_patterns: Sequence[str] = (),
) -> ManifestVerificationResult:
    """Verify a workspace directory against a versioned manifest and/or digest with legacy recognition."""
    root = Path(root_dir)
    if not root.exists():
        return ManifestVerificationResult(
            valid=False,
            matched_algorithm=None,
            expected_digest=expected_digest,
            actual_digest=None,
            reason="workspace_missing",
        )
    try:
        resolved = root.resolve()
        if not resolved.is_dir():
            return ManifestVerificationResult(
                valid=False,
                matched_algorithm=None,
                expected_digest=expected_digest,
                actual_digest=None,
                reason="workspace_not_dir",
            )
    except OSError:
        return ManifestVerificationResult(
            valid=False,
            matched_algorithm=None,
            expected_digest=expected_digest,
            actual_digest=None,
            reason="workspace_unreadable",
        )

    parsed_manifest: DirectoryManifest | None = None
    if isinstance(expected_manifest, DirectoryManifest):
        parsed_manifest = expected_manifest
    elif isinstance(expected_manifest, Mapping):
        parsed_manifest = DirectoryManifest.from_dict(expected_manifest)

    eff_expected_digest = expected_digest or (parsed_manifest.manifest_digest if parsed_manifest is not None else None)
    eff_expected_alg = expected_algorithm or (parsed_manifest.algorithm if parsed_manifest is not None else None)

    try:
        live_manifest = build_workspace_manifest(
            resolved,
            exclude_top_level_git=exclude_top_level_git,
            exclude_patterns=exclude_patterns,
        )
    except OSError as exc:
        return ManifestVerificationResult(
            valid=False,
            matched_algorithm=None,
            expected_digest=eff_expected_digest,
            actual_digest=None,
            reason=f"manifest_read_error:{exc}",
        )

    readonly_changes: list[dict[str, Any]] = []
    unexpected_changes: list[dict[str, Any]] = []

    if parsed_manifest is not None:
        exp_by_path = {e.path: e for e in parsed_manifest.entries}
        act_by_path = {e.path: e for e in live_manifest.entries}
        for rel in sorted(set(exp_by_path) | set(act_by_path)):
            e_ent = exp_by_path.get(rel)
            a_ent = act_by_path.get(rel)
            if e_ent is None:
                unexpected_changes.append({"path": rel, "diff": "extra_entry", "actual": a_ent.to_dict() if a_ent else None})
                continue
            if a_ent is None:
                unexpected_changes.append({"path": rel, "diff": "missing_entry", "expected": e_ent.to_dict()})
                continue
            if e_ent.kind != a_ent.kind:
                unexpected_changes.append({"path": rel, "diff": "kind_changed", "expected": e_ent.kind, "actual": a_ent.kind})
                continue
            if e_ent.kind == "file":
                if e_ent.size != a_ent.size or e_ent.sha256 != a_ent.sha256:
                    unexpected_changes.append(
                        {
                            "path": rel,
                            "diff": "content_changed",
                            "expected_sha256": e_ent.sha256,
                            "actual_sha256": a_ent.sha256,
                            "expected_size": e_ent.size,
                            "actual_size": a_ent.size,
                        }
                    )
                elif e_ent.exec_bits != a_ent.exec_bits:
                    unexpected_changes.append(
                        {
                            "path": rel,
                            "diff": "exec_bit_changed",
                            "expected_exec_bits": e_ent.exec_bits,
                            "actual_exec_bits": a_ent.exec_bits,
                        }
                    )
                elif e_ent.raw_mode and a_ent.raw_mode and e_ent.raw_mode != a_ent.raw_mode:
                    cls = classify_permission_change(int(e_ent.raw_mode, 8), int(a_ent.raw_mode, 8), is_dir=False)
                    change = {
                        "path": rel,
                        "kind": "file",
                        "expected_mode": e_ent.raw_mode,
                        "actual_mode": a_ent.raw_mode,
                        "classification": cls,
                    }
                    if cls == "readonly_seal":
                        readonly_changes.append(change)
            elif e_ent.kind == "dir":
                if e_ent.raw_mode and a_ent.raw_mode and e_ent.raw_mode != a_ent.raw_mode:
                    cls = classify_permission_change(int(e_ent.raw_mode, 8), int(a_ent.raw_mode, 8), is_dir=True)
                    if cls == "readonly_seal":
                        readonly_changes.append(
                            {
                                "path": rel,
                                "kind": "dir",
                                "expected_mode": e_ent.raw_mode,
                                "actual_mode": a_ent.raw_mode,
                                "classification": cls,
                            }
                        )
            elif e_ent.kind == "symlink" and e_ent.target != a_ent.target:
                unexpected_changes.append(
                    {
                        "path": rel,
                        "diff": "symlink_target_changed",
                        "expected_target": e_ent.target,
                        "actual_target": a_ent.target,
                    }
                )

    if not eff_expected_digest:
        return ManifestVerificationResult(
            valid=(len(unexpected_changes) == 0),
            matched_algorithm=MANIFEST_ALGORITHM_V1,
            expected_digest=None,
            actual_digest=live_manifest.manifest_digest,
            is_legacy_algorithm=False,
            readonly_seal_mode_changes=tuple(readonly_changes),
            unexpected_changes=tuple(unexpected_changes),
            reason="ok" if not unexpected_changes else "manifest_entries_mismatch",
        )

    # Explicit algorithm match
    if eff_expected_alg == MANIFEST_ALGORITHM_V1:
        matched = live_manifest.manifest_digest == eff_expected_digest and len(unexpected_changes) == 0
        return ManifestVerificationResult(
            valid=matched,
            matched_algorithm=MANIFEST_ALGORITHM_V1 if matched else None,
            expected_digest=eff_expected_digest,
            actual_digest=live_manifest.manifest_digest,
            is_legacy_algorithm=False,
            readonly_seal_mode_changes=tuple(readonly_changes),
            unexpected_changes=tuple(unexpected_changes),
            reason="ok" if matched else "digest_mismatch",
        )

    if eff_expected_alg == LEGACY_MANIFEST_ALGORITHM_TRUNK_GATE_V0:
        leg_tg = compute_legacy_trunk_gate_manifest_digest(
            resolved,
            exclude_top_level_git=exclude_top_level_git,
            exclude_patterns=exclude_patterns,
        )
        matched = leg_tg == eff_expected_digest
        return ManifestVerificationResult(
            valid=matched,
            matched_algorithm=LEGACY_MANIFEST_ALGORITHM_TRUNK_GATE_V0 if matched else None,
            expected_digest=eff_expected_digest,
            actual_digest=leg_tg,
            is_legacy_algorithm=True,
            readonly_seal_mode_changes=tuple(readonly_changes),
            unexpected_changes=tuple(unexpected_changes),
            reason="ok_legacy_trunk_gate" if matched else "legacy_trunk_gate_digest_mismatch",
        )

    if eff_expected_alg == LEGACY_MANIFEST_ALGORITHM_HARBOR_V0:
        leg_hb = compute_legacy_harbor_manifest_digest(
            resolved,
            exclude_top_level_git=exclude_top_level_git,
            exclude_patterns=exclude_patterns,
        )
        matched = leg_hb == eff_expected_digest
        return ManifestVerificationResult(
            valid=matched,
            matched_algorithm=LEGACY_MANIFEST_ALGORITHM_HARBOR_V0 if matched else None,
            expected_digest=eff_expected_digest,
            actual_digest=leg_hb,
            is_legacy_algorithm=True,
            readonly_seal_mode_changes=tuple(readonly_changes),
            unexpected_changes=tuple(unexpected_changes),
            reason="ok_legacy_harbor" if matched else "legacy_harbor_digest_mismatch",
        )

    # Algorithm unspecified (legacy pre-7.2 record): probe canonical v1, then legacy trunk_gate v0, then legacy harbor v0.
    if live_manifest.manifest_digest == eff_expected_digest and len(unexpected_changes) == 0:
        return ManifestVerificationResult(
            valid=True,
            matched_algorithm=MANIFEST_ALGORITHM_V1,
            expected_digest=eff_expected_digest,
            actual_digest=live_manifest.manifest_digest,
            is_legacy_algorithm=False,
            readonly_seal_mode_changes=tuple(readonly_changes),
            unexpected_changes=tuple(unexpected_changes),
            reason="ok",
        )

    leg_tg = compute_legacy_trunk_gate_manifest_digest(
        resolved,
        exclude_top_level_git=exclude_top_level_git,
        exclude_patterns=exclude_patterns,
    )
    if leg_tg == eff_expected_digest:
        return ManifestVerificationResult(
            valid=True,
            matched_algorithm=LEGACY_MANIFEST_ALGORITHM_TRUNK_GATE_V0,
            expected_digest=eff_expected_digest,
            actual_digest=leg_tg,
            is_legacy_algorithm=True,
            readonly_seal_mode_changes=tuple(readonly_changes),
            unexpected_changes=tuple(unexpected_changes),
            reason="ok_legacy_trunk_gate",
        )

    leg_hb = compute_legacy_harbor_manifest_digest(
        resolved,
        exclude_top_level_git=exclude_top_level_git,
        exclude_patterns=exclude_patterns,
    )
    if leg_hb == eff_expected_digest:
        return ManifestVerificationResult(
            valid=True,
            matched_algorithm=LEGACY_MANIFEST_ALGORITHM_HARBOR_V0,
            expected_digest=eff_expected_digest,
            actual_digest=leg_hb,
            is_legacy_algorithm=True,
            readonly_seal_mode_changes=tuple(readonly_changes),
            unexpected_changes=tuple(unexpected_changes),
            reason="ok_legacy_harbor",
        )

    return ManifestVerificationResult(
        valid=False,
        matched_algorithm=None,
        expected_digest=eff_expected_digest,
        actual_digest=live_manifest.manifest_digest,
        is_legacy_algorithm=False,
        readonly_seal_mode_changes=tuple(readonly_changes),
        unexpected_changes=tuple(unexpected_changes),
        reason="digest_mismatch",
    )


def snapshot_workspace_clean(
    source_dir: Path,
    dest_dir: Path,
    *,
    exclude_top_level_git: bool = True,
    exclude_patterns: Sequence[str] = (),
) -> WorkspaceSnapshotResult:
    """Create an isolated clean copy of `source_dir` at `dest_dir` with a canonical `pf.manifest.v1` digest (MT-05).

    Later mutations to `source_dir` never affect `dest_dir`. When `exclude_top_level_git=True`,
    any top-level `.git` directory, worktree file, or symlink is excluded.
    """
    src_root = source_dir.resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"source workspace directory not found: {src_root}")

    dst_root = dest_dir.resolve()
    if _is_within_root(dst_root, src_root) or _is_within_root(src_root, dst_root):
        raise ValueError(f"snapshot destination {dst_root!r} overlaps with source {src_root!r}")

    if dst_root.exists() or dst_root.is_symlink():
        rmtree_force(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    file_count = 0
    total_bytes = 0
    excluded_git = False

    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        cur_dir = Path(dirpath)
        rel_dir = cur_dir.relative_to(src_root)
        rel_dir_posix = "" if str(rel_dir) == "." else rel_dir.as_posix()

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            sub_rel = f"{rel_dir_posix}/{dname}" if rel_dir_posix else dname
            if exclude_top_level_git and not rel_dir_posix and dname == ".git":
                excluded_git = True
                continue
            if exclude_patterns and is_excluded(sub_rel, exclude_patterns, is_dir=True):
                continue

            sub_path = cur_dir / dname
            dst_sub = dst_root / sub_rel
            if sub_path.is_symlink():
                link_target = os.readlink(sub_path)
                dst_sub.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(link_target, dst_sub)
                file_count += 1
                continue

            dst_sub.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(dst_sub, (os.lstat(sub_path).st_mode & 0o7777) | 0o700)
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            file_rel = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            if exclude_top_level_git and not rel_dir_posix and fname == ".git":
                excluded_git = True
                continue
            if exclude_patterns and is_excluded(file_rel, exclude_patterns, is_dir=False):
                continue

            src_file = cur_dir / fname
            dst_file = dst_root / file_rel
            st = os.lstat(src_file)
            if stat.S_ISLNK(st.st_mode):
                link_target = os.readlink(src_file)
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(link_target, dst_file)
                file_count += 1
            elif stat.S_ISREG(st.st_mode):
                try:
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_file, dst_file)
                    size = int(os.lstat(dst_file).st_size)
                except PermissionError:
                    continue
                total_bytes += size
                file_count += 1

    manifest = build_workspace_manifest(
        dst_root,
        exclude_top_level_git=exclude_top_level_git,
        exclude_patterns=exclude_patterns,
    )
    return WorkspaceSnapshotResult(
        snapshot_dir=dst_root,
        file_count=file_count,
        total_bytes=total_bytes,
        manifest_digest=manifest.manifest_digest,
        excluded_top_level_git=excluded_git,
        manifest_algorithm=manifest.algorithm,
    )


def _copy_single_entry(src: Path, dst: Path) -> int:
    """Copy a single file or symlink preserving mode/metadata; returns byte count."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_symlink():
        link_target = os.readlink(src)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(link_target, dst)
        return 0
    shutil.copy2(src, dst)
    return src.stat().st_size


def extract_artifacts(
    workspace_dir: Path,
    workdir: str,
    artifacts: Sequence[ArtifactSpec],
    staging_dir: Path,
    *,
    extra_source_root: Path | None = None,
    reject_out_of_workdir: bool = True,
) -> list[ExtractedArtifact]:
    """Extract only declared `artifacts` from a trunk workspace into `staging_dir`.

    Missing artifacts under `workdir` are recorded with `exists=False` rather than raising,
    so the verifier still executes and grades missing deliverables honestly. Artifacts whose
    `source` falls outside `workdir` raise `ValueError` unless `extra_source_root` is provided
    or `reject_out_of_workdir=False` (UNC-03 boundary).
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    results: list[ExtractedArtifact] = []

    for idx, spec in enumerate(artifacts):
        host_src = _resolve_host_source(
            spec,
            workspace_dir,
            workdir,
            extra_source_root,
            reject_out_of_workdir=reject_out_of_workdir,
        )
        # Isolate each spec inside its own numbered slot under staging_dir to avoid collisions
        # when multiple specs share names or nested paths.
        slot_root = staging_dir / f"{idx:03d}_{spec.staging_relpath.replace('/', '__')}"
        if slot_root.exists() or slot_root.is_symlink():
            if slot_root.is_dir() and not slot_root.is_symlink():
                shutil.rmtree(slot_root)
            else:
                slot_root.unlink()

        if host_src is None or not (host_src.exists() or host_src.is_symlink()):
            results.append(
                ExtractedArtifact(
                    spec=spec,
                    target_path=spec.target_path,
                    staged_path=slot_root,
                    exists=False,
                    is_dir=False,
                    file_count=0,
                    total_bytes=0,
                )
            )
            continue

        if host_src.is_symlink() or host_src.is_file():
            # Check exclude against basename for single-file artifacts.
            if is_excluded(host_src.name, spec.exclude, is_dir=False):
                results.append(
                    ExtractedArtifact(
                        spec=spec,
                        target_path=spec.target_path,
                        staged_path=slot_root,
                        exists=False,
                        is_dir=False,
                        file_count=0,
                        total_bytes=0,
                    )
                )
                continue
            size = _copy_single_entry(host_src, slot_root)
            results.append(
                ExtractedArtifact(
                    spec=spec,
                    target_path=spec.target_path,
                    staged_path=slot_root,
                    exists=True,
                    is_dir=False,
                    file_count=1,
                    total_bytes=size,
                )
            )
            continue

        if host_src.is_dir():
            slot_root.mkdir(parents=True, exist_ok=True)
            file_count = 0
            total_bytes = 0
            for dirpath, dirnames, filenames in os.walk(host_src, followlinks=False):
                cur_dir = Path(dirpath)
                rel_dir = cur_dir.relative_to(host_src)
                rel_dir_posix = "" if str(rel_dir) == "." else rel_dir.as_posix()

                # Prune excluded subdirectories early so large excluded trees (e.g., node_modules)
                # are never traversed.
                kept_dirs: list[str] = []
                for dname in sorted(dirnames):
                    sub_rel = f"{rel_dir_posix}/{dname}" if rel_dir_posix else dname
                    sub_path = cur_dir / dname
                    if is_excluded(sub_rel, spec.exclude, is_dir=True):
                        continue
                    if sub_path.is_symlink():
                        # Symlink to directory: copy as symlink, do not descend.
                        _copy_single_entry(sub_path, slot_root / sub_rel)
                        file_count += 1
                        continue
                    kept_dirs.append(dname)
                    dst_sub = slot_root / sub_rel
                    dst_sub.mkdir(parents=True, exist_ok=True)
                    with contextlib.suppress(OSError):
                        shutil.copymode(sub_path, dst_sub)
                dirnames[:] = kept_dirs

                for fname in sorted(filenames):
                    file_rel = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
                    if is_excluded(file_rel, spec.exclude, is_dir=False):
                        continue
                    src_file = cur_dir / fname
                    # Skip special files (FIFOs, sockets, devices) cleanly.
                    st = os.lstat(src_file)
                    if not (stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)):
                        continue
                    try:
                        total_bytes += _copy_single_entry(src_file, slot_root / file_rel)
                        file_count += 1
                    except PermissionError:
                        # Unreadable anti-cheat files (e.g. 0111) should never be in trunk artifacts.
                        continue

            results.append(
                ExtractedArtifact(
                    spec=spec,
                    target_path=spec.target_path,
                    staged_path=slot_root,
                    exists=True,
                    is_dir=True,
                    file_count=file_count,
                    total_bytes=total_bytes,
                )
            )

    return results


def build_artifacts_tar(extracted: Sequence[ExtractedArtifact], tar_path: Path) -> int:
    """Pack staged artifacts into a root-relative tar archive ready for `docker cp - <cid>:/`.

    All entries are normalized to `uid=0, gid=0` (`root:root`) while preserving file modes,
    executable bits, and symlinks, and never overwriting existing unrelated verifier files.
    """
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    added_entries = 0

    def _normalize_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = 0
        ti.gid = 0
        ti.uname = "root"
        ti.gname = "root"
        return ti

    with tarfile.open(tar_path, "w") as tf:
        for item in extracted:
            if not item.exists:
                continue
            target_rel = item.target_path.lstrip("/")
            if not item.is_dir:
                ti = tf.gettarinfo(str(item.staged_path), arcname=target_rel)
                _normalize_tarinfo(ti)
                if ti.isfile():
                    with item.staged_path.open("rb") as fh:
                        tf.addfile(ti, fh)
                else:
                    tf.addfile(ti)
                added_entries += 1
                continue

            # Directory artifact: add every child under `target_rel` so existing sibling files
            # baked into `tests/Dockerfile` (such as `/app/biped_model.py`) are preserved.
            for dirpath, dirnames, filenames in os.walk(item.staged_path, followlinks=False):
                cur = Path(dirpath)
                rel = cur.relative_to(item.staged_path)
                rel_posix = "" if str(rel) == "." else rel.as_posix()

                for dname in sorted(dirnames):
                    sub = cur / dname
                    arc = "/".join(p for p in (target_rel, rel_posix, dname) if p)
                    ti = tf.gettarinfo(str(sub), arcname=arc)
                    _normalize_tarinfo(ti)
                    tf.addfile(ti)
                    added_entries += 1

                for fname in sorted(filenames):
                    fpath = cur / fname
                    arc = "/".join(p for p in (target_rel, rel_posix, fname) if p)
                    ti = tf.gettarinfo(str(fpath), arcname=arc)
                    _normalize_tarinfo(ti)
                    if ti.isfile():
                        with fpath.open("rb") as fh:
                            tf.addfile(ti, fh)
                    else:
                        tf.addfile(ti)
                    added_entries += 1

    return added_entries
