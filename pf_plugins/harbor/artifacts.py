"""Artifact extraction, exclude matching, and verifier tar-stream staging."""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import os
import shutil
import stat
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from pathspec import PathSpec

from pf_plugins.harbor.spec import ArtifactSpec, MultiStepSpec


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_dir": str(self.snapshot_dir),
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "manifest_digest": self.manifest_digest,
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


def compute_workspace_manifest_digest(
    root_dir: Path,
    *,
    exclude_top_level_git: bool = False,
    exclude_patterns: Sequence[str] = (),
) -> str:
    """Compute a deterministic `sha256:<hex>` manifest digest for a directory tree."""
    root = root_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"directory not found for manifest digest: {root}")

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


def snapshot_workspace_clean(
    source_dir: Path,
    dest_dir: Path,
    *,
    exclude_top_level_git: bool = True,
    exclude_patterns: Sequence[str] = (),
) -> WorkspaceSnapshotResult:
    """Create an isolated clean copy of `source_dir` at `dest_dir` with a deterministic manifest digest (MT-05).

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
        if dst_root.is_dir() and not dst_root.is_symlink():
            shutil.rmtree(dst_root)
        else:
            dst_root.unlink()
    dst_root.mkdir(parents=True, exist_ok=True)

    file_count = 0
    total_bytes = 0
    excluded_git = False
    records: list[tuple[str, str]] = []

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
                records.append((sub_rel, f"SL:{sub_rel}->{link_target}\n"))
                continue

            dst_sub.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(dst_sub, (os.lstat(sub_path).st_mode & 0o7777) | 0o700)
            records.append((sub_rel, f"D:{sub_rel}\n"))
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
                records.append((file_rel, f"SL:{file_rel}->{link_target}\n"))
            elif stat.S_ISREG(st.st_mode):
                try:
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_file, dst_file)
                    size, fhash = _hash_regular_file(dst_file)
                except PermissionError:
                    continue
                total_bytes += size
                file_count += 1
                records.append((file_rel, f"F:{file_rel}:{st.st_mode & 0o7777:o}:{size}:{fhash}\n"))

    return WorkspaceSnapshotResult(
        snapshot_dir=dst_root,
        file_count=file_count,
        total_bytes=total_bytes,
        manifest_digest=_finalize_manifest_digest(records),
        excluded_top_level_git=excluded_git,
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
