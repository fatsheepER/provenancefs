"""Artifact extraction, exclude matching, and verifier tar-stream staging."""

from __future__ import annotations

import contextlib
import fnmatch
import os
import shutil
import stat
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from pathspec import PathSpec

from pf_plugins.harbor.spec import ArtifactSpec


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


def _resolve_host_source(
    spec: ArtifactSpec,
    workspace_dir: Path,
    workdir: str,
    extra_source_root: Path | None,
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

    return None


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
) -> list[ExtractedArtifact]:
    """Extract only declared `artifacts` from a trunk workspace into `staging_dir`.

    Missing artifacts are recorded with `exists=False` rather than raising, so the
    verifier still executes and grades missing deliverables honestly.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    results: list[ExtractedArtifact] = []

    for idx, spec in enumerate(artifacts):
        host_src = _resolve_host_source(spec, workspace_dir, workdir, extra_source_root)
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
