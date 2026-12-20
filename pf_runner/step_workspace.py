"""Unified, crash-resilient multi-step workspace preparation & reveal gating (TB4-R3-7.4 / A4).

Provides a single idempotent step-preparation state machine shared across all 4 arms
(`{N=1, N=3} x {Git, PF}`), for BOTH Step 1 and Step k+1, on BOTH fresh launch and `--resume`:

1. **Pre-side-effect registration (`preparing`)**:
   Scans `step.workdir_dir`, validates containment & relative symlinks, computes the
   deterministic input manifest & SHA-256 digest, records the target baseline and
   injection generation into `ChainStateStore` (`steps[k]["workspace_prep"]`) BEFORE
   producing any workspace/trunk side effects. Explicitly records `not_required` when
   a step has no incremental overlay.
2. **Crash-resilient apply & adoption (`applying`)**:
   Inspects actual target tree / published trunk version before applying missing
   operations. If the injection already landed on disk/trunk prior to state persistence,
   claims/adopts the existing result with ZERO duplicate publication or trunk generation
   bump. Persists trunk landing and per-member sync status incrementally.
3. **Per-member sync with local-edit preservation**:
   Tracks every member individually (`pending` / `synced` / `conflict_preserved` /
   `isolated`). Never wipes the whole tree; diffs/checks colliding paths first and
   persists structured conflict evidence under
   `<run_dir>/steps/<step_name>/overlay_conflicts/<worker_id>.json`.
4. **Reveal gating & step-identity deduplication (`committed` / `not_required`)**:
   Step instructions (`STEP_OPENED` + initial/transition prompt) are revealed ONLY
   after preparation reaches `committed` or `not_required`, and deduplicated strictly
   by `step_identity = f"step:{step_index}:{step_name}"`.
5. **System injection separation**:
   Records system workspace injection metadata separately (`counts_as_agent_contribution=False`)
   so it is never counted as agent contribution.
"""

from __future__ import annotations

import contextlib
import difflib
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import stat
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from pf_plugins.harbor.spec import MultiStepSpec
from pf_runner.contracts import STEPS_DIRNAME, Arm, IntegrityWarning, utc_now_iso
from pf_runner.run_lock import ChainStateStore
from pf_runner.trunk_gate import RuntimeStepOverlayResult

logger = logging.getLogger(__name__)

WORKSPACE_PREP_SCHEMA_VERSION = "pf.step_workspace_prep.v1"
OVERLAY_CONFLICTS_DIRNAME = "overlay_conflicts"
_MAX_CONFLICT_DIFF_BYTES = 4096
_MAX_CONFLICT_SNIPPET_CHARS = 512


class WorkspacePrepStatus(StrEnum):
    """Canonical lifecycle state for a step's incremental workspace preparation."""

    NOT_REQUIRED = "not_required"
    PREPARING = "preparing"
    APPLYING = "applying"
    COMMITTED = "committed"

    @property
    def is_ready_for_reveal(self) -> bool:
        return self in (WorkspacePrepStatus.COMMITTED, WorkspacePrepStatus.NOT_REQUIRED)


class MemberSyncStatus(StrEnum):
    """Per-member workspace synchronization state for one step's overlay."""

    PENDING = "pending"
    SYNCED = "synced"
    CONFLICT_PRESERVED = "conflict_preserved"
    ISOLATED = "isolated"


def step_identity(step_index: int, step_name: str) -> str:
    """Canonical step identity used for reveal & prompt deduplication."""
    return f"step:{int(step_index)}:{step_name}"


def _is_within_root(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


@dataclass(frozen=True, slots=True)
class StepOverlayManifestEntry:
    """Deterministic descriptor for one file or relative symlink in `step.workdir_dir`."""

    path: str
    kind: str  # "file" | "symlink"
    sha256: str | None = None
    size: int = 0
    executable: bool = False
    mode: str = "0644"
    target: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "path": self.path,
            "kind": self.kind,
        }
        if self.kind == "symlink":
            out["target"] = self.target
        else:
            out["sha256"] = self.sha256
            out["size"] = int(self.size)
            out["executable"] = bool(self.executable)
            out["mode"] = self.mode
        return out

    def canonical_line(self) -> str:
        if self.kind == "symlink":
            return f"L\t{self.path}\t{self.target or ''}\n"
        exec_bit = "x" if self.executable else "-"
        return f"F\t{self.path}\t{self.sha256 or ''}\t{int(self.size)}\t{exec_bit}\n"


@dataclass(frozen=True, slots=True)
class StepOverlayManifest:
    """Immutable pre-side-effect manifest of a Multi-step-SWE step's `workdir/`."""

    step_index: int
    step_name: str
    source_dir: Path | None
    entries: tuple[StepOverlayManifestEntry, ...] = ()
    skipped_files: tuple[str, ...] = ()
    digest: str | None = None

    @property
    def has_overlay(self) -> bool:
        return bool(self.entries)

    @property
    def entry_map(self) -> dict[str, StepOverlayManifestEntry]:
        return {e.path: e for e in self.entries}

    def to_list(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.entries]


def scan_step_workdir_manifest(
    step: MultiStepSpec,
    *,
    skip_gitkeep: bool = True,
    skip_git: bool = True,
) -> StepOverlayManifest:
    """Scan and validate `step.workdir_dir` strictly read-only before any side effects."""
    raw_workdir = step.workdir_dir
    if raw_workdir is None or not (raw_workdir.exists() or raw_workdir.is_symlink()):
        return StepOverlayManifest(
            step_index=int(step.index),
            step_name=step.name,
            source_dir=None,
            entries=(),
            skipped_files=(),
            digest=None,
        )

    step_root = step.step_dir.resolve()
    source_root = raw_workdir.resolve()
    if not _is_within_root(source_root, step_root):
        raise ValueError(f"step workdir {raw_workdir!r} escapes step directory {step_root!r}")
    if not source_root.is_dir():
        raise ValueError(f"step workdir is not a directory: {raw_workdir!r}")

    entries: list[StepOverlayManifestEntry] = []
    skipped: list[str] = []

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
                    raise ValueError(
                        f"absolute symlink rejected in step workdir: {sub_rel!r} -> {link_target!r}"
                    )
                resolved_src = (sub_path.parent / link_target).resolve()
                if not _is_within_root(resolved_src, source_root):
                    raise ValueError(f"symlink escapes step workdir: {sub_rel!r} -> {link_target!r}")
                entries.append(
                    StepOverlayManifestEntry(
                        path=sub_rel,
                        kind="symlink",
                        target=link_target,
                    )
                )
                continue
            if not _is_within_root(sub_path.resolve(), source_root):
                raise ValueError(f"directory escapes step workdir: {sub_rel!r}")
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

            if src_file.is_symlink():
                link_target = os.readlink(src_file)
                if os.path.isabs(link_target):
                    raise ValueError(
                        f"absolute symlink rejected in step workdir: {file_rel!r} -> {link_target!r}"
                    )
                resolved_src = (src_file.parent / link_target).resolve()
                if not _is_within_root(resolved_src, source_root):
                    raise ValueError(f"symlink escapes step workdir: {file_rel!r} -> {link_target!r}")
                entries.append(
                    StepOverlayManifestEntry(
                        path=file_rel,
                        kind="symlink",
                        target=link_target,
                    )
                )
                continue

            st = os.lstat(src_file)
            if not stat.S_ISREG(st.st_mode):
                skipped.append(file_rel)
                continue
            if not _is_within_root(src_file.resolve(), source_root):
                raise ValueError(f"file escapes step workdir: {file_rel!r}")
            digest_hex, size = _sha256_file(src_file)
            mode_bits = stat.S_IMODE(st.st_mode)
            entries.append(
                StepOverlayManifestEntry(
                    path=file_rel,
                    kind="file",
                    sha256=digest_hex,
                    size=size,
                    executable=bool(mode_bits & 0o111),
                    mode=f"{mode_bits:04o}",
                )
            )

    entries.sort(key=lambda e: e.path)
    skipped.sort()
    if not entries:
        return StepOverlayManifest(
            step_index=int(step.index),
            step_name=step.name,
            source_dir=source_root,
            entries=(),
            skipped_files=tuple(skipped),
            digest=None,
        )

    hasher = hashlib.sha256()
    for entry in entries:
        hasher.update(entry.canonical_line().encode("utf-8"))
    return StepOverlayManifest(
        step_index=int(step.index),
        step_name=step.name,
        source_dir=source_root,
        entries=tuple(entries),
        skipped_files=tuple(skipped),
        digest=f"sha256:{hasher.hexdigest()}",
    )


def entry_matches_path_on_disk(target_root: Path, entry: StepOverlayManifestEntry) -> bool:
    """Return True iff `target_root / entry.path` already matches `entry` exactly."""
    dst = target_root / entry.path
    if entry.kind == "symlink":
        if not dst.is_symlink():
            return False
        try:
            return os.readlink(dst) == (entry.target or "")
        except OSError:
            return False
    if dst.is_symlink() or not dst.is_file():
        return False
    try:
        st = os.lstat(dst)
        if not stat.S_ISREG(st.st_mode):
            return False
        if int(st.st_size) != int(entry.size):
            return False
        dst_exec = bool(stat.S_IMODE(st.st_mode) & 0o111)
        if dst_exec != bool(entry.executable):
            return False
        dst_sha, _ = _sha256_file(dst)
        return dst_sha == entry.sha256
    except OSError:
        return False


def inspect_directory_against_manifest(
    target_root: Path,
    manifest: StepOverlayManifest,
) -> dict[str, Any]:
    """Read-only inspection of `target_root` against every entry in `manifest`."""
    matched: list[str] = []
    missing: list[str] = []
    differing: list[str] = []

    for entry in manifest.entries:
        dst = target_root / entry.path
        if not (dst.exists() or dst.is_symlink()):
            missing.append(entry.path)
        elif entry_matches_path_on_disk(target_root, entry):
            matched.append(entry.path)
        else:
            differing.append(entry.path)

    return {
        "matched_paths": matched,
        "missing_paths": missing,
        "differing_paths": differing,
        "all_matched": bool(manifest.entries) and len(matched) == len(manifest.entries),
    }


def apply_single_manifest_entry(
    source_root: Path,
    target_root: Path,
    entry: StepOverlayManifestEntry,
) -> bool:
    """Apply ONE manifest entry onto `target_root` without touching unrelated files.

    Returns True if an existing path was overwritten.
    """
    target_resolved = target_root.resolve()
    dst = (target_resolved / entry.path).resolve(strict=False)
    if not _is_within_root(dst, target_resolved):
        raise ValueError(f"target path escapes workspace root: {entry.path!r}")
    existed = dst.exists() or dst.is_symlink()
    dst.parent.mkdir(parents=True, exist_ok=True)

    if entry.kind == "symlink":
        link_target = entry.target or ""
        if os.path.isabs(link_target):
            raise ValueError(f"absolute symlink rejected: {entry.path!r} -> {link_target!r}")
        resolved_dst_target = (dst.parent / link_target).resolve(strict=False)
        if not _is_within_root(resolved_dst_target, target_resolved):
            raise ValueError(f"symlink target escapes workspace root: {entry.path!r} -> {link_target!r}")
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.is_dir():
            raise IsADirectoryError(f"cannot replace directory with symlink: {dst}")
        os.symlink(link_target, dst)
        return existed

    src = source_root / entry.path
    if dst.is_symlink():
        dst.unlink()
    elif dst.is_dir():
        raise IsADirectoryError(f"cannot replace directory with file: {dst}")
    shutil.copy2(src, dst)
    st = os.lstat(src)
    os.chmod(dst, stat.S_IMODE(st.st_mode))
    return existed


def _decode_text_preview(raw: bytes | None) -> tuple[str | None, bool]:
    if raw is None:
        return None, False
    if b"\x00" in raw[:4096]:
        return None, True
    try:
        return raw.decode("utf-8"), False
    except UnicodeDecodeError:
        return None, True


def build_file_conflict_evidence(
    *,
    rel_path: str,
    reason: str,
    local_bytes: bytes | None = None,
    local_symlink_target: str | None = None,
    overlay_bytes: bytes | None = None,
    overlay_symlink_target: str | None = None,
    baseline_sha256: str | None = None,
) -> dict[str, Any]:
    """Build deterministic structured conflict evidence for one colliding path."""
    evidence: dict[str, Any] = {
        "path": rel_path,
        "reason": reason,
        "recorded_at": utc_now_iso(),
    }
    if baseline_sha256 is not None:
        evidence["baseline_sha256"] = baseline_sha256

    if local_symlink_target is not None:
        evidence["local_kind"] = "symlink"
        evidence["local_symlink_target"] = local_symlink_target
    elif local_bytes is not None:
        evidence["local_kind"] = "file"
        evidence["local_sha256"] = _sha256_bytes(local_bytes)
        evidence["local_size"] = len(local_bytes)
    else:
        evidence["local_kind"] = "unknown"

    if overlay_symlink_target is not None:
        evidence["overlay_kind"] = "symlink"
        evidence["overlay_symlink_target"] = overlay_symlink_target
    elif overlay_bytes is not None:
        evidence["overlay_kind"] = "file"
        evidence["overlay_sha256"] = _sha256_bytes(overlay_bytes)
        evidence["overlay_size"] = len(overlay_bytes)

    local_text, local_bin = _decode_text_preview(local_bytes)
    overlay_text, overlay_bin = _decode_text_preview(overlay_bytes)
    if local_bin or overlay_bin:
        evidence["binary"] = True
    elif local_text is not None and overlay_text is not None:
        diff_lines = list(
            difflib.unified_diff(
                local_text.splitlines(keepends=True),
                overlay_text.splitlines(keepends=True),
                fromfile=f"local/{rel_path}",
                tofile=f"overlay/{rel_path}",
                n=3,
            )
        )
        diff_text = "".join(diff_lines)
        if len(diff_text.encode("utf-8")) > _MAX_CONFLICT_DIFF_BYTES:
            diff_text = diff_text[:_MAX_CONFLICT_DIFF_BYTES] + "\n... [truncated]\n"
        evidence["unified_diff"] = diff_text
        evidence["local_preview"] = local_text[:_MAX_CONFLICT_SNIPPET_CHARS]
        evidence["overlay_preview"] = overlay_text[:_MAX_CONFLICT_SNIPPET_CHARS]
    return evidence


def write_conflict_evidence_file(
    run_dir: Path | str,
    *,
    step_index: int,
    step_name: str,
    worker_id: str,
    arm: str,
    target_trunk_version: str | None,
    conflicts: Sequence[Mapping[str, Any]],
) -> str:
    """Persist structured per-member conflict evidence under `steps/<step>/overlay_conflicts/<wid>.json`."""
    root = Path(run_dir).resolve()
    safe_step = step_name.strip() or f"step-{int(step_index):02d}"
    rel_path = Path(STEPS_DIRNAME) / safe_step / OVERLAY_CONFLICTS_DIRNAME / f"{worker_id}.json"
    full_path = root / rel_path
    payload: dict[str, Any] = {
        "schema_version": "pf.overlay_conflict_evidence.v1",
        "step_index": int(step_index),
        "step_name": step_name,
        "worker_id": worker_id,
        "arm": arm,
        "target_trunk_version": target_trunk_version,
        "preserved_local_edits": [str(c.get("path") or "") for c in conflicts if c.get("path")],
        "conflicts": [dict(c) for c in conflicts],
        "recorded_at": utc_now_iso(),
    }
    _atomic_write_json(full_path, payload)
    return rel_path.as_posix()


def collect_prior_committed_manifest_entries(
    chain_state: ChainStateStore,
    *,
    before_step_index: int,
) -> dict[str, dict[str, Any]]:
    """Collect the latest committed overlay manifest entry for each path from steps < `before_step_index`.

    Used by N=1 Git/stub baseline detection so an untouched file injected by Step k-1 is
    recognized as clean baseline when Step k updates it, while any local edit by the agent
    is preserved with conflict evidence.
    """
    known: dict[str, dict[str, Any]] = {}
    raw_steps = chain_state.data.get("steps")
    if not isinstance(raw_steps, dict):
        return known
    step_pairs: list[tuple[int, dict[str, Any]]] = []
    for k, v in raw_steps.items():
        if not isinstance(v, dict):
            continue
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        if idx < int(before_step_index):
            step_pairs.append((idx, v))
    step_pairs.sort(key=lambda item: item[0])
    for _, step_doc in step_pairs:
        prep = step_doc.get("workspace_prep")
        if not isinstance(prep, dict):
            continue
        if prep.get("status") != str(WorkspacePrepStatus.COMMITTED):
            continue
        raw_manifest = prep.get("input_manifest")
        if not isinstance(raw_manifest, list):
            continue
        for entry in raw_manifest:
            if isinstance(entry, dict) and isinstance(entry.get("path"), str):
                known[entry["path"]] = dict(entry)
    return known


@dataclass(frozen=True, slots=True)
class StepWorkspacePrepResult:
    """Authoritative result of `prepare_step_workspace(...)`."""

    step_index: int
    step_name: str
    arm: str
    status: WorkspacePrepStatus
    generation: int
    input_digest: str | None
    target_baseline: str | None
    trunk_target_version: str | None
    trunk_committed: bool
    trunk_adopted: bool
    trunk_advanced: bool
    overlay_result: RuntimeStepOverlayResult
    members: dict[str, dict[str, Any]] = field(default_factory=dict)
    system_injection: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[IntegrityWarning, ...] = ()

    @property
    def is_ready(self) -> bool:
        return self.status.is_ready_for_reveal

    @property
    def workdir_updated(self) -> bool:
        return bool(self.overlay_result.applied)

    @property
    def unsynced_workers(self) -> set[str]:
        return set(self.overlay_result.unsynced_workers)

    def to_overlay_dict(self) -> dict[str, Any]:
        return self.overlay_result.to_dict()

    def to_compact_summary(self) -> dict[str, Any]:
        """Compact per-step summary safe for `chain_report.json`."""
        return {
            "schema_version": WORKSPACE_PREP_SCHEMA_VERSION,
            "step_index": int(self.step_index),
            "step_name": self.step_name,
            "arm": self.arm,
            "status": str(self.status),
            "generation": int(self.generation),
            "input_digest": self.input_digest,
            "target_baseline": self.target_baseline,
            "trunk_target_version": self.trunk_target_version,
            "trunk_committed": bool(self.trunk_committed),
            "trunk_adopted": bool(self.trunk_adopted),
            "trunk_advanced": bool(self.trunk_advanced),
            "members": {wid: dict(rec) for wid, rec in sorted(self.members.items())},
            "system_injection": dict(self.system_injection),
        }


def _build_system_injection_record(
    *,
    step_index: int,
    step_name: str,
    arm: str,
    generation: int,
    manifest: StepOverlayManifest,
    trunk_before: str | None,
    trunk_after: str | None,
    trunk_advanced: bool,
    adopted: bool,
    performed: bool,
) -> dict[str, Any]:
    return {
        "performed": bool(performed),
        "arm": arm,
        "origin": "step_workdir_overlay",
        "actor": "system",
        "step_index": int(step_index),
        "step_name": step_name,
        "generation": int(generation),
        "trunk_version_before": trunk_before,
        "trunk_version_after": trunk_after,
        "trunk_advanced": bool(trunk_advanced),
        "adopted": bool(adopted),
        "file_count": len(manifest.entries),
        "input_digest": manifest.digest,
        "counts_as_agent_contribution": False,
    }


def _all_active_members_resolved(
    members_map: Mapping[str, Any],
    *,
    worker_ids: Sequence[str],
    isolated_workers: set[str],
) -> bool:
    for wid in worker_ids:
        if wid in isolated_workers:
            continue
        rec = members_map.get(wid)
        if not isinstance(rec, Mapping):
            return False
        st = str(rec.get("status") or "")
        if st not in (str(MemberSyncStatus.SYNCED), str(MemberSyncStatus.CONFLICT_PRESERVED)):
            return False
    return True


def prepare_step_workspace(
    *,
    chain_state: ChainStateStore,
    step: MultiStepSpec,
    arm: Arm,
    worker_ids: Sequence[str],
    isolated_workers: Sequence[str] = (),
    get_baseline_version: Callable[[], str | None],
    apply_overlay_fn: Callable[..., RuntimeStepOverlayResult],
    on_before_register: Callable[[StepOverlayManifest], None] | None = None,
    on_after_register: Callable[[dict[str, Any]], None] | None = None,
    on_after_apply: Callable[[RuntimeStepOverlayResult], None] | None = None,
) -> StepWorkspacePrepResult:
    """Single idempotent workspace-preparation entrypoint for fresh launch and `--resume`.

    Handles Step 1 and Step k+1 identically without relying on any first-start flag.
    """
    arm_str = str(arm)
    worker_list = tuple(str(w) for w in worker_ids)
    isolated_set = {str(w) for w in isolated_workers}
    warnings: list[IntegrityWarning] = []

    manifest = scan_step_workdir_manifest(step, skip_gitkeep=True, skip_git=True)
    if on_before_register is not None:
        on_before_register(manifest)

    step_doc = chain_state.get_step(step.index)
    raw_existing = step_doc.get("workspace_prep")
    existing_prep: dict[str, Any] = dict(raw_existing) if isinstance(raw_existing, dict) else {}
    existing_status = str(existing_prep.get("status") or "")
    existing_members: dict[str, dict[str, Any]] = {}
    if isinstance(existing_prep.get("members"), dict):
        for k, v in existing_prep["members"].items():
            if isinstance(v, dict):
                existing_members[str(k)] = dict(v)

    current_baseline = get_baseline_version() or None

    # ------------------------------------------------------------------
    # Case 1: Empty / No incremental overlay -> explicitly `not_required`
    # ------------------------------------------------------------------
    if not manifest.has_overlay:
        now = utc_now_iso()
        baseline_rec = str(existing_prep.get("target_baseline") or current_baseline or "") or None
        members_nr: dict[str, dict[str, Any]] = {}
        for wid in worker_list:
            if wid in isolated_set:
                members_nr[wid] = {
                    "worker_id": wid,
                    "status": str(MemberSyncStatus.ISOLATED),
                    "target_trunk_version": baseline_rec,
                    "synced_at": now,
                    "adopted": False,
                    "preserved_local_edits": [],
                    "conflict_paths": [],
                    "conflict_evidence_path": None,
                }
            else:
                members_nr[wid] = {
                    "worker_id": wid,
                    "status": str(MemberSyncStatus.SYNCED),
                    "target_trunk_version": baseline_rec,
                    "synced_at": now,
                    "adopted": False,
                    "preserved_local_edits": [],
                    "conflict_paths": [],
                    "conflict_evidence_path": None,
                }
        sys_inj = _build_system_injection_record(
            step_index=step.index,
            step_name=step.name,
            arm=arm_str,
            generation=0,
            manifest=manifest,
            trunk_before=baseline_rec,
            trunk_after=baseline_rec,
            trunk_advanced=False,
            adopted=False,
            performed=False,
        )
        noop_res = RuntimeStepOverlayResult(
            step_index=step.index,
            step_name=step.name,
            applied=False,
            applied_files=(),
            overwritten_files=(),
            skipped_files=manifest.skipped_files,
            trunk_version_before=baseline_rec,
            trunk_version_after=baseline_rec,
            trunk_advanced=False,
            synced_workers=(),
            unsynced_workers=(),
            status=str(WorkspacePrepStatus.NOT_REQUIRED),
            trunk_adopted=False,
            member_sync=members_nr,
            system_injection=sys_inj,
        )
        prep_doc: dict[str, Any] = {
            "schema_version": WORKSPACE_PREP_SCHEMA_VERSION,
            "step_index": int(step.index),
            "step_name": step.name,
            "arm": arm_str,
            "status": str(WorkspacePrepStatus.NOT_REQUIRED),
            "generation": 0,
            "source_dir": str(manifest.source_dir) if manifest.source_dir is not None else None,
            "input_manifest": [],
            "input_digest": None,
            "skipped_files": list(manifest.skipped_files),
            "target_baseline": baseline_rec,
            "trunk_target_version": baseline_rec,
            "trunk_committed": True,
            "trunk_adopted": False,
            "trunk_advanced": False,
            "applied_files": [],
            "overwritten_files": [],
            "system_injection": sys_inj,
            "members": members_nr,
            "reveal": dict(existing_prep.get("reveal") or {}),
            "warnings": list(existing_prep.get("warnings") or []),
            "registered_at": str(existing_prep.get("registered_at") or now),
            "committed_at": str(existing_prep.get("committed_at") or now),
        }
        chain_state.update_step(
            step.index,
            step_name=step.name,
            workspace_prep=prep_doc,
            workdir_overlay=noop_res.to_dict(),
            overlay_status=str(WorkspacePrepStatus.NOT_REQUIRED),
        )
        return StepWorkspacePrepResult(
            step_index=step.index,
            step_name=step.name,
            arm=arm_str,
            status=WorkspacePrepStatus.NOT_REQUIRED,
            generation=0,
            input_digest=None,
            target_baseline=baseline_rec,
            trunk_target_version=baseline_rec,
            trunk_committed=True,
            trunk_adopted=False,
            trunk_advanced=False,
            overlay_result=noop_res,
            members=members_nr,
            system_injection=sys_inj,
            warnings=tuple(warnings),
        )

    # ------------------------------------------------------------------
    # Case 2: Step has incremental overlay (`manifest.has_overlay == True`)
    # ------------------------------------------------------------------
    # Detect input manifest drift (warn-only under Operator Sovereignty; never block).
    prev_digest = existing_prep.get("input_digest")
    if isinstance(prev_digest, str) and prev_digest and prev_digest != manifest.digest:
        warn = IntegrityWarning(
            code="step_overlay_manifest_drifted",
            message=(
                f"Step {step.index} ({step.name}) workdir overlay digest changed across resume "
                f"(registered={prev_digest}, current={manifest.digest}); continuing safely."
            ),
            expected=prev_digest,
            actual=str(manifest.digest),
        )
        warnings.append(warn)
        logger.warning("[%s] %s", warn.code, warn.message)

    # Fast-path idempotent re-entry if already committed and all active members resolved.
    if (
        existing_status == str(WorkspacePrepStatus.COMMITTED)
        and bool(existing_prep.get("trunk_committed"))
        and _all_active_members_resolved(
            existing_members,
            worker_ids=worker_list,
            isolated_workers=isolated_set,
        )
    ):
        saved_ov_raw = step_doc.get("workdir_overlay")
        saved_ov = saved_ov_raw if isinstance(saved_ov_raw, dict) else {}
        synced_w = tuple(
            wid
            for wid in worker_list
            if isinstance(existing_members.get(wid), dict)
            and existing_members[wid].get("status") == str(MemberSyncStatus.SYNCED)
        )
        unsynced_w = tuple(
            wid
            for wid in worker_list
            if isinstance(existing_members.get(wid), dict)
            and existing_members[wid].get("status") == str(MemberSyncStatus.CONFLICT_PRESERVED)
        )
        conflict_ev = {
            wid: str(existing_members[wid]["conflict_evidence_path"])
            for wid in unsynced_w
            if isinstance(existing_members.get(wid), dict)
            and existing_members[wid].get("conflict_evidence_path")
        }
        gen = int(existing_prep.get("generation") or 1)
        t_before = existing_prep.get("target_baseline")
        t_after = existing_prep.get("trunk_target_version") or saved_ov.get("trunk_version_after") or t_before
        sys_inj_saved = existing_prep.get("system_injection")
        if not isinstance(sys_inj_saved, dict) or not sys_inj_saved:
            sys_inj_saved = _build_system_injection_record(
                step_index=step.index,
                step_name=step.name,
                arm=arm_str,
                generation=gen,
                manifest=manifest,
                trunk_before=t_before,
                trunk_after=t_after,
                trunk_advanced=bool(existing_prep.get("trunk_advanced", False)),
                adopted=bool(existing_prep.get("trunk_adopted", False)),
                performed=True,
            )
        cached_res = RuntimeStepOverlayResult(
            step_index=step.index,
            step_name=step.name,
            applied=bool(saved_ov.get("applied", True)),
            applied_files=tuple(saved_ov.get("applied_files") or [e.path for e in manifest.entries]),
            overwritten_files=tuple(saved_ov.get("overwritten_files") or ()),
            skipped_files=tuple(saved_ov.get("skipped_files") or manifest.skipped_files),
            trunk_version_before=t_before,
            trunk_version_after=t_after,
            trunk_advanced=bool(existing_prep.get("trunk_advanced", False)),
            synced_workers=synced_w,
            unsynced_workers=unsynced_w,
            status=str(WorkspacePrepStatus.COMMITTED),
            trunk_adopted=bool(existing_prep.get("trunk_adopted", False)),
            member_sync=existing_members,
            conflict_evidence=conflict_ev,
            system_injection=dict(sys_inj_saved),
        )
        if warnings:
            merged_w = list(existing_prep.get("warnings") or [])
            merged_w.extend(w.to_dict() for w in warnings)
            existing_prep["warnings"] = merged_w
            chain_state.update_step(step.index, step_name=step.name, workspace_prep=existing_prep)
        return StepWorkspacePrepResult(
            step_index=step.index,
            step_name=step.name,
            arm=arm_str,
            status=WorkspacePrepStatus.COMMITTED,
            generation=gen,
            input_digest=manifest.digest,
            target_baseline=t_before,
            trunk_target_version=t_after,
            trunk_committed=True,
            trunk_adopted=bool(existing_prep.get("trunk_adopted", False)),
            trunk_advanced=bool(existing_prep.get("trunk_advanced", False)),
            overlay_result=cached_res,
            members=existing_members,
            system_injection=dict(sys_inj_saved),
            warnings=tuple(warnings),
        )

    # ------------------------------------------------------------------
    # Stage 1: Register (`preparing`) BEFORE producing ANY side effects!
    # ------------------------------------------------------------------
    now = utc_now_iso()
    generation = int(existing_prep.get("generation") or 0)
    if generation < 1:
        generation = 1
    target_baseline = existing_prep.get("target_baseline") or current_baseline

    members_state: dict[str, dict[str, Any]] = {}
    for wid in worker_list:
        if wid in isolated_set:
            members_state[wid] = {
                "worker_id": wid,
                "status": str(MemberSyncStatus.ISOLATED),
                "target_trunk_version": existing_prep.get("trunk_target_version"),
                "synced_at": now,
                "adopted": False,
                "preserved_local_edits": [],
                "conflict_paths": [],
                "conflict_evidence_path": None,
            }
        elif wid in existing_members:
            members_state[wid] = dict(existing_members[wid])
        else:
            members_state[wid] = {
                "worker_id": wid,
                "status": str(MemberSyncStatus.PENDING),
                "target_trunk_version": None,
                "synced_at": None,
                "adopted": False,
                "preserved_local_edits": [],
                "conflict_paths": [],
                "conflict_evidence_path": None,
            }

    persisted_warnings = list(existing_prep.get("warnings") or [])
    persisted_warnings.extend(w.to_dict() for w in warnings)

    prep_doc = {
        "schema_version": WORKSPACE_PREP_SCHEMA_VERSION,
        "step_index": int(step.index),
        "step_name": step.name,
        "arm": arm_str,
        "status": str(WorkspacePrepStatus.PREPARING),
        "generation": generation,
        "source_dir": str(manifest.source_dir) if manifest.source_dir is not None else None,
        "input_manifest": manifest.to_list(),
        "input_digest": manifest.digest,
        "skipped_files": list(manifest.skipped_files),
        "target_baseline": target_baseline,
        "trunk_target_version": existing_prep.get("trunk_target_version"),
        "trunk_committed": bool(existing_prep.get("trunk_committed", False)),
        "trunk_adopted": bool(existing_prep.get("trunk_adopted", False)),
        "trunk_advanced": bool(existing_prep.get("trunk_advanced", False)),
        "applied_files": list(existing_prep.get("applied_files") or []),
        "overwritten_files": list(existing_prep.get("overwritten_files") or []),
        "system_injection": dict(existing_prep.get("system_injection") or {}),
        "members": members_state,
        "reveal": dict(existing_prep.get("reveal") or {}),
        "warnings": persisted_warnings,
        "registered_at": str(existing_prep.get("registered_at") or now),
        "applying_started_at": existing_prep.get("applying_started_at"),
        "committed_at": None,
    }
    chain_state.update_step(
        step.index,
        step_name=step.name,
        workspace_prep=prep_doc,
        overlay_status=str(WorkspacePrepStatus.PREPARING),
    )

    if on_after_register is not None:
        on_after_register(dict(prep_doc))

    # ------------------------------------------------------------------
    # Stage 2: Transition to `applying` & execute crash-resilient apply/adopt
    # ------------------------------------------------------------------
    prep_doc["status"] = str(WorkspacePrepStatus.APPLYING)
    prep_doc["applying_started_at"] = utc_now_iso()
    chain_state.update_step(
        step.index,
        step_name=step.name,
        workspace_prep=prep_doc,
        overlay_status=str(WorkspacePrepStatus.APPLYING),
    )

    def _on_trunk_landed(
        *,
        trunk_before: str | None,
        trunk_after: str | None,
        trunk_advanced: bool,
        trunk_adopted: bool,
    ) -> None:
        if prep_doc.get("target_baseline") is None and trunk_before is not None:
            prep_doc["target_baseline"] = trunk_before
        prep_doc["trunk_target_version"] = trunk_after
        prep_doc["trunk_committed"] = True
        prep_doc["trunk_adopted"] = bool(trunk_adopted)
        prep_doc["trunk_advanced"] = bool(trunk_advanced)
        prep_doc["system_injection"] = _build_system_injection_record(
            step_index=step.index,
            step_name=step.name,
            arm=arm_str,
            generation=generation,
            manifest=manifest,
            trunk_before=prep_doc.get("target_baseline"),
            trunk_after=trunk_after,
            trunk_advanced=trunk_advanced,
            adopted=trunk_adopted,
            performed=True,
        )
        chain_state.update_step(
            step.index,
            step_name=step.name,
            workspace_prep=prep_doc,
            overlay_status=str(WorkspacePrepStatus.APPLYING),
        )

    def _on_member_synced(wid: str, member_rec: Mapping[str, Any]) -> None:
        members_state[str(wid)] = dict(member_rec)
        prep_doc["members"] = members_state
        chain_state.update_step(
            step.index,
            step_name=step.name,
            workspace_prep=prep_doc,
            overlay_status=str(WorkspacePrepStatus.APPLYING),
        )

    overlay_res = apply_overlay_fn(
        step,
        manifest=manifest,
        target_baseline=target_baseline,
        worker_ids=worker_list,
        isolated_workers=isolated_set,
        on_trunk_landed=_on_trunk_landed,
        on_member_synced=_on_member_synced,
    )

    if on_after_apply is not None:
        on_after_apply(overlay_res)

    # Merge any member records returned directly by `apply_overlay_fn`.
    if isinstance(overlay_res.member_sync, Mapping):
        for wid, rec in overlay_res.member_sync.items():
            if isinstance(rec, Mapping):
                members_state[str(wid)] = dict(rec)
    now_commit = utc_now_iso()
    trunk_after_final = overlay_res.trunk_version_after or prep_doc.get("trunk_target_version") or target_baseline
    for wid in worker_list:
        if wid in isolated_set:
            members_state[wid] = {
                "worker_id": wid,
                "status": str(MemberSyncStatus.ISOLATED),
                "target_trunk_version": trunk_after_final,
                "synced_at": now_commit,
                "adopted": False,
                "preserved_local_edits": [],
                "conflict_paths": [],
                "conflict_evidence_path": None,
            }
        elif wid not in members_state or members_state[wid].get("status") == str(MemberSyncStatus.PENDING):
            is_unsynced = wid in set(overlay_res.unsynced_workers)
            members_state[wid] = {
                "worker_id": wid,
                "status": (
                    str(MemberSyncStatus.CONFLICT_PRESERVED)
                    if is_unsynced
                    else str(MemberSyncStatus.SYNCED)
                ),
                "target_trunk_version": trunk_after_final,
                "synced_at": now_commit,
                "adopted": bool(overlay_res.trunk_adopted),
                "preserved_local_edits": [],
                "conflict_paths": [],
                "conflict_evidence_path": overlay_res.conflict_evidence.get(wid),
            }

    sys_inj_final = _build_system_injection_record(
        step_index=step.index,
        step_name=step.name,
        arm=arm_str,
        generation=generation,
        manifest=manifest,
        trunk_before=prep_doc.get("target_baseline") or overlay_res.trunk_version_before,
        trunk_after=trunk_after_final,
        trunk_advanced=bool(overlay_res.trunk_advanced),
        adopted=bool(overlay_res.trunk_adopted),
        performed=bool(overlay_res.applied),
    )

    final_overlay_res = RuntimeStepOverlayResult(
        step_index=overlay_res.step_index,
        step_name=overlay_res.step_name,
        applied=overlay_res.applied,
        applied_files=overlay_res.applied_files,
        overwritten_files=overlay_res.overwritten_files,
        skipped_files=overlay_res.skipped_files,
        trunk_version_before=prep_doc.get("target_baseline") or overlay_res.trunk_version_before,
        trunk_version_after=trunk_after_final,
        trunk_advanced=bool(overlay_res.trunk_advanced),
        synced_workers=tuple(
            wid
            for wid in worker_list
            if members_state.get(wid, {}).get("status") == str(MemberSyncStatus.SYNCED)
        ),
        unsynced_workers=tuple(
            wid
            for wid in worker_list
            if members_state.get(wid, {}).get("status") == str(MemberSyncStatus.CONFLICT_PRESERVED)
        ),
        status=str(WorkspacePrepStatus.COMMITTED),
        trunk_adopted=bool(overlay_res.trunk_adopted),
        member_sync=members_state,
        conflict_evidence=dict(overlay_res.conflict_evidence),
        system_injection=sys_inj_final,
    )

    # ------------------------------------------------------------------
    # Stage 3: Commit (`committed`) -> unlocks step reveal!
    # ------------------------------------------------------------------
    prep_doc["status"] = str(WorkspacePrepStatus.COMMITTED)
    prep_doc["trunk_target_version"] = trunk_after_final
    prep_doc["trunk_committed"] = True
    prep_doc["trunk_adopted"] = bool(overlay_res.trunk_adopted)
    prep_doc["trunk_advanced"] = bool(overlay_res.trunk_advanced)
    prep_doc["applied_files"] = list(final_overlay_res.applied_files)
    prep_doc["overwritten_files"] = list(final_overlay_res.overwritten_files)
    prep_doc["system_injection"] = sys_inj_final
    prep_doc["members"] = members_state
    prep_doc["committed_at"] = now_commit

    chain_state.update_step(
        step.index,
        step_name=step.name,
        workspace_prep=prep_doc,
        workdir_overlay=final_overlay_res.to_dict(),
        overlay_status=str(WorkspacePrepStatus.COMMITTED),
    )

    return StepWorkspacePrepResult(
        step_index=step.index,
        step_name=step.name,
        arm=arm_str,
        status=WorkspacePrepStatus.COMMITTED,
        generation=generation,
        input_digest=manifest.digest,
        target_baseline=prep_doc.get("target_baseline"),
        trunk_target_version=trunk_after_final,
        trunk_committed=True,
        trunk_adopted=bool(overlay_res.trunk_adopted),
        trunk_advanced=bool(overlay_res.trunk_advanced),
        overlay_result=final_overlay_res,
        members=members_state,
        system_injection=sys_inj_final,
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# Reveal gating & step-identity deduplication helpers
# ---------------------------------------------------------------------------


def is_step_workspace_ready(chain_state: ChainStateStore, step_index: int) -> bool:
    """Return True iff `step_index` has reached `committed` or `not_required`."""
    entry = chain_state.get_step(step_index)
    prep = entry.get("workspace_prep")
    if not isinstance(prep, dict):
        return False
    return str(prep.get("status") or "") in (
        str(WorkspacePrepStatus.COMMITTED),
        str(WorkspacePrepStatus.NOT_REQUIRED),
    )


def record_step_reveal(
    chain_state: ChainStateStore,
    *,
    step_index: int,
    step_name: str,
    step_opened_seq: int = 0,
    worker_id: str | None = None,
) -> dict[str, Any]:
    """Persist step-level and per-worker reveal metadata keyed by `step_identity`."""
    entry = chain_state.get_step(step_index)
    prep = dict(entry.get("workspace_prep") or {}) if isinstance(entry.get("workspace_prep"), dict) else {}
    reveal = dict(prep.get("reveal") or {}) if isinstance(prep.get("reveal"), dict) else {}
    now = utc_now_iso()
    sid_str = step_identity(step_index, step_name)
    reveal["step_identity"] = sid_str
    if (step_opened_seq > 0 and not int(reveal.get("step_opened_seq") or 0)) or "step_opened_seq" not in reveal:
        reveal["step_opened_seq"] = int(step_opened_seq)
    if not reveal.get("revealed_at"):
        reveal["revealed_at"] = now
    workers_rev = dict(reveal.get("revealed_workers") or {}) if isinstance(reveal.get("revealed_workers"), dict) else {}
    if worker_id:
        existing_w = workers_rev.get(worker_id)
        if not isinstance(existing_w, dict) or not existing_w.get("revealed"):
            workers_rev[worker_id] = {
                "revealed": True,
                "step_identity": sid_str,
                "step_opened_seq": int(reveal.get("step_opened_seq") or 0),
                "revealed_at": now,
            }
    reveal["revealed_workers"] = workers_rev
    prep["reveal"] = reveal
    chain_state.update_step(step_index, step_name=step_name, workspace_prep=prep)
    return reveal


def read_session_reveal_state(session_db: Path) -> dict[str, Any]:
    """Read-only lookup of `task_id`, `revealed_step_identities`, `phase`, `has_checkpoint` from `session.sqlite3`."""
    if not session_db.is_file() or session_db.stat().st_size == 0:
        return {"has_checkpoint": False, "task_id": None, "revealed_step_identities": [], "phase": None}
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{session_db.resolve()}?mode=ro", uri=True, timeout=2.0)
        row = conn.execute("SELECT state FROM checkpoint WHERE id = 1").fetchone()
        if not row or not row[0]:
            return {"has_checkpoint": False, "task_id": None, "revealed_step_identities": [], "phase": None}
        st = json.loads(str(row[0]))
        if not isinstance(st, dict):
            return {"has_checkpoint": False, "task_id": None, "revealed_step_identities": [], "phase": None}
        raw_rev = st.get("revealed_step_identities")
        rev_list = [str(x) for x in raw_rev if isinstance(x, str) and x] if isinstance(raw_rev, list) else []
        raw_tid = st.get("task_id")
        tid = raw_tid if isinstance(raw_tid, str) and raw_tid else None
        raw_phase = st.get("phase")
        phase = raw_phase if isinstance(raw_phase, str) else None
        return {
            "has_checkpoint": True,
            "task_id": tid,
            "revealed_step_identities": rev_list,
            "phase": phase,
        }
    except (sqlite3.Error, ValueError, TypeError):
        return {"has_checkpoint": False, "task_id": None, "revealed_step_identities": [], "phase": None}
    finally:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()


def has_worker_received_step_reveal(
    session_db: Path,
    *,
    step_index: int,
    step_name: str,
    is_first_step: bool,
    board: Any = None,
    worker_id: str = "",
    step_opened_seq: int = 0,
) -> bool:
    """Authoritatively determine whether `worker_id` has ALREADY persisted Step `step_index`'s prompt.

    Checks durable `session.sqlite3` (`revealed_step_identities`, `task_id`, and legacy Step 1
    checkpoint presence) plus board `STEP_OPENED` ack state so crashes before persistence still
    deliver the prompt while crashes after persistence NEVER duplicate it across 2+ resumes.
    """
    expected_id = step_identity(step_index, step_name)
    sess = read_session_reveal_state(session_db)
    if not sess["has_checkpoint"]:
        return False

    if expected_id in sess["revealed_step_identities"]:
        return True
    if sess["task_id"] == expected_id:
        return True
    if is_first_step and sess["task_id"] is None:
        return True
    if (
        not is_first_step
        and board is not None
        and worker_id
        and step_opened_seq > 0
        and callable(getattr(board, "has_acked_event", None))
    ):
        with contextlib.suppress(Exception):
            if bool(board.has_acked_event(worker_id, int(step_opened_seq))):
                return True
    return False


__all__ = [
    "MemberSyncStatus",
    "OVERLAY_CONFLICTS_DIRNAME",
    "StepOverlayManifest",
    "StepOverlayManifestEntry",
    "StepWorkspacePrepResult",
    "WORKSPACE_PREP_SCHEMA_VERSION",
    "WorkspacePrepStatus",
    "apply_single_manifest_entry",
    "build_file_conflict_evidence",
    "collect_prior_committed_manifest_entries",
    "entry_matches_path_on_disk",
    "has_worker_received_step_reveal",
    "inspect_directory_against_manifest",
    "is_step_workspace_ready",
    "prepare_step_workspace",
    "read_session_reveal_state",
    "record_step_reveal",
    "scan_step_workdir_manifest",
    "step_identity",
    "write_conflict_evidence_file",
]
