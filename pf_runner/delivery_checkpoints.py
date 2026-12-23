"""Host-only bridge between sealed generations and PF trees. Never used to score or export a verdict."""

from __future__ import annotations

import logging
import os
import stat
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pf_core.checkpoints import Access, Checkpoints, Features, Projection, Tree, capture
from pf_core.store import Store
from pf_plugins.harbor.artifacts import DirectoryManifest, build_workspace_manifest

from .contracts import CHECKPOINT_INTENTS_DIRNAME, VERIFIER_DIRNAME, IntegrityWarning, SubmissionType
from .step_verification import (
    CURRENT_POINTER_FILENAME,
    MANIFEST_FILENAME,
    SUBMISSION_META_FILENAME,
    SUBMISSIONS_DIRNAME,
    PendingCheckpoint,
    _atomic_write_json_fsync,
    _read_bound_receipt,
    _read_json_dict,
)

logger = logging.getLogger(__name__)
PRIVATE = Projection("session-export.v1", exclude=".git", file_add=0o400, dir_add=0o700)
TEAM = Projection("publication-export.v1", file_add=0o200, dir_add=0o700, file_default=0o644)


def resolve_checkpoint_features(saved_cfg: dict | None, warnings: list[IntegrityWarning]) -> Features:
    """Pin one PF segment's CLI, delivery, prompt and ledger to the same switches."""
    if saved_cfg is None:
        return Features.from_env()
    saved = saved_cfg.get("workspace_checkpoints", {})
    if not isinstance(saved, dict):
        warnings.append(IntegrityWarning(
            code="workspace_checkpoints_invalid",
            message="Invalid saved workspace_checkpoints. Keeping features off unless explicitly enabled.",
        ))
        saved = {}
    # Pre-checkpoint runs had no flags. Never upgrade a resumed run to fresh-run defaults.
    defaults = dict.fromkeys(asdict(Features()), False)
    for key in defaults:
        value = saved.get(key, False)
        if isinstance(value, bool):
            defaults[key] = value
        else:
            warnings.append(IntegrityWarning(
                code="workspace_checkpoints_invalid",
                message=f"Invalid saved checkpoint setting for {key}. Defaulting to off unless overridden.",
            ))
    effective = Features.from_env(Features(**defaults))
    for key, enabled in asdict(effective).items():
        if enabled != defaults[key]:
            warnings.append(IntegrityWarning(
                code="workspace_checkpoints_drift",
                message=f"PF_CHECKPOINT_{key.upper()} overrides the previous segment on resume.",
                expected=str(int(defaults[key])),
                actual=str(int(enabled)),
            ))
    return effective


def coverage_gaps(tree: Tree, manifest: DirectoryManifest) -> Counter:
    observed = {e.path: e for e in manifest.entries}
    gaps = Counter()
    paths = tree.entries.keys()
    parents = {os.path.dirname(p) for p in paths}
    for path in paths | observed.keys():
        entry = tree.entries.get(path)
        item = observed.get(path)
        if not entry:
            gaps["untracked"] += 1
        elif not item:
            gaps["missing"] += 1
        elif stat.S_ISLNK(entry.mode):
            if (
                item.kind != "symlink"
                or os.fsencode(item.target or "") != entry.target
                or stat.S_IMODE(entry.mode) != 0o777
            ):
                gaps["link"] += 1
        elif stat.S_ISDIR(entry.mode):
            if item.kind != "dir" or item.empty != (path not in parents):
                gaps["directory"] += 1
            elif item.raw_mode != f"{stat.S_IMODE(entry.mode):o}":
                gaps["mode"] += 1
        elif item.kind != "file" or (item.size, item.sha256) != (entry.size, entry.sha256):
            gaps["content"] += 1
        elif item.raw_mode != f"{stat.S_IMODE(entry.mode):o}":
            gaps["mode"] += 1
    return gaps


class DeliveryCheckpoints:
    def __init__(self, db: Path, run_id: str, task_slug: str, *, session: str = "", features: Features | None = None):
        self.db = db
        self.run_id = run_id
        self.task_slug = task_slug
        self.session = session
        self.features = features or Features.from_env()
        self.access = Access(first=True)
        self.mount = None
        self.frozen: Tree | None = None
        self._pending: PendingCheckpoint | None = None

    def context(self) -> Access:
        return self.access

    def _path(self, root: Path, generation: int) -> Path:
        return root / CHECKPOINT_INTENTS_DIRNAME / f"{generation:03d}.json"

    def _warn(self, root: Path, reason: str, gaps: Counter | None = None) -> None:
        logger.warning("Warning: PF checkpoint unavailable for %s: %s %s", root.name, reason, gaps or "")
        try:
            _atomic_write_json_fsync(
                root / CHECKPOINT_INTENTS_DIRNAME / "gap.json",
                {"reason": reason, "gaps": dict(gaps or {}), "count": sum(gaps.values()) if gaps else 1},
            )
        except OSError:
            logger.warning("Warning: cannot persist PF checkpoint diagnostic")

    def begin(
        self, root: Path, generation: int, index: int, name: str, publication: str | None
    ) -> PendingCheckpoint | None:
        """Intent precedes the barrier. Only fresh exports receive the returned key."""
        self.frozen = None
        self._pending = None
        if not self.features.capture:
            return None
        try:
            if self.session:
                if self.mount is None or publication is not None:
                    raise ValueError("missing mount")
                pub = None
            else:
                if not publication or not publication.startswith("pub:"):
                    raise ValueError("unconfirmed publication")
                pub = int(publication[4:])
            key = uuid.uuid4().hex
            path = self._path(root, generation)
            intent = {
                "event": key,
                "run_id": self.run_id,
                "task_slug": self.task_slug,
                "step_index": index,
                "step_name": name,
                "generation": generation,
                "session": self.session,
                "bound_trunk_version": publication,
            }
            old = _read_json_dict(path)
            _atomic_write_json_fsync(path, intent)
            with Store(self.db) as store:
                cp = Checkpoints(store)
                # A fresh staging generation can reuse the directory number of a crashed,
                # unpublished attempt. Its old intent may never authorize the new export.
                if old and old.get("event") and not (root / SUBMISSIONS_DIRNAME / f"{generation:03d}").exists():
                    cp.retire_prepared(old["event"])
                if self.session:
                    capture(store, self.session, self.mount, key=key, transform=PRIVATE)
                    self.frozen = cp.prepared(key)
                else:
                    cp.prepare(key, publication=pub, transform=TEAM)
            self._pending = PendingCheckpoint(key)
            return self._pending
        except Exception as exc:
            self._warn(root, "prepare:" + type(exc).__name__)
            self.frozen = None
            return None

    def invalidate_export(self, workspace: Path, exc: Exception) -> None:
        self.frozen = None
        self._warn(workspace.parents[2], "frozen_export:" + type(exc).__name__)
        if self._pending:
            self._pending.event = None

    def confirm(self, root: Path, index: int, name: str) -> str | None:
        """Use canonical host paths, check active attempt and generation, ignore rewards."""
        self.frozen = None
        if not (self.features.capture or self.features.read):
            return None
        try:
            verifier = root / VERIFIER_DIRNAME
            pointer = _read_json_dict(verifier / CURRENT_POINTER_FILENAME) or {}
            receipt, identity, reason = _read_bound_receipt(verifier, pointer)
            if not identity or not receipt.get("sealed_integrity_verified"):
                self._warn(root, reason)
                return None
            if (identity.run_id, identity.task_slug, identity.step_index, identity.step_name) != (
                self.run_id,
                self.task_slug,
                index,
                name,
            ) or identity.submission_type not in (
                SubmissionType.OFFICIAL_FINALIZED,
                SubmissionType.OFFICIAL_STEP_TIMEOUT,
            ):
                raise ValueError("identity")
            gen = identity.generation
            folder = root / SUBMISSIONS_DIRNAME / f"{gen:03d}"
            ws = folder / "workspace"
            path = self._path(root, gen)
            if gen <= 0 or any(
                p.is_symlink()
                for p in (
                    root,
                    verifier,
                    verifier / CURRENT_POINTER_FILENAME,
                    folder.parent,
                    folder,
                    ws,
                    folder / MANIFEST_FILENAME,
                    folder / SUBMISSION_META_FILENAME,
                    path.parent,
                    path,
                )
            ):
                raise ValueError("location")
            meta = _read_json_dict(folder / SUBMISSION_META_FILENAME) or {}
            intent = _read_json_dict(path) or {}
            key = meta.get("checkpoint_event")
            if not key or intent.get("event") != key or intent.get("session") != self.session:
                self._warn(root, "missing_intent")
                return None
            expected = identity.to_dict()
            if (
                any(
                    intent.get(k) != expected[k]
                    for k in ("run_id", "task_slug", "step_index", "step_name", "generation", "bound_trunk_version")
                )
                or any(
                    meta.get(k) != expected[k]
                    for k in (
                        "run_id",
                        "task_slug",
                        "step_index",
                        "step_name",
                        "generation",
                        "bound_trunk_version",
                        "acceptance_epoch",
                        "manifest_digest",
                        "manifest_algorithm",
                        "submission_type",
                    )
                )
                or meta.get("source_kind") != "live_export"
                or meta.get("source_ref") != identity.bound_trunk_version
            ):
                raise ValueError("source")
            transform = PRIVATE if self.session else TEAM
            saved = _read_json_dict(folder / MANIFEST_FILENAME)
            live = build_workspace_manifest(ws, exclude_top_level_git=bool(self.session))
            if (
                saved != live.to_dict()
                or live.manifest_digest != identity.manifest_digest
                or live.algorithm != identity.manifest_algorithm
            ):
                self._warn(root, "manifest_mismatch")
                return None

            def fail(exc: OSError) -> None:
                raise exc

            for base, dirs, files in os.walk(ws, onerror=fail):
                for filename in dirs + files:
                    mode = (Path(base) / filename).lstat().st_mode
                    if not (stat.S_ISDIR(mode) or stat.S_ISLNK(mode) or stat.S_ISREG(mode)):
                        self._warn(root, "special_node")
                        return None
            with Store(self.db) as store:
                cp = Checkpoints(store)
                pub = identity.bound_trunk_version
                if (self.session and pub is not None) or (not self.session and (not pub or not pub.startswith("pub:"))):
                    raise ValueError("source")
                tree = cp.delivery_source(key, self.session, int(pub[4:]) if pub else None)
                gaps = coverage_gaps(tree, live)
                if gaps:
                    self._warn(root, "coverage", gaps)
                    return None
                if _read_json_dict(verifier / CURRENT_POINTER_FILENAME) != pointer:
                    self._warn(root, "generation_changed")
                    return None
                cp.bind(key, digest=tree.digest(), policy=transform.policy)
            _atomic_write_json_fsync(
                path,
                {
                    **intent,
                    "identity_digest": identity.identity_digest,
                    "attempt": pointer["active_attempt_id"],
                    "tree": tree.digest(),
                    "policy": transform.policy,
                },
            )
            return key
        except Exception as exc:
            self._warn(root, "binding:" + type(exc).__name__)
            return None

    def activate(self, steps_root: Path, prior: Sequence[Any], members: tuple[str, ...]) -> None:
        # Clear in memory even if SQLite is unavailable. Never reuse yesterday's credential.
        self.access = Access(first=not prior)
        if not self.features.read or not prior:
            return
        try:
            events = [self.confirm(steps_root / st.name, st.index, st.name) for st in prior]
            with Store(self.db) as store:
                cp = Checkpoints(store)
                cp.install()
                self.access = cp.expose(members, events)
        except Exception as exc:
            self._warn(steps_root / prior[-1].name, "visibility:" + type(exc).__name__)
