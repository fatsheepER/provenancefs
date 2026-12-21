"""Host-only access to a previous official submission. No agent tool or mount."""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from pf_plugins.harbor.artifacts import DirectoryManifest, build_workspace_manifest
from pf_runner.contracts import SubmissionType
from pf_runner.step_verification import (
    CURRENT_POINTER_FILENAME,
    MANIFEST_FILENAME,
    VERIFIER_DIRNAME,
    _parse_verification_result,
    _read_bound_receipt,
    _read_json_dict,
)


@dataclass(frozen=True)
class DeliveredSnapshot:
    step: int
    workspace: Path
    manifest: DirectoryManifest

    def read(self, path: str) -> tuple[bytes, int]:
        """Read only manifest-listed regular files. Never follow a link, even inside the tree."""
        entry = next((e for e in self.manifest.entries if e.path == path), None)
        parts = path.split("/")
        if not entry or entry.kind != "file" or any(p in ("", ".", "..") for p in parts):
            raise FileNotFoundError(path)
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
        fd = os.open(self.workspace, flags)
        try:
            for part in parts[:-1]:
                parent = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = parent
            with os.fdopen(os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb") as f:
                mode = os.fstat(f.fileno()).st_mode
                if not stat.S_ISREG(mode):
                    raise ValueError("Submission entry is no longer a file")
                data = f.read()
        finally:
            os.close(fd)
        if len(data) != entry.size or hashlib.sha256(data).hexdigest() != entry.sha256:
            raise ValueError("Submission file changed")
        if f"{stat.S_IMODE(mode):o}" != entry.raw_mode:
            raise ValueError("Submission mode changed")
        return data, stat.S_IMODE(mode)


def previous_submission(run: Path, *, run_id: str, current_step: int, previous_name: str) -> DeliveredSnapshot | None:
    """Do not fall back to a live tree, a seed, an old attempt or a provisional submission."""
    if current_step == 1:
        return None
    if current_step < 1 or previous_name in ("", ".", "..") or Path(previous_name).name != previous_name:
        raise ValueError("Invalid step")
    steps = run.resolve() / "steps"
    step = steps / previous_name
    verifier = step / VERIFIER_DIRNAME
    pointer = verifier / CURRENT_POINTER_FILENAME
    if any(p.is_symlink() for p in (steps, step, verifier, pointer)):
        raise ValueError("Invalid submission location")
    document = _read_json_dict(pointer) or {}
    if document.get("step_index") != current_step - 1:
        raise ValueError("Previous step unavailable")
    receipt, identity, reason = _read_bound_receipt(verifier, document)
    if not identity or not _parse_verification_result(receipt.get("verification")):
        raise ValueError(f"Cannot verify previous submission ({reason})")
    if (
        identity.run_id != run_id
        or identity.step_name != previous_name
        or identity.generation <= 0
        or identity.submission_type not in (SubmissionType.OFFICIAL_FINALIZED, SubmissionType.OFFICIAL_STEP_TIMEOUT)
    ):
        raise ValueError("Submission outside the requested history")
    workspace = step / document["workspace_relpath"]
    manifest_path = workspace.parent / MANIFEST_FILENAME
    if any(p.is_symlink() for p in (workspace.parent.parent, workspace.parent, workspace, manifest_path)):
        raise ValueError("Invalid workspace location")
    manifest = DirectoryManifest.from_dict(_read_json_dict(manifest_path) or {})
    live = build_workspace_manifest(workspace, exclude_top_level_git=manifest.exclude_top_level_git)
    if (
        live.manifest_digest != identity.manifest_digest
        or manifest.manifest_digest != identity.manifest_digest
        or manifest.algorithm != identity.manifest_algorithm
        or live.algorithm != manifest.algorithm
        or manifest.entries != live.entries
    ):
        raise ValueError("Submission manifest mismatch")
    return DeliveredSnapshot(identity.step_index, workspace, live)
