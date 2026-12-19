"""Symmetric in-flight trunk write tracking, finalize gate, and snapshot verification helpers.

Implements the TB4-R3-2.3 (NOTE-531 §3.3–§3.4) runtime write gate shared by
`GitRuntime` and `PFRuntime` with strict deadlock-free lock ordering:

    InFlightWriteTracker._lock (leaf lock)
        -> runtime repo/publish lock
        -> FreeCollabBoardService._cond
        -> SQLite BEGIN IMMEDIATE

No board callback or disk I/O is ever executed while holding
`InFlightWriteTracker._lock`.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import stat
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pf_runner.contracts import utc_now_iso
from pf_runner.free_board import FinalizeGateResult


@dataclass(frozen=True, slots=True)
class RuntimeStepOverlayResult:
    """Symmetric result of applying a Multi-step-SWE step's `workdir/` overlay to Git or PF runtime."""

    step_index: int
    step_name: str
    applied: bool
    applied_files: tuple[str, ...] = ()
    overwritten_files: tuple[str, ...] = ()
    skipped_files: tuple[str, ...] = ()
    trunk_version_before: str | None = None
    trunk_version_after: str | None = None
    trunk_advanced: bool = False
    synced_workers: tuple[str, ...] = ()
    unsynced_workers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": int(self.step_index),
            "step_name": self.step_name,
            "applied": bool(self.applied),
            "applied_files": list(self.applied_files),
            "overwritten_files": list(self.overwritten_files),
            "skipped_files": list(self.skipped_files),
            "trunk_version_before": self.trunk_version_before,
            "trunk_version_after": self.trunk_version_after,
            "trunk_advanced": bool(self.trunk_advanced),
            "synced_workers": list(self.synced_workers),
            "unsynced_workers": list(self.unsynced_workers),
        }


class InFlightWriteTracker:
    """Thread-safe tracker serializing in-flight trunk writes against atomic `board finalize`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gate_cond = threading.Condition(self._lock)
        self._active_writes: dict[str, dict[str, Any]] = {}
        self._finalize_gate_pending: bool = False
        self._frozen: bool = False
        self._freeze_reason: str = ""
        self._pinned_version: str = ""

    @property
    def is_frozen(self) -> bool:
        with self._lock:
            return self._frozen

    @property
    def is_finalize_gate_pending(self) -> bool:
        with self._lock:
            return self._finalize_gate_pending

    @property
    def freeze_reason(self) -> str:
        with self._lock:
            return self._freeze_reason

    @property
    def pinned_version(self) -> str:
        with self._lock:
            return self._pinned_version

    def active_writes(self) -> tuple[dict[str, Any], ...]:
        """Return an immutable snapshot of currently in-flight trunk writes."""
        with self._lock:
            return tuple(dict(item) for item in self._active_writes.values())

    def begin_write(self, worker_id: str, op: str) -> tuple[str | None, str]:
        """Admit a trunk-mutating write, or immediately reject if trunk is frozen/finalizing.

        Returns `(op_id, "")` when admitted, or `(None, reject_reason)` when rejected.
        An admitted write is never cancelled by a subsequent `acquire_finalize_gate()`.
        """
        with self._lock:
            if self._frozen:
                return None, self._freeze_reason or "trunk_frozen"
            if self._finalize_gate_pending:
                return None, "board_finalize_in_progress"
            op_id = uuid.uuid4().hex
            self._active_writes[op_id] = {
                "op_id": op_id,
                "worker_id": str(worker_id),
                "op": str(op),
                "started_at": utc_now_iso(),
                "started_mono": time.monotonic(),
            }
            return op_id, ""

    def end_write(self, op_id: str) -> bool:
        """Mark an admitted trunk write complete.

        Returns `True` iff this completion drained the active-write set to 0.
        """
        with self._gate_cond:
            removed = self._active_writes.pop(op_id, None)
            if removed is None:
                return False
            drained = len(self._active_writes) == 0
            if drained:
                self._gate_cond.notify_all()
            return drained

    def wait_until_drained(self, timeout_sec: float = 5.0) -> bool:
        """Wait until all already-admitted in-flight trunk writes finish (or timeout expires)."""
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        with self._gate_cond:
            while self._active_writes:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._gate_cond.wait(timeout=min(rem, 0.05))
            return True

    def acquire_finalize_gate(
        self,
        get_trunk_version_fn: Callable[[], str],
        *,
        gate_wait_timeout: float = 2.0,
    ) -> FinalizeGateResult:
        """Atomically block new trunk writes and read authoritative trunk version if 0 writes are in flight.

        Never blocks waiting for active trunk writes: returns `acquired=False` immediately
        with `active_writers` so valid in-flight writes finish undisturbed.
        """
        deadline = time.monotonic() + max(0.0, float(gate_wait_timeout))
        with self._gate_cond:
            while self._finalize_gate_pending:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return FinalizeGateResult(
                        acquired=False,
                        active_writers=({"worker_id": "host", "op": "finalize_gate"},),
                        error_message="another finalize transaction currently holds the trunk write gate",
                    )
                self._gate_cond.wait(timeout=min(rem, 0.05))

            if self._active_writes:
                writers = tuple(dict(item) for item in self._active_writes.values())
                desc = ", ".join(
                    f"{w.get('worker_id', '?')} {w.get('op', 'write')}".strip() for w in writers
                )
                return FinalizeGateResult(
                    acquired=False,
                    active_writers=writers,
                    error_message=f"cannot finalize while trunk write is in flight (active: {desc})",
                )

            if self._frozen:
                pinned = self._pinned_version
                if pinned:
                    return FinalizeGateResult(acquired=True, trunk_version=pinned)
                # Read outside lock below while already frozen (no new writes possible).
                already_frozen = True
            else:
                self._finalize_gate_pending = True
                already_frozen = False

        # Read authoritative trunk version outside leaf lock while `_finalize_gate_pending`
        # (or `_frozen`) guarantees zero concurrent trunk writes can be admitted.
        try:
            trunk_version = str(get_trunk_version_fn() or "")
        except Exception:
            if not already_frozen:
                self.release_finalize_gate()
            raise
        return FinalizeGateResult(acquired=True, trunk_version=trunk_version)

    def release_finalize_gate(self) -> None:
        """Release a pending finalize write gate when board finalize validation rejects."""
        with self._gate_cond:
            self._finalize_gate_pending = False
            self._gate_cond.notify_all()

    def freeze(self, reason: str = "frozen", *, pinned_version: str = "") -> None:
        """Upgrade a pending finalize gate (or live tracker) to permanently frozen."""
        with self._gate_cond:
            if not self._frozen:
                self._frozen = True
                self._freeze_reason = str(reason or "frozen")
            if pinned_version and not self._pinned_version:
                self._pinned_version = str(pinned_version)
            self._finalize_gate_pending = False
            self._gate_cond.notify_all()

    def unfreeze(self) -> None:
        """Clear trunk freeze (used on B-line Multi-step-SWE `open_next_step`)."""
        with self._gate_cond:
            self._frozen = False
            self._freeze_reason = ""
            self._pinned_version = ""
            self._finalize_gate_pending = False
            self._gate_cond.notify_all()


def ensure_tree_readable(root: Path) -> None:
    """Make a materialized read-only review snapshot world-readable while preserving exec bits (`0o111`)."""
    target = Path(root)
    if not target.is_dir():
        return
    with contextlib.suppress(OSError):
        st_root = os.lstat(target)
        os.chmod(target, stat.S_IMODE(st_root.st_mode) | 0o555)
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        cur = Path(dirpath)
        for dname in dirnames:
            dp = cur / dname
            if dp.is_symlink():
                continue
            with contextlib.suppress(OSError):
                st = os.lstat(dp)
                os.chmod(dp, stat.S_IMODE(st.st_mode) | 0o555)
        for fname in filenames:
            fp = cur / fname
            if fp.is_symlink():
                continue
            with contextlib.suppress(OSError):
                st = os.lstat(fp)
                # Preserve exact executable bits (0o111); only add read bits (0o444).
                os.chmod(fp, stat.S_IMODE(st.st_mode) | 0o444)


def compute_workspace_manifest_digest(export_root: Path) -> str | None:
    """Compute a deterministic SHA-256 manifest digest over a materialized workspace directory."""
    if not export_root.is_dir():
        return None
    manifest = hashlib.sha256()
    try:
        entries: list[tuple[str, Path]] = []
        for dirpath, dirnames, filenames in os.walk(export_root, followlinks=False):
            dirnames.sort()
            filenames.sort()
            cur = Path(dirpath)
            rel_dir = cur.relative_to(export_root).as_posix()
            if rel_dir != ".":
                entries.append((rel_dir + "/", cur))
            for dname in list(dirnames):
                dp = cur / dname
                if dp.is_symlink():
                    dirnames.remove(dname)
                    rel = dp.relative_to(export_root).as_posix()
                    entries.append((rel, dp))
            for fname in filenames:
                fp = cur / fname
                rel = fp.relative_to(export_root).as_posix()
                entries.append((rel, fp))
        entries.sort(key=lambda item: item[0])
        for rel, path in entries:
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode):
                target = os.readlink(path)
                manifest.update(f"L\t{rel}\t{target}\n".encode("utf-8", errors="surrogateescape"))
            elif stat.S_ISDIR(st.st_mode):
                manifest.update(f"D\t{rel}\n".encode("utf-8", errors="surrogateescape"))
            elif stat.S_ISREG(st.st_mode):
                file_h = hashlib.sha256()
                with path.open("rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        file_h.update(chunk)
                mode = stat.S_IMODE(st.st_mode) & 0o111
                manifest.update(
                    f"F\t{rel}\t{mode:o}\t{st.st_size}\t{file_h.hexdigest()}\n".encode(
                        "utf-8", errors="surrogateescape"
                    )
                )
    except OSError:
        return None
    return f"sha256:{manifest.hexdigest()}"


def _collect_manifest_entries(root: Path) -> dict[str, dict[str, Any]]:
    """Collect normalized per-entry metadata matching `compute_workspace_manifest_digest`."""
    entries: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return entries
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = cur.relative_to(root).as_posix()
        if rel_dir != ".":
            entries[rel_dir + "/"] = {"kind": "dir"}
        for dname in list(dirnames):
            dp = cur / dname
            if dp.is_symlink():
                dirnames.remove(dname)
                rel = dp.relative_to(root).as_posix()
                entries[rel] = {"kind": "symlink", "target": os.readlink(dp)}
        for fname in filenames:
            fp = cur / fname
            rel = fp.relative_to(root).as_posix()
            st = os.lstat(fp)
            if stat.S_ISLNK(st.st_mode):
                entries[rel] = {"kind": "symlink", "target": os.readlink(fp)}
            elif stat.S_ISREG(st.st_mode):
                file_h = hashlib.sha256()
                with fp.open("rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        file_h.update(chunk)
                entries[rel] = {
                    "kind": "file",
                    "exec_mode": f"{stat.S_IMODE(st.st_mode) & 0o111:o}",
                    "size": int(st.st_size),
                    "sha256": file_h.hexdigest(),
                }
    return entries


def diff_workspace_manifests(expected_dir: Path, actual_dir: Path, *, max_diffs: int = 100) -> list[dict[str, Any]]:
    """Return structured per-path differences between two materialized workspace trees."""
    exp = _collect_manifest_entries(expected_dir)
    act = _collect_manifest_entries(actual_dir)
    diffs: list[dict[str, Any]] = []
    for rel in sorted(set(exp) | set(act)):
        if len(diffs) >= max_diffs:
            break
        e_val = exp.get(rel)
        a_val = act.get(rel)
        if e_val == a_val:
            continue
        if e_val is None:
            diffs.append({"path": rel, "diff": "extra_in_actual", "actual": a_val})
        elif a_val is None:
            diffs.append({"path": rel, "diff": "missing_in_actual", "expected": e_val})
        else:
            diffs.append({"path": rel, "diff": "changed", "expected": e_val, "actual": a_val})
    return diffs
