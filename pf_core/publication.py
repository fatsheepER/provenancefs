"""Atomic trunk publication (`pf publish`) and session synchronization (`pf sync`) for ProvenanceFS v2.

Design principles (VISION.md):
- Non-blocking for stale tests/artifacts: publication NEVER blocks on stale tests or
  stale artifacts. It aborts ONLY on unresolved merge conflicts (overlapping Tier 1
  text hunks, concurrent Tier 2 artifact/binary updates, or structural conflicts).
- Atomic file-group publish: `pf publish -m "<note>"` publishes all modified Tier 1/2
  files in the session; `pf publish <paths...> -m "<note>"` publishes the specified
  file group atomically along with any newly created required ancestor directories.
- Non-overlapping Tier 1 concurrent edits silently 3-way merge with dual-parent DAG
  lineage (`pf_merge_parents`) and accurate trunk `version_semantics`.
- Tier 2 binary/artifact conflicts report both sides' producer command, exit code,
  timestamp, validation status, and upstream input freshness relative to trunk,
  and can be resolved by re-computation or explicit `--theirs` / `--ours` override.
"""

from __future__ import annotations

import json
import logging
import os
import posixpath
import shutil
import sqlite3
import stat
import tempfile
import time
import tomllib
import uuid
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import Tier, format_version_handle, normalize_relpath, validate_identifier
from .policy import REPO_POLICY_RELPATH, PolicyEngine
from .reconcile import (
    MergeInputsChanged,
    Reconciliation,
    VersionSnapshot,
    _includes,
    _is_dir_only_change,
    precompute_merges,
    reconcile,
    short_session_label,
)
from .store import Store, _utc_now_iso, parent_path, path_key

logger = logging.getLogger(__name__)

_SHARED_TMP_PREFIX = ".pf-shared-tmp."
_DB_COMPANION_SUFFIXES = ("-wal", "-shm", "-journal")
_SQLITE_HEADER_MAGIC = b"SQLite format 3\x00"


class PublishError(ValueError):
    """Raised when an atomic publication is rejected by a pre-commit safety gate."""


def normalize_workspace_path(raw_path: str, *, cwd: str | None = ".", allow_root: bool = False) -> str:
    """Resolve a user/CLI path against workspace-relative `cwd` into canonical store key."""
    text = raw_path
    if not text:
        raise ValueError("path must be non-empty")
    if text.startswith("/"):
        if allow_root and not text.startswith("//"):
            return normalize_relpath(text, allow_root=True)
        return path_key(text)
    if cwd is None:
        from .history import HistoryError

        raise HistoryError("outside_workspace", "Relative path outside workspace", "Use pf --cwd . or an absolute workspace path.")
    clean_cwd = (cwd or ".").strip()
    combined = text if clean_cwd in ("", ".") else posixpath.join(clean_cwd.lstrip("/"), text)
    return normalize_relpath(combined, allow_root=allow_root)


def freeze_boundary_if_possible(boundary: Any) -> None:
    """Flush buffered dirty FUSE writes before reading session drafts, if boundary supports it."""
    if boundary is None:
        return
    if hasattr(boundary, "freeze_all") and callable(boundary.freeze_all):
        boundary.freeze_all()
        return
    if hasattr(boundary, "freeze") and callable(boundary.freeze):
        boundary.freeze()
        return
    inner_view = getattr(boundary, "_view", None)
    if inner_view is not None and hasattr(inner_view, "freeze_all"):
        inner_view.freeze_all()
        return
    inner_mounted = getattr(boundary, "_mounted", None)
    if inner_mounted is not None and hasattr(inner_mounted, "freeze"):
        inner_mounted.freeze()
        return
    sock_path = getattr(boundary, "_sock_path", None)
    if sock_path is not None:
        from .mount import send_control_request

        with suppress(Exception):
            send_control_request(sock_path, {"op": "freeze"}, timeout=60.0)


@dataclass(frozen=True, slots=True)
class PublishedChangeEntry:
    path: str
    version_id: int
    version: int
    tier: Tier
    action: str  # "add" | "modify" | "delete"
    note: str | None = None
    changed_lines: str | None = None
    symbols: tuple[str, ...] = ()

    @property
    def handle(self) -> str:
        return format_version_handle(self.path, self.version)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "version_id": self.version_id,
            "version": self.version,
            "handle": self.handle,
            "tier": int(self.tier),
            "tier_label": self.tier.label,
            "action": self.action,
            "note": self.note,
            "changed_lines": self.changed_lines,
            "symbols": list(self.symbols),
        }


@dataclass(frozen=True, slots=True)
class SyncResult:
    state: str  # "synced" | "conflict"
    session_id: str
    from_basis: int
    head: int
    pulled: tuple[dict[str, Any], ...] = ()
    merged: tuple[dict[str, Any], ...] = ()
    conflicts: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "session_id": self.session_id,
            "from_basis": self.from_basis,
            "head": self.head,
            "pulled": list(self.pulled),
            "merged": list(self.merged),
            "conflicts": list(self.conflicts),
        }


@dataclass(frozen=True, slots=True)
class PublishResult:
    state: str  # "published" | "conflict" | "no_changes"
    session_id: str
    reason: str
    from_basis: int
    head: int
    publication: int | None = None
    changes: tuple[PublishedChangeEntry, ...] = ()
    pulled: tuple[dict[str, Any], ...] = ()
    merged: tuple[dict[str, Any], ...] = ()
    conflicts: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "session_id": self.session_id,
            "reason": self.reason,
            "from_basis": self.from_basis,
            "head": self.head,
            "publication": self.publication,
            "changes": [c.to_dict() for c in self.changes],
            "pulled": list(self.pulled),
            "merged": list(self.merged),
            "conflicts": list(self.conflicts),
        }


def _public_head(store: Store) -> int:
    row = store.db.execute("SELECT MAX(id) FROM publications").fetchone()
    if row is None or row[0] is None:
        raise ValueError("store has no publications")
    return int(row[0])


def _private_state(store: Store, session: str) -> tuple[dict[str, tuple[int | None, int]], dict[str, str]]:
    drafts = {
        str(r["path"]): (int(r["base"]) if r["base"] is not None else None, int(r["version"]))
        for r in store.db.execute("SELECT path, base, version FROM changes WHERE session=?", (session,))
    }
    try:
        conflicts = {
            str(r["path"]): str(r["detail"])
            for r in store.db.execute("SELECT path, detail FROM pf_conflicts WHERE session=?", (session,))
        }
    except sqlite3.OperationalError:
        conflicts = {}
    return drafts, conflicts


def _select_paths(
    store: Store,
    session: str,
    head: int,
    requested: Sequence[str],
    drafts: dict[str, tuple[int | None, int]],
    conflicts: dict[str, str],
) -> set[str]:
    all_pending = {p for p in (drafts.keys() | conflicts.keys()) if p != "/"}
    if not requested:
        return all_pending

    selected: set[str] = set()
    for target in requested:
        matched = {p for p in all_pending if _includes(p, target)}
        if not matched:
            # Verify path exists at least in session or history so typos fail clearly.
            exists = store.db.execute(
                "SELECT 1 FROM nodes WHERE session=? AND path=? UNION SELECT 1 FROM history WHERE path=? LIMIT 1",
                (session, target, target),
            ).fetchone()
            if exists is None:
                raise ValueError(f"unknown path in session: {target!r}")
        selected.update(matched)

    # Auto-include newly created ancestor directories required to make selected paths valid on trunk.
    extra_ancestors: set[str] = set()
    for path in list(selected):
        anc = parent_path(path)
        while anc and anc != "/":
            if anc in selected or anc in extra_ancestors:
                break
            if anc in drafts or anc in conflicts:
                extra_ancestors.add(anc)
            else:
                pub_row = store.db.execute(
                    "SELECT v.mode FROM history h JOIN versions v ON v.id=h.version "
                    "WHERE h.path=? AND h.publication<=? ORDER BY h.publication DESC LIMIT 1",
                    (anc, head),
                ).fetchone()
                if pub_row is not None:
                    break
            anc = parent_path(anc)
    selected.update(extra_ancestors)
    return selected


def _format_symbol_tokens(delta: Any) -> tuple[str, ...]:
    if delta is None:
        return ()
    return tuple(
        [
            *(f"+{s}" for s in delta.added),
            *(f"~{s}" for s in delta.modified),
            *(f"-{s}" for s in delta.removed),
        ]
    )


def _ensure_trunk_semantics(store: Store, path: str, vid: int, prev_pub_vid: int | None) -> tuple[str | None, tuple[str, ...]]:
    row = store.db.execute(
        "SELECT id, path, tier, mode, sha256, size, previous FROM versions WHERE id=?",
        (int(vid),),
    ).fetchone()
    if row is None:
        return None, ()
    if int(row["tier"]) != int(Tier.SOURCE):
        return f"tier2 ({row['size']}B)", ()
    mode = int(row["mode"])
    if mode != 0 and not stat.S_ISREG(mode):
        return None, ()

    new_bytes: bytes | None = None
    if mode != 0:
        new_bytes = store.read_version_range(row, 0, int(row["size"]))
    old_bytes: bytes | None = None
    if prev_pub_vid is not None:
        prev_row = store.db.execute(
            "SELECT id, path, tier, mode, sha256, size FROM versions WHERE id=?",
            (int(prev_pub_vid),),
        ).fetchone()
        if (
            prev_row is not None
            and int(prev_row["tier"]) == int(Tier.SOURCE)
            and stat.S_ISREG(int(prev_row["mode"]))
        ):
            old_bytes = store.read_version_range(prev_row, 0, int(prev_row["size"]))

    delta = store.record_version_semantics(int(vid), path, old_bytes, new_bytes)
    return delta.changed_lines, _format_symbol_tokens(delta)


def _peer_pub_meta(store: Store, path: str, peer_ver: VersionSnapshot, old_basis: int, head: int) -> dict[str, Any]:
    rows = store.db.execute(
        """
        SELECT h.publication, h.version, p.session AS author, s.worker_id,
               p.reason, h.note AS public_note, fn.note AS file_note
        FROM history h
        JOIN publications p ON p.id = h.publication
        LEFT JOIN sessions s ON s.id = p.session
        LEFT JOIN file_notes fn ON fn.version = h.version AND fn.session = p.session
        WHERE h.path = ? AND h.publication > ? AND h.publication <= ?
        ORDER BY h.publication DESC
        """,
        (path, int(old_basis), int(head)),
    ).fetchall()
    if not rows:
        rows = store.db.execute(
            """
            SELECT h.publication, h.version, p.session AS author, s.worker_id,
                   p.reason, h.note AS public_note, fn.note AS file_note
            FROM history h
            JOIN publications p ON p.id = h.publication
            LEFT JOIN sessions s ON s.id = p.session
            LEFT JOIN file_notes fn ON fn.version = h.version AND fn.session = p.session
            WHERE h.path = ? AND h.publication <= ?
            ORDER BY h.publication DESC
            LIMIT 1
            """,
            (path, int(head)),
        ).fetchall()
    if not rows:
        return {"peer": "peer", "publication": None, "reason": "", "note": None}
    latest = rows[0]
    notes = list(dict.fromkeys(v for r in rows for v in (r["file_note"], r["public_note"]) if v))
    return {
        "peer": short_session_label(latest["author"], latest["worker_id"]),
        "publication": int(latest["publication"]),
        "reason": str(latest["reason"] or ""),
        "note": " | ".join(notes) if notes else None,
    }


def _summarize_reconcile(
    store: Store,
    old_basis: int,
    head: int,
    raw_summary: dict[str, Any],
    *,
    refresh_merged_handles: bool = False,
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    pulled: list[dict[str, Any]] = []
    for item in raw_summary.get("pulled") or ():
        path = str(item["path"])
        old_v: VersionSnapshot = item["old"]
        peer_v: VersionSnapshot = item["peer"]
        resolution = item.get("resolution")
        action = "delete" if not peer_v.mode else ("add" if not old_v.mode else "modify")
        meta = _peer_pub_meta(store, path, peer_v, old_basis, head)
        sem = store.get_version_semantics([peer_v.id] if peer_v.id else []).get(peer_v.id or -1)
        entry: dict[str, Any] = {
            "path": path,
            "action": action,
            "from_version": old_v.handle,
            "version": peer_v.handle,
            "peer": meta["peer"],
            "publication": meta["publication"],
            "changed_lines": sem.changed_lines if sem is not None else None,
            "symbols": list(_format_symbol_tokens(sem)),
            "reason": meta["reason"],
            "note": meta["note"],
        }
        if resolution == "theirs":
            entry["resolution"] = "theirs"
            entry["dropped_draft"] = old_v.handle
        pulled.append(entry)

    merged: list[dict[str, Any]] = []
    for item in raw_summary.get("merged") or ():
        path = str(item["path"])
        base_v: VersionSnapshot = item["base"]
        draft_v: VersionSnapshot = item["draft"]
        peer_v: VersionSnapshot = item["public"]
        merged_v: VersionSnapshot = item["merged"]
        meta = _peer_pub_meta(store, path, peer_v, old_basis, head)
        sem = store.get_version_semantics([peer_v.id] if peer_v.id else []).get(peer_v.id or -1)
        merged_handle = (
            store.format_version_id_handle(merged_v.id)
            if (refresh_merged_handles and merged_v.id is not None)
            else merged_v.handle
        )
        merged.append(
            {
                "path": path,
                "base": base_v.handle,
                "draft": draft_v.handle,
                "public": peer_v.handle,
                "merged": merged_handle,
                "peer": meta["peer"],
                "publication": meta["publication"],
                "changed_lines": sem.changed_lines if sem is not None else None,
                "symbols": list(_format_symbol_tokens(sem)),
                "reason": meta["reason"],
                "note": meta["note"],
            }
        )
    return tuple(pulled), tuple(merged)


def _record_conflict_event_in_tx(
    store: Store,
    *,
    session_id: str,
    op: str,
    from_basis: int,
    head_pub: int,
    conflicts: Sequence[Mapping[str, Any]],
    created_at: str | None = None,
) -> None:
    if not conflicts:
        return
    paths = sorted({str(c["path"]) for c in conflicts if c.get("path")})
    kinds = sorted({str(c["kind"]) for c in conflicts if c.get("kind")})
    store.db.execute(
        """
        INSERT INTO pf_conflict_events(
            session_id, op, from_basis, head_pub,
            conflict_count, paths_json, kinds_json, created_at
        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            op,
            int(from_basis),
            int(head_pub),
            len(conflicts),
            json.dumps(paths, separators=(",", ":"), ensure_ascii=False),
            json.dumps(kinds, separators=(",", ":"), ensure_ascii=False),
            created_at or _utc_now_iso(),
        ),
    )


def sync(
    store: Store,
    session: str,
    *,
    ours: bool = False,
    theirs: bool = False,
    paths: Sequence[str] = (),
    resolved: Iterable[str] = (),
    cwd: str = ".",
    boundary: Any = None,
    record_event: bool = True,
) -> SyncResult:
    """Pull latest trunk publications into `session`, silently 3-way merging non-overlapping Tier 1 drafts."""
    if ours and theirs:
        raise ValueError("cannot combine --ours and --theirs")
    if paths and not (ours or theirs):
        raise ValueError("positional path arguments for sync require --ours or --theirs")
    sid = validate_identifier(session, field_name="session")
    store.session(sid)
    freeze_boundary_if_possible(boundary)
    req_paths = sorted({normalize_workspace_path(p, cwd=cwd) for p in paths})
    resolved_keys = sorted({normalize_workspace_path(p, cwd=cwd) for p in resolved})

    while True:
        with store.read_transaction():
            info = store.session(sid)
            old_basis = int(info["basis"])
            head = _public_head(store)
            drafts, conflicts_before = _private_state(store, sid)
            for target in req_paths:
                exists = store.db.execute(
                    "SELECT 1 FROM nodes WHERE session=? AND path=? UNION SELECT 1 FROM history WHERE path=? LIMIT 1",
                    (sid, target, target),
                ).fetchone()
                if exists is None and target not in drafts and target not in conflicts_before:
                    raise ValueError(f"unknown path in session: {target!r}")
            selected = {p for p in (drafts.keys() | conflicts_before.keys()) if p != "/"}
            precomputed = precompute_merges(store, sid, head, selected)

        try:
            with store.transaction():
                if (
                    _public_head(store) != head
                    or int(store.session(sid)["basis"]) != old_basis
                    or _private_state(store, sid) != (drafts, conflicts_before)
                ):
                    continue
                raw_summary: dict[str, Any] = {}
                _, conflicts = reconcile(
                    store,
                    sid,
                    head,
                    selected,
                    pull=True,
                    resolved=resolved_keys,
                    ours_override=ours,
                    theirs_override=theirs,
                    override_paths=req_paths or None,
                    merged_text=precomputed,
                    publish=False,
                    summary=raw_summary,
                )
                pulled, merged = _summarize_reconcile(store, old_basis, head, raw_summary)
                to_basis = int(store.session(sid)["basis"])
                if record_event:
                    event_state = (
                        "conflict"
                        if conflicts
                        else ("noop" if head == old_basis and not pulled and not merged else "synced")
                    )
                    now_iso = _utc_now_iso()
                    store.db.execute(
                        """
                        INSERT INTO pf_sync_events(
                            session_id, from_basis, to_basis,
                            pulled_count, merged_count, conflict_count,
                            state, created_at
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sid,
                            old_basis,
                            to_basis,
                            len(pulled),
                            len(merged),
                            len(conflicts),
                            event_state,
                            now_iso,
                        ),
                    )
                    if conflicts:
                        _record_conflict_event_in_tx(
                            store,
                            session_id=sid,
                            op="sync",
                            from_basis=old_basis,
                            head_pub=head,
                            conflicts=conflicts,
                            created_at=now_iso,
                        )
                return SyncResult(
                    state="conflict" if conflicts else "synced",
                    session_id=sid,
                    from_basis=old_basis,
                    head=head,
                    pulled=pulled,
                    merged=merged,
                    conflicts=tuple(conflicts),
                )
        except MergeInputsChanged:
            continue


class _OverlayConflictRollback(Exception):
    """Internal control-flow signal to cleanly roll back an overlay sync transaction on conflict."""

    def __init__(self, result: SyncResult) -> None:
        super().__init__("overlay sync conflict rollback")
        self.result = result


def sync_session_overlay(
    store: Store,
    session: str,
    *,
    force_paths: Collection[str] = (),
    boundary: Any = None,
) -> SyncResult:
    """Host-side session synchronization after a trunk overlay (never writes to `pf_sync_events`).

    - When `force_paths` is empty (N=3 team mode): runs `reconcile(..., pull=True, publish=False)`
      inside a transaction. If any conflict occurs, rolls back the transaction cleanly so the
      worker's colliding private draft is untouched and returns `SyncResult(state="conflict", ...)`.
      Otherwise commits while preserving all unrelated private drafts.
    - When `force_paths` is non-empty (N=1 MT-01 overwrite semantics): updates `nodes` to the
      trunk version for paths in `force_paths` (clearing `changes`/`pf_conflicts` ONLY for those
      paths), pulls non-conflicting trunk updates, preserves all unrelated unpublished drafts,
      and advances `sessions.basis = head`.
    """
    sid = validate_identifier(session, field_name="session")
    store.session(sid)
    freeze_boundary_if_possible(boundary)
    force_keys = {
        path_key(str(p))
        for p in force_paths
        if str(p).strip() and path_key(str(p)) != "/"
    }

    if not force_keys:
        while True:
            with store.read_transaction():
                info = store.session(sid)
                old_basis = int(info["basis"])
                head = _public_head(store)
                drafts, conflicts_before = _private_state(store, sid)
                if head <= old_basis and not conflicts_before:
                    return SyncResult(
                        state="synced",
                        session_id=sid,
                        from_basis=old_basis,
                        head=head,
                    )
                selected = {p for p in (drafts.keys() | conflicts_before.keys()) if p != "/"}
                precomputed = precompute_merges(store, sid, head, selected)

            try:
                with store.transaction():
                    if (
                        _public_head(store) != head
                        or int(store.session(sid)["basis"]) != old_basis
                        or _private_state(store, sid) != (drafts, conflicts_before)
                    ):
                        continue
                    raw_summary: dict[str, Any] = {}
                    _, conflicts = reconcile(
                        store,
                        sid,
                        head,
                        selected,
                        pull=True,
                        merged_text=precomputed,
                        publish=False,
                        summary=raw_summary,
                    )
                    if conflicts:
                        raise _OverlayConflictRollback(
                            SyncResult(
                                state="conflict",
                                session_id=sid,
                                from_basis=old_basis,
                                head=head,
                                pulled=(),
                                merged=(),
                                conflicts=tuple(conflicts),
                            )
                        )
                    pulled, merged = _summarize_reconcile(store, old_basis, head, raw_summary)
                    return SyncResult(
                        state="synced",
                        session_id=sid,
                        from_basis=old_basis,
                        head=head,
                        pulled=pulled,
                        merged=merged,
                        conflicts=(),
                    )
            except _OverlayConflictRollback as rb:
                return rb.result
            except MergeInputsChanged:
                continue

    # Non-empty `force_paths`: N=1 MT-01 overwrite semantics preserving unrelated drafts.
    with store.transaction():
        old_basis = int(store.session(sid)["basis"])
        head = _public_head(store)
        state = Reconciliation(store, sid, head, op="sync")

        force_ancestors: set[str] = set()
        for fp in force_keys:
            anc = parent_path(fp)
            while anc is not None and anc != "/":
                if anc in force_ancestors:
                    break
                pub_anc = state.public_version(anc)
                if pub_anc.id is not None and stat.S_ISDIR(pub_anc.mode):
                    force_ancestors.add(anc)
                anc = parent_path(anc)

        pulled_raw: dict[str, tuple[VersionSnapshot, VersionSnapshot]] = {}

        # 1. Ensure ancestor directories for forced paths exist on the session view.
        for anc in sorted(force_ancestors, key=lambda p: (p.count("/"), p)):
            peer_anc = state.public_version(anc)
            if peer_anc.id is None or not stat.S_ISDIR(peer_anc.mode):
                continue
            local_anc = state.local(anc)
            if not stat.S_ISDIR(local_anc.mode) or local_anc.id != peer_anc.id:
                state.set_node(anc, peer_anc)
            store.db.execute("DELETE FROM changes WHERE session=? AND path=?", (sid, anc))
            with suppress(sqlite3.OperationalError):
                store.db.execute("DELETE FROM pf_conflicts WHERE session=? AND path=?", (sid, anc))

        # 2. Force-update colliding paths in `force_keys` to trunk's overlaid version.
        for fp in sorted(force_keys):
            peer = state.public_version(fp)
            if peer.id is None or not peer.mode:
                continue
            old_local = state.local(fp)
            if stat.S_ISDIR(old_local.mode) and not stat.S_ISDIR(peer.mode):
                raise IsADirectoryError(f"cannot overwrite directory with file/symlink: {fp!r}")
            state.set_node(fp, peer)
            store.db.execute("DELETE FROM changes WHERE session=? AND path=?", (sid, fp))
            with suppress(sqlite3.OperationalError):
                store.db.execute("DELETE FROM pf_conflicts WHERE session=? AND path=?", (sid, fp))
            if peer.value != old_local.value and not _is_dir_only_change(old_local, peer):
                pulled_raw[fp] = (old_local, peer)

        # 3. Pull any remaining non-conflicting trunk updates while keeping unrelated drafts intact.
        if head > old_basis:
            drafts_now, conflicts_now = _private_state(store, sid)
            advanced = store.db.execute(
                "SELECT DISTINCT path FROM history WHERE publication>? AND publication<=?",
                (old_basis, head),
            ).fetchall()
            for (raw_path,) in advanced:
                path = str(raw_path)
                if path == "/" or path in force_keys or path in force_ancestors:
                    continue
                if path in drafts_now or path in conflicts_now:
                    continue
                peer = state.public_version(path)
                eff_mode = peer.mode if peer.mode else (stat.S_IFREG | 0o644)
                if state.policy.is_shared(path, mode=eff_mode):
                    continue
                old_local = state.local(path)
                state.set_node(path, peer)
                if peer.value != old_local.value and not _is_dir_only_change(old_local, peer):
                    pulled_raw[path] = (old_local, peer)

        store.db.execute("UPDATE sessions SET basis=? WHERE id=?", (head, sid))
        raw_summary = {
            "pulled": [
                {"path": p, "old": old, "peer": peer, "resolution": None}
                for p, (old, peer) in sorted(pulled_raw.items())
            ],
            "merged": [],
        }
        pulled, merged = _summarize_reconcile(store, old_basis, head, raw_summary)
        return SyncResult(
            state="synced",
            session_id=sid,
            from_basis=old_basis,
            head=head,
            pulled=pulled,
            merged=merged,
            conflicts=(),
        )


def _resolve_trunk_policy_from_version(
    store: Store,
    old_policy: PolicyEngine,
    version_id: int,
) -> PolicyEngine:
    """Resolve post-publish trunk `PolicyEngine` from the candidate `pf.toml` version."""
    base = PolicyEngine(host_task=old_policy.host_task_layer)
    v_row = store.db.execute(
        "SELECT id, tier, mode, sha256, size FROM versions WHERE id=?",
        (int(version_id),),
    ).fetchone()
    if v_row is None or not stat.S_ISREG(int(v_row["mode"])):
        return base
    raw_bytes = (
        store.read_version_range(v_row, 0, int(v_row["size"]))
        if int(v_row["size"]) > 0 and v_row["sha256"] is not None
        else b""
    )
    try:
        return base.with_repo_toml(raw_bytes)
    except (tomllib.TOMLDecodeError, ValueError, UnicodeDecodeError):
        return base


def _check_peer_shared_promotion_gate(
    store: Store,
    publisher_session: str,
    old_policy: PolicyEngine,
    new_policy: PolicyEngine,
) -> None:
    """Option A Peer Draft Safety Gate: abort promote if any active peer holds drafts/conflicts on promoted paths."""
    if not new_policy.shared_patterns:
        return

    blocking: dict[str, set[str]] = {}

    def _record_if_newly_shared(session_id: str, worker_id: Any, rel: str, mode: int) -> None:
        if rel == "/":
            return
        eff_mode = mode if mode else (stat.S_IFREG | 0o644)
        if new_policy.is_shared(rel, mode=eff_mode) and not old_policy.is_shared(rel, mode=eff_mode):
            peer_label = short_session_label(session_id, worker_id)
            blocking.setdefault(peer_label, set()).add(rel)

    change_rows = store.db.execute(
        """
        SELECT c.session, s.worker_id, c.path, v.mode
        FROM changes c
        JOIN sessions s ON s.id = c.session
        JOIN versions v ON v.id = c.version
        WHERE s.status = 'active' AND c.session != ? AND c.path != '/'
        """,
        (publisher_session,),
    ).fetchall()
    for r in change_rows:
        _record_if_newly_shared(str(r["session"]), r["worker_id"], str(r["path"]), int(r["mode"]))

    with suppress(sqlite3.OperationalError):
        conflict_rows = store.db.execute(
            """
            SELECT pc.session, s.worker_id, pc.path, COALESCE(v.mode, 0) AS mode
            FROM pf_conflicts pc
            JOIN sessions s ON s.id = pc.session
            LEFT JOIN versions v ON v.id = COALESCE(pc.work, pc.peer)
            WHERE s.status = 'active' AND pc.session != ? AND pc.path != '/'
            """,
            (publisher_session,),
        ).fetchall()
        for r in conflict_rows:
            _record_if_newly_shared(str(r["session"]), r["worker_id"], str(r["path"]), int(r["mode"]))

    if blocking:
        details = ", ".join(
            f"{peer} ({', '.join(sorted(paths))})"
            for peer, paths in sorted(blocking.items())
        )
        raise PublishError(
            f"cannot promote to [shared]: uncommitted peer drafts block activation: {details}; "
            "coordinate via board note to publish or discard them first, then retry pf publish"
        )


def _ensure_shared_dir_tree(
    shared_root: Path,
    target_dir: Path,
    *,
    world_writable: bool,
    created_dirs: list[Path],
) -> None:
    """Create `shared_root` and any missing subdirectories up to `target_dir`."""
    if not shared_root.exists():
        shared_root.mkdir(mode=0o755, parents=True, exist_ok=True)
        created_dirs.append(shared_root)
    if target_dir == shared_root:
        return
    rel = target_dir.relative_to(shared_root)
    cur = shared_root
    for part in rel.parts:
        cur = cur / part
        if not cur.exists() and not cur.is_symlink():
            cur.mkdir(mode=0o777 if world_writable else 0o755)
            if world_writable:
                os.chmod(cur, 0o777)
            created_dirs.append(cur)


def _rollback_promoted_host_entries(created_files: list[Path], created_dirs: list[Path]) -> None:
    """Best-effort cleanup of newly created host entries when a promote aborts before commit."""
    for fpath in reversed(created_files):
        with suppress(OSError):
            fpath.unlink()
    for dpath in reversed(created_dirs):
        with suppress(OSError):
            dpath.rmdir()


def _promote_to_shared_dir(
    store: Store,
    publisher_session: str,
    head: int,
    candidate: Mapping[str, int],
    old_policy: PolicyEngine,
    new_policy: PolicyEngine,
) -> tuple[list[Path], list[Path]]:
    """Materialize newly promoted `[shared]` paths into `store.shared_dir` without overwriting live files.

    Returns `(created_files, created_dirs)` for rollback cleanup if the transaction aborts.
    """
    if not new_policy.shared_patterns:
        return [], []

    shared_root = store.shared_dir
    world_writable = shared_root.exists() and (os.stat(shared_root).st_mode & 0o002) != 0

    # Gather authoritative version rows for candidate promotion:
    # precedence: merged/selected `candidate` > publisher uncommitted `changes` > trunk snapshot at `head`.
    sources: dict[str, dict[str, Any]] = {}
    for snap in store.publication_snapshot(head):
        rel = str(snap["path"])
        if rel != "/":
            sources[rel] = snap

    pub_change_rows = store.db.execute(
        """
        SELECT c.path, v.id AS version_id, v.version, v.tier, v.mode, v.sha256, v.size, v.mtime_ns
        FROM changes c
        JOIN versions v ON v.id = c.version
        WHERE c.session = ? AND c.path != '/'
        """,
        (publisher_session,),
    ).fetchall()
    for r in pub_change_rows:
        sources[str(r["path"])] = dict(r)

    for rel, vid in candidate.items():
        if rel == "/":
            continue
        v_row = store.db.execute(
            "SELECT path, id AS version_id, version, tier, mode, sha256, size, mtime_ns FROM versions WHERE id=?",
            (int(vid),),
        ).fetchone()
        if v_row is not None:
            sources[rel] = dict(v_row)

    to_promote_dirs: list[str] = []
    to_promote_files: list[tuple[str, dict[str, Any]]] = []
    for rel in sorted(sources):
        row = sources[rel]
        mode = int(row["mode"])
        if mode == 0:
            continue
        if not (new_policy.is_shared(rel, mode=mode) and not old_policy.is_shared(rel, mode=mode)):
            continue
        if stat.S_ISDIR(mode):
            to_promote_dirs.append(rel)
        elif stat.S_ISREG(mode) or stat.S_ISLNK(mode):
            to_promote_files.append((rel, row))

    prefix_dirs = [
        prefix
        for prefix in new_policy.shared_dir_prefixes
        if not (shared_root / prefix).exists() and not (shared_root / prefix).is_symlink()
    ]

    if not to_promote_dirs and not to_promote_files and not prefix_dirs:
        return [], []

    created_files: list[Path] = []
    created_dirs: list[Path] = []
    try:
        for rel_dir in to_promote_dirs:
            dst_dir = store.shared_file_path(rel_dir)
            if not dst_dir.exists() and not dst_dir.is_symlink():
                _ensure_shared_dir_tree(shared_root, dst_dir, world_writable=world_writable, created_dirs=created_dirs)

        for rel, row in to_promote_files:
            dst_path = store.shared_file_path(rel)
            if dst_path.exists() or dst_path.is_symlink():
                continue
            _ensure_shared_dir_tree(
                shared_root,
                dst_path.parent,
                world_writable=world_writable,
                created_dirs=created_dirs,
            )
            orig_mode = int(row["mode"])
            tmp_path = dst_path.parent / f"{_SHARED_TMP_PREFIX}{uuid.uuid4().hex}"
            try:
                if stat.S_ISLNK(orig_mode):
                    target = os.fsdecode(store.read_version_range(row, 0, int(row["size"])))
                    os.symlink(target, tmp_path)
                else:
                    store.copy_version_to_file(row, tmp_path, writable=True)
                    final_mode = (
                        (stat.S_IMODE(orig_mode) | 0o666)
                        if world_writable
                        else (stat.S_IMODE(orig_mode) or 0o644)
                    )
                    os.chmod(tmp_path, final_mode)
                    mtime_ns = int(row.get("mtime_ns") or 0)
                    if mtime_ns > 0:
                        with suppress(OSError):
                            os.utime(tmp_path, ns=(mtime_ns, mtime_ns))
                os.replace(tmp_path, dst_path)
                created_files.append(dst_path)
            except BaseException:
                with suppress(OSError):
                    tmp_path.unlink()
                raise

        for prefix in prefix_dirs:
            dst_prefix = store.shared_file_path(prefix)
            if not dst_prefix.exists() and not dst_prefix.is_symlink():
                _ensure_shared_dir_tree(
                    shared_root,
                    dst_prefix,
                    world_writable=world_writable,
                    created_dirs=created_dirs,
                )
    except BaseException:
        _rollback_promoted_host_entries(created_files, created_dirs)
        raise

    return created_files, created_dirs


def _cleanup_promoted_isolated_refs_in_tx(
    store: Store,
    publisher_session: str,
    candidate: dict[str, int],
    new_policy: PolicyEngine,
) -> None:
    """Remove promoted `[shared]` drafts/nodes from active isolated state while preserving historical `versions`."""
    if not new_policy.shared_patterns:
        return

    # 1. Remove promoted `[shared]` paths from `candidate` so trunk `history` does not record stale isolated entries.
    cand_modes: dict[str, int] = {}
    for p, vid in candidate.items():
        row = store.db.execute("SELECT mode FROM versions WHERE id=?", (int(vid),)).fetchone()
        cand_modes[p] = int(row["mode"]) if row is not None else (stat.S_IFREG | 0o644)

    non_shared_cand = {
        p
        for p, mode in cand_modes.items()
        if p == "/"
        or not new_policy.is_shared(p, mode=(mode if mode else (stat.S_IFREG | 0o644)))
    }
    for p in list(candidate):
        if p in non_shared_cand:
            continue
        mode = cand_modes[p]
        if mode and stat.S_ISDIR(mode):
            prefix = p + "/"
            if any(other.startswith(prefix) for other in non_shared_cand):
                continue
        candidate.pop(p, None)

    # 2. Delete publisher's own `changes` and `pf_conflicts` for promoted `[shared]` paths.
    pub_changes = store.db.execute(
        """
        SELECT c.path, v.mode
        FROM changes c
        JOIN versions v ON v.id = c.version
        WHERE c.session = ? AND c.path != '/'
        """,
        (publisher_session,),
    ).fetchall()
    shared_change_paths = [
        str(r["path"])
        for r in pub_changes
        if new_policy.is_shared(
            str(r["path"]),
            mode=(int(r["mode"]) if int(r["mode"]) else (stat.S_IFREG | 0o644)),
        )
    ]
    for p in shared_change_paths:
        store.db.execute("DELETE FROM changes WHERE session=? AND path=?", (publisher_session, p))

    with suppress(sqlite3.OperationalError):
        pub_conflicts = store.db.execute(
            """
            SELECT pc.path, COALESCE(v.mode, 0) AS mode
            FROM pf_conflicts pc
            LEFT JOIN versions v ON v.id = COALESCE(pc.work, pc.peer)
            WHERE pc.session = ? AND pc.path != '/'
            """,
            (publisher_session,),
        ).fetchall()
        for r in pub_conflicts:
            rel = str(r["path"])
            eff_mode = int(r["mode"]) if int(r["mode"]) else (stat.S_IFREG | 0o644)
            if new_policy.is_shared(rel, mode=eff_mode):
                store.db.execute("DELETE FROM pf_conflicts WHERE session=? AND path=?", (publisher_session, rel))

    # 3. Detach active isolated `nodes` for promoted `[shared]` paths across active sessions
    #    (non-dirs first, then empty dirs deepest-first so negated non-shared children keep parent dirs).
    active_nodes = store.db.execute(
        """
        SELECT n.id, n.session, n.path, v.mode
        FROM nodes n
        JOIN sessions s ON s.id = n.session
        JOIN versions v ON v.id = n.version
        WHERE s.status = 'active' AND n.path IS NOT NULL AND n.path != '/'
        """
    ).fetchall()
    shared_dir_nodes: list[tuple[int, str, str]] = []
    for r in active_nodes:
        rel = str(r["path"])
        mode = int(r["mode"])
        eff_mode = mode if mode else (stat.S_IFREG | 0o644)
        if not new_policy.is_shared(rel, mode=eff_mode):
            continue
        if mode and stat.S_ISDIR(mode):
            shared_dir_nodes.append((int(r["id"]), str(r["session"]), rel))
        else:
            store.db.execute("UPDATE nodes SET path=NULL, parent=NULL WHERE id=?", (int(r["id"]),))

    for nid, sess_id, rel_dir in sorted(shared_dir_nodes, key=lambda item: (-item[2].count("/"), item[2])):
        has_child = store.db.execute(
            "SELECT 1 FROM nodes WHERE session=? AND parent=? LIMIT 1",
            (sess_id, rel_dir),
        ).fetchone()
        if has_child is None:
            store.db.execute("UPDATE nodes SET path=NULL, parent=NULL WHERE id=?", (nid,))


def _collect_demote_candidates(store: Store, new_policy: PolicyEngine) -> list[tuple[str, Path]]:
    """Scan `store.shared_dir` for regular files no longer matching `new_policy.is_shared(...)`."""
    shared_root = store.shared_dir
    if not shared_root.is_dir():
        return []
    demoted: list[tuple[str, Path]] = []
    for dirpath, _dirnames, filenames in os.walk(shared_root):
        dir_p = Path(dirpath)
        for fname in sorted(filenames):
            if fname.startswith(_SHARED_TMP_PREFIX):
                continue
            if fname.endswith(_DB_COMPANION_SUFFIXES):
                continue
            full_path = dir_p / fname
            if full_path.is_symlink() or not full_path.is_file():
                continue
            rel = normalize_relpath(full_path.relative_to(shared_root).as_posix())
            if rel == REPO_POLICY_RELPATH:
                continue
            if not new_policy.is_shared(rel, mode=stat.S_IFREG | 0o644):
                demoted.append((rel, full_path))
    demoted.sort(key=lambda item: item[0])
    return demoted


def _read_demoted_file_snapshot(host_file: Path, tmp_dir: Path) -> Path:
    """Return a consistent snapshot path for `host_file`, folding any SQLite WAL companion cleanly."""
    wal_path = host_file.parent / f"{host_file.name}-wal"
    if not wal_path.exists():
        return host_file
    try:
        with host_file.open("rb") as fh:
            header = fh.read(len(_SQLITE_HEADER_MAGIC))
    except OSError:
        return host_file
    if header != _SQLITE_HEADER_MAGIC:
        return host_file

    def _backup_sqlite(src_path: Path, dst_path: Path) -> bool:
        src_conn: sqlite3.Connection | None = None
        dst_conn: sqlite3.Connection | None = None
        try:
            src_conn = sqlite3.connect(str(src_path), timeout=5.0)
            dst_conn = sqlite3.connect(str(dst_path))
            src_conn.backup(dst_conn)
            dst_conn.execute("PRAGMA journal_mode=DELETE")
            dst_conn.commit()
            return True
        except sqlite3.Error:
            with suppress(OSError):
                dst_path.unlink()
            return False
        finally:
            if dst_conn is not None:
                with suppress(sqlite3.Error):
                    dst_conn.close()
            if src_conn is not None:
                with suppress(sqlite3.Error):
                    src_conn.close()

    dst = tmp_dir / f"demote-{uuid.uuid4().hex}.db"
    if _backup_sqlite(host_file, dst):
        return dst

    # Fallback: copy (main, -wal, -shm) into tmp_dir if host_file could not be opened directly.
    copy_dir = tmp_dir / f"src-{uuid.uuid4().hex}"
    copy_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        tmp_src = copy_dir / host_file.name
        shutil.copy2(host_file, tmp_src)
        for suffix in ("-wal", "-shm"):
            comp = host_file.parent / f"{host_file.name}{suffix}"
            if comp.is_file():
                shutil.copy2(comp, copy_dir / comp.name)
        dst2 = tmp_dir / f"demote-copy-{uuid.uuid4().hex}.db"
        if _backup_sqlite(tmp_src, dst2):
            return dst2
    except OSError:
        pass
    return host_file


def _ensure_demote_ancestors_in_tx(
    store: Store,
    publisher_session: str,
    pub_id: int,
    rel: str,
    created_pub_dirs: set[str],
    now_ns: int,
) -> None:
    """Ensure ancestor directories of a demoted file exist in trunk `history` and publisher `nodes`."""
    ancestors: list[str] = []
    anc = parent_path(rel)
    while anc and anc != "/":
        ancestors.append(anc)
        anc = parent_path(anc)
    for anc_path in reversed(ancestors):
        pub_row = store.db.execute(
            "SELECT h.version, v.mode FROM history h JOIN versions v ON v.id=h.version "
            "WHERE h.path=? ORDER BY h.publication DESC LIMIT 1",
            (anc_path,),
        ).fetchone()
        if pub_row is not None and stat.S_ISDIR(int(pub_row["mode"])):
            dir_vid = int(pub_row["version"])
        elif anc_path in created_pub_dirs:
            cur_row = store.db.execute(
                "SELECT version FROM history WHERE publication=? AND path=?",
                (pub_id, anc_path),
            ).fetchone()
            assert cur_row is not None
            dir_vid = int(cur_row["version"])
        else:
            prev_vid = int(pub_row["version"]) if pub_row is not None else None
            dir_vid = store.create_version(
                anc_path,
                Tier.SOURCE,
                stat.S_IFDIR | 0o755,
                now_ns,
                previous=prev_vid,
                author=publisher_session,
                is_trunk=True,
            )
            store.db.execute(
                "INSERT INTO history(publication, path, version, note) VALUES(?, ?, ?, NULL)",
                (pub_id, anc_path, dir_vid),
            )
            created_pub_dirs.add(anc_path)

        node_row = store.db.execute(
            "SELECT id, version FROM nodes WHERE session=? AND path=?",
            (publisher_session, anc_path),
        ).fetchone()
        if node_row is None:
            store.db.execute(
                "INSERT INTO nodes(session, path, parent, version) VALUES(?, ?, ?, ?)",
                (publisher_session, anc_path, parent_path(anc_path), dir_vid),
            )


def _ingest_demoted_files_in_tx(
    store: Store,
    publisher_session: str,
    pub_id: int,
    demote_items: Sequence[tuple[str, Path]],
    new_policy: PolicyEngine,
    already_published: set[str],
    published_entries: list[PublishedChangeEntry],
) -> list[Path]:
    """Ingest demoted regular files from `store.shared_dir` as new versions in `pub_id`."""
    if not demote_items:
        return []
    demoted_host_files: list[Path] = []
    created_pub_dirs: set[str] = set()
    now_ns = time.time_ns()

    with tempfile.TemporaryDirectory(prefix="pf-demote-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for rel, host_file in demote_items:
            if rel in already_published:
                demoted_host_files.append(host_file)
                continue
            st = os.lstat(host_file)
            orig_mode = stat.S_IFREG | stat.S_IMODE(st.st_mode)
            mtime_ns = st.st_mtime_ns
            snap_path = _read_demoted_file_snapshot(host_file, tmp_dir)
            decision = new_policy.classify_file(rel, snap_path, mode=orig_mode)
            if decision.tier == Tier.SCRATCH:
                demoted_host_files.append(host_file)
                continue

            _ensure_demote_ancestors_in_tx(store, publisher_session, pub_id, rel, created_pub_dirs, now_ns)

            prev_row = store.db.execute(
                "SELECT h.version, v.mode FROM history h JOIN versions v ON v.id=h.version "
                "WHERE h.path=? ORDER BY h.publication DESC LIMIT 1",
                (rel,),
            ).fetchone()
            prev_vid = int(prev_row["version"]) if prev_row is not None else None
            prev_mode = int(prev_row["mode"]) if prev_row is not None else 0

            if decision.tier == Tier.ARTIFACT:
                put = store.ingest_tier2_file(snap_path)
                new_vid = store.create_version(
                    rel,
                    Tier.ARTIFACT,
                    orig_mode,
                    mtime_ns,
                    sha256=put.sha256,
                    size=put.size,
                    previous=prev_vid,
                    author=publisher_session,
                    is_trunk=True,
                )
            else:
                raw_bytes = snap_path.read_bytes()
                new_vid = store.create_version(
                    rel,
                    Tier.SOURCE,
                    orig_mode,
                    mtime_ns,
                    data=raw_bytes,
                    previous=prev_vid,
                    author=publisher_session,
                    is_trunk=True,
                )

            v_cols = store.version_handle_cols("v")
            v_row = store.db.execute(
                f"SELECT v.id, v.version, {v_cols}, v.tier, v.mode FROM versions v WHERE v.id=?",
                (new_vid,),
            ).fetchone()
            assert v_row is not None
            disp_ver, _ = store.resolve_row_display_version(v_row)
            store.db.execute(
                "INSERT INTO history(publication, path, version, note) VALUES(?, ?, ?, NULL)",
                (pub_id, rel, new_vid),
            )
            changed_lines, sym_tokens = _ensure_trunk_semantics(store, rel, new_vid, prev_vid)

            existing_node = store.db.execute(
                "SELECT id FROM nodes WHERE session=? AND path=?",
                (publisher_session, rel),
            ).fetchone()
            if existing_node is not None:
                store.db.execute("UPDATE nodes SET version=? WHERE id=?", (new_vid, int(existing_node["id"])))
            else:
                store.db.execute(
                    "INSERT INTO nodes(session, path, parent, version) VALUES(?, ?, ?, ?)",
                    (publisher_session, rel, parent_path(rel), new_vid),
                )
            store.db.execute("DELETE FROM changes WHERE session=? AND path=?", (publisher_session, rel))

            action = "modify" if prev_mode != 0 else "add"
            published_entries.append(
                PublishedChangeEntry(
                    path=rel,
                    version_id=new_vid,
                    version=disp_ver,
                    tier=Tier(int(v_row["tier"])),
                    action=action,
                    note=None,
                    changed_lines=changed_lines,
                    symbols=sym_tokens,
                )
            )
            already_published.add(rel)
            demoted_host_files.append(host_file)

    return demoted_host_files


def _cleanup_demoted_host_files(
    store: Store,
    demoted_host_files: Sequence[Path],
    new_policy: PolicyEngine,
) -> None:
    """After commit, remove demoted files + DB companions (`-wal`/`-shm`/`-journal`) from `store.shared_dir`."""
    if not demoted_host_files:
        return
    shared_root = store.shared_dir
    keep_prefixes = set(new_policy.shared_dir_prefixes)
    candidate_dirs: set[Path] = set()
    for host_file in demoted_host_files:
        with suppress(OSError):
            host_file.unlink()
        for suffix in _DB_COMPANION_SUFFIXES:
            comp = host_file.parent / f"{host_file.name}{suffix}"
            with suppress(OSError):
                comp.unlink()
        cur = host_file.parent
        while cur != shared_root and cur.is_relative_to(shared_root):
            candidate_dirs.add(cur)
            cur = cur.parent

    for dpath in sorted(candidate_dirs, key=lambda p: -len(p.parts)):
        try:
            rel_dir = normalize_relpath(dpath.relative_to(shared_root).as_posix())
        except ValueError:
            continue
        if rel_dir in keep_prefixes or new_policy.is_shared(rel_dir, is_dir=True):
            continue
        with suppress(OSError):
            dpath.rmdir()


def publish(
    store: Store,
    session: str,
    reason: str,
    paths: Sequence[str] = (),
    *,
    notes: Mapping[str, str] | None = None,
    ours: bool = False,
    resolved: Iterable[str] = (),
    cwd: str = ".",
    boundary: Any = None,
    run_gc: bool = True,
    on_policy_published: Callable[[], None] | None = None,
) -> PublishResult:
    """Atomically publish all session drafts (or specified file group) to trunk with 3-way merge."""
    sid = validate_identifier(session, field_name="session")
    store.session(sid)
    clean_reason = reason.strip()
    if not clean_reason:
        raise ValueError("a non-empty publish note (-m) is required")

    freeze_boundary_if_possible(boundary)
    req_paths = sorted({normalize_workspace_path(p, cwd=cwd) for p in paths})
    notes_map = {normalize_workspace_path(k, cwd=cwd): v.strip() for k, v in (notes or {}).items() if v.strip()}
    resolved_keys = sorted({normalize_workspace_path(p, cwd=cwd) for p in resolved})

    while True:
        with store.read_transaction():
            info = store.session(sid)
            old_basis = int(info["basis"])
            head = _public_head(store)
            drafts, conflicts_before = _private_state(store, sid)
            selected = _select_paths(store, sid, head, req_paths, drafts, conflicts_before)
            extra_notes = set(notes_map) - selected
            if extra_notes:
                raise ValueError(f"--note references unchanged/unselected path(s): {', '.join(sorted(extra_notes))}")
            precomputed = precompute_merges(store, sid, head, selected)

        promoted_created_files: list[Path] = []
        promoted_created_dirs: list[Path] = []
        demoted_host_files: list[Path] = []
        pf_toml_published = False
        new_policy: PolicyEngine | None = None

        try:
            with store.transaction():
                if (
                    _public_head(store) != head
                    or int(store.session(sid)["basis"]) != old_basis
                    or _private_state(store, sid) != (drafts, conflicts_before)
                ):
                    continue

                raw_summary: dict[str, Any] = {}
                candidate, conflicts = reconcile(
                    store,
                    sid,
                    head,
                    selected,
                    pull=True,
                    resolved=resolved_keys,
                    ours_override=ours,
                    merged_text=precomputed,
                    publish=True,
                    summary=raw_summary,
                )
                if conflicts:
                    pulled, merged = _summarize_reconcile(store, old_basis, head, raw_summary)
                    _record_conflict_event_in_tx(
                        store,
                        session_id=sid,
                        op="publish",
                        from_basis=old_basis,
                        head_pub=head,
                        conflicts=conflicts,
                    )
                    return PublishResult(
                        state="conflict",
                        session_id=sid,
                        reason=clean_reason,
                        from_basis=old_basis,
                        head=head,
                        publication=None,
                        changes=(),
                        pulled=pulled,
                        merged=merged,
                        conflicts=tuple(conflicts),
                    )

                if not candidate:
                    pulled, merged = _summarize_reconcile(store, old_basis, head, raw_summary)
                    return PublishResult(
                        state="no_changes",
                        session_id=sid,
                        reason=clean_reason,
                        from_basis=old_basis,
                        head=head,
                        publication=None,
                        changes=(),
                        pulled=pulled,
                        merged=merged,
                        conflicts=(),
                    )

                pf_toml_published = REPO_POLICY_RELPATH in candidate
                demote_items: list[tuple[str, Path]] = []
                if pf_toml_published:
                    old_policy = store.resolve_policy(session=None)
                    new_policy = _resolve_trunk_policy_from_version(
                        store,
                        old_policy,
                        candidate[REPO_POLICY_RELPATH],
                    )
                    # 1. Option A Peer Draft Safety Gate (atomic abort before touching shared_dir or trunk).
                    _check_peer_shared_promotion_gate(store, sid, old_policy, new_policy)
                    # 2. Promote newly shared paths into `store.shared_dir` (smooth compat for publisher drafts).
                    promoted_created_files, promoted_created_dirs = _promote_to_shared_dir(
                        store,
                        sid,
                        head,
                        candidate,
                        old_policy,
                        new_policy,
                    )
                    # 3. Clean up promoted isolated drafts/nodes inside the same SQLite transaction.
                    _cleanup_promoted_isolated_refs_in_tx(store, sid, candidate, new_policy)
                    # 4. Collect any existing files in `store.shared_dir` demoted by `new_policy`.
                    demote_items = _collect_demote_candidates(store, new_policy)

                now_iso = _utc_now_iso()
                pub_cur = store.db.execute(
                    "INSERT INTO publications(session, reason, parent_pub, origin, created_at) VALUES(?, ?, ?, NULL, ?)",
                    (sid, clean_reason, head, now_iso),
                )
                assert pub_cur.lastrowid is not None
                pub_id = int(pub_cur.lastrowid)

                published_entries: list[PublishedChangeEntry] = []
                already_published: set[str] = set()
                for path in sorted(candidate):
                    vid = candidate[path]
                    prev_row = store.db.execute(
                        "SELECT h.version, v.mode FROM history h JOIN versions v ON v.id=h.version "
                        "WHERE h.path=? ORDER BY h.publication DESC LIMIT 1",
                        (path,),
                    ).fetchone()
                    prev_vid = int(prev_row["version"]) if prev_row is not None else None
                    prev_mode = int(prev_row["mode"]) if prev_row is not None else 0

                    v_row = store.db.execute(
                        "SELECT id, version, tier, mode FROM versions WHERE id=?",
                        (vid,),
                    ).fetchone()
                    assert v_row is not None
                    cur_mode = int(v_row["mode"])
                    action = "delete" if cur_mode == 0 else ("modify" if prev_mode != 0 else "add")

                    # Check explicit --note first, else carry over any session file_note on this version.
                    file_note = notes_map.get(path)
                    if file_note is None:
                        fn_row = store.db.execute(
                            "SELECT note FROM file_notes WHERE version=? AND session=?",
                            (vid, sid),
                        ).fetchone()
                        if fn_row is not None and fn_row["note"]:
                            file_note = str(fn_row["note"])
                    else:
                        store.set_file_note(vid, sid, file_note)

                    trunk_ver = store.assign_trunk_version_in_tx(path, vid)
                    store.db.execute(
                        "INSERT INTO history(publication, path, version, note) VALUES(?, ?, ?, ?)",
                        (pub_id, path, vid, file_note),
                    )
                    already_published.add(path)
                    changed_lines, sym_tokens = _ensure_trunk_semantics(store, path, vid, prev_vid)

                    store.db.execute(
                        "DELETE FROM changes WHERE session=? AND path=? AND version=?",
                        (sid, path, vid),
                    )
                    store.db.execute(
                        "UPDATE changes SET base=?, draft_cycle_id=CAST(version AS TEXT) || ':pub' || ? WHERE session=? AND path=?",
                        (vid, str(pub_id), sid, path),
                    )
                    if path != "/" and not (stat.S_ISDIR(cur_mode) and prev_mode != 0):
                        published_entries.append(
                            PublishedChangeEntry(
                                path=path,
                                version_id=vid,
                                version=trunk_ver,
                                tier=Tier(int(v_row["tier"])),
                                action=action,
                                note=file_note,
                                changed_lines=changed_lines,
                                symbols=sym_tokens,
                            )
                        )

                if pf_toml_published and new_policy is not None and demote_items:
                    demoted_host_files = _ingest_demoted_files_in_tx(
                        store,
                        sid,
                        pub_id,
                        demote_items,
                        new_policy,
                        already_published,
                        published_entries,
                    )

                pulled, merged = _summarize_reconcile(
                    store,
                    old_basis,
                    head,
                    raw_summary,
                    refresh_merged_handles=True,
                )
                store.db.execute("UPDATE sessions SET basis=? WHERE id=?", (pub_id, sid))

            # Post-commit: remove demoted files (+ WAL/SHM/journal companions) from `store.shared_dir`.
            if demoted_host_files and new_policy is not None:
                _cleanup_demoted_host_files(store, demoted_host_files, new_policy)

            if run_gc:
                store.gc_cas()

            # Lock-free broadcast AFTER SQLite transaction commits and releases DB locks.
            if pf_toml_published and callable(on_policy_published):
                try:
                    on_policy_published()
                except OSError:
                    logger.warning("on_policy_published callback failed after commit", exc_info=True)

            return PublishResult(
                state="published",
                session_id=sid,
                reason=clean_reason,
                from_basis=old_basis,
                head=pub_id,
                publication=pub_id,
                changes=tuple(published_entries),
                pulled=pulled,
                merged=merged,
                conflicts=(),
            )
        except MergeInputsChanged:
            _rollback_promoted_host_entries(promoted_created_files, promoted_created_dirs)
            continue
        except BaseException:
            _rollback_promoted_host_entries(promoted_created_files, promoted_created_dirs)
            raise
