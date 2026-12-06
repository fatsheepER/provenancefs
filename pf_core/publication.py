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
import posixpath
import sqlite3
import stat
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from .contracts import Tier, normalize_relpath, validate_identifier
from .reconcile import (
    MergeInputsChanged,
    VersionSnapshot,
    _includes,
    precompute_merges,
    reconcile,
    short_session_label,
)
from .store import Store, _utc_now_iso, parent_path, path_key


def normalize_workspace_path(raw_path: str, *, cwd: str = ".") -> str:
    """Resolve a user/CLI path against workspace-relative `cwd` into canonical store key."""
    text = raw_path.strip()
    if not text:
        raise ValueError("path must be non-empty")
    if text.startswith("/"):
        return path_key(text)
    clean_cwd = (cwd or ".").strip()
    combined = text if clean_cwd in ("", ".") else posixpath.join(clean_cwd.lstrip("/"), text)
    return normalize_relpath(combined)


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
            send_control_request(sock_path, {"op": "freeze"}, timeout=10.0)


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
        return f"{self.path}@v{self.version}"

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
        merged.append(
            {
                "path": path,
                "base": base_v.handle,
                "draft": draft_v.handle,
                "public": peer_v.handle,
                "merged": merged_v.handle,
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
                pulled, merged = _summarize_reconcile(store, old_basis, head, raw_summary)

                if conflicts:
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

                now_iso = _utc_now_iso()
                pub_cur = store.db.execute(
                    "INSERT INTO publications(session, reason, parent_pub, origin, created_at) VALUES(?, ?, ?, NULL, ?)",
                    (sid, clean_reason, head, now_iso),
                )
                assert pub_cur.lastrowid is not None
                pub_id = int(pub_cur.lastrowid)

                published_entries: list[PublishedChangeEntry] = []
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

                    store.db.execute(
                        "INSERT INTO history(publication, path, version, note) VALUES(?, ?, ?, ?)",
                        (pub_id, path, vid, file_note),
                    )
                    changed_lines, sym_tokens = _ensure_trunk_semantics(store, path, vid, prev_vid)

                    store.db.execute(
                        "DELETE FROM changes WHERE session=? AND path=? AND version=?",
                        (sid, path, vid),
                    )
                    store.db.execute(
                        "UPDATE changes SET base=? WHERE session=? AND path=?",
                        (vid, sid, path),
                    )
                    if path != "/" and not (stat.S_ISDIR(cur_mode) and prev_mode != 0):
                        published_entries.append(
                            PublishedChangeEntry(
                                path=path,
                                version_id=vid,
                                version=int(v_row["version"]),
                                tier=Tier(int(v_row["tier"])),
                                action=action,
                                note=file_note,
                                changed_lines=changed_lines,
                                symbols=sym_tokens,
                            )
                        )

                store.db.execute("UPDATE sessions SET basis=? WHERE id=?", (pub_id, sid))

            if run_gc:
                store.gc_cas()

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
            continue
