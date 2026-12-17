"""Dead-end branch recording (`pf discard`) and query primitives (`pf_dead_ends`) for ProvenanceFS v2.

Responsibilities:
- Revert specified session draft paths (or all session drafts) cleanly back to
  session baseline without losing history.
- Persist structured dead-end records in SQLite `pf_dead_ends` matching
  `pf_core.contracts.DeadEndRecord` and `STORE_REQUIRED_TABLES["pf_dead_ends"]`:
  `(dead_end_id, session_id, base_pub, target_paths, touched_symbols,
    last_failed_act_id, last_exit_code, diff_blob_sha256, note, created_at)`.
- Store the unified diff blob in Tier 1 SQLite chunks so `pf show dN` always
  retrieves the full discarded diff together with the linked failed command's
  exit code and captured output.
- Compute trunk-advance auto-silencing (`> DEAD_END_AUTOSILENCE_TRUNK_ADVANCES`,
  i.e. > 2 successful `pf publish` advances on the target file).
"""

from __future__ import annotations

import difflib
import json
import os
import re
import sqlite3
import stat
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from .contracts import (
    DEAD_END_AUTOSILENCE_TRUNK_ADVANCES,
    DeadEndRecord,
    Tier,
    validate_identifier,
)
from .publication import freeze_boundary_if_possible, normalize_workspace_path
from .reconcile import _includes, short_session_label
from .store import Store, _utc_now_iso, parent_path

_DEAD_END_NUM_RE = re.compile(r"^d([1-9][0-9]*)$")
MAX_DEAD_END_DIFF_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class DiscardResult:
    """Result returned by `discard()`."""

    discarded: bool
    session_id: str
    record: DeadEndRecord | None = None
    reverted_paths: tuple[str, ...] = ()
    removed_paths: tuple[str, ...] = ()
    diff_line_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "discarded": self.discarded,
            "session_id": self.session_id,
            "dead_end_id": self.record.dead_end_id if self.record is not None else None,
            "base_pub": self.record.base_pub if self.record is not None else None,
            "target_paths": list(self.record.target_paths) if self.record is not None else [],
            "touched_symbols": list(self.record.touched_symbols) if self.record is not None else [],
            "last_failed_act_id": self.record.last_failed_act_id if self.record is not None else None,
            "last_exit_code": self.record.last_exit_code if self.record is not None else None,
            "diff_blob_sha256": self.record.diff_blob_sha256 if self.record is not None else None,
            "note": self.record.note if self.record is not None else "",
            "eligible_for_passive_notice": self.record.eligible_for_passive_notice if self.record is not None else False,
            "created_at": self.record.created_at if self.record is not None else None,
            "reverted_paths": list(self.reverted_paths),
            "removed_paths": list(self.removed_paths),
            "diff_line_count": self.diff_line_count,
        }


@dataclass(frozen=True, slots=True)
class DeadEndSummary:
    """Compact query summary of a recorded dead end."""

    record: DeadEndRecord
    author_label: str
    trunk_advances: int
    auto_silenced: bool
    failed_cmd: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dead_end_id": self.record.dead_end_id,
            "session_id": self.record.session_id,
            "author_label": self.author_label,
            "base_pub": self.record.base_pub,
            "target_paths": list(self.record.target_paths),
            "touched_symbols": list(self.record.touched_symbols),
            "last_failed_act_id": self.record.last_failed_act_id,
            "last_exit_code": self.record.last_exit_code,
            "failed_cmd": self.failed_cmd,
            "diff_blob_sha256": self.record.diff_blob_sha256,
            "note": self.record.note,
            "eligible_for_passive_notice": self.record.eligible_for_passive_notice,
            "trunk_advances": self.trunk_advances,
            "auto_silenced": self.auto_silenced,
            "created_at": self.record.created_at,
        }


@dataclass(frozen=True, slots=True)
class DeadEndDetail:
    """Full inspection payload for `pf show dN` (diff + failed command output)."""

    record: DeadEndRecord
    author_label: str
    diff_text: str
    failed_activity: dict[str, Any] | None
    failed_stdout: str
    failed_stderr: str
    trunk_advances_by_path: dict[str, int]
    auto_silenced: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "dead_end_id": self.record.dead_end_id,
            "session_id": self.record.session_id,
            "author_label": self.author_label,
            "base_pub": self.record.base_pub,
            "target_paths": list(self.record.target_paths),
            "touched_symbols": list(self.record.touched_symbols),
            "last_failed_act_id": self.record.last_failed_act_id,
            "last_exit_code": self.record.last_exit_code,
            "diff_blob_sha256": self.record.diff_blob_sha256,
            "note": self.record.note,
            "eligible_for_passive_notice": self.record.eligible_for_passive_notice,
            "created_at": self.record.created_at,
            "diff": self.diff_text,
            "failed_activity": self.failed_activity,
            "failed_stdout": self.failed_stdout,
            "failed_stderr": self.failed_stderr,
            "trunk_advances_by_path": dict(self.trunk_advances_by_path),
            "auto_silenced": self.auto_silenced,
        }


def _row_to_record(row: sqlite3.Row) -> DeadEndRecord:
    raw_paths = json.loads(row["target_paths"]) if row["target_paths"] else []
    raw_syms = json.loads(row["touched_symbols"]) if row["touched_symbols"] else []
    return DeadEndRecord(
        dead_end_id=str(row["dead_end_id"]),
        session_id=str(row["session_id"]),
        base_pub=int(row["base_pub"]),
        target_paths=tuple(str(p) for p in raw_paths),
        touched_symbols=tuple(str(s) for s in raw_syms),
        last_failed_act_id=str(row["last_failed_act_id"]) if row["last_failed_act_id"] else None,
        last_exit_code=int(row["last_exit_code"]) if row["last_exit_code"] is not None else None,
        diff_blob_sha256=str(row["diff_blob_sha256"]) if row["diff_blob_sha256"] else None,
        note=str(row["note"] or ""),
        created_at=str(row["created_at"]),
    )


def trunk_advances_since(store: Store, path: str, base_pub: int) -> int:
    """Count successful trunk `pf publish` versions of `path` strictly after `base_pub`."""
    row = store.db.execute(
        "SELECT COUNT(DISTINCT publication) FROM history WHERE path = ? AND publication > ?",
        (path, int(base_pub)),
    ).fetchone()
    return int(row[0]) if row is not None and row[0] is not None else 0


def is_dead_end_silenced_for_path(store: Store, record: DeadEndRecord, path: str | None = None) -> bool:
    """Return True if the dead-end signpost has been auto-silenced (> 2 trunk advances)."""
    if path is not None and path in record.target_paths:
        return trunk_advances_since(store, path, record.base_pub) > DEAD_END_AUTOSILENCE_TRUNK_ADVANCES
    if not record.target_paths:
        return False
    return all(
        trunk_advances_since(store, p, record.base_pub) > DEAD_END_AUTOSILENCE_TRUNK_ADVANCES
        for p in record.target_paths
    )


def _allocate_dead_end_id_in_tx(store: Store) -> str:
    rows = store.db.execute("SELECT dead_end_id FROM pf_dead_ends WHERE dead_end_id LIKE 'd%'").fetchall()
    max_num = 0
    for r in rows:
        m = _DEAD_END_NUM_RE.match(str(r[0]))
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"d{max_num + 1}"


def _read_regular_bytes(store: Store, row: sqlite3.Row | None) -> bytes | None:
    if row is None:
        return None
    mode = int(row["mode"])
    if not mode or not stat.S_ISREG(mode):
        return None
    if int(row["size"]) == 0 or row["sha256"] is None:
        return b""
    try:
        return store.read_version_range(row, 0, int(row["size"]))
    except (FileNotFoundError, ValueError, OSError):
        return None


def _build_path_diff_and_symbols(
    store: Store,
    path: str,
    base_row: sqlite3.Row | None,
    draft_row: sqlite3.Row | None,
) -> tuple[str, tuple[str, ...]]:
    """Build unified diff snippet and touched symbol names for one discarded path."""
    base_mode = int(base_row["mode"]) if base_row is not None else 0
    draft_mode = int(draft_row["mode"]) if draft_row is not None else 0
    base_handle = store.format_row_handle(base_row, path=path) if base_row is not None and base_mode else "/dev/null"
    draft_handle = store.format_row_handle(draft_row, path=path) if draft_row is not None and draft_mode else "/dev/null"

    if (base_mode and stat.S_ISDIR(base_mode)) or (draft_mode and stat.S_ISDIR(draft_mode)):
        return "", ()

    is_tier2 = (
        (base_row is not None and int(base_row["tier"]) == int(Tier.ARTIFACT))
        or (draft_row is not None and int(draft_row["tier"]) == int(Tier.ARTIFACT))
    )
    if is_tier2:
        b_sha = str(base_row["sha256"])[:7] if base_row is not None and base_row["sha256"] else "absent"
        d_sha = str(draft_row["sha256"])[:7] if draft_row is not None and draft_row["sha256"] else "absent"
        b_sz = int(base_row["size"]) if base_row is not None else 0
        d_sz = int(draft_row["size"]) if draft_row is not None else 0
        snippet = (
            f"--- {base_handle} [tier2, {b_sz} bytes, sha256={b_sha}]\n"
            f"+++ {draft_handle} [tier2, {d_sz} bytes, sha256={d_sha}]\n"
            "Binary Tier 2 artifact draft discarded.\n"
        )
        return snippet, ()

    base_bytes = _read_regular_bytes(store, base_row)
    draft_bytes = _read_regular_bytes(store, draft_row)

    # Extract touched symbols via optional semantics plugin.
    delta = store.plugins.extract_semantics_bytes(path, base_bytes, draft_bytes)
    touched = delta.touched_symbols

    def _to_lines(raw: bytes | None) -> list[str] | None:
        if raw is None:
            return []
        if b"\x00" in raw:
            return None
        try:
            return raw.decode("utf-8").splitlines(keepends=True)
        except UnicodeDecodeError:
            return None

    old_lines = _to_lines(base_bytes)
    new_lines = _to_lines(draft_bytes)
    if old_lines is None or new_lines is None:
        return f"--- {base_handle}\n+++ {draft_handle}\nBinary file draft discarded.\n", ()

    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=base_handle,
            tofile=draft_handle,
            lineterm="\n",
        )
    )
    if not diff_lines:
        return "", touched
    normalized = [ln if ln.endswith("\n") else (ln + "\n\\ No newline at end of file\n") for ln in diff_lines]
    return "".join(normalized), touched


def _find_last_failed_activity(store: Store, session: str, target_paths: Sequence[str]) -> tuple[str | None, int | None]:
    """Find the latest failed (`exit_code != 0`) activity in `session` overlapping `target_paths`."""
    if not target_paths:
        return None, None
    placeholders = ",".join("?" for _ in target_paths)
    row = store.db.execute(
        f"""
        SELECT a.act_id, a.exit_code
        FROM activities a
        WHERE a.session_id = ?
          AND a.ended_ns IS NOT NULL
          AND a.exit_code IS NOT NULL
          AND a.exit_code != 0
          AND (
              EXISTS (SELECT 1 FROM pf_activity_reads r WHERE r.act_id = a.act_id AND r.path IN ({placeholders}))
              OR EXISTS (SELECT 1 FROM pf_activity_writes w WHERE w.act_id = a.act_id AND w.path IN ({placeholders}))
          )
        ORDER BY a.ended_ns DESC, a.rowid DESC
        LIMIT 1
        """,
        (session, *target_paths, *target_paths),
    ).fetchone()
    if row is not None:
        return str(row["act_id"]), int(row["exit_code"])
    return None, None


def _restore_ancestors_in_tx(store: Store, session: str, basis: int, path: str) -> None:
    ancestors: list[str] = []
    anc = parent_path(path)
    while anc and anc != "/":
        ancestors.append(anc)
        anc = parent_path(anc)
    for anc_path in reversed(ancestors):
        existing = store.db.execute(
            "SELECT v.mode FROM nodes n JOIN versions v ON v.id=n.version WHERE n.session=? AND n.path=?",
            (session, anc_path),
        ).fetchone()
        if existing is not None:
            if stat.S_ISDIR(int(existing["mode"])):
                continue
            store.db.execute(
                "UPDATE nodes SET path=NULL, parent=NULL WHERE session=? AND path=?",
                (session, anc_path),
            )
        base_dir = store.db.execute(
            "SELECT v.id, v.mode FROM history h JOIN versions v ON v.id=h.version "
            "WHERE h.path=? AND h.publication<=? ORDER BY h.publication DESC LIMIT 1",
            (anc_path, int(basis)),
        ).fetchone()
        if base_dir is not None and stat.S_ISDIR(int(base_dir["mode"])):
            dir_vid = int(base_dir["id"])
        else:
            dir_vid = store.create_version(
                anc_path,
                Tier.SOURCE,
                stat.S_IFDIR | 0o755,
                time.time_ns(),
                author=session,
            )
        store.db.execute(
            "INSERT INTO nodes(session, path, parent, version) VALUES(?, ?, ?, ?)",
            (session, anc_path, parent_path(anc_path), dir_vid),
        )


def discard(
    store: Store,
    session: str,
    paths: Sequence[str] = (),
    *,
    note: str = "",
    cwd: str = ".",
    boundary: Any = None,
    run_gc: bool = True,
) -> DiscardResult:
    """Revert specified draft paths (or all session drafts) to baseline and persist in `pf_dead_ends`."""
    sid = validate_identifier(session, field_name="session")
    store.session(sid)
    freeze_boundary_if_possible(boundary)
    req_paths = sorted({normalize_workspace_path(p, cwd=cwd) for p in paths})
    clean_note = note.strip()

    with store.transaction():
        info = store.session(sid)
        basis = int(info["basis"])
        policy = store.resolve_policy(sid)

        draft_rows = {
            str(r["path"]): r
            for r in store.db.execute(
                """
                SELECT c.path, c.version, c.base, v.mode
                FROM changes c
                JOIN versions v ON v.id = c.version
                WHERE c.session = ?
                """,
                (sid,),
            )
            if str(r["path"]) != "/"
            and not policy.is_shared(
                str(r["path"]),
                mode=(int(r["mode"]) if int(r["mode"]) else (stat.S_IFREG | 0o644)),
            )
        }
        try:
            conflict_paths = {
                str(r["path"])
                for r in store.db.execute("SELECT path FROM pf_conflicts WHERE session=?", (sid,))
                if str(r["path"]) != "/" and not policy.is_shared(str(r["path"]))
            }
        except sqlite3.OperationalError:
            conflict_paths = set()

        all_dirty = set(draft_rows) | conflict_paths
        if not req_paths:
            selected = sorted(all_dirty)
        else:
            selected_set: set[str] = set()
            for target in req_paths:
                matched = {p for p in all_dirty if _includes(p, target)}
                if not matched:
                    exists = store.db.execute(
                        "SELECT 1 FROM nodes WHERE session=? AND path=? UNION SELECT 1 FROM history WHERE path=? LIMIT 1",
                        (sid, target, target),
                    ).fetchone()
                    if exists is None:
                        raise ValueError(f"unknown path in session: {target!r}")
                selected_set.update(matched)
            selected = sorted(selected_set)

        if not selected:
            return DiscardResult(discarded=False, session_id=sid)

        diff_blocks: list[str] = []
        touched_symbols: list[str] = []
        seen_symbols: set[str] = set()
        target_file_paths: list[str] = []
        reverted_paths: list[str] = []
        removed_paths: list[str] = []

        # Collect diff & symbols before mutating `nodes`.
        base_map: dict[str, sqlite3.Row | None] = {}
        draft_map: dict[str, sqlite3.Row | None] = {}
        for path in selected:
            ch = draft_rows.get(path)
            if ch is not None:
                draft_vid = int(ch["version"])
                base_vid = int(ch["base"]) if ch["base"] is not None else None
            else:
                cur_row = store.db.execute(
                    "SELECT version FROM nodes WHERE session=? AND path=?",
                    (sid, path),
                ).fetchone()
                draft_vid = int(cur_row["version"]) if cur_row is not None else None
                pub_row = store.db.execute(
                    "SELECT version FROM history WHERE path=? AND publication<=? ORDER BY publication DESC LIMIT 1",
                    (path, basis),
                ).fetchone()
                base_vid = int(pub_row["version"]) if pub_row is not None else None

            base_row = (
                store.db.execute("SELECT * FROM versions WHERE id=?", (base_vid,)).fetchone()
                if base_vid is not None
                else None
            )
            draft_row = (
                store.db.execute("SELECT * FROM versions WHERE id=?", (draft_vid,)).fetchone()
                if draft_vid is not None
                else None
            )
            base_map[path] = base_row
            draft_map[path] = draft_row

            is_dir_only = (
                (base_row is None or not int(base_row["mode"]) or stat.S_ISDIR(int(base_row["mode"])))
                and (draft_row is None or not int(draft_row["mode"]) or stat.S_ISDIR(int(draft_row["mode"])))
            )
            if not is_dir_only:
                target_file_paths.append(path)

            block, syms = _build_path_diff_and_symbols(store, path, base_row, draft_row)
            if block:
                diff_blocks.append(block)
            for s in syms:
                if s not in seen_symbols:
                    seen_symbols.add(s)
                    touched_symbols.append(s)

        final_targets = tuple(target_file_paths if target_file_paths else selected)
        diff_text = "".join(diff_blocks)
        diff_raw = diff_text.encode("utf-8")
        if len(diff_raw) > MAX_DEAD_END_DIFF_BYTES:
            trunc_notice = (
                f"\n... [diff truncated at {MAX_DEAD_END_DIFF_BYTES} bytes; "
                f"{len(selected)} discarded path(s)]\n"
            )
            keep_bytes = max(0, MAX_DEAD_END_DIFF_BYTES - len(trunc_notice.encode("utf-8")))
            diff_text = diff_raw[:keep_bytes].decode("utf-8", errors="ignore") + trunc_notice
            diff_raw = diff_text.encode("utf-8")
        diff_sha = store.ingest_tier1(diff_raw)[0] if diff_raw else None
        last_failed_act_id, last_exit_code = _find_last_failed_activity(store, sid, final_targets)

        dead_end_id = _allocate_dead_end_id_in_tx(store)
        created_at = _utc_now_iso()
        record = DeadEndRecord(
            dead_end_id=dead_end_id,
            session_id=sid,
            base_pub=basis,
            target_paths=final_targets,
            touched_symbols=tuple(touched_symbols),
            last_failed_act_id=last_failed_act_id,
            last_exit_code=last_exit_code,
            diff_blob_sha256=diff_sha,
            note=clean_note,
            created_at=created_at,
        )

        store.db.execute(
            """
            INSERT INTO pf_dead_ends(
                dead_end_id, session_id, base_pub, target_paths, touched_symbols,
                last_failed_act_id, last_exit_code, diff_blob_sha256, note, created_at
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.dead_end_id,
                record.session_id,
                record.base_pub,
                json.dumps(list(record.target_paths), separators=(",", ":"), ensure_ascii=False),
                json.dumps(list(record.touched_symbols), separators=(",", ":"), ensure_ascii=False),
                record.last_failed_act_id,
                record.last_exit_code,
                record.diff_blob_sha256,
                record.note,
                record.created_at,
            ),
        )

        now_ns = time.time_ns()
        pid = os.getpid()

        # Revert existing/deleted baseline entries first (shallowest path first so dirs exist before children).
        for path in sorted(selected, key=lambda p: (p.count("/"), p)):
            base_row = base_map[path]
            if base_row is None or int(base_row["mode"]) == 0:
                continue
            _restore_ancestors_in_tx(store, sid, basis, path)
            cur = store.db.execute(
                "SELECT n.id, v.mode FROM nodes n JOIN versions v ON v.id=n.version WHERE n.session=? AND n.path=?",
                (sid, path),
            ).fetchone()
            base_vid = int(base_row["id"])
            base_mode = int(base_row["mode"])
            if cur is not None and stat.S_IFMT(int(cur["mode"])) == stat.S_IFMT(base_mode):
                store.db.execute(
                    "UPDATE nodes SET version=? WHERE session=? AND path=?",
                    (base_vid, sid, path),
                )
            else:
                if cur is not None:
                    store.db.execute(
                        "UPDATE nodes SET path=NULL, parent=NULL WHERE session=? AND path=?",
                        (sid, path),
                    )
                store.db.execute(
                    "INSERT INTO nodes(session, path, parent, version) VALUES(?, ?, ?, ?)",
                    (sid, path, parent_path(path), base_vid),
                )
            store.db.execute(
                "INSERT INTO events(session, op, path, version, basis, pid, ts_ns) VALUES(?, 'discard', ?, ?, ?, ?, ?)",
                (sid, path, base_vid, basis, pid, now_ns),
            )
            reverted_paths.append(path)

        # Remove newly added entries deepest-first so children detach before parent dirs.
        for path in sorted(selected, key=lambda p: (-p.count("/"), p)):
            base_row = base_map[path]
            if base_row is not None and int(base_row["mode"]) != 0:
                continue
            draft_row = draft_map[path]
            cur = store.db.execute(
                "SELECT id FROM nodes WHERE session=? AND path=?",
                (sid, path),
            ).fetchone()
            if cur is not None:
                store.db.execute(
                    "UPDATE nodes SET path=NULL, parent=NULL WHERE session=? AND path=?",
                    (sid, path),
                )
            store.db.execute(
                "INSERT INTO events(session, op, path, version, basis, pid, ts_ns) VALUES(?, 'discard', ?, ?, ?, ?, ?)",
                (sid, path, int(draft_row["id"]) if draft_row is not None else None, basis, pid, now_ns),
            )
            removed_paths.append(path)

        placeholders = ",".join("?" for _ in selected)
        store.db.execute(
            f"DELETE FROM changes WHERE session=? AND path IN ({placeholders})",
            (sid, *selected),
        )
        with suppress(sqlite3.OperationalError):
            store.db.execute(
                f"DELETE FROM pf_conflicts WHERE session=? AND path IN ({placeholders})",
                (sid, *selected),
            )

    if run_gc:
        store.gc_cas()

    return DiscardResult(
        discarded=True,
        session_id=sid,
        record=record,
        reverted_paths=tuple(sorted(reverted_paths)),
        removed_paths=tuple(sorted(removed_paths)),
        diff_line_count=len(diff_text.splitlines()),
    )


def get_dead_end(store: Store, dead_end_id: str) -> DeadEndDetail:
    """Load full details of `dead_end_id` (`pf show dN`) including full diff & failed command output."""
    if not _DEAD_END_NUM_RE.match(dead_end_id):
        raise ValueError(f"invalid dead-end handle: {dead_end_id!r} (expected d1, d2, ...)")
    with store.read_transaction():
        row = store.db.execute(
            """
            SELECT d.*, s.worker_id
            FROM pf_dead_ends d
            LEFT JOIN sessions s ON s.id = d.session_id
            WHERE d.dead_end_id = ?
            """,
            (dead_end_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown dead-end handle: {dead_end_id!r}")
        record = _row_to_record(row)
        author_label = short_session_label(record.session_id, row["worker_id"])
        diff_text = (
            store.read_tier1_bytes(record.diff_blob_sha256).decode("utf-8", errors="replace")
            if record.diff_blob_sha256
            else ""
        )

        failed_activity: dict[str, Any] | None = None
        failed_stdout = ""
        failed_stderr = ""
        if record.last_failed_act_id is not None:
            act_row = store.db.execute(
                "SELECT act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns "
                "FROM activities WHERE act_id=?",
                (record.last_failed_act_id,),
            ).fetchone()
            if act_row is not None:
                failed_activity = {
                    "act_id": str(act_row["act_id"]),
                    "session_id": str(act_row["session_id"]),
                    "cmd": str(act_row["cmd"]),
                    "cwd": str(act_row["cwd"]),
                    "exit_code": int(act_row["exit_code"]) if act_row["exit_code"] is not None else None,
                    "duration_ms": int(act_row["duration_ms"]) if act_row["duration_ms"] is not None else None,
                }
            out = store.get_activity_output(record.last_failed_act_id)
            if out is not None:
                failed_stdout = str(out["stdout"] or "")
                failed_stderr = str(out["stderr"] or "")

        advances = {p: trunk_advances_since(store, p, record.base_pub) for p in record.target_paths}
        silenced = is_dead_end_silenced_for_path(store, record)

    return DeadEndDetail(
        record=record,
        author_label=author_label,
        diff_text=diff_text,
        failed_activity=failed_activity,
        failed_stdout=failed_stdout,
        failed_stderr=failed_stderr,
        trunk_advances_by_path=advances,
        auto_silenced=silenced,
    )


def list_dead_ends(
    store: Store,
    *,
    path: str | None = None,
    session: str | None = None,
    include_silent: bool = True,
    limit: int | None = None,
) -> list[DeadEndSummary]:
    """List dead-end records newest-first, optionally filtered by `path` or `session`."""
    with store.read_transaction():
        policy = store.resolve_policy(None)
        if path is not None and policy.is_shared(path):
            return []
        rows = store.db.execute(
            """
            SELECT d.*, s.worker_id, a.cmd AS failed_cmd
            FROM pf_dead_ends d
            LEFT JOIN sessions s ON s.id = d.session_id
            LEFT JOIN activities a ON a.act_id = d.last_failed_act_id
            ORDER BY d.rowid DESC
            """
        ).fetchall()

        results: list[DeadEndSummary] = []
        for row in rows:
            rec = _row_to_record(row)
            if session is not None and rec.session_id != session:
                continue
            if not include_silent and not rec.eligible_for_passive_notice:
                continue
            if path is not None and path not in rec.target_paths:
                continue
            if rec.target_paths:
                non_shared_targets = tuple(p for p in rec.target_paths if not policy.is_shared(p))
                if not non_shared_targets:
                    continue
            else:
                non_shared_targets = ()
            if path is not None:
                adv = trunk_advances_since(store, path, rec.base_pub)
                silenced = adv > DEAD_END_AUTOSILENCE_TRUNK_ADVANCES
            elif non_shared_targets:
                adv_vals = [trunk_advances_since(store, p, rec.base_pub) for p in non_shared_targets]
                adv = min(adv_vals)
                silenced = all(v > DEAD_END_AUTOSILENCE_TRUNK_ADVANCES for v in adv_vals)
            else:
                adv = 0
                silenced = False
            results.append(
                DeadEndSummary(
                    record=rec,
                    author_label=short_session_label(rec.session_id, row["worker_id"]),
                    trunk_advances=adv,
                    auto_silenced=silenced,
                    failed_cmd=str(row["failed_cmd"]) if row["failed_cmd"] else None,
                )
            )
            if limit is not None and len(results) >= limit:
                break
        return results


def count_dead_ends_for_path(store: Store, path: str) -> int:
    """Count total recorded dead-end attempts (including silent discards) that touched `path`."""
    return len(list_dead_ends(store, path=path, include_silent=True))
