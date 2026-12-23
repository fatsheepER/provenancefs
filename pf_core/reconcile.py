"""Dual-parent DAG 3-way reconciliation engine for ProvenanceFS v2.

Handles:
- Tier 1 (Source): 3-way line merge via `git merge-file -p --diff3` with dynamic
  conflict-marker widths. Non-overlapping edits merge silently with dual-parent
  DAG lineage (`pf_merge_parents` linking `draft` and `public`); overlapping edits
  write a conflict-marked file back into the session view and return a bounded
  local conflict slice plus peer note and verification status.
- Tier 2 (Artifact) & binary files: detects concurrent peer updates without
  corrupting binary bytes, returning both sides' producer command, exit code,
  ISO-8601 UTC timestamp, validation status, and upstream input freshness
  relative to current trunk; supports resolution via re-computation or explicit
  `--theirs` / `--ours` / `--resolve` override with preserved lineage.
- Structural conflicts (`delete/modify`, `type`, `mode`, `link target`,
  `directory/file` parent coherence).
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
import subprocess
import tempfile
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .contracts import ReadEvidence, Tier, format_version_handle
from .policy import PolicyEngine
from .store import Store, parent_path


def _iso_from_ns(ts_ns: int | None) -> str | None:
    if ts_ns is None or ts_ns <= 0:
        return None
    return datetime.fromtimestamp(ts_ns / 1e9, UTC).isoformat().replace("+00:00", "Z")


def _includes(path: str, root: str) -> bool:
    if root == "/":
        return True
    return path == root or path.startswith(root + "/")


def _prefix_bounds(root: str) -> tuple[str, str]:
    prefix = root + "/"
    # '/' is ASCII 47, '0' is ASCII 48 -> [prefix, upper) matches all descendants.
    return prefix, root + "0"


def short_session_label(session_id: str | None, worker_id: str | None = None) -> str:
    if worker_id:
        return str(worker_id)
    if not session_id:
        return "seed"
    text = str(session_id)
    return text[:7] if len(text) > 12 else text


_HANDLE_SUFFIX_RE = re.compile(r"@(?P<kind>[v~])(?P<num>[1-9][0-9]*)$")


@dataclass(frozen=True, slots=True)
class VersionSnapshot:
    """Immutable snapshot of a single row in `versions` (or `ABSENT`)."""

    id: int | None = None
    path: str = ""
    version: int = 0
    tier: int = int(Tier.SOURCE)
    mode: int = 0
    sha256: str | None = None
    size: int = 0
    mtime_ns: int = 0
    author: str | None = None
    is_draft: bool = False

    @property
    def value(self) -> tuple[int, str | None]:
        # Directory mtime shifts on child mutations and is not a content conflict.
        return (self.mode, self.sha256)

    @property
    def handle(self) -> str | None:
        if self.id is None or not self.path:
            return None
        return format_version_handle(self.path, self.version, is_draft=self.is_draft)

    @property
    def sha256_short(self) -> str:
        return self.sha256[:7] if self.sha256 else "none"

    @property
    def is_tier2(self) -> bool:
        return int(self.tier) == int(Tier.ARTIFACT)


ABSENT = VersionSnapshot()


def lineage(store: Store, version_id: int) -> list[dict[str, Any]]:
    """Return immediate dual-parent DAG merge parents for `version_id`."""
    v_cols = store.version_handle_cols("v")
    try:
        rows = store.db.execute(
            f"""
            SELECT m.role, v.id AS version_id, v.path, v.version, {v_cols}, v.author, s.worker_id
            FROM pf_merge_parents m
            JOIN versions v ON v.id = m.parent
            LEFT JOIN sessions s ON s.id = v.author
            WHERE m.version = ?
            ORDER BY m.role ASC
            """,
            (int(version_id),),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [
        {
            "role": str(r["role"]),
            "version_id": int(r["version_id"]),
            "handle": store.format_row_handle(r),
            "author": r["author"],
            "author_label": short_session_label(r["author"], r["worker_id"]),
        }
        for r in rows
    ]


def _markers(width: int) -> tuple[bytes, bytes, bytes, bytes]:
    return (
        b"<" * width + b" PF draft",
        b"|" * width + b" PF base",
        b"=" * width,
        b">" * width + b" PF public",
    )


def conflict_markers_present(data: bytes | None, width: int = 7) -> bool:
    """Return True if any PF diff3 conflict marker line remains in `data`."""
    if not data:
        return False
    lines = data.splitlines()
    markers = _markers(width)
    return any(m in lines for m in markers)


def _excerpt(data: bytes, width: int) -> list[str]:
    """Extract a bounded local conflict slice showing draft, base, and public hunks."""
    lines = data.splitlines()
    draft, original, divider, public = _markers(width)
    try:
        start = lines.index(draft)
        base = lines.index(original, start + 1)
        middle = lines.index(divider, base + 1)
        end = lines.index(public, middle + 1)
    except ValueError:
        return [ln[:400].decode("utf-8", "replace") for ln in lines[:40]]

    excerpt: list[bytes] = []
    for lo, hi in ((start, base), (base, middle), (middle, end)):
        section = lines[lo:hi]
        excerpt.extend(section if len(section) <= 14 else section[:8] + [b"..."] + section[-5:])
    excerpt.append(lines[end])
    available = max(0, 56 - len(excerpt))
    after = min(len(lines) - end - 1, available - min(available // 2, start))
    before = max(0, available - after)
    excerpt = lines[max(0, start - before) : start] + excerpt + lines[end + 1 : end + 1 + after]
    return [line[:400].decode("utf-8", "replace") for line in excerpt]


def _merge_text(inputs: Sequence[bytes | None]) -> tuple[bytes | None, str | None, list[str], int | None]:
    """Run 3-way line merge (`draft`, `base`, `public`) via `git merge-file --diff3`."""
    raw_inputs: list[bytes] = []
    for data in inputs:
        if data is None or b"\x00" in data:
            return None, "binary", [], None
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            return None, "binary", [], None
        raw_inputs.append(data)

    pattern = rb"^(<+)(?: PF draft)\r?$|^(\|+)(?: PF base)\r?$|^(=+)\r?$|^(>+)(?: PF public)\r?$"
    used = {
        len(m.group(m.lastindex))
        for data in raw_inputs
        for m in re.finditer(pattern, data, flags=re.MULTILINE)
        if m.lastindex is not None
    }
    width = 7
    while width in used:
        width += 1

    with tempfile.TemporaryDirectory(prefix="pf-merge-") as directory:
        files = [Path(directory, name) for name in ("draft", "base", "public")]
        for file_path, data in zip(files, raw_inputs, strict=True):
            file_path.write_bytes(data)
        proc = subprocess.run(
            [
                "git",
                "merge-file",
                "-p",
                "--diff3",
                f"--marker-size={width}",
                "-L",
                "PF draft",
                "-L",
                "PF base",
                "-L",
                "PF public",
                *(str(f) for f in files),
            ],
            capture_output=True,
            check=False,
        )
    if proc.returncode == 0:
        return proc.stdout, None, [], None
    if 1 <= proc.returncode <= 127:
        return proc.stdout, "text", _excerpt(proc.stdout, width), width
    raise ValueError(f"git merge-file failed: {proc.stderr.decode(errors='replace').strip()}")


class MergeInputsChanged(Exception):
    """Raised when a concurrent mutation invalidated precomputed text merges."""


def _read_version_content(store: Store, version: VersionSnapshot) -> bytes | None:
    if version.id is None or not version.mode or not stat.S_ISREG(version.mode):
        return b""
    if version.size == 0 or version.sha256 is None:
        return b""
    try:
        return store.read_version_bytes(version.id)
    except (FileNotFoundError, ValueError, OSError):
        return None


def precompute_merges(
    store: Store,
    session: str,
    head: int,
    paths: Iterable[str],
) -> dict[tuple[str | None, str | None, str | None], tuple[bytes | None, str | None, list[str], int | None]]:
    """Precompute 3-way Tier 1 text merges outside the SQLite write transaction."""
    state = Reconciliation(store, session, head)
    selected = set(paths)
    cache: dict[tuple[str | None, str | None, str | None], tuple[bytes | None, str | None, list[str], int | None]] = {}

    def _prepare(ours: VersionSnapshot, base: VersionSnapshot, peer: VersionSnapshot) -> None:
        if (
            stat.S_ISREG(ours.mode)
            and stat.S_ISREG(peer.mode)
            and not ours.is_tier2
            and not peer.is_tier2
            and len({ours.sha256, base.sha256, peer.sha256}) == 3
        ):
            key = (ours.sha256, base.sha256, peer.sha256)
            if key not in cache:
                cache[key] = _merge_text([_read_version_content(store, v) for v in (ours, base, peer)])

    for row in store.db.execute("SELECT path, version, base FROM changes WHERE session=?", (session,)):
        path = str(row["path"])
        if path not in selected:
            continue
        ours_snap = state.version(row["version"])
        eff_mode = ours_snap.mode if ours_snap.mode else (stat.S_IFREG | 0o644)
        if path != "/" and state.policy.is_shared(path, mode=eff_mode):
            continue
        _prepare(ours_snap, state.version(row["base"]), state.public_version(path))

    try:
        conflict_rows = store.db.execute(
            "SELECT path, detail FROM pf_conflicts WHERE session=?",
            (session,),
        ).fetchall()
    except sqlite3.OperationalError:
        conflict_rows = []
    for row in conflict_rows:
        path = str(row["path"])
        if path not in selected:
            continue
        if path != "/" and state.policy.is_shared(path):
            continue
        prev = json.loads(row["detail"])
        if prev.get("kind") == "text":
            ours, base, peer = state.conflict_inputs(path, prev)
            _prepare(ours, base, peer)

    return cache


class Reconciliation:
    """Stateful 3-way reconciler executing inside the caller's write transaction."""

    def __init__(
        self,
        store: Store,
        session: str,
        head: int,
        merged_text: dict[tuple[str | None, str | None, str | None], tuple[bytes | None, str | None, list[str], int | None]]
        | None = None,
        *,
        op: str = "publish",
    ) -> None:
        self.store = store
        self.db = store.db
        self.session = session
        self.head = int(head)
        self.op = op
        self.versions: dict[int | None, VersionSnapshot] = {None: ABSENT}
        self.public: dict[str, VersionSnapshot] = {}
        self.merged_text = merged_text
        self.marker_sizes: dict[str, int | None] = {}
        self._table_cols_cache: dict[str, set[str]] = {}
        self._policy: PolicyEngine | None = None

    @property
    def policy(self) -> PolicyEngine:
        if self._policy is None:
            self._policy = self.store.resolve_policy(self.session)
        return self._policy

    def _should_attach_freshness(
        self,
        path: str,
        kind: str,
        ours: VersionSnapshot,
        peer: VersionSnapshot,
    ) -> bool:
        if kind in ("artifact", "binary"):
            return True
        if kind == "directory/file":
            return False
        mode = ours.mode or peer.mode or (stat.S_IFREG | 0o644)
        return self.policy.is_derived(path, mode=mode)

    def _attach_producer_freshness(
        self,
        detail: dict[str, Any],
        ours: VersionSnapshot,
        peer: VersionSnapshot,
        why: dict[str, Any],
    ) -> None:
        ours_prod = self.producer_provenance(ours, session_hint=self.session)
        peer_prod = self.producer_provenance(peer, session_hint=why.get("author"))
        peer_prod["author"] = why.get("author")
        peer_prod["author_label"] = why.get("author_label")
        peer_prod["publication"] = why.get("publication")
        peer_prod["reason"] = why.get("reason")
        peer_prod["note"] = why.get("note")
        if why.get("verification") is not None:
            peer_prod["verification"] = why["verification"]
        detail["ours_producer"] = ours_prod
        detail["peer_producer"] = peer_prod
        detail["freshness_comparison"] = {
            "trunk_head": self.head,
            "ours": ours_prod["freshness"],
            "peer": peer_prod["freshness"],
        }

    def _table_columns(self, table: str) -> set[str]:
        cached = self._table_cols_cache.get(table)
        if cached is not None:
            return cached
        try:
            cols = {str(r["name"]) for r in self.db.execute(f"PRAGMA table_info({table})").fetchall()}
        except sqlite3.OperationalError:
            cols = set()
        self._table_cols_cache[table] = cols
        return cols

    def version(self, vid: int | None) -> VersionSnapshot:
        if vid is None:
            return ABSENT
        ivid = int(vid)
        cached = self.versions.get(ivid)
        if cached is not None:
            return cached
        v_cols = self.store.version_handle_cols("v")
        row = self.db.execute(
            f"SELECT v.id, v.path, v.version, {v_cols}, v.tier, v.mode, v.sha256, v.size, v.mtime_ns, v.author "
            "FROM versions v WHERE v.id=?",
            (ivid,),
        ).fetchone()
        if row is None:
            self.versions[ivid] = ABSENT
            return ABSENT
        disp_ver, is_draft = self.store.resolve_row_display_version(row)
        snap = VersionSnapshot(
            id=int(row["id"]),
            path=str(row["path"]),
            version=disp_ver,
            tier=int(row["tier"]),
            mode=int(row["mode"]),
            sha256=row["sha256"],
            size=int(row["size"]),
            mtime_ns=int(row["mtime_ns"]),
            author=row["author"],
            is_draft=is_draft,
        )
        self.versions[ivid] = snap
        return snap

    def public_version(self, path: str) -> VersionSnapshot:
        cached = self.public.get(path)
        if cached is not None:
            return cached
        row = self.db.execute(
            "SELECT version FROM history WHERE path=? AND publication<=? ORDER BY publication DESC LIMIT 1",
            (path, self.head),
        ).fetchone()
        snap = self.version(int(row["version"]) if row is not None else None)
        self.public[path] = snap
        return snap

    def local(self, path: str) -> VersionSnapshot:
        row = self.db.execute(
            "SELECT version FROM nodes WHERE session=? AND path=?",
            (self.session, path),
        ).fetchone()
        return self.version(int(row["version"]) if row is not None else None)

    def _copy_draft_file_note(self, src_vid: int | None, dst_vid: int) -> None:
        if src_vid is None:
            return
        row = self.db.execute(
            "SELECT note FROM file_notes WHERE version=? AND session=?",
            (int(src_vid), self.session),
        ).fetchone()
        if row is not None and row["note"]:
            self.db.execute(
                "INSERT OR IGNORE INTO file_notes(version, session, note) VALUES(?, ?, ?)",
                (int(dst_vid), self.session, str(row["note"])),
            )

    def merge_version(
        self,
        path: str,
        ours: VersionSnapshot,
        peer: VersionSnapshot,
        mode: int,
        *,
        blob: VersionSnapshot | None = None,
        data: bytes | None = None,
        tier: int | None = None,
    ) -> VersionSnapshot:
        eff_tier = (
            int(tier)
            if tier is not None
            else (int(blob.tier) if blob is not None else int(Tier.SOURCE))
        )
        vid = self.store.create_version(
            path,
            Tier(eff_tier),
            mode,
            time.time_ns(),
            sha256=(blob.sha256 if blob is not None and data is None else None),
            size=(blob.size if blob is not None and data is None else 0),
            previous=ours.id,
            author=self.session,
            data=data,
        )
        parents = [
            (vid, parent.id, role)
            for parent, role in ((ours, "draft"), (peer, "public"))
            if parent.id is not None
        ]
        if parents:
            self.db.executemany(
                "INSERT OR REPLACE INTO pf_merge_parents(version, parent, role) VALUES(?, ?, ?)",
                parents,
            )
        self._copy_draft_file_note(ours.id, vid)
        return self.version(vid)

    def conflict_inputs(self, path: str, detail: dict[str, Any]) -> tuple[VersionSnapshot, VersionSnapshot, VersionSnapshot]:
        def _resolve_handle(key: str) -> VersionSnapshot:
            handle = detail.get(key)
            if not handle:
                return ABSENT
            match = _HANDLE_SUFFIX_RE.search(str(handle))
            if match is None:
                return ABSENT
            kind = match.group("kind")
            ver_num = int(match.group("num"))
            if kind == "~":
                if not self.store.is_split_handle_mode:
                    return ABSENT
                row = self.db.execute(
                    "SELECT id FROM versions WHERE path=? AND author=? AND draft_seq=?",
                    (path, self.session, ver_num),
                ).fetchone()
            elif self.store.is_split_handle_mode:
                row = self.db.execute(
                    "SELECT id FROM versions WHERE path=? AND trunk_version=?",
                    (path, ver_num),
                ).fetchone()
            else:
                row = self.db.execute(
                    "SELECT id FROM versions WHERE path=? AND version=?",
                    (path, ver_num),
                ).fetchone()
            return self.version(int(row["id"]) if row is not None else None)

        return _resolve_handle("draft"), _resolve_handle("base"), self.public_version(path)

    def text_result(
        self,
        ours: VersionSnapshot,
        base: VersionSnapshot,
        peer: VersionSnapshot,
    ) -> tuple[bytes | None, str | None, list[str], int | None]:
        if self.merged_text is None:
            return _merge_text([_read_version_content(self.store, v) for v in (ours, base, peer)])
        key = (ours.sha256, base.sha256, peer.sha256)
        try:
            return self.merged_text[key]
        except KeyError:
            raise MergeInputsChanged from None

    def _version_in_history(self, path: str, version_id: int) -> bool:
        row = self.db.execute(
            "SELECT 1 FROM history WHERE path = ? AND version = ? AND publication <= ? LIMIT 1",
            (path, int(version_id), self.head),
        ).fetchone()
        return row is not None

    def _path_ever_in_history(self, path: str) -> bool:
        row = self.db.execute(
            "SELECT 1 FROM history WHERE path = ? AND publication <= ? LIMIT 1",
            (path, self.head),
        ).fetchone()
        return row is not None

    def _draft_built_on_trunk_version(self, draft_vid: int, trunk_vid: int) -> bool:
        row = self.db.execute("SELECT previous FROM versions WHERE id = ?", (int(draft_vid),)).fetchone()
        if row is not None and row["previous"] is not None and int(row["previous"]) == int(trunk_vid):
            return True
        try:
            mp = self.db.execute(
                "SELECT 1 FROM pf_merge_parents WHERE version = ? AND parent = ? LIMIT 1",
                (int(draft_vid), int(trunk_vid)),
            ).fetchone()
            if mp is not None:
                return True
        except sqlite3.OperationalError:
            pass
        return False

    def artifact_input_freshness(
        self,
        version: VersionSnapshot,
        *,
        act_id: str | None,
        write_done_ns: int | None = None,
        exact_causal: bool | None = None,
        input_group: str | None = None,
    ) -> dict[str, Any]:
        """Compare a binary/artifact version's upstream inputs against current trunk (`self.head`).

        Strictly reports objective facts (using `pf_artifact_input_groups` and legacy
        `pf_artifact_inputs` when present with graceful fallback to `pf_activity_reads`),
        never making an automated resolution decision.
        """
        if version.id is None or act_id is None:
            return {
                "status": "unknown",
                "source": "none",
                "trunk_head": self.head,
                "total_inputs": 0,
                "fresh_count": 0,
                "stale_count": 0,
                "local_draft_count": 0,
                "untracked_count": 0,
                "stale_inputs": [],
                "local_draft_inputs": [],
                "fresh_inputs": [],
            }

        input_rows: list[tuple[str, int, int, bool, str | None, int]] = []
        source = "activity_reads"
        used_exact_table = False
        exact_rows_by_path: dict[str, tuple[str, int, int, bool, str | None, int]] = {}
        has_exact_table = False
        v_cols = self.store.version_handle_cols("v", prefix="input_")

        try:
            if input_group is not None:
                g_rows = self.db.execute(
                    f"""
                    SELECT g.input_path, v.id AS input_version_id, v.version AS input_version_num,
                           {v_cols}, v.sha256 AS input_sha256, v.mode AS input_mode
                    FROM pf_artifact_input_groups g
                    JOIN versions v ON v.id = g.input_version
                    WHERE g.act_id = ? AND g.input_group = ? AND g.input_path != ?
                    ORDER BY g.input_path ASC
                    """,
                    (act_id, input_group, version.path),
                ).fetchall()
                has_exact_table = True
            elif "input_group" in self._table_columns("pf_activity_writes"):
                g_rows = self.db.execute(
                    f"""
                    SELECT g.input_path, v.id AS input_version_id, v.version AS input_version_num,
                           {v_cols}, v.sha256 AS input_sha256, v.mode AS input_mode
                    FROM pf_activity_writes w
                    JOIN pf_artifact_input_groups g
                      ON g.act_id = w.act_id AND g.input_group = w.input_group
                    JOIN versions v ON v.id = g.input_version
                    WHERE w.act_id = ? AND w.path = ? AND w.version = ?
                      AND w.input_group IS NOT NULL
                      AND g.input_path != ?
                    ORDER BY g.input_path ASC
                    """,
                    (act_id, version.path, int(version.id), version.path),
                ).fetchall()
                has_exact_table = True
            else:
                g_rows = []
            for r in g_rows:
                in_path = str(r["input_path"])
                disp_ver, is_draft = self.store.resolve_row_display_version(
                    r,
                    version_col="input_version_num",
                    trunk_col="input_trunk_version",
                    draft_col="input_draft_seq",
                )
                exact_rows_by_path[in_path] = (
                    in_path,
                    int(r["input_version_id"]),
                    disp_ver,
                    is_draft,
                    r["input_sha256"],
                    int(r["input_mode"]),
                )
        except sqlite3.OperationalError:
            pass

        try:
            ai_rows = self.db.execute(
                f"""
                SELECT ai.input_path, v.id AS input_version_id, v.version AS input_version_num,
                       {v_cols}, v.sha256 AS input_sha256, v.mode AS input_mode
                FROM pf_artifact_inputs ai
                JOIN versions v ON v.id = ai.input_version
                WHERE ai.act_id = ? AND ai.artifact_path = ? AND ai.artifact_version = ?
                  AND ai.input_path != ?
                ORDER BY ai.input_path ASC
                """,
                (act_id, version.path, int(version.id), version.path),
            ).fetchall()
            has_exact_table = True
            for r in ai_rows:
                in_path = str(r["input_path"])
                disp_ver, is_draft = self.store.resolve_row_display_version(
                    r,
                    version_col="input_version_num",
                    trunk_col="input_trunk_version",
                    draft_col="input_draft_seq",
                )
                exact_rows_by_path.setdefault(
                    in_path,
                    (
                        in_path,
                        int(r["input_version_id"]),
                        disp_ver,
                        is_draft,
                        r["input_sha256"],
                        int(r["input_mode"]),
                    ),
                )
        except sqlite3.OperationalError:
            pass

        if has_exact_table and (exact_causal or exact_rows_by_path or input_group is not None):
            used_exact_table = True
            source = "pf_artifact_inputs"
            input_rows = [exact_rows_by_path[p] for p in sorted(exact_rows_by_path)]

        if not used_exact_table:
            read_cols = self._table_columns("pf_activity_reads")
            ts_select = "r.first_read_ns" if "first_read_ns" in read_cols else "NULL AS first_read_ns"
            try:
                r_rows = self.db.execute(
                    f"""
                    SELECT r.path AS input_path, v.id AS input_version_id, v.version AS input_version_num,
                           {v_cols}, v.sha256 AS input_sha256, v.mode AS input_mode, {ts_select}
                    FROM pf_activity_reads r
                    JOIN versions v ON v.id = r.version
                    WHERE r.act_id = ? AND r.path != ?
                    ORDER BY r.path ASC
                    """,
                    (act_id, version.path),
                ).fetchall()
            except sqlite3.OperationalError:
                r_rows = []
            seen_inputs: set[str] = set()
            for r in r_rows:
                in_path = str(r["input_path"])
                if in_path in seen_inputs:
                    continue
                read_ns = int(r["first_read_ns"]) if r["first_read_ns"] is not None else None
                if read_ns is not None and write_done_ns is not None and read_ns > write_done_ns:
                    continue
                seen_inputs.add(in_path)
                disp_ver, is_draft = self.store.resolve_row_display_version(
                    r,
                    version_col="input_version_num",
                    trunk_col="input_trunk_version",
                    draft_col="input_draft_seq",
                )
                input_rows.append(
                    (
                        in_path,
                        int(r["input_version_id"]),
                        disp_ver,
                        is_draft,
                        r["input_sha256"],
                        int(r["input_mode"]),
                    )
                )

        stale_inputs: list[dict[str, Any]] = []
        local_draft_inputs: list[dict[str, Any]] = []
        fresh_inputs: list[str] = []
        untracked_count = 0

        for in_path, built_vid, built_vnum, built_is_draft, built_sha256, built_mode in input_rows:
            built_handle = format_version_handle(in_path, built_vnum, is_draft=built_is_draft)
            trunk_v = self.public_version(in_path)
            if trunk_v.id is None or trunk_v.mode == 0:
                if self._path_ever_in_history(in_path):
                    stale_inputs.append(
                        {
                            "path": in_path,
                            "built_version": built_handle,
                            "trunk_version": "deleted",
                            "state": "deleted_on_trunk",
                        }
                    )
                else:
                    untracked_count += 1
                    local_draft_inputs.append(
                        {
                            "path": in_path,
                            "built_version": built_handle,
                            "trunk_version": "untracked",
                            "state": "untracked_on_trunk",
                        }
                    )
                continue

            if trunk_v.id == built_vid or (
                trunk_v.sha256 is not None
                and built_sha256 is not None
                and trunk_v.sha256 == built_sha256
                and trunk_v.mode == built_mode
            ):
                fresh_inputs.append(built_handle)
                continue

            trunk_handle = trunk_v.handle or format_version_handle(
                in_path, trunk_v.version, is_draft=trunk_v.is_draft
            )
            if self._version_in_history(in_path, built_vid):
                stale_inputs.append(
                    {
                        "path": in_path,
                        "built_version": built_handle,
                        "trunk_version": trunk_handle,
                        "state": "stale",
                    }
                )
            elif self._draft_built_on_trunk_version(built_vid, trunk_v.id):
                local_draft_inputs.append(
                    {
                        "path": in_path,
                        "built_version": built_handle,
                        "trunk_version": trunk_handle,
                        "state": "local_draft_on_trunk",
                    }
                )
            else:
                stale_inputs.append(
                    {
                        "path": in_path,
                        "built_version": built_handle,
                        "trunk_version": trunk_handle,
                        "state": "stale",
                    }
                )

        total_inputs = len(input_rows)
        stale_count = len(stale_inputs)
        local_draft_count = len(local_draft_inputs) - untracked_count
        fresh_count = len(fresh_inputs)

        if total_inputs == 0:
            status = "no_inputs" if exact_causal else "unknown"
        elif stale_count > 0:
            status = "stale"
        elif local_draft_count > 0 or untracked_count > 0:
            status = "local_draft"
        else:
            status = "fresh"

        return {
            "status": status,
            "source": source,
            "trunk_head": self.head,
            "total_inputs": total_inputs,
            "fresh_count": fresh_count,
            "stale_count": stale_count,
            "local_draft_count": local_draft_count,
            "untracked_count": untracked_count,
            "stale_inputs": stale_inputs,
            "local_draft_inputs": local_draft_inputs,
            "fresh_inputs": fresh_inputs,
        }

    def producer_provenance(self, version: VersionSnapshot, *, session_hint: str | None = None) -> dict[str, Any]:
        """Collect producer command, exit code, UTC timestamp, validation, and input freshness for a version."""
        if version.id is None:
            return {
                "version": None,
                "sha256_short": "none",
                "size": 0,
                "act_id": None,
                "cmd": None,
                "exit_code": None,
                "timestamp": None,
                "verification": self._peer_verification_status("", None, None),
                "freshness": self.artifact_input_freshness(version, act_id=None),
            }
        write_cols = self._table_columns("pf_activity_writes")
        write_ts_select = "w.write_done_ns" if "write_done_ns" in write_cols else "NULL AS write_done_ns"
        exact_select = "w.exact_causal" if "exact_causal" in write_cols else "NULL AS exact_causal"
        group_select = "w.input_group" if "input_group" in write_cols else "NULL AS input_group"
        act_cols = self._table_columns("activities")
        evidence_select = "a.read_evidence" if "read_evidence" in act_cols else "NULL AS read_evidence"
        comp_select = "a.input_completeness" if "input_completeness" in act_cols else "NULL AS input_completeness"
        act_row = self.db.execute(
            f"""
            SELECT a.act_id, a.session_id, a.cmd, a.cwd, a.exit_code, a.duration_ms,
                   a.started_ns, a.ended_ns, {write_ts_select}, {exact_select}, {group_select},
                   {evidence_select}, {comp_select}
            FROM pf_activity_writes w
            JOIN activities a ON a.act_id = w.act_id
            WHERE w.path = ? AND w.version = ?
            ORDER BY COALESCE(a.ended_ns, a.started_ns) DESC, a.rowid DESC
            LIMIT 1
            """,
            (version.path, version.id),
        ).fetchone()
        write_done_ns: int | None = None
        exact_causal: bool | None = None
        input_group: str | None = None
        read_evidence: str | None = None
        input_completeness: str | None = None
        if act_row is not None:
            has_any_read = (
                self.db.execute(
                    "SELECT 1 FROM pf_activity_reads WHERE act_id = ? LIMIT 1", (str(act_row["act_id"]),)
                ).fetchone()
                is not None
            )
            if act_row["read_evidence"] is not None:
                read_evidence = str(act_row["read_evidence"])
            elif has_any_read:
                # NULL with recorded reads predates TB4-R3-7.7 (legacy open-implies-read semantics).
                read_evidence = str(ReadEvidence.LEGACY_OPEN)
            if act_row["input_completeness"] is not None:
                input_completeness = str(act_row["input_completeness"])
            elif not has_any_read:
                input_completeness = "unobserved"
            if act_row["write_done_ns"] is not None:
                write_done_ns = int(act_row["write_done_ns"])
            if act_row["exact_causal"] is not None:
                exact_causal = bool(act_row["exact_causal"])
            if act_row["input_group"] is not None:
                input_group = str(act_row["input_group"])
        else:
            act_row = self.db.execute(
                """
                SELECT a.act_id, a.session_id, a.cmd, a.cwd, a.exit_code, a.duration_ms,
                       a.started_ns, a.ended_ns
                FROM events e
                JOIN activities a ON a.act_id = e.command_id
                WHERE e.path = ? AND e.version = ? AND e.command_id IS NOT NULL
                ORDER BY e.id DESC
                LIMIT 1
                """,
                (version.path, version.id),
            ).fetchone()
        ts_ns = (
            int(act_row["ended_ns"] or act_row["started_ns"])
            if act_row is not None
            else version.mtime_ns
        )
        act_id = str(act_row["act_id"]) if act_row is not None else None
        eff_session = (
            str(act_row["session_id"])
            if act_row is not None and act_row["session_id"]
            else (session_hint or version.author)
        )
        verification = self._peer_verification_status(version.path, eff_session, version.id)
        freshness = self.artifact_input_freshness(
            version,
            act_id=act_id,
            write_done_ns=write_done_ns,
            exact_causal=exact_causal,
            input_group=input_group,
        )
        # Objective evidence-quality facts: how read edges were established and whether the
        # producer's input set is complete (`exact_causal=0` keeps known inputs only).
        freshness["read_evidence"] = read_evidence
        freshness["input_completeness"] = input_completeness
        freshness["complete"] = exact_causal
        return {
            "version": version.handle,
            "tier": int(version.tier),
            "sha256_short": version.sha256_short,
            "size": version.size,
            "act_id": act_id,
            "cmd": str(act_row["cmd"]) if act_row is not None else None,
            "exit_code": int(act_row["exit_code"]) if (act_row is not None and act_row["exit_code"] is not None) else None,
            "timestamp": _iso_from_ns(ts_ns),
            "verification": verification,
            "freshness": freshness,
        }

    def _peer_verification_status(self, path: str, peer_session: str | None, peer_vid: int | None) -> dict[str, Any]:
        """Look up latest observed verification / test status from peer session touching `path`."""
        if not peer_session:
            return {"status": "unverified", "act_id": None, "cmd": None, "exit_code": None, "test_summary": None}

        act_row = None
        if peer_vid is not None:
            act_row = self.db.execute(
                """
                SELECT a.act_id, a.cmd, a.exit_code, a.duration_ms, a.ended_ns, a.started_ns
                FROM activities a
                WHERE a.session_id = ? AND a.ended_ns IS NOT NULL
                  AND (
                      EXISTS (SELECT 1 FROM pf_activity_reads r WHERE r.act_id = a.act_id AND r.path = ? AND r.version = ?)
                      OR EXISTS (SELECT 1 FROM pf_activity_writes w WHERE w.act_id = a.act_id AND w.path = ? AND w.version = ?)
                  )
                ORDER BY a.ended_ns DESC, a.rowid DESC
                LIMIT 1
                """,
                (peer_session, path, int(peer_vid), path, int(peer_vid)),
            ).fetchone()
        if act_row is None:
            act_row = self.db.execute(
                """
                SELECT a.act_id, a.cmd, a.exit_code, a.duration_ms, a.ended_ns, a.started_ns
                FROM activities a
                WHERE a.session_id = ? AND a.ended_ns IS NOT NULL
                  AND (
                      EXISTS (SELECT 1 FROM pf_activity_reads r WHERE r.act_id = a.act_id AND r.path = ?)
                      OR EXISTS (SELECT 1 FROM pf_activity_writes w WHERE w.act_id = a.act_id AND w.path = ?)
                  )
                ORDER BY a.ended_ns DESC, a.rowid DESC
                LIMIT 1
                """,
                (peer_session, path, path),
            ).fetchone()
        if act_row is None:
            act_row = self.db.execute(
                """
                SELECT a.act_id, a.cmd, a.exit_code, a.duration_ms, a.ended_ns, a.started_ns
                FROM activities a
                WHERE a.session_id = ? AND a.ended_ns IS NOT NULL
                ORDER BY a.ended_ns DESC, a.rowid DESC
                LIMIT 1
                """,
                (peer_session,),
            ).fetchone()
        if act_row is None:
            return {"status": "unverified", "act_id": None, "cmd": None, "exit_code": None, "test_summary": None}

        aid = str(act_row["act_id"])
        rc = int(act_row["exit_code"]) if act_row["exit_code"] is not None else None
        status = "passed" if rc == 0 else ("failed" if rc is not None else "running")

        test_summary: str | None = None
        parsed = self.store.get_activity_test_cases(aid)
        if parsed is not None and parsed.total_count > 0:
            parts = [f"{parsed.passed_count}/{parsed.total_count} passed"]
            if parsed.failed_count:
                parts.append(f"{parsed.failed_count} failed")
            if parsed.error_count:
                parts.append(f"{parsed.error_count} error")
            test_summary = ", ".join(parts)

        return {
            "status": status,
            "act_id": aid,
            "cmd": str(act_row["cmd"]),
            "exit_code": rc,
            "duration_ms": int(act_row["duration_ms"]) if act_row["duration_ms"] is not None else None,
            "timestamp": _iso_from_ns(int(act_row["ended_ns"] or act_row["started_ns"])),
            "test_summary": test_summary,
        }

    def peer_info(self, path: str, kind: str) -> dict[str, Any]:
        prefix, upper = _prefix_bounds(path)
        published = self.db.execute(
            """
            SELECT h.publication, h.version AS version_id, p.session AS author,
                   s.worker_id, p.reason, h.note AS public_note, fn.note AS file_note,
                   p.created_at
            FROM history h
            JOIN publications p ON p.id = h.publication
            LEFT JOIN sessions s ON s.id = p.session
            LEFT JOIN file_notes fn ON fn.version = h.version AND fn.session = p.session
            WHERE (h.path = ? OR (? AND h.path >= ? AND h.path < ?))
              AND h.publication <= ?
            ORDER BY h.publication DESC, (h.note IS NOT NULL) DESC, (h.path = ?) DESC, h.path
            LIMIT 1
            """,
            (path, kind == "directory/file", prefix, upper, self.head, path),
        ).fetchone()
        if published is None:
            return {
                "publication": None,
                "author": None,
                "author_label": "seed",
                "reason": "",
                "note": None,
                "file_note": None,
                "verification": self._peer_verification_status(path, None, None),
                "related_paths": [],
            }
        pub_id = int(published["publication"])
        author = published["author"]
        notes = list(dict.fromkeys(v for v in (published["file_note"], published["public_note"]) if v))
        related = [
            str(r[0])
            for r in self.db.execute(
                "SELECT path FROM history WHERE publication=? AND path!=? AND path!='/' ORDER BY path LIMIT 24",
                (pub_id, path),
            )
        ]
        return {
            "publication": pub_id,
            "author": author,
            "worker_id": published["worker_id"],
            "author_label": short_session_label(author, published["worker_id"]),
            "reason": str(published["reason"] or ""),
            "note": " | ".join(notes) if notes else None,
            "file_note": published["file_note"],
            "created_at": published["created_at"],
            "verification": self._peer_verification_status(path, author, int(published["version_id"])),
            "related_paths": related,
        }

    def merge(
        self,
        path: str,
        base: VersionSnapshot,
        ours: VersionSnapshot,
        peer: VersionSnapshot,
    ) -> tuple[VersionSnapshot, str | None, list[str]]:
        if ours.value == base.value or ours.value == peer.value:
            return peer, None, []
        if peer.value == base.value:
            return ours, None, []
        if not ours.mode or not peer.mode:
            return ours, "delete/modify", []
        if stat.S_IFMT(ours.mode) != stat.S_IFMT(peer.mode) or (
            base.mode and stat.S_IFMT(base.mode) != stat.S_IFMT(ours.mode)
        ):
            return ours, "type", []
        if ours.mode != peer.mode and base.mode not in (ours.mode, peer.mode):
            return ours, "mode", []

        mode = peer.mode if ours.mode == base.mode else ours.mode
        if ours.sha256 == peer.sha256 or peer.sha256 == base.sha256:
            return self.merge_version(path, ours, peer, mode, blob=ours), None, []
        if ours.sha256 == base.sha256:
            return self.merge_version(path, ours, peer, mode, blob=peer), None, []
        if not stat.S_ISREG(mode):
            return ours, "link target", []

        # Tier 2 artifact concurrent update -> never try line merge; return rich binary conflict!
        if ours.is_tier2 or peer.is_tier2:
            self.marker_sizes[path] = None
            return ours, "artifact", []

        content, kind, excerpt, width = self.text_result(ours, base, peer)
        self.marker_sizes[path] = width
        if content is None:
            return ours, (kind or "binary"), []
        merged = self.merge_version(path, ours, peer, mode, data=content, tier=int(Tier.SOURCE))
        return merged, kind, excerpt

    def set_node(self, path: str, version: VersionSnapshot) -> None:
        old = self.local(path)
        if version.id == old.id:
            return
        if old.mode and version.mode and stat.S_IFMT(old.mode) == stat.S_IFMT(version.mode):
            self.db.execute(
                "UPDATE nodes SET version=? WHERE session=? AND path=?",
                (version.id, self.session, path),
            )
            return
        # Keep old open descriptors attached to detached inode.
        self.db.execute(
            "UPDATE nodes SET path=NULL, parent=NULL WHERE session=? AND path=?",
            (self.session, path),
        )
        if version.mode and version.id is not None:
            self.db.execute(
                "INSERT INTO nodes(session, path, parent, version) VALUES(?, ?, ?, ?)",
                (self.session, path, parent_path(path), version.id),
            )

    def stage(self, path: str, desired: VersionSnapshot) -> None:
        peer = self.public_version(path)
        self.set_node(path, peer if desired.value == peer.value else desired)
        if desired.value == peer.value or desired.id is None:
            self.db.execute("DELETE FROM changes WHERE session=? AND path=?", (self.session, path))
        else:
            self.db.execute(
                """
                INSERT INTO changes(session, path, version, base, draft_cycle_id) VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(session, path) DO UPDATE SET version=excluded.version, base=excluded.base
                """,
                (self.session, path, desired.id, peer.id, f"{desired.id}:sync{self.head}"),
            )

    def _conflict_advice(self, path: str, kind: str) -> str:
        if self.op == "sync":
            return {
                "text": (
                    f"Edit `{path}` to resolve conflict markers (or adopt peer via `pf sync --theirs {path}`), "
                    "then run `pf sync` again."
                ),
                "artifact": (
                    f"Choose one: adopt peer (`pf sync --theirs {path}`), keep yours (`pf sync --ours {path}`), "
                    f"or rebuild `{path}` against latest trunk."
                ),
                "binary": (
                    f"Choose one: adopt peer (`pf sync --theirs {path}`), keep yours (`pf sync --ours {path}`), "
                    f"or rebuild `{path}` against latest trunk."
                ),
                "directory/file": (
                    "Review the private subtree and public changes. Select the whole subtree and pass `pf sync --resolve`."
                ),
            }.get(
                kind,
                f"Adopt peer (`pf sync --theirs {path}`) or choose the desired state and run `pf sync --resolve {path}`.",
            )
        return {
            "text": "Edit this file in the same session, remove the PF conflict markers, then run `pf publish` again.",
            "artifact": (
                f"Choose one: adopt peer (`pf sync --theirs {path}`), keep yours (`pf publish --ours {path} -m \"...\"`), "
                f"or rebuild `{path}` against latest trunk."
            ),
            "binary": (
                f"Choose one: adopt peer (`pf sync --theirs {path}`), keep yours (`pf publish --ours {path} -m \"...\"`), "
                f"or rebuild `{path}` against latest trunk."
            ),
            "directory/file": "Review the private subtree and public changes. Select the whole subtree and pass `--resolve`.",
        }.get(
            kind,
            f"Choose the desired state for `{path}` in this session, then run `pf publish --resolve {path} -m \"...\"`.",
        )

    def conflict(
        self,
        path: str,
        kind: str,
        work: VersionSnapshot,
        base: VersionSnapshot,
        ours: VersionSnapshot,
        peer: VersionSnapshot,
        excerpt: list[str],
    ) -> dict[str, Any]:
        why = self.peer_info(path, kind)
        advice = self._conflict_advice(path, kind)
        detail: dict[str, Any] = {
            "path": path,
            "kind": kind,
            "op": self.op,
            "is_tier2": bool(ours.is_tier2 or peer.is_tier2),
            "base": base.handle,
            "draft": ours.handle,
            "public": peer.handle,
            "peer": why,
            "diff": excerpt,
            "next": advice,
        }
        if kind == "text":
            detail["marker_size"] = self.marker_sizes.get(path) or 7
        if self._should_attach_freshness(path, kind, ours, peer):
            self._attach_producer_freshness(detail, ours, peer, why)

        self.db.execute(
            """
            INSERT INTO pf_conflicts(session, path, work, peer, detail)
            VALUES(?, ?, ?, ?, ?)
            ON CONFLICT(session, path) DO UPDATE SET
                work=excluded.work, peer=excluded.peer, detail=excluded.detail
            """,
            (self.session, path, work.id, peer.id, json.dumps(detail, ensure_ascii=False)),
        )
        return detail

    def subtree(self, root: str) -> set[str]:
        if root == "/":
            rows = self.db.execute(
                """
                SELECT path FROM nodes WHERE session=? AND path IS NOT NULL
                UNION SELECT path FROM history WHERE publication<=?
                """,
                (self.session, self.head),
            )
            return {str(r[0]) for r in rows} | {"/"}
        prefix, upper = _prefix_bounds(root)
        rows = self.db.execute(
            """
            SELECT path FROM nodes WHERE session=? AND path>=? AND path<?
            UNION SELECT path FROM history WHERE path>=? AND path<? AND publication<=?
            """,
            (self.session, prefix, upper, prefix, upper, self.head),
        )
        return {str(r[0]) for r in rows} | {root}

    def broken_parents(
        self,
        updates: dict[str, VersionSnapshot],
        existing: Any,
    ) -> set[str]:
        check = set(updates)
        for path, val in updates.items():
            if not stat.S_ISDIR(val.mode) and stat.S_ISDIR(existing(path).mode):
                check.update(self.subtree(path))
        broken: set[str] = set()
        for path in check:
            if path == "/":
                continue
            cur = updates[path] if path in updates else existing(path)
            if not cur.mode:
                continue
            parent = parent_path(path)
            while parent and parent != "/":
                p_ver = updates[parent] if parent in updates else existing(parent)
                if not stat.S_ISDIR(p_ver.mode):
                    broken.add(parent)
                parent = parent_path(parent)
        return broken


def _is_dir_only_change(old: VersionSnapshot, new: VersionSnapshot) -> bool:
    old_dir_or_absent = (not old.mode) or stat.S_ISDIR(old.mode)
    new_dir_or_absent = (not new.mode) or stat.S_ISDIR(new.mode)
    return old_dir_or_absent and new_dir_or_absent


def reconcile(
    store: Store,
    session: str,
    head: int,
    paths: Iterable[str],
    *,
    pull: bool = True,
    resolved: Iterable[str] = (),
    ours_override: bool = False,
    theirs_override: bool = False,
    override_paths: Iterable[str] | None = None,
    merged_text: dict[tuple[str | None, str | None, str | None], tuple[bytes | None, str | None, list[str], int | None]]
    | None = None,
    publish: bool = True,
    summary: dict[str, Any] | None = None,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Reconcile selected drafts against trunk `head` inside caller's write transaction.

    Returns `(candidate_version_ids_by_path, conflicts)`.
    """
    if ours_override and theirs_override:
        raise ValueError("cannot combine --ours and --theirs")

    op = "publish" if publish else "sync"
    state = Reconciliation(store, session, head, merged_text, op=op)
    db = store.db
    basis = int(store.session(session)["basis"])
    selected = set(paths)
    resolved_set = set(resolved)
    override_scope: set[str] | None = set(override_paths) if override_paths else None

    def _in_override_scope(p: str) -> bool:
        if not override_scope:
            return True
        return any(_includes(p, root) for root in override_scope)

    def _record_sync_theirs_event(p: str, adopted_ver: VersionSnapshot) -> None:
        db.execute(
            "INSERT INTO events(session, op, path, version, basis, pid, ts_ns) VALUES(?, 'sync_theirs', ?, ?, ?, ?, ?)",
            (session, p, adopted_ver.id, head, os.getpid(), time.time_ns()),
        )

    def _is_shared_path(rel: str, mode: int | None = None) -> bool:
        if rel == "/":
            return False
        eff_mode = mode if (mode is not None and mode != 0) else (stat.S_IFREG | 0o644)
        return state.policy.is_shared(rel, mode=eff_mode)

    drafts: dict[str, sqlite3.Row] = {}
    for r in db.execute("SELECT * FROM changes WHERE session=?", (session,)):
        p = str(r["path"])
        v_snap = state.version(r["version"])
        if _is_shared_path(p, v_snap.mode):
            continue
        drafts[p] = r

    pending: dict[str, sqlite3.Row] = {}
    try:
        for r in db.execute("SELECT * FROM pf_conflicts WHERE session=?", (session,)):
            p = str(r["path"])
            c_snap = state.version(r["work"]) if r["work"] is not None else state.version(r["peer"])
            if _is_shared_path(p, c_snap.mode):
                continue
            pending[p] = r
    except sqlite3.OperationalError:
        pending = {}

    selected = {p for p in selected if not _is_shared_path(p)}
    resolved_set = {p for p in resolved_set if not _is_shared_path(p)}

    if resolved_set - pending.keys():
        extra = sorted(resolved_set - pending.keys())
        raise ValueError(f"--resolve requires a pending conflict for path(s): {', '.join(extra)}")
    if resolved_set - selected:
        extra = sorted(resolved_set - selected)
        raise ValueError(f"--resolve path(s) must be in the selected scope: {', '.join(extra)}")

    updates: dict[str, VersionSnapshot] = {}
    candidate: dict[str, VersionSnapshot] = {}
    conflicts: dict[str, dict[str, Any]] = {}
    pulled_raw: dict[str, tuple[VersionSnapshot, VersionSnapshot]] = {}
    adopted_theirs_paths: set[str] = set()
    merged_raw: dict[str, tuple[VersionSnapshot, VersionSnapshot, VersionSnapshot, VersionSnapshot]] = {}

    if pull and head > basis:
        advanced = db.execute(
            "SELECT DISTINCT path FROM history WHERE publication>? AND publication<=?",
            (basis, head),
        ).fetchall()
        for (raw_path,) in advanced:
            path = str(raw_path)
            if path not in drafts and path not in pending:
                peer = state.public_version(path)
                if _is_shared_path(path, peer.mode):
                    continue
                old = state.local(path)
                updates[path] = peer
                if summary is not None and peer.value != old.value and not _is_dir_only_change(old, peer):
                    pulled_raw[path] = (old, peer)

    refreshed: set[str] = set()
    for root, item in pending.items():
        detail = json.loads(item["detail"])
        if not (root in selected or (detail.get("kind") == "directory/file" and any(_includes(p, root) for p in selected))):
            continue
        latest = state.peer_info(root, str(detail.get("kind", "")))
        if latest.get("publication") != (detail.get("peer") or {}).get("publication"):
            detail["peer"] = latest
            detail["op"] = op
            peer_ver = state.public_version(root)
            detail["public"] = peer_ver.handle
            detail["next"] = "Trunk advanced since this conflict was reported. Review the latest peer state and resolve again."
            kind_str = str(detail.get("kind", ""))
            if kind_str == "text":
                ours_c, base_c, peer_c = state.conflict_inputs(root, detail)
                detail["diff"] = []
                if stat.S_ISREG(peer_c.mode) and len({ours_c.sha256, base_c.sha256, peer_c.sha256}) == 3:
                    _, _, detail["diff"], _ = state.text_result(ours_c, base_c, peer_c)
                ours_for_freshness = ours_c if ours_c.id is not None else state.local(root)
            else:
                draft_row = drafts.get(root)
                ours_for_freshness = state.version(draft_row["version"]) if draft_row is not None else state.local(root)
            if state._should_attach_freshness(root, kind_str, ours_for_freshness, peer_ver):
                state._attach_producer_freshness(detail, ours_for_freshness, peer_ver, latest)
            db.execute(
                "UPDATE pf_conflicts SET peer=?, detail=? WHERE session=? AND path=?",
                (peer_ver.id, json.dumps(detail, ensure_ascii=False), session, root),
            )
            refreshed.add(root)
            if root in selected or any(_includes(p, root) for p in selected):
                conflicts[root] = detail
        if (
            detail.get("kind") == "directory/file"
            and root not in selected
            and any(_includes(p, root) for p in selected)
        ):
            conflicts[root] = detail

    for path in sorted(selected):
        if any(_includes(path, root) for root in refreshed):
            continue
        draft = drafts.get(path)
        conflict = pending.get(path)
        if draft is None and conflict is None:
            continue
        peer = state.public_version(path)
        ours = state.version(draft["version"]) if draft is not None else state.local(path)
        base = state.version(draft["base"]) if draft is not None else peer
        # Content equality normally collapses a draft to the public row. An
        # unpublished note belongs to the private version, even if its bytes
        # match. Leave that node staged on sync and publish its own identity.
        if (
            draft is not None
            and conflict is None
            and ours.id != peer.id
            and ours.author == session
            and ours.mode
            and ours.value == peer.value
            and db.execute(
                """SELECT 1 FROM file_notes WHERE version=? AND session=?
                   AND NOT EXISTS (SELECT 1 FROM history WHERE version=?)""",
                (ours.id, session, ours.id),
            ).fetchone()
        ):
            candidate[path] = ours
            continue
        orig_ours = ours
        orig_base = base
        resolved_with_ours = False

        if conflict is not None:
            detail = json.loads(conflict["detail"])
            kind_prev = str(detail.get("kind", ""))
            is_binary_or_artifact = kind_prev in ("artifact", "binary")
            in_scope = _in_override_scope(path)

            if theirs_override and in_scope and kind_prev != "directory/file":
                db.execute("DELETE FROM pf_conflicts WHERE session=? AND path=?", (session, path))
                _record_sync_theirs_event(path, peer)
                if summary is not None and not _is_dir_only_change(orig_ours, peer):
                    pulled_raw[path] = (orig_ours, peer)
                    adopted_theirs_paths.add(path)
                updates[path] = peer
                continue

            explicitly_resolved = (path in resolved_set) or (ours_override and in_scope and is_binary_or_artifact)

            if kind_prev == "text":
                fixed_text = ours.id != conflict["work"]
                has_markers = False
                if stat.S_ISREG(ours.mode):
                    raw = _read_version_content(state.store, ours)
                    has_markers = conflict_markers_present(raw, int(detail.get("marker_size") or 7))
                if has_markers or (path not in resolved_set and not fixed_text):
                    detail["op"] = op
                    detail["next"] = state._conflict_advice(path, kind_prev)
                    ours_for_freshness = ours
                    if not fixed_text:
                        ours_c, _, _ = state.conflict_inputs(path, detail)
                        if ours_c.id is not None:
                            ours_for_freshness = ours_c
                    if state._should_attach_freshness(path, kind_prev, ours_for_freshness, peer):
                        state._attach_producer_freshness(
                            detail, ours_for_freshness, peer, detail.get("peer") or {}
                        )
                    conflicts[path] = detail
                    continue
            else:
                recomputed = is_binary_or_artifact and ours.id != conflict["work"]
                if not explicitly_resolved and not recomputed:
                    detail["op"] = op
                    detail["next"] = state._conflict_advice(path, kind_prev)
                    if state._should_attach_freshness(path, kind_prev, ours, peer):
                        state._attach_producer_freshness(detail, ours, peer, detail.get("peer") or {})
                    conflicts[path] = detail
                    continue
                if explicitly_resolved or recomputed:
                    base = peer
                    resolved_with_ours = bool(ours_override and in_scope and is_binary_or_artifact)

            if ours.id is not None and ours.value != peer.value:
                old_peer = (
                    peer
                    if (explicitly_resolved or (is_binary_or_artifact and ours.id != conflict["work"]))
                    else state.version(conflict["peer"])
                )
                ours = state.merge_version(path, ours, old_peer, ours.mode, blob=ours)
            db.execute("DELETE FROM pf_conflicts WHERE session=? AND path=?", (session, path))

        result, kind, excerpt = state.merge(path, base, ours, peer)
        if kind is not None and kind != "directory/file" and theirs_override and _in_override_scope(path):
            _record_sync_theirs_event(path, peer)
            result = peer
            kind = None
            excerpt = []
            if summary is not None and not _is_dir_only_change(orig_ours, peer):
                pulled_raw[path] = (orig_ours, peer)
                adopted_theirs_paths.add(path)
        elif kind in ("artifact", "binary") and ours_override and _in_override_scope(path):
            # Explicit `--ours` override on Tier 2 / binary conflict preserves dual-parent DAG lineage!
            result = state.merge_version(path, ours, peer, ours.mode, blob=ours)
            kind = None
            excerpt = []
            resolved_with_ours = True

        if kind is not None:
            conflicts[path] = state.conflict(path, kind, result, base, ours, peer, excerpt)
        else:
            if result.value != peer.value:
                candidate[path] = result
            if summary is not None and path not in adopted_theirs_paths and not _is_dir_only_change(orig_ours, result):
                if resolved_with_ours and result.id != orig_ours.id and result.id != peer.id:
                    merged_raw[path] = (orig_base, orig_ours, peer, result)
                elif ours.value == base.value and peer.value != base.value:
                    pulled_raw[path] = (ours, peer)
                elif (
                    ours.value != base.value
                    and peer.value != base.value
                    and ours.value != peer.value
                    and result.id != ours.id
                    and result.id != peer.id
                ):
                    merged_raw[path] = (base, ours, peer, result)
        updates[path] = result

    # Structural parent coherence check.
    broken = state.broken_parents(updates, state.local)
    if publish:
        broken |= state.broken_parents(candidate, state.public_version)
    broken.update(
        p for p in refreshed if json.loads(pending[p]["detail"]).get("kind") == "directory/file"
    )
    for root in sorted(broken, key=len):
        if any(root != p and _includes(root, p) for p in broken):
            continue
        local_root, peer_root = state.local(root), state.public_version(root)
        for path in state.subtree(root):
            candidate.pop(path, None)
            pulled_raw.pop(path, None)
            merged_raw.pop(path, None)
            ours_p = state.version(drafts[path]["version"]) if path in drafts else state.local(path)
            pub_p = state.public_version(path)
            if path in conflicts and conflicts[path].get("kind") == "text":
                ours_p = updates.get(path, ours_p)
            if ours_p.id is None and pub_p.mode:
                ours_p = state.merge_version(path, ours_p, pub_p, 0)
            if path in drafts and path not in selected:
                updates.pop(path, None)
            else:
                updates[path] = ours_p
        base_root = state.version(drafts[root]["base"]) if root in drafts else local_root
        work_root = updates.get(root) or (
            state.version(drafts[root]["version"]) if root in drafts else local_root
        )
        in_scope = (not publish) or any(_includes(p, root) or _includes(root, p) for p in selected)
        if not in_scope and root in pending:
            continue
        detail = state.conflict(root, "directory/file", work_root, base_root, work_root, peer_root, [])
        if in_scope:
            conflicts[root] = detail

    for path, ver in updates.items():
        state.stage(path, ver)
    if pull:
        db.execute("UPDATE sessions SET basis=? WHERE id=?", (head, session))

    if summary is not None:
        for conflict_path in conflicts:
            pulled_raw.pop(conflict_path, None)
            adopted_theirs_paths.discard(conflict_path)
            merged_raw.pop(conflict_path, None)
        summary["pulled"] = [
            {
                "path": p,
                "old": old,
                "peer": peer,
                "resolution": "theirs" if p in adopted_theirs_paths else None,
            }
            for p, (old, peer) in sorted(pulled_raw.items())
            if p in updates
        ]
        summary["merged"] = [
            {"path": p, "base": b, "draft": o, "public": pr, "merged": res}
            for p, (b, o, pr, res) in sorted(merged_raw.items())
            if p in updates
        ]

    return {p: int(v.id) for p, v in candidate.items() if v.id is not None}, list(conflicts.values())
