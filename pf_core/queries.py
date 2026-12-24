"""Session-scoped provenance queries, file notes, and high-SNR `pf_context` passive reminder gating.

Implements the four bounded, high-SNR passive reminder channels (`PassiveNoticeKind`):
1. `peer_update` + `file_note`: delivered once at a session's FIRST read or write of
   a file updated on trunk by a peer (same-path exact facts + Tier 2 artifact causal
   upstream lineage via `pf_activity_reads`/`pf_activity_writes`, plus conflict rescue
   for live `pf_conflicts` entries).
2. `dead_end`: ONLY explicit `-m` notes enter passive reminders (silent discards stay
   query-only); injects a 1-line signpost once when another worker touches a file in
   `target_paths`; auto-silences after the target file advances > 2 trunk versions via
   successful `pf publish`.
3. `in_flight` ("施工牌"): read-only pure metadata awareness when reading/writing the
   same file as an active peer's recent unpublished draft — NEVER leaks uncommitted
   draft bytes, diffs, or draft notes; distinguishes `read_then_peer_write` vs
   `both_writing`; deduplicates within a peer's `draft_cycle_id` and automatically
   re-arms on a new edit cycle after publish/discard/unlink; aggregates multi-path
   overlaps per `(peer, collision_kind)` without dropping underlying read evidence.
"""

from __future__ import annotations

import contextlib
import difflib
import hashlib
import json
import re
import sqlite3
import stat
import time
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from .activity import get_activity
from .contracts import (
    DefinitionResolution,
    InputCompleteness,
    NoticeDeliveryState,
    PassiveNoticeKind,
    Tier,
    WorkspaceScope,
    format_version_handle,
    validate_identifier,
)
from .dead_ends import (
    DeadEndSummary,
    count_dead_ends_for_path,
    get_dead_end,
    is_dead_end_silenced_for_path,
    list_dead_ends,
)
from .history import HistoricalContent, HistoryError, published_row, read_content, require_publication
from .plugin_api import TestCaseStatus
from .policy import REPO_POLICY_RELPATH, PolicyEngine
from .publication import normalize_workspace_path
from .reconcile import lineage, short_session_label
from .shell_syntax import (
    _CONTROL_PLANE_PF_SUBCMDS,
    _SHELL_OUTPUT_REDIRECT_OPS,
    _SHELL_PIPE_OPS,
    _SHELL_REDIRECT_OPS,
    _SHELL_SEGMENT_OPS,
    ParsedShellCommand,
    ShellSegment,
    _extract_segment_command,
    _preprocess_shell_for_shlex,
    extract_cd_target,
    is_pf_control_plane_subcommand,
    is_pure_control_plane_command,
    is_snapshot_isolated_pf_command,
    is_unseparated_compound_command,
    parse_shell_command,
    split_shell_pipelines,
)
from .store import Store, _utc_now_iso, parent_path

__all_shell_reexports__ = (
    _CONTROL_PLANE_PF_SUBCMDS,
    _SHELL_OUTPUT_REDIRECT_OPS,
    _SHELL_PIPE_OPS,
    _SHELL_REDIRECT_OPS,
    _SHELL_SEGMENT_OPS,
    ParsedShellCommand,
    ShellSegment,
    _extract_segment_command,
    _preprocess_shell_for_shlex,
    extract_cd_target,
    is_pf_control_plane_subcommand,
    is_pure_control_plane_command,
    is_snapshot_isolated_pf_command,
    is_unseparated_compound_command,
    parse_shell_command,
    split_shell_pipelines,
)

LOG_DEFAULT_LIMIT = 5
TRUNK_LOG_DEFAULT_LIMIT = 10
FILE_NOTE_SHORT_LIMIT = 240
DEFAULT_MAX_CONTEXT_LINES = 8
DEFAULT_MAX_CONTEXT_CHARS = 600
DEFAULT_IN_FLIGHT_MAX_IDLE_SEC = 1800

_DEAD_END_HANDLE_RE = re.compile(r"^d[1-9][0-9]*$")
_ACT_HANDLE_RE = re.compile(r"^a[1-9][0-9]*$")
_VER_NUM_RE = re.compile(r"^[1-9][0-9]*$")
_FILE_REF_SUFFIX_RE = re.compile(r"^(?P<path>.+)@(?P<kind>[v~])(?P<num>[1-9][0-9]*)$")


def parse_file_ref(ref: str, *, cwd: str = ".", allow_root: bool = False) -> tuple[str, int | None, bool]:
    """Parse `path`, `path@vN`, or `path@~N` into `(canonical_relpath, version_number_or_None, is_draft)`."""
    raw = ref
    if raw.startswith("literal:"):
        return normalize_workspace_path(raw[8:], cwd=cwd, allow_root=allow_root), None, False
    if re.fullmatch(r"@[v~]\d+|.*@[v~]0\d*", raw):
        raise HistoryError("invalid_reference", f"Expected path@vN or path@~N, got {ref!r}")
    if not raw:
        raise ValueError("file reference must be non-empty")
    match = _FILE_REF_SUFFIX_RE.fullmatch(raw)
    if match is not None:
        if len(match["num"]) > 19 or int(match["num"]) >= 2**63:
            raise HistoryError("invalid_reference", "Version number out of range")
        return (
            normalize_workspace_path(match.group("path"), cwd=cwd),
            int(match.group("num")),
            match.group("kind") == "~",
        )
    return normalize_workspace_path(raw, cwd=cwd, allow_root=allow_root), None, False


def format_symbol_tokens(delta: Any) -> tuple[str, ...]:
    if delta is None:
        return ()
    return tuple(
        [
            *(f"+{s}" for s in delta.added),
            *(f"~{s}" for s in delta.modified),
            *(f"-{s}" for s in delta.removed),
        ]
    )


def compact_symbol_summary(delta: Any, fallback_delta: str | None = None, *, limit: int = 4) -> str:
    tokens = format_symbol_tokens(delta)
    lines_str = (delta.changed_lines if delta is not None else None) or fallback_delta
    if tokens:
        shown = ", ".join(tokens[:limit])
        if len(tokens) > limit:
            shown += f" (+{len(tokens) - limit})"
        return f"{shown} ({lines_str})" if lines_str else shown
    return lines_str or "+0/-0"


def _format_compact_size(size: int) -> str:
    if size < 1024:
        return f"{size}B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f}KiB"
    return f"{size / (1024 * 1024):.1f}MiB"


def _extract_path_diff_block(diff_text: str, path: str) -> str:
    """Extract the unified diff section belonging to `path` from a multi-file diff blob."""
    if not diff_text:
        return ""
    lines = diff_text.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    n = len(lines)
    prefixes = (f"{path}@v", f"{path}@~")
    while i < n:
        ln = lines[i]
        if ln.startswith("--- ") and i + 1 < n and lines[i + 1].startswith("+++ "):
            from_hdr = ln[4:].strip()
            to_hdr = lines[i + 1][4:].strip()
            matches = (
                from_hdr.startswith(prefixes)
                or to_hdr.startswith(prefixes)
                or from_hdr == path
                or to_hdr == path
            )
            j = i + 2
            while j < n and not (lines[j].startswith("--- ") and j + 1 < n and lines[j + 1].startswith("+++ ")):
                j += 1
            if matches:
                out.extend(lines[i:j])
            i = j
        else:
            i += 1
    return "".join(out)


def _compact_note(text: str, limit: int = FILE_NOTE_SHORT_LIMIT) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)] + "..."


def _elide_display_path(path: str, *, max_len: int = 48) -> str:
    cleaned = str(path or "").replace("\r", "\\r").replace("\n", "\\n")
    if len(cleaned) <= max_len:
        return cleaned
    if max_len <= 5:
        return cleaned[:max_len]
    tail_len = min(24, max(8, (max_len - 3) // 2))
    head_len = max(1, max_len - 3 - tail_len)
    return f"{cleaned[:head_len]}...{cleaned[-tail_len:]}"


def _cap_pf_context_indices(
    lines: Sequence[str],
    *,
    max_lines: int = DEFAULT_MAX_CONTEXT_LINES,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> tuple[list[int], str]:
    cleaned: list[tuple[int, str]] = [
        (i, ln.rstrip()) for i, ln in enumerate(lines) if ln and ln.strip()
    ]
    if not cleaned:
        return [], ""
    kept_indices: list[int] = []
    kept: list[str] = []
    used = 0
    for idx, (orig_idx, ln) in enumerate(cleaned):
        remaining = len(cleaned) - (idx + 1)
        footer = f"(+{remaining} more PF notice(s); run `pf status`)" if remaining > 0 else ""
        sep = 1 if kept else 0
        cand_chars = used + sep + len(ln)
        if remaining > 0:
            need_lines = len(kept) + 2
            need_chars = cand_chars + 1 + len(footer)
        else:
            need_lines = len(kept) + 1
            need_chars = cand_chars
        if need_lines <= max_lines and need_chars <= max_chars:
            kept_indices.append(orig_idx)
            kept.append(ln)
            used = cand_chars
        else:
            if not kept:
                omitted = len(cleaned) - 1
                more_footer = f"(+{omitted} more PF notice(s); run `pf status`)" if omitted > 0 else ""
                if more_footer and max_chars >= len(more_footer) + 25:
                    line_cap = max_chars - 1 - len(more_footer)
                    clipped = ln[: line_cap - 3] + "..." if len(ln) > line_cap >= 4 else ln[:line_cap]
                    kept_indices.append(orig_idx)
                    kept.append(clipped)
                    kept.append(more_footer)
                else:
                    clipped = ln[: max_chars - 3] + "..." if len(ln) > max_chars >= 4 else ln[:max_chars]
                    kept_indices.append(orig_idx)
                    kept.append(clipped)
            elif remaining >= 0:
                omitted = len(cleaned) - len(kept)
                kept.append(f"(+{omitted} more PF notice(s); run `pf status`)")
            break
    return kept_indices, "\n".join(kept)


def stable_passive_notice_event_id(
    session: str,
    kind: str | PassiveNoticeKind,
    target_key: str,
) -> str:
    """Return a deterministic, crash-retry-stable `event_id` for a `(session, kind, target_key)` notice."""
    raw = f"pfn\0{session}\0{kind}\0{target_key}".encode()
    return f"pfn_{hashlib.sha256(raw).hexdigest()[:16]}"


def _cap_pf_context(
    lines: Sequence[str],
    *,
    max_lines: int = DEFAULT_MAX_CONTEXT_LINES,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    _, text = _cap_pf_context_indices(lines, max_lines=max_lines, max_chars=max_chars)
    return text


@dataclass(frozen=True, slots=True)
class _PendingNotice:
    priority: int  # 1..6 (lower = higher priority)
    order: int
    notice: PassiveNotice
    delivery_key: tuple[PassiveNoticeKind, str]
    extra_claim_keys: tuple[tuple[PassiveNoticeKind, str], ...] = ()


@dataclass(frozen=True, slots=True)
class PassiveNotice:
    """Single bounded passive reminder emitted into `pf_context`."""

    kind: PassiveNoticeKind
    path: str
    line: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": str(self.kind),
            "path": self.path,
            "line": self.line,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class PassiveContextResult:
    """Combined gated passive notices returned when a session touches a file."""

    notices: tuple[PassiveNotice, ...]
    text: str

    @property
    def is_empty(self) -> bool:
        return not self.notices

    def to_dict(self) -> dict[str, Any]:
        return {
            "pf_context": self.text,
            "notices": [n.to_dict() for n in self.notices],
        }


@dataclass(frozen=True, slots=True)
class InFlightPeer:
    """Pure read-only metadata of an active peer's unpublished draft ("施工牌").

    NEVER contains uncommitted draft bytes, diff hunks, or draft notes.
    """

    session_id: str
    worker_id: str | None
    author_label: str
    path: str
    action: str  # "creating" | "editing" | "deleting"
    symbols: tuple[str, ...] = ()
    changed_lines: str | None = None
    mtime_ns: int = 0
    tier: str = "A"  # "A" (overlap / existing trunk / trunk dir) | "B" (new unpublished private dir)
    draft_cycle_id: str | None = None
    collision_kind: str | None = None  # "both_writing" | "read_then_peer_write" | None

    def delivery_key(self) -> str:
        """Stable per-cycle deduplication key (preserves legacy key when `draft_cycle_id` is NULL)."""
        if self.draft_cycle_id:
            return f"{self.session_id}:{self.path}:cycle:{self.draft_cycle_id}"
        return f"{self.session_id}:{self.path}"

    def format_one_line(self) -> str:
        sym_part = f" ({', '.join(self.symbols[:4])})" if self.symbols else ""
        disp_path = _elide_display_path(self.path, max_len=96)
        tag = f"[{self.collision_kind}; unpublished draft]" if self.collision_kind else "[unpublished draft]"
        return f"! in-flight: {self.author_label} {self.action} {disp_path}{sym_part} {tag}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "worker_id": self.worker_id,
            "author_label": self.author_label,
            "path": self.path,
            "action": self.action,
            "symbols": list(self.symbols),
            "changed_lines": self.changed_lines,
            "mtime_ns": self.mtime_ns,
            "tier": self.tier,
            "draft_cycle_id": self.draft_cycle_id,
            "collision_kind": self.collision_kind,
        }


@dataclass(frozen=True, slots=True)
class PeerUpdateSummary:
    """Unsynced peer trunk publication overlapping a session's touched paths or artifact upstream reads."""

    path: str
    peer_handle: str
    local_handle: str | None
    author_label: str
    publication: int
    changed_lines: str
    symbols: tuple[str, ...] = ()
    reason: str = ""
    note: str | None = None
    matched_by: str = "path"  # "path" | "artifact_upstream"
    overlapping_symbols: tuple[str, ...] = ()

    def format_compact(self) -> str:
        delta = f"{', '.join(self.symbols[:4])} ({self.changed_lines})" if self.symbols else self.changed_lines
        msg = self.note or self.reason
        note_part = f' | "{_compact_note(msg, 120)}"' if msg else ""
        return f"{self.peer_handle} [{self.author_label}, pub #{self.publication}] {delta}{note_part}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "peer_handle": self.peer_handle,
            "local_handle": self.local_handle,
            "author_label": self.author_label,
            "publication": self.publication,
            "changed_lines": self.changed_lines,
            "symbols": list(self.symbols),
            "reason": self.reason,
            "note": self.note,
            "matched_by": self.matched_by,
            "overlapping_symbols": list(self.overlapping_symbols),
        }


@dataclass(frozen=True, slots=True)
class LogResult:
    """Structured result for `pf log <path>[@vN] [--dead-ends]`."""

    path: str
    total: int
    shown: int
    truncated: bool
    entries: tuple[dict[str, Any], ...]
    dead_end_count: int
    dead_ends: tuple[DeadEndSummary, ...] = ()
    include_dead_ends: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "total": self.total,
            "shown": self.shown,
            "truncated": self.truncated,
            "entries": list(self.entries),
            "dead_end_count": self.dead_end_count,
            "dead_ends": [d.to_dict() for d in self.dead_ends],
        }


@dataclass(frozen=True, slots=True)
class TrunkLogResult:
    """Structured result for zero-arg `pf log [--limit N] [--all] [--dead-ends]`."""

    session_id: str
    basis: int
    trunk_head: int
    total: int
    shown: int
    truncated: bool
    entries: tuple[dict[str, Any], ...]
    seed_publication: dict[str, Any] | None = None
    dead_end_count: int = 0
    dead_ends: tuple[DeadEndSummary, ...] = ()
    include_dead_ends: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "trunk",
            "session_id": self.session_id,
            "basis": self.basis,
            "trunk_head": self.trunk_head,
            "behind_trunk": self.trunk_head > self.basis,
            "total": self.total,
            "shown": self.shown,
            "truncated": self.truncated,
            "entries": list(self.entries),
            "seed_publication": dict(self.seed_publication) if self.seed_publication is not None else None,
            "dead_end_count": self.dead_end_count,
            "dead_ends": [d.to_dict() for d in self.dead_ends],
        }


def content_kind(delta):
    if not delta:
        return "unknown"
    return {"tier2": "binary", "binary": "binary", "metadata_only": "metadata"}.get(delta, "text")


def side(store, row):
    return dict(
        ref=store.format_row_handle(row) if row else None,
        state="absent"
        if not row
        else "deleted"
        if not row["mode"]
        else "pending"
        if isinstance(row, dict) and row.get("pending")
        else "readable",
        mode=row["mode"] if row else None,
    )


class FileQueries:
    """Session-scoped queries, file notes, and high-SNR `pf_context` gatekeeper."""

    def __init__(self, store: Store, session: str, boundary=None) -> None:
        self.boundary = boundary
        self.store = store
        self.db = store.db
        self.session = validate_identifier(session, field_name="session")
        self.store.session(self.session)
        self.pending_notices: list[dict[str, Any]] | None = None

    # ------------------------------------------------------------------
    # Resolution & file notes (`pf note`)
    # ------------------------------------------------------------------

    def resolve(self, ref: str, *, cwd: str = ".") -> sqlite3.Row:
        path, ver_num, is_draft = parse_file_ref(ref, cwd=cwd)
        if ver_num is None:
            row = self.db.execute(
                """
                SELECT v.* FROM nodes n JOIN versions v ON v.id = n.version
                WHERE n.session = ? AND n.path = ?
                UNION ALL
                SELECT v.* FROM changes c JOIN versions v ON v.id = c.version
                WHERE c.session = ? AND c.path = ? AND v.mode = 0
                """,
                (self.session, path, self.session, path),
            ).fetchone()
        elif is_draft:
            if not self.store.is_split_handle_mode:
                row = None
            else:
                row = self.db.execute(
                    """
                    SELECT * FROM versions v
                    WHERE v.path = ? AND v.draft_seq = ? AND v.author = ?
                    """,
                    (path, ver_num, self.session),
                ).fetchone()
        elif self.store.is_split_handle_mode:
            row = self.db.execute(
                """
                SELECT * FROM versions v
                WHERE v.path = ? AND v.trunk_version = ?
                """,
                (path, ver_num),
            ).fetchone()
        else:
            row = self.db.execute(
                """
                SELECT * FROM versions v
                WHERE v.path = ? AND v.version = ?
                  AND (v.author = ? OR EXISTS (SELECT 1 FROM history h WHERE h.version = v.id))
                """,
                (path, ver_num, self.session),
            ).fetchone()
        if row is None:
            raise HistoryError("not_found", f"unknown file or version {ref!r} in session {self.session!r}")
        return row

    def note(self, ref: str, message: str, *, cwd: str = ".") -> dict[str, Any]:
        """Attach an explicit `file_note` to `ref` (visible to peers when published or on trunk versions)."""
        cleaned = message.strip()
        if not cleaned:
            raise ValueError("file note must be non-empty")
        from .current import request

        path, number, _ = parse_file_ref(ref, cwd=cwd)
        if number is None and self.boundary is not None:
            result = request(self.boundary, self.session, note=[path, cleaned])
            if result is not None:
                return result
        with self.store.transaction(invalidate_meta=False):
            return self._bind_note(path, cleaned, ref=ref, cwd=cwd)

    def _bind_note(self, path, cleaned, *, ref=None, cwd="."):
        row = self.resolve(ref or "literal:" + path, cwd=cwd)
        self.store.set_file_note(int(row["id"]), self.session, cleaned)
        disp_ver, is_draft = self.store.resolve_row_display_version(row)
        handle = format_version_handle(str(row["path"]), disp_ver, is_draft=is_draft)
        scope = "version note" if row["author"] == self.session else "file note"
        return {
            "handle": handle,
            "path": str(row["path"]),
            "version": disp_ver,
            "is_draft": is_draft,
            "version_id": int(row["id"]),
            "scope": scope,
            "note": cleaned,
        }

    # ------------------------------------------------------------------
    # `pf cat` & `pf diff`
    # ------------------------------------------------------------------

    def read_file(self, ref: str, *, cwd: str = ".", at: int | None = None) -> tuple[str, HistoricalContent]:
        from .current import current

        path, number, _ = parse_file_ref(ref, cwd=cwd)
        live = at is None and number is None
        with current(self.store, self.session, self.boundary if live else None, [path], raw=True) as pending:
            if at is None:
                row = pending.get(path) or self.resolve(ref, cwd=cwd)
            else:
                require_publication(self.db, at)
                path, version, _ = parse_file_ref(ref, cwd=cwd)
                if version is not None:
                    raise HistoryError("invalid_reference", "Use a path without a version with --at")
                row = published_row(self.db, path, at)
                if row is None:
                    raise HistoryError("absent", f"No {path!r} at publication #{at}")
            return self.store.format_row_handle(row), read_content(self.store, row)

    def cat(self, ref: str, *, cwd: str = ".") -> str:
        handle, content = self.read_file(ref, cwd=cwd)
        return content.require_bytes(handle).decode("utf-8")

    def _row_bytes(self, row: sqlite3.Row | None) -> bytes | None:
        if isinstance(row, dict) and row.get("pending") and row["tier"] == Tier.ARTIFACT:
            return None
        value = read_content(self.store, row)
        if value.state == "unavailable":
            raise HistoryError("unavailable", f"Cannot read archived content of {row['path']!r}")
        return value.data

    def diff_publications(
        self, before: int, after: int, paths: Sequence[str], *, cwd: str = ".", stat_only: bool = False
    ) -> dict[str, Any]:
        with self.store.read_transaction():
            for pub in (before, after):
                require_publication(self.db, pub)
            scopes = []
            for raw in paths:
                path, number, _ = parse_file_ref(raw, cwd=cwd, allow_root=True)
                if number is not None:
                    raise HistoryError("invalid_reference", "Use unversioned paths or literal:<path> with --from/--to")
                scopes.append(path)
            # Keep explicit paths (including missing and unchanged ones) in caller order.
            # A child can change without a new version of its parent directory.
            selected = dict.fromkeys(p for p in scopes if p != "/")
            prefixes = tuple(p + "/" for p in selected)
            whole_tree = not scopes or "/" in scopes
            for (path,) in self.db.execute(
                "SELECT DISTINCT path FROM history WHERE publication>? AND publication<=? ORDER BY path",
                (min(before, after), max(before, after)),
            ):
                if whole_tree or path.startswith(prefixes):
                    selected[path] = None
            results = []
            for path in selected:
                sides = []
                contents = []
                item: dict[str, Any] = {"path": path}
                for key, pub in (("left", before), ("right", after)):
                    try:
                        row = published_row(self.db, path, pub)
                        value = read_content(self.store, row)
                        item[key] = dict(
                            state=value.state,
                            ref=self.store.format_row_handle(row) if row else None,
                            mode=row["mode"] if row else None,
                            publication=row["publication"] if row else None,
                        )
                        sides.append(row)
                        contents.append(value.data)
                    except HistoryError as exc:
                        item[key] = dict(state=exc.code)
                states = (item["left"]["state"], item["right"]["state"])
                if "unavailable" in states or states == ("absent", "absent"):
                    item["action"] = "unknown"
                else:
                    left, right = sides
                    exists_l, exists_r = bool(left and left["mode"]), bool(right and right["mode"])
                    if not exists_l and not exists_r:
                        item["action"] = "unchanged"
                    elif not exists_l:
                        item["action"] = "add"
                    elif not exists_r:
                        item["action"] = "delete"
                    elif left["mode"] == right["mode"] and left["sha256"] == right["sha256"]:
                        item["action"] = "unchanged"
                    else:
                        item["action"] = "modify"
                    if item["action"] != "unchanged":
                        lines, delta = self._render_delta(left, right, *contents)
                        item.update(delta=delta, diff="" if stat_only else "\n".join(lines))
                item["complete"] = item["action"] != "unknown"
                item["kind"] = content_kind(item.get("delta"))
                results.append(item)
            return dict(
                before=before, after=after, complete=all(i["action"] != "unknown" for i in results), items=results
            )

    def delta(self, left: sqlite3.Row | None, right: sqlite3.Row | None) -> tuple[list[str], str]:
        return self._render_delta(left, right, self._row_bytes(left), self._row_bytes(right))

    def _render_delta(
        self, left: sqlite3.Row | None, right: sqlite3.Row | None, lb: bytes | None, rb: bytes | None
    ) -> tuple[list[str], str]:
        if any(r is not None and r["mode"] and not stat.S_ISREG(r["mode"]) for r in (left, right)):
            return [], "metadata_only"
        if (
            left is not None
            and right is not None
            and left["sha256"] == right["sha256"]
            and left["mode"] == right["mode"]
        ):
            return [], "+0/-0"
        is_tier2 = (left is not None and int(left["tier"]) == int(Tier.ARTIFACT)) or (
            right is not None and int(right["tier"]) == int(Tier.ARTIFACT)
        )
        if is_tier2:
            l_sha = str(left["sha256"])[:7] if left is not None and left["sha256"] else "absent"
            r_sha = str(right["sha256"])[:7] if right is not None and right["sha256"] else "absent"
            l_sz = int(left["size"]) if left is not None else 0
            r_sz = int(right["size"]) if right is not None else 0
            return [f"Binary Tier 2 artifacts differ ({l_sz}B {l_sha} -> {r_sz}B {r_sha})."], "tier2"

        def _lines(raw: bytes | None) -> list[str] | None:
            if raw is None:
                return []
            if b"\x00" in raw:
                return None
            try:
                return raw.decode("utf-8").splitlines(keepends=True)
            except UnicodeDecodeError:
                return None

        old_l, new_l = _lines(lb), _lines(rb)
        if old_l is None or new_l is None:
            return ["Binary contents differ."], "binary"

        from_name = self.store.format_row_handle(left) if left is not None and int(left["mode"]) else "/dev/null"
        to_name = self.store.format_row_handle(right) if right is not None and int(right["mode"]) else "/dev/null"
        lines = list(difflib.unified_diff(old_l, new_l, fromfile=from_name, tofile=to_name, lineterm="\n"))
        added = sum(1 for ln in lines[2:] if ln.startswith("+"))
        removed = sum(1 for ln in lines[2:] if ln.startswith("-"))
        display: list[str] = []
        for ln in lines:
            display.append(ln.removesuffix("\n"))
            if not ln.endswith("\n"):
                display.append(r"\ No newline at end of file")
        return display, f"+{added}/-{removed}"

    def diff_versions(self, first: str, second: str, *, stat_only: bool = False, cwd: str = ".") -> dict[str, Any]:
        from .current import current

        refs = [parse_file_ref(r, cwd=cwd) for r in (first, second)]
        paths = [p for p, v, _ in refs if v is None]
        with current(self.store, self.session, self.boundary if paths else None, paths) as pending:
            left, right = [
                pending[p] if v is None and p in pending else self.resolve(r, cwd=cwd)
                for r, (p, v, _) in zip((first, second), refs, strict=True)
            ]
            return self._compare_rows(left, right, stat_only)

    def _compare_rows(self, left, right, stat_only):
        lb, rb = self._row_bytes(left), self._row_bytes(right)
        lines, statline = self._render_delta(left, right, lb, rb)
        sem = None
        if left["path"] == right["path"] and int(left["tier"]) == int(Tier.SOURCE) and int(right["tier"]) == int(Tier.SOURCE):
            sem = self.store.plugins.extract_semantics_bytes(str(right["path"]), lb, rb)
        return {
            "complete": True,
            "path": right["path"],
            "kind": content_kind(statline),
            "sides": {"left": side(self.store, left), "right": side(self.store, right)},
            "action": "delete"
            if not right["mode"]
            else "add"
            if not left["mode"]
            else "unchanged"
            if all(left[k] == right[k] for k in ("mode", "sha256", "size"))
            else "modify",
            "left": self.store.format_row_handle(left),
            "right": self.store.format_row_handle(right),
            "delta": statline,
            "symbols": list(format_symbol_tokens(sem)),
            "mode_before": f"{int(left['mode']):o}",
            "mode_after": f"{int(right['mode']):o}",
            "diff": "" if stat_only else "\n".join(lines),
        }

    def diff_drafts(self, paths: Sequence[str] = (), *, stat_only: bool = False, cwd: str = ".") -> dict[str, Any]:
        filter_paths = {normalize_workspace_path(p, cwd=cwd) for p in paths} if paths else None
        if filter_paths is not None and "/" in filter_paths:
            filter_paths = None
        entries: list[dict[str, Any]] = []
        from .current import current

        with current(self.store, self.session, self.boundary, filter_paths or ()) as pending:
            policy = self.store.resolve_policy(self.session)
            drafts = {r["path"]: r for r in self.store.drafts(self.session)}
            for path, row in pending.items():
                if row["pruned"]:
                    drafts.pop(path, None)
                    continue
                if path not in drafts:
                    base = self.db.execute(
                        "SELECT version FROM nodes WHERE session=? AND path=?", (self.session, path)
                    ).fetchone()
                    drafts[path] = dict(row, base_version_id=base[0] if base else None)
            if filter_paths:
                for scope in filter_paths:
                    if (
                        scope not in drafts
                        and not any(p.startswith(scope + "/") for p in drafts)
                        and not self.db.execute(
                            "SELECT 1 FROM nodes WHERE session=? AND path=?", (self.session, scope)
                        ).fetchone()
                    ):
                        raise HistoryError("path_missing", f"No such path: {scope!r}. Paths are literal.")
            for path, d in sorted(drafts.items()):
                path = str(d["path"])
                if path == "/":
                    continue
                d_mode = int(d["mode"])
                if policy.is_shared(path, mode=(d_mode if d_mode else (stat.S_IFREG | 0o644))):
                    continue
                if filter_paths is not None and not any(
                    path == fp or path.startswith(fp + "/") for fp in filter_paths
                ):
                    continue
                draft_row = (
                    pending.get(path)
                    or self.db.execute("SELECT * FROM versions WHERE id=?", (int(d["version_id"]),)).fetchone()
                )
                base_row = (
                    self.db.execute("SELECT * FROM versions WHERE id=?", (int(d["base_version_id"]),)).fetchone()
                    if d["base_version_id"] is not None
                    else None
                )
                if draft_row is None or (d["base_version_id"] is not None and base_row is None):
                    raise HistoryError("unavailable", f"Missing version of {path!r}")
                if stat.S_ISDIR(int(draft_row["mode"])) and (base_row is None or stat.S_ISDIR(int(base_row["mode"]))):
                    continue
                lb, rb = self._row_bytes(base_row), self._row_bytes(draft_row)
                if base_row and all(base_row[k] == draft_row[k] for k in ("mode", "sha256", "size", "tier")):
                    continue
                lines, statline = self._render_delta(base_row, draft_row, lb, rb)
                action = "delete" if int(draft_row["mode"]) == 0 else ("modify" if base_row is not None else "add")
                sem = None
                if int(draft_row["tier"]) == int(Tier.SOURCE):
                    sem = self.store.plugins.extract_semantics_bytes(path, lb, rb)
                entries.append(
                    {
                        "path": path,
                        "action": action,
                        "pending": path in pending,
                        "kind": content_kind(statline),
                        "left": side(self.store, base_row),
                        "right": side(self.store, draft_row),
                        "complete": True,
                        "draft": self.store.format_row_handle(draft_row, path=path),
                        "base": self.store.format_row_handle(base_row, path=path) if base_row is not None else None,
                        "delta": statline,
                        "symbols": list(format_symbol_tokens(sem)),
                        "diff": "" if stat_only else "\n".join(lines),
                    }
                )
        return {"session_id": self.session, "changes": entries, "items": entries, "complete": True}

    # ------------------------------------------------------------------
    # `pf log <path> [--dead-ends]` & `pf show <dN | aN | path@vN>`
    # ------------------------------------------------------------------

    def log(
        self,
        ref: str,
        *,
        dead_ends: bool = False,
        show_all: bool = False,
        limit: int | None = LOG_DEFAULT_LIMIT,
        cwd: str = ".",
    ) -> LogResult:
        """Return version history for `ref`, trailing dead-end count, and optional dead-end list."""
        path, ver_num, _ = parse_file_ref(ref, cwd=cwd)
        max_internal_ver: int | None = None
        if ver_num is not None:
            resolved_row = self.resolve(ref, cwd=cwd)
            max_internal_ver = int(resolved_row["version"])

        with self.store.read_transaction():
            rows = self.db.execute(
                """
                WITH pub AS (
                    SELECT h.version, h.publication, h.note AS public_note,
                           p.session AS pub_session, p.reason, p.created_at,
                           LAG(h.version) OVER (ORDER BY h.publication) AS trunk_prev
                    FROM history h
                    JOIN publications p ON p.id = h.publication
                    WHERE h.path = ?
                )
                SELECT v.*, pub.publication, pub.public_note, pub.pub_session, pub.reason,
                       pub.created_at AS pub_created_at,
                       s.worker_id AS author_worker_id,
                       fn.note AS file_note,
                       CASE WHEN pub.publication IS NOT NULL THEN pub.trunk_prev ELSE v.previous END AS predecessor
                FROM versions v
                LEFT JOIN pub ON pub.version = v.id
                LEFT JOIN sessions s ON s.id = COALESCE(pub.pub_session, v.author)
                LEFT JOIN file_notes fn ON fn.version = v.id AND fn.session = COALESCE(pub.pub_session, v.author)
                WHERE v.path = ?
                  AND (? IS NULL OR v.version <= ?)
                  AND (pub.publication IS NOT NULL OR v.author = ?)
                ORDER BY v.version DESC
                """,
                (path, path, max_internal_ver, max_internal_ver, self.session),
            ).fetchall()

            if not rows:
                raise ValueError(f"no visible history for {ref!r}")

            eff_limit = len(rows) if show_all or limit is None else max(1, int(limit))
            visible = rows[:eff_limit]
            vids = [int(r["id"]) for r in visible]
            sem_map = self.store.get_version_semantics(vids)

            entries: list[dict[str, Any]] = []
            for row in visible:
                vid = int(row["id"])
                prev_row = (
                    self.db.execute("SELECT * FROM versions WHERE id=?", (int(row["predecessor"]),)).fetchone()
                    if row["predecessor"] is not None
                    else None
                )
                content = read_content(self.store, row)
                previous = read_content(self.store, prev_row)
                if ("unavailable" in {previous.state, content.state}
                        or (row["predecessor"] is not None and prev_row is None)):
                    fallback_delta = "unavailable"
                else:
                    _, fallback_delta = self._render_delta(prev_row, row, previous.data, content.data)
                sem = sem_map.get(vid)
                changed_lines = (sem.changed_lines if sem is not None else None) or fallback_delta
                author = row["pub_session"] or row["author"]
                author_label = short_session_label(author, row["author_worker_id"])
                if author == self.session:
                    author_label = f"self ({author_label})" if author_label != "self" else "self"
                pub = int(row["publication"]) if row["publication"] is not None else None
                status = "published" if pub is not None else ("draft" if row["author"] else "seed")
                notes = list(dict.fromkeys(v for v in (row["file_note"], row["public_note"]) if v))
                disp_ver, is_draft = self.store.resolve_row_display_version(row)
                entries.append(
                    {
                        "handle": format_version_handle(str(row["path"]), disp_ver, is_draft=is_draft),
                        "version_id": vid,
                        "path": path,
                        "state": content.state,
                        "deleted": not row["mode"],
                        "version": disp_ver,
                        "is_draft": is_draft,
                        "tier": int(row["tier"]),
                        "tier_label": Tier(int(row["tier"])).label,
                        "author": author,
                        "author_label": author_label,
                        "is_self": author == self.session,
                        "publication": pub,
                        "status": status,
                        "changed_lines": changed_lines,
                        "symbols": list(format_symbol_tokens(sem)),
                        "merge_parents": lineage(self.store, vid),
                        "note": " | ".join(notes) if notes else None,
                        "reason": str(row["reason"] or "") if row["reason"] else None,
                        "size": int(row["size"]),
                        "sha256_short": str(row["sha256"])[:7] if row["sha256"] else "none",
                        "created_at": row["pub_created_at"],
                    }
                )

        de_list = list_dead_ends(self.store, viewer=self.session, path=path, include_silent=True) if dead_ends else []
        de_count = len(de_list) if dead_ends else count_dead_ends_for_path(self.store, path)
        return LogResult(
            path=path,
            total=len(rows),
            shown=len(visible),
            truncated=len(visible) < len(rows),
            entries=tuple(entries),
            dead_end_count=de_count,
            dead_ends=tuple(de_list),
            include_dead_ends=dead_ends,
        )

    def trunk_log(
        self,
        *,
        dead_ends: bool = False,
        show_all: bool = False,
        limit: int | None = TRUNK_LOG_DEFAULT_LIMIT,
    ) -> TrunkLogResult:
        """Return recent trunk publications (excluding seed #1 from entries, distinguished in metadata)."""
        with self.store.read_transaction():
            sess = self.store.session(self.session)
            basis = int(sess["basis"])
            head_row = self.db.execute("SELECT MAX(id) AS head FROM publications").fetchone()
            trunk_head = int(head_row["head"]) if head_row is not None and head_row["head"] is not None else basis

            seed_row = self.db.execute(
                """
                SELECT id, reason, origin, created_at
                FROM publications
                WHERE session IS NULL
                ORDER BY id ASC
                LIMIT 1
                """
            ).fetchone()
            seed_pub = (
                {
                    "publication": int(seed_row["id"]),
                    "reason": str(seed_row["reason"] or ""),
                    "origin": str(seed_row["origin"]) if seed_row["origin"] is not None else None,
                    "created_at": str(seed_row["created_at"]),
                }
                if seed_row is not None
                else None
            )

            pub_rows = self.db.execute(
                """
                SELECT p.id, p.session, p.reason, p.parent_pub, p.created_at, s.worker_id
                FROM publications p
                LEFT JOIN sessions s ON s.id = p.session
                WHERE p.session IS NOT NULL
                ORDER BY p.id DESC
                """
            ).fetchall()

            total = len(pub_rows)
            eff_limit = total if show_all or limit is None else max(1, int(limit))
            visible_pubs = pub_rows[:eff_limit]

            entries: list[dict[str, Any]] = []
            if visible_pubs:
                pub_ids = [int(r["id"]) for r in visible_pubs]
                placeholders = ",".join("?" for _ in pub_ids)
                v_cols = self.store.version_handle_cols("v")
                hist_rows = self.db.execute(
                    f"""
                    SELECT h.publication, h.path, v.version, {v_cols}, v.mode, v.tier
                    FROM history h
                    JOIN versions v ON v.id = h.version
                    WHERE h.publication IN ({placeholders}) AND h.path != '/'
                    ORDER BY h.publication DESC, h.path ASC
                    """,
                    pub_ids,
                ).fetchall()

                non_dir_by_pub: dict[int, list[tuple[str, str]]] = {pid: [] for pid in pub_ids}
                all_by_pub: dict[int, list[tuple[str, str]]] = {pid: [] for pid in pub_ids}
                for hr in hist_rows:
                    pid = int(hr["publication"])
                    rel = str(hr["path"])
                    handle = self.store.format_row_handle(hr, path=rel)
                    all_by_pub[pid].append((rel, handle))
                    mode = int(hr["mode"])
                    if not (mode and stat.S_ISDIR(mode)):
                        non_dir_by_pub[pid].append((rel, handle))

                for pr in visible_pubs:
                    pid = int(pr["id"])
                    author = str(pr["session"])
                    author_label = short_session_label(author, pr["worker_id"])
                    if author == self.session:
                        author_label = f"self ({author_label})" if author_label != "self" else "self"
                    items = non_dir_by_pub[pid] or all_by_pub[pid]
                    entries.append(
                        {
                            "publication": pid,
                            "author": author,
                            "author_label": author_label,
                            "is_self": author == self.session,
                            "created_at": str(pr["created_at"]),
                            "file_count": len(items),
                            "paths": [p for p, _ in items],
                            "handles": [h for _, h in items],
                            "reason": str(pr["reason"] or ""),
                            "synced": pid <= basis,
                        }
                    )

        de_list = list_dead_ends(self.store, viewer=self.session, include_silent=True) if dead_ends else []
        if dead_ends:
            de_count = len(de_list)
        else:
            row_de = self.db.execute("SELECT COUNT(*) FROM pf_dead_ends").fetchone()
            de_count = int(row_de[0]) if row_de is not None else 0

        return TrunkLogResult(
            session_id=self.session,
            basis=basis,
            trunk_head=trunk_head,
            total=total,
            shown=len(entries),
            truncated=len(entries) < total,
            entries=tuple(entries),
            seed_publication=seed_pub,
            dead_end_count=de_count,
            dead_ends=tuple(de_list),
            include_dead_ends=dead_ends,
        )

    def _is_shareable_peer_test_activity_in_tx(self, act: Any) -> bool:
        """Return True iff peer activity `act` is a trunk-only, observed, in-tree passing test
        whose reads, writes, and observations contain zero unpublished private state relative to `self.session`."""
        if act.ended_ns is None:
            return False
        if act.workspace_scope != str(WorkspaceScope.IN_TREE):
            return False
        if act.input_completeness != str(InputCompleteness.OBSERVED):
            return False
        test_res = getattr(act, "test_result", None)
        if test_res is None or not test_res.cases:
            return False

        has_shareable_pass = False
        for case in test_res.cases:
            if case.status != TestCaseStatus.PASS:
                continue
            c_scope = case.workspace_scope or act.workspace_scope
            c_comp = case.input_completeness or act.input_completeness
            if c_scope != str(WorkspaceScope.IN_TREE) or c_comp != str(InputCompleteness.OBSERVED):
                continue
            if case.verification and case.verification.execution == "cached":
                continue
            if case.scope == "build":
                if case.verification and case.verification.conditions:
                    has_shareable_pass = True
                    break
            elif case.scope == "suite":
                if case.suite_key and case.file_complete:
                    has_shareable_pass = True
                    break
            elif case.file_path is not None and case.definition_resolution != str(DefinitionResolution.UNKNOWN):
                has_shareable_pass = True
                break
        if not has_shareable_pass:
            return False

        sess = self.store.session(self.session)
        viewer_max_pub = max(int(sess["basis"]), int(sess["dispatch"]))
        policy = self.store.resolve_policy(self.session)

        def _is_published_in_view(version_id: int) -> bool:
            if version_id <= 0:
                return False
            hit = self.db.execute(
                "SELECT 1 FROM history WHERE version = ? AND publication <= ? LIMIT 1",
                (int(version_id), viewer_max_pub),
            ).fetchone()
            return hit is not None

        non_shared_read_count = 0
        for ref in act.reads:
            if policy.is_shared(ref.path):
                continue
            non_shared_read_count += 1
            if not _is_published_in_view(int(ref.version_id)):
                return False

        try:
            ti_rows = self.db.execute(
                "SELECT input_path, input_version FROM pf_test_inputs WHERE act_id = ?",
                (act.act_id,),
            ).fetchall()
        except sqlite3.OperationalError:
            ti_rows = ()
        for tir in ti_rows:
            in_path = str(tir["input_path"])
            if policy.is_shared(in_path):
                continue
            non_shared_read_count += 1
            if not _is_published_in_view(int(tir["input_version"])):
                return False

        if non_shared_read_count == 0:
            return False

        for ref in act.writes:
            if policy.is_shared(ref.path):
                continue
            if not _is_published_in_view(int(ref.version_id)):
                return False

        for obs in getattr(act, "read_observations", ()) or ():
            if policy.is_shared(obs.path):
                continue
            pub_path_hit = self.db.execute(
                """
                SELECT 1
                FROM history h
                JOIN versions v ON v.id = h.version
                WHERE h.path = ? AND h.publication <= ? AND v.mode != 0
                LIMIT 1
                """,
                (obs.path, viewer_max_pub),
            ).fetchone()
            if pub_path_hit is None:
                return False

        return True

    def _is_activity_visible_in_tx(self, act: Any) -> bool:
        """Enforce cross-session isolation for `pf show aN` (own, trunk-published write, or shareable trunk test)."""
        if act.session_id == self.session:
            return True
        row = self.db.execute(
            """
            SELECT 1
            WHERE EXISTS (
                SELECT 1
                FROM pf_activity_writes aw
                JOIN history h ON h.version = aw.version
                WHERE aw.act_id = ?
            )
            """,
            (act.act_id,),
        ).fetchone()
        if row is not None:
            return True
        return self._is_shareable_peer_test_activity_in_tx(act)

    def show(
        self,
        handle: str,
        *,
        cwd: str = ".",
        active_trace: Any = None,
        attempt_id: str | None = None,
    ) -> tuple[str, Any]:
        """Inspect `dN` (dead-end author note and private diff), `aN` (activity), or `path@vN` / `path@~N`."""
        clean = handle.strip()
        if _DEAD_END_HANDLE_RE.match(clean):
            return "dead_end", get_dead_end(self.store, clean, viewer=self.session)
        if _ACT_HANDLE_RE.match(clean):
            with self.store.read_transaction():
                act = get_activity(self.store, clean)
                if act is None or not self._is_activity_visible_in_tx(act):
                    raise ValueError(f"unknown activity handle: {clean!r}")
                out = self.store.get_activity_output(clean) or {"stdout": "", "stderr": ""}
            from .staleness import StalenessEngine

            evidence = StalenessEngine(self.store, self.session).inspect_activity(
                clean,
                active_trace=active_trace,
                attempt_id=attempt_id,
            )
            return "activity", {
                "activity": act.to_dict(),
                "stdout": out["stdout"],
                "stderr": out["stderr"],
                "evidence": evidence,
            }
        from .current import current

        path, explicit_ver, _ = parse_file_ref(clean, cwd=cwd)
        with current(self.store, self.session, self.boundary if explicit_ver is None else None, [path]) as pending:
            if path in pending:
                r = pending[path]
                data = r["data"]
                return "pending", dict(
                    path=path,
                    handle=path,
                    pending=True,
                    version_id=None,
                    version=None,
                    tier=r["tier"],
                    mode=r["mode"],
                    size=r["size"],
                    sha256_short=(r["sha256"] or "none")[:7],
                    notes=[],
                    state="pending" if r["mode"] else "deleted",
                    content=data.decode("utf-8", errors="replace")
                    if data and r["tier"] == 1 and b"\0" not in data
                    else "",
                )
            explicit_version = explicit_ver is not None
            row = self.resolve(clean, cwd=cwd)
            vid = int(row["id"])
            resolved_path = str(row["path"])
            sess = self.store.session(self.session)
            basis_pub = int(sess["basis"])
            change_row = self.db.execute(
                "SELECT version FROM changes WHERE session = ? AND path = ?",
                (self.session, resolved_path),
            ).fetchone()
            is_local_draft = bool(change_row is not None and int(change_row["version"]) == vid)
            latest_pub = self._query_latest_trunk_pub_in_tx(resolved_path)
            if latest_pub is not None:
                latest_vid = int(latest_pub["id"])
                trunk_head_handle: str | None = self.store.format_row_handle(latest_pub, path=resolved_path)
                trunk_head_pub: int | None = int(latest_pub["publication"])
                trunk_head_author: str | None = short_session_label(
                    latest_pub["pub_session"], latest_pub["worker_id"]
                )
                trunk_head_deleted = int(latest_pub["mode"]) == 0
                behind_trunk = (
                    not explicit_version
                    and latest_vid != vid
                    and trunk_head_pub > basis_pub
                )
            else:
                trunk_head_handle = None
                trunk_head_pub = None
                trunk_head_author = None
                trunk_head_deleted = False
                behind_trunk = False
            sem = self.store.get_version_semantics([vid]).get(vid)
            notes = self.store.get_file_notes([vid]).get(vid, [])
            merge_parents = lineage(self.store, vid)
            value = read_content(self.store, row)
            content = ""
            if value.data and int(row["tier"]) == int(Tier.SOURCE) and b"\x00" not in value.data:
                with contextlib.suppress(UnicodeDecodeError):
                    content = value.data.decode("utf-8")
            if value.data and not content:
                content = f"[{len(value.data)} bytes, use pf cat for raw content]"
        disp_ver, is_draft = self.store.resolve_row_display_version(row)
        path_inspection: dict[str, Any] = {}
        if int(row["mode"]) and (stat.S_ISREG(int(row["mode"])) or stat.S_ISLNK(int(row["mode"]))):
            from .staleness import StalenessEngine

            path_inspection = StalenessEngine(self.store, self.session).inspect_path(
                resolved_path,
                vid,
                active_trace=active_trace,
                attempt_id=attempt_id,
            )
        payload_out: dict[str, Any] = {
            "handle": format_version_handle(resolved_path, disp_ver, is_draft=is_draft),
            "version_id": vid,
            "path": resolved_path,
            "version": disp_ver,
            "is_draft": is_draft,
            "tier": int(row["tier"]),
            "size": int(row["size"]),
            "sha256_short": str(row["sha256"])[:7] if row["sha256"] else "none",
            "explicit_version": explicit_version,
            "is_local_draft": is_local_draft,
            "basis_pub": basis_pub,
            "trunk_head_handle": trunk_head_handle,
            "trunk_head_pub": trunk_head_pub,
            "trunk_head_author": trunk_head_author,
            "trunk_head_deleted": trunk_head_deleted,
            "behind_trunk": behind_trunk,
            "symbols": list(format_symbol_tokens(sem)),
            "merge_parents": merge_parents,
            "notes": notes,
            "state": value.state,
            "content": content,
        }
        if path_inspection.get("producer_candidates"):
            payload_out["producer_candidates"] = path_inspection["producer_candidates"]
            payload_out["producer_ambiguous"] = bool(path_inspection.get("producer_ambiguous", False))
        if path_inspection.get("artifact_evidence") is not None:
            payload_out["artifact_evidence"] = path_inspection["artifact_evidence"]
        if path_inspection.get("defined_tests"):
            payload_out["defined_tests"] = path_inspection["defined_tests"]
        if path_inspection.get("coverage_status") is not None:
            payload_out["coverage_status"] = path_inspection["coverage_status"]
        if path_inspection.get("empty_reason") is not None:
            payload_out["empty_reason"] = path_inspection["empty_reason"]
        if path_inspection.get("impact_summary") is not None:
            payload_out["impact_summary"] = path_inspection["impact_summary"]
        return ("version", payload_out)

    # ------------------------------------------------------------------
    # Read-only In-Flight Awareness ("施工牌") & Peer Overlapping Updates
    # ------------------------------------------------------------------

    def _extract_local_symbols_for_row(
        self,
        path: str,
        local_row: sqlite3.Row | None,
        *,
        local_base_id: int | None = None,
    ) -> tuple[str, ...]:
        """Extract ordered AST symbols for a local file row (draft or read trunk/seed file)."""
        if local_row is None or int(local_row["tier"]) != int(Tier.SOURCE):
            return ()
        mode = int(local_row["mode"])
        if not mode or not stat.S_ISREG(mode):
            return ()

        vid = int(local_row["id"])
        local_sem = self.store.get_version_semantics([vid]).get(vid)

        if local_row["author"] == self.session:
            if local_base_id is None:
                # Newly created file in this session: all currently defined symbols belong to this draft,
                # even after multiple incremental edits whose last delta only touched a subset.
                if local_sem is not None:
                    seen: set[str] = set()
                    out: list[str] = []
                    for sym in (*local_sem.touched_symbols, *local_sem.symbol_ranges.keys()):
                        if sym and sym not in seen:
                            seen.add(sym)
                            out.append(sym)
                    if out:
                        return tuple(out)
                sem = self.store.plugins.extract_semantics_bytes(path, None, self._row_bytes(local_row))
                return sem.touched_symbols if sem is not None else ()

            if local_sem is not None and local_row["previous"] == local_base_id:
                return local_sem.touched_symbols

            base_row = self.db.execute("SELECT * FROM versions WHERE id=?", (int(local_base_id),)).fetchone()
            sem = self.store.plugins.extract_semantics_bytes(path, self._row_bytes(base_row), self._row_bytes(local_row))
            if sem is not None:
                return sem.touched_symbols
            return local_sem.touched_symbols if local_sem is not None else ()

        # Non-draft file (seed or trunk version being read): use all defined symbols in the file.
        if local_sem is not None and local_sem.symbol_ranges:
            return tuple(local_sem.symbol_ranges.keys())
        sem = self.store.plugins.extract_semantics_bytes(path, None, self._row_bytes(local_row))
        if sem is not None:
            if sem.symbol_ranges:
                return tuple(sem.symbol_ranges.keys())
            return sem.touched_symbols
        return ()

    def _trunk_dirs_in_tx(self) -> set[str]:
        """Return directory paths currently present in trunk `history` (zero directory hardcoding)."""
        trunk_dirs: set[str] = {"/"}
        rows = self.db.execute(
            """
            WITH latest_h AS (
                SELECT path, MAX(publication) AS pub
                FROM history
                GROUP BY path
            )
            SELECT h.path, v.mode
            FROM latest_h lh
            JOIN history h ON h.path = lh.path AND h.publication = lh.pub
            JOIN versions v ON v.id = h.version
            WHERE v.mode != 0
            """
        ).fetchall()
        for r in rows:
            rel = str(r["path"])
            mode = int(r["mode"])
            if stat.S_ISDIR(mode):
                trunk_dirs.add(rel)
            anc = parent_path(rel)
            while anc and anc != "/":
                trunk_dirs.add(anc)
                anc = parent_path(anc)
        return trunk_dirs

    def _path_existed_on_trunk_at_in_tx(self, path: str, max_pub: int) -> bool:
        """Return True iff `path` was live on trunk at or before `max_pub` (latest row <= max_pub has mode != 0)."""
        row = self.db.execute(
            """
            SELECT v.mode
            FROM history h
            JOIN versions v ON v.id = h.version
            WHERE h.path = ? AND h.publication <= ?
            ORDER BY h.publication DESC
            LIMIT 1
            """,
            (path, int(max_pub)),
        ).fetchone()
        return row is not None and int(row["mode"]) != 0

    def _is_artifact_or_binary_row(self, row: sqlite3.Row) -> bool:
        if int(row["tier"]) == int(Tier.ARTIFACT):
            return True
        mode = int(row["mode"])
        if not mode or not stat.S_ISREG(mode) or int(row["size"]) == 0:
            return False
        raw = self._row_bytes(row)
        if raw is None:
            return False
        if b"\x00" in raw:
            return True
        try:
            raw.decode("utf-8")
            return False
        except UnicodeDecodeError:
            return True

    def _dead_end_symbols_for_path(
        self,
        rec: Any,
        path: str,
        local_row: sqlite3.Row | None,
    ) -> tuple[str, ...]:
        """Return symbols from `rec.touched_symbols` that belong to `path` (never graft cross-file symbols)."""
        if not rec.touched_symbols:
            return ()

        local_syms: set[str] = set()
        if local_row is not None and int(local_row["tier"]) == int(Tier.SOURCE):
            local_base_id = int(local_row["local_base_id"]) if local_row["local_base_id"] is not None else None
            local_syms.update(self._extract_local_symbols_for_row(path, local_row, local_base_id=local_base_id))
            # Also include all currently defined symbols on `path` even when `local_row` is a local draft.
            if local_row["author"] == self.session and stat.S_ISREG(int(local_row["mode"])):
                sem = self.store.plugins.extract_semantics_bytes(path, None, self._row_bytes(local_row))
                if sem is not None:
                    local_syms.update(sem.symbol_ranges.keys())
                    local_syms.update(sem.touched_symbols)

        path_diff = ""
        if rec.diff_blob_sha256:
            try:
                full_diff = self.store.read_tier1_bytes(rec.diff_blob_sha256).decode("utf-8", errors="replace")
                path_diff = _extract_path_diff_block(full_diff, path)
            except (FileNotFoundError, ValueError, OSError):
                path_diff = ""

        matched: list[str] = []
        for sym in rec.touched_symbols:
            leaf = sym.rsplit(".", 1)[-1]
            in_local_and_diff = sym in local_syms and (
                not path_diff or bool(re.search(rf"\b{re.escape(leaf)}\b", path_diff))
            )
            # Only disclose names already visible in this recipient's own file.
            if in_local_and_diff:
                matched.append(sym)
        return tuple(matched)

    def _self_touch_state_for_paths_in_tx(
        self,
        candidate_paths: Sequence[str],
    ) -> tuple[set[str], set[str]]:
        """Return `(self_draft_paths, self_read_paths)` for `candidate_paths` using indexed O(k) lookups."""
        unique_paths = list(dict.fromkeys(p for p in candidate_paths if p and p != "/"))
        if not unique_paths:
            return set(), set()

        self_drafts: set[str] = set()
        self_reads: set[str] = set()
        for i in range(0, len(unique_paths), 400):
            chunk = unique_paths[i : i + 400]
            placeholders = ",".join("?" for _ in chunk)
            for (p,) in self.db.execute(
                f"SELECT path FROM changes WHERE session = ? AND path IN ({placeholders})",
                (self.session, *chunk),
            ).fetchall():
                self_drafts.add(str(p))

            try:
                for (p,) in self.db.execute(
                    f"SELECT DISTINCT path FROM named_touches WHERE session = ? AND path IN ({placeholders})",
                    (self.session, *chunk),
                ).fetchall():
                    self_reads.add(str(p))
            except sqlite3.OperationalError:
                pass

            unresolved = [p for p in chunk if p not in self_drafts and p not in self_reads]
            if unresolved:
                u_ph = ",".join("?" for _ in unresolved)
                for (p,) in self.db.execute(
                    f"""
                    SELECT DISTINCT r.path
                    FROM pf_activity_reads r
                    JOIN activities a ON a.act_id = r.act_id
                    WHERE r.path IN ({u_ph}) AND a.session_id = ?
                    """,
                    (*unresolved, self.session),
                ).fetchall():
                    self_reads.add(str(p))
        return self_drafts, self_reads

    def _in_flight_peers_in_tx(
        self,
        paths: Iterable[str] | None = None,
        *,
        include_artifacts: bool = False,
        max_idle_sec: float | None = DEFAULT_IN_FLIGHT_MAX_IDLE_SEC,
        now_ns: int | None = None,
        current_op: str | None = None,
        current_write_paths: set[str] | None = None,
        current_read_paths: set[str] | None = None,
    ) -> list[InFlightPeer]:
        path_filter = set(paths) if paths is not None else None
        cutoff_ns: int | None = None
        if max_idle_sec is not None:
            ref_ns = int(now_ns) if now_ns is not None else time.time_ns()
            cutoff_ns = ref_ns - int(float(max_idle_sec) * 1_000_000_000)

        cycle_col = "c.draft_cycle_id" if self.store.has_changes_draft_cycle_id() else "NULL AS draft_cycle_id"
        if include_artifacts:
            rows = self.db.execute(
                f"""
                SELECT c.session, s.worker_id, c.path, c.version AS version_id, c.base,
                       {cycle_col}, v.mode, v.tier, v.mtime_ns
                FROM changes c
                JOIN sessions s ON s.id = c.session
                JOIN versions v ON v.id = c.version
                WHERE s.status = 'active' AND c.session != ? AND c.path != '/'
                ORDER BY v.mtime_ns DESC, c.session ASC, c.path ASC
                """,
                (self.session,),
            ).fetchall()
        else:
            rows = self.db.execute(
                f"""
                SELECT c.session, s.worker_id, c.path, c.version AS version_id, c.base,
                       {cycle_col}, v.mode, v.tier, v.mtime_ns
                FROM changes c
                JOIN sessions s ON s.id = c.session
                JOIN versions v ON v.id = c.version
                WHERE s.status = 'active' AND c.session != ? AND c.path != '/'
                  AND v.tier = ?
                ORDER BY v.mtime_ns DESC, c.session ASC, c.path ASC
                """,
                (self.session, int(Tier.SOURCE)),
            ).fetchall()

        if not rows:
            return []

        idle_sids = self.store.idle_sessions()
        policy = self.store.resolve_policy(self.session)
        filtered_rows: list[sqlite3.Row] = []
        for r in rows:
            if str(r["session"]) in idle_sids:
                continue
            mode = int(r["mode"])
            if mode and stat.S_ISDIR(mode):
                continue
            if cutoff_ns is not None and int(r["mtime_ns"]) < cutoff_ns:
                continue
            rel = str(r["path"])
            if policy.is_shared(rel, mode=(mode if mode else (stat.S_IFREG | 0o644))):
                continue
            if path_filter is not None and rel not in path_filter:
                continue
            filtered_rows.append(r)

        if not filtered_rows:
            return []

        trunk_dirs = self._trunk_dirs_in_tx()
        matched_paths = [str(r["path"]) for r in filtered_rows]
        self_drafts, self_reads = self._self_touch_state_for_paths_in_tx(matched_paths)

        vids = [int(r["version_id"]) for r in filtered_rows]
        sem_map = self.store.get_version_semantics(vids)
        peers: list[InFlightPeer] = []

        for r in filtered_rows:
            mode = int(r["mode"])
            rel = str(r["path"])
            sem = sem_map.get(int(r["version_id"]))
            sym_tokens = format_symbol_tokens(sem)
            action = "deleting" if mode == 0 else ("creating" if r["base"] is None else "editing")
            is_tier_a = (r["base"] is not None) or (parent_path(rel) in trunk_dirs)
            peer_tier = "A" if is_tier_a else "B"
            raw_cycle = r["draft_cycle_id"]
            cycle_id = str(raw_cycle) if raw_cycle is not None and str(raw_cycle).strip() else None

            is_self_writing = (
                rel in self_drafts
                or (current_write_paths is not None and rel in current_write_paths)
                or current_op == "write"
            )
            is_self_reading = (
                rel in self_reads
                or (current_read_paths is not None and rel in current_read_paths)
                or current_op == "read"
            )
            if is_self_writing:
                collision_kind: str | None = "both_writing"
            elif is_self_reading:
                collision_kind = "read_then_peer_write"
            else:
                collision_kind = None

            peers.append(
                InFlightPeer(
                    session_id=str(r["session"]),
                    worker_id=str(r["worker_id"]) if r["worker_id"] else None,
                    author_label=short_session_label(str(r["session"]), r["worker_id"]),
                    path=rel,
                    action=action,
                    symbols=sym_tokens,
                    changed_lines=sem.changed_lines if sem is not None else None,
                    mtime_ns=int(r["mtime_ns"]),
                    tier=peer_tier,
                    draft_cycle_id=cycle_id,
                    collision_kind=collision_kind,
                )
            )

        def _collision_rank(ck: str | None) -> int:
            if ck == "both_writing":
                return 0
            if ck == "read_then_peer_write":
                return 1
            return 2

        peers.sort(
            key=lambda p: (
                0 if p.tier == "A" else 1,
                _collision_rank(p.collision_kind),
                -p.mtime_ns,
                p.path,
                p.session_id,
            )
        )
        return peers

    def in_flight_peers(
        self,
        paths: Iterable[str] | None = None,
        *,
        include_artifacts: bool = False,
        max_idle_sec: float | None = DEFAULT_IN_FLIGHT_MAX_IDLE_SEC,
        now_ns: int | None = None,
    ) -> list[InFlightPeer]:
        """Return read-only metadata for active peers with recent unpublished drafts (ZERO draft content leak).

        Filters to Tier 1 (`Tier.SOURCE`) drafts by default and enforces a 30-minute active window
        (`max_idle_sec = 1800`). Classifies peers symmetrically with `DEAD_END` trunk-scope gating
        (zero directory hardcoding) into:
        - Tier A: (a) editing/deleting an existing trunk file (`base IS NOT NULL`), or
          (b) creating a file whose parent directory exists in trunk `history` (including workspace root).
        - Tier B: creating a file in a new unpublished private directory outside trunk dirs.
        Distinguishes `both_writing` vs `read_then_peer_write` (or `None` when untouched locally)
        and exposes `draft_cycle_id` for per-cycle deduplication.
        """
        return self._in_flight_peers_in_tx(
            paths=paths,
            include_artifacts=include_artifacts,
            max_idle_sec=max_idle_sec,
            now_ns=now_ns,
        )

    def _session_touched_paths(self, extra_paths: Iterable[str] = ()) -> set[str]:
        touched = {p for p in extra_paths if p and p != "/"}
        try:
            for (p,) in self.db.execute("SELECT DISTINCT path FROM named_touches WHERE session=?", (self.session,)):
                touched.add(str(p))
        except sqlite3.OperationalError:
            pass
        for (p,) in self.db.execute("SELECT DISTINCT path FROM changes WHERE session=?", (self.session,)):
            if p != "/":
                touched.add(str(p))
        for (p,) in self.db.execute(
            """
            SELECT DISTINCT r.path FROM pf_activity_reads r
            JOIN activities a ON a.act_id = r.act_id
            WHERE a.session_id = ?
            UNION
            SELECT DISTINCT w.path FROM pf_activity_writes w
            JOIN activities a ON a.act_id = w.act_id
            WHERE a.session_id = ?
            """,
            (self.session, self.session),
        ):
            if p != "/":
                touched.add(str(p))
        return touched

    def peer_overlapping_updates(
        self,
        touched_paths: Iterable[str] | None = None,
    ) -> tuple[list[PeerUpdateSummary], int]:
        """Return unsynced peer trunk updates matching touched paths or Tier A derived upstream reads + other count."""
        sess = self.store.session(self.session)
        basis = int(sess["basis"])
        touched = set(touched_paths) if touched_paths is not None else self._session_touched_paths()

        local_cols = self.store.version_handle_cols("local", prefix="local_")
        rows = self.db.execute(
            f"""
            WITH latest AS (
                SELECT path, MAX(publication) AS pub
                FROM history
                WHERE publication > ?
                GROUP BY path
            )
            SELECT v.*, l.pub AS publication, p.session AS pub_session, s.worker_id,
                   p.reason, h.note AS public_note, fn.note AS file_note,
                   local.version AS local_version, {local_cols},
                   (
                       SELECT version FROM history
                       WHERE path = h.path AND publication < l.pub
                       ORDER BY publication DESC LIMIT 1
                   ) AS prev_vid
            FROM latest l
            JOIN history h ON h.path = l.path AND h.publication = l.pub
            JOIN publications p ON p.id = l.pub
            JOIN versions v ON v.id = h.version
            LEFT JOIN sessions s ON s.id = p.session
            LEFT JOIN file_notes fn ON fn.version = v.id AND fn.session = p.session
            LEFT JOIN nodes n ON n.session = ? AND n.path = h.path
            LEFT JOIN versions local ON local.id = n.version
            WHERE p.session IS NOT NULL AND p.session != ? AND h.path != '/'
            ORDER BY h.path ASC
            """,
            (basis, self.session, self.session),
        ).fetchall()

        policy = self.store.resolve_policy(self.session)
        non_dir_rows = [
            r
            for r in rows
            if not (int(r["mode"]) and stat.S_ISDIR(int(r["mode"])))
            and not policy.is_shared(
                str(r["path"]),
                mode=(int(r["mode"]) if int(r["mode"]) else (stat.S_IFREG | 0o644)),
            )
        ]
        if not non_dir_rows:
            return [], 0

        from .staleness import StalenessEngine

        upstream_by_art = StalenessEngine(self.store, self.session).live_artifact_upstream_reads(tier_a_only=True)
        artifact_upstream_paths: set[str] = set()
        for ups in upstream_by_art.values():
            artifact_upstream_paths.update(ups)

        sem_map = self.store.get_version_semantics([int(r["id"]) for r in non_dir_rows])

        path_matches: list[PeerUpdateSummary] = []
        upstream_matches: list[PeerUpdateSummary] = []
        other_count = 0
        for r in non_dir_rows:
            rel = str(r["path"])
            vid = int(r["id"])
            sem = sem_map.get(vid)
            path_match = rel in touched
            upstream_match = (not path_match) and (rel in artifact_upstream_paths)
            if not path_match and not upstream_match:
                other_count += 1
                continue

            if sem is not None:
                changed_lines = sem.changed_lines
                syms = format_symbol_tokens(sem)
            else:
                prev_row = (
                    self.db.execute("SELECT * FROM versions WHERE id=?", (int(r["prev_vid"]),)).fetchone()
                    if r["prev_vid"] is not None
                    else None
                )
                if r["prev_vid"] is not None and prev_row is None:
                    changed_lines = "unavailable"
                elif int(r["tier"]) == int(Tier.ARTIFACT):
                    # Status reports metadata only. Do not load large CAS objects to count lines.
                    changed_lines = "tier2"
                else:
                    try:
                        _, changed_lines = self.delta(prev_row, r)
                    except HistoryError:
                        changed_lines = "unavailable"
                syms = ()
            notes = list(dict.fromkeys(v for v in (r["file_note"], r["public_note"]) if v))
            summary = PeerUpdateSummary(
                path=rel,
                peer_handle=self.store.format_row_handle(r, path=rel),
                local_handle=(
                    self.store.format_row_handle(
                        r,
                        path=rel,
                        version_col="local_version",
                        trunk_col="local_trunk_version",
                        draft_col="local_draft_seq",
                    )
                    if r["local_version"] is not None
                    else None
                ),
                author_label=short_session_label(str(r["pub_session"]), r["worker_id"]),
                publication=int(r["publication"]),
                changed_lines=changed_lines,
                symbols=syms,
                reason=str(r["reason"] or ""),
                note=" | ".join(notes) if notes else None,
                matched_by="path" if path_match else "artifact_upstream",
                overlapping_symbols=(),
            )
            if path_match:
                path_matches.append(summary)
            else:
                upstream_matches.append(summary)

        upstream_matches.sort(key=lambda s: (-s.publication, s.path))
        return [*path_matches, *upstream_matches], other_count

    # ------------------------------------------------------------------
    # High-SNR Passive Reminder Gatekeeper (`pf_context`)
    # ------------------------------------------------------------------

    def mark_notices_selected(
        self,
        pending: list[dict[str, Any]],
        *,
        logical_id: str | None = None,
        attempt_id: int | None = None,
    ) -> None:
        """Transition generated notices selected into an outbound LLM payload to `selected_for_request`."""
        _ = attempt_id
        if self.store._read_only or not pending:
            return
        passive_keys: list[tuple[str, str, str, str | None, str | None]] = []
        for group in pending:
            if group.get("session") != self.session:
                continue
            channel = str(group.get("channel") or "pf_context")
            if channel == "stale_notice":
                if not group.get("sha256") or not group.get("in_request"):
                    continue
                # An explicit query in the same shell can have staged the same target
                # last, even if its stdout was redirected. Rebind to the surviving RPC.
                (eid,) = group["event_ids"]
                targets = [
                    (t["target_key"], t["basis_act_id"], t["drift_fingerprint"], t["drifts"]) for t in group["targets"]
                ]
                self.store.record_stale_notice_targets(
                    self.session,
                    eid,
                    targets,
                    attempt_id=group["attempt_id"],
                    logical_id=logical_id,
                    call_id=group.get("call_id"),
                    delivery_state=str(NoticeDeliveryState.SELECTED_FOR_REQUEST),
                )
                self.store.mark_stale_notices_selected([eid], logical_id=logical_id, call_id=group.get("call_id"))
            else:
                grp_lid = group.get("logical_id") or logical_id
                grp_cid = group.get("call_id")
                for kind, key in group.get("keys") or ():
                    eid = stable_passive_notice_event_id(self.session, str(kind), str(key))
                    passive_keys.append((str(kind), str(key), eid, grp_lid, grp_cid))
        if passive_keys and self.store.has_notice_delivery_state_columns():
            with self.store.transaction(invalidate_meta=False):
                for kind, key, eid, grp_lid, grp_cid in passive_keys:
                    self.db.execute(
                        """
                        UPDATE pf_notice_deliveries
                        SET delivery_state = ?,
                            event_id = COALESCE(event_id, ?),
                            logical_id = COALESCE(?, logical_id),
                            call_id = COALESCE(?, call_id)
                        WHERE session = ? AND kind = ? AND target_key = ?
                          AND COALESCE(delivery_state, 'generated') = 'generated'
                        """,
                        (
                            str(NoticeDeliveryState.SELECTED_FOR_REQUEST),
                            eid,
                            grp_lid or None,
                            grp_cid or None,
                            self.session,
                            kind,
                            key,
                        ),
                    )

    def confirm_notices(self, pending: list[dict[str, Any]]) -> None:
        """Atomically confirm notices `delivered` after an `ok` LLM turn (idempotent across crash/retry)."""
        if self.store._read_only or not pending:
            return
        now_ns = time.time_ns()
        stale_groups: list[tuple[list[str], str | None, str | None]] = []
        passive_groups: list[dict[str, Any]] = []
        for group in pending:
            if group.get("session") != self.session:
                continue
            channel = str(group.get("channel") or "pf_context")
            if channel == "stale_notice":
                eids = [str(e) for e in (group.get("event_ids") or ()) if e]
                if eids and group.get("sha256") and group.get("in_request"):
                    stale_groups.append((eids, group.get("logical_id"), group.get("call_id")))
            else:
                passive_groups.append(group)
        for eids, grp_lid, grp_cid in stale_groups:
            self.store.confirm_stale_notices_delivered(
                eids,
                logical_id=grp_lid,
                call_id=grp_cid,
                delivered_at_ns=now_ns,
            )
        if passive_groups:
            with self.store.transaction(invalidate_meta=False):
                for group in passive_groups:
                    sha = hashlib.sha256(str(group.get("text") or "").encode("utf-8")).hexdigest()
                    for kind, key in group.get("keys") or ():
                        self._claim_notice_delivery_in_tx(
                            PassiveNoticeKind(kind),
                            str(key),
                            logical_id=group.get("logical_id"),
                            call_id=group.get("call_id"),
                            notice_sha256=sha,
                            delivery_state=NoticeDeliveryState.DELIVERED,
                            delivered_at_ns=now_ns,
                        )

    def _is_notice_delivered_in_tx(self, kind: PassiveNoticeKind, target_key: str) -> bool:
        if self.pending_notices is not None and any(
            str(n.get("channel") or "pf_context") == "pf_context"
            and [str(kind), target_key] in (n.get("keys") or ())
            for n in self.pending_notices
        ):
            return True
        if self.store.has_notice_delivery_state_columns():
            if self.pending_notices is not None:
                row = self.db.execute(
                    """
                    SELECT 1 FROM pf_notice_deliveries
                    WHERE session = ? AND kind = ? AND target_key = ?
                      AND (delivery_state IS NULL OR delivery_state = 'delivered')
                    LIMIT 1
                    """,
                    (self.session, str(kind), target_key),
                ).fetchone()
            else:
                row = self.db.execute(
                    """
                    SELECT 1 FROM pf_notice_deliveries
                    WHERE session = ? AND kind = ? AND target_key = ?
                      AND (delivery_state IS NULL OR delivery_state IN ('generated', 'selected_for_request', 'delivered'))
                    LIMIT 1
                    """,
                    (self.session, str(kind), target_key),
                ).fetchone()
        else:
            row = self.db.execute(
                """
                SELECT 1 FROM pf_notice_deliveries
                WHERE session = ? AND kind = ? AND target_key = ?
                LIMIT 1
                """,
                (self.session, str(kind), target_key),
            ).fetchone()
        return row is not None

    def _claim_notice_delivery_in_tx(
        self,
        kind: PassiveNoticeKind,
        target_key: str,
        *,
        logical_id: str | None = None,
        call_id: str | None = None,
        notice_sha256: str | None = None,
        delivery_state: str | NoticeDeliveryState = NoticeDeliveryState.GENERATED,
        event_id: str | None = None,
        delivered_at_ns: int | None = None,
    ) -> str | None:
        if self.store._read_only:
            return None
        eff_event_id = event_id or stable_passive_notice_event_id(self.session, kind, target_key)
        eff_state = str(delivery_state)
        if self.store.has_notice_delivery_state_columns():
            existing = self.db.execute(
                """
                SELECT event_id, delivery_state
                FROM pf_notice_deliveries
                WHERE session = ? AND kind = ? AND target_key = ?
                LIMIT 1
                """,
                (self.session, str(kind), target_key),
            ).fetchone()
            if existing is not None:
                prev_state = existing["delivery_state"]
                prev_eid = str(existing["event_id"] or "") or eff_event_id
                if prev_state is None or str(prev_state) == str(NoticeDeliveryState.DELIVERED):
                    if eff_state == str(NoticeDeliveryState.DELIVERED) and prev_state is None:
                        self.db.execute(
                            """
                            UPDATE pf_notice_deliveries
                            SET event_id = COALESCE(event_id, ?),
                                delivery_state = ?,
                                delivered_at_ns = COALESCE(delivered_at_ns, ?)
                            WHERE session = ? AND kind = ? AND target_key = ?
                            """,
                            (
                                prev_eid,
                                eff_state,
                                delivered_at_ns or time.time_ns(),
                                self.session,
                                str(kind),
                                target_key,
                            ),
                        )
                    return prev_eid if eff_state == str(NoticeDeliveryState.DELIVERED) else None
                self.db.execute(
                    """
                    UPDATE pf_notice_deliveries
                    SET delivered_at = ?,
                        logical_id = COALESCE(?, logical_id),
                        call_id = COALESCE(?, call_id),
                        notice_sha256 = COALESCE(?, notice_sha256),
                        event_id = ?,
                        delivery_state = ?,
                        delivered_at_ns = COALESCE(delivered_at_ns, ?)
                    WHERE session = ? AND kind = ? AND target_key = ?
                    """,
                    (
                        _utc_now_iso(),
                        logical_id or None,
                        call_id or None,
                        notice_sha256 or None,
                        prev_eid,
                        eff_state,
                        delivered_at_ns,
                        self.session,
                        str(kind),
                        target_key,
                    ),
                )
                return prev_eid
            self.db.execute(
                """
                INSERT INTO pf_notice_deliveries(
                    session, kind, target_key, delivered_at, logical_id, call_id, notice_sha256,
                    event_id, delivery_state, delivered_at_ns
                )
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.session,
                    str(kind),
                    target_key,
                    _utc_now_iso(),
                    logical_id or None,
                    call_id or None,
                    notice_sha256 or None,
                    eff_event_id,
                    eff_state,
                    delivered_at_ns,
                ),
            )
            return eff_event_id

        cur = self.db.execute(
            """
            INSERT OR IGNORE INTO pf_notice_deliveries(
                session, kind, target_key, delivered_at, logical_id, call_id, notice_sha256
            )
            VALUES(?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.session,
                str(kind),
                target_key,
                _utc_now_iso(),
                logical_id or None,
                call_id or None,
                notice_sha256 or None,
            ),
        )
        return eff_event_id if cur.rowcount else None

    def _query_latest_trunk_pub_in_tx(self, path: str) -> sqlite3.Row | None:
        """Query the global latest trunk publication for `path` (regardless of author session)."""
        return self.db.execute(
            """
            SELECT v.*, h.publication, h.note AS public_note, p.session AS pub_session,
                   p.reason, s.worker_id, fn.note AS file_note,
                   (
                       SELECT version FROM history
                       WHERE path = h.path AND publication < h.publication
                       ORDER BY publication DESC LIMIT 1
                   ) AS prev_vid
            FROM history h
            JOIN publications p ON p.id = h.publication
            JOIN versions v ON v.id = h.version
            LEFT JOIN sessions s ON s.id = p.session
            LEFT JOIN file_notes fn ON fn.version = v.id AND fn.session = p.session
            WHERE h.path = ?
            ORDER BY h.publication DESC
            LIMIT 1
            """,
            (path,),
        ).fetchone()

    @staticmethod
    def _inline_file_note_claim_keys(
        path: str,
        vid: int,
        explicit_notes: Sequence[str],
    ) -> tuple[tuple[PassiveNoticeKind, str], ...]:
        if not explicit_notes:
            return ()
        keys: list[tuple[PassiveNoticeKind, str]] = []
        seen: set[str] = set()
        combined = " | ".join(explicit_notes)
        for text in (combined, *explicit_notes):
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
            k = f"{path}:{vid}:{digest}"
            if k not in seen:
                seen.add(k)
                keys.append((PassiveNoticeKind.FILE_NOTE, k))
        return tuple(keys)

    def _collect_artifact_upstream_candidates_in_tx(
        self,
        upstream_details: Mapping[str, Any],
        *,
        basis: int,
        order_counter: list[int],
    ) -> list[_PendingNotice]:
        """Build Priority 6 `peer_update` notices ordered by ascending `(scope_rank, artifact_path)`."""
        if not upstream_details:
            return []

        def _next_order() -> int:
            val = order_counter[0]
            order_counter[0] += 1
            return val

        ordered_infos = sorted(
            upstream_details.values(),
            key=lambda info: (int(info.scope_rank), str(info.artifact_path)),
        )
        candidates: list[_PendingNotice] = []
        claimed_up_paths: set[str] = set()
        pub_cache: dict[str, sqlite3.Row | None] = {}

        policy = self.store.resolve_policy(self.session)
        for info in ordered_infos:
            art_path = str(info.artifact_path)
            for up_path in info.upstream_reads:
                if up_path in claimed_up_paths:
                    continue
                if policy.is_shared(up_path):
                    claimed_up_paths.add(up_path)
                    continue
                if up_path not in pub_cache:
                    pub_cache[up_path] = self._query_latest_trunk_pub_in_tx(up_path)
                up_pub = pub_cache[up_path]
                if (
                    up_pub is None
                    or up_pub["pub_session"] is None
                    or str(up_pub["pub_session"]) == self.session
                ):
                    claimed_up_paths.add(up_path)
                    continue
                up_pub_id = int(up_pub["publication"])
                if up_pub_id <= basis:
                    claimed_up_paths.add(up_path)
                    continue
                up_vid = int(up_pub["id"])
                up_key = f"{up_path}:{up_vid}"
                if self._is_notice_delivered_in_tx(PassiveNoticeKind.PEER_UPDATE, up_key):
                    claimed_up_paths.add(up_path)
                    continue
                claimed_up_paths.add(up_path)
                up_handle = self.store.format_row_handle(up_pub, path=up_path)
                up_author = short_session_label(str(up_pub["pub_session"]), up_pub["worker_id"])
                up_notes = list(dict.fromkeys(v for v in (up_pub["file_note"], up_pub["public_note"]) if v))
                up_reason = str(up_pub["reason"] or "").strip()
                up_msg = " | ".join(up_notes) if up_notes else up_reason
                note_suffix = f' | "{_compact_note(up_msg, 120)}"' if up_msg else ""
                up_inline_keys = self._inline_file_note_claim_keys(up_path, up_vid, up_notes)
                line = (
                    f"! peer update: {up_handle} [{up_author}, pub #{up_pub_id}] "
                    f"upstream of {art_path}{note_suffix} (pf sync; pf show {up_handle})"
                )
                candidates.append(
                    _PendingNotice(
                        priority=6,
                        order=_next_order(),
                        notice=PassiveNotice(
                            kind=PassiveNoticeKind.PEER_UPDATE,
                            path=up_path,
                            line=line,
                            metadata={
                                "peer_handle": up_handle,
                                "author": str(up_pub["pub_session"]),
                                "author_label": up_author,
                                "publication": up_pub_id,
                                "matched_by": "artifact_upstream",
                                "trigger_path": art_path,
                                "artifact_path": art_path,
                                "note": up_msg or None,
                            },
                        ),
                        delivery_key=(PassiveNoticeKind.PEER_UPDATE, up_key),
                        extra_claim_keys=up_inline_keys,
                    )
                )
        return candidates

    def _collect_batch_in_flight_candidates_in_tx(
        self,
        paths: Sequence[str],
        *,
        order_counter: list[int],
        current_op: str | None = None,
        current_write_paths: set[str] | None = None,
        current_read_paths: set[str] | None = None,
    ) -> list[_PendingNotice]:
        """Collect Priority 2 `in_flight` notices across `paths`, aggregating per `(peer, collision_kind)`.

        Aggregation affects display only; all underlying read/touch edges are preserved untouched,
        and every path in an aggregated group binds its cycle-keyed delivery key so re-running a
        bulk read within the same draft cycles emits zero repeats while any newly started cycle re-arms.
        """
        if not paths:
            return []

        def _next_order() -> int:
            val = order_counter[0]
            order_counter[0] += 1
            return val

        active_peers = self._in_flight_peers_in_tx(
            paths=paths,
            max_idle_sec=DEFAULT_IN_FLIGHT_MAX_IDLE_SEC,
            current_op=current_op,
            current_write_paths=current_write_paths,
            current_read_paths=current_read_paths,
        )
        undelivered: list[InFlightPeer] = []
        for peer in active_peers:
            if peer.tier != "A":
                continue
            if self._is_notice_delivered_in_tx(PassiveNoticeKind.IN_FLIGHT, peer.delivery_key()):
                continue
            undelivered.append(peer)

        if not undelivered:
            return []

        grouped: dict[tuple[str, str], list[InFlightPeer]] = {}
        for peer in undelivered:
            ck = peer.collision_kind or "read_then_peer_write"
            grouped.setdefault((peer.session_id, ck), []).append(peer)

        def _group_sort_key(item: tuple[tuple[str, str], list[InFlightPeer]]) -> tuple[int, int, str]:
            (_sid, ck), group = item
            c_rank = 0 if ck == "both_writing" else 1
            max_mtime = max(p.mtime_ns for p in group)
            return (c_rank, -max_mtime, group[0].author_label)

        candidates: list[_PendingNotice] = []
        for (_sid, ck), group in sorted(grouped.items(), key=_group_sort_key):
            if len(group) == 1:
                peer = group[0]
                candidates.append(
                    _PendingNotice(
                        priority=2,
                        order=_next_order(),
                        notice=PassiveNotice(
                            kind=PassiveNoticeKind.IN_FLIGHT,
                            path=peer.path,
                            line=peer.format_one_line(),
                            metadata=peer.to_dict(),
                        ),
                        delivery_key=(PassiveNoticeKind.IN_FLIGHT, peer.delivery_key()),
                    )
                )
                continue

            first = group[0]
            actions = {p.action for p in group}
            agg_action = next(iter(actions)) if len(actions) == 1 else "modifying"
            shown_paths = [_elide_display_path(p.path, max_len=48) for p in group[:2]]
            if len(group) > 2:
                shown_paths.append(f"+{len(group) - 2} more; pf status")
            sample_str = ", ".join(shown_paths)
            line = (
                f"! in-flight: {first.author_label} {agg_action} {len(group)} files "
                f"({sample_str}) [{ck}; unpublished drafts]"
            )
            keys = [p.delivery_key() for p in group]
            candidates.append(
                _PendingNotice(
                    priority=2,
                    order=_next_order(),
                    notice=PassiveNotice(
                        kind=PassiveNoticeKind.IN_FLIGHT,
                        path=first.path,
                        line=line,
                        metadata={
                            "session_id": first.session_id,
                            "worker_id": first.worker_id,
                            "author_label": first.author_label,
                            "action": agg_action,
                            "path": first.path,
                            "paths": [p.path for p in group],
                            "count": len(group),
                            "collision_kind": ck,
                            "draft_cycle_ids": [p.draft_cycle_id for p in group],
                            "tier": "A",
                            "aggregated": True,
                        },
                    ),
                    delivery_key=(PassiveNoticeKind.IN_FLIGHT, keys[0]),
                    extra_claim_keys=tuple((PassiveNoticeKind.IN_FLIGHT, k) for k in keys[1:]),
                )
            )
        return candidates

    def _collect_touch_candidates_in_tx(
        self,
        path: str,
        *,
        op: str = "read",
        record_touch: bool = True,
        order_counter: list[int],
        include_in_flight: bool = True,
        include_artifact_upstream: bool = True,
        pending_touches: list[tuple[str, int]] | None = None,
    ) -> list[_PendingNotice]:
        """Collect all eligible passive-notice candidates for `path` WITHOUT writing to SQLite."""
        if path != "/" and self.store.resolve_policy(self.session).is_shared(path):
            return []
        candidates: list[_PendingNotice] = []

        def _next_order() -> int:
            val = order_counter[0]
            order_counter[0] += 1
            return val

        sess = self.store.session(self.session)
        basis = int(sess["basis"])

        local_row = self.db.execute(
            """
            SELECT v.*, c.base AS local_base_id
            FROM nodes n
            JOIN versions v ON v.id = n.version
            LEFT JOIN changes c ON c.session = n.session AND c.path = n.path
            WHERE n.session = ? AND n.path = ?
            """,
            (self.session, path),
        ).fetchone()
        if record_touch and local_row is not None and pending_touches is not None:
            vid = int(local_row["id"])
            already_touched = (
                self.db.execute(
                    "SELECT 1 FROM named_touches WHERE session = ? AND path = ? AND version = ?",
                    (self.session, path, vid),
                ).fetchone()
                is not None
            )
            if not already_touched:
                pending_touches.append((path, vid))

        # ------------------------------------------------------------------
        # Priority 1 — Channel 1 Branch A: Conflict rescue (live `pf_conflicts`)
        # ------------------------------------------------------------------
        try:
            conflict_row = self.db.execute(
                "SELECT path, work, peer, detail FROM pf_conflicts WHERE session = ? AND path = ?",
                (self.session, path),
            ).fetchone()
        except sqlite3.OperationalError:
            conflict_row = None

        if conflict_row is not None:
            detail = json.loads(conflict_row["detail"]) if conflict_row["detail"] else {}
            kind = str(detail.get("kind") or "conflict")
            draft_h = detail.get("draft") or "absent"
            public_h = detail.get("public") or "absent"
            peer_info = detail.get("peer") or {}
            author_label = peer_info.get("author_label") or "peer"
            peer_vid = conflict_row["peer"]
            dedupe_key = f"conflict:{path}:{peer_vid if peer_vid is not None else 'none'}"
            if not self._is_notice_delivered_in_tx(PassiveNoticeKind.PEER_UPDATE, dedupe_key):
                action_hint = (
                    "pf status / pf sync --theirs / pf sync --ours / pf publish --ours"
                    if kind in ("artifact", "binary")
                    else "pf status / pf sync --theirs / pf discard / pf publish"
                )
                line = (
                    f"! conflict: {path} [{kind}] draft={draft_h} vs public={public_h} "
                    f"[{author_label}] ({action_hint})"
                )
                candidates.append(
                    _PendingNotice(
                        priority=1,
                        order=_next_order(),
                        notice=PassiveNotice(
                            kind=PassiveNoticeKind.PEER_UPDATE,
                            path=path,
                            line=line,
                            metadata={
                                "is_conflict": True,
                                "conflict_kind": kind,
                                "draft": detail.get("draft"),
                                "public": detail.get("public"),
                                "author": peer_info.get("author"),
                                "author_label": author_label,
                                "publication": peer_info.get("publication"),
                                "peer_version_id": peer_vid,
                            },
                        ),
                        delivery_key=(PassiveNoticeKind.PEER_UPDATE, dedupe_key),
                    )
                )

        # ------------------------------------------------------------------
        # Priority 2 — Channel 3: Same-path `in_flight` (30m active window, ZERO draft leak)
        # ------------------------------------------------------------------
        if include_in_flight:
            active_peers = self._in_flight_peers_in_tx(
                paths=[path],
                max_idle_sec=DEFAULT_IN_FLIGHT_MAX_IDLE_SEC,
                current_op=op,
            )
            for peer in active_peers:
                if peer.tier != "A":
                    continue
                inf_key = peer.delivery_key()
                if self._is_notice_delivered_in_tx(PassiveNoticeKind.IN_FLIGHT, inf_key):
                    continue
                candidates.append(
                    _PendingNotice(
                        priority=2,
                        order=_next_order(),
                        notice=PassiveNotice(
                            kind=PassiveNoticeKind.IN_FLIGHT,
                            path=peer.path,
                            line=peer.format_one_line(),
                            metadata=peer.to_dict(),
                        ),
                        delivery_key=(PassiveNoticeKind.IN_FLIGHT, inf_key),
                    )
                )

        # ------------------------------------------------------------------
        # Priority 3 & 4 — Channel 1 Branch B: Same-path unsynced `peer_update` + explicit `file_note`
        # Query global latest trunk publication for `path` first (no `p.session != ?` filter).
        # ------------------------------------------------------------------
        latest_pub = self._query_latest_trunk_pub_in_tx(path)
        inline_note_keys_in_touch: set[tuple[PassiveNoticeKind, str]] = set()
        if (
            latest_pub is not None
            and latest_pub["pub_session"] is not None
            and str(latest_pub["pub_session"]) != self.session
        ):
            peer_vid = int(latest_pub["id"])
            peer_pub_id = int(latest_pub["publication"])
            peer_handle = self.store.format_row_handle(latest_pub, path=path)
            author_label = short_session_label(str(latest_pub["pub_session"]), latest_pub["worker_id"])
            explicit_notes = list(dict.fromkeys(v for v in (latest_pub["file_note"], latest_pub["public_note"]) if v))
            reason_text = str(latest_pub["reason"] or "").strip()

            peer_update_key = f"{path}:{peer_vid}"
            peer_update_queued = False
            if (
                conflict_row is None
                and peer_pub_id > basis
                and not self._is_notice_delivered_in_tx(PassiveNoticeKind.PEER_UPDATE, peer_update_key)
            ):
                inline_claim_keys = self._inline_file_note_claim_keys(path, peer_vid, explicit_notes)
                inline_note_keys_in_touch.update(inline_claim_keys)
                note_msg = " | ".join(explicit_notes) if explicit_notes else reason_text
                note_suffix = f' | "{_compact_note(note_msg, 160)}"' if note_msg else ""

                is_binary_or_artifact = self._is_artifact_or_binary_row(latest_pub)
                if is_binary_or_artifact:
                    sem = None
                    size_label = _format_compact_size(int(latest_pub["size"]))
                    line = (
                        f"! peer update: {peer_handle} [{author_label}, pub #{peer_pub_id}] "
                        f"[artifact {size_label}, by {author_label}]{note_suffix} (pf show {peer_handle})"
                    )
                else:
                    sem = self.store.get_version_semantics([peer_vid]).get(peer_vid)
                    if sem is None and int(latest_pub["tier"]) == int(Tier.SOURCE):
                        prev_row = (
                            self.db.execute("SELECT * FROM versions WHERE id=?", (int(latest_pub["prev_vid"]),)).fetchone()
                            if latest_pub["prev_vid"] is not None
                            else None
                        )
                        sem = self.store.plugins.extract_semantics_bytes(
                            path, self._row_bytes(prev_row), self._row_bytes(latest_pub)
                        )
                    summary = compact_symbol_summary(sem, None)
                    diff_hint = ""
                    if local_row is not None and int(local_row["id"]) != peer_vid:
                        local_handle = self.store.format_row_handle(local_row, path=path)
                        diff_hint = f" (pf diff {local_handle} {peer_handle})"
                    line = (
                        f"! peer update: {peer_handle} [{author_label}, pub #{peer_pub_id}] "
                        f"{summary}{note_suffix}{diff_hint}"
                    )

                candidates.append(
                    _PendingNotice(
                        priority=3,
                        order=_next_order(),
                        notice=PassiveNotice(
                            kind=PassiveNoticeKind.PEER_UPDATE,
                            path=path,
                            line=line,
                            metadata={
                                "peer_handle": peer_handle,
                                "author": str(latest_pub["pub_session"]),
                                "author_label": author_label,
                                "publication": peer_pub_id,
                                "symbols": list(format_symbol_tokens(sem)),
                                "note": note_msg or None,
                                "is_artifact": is_binary_or_artifact,
                            },
                        ),
                        delivery_key=(PassiveNoticeKind.PEER_UPDATE, peer_update_key),
                        extra_claim_keys=inline_claim_keys,
                    )
                )
                peer_update_queued = True

            # Deliver explicit `file_note` on first read of synced/baseline versions (or if peer_update was already delivered).
            if explicit_notes and not peer_update_queued:
                combined_note = " | ".join(explicit_notes)
                note_digest = hashlib.sha256(combined_note.encode("utf-8")).hexdigest()[:12]
                fn_key = f"{path}:{peer_vid}:{note_digest}"
                if not self._is_notice_delivered_in_tx(PassiveNoticeKind.FILE_NOTE, fn_key):
                    line = f'note: {peer_handle} [{author_label}] "{_compact_note(combined_note, 200)}"'
                    candidates.append(
                        _PendingNotice(
                            priority=4,
                            order=_next_order(),
                            notice=PassiveNotice(
                                kind=PassiveNoticeKind.FILE_NOTE,
                                path=path,
                                line=line,
                                metadata={
                                    "peer_handle": peer_handle,
                                    "author": str(latest_pub["pub_session"]),
                                    "author_label": author_label,
                                    "note": combined_note,
                                },
                            ),
                            delivery_key=(PassiveNoticeKind.FILE_NOTE, fn_key),
                        )
                    )

        # Also check explicit peer `file_note` attached to current trunk/baseline version (including seed versions).
        if local_row is not None:
            candidate_vids = [int(local_row["id"])]
            if local_row["local_base_id"] is not None and int(local_row["local_base_id"]) not in candidate_vids:
                candidate_vids.append(int(local_row["local_base_id"]))
            placeholders = ",".join("?" for _ in candidate_vids)
            ver_cols = self.store.version_handle_cols("v", prefix="ver_")
            fn_rows = self.db.execute(
                f"""
                SELECT fn.version, fn.session, fn.note, s.worker_id, v.version AS ver_num, {ver_cols}
                FROM file_notes fn
                JOIN versions v ON v.id = fn.version
                LEFT JOIN sessions s ON s.id = fn.session
                WHERE fn.version IN ({placeholders}) AND fn.session != ?
                """,
                (*candidate_vids, self.session),
            ).fetchall()
            for fnr in fn_rows:
                note_text = str(fnr["note"] or "").strip()
                if not note_text:
                    continue
                note_digest = hashlib.sha256(note_text.encode("utf-8")).hexdigest()[:12]
                target_k = f"{path}:{int(fnr['version'])}:{note_digest}"
                if (PassiveNoticeKind.FILE_NOTE, target_k) in inline_note_keys_in_touch:
                    continue
                if self._is_notice_delivered_in_tx(PassiveNoticeKind.FILE_NOTE, target_k):
                    continue
                author_label = short_session_label(str(fnr["session"]), fnr["worker_id"])
                handle = self.store.format_row_handle(
                    fnr,
                    path=path,
                    version_col="ver_num",
                    trunk_col="ver_trunk_version",
                    draft_col="ver_draft_seq",
                )
                candidates.append(
                    _PendingNotice(
                        priority=4,
                        order=_next_order(),
                        notice=PassiveNotice(
                            kind=PassiveNoticeKind.FILE_NOTE,
                            path=path,
                            line=f'note: {handle} [{author_label}] "{_compact_note(note_text, 200)}"',
                            metadata={
                                "peer_handle": handle,
                                "author": str(fnr["session"]),
                                "author_label": author_label,
                                "note": note_text,
                            },
                        ),
                        delivery_key=(PassiveNoticeKind.FILE_NOTE, target_k),
                    )
                )

        # ------------------------------------------------------------------
        # Priority 5 — Channel 2: Same-path `dead_end` (explicit `-m` only, auto-silenced > 2 trunk advances)
        # ------------------------------------------------------------------
        de_rows = self.db.execute(
            """
            SELECT d.*, s.worker_id
            FROM pf_dead_ends d
            LEFT JOIN sessions s ON s.id = d.session_id
            WHERE d.session_id != ? AND TRIM(d.note) != ''
            ORDER BY d.rowid DESC
            """,
            (self.session,),
        ).fetchall()
        trunk_dirs: set[str] | None = None
        for row in de_rows:
            t_paths = tuple(str(p) for p in (json.loads(row["target_paths"]) if row["target_paths"] else ()))
            if path not in t_paths:
                continue

            from .dead_ends import _row_to_record

            rec = _row_to_record(row)
            if not rec.eligible_for_passive_notice:
                continue
            if is_dead_end_silenced_for_path(self.store, rec, path):
                continue
            if self._is_notice_delivered_in_tx(PassiveNoticeKind.DEAD_END, rec.dead_end_id):
                continue

            # No inference about the reason for a discard from overlapping commands.
            if not self._path_existed_on_trunk_at_in_tx(path, rec.base_pub):
                if trunk_dirs is None:
                    trunk_dirs = self._trunk_dirs_in_tx()
                if parent_path(path) not in trunk_dirs:
                    continue

            author_label = short_session_label(rec.session_id, row["worker_id"])
            path_syms = self._dead_end_symbols_for_path(rec, path, local_row)
            path_label = path if len(rec.target_paths) <= 1 else f"{path} (+{len(rec.target_paths) - 1} files)"
            sym_str = f" ({', '.join(path_syms[:3])})" if path_syms else ""
            line = (
                f'! dead-end {rec.dead_end_id} [{author_label}] {path_label}{sym_str}: '
                f'"{_compact_note(rec.note, 140)}" (pf show {rec.dead_end_id})'
            )
            candidates.append(
                _PendingNotice(
                    priority=5,
                    order=_next_order(),
                    notice=PassiveNotice(
                        kind=PassiveNoticeKind.DEAD_END,
                        path=path,
                        line=line,
                        metadata={
                            "dead_end_id": rec.dead_end_id,
                            "author": rec.session_id,
                            "author_label": author_label,
                            "target_paths": list(rec.target_paths),
                            "touched_symbols": list(path_syms),
                            "last_exit_code": rec.last_exit_code,
                            "note": rec.note,
                        },
                    ),
                    delivery_key=(PassiveNoticeKind.DEAD_END, rec.dead_end_id),
                )
            )

        # ------------------------------------------------------------------
        # Priority 6 — Derived file causal upstream update (OS-level `pf_activity_reads`)
        # ------------------------------------------------------------------
        if (
            include_artifact_upstream
            and local_row is not None
            and stat.S_ISREG(int(local_row["mode"]))
        ):
            mode_val = int(local_row["mode"])
            is_candidate = int(local_row["tier"]) == int(Tier.ARTIFACT) or self.store.resolve_policy(
                self.session
            ).is_derived(path, mode=mode_val)
            if is_candidate:
                has_write_or_open = (
                    self.db.execute(
                        "SELECT 1 FROM pf_activity_writes WHERE path = ? AND version = ? LIMIT 1",
                        (path, int(local_row["id"])),
                    ).fetchone()
                    is not None
                    or self.db.execute(
                        "SELECT 1 FROM activities WHERE session_id = ? AND ended_ns IS NULL LIMIT 1",
                        (self.session,),
                    ).fetchone()
                    is not None
                )
                if has_write_or_open:
                    from .staleness import StalenessEngine

                    upstream_details = StalenessEngine(self.store, self.session).live_artifact_upstream_details(
                        [path],
                        tier_a_only=True,
                    )
                    candidates.extend(
                        self._collect_artifact_upstream_candidates_in_tx(
                            upstream_details,
                            basis=basis,
                            order_counter=order_counter,
                        )
                    )

        return candidates

    def _persist_pending_touches_in_tx(self, pending_touches: Sequence[tuple[str, int]]) -> None:
        """Batch-persist collected `(path, version_id)` touches idempotently inside a write tx."""
        if not pending_touches:
            return
        deduped_rows = list(dict.fromkeys((self.session, path, vid) for path, vid in pending_touches))
        self.db.executemany(
            "INSERT OR IGNORE INTO named_touches(session, path, version) VALUES(?, ?, ?)",
            deduped_rows,
        )

    def _finalize_candidates_in_tx(
        self,
        candidates: Sequence[_PendingNotice],
        *,
        max_lines: int = DEFAULT_MAX_CONTEXT_LINES,
        max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        logical_id: str | None = None,
        call_id: str | None = None,
    ) -> PassiveContextResult:
        """Sort by strict 6-level priority, deduplicate, cap, and claim ONLY rendered deliveries."""
        if not candidates:
            return PassiveContextResult(notices=(), text="")

        ordered = sorted(candidates, key=lambda c: (c.priority, c.order))
        deduped: list[_PendingNotice] = []
        seen_keys: set[tuple[PassiveNoticeKind, str]] = set()
        covered_inline_keys: set[tuple[PassiveNoticeKind, str]] = set()
        for cand in ordered:
            if cand.delivery_key in seen_keys or cand.delivery_key in covered_inline_keys:
                continue
            if self._is_notice_delivered_in_tx(cand.delivery_key[0], cand.delivery_key[1]):
                continue
            seen_keys.add(cand.delivery_key)
            covered_inline_keys.update(cand.extra_claim_keys)
            deduped.append(cand)

        if not deduped:
            return PassiveContextResult(notices=(), text="")

        kept_indices, text = _cap_pf_context_indices(
            [c.notice.line for c in deduped],
            max_lines=max_lines,
            max_chars=max_chars,
        )
        notice_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None
        rendered: list[PassiveNotice] = []
        claimed_keys: list[list[str]] = []
        claimed_event_ids: list[str] = []
        for idx in kept_indices:
            cand = deduped[idx]
            eid = self._claim_notice_delivery_in_tx(
                cand.delivery_key[0],
                cand.delivery_key[1],
                logical_id=logical_id,
                call_id=call_id,
                notice_sha256=notice_sha256,
                delivery_state=NoticeDeliveryState.GENERATED,
            )
            if eid is not None or self.store._read_only:
                claimed_keys.append([str(cand.delivery_key[0]), cand.delivery_key[1]])
                if eid is not None:
                    claimed_event_ids.append(eid)
                for extra_kind, extra_key in cand.extra_claim_keys:
                    extra_eid = self._claim_notice_delivery_in_tx(
                        extra_kind,
                        extra_key,
                        logical_id=logical_id,
                        call_id=call_id,
                        notice_sha256=notice_sha256,
                        delivery_state=NoticeDeliveryState.GENERATED,
                    )
                    claimed_keys.append([str(extra_kind), extra_key])
                    if extra_eid is not None:
                        claimed_event_ids.append(extra_eid)
                rendered.append(cand.notice)

        if self.pending_notices is not None and text and rendered:
            self.pending_notices.append(
                dict(
                    channel="pf_context",
                    session=self.session,
                    logical_id=logical_id,
                    call_id=call_id,
                    text=text,
                    keys=claimed_keys,
                    event_ids=claimed_event_ids,
                )
            )

        return PassiveContextResult(notices=tuple(rendered), text=text)

    def _evaluate_touch_in_tx(
        self,
        path: str,
        *,
        touched_symbols: Sequence[str] = (),
        record_touch: bool = True,
        max_lines: int = DEFAULT_MAX_CONTEXT_LINES,
        max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    ) -> list[PassiveNotice]:
        _ = touched_symbols
        pending_touches: list[tuple[str, int]] = []
        candidates = self._collect_touch_candidates_in_tx(
            path,
            record_touch=record_touch,
            order_counter=[0],
            pending_touches=pending_touches,
        )
        self._persist_pending_touches_in_tx(pending_touches)
        res = self._finalize_candidates_in_tx(candidates, max_lines=max_lines, max_chars=max_chars)
        return list(res.notices)

    def on_file_touch(
        self,
        path: str,
        *,
        op: str = "read",
        touched_symbols: Sequence[str] = (),
        cwd: str = ".",
        record_touch: bool = True,
        max_lines: int = DEFAULT_MAX_CONTEXT_LINES,
        max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        logical_id: str | None = None,
        call_id: str | None = None,
    ) -> PassiveContextResult:
        """Evaluate all high-SNR passive reminder channels when `session` reads or writes `path`."""
        _ = touched_symbols
        norm_op = "write" if str(op or "").strip().lower() == "write" else "read"
        rel = normalize_workspace_path(path, cwd=cwd)
        pending_touches: list[tuple[str, int]] = []
        with self.store.read_transaction():
            candidates = self._collect_touch_candidates_in_tx(
                rel,
                op=norm_op,
                record_touch=record_touch,
                order_counter=[0],
                pending_touches=pending_touches,
            )
        if not pending_touches and not candidates:
            return PassiveContextResult(notices=(), text="")
        with self.store.transaction(invalidate_meta=False):
            self._persist_pending_touches_in_tx(pending_touches)
            return self._finalize_candidates_in_tx(
                candidates,
                max_lines=max_lines,
                max_chars=max_chars,
                logical_id=logical_id,
                call_id=call_id,
            )

    passive_context_for_path = on_file_touch

    def passive_context_for_paths(
        self,
        paths: Sequence[str],
        *,
        op: str = "read",
        write_paths: Iterable[str] | None = None,
        touched_symbols_by_path: Mapping[str, Sequence[str]] | None = None,
        cwd: str = ".",
        record_touch: bool = True,
        max_lines: int = DEFAULT_MAX_CONTEXT_LINES,
        max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        logical_id: str | None = None,
        call_id: str | None = None,
    ) -> PassiveContextResult:
        """Batch-evaluate gated passive notices across multiple touched paths (capture-after-cap)."""
        _ = touched_symbols_by_path
        norm_op = "write" if str(op or "").strip().lower() == "write" else "read"
        norm_paths: list[str] = []
        seen: set[str] = set()
        for p in paths:
            try:
                rel = normalize_workspace_path(p, cwd=cwd)
            except ValueError:
                continue
            if rel not in seen:
                seen.add(rel)
                norm_paths.append(rel)

        if not norm_paths:
            return PassiveContextResult(notices=(), text="")

        norm_write_set: set[str] = set()
        if write_paths is not None:
            for wp in write_paths:
                try:
                    norm_write_set.add(normalize_workspace_path(wp, cwd=cwd))
                except ValueError:
                    continue
        elif norm_op == "write":
            norm_write_set.update(norm_paths)
        norm_read_set = set(norm_paths) - norm_write_set

        pending_touches: list[tuple[str, int]] = []
        all_candidates: list[_PendingNotice] = []
        with self.store.read_transaction():
            order_counter = [0]
            for rel in norm_paths:
                all_candidates.extend(
                    self._collect_touch_candidates_in_tx(
                        rel,
                        op="write" if rel in norm_write_set else "read",
                        record_touch=record_touch,
                        order_counter=order_counter,
                        include_in_flight=False,
                        include_artifact_upstream=False,
                        pending_touches=pending_touches,
                    )
                )

            all_candidates.extend(
                self._collect_batch_in_flight_candidates_in_tx(
                    norm_paths,
                    order_counter=order_counter,
                    current_op=None,
                    current_write_paths=norm_write_set,
                    current_read_paths=norm_read_set,
                )
            )

            # Query Tier A derived upstream details once for the batch (covers Tier 1 [derived] and Tier 2).
            candidate_paths: list[str] = []
            has_any_activity = self.db.execute("SELECT 1 FROM activities LIMIT 1").fetchone() is not None
            if has_any_activity:
                policy = self.store.resolve_policy(self.session)
                for i in range(0, len(norm_paths), 400):
                    chunk = norm_paths[i : i + 400]
                    placeholders = ",".join("?" for _ in chunk)
                    for r in self.db.execute(
                        f"""
                        SELECT n.path, v.tier, v.mode
                        FROM nodes n
                        JOIN versions v ON v.id = n.version
                        WHERE n.session = ? AND n.path IN ({placeholders}) AND v.mode != 0
                        """,
                        (self.session, *chunk),
                    ).fetchall():
                        rel_p = str(r["path"])
                        mode_val = int(r["mode"])
                        if stat.S_ISREG(mode_val) and (
                            int(r["tier"]) == int(Tier.ARTIFACT) or policy.is_derived(rel_p, mode=mode_val)
                        ):
                            candidate_paths.append(rel_p)

            if candidate_paths:
                from .staleness import StalenessEngine

                sess = self.store.session(self.session)
                upstream_details = StalenessEngine(self.store, self.session).live_artifact_upstream_details(
                    candidate_paths,
                    tier_a_only=True,
                )
                all_candidates.extend(
                    self._collect_artifact_upstream_candidates_in_tx(
                        upstream_details,
                        basis=int(sess["basis"]),
                        order_counter=order_counter,
                    )
                )

        if not pending_touches and not all_candidates:
            return PassiveContextResult(notices=(), text="")

        with self.store.transaction(invalidate_meta=False):
            self._persist_pending_touches_in_tx(pending_touches)
            return self._finalize_candidates_in_tx(
                all_candidates,
                max_lines=max_lines,
                max_chars=max_chars,
                logical_id=logical_id,
                call_id=call_id,
            )

    def passive_context_for_activity(
        self,
        act_id: str,
        *,
        record_touch: bool = True,
        max_lines: int = DEFAULT_MAX_CONTEXT_LINES,
        max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        skip_control_plane: bool = True,
        logical_id: str | None = None,
        call_id: str | None = None,
    ) -> PassiveContextResult:
        """Evaluate gated passive notices across non-Tier-3 paths touched by activity `act_id`.

        Reads persisted `pf_activity_writes` and `pf_activity_reads` for `act_id` (scoped to
        `self.session`, prioritizing written paths before read paths) and delegates to
        `passive_context_for_paths()` to preserve all once-per-target `pf_notice_deliveries`
        gating (`peer_update`, `file_note`, `dead_end`, `in_flight`).
        """
        clean_id = (act_id or "").strip()
        if not clean_id:
            return PassiveContextResult(notices=(), text="")
        act_row = self.db.execute(
            "SELECT cmd FROM activities WHERE act_id = ? AND session_id = ?",
            (clean_id, self.session),
        ).fetchone()
        if act_row is None:
            return PassiveContextResult(notices=(), text="")
        if skip_control_plane and is_pure_control_plane_command(str(act_row["cmd"] or "")):
            return PassiveContextResult(notices=(), text="")

        write_rows = self.db.execute(
            """
            SELECT DISTINCT w.path
            FROM pf_activity_writes w
            JOIN versions v ON v.id = w.version
            WHERE w.act_id = ? AND v.tier != ?
            ORDER BY w.path ASC
            """,
            (clean_id, int(Tier.SCRATCH)),
        ).fetchall()
        read_rows = self.db.execute(
            """
            SELECT DISTINCT r.path
            FROM pf_activity_reads r
            JOIN versions v ON v.id = r.version
            WHERE r.act_id = ? AND v.tier != ?
            ORDER BY r.path ASC
            """,
            (clean_id, int(Tier.SCRATCH)),
        ).fetchall()

        written_paths: set[str] = set()
        paths: list[str] = []
        seen: set[str] = set()
        policy = self.store.resolve_policy(self.session)
        for row in write_rows:
            rel = str(row["path"])
            if rel and rel != "/" and rel not in seen and not policy.is_shared(rel):
                seen.add(rel)
                written_paths.add(rel)
                paths.append(rel)
        for row in read_rows:
            rel = str(row["path"])
            if rel and rel != "/" and rel not in seen and not policy.is_shared(rel):
                seen.add(rel)
                paths.append(rel)

        if not paths:
            return PassiveContextResult(notices=(), text="")
        return self.passive_context_for_paths(
            paths,
            write_paths=written_paths,
            record_touch=record_touch,
            max_lines=max_lines,
            max_chars=max_chars,
            logical_id=logical_id,
            call_id=call_id,
        )

    # ------------------------------------------------------------------
    # Host tool hooks (`before_tool` / `after_tool`) for `pf_runner`
    # ------------------------------------------------------------------

    def before_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
        root: str | None = None,
    ) -> tuple[str, str, sqlite3.Row | None] | None:
        if name == "bash":
            raw_cmd = arguments.get("command")
            if not isinstance(raw_cmd, str) or is_pure_control_plane_command(raw_cmd):
                return None
            return ("bash", raw_cmd, None)
        if name not in {"read_file", "edit_file", "write_file", "search_files"}:
            return None
        raw_path = arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        value = raw_path.strip()
        if root:
            clean_root = root.rstrip("/")
            if value.startswith(clean_root + "/"):
                value = value[len(clean_root) + 1 :]
            elif value.startswith("/"):
                return None
        try:
            rel = normalize_workspace_path(str(PurePosixPath(value)))
        except ValueError:
            return None
        row = self.db.execute(
            "SELECT v.* FROM nodes n JOIN versions v ON v.id = n.version WHERE n.session = ? AND n.path = ?",
            (self.session, rel),
        ).fetchone()
        return (name, rel, row)

    def after_tool(
        self,
        touch: tuple[str, str, sqlite3.Row | None] | None,
        receipt: dict[str, Any],
        *,
        logical_id: str | None = None,
        call_id: str | None = None,
    ) -> dict[str, Any]:
        if touch is None or "error" in receipt or receipt.get("timeout"):
            return receipt
        name, rel, _ = touch
        if name == "bash":
            act_id = receipt.get("act_id")
            if not isinstance(act_id, str) or not act_id.strip():
                return receipt
            ctx = self.passive_context_for_activity(act_id, logical_id=logical_id, call_id=call_id)
            if ctx.text:
                return {"pf_context": ctx.text, **receipt}
            return receipt
        if receipt.get("exit_code", 0):
            return receipt
        op = "write" if name in {"edit_file", "write_file"} else "read"
        ctx = self.on_file_touch(rel, op=op, logical_id=logical_id, call_id=call_id)
        if ctx.text:
            return {"pf_context": ctx.text, **receipt}
        return receipt

    # ------------------------------------------------------------------
    # Pending conflicts & recovery status helpers
    # ------------------------------------------------------------------

    def pending_conflicts(self) -> list[dict[str, Any]]:
        try:
            rows = self.db.execute(
                "SELECT path, detail FROM pf_conflicts WHERE session=? ORDER BY path ASC",
                (self.session,),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        policy = self.store.resolve_policy(self.session)
        out: list[dict[str, Any]] = []
        for r in rows:
            rel = str(r["path"])
            if rel != "/" and policy.is_shared(rel):
                continue
            detail = json.loads(r["detail"])
            out.append(detail)
        return out

    def draft_symbol_evolution(self) -> dict[str, dict[str, Any]]:
        """Compute symbol evolution (base -> draft), trunk-dir scope, and explicit derived flag for each draft."""
        evolution: dict[str, dict[str, Any]] = {}
        trunk_dirs = self._trunk_dirs_in_tx()
        policy = self.store.resolve_policy(self.session)
        for d in self.store.drafts(self.session):
            path = str(d["path"])
            if path == "/":
                continue
            vid = int(d["version_id"])
            mode = int(d["mode"])
            if policy.is_shared(path, mode=(mode if mode else (stat.S_IFREG | 0o644))):
                continue
            base_vid = int(d["base_version_id"]) if d["base_version_id"] is not None else None
            parent = parent_path(path)
            in_trunk_dir = (
                (base_vid is not None)
                or ("/" not in path)
                or (parent in trunk_dirs)
                or (parent == "" and "" in trunk_dirs)
            )
            is_explicit_derived = bool(mode) and stat.S_ISREG(mode) and policy.is_explicit_derived(path, mode=mode)
            if int(d["tier"]) != int(Tier.SOURCE):
                evolution[path] = {
                    "changed_lines": f"tier2 ({d['size']}B)",
                    "symbols": [],
                    "in_trunk_dir": in_trunk_dir,
                    "is_explicit_derived": is_explicit_derived,
                }
                continue
            draft_row = self.db.execute("SELECT * FROM versions WHERE id=?", (vid,)).fetchone()
            base_row = (
                self.db.execute("SELECT * FROM versions WHERE id=?", (base_vid,)).fetchone()
                if base_vid is not None
                else None
            )
            sem = self.store.get_version_semantics([vid]).get(vid)
            if sem is None or (draft_row is not None and base_vid != draft_row["previous"]):
                sem = None
                if draft_row is not None and (base_vid is None or base_row is not None):
                    with contextlib.suppress(HistoryError):
                        sem = self.store.plugins.extract_semantics_bytes(
                            path, self._row_bytes(base_row), self._row_bytes(draft_row)
                        )
            evolution[path] = {
                "changed_lines": sem.changed_lines if sem is not None else "unavailable",
                "symbols": list(format_symbol_tokens(sem)),
                "in_trunk_dir": in_trunk_dir,
                "is_explicit_derived": is_explicit_derived,
            }
        return evolution

    def shared_policy_status(self) -> tuple[tuple[str, ...], bool]:
        """Return `(active_trunk_shared_patterns, pending_shared_change_in_draft_pf_toml)`."""
        trunk_policy = self.store.resolve_policy(session=None)
        active_patterns = trunk_policy.shared_patterns

        row = self.db.execute(
            """
            SELECT c.version, v.mode
            FROM changes c
            JOIN versions v ON v.id = c.version
            WHERE c.session = ? AND c.path = ?
            """,
            (self.session, REPO_POLICY_RELPATH),
        ).fetchone()
        if row is None:
            return active_patterns, False

        mode = int(row["mode"])
        base = PolicyEngine(host_task=trunk_policy.host_task_layer)
        if mode == 0:
            return active_patterns, (base.shared_patterns != active_patterns)
        if not stat.S_ISREG(mode):
            return active_patterns, False

        draft_bytes = self.store.read_version_bytes(int(row["version"]))
        try:
            draft_policy = base.with_repo_toml(draft_bytes)
        except (tomllib.TOMLDecodeError, ValueError, UnicodeDecodeError):
            return active_patterns, False
        return active_patterns, (draft_policy.shared_patterns != active_patterns)
