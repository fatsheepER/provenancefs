"""Session-scoped provenance queries, file notes, and high-SNR `pf_context` passive reminder gating.

Implements the four bounded, high-SNR passive reminder channels (`PassiveNoticeKind`):
1. `peer_update` + `file_note`: delivered once at a session's FIRST read or write of
   a file updated on trunk by a peer (with compact symbol summary and author note).
2. `dead_end`: ONLY explicit `-m` notes enter passive reminders (silent discards stay
   query-only); injects a 1-line signpost once when another worker touches the same
   file or an overlapping symbol; auto-silences after the target file advances > 2
   trunk versions via successful `pf publish`.
3. `in_flight` ("施工牌"): read-only pure metadata awareness when reading/writing a
   file or symbol overlapping an active peer's unpublished draft — NEVER leaks
   uncommitted draft bytes, diffs, or draft notes; delivered at most once per
   `(peer, file)` per session.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import shlex
import sqlite3
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from .activity import get_activity
from .contracts import (
    PassiveNoticeKind,
    Tier,
    validate_identifier,
)
from .dead_ends import (
    DeadEndSummary,
    count_dead_ends_for_path,
    get_dead_end,
    is_dead_end_silenced_for_path,
    list_dead_ends,
)
from .publication import normalize_workspace_path
from .reconcile import lineage, short_session_label
from .store import Store, _utc_now_iso

LOG_DEFAULT_LIMIT = 5
TRUNK_LOG_DEFAULT_LIMIT = 10
FILE_NOTE_SHORT_LIMIT = 240
DEFAULT_MAX_CONTEXT_LINES = 8
DEFAULT_MAX_CONTEXT_CHARS = 800
MAX_CROSS_FILE_PEER_UPDATES_PER_TOUCH = 3

_MIN_CROSS_FILE_SYMBOL_LEN = 3
_GENERIC_CROSS_FILE_SYMBOLS = frozenset(
    {
        "main",
        "init",
        "__init__",
        "__new__",
        "__repr__",
        "__str__",
        "__eq__",
        "__hash__",
        "__len__",
        "__iter__",
        "__next__",
        "__enter__",
        "__exit__",
        "__call__",
        "__getattr__",
        "__getitem__",
        "__setitem__",
        "setup",
        "teardown",
        "setUp",
        "tearDown",
    }
)

_DEAD_END_HANDLE_RE = re.compile(r"^d[1-9][0-9]*$")
_ACT_HANDLE_RE = re.compile(r"^a[1-9][0-9]*$")
_VER_NUM_RE = re.compile(r"^[1-9][0-9]*$")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_CONTROL_PLANE_PF_SUBCMDS = frozenset(
    {
        "status",
        "sync",
        "publish",
        "discard",
        "note",
        "log",
        "show",
        "diff",
        "cat",
        "impact",
        "check",
        "help",
        "-h",
        "--help",
        "--version",
        "-V",
    }
)
_SHELL_REDIRECT_OPS = frozenset({"<", "<<", "<<<", "<>", ">", ">>", ">|", "&>", "&>>", ">&", "<&"})
_SHELL_OUTPUT_REDIRECT_OPS = frozenset({">", ">>", ">|", "&>", "&>>"})
_SHELL_SEGMENT_OPS = frozenset({";", "&&", "||", "&", "|", "|&"})
_SHELL_PIPE_OPS = frozenset({"|", "|&"})


@dataclass(frozen=True, slots=True)
class ShellSegment:
    """A single simple-command segment extracted from a POSIX shell command."""

    tokens: tuple[str, ...]
    cmd_name: str | None
    args: tuple[str, ...]
    has_file_output_redirect: bool = False
    has_non_devnull_redirect: bool = False
    has_heredoc: bool = False


@dataclass(frozen=True, slots=True)
class ParsedShellCommand:
    """POSIX `shlex`-segmented representation of a shell command string."""

    segments: tuple[ShellSegment, ...]
    has_pipe: bool = False
    has_cmd_subst: bool = False
    has_heredoc: bool = False
    parse_error: bool = False


def _preprocess_shell_for_shlex(text: str) -> tuple[str, bool, bool]:
    """Strip heredoc bodies & comments while tracking quotes; return `(cleaned, has_heredoc, has_cmd_subst)`."""
    out: list[str] = []
    pending_heredocs: list[tuple[str, bool]] = []
    has_heredoc = False
    has_cmd_subst = False
    in_single = False
    in_double = False
    escaped = False
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        if escaped:
            out.append(ch)
            escaped = False
            i += 1
            continue
        if in_single:
            out.append(ch)
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\":
                escaped = True
                out.append(ch)
                i += 1
                continue
            if ch == '"':
                in_double = False
                out.append(ch)
                i += 1
                continue
            if ch == "`" or (ch == "$" and i + 1 < n and text[i + 1] == "("):
                has_cmd_subst = True
            out.append(ch)
            i += 1
            continue

        # Unquoted context
        if ch == "\\":
            escaped = True
            out.append(ch)
            i += 1
            continue
        if ch == "'":
            in_single = True
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            out.append(ch)
            i += 1
            continue
        if ch == "`" or (ch == "$" and i + 1 < n and text[i + 1] == "("):
            has_cmd_subst = True
            out.append(ch)
            i += 1
            continue
        if ch == "#" and (i == 0 or text[i - 1] in (" ", "\t", "\r", "\n", ";", "&", "|", "(", ")")):
            # Shell comment: skip until newline (keep the newline itself).
            nl = text.find("\n", i)
            if nl == -1:
                break
            i = nl
            continue
        if text[i : i + 3] == "<<<":
            has_heredoc = True
            out.append(" <<< ")
            i += 3
            continue
        if text[i : i + 2] == "<<":
            has_heredoc = True
            strip_tabs = False
            j = i + 2
            if j < n and text[j] == "-":
                strip_tabs = True
                j += 1
            while j < n and text[j] in (" ", "\t"):
                j += 1
            delim_chars: list[str] = []
            q: str | None = None
            while j < n:
                c = text[j]
                if q is None:
                    if c in (" ", "\t", "\r", "\n", ";", "&", "|", "<", ">", "(", ")"):
                        break
                    if c in ("'", '"'):
                        q = c
                        j += 1
                    elif c == "\\" and j + 1 < n:
                        delim_chars.append(text[j + 1])
                        j += 2
                    else:
                        delim_chars.append(c)
                        j += 1
                else:
                    if c == q:
                        q = None
                        j += 1
                    elif q == '"' and c == "\\" and j + 1 < n:
                        delim_chars.append(text[j + 1])
                        j += 2
                    else:
                        delim_chars.append(c)
                        j += 1
            delim = "".join(delim_chars)
            if delim:
                pending_heredocs.append((delim, strip_tabs))
            out.append(f" << {delim or 'EOF'} ")
            i = j
            continue
        if ch == "\n":
            out.append("\n")
            i += 1
            while pending_heredocs and i < n:
                delim, strip_tabs = pending_heredocs.pop(0)
                while i < n:
                    nl = text.find("\n", i)
                    if nl == -1:
                        line = text[i:]
                        i = n
                    else:
                        line = text[i:nl]
                        i = nl + 1
                    candidate = line.rstrip("\r")
                    if strip_tabs:
                        candidate = candidate.lstrip("\t")
                    if candidate == delim:
                        break
            continue

        out.append(ch)
        i += 1

    return "".join(out), has_heredoc, has_cmd_subst


def _extract_segment_command(
    raw_tokens: Sequence[str],
    *,
    command_has_heredoc: bool,
) -> ShellSegment:
    cleaned: list[str] = []
    has_file_output_redirect = False
    has_non_devnull_redirect = False
    seg_has_heredoc = False
    i = 0
    while i < len(raw_tokens):
        tok = raw_tokens[i]
        if tok in (">&", "<&"):
            if cleaned and cleaned[-1].isdigit():
                cleaned.pop()
            if i + 1 >= len(raw_tokens):
                has_non_devnull_redirect = True
                break
            target = raw_tokens[i + 1]
            if not (target.isdigit() or target == "-"):
                has_non_devnull_redirect = True
            i += 2
            continue
        if tok in _SHELL_OUTPUT_REDIRECT_OPS:
            if cleaned and cleaned[-1].isdigit():
                cleaned.pop()
            if i + 1 >= len(raw_tokens):
                has_file_output_redirect = True
                has_non_devnull_redirect = True
                break
            target = raw_tokens[i + 1]
            if target != "/dev/null":
                has_file_output_redirect = True
                has_non_devnull_redirect = True
            i += 2
            continue
        if tok in ("<<", "<<<") and command_has_heredoc:
            if cleaned and cleaned[-1].isdigit():
                cleaned.pop()
            seg_has_heredoc = True
            has_non_devnull_redirect = True
            i += 2 if i + 1 < len(raw_tokens) else 1
            continue
        if tok in ("<", "<>"):
            if cleaned and cleaned[-1].isdigit():
                cleaned.pop()
            has_non_devnull_redirect = True
            i += 2 if i + 1 < len(raw_tokens) else 1
            continue
        cleaned.append(tok)
        i += 1

    idx = 0
    while idx < len(cleaned) and _ENV_ASSIGN_RE.match(cleaned[idx]):
        idx += 1
    if idx < len(cleaned) and PurePosixPath(cleaned[idx]).name == "env":
        env_idx = idx
        scan = idx + 1
        while scan < len(cleaned):
            t = cleaned[scan]
            if _ENV_ASSIGN_RE.match(t):
                scan += 1
            elif t in ("-u", "--unset", "-C", "--chdir", "-S", "--split-string") and scan + 1 < len(cleaned):
                scan += 2
            elif t.startswith("-"):
                scan += 1
            else:
                break
        idx = scan if scan < len(cleaned) else env_idx

    if idx >= len(cleaned):
        return ShellSegment(
            tokens=tuple(raw_tokens),
            cmd_name=None,
            args=(),
            has_file_output_redirect=has_file_output_redirect,
            has_non_devnull_redirect=has_non_devnull_redirect,
            has_heredoc=seg_has_heredoc,
        )

    return ShellSegment(
        tokens=tuple(raw_tokens),
        cmd_name=PurePosixPath(cleaned[idx]).name,
        args=tuple(cleaned[idx + 1 :]),
        has_file_output_redirect=has_file_output_redirect,
        has_non_devnull_redirect=has_non_devnull_redirect,
        has_heredoc=seg_has_heredoc,
    )


def parse_shell_command(command: str) -> ParsedShellCommand:
    """Segment a POSIX shell command line using `shlex`, preserving heredoc/pipe/redirect metadata."""
    text = (command or "").strip()
    if not text:
        return ParsedShellCommand(segments=())

    stripped, has_heredoc, has_cmd_subst = _preprocess_shell_for_shlex(text)
    try:
        lexer = shlex.shlex(stripped, posix=True, punctuation_chars=";&|<>\n")
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return ParsedShellCommand(
            segments=(),
            has_pipe=False,
            has_cmd_subst=has_cmd_subst,
            has_heredoc=has_heredoc,
            parse_error=True,
        )

    if not tokens:
        return ParsedShellCommand(
            segments=(),
            has_pipe=False,
            has_cmd_subst=has_cmd_subst,
            has_heredoc=has_heredoc,
        )

    has_pipe = any(t in _SHELL_PIPE_OPS for t in tokens)
    raw_segments: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in _SHELL_SEGMENT_OPS or (tok and set(tok) <= {"\n"}):
            if cur:
                raw_segments.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        raw_segments.append(cur)

    segments = tuple(
        _extract_segment_command(seg, command_has_heredoc=has_heredoc)
        for seg in raw_segments
    )
    return ParsedShellCommand(
        segments=segments,
        has_pipe=has_pipe,
        has_cmd_subst=has_cmd_subst,
        has_heredoc=has_heredoc,
    )


def is_pf_control_plane_subcommand(args: Sequence[str]) -> bool:
    """Return True if `pf <args...>` invokes a control-plane (non-`run`) subcommand."""
    subcmd: str | None = None
    for arg in args:
        if arg in ("-h", "--help", "--version", "-V"):
            subcmd = arg
            break
        if arg.startswith("-"):
            continue
        subcmd = arg
        break
    return subcmd is None or subcmd in _CONTROL_PLANE_PF_SUBCMDS


def is_pure_control_plane_command(command: str) -> bool:
    """Return True if `command` consists solely of `pf` (non-`run`) / `board` control-plane calls.

    Avoids noisy self-triggering of passive `pf_context` notices on pure `pf status` /
    `pf sync` / `pf publish` / `board ...` shell calls while still delivering notices on
    any command that reads, writes, or executes workspace files (including compound
    commands like `pf sync && cat submission/biped_core.py`).
    """
    text = (command or "").strip()
    if not text:
        return True
    parsed = parse_shell_command(text)
    if parsed.parse_error or parsed.has_pipe or parsed.has_cmd_subst or parsed.has_heredoc:
        return False
    if not parsed.segments:
        return True

    saw_control_plane = False
    for seg in parsed.segments:
        if seg.has_non_devnull_redirect or seg.cmd_name is None:
            return False
        if seg.cmd_name == "cd":
            continue
        if seg.cmd_name == "board":
            saw_control_plane = True
            continue
        if seg.cmd_name == "pf":
            if is_pf_control_plane_subcommand(seg.args):
                saw_control_plane = True
                continue
            return False
        return False

    return saw_control_plane


def parse_file_ref(ref: str, *, cwd: str = ".") -> tuple[str, int | None]:
    """Parse `path` or `path@vN` into `(canonical_relpath, version_number_or_None)`."""
    raw = ref.strip()
    if not raw:
        raise ValueError("file reference must be non-empty")
    path_part, sep, ver_part = raw.rpartition("@v")
    if sep and _VER_NUM_RE.match(ver_part):
        return normalize_workspace_path(path_part, cwd=cwd), int(ver_part)
    return normalize_workspace_path(raw, cwd=cwd), None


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


def _is_cross_file_semantic_symbol(symbol: str) -> bool:
    """Return True if `symbol` is specific enough for cross-file semantic overlap matching."""
    clean = symbol.strip()
    if len(clean) < _MIN_CROSS_FILE_SYMBOL_LEN:
        return False
    return clean not in _GENERIC_CROSS_FILE_SYMBOLS


def _semantic_overlap_symbols(peer_syms: Iterable[str], local_syms: Iterable[str]) -> tuple[str, ...]:
    """Return ordered, high-SNR overlapping symbols between peer and local symbol sets."""
    local_set = {s for s in local_syms if s and _is_cross_file_semantic_symbol(s)}
    if not local_set:
        return ()
    seen: set[str] = set()
    matched: list[str] = []
    for sym in peer_syms:
        if sym in local_set and sym not in seen:
            seen.add(sym)
            matched.append(sym)
    return tuple(matched)


def _format_overlap_list(symbols: Sequence[str], *, limit: int = 3) -> str:
    shown = ", ".join(symbols[:limit])
    if len(symbols) > limit:
        shown += f" (+{len(symbols) - limit})"
    return shown


def _compact_note(text: str, limit: int = FILE_NOTE_SHORT_LIMIT) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)] + "..."


def _cap_pf_context(
    lines: Sequence[str],
    *,
    max_lines: int = DEFAULT_MAX_CONTEXT_LINES,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    cleaned = [ln.rstrip() for ln in lines if ln and ln.strip()]
    if not cleaned:
        return ""
    kept: list[str] = []
    used = 0
    for idx, ln in enumerate(cleaned):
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
            kept.append(ln)
            used = cand_chars
        else:
            if not kept:
                clipped = ln[: max_chars - 3] + "..." if len(ln) > max_chars >= 4 else ln[:max_chars]
                kept.append(clipped)
            elif remaining >= 0:
                omitted = len(cleaned) - len(kept)
                kept.append(f"(+{omitted} more PF notice(s); run `pf status`)")
            break
    return "\n".join(kept)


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

    def format_one_line(self) -> str:
        sym_part = f" ({', '.join(self.symbols[:4])})" if self.symbols else ""
        return f"! in-flight: {self.author_label} {self.action} {self.path}{sym_part} [unpublished draft]"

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
        }


@dataclass(frozen=True, slots=True)
class PeerUpdateSummary:
    """Unsynced peer trunk publication overlapping a session's touched path or semantic symbols."""

    path: str
    peer_handle: str
    local_handle: str | None
    author_label: str
    publication: int
    changed_lines: str
    symbols: tuple[str, ...] = ()
    reason: str = ""
    note: str | None = None
    matched_by: str = "path"  # "path" | "symbol"
    overlapping_symbols: tuple[str, ...] = ()

    def format_compact(self) -> str:
        if self.matched_by == "symbol" and self.overlapping_symbols:
            delta = f"overlaps {_format_overlap_list(self.overlapping_symbols, limit=4)} ({self.changed_lines})"
        elif self.symbols:
            delta = f"{', '.join(self.symbols[:4])} ({self.changed_lines})"
        else:
            delta = self.changed_lines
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


class FileQueries:
    """Session-scoped queries, file notes, and high-SNR `pf_context` gatekeeper."""

    def __init__(self, store: Store, session: str) -> None:
        self.store = store
        self.db = store.db
        self.session = validate_identifier(session, field_name="session")
        self.store.session(self.session)

    # ------------------------------------------------------------------
    # Resolution & file notes (`pf note`)
    # ------------------------------------------------------------------

    def resolve(self, ref: str, *, cwd: str = ".") -> sqlite3.Row:
        path, ver_num = parse_file_ref(ref, cwd=cwd)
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
            raise ValueError(f"unknown file or version {ref!r} in session {self.session!r}")
        return row

    def note(self, ref: str, message: str, *, cwd: str = ".") -> dict[str, Any]:
        """Attach an explicit `file_note` to `ref` (visible to peers when published or on trunk versions)."""
        cleaned = message.strip()
        if not cleaned:
            raise ValueError("file note must be non-empty")
        with self.store.transaction(invalidate_meta=False):
            row = self.resolve(ref, cwd=cwd)
            self.store.set_file_note(int(row["id"]), self.session, cleaned)
        handle = f"{row['path']}@v{row['version']}"
        scope = "version note" if row["author"] == self.session else "file note"
        return {
            "handle": handle,
            "path": str(row["path"]),
            "version": int(row["version"]),
            "version_id": int(row["id"]),
            "scope": scope,
            "note": cleaned,
        }

    # ------------------------------------------------------------------
    # `pf cat` & `pf diff`
    # ------------------------------------------------------------------

    def cat(self, ref: str, *, cwd: str = ".") -> str:
        row = self.resolve(ref, cwd=cwd)
        handle = f"{row['path']}@v{row['version']}"
        mode = int(row["mode"])
        if mode == 0:
            raise ValueError(f"{handle} is deleted (mode 0)")
        if stat.S_ISDIR(mode):
            raise ValueError(f"{handle} is a directory")
        if stat.S_ISLNK(mode):
            target = os.fsdecode(self.store.read_version_range(row, 0, int(row["size"])))
            return f"[symlink] {handle} -> {target}"
        sha_short = str(row["sha256"])[:7] if row["sha256"] else "none"
        if int(row["tier"]) == int(Tier.ARTIFACT):
            return f"[tier2 artifact] {handle} size={row['size']} bytes sha256={sha_short} (binary content omitted)"
        if int(row["size"]) == 0 or row["sha256"] is None:
            return ""
        data = self.store.read_version_range(row, 0, int(row["size"]))
        if b"\x00" in data:
            return f"[binary] {handle} size={row['size']} bytes sha256={sha_short} (binary content omitted)"
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return f"[binary] {handle} size={row['size']} bytes sha256={sha_short} (binary content omitted)"

    def _row_bytes(self, row: sqlite3.Row | None) -> bytes | None:
        if row is None or not int(row["mode"]) or not stat.S_ISREG(int(row["mode"])):
            return None
        if int(row["size"]) == 0 or row["sha256"] is None:
            return b""
        try:
            return self.store.read_version_range(row, 0, int(row["size"]))
        except (FileNotFoundError, ValueError, OSError):
            return None

    def delta(self, left: sqlite3.Row | None, right: sqlite3.Row | None) -> tuple[list[str], str]:
        if left is not None and right is not None and left["sha256"] == right["sha256"] and left["mode"] == right["mode"]:
            return [], "+0/-0"
        is_tier2 = (
            (left is not None and int(left["tier"]) == int(Tier.ARTIFACT))
            or (right is not None and int(right["tier"]) == int(Tier.ARTIFACT))
        )
        if is_tier2:
            l_sha = str(left["sha256"])[:7] if left is not None and left["sha256"] else "absent"
            r_sha = str(right["sha256"])[:7] if right is not None and right["sha256"] else "absent"
            l_sz = int(left["size"]) if left is not None else 0
            r_sz = int(right["size"]) if right is not None else 0
            return [f"Binary Tier 2 artifacts differ ({l_sz}B {l_sha} -> {r_sz}B {r_sha})."], "tier2"

        lb = self._row_bytes(left)
        rb = self._row_bytes(right)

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

        from_name = f"{left['path']}@v{left['version']}" if left is not None and int(left["mode"]) else "/dev/null"
        to_name = f"{right['path']}@v{right['version']}" if right is not None and int(right["mode"]) else "/dev/null"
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
        left = self.resolve(first, cwd=cwd)
        right = self.resolve(second, cwd=cwd)
        lines, statline = self.delta(left, right)
        sem = None
        if left["path"] == right["path"] and int(left["tier"]) == int(Tier.SOURCE) and int(right["tier"]) == int(Tier.SOURCE):
            sem = self.store.plugins.extract_semantics_bytes(str(right["path"]), self._row_bytes(left), self._row_bytes(right))
        return {
            "left": f"{left['path']}@v{left['version']}",
            "right": f"{right['path']}@v{right['version']}",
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
        with self.store.read_transaction():
            for d in self.store.drafts(self.session):
                path = str(d["path"])
                if path == "/":
                    continue
                if filter_paths is not None and not any(
                    path == fp or path.startswith(fp + "/") for fp in filter_paths
                ):
                    continue
                draft_row = self.db.execute("SELECT * FROM versions WHERE id=?", (int(d["version_id"]),)).fetchone()
                base_row = (
                    self.db.execute("SELECT * FROM versions WHERE id=?", (int(d["base_version_id"]),)).fetchone()
                    if d["base_version_id"] is not None
                    else None
                )
                if draft_row is None:
                    continue
                if stat.S_ISDIR(int(draft_row["mode"])) and (base_row is None or stat.S_ISDIR(int(base_row["mode"]))):
                    continue
                lines, statline = self.delta(base_row, draft_row)
                action = "delete" if int(draft_row["mode"]) == 0 else ("modify" if base_row is not None else "add")
                sem = None
                if int(draft_row["tier"]) == int(Tier.SOURCE):
                    sem = self.store.plugins.extract_semantics_bytes(path, self._row_bytes(base_row), self._row_bytes(draft_row))
                entries.append(
                    {
                        "path": path,
                        "action": action,
                        "draft": f"{path}@v{draft_row['version']}",
                        "base": f"{path}@v{base_row['version']}" if base_row is not None else None,
                        "delta": statline,
                        "symbols": list(format_symbol_tokens(sem)),
                        "diff": "" if stat_only else "\n".join(lines),
                    }
                )
        return {"session_id": self.session, "changes": entries}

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
        path, ver_num = parse_file_ref(ref, cwd=cwd)
        if ver_num is not None:
            self.resolve(ref, cwd=cwd)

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
                (path, path, ver_num, ver_num, self.session),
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
                _, fallback_delta = self.delta(prev_row, row)
                sem = sem_map.get(vid)
                changed_lines = (sem.changed_lines if sem is not None else None) or fallback_delta
                author = row["pub_session"] or row["author"]
                author_label = short_session_label(author, row["author_worker_id"])
                if author == self.session:
                    author_label = f"self ({author_label})" if author_label != "self" else "self"
                pub = int(row["publication"]) if row["publication"] is not None else None
                status = "published" if pub is not None else ("draft" if row["author"] else "seed")
                notes = list(dict.fromkeys(v for v in (row["file_note"], row["public_note"]) if v))
                entries.append(
                    {
                        "handle": f"{row['path']}@v{row['version']}",
                        "version_id": vid,
                        "version": int(row["version"]),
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

        de_list = list_dead_ends(self.store, path=path, include_silent=True) if dead_ends else []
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
                hist_rows = self.db.execute(
                    f"""
                    SELECT h.publication, h.path, v.version, v.mode, v.tier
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
                    handle = f"{rel}@v{int(hr['version'])}"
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

        de_list = list_dead_ends(self.store, include_silent=True) if dead_ends else []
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

    def show(self, handle: str, *, cwd: str = ".") -> tuple[str, Any]:
        """Inspect `dN` (dead-end diff + failed command output), `aN` (activity), or `path@vN`."""
        clean = handle.strip()
        if _DEAD_END_HANDLE_RE.match(clean):
            return "dead_end", get_dead_end(self.store, clean)
        if _ACT_HANDLE_RE.match(clean):
            act = get_activity(self.store, clean)
            if act is None:
                raise ValueError(f"unknown activity handle: {clean!r}")
            out = self.store.get_activity_output(clean) or {"stdout": "", "stderr": ""}
            return "activity", {"activity": act.to_dict(), "stdout": out["stdout"], "stderr": out["stderr"]}
        row = self.resolve(clean, cwd=cwd)
        vid = int(row["id"])
        sem = self.store.get_version_semantics([vid]).get(vid)
        notes = self.store.get_file_notes([vid]).get(vid, [])
        return (
            "version",
            {
                "handle": f"{row['path']}@v{row['version']}",
                "version_id": vid,
                "path": str(row["path"]),
                "version": int(row["version"]),
                "tier": int(row["tier"]),
                "size": int(row["size"]),
                "sha256_short": str(row["sha256"])[:7] if row["sha256"] else "none",
                "symbols": list(format_symbol_tokens(sem)),
                "merge_parents": lineage(self.store, vid),
                "notes": notes,
                "content": self.cat(clean, cwd=cwd),
            },
        )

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

    def _session_touched_symbols(self, touched_paths: Iterable[str]) -> set[str]:
        """Collect high-SNR AST symbols across `touched_paths` in this session's current view."""
        paths = sorted({p for p in touched_paths if p and p != "/"})
        if not paths:
            return set()
        symbols: set[str] = set()
        for i in range(0, len(paths), 400):
            chunk = paths[i : i + 400]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.db.execute(
                f"""
                SELECT v.*, c.base AS local_base_id
                FROM nodes n
                JOIN versions v ON v.id = n.version
                LEFT JOIN changes c ON c.session = n.session AND c.path = n.path
                WHERE n.session = ? AND n.path IN ({placeholders})
                  AND v.tier = ? AND v.mode != 0
                """,
                (self.session, *chunk, int(Tier.SOURCE)),
            ).fetchall()
            for r in rows:
                base_id = int(r["local_base_id"]) if r["local_base_id"] is not None else None
                for sym in self._extract_local_symbols_for_row(str(r["path"]), r, local_base_id=base_id):
                    if _is_cross_file_semantic_symbol(sym):
                        symbols.add(sym)
        return symbols

    def in_flight_peers(
        self,
        paths: Iterable[str] | None = None,
        *,
        touched_symbols: Iterable[str] | None = None,
        include_artifacts: bool = False,
    ) -> list[InFlightPeer]:
        """Return read-only metadata for active peers with unpublished drafts (ZERO draft content leak).

        Filters to Tier 1 (`Tier.SOURCE`) drafts by default so unpublished Tier 2 binary artifacts
        never flood `IN-FLIGHT` awareness ("施工牌") or `pf_context` notices.
        """
        path_filter = set(paths) if paths is not None else None
        sym_filter = {s for s in (touched_symbols or ()) if s}

        if include_artifacts:
            rows = self.db.execute(
                """
                SELECT c.session, s.worker_id, c.path, c.version AS version_id, c.base,
                       v.mode, v.tier, v.mtime_ns
                FROM changes c
                JOIN sessions s ON s.id = c.session
                JOIN versions v ON v.id = c.version
                WHERE s.status = 'active' AND c.session != ? AND c.path != '/'
                ORDER BY c.session ASC, c.path ASC
                """,
                (self.session,),
            ).fetchall()
        else:
            rows = self.db.execute(
                """
                SELECT c.session, s.worker_id, c.path, c.version AS version_id, c.base,
                       v.mode, v.tier, v.mtime_ns
                FROM changes c
                JOIN sessions s ON s.id = c.session
                JOIN versions v ON v.id = c.version
                WHERE s.status = 'active' AND c.session != ? AND c.path != '/'
                  AND v.tier = ?
                ORDER BY c.session ASC, c.path ASC
                """,
                (self.session, int(Tier.SOURCE)),
            ).fetchall()

        if not rows:
            return []

        vids = [int(r["version_id"]) for r in rows]
        sem_map = self.store.get_version_semantics(vids)
        peers: list[InFlightPeer] = []

        for r in rows:
            mode = int(r["mode"])
            if mode and stat.S_ISDIR(mode):
                continue
            rel = str(r["path"])
            sem = sem_map.get(int(r["version_id"]))
            sym_tokens = format_symbol_tokens(sem)
            if sem is None:
                raw_syms: tuple[str, ...] = ()
            elif r["base"] is None and sem.symbol_ranges:
                raw_syms = tuple(dict.fromkeys((*sem.touched_symbols, *sem.symbol_ranges.keys())))
            else:
                raw_syms = sem.touched_symbols

            matched = False
            if path_filter is None and not sym_filter:
                matched = True
            else:
                if path_filter is not None and rel in path_filter:
                    matched = True
                if not matched and sym_filter and raw_syms and _semantic_overlap_symbols(raw_syms, sym_filter):
                    matched = True
            if not matched:
                continue

            action = "deleting" if mode == 0 else ("creating" if r["base"] is None else "editing")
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
                )
            )
        return peers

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
        """Return unsynced peer trunk updates overlapping session's touched paths or AST symbols + other count."""
        sess = self.store.session(self.session)
        basis = int(sess["basis"])
        touched = set(touched_paths) if touched_paths is not None else self._session_touched_paths()

        rows = self.db.execute(
            """
            WITH latest AS (
                SELECT path, MAX(publication) AS pub
                FROM history
                WHERE publication > ?
                GROUP BY path
            )
            SELECT v.*, l.pub AS publication, p.session AS pub_session, s.worker_id,
                   p.reason, h.note AS public_note, fn.note AS file_note,
                   local.version AS local_version,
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

        non_dir_rows = [r for r in rows if not (int(r["mode"]) and stat.S_ISDIR(int(r["mode"])))]
        if not non_dir_rows:
            return [], 0

        sem_map = self.store.get_version_semantics([int(r["id"]) for r in non_dir_rows])
        has_non_path_candidates = any(str(r["path"]) not in touched for r in non_dir_rows)
        session_syms = self._session_touched_symbols(touched) if (has_non_path_candidates and touched) else set()

        path_matches: list[PeerUpdateSummary] = []
        sym_matches: list[PeerUpdateSummary] = []
        other_count = 0
        for r in non_dir_rows:
            rel = str(r["path"])
            vid = int(r["id"])
            sem = sem_map.get(vid)
            path_match = rel in touched
            overlap_syms: tuple[str, ...] = ()
            if not path_match:
                if (
                    session_syms
                    and int(r["tier"]) == int(Tier.SOURCE)
                    and int(r["mode"]) != 0
                    and sem is not None
                ):
                    overlap_syms = _semantic_overlap_symbols(sem.touched_symbols, session_syms)
                if not overlap_syms:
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
                _, changed_lines = self.delta(prev_row, r)
                syms = ()
            notes = list(dict.fromkeys(v for v in (r["file_note"], r["public_note"]) if v))
            summary = PeerUpdateSummary(
                path=rel,
                peer_handle=f"{rel}@v{r['version']}",
                local_handle=f"{rel}@v{r['local_version']}" if r["local_version"] is not None else None,
                author_label=short_session_label(str(r["pub_session"]), r["worker_id"]),
                publication=int(r["publication"]),
                changed_lines=changed_lines,
                symbols=syms,
                reason=str(r["reason"] or ""),
                note=" | ".join(notes) if notes else None,
                matched_by="path" if path_match else "symbol",
                overlapping_symbols=overlap_syms,
            )
            if path_match:
                path_matches.append(summary)
            else:
                sym_matches.append(summary)

        sym_matches.sort(key=lambda s: (-len(s.overlapping_symbols), -s.publication, s.path))
        return [*path_matches, *sym_matches], other_count

    # ------------------------------------------------------------------
    # High-SNR Passive Reminder Gatekeeper (`pf_context`)
    # ------------------------------------------------------------------

    def _claim_notice_delivery_in_tx(self, kind: PassiveNoticeKind, target_key: str) -> bool:
        cur = self.db.execute(
            """
            INSERT OR IGNORE INTO pf_notice_deliveries(session, kind, target_key, delivered_at)
            VALUES(?, ?, ?, ?)
            """,
            (self.session, str(kind), target_key, _utc_now_iso()),
        )
        return bool(cur.rowcount)

    def _evaluate_touch_in_tx(
        self,
        path: str,
        *,
        touched_symbols: Sequence[str] = (),
        record_touch: bool = True,
    ) -> list[PassiveNotice]:
        notices: list[PassiveNotice] = []
        sess = self.store.session(self.session)
        basis = int(sess["basis"])
        dispatch = int(sess["dispatch"])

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
        if record_touch and local_row is not None:
            self.db.execute(
                "INSERT OR IGNORE INTO named_touches(session, path, version) VALUES(?, ?, ?)",
                (self.session, path, int(local_row["id"])),
            )

        # Infer touched symbols from local file semantics if caller didn't pass explicit symbols.
        eff_syms: set[str] = {s for s in touched_symbols if s}
        if not eff_syms and local_row is not None:
            local_base_id = int(local_row["local_base_id"]) if local_row["local_base_id"] is not None else None
            eff_syms.update(self._extract_local_symbols_for_row(path, local_row, local_base_id=local_base_id))

        # ------------------------------------------------------------------
        # Channel 1: Peer published updates + explicit file_note (first read/write)
        # ------------------------------------------------------------------
        peer_pub = self.db.execute(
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
            WHERE h.path = ? AND p.session IS NOT NULL AND p.session != ?
            ORDER BY h.publication DESC
            LIMIT 1
            """,
            (path, self.session),
        ).fetchone()

        if peer_pub is not None:
            peer_vid = int(peer_pub["id"])
            peer_pub_id = int(peer_pub["publication"])
            peer_handle = f"{path}@v{peer_pub['version']}"
            author_label = short_session_label(str(peer_pub["pub_session"]), peer_pub["worker_id"])
            explicit_notes = list(dict.fromkeys(v for v in (peer_pub["file_note"], peer_pub["public_note"]) if v))
            reason_text = str(peer_pub["reason"] or "").strip()

            is_peer_update = peer_pub_id > basis or peer_pub_id > dispatch
            emitted_inline_notes: set[str] = set()

            if is_peer_update and self._claim_notice_delivery_in_tx(
                PassiveNoticeKind.PEER_UPDATE, f"{path}:{peer_vid}"
            ):
                sem = self.store.get_version_semantics([peer_vid]).get(peer_vid)
                if sem is None and int(peer_pub["tier"]) == int(Tier.SOURCE):
                    prev_row = (
                        self.db.execute("SELECT * FROM versions WHERE id=?", (int(peer_pub["prev_vid"]),)).fetchone()
                        if peer_pub["prev_vid"] is not None
                        else None
                    )
                    sem = self.store.plugins.extract_semantics_bytes(
                        path, self._row_bytes(prev_row), self._row_bytes(peer_pub)
                    )
                summary = compact_symbol_summary(sem, "tier2" if int(peer_pub["tier"]) == int(Tier.ARTIFACT) else None)
                note_msg = " | ".join(explicit_notes) if explicit_notes else reason_text
                note_suffix = f' | "{_compact_note(note_msg, 160)}"' if note_msg else ""
                if explicit_notes:
                    emitted_inline_notes.update(explicit_notes)
                    combined_inline = " | ".join(explicit_notes)
                    inline_digest = hashlib.sha256(combined_inline.encode("utf-8")).hexdigest()[:12]
                    self._claim_notice_delivery_in_tx(
                        PassiveNoticeKind.FILE_NOTE, f"{path}:{peer_vid}:{inline_digest}"
                    )
                    for single_note in explicit_notes:
                        single_digest = hashlib.sha256(single_note.encode("utf-8")).hexdigest()[:12]
                        self._claim_notice_delivery_in_tx(
                            PassiveNoticeKind.FILE_NOTE, f"{path}:{peer_vid}:{single_digest}"
                        )
                diff_hint = ""
                if local_row is not None and int(local_row["id"]) != peer_vid:
                    diff_hint = f" (pf diff {path}@v{local_row['version']} {peer_handle})"
                line = f"! peer update: {peer_handle} [{author_label}, pub #{peer_pub_id}] {summary}{note_suffix}{diff_hint}"
                notices.append(
                    PassiveNotice(
                        kind=PassiveNoticeKind.PEER_UPDATE,
                        path=path,
                        line=line,
                        metadata={
                            "peer_handle": peer_handle,
                            "author": str(peer_pub["pub_session"]),
                            "author_label": author_label,
                            "publication": peer_pub_id,
                            "symbols": list(format_symbol_tokens(sem)),
                            "note": note_msg or None,
                        },
                    )
                )

            # Deliver explicit `file_note` if not already emitted inline (including notes on baseline versions).
            unseen_notes = [n for n in explicit_notes if n not in emitted_inline_notes]
            if unseen_notes:
                combined_note = " | ".join(unseen_notes)
                note_digest = hashlib.sha256(combined_note.encode("utf-8")).hexdigest()[:12]
                if self._claim_notice_delivery_in_tx(
                    PassiveNoticeKind.FILE_NOTE, f"{path}:{peer_vid}:{note_digest}"
                ):
                    line = f'note: {peer_handle} [{author_label}] "{_compact_note(combined_note, 200)}"'
                    notices.append(
                        PassiveNotice(
                            kind=PassiveNoticeKind.FILE_NOTE,
                            path=path,
                            line=line,
                            metadata={
                                "peer_handle": peer_handle,
                                "author": str(peer_pub["pub_session"]),
                                "author_label": author_label,
                                "note": combined_note,
                            },
                        )
                    )

        # Also check explicit peer `file_note` attached to current trunk/baseline version even if trunk version was seed
        # (and even if this session's first touch was a write that already advanced `nodes.version` to a local draft).
        if local_row is not None:
            candidate_vids = [int(local_row["id"])]
            if local_row["local_base_id"] is not None and int(local_row["local_base_id"]) not in candidate_vids:
                candidate_vids.append(int(local_row["local_base_id"]))
            placeholders = ",".join("?" for _ in candidate_vids)
            fn_rows = self.db.execute(
                f"""
                SELECT fn.version, fn.session, fn.note, s.worker_id, v.version AS ver_num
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
                if self._claim_notice_delivery_in_tx(PassiveNoticeKind.FILE_NOTE, target_k):
                    author_label = short_session_label(str(fnr["session"]), fnr["worker_id"])
                    handle = f"{path}@v{fnr['ver_num']}"
                    notices.append(
                        PassiveNotice(
                            kind=PassiveNoticeKind.FILE_NOTE,
                            path=path,
                            line=f'note: {handle} [{author_label}] "{_compact_note(note_text, 200)}"',
                            metadata={
                                "peer_handle": handle,
                                "author": str(fnr["session"]),
                                "author_label": author_label,
                                "note": note_text,
                            },
                        )
                    )

        # ------------------------------------------------------------------
        # Channel 1b: Cross-file semantic `peer_update` (high-SNR AST overlap)
        # ------------------------------------------------------------------
        qual_eff_syms = [s for s in eff_syms if _is_cross_file_semantic_symbol(s)]
        if qual_eff_syms:
            pub_threshold = min(basis, dispatch)
            cross_rows = self.db.execute(
                """
                WITH latest AS (
                    SELECT path, MAX(publication) AS pub
                    FROM history
                    WHERE publication > ? AND path != ?
                    GROUP BY path
                )
                SELECT v.*, l.pub AS publication, h.note AS public_note, p.session AS pub_session,
                       p.reason, s.worker_id, fn.note AS file_note
                FROM latest l
                JOIN history h ON h.path = l.path AND h.publication = l.pub
                JOIN publications p ON p.id = l.pub
                JOIN versions v ON v.id = h.version
                LEFT JOIN sessions s ON s.id = p.session
                LEFT JOIN file_notes fn ON fn.version = v.id AND fn.session = p.session
                WHERE p.session IS NOT NULL AND p.session != ? AND h.path != '/'
                  AND v.tier = ? AND v.mode != 0
                ORDER BY l.pub DESC, h.path ASC
                """,
                (pub_threshold, path, self.session, int(Tier.SOURCE)),
            ).fetchall()
            non_dir_cross = [r for r in cross_rows if not stat.S_ISDIR(int(r["mode"]))]
            if non_dir_cross:
                cross_sem_map = self.store.get_version_semantics([int(r["id"]) for r in non_dir_cross])
                matched_cross: list[tuple[tuple[str, ...], sqlite3.Row, Any]] = []
                for cr in non_dir_cross:
                    cvid = int(cr["id"])
                    csem = cross_sem_map.get(cvid)
                    if csem is None:
                        continue
                    overlap = _semantic_overlap_symbols(csem.touched_symbols, qual_eff_syms)
                    if overlap:
                        matched_cross.append((overlap, cr, csem))
                matched_cross.sort(key=lambda item: (-len(item[0]), -int(item[1]["publication"]), str(item[1]["path"])))

                emitted_cross = 0
                for overlap, cr, csem in matched_cross:
                    if emitted_cross >= MAX_CROSS_FILE_PEER_UPDATES_PER_TOUCH:
                        break
                    peer_path = str(cr["path"])
                    peer_vid = int(cr["id"])
                    if not self._claim_notice_delivery_in_tx(
                        PassiveNoticeKind.PEER_UPDATE, f"{peer_path}:{peer_vid}"
                    ):
                        continue
                    peer_pub_id = int(cr["publication"])
                    peer_handle = f"{peer_path}@v{cr['version']}"
                    author_label = short_session_label(str(cr["pub_session"]), cr["worker_id"])
                    explicit_notes = list(dict.fromkeys(v for v in (cr["file_note"], cr["public_note"]) if v))
                    reason_text = str(cr["reason"] or "").strip()
                    note_msg = " | ".join(explicit_notes) if explicit_notes else reason_text
                    note_suffix = f' | "{_compact_note(note_msg, 140)}"' if note_msg else ""
                    if explicit_notes:
                        combined_inline = " | ".join(explicit_notes)
                        inline_digest = hashlib.sha256(combined_inline.encode("utf-8")).hexdigest()[:12]
                        self._claim_notice_delivery_in_tx(
                            PassiveNoticeKind.FILE_NOTE, f"{peer_path}:{peer_vid}:{inline_digest}"
                        )
                        for single_note in explicit_notes:
                            single_digest = hashlib.sha256(single_note.encode("utf-8")).hexdigest()[:12]
                            self._claim_notice_delivery_in_tx(
                                PassiveNoticeKind.FILE_NOTE, f"{peer_path}:{peer_vid}:{single_digest}"
                            )
                    ov_str = _format_overlap_list(overlap, limit=3)
                    lines_delta = csem.changed_lines or "+0/-0"
                    action_hint = f"pf sync; pf show {peer_handle}" if peer_pub_id > basis else f"pf show {peer_handle}"
                    line = (
                        f"! peer update: {peer_handle} [{author_label}, pub #{peer_pub_id}] "
                        f"overlaps {ov_str} ({lines_delta}){note_suffix} ({action_hint})"
                    )
                    notices.append(
                        PassiveNotice(
                            kind=PassiveNoticeKind.PEER_UPDATE,
                            path=peer_path,
                            line=line,
                            metadata={
                                "peer_handle": peer_handle,
                                "author": str(cr["pub_session"]),
                                "author_label": author_label,
                                "publication": peer_pub_id,
                                "symbols": list(format_symbol_tokens(csem)),
                                "overlapping_symbols": list(overlap),
                                "matched_by": "symbol",
                                "trigger_path": path,
                                "note": note_msg or None,
                            },
                        )
                    )
                    emitted_cross += 1

        # ------------------------------------------------------------------
        # Channel 2: Dead-Ends (explicit `-m` only, auto-silenced > 2 trunk advances)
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
        for row in de_rows:
            t_paths = tuple(str(p) for p in (json.loads(row["target_paths"]) if row["target_paths"] else ()))
            t_syms = tuple(str(s) for s in (json.loads(row["touched_symbols"]) if row["touched_symbols"] else ()))
            path_match = path in t_paths
            sym_match = bool(eff_syms and t_syms and _semantic_overlap_symbols(t_syms, eff_syms))
            if not path_match and not sym_match:
                continue

            from .dead_ends import _row_to_record

            rec = _row_to_record(row)
            if not rec.eligible_for_passive_notice:
                continue
            if is_dead_end_silenced_for_path(self.store, rec, path if path_match else None):
                continue
            if not self._claim_notice_delivery_in_tx(PassiveNoticeKind.DEAD_END, rec.dead_end_id):
                continue

            author_label = short_session_label(rec.session_id, row["worker_id"])
            sym_str = f" ({', '.join(rec.touched_symbols[:3])})" if rec.touched_symbols else ""
            rc_str = f" exit={rec.last_exit_code}" if rec.last_exit_code is not None else ""
            line = (
                f'! dead-end {rec.dead_end_id} [{author_label}] {path}{sym_str}{rc_str}: '
                f'"{_compact_note(rec.note, 140)}" (pf show {rec.dead_end_id})'
            )
            notices.append(
                PassiveNotice(
                    kind=PassiveNoticeKind.DEAD_END,
                    path=path,
                    line=line,
                    metadata={
                        "dead_end_id": rec.dead_end_id,
                        "author": rec.session_id,
                        "author_label": author_label,
                        "touched_symbols": list(rec.touched_symbols),
                        "last_exit_code": rec.last_exit_code,
                        "note": rec.note,
                    },
                )
            )

        # ------------------------------------------------------------------
        # Channel 3: Read-Only In-Flight Awareness ("施工牌") — ZERO draft content leak!
        # ------------------------------------------------------------------
        active_peers = self.in_flight_peers(paths=[path], touched_symbols=eff_syms)
        for peer in active_peers:
            # Strictly at most once per (peer, file) per session.
            if not self._claim_notice_delivery_in_tx(
                PassiveNoticeKind.IN_FLIGHT, f"{peer.session_id}:{peer.path}"
            ):
                continue
            notices.append(
                PassiveNotice(
                    kind=PassiveNoticeKind.IN_FLIGHT,
                    path=peer.path,
                    line=peer.format_one_line(),
                    metadata=peer.to_dict(),
                )
            )

        return notices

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
    ) -> PassiveContextResult:
        """Evaluate all high-SNR passive reminder channels when `session` reads or writes `path`."""
        _ = op
        rel = normalize_workspace_path(path, cwd=cwd)
        with self.store.transaction(invalidate_meta=False):
            notices = self._evaluate_touch_in_tx(
                rel,
                touched_symbols=touched_symbols,
                record_touch=record_touch,
            )
        text = _cap_pf_context([n.line for n in notices], max_lines=max_lines, max_chars=max_chars)
        return PassiveContextResult(notices=tuple(notices), text=text)

    def passive_context_for_paths(
        self,
        paths: Sequence[str],
        *,
        op: str = "read",
        touched_symbols_by_path: Mapping[str, Sequence[str]] | None = None,
        cwd: str = ".",
        record_touch: bool = True,
        max_lines: int = DEFAULT_MAX_CONTEXT_LINES,
        max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    ) -> PassiveContextResult:
        """Batch-evaluate gated passive notices across multiple touched paths."""
        _ = op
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

        all_notices: list[PassiveNotice] = []
        with self.store.transaction(invalidate_meta=False):
            for rel in norm_paths:
                syms = (touched_symbols_by_path or {}).get(rel, ())
                all_notices.extend(
                    self._evaluate_touch_in_tx(rel, touched_symbols=syms, record_touch=record_touch)
                )
        text = _cap_pf_context([n.line for n in all_notices], max_lines=max_lines, max_chars=max_chars)
        return PassiveContextResult(notices=tuple(all_notices), text=text)

    def passive_context_for_activity(
        self,
        act_id: str,
        *,
        record_touch: bool = True,
        max_lines: int = DEFAULT_MAX_CONTEXT_LINES,
        max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        skip_control_plane: bool = True,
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

        paths: list[str] = []
        seen: set[str] = set()
        for row in (*write_rows, *read_rows):
            rel = str(row["path"])
            if rel and rel != "/" and rel not in seen:
                seen.add(rel)
                paths.append(rel)

        if not paths:
            return PassiveContextResult(notices=(), text="")
        return self.passive_context_for_paths(
            paths,
            record_touch=record_touch,
            max_lines=max_lines,
            max_chars=max_chars,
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
    ) -> dict[str, Any]:
        if touch is None or "error" in receipt or receipt.get("timeout"):
            return receipt
        name, rel, _ = touch
        if name == "bash":
            act_id = receipt.get("act_id")
            if not isinstance(act_id, str) or not act_id.strip():
                return receipt
            ctx = self.passive_context_for_activity(act_id)
            if ctx.text:
                return {"pf_context": ctx.text, **receipt}
            return receipt
        if receipt.get("exit_code", 0):
            return receipt
        op = "write" if name in {"edit_file", "write_file"} else "read"
        ctx = self.on_file_touch(rel, op=op)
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
        out: list[dict[str, Any]] = []
        for r in rows:
            detail = json.loads(r["detail"])
            out.append(detail)
        return out

    def draft_symbol_evolution(self) -> dict[str, dict[str, Any]]:
        """Compute symbol evolution (base -> draft) for each Tier 1 draft in this session."""
        evolution: dict[str, dict[str, Any]] = {}
        for d in self.store.drafts(self.session):
            path = str(d["path"])
            if path == "/":
                continue
            vid = int(d["version_id"])
            base_vid = int(d["base_version_id"]) if d["base_version_id"] is not None else None
            if int(d["tier"]) != int(Tier.SOURCE):
                evolution[path] = {
                    "changed_lines": f"tier2 ({d['size']}B)",
                    "symbols": [],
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
                sem = self.store.plugins.extract_semantics_bytes(
                    path, self._row_bytes(base_row), self._row_bytes(draft_row)
                )
            evolution[path] = {
                "changed_lines": sem.changed_lines if sem is not None else "+0/-0",
                "symbols": list(format_symbol_tokens(sem)),
            }
        return evolution
