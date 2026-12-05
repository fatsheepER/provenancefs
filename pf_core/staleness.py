"""Universal reverse dependency and non-blocking staleness engine for ProvenanceFS v2.

Completely language- and test-framework-agnostic:
- Derives `STALE ARTIFACTS` (direct and transitive) by walking `pf_activity_writes`
  and `pf_activity_reads` against the session's live workspace versions.
- Derives `STALE COMMANDS` across the latest run of each normalized `(cmd, cwd)`,
  automatically clearing staleness when a command is re-executed against current inputs
  (even if the rebuilt artifact happens to be byte-identical).
- Powers `pf status`, `pf impact [paths...]`, and `pf check` without ever blocking
  execution or publication.
"""

from __future__ import annotations

import posixpath
import re
import sqlite3
import stat
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from .contracts import StaleArtifactRecord, Tier, normalize_relpath, validate_identifier
from .plugin_api import TestCaseOutcome, TestCaseStatus
from .queries import ShellSegment, is_pf_control_plane_subcommand, parse_shell_command
from .store import Store, parent_path

_LIST_SEP_OPS = frozenset({"&&", "||", ";", "&", "\n"})
_PIPE_SEP_OPS = frozenset({"|", "|&"})
_SIMPLE_REDIRECT_OPS = ("&>>", "&>", ">>", ">|", ">&", "<&", "<>", ">", "<")
_FD_REDIRECT_OPS = (">>", ">|", ">&", "<&", "<>", ">", "<")
_TAIL_COUNT_FLAG_RE = re.compile(r"^[+-]\d+[bkmKMGTPEZY]?$")
_HEAD_COUNT_FLAG_RE = re.compile(r"^-\d+[bkmKMGTPEZY]?$")
_CAT_SHORT_FLAGS = frozenset("AbeEnstTuv")
_CAT_LONG_FLAGS = frozenset(
    {
        "--show-all",
        "--number-nonblank",
        "--show-ends",
        "--number",
        "--squeeze-blank",
        "--show-tabs",
        "--show-nonprinting",
    }
)


@dataclass(frozen=True, slots=True)
class _NormTok:
    raw: str
    text: str
    is_op: bool = False
    was_quoted: bool = False


def _scan_backticks(text: str, start: int) -> int | None:
    """Scan a backtick command substitution starting at `text[start] == '`'`; return index after closing tick."""
    n = len(text)
    i = start + 1
    while i < n:
        ch = text[i]
        if ch == "\\":
            if i + 1 >= n:
                return None
            i += 2
            continue
        if ch == "`":
            return i + 1
        i += 1
    return None


def _scan_balanced_parens(text: str, start: int) -> int | None:
    """Scan balanced `(...)` starting at `text[start] == '('`, respecting shell quotes and escapes."""
    n = len(text)
    depth = 1
    i = start + 1
    in_single = False
    in_double = False
    while i < n:
        ch = text[i]
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\":
                if i + 1 >= n:
                    return None
                i += 2
                continue
            if ch == '"':
                in_double = False
                i += 1
                continue
            if ch == "$" and i + 1 < n and text[i + 1] == "(":
                end = _scan_balanced_parens(text, i + 1)
                if end is None:
                    return None
                i = end
                continue
            if ch == "`":
                end = _scan_backticks(text, i)
                if end is None:
                    return None
                i = end
                continue
            i += 1
            continue

        if ch == "\\":
            if i + 1 >= n:
                return None
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "`":
            end = _scan_backticks(text, i)
            if end is None:
                return None
            i = end
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth -= 1
            i += 1
            if depth == 0:
                return i
            continue
        i += 1
    return None


def _tokenize_shell_for_norm(cmd: str) -> list[_NormTok] | None:
    """Quote-preserving POSIX shell tokenizer for canonical command-key normalization.

    Returns `None` for heredocs (`<<`, `<<-`, `<<<`) or malformed/unclosed shell syntax
    so callers fall back to lossless whitespace collapsing without mangling content.
    """
    n = len(cmd)
    i = 0
    tokens: list[_NormTok] = []

    while i < n:
        ch = cmd[i]
        # Horizontal whitespace
        if ch in (" ", "\t", "\r"):
            i += 1
            continue
        # Line continuation `\<newline>` outside quotes
        if ch == "\\" and i + 1 < n and cmd[i + 1] == "\n":
            i += 2
            continue
        if ch == "\\" and i + 2 < n and cmd[i + 1] == "\r" and cmd[i + 2] == "\n":
            i += 3
            continue
        # Comment at token start
        if ch == "#":
            nl = cmd.find("\n", i)
            if nl == -1:
                break
            i = nl
            continue
        # Newline separator
        if ch == "\n":
            tokens.append(_NormTok(raw="\n", text="\n", is_op=True))
            i += 1
            continue
        # Heredoc / here-string: never mangle or drop bodies
        if cmd[i : i + 2] == "<<":
            return None
        # Process substitution `<(...)` or `>(...)` as a single opaque word token
        if cmd[i : i + 2] in ("<(", ">("):
            end = _scan_balanced_parens(cmd, i + 1)
            if end is None:
                return None
            piece = cmd[i:end]
            tokens.append(_NormTok(raw=piece, text=piece, is_op=False, was_quoted=True))
            i = end
            continue
        # Subshell `(...)` at token start as an opaque word token
        if ch == "(":
            end = _scan_balanced_parens(cmd, i)
            if end is None:
                return None
            piece = cmd[i:end]
            tokens.append(_NormTok(raw=piece, text=piece, is_op=False, was_quoted=True))
            i = end
            continue
        if ch == ")":
            return None
        # List & pipe operators
        if cmd[i : i + 2] in ("&&", "||", "|&"):
            op = cmd[i : i + 2]
            tokens.append(_NormTok(raw=op, text=op, is_op=True))
            i += 2
            continue
        # Simple redirect operators
        matched_redir: str | None = None
        for op in _SIMPLE_REDIRECT_OPS:
            if cmd.startswith(op, i):
                matched_redir = op
                break
        if matched_redir is not None:
            tokens.append(_NormTok(raw=matched_redir, text=matched_redir, is_op=True))
            i += len(matched_redir)
            continue
        if ch in (";", "&", "|"):
            tokens.append(_NormTok(raw=ch, text=ch, is_op=True))
            i += 1
            continue

        # Word token (may mix unquoted segments, single/double quotes, escapes, `$(...)`, backticks)
        raw_parts: list[str] = []
        text_parts: list[str] = []
        was_quoted = False
        while i < n:
            c = cmd[i]
            if c in (" ", "\t", "\r", "\n", ";", "&", "|", "<", ">", "(", ")"):
                break
            if c == "'":
                end = cmd.find("'", i + 1)
                if end == -1:
                    return None
                raw_parts.append(cmd[i : end + 1])
                text_parts.append(cmd[i + 1 : end])
                was_quoted = True
                i = end + 1
                continue
            if c == '"':
                start_q = i
                i += 1
                inner: list[str] = []
                closed = False
                while i < n:
                    dc = cmd[i]
                    if dc == "\\":
                        if i + 1 >= n:
                            return None
                        nxt = cmd[i + 1]
                        if nxt == "\n":
                            i += 2
                            continue
                        if nxt in ('"', "\\", "$", "`"):
                            inner.append(nxt)
                        else:
                            inner.append("\\" + nxt)
                        i += 2
                        continue
                    if dc == '"':
                        i += 1
                        closed = True
                        break
                    if dc == "$" and i + 1 < n and cmd[i + 1] == "(":
                        end = _scan_balanced_parens(cmd, i + 1)
                        if end is None:
                            return None
                        inner.append(cmd[i:end])
                        i = end
                        continue
                    if dc == "`":
                        end = _scan_backticks(cmd, i)
                        if end is None:
                            return None
                        inner.append(cmd[i:end])
                        i = end
                        continue
                    inner.append(dc)
                    i += 1
                if not closed:
                    return None
                raw_parts.append(cmd[start_q:i])
                text_parts.append("".join(inner))
                was_quoted = True
                continue
            if c == "\\":
                if i + 1 >= n:
                    return None
                if cmd[i + 1] == "\n":
                    i += 2
                    continue
                if cmd[i + 1] == "\r" and i + 2 < n and cmd[i + 2] == "\n":
                    i += 3
                    continue
                raw_parts.append(cmd[i : i + 2])
                text_parts.append(cmd[i + 1])
                was_quoted = True
                i += 2
                continue
            if c == "$" and i + 1 < n and cmd[i + 1] == "(":
                end = _scan_balanced_parens(cmd, i + 1)
                if end is None:
                    return None
                piece = cmd[i:end]
                raw_parts.append(piece)
                text_parts.append(piece)
                was_quoted = True
                i = end
                continue
            if c == "`":
                end = _scan_backticks(cmd, i)
                if end is None:
                    return None
                piece = cmd[i:end]
                raw_parts.append(piece)
                text_parts.append(piece)
                was_quoted = True
                i = end
                continue
            raw_parts.append(c)
            text_parts.append(c)
            i += 1

        word_raw = "".join(raw_parts)
        word_text = "".join(text_parts)
        # POSIX IO_NUMBER: unquoted all-digit token immediately adjacent to `<` or `>`
        if (
            not was_quoted
            and word_text.isdigit()
            and i < n
            and cmd[i] in ("<", ">")
            and cmd[i : i + 2] not in ("<(", ">(")
        ):
            if cmd[i : i + 2] == "<<":
                return None
            matched_fd_op: str | None = None
            for op in _FD_REDIRECT_OPS:
                if cmd.startswith(op, i):
                    matched_fd_op = op
                    break
            if matched_fd_op is not None:
                combined = word_text + matched_fd_op
                tokens.append(_NormTok(raw=combined, text=combined, is_op=True))
                i += len(matched_fd_op)
                continue

        tokens.append(_NormTok(raw=word_raw, text=word_text, is_op=False, was_quoted=was_quoted))

    return tokens


def _split_shell_pipelines(
    cmd: str,
) -> list[tuple[str | None, list[tuple[str | None, list[_NormTok]]]]] | None:
    """Split `cmd` into `[(list_op, [(pipe_op, seg_tokens), ...]), ...]` or `None` on heredoc/syntax anomaly."""
    tokens = _tokenize_shell_for_norm(cmd)
    if tokens is None:
        return None
    if not tokens:
        return []

    # Drop newlines that act purely as line-continuations after operators or at boundaries.
    cleaned: list[_NormTok] = []
    for tok in tokens:
        if (
            tok.is_op
            and tok.text == "\n"
            and (
                not cleaned
                or (cleaned[-1].is_op and cleaned[-1].text in (_LIST_SEP_OPS | _PIPE_SEP_OPS))
            )
        ):
            continue
        cleaned.append(tok)
    while cleaned and cleaned[-1].is_op and cleaned[-1].text == "\n":
        cleaned.pop()
    if not cleaned:
        return []

    list_entries: list[tuple[str | None, list[_NormTok]]] = []
    pending_list_op: str | None = None
    cur: list[_NormTok] = []
    for tok in cleaned:
        if tok.is_op and tok.text in _LIST_SEP_OPS:
            if not cur:
                return None
            list_entries.append((pending_list_op, cur))
            cur = []
            pending_list_op = ";" if tok.text == "\n" else tok.text
        else:
            cur.append(tok)
    if cur:
        list_entries.append((pending_list_op, cur))
    elif pending_list_op in ("&&", "||"):
        return None
    elif pending_list_op == "&":
        # Preserve trailing background `&` conservatively by falling back.
        return None

    result: list[tuple[str | None, list[tuple[str | None, list[_NormTok]]]]] = []
    for list_op, entry_tokens in list_entries:
        pipe_segs: list[tuple[str | None, list[_NormTok]]] = []
        pending_pipe_op: str | None = None
        seg: list[_NormTok] = []
        for tok in entry_tokens:
            if tok.is_op and tok.text in _PIPE_SEP_OPS:
                if not seg:
                    return None
                pipe_segs.append((pending_pipe_op, seg))
                seg = []
                pending_pipe_op = tok.text
            else:
                seg.append(tok)
        if not seg:
            return None
        pipe_segs.append((pending_pipe_op, seg))
        result.append((list_op, pipe_segs))

    return result


def _strip_stderr_to_stdout(seg_tokens: Sequence[_NormTok]) -> list[_NormTok]:
    """Strip harmless `2>&1` redirections from a single pipe segment."""
    out: list[_NormTok] = []
    i = 0
    n = len(seg_tokens)
    while i < n:
        tok = seg_tokens[i]
        if (
            tok.is_op
            and tok.text == "2>&"
            and i + 1 < n
            and not seg_tokens[i + 1].is_op
            and seg_tokens[i + 1].text == "1"
        ):
            i += 2
            continue
        out.append(tok)
        i += 1
    return out if out else list(seg_tokens)


_TIMEOUT_VALUE_FLAGS = frozenset({"-k", "-s", "--kill-after", "--signal"})
_TIMEOUT_BOOL_FLAGS = frozenset({"-v", "--verbose", "--preserve-status", "--foreground"})
_TIMEOUT_DURATION_RE = re.compile(r"^\d+(?:\.\d+)?[smhd]?$")


def _strip_leading_time(seg_tokens: Sequence[_NormTok]) -> list[_NormTok]:
    """Strip leading shell `time` timing wrapper (`time`, `time -p`, `time --`) when followed by a command."""
    toks = list(seg_tokens)
    while toks:
        first = toks[0]
        if first.is_op or first.was_quoted or first.text != "time":
            break
        idx = 1
        while idx < len(toks) and not toks[idx].is_op and not toks[idx].was_quoted and toks[idx].text == "-p":
            idx += 1
        if idx < len(toks) and not toks[idx].is_op and not toks[idx].was_quoted and toks[idx].text == "--":
            idx += 1
        if idx >= len(toks) or not any(not t.is_op for t in toks[idx:]):
            break
        toks = toks[idx:]
    return toks


def _strip_leading_timeout(seg_tokens: Sequence[_NormTok]) -> list[_NormTok]:
    """Strip leading `timeout [flags] <dur>` wrapper when followed by a command."""
    toks = list(seg_tokens)
    while toks:
        first = toks[0]
        if first.is_op or first.was_quoted or PurePosixPath(first.text).name != "timeout":
            break
        idx = 1
        valid = True
        while idx < len(toks):
            t = toks[idx]
            if t.is_op:
                valid = False
                break
            if t.was_quoted:
                break
            txt = t.text
            if txt == "--":
                idx += 1
                break
            if txt in _TIMEOUT_VALUE_FLAGS:
                if idx + 1 >= len(toks) or toks[idx + 1].is_op:
                    valid = False
                    break
                idx += 2
                continue
            if txt in _TIMEOUT_BOOL_FLAGS or txt.startswith(("--signal=", "--kill-after=")):
                idx += 1
                continue
            if txt.startswith(("-s", "-k")) and len(txt) > 2:
                idx += 1
                continue
            if txt.startswith("-") and txt != "-":
                valid = False
                break
            break
        if not valid or idx >= len(toks):
            break
        dur_tok = toks[idx]
        if dur_tok.is_op or not _TIMEOUT_DURATION_RE.fullmatch(dur_tok.text):
            break
        idx += 1
        if idx >= len(toks) or not any(not t.is_op for t in toks[idx:]):
            break
        toks = toks[idx:]
    return toks


def _strip_leading_timing_wrappers(seg_tokens: Sequence[_NormTok]) -> list[_NormTok]:
    """Strip any combination of leading `time` and `timeout` wrappers until fixed point."""
    toks = list(seg_tokens)
    while True:
        nxt = _strip_leading_timeout(_strip_leading_time(toks))
        if len(nxt) == len(toks):
            return nxt
        toks = nxt


def _is_harmless_mkdir_p_segment(seg_tokens: Sequence[_NormTok]) -> bool:
    """Return True if `seg_tokens` is a pure `mkdir -p <dir...>` with no redirections or mode flags."""
    if len(seg_tokens) < 3 or any(t.is_op for t in seg_tokens):
        return False
    first = seg_tokens[0]
    if first.was_quoted or PurePosixPath(first.text).name != "mkdir":
        return False
    saw_p = False
    saw_dir = False
    after_dd = False
    for tok in seg_tokens[1:]:
        txt = tok.text
        if not after_dd and not tok.was_quoted and txt == "--":
            after_dd = True
            continue
        if not after_dd and not tok.was_quoted and txt in ("-p", "--parents"):
            saw_p = True
            continue
        if not after_dd and not tok.was_quoted and txt.startswith("-"):
            return False
        if txt:
            saw_dir = True
    return saw_p and saw_dir


def _is_pure_head_or_tail_args(args: Sequence[str], *, count_flag_re: re.Pattern[str]) -> bool:
    i = 0
    after_double_dash = False
    while i < len(args):
        a = args[i]
        if after_double_dash:
            if a != "-":
                return False
            i += 1
            continue
        if a == "--":
            after_double_dash = True
            i += 1
            continue
        if a == "-":
            i += 1
            continue
        if a in ("-n", "-c", "--lines", "--bytes"):
            if i + 1 >= len(args):
                return False
            i += 2
            continue
        if a in ("-q", "--quiet", "--silent", "-v", "--verbose", "-z", "--zero-terminated"):
            i += 1
            continue
        if a.startswith(("--lines=", "--bytes=")):
            i += 1
            continue
        if (a.startswith("-n") or a.startswith("-c")) and len(a) > 2:
            i += 1
            continue
        if count_flag_re.fullmatch(a):
            i += 1
            continue
        return False
    return True


def _is_pure_cat_args(args: Sequence[str]) -> bool:
    after_double_dash = False
    for a in args:
        if after_double_dash:
            if a != "-":
                return False
            continue
        if a == "--":
            after_double_dash = True
            continue
        if a == "-":
            continue
        if a in _CAT_LONG_FLAGS:
            continue
        if a.startswith("-") and len(a) > 1 and not a.startswith("--") and set(a[1:]) <= _CAT_SHORT_FLAGS:
            continue
        return False
    return True


def _is_pure_display_pipe_segment(seg_tokens: Sequence[_NormTok]) -> bool:
    """Return True if `seg_tokens` (after `2>&1` stripping) is a pure stdin-paging `tail`/`head`/`cat` segment."""
    if not seg_tokens or any(t.is_op for t in seg_tokens):
        return False
    cmd_name = PurePosixPath(seg_tokens[0].text).name
    args = [t.text for t in seg_tokens[1:]]
    if cmd_name == "tail":
        return _is_pure_head_or_tail_args(args, count_flag_re=_TAIL_COUNT_FLAG_RE)
    if cmd_name == "head":
        return _is_pure_head_or_tail_args(args, count_flag_re=_HEAD_COUNT_FLAG_RE)
    if cmd_name == "cat":
        return _is_pure_cat_args(args)
    return False


def normalize_command_key(cmd: str, cwd: str = ".") -> tuple[str, str]:
    """Return a canonical `(cmd, cwd)` identity for deduplicating repeated runs.

    Strips strictly non-semantic display and timing wrappers (`time`, `2>&1`, trailing
    pure display-only `| tail`/`| head`/`| cat` without file redirections or file operands,
    and no-op leading `cd <norm_cwd> &&`) while leaving `activities.cmd` lossless in SQLite
    and falling back to plain whitespace normalization on heredocs or unparseable syntax.
    """
    raw_cwd = (cwd or ".").strip()
    norm_cwd = posixpath.normpath(raw_cwd) if raw_cwd else "."
    if not norm_cwd:
        norm_cwd = "."

    fallback_cmd = " ".join((cmd or "").strip().split())
    if not fallback_cmd:
        return ("", norm_cwd)

    pipelines = _split_shell_pipelines(cmd)
    if not pipelines:
        return (fallback_cmd, norm_cwd)

    norm_entries: list[tuple[str | None, list[list[_NormTok]]]] = []
    for list_op, pipe_segs in pipelines:
        cleaned_segs = [_strip_stderr_to_stdout(seg) for _, seg in pipe_segs]
        if cleaned_segs:
            cleaned_segs[0] = _strip_leading_timing_wrappers(cleaned_segs[0])
        while len(cleaned_segs) > 1 and _is_pure_display_pipe_segment(cleaned_segs[-1]):
            cleaned_segs.pop()
        norm_entries.append((list_op, cleaned_segs))

    # Drop harmless `mkdir -p <dir...> &&` prefixes (both leading and after `&&`/`;`, e.g. `cd /app && mkdir -p out && ...`).
    idx = 0
    while idx < len(norm_entries):
        if (
            idx + 1 < len(norm_entries)
            and norm_entries[idx + 1][0] == "&&"
            and (idx == 0 or norm_entries[idx][0] in ("&&", ";"))
            and len(norm_entries[idx][1]) == 1
            and _is_harmless_mkdir_p_segment(norm_entries[idx][1][0])
        ):
            preserved_op = norm_entries[idx][0] if idx > 0 else None
            norm_entries[idx + 1] = (preserved_op, norm_entries[idx + 1][1])
            norm_entries.pop(idx)
            continue
        idx += 1

    # Drop a leading no-op `cd <dir> &&` when `<dir>` matches `norm_cwd`.
    while len(norm_entries) >= 2 and norm_entries[1][0] == "&&":
        first_segs = norm_entries[0][1]
        if len(first_segs) == 1 and len(first_segs[0]) == 2:
            c0, c1 = first_segs[0]
            if (
                not c0.is_op
                and not c0.was_quoted
                and c0.text == "cd"
                and not c1.is_op
                and c1.text
                and not c1.text.startswith("-")
                and posixpath.normpath(c1.text) == norm_cwd
            ):
                norm_entries = [(None, norm_entries[1][1]), *norm_entries[2:]]
                continue
        break

    parts: list[str] = []
    for idx, (list_op, segs) in enumerate(norm_entries):
        pipe_str = " | ".join(" ".join(t.raw for t in seg) for seg in segs)
        if idx > 0 and list_op is not None:
            parts.append(list_op)
        parts.append(pipe_str)

    norm_cmd = " ".join(parts).strip()
    return (norm_cmd or fallback_cmd, norm_cwd)


def compact_cmd(cmd: str, max_chars: int = 120) -> str:
    """Collapse multiline/excessive whitespace in a command string and bound its length."""
    cleaned = " ".join(str(cmd or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[: max(0, max_chars)]
    return cleaned[: max_chars - 3] + "..."


@dataclass(frozen=True, slots=True)
class LiveFileNode:
    """Snapshot of a live non-directory file in a session."""

    path: str
    version_id: int
    version: int
    tier: Tier
    mode: int
    sha256: str | None = None

    @property
    def handle(self) -> str:
        return f"{self.path}@v{self.version}"


@dataclass(frozen=True, slots=True)
class InputDrift:
    """An upstream input whose live version has moved (or been deleted) since an activity ran."""

    input_path: str
    built_from_version_id: int
    built_from_version: int
    current_version_id: int | None
    current_version: int | None
    deleted: bool = False

    def format_short(self) -> str:
        if self.deleted or self.current_version is None:
            return f"from {self.input_path}@v{self.built_from_version}, now deleted"
        return f"from {self.input_path}@v{self.built_from_version}, now @v{self.current_version}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_path": self.input_path,
            "built_from_version_id": self.built_from_version_id,
            "built_from_version": self.built_from_version,
            "current_version_id": self.current_version_id,
            "current_version": self.current_version,
            "deleted": self.deleted,
        }


@dataclass(frozen=True, slots=True)
class StaleArtifactDetail:
    """Rich non-blocking staleness record for a derived workspace artifact."""

    artifact_path: str
    artifact_version_id: int
    artifact_version: int
    artifact_tier: Tier
    producer_act_id: str
    producer_cmd: str
    producer_exit_code: int | None
    direct_drifts: tuple[InputDrift, ...] = ()
    transitive_via: tuple[str, ...] = ()
    root_drifts: tuple[InputDrift, ...] = ()
    in_trunk: bool = False
    in_trunk_dir: bool = True

    @property
    def handle(self) -> str:
        return f"{self.artifact_path}@v{self.artifact_version}"

    @property
    def is_transitive(self) -> bool:
        return not self.direct_drifts and bool(self.transitive_via)

    @property
    def scope_rank(self) -> int:
        """Objective trunk-membership ranking (zero hardcoded directory/filename rules).

        0 (Tier A): tracked on trunk (`in_trunk == True`).
        1 (Tier A): unpublished artifact inside an existing trunk subdirectory.
        2 (Tier A): unpublished artifact at workspace root (no directory slash).
        3 (Tier B): unpublished artifact inside a private subdirectory never tracked on trunk.
        """
        if self.in_trunk:
            return 0
        if "/" not in self.artifact_path:
            return 2
        if self.in_trunk_dir:
            return 1
        return 3

    @property
    def tier(self) -> str:
        return "A" if self.scope_rank < 3 else "B"

    def to_contract_records(self) -> list[StaleArtifactRecord]:
        """Convert to canonical `pf_core.contracts.StaleArtifactRecord` entries."""
        source_drifts = self.direct_drifts if self.direct_drifts else self.root_drifts
        records: list[StaleArtifactRecord] = []
        for drift in source_drifts:
            records.append(
                StaleArtifactRecord(
                    artifact_path=self.artifact_path,
                    artifact_version=self.artifact_version,
                    producer_act_id=self.producer_act_id,
                    input_path=drift.input_path,
                    built_from_version=drift.built_from_version,
                    current_version=drift.current_version if drift.current_version is not None else 0,
                )
            )
        return records

    def format_compact(self) -> str:
        """Render exact compact AXI representation matching `StaleArtifactRecord.format_compact()`."""
        if self.direct_drifts:
            reasons = "; ".join(d.format_short() for d in self.direct_drifts)
            return f"{self.artifact_path}@v{self.artifact_version} ({reasons})"
        via_str = ", ".join(self.transitive_via)
        if self.root_drifts:
            root_str = "; ".join(d.format_short() for d in self.root_drifts)
            return f"{self.artifact_path}@v{self.artifact_version} (via {via_str}; {root_str})"
        return f"{self.artifact_path}@v{self.artifact_version} (via {via_str})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_path": self.artifact_path,
            "artifact_version_id": self.artifact_version_id,
            "artifact_version": self.artifact_version,
            "handle": self.handle,
            "artifact_tier": int(self.artifact_tier),
            "producer_act_id": self.producer_act_id,
            "producer_cmd": self.producer_cmd,
            "producer_exit_code": self.producer_exit_code,
            "is_transitive": self.is_transitive,
            "direct_drifts": [d.to_dict() for d in self.direct_drifts],
            "transitive_via": list(self.transitive_via),
            "root_drifts": [d.to_dict() for d in self.root_drifts],
            "in_trunk": self.in_trunk,
            "in_trunk_dir": self.in_trunk_dir,
            "scope_rank": self.scope_rank,
            "tier": self.tier,
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class StaleCommandRecord:
    """Non-blocking staleness record for the latest run of an observed command."""

    act_id: str
    session_id: str
    cmd: str
    cwd: str
    exit_code: int | None
    duration_ms: int | None
    direct_drifts: tuple[InputDrift, ...] = ()
    transitive_via: tuple[str, ...] = ()
    root_drifts: tuple[InputDrift, ...] = ()
    produced_paths: tuple[str, ...] = ()
    reads_trunk_path: bool = False

    @property
    def is_transitive(self) -> bool:
        return not self.direct_drifts and bool(self.transitive_via)

    def format_compact(self, *, max_cmd_chars: int = 120) -> str:
        rc = "running" if self.exit_code is None else f"exit={self.exit_code}"
        cmd_preview = compact_cmd(self.cmd, max_chars=max_cmd_chars)
        if self.direct_drifts:
            reasons = "; ".join(d.format_short() for d in self.direct_drifts)
            return f"{self.act_id}: {cmd_preview} ({rc}; {reasons})"
        via_str = ", ".join(self.transitive_via)
        if self.root_drifts:
            root_str = "; ".join(d.format_short() for d in self.root_drifts)
            return f"{self.act_id}: {cmd_preview} ({rc}; via {via_str}; {root_str})"
        return f"{self.act_id}: {cmd_preview} ({rc}; via {via_str})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "session_id": self.session_id,
            "cmd": self.cmd,
            "cwd": self.cwd,
            "exit_code": self.exit_code,
            "duration_ms": self.duration_ms,
            "is_transitive": self.is_transitive,
            "direct_drifts": [d.to_dict() for d in self.direct_drifts],
            "transitive_via": list(self.transitive_via),
            "root_drifts": [d.to_dict() for d in self.root_drifts],
            "produced_paths": list(self.produced_paths),
            "reads_trunk_path": self.reads_trunk_path,
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class DependentArtifact:
    """A currently fresh artifact known to depend on a queried target path."""

    artifact_path: str
    artifact_version: int
    artifact_tier: Tier
    producer_act_id: str
    producer_cmd: str
    via_paths: tuple[str, ...] = ()

    @property
    def handle(self) -> str:
        return f"{self.artifact_path}@v{self.artifact_version}"

    def format_compact(self, *, max_cmd_chars: int = 120) -> str:
        cmd_preview = compact_cmd(self.producer_cmd, max_chars=max_cmd_chars)
        return f"{self.handle} (by {self.producer_act_id}: {cmd_preview})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_path": self.artifact_path,
            "artifact_version": self.artifact_version,
            "handle": self.handle,
            "artifact_tier": int(self.artifact_tier),
            "producer_act_id": self.producer_act_id,
            "producer_cmd": self.producer_cmd,
            "via_paths": list(self.via_paths),
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class DependentCommand:
    """A currently fresh latest command known to read a queried target path (directly or via artifact)."""

    act_id: str
    cmd: str
    cwd: str
    exit_code: int | None
    via_paths: tuple[str, ...] = ()

    def format_compact(self, *, max_cmd_chars: int = 120) -> str:
        cmd_preview = compact_cmd(self.cmd, max_chars=max_cmd_chars)
        rc = self.exit_code if self.exit_code is not None else "running"
        return f"{self.act_id}: {cmd_preview} (exit={rc})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "cmd": self.cmd,
            "cwd": self.cwd,
            "exit_code": self.exit_code,
            "via_paths": list(self.via_paths),
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class StaleTestRecord:
    """Non-blocking case-level staleness record derived when a TestParserPlugin matched."""

    act_id: str
    framework: str
    nodeid: str
    last_status: TestCaseStatus
    message_head: str | None = None
    file_path: str | None = None
    direct_drifts: tuple[InputDrift, ...] = ()
    transitive_via: tuple[str, ...] = ()
    root_drifts: tuple[InputDrift, ...] = ()

    @property
    def is_transitive(self) -> bool:
        return not self.direct_drifts and bool(self.transitive_via)

    def format_compact(self) -> str:
        badge = f"[{self.last_status}, {self.act_id}]"
        if self.direct_drifts:
            reasons = "; ".join(d.format_short() for d in self.direct_drifts)
            return f"{self.nodeid} {badge} ({reasons})"
        via_str = ", ".join(self.transitive_via)
        if self.root_drifts:
            root_str = "; ".join(d.format_short() for d in self.root_drifts)
            return f"{self.nodeid} {badge} (via {via_str}; {root_str})"
        return f"{self.nodeid} {badge} (via {via_str})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "framework": self.framework,
            "nodeid": self.nodeid,
            "last_status": str(self.last_status),
            "message_head": self.message_head,
            "file_path": self.file_path,
            "is_transitive": self.is_transitive,
            "direct_drifts": [d.to_dict() for d in self.direct_drifts],
            "transitive_via": list(self.transitive_via),
            "root_drifts": [d.to_dict() for d in self.root_drifts],
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class DependentTest:
    """A currently fresh test case whose latest run depended on a queried target path."""

    act_id: str
    framework: str
    nodeid: str
    status: TestCaseStatus
    message_head: str | None = None
    file_path: str | None = None
    via_paths: tuple[str, ...] = ()

    def format_compact(self) -> str:
        tail = f" - {self.message_head}" if self.message_head and self.status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR) else ""
        return f"{self.nodeid} [{self.status}, {self.act_id}]{tail}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "framework": self.framework,
            "nodeid": self.nodeid,
            "status": str(self.status),
            "message_head": self.message_head,
            "file_path": self.file_path,
            "via_paths": list(self.via_paths),
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class StalenessReport:
    """Complete non-blocking staleness snapshot for a session."""

    session_id: str
    stale_artifacts: tuple[StaleArtifactDetail, ...]
    stale_commands: tuple[StaleCommandRecord, ...]
    stale_tests: tuple[StaleTestRecord, ...] = ()

    @property
    def is_fresh(self) -> bool:
        return not self.stale_artifacts and not self.stale_commands and not self.stale_tests

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "fresh": self.is_fresh,
            "stale_artifact_count": len(self.stale_artifacts),
            "stale_command_count": len(self.stale_commands),
            "stale_test_count": len(self.stale_tests),
            "stale_artifacts": [a.to_dict() for a in self.stale_artifacts],
            "stale_commands": [c.to_dict() for c in self.stale_commands],
            "stale_tests": [t.to_dict() for t in self.stale_tests],
        }


@dataclass(frozen=True, slots=True)
class ImpactReport:
    """Path-scoped reverse dependency & staleness report (`pf impact [paths...]`)."""

    session_id: str
    target_paths: tuple[str, ...]
    stale_artifacts: tuple[StaleArtifactDetail, ...]
    stale_commands: tuple[StaleCommandRecord, ...]
    fresh_artifacts: tuple[DependentArtifact, ...] = ()
    fresh_commands: tuple[DependentCommand, ...] = ()
    stale_tests: tuple[StaleTestRecord, ...] = ()
    fresh_tests: tuple[DependentTest, ...] = ()

    @property
    def is_fresh(self) -> bool:
        return not self.stale_artifacts and not self.stale_commands and not self.stale_tests

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "target_paths": list(self.target_paths),
            "fresh": self.is_fresh,
            "stale_artifact_count": len(self.stale_artifacts),
            "stale_command_count": len(self.stale_commands),
            "stale_test_count": len(self.stale_tests),
            "stale_artifacts": [a.to_dict() for a in self.stale_artifacts],
            "stale_commands": [c.to_dict() for c in self.stale_commands],
            "stale_tests": [t.to_dict() for t in self.stale_tests],
            "fresh_artifacts": [a.to_dict() for a in self.fresh_artifacts],
            "fresh_commands": [c.to_dict() for c in self.fresh_commands],
            "fresh_tests": [t.to_dict() for t in self.fresh_tests],
        }


@dataclass(frozen=True, slots=True)
class _InFlightWrite:
    """A Tier-2 artifact write flushed to SQLite/CAS inside a still-running activity."""

    act_id: str
    session_id: str
    cmd: str
    cwd: str
    started_ns: int
    rowid: int
    path: str
    version_id: int
    basis: int
    ts_ns: int
    event_id: int


@dataclass(slots=True)
class _ActivityInfo:
    act_id: str
    session_id: str
    cmd: str
    cwd: str
    exit_code: int | None
    duration_ms: int | None
    started_ns: int
    ended_ns: int | None
    rowid: int
    reads: dict[str, tuple[int, int, Tier]]  # path -> (version_id, version_num, tier)
    writes: dict[str, tuple[int, int, Tier]]  # path -> (version_id, version_num, tier)
    read_first_ns: dict[str, int | None] = field(default_factory=dict)
    write_done_ns: dict[str, int | None] = field(default_factory=dict)
    test_framework: str | None = None
    test_cases: list[TestCaseOutcome] = field(default_factory=list)


def _causal_reads_for_artifact(act: _ActivityInfo, artifact_path: str) -> list[str]:
    """Return sorted read paths of `act` that causally precede `artifact_path`.

    When either `first_read_ns` or `write_done_ns` is missing (`None`, e.g. legacy
    stores or synthetic activities without `pf-trace`), conservatively treat the read
    as a causal input so zero true lineage dependencies are dropped.
    """
    write_ns = act.write_done_ns.get(artifact_path)
    causal: list[str] = []
    for in_path in sorted(act.reads):
        if in_path == artifact_path:
            continue
        read_ns = act.read_first_ns.get(in_path)
        if read_ns is None or write_ns is None or read_ns <= write_ns:
            causal.append(in_path)
    return causal


def _dedupe_drifts(drifts: Sequence[InputDrift]) -> tuple[InputDrift, ...]:
    seen: dict[tuple[str, int, int | None, bool], InputDrift] = {}
    for d in drifts:
        key = (d.input_path, d.built_from_version, d.current_version, d.deleted)
        seen.setdefault(key, d)
    return tuple(sorted(seen.values(), key=lambda x: (x.input_path, x.built_from_version)))


_PYTHON_BIN_RE = re.compile(r"^python(?:[23](?:\.\d+)?)?$")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SHELL_BIN_NAMES = frozenset({"sh", "bash", "dash", "zsh", "ash", "ksh"})
_SHELL_COMPOUND_PREFIXES = frozenset({"do", "then", "else", "elif", "if", "while", "until", "!"})
_SHELL_SYNTAX_NOOPS = frozenset({"done", "fi", "esac", "for", "{", "}"})

_READONLY_GIT_SUBCMDS = frozenset(
    {
        "status",
        "diff",
        "log",
        "show",
        "rev-parse",
        "rev-list",
        "ls-files",
        "ls-tree",
        "cat-file",
        "grep",
        "blame",
        "annotate",
        "describe",
        "shortlog",
        "whatchanged",
        "name-rev",
        "merge-base",
        "for-each-ref",
        "show-ref",
        "symbolic-ref",
        "check-ignore",
        "check-attr",
        "var",
        "help",
        "version",
        "count-objects",
        "reflog",
    }
)
_GIT_GLOBAL_VALUE_FLAGS = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix"})

_READONLY_INSPECTION_CMDS = frozenset(
    {
        "cd",
        "pwd",
        "true",
        "false",
        ":",
        "pushd",
        "popd",
        "dirs",
        "ls",
        "ll",
        "dir",
        "tree",
        "stat",
        "file",
        "readlink",
        "realpath",
        "dirname",
        "basename",
        "du",
        "df",
        "find",
        "fd",
        "locate",
        "cat",
        "tac",
        "nl",
        "head",
        "tail",
        "less",
        "more",
        "wc",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "ag",
        "ack",
        "cut",
        "tr",
        "sort",
        "uniq",
        "comm",
        "diff",
        "cmp",
        "colordiff",
        "strings",
        "od",
        "hexdump",
        "xxd",
        "jq",
        "yq",
        "md5sum",
        "sha1sum",
        "sha256sum",
        "cksum",
        "echo",
        "printf",
        "which",
        "type",
        "command",
        "whereis",
        "hash",
        "env",
        "printenv",
        "id",
        "whoami",
        "uname",
        "hostname",
        "date",
        "uptime",
        "nproc",
        "free",
        "lscpu",
        "lsblk",
        "ps",
        "top",
        "pgrep",
        "test",
        "[",
        "[[",
    }
)
_FIND_MUTATING_OR_EXEC_FLAGS = frozenset(
    {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"}
)


def _unwrap_segment_command(seg: ShellSegment) -> tuple[str | None, tuple[str, ...]]:
    """Unwrap shell compound keywords (`do`, `then`, `!`) and transparent wrappers (`time`, `nohup`, `timeout`)."""
    cmd_name = seg.cmd_name
    args = list(seg.args)

    while cmd_name is not None:
        if cmd_name in _SHELL_COMPOUND_PREFIXES:
            idx = 0
            while idx < len(args) and _ENV_ASSIGN_RE.match(args[idx]):
                idx += 1
            if idx >= len(args):
                return None, ()
            cmd_name = PurePosixPath(args[idx]).name
            args = args[idx + 1 :]
            continue

        if cmd_name == "command":
            idx = 0
            lookup_only = False
            while idx < len(args):
                a = args[idx]
                if a == "--":
                    idx += 1
                    break
                if not a.startswith("-") or a == "-":
                    break
                if any(ch in ("v", "V") for ch in a[1:]):
                    lookup_only = True
                    break
                idx += 1
            if lookup_only or idx >= len(args):
                break
            cmd_name = PurePosixPath(args[idx]).name
            args = args[idx + 1 :]
            continue

        if cmd_name == "time":
            idx = 0
            while idx < len(args) and args[idx].startswith("-") and args[idx] != "--":
                idx += 1
            if idx < len(args) and args[idx] == "--":
                idx += 1
            if idx >= len(args):
                break
            cmd_name = PurePosixPath(args[idx]).name
            args = args[idx + 1 :]
            continue

        if cmd_name == "nohup":
            if not args:
                break
            cmd_name = PurePosixPath(args[0]).name
            args = args[1:]
            continue

        if cmd_name == "timeout":
            idx = 0
            while idx < len(args):
                a = args[idx]
                if a == "--":
                    idx += 1
                    break
                if a in ("-k", "-s", "--kill-after", "--signal"):
                    idx += 2
                    continue
                if a.startswith("-"):
                    idx += 1
                    continue
                break
            # Skip duration positional argument.
            if idx + 1 >= len(args):
                break
            idx += 1
            cmd_name = PurePosixPath(args[idx]).name
            args = args[idx + 1 :]
            continue

        break

    return cmd_name, tuple(args)


def _is_sed_inplace(args: Sequence[str]) -> bool:
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            break
        if arg == "--in-place" or arg.startswith("--in-place="):
            return True
        if arg in ("-e", "-f", "--expression", "--file"):
            i += 2
            continue
        if arg.startswith("--"):
            i += 1
            continue
        if arg.startswith("-") and len(arg) > 1:
            for ch in arg[1:]:
                if ch == "i":
                    return True
                if ch in ("e", "f"):
                    break
        i += 1
    return False


def _is_sed_readonly(args: Sequence[str]) -> bool:
    if _is_sed_inplace(args):
        return False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            break
        if arg in ("--quiet", "--silent"):
            return True
        if arg in ("-e", "-f", "--expression", "--file"):
            i += 2
            continue
        if arg.startswith("--"):
            i += 1
            continue
        if arg.startswith("-") and len(arg) > 1:
            for ch in arg[1:]:
                if ch == "n":
                    return True
                if ch in ("e", "f"):
                    break
        i += 1
    return False


def _is_perl_inplace(args: Sequence[str]) -> bool:
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            break
        if arg in ("-e", "-E", "-I", "-M", "-m", "-x", "-C"):
            i += 2
            continue
        if not arg.startswith("-") or arg == "-":
            break
        if arg.startswith("--"):
            i += 1
            continue
        for ch in arg[1:]:
            if ch == "i":
                return True
            if ch in ("e", "E", "I", "M", "m"):
                break
        i += 1
    return False


def _has_python_inline_flag(args: Sequence[str]) -> bool:
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--", "-") or not arg.startswith("-"):
            return False
        if arg == "-m":
            return False
        if arg in ("-W", "-X", "--check-hash-based-pycs"):
            i += 2
            continue
        if arg.startswith("--"):
            i += 1
            continue
        for ch in arg[1:]:
            if ch == "c":
                return True
            if ch == "m":
                return False
            if ch in ("W", "X"):
                break
        i += 1
    return False


def _has_shell_inline_flag(args: Sequence[str]) -> bool:
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--", "-") or (not arg.startswith("-") and not arg.startswith("+")):
            return False
        if arg in ("-o", "+o", "--rcfile", "--init-file"):
            i += 2
            continue
        if arg.startswith("--") or arg.startswith("+"):
            i += 1
            continue
        if "c" in arg[1:]:
            return True
        i += 1
    return False


def _has_node_inline_flag(args: Sequence[str]) -> bool:
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--", "-") or not arg.startswith("-"):
            return False
        if arg in ("-e", "--eval", "-p", "--print") or arg.startswith("--eval=") or arg.startswith("--print="):
            return True
        if arg in ("-r", "--require", "-C", "--conditions", "--import", "--loader", "--input-type"):
            i += 2
            continue
        if arg.startswith("--"):
            i += 1
            continue
        if any(ch in ("e", "p") for ch in arg[1:]):
            return True
        i += 1
    return False


def _has_perl_inline_flag(args: Sequence[str]) -> bool:
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--", "-") or not arg.startswith("-"):
            return False
        if arg in ("-I", "-M", "-m", "-x", "-C"):
            i += 2
            continue
        if arg.startswith("--"):
            i += 1
            continue
        for ch in arg[1:]:
            if ch in ("e", "E"):
                return True
            if ch in ("I", "M", "m"):
                break
        i += 1
    return False


def _has_ruby_inline_flag(args: Sequence[str]) -> bool:
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--", "-") or not arg.startswith("-"):
            return False
        if arg in ("-I", "-r", "-C", "-E", "-K", "-F"):
            i += 2
            continue
        if arg.startswith("--"):
            i += 1
            continue
        for ch in arg[1:]:
            if ch == "e":
                return True
            if ch in ("I", "r", "C", "E", "K", "F"):
                break
        i += 1
    return False


def _is_readonly_git(args: Sequence[str]) -> bool:
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("-h", "--help", "-v", "--version"):
            return True
        if arg in _GIT_GLOBAL_VALUE_FLAGS:
            i += 2
            continue
        if arg.startswith("-"):
            i += 1
            continue
        subcmd = arg
        rest = args[i + 1 :]
        if subcmd in _READONLY_GIT_SUBCMDS:
            return True
        if subcmd == "branch":
            if not rest:
                return True
            mutating = {"-d", "-D", "--delete", "-m", "-M", "--move", "-c", "-C", "--copy", "-f", "--force", "--set-upstream-to", "-u", "--unset-upstream"}
            if any(a in mutating or a.startswith("--set-upstream-to=") for a in rest):
                return False
            readonly_flags = {"-a", "--all", "-r", "--remotes", "-v", "-vv", "--verbose", "--list", "-l", "--show-current", "--contains", "--no-contains", "--merged", "--no-merged"}
            return all(a.startswith("-") and (a in readonly_flags or a.startswith("--contains=") or a.startswith("--merged=")) for a in rest)
        return False
    return True


def _is_source_edit_mutator_segment(cmd_name: str, args: Sequence[str], seg: ShellSegment) -> bool:
    """Return True for explicit shell source-mutation commands (`cat >`, `cat >>`, `sed -i`, `perl -i`)."""
    if cmd_name == "cat" and seg.has_file_output_redirect:
        return True
    if cmd_name == "sed" and _is_sed_inplace(args):
        return True
    return bool(cmd_name == "perl" and _is_perl_inplace(args))


def _is_explicit_file_mutator_segment(cmd_name: str, args: Sequence[str], seg: ShellSegment) -> bool:
    if cmd_name in ("mv", "cp", "tee"):
        return True
    return _is_source_edit_mutator_segment(cmd_name, args, seg)


def _is_inline_script_segment(cmd_name: str, args: Sequence[str]) -> bool:
    if _PYTHON_BIN_RE.fullmatch(cmd_name):
        return _has_python_inline_flag(args)
    if cmd_name in _SHELL_BIN_NAMES:
        return _has_shell_inline_flag(args)
    if cmd_name in ("node", "nodejs"):
        return _has_node_inline_flag(args)
    if cmd_name == "perl":
        return _has_perl_inline_flag(args)
    if cmd_name == "ruby":
        return _has_ruby_inline_flag(args)
    return False


def _is_readonly_or_control_plane_segment(
    cmd_name: str | None,
    args: Sequence[str],
    seg: ShellSegment,
) -> bool:
    if seg.has_file_output_redirect:
        return False
    if cmd_name is None or cmd_name in _SHELL_SYNTAX_NOOPS:
        return True
    if cmd_name == "pf":
        return is_pf_control_plane_subcommand(args)
    if cmd_name == "board":
        return True
    if cmd_name == "git":
        return _is_readonly_git(args)
    if cmd_name == "sed":
        return _is_sed_readonly(args)
    if cmd_name == "find":
        return not any(a in _FIND_MUTATING_OR_EXEC_FLAGS for a in args)
    return cmd_name in _READONLY_INSPECTION_CMDS


def _is_staleness_eligible_command(
    act: _ActivityInfo,
    producer_act_ids: Collection[str],
) -> bool:
    """Return True if `act` belongs in `STALE COMMANDS` / `FRESH COMMANDS` reporting.

    `STALE ARTIFACTS` and `STALE COMMANDS` are kept strictly orthogonal while
    underlying `activities` / `pf_activity_reads` / `pf_activity_writes` remain lossless:
    - One-off source edits, heredoc/here-string scripts, and inline interpreter wrappers
      are NEVER clean repeatable commands and are excluded from `STALE COMMANDS` even if
      they also wrote a Tier-2 artifact (those artifacts remain 100% tracked in
      `STALE ARTIFACTS`).
    - Clean repeatable Tier-2 artifact producers (e.g. `python make_trajectories.py`,
      `gcc -o solver.tmp ... && mv solver.tmp solver`, `python sim.py | tee sim.log`)
      and activities with parsed test cases remain eligible.
    """
    # Rule 2a (hard exclude): in-place Tier-1 source read-modify-write.
    if any(p in act.reads and tier == Tier.SOURCE for p, (_, _, tier) in act.writes.items()):
        return False

    parsed = parse_shell_command(act.cmd)

    # Rule 4a (hard exclude): heredoc / here-string inline scripts.
    if parsed.has_heredoc:
        return False

    has_test_cases = bool(act.test_cases)
    is_producer = act.act_id in producer_act_ids

    if parsed.parse_error:
        return True
    if not parsed.segments:
        return is_producer or has_test_cases

    has_generic_mutator = False
    all_readonly_or_control_plane = True
    for seg in parsed.segments:
        cmd_name, args = _unwrap_segment_command(seg)
        if cmd_name is not None:
            # Rule 2b-edit (hard exclude): explicit in-place/redirect source mutators.
            if _is_source_edit_mutator_segment(cmd_name, args, seg):
                return False
            # Rule 4b (hard exclude): anonymous inline interpreter flags (`python -c`, `bash -c`, ...),
            # except when a TestParserPlugin explicitly parsed structured test cases.
            if _is_inline_script_segment(cmd_name, args) and not has_test_cases:
                return False
            if _is_explicit_file_mutator_segment(cmd_name, args, seg):
                has_generic_mutator = True
        if not _is_readonly_or_control_plane_segment(cmd_name, args, seg):
            all_readonly_or_control_plane = False

    # Rule 1 (keep clean repeatable Tier-2 artifact producers and parsed test runs).
    if is_producer or has_test_cases:
        return True

    # Rule 2b (exclude `mv` / `cp` / `tee` without Tier-2 artifact production).
    if has_generic_mutator:
        return False

    # Rule 3 (exclude pure control-plane & read-only inspection commands).
    return not (all_readonly_or_control_plane and not parsed.has_cmd_subst)


_FS_PLUMBING_CMDS = frozenset(
    {"mkdir", "rmdir", "rm", "mv", "cp", "ln", "touch", "chmod", "chown", "tee"}
)


def _is_pure_artifact_producer_command(act: _ActivityInfo, tier2_writes: Sequence[str]) -> bool:
    """Return True if `act` ran a single substantive artifact-producing pipeline with no post-write step."""
    # OS-level happens-before check: any read strictly after the final Tier-2 artifact write
    # proves the activity performed post-generation work (e.g. running a verifier/checker).
    write_times = [act.write_done_ns.get(p) for p in tier2_writes]
    if all(ts is not None for ts in write_times):
        max_write_ns = max(ts for ts in write_times if ts is not None)
        for in_path in act.reads:
            read_ns = act.read_first_ns.get(in_path)
            if read_ns is not None and read_ns > max_write_ns:
                return False

    # Shell-structure check: a compound command with >1 substantive pipeline (e.g. `gen && verify`)
    # is NOT a pure producer even when causal timestamps are unavailable (legacy/synthetic stores).
    pipelines = _split_shell_pipelines(act.cmd)
    if not pipelines:
        return False

    substantive_pipelines = 0
    for _, pipe_segs in pipelines:
        pipe_str = " | ".join(" ".join(t.raw for t in seg) for _, seg in pipe_segs)
        parsed_pipe = parse_shell_command(pipe_str)
        if parsed_pipe.parse_error or parsed_pipe.has_heredoc:
            return False
        pipe_is_substantive = False
        for seg in parsed_pipe.segments:
            cmd_name, args = _unwrap_segment_command(seg)
            if not _is_readonly_or_control_plane_segment(cmd_name, args, seg) and (
                cmd_name not in _FS_PLUMBING_CMDS
            ):
                pipe_is_substantive = True
                break
        if pipe_is_substantive:
            substantive_pipelines += 1
            if substantive_pipelines > 1:
                return False

    return substantive_pipelines == 1


def _is_superseded_artifact_producer(
    act: _ActivityInfo,
    live: dict[str, LiveFileNode],
    producers: dict[str, _ActivityInfo],
    stale_artifacts: dict[str, StaleArtifactDetail],
) -> bool:
    """Return True if `act` is an obsolete pure Tier-2 artifact producer whose outputs are freshly rebuilt."""
    if act.test_cases:
        return False

    tier2_writes = [p for p, (_, _, w_tier) in act.writes.items() if w_tier == Tier.ARTIFACT]
    if not tier2_writes:
        return False

    # If `act` also wrote a non-Tier-2 output (e.g. a report file) that is still live at `act`'s version,
    # its outputs are not fully superseded.
    for wpath, (wvid, _, w_tier) in act.writes.items():
        if w_tier != Tier.ARTIFACT:
            node = live.get(wpath)
            if node is not None and node.version_id == wvid:
                return False

    act_order = (act.ended_ns or act.started_ns, act.rowid)
    for art_path in tier2_writes:
        if art_path not in live:
            return False
        prod = producers.get(art_path)
        if prod is None or prod.act_id == act.act_id:
            return False
        prod_order = (prod.ended_ns or prod.started_ns, prod.rowid)
        if prod_order <= act_order:
            return False
        if art_path in stale_artifacts:
            return False

    return _is_pure_artifact_producer_command(act, tier2_writes)


def _extract_raw_unwrapped_command(seg: ShellSegment) -> tuple[str | None, tuple[str, ...]]:
    """Like `_unwrap_segment_command`, but preserves directory prefix on the unwrapped command token."""
    cleaned: list[str] = []
    i = 0
    toks = seg.tokens
    while i < len(toks):
        tok = toks[i]
        if tok in (">&", "<&", ">", ">>", ">|", "&>", "&>>", "<", "<>", "<<", "<<<"):
            if cleaned and cleaned[-1].isdigit():
                cleaned.pop()
            i += 2 if i + 1 < len(toks) else 1
            continue
        cleaned.append(tok)
        i += 1

    idx = 0
    while idx < len(cleaned) and _ENV_ASSIGN_RE.match(cleaned[idx]):
        idx += 1
    if idx < len(cleaned) and PurePosixPath(cleaned[idx]).name == "env":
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
        if scan < len(cleaned):
            idx = scan
    if idx >= len(cleaned):
        return None, ()

    raw_cmd = cleaned[idx]
    args = list(cleaned[idx + 1 :])
    while raw_cmd:
        name = PurePosixPath(raw_cmd).name
        if name in _SHELL_COMPOUND_PREFIXES:
            j = 0
            while j < len(args) and _ENV_ASSIGN_RE.match(args[j]):
                j += 1
            if j >= len(args):
                return None, ()
            raw_cmd = args[j]
            args = args[j + 1 :]
            continue
        if name == "command":
            j = 0
            lookup_only = False
            while j < len(args):
                a = args[j]
                if a == "--":
                    j += 1
                    break
                if not a.startswith("-") or a == "-":
                    break
                if any(ch in ("v", "V") for ch in a[1:]):
                    lookup_only = True
                    break
                j += 1
            if lookup_only or j >= len(args):
                break
            raw_cmd = args[j]
            args = args[j + 1 :]
            continue
        if name == "time":
            j = 0
            while j < len(args) and args[j].startswith("-") and args[j] != "--":
                j += 1
            if j < len(args) and args[j] == "--":
                j += 1
            if j >= len(args):
                break
            raw_cmd = args[j]
            args = args[j + 1 :]
            continue
        if name == "nohup":
            if not args:
                break
            raw_cmd = args[0]
            args = args[1:]
            continue
        if name == "timeout":
            j = 0
            while j < len(args):
                a = args[j]
                if a == "--":
                    j += 1
                    break
                if a in ("-k", "-s", "--kill-after", "--signal"):
                    j += 2
                    continue
                if a.startswith("-"):
                    j += 1
                    continue
                break
            if j + 1 >= len(args):
                break
            j += 1
            raw_cmd = args[j]
            args = args[j + 1 :]
            continue
        break
    return raw_cmd, tuple(args)


def _extract_script_operand_from_interpreter(cmd_name: str, args: Sequence[str]) -> str | None:
    """Return the directly invoked script operand for a script interpreter, or None."""
    if _PYTHON_BIN_RE.fullmatch(cmd_name):
        i = 0
        while i < len(args):
            a = args[i]
            if a == "--":
                i += 1
                break
            if a == "-":
                return None
            if not a.startswith("-"):
                return a
            if a in ("-c", "-m"):
                return None
            if a in ("-W", "-X", "--check-hash-based-pycs"):
                i += 2
                continue
            if a.startswith("--"):
                i += 1
                continue
            for ch in a[1:]:
                if ch in ("c", "m"):
                    return None
                if ch in ("W", "X"):
                    break
            i += 1
        return args[i] if i < len(args) and args[i] != "-" else None

    if cmd_name in _SHELL_BIN_NAMES:
        i = 0
        while i < len(args):
            a = args[i]
            if a == "--":
                i += 1
                break
            if a == "-":
                return None
            if not a.startswith("-") and not a.startswith("+"):
                return a
            if a in ("-o", "+o", "--rcfile", "--init-file"):
                i += 2
                continue
            if a.startswith("--") or a.startswith("+"):
                i += 1
                continue
            if "c" in a[1:]:
                return None
            i += 1
        return args[i] if i < len(args) and args[i] != "-" else None

    if cmd_name in ("node", "nodejs", "perl", "ruby", "Rscript", "julia", "lua"):
        inline_flags = {"-e", "-E", "-p", "--eval", "--print"}
        value_flags = {
            "-r", "--require", "-C", "--conditions", "--import", "--loader", "--input-type",
            "-I", "-M", "-m", "-x", "-K", "-F", "-l",
        }
        i = 0
        while i < len(args):
            a = args[i]
            if a == "--":
                i += 1
                break
            if a == "-":
                return None
            if not a.startswith("-"):
                return a
            if a in inline_flags or a.startswith(("--eval=", "--print=")):
                return None
            if a in value_flags:
                i += 2
                continue
            if a.startswith("--"):
                i += 1
                continue
            if cmd_name in ("node", "nodejs") and any(ch in ("e", "p") for ch in a[1:]):
                return None
            if cmd_name == "perl" and any(ch in ("e", "E") for ch in a[1:]):
                return None
            if cmd_name == "ruby" and "e" in a[1:]:
                return None
            i += 1
        return args[i] if i < len(args) and args[i] != "-" else None

    return None


def _match_script_in_reads(raw_script: str, eff_cwd: str, read_paths: Collection[str]) -> str | None:
    """Resolve `raw_script` against `eff_cwd` and match against OS-level `act.reads`."""
    cand = raw_script.strip()
    if not cand or cand == "-":
        return None

    # Combine with effective cwd when relative.
    if cand.startswith("/") or eff_cwd in ("", "."):
        norm = posixpath.normpath(cand)
    else:
        norm = posixpath.normpath(posixpath.join(eff_cwd, cand))

    if not norm.startswith("/") and not norm.startswith(".."):
        rel = norm.lstrip("./") if norm.startswith("./") else norm
        if rel in read_paths:
            return rel

    # Match absolute paths (e.g. `/app/work/tmp.py` or `cd /app/work && python tmp.py`) by longest path suffix in reads.
    norm_abs = norm if norm.startswith("/") else "/" + norm.lstrip("/")
    matches = [rp for rp in read_paths if norm_abs == "/" + rp or norm_abs.endswith("/" + rp)]
    if matches:
        return max(matches, key=len)
    return None


def _has_deleted_invoked_script(act: _ActivityInfo, live: dict[str, LiveFileNode]) -> bool:
    """Return True if `act`'s directly invoked script file has been deleted from `live` (and no outputs survive)."""
    if any(wpath in live for wpath in act.writes):
        return False
    if not act.reads:
        return False

    parsed = parse_shell_command(act.cmd)
    if parsed.parse_error or not parsed.segments:
        return False

    eff_cwd = (act.cwd or ".").strip() or "."
    for seg in parsed.segments:
        raw_cmd, args = _extract_raw_unwrapped_command(seg)
        if not raw_cmd:
            continue
        cmd_name = PurePosixPath(raw_cmd).name
        if cmd_name == "cd":
            if args and not args[0].startswith("-"):
                target_dir = args[0]
                if target_dir.startswith("/") or eff_cwd in ("", "."):
                    eff_cwd = posixpath.normpath(target_dir)
                else:
                    eff_cwd = posixpath.normpath(posixpath.join(eff_cwd, target_dir))
            continue

        script_candidates: list[str] = []
        if "/" in raw_cmd:
            script_candidates.append(raw_cmd)
        interp_script = _extract_script_operand_from_interpreter(cmd_name, args)
        if interp_script:
            script_candidates.append(interp_script)

        for cand in script_candidates:
            matched_read = _match_script_in_reads(cand, eff_cwd, act.reads)
            if matched_read is not None and matched_read not in live:
                return True

    return False


class StalenessEngine:
    """Computes `STALE ARTIFACTS`, `STALE COMMANDS`, and reverse impact graphs."""

    def __init__(self, store: Store, session: str) -> None:
        self.store = store
        self.session = validate_identifier(session, field_name="session")
        self.store.session(self.session)

    def _version_tuple_by_id(self, version_id: int) -> tuple[int, int, Tier] | None:
        row = self.store.db.execute(
            "SELECT id, version, tier, mode FROM versions WHERE id = ?",
            (int(version_id),),
        ).fetchone()
        if row is None or int(row["mode"]) == 0:
            return None
        return (int(row["id"]), int(row["version"]), Tier(int(row["tier"])))

    def _draft_merge_parent_id(self, version_id: int) -> int | None:
        try:
            row = self.store.db.execute(
                "SELECT parent FROM pf_merge_parents WHERE version = ? AND role = 'draft' LIMIT 1",
                (int(version_id),),
            ).fetchone()
        except sqlite3.OperationalError:
            return None
        return int(row["parent"]) if row is not None else None

    def _resolve_version_before_in_flight(
        self,
        in_path: str,
        iw: _InFlightWrite,
        live_node: LiveFileNode | None,
        post_ev: sqlite3.Row | None,
        post_pub: sqlite3.Row | None,
        fallback: tuple[int, int, Tier],
    ) -> tuple[int, int, Tier]:
        """Resolve the version of `in_path` that was live in `self.session` when `iw` wrote its artifact."""

        def _from_post_ev() -> tuple[int, int, Tier] | None:
            if post_ev is None:
                return None
            if str(post_ev["op"]) == "discard":
                prev_ev = self.store.db.execute(
                    """
                    SELECT version
                    FROM events
                    WHERE session = ? AND path = ?
                      AND op IN ('create', 'write', 'rename_to', 'discard')
                      AND version IS NOT NULL
                      AND (ts_ns < ? OR (ts_ns = ? AND id < ?))
                    ORDER BY ts_ns DESC, id DESC
                    LIMIT 1
                    """,
                    (self.session, in_path, iw.ts_ns, iw.ts_ns, iw.event_id),
                ).fetchone()
                if prev_ev is not None and prev_ev["version"] is not None:
                    resolved = self._version_tuple_by_id(int(prev_ev["version"]))
                    if resolved is not None:
                        return resolved
                return None
            if post_ev["version"] is not None:
                v_row = self.store.db.execute(
                    "SELECT previous FROM versions WHERE id = ?",
                    (int(post_ev["version"]),),
                ).fetchone()
                if v_row is not None and v_row["previous"] is not None:
                    resolved = self._version_tuple_by_id(int(v_row["previous"]))
                    if resolved is not None:
                        return resolved
            return None

        def _from_post_pub() -> tuple[int, int, Tier] | None:
            if post_pub is None:
                return None
            if live_node is not None:
                draft_parent = self._draft_merge_parent_id(live_node.version_id)
                if draft_parent is not None:
                    resolved = self._version_tuple_by_id(draft_parent)
                    if resolved is not None:
                        return resolved
            hist_row = self.store.db.execute(
                """
                SELECT v.id, v.version, v.tier, v.mode
                FROM history h
                JOIN versions v ON v.id = h.version
                WHERE h.path = ? AND h.publication <= ?
                ORDER BY h.publication DESC
                LIMIT 1
                """,
                (in_path, iw.basis),
            ).fetchone()
            if hist_row is not None and int(hist_row["mode"]) != 0:
                return (int(hist_row["id"]), int(hist_row["version"]), Tier(int(hist_row["tier"])))
            return None

        ev_before_pub = post_pub is None or (
            post_ev is not None and post_ev["basis"] is not None and int(post_ev["basis"]) <= iw.basis
        )
        first, second = (_from_post_ev, _from_post_pub) if ev_before_pub else (_from_post_pub, _from_post_ev)
        resolved = first()
        if resolved is not None:
            return resolved
        resolved = second()
        if resolved is not None:
            return resolved
        return fallback

    def _overlay_in_flight_producers_in_tx(
        self,
        *,
        session_basis: int,
        live: dict[str, LiveFileNode],
        producers: dict[str, _ActivityInfo],
        latest_prior_producer_by_path: dict[str, _ActivityInfo],
    ) -> None:
        """Overlay live Tier-2 artifacts flushed during an active in-flight command of `self.session`.

        Inside compound shell commands (e.g. `python solve.py && pf publish && pf status`),
        `View.freeze_all()` flushes newly generated or byte-identically rewritten artifacts
        to SQLite/CAS before the outer shell exits and calls `finish_activity()`. Without
        incorporating those flushed FUSE write events, `StalenessEngine` would evaluate
        staleness against the superseded prior activity and emit false `STALE ARTIFACTS`.

        At the same time, any causal upstream input modified locally strictly after the
        artifact's FUSE write timestamp (`ts_ns > iw.ts_ns`) or pulled from a peer
        publication strictly after its basis (`iw.basis < pub <= session_basis`) still
        marks the artifact stale accurately.
        """
        open_rows = self.store.db.execute(
            """
            SELECT rowid, act_id, session_id, cmd, cwd, started_ns
            FROM activities
            WHERE session_id = ? AND ended_ns IS NULL
            ORDER BY started_ns ASC, rowid ASC
            """,
            (self.session,),
        ).fetchall()
        if not open_rows:
            return

        open_by_id = {str(r["act_id"]): r for r in open_rows}
        placeholders = ",".join("?" for _ in open_by_id)
        ev_rows = self.store.db.execute(
            f"""
            SELECT id, command_id, path, version, basis, ts_ns
            FROM events
            WHERE session = ?
              AND command_id IN ({placeholders})
              AND op IN ('create', 'write', 'rewrite')
              AND version IS NOT NULL
            ORDER BY ts_ns ASC, id ASC
            """,
            (self.session, *open_by_id.keys()),
        ).fetchall()
        if not ev_rows:
            return

        in_flight_writes: dict[str, _InFlightWrite] = {}
        draft_parent_cache: dict[int, int | None] = {}
        for er in ev_rows:
            path = str(er["path"])
            live_node = live.get(path)
            if live_node is None or live_node.tier != Tier.ARTIFACT:
                continue
            ev_vid = int(er["version"])
            if live_node.version_id != ev_vid:
                if live_node.version_id not in draft_parent_cache:
                    draft_parent_cache[live_node.version_id] = self._draft_merge_parent_id(live_node.version_id)
                if draft_parent_cache[live_node.version_id] != ev_vid:
                    continue
            aid = str(er["command_id"])
            arow = open_by_id[aid]
            in_flight_writes[path] = _InFlightWrite(
                act_id=aid,
                session_id=str(arow["session_id"]),
                cmd=str(arow["cmd"]),
                cwd=str(arow["cwd"]),
                started_ns=int(arow["started_ns"]),
                rowid=int(arow["rowid"]),
                path=path,
                version_id=ev_vid,
                basis=int(er["basis"]) if er["basis"] is not None else session_basis,
                ts_ns=int(er["ts_ns"]),
                event_id=int(er["id"]),
            )

        for art_path, iw in in_flight_writes.items():
            # Guard against an abandoned/crashed older open activity superseded by a newer completed producer.
            existing_prod = producers.get(art_path)
            if existing_prod is not None and (existing_prod.ended_ns or existing_prod.started_ns) > iw.ts_ns:
                continue

            prior_prod = existing_prod if existing_prod is not None else latest_prior_producer_by_path.get(art_path)
            in_flight_reads: dict[str, tuple[int, int, Tier]] = {}
            in_flight_read_ns: dict[str, int | None] = {}

            if prior_prod is not None:
                for in_path in _causal_reads_for_artifact(prior_prod, art_path):
                    post_ev = self.store.db.execute(
                        """
                        SELECT id, op, version, basis, ts_ns
                        FROM events
                        WHERE session = ?
                          AND path = ?
                          AND op IN ('create', 'write', 'unlink', 'rmdir', 'rename_from', 'rename_to', 'discard')
                          AND (
                              ts_ns > ?
                              OR (ts_ns = ? AND (command_id IS NULL OR command_id != ?) AND id > ?)
                          )
                        ORDER BY ts_ns ASC, id ASC
                        LIMIT 1
                        """,
                        (self.session, in_path, iw.ts_ns, iw.ts_ns, iw.act_id, iw.event_id),
                    ).fetchone()
                    post_pub = None
                    if session_basis > iw.basis:
                        post_pub = self.store.db.execute(
                            """
                            SELECT h.publication, h.version
                            FROM history h
                            JOIN publications p ON p.id = h.publication
                            WHERE h.path = ?
                              AND h.publication > ?
                              AND h.publication <= ?
                              AND (p.session IS NULL OR p.session != ?)
                            ORDER BY h.publication ASC
                            LIMIT 1
                            """,
                            (in_path, iw.basis, session_basis, self.session),
                        ).fetchone()

                    in_live = live.get(in_path)
                    if post_ev is None and post_pub is None:
                        if in_live is not None:
                            in_flight_reads[in_path] = (in_live.version_id, in_live.version, in_live.tier)
                            in_flight_read_ns[in_path] = iw.ts_ns
                    else:
                        in_flight_reads[in_path] = self._resolve_version_before_in_flight(
                            in_path,
                            iw,
                            in_live,
                            post_ev,
                            post_pub,
                            prior_prod.reads[in_path],
                        )
                        in_flight_read_ns[in_path] = iw.ts_ns

            live_art = live[art_path]
            producers[art_path] = _ActivityInfo(
                act_id=iw.act_id,
                session_id=iw.session_id,
                cmd=iw.cmd,
                cwd=iw.cwd,
                exit_code=None,
                duration_ms=None,
                started_ns=iw.started_ns,
                ended_ns=None,
                rowid=iw.rowid,
                reads=in_flight_reads,
                writes={art_path: (live_art.version_id, live_art.version, live_art.tier)},
                read_first_ns=in_flight_read_ns,
                write_done_ns={art_path: iw.ts_ns},
            )

    def _load_graph_state(
        self,
    ) -> tuple[
        dict[str, LiveFileNode],
        dict[str, _ActivityInfo],
        dict[str, _ActivityInfo],
        dict[tuple[str, str], _ActivityInfo],
        set[str],
        set[str],
        set[str],
    ]:
        """Load live files, activities, live-artifact producers, latest-per-command map, known/trunk paths & trunk dirs."""
        with self.store.read_transaction():
            sess_row = self.store.session(self.session)
            session_basis = int(sess_row["basis"])
            max_pub = max(session_basis, int(sess_row["dispatch"]))

            # 1. Live non-directory files in this session.
            live: dict[str, LiveFileNode] = {}
            for row in self.store.snapshot(self.session):
                path = str(row["path"])
                mode = int(row["mode"])
                if path == "/" or not mode or stat.S_ISDIR(mode):
                    continue
                live[path] = LiveFileNode(
                    path=path,
                    version_id=int(row["version_id"]),
                    version=int(row["version"]),
                    tier=Tier(int(row["tier"])),
                    mode=mode,
                    sha256=row["sha256"],
                )

            # Collect paths that actually existed in this session's trunk history/dispatch
            # or in this session itself so cross-session unpublished private drafts are
            # never leaked as "now deleted".
            known_paths: set[str] = set(live)
            trunk_paths: set[str] = set()
            trunk_dirs: set[str] = {"/"}
            for hr in self.store.db.execute(
                """
                SELECT DISTINCT h.path
                FROM history h
                JOIN versions v ON v.id = h.version
                WHERE h.publication <= ? AND v.mode != 0
                """,
                (max_pub,),
            ).fetchall():
                known_paths.add(str(hr["path"]))
            for thr in self.store.db.execute(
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
            ).fetchall():
                rel = str(thr["path"])
                mode = int(thr["mode"])
                if stat.S_ISDIR(mode):
                    trunk_dirs.add(rel)
                else:
                    trunk_paths.add(rel)
                anc = parent_path(rel)
                while anc and anc != "/":
                    trunk_dirs.add(anc)
                    anc = parent_path(anc)
            for cr in self.store.db.execute(
                "SELECT DISTINCT path FROM changes WHERE session = ?",
                (self.session,),
            ).fetchall():
                known_paths.add(str(cr["path"]))
            for er in self.store.db.execute(
                "SELECT DISTINCT path FROM events WHERE session = ?",
                (self.session,),
            ).fetchall():
                known_paths.add(str(er["path"]))

            # 2. Load completed activities (ended_ns IS NOT NULL) along with their read/write edges.
            act_rows = self.store.db.execute(
                """
                SELECT rowid, act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns
                FROM activities
                WHERE ended_ns IS NOT NULL
                ORDER BY COALESCE(ended_ns, started_ns) ASC, rowid ASC
                """
            ).fetchall()

            activities: dict[str, _ActivityInfo] = {}
            for r in act_rows:
                aid = str(r["act_id"])
                activities[aid] = _ActivityInfo(
                    act_id=aid,
                    session_id=str(r["session_id"]),
                    cmd=str(r["cmd"]),
                    cwd=str(r["cwd"]),
                    exit_code=int(r["exit_code"]) if r["exit_code"] is not None else None,
                    duration_ms=int(r["duration_ms"]) if r["duration_ms"] is not None else None,
                    started_ns=int(r["started_ns"]),
                    ended_ns=int(r["ended_ns"]) if r["ended_ns"] is not None else None,
                    rowid=int(r["rowid"]),
                    reads={},
                    writes={},
                )

            if activities:
                read_cols = {
                    str(r["name"])
                    for r in self.store.db.execute("PRAGMA table_info(pf_activity_reads)").fetchall()
                }
                read_ts_select = "r.first_read_ns" if "first_read_ns" in read_cols else "NULL AS first_read_ns"
                read_rows = self.store.db.execute(
                    f"""
                    SELECT r.act_id, r.path, v.id AS version_id, v.version, v.tier, {read_ts_select}
                    FROM pf_activity_reads r
                    JOIN versions v ON v.id = r.version
                    """
                ).fetchall()
                for rr in read_rows:
                    info = activities.get(str(rr["act_id"]))
                    if info is not None:
                        rpath = str(rr["path"])
                        info.reads[rpath] = (
                            int(rr["version_id"]),
                            int(rr["version"]),
                            Tier(int(rr["tier"])),
                        )
                        info.read_first_ns[rpath] = (
                            int(rr["first_read_ns"]) if rr["first_read_ns"] is not None else None
                        )

                write_cols = {
                    str(r["name"])
                    for r in self.store.db.execute("PRAGMA table_info(pf_activity_writes)").fetchall()
                }
                write_ts_select = "w.write_done_ns" if "write_done_ns" in write_cols else "NULL AS write_done_ns"
                write_rows = self.store.db.execute(
                    f"""
                    SELECT w.act_id, w.path, v.id AS version_id, v.version, v.tier, {write_ts_select}
                    FROM pf_activity_writes w
                    JOIN versions v ON v.id = w.version
                    """
                ).fetchall()
                for wr in write_rows:
                    info = activities.get(str(wr["act_id"]))
                    if info is not None:
                        wpath = str(wr["path"])
                        info.writes[wpath] = (
                            int(wr["version_id"]),
                            int(wr["version"]),
                            Tier(int(wr["tier"])),
                        )
                        info.write_done_ns[wpath] = (
                            int(wr["write_done_ns"]) if wr["write_done_ns"] is not None else None
                        )

                try:
                    case_rows = self.store.db.execute(
                        """
                        SELECT act_id, framework, nodeid, status, duration_ms, message_head, file_path
                        FROM pf_activity_test_cases
                        ORDER BY rowid ASC
                        """
                    ).fetchall()
                    for cr in case_rows:
                        info = activities.get(str(cr["act_id"]))
                        if info is not None:
                            if info.test_framework is None:
                                info.test_framework = str(cr["framework"])
                            info.test_cases.append(
                                TestCaseOutcome(
                                    nodeid=str(cr["nodeid"]),
                                    status=TestCaseStatus(str(cr["status"])),
                                    duration_ms=int(cr["duration_ms"]) if cr["duration_ms"] is not None else None,
                                    message_head=cr["message_head"],
                                    file_path=cr["file_path"],
                                )
                            )
                except sqlite3.OperationalError:
                    pass

            # Record paths observed in this session's own activities as session-known.
            for act in activities.values():
                if act.session_id == self.session:
                    known_paths.update(act.reads)
                    known_paths.update(act.writes)

            # 3. For each live Tier-2 derived artifact, identify the latest producer activity
            #    that wrote its current version_id. Prefer activities from this session when
            #    tied, otherwise latest ended_ns / rowid. Tier-1 source files edited via shell
            #    commands are human-authored sources, not derived artifacts.
            producers: dict[str, _ActivityInfo] = {}
            latest_prior_producer_by_path: dict[str, _ActivityInfo] = {}
            ordered_acts = sorted(
                activities.values(),
                key=lambda a: (
                    1 if a.session_id == self.session else 0,
                    a.ended_ns or a.started_ns,
                    a.rowid,
                ),
            )
            for act in ordered_acts:
                for wpath, (wvid, _, _) in act.writes.items():
                    node = live.get(wpath)
                    if node is not None and node.tier == Tier.ARTIFACT:
                        latest_prior_producer_by_path[wpath] = act
                        if node.version_id == wvid:
                            producers[wpath] = act

            # 3b. Incorporate live Tier-2 artifact writes flushed inside an active in-flight
            #     compound command (same atomic read transaction).
            self._overlay_in_flight_producers_in_tx(
                session_basis=session_basis,
                live=live,
                producers=producers,
                latest_prior_producer_by_path=latest_prior_producer_by_path,
            )

        # 4. Determine latest run per normalized (cmd, cwd) relevant to this session:
        #    all activities run in this session + completed producer activities of live artifacts.
        relevant_act_ids: set[str] = {a.act_id for a in activities.values() if a.session_id == self.session}
        relevant_act_ids.update(p.act_id for p in producers.values() if p.act_id in activities)

        latest_by_cmd: dict[tuple[str, str], _ActivityInfo] = {}
        for act in sorted(
            (activities[aid] for aid in relevant_act_ids),
            key=lambda a: (
                a.ended_ns or a.started_ns,
                1 if a.session_id == self.session else 0,
                a.rowid,
            ),
        ):
            key = normalize_command_key(act.cmd, act.cwd)
            latest_by_cmd[key] = act

        return live, activities, producers, latest_by_cmd, known_paths, trunk_paths, trunk_dirs

    def live_artifact_upstream_reads(
        self,
        artifact_paths: Collection[str] | None = None,
    ) -> dict[str, tuple[str, ...]]:
        """Map live Tier 2 artifact path -> sorted causal upstream read paths (direct + transitive)."""
        _, _, producers, _, _, _, _ = self._load_graph_state()
        targets = (
            [p for p in artifact_paths if p in producers]
            if artifact_paths is not None
            else sorted(producers)
        )
        result: dict[str, tuple[str, ...]] = {}
        for art_path in targets:
            visited: set[str] = {art_path}
            upstream: set[str] = set()
            stack: list[str] = [art_path]
            while stack:
                cur = stack.pop()
                prod = producers.get(cur)
                if prod is None:
                    continue
                for in_path in _causal_reads_for_artifact(prod, cur):
                    upstream.add(in_path)
                    if in_path not in visited and in_path in producers:
                        visited.add(in_path)
                        stack.append(in_path)
            if upstream:
                result[art_path] = tuple(sorted(upstream))
        return result

    def _direct_drifts_for_activity(
        self,
        act: _ActivityInfo,
        live: dict[str, LiveFileNode],
        *,
        exclude_self_path: str | None = None,
        known_paths: set[str] | None = None,
        max_read_ns: int | None = None,
    ) -> list[InputDrift]:
        drifts: list[InputDrift] = []
        for in_path, (read_vid, read_vnum, _) in sorted(act.reads.items()):
            if exclude_self_path is not None and in_path == exclude_self_path:
                continue
            if max_read_ns is not None:
                read_ns = act.read_first_ns.get(in_path)
                if read_ns is not None and read_ns > max_read_ns:
                    continue
            live_node = live.get(in_path)
            # If the activity itself produced the current live version of `in_path` (in-place edit),
            # do not treat its own pre-edit read as staleness unless `in_path` was written strictly
            # after the artifact whose freshness is being evaluated (`max_read_ns`).
            written = act.writes.get(in_path)
            if written is not None and live_node is not None and live_node.version_id == written[0]:
                in_write_ns = act.write_done_ns.get(in_path)
                if max_read_ns is None or in_write_ns is None or in_write_ns <= max_read_ns:
                    continue
            if live_node is None:
                # Never leak another session's unpublished private draft paths as "now deleted":
                # only report cross-session deletion if `in_path` existed in this session's
                # trunk history/dispatch or in this session itself.
                if (
                    act.session_id != self.session
                    and known_paths is not None
                    and in_path not in known_paths
                ):
                    continue
                drifts.append(
                    InputDrift(
                        input_path=in_path,
                        built_from_version_id=read_vid,
                        built_from_version=read_vnum,
                        current_version_id=None,
                        current_version=None,
                        deleted=True,
                    )
                )
            elif live_node.version_id != read_vid:
                drifts.append(
                    InputDrift(
                        input_path=in_path,
                        built_from_version_id=read_vid,
                        built_from_version=read_vnum,
                        current_version_id=live_node.version_id,
                        current_version=live_node.version,
                        deleted=False,
                    )
                )
        return drifts

    def _compute_staleness(
        self,
        live: dict[str, LiveFileNode],
        producers: dict[str, _ActivityInfo],
        latest_by_cmd: dict[tuple[str, str], _ActivityInfo],
        known_paths: set[str] | None = None,
        trunk_paths: set[str] | None = None,
        trunk_dirs: set[str] | None = None,
    ) -> tuple[dict[str, StaleArtifactDetail], list[StaleCommandRecord]]:
        trunk_path_set = trunk_paths or set()
        trunk_dir_set = trunk_dirs if trunk_dirs is not None else {"/"}

        def _scope_flags(path: str) -> tuple[bool, bool]:
            in_trunk = path in trunk_path_set
            in_trunk_dir = in_trunk or (parent_path(path) in trunk_dir_set)
            return in_trunk, in_trunk_dir

        # Pass 1: Direct artifact staleness (OS-level happens-before filtered).
        stale_artifacts: dict[str, StaleArtifactDetail] = {}
        for art_path, prod_act in sorted(producers.items()):
            node = live[art_path]
            direct = self._direct_drifts_for_activity(
                prod_act,
                live,
                exclude_self_path=art_path,
                known_paths=known_paths,
                max_read_ns=prod_act.write_done_ns.get(art_path),
            )
            if direct:
                deduped = _dedupe_drifts(direct)
                in_trunk, in_trunk_dir = _scope_flags(art_path)
                stale_artifacts[art_path] = StaleArtifactDetail(
                    artifact_path=art_path,
                    artifact_version_id=node.version_id,
                    artifact_version=node.version,
                    artifact_tier=node.tier,
                    producer_act_id=prod_act.act_id,
                    producer_cmd=prod_act.cmd,
                    producer_exit_code=prod_act.exit_code,
                    direct_drifts=deduped,
                    transitive_via=(),
                    root_drifts=deduped,
                    in_trunk=in_trunk,
                    in_trunk_dir=in_trunk_dir,
                )

        # Pass 2: Transitive artifact staleness propagation (fixed-point, happens-before filtered).
        changed = True
        while changed:
            changed = False
            for art_path, prod_act in sorted(producers.items()):
                if art_path in stale_artifacts:
                    continue
                node = live[art_path]
                via: list[str] = []
                roots: list[InputDrift] = []
                for in_path in _causal_reads_for_artifact(prod_act, art_path):
                    upstream_stale = stale_artifacts.get(in_path)
                    if upstream_stale is not None:
                        via.append(in_path)
                        roots.extend(upstream_stale.root_drifts)
                if via:
                    in_trunk, in_trunk_dir = _scope_flags(art_path)
                    stale_artifacts[art_path] = StaleArtifactDetail(
                        artifact_path=art_path,
                        artifact_version_id=node.version_id,
                        artifact_version=node.version,
                        artifact_tier=node.tier,
                        producer_act_id=prod_act.act_id,
                        producer_cmd=prod_act.cmd,
                        producer_exit_code=prod_act.exit_code,
                        direct_drifts=(),
                        transitive_via=tuple(sorted(set(via))),
                        root_drifts=_dedupe_drifts(roots),
                        in_trunk=in_trunk,
                        in_trunk_dir=in_trunk_dir,
                    )
                    changed = True

        # Pass 3: Stale commands across latest run of each normalized (cmd, cwd).
        producer_act_ids = {prod.act_id for prod in producers.values()}
        stale_commands: list[StaleCommandRecord] = []
        for _, act in sorted(latest_by_cmd.items(), key=lambda kv: (kv[1].started_ns, kv[1].act_id)):
            if not act.reads:
                continue
            if act.exit_code is not None and act.exit_code != 0:
                continue
            if not _is_staleness_eligible_command(act, producer_act_ids):
                continue
            if _is_superseded_artifact_producer(act, live, producers, stale_artifacts):
                continue
            if _has_deleted_invoked_script(act, live):
                continue
            direct = self._direct_drifts_for_activity(act, live, known_paths=known_paths)
            via: list[str] = []
            roots: list[InputDrift] = list(direct)
            for in_path in sorted(act.reads):
                # Do not treat a file this command itself produced as a transitive input stall.
                if in_path in act.writes and live.get(in_path) is not None and live[in_path].version_id == act.writes[in_path][0]:
                    continue
                upstream = stale_artifacts.get(in_path)
                if upstream is not None:
                    via.append(in_path)
                    roots.extend(upstream.root_drifts)
            if direct or via:
                stale_commands.append(
                    StaleCommandRecord(
                        act_id=act.act_id,
                        session_id=act.session_id,
                        cmd=act.cmd,
                        cwd=act.cwd,
                        exit_code=act.exit_code,
                        duration_ms=act.duration_ms,
                        direct_drifts=_dedupe_drifts(direct),
                        transitive_via=tuple(sorted(set(via))),
                        root_drifts=_dedupe_drifts(roots),
                        produced_paths=tuple(sorted(act.writes)),
                        reads_trunk_path=any(p in trunk_path_set for p in act.reads),
                    )
                )

        return stale_artifacts, stale_commands

    def _latest_test_cases(
        self,
        activities: dict[str, _ActivityInfo],
        producers: dict[str, _ActivityInfo],
    ) -> dict[str, tuple[_ActivityInfo, TestCaseOutcome]]:
        """Map each observed `nodeid` to its latest relevant `(activity, case)` execution."""
        relevant_act_ids: set[str] = {a.act_id for a in activities.values() if a.session_id == self.session}
        relevant_act_ids.update(p.act_id for p in producers.values() if p.act_id in activities)
        latest: dict[str, tuple[_ActivityInfo, TestCaseOutcome]] = {}
        ordered = sorted(
            (activities[aid] for aid in relevant_act_ids if activities[aid].test_cases),
            key=lambda a: (
                a.ended_ns or a.started_ns,
                1 if a.session_id == self.session else 0,
                a.rowid,
            ),
        )
        for act in ordered:
            for case in act.test_cases:
                latest[case.nodeid] = (act, case)
        return latest

    def _activity_staleness_detail(
        self,
        act: _ActivityInfo,
        live: dict[str, LiveFileNode],
        stale_artifacts: dict[str, StaleArtifactDetail],
        known_paths: set[str] | None = None,
    ) -> tuple[tuple[InputDrift, ...], tuple[str, ...], tuple[InputDrift, ...]]:
        if not act.reads:
            return (), (), ()
        direct = self._direct_drifts_for_activity(act, live, known_paths=known_paths)
        via: list[str] = []
        roots: list[InputDrift] = list(direct)
        for in_path in sorted(act.reads):
            if in_path in act.writes and live.get(in_path) is not None and live[in_path].version_id == act.writes[in_path][0]:
                continue
            upstream = stale_artifacts.get(in_path)
            if upstream is not None:
                via.append(in_path)
                roots.extend(upstream.root_drifts)
        return _dedupe_drifts(direct), tuple(sorted(set(via))), _dedupe_drifts(roots)

    @staticmethod
    def _case_matches_paths(
        act: _ActivityInfo,
        case: TestCaseOutcome,
        paths: set[str],
    ) -> bool:
        """Precision filter: if ONLY specific test file(s) changed, pinpoint only their cases."""
        if not paths:
            return False
        known_case_files = {c.file_path for c in act.test_cases if c.file_path}
        if known_case_files and paths.issubset(known_case_files):
            return case.file_path in paths
        return True

    def _compute_stale_tests(
        self,
        live: dict[str, LiveFileNode],
        activities: dict[str, _ActivityInfo],
        producers: dict[str, _ActivityInfo],
        stale_artifacts: dict[str, StaleArtifactDetail],
        known_paths: set[str] | None = None,
    ) -> list[StaleTestRecord]:
        latest_cases = self._latest_test_cases(activities, producers)
        stale_tests: list[StaleTestRecord] = []
        act_cache: dict[str, tuple[tuple[InputDrift, ...], tuple[str, ...], tuple[InputDrift, ...]]] = {}
        for nodeid in sorted(latest_cases):
            act, case = latest_cases[nodeid]
            if act.act_id not in act_cache:
                act_cache[act.act_id] = self._activity_staleness_detail(
                    act,
                    live,
                    stale_artifacts,
                    known_paths=known_paths,
                )
            direct, via, roots = act_cache[act.act_id]
            if not direct and not via:
                continue
            drift_paths = {d.input_path for d in (direct if direct else roots)}
            if not self._case_matches_paths(act, case, drift_paths):
                continue
            stale_tests.append(
                StaleTestRecord(
                    act_id=act.act_id,
                    framework=act.test_framework or "unknown",
                    nodeid=case.nodeid,
                    last_status=case.status,
                    message_head=case.message_head,
                    file_path=case.file_path,
                    direct_drifts=direct,
                    transitive_via=via,
                    root_drifts=roots,
                )
            )
        return stale_tests

    def analyze(self) -> StalenessReport:
        """Return full non-blocking `STALE ARTIFACTS`, `STALE COMMANDS`, and `STALE TESTS` for the session."""
        live, activities, producers, latest_by_cmd, known_paths, trunk_paths, trunk_dirs = self._load_graph_state()
        stale_artifacts_map, stale_commands = self._compute_staleness(
            live,
            producers,
            latest_by_cmd,
            known_paths=known_paths,
            trunk_paths=trunk_paths,
            trunk_dirs=trunk_dirs,
        )
        stale_tests = self._compute_stale_tests(
            live,
            activities,
            producers,
            stale_artifacts_map,
            known_paths=known_paths,
        )
        ordered_artifacts = tuple(
            sorted(stale_artifacts_map.values(), key=lambda a: (a.scope_rank, a.artifact_path))
        )
        return StalenessReport(
            session_id=self.session,
            stale_artifacts=ordered_artifacts,
            stale_commands=tuple(stale_commands),
            stale_tests=tuple(stale_tests),
        )

    def _resolve_target_paths(self, paths: Sequence[str], *, cwd: str = ".") -> tuple[str, ...]:
        if not paths:
            drafts = self.store.drafts(self.session)
            return tuple(sorted({str(d["path"]) for d in drafts if d["path"] != "/"}))

        norm_cwd = "" if cwd in ("", ".", "/") else cwd.strip("/")
        resolved: list[str] = []
        seen: set[str] = set()
        for raw in paths:
            cleaned = raw.strip()
            if not cleaned:
                continue
            if cleaned.startswith("/") or not norm_cwd:
                candidate = normalize_relpath(cleaned)
            else:
                joined = posixpath.normpath(posixpath.join(norm_cwd, cleaned))
                candidate = normalize_relpath(joined)
            if candidate not in seen:
                seen.add(candidate)
                resolved.append(candidate)
        return tuple(resolved)

    def impact(self, paths: Sequence[str] = (), *, cwd: str = ".") -> ImpactReport:
        """Compute impacted stale & fresh artifacts, commands, and test cases for `paths` (or current drafts)."""
        live, activities, producers, latest_by_cmd, known_paths, trunk_paths, trunk_dirs = self._load_graph_state()
        stale_artifacts_map, stale_commands = self._compute_staleness(
            live,
            producers,
            latest_by_cmd,
            known_paths=known_paths,
            trunk_paths=trunk_paths,
            trunk_dirs=trunk_dirs,
        )
        all_stale_tests = self._compute_stale_tests(
            live,
            activities,
            producers,
            stale_artifacts_map,
            known_paths=known_paths,
        )
        targets = self._resolve_target_paths(paths, cwd=cwd)

        if not paths and not targets:
            # No explicit paths and no local drafts: return global session staleness (e.g. from peer updates).
            return ImpactReport(
                session_id=self.session,
                target_paths=(),
                stale_artifacts=tuple(
                    sorted(stale_artifacts_map.values(), key=lambda a: (a.scope_rank, a.artifact_path))
                ),
                stale_commands=tuple(stale_commands),
                fresh_artifacts=(),
                fresh_commands=(),
                stale_tests=tuple(all_stale_tests),
                fresh_tests=(),
            )

        target_set = set(targets)

        # Build forward dependency closure from `target_set` across live artifact producers.
        # impacted_chain[artifact_path] = set of direct upstream paths in closure that led to it.
        closure_paths: set[str] = set(target_set)
        artifact_via: dict[str, set[str]] = {}
        changed = True
        while changed:
            changed = False
            for art_path, prod_act in sorted(producers.items()):
                matching_inputs = {
                    p for p in _causal_reads_for_artifact(prod_act, art_path) if p in closure_paths
                }
                if matching_inputs:
                    prev_via = artifact_via.setdefault(art_path, set())
                    if not matching_inputs.issubset(prev_via):
                        prev_via.update(matching_inputs)
                        changed = True
                    if art_path not in closure_paths:
                        closure_paths.add(art_path)
                        changed = True

        # Select impacted stale vs fresh artifacts.
        impacted_stale_artifacts: list[StaleArtifactDetail] = []
        impacted_fresh_artifacts: list[DependentArtifact] = []

        # Include any queried path itself if it is a stale artifact, plus all downstream closure artifacts.
        candidate_artifact_paths = sorted(set(artifact_via) | (target_set & set(stale_artifacts_map)))
        for art_path in candidate_artifact_paths:
            stale_detail = stale_artifacts_map.get(art_path)
            if stale_detail is not None:
                impacted_stale_artifacts.append(stale_detail)
            elif art_path in producers and art_path in live:
                node = live[art_path]
                prod = producers[art_path]
                impacted_fresh_artifacts.append(
                    DependentArtifact(
                        artifact_path=art_path,
                        artifact_version=node.version,
                        artifact_tier=node.tier,
                        producer_act_id=prod.act_id,
                        producer_cmd=prod.cmd,
                        via_paths=tuple(sorted(artifact_via.get(art_path, ()))),
                    )
                )

        # Select impacted stale vs fresh latest commands.
        producer_act_ids = {prod.act_id for prod in producers.values()}
        stale_cmd_by_id = {sc.act_id: sc for sc in stale_commands}
        impacted_stale_commands: list[StaleCommandRecord] = []
        impacted_fresh_commands: list[DependentCommand] = []

        for _, act in sorted(latest_by_cmd.items(), key=lambda kv: (kv[1].started_ns, kv[1].act_id)):
            if act.exit_code is not None and act.exit_code != 0:
                continue
            if not _is_staleness_eligible_command(act, producer_act_ids):
                continue
            if _is_superseded_artifact_producer(act, live, producers, stale_artifacts_map):
                continue
            if _has_deleted_invoked_script(act, live):
                continue
            matched_reads = sorted(p for p in act.reads if p in closure_paths)
            if not matched_reads:
                continue
            sc = stale_cmd_by_id.get(act.act_id)
            if sc is not None:
                impacted_stale_commands.append(sc)
            else:
                impacted_fresh_commands.append(
                    DependentCommand(
                        act_id=act.act_id,
                        cmd=act.cmd,
                        cwd=act.cwd,
                        exit_code=act.exit_code,
                        via_paths=tuple(matched_reads),
                    )
                )

        # Select impacted stale vs fresh latest test cases (per nodeid).
        stale_test_by_nodeid = {st.nodeid: st for st in all_stale_tests}
        latest_cases = self._latest_test_cases(activities, producers)
        impacted_stale_tests: list[StaleTestRecord] = []
        impacted_fresh_tests: list[DependentTest] = []

        for nodeid in sorted(latest_cases):
            act, case = latest_cases[nodeid]
            matched_reads = sorted(p for p in act.reads if p in closure_paths)
            if not matched_reads:
                continue
            if not self._case_matches_paths(act, case, set(matched_reads)):
                continue
            st = stale_test_by_nodeid.get(nodeid)
            if st is not None:
                impacted_stale_tests.append(st)
            else:
                impacted_fresh_tests.append(
                    DependentTest(
                        act_id=act.act_id,
                        framework=act.test_framework or "unknown",
                        nodeid=case.nodeid,
                        status=case.status,
                        message_head=case.message_head,
                        file_path=case.file_path,
                        via_paths=tuple(matched_reads),
                    )
                )

        impacted_stale_artifacts.sort(key=lambda a: (a.scope_rank, a.artifact_path))

        return ImpactReport(
            session_id=self.session,
            target_paths=targets,
            stale_artifacts=tuple(impacted_stale_artifacts),
            stale_commands=tuple(impacted_stale_commands),
            fresh_artifacts=tuple(impacted_fresh_artifacts),
            fresh_commands=tuple(impacted_fresh_commands),
            stale_tests=tuple(impacted_stale_tests),
            fresh_tests=tuple(impacted_fresh_tests),
        )
