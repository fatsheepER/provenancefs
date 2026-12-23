"""Pure-stdlib POSIX shell command syntax analysis for ProvenanceFS v2.

Provides language- and framework-agnostic shell command segmentation used by:
- `pf_core/queries.py`: control-plane suppression (`is_pure_control_plane_command`)
- `pf_core/activity.py` & `pf_core/staleness.py`: identifying unseparated multi-suboperation
  compound commands and `cd <dir>` workspace scope cues without hardcoding tool names
- `pf_plugins/test_parsers/_cmd_utils.py`: compound command segment splitting
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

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
_SHELL_STATE_BUILTINS = frozenset(
    {
        "cd",
        "export",
        "unset",
        "set",
        "shopt",
        "umask",
        "pwd",
        ":",
        "true",
        "false",
    }
)
_SHELL_BASENAMES = frozenset({"sh", "bash", "dash", "zsh"})
_SHELL_SHORT_FLAGS = frozenset({"c", "l", "e", "x", "u", "v"})
_MAX_SHELL_EXPAND_DEPTH = 4

_SHELL_REDIRECT_OPS = frozenset({"<", "<<", "<<<", "<>", ">", ">>", ">|", "&>", "&>>", ">&", "<&"})
_SHELL_OUTPUT_REDIRECT_OPS = frozenset({">", ">>", ">|", "&>", "&>>"})
_SHELL_SEQ_OPS = frozenset({";", "&&", "||", "&"})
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


def _tokenize_shell_for_split(text: str) -> tuple[list[str] | None, bool, bool]:
    stripped, has_heredoc, has_cmd_subst = _preprocess_shell_for_shlex(text)
    try:
        lexer = shlex.shlex(stripped, posix=True, punctuation_chars=";&|<>\n")
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None, has_heredoc, has_cmd_subst
    return tokens, has_heredoc, has_cmd_subst


def parse_shell_command(command: str) -> ParsedShellCommand:
    """Segment a POSIX shell command line using `shlex`, preserving heredoc/pipe/redirect metadata."""
    text = (command or "").strip()
    if not text:
        return ParsedShellCommand(segments=())

    tokens, has_heredoc, has_cmd_subst = _tokenize_shell_for_split(text)
    if tokens is None:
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


def _extract_shell_c_script_from_seg(seg: ShellSegment) -> str | None:
    """Return the inline script body for `sh/bash/dash/zsh -c ...` or `su [user] -c ...`, else `None`."""
    if not seg.cmd_name:
        return None
    name = seg.cmd_name.lower()
    args = seg.args
    if name == "su":
        i = 0
        while i < len(args):
            arg = args[i]
            if arg in ("-c", "--command"):
                return args[i + 1] if i + 1 < len(args) else None
            if arg.startswith("--command="):
                return arg.split("=", 1)[1]
            if arg in ("-s", "--shell", "-g", "--group", "-G", "--supp-group") and i + 1 < len(args):
                i += 2
                continue
            i += 1
        return None
    if name not in _SHELL_BASENAMES:
        return None
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("-", "--") or not arg.startswith("-"):
            return None
        if arg == "-o" and i + 1 < len(args):
            i += 2
            continue
        body = arg[1:]
        if body and set(body) <= _SHELL_SHORT_FLAGS:
            if "c" in body:
                return args[i + 1] if i + 1 < len(args) else None
            i += 1
            continue
        return None
    return None


def split_shell_pipelines(command: str, *, _depth: int = 0) -> list[list[ShellSegment]]:
    """Split a POSIX shell command into sequential pipelines (each a list of piped `ShellSegment`s).

    Recursively expands simple `sh/bash/dash/zsh -c/-lc/-ec` wrapper pipelines up to depth 4.
    """
    text = (command or "").strip()
    if not text:
        return []

    tokens, has_heredoc, _ = _tokenize_shell_for_split(text)
    if tokens is None or not tokens:
        return []

    raw_pipelines: list[list[list[str]]] = []
    cur_pipe: list[list[str]] = []
    cur_seg: list[str] = []
    for tok in tokens:
        if tok in _SHELL_SEQ_OPS or (tok and set(tok) <= {"\n"}):
            if cur_seg:
                cur_pipe.append(cur_seg)
                cur_seg = []
            if cur_pipe:
                raw_pipelines.append(cur_pipe)
                cur_pipe = []
        elif tok in _SHELL_PIPE_OPS:
            if cur_seg:
                cur_pipe.append(cur_seg)
                cur_seg = []
        else:
            cur_seg.append(tok)
    if cur_seg:
        cur_pipe.append(cur_seg)
    if cur_pipe:
        raw_pipelines.append(cur_pipe)

    result: list[list[ShellSegment]] = []
    for raw_pipe in raw_pipelines:
        segs = [_extract_segment_command(s, command_has_heredoc=has_heredoc) for s in raw_pipe]
        if len(segs) == 1 and _depth < _MAX_SHELL_EXPAND_DEPTH:
            inner = _extract_shell_c_script_from_seg(segs[0])
            if inner is not None and inner.strip():
                expanded = split_shell_pipelines(inner, _depth=_depth + 1)
                if expanded:
                    result.extend(expanded)
                    continue
        result.append(segs)
    return result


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


def _is_non_data_shell_pipeline(pipe: Sequence[ShellSegment]) -> bool:
    """Return True if a sequential pipeline only changes shell state or invokes PF/board control plane."""
    if not pipe:
        return True
    for seg in pipe:
        if seg.has_non_devnull_redirect or seg.cmd_name is None:
            return False
        if seg.cmd_name in _SHELL_STATE_BUILTINS:
            continue
        if seg.cmd_name == "board":
            continue
        if seg.cmd_name == "pf" and is_pf_control_plane_subcommand(seg.args):
            continue
        return False
    return True


def is_unseparated_compound_command(command: str) -> bool:
    """Return True iff `command` contains >= 2 independent sequential work pipelines.

    Pure shell-state builtins (`cd`, `export`, `set`, ...) and PF/board control-plane
    invocations (`pf status`, `pf sync`, `board ...`) are excluded because they do not
    introduce competing workspace-file sub-operations. Single pipelines such as
    `pytest ... | tail -5` count as one pipeline and return False.
    """
    pipelines = split_shell_pipelines(command)
    work_pipelines = [pipe for pipe in pipelines if not _is_non_data_shell_pipeline(pipe)]
    return len(work_pipelines) >= 2


def extract_cd_target(command: str) -> str | None:
    """Return the last explicit `cd <dir>` target in `command`, if any."""
    last_target: str | None = None
    for pipe in split_shell_pipelines(command):
        for seg in pipe:
            if seg.cmd_name != "cd":
                continue
            for arg in seg.args:
                if arg in ("--", "-L", "-P"):
                    continue
                if arg.startswith("-"):
                    continue
                last_target = arg
                break
    return last_target


def is_snapshot_isolated_pf_command(command: str) -> bool:
    """Return True iff `command` runs a single work pipeline invoking `pf run --at-base` or `--at`."""
    pipelines = [p for p in split_shell_pipelines(command) if not _is_non_data_shell_pipeline(p)]
    if len(pipelines) != 1 or len(pipelines[0]) != 1:
        return False
    seg = pipelines[0][0]
    if seg.cmd_name != "pf":
        return False
    i = 0
    args = seg.args
    while i < len(args) and args[i].startswith("-"):
        tok = args[i]
        if tok == "--":
            i += 1
            break
        if tok == "--cwd" and i + 1 < len(args):
            i += 2
            continue
        i += 1
    if i >= len(args) or args[i] != "run":
        return False
    for tok in args[i + 1 :]:
        if tok == "--":
            break
        if tok in ("--at-base", "--at") or tok.startswith("--at="):
            return True
    return False


def is_pure_control_plane_command(command: str) -> bool:
    """Return True if `command` consists solely of `pf` (non-`run`) / `board` control-plane calls.

    Avoids noisy self-triggering of passive `pf_context` notices on pure `pf status` /
    `pf sync` / `pf publish` / `board ...` shell calls while still delivering notices on
    any command that reads, writes, or executes workspace files (including compound
    commands like `pf sync && cat src/module.py`).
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
