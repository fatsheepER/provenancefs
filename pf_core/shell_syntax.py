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
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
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
_SHELL_CONDITIONAL_KEYWORDS = frozenset({"if", "then", "else", "elif", "fi", "case", "esac", "for", "while", "until"})
_SHELL_OPAQUE_BUILTINS = frozenset({"alias", "eval", "source", "."})
_SHELL_VAR_REF_RE = re.compile(r"(?<!\\)\$")


@dataclass(frozen=True, slots=True)
class ShellSegment:
    """A single simple-command segment extracted from a POSIX shell command."""

    tokens: tuple[str, ...]
    cmd_name: str | None
    args: tuple[str, ...]
    has_file_output_redirect: bool = False
    has_non_devnull_redirect: bool = False
    has_heredoc: bool = False
    env_assignments: tuple[tuple[str, str], ...] = ()
    env_unsets: tuple[str, ...] = ()
    env_clears: bool = False
    env_dynamic: bool = False
    had_wrapper: bool = False


@dataclass(frozen=True, slots=True)
class ShellEnvResolution:
    """Result of resolving effective POSIX shell environment bindings for a target command."""

    env: dict[str, str]
    matched_count: int = 0
    uncertain: bool = False
    saw_relevant_env: bool = False
    has_opaque_shell: bool = False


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

    env_assigns: dict[str, str] = {}
    env_unsets: list[str] = []
    env_clears = False
    env_dynamic = False
    had_wrapper = False

    def _record_assign(raw_tok: str) -> None:
        nonlocal env_dynamic
        k, v = raw_tok.split("=", 1)
        if _SHELL_VAR_REF_RE.search(v):
            env_dynamic = True
        env_assigns[k] = v
        if k in env_unsets:
            env_unsets.remove(k)

    idx = 0
    for _ in range(6):
        while idx < len(cleaned) and _ENV_ASSIGN_RE.match(cleaned[idx]):
            _record_assign(cleaned[idx])
            idx += 1
        if idx >= len(cleaned):
            break
        base = PurePosixPath(cleaned[idx]).name
        if base == "env":
            env_idx = idx
            scan = idx + 1
            while scan < len(cleaned):
                t = cleaned[scan]
                if t == "--":
                    scan += 1
                    break
                if _ENV_ASSIGN_RE.match(t):
                    _record_assign(t)
                    scan += 1
                elif t in ("-i", "--ignore-environment", "-"):
                    env_clears = True
                    env_assigns.clear()
                    env_unsets.clear()
                    scan += 1
                elif t in ("-u", "--unset") and scan + 1 < len(cleaned):
                    u_key = cleaned[scan + 1]
                    if u_key not in env_unsets:
                        env_unsets.append(u_key)
                    env_assigns.pop(u_key, None)
                    scan += 2
                elif t.startswith("--unset="):
                    u_key = t.split("=", 1)[1]
                    if u_key not in env_unsets:
                        env_unsets.append(u_key)
                    env_assigns.pop(u_key, None)
                    scan += 1
                elif t in ("-S", "--split-string") and scan + 1 < len(cleaned):
                    env_dynamic = True
                    scan += 2
                elif t.startswith("--split-string="):
                    env_dynamic = True
                    scan += 1
                elif t in ("-C", "--chdir") and scan + 1 < len(cleaned):
                    scan += 2
                elif t.startswith("-"):
                    scan += 1
                else:
                    break
            if scan < len(cleaned):
                had_wrapper = True
                idx = scan
                continue
            idx = env_idx
            break
        if base == "exec" and idx + 1 < len(cleaned):
            scan = idx + 1
            while scan < len(cleaned) and cleaned[scan].startswith("-"):
                if cleaned[scan] == "--":
                    scan += 1
                    break
                if cleaned[scan] == "-a" and scan + 1 < len(cleaned):
                    scan += 2
                    continue
                if cleaned[scan] == "-c":
                    env_clears = True
                    env_assigns.clear()
                    env_unsets.clear()
                scan += 1
            if scan < len(cleaned):
                had_wrapper = True
                idx = scan
                continue
        if base == "timeout" and idx + 2 < len(cleaned):
            scan = idx + 1
            while scan < len(cleaned) and cleaned[scan].startswith("-"):
                if cleaned[scan] == "--":
                    scan += 1
                    break
                scan += 2 if cleaned[scan] in ("-k", "-s", "--kill-after", "--signal") else 1
            if scan + 1 < len(cleaned):
                had_wrapper = True
                idx = scan + 1
                continue
        break

    if idx >= len(cleaned):
        return ShellSegment(
            tokens=tuple(raw_tokens),
            cmd_name=None,
            args=(),
            has_file_output_redirect=has_file_output_redirect,
            has_non_devnull_redirect=has_non_devnull_redirect,
            has_heredoc=seg_has_heredoc,
            env_assignments=tuple(env_assigns.items()),
            env_unsets=tuple(env_unsets),
            env_clears=env_clears,
            env_dynamic=env_dynamic,
            had_wrapper=had_wrapper,
        )

    return ShellSegment(
        tokens=tuple(raw_tokens),
        cmd_name=PurePosixPath(cleaned[idx]).name,
        args=tuple(cleaned[idx + 1 :]),
        has_file_output_redirect=has_file_output_redirect,
        has_non_devnull_redirect=has_non_devnull_redirect,
        has_heredoc=seg_has_heredoc,
        env_assignments=tuple(env_assigns.items()),
        env_unsets=tuple(env_unsets),
        env_clears=env_clears,
        env_dynamic=env_dynamic,
        had_wrapper=had_wrapper,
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


def inline_shell_script(command: str | None, args: Sequence[str]) -> str | None:
    """Return the inline script body for `sh/bash/dash/zsh -c ...` or `su [user] -c ...`, else `None`."""
    if not command:
        return None
    name = PurePosixPath(command).name.lower()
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


def _inherit_shell_env(outer: ShellSegment, inner: ShellSegment) -> ShellSegment:
    """Merge outer wrapper env assignments/unsets into an expanded inner segment."""
    if not (outer.env_assignments or outer.env_unsets or outer.env_clears or outer.env_dynamic):
        return inner
    if inner.env_clears:
        return inner
    merged_assigns = dict(outer.env_assignments)
    merged_unsets = list(outer.env_unsets)
    for u_key in inner.env_unsets:
        merged_assigns.pop(u_key, None)
        if u_key not in merged_unsets:
            merged_unsets.append(u_key)
    for k, v in inner.env_assignments:
        merged_assigns[k] = v
        if k in merged_unsets:
            merged_unsets.remove(k)
    return replace(
        inner,
        env_assignments=tuple(merged_assigns.items()),
        env_unsets=tuple(merged_unsets),
        env_clears=outer.env_clears,
        env_dynamic=outer.env_dynamic or inner.env_dynamic,
    )


def split_shell_pipelines(command: str, *, _depth: int = 0, expand: bool = True) -> list[list[ShellSegment]]:
    """Split a POSIX shell command into sequential pipelines (each a list of piped `ShellSegment`s).

    Recursively expands simple `sh/bash/dash/zsh -c/-lc/-ec` wrapper pipelines up to depth 4,
    preserving inherited environment assignments from outer wrappers.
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
        if expand and len(segs) == 1 and _depth < _MAX_SHELL_EXPAND_DEPTH:
            inner = inline_shell_script(segs[0].cmd_name, segs[0].args)
            if inner is not None and inner.strip():
                expanded = split_shell_pipelines(inner, _depth=_depth + 1)
                if expanded:
                    outer = segs[0]
                    result.extend(
                        [[_inherit_shell_env(outer, s) for s in pipe] for pipe in expanded]
                    )
                    continue
        result.append(segs)
    return result


def resolve_shell_command_env(
    command: str,
    *,
    env_keys: AbstractSet[str],
    match_segment: Callable[[ShellSegment], bool],
    inherited: dict[str, str] | None = None,
    _unknown: frozenset[str] = frozenset(),
    _depth: int = 0,
) -> ShellEnvResolution:
    """Resolve effective environment variables in `env_keys` for segments matching `match_segment`.

    Tracks inline assignments, `env` wrappers, `sh -c` inheritance, and sequential `export`/`unset`
    statements while separating redirections and pipes from command arguments. Marks `uncertain=True`
    whenever multiple matched invocations disagree on effective config, dynamic expansion/command
    substitution affects a relevant variable, or conditional/opaque shell syntax prevents proof.
    """
    text = (command or "").strip()
    if not text:
        return ShellEnvResolution(env={})

    tokens, _, has_cmd_subst = _tokenize_shell_for_split(text)
    if tokens is None:
        saw_key = any(f"{k}=" in text for k in env_keys)
        return ShellEnvResolution(
            env={},
            matched_count=0,
            uncertain=saw_key,
            saw_relevant_env=saw_key,
            has_opaque_shell=True,
        )

    # Flattening a shell before interpreting its builtins loses child unsets
    # and leaks child exports back into later commands in the parent.
    pipelines = split_shell_pipelines(text, expand=False)
    has_conditional = any(t == "||" for t in tokens)
    exported = dict(inherited or {})
    shell_vars = exported.copy()
    uncertain_keys = set(_unknown)
    has_opaque_shell = has_cmd_subst
    saw_relevant_env = False
    candidates: list[tuple[dict[str, str], bool]] = []

    for pipe in pipelines:
        for seg in pipe:
            if seg.cmd_name in _SHELL_CONDITIONAL_KEYWORDS:
                has_conditional = True
                has_opaque_shell = True
            if seg.cmd_name in _SHELL_OPAQUE_BUILTINS:
                has_opaque_shell = True

            # Pipeline components cannot reliably update the enclosing shell.
            if len(pipe) > 1 and seg.cmd_name in (None, "export", "unset"):
                uncertain_keys.update(env_keys)
                continue

            # Track bare shell variable assignments (e.g. `GOFLAGS=-tags=green`).
            if seg.cmd_name is None and seg.env_assignments:
                for k, v in seg.env_assignments:
                    if k in env_keys:
                        saw_relevant_env = True
                        if has_conditional or seg.env_dynamic or _SHELL_VAR_REF_RE.search(v) or has_cmd_subst:
                            uncertain_keys.add(k)
                            shell_vars.pop(k, None)
                            if k in exported:
                                exported.pop(k, None)
                        else:
                            shell_vars[k] = v
                            if k in exported:
                                exported[k] = v
                continue

            if seg.cmd_name == "export":
                for arg in seg.args:
                    if arg.startswith("-"):
                        continue
                    if "=" in arg:
                        k, v = arg.split("=", 1)
                        if k in env_keys:
                            saw_relevant_env = True
                            if has_conditional or _SHELL_VAR_REF_RE.search(v) or has_cmd_subst:
                                uncertain_keys.add(k)
                                exported.pop(k, None)
                            else:
                                exported[k] = v
                                shell_vars[k] = v
                                uncertain_keys.discard(k)
                    elif arg in env_keys:
                        saw_relevant_env = True
                        if has_conditional or arg in uncertain_keys or arg not in shell_vars:
                            uncertain_keys.add(arg)
                            exported.pop(arg, None)
                        else:
                            exported[arg] = shell_vars[arg]
                continue

            if seg.cmd_name == "unset":
                for arg in seg.args:
                    if arg.startswith("-"):
                        continue
                    if arg in env_keys:
                        saw_relevant_env = True
                        if has_conditional:
                            uncertain_keys.add(arg)
                        else:
                            exported.pop(arg, None)
                            shell_vars.pop(arg, None)
                            uncertain_keys.discard(arg)
                continue

            seg_assigns = dict(seg.env_assignments)
            if any(k in env_keys for k in seg_assigns) or any(k in env_keys for k in seg.env_unsets):
                saw_relevant_env = True

            script = inline_shell_script(seg.cmd_name, seg.args)
            if script is None and not match_segment(seg):
                continue

            eff: dict[str, str] = {} if seg.env_clears else {k: v for k, v in exported.items() if k in env_keys}
            unknown = set() if seg.env_clears else uncertain_keys.difference(seg.env_unsets)
            for key in seg.env_unsets:
                eff.pop(key, None)
            for key, value in seg_assigns.items():
                if key not in env_keys:
                    continue
                if _SHELL_VAR_REF_RE.search(value) or has_cmd_subst:
                    unknown.add(key)
                    eff.pop(key, None)
                else:
                    unknown.discard(key)
                    eff[key] = value
            if has_opaque_shell or (seg.env_dynamic and not seg_assigns):
                unknown.update(env_keys)
            if script is None:
                candidates.append((eff, bool(unknown)))
                continue
            if _depth >= _MAX_SHELL_EXPAND_DEPTH:
                has_opaque_shell = True
                continue
            child = resolve_shell_command_env(
                script,
                env_keys=env_keys,
                match_segment=match_segment,
                inherited=eff,
                _unknown=frozenset(unknown),
                _depth=_depth + 1,
            )
            saw_relevant_env |= child.saw_relevant_env
            candidates.extend([(child.env, child.uncertain)] * child.matched_count)

    if not candidates:
        return ShellEnvResolution(
            env={},
            matched_count=0,
            uncertain=False,
            saw_relevant_env=saw_relevant_env,
            has_opaque_shell=has_opaque_shell,
        )

    if any(u for _, u in candidates):
        return ShellEnvResolution(
            env={},
            matched_count=len(candidates),
            uncertain=True,
            saw_relevant_env=saw_relevant_env,
            has_opaque_shell=has_opaque_shell,
        )

    first_env = candidates[0][0]
    if any(env != first_env for env, _ in candidates[1:]):
        return ShellEnvResolution(
            env={},
            matched_count=len(candidates),
            uncertain=True,
            saw_relevant_env=saw_relevant_env,
            has_opaque_shell=has_opaque_shell,
        )

    return ShellEnvResolution(
        env=dict(first_env),
        matched_count=len(candidates),
        uncertain=False,
        saw_relevant_env=saw_relevant_env,
        has_opaque_shell=has_opaque_shell,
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
