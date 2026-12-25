"""Shared command-line inspection, ANSI stripping, and test-case folding utilities."""

from __future__ import annotations

import os
import posixpath
import re
import shlex
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import PurePosixPath

from pf_core.contracts import DefinitionResolution, WorkspaceScope, normalize_relpath
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseContext, clean_message_head
from pf_core.queries import parse_shell_command
from pf_core.shell_syntax import ShellSegment, inline_shell_script, resolve_shell_command_env

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_PYTHON_EXE_RE = re.compile(r"^(?:python|pypy)(?:\d+(?:\.\d+)*)?$")
_PYTHON_BOOL_FLAGS = frozenset({"B", "u", "I", "E", "s", "O", "S", "i", "q", "v", "b", "d", "P"})
_PYTHON_VAL_FLAGS = frozenset({"W", "X"})
_MAX_SHELL_EXPAND_DEPTH = 4
_FALLBACK_SEG_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||\|&|;|\||\n)\s*")
_FALLBACK_REDIRECT_OP_RE = re.compile(r"^\d*(?:>>?|<<?|>&|<&|&>>?)$")
_FALLBACK_INLINE_REDIRECT_RE = re.compile(r"^\d*(?:>&\d+|>&-|&>>?|[<>]{1,2})\S*$")

COMMON_INFO_ARGS = frozenset(
    {
        "--help",
        "-h",
        "--version",
        "-V",
        "--collect-only",
        "--co",
        "--list",
        "--fixtures",
        "--markers",
        "--setup-plan",
        "--fixtures-per-test",
        "-list",
    }
)

PYTEST_INFO_ARGS = COMMON_INFO_ARGS | frozenset(
    {"--collectonly", "--funcargs", "--setup-only", "--setuponly", "--setupplan"}
)

_STATUS_RANK: dict[TestCaseStatus, int] = {
    TestCaseStatus.ERROR: 50,
    TestCaseStatus.FAIL: 40,
    TestCaseStatus.XPASS: 25,
    TestCaseStatus.XFAIL: 20,
    TestCaseStatus.SKIP: 15,
    TestCaseStatus.PASS: 10,
}


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from terminal output."""
    return _ANSI_RE.sub("", text) if "\x1b" in text else text


def is_python_interpreter(exe_name: str) -> bool:
    """Return True if `exe_name` (basename) is a Python/PyPy interpreter."""
    return bool(exe_name and _PYTHON_EXE_RE.fullmatch(exe_name.lower()))


def strip_python_flags(args: Sequence[str]) -> list[str]:
    """Strip leading Python interpreter flags, stopping at `--`, `-m`, `-c`, or first positional arg."""
    i = 0
    n = len(args)
    while i < n:
        arg = args[i]
        if not arg.startswith("-") or arg in ("-", "--") or arg.startswith("--"):
            break
        if arg in ("-W", "-X"):
            i += 2 if i + 1 < n else 1
            continue
        if len(arg) > 2 and arg[1] in _PYTHON_VAL_FLAGS:
            i += 1
            continue
        body = arg[1:]
        if body and all(ch in _PYTHON_BOOL_FLAGS for ch in body):
            i += 1
            continue
        break
    return list(args[i:])


def _unwrap_non_shell_wrappers(tokens: Sequence[str]) -> list[str]:
    """Strip leading env assignments and non-shell wrappers (`env`, `exec`, `timeout`, `uv/poetry/pipenv/pdm run`)."""
    toks = list(tokens)
    for _ in range(8):
        if not toks:
            return []
        while toks and _ENV_ASSIGN_RE.match(toks[0]):
            toks = toks[1:]
        if not toks:
            return []
        base = PurePosixPath(toks[0]).name

        # Unwrap `env [-u VAR] [K=V ...] cmd ...`
        if base == "env":
            i = 1
            while i < len(toks):
                if toks[i] in ("-u", "--unset", "-C", "--chdir", "-S", "--split-string") and i + 1 < len(toks):
                    i += 2
                elif toks[i].startswith("-") or _ENV_ASSIGN_RE.match(toks[i]):
                    i += 1
                else:
                    break
            toks = toks[i:]
            continue

        if base == "exec" and len(toks) > 1:
            toks = toks[1:]
            continue

        if base == "timeout" and len(toks) > 2:
            i = 1
            while i < len(toks) and toks[i].startswith("-"):
                if toks[i] == "--":
                    i += 1
                    break
                i += 2 if toks[i] in ("-k", "-s", "--kill-after", "--signal") else 1
            if i + 1 < len(toks):
                toks = toks[i + 1 :]
                continue

        # Unwrap `uv run [--flags...] <cmd...>`
        if base == "uv" and len(toks) >= 3 and toks[1] == "run":
            i = 2
            while i < len(toks) and toks[i].startswith("-"):
                if toks[i] == "--":
                    i += 1
                    break
                if toks[i] in ("-p", "--python", "--with", "--directory", "--project") and i + 1 < len(toks):
                    i += 2
                else:
                    i += 1
            if i < len(toks):
                toks = toks[i:]
                continue

        # Unwrap `poetry run <cmd...>` / `pipenv run <cmd...>` / `pdm run <cmd...>`
        if base in ("poetry", "pipenv", "pdm") and len(toks) >= 3 and toks[1] == "run":
            toks = toks[2:]
            continue

        break
    return toks


def resolve_unit_env(
    ctx: TestParseContext,
    keys: AbstractSet[str],
    match: Callable[[ShellSegment], bool],
    *,
    inherited: dict[str, str] | None = None,
) -> tuple[dict[str, str], bool]:
    """Resolve from the outer command before considering a standalone child script.

    A unit's synthesized argv cannot supply inherited environment bindings.
    Do not fall through to a less informative inner match on ambiguous attribution.
    """
    extra = ctx.extra or {}
    scripts = [extra.get("invocation_cmd", ctx.cmd)]
    for parent in reversed(extra.get("parent_units", ())):
        body = inline_shell_script(parent.exec_path, parent.argv[1:])
        if body:
            scripts.append(body)
        elif PurePosixPath(parent.exec_path or "").name not in ("", "env", "exec", "timeout", "pf", "pf-trace"):
            return {}, True
    for script in dict.fromkeys(scripts):
        if not script:
            continue
        result = resolve_shell_command_env(script, env_keys=keys, match_segment=match, inherited=inherited)
        if result.matched_count:
            return result.env, result.uncertain
        if result.saw_relevant_env or result.has_opaque_shell:
            return {}, True
    return dict(inherited or {}), False


def _strip_fallback_redirects(tokens: Sequence[str]) -> list[str]:
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if _FALLBACK_REDIRECT_OP_RE.fullmatch(tok):
            i += 2 if i + 1 < n else 1
            continue
        if _FALLBACK_INLINE_REDIRECT_RE.fullmatch(tok):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _fallback_split_segments(raw: str) -> list[list[str]]:
    """Best-effort segment splitting when POSIX `shlex` hits an unbalanced quote."""
    segments: list[list[str]] = []
    for chunk in _FALLBACK_SEG_SPLIT_RE.split(raw):
        piece = chunk.strip()
        if not piece:
            continue
        try:
            toks = shlex.split(piece)
        except ValueError:
            toks = piece.split()
        cleaned = _strip_fallback_redirects(toks)
        if cleaned:
            segments.append(cleaned)
    return segments


def split_command_segments(cmd: str, *, _depth: int = 0) -> list[list[str]]:
    """Split a (possibly compound) shell command into unwrapped command token lists.

    Reuses `pf_core.queries.parse_shell_command()` so quotes, heredocs, comments,
    pipes/operators (`;`, `&&`, `||`, `|`, `|&`, newlines), and redirections are
    handled deterministically without false positives inside quoted strings (e.g.,
    `board post/note` or `echo`). Recursively expands `sh`/`bash`/`dash`/`zsh`
    `-c`/`-lc`/`-ec` wrappers up to depth 4, and falls back safely on parse errors.
    """
    raw = (cmd or "").strip()
    if not raw:
        return []

    parsed = parse_shell_command(raw)
    if parsed.parse_error:
        raw_segments = _fallback_split_segments(raw)
    else:
        raw_segments = [[seg.cmd_name, *seg.args] for seg in parsed.segments if seg.cmd_name]

    results: list[list[str]] = []
    for seg_toks in raw_segments:
        unwrapped = _unwrap_non_shell_wrappers(seg_toks)
        if not unwrapped:
            continue
        inner = inline_shell_script(unwrapped[0], unwrapped[1:])
        if inner is not None and _depth < _MAX_SHELL_EXPAND_DEPTH:
            inner_stripped = inner.strip()
            if inner_stripped:
                results.extend(split_command_segments(inner_stripped, _depth=_depth + 1))
            continue
        results.append(unwrapped)
    return results


def split_command_tokens(cmd: str) -> list[str]:
    """Tokenize a shell command string and unwrap simple `sh -c`, `env`, and `uv run` wrappers."""
    raw = (cmd or "").strip()
    if not raw:
        return []
    try:
        tokens = shlex.split(raw)
    except ValueError:
        tokens = raw.split()
    return unwrap_command_tokens(tokens)


def unwrap_command_tokens(tokens: Sequence[str]) -> list[str]:
    """Unwrap shell/env/launcher prefixes to expose the actual runner invocation tokens."""
    toks = list(tokens)
    for _ in range(6):
        toks = _unwrap_non_shell_wrappers(toks)
        if not toks:
            return []

        # Unwrap `sh -c "..."`, `bash -lc "..."`, `dash -ec "..."` (simple single-command strings).
        inner = inline_shell_script(toks[0], toks[1:])
        if inner is not None:
            inner_stripped = inner.strip()
            if inner_stripped:
                try:
                    inner_toks = shlex.split(inner_stripped)
                except ValueError:
                    inner_toks = inner_stripped.split()
                if "&&" in inner_toks:
                    parts: list[list[str]] = []
                    cur: list[str] = []
                    for t in inner_toks:
                        if t == "&&":
                            if cur:
                                parts.append(cur)
                                cur = []
                        else:
                            cur.append(t)
                    if cur:
                        parts.append(cur)
                    if parts:
                        toks = parts[-1]
                        continue
                toks = inner_toks
                continue

        break
    return toks


def normalize_target_path(raw_path: str | None, *, cwd: str = ".") -> str:
    """Normalize a CLI target directory or file relative to `cwd` (`'.'` for workspace root)."""
    norm_cwd = "" if cwd in ("", ".", "/") else cwd.strip("/")
    cleaned = (raw_path or "").strip().replace("\\", "/")
    if not cleaned or cleaned == ".":
        return norm_cwd or "."
    if cleaned.startswith("/"):
        return posixpath.normpath(cleaned)
    joined = posixpath.normpath(posixpath.join(norm_cwd, cleaned)) if norm_cwd else posixpath.normpath(cleaned)
    if joined in ("", "."):
        return "."
    try:
        return normalize_relpath(joined)
    except ValueError:
        return joined


def parse_workspace_root(extra: Mapping[str, object] | object | None) -> PurePosixPath | None:
    """Extract normalized absolute `workspace_root` from `TestParseContext.extra`, or `None`."""
    if extra is None or (not isinstance(extra, Mapping) and not hasattr(extra, "get")):
        return None
    raw = extra.get("workspace_root")  # type: ignore[union-attr]
    if raw is None:
        return None
    try:
        text = os.fspath(raw)  # type: ignore[arg-type]
    except TypeError:
        return None
    if not text or "\x00" in text:
        return None
    norm = posixpath.normpath(text)
    if not norm.startswith("/"):
        return None
    return PurePosixPath(norm)


def is_foreign_workspace_scope(extra: Mapping[str, object] | object | None) -> bool:
    """Return True when `TestParseContext.extra` explicitly marks execution in a foreign tree."""
    if extra is None or (not isinstance(extra, Mapping) and not hasattr(extra, "get")):
        return False
    return str(extra.get("workspace_scope") or "") == str(WorkspaceScope.FOREIGN_TREE)  # type: ignore[union-attr]


def targets_are_foreign(
    targets: Sequence[str],
    *,
    workspace_root: PurePosixPath | None,
    cwd: str = ".",
) -> bool:
    """Explicit external targets remain external even when the process read workspace data."""
    if not targets:
        return False
    saw_abs = False
    for raw in targets:
        cleaned = (raw or "").strip().split("::", 1)[0].replace("\\", "/")
        if cleaned and workspace_root:
            cleaned = posixpath.normpath(posixpath.join(str(workspace_root), cwd, cleaned))
        if not cleaned or not cleaned.startswith("/"):
            return False
        saw_abs = True
        if workspace_root is not None:
            cand = PurePosixPath(posixpath.normpath(cleaned))
            if cand == workspace_root or cand.is_relative_to(workspace_root):
                return False
    return saw_abs


def targets_are_in_tree(
    targets: Sequence[str],
    *,
    workspace_root: PurePosixPath | None,
    cwd: str = ".",
) -> bool:
    """Return True iff `targets` is non-empty and every explicit target resolves inside `workspace_root`."""
    if not targets or workspace_root is None:
        return False
    for raw in targets:
        cleaned = (raw or "").strip().split("::", 1)[0].replace("\\", "/")
        if not cleaned:
            return False
        resolved = posixpath.normpath(posixpath.join(str(workspace_root), cwd, cleaned))
        if not resolved.startswith("/"):
            return False
        cand = PurePosixPath(resolved)
        if not cand.is_relative_to(workspace_root):
            return False
    return True


_SYSTEM_READONLY_PREFIXES = (
    PurePosixPath("/usr"),
    PurePosixPath("/lib"),
    PurePosixPath("/lib64"),
    PurePosixPath("/etc"),
    PurePosixPath("/bin"),
    PurePosixPath("/sbin"),
)


def runtime_prefixes_from_unit(unit: object | None) -> tuple[PurePosixPath, ...]:
    """Derive objective installation prefixes from an execution unit's `exec_path` and `exec_realpath`."""
    if unit is None:
        return ()
    prefixes: list[PurePosixPath] = []
    seen: set[str] = set()
    for raw in (getattr(unit, "exec_path", None), getattr(unit, "exec_realpath", None)):
        if not raw or not isinstance(raw, str):
            continue
        norm = posixpath.normpath(raw)
        if not norm.startswith("/"):
            continue
        p = PurePosixPath(norm)
        parent = p.parent
        if parent.name in ("bin", "Scripts", "libexec") and str(parent.parent) != "/":
            pref = parent.parent
            key = str(pref)
            if key not in seen:
                seen.add(key)
                prefixes.append(pref)
    return tuple(prefixes)


def is_standard_system_or_runtime_path(
    raw_path: str,
    *,
    runtime_prefixes: Sequence[PurePosixPath] = (),
    pkg_dir_names: AbstractSet[str] = frozenset(),
    pkg_part_pairs: Sequence[tuple[str, str]] = (),
) -> bool:
    """Return True iff `raw_path` belongs to standard OS/runtime/package-cache directories."""
    norm = posixpath.normpath(raw_path)
    if not norm.startswith("/"):
        return False
    p = PurePosixPath(norm)
    for pref in runtime_prefixes:
        if p == pref or p.is_relative_to(pref):
            return True
    for sys_pref in _SYSTEM_READONLY_PREFIXES:
        if p == sys_pref or p.is_relative_to(sys_pref):
            return True
    parts = p.parts
    if pkg_dir_names and any(part in pkg_dir_names for part in parts):
        return True
    if pkg_part_pairs and len(parts) >= 2:
        for i in range(len(parts) - 1):
            if (parts[i], parts[i + 1]) in pkg_part_pairs:
                return True
    return False


def normalize_case_file_path(
    raw_path: str | None,
    *,
    cwd: str = ".",
    workspace_root: PurePosixPath | None = None,
) -> str | None:
    """Normalize a framework-reported test file path to workspace-relative POSIX form.

    Rejects foreign absolute paths and foreign absolute `cwd` values outside `workspace_root`.
    """
    if not raw_path:
        return None
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("<"):
        return None
    # Strip trailing :line references if present (e.g. `tests/test_a.py:12`).
    if ":" in cleaned and not cleaned.startswith("/"):
        head, _, tail = cleaned.rpartition(":")
        if tail.isdigit() and head:
            cleaned = head

    try:
        if cleaned.startswith("/"):
            if workspace_root is None:
                return None
            cand = PurePosixPath(posixpath.normpath(cleaned))
            if cand == workspace_root or not cand.is_relative_to(workspace_root):
                return None
            return normalize_relpath(cand.relative_to(workspace_root).as_posix())

        if cwd.startswith("/"):
            if workspace_root is None:
                return None
            cwd_norm = PurePosixPath(posixpath.normpath(cwd))
            if cwd_norm == workspace_root:
                norm_cwd = ""
            elif cwd_norm.is_relative_to(workspace_root):
                norm_cwd = cwd_norm.relative_to(workspace_root).as_posix()
            else:
                return None
        else:
            norm_cwd = "" if cwd in ("", ".") else cwd.strip("/")

        joined = posixpath.normpath(posixpath.join(norm_cwd, cleaned)) if norm_cwd else posixpath.normpath(cleaned)
        return normalize_relpath(joined)
    except ValueError:
        return None


def _pick_file_path_and_resolution(
    primary: TestCaseOutcome,
    secondary: TestCaseOutcome,
) -> tuple[str | None, str | None]:
    if primary.file_path:
        return primary.file_path, primary.definition_resolution
    if secondary.file_path:
        return secondary.file_path, secondary.definition_resolution
    return None, primary.definition_resolution or secondary.definition_resolution


def fold_test_cases(cases: Iterable[TestCaseOutcome]) -> tuple[TestCaseOutcome, ...]:
    """Deduplicate per-case records by `nodeid`, keeping the highest-severity status and best message."""
    order: list[str] = []
    best: dict[str, tuple[int, TestCaseOutcome]] = {}
    for case in cases:
        rank = _STATUS_RANK.get(case.status, 0)
        existing = best.get(case.nodeid)
        if existing is None:
            order.append(case.nodeid)
            best[case.nodeid] = (rank, case)
            continue
        prev_rank, prev_case = existing
        if rank > prev_rank:
            # Prefer higher-severity status while preserving duration/file_path/message if missing.
            fp, def_res = _pick_file_path_and_resolution(case, prev_case)
            merged = TestCaseOutcome(
                nodeid=case.nodeid,
                status=case.status,
                duration_ms=case.duration_ms if case.duration_ms is not None else prev_case.duration_ms,
                message_head=case.message_head or prev_case.message_head,
                file_path=fp,
                test_group=case.test_group or prev_case.test_group,
                test_ended_ns=case.test_ended_ns if case.test_ended_ns is not None else prev_case.test_ended_ns,
                framework=case.framework or prev_case.framework,
                file_complete=case.file_complete or prev_case.file_complete,
                scope=case.scope if case.scope != "case" else prev_case.scope,
                suite_key=case.suite_key or prev_case.suite_key,
                input_completeness=case.input_completeness or prev_case.input_completeness,
                definition_resolution=def_res,
                workspace_scope=case.workspace_scope or prev_case.workspace_scope,
            )
            best[case.nodeid] = (rank, merged)
        elif rank == prev_rank:
            # Enrich missing fields (e.g. summary line added message_head after verbose line).
            fp, def_res = _pick_file_path_and_resolution(prev_case, case)
            merged = TestCaseOutcome(
                nodeid=prev_case.nodeid,
                status=prev_case.status,
                duration_ms=prev_case.duration_ms if prev_case.duration_ms is not None else case.duration_ms,
                message_head=prev_case.message_head or case.message_head,
                file_path=fp,
                test_group=prev_case.test_group or case.test_group,
                test_ended_ns=(
                    prev_case.test_ended_ns if prev_case.test_ended_ns is not None else case.test_ended_ns
                ),
                framework=prev_case.framework or case.framework,
                file_complete=prev_case.file_complete or case.file_complete,
                scope=prev_case.scope if prev_case.scope != "case" else case.scope,
                suite_key=prev_case.suite_key or case.suite_key,
                input_completeness=prev_case.input_completeness or case.input_completeness,
                definition_resolution=def_res,
                workspace_scope=prev_case.workspace_scope or case.workspace_scope,
            )
            best[case.nodeid] = (prev_rank, merged)
    return tuple(best[nid][1] for nid in order)


def parse_duration_ms(raw_num: str, unit: str) -> int | None:
    """Convert a numeric duration string and unit (`ms` or `s`) to integer milliseconds."""
    try:
        val = float(raw_num)
    except ValueError:
        return None
    if val < 0:
        return None
    u = unit.strip().lower()
    if u == "ms":
        return max(0, round(val))
    if u == "s":
        return max(0, round(val * 1000.0))
    return None


def make_case(
    nodeid: str,
    status: TestCaseStatus,
    *,
    duration_ms: int | None = None,
    message_head: str | None = None,
    file_path: str | None = None,
    file_complete: bool = False,
    scope: str = "case",
    suite_key: str | None = None,
    definition_resolution: str | None = None,
    workspace_scope: str | None = None,
) -> TestCaseOutcome:
    eff_res = definition_resolution
    if eff_res is None and file_path is None:
        eff_res = str(DefinitionResolution.UNKNOWN)
    return TestCaseOutcome(
        nodeid=nodeid.strip(),
        status=status,
        duration_ms=duration_ms,
        message_head=clean_message_head(message_head),
        file_path=file_path,
        file_complete=file_complete,
        scope=scope,
        suite_key=suite_key,
        definition_resolution=eff_res,
        workspace_scope=workspace_scope,
    )
