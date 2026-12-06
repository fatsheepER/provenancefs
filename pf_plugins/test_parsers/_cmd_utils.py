"""Shared command-line inspection, ANSI stripping, and test-case folding utilities."""

from __future__ import annotations

import posixpath
import re
import shlex
from collections.abc import Iterable, Sequence
from pathlib import PurePosixPath

from pf_core.contracts import normalize_relpath
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, clean_message_head

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_PYTHON_EXE_RE = re.compile(r"^(?:python|pypy)(?:\d+(?:\.\d+)*)?$")
_PYTHON_BOOL_FLAGS = frozenset({"B", "u", "I", "E", "s", "O", "S", "i", "q", "v", "b", "d", "P"})
_PYTHON_VAL_FLAGS = frozenset({"W", "X"})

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
        if not toks:
            return []
        # Strip leading FOO=bar assignments.
        while toks and _ENV_ASSIGN_RE.match(toks[0]):
            toks = toks[1:]
        if not toks:
            return []
        base = PurePosixPath(toks[0]).name

        # Unwrap `env [-u VAR] [K=V ...] cmd ...`
        if base == "env":
            i = 1
            while i < len(toks):
                if toks[i] in ("-u", "-C", "--chdir") and i + 1 < len(toks):
                    i += 2
                elif toks[i].startswith("-") or _ENV_ASSIGN_RE.match(toks[i]):
                    i += 1
                else:
                    break
            toks = toks[i:]
            continue

        # Unwrap `sh -c "..."`, `bash -lc "..."`, `dash -c "..."` (simple single-command strings).
        if base in ("sh", "bash", "dash", "zsh") and len(toks) >= 3 and toks[1] in ("-c", "-lc", "-ec"):
            inner = toks[2].strip()
            # For compound commands joined by && / ; / ||, keep the last non-empty segment if simple,
            # or split cleanly.
            if inner:
                try:
                    inner_toks = shlex.split(inner)
                except ValueError:
                    inner_toks = inner.split()
                # If command has `cd dir && exec ...` or `cd dir && pytest ...`, advance past leading `cd`.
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
                        # Prefer the last non-cd segment (typical for `cd sub && pytest ...`).
                        chosen = parts[-1]
                        toks = chosen
                        continue
                toks = inner_toks
                continue

        if base == "exec" and len(toks) > 1:
            toks = toks[1:]
            continue

        if base == "timeout" and len(toks) > 2:
            i = 1
            while i < len(toks) and toks[i].startswith("-"):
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


def normalize_case_file_path(raw_path: str | None, *, cwd: str = ".") -> str | None:
    """Normalize a framework-reported test file path to workspace-relative POSIX form."""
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
    norm_cwd = "" if cwd in ("", ".", "/") else cwd.strip("/")
    try:
        if cleaned.startswith("/"):
            return None
        joined = posixpath.normpath(posixpath.join(norm_cwd, cleaned)) if norm_cwd else posixpath.normpath(cleaned)
        return normalize_relpath(joined)
    except ValueError:
        return None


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
            merged = TestCaseOutcome(
                nodeid=case.nodeid,
                status=case.status,
                duration_ms=case.duration_ms if case.duration_ms is not None else prev_case.duration_ms,
                message_head=case.message_head or prev_case.message_head,
                file_path=case.file_path or prev_case.file_path,
            )
            best[case.nodeid] = (rank, merged)
        elif rank == prev_rank:
            # Enrich missing fields (e.g. summary line added message_head after verbose line).
            merged = TestCaseOutcome(
                nodeid=prev_case.nodeid,
                status=prev_case.status,
                duration_ms=prev_case.duration_ms if prev_case.duration_ms is not None else case.duration_ms,
                message_head=prev_case.message_head or case.message_head,
                file_path=prev_case.file_path or case.file_path,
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
) -> TestCaseOutcome:
    return TestCaseOutcome(
        nodeid=nodeid.strip(),
        status=status,
        duration_ms=duration_ms,
        message_head=clean_message_head(message_head),
        file_path=file_path,
    )
