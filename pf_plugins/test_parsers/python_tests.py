"""Pytest & unittest test-parser plugins with Python `.pyc` and Cython `.so` read-path resolution.

Completely benchmark-agnostic:
- Resolves `__pycache__/<name>.cpython-*.pyc` / `.pypy-*.pyc` / legacy `.pyc` reads back to
  `<dir>/<name>.py` whenever that source file exists in the workspace snapshot.
- Resolves compiled Cython extension `.so` reads (including `build/cp*/...` or `build/lib.*/...`
  staging layouts and PEP 3149 ABI tags) back to matching `.pyx` / `.pyx.tp` / `.pxd` / `.pxd.tp`
  workspace sources without any repository-name hardcoding.
- Parses pytest (`-v`, `-vv`, `-rA`, short test summary info, `ERROR collecting`, failure
  diagnostics, and optional out-of-band CTRF/JSONL payloads in `ctx.extra`) and stdlib `unittest`
  (verbose, Python 3.11+ qualified format, multi-line docstring format, and `FAIL:`/`ERROR:` blocks).
- Non-standard scripts (e.g. `python3 verify.py`, `python3 run_sim.py`, `./test_bin`) do NOT match
  and fall back silently to universal command-level lineage.
"""

from __future__ import annotations

import importlib.machinery
import json
import posixpath
import re
from collections.abc import Callable, Iterable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from pf_core.contracts import DefinitionResolution, WorkspaceScope
from pf_core.plugin_api import (
    BaseTestParserPlugin,
    TestCaseOutcome,
    TestCaseStatus,
    TestParseContext,
    TestParseResult,
    clean_message_head,
    normalize_test_status,
)
from pf_core.shell_syntax import ShellSegment

if TYPE_CHECKING:
    from pf_core.observer import ExecutionUnitSummary

from ._cmd_utils import (
    COMMON_INFO_ARGS,
    PYTEST_INFO_ARGS,
    fold_test_cases,
    is_foreign_workspace_scope,
    is_python_interpreter,
    is_standard_system_or_runtime_path,
    make_case,
    normalize_case_file_path,
    normalize_target_path,
    parse_workspace_root,
    resolve_unit_env,
    runtime_prefixes_from_unit,
    split_command_segments,
    strip_ansi,
    strip_python_flags,
    targets_are_foreign,
    targets_are_in_tree,
)

# ---------------------------------------------------------------------------
# Python bytecode (.pyc -> .py) and Cython extension (.so -> .pyx) resolution
# ---------------------------------------------------------------------------

_PYC_CACHE_RE = re.compile(
    r"^(.+)\.(?:cpython|pypy)-\d+(?:\.opt-\d+|-pytest-[\w.\-]+)?\.pyc$"
)
_ABI_SO_RE = re.compile(r"\.(?:cpython-\d+[^.]*|pypy\d+[^.]*|abi\d+)\.so$")
_BUILD_CP_RE = re.compile(r"^cp\d+$")
_BUILD_LIB_RE = re.compile(r"^lib\..+$")
_EXTENSION_SUFFIXES: tuple[str, ...] = tuple(
    sorted(set(importlib.machinery.EXTENSION_SUFFIXES) | {".so"}, key=len, reverse=True)
)


def _strip_so_suffix(relpath: str) -> str | None:
    if not relpath.endswith(".so"):
        return None
    m = _ABI_SO_RE.search(relpath)
    if m:
        return relpath[: m.start()]
    for suffix in _EXTENSION_SUFFIXES:
        if suffix.endswith(".so") and relpath.endswith(suffix):
            return relpath[: -len(suffix)]
    return relpath[:-3]


def resolve_python_artifact_reads(
    observed_paths: Iterable[str],
    known_paths: AbstractSet[str],
) -> dict[str, tuple[str, ...]]:
    """Map observed `.pyc` and Cython `.so` paths back to managed workspace source files."""
    if not known_paths:
        return {}
    resolved: dict[str, tuple[str, ...]] = {}
    for raw in observed_paths:
        norm = raw.lstrip("/")
        if not norm:
            continue
        p = PurePosixPath(norm)

        # 1. Python bytecode: __pycache__/mod.cpython-313.pyc -> mod.py (or legacy mod.pyc -> mod.py).
        if p.suffix == ".pyc":
            if p.parent.name == "__pycache__":
                m = _PYC_CACHE_RE.fullmatch(p.name)
                if m:
                    stem = m.group(1)
                    parent = p.parent.parent
                    cand = f"{parent.as_posix()}/{stem}.py" if str(parent) != "." else f"{stem}.py"
                    if cand in known_paths:
                        resolved[raw] = (cand,)
                        continue
            else:
                cand = p.with_suffix(".py").as_posix()
                if cand in known_paths:
                    resolved[raw] = (cand,)
                    continue

        # 2. Cython / native extension: pkg/_mod.cpython-313-x86_64-linux-gnu.so -> pkg/_mod.pyx[.tp]
        if p.suffix == ".so":
            candidate_rel = norm
            parts = p.parts
            if len(parts) >= 3 and parts[0] == "build" and (
                _BUILD_CP_RE.fullmatch(parts[1]) or _BUILD_LIB_RE.fullmatch(parts[1])
            ):
                candidate_rel = PurePosixPath(*parts[2:]).as_posix()

            stem = _strip_so_suffix(candidate_rel)
            if not stem:
                continue
            matches = tuple(
                cand
                for cand in (f"{stem}.pyx", f"{stem}.pyx.tp", f"{stem}.pxd", f"{stem}.pxd.tp")
                if cand in known_paths
            )
            if matches:
                resolved[raw] = matches

    return resolved


# ---------------------------------------------------------------------------
# PytestParserPlugin
# ---------------------------------------------------------------------------

_PYTEST_VERBOSE_LINE_RE = re.compile(
    r"^(?P<nodeid>\S+?::\S.*?)\s+"
    r"(?P<status>PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)\b"
    r"(?:\s+\((?P<reason>[^)]*)\))?"
    r"(?:\s+\[\s*\d+%\s*\])?\s*$"
)
_PYTEST_SUMMARY_LINE_RE = re.compile(
    r"^(?P<status>PASSED|FAILED|ERROR|XFAIL|XPASS)\s+"
    r"(?P<nodeid>\S+?::\S+?)"
    r"(?:\s+-\s+(?P<msg>.+))?\s*$"
)
_PYTEST_SUMMARY_SKIPPED_RE = re.compile(
    r"^SKIPPED\s+(?:\[\d+\]\s+)?(?P<nodeid>\S+?)(?::\s+(?P<msg>.+))?\s*$"
)
_PYTEST_COLLECT_ERR_RE = re.compile(r"^ERROR\s+collecting\s+(?P<target>\S+)\s*$")
_PYTEST_FAILURE_HDR_RE = re.compile(r"^_{3,}\s+(?P<title>.+?)\s+_{3,}$")
_PYTEST_PROGRESS_LINE_RE = re.compile(
    r"^(?P<file>\S+\.py)\s+(?P<dots>[.sFxEX]+)(?:\s+\[\s*\d+%\s*\])?\s*$"
)
_PYTEST_PROGRESS_CONT_RE = re.compile(r"^(?P<dots>[.sFxEX]+)(?:\s+\[\s*\d+%\s*\])?\s*$")
_PYTEST_SUMMARY_FOOTER_RE = re.compile(
    r"^(?:=+\s+)?(?P<body>.+?)\s+in\s+(?P<sec>\d+(?:\.\d+)?)s(?:\s*\([^)]*\))?(?:\s+=+)?\s*$"
)
_PYTEST_COUNT_TOKEN_RE = re.compile(
    r"\b(?P<num>\d+)\s+(?P<kind>passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b"
)


def _extract_pytest_failure_messages(text: str) -> dict[str, str]:
    """Map failure section header names (e.g. `test_foo` or `TestA.test_foo`) to compact E-line heads."""
    messages: dict[str, str] = {}
    current_title: str | None = None
    e_lines: list[str] = []

    def _flush() -> None:
        nonlocal current_title, e_lines
        if current_title and e_lines:
            # Prefer the headline exception/assertion line (e.g. `AssertionError: ...` or `ValueError: ...`)
            # over multiline diff tails like `+ 'b',`.
            chosen = next(
                (ln for ln in e_lines if re.match(r"^[A-Za-z_][\w.]*(?:Error|Exception|Warning|Exit)\b", ln)),
                None,
            )
            if chosen is None:
                chosen = next((ln for ln in e_lines if ln.startswith("assert ")), e_lines[0])
            msg = clean_message_head(chosen)
            if msg:
                messages[current_title] = msg
        current_title = None
        e_lines = []

    for line in text.splitlines():
        stripped = line.strip()
        m_hdr = _PYTEST_FAILURE_HDR_RE.match(stripped)
        if m_hdr:
            _flush()
            current_title = m_hdr.group("title").strip()
            continue
        if stripped.startswith("===") and stripped.endswith("==="):
            _flush()
            continue
        if current_title is not None and (line.startswith("E ") or line.startswith("E\t")):
            body = line[1:].strip()
            if body and any(ch.isalnum() for ch in body):
                e_lines.append(body)
    _flush()
    return messages


def _match_failure_msg(nodeid: str, failure_msgs: dict[str, str]) -> str | None:
    if not failure_msgs:
        return None
    tail = nodeid.split("::", 1)[-1] if "::" in nodeid else nodeid
    dotted = tail.replace("::", ".")
    for key in (nodeid, tail, dotted, tail.split("::")[-1]):
        if key in failure_msgs:
            return failure_msgs[key]
    return None


def _parse_ctrf_cases(
    ctrf_payload: object,
    *,
    cwd: str,
    workspace_root: PurePosixPath | None = None,
    is_foreign: bool = False,
) -> list[TestCaseOutcome]:
    if isinstance(ctrf_payload, (str, bytes)):
        try:
            ctrf_payload = json.loads(ctrf_payload)
        except ValueError:
            return []
    if not isinstance(ctrf_payload, dict):
        return []
    results = ctrf_payload.get("results")
    if not isinstance(results, dict):
        return []
    tests = results.get("tests")
    if not isinstance(tests, list):
        return []
    out: list[TestCaseOutcome] = []
    for item in tests:
        if not isinstance(item, dict):
            continue
        raw_name = item.get("name")
        raw_status = item.get("status")
        if not isinstance(raw_name, str) or not raw_name.strip() or not isinstance(raw_status, str):
            continue
        try:
            status = normalize_test_status(raw_status)
        except ValueError:
            continue
        dur = item.get("duration")
        duration_ms = max(0, round(float(dur))) if isinstance(dur, (int, float)) else None
        msg = item.get("message") or item.get("trace")
        msg_head = clean_message_head(str(msg).splitlines()[0]) if isinstance(msg, str) and msg.strip() else None
        raw_file = item.get("filePath")
        if is_foreign:
            fp = None
        elif isinstance(raw_file, str):
            fp = normalize_case_file_path(str(raw_file), cwd=cwd, workspace_root=workspace_root)
        else:
            fp = normalize_case_file_path(
                raw_name.split("::", 1)[0] if "::" in raw_name else None,
                cwd=cwd,
                workspace_root=workspace_root,
            )
        def_res = (
            str(DefinitionResolution.FRAMEWORK_DIRECT)
            if fp is not None
            else str(DefinitionResolution.UNKNOWN)
        )
        out.append(
            make_case(
                raw_name,
                status,
                duration_ms=duration_ms,
                message_head=msg_head,
                file_path=fp,
                definition_resolution=def_res,
            )
        )
    return out


def _parse_extra_case_jsonl(
    payload: object,
    *,
    cwd: str,
    workspace_root: PurePosixPath | None = None,
    is_foreign: bool = False,
) -> list[TestCaseOutcome]:
    items: list[dict[str, object]] = []
    if isinstance(payload, str):
        for line in payload.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    items.append(obj)
            except ValueError:
                continue
    elif isinstance(payload, list):
        items = [x for x in payload if isinstance(x, dict)]
    out: list[TestCaseOutcome] = []
    for item in items:
        nodeid = item.get("nodeid")
        raw_status = item.get("status", item.get("outcome"))
        if not isinstance(nodeid, str) or not nodeid.strip() or not isinstance(raw_status, str):
            continue
        try:
            status = normalize_test_status(raw_status)
        except ValueError:
            continue
        raw_msg = item.get("message_head")
        fp = (
            None
            if is_foreign
            else normalize_case_file_path(
                nodeid.split("::", 1)[0] if "::" in nodeid else None,
                cwd=cwd,
                workspace_root=workspace_root,
            )
        )
        def_res = (
            str(DefinitionResolution.FRAMEWORK_DIRECT)
            if fp is not None
            else str(DefinitionResolution.UNKNOWN)
        )
        out.append(
            make_case(
                nodeid,
                status,
                message_head=str(raw_msg) if raw_msg is not None else None,
                file_path=fp,
                definition_resolution=def_res,
            )
        )
    return out


_PYTEST_CASE_FILTER_FLAGS = frozenset(
    {
        "-k",
        "-m",
        "-x",
        "--exitfirst",
        "--lf",
        "--last-failed",
        "--ff",
        "--failed-first",
        "--sw",
        "--stepwise",
        "--stepwise-skip",
        "--maxfail",
    }
)
_PYTEST_CASE_FILTER_PREFIXES = ("--maxfail=",)


def _has_pytest_case_filter(args: Sequence[str]) -> bool:
    for tok in args:
        if tok in _PYTEST_CASE_FILTER_FLAGS or tok.startswith(_PYTEST_CASE_FILTER_PREFIXES):
            return True
        if tok.startswith(("-k", "-m")) and not tok.startswith("--"):
            return True
        if (
            tok.startswith("-")
            and not tok.startswith("--")
            and len(tok) > 2
            and tok[1] not in ("o", "p", "c", "r", "W", "n", "l", "b", "d", "k", "m")
            and "x" in tok[1:]
        ):
            return True
        if not tok.startswith("-") and "::" in tok:
            return True
    return False


def _extract_pytest_args_from_tokens(toks: Sequence[str]) -> list[str] | None:
    if not toks:
        return None
    exe_name = PurePosixPath(toks[0]).name.lower()
    args = list(toks[1:])
    if is_python_interpreter(exe_name):
        stripped = strip_python_flags(args)
        if len(stripped) >= 2 and stripped[0] == "-m" and stripped[1] == "pytest":
            return None if PYTEST_INFO_ARGS.intersection(stripped[2:]) else list(stripped[2:])
        if stripped and PurePosixPath(stripped[0]).name.lower() in ("pytest", "py.test"):
            return None if PYTEST_INFO_ARGS.intersection(stripped[1:]) else list(stripped[1:])
        return None
    if exe_name in ("pytest", "py.test"):
        return None if PYTEST_INFO_ARGS.intersection(args) else args
    return None


_PYTEST_VALUE_FLAGS = frozenset(
    {
        "-k",
        "-m",
        "-c",
        "-o",
        "-p",
        "-r",
        "-W",
        "-n",
        "--rootdir",
        "--basetemp",
        "--junitxml",
        "--junit-prefix",
        "--maxfail",
        "--tb",
        "--show-capture",
        "--color",
        "--durations",
        "--durations-min",
        "--log-level",
        "--log-format",
        "--log-date-format",
        "--log-cli-level",
        "--log-file",
        "--ignore",
        "--ignore-glob",
        "--deselect",
        "--confcutdir",
        "--import-mode",
        "--override-ini",
        "--pythonwarnings",
        "--cov",
        "--cov-report",
        "--cov-config",
        "--timeout",
        "--timeout-method",
        "--dist",
        "--tx",
    }
)


def _extract_pytest_cli_args(
    ctx: TestParseContext,
    *,
    unit: ExecutionUnitSummary | None = None,
) -> list[str] | None:
    if unit is not None:
        if not unit.exec_path:
            return None
        toks = [unit.exec_path, *(list(unit.argv[1:]) if unit.argv else [])]
        return _extract_pytest_args_from_tokens(toks)
    for toks in split_command_segments(ctx.cmd):
        pargs = _extract_pytest_args_from_tokens(toks)
        if pargs is not None:
            return pargs
    return None


def _extract_pytest_targets(args: Sequence[str] | None) -> list[str]:
    if args is None:
        return []
    targets: list[str] = []
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            targets.extend(args[i + 1 :])
            break
        if tok in _PYTEST_VALUE_FLAGS:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        targets.append(tok)
        i += 1
    return targets


def _pytest_suite_key(args: Sequence[str] | None, *, cwd: str) -> str | None:
    if args is None:
        return f"pytest:{normalize_target_path('.', cwd=cwd)}"
    targets = _extract_pytest_targets(args)
    if any("::" in t for t in targets):
        return None
    if not targets:
        return f"pytest:{normalize_target_path('.', cwd=cwd)}"
    norm_targets = sorted({normalize_target_path(t, cwd=cwd) for t in targets})
    return f"pytest:{norm_targets[0]}" if len(norm_targets) == 1 else "pytest:" + ",".join(norm_targets)


def _is_pytest_run_file_complete(
    ctx: TestParseContext,
    *,
    unit: ExecutionUnitSummary | None = None,
) -> bool:
    if unit is not None:
        if not unit.exec_path:
            return False
        toks = [unit.exec_path, *(list(unit.argv[1:]) if unit.argv else [])]
        pargs = _extract_pytest_args_from_tokens(toks)
        return pargs is not None and not _has_pytest_case_filter(pargs)
    for toks in split_command_segments(ctx.cmd):
        pargs = _extract_pytest_args_from_tokens(toks)
        if pargs is not None and _has_pytest_case_filter(pargs):
            return False
    return True


def _extract_pytest_summary_footer(text: str) -> tuple[dict[str, int], int | None] | None:
    for raw_line in reversed(text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        m = _PYTEST_SUMMARY_FOOTER_RE.match(line)
        if not m:
            continue
        counts: dict[str, int] = {}
        for cm in _PYTEST_COUNT_TOKEN_RE.finditer(m.group("body")):
            kind = cm.group("kind")
            counts[kind] = counts.get(kind, 0) + int(cm.group("num"))
        if counts:
            dur_ms = max(0, round(float(m.group("sec")) * 1000.0))
            return counts, dur_ms
    return None


_PY_EXTERNAL_CODE_SUFFIXES = (".py", ".pyc", ".pyo", ".pyi", ".so", ".pyd")
_PY_PKG_DIR_NAMES = frozenset({"site-packages", "dist-packages"})
_PY_ENV_KEYS = frozenset({"PYTHONPATH", "PYTHONHOME"})


def _foreign_pythonpath_entries(
    raw_pythonpath: str | None,
    *,
    cwd: str,
    ws_root: PurePosixPath | None,
) -> tuple[PurePosixPath, ...]:
    if not raw_pythonpath or ws_root is None:
        return ()
    base_cwd = (
        posixpath.normpath(cwd)
        if cwd.startswith("/")
        else posixpath.normpath(posixpath.join(str(ws_root), cwd))
    )
    foreign: list[PurePosixPath] = []
    for raw_entry in raw_pythonpath.split(":"):
        entry = raw_entry.strip()
        if not entry:
            continue
        resolved = posixpath.normpath(entry if entry.startswith("/") else posixpath.join(base_cwd, entry))
        if not resolved.startswith("/"):
            continue
        cand = PurePosixPath(resolved)
        if cand != ws_root and not cand.is_relative_to(ws_root):
            foreign.append(cand)
    return tuple(foreign)


def _installed_module(path: PurePosixPath) -> PurePosixPath | None:
    """Recover an import-relative module, preserving package and namespace components."""
    if path.suffix.lower() not in _PY_EXTERNAL_CODE_SUFFIXES:
        return None
    for i, part in enumerate(path.parts):
        if part in _PY_PKG_DIR_NAMES:
            rel = PurePosixPath(*path.parts[i + 1 :])
            break
    else:
        return None
    if rel.parent.name == "__pycache__":
        cache = _PYC_CACHE_RE.fullmatch(rel.name)
        if not cache:
            return None
        module = rel.parent.parent / cache.group(1)
    elif rel.suffix == ".so":
        module = PurePosixPath(_strip_so_suffix(str(rel)) or rel.stem)
    else:
        module = rel.with_suffix("")
    if module.name == "__init__":
        module = module.parent
    return module if module.parts and all(x.isidentifier() for x in module.parts) else None


def _has_local_module(
    module: PurePosixPath,
    roots: set[PurePosixPath],
    has_path: Callable[[str], bool],
) -> bool:
    # Query the managed snapshot, never the host's sys.path. A collision is
    # evidence of ambiguity, not proof of an import or a source dependency.
    for root in roots:
        base = str(root / module)
        if any(has_path(base + suffix) for suffix in (".py", "/__init__.py", ".pyx", ".so")):
            return True
    return False


def _detect_python_mixed_implementation(
    ctx: TestParseContext,
    *,
    unit: ExecutionUnitSummary | None,
    ws_root: PurePosixPath | None,
    match_segment_fn,
) -> tuple[bool, bool]:
    """Return `(has_external_impl_load, has_uncertain_python_env)` from OS reads and explicit env.

    Distinguishes normal external runtime/library dependencies (interpreter prefix, venv, stdlib,
    site-packages/dist-packages, system libraries, and files written by the test unit itself)
    from loaded external-tree implementation code (e.g. via `PYTHONPATH=../old/src` or `sys.path`).
    """
    if ws_root is None:
        return False, False
    env_map, uncertain_env = resolve_unit_env(ctx, _PY_ENV_KEYS, match_segment_fn)
    eff_cwd = unit.cwd if (unit is not None and unit.cwd) else ctx.cwd
    foreign_pp = _foreign_pythonpath_entries(
        env_map.get("PYTHONPATH"),
        cwd=eff_cwd,
        ws_root=ws_root,
    )

    if unit is not None and unit.subtree_external_read_paths is not None:
        rt_prefixes = runtime_prefixes_from_unit(unit)
        has_path = ctx.extra.get("workspace_has_path")
        roots = {PurePosixPath("."), PurePosixPath("src")}
        cwd_path = PurePosixPath(posixpath.normpath(posixpath.join(str(ws_root), eff_cwd)))
        if cwd_path.is_relative_to(ws_root):
            local = cwd_path.relative_to(ws_root)
            roots.update((local, local / "src"))
        for entry in env_map.get("PYTHONPATH", "").split(":"):
            entry_path = PurePosixPath(posixpath.normpath(posixpath.join(str(cwd_path), entry)))
            if entry_path.is_relative_to(ws_root):
                roots.add(entry_path.relative_to(ws_root))
        # A venv may itself live below the workspace. Its installed copy
        # remains distinct from the module in the project's import roots.
        for local_read in unit.subtree_read_paths or ():
            module = _installed_module(PurePosixPath(local_read))
            if module and (not callable(has_path) or _has_local_module(module, roots, has_path)):
                return True, False
        for raw_ext in unit.subtree_external_read_paths:
            norm_ext = posixpath.normpath(raw_ext)
            if not norm_ext.startswith("/"):
                continue
            ext_p = PurePosixPath(norm_ext)
            # 1. Any file read under an explicit out-of-tree PYTHONPATH entry proves external loading.
            if any(ext_p == fp or ext_p.is_relative_to(fp) for fp in foreign_pp):
                return True, False
            # 2. Any out-of-tree Python code/extension read outside OS/interpreter/site-packages
            #    proves mixed implementation even without explicit PYTHONPATH (e.g. sys.path.insert).
            lower = norm_ext.lower()
            if not lower.endswith(_PY_EXTERNAL_CODE_SUFFIXES):
                continue
            module = _installed_module(ext_p)
            if module and (not callable(has_path) or _has_local_module(module, roots, has_path)):
                return True, False
            if not is_standard_system_or_runtime_path(
                norm_ext,
                runtime_prefixes=rt_prefixes,
                pkg_dir_names=_PY_PKG_DIR_NAMES,
            ):
                return True, False
        return False, False

    # Missing external observations cannot attest an installed-vs-local
    # choice. Keep legacy output-only parsing available when there is no unit.
    if unit is not None and unit.subtree_read_paths is not None and unit.subtree_external_read_paths is None:
        return True, True
    if foreign_pp or uncertain_env:
        return True, uncertain_env
    return False, False


def _matches_pytest_segment(seg: ShellSegment, unit: ExecutionUnitSummary | None) -> bool:
    if not seg.cmd_name:
        return False
    toks = [seg.cmd_name, *seg.args]
    pargs = _extract_pytest_args_from_tokens(toks)
    if pargs is None:
        return False
    if unit is not None and unit.argv:
        u_toks = [unit.exec_path, *unit.argv[1:]] if unit.exec_path else list(unit.argv)
        u_pargs = _extract_pytest_args_from_tokens(u_toks)
        if u_pargs is not None and tuple(pargs) != tuple(u_pargs):
            return False
    return True


def _matches_unittest_segment(seg: ShellSegment, unit: ExecutionUnitSummary | None) -> bool:
    if not seg.cmd_name:
        return False
    toks = [seg.cmd_name, *seg.args]
    uargs = _extract_unittest_args_from_tokens(toks)
    if uargs is None:
        return False
    if unit is not None and unit.argv:
        u_toks = [unit.exec_path, *unit.argv[1:]] if unit.exec_path else list(unit.argv)
        unit_uargs = _extract_unittest_args_from_tokens(u_toks)
        if unit_uargs is not None and tuple(uargs) != tuple(unit_uargs):
            return False
    return True


class PytestParserPlugin(BaseTestParserPlugin):
    """Test parser plugin for `pytest` / `py.test` / `python -m pytest`."""

    name = "pytest"

    def matches(self, ctx: TestParseContext) -> bool:
        for toks in split_command_segments(ctx.cmd):
            if not toks:
                continue
            exe_name = PurePosixPath(toks[0]).name.lower()
            args = toks[1:]
            if is_python_interpreter(exe_name):
                stripped = strip_python_flags(args)
                if (
                    len(stripped) >= 2
                    and stripped[0] == "-m"
                    and stripped[1] == "pytest"
                    and not PYTEST_INFO_ARGS.intersection(stripped[2:])
                ):
                    return True
                if (
                    stripped
                    and PurePosixPath(stripped[0]).name.lower() in ("pytest", "py.test")
                    and not PYTEST_INFO_ARGS.intersection(stripped[1:])
                ):
                    return True
            elif exe_name in ("pytest", "py.test") and not PYTEST_INFO_ARGS.intersection(args):
                return True
        return False

    def match_unit(self, unit: ExecutionUnitSummary) -> bool:
        if not unit.exec_path:
            return False
        exe_name = PurePosixPath(unit.exec_path).name.lower()
        args = list(unit.argv[1:]) if unit.argv else []
        if is_python_interpreter(exe_name):
            stripped = strip_python_flags(args)
            if (
                len(stripped) >= 2
                and stripped[0] == "-m"
                and stripped[1] == "pytest"
                and not PYTEST_INFO_ARGS.intersection(stripped[2:])
            ):
                return True
            return bool(
                stripped
                and PurePosixPath(stripped[0]).name.lower() in ("pytest", "py.test")
                and not PYTEST_INFO_ARGS.intersection(stripped[1:])
            )
        return exe_name in ("pytest", "py.test") and not PYTEST_INFO_ARGS.intersection(args)

    def resolve_read_paths(
        self,
        observed_paths: Iterable[str],
        known_paths: AbstractSet[str],
    ) -> dict[str, tuple[str, ...]]:
        return resolve_python_artifact_reads(observed_paths, known_paths)

    def parse_unit(self, unit: ExecutionUnitSummary, ctx: TestParseContext) -> TestParseResult | None:
        if not self.match_unit(unit):
            return None
        pargs = _extract_pytest_cli_args(ctx, unit=unit)
        return self._parse_body(
            ctx,
            file_complete=_is_pytest_run_file_complete(ctx, unit=unit),
            suite_key=_pytest_suite_key(pargs, cwd=ctx.cwd),
            targets=_extract_pytest_targets(pargs),
            unit=unit,
        )

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        if not self.matches(ctx):
            return None
        pargs = _extract_pytest_cli_args(ctx)
        return self._parse_body(
            ctx,
            file_complete=_is_pytest_run_file_complete(ctx),
            suite_key=_pytest_suite_key(pargs, cwd=ctx.cwd),
            targets=_extract_pytest_targets(pargs),
        )

    def _parse_body(
        self,
        ctx: TestParseContext,
        *,
        file_complete: bool = False,
        suite_key: str | None = None,
        targets: Sequence[str] = (),
        unit: ExecutionUnitSummary | None = None,
    ) -> TestParseResult | None:
        ws_root = parse_workspace_root(ctx.extra)
        is_snapshot = ctx.extra.get("workspace_scope") == str(WorkspaceScope.SNAPSHOT_ISOLATED)
        external = {targets_are_foreign([target], workspace_root=ws_root, cwd=ctx.cwd) for target in targets}
        is_foreign = is_foreign_workspace_scope(ctx.extra) or external == {True}
        foreign_scope: str | None = str(WorkspaceScope.FOREIGN_TREE) if is_foreign else None
        explicit_in_tree = False
        if len(external) > 1:
            # A shared pytest root can rebase both trees to the same node ID.
            is_foreign = True
            foreign_scope = str(WorkspaceScope.UNKNOWN)
        if not is_snapshot and not is_foreign:
            mixed_impl, uncertain_env = _detect_python_mixed_implementation(
                ctx,
                unit=unit,
                ws_root=ws_root,
                match_segment_fn=lambda seg: _matches_pytest_segment(seg, unit),
            )
            if mixed_impl:
                is_foreign = True
                foreign_scope = str(WorkspaceScope.UNKNOWN)
            elif (
                ctx.extra.get("workspace_scope") == str(WorkspaceScope.UNKNOWN)
                and not uncertain_env
                and targets_are_in_tree(targets, workspace_root=ws_root, cwd=ctx.cwd)
                and bool(ctx.read_paths)
            ):
                # Launched from an external cwd with explicit in-tree targets and proven in-tree reads.
                explicit_in_tree = True
        cases: list[TestCaseOutcome] = []

        # Optional structured sideband inputs (e.g., CTRF JSON or hook JSONL in ctx.extra).
        if ctx.extra:
            if "ctrf_json" in ctx.extra:
                cases.extend(
                    _parse_ctrf_cases(
                        ctx.extra["ctrf_json"],
                        cwd=ctx.cwd,
                        workspace_root=ws_root,
                        is_foreign=is_foreign,
                    )
                )
            if "pytest_cases_jsonl" in ctx.extra:
                cases.extend(
                    _parse_extra_case_jsonl(
                        ctx.extra["pytest_cases_jsonl"],
                        cwd=ctx.cwd,
                        workspace_root=ws_root,
                        is_foreign=is_foreign,
                    )
                )

        text = strip_ansi(ctx.combined_output)
        failure_msgs = _extract_pytest_failure_messages(text)
        footer_info = _extract_pytest_summary_footer(text)
        deselected_count = footer_info[0].get("deselected", 0) if footer_info is not None else 0
        eff_complete = bool(file_complete and deselected_count == 0)

        def _norm_fp(raw_path: str | None) -> tuple[str | None, str]:
            if is_foreign:
                return None, str(DefinitionResolution.UNKNOWN)
            fp = normalize_case_file_path(raw_path, cwd=ctx.cwd, workspace_root=ws_root)
            return fp, (
                str(DefinitionResolution.FRAMEWORK_DIRECT)
                if fp is not None
                else str(DefinitionResolution.UNKNOWN)
            )

        summary_skipped_fallback: list[TestCaseOutcome] = []
        skipped_files_seen: set[str] = set()
        case_level_files: set[str] = {c.file_path for c in cases if c.file_path}
        progress_files: dict[str, list[str]] = {}
        progress_order: list[str] = []
        last_progress_file: str | None = None

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                last_progress_file = None
                continue

            m_verbose = _PYTEST_VERBOSE_LINE_RE.match(line)
            if m_verbose:
                last_progress_file = None
                nodeid = m_verbose.group("nodeid").strip()
                status = normalize_test_status(m_verbose.group("status"))
                reason = m_verbose.group("reason")
                msg = clean_message_head(reason) if reason else None
                if msg is None and status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR):
                    msg = _match_failure_msg(nodeid, failure_msgs)
                fp, def_res = _norm_fp(nodeid.split("::", 1)[0])
                if fp:
                    case_level_files.add(fp)
                if status == TestCaseStatus.SKIP and fp:
                    skipped_files_seen.add(fp)
                cases.append(
                    make_case(
                        nodeid,
                        status,
                        message_head=msg,
                        file_path=fp,
                        file_complete=bool(eff_complete and fp),
                        scope="case",
                        suite_key=suite_key,
                        definition_resolution=def_res,
                    )
                )
                continue

            m_summary = _PYTEST_SUMMARY_LINE_RE.match(line)
            if m_summary:
                last_progress_file = None
                nodeid = m_summary.group("nodeid").strip()
                status = normalize_test_status(m_summary.group("status"))
                msg = m_summary.group("msg")
                if not msg and status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR):
                    msg = _match_failure_msg(nodeid, failure_msgs)
                fp, def_res = _norm_fp(nodeid.split("::", 1)[0])
                if fp:
                    case_level_files.add(fp)
                cases.append(
                    make_case(
                        nodeid,
                        status,
                        message_head=msg,
                        file_path=fp,
                        file_complete=bool(eff_complete and fp),
                        scope="case",
                        suite_key=suite_key,
                        definition_resolution=def_res,
                    )
                )
                continue

            m_skip = _PYTEST_SUMMARY_SKIPPED_RE.match(line)
            if m_skip:
                last_progress_file = None
                raw_nid = m_skip.group("nodeid").strip()
                # Skip summary format can be `tests/test_a.py:12` (aggregated by line) or `tests/test_a.py::test_x`.
                fp, def_res = _norm_fp(raw_nid.split("::", 1)[0])
                outcome = make_case(
                    raw_nid,
                    TestCaseStatus.SKIP,
                    message_head=m_skip.group("msg"),
                    file_path=fp,
                    file_complete=bool(eff_complete and fp),
                    scope="case",
                    suite_key=suite_key,
                    definition_resolution=def_res,
                )
                if "::" in raw_nid:
                    if fp:
                        skipped_files_seen.add(fp)
                        case_level_files.add(fp)
                    cases.append(outcome)
                else:
                    summary_skipped_fallback.append(outcome)
                continue

            m_collect = _PYTEST_COLLECT_ERR_RE.match(line)
            if m_collect:
                last_progress_file = None
                target = m_collect.group("target").strip()
                msg = failure_msgs.get(f"ERROR collecting {target}") or _match_failure_msg(target, failure_msgs)
                fp, def_res = _norm_fp(target)
                if fp:
                    case_level_files.add(fp)
                cases.append(
                    make_case(
                        target,
                        TestCaseStatus.ERROR,
                        message_head=msg,
                        file_path=fp,
                        file_complete=False,
                        scope="file",
                        suite_key=suite_key,
                        definition_resolution=def_res,
                    )
                )
                continue

            m_prog = _PYTEST_PROGRESS_LINE_RE.match(line)
            if m_prog and "::" not in m_prog.group("file"):
                fp, _ = _norm_fp(m_prog.group("file"))
                if fp:
                    if fp not in progress_files:
                        progress_files[fp] = []
                        progress_order.append(fp)
                    progress_files[fp].append(m_prog.group("dots"))
                    last_progress_file = fp
                else:
                    last_progress_file = None
                continue

            if last_progress_file is not None:
                m_cont = _PYTEST_PROGRESS_CONT_RE.match(line)
                if m_cont:
                    progress_files[last_progress_file].append(m_cont.group("dots"))
                    continue
                last_progress_file = None

        for outcome in summary_skipped_fallback:
            if outcome.file_path is None or outcome.file_path not in skipped_files_seen:
                cases.append(outcome)

        # Emit file-level outcomes for default non-`-v` progress lines when all tests in that file passed/skipped.
        for fp in progress_order:
            if fp in case_level_files:
                continue
            dots = "".join(progress_files[fp])
            if not dots or any(ch not in (".", "s", "x") for ch in dots):
                continue
            st = TestCaseStatus.PASS if any(ch in (".", "x") for ch in dots) else TestCaseStatus.SKIP
            cases.append(
                make_case(
                    fp,
                    st,
                    file_path=fp,
                    file_complete=bool(eff_complete and fp),
                    scope="file",
                    suite_key=suite_key,
                    definition_resolution=str(DefinitionResolution.FRAMEWORK_DIRECT),
                )
            )

        # Quiet `-q` summary-only fallback (`N passed`, `N > 0`, unfiltered) -> `scope="suite"`.
        if not cases and footer_info is not None and eff_complete and ctx.exit_code in (None, 0):
            counts, dur_ms = footer_info
            passed = counts.get("passed", 0)
            failed = counts.get("failed", 0)
            errors = counts.get("error", 0) + counts.get("errors", 0)
            xpassed = counts.get("xpassed", 0)
            if passed > 0 and failed == 0 and errors == 0 and xpassed == 0:
                sk = suite_key or f"pytest:{normalize_target_path('.', cwd=ctx.cwd)}"
                cases.append(
                    make_case(
                        sk,
                        TestCaseStatus.PASS,
                        duration_ms=dur_ms,
                        file_path=None,
                        file_complete=True,
                        scope="suite",
                        suite_key=sk,
                        definition_resolution=str(DefinitionResolution.UNKNOWN),
                    )
                )

        folded = fold_test_cases(cases)
        if not folded:
            return None
        if foreign_scope is not None:
            folded = tuple(
                TestCaseOutcome(
                    nodeid=c.nodeid,
                    status=c.status,
                    duration_ms=c.duration_ms,
                    message_head=c.message_head,
                    file_path=None,
                    test_group=c.test_group,
                    test_ended_ns=c.test_ended_ns,
                    framework=c.framework,
                    file_complete=False,
                    scope=c.scope,
                    suite_key=c.suite_key,
                    input_completeness=c.input_completeness,
                    definition_resolution=str(DefinitionResolution.UNKNOWN),
                    workspace_scope=foreign_scope,
                )
                for c in folded
            )
        elif explicit_in_tree:
            folded = tuple(replace(c, workspace_scope=str(WorkspaceScope.IN_TREE)) for c in folded)
        return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=folded)


# ---------------------------------------------------------------------------
# UnittestParserPlugin
# ---------------------------------------------------------------------------

_UNITTEST_CASE_HDR_RE = re.compile(r"^(?P<method>[A-Za-z_]\w*)\s+\((?P<qual>[^)]+)\)")
_UNITTEST_STATUS_TAIL_RE = re.compile(
    r"\.\.\.\s+(?P<status>ok|FAIL|ERROR|expected failure|unexpected success|skipped(?:\s+'(?P<reason>[^']*)'|\s+\"(?P<reason2>[^\"]*)\")?)\s*$"
)
_UNITTEST_FAIL_BLOCK_RE = re.compile(r"^(?P<kind>FAIL|ERROR):\s+(?P<method>[A-Za-z_]\w*)\s+\((?P<qual>[^)]+)\)\s*$")
_UNITTEST_RAN_RE = re.compile(r"^Ran\s+(?P<count>\d+)\s+tests?\s+in\s+(?P<sec>\d+(?:\.\d+)?)s\s*$")
_UNITTEST_OK_RE = re.compile(r"^OK(?:\s+\([^)]*\))?\s*$")


@dataclass(frozen=True, slots=True)
class _UnittestInvocation:
    is_discover: bool
    file_complete: bool
    suite_key: str | None
    single_file_target: str | None
    single_file_direct: bool = False


def _extract_unittest_args_from_tokens(toks: Sequence[str]) -> list[str] | None:
    if not toks:
        return None
    exe_name = PurePosixPath(toks[0]).name.lower()
    if not is_python_interpreter(exe_name):
        return None
    stripped = strip_python_flags(toks[1:])
    if (
        len(stripped) >= 2
        and stripped[0] == "-m"
        and stripped[1] == "unittest"
        and not COMMON_INFO_ARGS.intersection(stripped[2:])
    ):
        return list(stripped[2:])
    return None


def _parse_unittest_invocation(
    ctx: TestParseContext,
    *,
    unit: ExecutionUnitSummary | None = None,
) -> _UnittestInvocation:
    uargs: list[str] | None = None
    if unit is not None:
        if unit.exec_path:
            toks = [unit.exec_path, *(list(unit.argv[1:]) if unit.argv else [])]
            uargs = _extract_unittest_args_from_tokens(toks)
    else:
        for toks in split_command_segments(ctx.cmd):
            uargs = _extract_unittest_args_from_tokens(toks)
            if uargs is not None:
                break

    if uargs is None:
        return _UnittestInvocation(
            is_discover=False,
            file_complete=False,
            suite_key=None,
            single_file_target=None,
        )

    has_filter = False
    is_discover = False
    start_dir = "."
    pattern = "test*.py"
    saw_s = False
    saw_p = False
    targets: list[str] = []

    i = 0
    n = len(uargs)
    while i < n:
        tok = uargs[i]
        if tok == "--":
            targets.extend(uargs[i + 1 :])
            break
        if tok == "discover" and not targets and not is_discover:
            is_discover = True
            i += 1
            continue
        if tok in ("-f", "--failfast"):
            has_filter = True
            i += 1
            continue
        if tok == "-k":
            has_filter = True
            i += 2 if i + 1 < n else 1
            continue
        if tok.startswith("-k") and not tok.startswith("--"):
            has_filter = True
            i += 1
            continue
        if tok in ("--durations",):
            i += 2 if i + 1 < n else 1
            continue
        if tok.startswith("--durations="):
            i += 1
            continue
        if tok in ("-s", "--start-directory"):
            if i + 1 < n:
                start_dir = uargs[i + 1]
                saw_s = True
                i += 2
            else:
                i += 1
            continue
        if tok.startswith("--start-directory="):
            start_dir = tok.split("=", 1)[1]
            saw_s = True
            i += 1
            continue
        if tok.startswith("-s") and len(tok) > 2 and not tok.startswith("--"):
            start_dir = tok[2:]
            saw_s = True
            i += 1
            continue
        if tok in ("-p", "--pattern"):
            if i + 1 < n:
                pattern = uargs[i + 1]
                saw_p = True
                i += 2
            else:
                i += 1
            continue
        if tok.startswith("--pattern="):
            pattern = tok.split("=", 1)[1]
            saw_p = True
            i += 1
            continue
        if tok.startswith("-p") and len(tok) > 2 and not tok.startswith("--"):
            pattern = tok[2:]
            saw_p = True
            i += 1
            continue
        if tok in ("-t", "--top-level-directory"):
            i += 2 if i + 1 < n else 1
            continue
        if tok.startswith("--top-level-directory=") or (
            tok.startswith("-t") and len(tok) > 2 and not tok.startswith("--")
        ):
            i += 1
            continue
        if tok.startswith("--"):
            i += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            body = tok[1:]
            if "f" in body:
                has_filter = True
            if "k" in body:
                has_filter = True
                if body.endswith("k"):
                    i += 2 if i + 1 < n else 1
                    continue
            i += 1
            continue
        targets.append(tok)
        i += 1

    # `python -m unittest` with no positional targets defaults to discovery from `.`.
    if is_discover or not targets:
        if is_discover and targets:
            if not saw_s and len(targets) >= 1:
                start_dir = targets[0]
            if not saw_p and len(targets) >= 2:
                pattern = targets[1]
        norm_start = normalize_target_path(start_dir, cwd=ctx.cwd)
        suite_key = (
            f"discover:{norm_start}"
            if pattern == "test*.py"
            else f"discover:{norm_start}|p={pattern}"
        )
        return _UnittestInvocation(
            is_discover=True,
            file_complete=not has_filter,
            suite_key=suite_key,
            single_file_target=None,
        )

    # Explicit targets: determine whether every target is a whole file/module or a class/method sub-target.
    ws_root = parse_workspace_root(ctx.extra)
    is_foreign = is_foreign_workspace_scope(ctx.extra)
    read_set = set(ctx.read_paths)
    resolved_files: list[tuple[str, bool]] = []  # (path, is_direct_cli_file)
    has_subtarget = False
    has_package_target = False

    for tgt in targets:
        if tgt.endswith(".py") or "/" in tgt:
            fp = None if is_foreign else normalize_case_file_path(tgt, cwd=ctx.cwd, workspace_root=ws_root)
            if fp:
                resolved_files.append((fp, True))
            else:
                has_subtarget = True
            continue
        # Dotted module/class/method specifier: resolve strictly against observed reads.
        mod_rel = tgt.replace(".", "/") + ".py"
        cwd_mod_rel = None if is_foreign else normalize_case_file_path(mod_rel, cwd=ctx.cwd, workspace_root=ws_root)
        pkg_rel = tgt.replace(".", "/") + "/__init__.py"
        cwd_pkg_rel = None if is_foreign else normalize_case_file_path(pkg_rel, cwd=ctx.cwd, workspace_root=ws_root)
        if cwd_mod_rel and cwd_mod_rel in read_set:
            resolved_files.append((cwd_mod_rel, False))
        elif not is_foreign and mod_rel in read_set:
            resolved_files.append((mod_rel, False))
        elif not is_foreign and ((cwd_pkg_rel and cwd_pkg_rel in read_set) or pkg_rel in read_set):
            has_package_target = True
        else:
            has_subtarget = True

    if has_subtarget:
        return _UnittestInvocation(
            is_discover=False,
            file_complete=False,
            suite_key=None,
            single_file_target=None,
        )

    unique_by_path: dict[str, bool] = {}
    for fp, is_direct in resolved_files:
        unique_by_path[fp] = unique_by_path.get(fp, False) or is_direct
    unique_files = sorted(unique_by_path)
    if not has_package_target and len(unique_files) == 1:
        single_fp = unique_files[0]
        return _UnittestInvocation(
            is_discover=False,
            file_complete=not has_filter,
            suite_key=f"unittest:{single_fp}",
            single_file_target=single_fp,
            single_file_direct=unique_by_path[single_fp],
        )

    norm_tgts = sorted(set(unique_files) | ({t for t in targets if not t.endswith(".py") and "/" not in t} if has_package_target else set()))
    suite_key = "unittest:" + ",".join(norm_tgts) if norm_tgts else None
    return _UnittestInvocation(
        is_discover=False,
        file_complete=not has_filter,
        suite_key=suite_key,
        single_file_target=None,
    )


def _unittest_nodeid(qual: str, method: str) -> str:
    clean_qual = qual.strip()
    # Python 3.11+ prints `test_foo (pkg.test_mod.TestCls.test_foo)`; normalize to `pkg.test_mod.TestCls::test_foo`.
    if clean_qual.endswith(f".{method}"):
        owner = clean_qual[: -(len(method) + 1)]
        return f"{owner}::{method}" if owner else method
    return f"{clean_qual}::{method}"


def _unittest_file_path(
    qual: str,
    method: str,
    read_paths: Iterable[str],
    *,
    cwd: str = ".",
    workspace_root: PurePosixPath | None = None,
    is_foreign: bool = False,
) -> tuple[str | None, str]:
    """Uniquely resolve a unittest qualified name against observed `read_paths`; never guess on ties."""
    if is_foreign:
        return None, str(DefinitionResolution.UNKNOWN)
    clean_qual = qual.strip()
    read_set = set(read_paths)

    def _match_module_parts(mod_parts: list[str]) -> tuple[str | None, bool]:
        """Return `(resolved_path_or_None, is_ambiguous)` for a module path prefix."""
        for suffix in (".py", "/__init__.py"):
            cand = "/".join(mod_parts) + suffix
            cwd_cand = normalize_case_file_path(cand, cwd=cwd, workspace_root=workspace_root)
            if cwd_cand and cwd_cand in read_set:
                return cwd_cand, False
            if cand in read_set:
                return cand, False
            matches = sorted(rp for rp in read_set if rp.endswith("/" + cand))
            if len(matches) == 1:
                return matches[0], False
            if len(matches) > 1:
                return None, True
        return None, False

    if "unittest.loader._FailedTest" in clean_qual:
        mod_parts = [p for p in method.strip().split(".") if p]
        for end in range(len(mod_parts), 0, -1):
            resolved, ambiguous = _match_module_parts(mod_parts[:end])
            if ambiguous:
                return None, str(DefinitionResolution.UNKNOWN)
            if resolved is not None:
                return resolved, str(DefinitionResolution.UNIQUE_BUILD_RESOLVED)
        return None, str(DefinitionResolution.UNKNOWN)
    if clean_qual.endswith(f".{method}"):
        clean_qual = clean_qual[: -(len(method) + 1)]
    parts = clean_qual.split(".")
    if len(parts) < 2:
        return None, str(DefinitionResolution.UNKNOWN)
    # Strip trailing class/nested-class names; try progressively shorter prefixes against observed reads.
    for end in range(len(parts) - 1, 0, -1):
        resolved, ambiguous = _match_module_parts(parts[:end])
        if ambiguous:
            return None, str(DefinitionResolution.UNKNOWN)
        if resolved is not None:
            return resolved, str(DefinitionResolution.UNIQUE_BUILD_RESOLVED)
    return None, str(DefinitionResolution.UNKNOWN)


def _parse_unittest_failure_blocks(text: str) -> dict[str, tuple[str, str, TestCaseStatus, str | None]]:
    """Extract `FAIL:` / `ERROR:` blocks with their `(qual, method, status, terminal_exception_line)`."""
    results: dict[str, tuple[str, str, TestCaseStatus, str | None]] = {}
    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        m = _UNITTEST_FAIL_BLOCK_RE.match(lines[i].strip())
        if not m:
            i += 1
            continue
        status = TestCaseStatus.FAIL if m.group("kind") == "FAIL" else TestCaseStatus.ERROR
        qual = m.group("qual")
        method = m.group("method")
        nid = _unittest_nodeid(qual, method)
        i += 1
        block_lines: list[str] = []
        while i < n:
            cur = lines[i]
            if cur.startswith("======") or cur.startswith("------"):
                if block_lines:
                    break
                i += 1
                continue
            if cur.strip().startswith("Ran ") and " test" in cur:
                break
            if cur.strip():
                block_lines.append(cur.strip())
            i += 1
        msg = clean_message_head(block_lines[-1]) if block_lines else None
        results[nid] = (qual, method, status, msg)
    return results


class UnittestParserPlugin(BaseTestParserPlugin):
    """Test parser plugin for stdlib `python -m unittest`."""

    name = "unittest"

    def matches(self, ctx: TestParseContext) -> bool:
        return any(_extract_unittest_args_from_tokens(toks) is not None for toks in split_command_segments(ctx.cmd))

    def match_unit(self, unit: ExecutionUnitSummary) -> bool:
        if not unit.exec_path:
            return False
        toks = [unit.exec_path, *(list(unit.argv[1:]) if unit.argv else [])]
        return _extract_unittest_args_from_tokens(toks) is not None

    def resolve_read_paths(
        self,
        observed_paths: Iterable[str],
        known_paths: AbstractSet[str],
    ) -> dict[str, tuple[str, ...]]:
        return resolve_python_artifact_reads(observed_paths, known_paths)

    def parse_unit(self, unit: ExecutionUnitSummary, ctx: TestParseContext) -> TestParseResult | None:
        if not self.match_unit(unit):
            return None
        inv = _parse_unittest_invocation(ctx, unit=unit)
        return self._parse_body(ctx, inv=inv, unit=unit)

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        if not self.matches(ctx):
            return None
        inv = _parse_unittest_invocation(ctx)
        return self._parse_body(ctx, inv=inv)

    def _parse_body(
        self,
        ctx: TestParseContext,
        *,
        inv: _UnittestInvocation,
        unit: ExecutionUnitSummary | None = None,
    ) -> TestParseResult | None:
        ws_root = parse_workspace_root(ctx.extra)
        is_snapshot = ctx.extra.get("workspace_scope") == str(WorkspaceScope.SNAPSHOT_ISOLATED)
        is_foreign = is_foreign_workspace_scope(ctx.extra)
        if not is_foreign and inv.suite_key:
            sk_target = inv.suite_key.split(":", 1)[1].split("|", 1)[0]
            if targets_are_foreign([sk_target], workspace_root=ws_root, cwd=ctx.cwd):
                is_foreign = True
        foreign_scope = str(WorkspaceScope.FOREIGN_TREE) if is_foreign else None
        explicit_in_tree = False
        if not is_snapshot and not is_foreign:
            mixed_impl, uncertain_env = _detect_python_mixed_implementation(
                ctx,
                unit=unit,
                ws_root=ws_root,
                match_segment_fn=lambda seg: _matches_unittest_segment(seg, unit),
            )
            if mixed_impl:
                is_foreign = True
                foreign_scope = str(WorkspaceScope.UNKNOWN)
            elif (
                ctx.extra.get("workspace_scope") == str(WorkspaceScope.UNKNOWN)
                and not uncertain_env
                and inv.single_file_target is not None
                and bool(ctx.read_paths)
            ):
                explicit_in_tree = True
        text = strip_ansi(ctx.combined_output)
        failure_blocks = _parse_unittest_failure_blocks(text)
        cases: list[TestCaseOutcome] = []

        def _resolve_case_fp(qual: str, method: str) -> tuple[str | None, str]:
            fp, def_res = _unittest_file_path(
                qual,
                method,
                ctx.read_paths,
                cwd=ctx.cwd,
                workspace_root=ws_root,
                is_foreign=is_foreign,
            )
            if fp is not None:
                return fp, def_res
            if not is_foreign and inv.single_file_target is not None:
                return inv.single_file_target, (
                    str(DefinitionResolution.FRAMEWORK_DIRECT)
                    if inv.single_file_direct
                    else str(DefinitionResolution.UNIQUE_BUILD_RESOLVED)
                )
            return None, str(DefinitionResolution.UNKNOWN)

        lines = text.splitlines()
        pending_hdr: tuple[str, str] | None = None  # (method, qual) for 2-line docstring output
        ran_count: int | None = None
        ran_dur_ms: int | None = None
        saw_ok = False

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                pending_hdr = None
                continue

            m_ran = _UNITTEST_RAN_RE.match(line)
            if m_ran:
                ran_count = int(m_ran.group("count"))
                ran_dur_ms = max(0, round(float(m_ran.group("sec")) * 1000.0))
                pending_hdr = None
                continue
            if _UNITTEST_OK_RE.match(line):
                saw_ok = True
                pending_hdr = None
                continue

            m_hdr = _UNITTEST_CASE_HDR_RE.match(line)
            m_tail = _UNITTEST_STATUS_TAIL_RE.search(line)
            if m_hdr and m_tail:
                method, qual = m_hdr.group("method"), m_hdr.group("qual")
                pending_hdr = None
            elif m_hdr and not line.endswith("...") and "..." not in line:
                pending_hdr = (m_hdr.group("method"), m_hdr.group("qual"))
                continue
            elif pending_hdr is not None and m_tail:
                method, qual = pending_hdr
                pending_hdr = None
            else:
                if line.startswith("======") or line.startswith("------"):
                    pending_hdr = None
                continue

            raw_status = m_tail.group("status").strip()
            reason = m_tail.group("reason") or m_tail.group("reason2")
            status = TestCaseStatus.SKIP if raw_status.startswith("skipped") else normalize_test_status(raw_status)
            nid = _unittest_nodeid(qual, method)
            msg = clean_message_head(reason) if reason else None
            if msg is None and nid in failure_blocks:
                msg = failure_blocks[nid][3]
            is_loader_err = "unittest.loader._FailedTest" in qual
            fp, def_res = _resolve_case_fp(qual, method)
            cases.append(
                make_case(
                    nid,
                    status,
                    message_head=msg,
                    file_path=fp,
                    file_complete=bool(inv.file_complete and not is_loader_err),
                    scope="case",
                    suite_key=inv.suite_key,
                    definition_resolution=def_res,
                )
            )

        # Include any non-verbose FAIL/ERROR blocks not seen in verbose output.
        for nid, (qual, method, status, msg) in failure_blocks.items():
            is_loader_err = "unittest.loader._FailedTest" in qual
            fp, def_res = _resolve_case_fp(qual, method)
            cases.append(
                make_case(
                    nid,
                    status,
                    message_head=msg,
                    file_path=fp,
                    file_complete=bool(inv.file_complete and not is_loader_err),
                    scope="case",
                    suite_key=inv.suite_key,
                    definition_resolution=def_res,
                )
            )

        # Non-`-v` passing summary (`Ran N tests in X.XXXs` + `OK`, `N > 0`, `exit_code == 0`).
        if not cases and ran_count is not None and ran_count > 0 and saw_ok and ctx.exit_code in (None, 0):
            if not is_foreign and inv.single_file_target is not None:
                cases.append(
                    make_case(
                        inv.single_file_target,
                        TestCaseStatus.PASS,
                        duration_ms=ran_dur_ms,
                        file_path=inv.single_file_target,
                        file_complete=inv.file_complete,
                        scope="file",
                        suite_key=inv.suite_key,
                        definition_resolution=(
                            str(DefinitionResolution.FRAMEWORK_DIRECT)
                            if inv.single_file_direct
                            else str(DefinitionResolution.UNIQUE_BUILD_RESOLVED)
                        ),
                    )
                )
            else:
                sk = inv.suite_key or f"discover:{normalize_target_path('.', cwd=ctx.cwd)}"
                cases.append(
                    make_case(
                        sk,
                        TestCaseStatus.PASS,
                        duration_ms=ran_dur_ms,
                        file_path=None,
                        file_complete=inv.file_complete,
                        scope="suite",
                        suite_key=sk,
                        definition_resolution=str(DefinitionResolution.UNKNOWN),
                    )
                )

        folded = fold_test_cases(cases)
        if not folded:
            return None
        if foreign_scope is not None:
            folded = tuple(
                TestCaseOutcome(
                    nodeid=c.nodeid,
                    status=c.status,
                    duration_ms=c.duration_ms,
                    message_head=c.message_head,
                    file_path=None,
                    test_group=c.test_group,
                    test_ended_ns=c.test_ended_ns,
                    framework=c.framework,
                    file_complete=False,
                    scope=c.scope,
                    suite_key=c.suite_key,
                    input_completeness=c.input_completeness,
                    definition_resolution=str(DefinitionResolution.UNKNOWN),
                    workspace_scope=foreign_scope,
                )
                for c in folded
            )
        elif explicit_in_tree:
            folded = tuple(replace(c, workspace_scope=str(WorkspaceScope.IN_TREE)) for c in folded)
        return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=folded)
