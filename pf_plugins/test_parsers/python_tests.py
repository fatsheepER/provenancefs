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
import re
from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from pf_core.plugin_api import (
    BaseTestParserPlugin,
    TestCaseOutcome,
    TestCaseStatus,
    TestParseContext,
    TestParseResult,
    clean_message_head,
    normalize_test_status,
)

if TYPE_CHECKING:
    from pf_core.observer import ExecutionUnitSummary

from ._cmd_utils import (
    COMMON_INFO_ARGS,
    PYTEST_INFO_ARGS,
    fold_test_cases,
    is_python_interpreter,
    make_case,
    normalize_case_file_path,
    split_command_segments,
    strip_ansi,
    strip_python_flags,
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


def _parse_ctrf_cases(ctrf_payload: object, *, cwd: str) -> list[TestCaseOutcome]:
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
        fp = (
            normalize_case_file_path(str(raw_file), cwd=cwd)
            if isinstance(raw_file, str)
            else normalize_case_file_path(raw_name.split("::", 1)[0] if "::" in raw_name else None, cwd=cwd)
        )
        out.append(make_case(raw_name, status, duration_ms=duration_ms, message_head=msg_head, file_path=fp))
    return out


def _parse_extra_case_jsonl(payload: object, *, cwd: str) -> list[TestCaseOutcome]:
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
        fp = normalize_case_file_path(nodeid.split("::", 1)[0] if "::" in nodeid else None, cwd=cwd)
        out.append(
            make_case(
                nodeid,
                status,
                message_head=str(raw_msg) if raw_msg is not None else None,
                file_path=fp,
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
        return self._parse_body(ctx, file_complete=_is_pytest_run_file_complete(ctx, unit=unit))

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        if not self.matches(ctx):
            return None
        return self._parse_body(ctx, file_complete=_is_pytest_run_file_complete(ctx))

    def _parse_body(self, ctx: TestParseContext, *, file_complete: bool = False) -> TestParseResult | None:
        cases: list[TestCaseOutcome] = []

        # Optional structured sideband inputs (e.g., CTRF JSON or hook JSONL in ctx.extra).
        if ctx.extra:
            if "ctrf_json" in ctx.extra:
                cases.extend(_parse_ctrf_cases(ctx.extra["ctrf_json"], cwd=ctx.cwd))
            if "pytest_cases_jsonl" in ctx.extra:
                cases.extend(_parse_extra_case_jsonl(ctx.extra["pytest_cases_jsonl"], cwd=ctx.cwd))

        text = strip_ansi(ctx.combined_output)
        failure_msgs = _extract_pytest_failure_messages(text)
        summary_skipped_fallback: list[TestCaseOutcome] = []
        skipped_files_seen: set[str] = set()

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            m_verbose = _PYTEST_VERBOSE_LINE_RE.match(line)
            if m_verbose:
                nodeid = m_verbose.group("nodeid").strip()
                status = normalize_test_status(m_verbose.group("status"))
                reason = m_verbose.group("reason")
                msg = clean_message_head(reason) if reason else None
                if msg is None and status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR):
                    msg = _match_failure_msg(nodeid, failure_msgs)
                fp = normalize_case_file_path(nodeid.split("::", 1)[0], cwd=ctx.cwd)
                if status == TestCaseStatus.SKIP and fp:
                    skipped_files_seen.add(fp)
                cases.append(
                    make_case(
                        nodeid,
                        status,
                        message_head=msg,
                        file_path=fp,
                        file_complete=bool(file_complete and fp),
                    )
                )
                continue

            m_summary = _PYTEST_SUMMARY_LINE_RE.match(line)
            if m_summary:
                nodeid = m_summary.group("nodeid").strip()
                status = normalize_test_status(m_summary.group("status"))
                msg = m_summary.group("msg")
                if not msg and status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR):
                    msg = _match_failure_msg(nodeid, failure_msgs)
                fp = normalize_case_file_path(nodeid.split("::", 1)[0], cwd=ctx.cwd)
                cases.append(
                    make_case(
                        nodeid,
                        status,
                        message_head=msg,
                        file_path=fp,
                        file_complete=bool(file_complete and fp),
                    )
                )
                continue

            m_skip = _PYTEST_SUMMARY_SKIPPED_RE.match(line)
            if m_skip:
                raw_nid = m_skip.group("nodeid").strip()
                # Skip summary format can be `tests/test_a.py:12` (aggregated by line) or `tests/test_a.py::test_x`.
                fp = normalize_case_file_path(raw_nid.split("::", 1)[0], cwd=ctx.cwd)
                outcome = make_case(
                    raw_nid,
                    TestCaseStatus.SKIP,
                    message_head=m_skip.group("msg"),
                    file_path=fp,
                    file_complete=bool(file_complete and fp),
                )
                if "::" in raw_nid:
                    if fp:
                        skipped_files_seen.add(fp)
                    cases.append(outcome)
                else:
                    summary_skipped_fallback.append(outcome)
                continue

            m_collect = _PYTEST_COLLECT_ERR_RE.match(line)
            if m_collect:
                target = m_collect.group("target").strip()
                msg = failure_msgs.get(f"ERROR collecting {target}") or _match_failure_msg(target, failure_msgs)
                fp = normalize_case_file_path(target, cwd=ctx.cwd)
                cases.append(
                    make_case(
                        target,
                        TestCaseStatus.ERROR,
                        message_head=msg,
                        file_path=fp,
                        file_complete=bool(file_complete and fp),
                    )
                )

        for outcome in summary_skipped_fallback:
            if outcome.file_path is None or outcome.file_path not in skipped_files_seen:
                cases.append(outcome)

        folded = fold_test_cases(cases)
        if not folded:
            return None
        return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=folded)


# ---------------------------------------------------------------------------
# UnittestParserPlugin
# ---------------------------------------------------------------------------

_UNITTEST_CASE_HDR_RE = re.compile(r"^(?P<method>[A-Za-z_]\w*)\s+\((?P<qual>[^)]+)\)")
_UNITTEST_STATUS_TAIL_RE = re.compile(
    r"\.\.\.\s+(?P<status>ok|FAIL|ERROR|expected failure|unexpected success|skipped(?:\s+'(?P<reason>[^']*)'|\s+\"(?P<reason2>[^\"]*)\")?)\s*$"
)
_UNITTEST_FAIL_BLOCK_RE = re.compile(r"^(?P<kind>FAIL|ERROR):\s+(?P<method>[A-Za-z_]\w*)\s+\((?P<qual>[^)]+)\)\s*$")


def _unittest_nodeid(qual: str, method: str) -> str:
    clean_qual = qual.strip()
    # Python 3.11+ prints `test_foo (pkg.test_mod.TestCls.test_foo)`; normalize to `pkg.test_mod.TestCls::test_foo`.
    if clean_qual.endswith(f".{method}"):
        owner = clean_qual[: -(len(method) + 1)]
        return f"{owner}::{method}" if owner else method
    return f"{clean_qual}::{method}"


def _unittest_file_path(qual: str, method: str, read_paths: Iterable[str]) -> str | None:
    clean_qual = qual.strip()
    if clean_qual.endswith(f".{method}"):
        clean_qual = clean_qual[: -(len(method) + 1)]
    parts = clean_qual.split(".")
    if len(parts) < 2:
        return None
    # Strip trailing class name; try progressively shorter prefixes against observed reads.
    mod_parts = parts[:-1]
    cand = "/".join(mod_parts) + ".py"
    read_set = set(read_paths)
    if cand in read_set:
        return cand
    for rp in read_set:
        if rp.endswith("/" + cand) or rp == cand:
            return rp
    return None


def _parse_unittest_failure_blocks(text: str) -> dict[str, tuple[TestCaseStatus, str | None]]:
    """Extract `FAIL:` / `ERROR:` blocks with their terminal exception line."""
    results: dict[str, tuple[TestCaseStatus, str | None]] = {}
    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        m = _UNITTEST_FAIL_BLOCK_RE.match(lines[i].strip())
        if not m:
            i += 1
            continue
        status = TestCaseStatus.FAIL if m.group("kind") == "FAIL" else TestCaseStatus.ERROR
        nid = _unittest_nodeid(m.group("qual"), m.group("method"))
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
        results[nid] = (status, msg)
    return results


class UnittestParserPlugin(BaseTestParserPlugin):
    """Test parser plugin for stdlib `python -m unittest`."""

    name = "unittest"

    def matches(self, ctx: TestParseContext) -> bool:
        for toks in split_command_segments(ctx.cmd):
            if not toks:
                continue
            exe_name = PurePosixPath(toks[0]).name.lower()
            if not is_python_interpreter(exe_name):
                continue
            stripped = strip_python_flags(toks[1:])
            if (
                len(stripped) >= 2
                and stripped[0] == "-m"
                and stripped[1] == "unittest"
                and not COMMON_INFO_ARGS.intersection(stripped[2:])
            ):
                return True
        return False

    def match_unit(self, unit: ExecutionUnitSummary) -> bool:
        if not unit.exec_path:
            return False
        exe_name = PurePosixPath(unit.exec_path).name.lower()
        if not is_python_interpreter(exe_name):
            return False
        args = list(unit.argv[1:]) if unit.argv else []
        stripped = strip_python_flags(args)
        return (
            len(stripped) >= 2
            and stripped[0] == "-m"
            and stripped[1] == "unittest"
            and not COMMON_INFO_ARGS.intersection(stripped[2:])
        )

    def resolve_read_paths(
        self,
        observed_paths: Iterable[str],
        known_paths: AbstractSet[str],
    ) -> dict[str, tuple[str, ...]]:
        return resolve_python_artifact_reads(observed_paths, known_paths)

    def parse_unit(self, unit: ExecutionUnitSummary, ctx: TestParseContext) -> TestParseResult | None:
        if not self.match_unit(unit):
            return None
        return self._parse_body(ctx, file_complete=_is_pytest_run_file_complete(ctx, unit=unit))

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        if not self.matches(ctx):
            return None
        return self._parse_body(ctx, file_complete=_is_pytest_run_file_complete(ctx))

    def _parse_body(self, ctx: TestParseContext, *, file_complete: bool = False) -> TestParseResult | None:
        text = strip_ansi(ctx.combined_output)
        failure_blocks = _parse_unittest_failure_blocks(text)
        cases: list[TestCaseOutcome] = []

        lines = text.splitlines()
        pending_hdr: tuple[str, str] | None = None  # (method, qual) for 2-line docstring output

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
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
                msg = failure_blocks[nid][1]
            fp = _unittest_file_path(qual, method, ctx.read_paths)
            cases.append(make_case(nid, status, message_head=msg, file_path=fp))

        # Include any non-verbose FAIL/ERROR blocks not seen in verbose output.
        for nid, (status, msg) in failure_blocks.items():
            cases.append(make_case(nid, status, message_head=msg))

        folded = fold_test_cases(cases)
        if not folded:
            return None
        return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=folded)
