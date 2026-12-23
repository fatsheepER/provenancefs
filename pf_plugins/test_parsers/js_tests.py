"""Jest and Vitest test-parser plugins for JavaScript/TypeScript test suites."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from pf_core.contracts import DefinitionResolution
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
    fold_test_cases,
    is_foreign_workspace_scope,
    make_case,
    normalize_case_file_path,
    normalize_target_path,
    parse_duration_ms,
    parse_workspace_root,
    split_command_segments,
    strip_ansi,
)

_JS_INFO_ARGS = frozenset(
    {
        "--help",
        "-h",
        "--version",
        "-v",
        "-V",
        "--listTests",
        "--list-tests",
        "--collectTests",
        "--collect-tests",
        "--showConfig",
        "--show-config",
        "--clearCache",
        "--clear-cache",
        "--init",
    }
)

_JS_CASE_FILTER_FLAGS = frozenset(
    {
        "-t",
        "--testNamePattern",
        "--test-name-pattern",
        "-g",
        "--grep",
        "-b",
        "--bail",
    }
)
_JS_CASE_FILTER_PREFIXES = (
    "-t=",
    "--testNamePattern=",
    "--test-name-pattern=",
    "-g=",
    "--grep=",
    "-b=",
    "--bail=",
)
_JS_LINE_FILTER_RE = re.compile(r"\.[cm]?[jt]sx?:\d+(?::\d+)?$", re.IGNORECASE)


def _has_js_case_filter(args: Sequence[str]) -> bool:
    """Return True when runner args restrict execution to a subset of cases or bail early."""
    for tok in args:
        if tok in _JS_CASE_FILTER_FLAGS or tok.startswith(_JS_CASE_FILTER_PREFIXES):
            return True
        if _JS_LINE_FILTER_RE.search(tok):
            return True
    return False


def _extract_js_unit_args(unit: ExecutionUnitSummary, target_kind: str) -> list[str]:
    if not unit.exec_path:
        return []
    base = PurePosixPath(unit.exec_path).name.lower()
    args = list(unit.argv[1:]) if unit.argv else []
    if base == target_kind:
        return args
    if base in ("node", "nodejs"):
        script, rest = _extract_node_script_and_args(args)
        if script is not None and _classify_js_node_script(script) == target_kind:
            return rest
    return []


_JS_VALUE_FLAGS = frozenset(
    {
        "-c",
        "--config",
        "-t",
        "--testNamePattern",
        "--test-name-pattern",
        "-g",
        "--grep",
        "-b",
        "--bail",
        "-w",
        "--maxWorkers",
        "--reporter",
        "--reporters",
        "--outputFile",
        "--output-file",
        "--root",
        "--dir",
        "--env",
        "--environment",
        "--projects",
        "--testPathPattern",
        "--testPathIgnorePatterns",
        "--testMatch",
        "--setupFiles",
        "--coverageDirectory",
        "--coverageReporters",
        "--mode",
        "--pool",
    }
)


def _extract_js_cli_args(
    ctx: TestParseContext,
    target_kind: str,
    *,
    unit: ExecutionUnitSummary | None = None,
) -> list[str]:
    if unit is not None:
        return _extract_js_unit_args(unit, target_kind)
    for seg_toks in split_command_segments(ctx.cmd):
        kind, args = _extract_js_runner_invocation_from_tokens(seg_toks)
        if kind in (target_kind, "npm_test") and not _JS_INFO_ARGS.intersection(args):
            return args
    return []


def _js_suite_key(
    ctx: TestParseContext,
    target_kind: str,
    *,
    unit: ExecutionUnitSummary | None = None,
) -> str:
    args = _extract_js_cli_args(ctx, target_kind, unit=unit)
    targets: list[str] = []
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            i += 1
            continue
        if tok in _JS_VALUE_FLAGS:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        if target_kind == "vitest" and not targets and tok == "run":
            i += 1
            continue
        if _JS_LINE_FILTER_RE.search(tok):
            return f"{target_kind}:{normalize_target_path('.', cwd=ctx.cwd)}"
        targets.append(tok)
        i += 1
    if not targets:
        return f"{target_kind}:{normalize_target_path('.', cwd=ctx.cwd)}"
    norm_targets = sorted({normalize_target_path(t, cwd=ctx.cwd) for t in targets})
    return (
        f"{target_kind}:{norm_targets[0]}"
        if len(norm_targets) == 1
        else f"{target_kind}:" + ",".join(norm_targets)
    )


def _is_js_run_file_complete(
    ctx: TestParseContext,
    target_kind: str,
    *,
    unit: ExecutionUnitSummary | None = None,
) -> bool:
    if unit is not None:
        return not _has_js_case_filter(_extract_js_unit_args(unit, target_kind))
    for seg_toks in split_command_segments(ctx.cmd):
        kind, args = _extract_js_runner_invocation_from_tokens(seg_toks)
        if (
            kind in (target_kind, "npm_test")
            and not _JS_INFO_ARGS.intersection(args)
            and _has_js_case_filter(args)
        ):
            return False
    return True


_NODE_VALUE_FLAGS = frozenset(
    {
        "-r",
        "--require",
        "--import",
        "--loader",
        "--experimental-loader",
        "-C",
        "--conditions",
        "--env-file",
        "--env-file-if-exists",
        "--input-type",
        "--title",
        "--redirect-warnings",
        "--diagnostic-dir",
        "--heapsnapshot-signal",
    }
)

_PKG_MGR_TOP_VALUE_FLAGS = frozenset({"--prefix", "-C", "--dir", "--cwd", "-w", "--workspace"})
_PKG_MGR_SUB_VALUE_FLAGS = frozenset(
    {"-p", "--package", "--prefix", "-w", "--workspace", "-c", "--call", "--dir", "--cwd", "-C"}
)


def _extract_node_script_and_args(args: Sequence[str]) -> tuple[str | None, list[str]]:
    """Skip Node interpreter flags and return `(script_path, script_args)`."""
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if tok in ("-e", "--eval", "-p", "--print", "-c", "--check"):
            return None, []
        if tok == "--":
            i += 1
            break
        if tok in _NODE_VALUE_FLAGS:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        break
    if i >= n:
        return None, []
    return args[i], list(args[i + 1 :])


def _classify_js_node_script(script_path: str) -> str | None:
    """Return `'jest'` or `'vitest'` iff `script_path` is a real CLI entrypoint (not a worker)."""
    norm = script_path.replace("\\", "/").lower()
    if "/workers/" in norm or "/worker/" in norm or "processchild" in norm:
        return None
    script_base = PurePosixPath(norm).name
    if script_base in ("vitest", "vitest.mjs", "vitest.js", "vitest.cjs"):
        return "vitest"
    if "/vitest/" in norm and ("/bin/" in norm or script_base.startswith("cli.")):
        return "vitest"
    if script_base in ("jest", "jest.js", "jest.mjs", "jest.cjs"):
        return "jest"
    if ("/jest/" in norm or "/jest-cli/" in norm) and "/bin/" in norm:
        return "jest"
    return None


def _match_js_exec_unit(unit: ExecutionUnitSummary, target_kind: str) -> bool:
    """Match an OS-level terminal execution unit for `jest` or `vitest` (never launchers/workers)."""
    if not unit.exec_path:
        return False
    base = PurePosixPath(unit.exec_path).name.lower()
    args = list(unit.argv[1:]) if unit.argv else []

    if base == target_kind:
        return not _JS_INFO_ARGS.intersection(args)

    if base in ("node", "nodejs"):
        script, rest = _extract_node_script_and_args(args)
        if script is None:
            return False
        kind = _classify_js_node_script(script)
        if kind != target_kind:
            return False
        if _JS_INFO_ARGS.intersection(rest):
            return False
        return not (target_kind == "vitest" and rest and rest[0] == "list")

    return False


def _extract_js_runner_invocation_from_tokens(toks: Sequence[str]) -> tuple[str | None, list[str]]:
    """Return `(runner_kind, runner_args)` for a single unwrapped command segment."""
    if not toks:
        return None, []
    base = PurePosixPath(toks[0]).name.lower()
    args = list(toks[1:])

    if base in ("jest", "vitest"):
        return base, args

    if base in ("npx", "pnpx", "bunx"):
        i = 0
        while i < len(args) and args[i].startswith("-"):
            if args[i] == "--":
                i += 1
                break
            if args[i] in ("-p", "--package") and i + 1 < len(args):
                i += 2
            else:
                i += 1
        if i < len(args):
            target = PurePosixPath(args[i]).name.lower()
            if target in ("jest", "vitest"):
                return target, args[i + 1 :]
        return None, []

    if base in ("npm", "pnpm", "yarn", "bun"):
        if not args:
            return None, []
        k = 0
        while k < len(args) and args[k].startswith("-"):
            if args[k] in _PKG_MGR_TOP_VALUE_FLAGS and k + 1 < len(args):
                k += 2
            else:
                k += 1
        if k >= len(args):
            return None, []
        sub = args[k].lower()
        rest = args[k + 1 :]
        if sub in ("jest", "vitest"):
            return sub, rest
        if sub in ("test", "t", "tst"):
            return "npm_test", rest
        if sub in ("exec", "dlx", "run", "x") and rest:
            j = 0
            while j < len(rest) and rest[j].startswith("-"):
                tok = rest[j]
                if tok == "--":
                    j += 1
                    break
                if tok in _PKG_MGR_SUB_VALUE_FLAGS and j + 1 < len(rest):
                    j += 2
                else:
                    j += 1
            if j < len(rest):
                target = PurePosixPath(rest[j]).name.lower()
                if target in ("jest", "vitest"):
                    return target, rest[j + 1 :]
                if sub == "run" and target == "test":
                    return "npm_test", rest[j + 1 :]
        return None, []

    if base in ("node", "nodejs"):
        script, rest = _extract_node_script_and_args(args)
        if script is not None:
            kind = _classify_js_node_script(script)
            if kind is not None:
                return kind, rest

    return None, []


# ---------------------------------------------------------------------------
# JestParserPlugin
# ---------------------------------------------------------------------------

_JEST_FILE_HDR_RE = re.compile(
    r"^(?P<badge>PASS|FAIL)\s+(?P<file>\S+?)"
    r"(?:\s+\((?:(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>ms|s)|[^)]+)\))?\s*$"
)
_JEST_CASE_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]+)(?P<icon>✓|√|✕|×|✗|○|✎)\s+(?P<title>.+?)(?:\s+\((?P<num>\d+(?:\.\d+)?)\s*(?P<unit>ms|s)\))?\s*$"
)
_JEST_FAIL_DETAIL_HDR_RE = re.compile(r"^\s*●\s+(?P<title>.+?)\s*$")
_JEST_SUITE_ERR_RE = re.compile(r"Test suite failed to run", re.IGNORECASE)
_JEST_TESTS_SUMMARY_RE = re.compile(r"^Tests:\s+(?P<body>.+)$")
_JS_SUMMARY_COUNT_RE = re.compile(r"\b(?P<num>\d+)\s+(?P<kind>passed|failed|skipped|todo|total)\b")


def _parse_jest_json(
    text: str,
    *,
    cwd: str,
    file_complete: bool = False,
    suite_key: str | None = None,
    workspace_root: PurePosixPath | None = None,
    is_foreign: bool = False,
) -> list[TestCaseOutcome]:
    stripped = text.strip()
    if not stripped.startswith("{"):
        return []
    try:
        data = json.loads(stripped)
    except ValueError:
        return []
    if not isinstance(data, dict) or not isinstance(data.get("testResults"), list):
        return []
    out: list[TestCaseOutcome] = []
    for file_res in data["testResults"]:
        if not isinstance(file_res, dict):
            continue
        raw_path = str(file_res.get("name") or file_res.get("testFilePath") or "")
        norm_fp = (
            None
            if is_foreign
            else normalize_case_file_path(raw_path, cwd=cwd, workspace_root=workspace_root)
        )
        fp_label = norm_fp or raw_path or "<unknown>"
        def_res = (
            str(DefinitionResolution.FRAMEWORK_DIRECT)
            if norm_fp is not None
            else str(DefinitionResolution.UNKNOWN)
        )
        assertions = file_res.get("assertionResults") or file_res.get("testResults") or []
        if isinstance(assertions, list) and assertions:
            for item in assertions:
                if not isinstance(item, dict):
                    continue
                raw_st = str(item.get("status") or "")
                try:
                    status = normalize_test_status(raw_st)
                except ValueError:
                    continue
                ancestors = [str(a) for a in (item.get("ancestorTitles") or []) if a]
                title = str(item.get("title") or "")
                parts = [*ancestors, title] if title else ancestors
                name = " > ".join(parts) if parts else str(item.get("fullName") or "<unnamed>")
                dur = item.get("duration")
                duration_ms = max(0, round(float(dur))) if isinstance(dur, (int, float)) else None
                failures = item.get("failureMessages") or []
                msg = None
                if status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR) and failures:
                    first = strip_ansi(str(failures[0]))
                    first_line = next((ln.strip() for ln in first.splitlines() if ln.strip()), "")
                    msg = clean_message_head(first_line)
                out.append(
                    make_case(
                        f"{fp_label}::{name}",
                        status,
                        duration_ms=duration_ms,
                        message_head=msg,
                        file_path=norm_fp,
                        file_complete=bool(file_complete and norm_fp),
                        scope="case",
                        suite_key=suite_key,
                        definition_resolution=def_res,
                    )
                )
        elif str(file_res.get("status") or "").lower() == "failed" or file_res.get("message"):
            raw_msg = strip_ansi(str(file_res.get("message") or "Test suite failed to run"))
            first_line = next((ln.strip() for ln in raw_msg.splitlines() if ln.strip()), raw_msg)
            out.append(
                make_case(
                    fp_label,
                    TestCaseStatus.ERROR,
                    message_head=first_line,
                    file_path=norm_fp,
                    file_complete=False,
                    scope="file",
                    suite_key=suite_key,
                    definition_resolution=def_res,
                )
            )
    return out


def _extract_jest_failure_details(lines: list[str]) -> dict[str, str]:
    details: dict[str, str] = {}
    current_title: str | None = None
    for line in lines:
        m = _JEST_FAIL_DETAIL_HDR_RE.match(line)
        if m:
            raw_title = m.group("title").strip()
            current_title = " > ".join(part.strip() for part in raw_title.split("›") if part.strip())
            continue
        if current_title is not None:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(("PASS ", "FAIL ", "Test Suites:", "Tests:")):
                current_title = None
                continue
            if stripped.startswith("at "):
                continue
            details.setdefault(current_title, clean_message_head(stripped) or stripped)
            current_title = None
    return details


class JestParserPlugin(BaseTestParserPlugin):
    """Test parser plugin for Jest (`jest`, `npx jest`, `node .../jest`, `npm test` with Jest output)."""

    name = "jest"

    def matches(self, ctx: TestParseContext) -> bool:
        saw_npm_test = False
        for seg_toks in split_command_segments(ctx.cmd):
            kind, args = _extract_js_runner_invocation_from_tokens(seg_toks)
            if kind == "jest" and not _JS_INFO_ARGS.intersection(args):
                return True
            if kind == "npm_test" and not _JS_INFO_ARGS.intersection(args):
                saw_npm_test = True
        if saw_npm_test:
            text = strip_ansi(ctx.combined_output)
            return ("Test Suites:" in text and "Tests:" in text) or (
                '"numTotalTestSuites"' in text and '"testResults"' in text
            )
        return False

    def match_unit(self, unit: ExecutionUnitSummary) -> bool:
        return _match_js_exec_unit(unit, "jest")

    def parse_unit(self, unit: ExecutionUnitSummary, ctx: TestParseContext) -> TestParseResult | None:
        if not self.match_unit(unit):
            return None
        return self._parse_body(
            ctx,
            file_complete=_is_js_run_file_complete(ctx, self.name, unit=unit),
            suite_key=_js_suite_key(ctx, self.name, unit=unit),
        )

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        if not self.matches(ctx):
            return None
        return self._parse_body(
            ctx,
            file_complete=_is_js_run_file_complete(ctx, self.name),
            suite_key=_js_suite_key(ctx, self.name),
        )

    def _parse_body(
        self,
        ctx: TestParseContext,
        *,
        file_complete: bool = False,
        suite_key: str | None = None,
    ) -> TestParseResult | None:
        ws_root = parse_workspace_root(ctx.extra)
        is_foreign = is_foreign_workspace_scope(ctx.extra)
        eff_suite_key = suite_key or f"{self.name}:{normalize_target_path('.', cwd=ctx.cwd)}"
        text = strip_ansi(ctx.combined_output)
        json_cases = _parse_jest_json(
            text,
            cwd=ctx.cwd,
            file_complete=file_complete,
            suite_key=eff_suite_key,
            workspace_root=ws_root,
            is_foreign=is_foreign,
        )
        if json_cases:
            return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=fold_test_cases(json_cases))

        def _norm_fp(raw_path: str | None) -> tuple[str | None, str]:
            if is_foreign:
                return None, str(DefinitionResolution.UNKNOWN)
            fp = normalize_case_file_path(raw_path, cwd=ctx.cwd, workspace_root=ws_root)
            return fp, (
                str(DefinitionResolution.FRAMEWORK_DIRECT)
                if fp is not None
                else str(DefinitionResolution.UNKNOWN)
            )

        lines = text.splitlines()
        failure_details = _extract_jest_failure_details(lines)
        cases: list[TestCaseOutcome] = []

        current_file: str | None = None
        current_file_failed = False
        current_file_dur_ms: int | None = None
        current_file_cases = 0
        suite_stack: list[tuple[int, str]] = []
        suite_error_msg: str | None = None

        def _flush_current_file() -> None:
            nonlocal suite_error_msg
            if current_file and current_file_cases == 0:
                fp, def_res = _norm_fp(current_file)
                if current_file_failed:
                    cases.append(
                        make_case(
                            fp or current_file,
                            TestCaseStatus.ERROR,
                            message_head=suite_error_msg or "Test suite failed to run",
                            file_path=fp,
                            file_complete=False,
                            scope="file",
                            suite_key=eff_suite_key,
                            definition_resolution=def_res,
                        )
                    )
                else:
                    cases.append(
                        make_case(
                            fp or current_file,
                            TestCaseStatus.PASS,
                            duration_ms=current_file_dur_ms,
                            file_path=fp,
                            file_complete=bool(file_complete and fp),
                            scope="file",
                            suite_key=eff_suite_key,
                            definition_resolution=def_res,
                        )
                    )
            suite_error_msg = None

        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped.startswith(("Test Suites:", "Tests:", "Snapshots:", "Time:", "Ran all test suites")):
                _flush_current_file()
                current_file = None
                current_file_dur_ms = None
                suite_stack.clear()
                continue

            m_file = _JEST_FILE_HDR_RE.match(stripped)
            if m_file:
                _flush_current_file()
                current_file = m_file.group("file").strip()
                current_file_failed = m_file.group("badge") == "FAIL"
                current_file_dur_ms = (
                    parse_duration_ms(m_file.group("num"), m_file.group("unit"))
                    if m_file.group("num") and m_file.group("unit")
                    else None
                )
                current_file_cases = 0
                suite_stack.clear()
                continue

            if current_file is None:
                continue

            if _JEST_SUITE_ERR_RE.search(stripped):
                suite_error_msg = stripped
                continue

            if stripped.startswith("●"):
                # Entered failure details section for this file; stop parsing suite tree.
                continue

            m_case = _JEST_CASE_LINE_RE.match(raw_line)
            if m_case:
                indent = len(m_case.group("indent").expandtabs(2))
                while suite_stack and indent <= suite_stack[-1][0]:
                    suite_stack.pop()
                icon = m_case.group("icon")
                title = m_case.group("title").strip()
                if title.lower().startswith("skipped "):
                    title = title[8:].strip()
                elif title.lower().startswith("todo "):
                    title = title[5:].strip()
                status = (
                    TestCaseStatus.PASS
                    if icon in ("✓", "√")
                    else TestCaseStatus.FAIL
                    if icon in ("✕", "×", "✗")
                    else TestCaseStatus.SKIP
                )
                dur_ms = (
                    parse_duration_ms(m_case.group("num"), m_case.group("unit"))
                    if m_case.group("num") and m_case.group("unit")
                    else None
                )
                ancestors = [name for _, name in suite_stack]
                full_name = " > ".join([*ancestors, title])
                fp, def_res = _norm_fp(current_file)
                nodeid = f"{fp or current_file}::{full_name}"
                msg = failure_details.get(full_name) if status == TestCaseStatus.FAIL else None
                cases.append(
                    make_case(
                        nodeid,
                        status,
                        duration_ms=dur_ms,
                        message_head=msg,
                        file_path=fp,
                        file_complete=bool(file_complete and fp),
                        scope="case",
                        suite_key=eff_suite_key,
                        definition_resolution=def_res,
                    )
                )
                current_file_cases += 1
                continue

            # Track nested `describe(...)` headings indented under PASS/FAIL file header.
            if raw_line.startswith(("  ", "\t")) and not stripped.startswith(("at ", "expect(", "Expected:", "Received:", ">", "|")):
                indent = len(raw_line) - len(raw_line.lstrip(" \t"))
                if indent <= 16 and not any(ch in stripped for ch in ("{", "}", ";")):
                    while suite_stack and indent <= suite_stack[-1][0]:
                        suite_stack.pop()
                    suite_stack.append((indent, stripped))

        _flush_current_file()

        # Quiet summary fallback (`Tests: N passed, N total` with no per-file/per-case lines).
        if not cases and file_complete and ctx.exit_code in (None, 0):
            for raw_line in reversed(lines):
                m_sum = _JEST_TESTS_SUMMARY_RE.match(raw_line.strip())
                if not m_sum:
                    continue
                counts: dict[str, int] = {}
                for cm in _JS_SUMMARY_COUNT_RE.finditer(m_sum.group("body")):
                    counts[cm.group("kind")] = int(cm.group("num"))
                if counts.get("passed", 0) > 0 and counts.get("failed", 0) == 0:
                    cases.append(
                        make_case(
                            eff_suite_key,
                            TestCaseStatus.PASS,
                            file_path=None,
                            file_complete=True,
                            scope="suite",
                            suite_key=eff_suite_key,
                            definition_resolution=str(DefinitionResolution.UNKNOWN),
                        )
                    )
                break

        folded = fold_test_cases(cases)
        if not folded:
            return None
        return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=folded)


# ---------------------------------------------------------------------------
# VitestParserPlugin
# ---------------------------------------------------------------------------

_VITEST_INLINE_CASE_RE = re.compile(
    r"^\s*(?P<icon>✓|√|×|✕|✗|↓)\s+(?P<file>\S+\.(?:[cm]?[jt]sx?))\s+>\s+(?P<name>.+?)"
    r"(?:\s+\[skipped\])?(?:\s+(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>ms|s))?\s*$"
)
_VITEST_FILE_HDR_RE = re.compile(
    r"^\s*(?P<icon>✓|√|×|✕|✗|❯)\s+(?P<file>\S+\.(?:[cm]?[jt]sx?))\s+"
    r"(?:\(\d+\s*tests?[^)]*\)|\[\s*\S+\.(?:[cm]?[jt]sx?)\s*\])"
    r"(?:\s+(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>ms|s))?.*$"
)
_VITEST_FAIL_SUMMARY_CASE_RE = re.compile(
    r"^[ \t]+❯\s+(?P<file>\S+\.(?:[cm]?[jt]sx?))\s+>\s+(?P<name>.+?)\s*$"
)
_VITEST_TREE_CASE_RE = re.compile(
    r"^(?P<indent>[ \t]+)(?P<icon>✓|√|×|✕|✗|↓)\s+(?P<title>.+?)"
    r"(?:\s+\[skipped\])?(?:\s+(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>ms|s))?\s*$"
)
_VITEST_FAIL_LINE_RE = re.compile(
    r"^\s*FAIL\s+(?P<file>\S+\.(?:[cm]?[jt]sx?))\s+>\s+(?P<name>.+?)\s*$"
)
_VITEST_TESTS_SUMMARY_RE = re.compile(r"^\s*Tests\s+(?P<body>.+)$")


def _is_vitest_separator_line(stripped: str) -> bool:
    if stripped.startswith(("⎯", "Test Files", "Tests ", "Start at", "Duration")):
        return True
    return len(stripped) >= 3 and set(stripped) <= {"⎯", "-", "="}


class VitestParserPlugin(BaseTestParserPlugin):
    """Test parser plugin for Vitest (`vitest`, `npx vitest`, `pnpm vitest`)."""

    name = "vitest"

    def matches(self, ctx: TestParseContext) -> bool:
        saw_npm_test = False
        for seg_toks in split_command_segments(ctx.cmd):
            kind, args = _extract_js_runner_invocation_from_tokens(seg_toks)
            if kind == "vitest" and not _JS_INFO_ARGS.intersection(args):
                return True
            if kind == "npm_test" and not _JS_INFO_ARGS.intersection(args):
                saw_npm_test = True
        if saw_npm_test:
            text = strip_ansi(ctx.combined_output)
            return (
                "Test Files" in text
                and "Duration" in text
                and (any(ch in text for ch in ("✓", "√", "×", "✕", "❯")) or "FAIL " in text)
            )
        return False

    def match_unit(self, unit: ExecutionUnitSummary) -> bool:
        return _match_js_exec_unit(unit, "vitest")

    def parse_unit(self, unit: ExecutionUnitSummary, ctx: TestParseContext) -> TestParseResult | None:
        if not self.match_unit(unit):
            return None
        return self._parse_body(
            ctx,
            file_complete=_is_js_run_file_complete(ctx, self.name, unit=unit),
            suite_key=_js_suite_key(ctx, self.name, unit=unit),
        )

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        if not self.matches(ctx):
            return None
        return self._parse_body(
            ctx,
            file_complete=_is_js_run_file_complete(ctx, self.name),
            suite_key=_js_suite_key(ctx, self.name),
        )

    def _parse_body(
        self,
        ctx: TestParseContext,
        *,
        file_complete: bool = False,
        suite_key: str | None = None,
    ) -> TestParseResult | None:
        ws_root = parse_workspace_root(ctx.extra)
        is_foreign = is_foreign_workspace_scope(ctx.extra)
        eff_suite_key = suite_key or f"{self.name}:{normalize_target_path('.', cwd=ctx.cwd)}"
        text = strip_ansi(ctx.combined_output)
        # Vitest `--reporter=json` uses the same Jest-compatible JSON structure.
        json_cases = _parse_jest_json(
            text,
            cwd=ctx.cwd,
            file_complete=file_complete,
            suite_key=eff_suite_key,
            workspace_root=ws_root,
            is_foreign=is_foreign,
        )
        if json_cases:
            return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=fold_test_cases(json_cases))

        def _norm_fp(raw_path: str | None) -> tuple[str | None, str]:
            if is_foreign:
                return None, str(DefinitionResolution.UNKNOWN)
            fp = normalize_case_file_path(raw_path, cwd=ctx.cwd, workspace_root=ws_root)
            return fp, (
                str(DefinitionResolution.FRAMEWORK_DIRECT)
                if fp is not None
                else str(DefinitionResolution.UNKNOWN)
            )

        lines = text.splitlines()
        fail_msgs: dict[str, str | None] = {}
        active_fail_nid: str | None = None
        for raw_line in lines:
            m_f = _VITEST_FAIL_LINE_RE.match(raw_line)
            if m_f:
                fp_norm, _ = _norm_fp(m_f.group("file"))
                fp = fp_norm or m_f.group("file")
                name = " > ".join(p.strip() for p in m_f.group("name").split(">") if p.strip())
                active_fail_nid = f"{fp}::{name}"
                fail_msgs.setdefault(active_fail_nid, None)
                continue
            if active_fail_nid is not None:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                if _is_vitest_separator_line(stripped):
                    active_fail_nid = None
                    continue
                if stripped.startswith(("❯", "at ")):
                    continue
                msg = stripped.lstrip("→").strip()
                if msg:
                    if fail_msgs.get(active_fail_nid) is None:
                        fail_msgs[active_fail_nid] = clean_message_head(msg) or msg
                    active_fail_nid = None

        cases: list[TestCaseOutcome] = []
        case_level_files: set[str] = {nid.split("::", 1)[0] for nid in fail_msgs}
        # Track active file header: (icon, raw_file, dur_ms, child_count).
        current_file_hdr: list[object] | None = None
        last_fail_summary_idx: int | None = None

        def _flush_file_hdr() -> None:
            nonlocal current_file_hdr
            if current_file_hdr is None:
                return
            icon = str(current_file_hdr[0])
            raw_file = str(current_file_hdr[1])
            dur_ms = current_file_hdr[2] if isinstance(current_file_hdr[2], int) else None
            child_count = int(current_file_hdr[3])  # type: ignore[arg-type]
            current_file_hdr = None
            if child_count != 0:
                return
            fp, def_res = _norm_fp(raw_file)
            file_key = fp or raw_file
            if icon in ("✓", "√"):
                cases.append(
                    make_case(
                        file_key,
                        TestCaseStatus.PASS,
                        duration_ms=dur_ms,
                        file_path=fp,
                        file_complete=bool(file_complete and fp),
                        scope="file",
                        suite_key=eff_suite_key,
                        definition_resolution=def_res,
                    )
                )
            elif icon in ("×", "✕", "✗", "❯") and file_key not in case_level_files:
                cases.append(
                    make_case(
                        file_key,
                        TestCaseStatus.FAIL,
                        duration_ms=dur_ms,
                        file_path=fp,
                        file_complete=False,
                        scope="file",
                        suite_key=eff_suite_key,
                        definition_resolution=def_res,
                    )
                )

        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                last_fail_summary_idx = None
                continue
            if stripped.startswith(("Test Files", "Tests ", "Start at", "Duration", "⎯", "FAIL ")):
                _flush_file_hdr()
                last_fail_summary_idx = None
                continue

            if last_fail_summary_idx is not None and stripped.startswith("→"):
                prev_case = cases[last_fail_summary_idx]
                if prev_case.message_head is None:
                    arrow_msg = stripped.lstrip("→").strip()
                    if arrow_msg:
                        cases[last_fail_summary_idx] = make_case(
                            prev_case.nodeid,
                            prev_case.status,
                            duration_ms=prev_case.duration_ms,
                            message_head=arrow_msg,
                            file_path=prev_case.file_path,
                            file_complete=prev_case.file_complete,
                            scope=prev_case.scope,
                            suite_key=prev_case.suite_key,
                            definition_resolution=prev_case.definition_resolution,
                        )
                last_fail_summary_idx = None
                continue
            last_fail_summary_idx = None

            m_inline = _VITEST_INLINE_CASE_RE.match(raw_line)
            if m_inline:
                icon = m_inline.group("icon")
                raw_file = m_inline.group("file").strip()
                fp, def_res = _norm_fp(raw_file)
                file_key = fp or raw_file
                name = " > ".join(p.strip() for p in m_inline.group("name").split(">") if p.strip())
                status = (
                    TestCaseStatus.PASS
                    if icon in ("✓", "√")
                    else TestCaseStatus.FAIL
                    if icon in ("×", "✕", "✗")
                    else TestCaseStatus.SKIP
                )
                dur_ms = (
                    parse_duration_ms(m_inline.group("num"), m_inline.group("unit"))
                    if m_inline.group("num") and m_inline.group("unit")
                    else None
                )
                nid = f"{file_key}::{name}"
                msg = fail_msgs.get(nid) if status == TestCaseStatus.FAIL else None
                cases.append(
                    make_case(
                        nid,
                        status,
                        duration_ms=dur_ms,
                        message_head=msg,
                        file_path=fp,
                        file_complete=bool(file_complete and fp),
                        scope="case",
                        suite_key=eff_suite_key,
                        definition_resolution=def_res,
                    )
                )
                case_level_files.add(file_key)
                if current_file_hdr is not None:
                    hdr_raw = str(current_file_hdr[1])
                    hdr_fp, _ = _norm_fp(hdr_raw)
                    hdr_key = hdr_fp or hdr_raw
                    if hdr_key == file_key:
                        current_file_hdr[3] = int(current_file_hdr[3]) + 1  # type: ignore[arg-type]
                continue

            m_fail_sum = _VITEST_FAIL_SUMMARY_CASE_RE.match(raw_line)
            if m_fail_sum:
                raw_file = m_fail_sum.group("file").strip()
                fp, def_res = _norm_fp(raw_file)
                file_key = fp or raw_file
                name = " > ".join(p.strip() for p in m_fail_sum.group("name").split(">") if p.strip())
                nid = f"{file_key}::{name}"
                msg = fail_msgs.get(nid)
                cases.append(
                    make_case(
                        nid,
                        TestCaseStatus.FAIL,
                        message_head=msg,
                        file_path=fp,
                        file_complete=bool(file_complete and fp),
                        scope="case",
                        suite_key=eff_suite_key,
                        definition_resolution=def_res,
                    )
                )
                last_fail_summary_idx = len(cases) - 1
                case_level_files.add(file_key)
                if current_file_hdr is not None:
                    hdr_raw = str(current_file_hdr[1])
                    hdr_fp, _ = _norm_fp(hdr_raw)
                    hdr_key = hdr_fp or hdr_raw
                    if hdr_key == file_key:
                        current_file_hdr[3] = int(current_file_hdr[3]) + 1  # type: ignore[arg-type]
                continue

            m_hdr = _VITEST_FILE_HDR_RE.match(raw_line)
            if m_hdr:
                _flush_file_hdr()
                dur_ms = (
                    parse_duration_ms(m_hdr.group("num"), m_hdr.group("unit"))
                    if m_hdr.group("num") and m_hdr.group("unit")
                    else None
                )
                current_file_hdr = [m_hdr.group("icon"), m_hdr.group("file").strip(), dur_ms, 0]
                continue

            if current_file_hdr is not None:
                m_tree = _VITEST_TREE_CASE_RE.match(raw_line)
                if m_tree:
                    icon = m_tree.group("icon")
                    title = " > ".join(p.strip() for p in m_tree.group("title").split(">") if p.strip())
                    status = (
                        TestCaseStatus.PASS
                        if icon in ("✓", "√")
                        else TestCaseStatus.FAIL
                        if icon in ("×", "✕", "✗")
                        else TestCaseStatus.SKIP
                    )
                    dur_ms = (
                        parse_duration_ms(m_tree.group("num"), m_tree.group("unit"))
                        if m_tree.group("num") and m_tree.group("unit")
                        else None
                    )
                    hdr_raw = str(current_file_hdr[1])
                    fp, def_res = _norm_fp(hdr_raw)
                    file_key = fp or hdr_raw
                    nid = f"{file_key}::{title}"
                    msg = fail_msgs.get(nid) if status == TestCaseStatus.FAIL else None
                    cases.append(
                        make_case(
                            nid,
                            status,
                            duration_ms=dur_ms,
                            message_head=msg,
                            file_path=fp,
                            file_complete=bool(file_complete and fp),
                            scope="case",
                            suite_key=eff_suite_key,
                            definition_resolution=def_res,
                        )
                    )
                    case_level_files.add(file_key)
                    current_file_hdr[3] = int(current_file_hdr[3]) + 1  # type: ignore[arg-type]

        _flush_file_hdr()

        # Include any `FAIL file > name` lines not already emitted.
        for nid, msg in fail_msgs.items():
            fp, def_res = _norm_fp(nid.split("::", 1)[0])
            cases.append(
                make_case(
                    nid,
                    TestCaseStatus.FAIL,
                    message_head=msg,
                    file_path=fp,
                    file_complete=bool(file_complete and fp),
                    scope="case",
                    suite_key=eff_suite_key,
                    definition_resolution=def_res,
                )
            )

        # Quiet summary fallback (`Tests  N passed (N)` with no per-file/per-case lines).
        if not cases and file_complete and ctx.exit_code in (None, 0):
            for raw_line in reversed(lines):
                m_sum = _VITEST_TESTS_SUMMARY_RE.match(raw_line)
                if not m_sum:
                    continue
                counts: dict[str, int] = {}
                for cm in _JS_SUMMARY_COUNT_RE.finditer(m_sum.group("body")):
                    counts[cm.group("kind")] = int(cm.group("num"))
                if counts.get("passed", 0) > 0 and counts.get("failed", 0) == 0:
                    cases.append(
                        make_case(
                            eff_suite_key,
                            TestCaseStatus.PASS,
                            file_path=None,
                            file_complete=True,
                            scope="suite",
                            suite_key=eff_suite_key,
                            definition_resolution=str(DefinitionResolution.UNKNOWN),
                        )
                    )
                break

        folded = fold_test_cases(cases)
        if not folded:
            return None
        return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=folded)
