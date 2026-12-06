"""Jest and Vitest test-parser plugins for JavaScript/TypeScript test suites."""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath

from pf_core.plugin_api import (
    BaseTestParserPlugin,
    TestCaseOutcome,
    TestCaseStatus,
    TestParseContext,
    TestParseResult,
    clean_message_head,
    normalize_test_status,
)

from ._cmd_utils import (
    fold_test_cases,
    make_case,
    normalize_case_file_path,
    parse_duration_ms,
    split_command_tokens,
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


def _extract_js_runner_invocation(cmd: str) -> tuple[str | None, list[str]]:
    """Return `(runner_kind, runner_args)` for jest/vitest CLI invocations."""
    toks = split_command_tokens(cmd)
    if not toks:
        return None, []
    base = PurePosixPath(toks[0]).name.lower()
    args = toks[1:]

    if base in ("jest", "vitest"):
        return base, args

    if base in ("npx", "pnpx", "bunx"):
        i = 0
        while i < len(args) and args[i].startswith("-"):
            i += 1
        if i < len(args):
            target = PurePosixPath(args[i]).name.lower()
            if target in ("jest", "vitest"):
                return target, args[i + 1 :]
        return None, []

    if base in ("npm", "pnpm", "yarn", "bun"):
        if not args:
            return None, []
        sub = args[0].lower()
        if sub in ("jest", "vitest"):
            return sub, args[1:]
        if sub in ("exec", "dlx", "run") and len(args) >= 2:
            target = PurePosixPath(args[1]).name.lower()
            if target in ("jest", "vitest"):
                return target, args[2:]
        if sub == "test":
            return "npm_test", args[1:]
        return None, []

    if base in ("node", "nodejs"):
        for idx, tok in enumerate(args):
            if tok.startswith("-"):
                continue
            norm = tok.replace("\\", "/").lower()
            if "/jest" in norm or norm.endswith("jest.js") or norm.endswith("jest.mjs"):
                return "jest", args[idx + 1 :]
            if "/vitest" in norm or norm.endswith("vitest.mjs") or norm.endswith("vitest.js"):
                return "vitest", args[idx + 1 :]
            break

    return None, []


# ---------------------------------------------------------------------------
# JestParserPlugin
# ---------------------------------------------------------------------------

_JEST_FILE_HDR_RE = re.compile(
    r"^(?P<badge>PASS|FAIL)\s+(?P<file>\S+?)(?:\s+\([^)]+\))?\s*$"
)
_JEST_CASE_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]+)(?P<icon>✓|√|✕|×|✗|○|✎)\s+(?P<title>.+?)(?:\s+\((?P<num>\d+(?:\.\d+)?)\s*(?P<unit>ms|s)\))?\s*$"
)
_JEST_FAIL_DETAIL_HDR_RE = re.compile(r"^\s*●\s+(?P<title>.+?)\s*$")
_JEST_SUITE_ERR_RE = re.compile(r"Test suite failed to run", re.IGNORECASE)


def _parse_jest_json(text: str, *, cwd: str) -> list[TestCaseOutcome]:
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
        fp = normalize_case_file_path(raw_path, cwd=cwd) or raw_path or "<unknown>"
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
                        f"{fp}::{name}",
                        status,
                        duration_ms=duration_ms,
                        message_head=msg,
                        file_path=normalize_case_file_path(fp, cwd=cwd),
                    )
                )
        elif str(file_res.get("status") or "").lower() == "failed" or file_res.get("message"):
            raw_msg = strip_ansi(str(file_res.get("message") or "Test suite failed to run"))
            first_line = next((ln.strip() for ln in raw_msg.splitlines() if ln.strip()), raw_msg)
            out.append(
                make_case(
                    fp,
                    TestCaseStatus.ERROR,
                    message_head=first_line,
                    file_path=normalize_case_file_path(fp, cwd=cwd),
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
        kind, args = _extract_js_runner_invocation(ctx.cmd)
        if kind == "jest":
            return not _JS_INFO_ARGS.intersection(args)
        if kind == "npm_test":
            text = strip_ansi(ctx.combined_output)
            return ("Test Suites:" in text and "Tests:" in text) or (
                '"numTotalTestSuites"' in text and '"testResults"' in text
            )
        return False

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        if not self.matches(ctx):
            return None

        text = strip_ansi(ctx.combined_output)
        json_cases = _parse_jest_json(text, cwd=ctx.cwd)
        if json_cases:
            return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=fold_test_cases(json_cases))

        lines = text.splitlines()
        failure_details = _extract_jest_failure_details(lines)
        cases: list[TestCaseOutcome] = []

        current_file: str | None = None
        current_file_failed = False
        current_file_cases = 0
        suite_stack: list[tuple[int, str]] = []
        suite_error_msg: str | None = None

        def _flush_suite_error() -> None:
            nonlocal suite_error_msg
            if current_file and current_file_failed and current_file_cases == 0:
                fp = normalize_case_file_path(current_file, cwd=ctx.cwd)
                cases.append(
                    make_case(
                        fp or current_file,
                        TestCaseStatus.ERROR,
                        message_head=suite_error_msg or "Test suite failed to run",
                        file_path=fp,
                    )
                )
            suite_error_msg = None

        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped.startswith(("Test Suites:", "Tests:", "Snapshots:", "Time:", "Ran all test suites")):
                _flush_suite_error()
                current_file = None
                suite_stack.clear()
                continue

            m_file = _JEST_FILE_HDR_RE.match(stripped)
            if m_file:
                _flush_suite_error()
                current_file = m_file.group("file").strip()
                current_file_failed = m_file.group("badge") == "FAIL"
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
                fp = normalize_case_file_path(current_file, cwd=ctx.cwd)
                nodeid = f"{fp or current_file}::{full_name}"
                msg = failure_details.get(full_name) if status == TestCaseStatus.FAIL else None
                cases.append(make_case(nodeid, status, duration_ms=dur_ms, message_head=msg, file_path=fp))
                current_file_cases += 1
                continue

            # Track nested `describe(...)` headings indented under PASS/FAIL file header.
            if raw_line.startswith(("  ", "\t")) and not stripped.startswith(("at ", "expect(", "Expected:", "Received:", ">", "|")):
                indent = len(raw_line) - len(raw_line.lstrip(" \t"))
                if indent <= 16 and not any(ch in stripped for ch in ("{", "}", ";")):
                    while suite_stack and indent <= suite_stack[-1][0]:
                        suite_stack.pop()
                    suite_stack.append((indent, stripped))

        _flush_suite_error()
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
    r"^\s*(?:✓|√|×|✕|✗|❯)\s+(?P<file>\S+\.(?:[cm]?[jt]sx?))\s+\(\d+\s*tests?[^)]*\).*$"
)
_VITEST_TREE_CASE_RE = re.compile(
    r"^(?P<indent>[ \t]+)(?P<icon>✓|√|×|✕|✗|↓)\s+(?P<title>.+?)"
    r"(?:\s+\[skipped\])?(?:\s+(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>ms|s))?\s*$"
)
_VITEST_FAIL_LINE_RE = re.compile(
    r"^\s*FAIL\s+(?P<file>\S+\.(?:[cm]?[jt]sx?))\s+>\s+(?P<name>.+?)\s*$"
)


class VitestParserPlugin(BaseTestParserPlugin):
    """Test parser plugin for Vitest (`vitest`, `npx vitest`, `pnpm vitest`)."""

    name = "vitest"

    def matches(self, ctx: TestParseContext) -> bool:
        kind, args = _extract_js_runner_invocation(ctx.cmd)
        if kind == "vitest":
            return not _JS_INFO_ARGS.intersection(args)
        if kind == "npm_test":
            text = strip_ansi(ctx.combined_output)
            return "Test Files" in text and "Duration" in text and ("✓" in text or "×" in text or "FAIL " in text)
        return False

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        if not self.matches(ctx):
            return None

        text = strip_ansi(ctx.combined_output)
        # Vitest `--reporter=json` uses the same Jest-compatible JSON structure.
        json_cases = _parse_jest_json(text, cwd=ctx.cwd)
        if json_cases:
            return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=fold_test_cases(json_cases))

        lines = text.splitlines()
        fail_msgs: dict[str, str] = {}
        active_fail_nid: str | None = None
        for raw_line in lines:
            m_f = _VITEST_FAIL_LINE_RE.match(raw_line)
            if m_f:
                fp = normalize_case_file_path(m_f.group("file"), cwd=ctx.cwd) or m_f.group("file")
                name = " > ".join(p.strip() for p in m_f.group("name").split(">") if p.strip())
                active_fail_nid = f"{fp}::{name}"
                continue
            if active_fail_nid is not None:
                stripped = raw_line.strip()
                if stripped.startswith(("→", "AssertionError", "Error:", "TypeError:", "ReferenceError:")):
                    msg = stripped.lstrip("→").strip()
                    fail_msgs.setdefault(active_fail_nid, clean_message_head(msg) or msg)
                    active_fail_nid = None
                elif stripped.startswith(("⎯", "Test Files")):
                    active_fail_nid = None

        cases: list[TestCaseOutcome] = []
        current_file: str | None = None

        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped.startswith(("Test Files", "Tests ", "Start at", "Duration")):
                current_file = None
                continue

            m_inline = _VITEST_INLINE_CASE_RE.match(raw_line)
            if m_inline:
                icon = m_inline.group("icon")
                raw_file = m_inline.group("file").strip()
                fp = normalize_case_file_path(raw_file, cwd=ctx.cwd)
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
                nid = f"{fp or raw_file}::{name}"
                msg = fail_msgs.get(nid) if status == TestCaseStatus.FAIL else None
                cases.append(make_case(nid, status, duration_ms=dur_ms, message_head=msg, file_path=fp))
                continue

            m_hdr = _VITEST_FILE_HDR_RE.match(raw_line)
            if m_hdr:
                current_file = m_hdr.group("file").strip()
                continue

            if current_file is not None:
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
                    fp = normalize_case_file_path(current_file, cwd=ctx.cwd)
                    nid = f"{fp or current_file}::{title}"
                    msg = fail_msgs.get(nid) if status == TestCaseStatus.FAIL else None
                    cases.append(make_case(nid, status, duration_ms=dur_ms, message_head=msg, file_path=fp))

        # Include any `FAIL file > name` lines not already emitted.
        for nid, msg in fail_msgs.items():
            fp = normalize_case_file_path(nid.split("::", 1)[0], cwd=ctx.cwd)
            cases.append(make_case(nid, TestCaseStatus.FAIL, message_head=msg, file_path=fp))

        folded = fold_test_cases(cases)
        if not folded:
            return None
        return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=folded)
