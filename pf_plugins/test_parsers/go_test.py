"""Go test (`go test`) parser plugin supporting both standard/`-v` and `-json` output."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from pf_core.plugin_api import (
    BaseTestParserPlugin,
    TestCaseOutcome,
    TestCaseStatus,
    TestParseContext,
    TestParseResult,
    clean_message_head,
)

if TYPE_CHECKING:
    from pf_core.observer import ExecutionUnitSummary

from ._cmd_utils import (
    fold_test_cases,
    make_case,
    parse_duration_ms,
    split_command_segments,
    strip_ansi,
)

_GO_SKIP_FLAGS = frozenset({"-h", "--help", "-c", "-list"})
_GO_FILTER_FLAGS = frozenset({"-run", "--run", "-skip", "--skip", "-fuzz", "--fuzz"})
_GO_FILTER_PREFIXES = ("-run=", "--run=", "-skip=", "--skip=", "-fuzz=", "--fuzz=")
_GO_RUN_RE = re.compile(r"^=== RUN\s+(?P<name>\S+)\s*$")
_GO_RESULT_RE = re.compile(
    r"^\s*--- (?P<status>PASS|FAIL|SKIP):\s+(?P<name>\S+)\s+\((?P<num>\d+(?:\.\d+)?)(?P<unit>ms|s)\)\s*$"
)
_GO_PKG_SUMMARY_RE = re.compile(
    r"^(?P<status>ok|FAIL)\s+(?P<pkg>\S+)\s+(?:(?P<num>\d+(?:\.\d+)?)(?P<unit>ms|s)|\(cached\)|\[build failed\]).*$"
)
_GO_FAIL_FILE_LINE_RE = re.compile(r"^\s*(?P<file>[^\s:]+\.go):\d+:\s*(?P<msg>.+)$")


def _has_go_test_filter(args: Sequence[str]) -> bool:
    for tok in args:
        if tok in _GO_FILTER_FLAGS or tok.startswith(_GO_FILTER_PREFIXES):
            return True
        if tok in ("-failfast", "--failfast"):
            return True
        if tok.startswith(("-failfast=", "--failfast=")):
            val = tok.split("=", 1)[1].strip().lower()
            if val not in ("false", "0"):
                return True
    return False


def _is_go_test_pkg_complete(
    ctx: TestParseContext,
    *,
    unit: ExecutionUnitSummary | None = None,
) -> bool:
    if unit is not None:
        if not unit.exec_path:
            return False
        args = list(unit.argv[1:]) if unit.argv else []
        if not args or args[0] != "test":
            return False
        return not _has_go_test_filter(args[1:])
    for toks in split_command_segments(ctx.cmd):
        if len(toks) < 2:
            continue
        base = PurePosixPath(toks[0]).name.lower()
        if base == "go" and toks[1] == "test" and _has_go_test_filter(toks[2:]):
            return False
    return True


def _parse_go_json(text: str, *, pkg_complete: bool = False) -> list[TestCaseOutcome]:
    outputs: dict[tuple[str, str], list[str]] = {}
    cases: list[TestCaseOutcome] = []
    parsed_any_json = False

    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict) or "Action" not in ev:
            continue
        parsed_any_json = True
        action = str(ev.get("Action") or "").lower()
        pkg = str(ev.get("Package") or "")
        test_name = ev.get("Test")
        if not isinstance(test_name, str) or not test_name:
            continue
        key = (pkg, test_name)
        if action == "output":
            out_line = str(ev.get("Output") or "").strip()
            if out_line and not out_line.startswith(("=== RUN", "--- PASS", "--- FAIL", "--- SKIP", "=== PAUSE", "=== CONT")):
                outputs.setdefault(key, []).append(out_line)
        elif action in ("pass", "fail", "skip"):
            status = (
                TestCaseStatus.PASS
                if action == "pass"
                else TestCaseStatus.FAIL
                if action == "fail"
                else TestCaseStatus.SKIP
            )
            elapsed = ev.get("Elapsed")
            dur_ms = max(0, round(float(elapsed) * 1000.0)) if isinstance(elapsed, (int, float)) else None
            nodeid = f"{pkg}::{test_name}" if pkg else test_name
            msg = None
            if status in (TestCaseStatus.FAIL, TestCaseStatus.SKIP):
                lines = outputs.get(key, [])
                if lines:
                    msg = clean_message_head(lines[0])
            cases.append(
                make_case(
                    nodeid,
                    status,
                    duration_ms=dur_ms,
                    message_head=msg,
                    file_complete=bool(pkg_complete and pkg),
                    scope="case",
                    suite_key=pkg or None,
                )
            )

    return cases if parsed_any_json else []


class GoTestParserPlugin(BaseTestParserPlugin):
    """Test parser plugin for `go test` (`-json`, `-v`, and package-summary output)."""

    name = "go_test"

    def matches(self, ctx: TestParseContext) -> bool:
        for toks in split_command_segments(ctx.cmd):
            if len(toks) < 2:
                continue
            base = PurePosixPath(toks[0]).name.lower()
            if base != "go" or toks[1] != "test":
                continue
            rest = toks[2:]
            if all(not (tok in _GO_SKIP_FLAGS or tok.startswith("-list=")) for tok in rest):
                return True
        return False

    def match_unit(self, unit: ExecutionUnitSummary) -> bool:
        if not unit.exec_path:
            return False
        base = PurePosixPath(unit.exec_path).name.lower()
        if base != "go":
            return False
        args = list(unit.argv[1:]) if unit.argv else []
        if not args or args[0] != "test":
            return False
        rest = args[1:]
        return all(not (tok in _GO_SKIP_FLAGS or tok.startswith("-list=")) for tok in rest)

    def parse_unit(self, unit: ExecutionUnitSummary, ctx: TestParseContext) -> TestParseResult | None:
        if not self.match_unit(unit):
            return None
        return self._parse_body(ctx, pkg_complete=_is_go_test_pkg_complete(ctx, unit=unit))

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        if not self.matches(ctx):
            return None
        return self._parse_body(ctx, pkg_complete=_is_go_test_pkg_complete(ctx))

    def _parse_body(self, ctx: TestParseContext, *, pkg_complete: bool = False) -> TestParseResult | None:

        text = strip_ansi(ctx.combined_output)
        json_cases = _parse_go_json(text, pkg_complete=pkg_complete)
        if json_cases:
            return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=fold_test_cases(json_cases))

        lines = text.splitlines()
        cases: list[TestCaseOutcome] = []
        pkg_cases: list[TestCaseOutcome] = []
        active_test: str | None = None
        test_msgs: dict[str, str] = {}
        pending_tests: list[tuple[str, TestCaseStatus, int | None, str | None]] = []

        def _flush_pending(pkg: str | None) -> None:
            for name, status, dur_ms, msg in pending_tests:
                nid = f"{pkg}::{name}" if pkg else name
                cases.append(
                    make_case(
                        nid,
                        status,
                        duration_ms=dur_ms,
                        message_head=msg,
                        file_complete=bool(pkg_complete and pkg),
                        scope="case",
                        suite_key=pkg,
                    )
                )
            pending_tests.clear()

        for raw in lines:
            stripped = raw.strip()
            if not stripped:
                continue

            m_run = _GO_RUN_RE.match(stripped)
            if m_run:
                active_test = m_run.group("name").strip()
                continue

            m_res = _GO_RESULT_RE.match(raw)
            if m_res:
                st_str = m_res.group("status")
                name = m_res.group("name").strip()
                status = (
                    TestCaseStatus.PASS
                    if st_str == "PASS"
                    else TestCaseStatus.FAIL
                    if st_str == "FAIL"
                    else TestCaseStatus.SKIP
                )
                dur_ms = parse_duration_ms(m_res.group("num"), m_res.group("unit"))
                msg = test_msgs.get(name) if status in (TestCaseStatus.FAIL, TestCaseStatus.SKIP) else None
                pending_tests.append((name, status, dur_ms, msg))
                if active_test == name:
                    active_test = None
                continue

            m_pkg = _GO_PKG_SUMMARY_RE.match(stripped)
            if m_pkg:
                pkg = m_pkg.group("pkg").strip()
                if pending_tests:
                    _flush_pending(pkg)
                else:
                    if m_pkg.group("status") == "ok" and "[no tests to run]" in stripped:
                        active_test = None
                        continue
                    status = TestCaseStatus.PASS if m_pkg.group("status") == "ok" else TestCaseStatus.FAIL
                    dur_ms = (
                        parse_duration_ms(m_pkg.group("num"), m_pkg.group("unit"))
                        if m_pkg.group("num") and m_pkg.group("unit")
                        else None
                    )
                    pkg_cases.append(
                        make_case(
                            pkg,
                            status,
                            duration_ms=dur_ms,
                            file_complete=bool(pkg_complete and status == TestCaseStatus.PASS),
                            scope="suite",
                            suite_key=pkg,
                        )
                    )
                active_test = None
                continue

            if active_test is not None:
                m_fl = _GO_FAIL_FILE_LINE_RE.match(raw)
                if m_fl:
                    test_msgs.setdefault(active_test, clean_message_head(m_fl.group("msg")) or m_fl.group("msg"))
                elif "panic:" in stripped:
                    test_msgs.setdefault(active_test, clean_message_head(stripped) or stripped)

        if pending_tests:
            _flush_pending(None)

        final_cases = [*cases, *pkg_cases]
        folded = fold_test_cases(final_cases)
        if not folded:
            return None
        return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=folded)
