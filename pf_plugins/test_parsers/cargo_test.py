"""Cargo test (`cargo test`) parser plugin for Rust projects."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable, Sequence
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
)

if TYPE_CHECKING:
    from pf_core.observer import ExecutionUnitSummary

from ._cmd_utils import (
    fold_test_cases,
    is_foreign_workspace_scope,
    make_case,
    normalize_case_file_path,
    parse_duration_ms,
    parse_workspace_root,
    split_command_segments,
    strip_ansi,
)

_CARGO_SKIP_FLAGS = frozenset({"--no-run", "--list", "--help", "-h", "--version", "-V"})
_CARGO_VALUE_FLAGS = frozenset(
    {
        "-p",
        "--package",
        "--bin",
        "--example",
        "--test",
        "--bench",
        "--manifest-path",
        "--target",
        "--target-dir",
        "--features",
        "-F",
        "-j",
        "--jobs",
        "--profile",
        "--color",
        "--message-format",
        "--timings",
        "--config",
        "-Z",
        "--exclude",
        "--lockfile-path",
    }
)
_LIBTEST_VALUE_FLAGS = frozenset(
    {
        "--test-threads",
        "--format",
        "--color",
        "--logfile",
        "--report-time",
        "--shuffle-seed",
        "-Z",
    }
)
_LIBTEST_FILTER_FLAGS = frozenset({"--exact", "--skip", "--ignored", "--filter-exact"})
_LIBTEST_FILTER_PREFIXES = ("--skip=",)

_RUNNING_RE = re.compile(r"^\s*Running\s+(?:unittests\s+)?(?P<src>\S+\.rs)\s+\(")
_DOCTEST_RE = re.compile(r"^\s*Doc-tests\s+(?P<crate>\S+)\s*$")
_TEST_LINE_RE = re.compile(
    r"^test\s+(?P<name>.+?)\s+\.\.\.\s+(?P<status>ok|FAILED|ignored(?:,\s*(?P<reason>[^<]+))?)"
    r"(?:\s+<(?P<num>\d+(?:\.\d+)?)(?P<unit>ms|s)>)?\s*$"
)
_TEST_RESULT_RE = re.compile(
    r"^test\s+result:\s+(?P<status>ok|FAILED)\.\s+"
    r"(?P<passed>\d+)\s+passed;\s+"
    r"(?P<failed>\d+)\s+failed;\s+"
    r"(?P<ignored>\d+)\s+ignored;\s+"
    r"(?P<measured>\d+)\s+measured;\s+"
    r"(?P<filtered>\d+)\s+filtered\s+out"
    r"(?:;\s+finished\s+in\s+(?P<num>\d+(?:\.\d+)?)(?P<unit>ms|s))?"
)
_STDOUT_HDR_RE = re.compile(r"^----\s+(?P<name>.+?)\s+stdout\s+----\s*$")
_RUST_FN_RE = re.compile(r"\bfn\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\(")


def _strip_rust_comments_and_strings(text: str) -> str:
    """Strip Rust `//`, nested `/* ... */`, and string literals while keeping code tokens."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if i + 1 < n and text[i] == "/" and text[i + 1] == "*":
                    depth += 1
                    i += 2
                elif i + 1 < n and text[i] == "*" and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
            continue
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == '"':
                    i += 1
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _resolve_cargo_submodule_file(
    crate_root: str,
    raw_name: str,
    observed_rs: set[str],
    read_observed_file: Callable[[str], str | None] | None,
    fn_cache: dict[str, frozenset[str]],
) -> tuple[str | None, str]:
    """Refine Rust unittest `mod_a::tests::test_x` to a unique observed submodule `.rs` file if possible."""
    if read_observed_file is None or "::" not in raw_name:
        return crate_root, str(DefinitionResolution.FRAMEWORK_DIRECT)

    parts = [p for p in raw_name.split("::") if p]
    if len(parts) < 2:
        return crate_root, str(DefinitionResolution.FRAMEWORK_DIRECT)
    fn_name = parts[-1]
    mod_parts = parts[:-1]
    base_dir = PurePosixPath(crate_root).parent
    base_prefix = "" if str(base_dir) == "." else base_dir.as_posix()

    candidates: list[str] = []
    for end in range(len(mod_parts), 0, -1):
        sub = "/".join(mod_parts[:end])
        for rel_cand in (
            posixpath.join(base_prefix, f"{sub}.rs") if base_prefix else f"{sub}.rs",
            posixpath.join(base_prefix, sub, "mod.rs") if base_prefix else f"{sub}/mod.rs",
        ):
            if rel_cand in observed_rs and rel_cand != crate_root and rel_cand not in candidates:
                candidates.append(rel_cand)

    if not candidates:
        return crate_root, str(DefinitionResolution.FRAMEWORK_DIRECT)

    def _funcs_in(path: str) -> frozenset[str]:
        if path in fn_cache:
            return fn_cache[path]
        text = read_observed_file(path)
        if not text:
            fn_cache[path] = frozenset()
            return frozenset()
        stripped = _strip_rust_comments_and_strings(text)
        funcs = frozenset(m.group("name") for m in _RUST_FN_RE.finditer(stripped))
        fn_cache[path] = funcs
        return funcs

    matched_sub = [cand for cand in candidates if fn_name in _funcs_in(cand)]
    in_root = crate_root in observed_rs and fn_name in _funcs_in(crate_root)
    if len(matched_sub) == 1 and not in_root:
        return matched_sub[0], str(DefinitionResolution.UNIQUE_BUILD_RESOLVED)
    if len(matched_sub) > 1 or (len(matched_sub) == 1 and in_root):
        return None, str(DefinitionResolution.UNKNOWN)
    return crate_root, str(DefinitionResolution.FRAMEWORK_DIRECT)


def _has_cargo_test_filter(args: Sequence[str]) -> bool:
    """Return True when `cargo test` args specify a test-name filter, `--exact`, `--skip`, or `--ignored`."""
    in_libtest = False
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if not in_libtest:
            if tok == "--":
                in_libtest = True
                i += 1
                continue
            if tok in _CARGO_VALUE_FLAGS:
                i += 2
                continue
            if tok.startswith("-"):
                i += 1
                continue
            # Positional TESTNAME before `--` filters test cases by substring.
            return True
        else:
            if tok in _LIBTEST_FILTER_FLAGS or tok.startswith(_LIBTEST_FILTER_PREFIXES):
                return True
            if tok in _LIBTEST_VALUE_FLAGS:
                i += 2
                continue
            if tok.startswith("-"):
                i += 1
                continue
            # Positional filter argument passed to libtest after `--`.
            return True
    return False


def _is_cargo_test_complete(
    ctx: TestParseContext,
    *,
    unit: ExecutionUnitSummary | None = None,
) -> bool:
    if unit is not None:
        if not unit.exec_path:
            return False
        args = list(unit.argv[1:]) if unit.argv else []
        idx = 0
        if idx < len(args) and args[idx].startswith("+"):
            idx += 1
        if idx >= len(args) or args[idx] != "test":
            return False
        return not _has_cargo_test_filter(args[idx + 1 :])
    for toks in split_command_segments(ctx.cmd):
        if len(toks) < 2:
            continue
        base = PurePosixPath(toks[0]).name.lower()
        if base != "cargo":
            continue
        idx = 1
        if idx < len(toks) and toks[idx].startswith("+"):
            idx += 1
        if idx < len(toks) and toks[idx] == "test" and _has_cargo_test_filter(toks[idx + 1 :]):
            return False
    return True


def _extract_cargo_failure_messages(lines: list[str]) -> dict[str, str]:
    messages: dict[str, str] = {}
    current_name: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        nonlocal current_name, buf
        if current_name and buf:
            # Prefer panic or assertion line if present.
            chosen = next(
                (ln for ln in buf if "panicked at" in ln or "assertion" in ln.lower() or "error:" in ln.lower()),
                buf[0],
            )
            msg = clean_message_head(chosen)
            if msg:
                messages[current_name] = msg
        current_name = None
        buf = []

    for raw in lines:
        stripped = raw.strip()
        m = _STDOUT_HDR_RE.match(stripped)
        if m:
            _flush()
            current_name = m.group("name").strip()
            continue
        if stripped in ("failures:",) or stripped.startswith("test result:"):
            _flush()
            continue
        if current_name is not None and stripped and not stripped.startswith("note: run with `RUST_BACKTRACE"):
            buf.append(stripped)
    _flush()
    return messages


class CargoTestParserPlugin(BaseTestParserPlugin):
    """Test parser plugin for `cargo test` (libtest output + doctests)."""

    name = "cargo_test"

    def matches(self, ctx: TestParseContext) -> bool:
        for toks in split_command_segments(ctx.cmd):
            if len(toks) < 2:
                continue
            base = PurePosixPath(toks[0]).name.lower()
            if base != "cargo":
                continue
            idx = 1
            # Allow optional `+nightly` / `+stable` toolchain selector.
            if idx < len(toks) and toks[idx].startswith("+"):
                idx += 1
            if idx >= len(toks) or toks[idx] != "test":
                continue
            rest = toks[idx + 1 :]
            if not _CARGO_SKIP_FLAGS.intersection(rest):
                return True
        return False

    def match_unit(self, unit: ExecutionUnitSummary) -> bool:
        if not unit.exec_path:
            return False
        base = PurePosixPath(unit.exec_path).name.lower()
        if base != "cargo":
            return False
        args = list(unit.argv[1:]) if unit.argv else []
        idx = 0
        if idx < len(args) and args[idx].startswith("+"):
            idx += 1
        if idx >= len(args) or args[idx] != "test":
            return False
        rest = args[idx + 1 :]
        return not _CARGO_SKIP_FLAGS.intersection(rest)

    def parse_unit(self, unit: ExecutionUnitSummary, ctx: TestParseContext) -> TestParseResult | None:
        if not self.match_unit(unit):
            return None
        return self._parse_body(ctx, run_complete=_is_cargo_test_complete(ctx, unit=unit))

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        if not self.matches(ctx):
            return None
        return self._parse_body(ctx, run_complete=_is_cargo_test_complete(ctx))

    def _parse_body(self, ctx: TestParseContext, *, run_complete: bool = False) -> TestParseResult | None:
        raw_combined = ctx.extra.get("unit_stdio_combined") if ctx.extra else None
        text = strip_ansi(raw_combined if isinstance(raw_combined, str) and raw_combined else ctx.combined_output)
        lines = text.splitlines()
        failure_msgs = _extract_cargo_failure_messages(lines)
        ws_root = parse_workspace_root(ctx.extra)
        is_foreign = is_foreign_workspace_scope(ctx.extra)
        raw_reader = ctx.extra.get("read_observed_file") if ctx.extra else None
        read_observed_file = raw_reader if (callable(raw_reader) and not is_foreign) else None
        observed_rs = {p for p in (*ctx.read_paths, *ctx.write_paths) if p.endswith(".rs")}
        rust_fn_cache: dict[str, frozenset[str]] = {}

        cases: list[TestCaseOutcome] = []
        current_src: str | None = None
        current_src_cases = 0
        in_doctests = False

        for raw in lines:
            stripped = raw.strip()
            if not stripped:
                continue

            m_run = _RUNNING_RE.match(raw)
            if m_run:
                current_src = (
                    None
                    if is_foreign
                    else normalize_case_file_path(m_run.group("src"), cwd=ctx.cwd, workspace_root=ws_root)
                )
                current_src_cases = 0
                in_doctests = False
                continue

            m_doc = _DOCTEST_RE.match(raw)
            if m_doc:
                current_src = None
                current_src_cases = 0
                in_doctests = True
                continue

            m_res = _TEST_RESULT_RE.match(stripped)
            if m_res:
                if (
                    current_src is not None
                    and not in_doctests
                    and current_src_cases == 0
                    and m_res.group("status") == "ok"
                    and int(m_res.group("passed")) > 0
                    and int(m_res.group("failed")) == 0
                ):
                    filtered = int(m_res.group("filtered"))
                    dur_ms = (
                        parse_duration_ms(m_res.group("num"), m_res.group("unit"))
                        if m_res.group("num") and m_res.group("unit")
                        else None
                    )
                    cases.append(
                        make_case(
                            current_src,
                            TestCaseStatus.PASS,
                            duration_ms=dur_ms,
                            file_path=current_src,
                            file_complete=bool(run_complete and filtered == 0),
                            scope="file",
                            suite_key=current_src,
                            definition_resolution=str(DefinitionResolution.FRAMEWORK_DIRECT),
                        )
                    )
                continue

            m_test = _TEST_LINE_RE.match(stripped)
            if not m_test:
                continue

            raw_name = m_test.group("name").strip()
            raw_status = m_test.group("status").strip()
            reason = m_test.group("reason")
            if raw_status == "ok":
                status = TestCaseStatus.PASS
            elif raw_status == "FAILED":
                status = TestCaseStatus.FAIL
            else:
                status = TestCaseStatus.SKIP

            dur_ms = (
                parse_duration_ms(m_test.group("num"), m_test.group("unit"))
                if m_test.group("num") and m_test.group("unit")
                else None
            )

            fp = current_src
            def_res = (
                str(DefinitionResolution.FRAMEWORK_DIRECT)
                if fp is not None
                else str(DefinitionResolution.UNKNOWN)
            )
            if in_doctests and " - " in raw_name:
                doc_file = raw_name.split(" - ", 1)[0].strip()
                doc_fp = (
                    None
                    if is_foreign
                    else normalize_case_file_path(doc_file, cwd=ctx.cwd, workspace_root=ws_root)
                )
                fp = doc_fp or fp
                def_res = (
                    str(DefinitionResolution.FRAMEWORK_DIRECT)
                    if fp is not None
                    else str(DefinitionResolution.UNKNOWN)
                )
                nodeid = raw_name
            elif current_src:
                nodeid = f"{current_src}::{raw_name}"
                fp, def_res = _resolve_cargo_submodule_file(
                    current_src,
                    raw_name,
                    observed_rs,
                    read_observed_file,
                    rust_fn_cache,
                )
            else:
                nodeid = raw_name

            msg = clean_message_head(reason) if reason else None
            if msg is None and status == TestCaseStatus.FAIL:
                msg = failure_msgs.get(raw_name) or failure_msgs.get(nodeid)

            cases.append(
                make_case(
                    nodeid,
                    status,
                    duration_ms=dur_ms,
                    message_head=msg,
                    file_path=fp,
                    file_complete=bool(run_complete and fp),
                    scope="case",
                    suite_key=current_src or fp,
                    definition_resolution=def_res,
                )
            )
            current_src_cases += 1

        folded = fold_test_cases(cases)
        if not folded:
            return None
        return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=folded)
