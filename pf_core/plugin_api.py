"""Minimal plugin interfaces and fault-isolated registry for ProvenanceFS v2.

Defines two orthogonal, optional extension points consumed by `pf_core`:
1. `TestParserPlugin`: optionally parses observed test-runner commands and output into
   case-level `pass/fail/skip/error/xfail/xpass` outcomes bound to parent `act_id`, and
   optionally resolves indirect runtime artifact reads (e.g. `.pyc -> .py`, Cython
   `.so -> .pyx`) back to managed source paths.
2. `SemanticsPlugin`: optionally extracts language-specific symbol spans and
   added/modified/removed symbol deltas with 1-based line ranges for Tier 1 text versions.

Strict layering guarantee:
- `pf_core` has zero hard dependency on `pf_plugins`.
- When no plugin matches (or when an empty `PluginRegistry()` is supplied), `pf_core`
  falls back silently and cleanly to universal command-level lineage and line-count deltas.
- Exceptions raised by third-party or ecosystem plugins are isolated so core FUSE,
  storage, and activity lineage never fail.
"""

from __future__ import annotations

import difflib
import importlib
import logging
import posixpath
import shlex
import threading
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from .contracts import DefinitionResolution, InputCompleteness, WorkspaceScope, normalize_relpath

if TYPE_CHECKING:
    from .observer import ExecutionUnitSummary

logger = logging.getLogger(__name__)

MAX_MESSAGE_HEAD_CHARS = 240


# ---------------------------------------------------------------------------
# TestParserPlugin data contracts & protocol
# ---------------------------------------------------------------------------


class TestCaseStatus(StrEnum):
    """Normalized per-test-case outcome attached to a parent command activity."""

    __test__ = False

    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"
    ERROR = "error"
    XFAIL = "xfail"
    XPASS = "xpass"


_STATUS_ALIASES: dict[str, TestCaseStatus] = {
    "pass": TestCaseStatus.PASS,
    "passed": TestCaseStatus.PASS,
    "ok": TestCaseStatus.PASS,
    "success": TestCaseStatus.PASS,
    "fail": TestCaseStatus.FAIL,
    "failed": TestCaseStatus.FAIL,
    "failure": TestCaseStatus.FAIL,
    "skip": TestCaseStatus.SKIP,
    "skipped": TestCaseStatus.SKIP,
    "ignored": TestCaseStatus.SKIP,
    "pending": TestCaseStatus.SKIP,
    "todo": TestCaseStatus.SKIP,
    "disabled": TestCaseStatus.SKIP,
    "error": TestCaseStatus.ERROR,
    "errored": TestCaseStatus.ERROR,
    "xfail": TestCaseStatus.XFAIL,
    "xfailed": TestCaseStatus.XFAIL,
    "expected failure": TestCaseStatus.XFAIL,
    "xpass": TestCaseStatus.XPASS,
    "xpassed": TestCaseStatus.XPASS,
    "unexpected success": TestCaseStatus.XPASS,
}


def normalize_test_status(raw: str) -> TestCaseStatus:
    """Normalize framework-specific outcome strings to `TestCaseStatus`."""
    key = " ".join(str(raw).strip().lower().split())
    if key in _STATUS_ALIASES:
        return _STATUS_ALIASES[key]
    raise ValueError(f"unsupported test case status: {raw!r}")


def clean_message_head(text: str | None, *, max_chars: int = MAX_MESSAGE_HEAD_CHARS) -> str | None:
    """Collapse whitespace and bound a single-line failure diagnostic summary."""
    if text is None:
        return None
    cleaned = " ".join(str(text).split())
    if not cleaned:
        return None
    if len(cleaned) > max_chars:
        return cleaned[: max(0, max_chars - 3)] + "..."
    return cleaned


VALID_TEST_SCOPES = frozenset({"case", "file", "suite", "build"})


@dataclass(frozen=True, slots=True)
class Verification:
    """Comparable target conditions, confirmed checks and their bounded input set."""

    conditions: str | None = None
    checks: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    execution: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "conditions": self.conditions,
            "checks": list(self.checks),
            "inputs": list(self.inputs),
            "execution": self.execution,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Verification:
        return cls(
            data.get("conditions"), tuple(data.get("checks", ())), tuple(data.get("inputs", ())), data.get("execution")
        )


@dataclass(frozen=True, slots=True)
class TestCaseOutcome:
    """Single parsed test case bound to an observed parent `act_id`."""

    __test__ = False

    nodeid: str
    status: TestCaseStatus
    duration_ms: int | None = None
    message_head: str | None = None
    file_path: str | None = None
    test_group: str | None = None
    test_ended_ns: int | None = None
    framework: str | None = None
    file_complete: bool = False
    scope: str = "case"
    suite_key: str | None = None
    input_completeness: str | None = None
    definition_resolution: str | None = None
    workspace_scope: str | None = None
    verification: Verification | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.nodeid, str) or not self.nodeid.strip():
            raise ValueError(f"test case nodeid must be a non-empty string: {self.nodeid!r}")
        if not isinstance(self.status, TestCaseStatus):
            object.__setattr__(self, "status", normalize_test_status(str(self.status)))
        if self.duration_ms is not None and self.duration_ms < 0:
            raise ValueError(f"duration_ms must be >= 0: {self.duration_ms}")
        if self.message_head is not None:
            object.__setattr__(self, "message_head", clean_message_head(self.message_head))
        if self.scope not in VALID_TEST_SCOPES:
            raise ValueError(f"unsupported test case scope: {self.scope!r}")
        if self.suite_key is not None:
            cleaned_sk = str(self.suite_key).strip()
            object.__setattr__(self, "suite_key", cleaned_sk or None)
        if self.input_completeness is not None:
            object.__setattr__(self, "input_completeness", str(InputCompleteness(str(self.input_completeness))))
        if self.definition_resolution is not None:
            object.__setattr__(
                self,
                "definition_resolution",
                str(DefinitionResolution(str(self.definition_resolution))),
            )
        if self.workspace_scope is not None:
            object.__setattr__(self, "workspace_scope", str(WorkspaceScope(str(self.workspace_scope))))

    def covers(self, old: TestCaseOutcome) -> bool:
        """Additional stage/condition gate, shared by exact, broad and peer replacements."""
        if (self.scope == "build") != (old.scope == "build"):
            return False
        now, prior = self.verification, old.verification
        if now is None and prior is None:
            return self.scope != "build"
        if not now or not prior or not now.conditions or now.conditions != prior.conditions:
            return False
        if self.status == TestCaseStatus.SKIP or now.execution == "cached":
            return False
        if self.scope == "build":
            if self.status == TestCaseStatus.FAIL:
                return True
            return bool(prior.checks) and set(prior.checks).issubset(now.checks)
        if self.scope == "suite" and not self.file_complete and self.status == TestCaseStatus.PASS:
            return False
        # A detailed rerun can prove an individual case. A missing sibling may
        # have been skipped or compiled out, even in an unfiltered invocation.
        if old.scope == "case":
            if self.scope == "suite" and old.status == TestCaseStatus.PASS:
                return self.file_complete
            return self.nodeid == old.nodeid and (not old.file_path or old.file_path == self.file_path)
        return True

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "nodeid": self.nodeid,
            "status": str(self.status),
        }
        if self.duration_ms is not None:
            payload["duration_ms"] = self.duration_ms
        if self.message_head is not None:
            payload["message_head"] = self.message_head
        if self.file_path is not None:
            payload["file_path"] = self.file_path
        if self.test_group is not None:
            payload["test_group"] = self.test_group
        if self.test_ended_ns is not None:
            payload["test_ended_ns"] = self.test_ended_ns
        if self.framework is not None:
            payload["framework"] = self.framework
        if self.file_complete:
            payload["file_complete"] = True
        if self.scope != "case":
            payload["scope"] = self.scope
        if self.suite_key is not None:
            payload["suite_key"] = self.suite_key
        if self.input_completeness is not None:
            payload["input_completeness"] = self.input_completeness
        if self.definition_resolution is not None:
            payload["definition_resolution"] = self.definition_resolution
        if self.workspace_scope is not None:
            payload["workspace_scope"] = self.workspace_scope
        if self.verification is not None:
            payload["verification"] = self.verification.to_dict()
        return payload


@dataclass(frozen=True, slots=True)
class TestParseContext:
    """Read-only observation bundle passed to `TestParserPlugin`."""

    __test__ = False

    act_id: str
    cmd: str
    cwd: str = "."
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    read_paths: tuple[str, ...] = ()
    write_paths: tuple[str, ...] = ()
    exec_paths: tuple[str, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)
    exec_units: tuple[ExecutionUnitSummary, ...] = ()
    has_stdio_capture: bool = False
    child_units: tuple[ExecutionUnitSummary, ...] = ()

    @property
    def combined_output(self) -> str:
        if self.stdout and self.stderr:
            return f"{self.stdout}\n{self.stderr}"
        return self.stdout or self.stderr


@dataclass(frozen=True, slots=True)
class TestParseResult:
    """Structured case-level outcomes returned by a matched `TestParserPlugin`."""

    __test__ = False

    framework: str
    act_id: str
    cases: tuple[TestCaseOutcome, ...]
    resolved_reads: tuple[str, ...] = ()

    @property
    def total_count(self) -> int:
        return sum(c.scope != "build" for c in self.cases)

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.cases if c.scope != "build" and c.status == TestCaseStatus.PASS)

    @property
    def failed_count(self) -> int:
        return sum(1 for c in self.cases if c.scope != "build" and c.status == TestCaseStatus.FAIL)

    @property
    def error_count(self) -> int:
        return sum(1 for c in self.cases if c.scope != "build" and c.status == TestCaseStatus.ERROR)

    @property
    def skipped_count(self) -> int:
        return sum(
            1 for c in self.cases if c.scope != "build" and c.status in (TestCaseStatus.SKIP, TestCaseStatus.XFAIL)
        )

    @property
    def xpassed_count(self) -> int:
        return sum(1 for c in self.cases if c.scope != "build" and c.status == TestCaseStatus.XPASS)

    def to_dict(self) -> dict[str, Any]:
        return {
            "framework": self.framework,
            "act_id": self.act_id,
            "total": self.total_count,
            **(
                {"builds": sum(c.scope == "build" for c in self.cases)}
                if any(c.scope == "build" for c in self.cases)
                else {}
            ),
            "passed": self.passed_count,
            "failed": self.failed_count,
            "errors": self.error_count,
            "skipped": self.skipped_count,
            "xpassed": self.xpassed_count,
            "cases": [c.to_dict() for c in self.cases],
            "resolved_reads": list(self.resolved_reads),
        }


@runtime_checkable
class TestParserPlugin(Protocol):
    """Pluggable test-framework parser refining a command activity into case nodes."""

    __test__ = False

    name: str

    def matches(self, ctx: TestParseContext) -> bool:
        """Return True if this plugin recognizes the executed test command/output."""
        ...

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        """Extract case-level outcomes bound to `ctx.act_id`, or `None` to fall back."""
        ...

    def resolve_read_paths(
        self,
        observed_paths: Iterable[str],
        known_paths: AbstractSet[str],
    ) -> dict[str, tuple[str, ...]]:
        """Optionally map observed runtime artifact reads (e.g. `.pyc`, `.so`) to managed sources."""
        ...


class BaseTestParserPlugin:
    """Convenience base class with default no-op unit-matching and read-path resolution."""

    name: str = "base"
    is_fallback_parser: bool = False

    def matches(self, ctx: TestParseContext) -> bool:  # pragma: no cover - abstract hook
        return False

    def match_unit(self, unit: ExecutionUnitSummary) -> bool:
        """Return True if this plugin recognizes an OS-level terminal `ExecutionUnitSummary`."""
        return False

    def match_unit_in_context(self, unit: ExecutionUnitSummary, ctx: TestParseContext) -> bool:
        """Return True if this plugin recognizes `unit` within `ctx` (defaults to `match_unit`)."""
        return self.match_unit(unit)

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:  # pragma: no cover - abstract hook
        return None

    def parse_unit(
        self,
        unit: ExecutionUnitSummary,
        ctx: TestParseContext,
    ) -> TestParseResult | None:
        """Parse a single matched `ExecutionUnitSummary` using its unit-scoped context."""
        if not self.match_unit_in_context(unit, ctx):
            return None
        return self.parse(ctx)

    def resolve_read_paths(
        self,
        observed_paths: Iterable[str],
        known_paths: AbstractSet[str],
    ) -> dict[str, tuple[str, ...]]:
        return {}


def extract_pf_run_args(unit: ExecutionUnitSummary) -> tuple[str, ...] | None:
    """Return trailing `run` args if `unit` invokes `pf [...global flags...] run ...`, else `None`."""
    exe = (
        PurePosixPath(unit.exec_path).name
        if unit.exec_path
        else (PurePosixPath(unit.argv[0]).name if unit.argv else "")
    )
    if exe != "pf" or not unit.argv:
        return None

    args = unit.argv[1:]
    i = 0
    n = len(args)
    while i < n and args[i].startswith("-"):
        tok = args[i]
        if tok == "--":
            i += 1
            break
        if tok in ("-h", "--help", "-v", "-V", "--version"):
            return None
        if tok == "--json":
            i += 1
        elif tok == "--cwd":
            if i + 1 >= n:
                return None
            i += 2
        elif tok.startswith("--cwd="):
            i += 1
        else:
            return None

    if i >= n or args[i] != "run":
        return None
    return tuple(args[i + 1 :])


def _is_pf_explicit_check_unit(unit: ExecutionUnitSummary) -> bool:
    """Return True iff `unit` is a `pf run --check` invocation (without help or `--at-base`/`--at`)."""
    run_args = extract_pf_run_args(unit)
    if run_args is None:
        return False

    has_check = False
    j = 0
    n = len(run_args)
    while j < n:
        tok = run_args[j]
        if tok == "--" or not tok.startswith("-"):
            break
        if tok in ("-h", "--help"):
            return False
        if tok == "--at-base" or tok == "--at" or tok.startswith("--at="):
            return False
        if tok in ("--cwd", "--timeout"):
            j += 2 if j + 1 < n else 1
            continue
        if tok.startswith(("--cwd=", "--timeout=")) or tok == "--json":
            j += 1
            continue
        if tok == "--check":
            has_check = True
            j += 1
            continue
        j += 1

    return has_check


def extract_explicit_check_unit_ids(exec_units: Sequence[ExecutionUnitSummary]) -> frozenset[int]:
    """Resolve terminal `unit_id`s launched by `pf run --check` (in-place `execvp` or `--timeout` fork)."""
    if not exec_units:
        return frozenset()

    replaced_by: dict[int, int] = {}
    children_by_parent: dict[int, list[int]] = defaultdict(list)
    for u in exec_units:
        if u.replaces_unit_id is not None:
            replaced_by[u.replaces_unit_id] = u.unit_id
        elif u.parent_unit_id is not None:
            children_by_parent[u.parent_unit_id].append(u.unit_id)

    def _follow_replacement_terminal(start_id: int) -> int:
        cur = start_id
        seen: set[int] = {cur}
        while cur in replaced_by:
            nxt = replaced_by[cur]
            if nxt in seen:
                break
            seen.add(nxt)
            cur = nxt
        return cur

    checked_ids: set[int] = set()
    for u in exec_units:
        if not _is_pf_explicit_check_unit(u):
            continue
        if u.unit_id in replaced_by:
            checked_ids.add(_follow_replacement_terminal(u.unit_id))
        else:
            for child_id in children_by_parent.get(u.unit_id, ()):
                checked_ids.add(_follow_replacement_terminal(child_id))

    return frozenset(checked_ids)


def _safe_relpath(path: str) -> str | None:
    try:
        return normalize_relpath(path)
    except ValueError:
        return None


def _build_unit_parse_context(
    unit: ExecutionUnitSummary,
    outer_ctx: TestParseContext,
    *,
    use_outer_stdio_fallback: bool,
) -> TestParseContext:
    unit_cmd = shlex.join(unit.argv) if unit.argv else (unit.exec_path or outer_ctx.cmd)
    raw_ws_root = outer_ctx.extra.get("workspace_root") if outer_ctx.extra else None
    ws_root_posix = (
        PurePosixPath(str(raw_ws_root).rstrip("/") or "/")
        if raw_ws_root is not None and str(raw_ws_root).startswith("/")
        else None
    )
    unit_cwd = posixpath.normpath(unit.cwd) if unit.cwd else outer_ctx.cwd
    if ws_root_posix is not None and PurePosixPath(unit_cwd).is_relative_to(ws_root_posix):
        unit_cwd = PurePosixPath(unit_cwd).relative_to(ws_root_posix).as_posix()
    scope = outer_ctx.extra.get("workspace_scope")
    if scope != WorkspaceScope.SNAPSHOT_ISOLATED:
        if unit_cwd.startswith("/") and (ws_root_posix is not None or unit.cwd):
            scope = WorkspaceScope.UNKNOWN if unit.subtree_read_paths else WorkspaceScope.FOREIGN_TREE
        elif unit.subtree_read_paths == () and unit.causal_read_paths:
            scope = WorkspaceScope.UNKNOWN
        elif unit.cwd and ws_root_posix is not None and scope != WorkspaceScope.FOREIGN_TREE:
            scope = WorkspaceScope.IN_TREE
    unit_exit = unit.effective_exit_code
    if unit.stdio_stdout or unit.stdio_stderr:
        u_stdout = unit.stdio_stdout
        u_stderr = unit.stdio_stderr
    elif use_outer_stdio_fallback:
        u_stdout = outer_ctx.stdout
        u_stderr = outer_ctx.stderr
    else:
        u_stdout = ""
        u_stderr = ""
    resolved_read_map = outer_ctx.extra.get("resolved_read_map") if outer_ctx.extra else None
    # Only actual accesses can resolve definitions. Causal ancestors are persisted
    # separately by the recorder, including those of external and ambiguous runs.
    observed = unit.subtree_read_paths if unit.subtree_read_paths is not None else unit.causal_read_paths
    reads: dict[str, None] = {}
    for raw in observed:
        rel = _safe_relpath(raw) or raw
        reads[rel] = None
        if isinstance(resolved_read_map, Mapping):
            for target in resolved_read_map.get(rel, ()):
                reads[target] = None
    u_reads = tuple(reads)
    # O_RDWR is only a possible write. The recorder has reconciled actual changes.
    candidates = set(unit.written_paths)
    u_writes = tuple(path for path in outer_ctx.write_paths if path in candidates)
    u_extra = dict(outer_ctx.extra)
    u_extra["invocation_cmd"] = outer_ctx.cmd
    if scope is not None:
        u_extra["workspace_scope"] = str(scope)
    outer_reader = outer_ctx.extra.get("read_observed_file")
    if callable(outer_reader):
        allowed = set(reads).union(u_writes)
        u_extra["read_observed_file"] = lambda p: outer_reader(p) if (_safe_relpath(p) or p) in allowed else None
    if unit.stdio_combined:
        u_extra["unit_stdio_combined"] = unit.stdio_combined
    if "explicit_check_unit_ids" not in u_extra and outer_ctx.exec_units:
        derived_ids = extract_explicit_check_unit_ids(outer_ctx.exec_units)
        if derived_ids:
            u_extra["explicit_check_unit_ids"] = derived_ids
    return TestParseContext(
        act_id=outer_ctx.act_id,
        cmd=unit_cmd,
        cwd=unit_cwd,
        exit_code=unit_exit,
        stdout=u_stdout,
        stderr=u_stderr,
        read_paths=u_reads,
        write_paths=u_writes,
        exec_paths=(unit.exec_path,) if unit.exec_path else outer_ctx.exec_paths,
        extra=u_extra,
        exec_units=(unit,),
        has_stdio_capture=outer_ctx.has_stdio_capture,
    )


def _plugin_implements_match_unit(plugin: TestParserPlugin) -> bool:
    fn = getattr(type(plugin), "match_unit", None)
    if fn is None or fn is BaseTestParserPlugin.match_unit:
        return False
    return callable(getattr(plugin, "match_unit", None))


def _plugin_implements_unit_matcher(plugin: TestParserPlugin) -> bool:
    fn_ctx = getattr(type(plugin), "match_unit_in_context", None)
    if (
        fn_ctx is not None
        and fn_ctx is not BaseTestParserPlugin.match_unit_in_context
        and callable(getattr(plugin, "match_unit_in_context", None))
    ):
        return True
    return _plugin_implements_match_unit(plugin)


# ---------------------------------------------------------------------------
# SemanticsPlugin data contracts, delta computation & protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SymbolSpan:
    """A single named language symbol and its 1-based inclusive source line range."""

    name: str
    kind: str
    start_line: int
    end_line: int
    parent: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"symbol name must be non-empty: {self.name!r}")
        if self.start_line < 1:
            raise ValueError(f"start_line must be >= 1: {self.start_line}")
        if self.end_line < self.start_line:
            object.__setattr__(self, "end_line", self.start_line)

    @property
    def line_range(self) -> tuple[int, int]:
        return (self.start_line, self.end_line)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "start_line": self.start_line,
            "end_line": self.end_line,
        }
        if self.parent is not None:
            payload["parent"] = self.parent
        return payload


@dataclass(frozen=True, slots=True)
class SymbolChange:
    """Detailed symbol-level change with old/new 1-based line ranges."""

    name: str
    kind: str
    change: str  # "added" | "modified" | "removed"
    old_range: tuple[int, int] | None = None
    new_range: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "change": self.change,
            "old_range": list(self.old_range) if self.old_range is not None else None,
            "new_range": list(self.new_range) if self.new_range is not None else None,
        }


@dataclass(frozen=True, slots=True)
class SymbolDelta:
    """Semantic symbol delta between two snapshots of a Tier 1 text file."""

    language: str | None = None
    added: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed_lines: str = "+0/-0"
    symbol_ranges: dict[str, tuple[tuple[int, int], ...]] = field(default_factory=dict)
    changes: tuple[SymbolChange, ...] = ()

    @property
    def touched_symbols(self) -> tuple[str, ...]:
        """Ordered deduplicated tuple of all added, modified, and removed symbols."""
        seen: set[str] = set()
        out: list[str] = []
        for name in (*self.added, *self.modified, *self.removed):
            if name not in seen:
                seen.add(name)
                out.append(name)
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "added": list(self.added),
            "modified": list(self.modified),
            "removed": list(self.removed),
            "changed_lines": self.changed_lines,
            "symbol_ranges": {
                name: [list(span) for span in spans] for name, spans in self.symbol_ranges.items()
            },
            "changes": [c.to_dict() for c in self.changes],
        }


@runtime_checkable
class SemanticsPlugin(Protocol):
    """Pluggable language-specific AST/symbol extractor for Tier 1 versions."""

    name: str
    extensions: tuple[str, ...]

    def supports(self, path: str) -> bool:
        """Return True if this plugin handles the given workspace-relative path."""
        ...

    def extract_symbols(self, path: str, text: str) -> tuple[SymbolSpan, ...]:
        """Extract all named symbols with 1-based inclusive line ranges from `text`."""
        ...

    def extract_delta(
        self,
        path: str,
        old_text: str | None,
        new_text: str | None,
    ) -> SymbolDelta:
        """Compute added/modified/removed symbol names and line ranges between snapshots."""
        ...


def decode_utf8_text(data: bytes | None) -> str | None:
    """Decode Tier 1 bytes to UTF-8 text, returning `None` for binary/non-UTF-8 payloads."""
    if data is None:
        return None
    if b"\x00" in data[:8192] or b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _line_diff_info(old_text: str | None, new_text: str | None) -> tuple[str, set[int], set[int]]:
    """Return `(changed_lines_str, old_changed_lines_1based, new_changed_lines_1based)`."""
    old_lines = old_text.splitlines() if old_text else []
    new_lines = new_text.splitlines() if new_text else []
    if old_lines == new_lines:
        return "+0/-0", set(), set()

    matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
    added_count = 0
    removed_count = 0
    old_changed: set[int] = set()
    new_changed: set[int] = set()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag in ("insert", "replace"):
            added_count += j2 - j1
            new_changed.update(range(j1 + 1, j2 + 1))
        if tag in ("delete", "replace"):
            removed_count += i2 - i1
            old_changed.update(range(i1 + 1, i2 + 1))
    return f"+{added_count}/-{removed_count}", old_changed, new_changed


def _group_spans(
    spans: Sequence[SymbolSpan],
) -> tuple[dict[str, list[SymbolSpan]], dict[str, list[tuple[int, int]]]]:
    by_name: dict[str, list[SymbolSpan]] = defaultdict(list)
    children_by_parent: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for sp in spans:
        by_name[sp.name].append(sp)
        if sp.parent:
            children_by_parent[sp.parent].append(sp.line_range)
    return by_name, children_by_parent


def _own_lines_signature(
    lines: Sequence[str],
    spans: Sequence[SymbolSpan],
    child_ranges: Sequence[tuple[int, int]],
) -> tuple[str, ...]:
    """Extract normalized own source lines for a symbol (excluding nested child spans and blank separator lines)."""
    sig: list[str] = []
    n = len(lines)
    for sp in spans:
        s = max(1, sp.start_line)
        e = min(n, sp.end_line)
        for lineno in range(s, e + 1):
            if any(cs <= lineno <= ce for cs, ce in child_ranges):
                continue
            line = lines[lineno - 1]
            if not line.strip():
                continue
            sig.append(line)
    return tuple(sig)


def compute_symbol_delta(
    language: str | None,
    old_text: str | None,
    new_text: str | None,
    old_spans: Sequence[SymbolSpan],
    new_spans: Sequence[SymbolSpan],
) -> SymbolDelta:
    """Compute a `SymbolDelta` from line diffs and old/new `SymbolSpan` sequences."""
    changed_lines, old_changed, new_changed = _line_diff_info(old_text, new_text)
    old_lines = old_text.splitlines() if old_text else []
    new_lines = new_text.splitlines() if new_text else []
    old_by_name, old_children = _group_spans(old_spans)
    new_by_name, new_children = _group_spans(new_spans)

    symbol_ranges: dict[str, tuple[tuple[int, int], ...]] = {
        name: tuple(sp.line_range for sp in items) for name, items in new_by_name.items()
    }

    if not old_changed and not new_changed:
        return SymbolDelta(
            language=language,
            added=(),
            modified=(),
            removed=(),
            changed_lines=changed_lines,
            symbol_ranges=symbol_ranges,
            changes=(),
        )

    added: list[str] = []
    modified: list[str] = []
    removed: list[str] = []
    changes: list[SymbolChange] = []

    for name, items in new_by_name.items():
        if name not in old_by_name:
            added.append(name)
            changes.append(
                SymbolChange(
                    name=name,
                    kind=items[0].kind,
                    change="added",
                    old_range=None,
                    new_range=items[0].line_range,
                )
            )

    for name, items in old_by_name.items():
        if name not in new_by_name:
            removed.append(name)
            changes.append(
                SymbolChange(
                    name=name,
                    kind=items[0].kind,
                    change="removed",
                    old_range=items[0].line_range,
                    new_range=None,
                )
            )

    for name, new_items in new_by_name.items():
        old_items = old_by_name.get(name)
        if old_items is None:
            continue
        old_sig = _own_lines_signature(old_lines, old_items, old_children.get(name, ()))
        new_sig = _own_lines_signature(new_lines, new_items, new_children.get(name, ()))
        if old_sig != new_sig:
            modified.append(name)
            changes.append(
                SymbolChange(
                    name=name,
                    kind=new_items[0].kind,
                    change="modified",
                    old_range=old_items[0].line_range,
                    new_range=new_items[0].line_range,
                )
            )

    return SymbolDelta(
        language=language,
        added=tuple(added),
        modified=tuple(modified),
        removed=tuple(removed),
        changed_lines=changed_lines,
        symbol_ranges=symbol_ranges,
        changes=tuple(changes),
    )


class BaseSemanticsPlugin:
    """Convenience base class implementing suffix matching and `extract_delta`."""

    name: str = "base"
    extensions: tuple[str, ...] = ()

    def supports(self, path: str) -> bool:
        lower = path.lower()
        return any(lower.endswith(ext) for ext in self.extensions)

    def extract_symbols(self, path: str, text: str) -> tuple[SymbolSpan, ...]:  # pragma: no cover - abstract
        return ()

    def extract_delta(
        self,
        path: str,
        old_text: str | None,
        new_text: str | None,
    ) -> SymbolDelta:
        old_spans = self.extract_symbols(path, old_text) if old_text else ()
        new_spans = self.extract_symbols(path, new_text) if new_text else ()
        return compute_symbol_delta(self.name, old_text, new_text, old_spans, new_spans)


# ---------------------------------------------------------------------------
# Fault-isolated PluginRegistry & optional default discovery
# ---------------------------------------------------------------------------


class PluginRegistry:
    """Ordered, fault-isolated registry for optional test-parser and semantics plugins."""

    def __init__(
        self,
        *,
        test_parsers: Sequence[TestParserPlugin] = (),
        semantics_plugins: Sequence[SemanticsPlugin] = (),
    ) -> None:
        self._lock = threading.RLock()
        self._test_parsers: list[TestParserPlugin] = []
        self._semantics_plugins: list[SemanticsPlugin] = []
        for tp in test_parsers:
            self.register_test_parser(tp)
        for sp in semantics_plugins:
            self.register_semantics_plugin(sp)

    def register_test_parser(self, plugin: TestParserPlugin) -> None:
        """Register (or replace by `plugin.name`) a `TestParserPlugin`."""
        with self._lock:
            self._test_parsers = [p for p in self._test_parsers if p.name != plugin.name]
            self._test_parsers.append(plugin)

    def register_semantics_plugin(self, plugin: SemanticsPlugin) -> None:
        """Register (or replace by `plugin.name`) a `SemanticsPlugin`."""
        with self._lock:
            self._semantics_plugins = [p for p in self._semantics_plugins if p.name != plugin.name]
            self._semantics_plugins.append(plugin)

    @property
    def test_parsers(self) -> tuple[TestParserPlugin, ...]:
        with self._lock:
            return tuple(self._test_parsers)

    @property
    def semantics_plugins(self) -> tuple[SemanticsPlugin, ...]:
        with self._lock:
            return tuple(self._semantics_plugins)

    def resolve_read_paths(
        self,
        observed_paths: Iterable[str],
        known_paths: AbstractSet[str],
    ) -> dict[str, tuple[str, ...]]:
        """Map observed runtime artifact paths to managed workspace sources across all test plugins."""
        obs_list = list(observed_paths)
        if not obs_list or not known_paths:
            return {}
        merged: dict[str, list[str]] = {}
        for plugin in self.test_parsers:
            resolver = getattr(plugin, "resolve_read_paths", None)
            if resolver is None:
                continue
            try:
                mapping = resolver(obs_list, known_paths)
            except Exception:
                logger.debug("test parser plugin %s.resolve_read_paths failed", plugin.name, exc_info=True)
                continue
            if not mapping:
                continue
            for src_obs, targets in mapping.items():
                bucket = merged.setdefault(src_obs, [])
                for t in targets:
                    if t in known_paths and t not in bucket:
                        bucket.append(t)
        return {k: tuple(v) for k, v in merged.items() if v}

    def parse_test_activity(self, ctx: TestParseContext) -> TestParseResult | None:
        """Parse test outcomes across OS-level terminal `exec_units` in two passes, falling back to shell matching."""
        parsers = self.test_parsers
        primary_parsers = [p for p in parsers if not getattr(p, "is_fallback_parser", False)]
        fallback_parsers = [p for p in parsers if getattr(p, "is_fallback_parser", False)]

        terminal_units = [u for u in ctx.exec_units if u.is_terminal]
        if terminal_units:
            use_outer_stdio_fallback = (
                not ctx.has_stdio_capture
                and not any(u.stdio_stdout or u.stdio_stderr for u in ctx.exec_units)
            )
            by_id = {u.unit_id: u for u in ctx.exec_units}
            parent_by_id: dict[int, int | None] = {u.unit_id: u.parent_unit_id for u in ctx.exec_units}
            children_by_id: dict[int, list[int]] = defaultdict(list)
            for u in ctx.exec_units:
                if u.parent_unit_id is not None:
                    children_by_id[u.parent_unit_id].append(u.unit_id)

            def _has_matched_ancestor(uid: int, matched: AbstractSet[int]) -> bool:
                cur = parent_by_id.get(uid)
                seen: set[int] = {uid}
                while cur is not None and cur not in seen:
                    if cur in matched:
                        return True
                    seen.add(cur)
                    cur = parent_by_id.get(cur)
                return False

            def _has_matched_descendant(uid: int, matched: AbstractSet[int]) -> bool:
                stack = list(children_by_id.get(uid, ()))
                seen: set[int] = {uid}
                while stack:
                    cur = stack.pop()
                    if cur in seen:
                        continue
                    if cur in matched:
                        return True
                    seen.add(cur)
                    stack.extend(children_by_id.get(cur, ()))
                return False

            # Standalone checks keep their canonical last result per tree.
            # Framework runs also need their unit identity for phase/coverage comparison.
            outcomes: dict[tuple[str, str, str | None, str | None], TestCaseOutcome] = {}
            frameworks_seen: list[str] = []
            claimed_unit_ids: set[int] = set()
            parsed_unit_ids: set[int] = set()

            def _run_unit_pass(
                pass_parsers: Sequence[TestParserPlugin],
                *,
                is_primary: bool,
                check_blocked_tree: bool,
            ) -> None:
                for unit in terminal_units:
                    if check_blocked_tree:
                        blocked = claimed_unit_ids | parsed_unit_ids
                        if (
                            unit.unit_id in blocked
                            or _has_matched_ancestor(unit.unit_id, blocked)
                            or _has_matched_descendant(unit.unit_id, blocked)
                        ):
                            continue
                    for plugin in pass_parsers:
                        if not _plugin_implements_unit_matcher(plugin):
                            continue
                        try:
                            match_ctx_fn = getattr(plugin, "match_unit_in_context", None)
                            is_match = (
                                bool(match_ctx_fn(unit, ctx))
                                if callable(match_ctx_fn)
                                else bool(plugin.match_unit(unit))  # type: ignore[attr-defined]
                            )
                            if not is_match:
                                continue
                            if is_primary:
                                # Hard ownership boundary: once any primary framework recognizes a unit,
                                # fallback parsers must never hijack this unit or its ancestor/descendant subtree.
                                claimed_unit_ids.add(unit.unit_id)
                            unit_ctx = _build_unit_parse_context(
                                unit,
                                ctx,
                                use_outer_stdio_fallback=use_outer_stdio_fallback,
                            )
                            ancestors: list[ExecutionUnitSummary] = []
                            anc_id = unit.parent_unit_id
                            seen_anc: set[int] = {unit.unit_id}
                            while anc_id is not None and anc_id not in seen_anc:
                                seen_anc.add(anc_id)
                                anc_u = by_id.get(anc_id)
                                if anc_u is None:
                                    break
                                ancestors.append(anc_u)
                                anc_id = anc_u.parent_unit_id
                            if ancestors:
                                unit_ctx = replace(
                                    unit_ctx,
                                    extra={**unit_ctx.extra, "parent_units": tuple(ancestors)},
                                )
                            unit_ctx = replace(
                                unit_ctx, child_units=tuple(by_id[uid] for uid in children_by_id.get(unit.unit_id, ()))
                            )
                            parse_unit_fn = getattr(plugin, "parse_unit", None)
                            res = (
                                parse_unit_fn(unit, unit_ctx)
                                if callable(parse_unit_fn)
                                else plugin.parse(unit_ctx)
                            )
                        except Exception:
                            logger.debug(
                                "test parser plugin %s failed on act %s unit u%s",
                                plugin.name,
                                ctx.act_id,
                                unit.unit_id,
                                exc_info=True,
                            )
                            continue
                        if res is not None and res.cases:
                            group_id = f"u{unit.unit_id}"
                            end_ns = unit.ended_ns if unit.ended_ns > 0 else None
                            fw = res.framework or plugin.name
                            if fw not in frameworks_seen:
                                frameworks_seen.append(fw)
                            for case in res.cases:
                                scope = case.workspace_scope or unit_ctx.extra.get("workspace_scope")
                                if ctx.extra.get("workspace_scope") == WorkspaceScope.SNAPSHOT_ISOLATED:
                                    scope = WorkspaceScope.SNAPSHOT_ISOLATED
                                group = case.test_group or group_id
                                key = (case.framework or fw, case.nodeid, scope, group if is_primary else None)
                                outcomes[key] = replace(
                                    case,
                                    test_group=group,
                                    test_ended_ns=case.test_ended_ns if case.test_ended_ns is not None else end_ns,
                                    framework=case.framework or fw,
                                    workspace_scope=scope,
                                )
                            parsed_unit_ids.add(unit.unit_id)
                            break

            # Pass 1: primary framework parsers.
            _run_unit_pass(primary_parsers, is_primary=True, check_blocked_tree=False)

            any_unit_has_argv = any(bool(u.argv) for u in terminal_units)
            primary_claimed_cmd = False
            if not outcomes:
                for plugin in primary_parsers:
                    if any_unit_has_argv and _plugin_implements_unit_matcher(plugin):
                        continue
                    try:
                        if not plugin.matches(ctx):
                            continue
                        primary_claimed_cmd = True
                        result = plugin.parse(ctx)
                        if result is not None and result.cases:
                            return result
                    except Exception:
                        logger.debug(
                            "test parser plugin %s failed on act %s",
                            plugin.name,
                            ctx.act_id,
                            exc_info=True,
                        )
                        continue

            # Pass 2: fallback explicit parsers (skipped when unit/ancestor/descendant already claimed/parsed).
            if not primary_claimed_cmd:
                _run_unit_pass(fallback_parsers, is_primary=False, check_blocked_tree=True)

            if outcomes:
                # An unframed stream cannot be split across competing runners.
                if use_outer_stdio_fallback and len(claimed_unit_ids | parsed_unit_ids) > 1:
                    return None
                return TestParseResult(
                    framework=frameworks_seen[0],
                    act_id=ctx.act_id,
                    cases=tuple(outcomes.values()),
                )

            # Fallback for legacy traces without `argv` or custom plugins that only implement `matches()`.
            if not claimed_unit_ids and not primary_claimed_cmd:
                for plugin in fallback_parsers:
                    if any_unit_has_argv and _plugin_implements_unit_matcher(plugin):
                        continue
                    try:
                        if not plugin.matches(ctx):
                            continue
                        result = plugin.parse(ctx)
                        if result is not None and result.cases:
                            return result
                    except Exception:
                        logger.debug(
                            "test parser plugin %s failed on act %s",
                            plugin.name,
                            ctx.act_id,
                            exc_info=True,
                        )
                        continue
            return None

        primary_claimed = False
        for plugin in primary_parsers:
            try:
                if not plugin.matches(ctx):
                    continue
                primary_claimed = True
                result = plugin.parse(ctx)
                if result is not None and result.cases:
                    return result
            except Exception:
                logger.debug("test parser plugin %s failed on act %s", plugin.name, ctx.act_id, exc_info=True)
                continue
        if primary_claimed:
            return None
        for plugin in fallback_parsers:
            try:
                if not plugin.matches(ctx):
                    continue
                result = plugin.parse(ctx)
                if result is not None and result.cases:
                    return result
            except Exception:
                logger.debug("test parser plugin %s failed on act %s", plugin.name, ctx.act_id, exc_info=True)
                continue
        return None

    def find_semantics_plugin(self, path: str) -> SemanticsPlugin | None:
        """Return the first registered `SemanticsPlugin` supporting `path`, or `None`."""
        for plugin in self.semantics_plugins:
            try:
                if plugin.supports(path):
                    return plugin
            except Exception:
                logger.debug("semantics plugin %s.supports failed for %s", plugin.name, path, exc_info=True)
                continue
        return None

    def extract_semantics_text(
        self,
        path: str,
        old_text: str | None,
        new_text: str | None,
    ) -> SymbolDelta:
        """Compute `SymbolDelta` for UTF-8 text using a matching plugin or line-only fallback."""
        plugin = self.find_semantics_plugin(path)
        if plugin is not None:
            try:
                return plugin.extract_delta(path, old_text, new_text)
            except Exception:
                logger.debug("semantics plugin %s failed on %s", plugin.name, path, exc_info=True)
        changed_lines, _, _ = _line_diff_info(old_text, new_text)
        return SymbolDelta(language=None, changed_lines=changed_lines)

    def extract_semantics_bytes(
        self,
        path: str,
        old_bytes: bytes | None,
        new_bytes: bytes | None,
    ) -> SymbolDelta:
        """Compute `SymbolDelta` for raw file snapshots, handling binary files safely."""
        if old_bytes is None and new_bytes is None:
            return SymbolDelta(language=None, changed_lines="+0/-0")
        old_text = decode_utf8_text(old_bytes) if old_bytes is not None else None
        new_text = decode_utf8_text(new_bytes) if new_bytes is not None else None
        if (old_bytes is not None and old_text is None) or (new_bytes is not None and new_text is None):
            return SymbolDelta(language=None, changed_lines="binary")
        return self.extract_semantics_text(path, old_text, new_text)


_DEFAULT_REGISTRY_LOCK = threading.RLock()
_DEFAULT_REGISTRY: PluginRegistry | None = None


def get_default_registry(*, auto_discover: bool = True) -> PluginRegistry:
    """Return the process-wide default `PluginRegistry`.

    When `auto_discover=True` and the optional `pf_plugins` package is importable,
    its built-in ecosystem plugins are registered lazily without introducing a hard
    dependency from `pf_core` to `pf_plugins`.
    """
    global _DEFAULT_REGISTRY
    with _DEFAULT_REGISTRY_LOCK:
        if _DEFAULT_REGISTRY is not None:
            return _DEFAULT_REGISTRY
        reg = PluginRegistry()
        if auto_discover:
            try:
                mod = importlib.import_module("pf_plugins")
                register_fn = getattr(mod, "register_default_plugins", None)
                if callable(register_fn):
                    register_fn(reg)
            except ImportError:
                pass
            except Exception:
                logger.debug("optional pf_plugins auto-discovery failed", exc_info=True)
        _DEFAULT_REGISTRY = reg
        return _DEFAULT_REGISTRY


def set_default_registry(registry: PluginRegistry | None) -> None:
    """Override or reset (`None`) the process-wide default `PluginRegistry`."""
    global _DEFAULT_REGISTRY
    with _DEFAULT_REGISTRY_LOCK:
        _DEFAULT_REGISTRY = registry
