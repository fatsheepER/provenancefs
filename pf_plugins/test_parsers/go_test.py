"""Go test (`go test`) parser plugin supporting `-v`, `-json`, and package-summary output.

Resolves Go test case definition files (`unique_build_resolved`) strictly from observed
workspace read/build files (`go.mod` + `*_test.go`) without hardcoding any language rules
inside `pf_core/`:
- Maps Go package import paths to workspace directories using observed `go.mod` module
  declarations (supporting multi-module repos and same-name packages in distinct directories).
- Strips Go comments and string/rune literals before extracting top-level `func Test*` /
  `Benchmark*` / `Fuzz*` / `Example*` declarations (ignoring methods with receivers).
- Maps subtests (`TestFoo/sub1/sub2`) to their top-level root function (`TestFoo`).
- Evaluates `//go:build`, legacy `// +build`, and Go GOOS/GOARCH filename constraints with
  3-valued Kleene logic (`True` / `False` / `Unknown`).
- Leaves `file_path=None, definition_resolution="unknown"` whenever resolution is ambiguous
  (multi-file match, same-name package tie), uncertain (unknown build tag such as `cgo` or
  `go1.xx`), dynamic/generated, suite-level, or executed in a foreign tree.
"""

from __future__ import annotations

import hashlib
import json
import platform
import posixpath
import re
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from pf_core.contracts import DefinitionResolution, WorkspaceScope, normalize_relpath
from pf_core.plugin_api import (
    BaseTestParserPlugin,
    TestCaseOutcome,
    TestCaseStatus,
    TestParseContext,
    TestParseResult,
    Verification,
    clean_message_head,
)
from pf_core.shell_syntax import ShellSegment, resolve_shell_command_env

if TYPE_CHECKING:
    from pf_core.observer import ExecutionUnitSummary

from ._cmd_utils import (
    fold_test_cases,
    is_foreign_workspace_scope,
    is_standard_system_or_runtime_path,
    make_case,
    parse_duration_ms,
    runtime_prefixes_from_unit,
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
_GO_NO_FILES = re.compile(r"^\?\s+(\S+)\s+\[no test files\]$")
_GO_BUILD_FAILED = re.compile(r"^FAIL\s+(\S+)\s+\[build failed\]$")
_GO_FAIL_FILE_LINE_RE = re.compile(r"^\s*(?P<file>[^\s:]+\.go):\d+:\s*(?P<msg>.+)$")
_GO_MOD_MODULE_RE = re.compile(r'^\s*module\s+(?:"([^"]+)"|([^\s/]+(?:/[^\s]+)*))')
_GO_PACKAGE_DECL_RE = re.compile(r"^\s*package\s+([A-Za-z_][A-Za-z0-9_]*)\b", re.MULTILINE)
_GO_TOP_TEST_FUNC_RE = re.compile(
    r"^\s*func\s+(?P<name>(?:Test|Benchmark|Fuzz|Example)[A-Za-z0-9_]*)\s*\(",
    re.MULTILINE,
)
_GO_TAG_TOKEN_RE = re.compile(r"&&|\|\||!|\(|\)|[A-Za-z0-9_.\-]+")
_GO_VERSION_TAG_RE = re.compile(r"^go1\.\d+$")

_KNOWN_GOOS = frozenset(
    {
        "aix",
        "android",
        "darwin",
        "dragonfly",
        "freebsd",
        "hurd",
        "illumos",
        "ios",
        "js",
        "linux",
        "netbsd",
        "openbsd",
        "plan9",
        "solaris",
        "wasip1",
        "windows",
        "zos",
    }
)
_UNIX_GOOS = frozenset(
    {
        "aix",
        "android",
        "darwin",
        "dragonfly",
        "freebsd",
        "hurd",
        "illumos",
        "ios",
        "linux",
        "netbsd",
        "openbsd",
        "solaris",
    }
)
_KNOWN_GOARCH = frozenset(
    {
        "386",
        "amd64",
        "arm",
        "arm64",
        "loong64",
        "mips",
        "mips64",
        "mips64le",
        "mipsle",
        "ppc64",
        "ppc64le",
        "riscv64",
        "s390x",
        "sparc64",
        "wasm",
    }
)
_UNCERTAIN_BUILD_TAGS = frozenset(
    {
        "asan",
        "boringcrypto",
        "cgo",
        "gc",
        "gccgo",
        "msan",
        "netgo",
        "osusergo",
        "purego",
        "timetzdata",
        "tinygo",
    }
)


def _default_host_goos() -> str | None:
    plat = sys.platform.lower()
    if plat.startswith("linux"):
        return "linux"
    if plat == "darwin":
        return "darwin"
    if plat in ("win32", "cygwin", "msys"):
        return "windows"
    if plat.startswith("freebsd"):
        return "freebsd"
    return None


def _default_host_goarch() -> str | None:
    mach = platform.machine().lower()
    mapping = {
        "x86_64": "amd64",
        "amd64": "amd64",
        "aarch64": "arm64",
        "arm64": "arm64",
        "i386": "386",
        "i686": "386",
        "armv7l": "arm",
        "riscv64": "riscv64",
        "ppc64le": "ppc64le",
        "s390x": "s390x",
    }
    return mapping.get(mach)


@dataclass(frozen=True, slots=True)
class _GoBuildConfig:
    tags: frozenset[str]
    goos: str | None
    goarch: str | None
    race: bool
    cgo_enabled: bool | None
    uncertain: bool = False


_GO_RELEVANT_ENV = frozenset(
    {
        "GOOS",
        "GOARCH",
        "CGO_ENABLED",
        "GOFLAGS",
        "GOEXPERIMENT",
        "GOWORK",
        "GOENV",
    }
)
_TRANSPARENT_WRAPPERS = frozenset({"env", "exec", "timeout", "pf", "pf-trace"})
_SHELL_NAMES = frozenset({"sh", "bash", "dash", "zsh"})


def _extract_inline_shell_script(unit: ExecutionUnitSummary) -> str | None:
    """Return the inline `-c` script string if `unit` is a `sh/bash/dash/zsh -c ...` invocation."""
    exe = PurePosixPath(unit.exec_path).name.lower() if unit.exec_path else ""
    if exe not in _SHELL_NAMES or len(unit.argv) < 3:
        return None
    i = 1
    while i < len(unit.argv):
        arg = unit.argv[i]
        if arg in ("-", "--") or not arg.startswith("-"):
            return None
        if arg == "-o" and i + 1 < len(unit.argv):
            i += 2
            continue
        body = arg[1:]
        if body and set(body) <= {"c", "l", "e", "x", "u", "v"}:
            if "c" in body:
                return unit.argv[i + 1] if i + 1 < len(unit.argv) else None
            i += 1
            continue
        return None
    return None


def _has_opaque_wrapper_parent(ctx: TestParseContext) -> bool:
    """Return True if an ancestor process is a script or non-transparent wrapper (e.g. `sh run.sh`, `make`)."""
    parents = ctx.extra.get("parent_units") if ctx.extra else None
    if not isinstance(parents, Sequence):
        return False
    for parent in parents:
        exe = PurePosixPath(getattr(parent, "exec_path", "") or "").name.lower()
        if not exe or exe in _TRANSPARENT_WRAPPERS:
            continue
        if exe in _SHELL_NAMES:
            if _extract_inline_shell_script(parent) is not None:
                continue
            return True
        return True
    return False


def _extract_go_env_and_args(
    ctx: TestParseContext,
    *,
    unit: ExecutionUnitSummary | None = None,
) -> tuple[dict[str, str], list[str]]:
    env_map: dict[str, str] = {}
    if ctx.extra and isinstance(ctx.extra.get("go_env"), Mapping):
        for k, v in ctx.extra["go_env"].items():  # type: ignore[union-attr]
            env_map[str(k)] = str(v)

    def _matches_go_segment(seg: ShellSegment) -> bool:
        if not seg.cmd_name or seg.cmd_name.lower() != "go":
            return False
        if unit is not None and unit.argv and tuple(seg.args) != tuple(unit.argv[1:]):
            return False
        return _test_args([seg.cmd_name, *seg.args])[1] is not None

    # Resolve effective env bindings from the nearest visible shell invocation (direct command or ancestor `-c`).
    # When `unit` is present, `ctx.cmd` is synthesized from `unit.argv` and must NOT mask wrapper invocations.
    cmd_sources: list[str] = []
    if ctx.extra:
        parents = ctx.extra.get("parent_units")
        if isinstance(parents, Sequence):
            for parent in parents:
                script = _extract_inline_shell_script(parent)
                if script and script.strip():
                    cmd_sources.append(script)
        inv_cmd = ctx.extra.get("invocation_cmd")
        if isinstance(inv_cmd, str) and inv_cmd.strip() and inv_cmd not in cmd_sources:
            cmd_sources.append(inv_cmd)
    if unit is None and ctx.cmd and ctx.cmd.strip() and ctx.cmd not in cmd_sources:
        cmd_sources.append(ctx.cmd)

    resolved_any = False
    for raw_cmd in cmd_sources:
        res = resolve_shell_command_env(
            raw_cmd,
            env_keys=_GO_RELEVANT_ENV,
            match_segment=_matches_go_segment,
        )
        if res.matched_count > 0:
            resolved_any = True
            if res.uncertain:
                env_map["uncertain"] = "1"
            else:
                for k, v in res.env.items():
                    env_map.setdefault(k, v)
            break
        if res.uncertain or res.saw_relevant_env or res.has_opaque_shell:
            env_map["uncertain"] = "1"
            resolved_any = True
            break

    if not resolved_any and unit is not None and _has_opaque_wrapper_parent(ctx):
        env_map["uncertain"] = "1"

    if unit is not None and unit.argv:
        _, args = _test_args(unit.argv)
        if args is not None:
            return env_map, args

    for toks in split_command_segments(ctx.cmd):
        if len(toks) >= 2 and PurePosixPath(toks[0]).name.lower() == "go" and toks[1] == "test":
            return env_map, list(toks[2:])
    return env_map, []


def _parse_go_build_config(
    ctx: TestParseContext,
    *,
    unit: ExecutionUnitSummary | None = None,
) -> _GoBuildConfig:
    env_map, args = _extract_go_env_and_args(ctx, unit=unit)
    tags: set[str] = set()
    race = False

    def _consume_flags(flag_seq: Sequence[str]) -> None:
        nonlocal race
        i = 0
        n = len(flag_seq)
        while i < n:
            tok = flag_seq[i]
            if tok == "--":
                break
            if tok in ("-tags", "--tags") and i + 1 < n:
                raw_tags = flag_seq[i + 1]
                for part in re.split(r"[\s,]+", raw_tags.strip()):
                    if part:
                        tags.add(part)
                i += 2
                continue
            if tok.startswith(("-tags=", "--tags=")):
                raw_tags = tok.split("=", 1)[1]
                for part in re.split(r"[\s,]+", raw_tags.strip()):
                    if part:
                        tags.add(part)
                i += 1
                continue
            if tok in ("-race", "--race") or tok in ("-race=true", "--race=true", "-race=1", "--race=1"):
                race = True
            i += 1

    goflags_raw = env_map.get("GOFLAGS")
    if goflags_raw:
        try:
            _consume_flags(shlex.split(goflags_raw))
        except ValueError:
            _consume_flags(goflags_raw.split())
    _consume_flags(args)

    goos = env_map.get("GOOS") or _default_host_goos()
    goarch = env_map.get("GOARCH") or _default_host_goarch()
    cgo_raw = env_map.get("CGO_ENABLED")
    cgo_enabled: bool | None = None
    if cgo_raw == "1":
        cgo_enabled = True
    elif cgo_raw == "0":
        cgo_enabled = False
    return _GoBuildConfig(
        tags=frozenset(tags),
        goos=goos.lower() if goos else None,
        goarch=goarch.lower() if goarch else None,
        race=race,
        cgo_enabled=cgo_enabled,
        uncertain="uncertain" in env_map,
    )


def _kleene_not(v: bool | None) -> bool | None:
    return None if v is None else (not v)


def _kleene_and(a: bool | None, b: bool | None) -> bool | None:
    if a is False or b is False:
        return False
    if a is True and b is True:
        return True
    return None


def _kleene_or(a: bool | None, b: bool | None) -> bool | None:
    if a is True or b is True:
        return True
    if a is False and b is False:
        return False
    return None


def _eval_go_build_tag(tag: str, cfg: _GoBuildConfig) -> bool | None:
    if cfg.uncertain:
        return None
    if tag in cfg.tags:
        return True
    if tag == "race":
        return cfg.race
    if tag == "cgo":
        return cfg.cgo_enabled
    if _GO_VERSION_TAG_RE.fullmatch(tag):
        return None
    if tag in _UNCERTAIN_BUILD_TAGS:
        return None
    if tag == "unix":
        if cfg.goos is None:
            return None
        return cfg.goos in _UNIX_GOOS
    if tag in _KNOWN_GOOS:
        if cfg.goos is None:
            return None
        return tag == cfg.goos
    if tag in _KNOWN_GOARCH:
        if cfg.goarch is None:
            return None
        return tag == cfg.goarch
    return False


def _eval_go_build_expr(expr: str, cfg: _GoBuildConfig) -> bool | None:
    """Evaluate a `//go:build` boolean expression under 3-valued Kleene logic."""
    tokens = _GO_TAG_TOKEN_RE.findall(expr)
    if not tokens:
        return None
    # Reject malformed/unmatched input characters outside valid expression syntax.
    if _GO_TAG_TOKEN_RE.sub("", expr).strip():
        return None
    pos = 0

    def _parse_or() -> bool | None:
        nonlocal pos
        left = _parse_and()
        while pos < len(tokens) and tokens[pos] == "||":
            pos += 1
            right = _parse_and()
            left = _kleene_or(left, right)
        return left

    def _parse_and() -> bool | None:
        nonlocal pos
        left = _parse_unary()
        while pos < len(tokens) and tokens[pos] == "&&":
            pos += 1
            right = _parse_unary()
            left = _kleene_and(left, right)
        return left

    def _parse_unary() -> bool | None:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("unexpected end of go:build expr")
        tok = tokens[pos]
        if tok == "!":
            pos += 1
            return _kleene_not(_parse_unary())
        if tok == "(":
            pos += 1
            val = _parse_or()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("unclosed parenthesis")
            pos += 1
            return val
        if tok in ("&&", "||", ")"):
            raise ValueError(f"unexpected token {tok}")
        pos += 1
        return _eval_go_build_tag(tok, cfg)

    try:
        res = _parse_or()
    except ValueError:
        return None
    if pos != len(tokens):
        return None
    return res


def _eval_legacy_plus_build(lines: Sequence[str], cfg: _GoBuildConfig) -> bool | None:
    """Evaluate legacy `// +build` lines (multiple lines are ANDed; spaces OR; commas AND)."""
    overall: bool | None = True
    for line in lines:
        clauses = line.strip().split()
        if not clauses:
            continue
        line_val: bool | None = False
        for clause in clauses:
            clause_val: bool | None = True
            for term in clause.split(","):
                t = term.strip()
                if not t:
                    continue
                neg = False
                while t.startswith("!"):
                    neg = not neg
                    t = t[1:]
                if not t:
                    return None
                tv = _eval_go_build_tag(t, cfg)
                if neg:
                    tv = _kleene_not(tv)
                clause_val = _kleene_and(clause_val, tv)
            line_val = _kleene_or(line_val, clause_val)
        overall = _kleene_and(overall, line_val)
    return overall


def _eval_go_filename_constraints(relpath: str, cfg: _GoBuildConfig) -> bool | None:
    """Evaluate Go's `*_GOOS_test.go`, `*_GOARCH_test.go`, `*_GOOS_GOARCH_test.go` suffix rules."""
    name = PurePosixPath(relpath).name
    if not name.endswith("_test.go"):
        return False
    stem = name[: -len("_test.go")]
    parts = stem.split("_")
    if len(parts) < 2:
        return True
    last = parts[-1]
    if len(parts) >= 3 and parts[-2] in _KNOWN_GOOS and last in _KNOWN_GOARCH:
        return _kleene_and(
            _eval_go_build_tag(parts[-2], cfg),
            _eval_go_build_tag(last, cfg),
        )
    if last in _KNOWN_GOOS:
        return _eval_go_build_tag(last, cfg)
    if last in _KNOWN_GOARCH:
        return _eval_go_build_tag(last, cfg)
    return True


def _eval_go_file_build_constraints(relpath: str, text: str, cfg: _GoBuildConfig) -> bool | None:
    """Return `True` (included), `False` (excluded), or `None` (uncertain build condition)."""
    file_val = _eval_go_filename_constraints(relpath, cfg)
    if file_val is False:
        return False

    go_build_exprs: list[str] = []
    plus_build_lines: list[str] = []
    in_block_comment = False
    # Build constraints only appear before the `package` clause (and before any non-comment code).
    for raw_line in text.splitlines():
        rest = raw_line.strip()
        if not rest:
            continue
        while rest:
            if in_block_comment:
                end_idx = rest.find("*/")
                if end_idx == -1:
                    rest = ""
                    break
                in_block_comment = False
                rest = rest[end_idx + 2 :].strip()
                continue
            if rest.startswith("/*"):
                end_idx = rest.find("*/", 2)
                if end_idx == -1:
                    in_block_comment = True
                    rest = ""
                    break
                rest = rest[end_idx + 2 :].strip()
                continue
            break
        if not rest:
            continue
        if rest.startswith("//"):
            if rest.startswith("//go:build"):
                expr_part = rest[len("//go:build") :]
                if not expr_part or expr_part[0].isspace():
                    go_build_exprs.append(expr_part.strip())
            elif rest.startswith("// +build"):
                expr_part = rest[len("// +build") :]
                if not expr_part or expr_part[0].isspace():
                    plus_build_lines.append(expr_part.strip())
            continue
        break

    if len(go_build_exprs) > 1:
        return None
    if go_build_exprs:
        header_val = _eval_go_build_expr(go_build_exprs[0], cfg)
    elif plus_build_lines:
        header_val = _eval_legacy_plus_build(plus_build_lines, cfg)
    else:
        header_val = True
    return _kleene_and(file_val, header_val)


def _strip_go_comments_and_strings(text: str) -> str:
    """Replace Go comments and string/rune literals with spaces, preserving newlines."""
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
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            out.append(" ")
            continue
        if ch == "`":
            i += 1
            while i < n and text[i] != "`":
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 1)
            out.append(" ")
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                if c == "\n":
                    out.append("\n")
                i += 1
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_go_mod_module(text: str) -> str | None:
    for raw_line in text.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        m = _GO_MOD_MODULE_RE.match(line)
        if m:
            mod = (m.group(1) or m.group(2) or "").strip()
            if mod:
                return mod
    return None


@dataclass(frozen=True, slots=True)
class _ParsedGoTestFile:
    relpath: str
    dir_path: str
    package_name: str
    build_included: bool | None
    test_funcs: frozenset[str]


class _GoDefinitionResolver:
    """Resolve Go test definitions strictly from observed read/build workspace files."""

    def __init__(
        self,
        observed_paths: Sequence[str],
        read_observed_file: Callable[[str], str | None] | None,
        cfg: _GoBuildConfig,
    ) -> None:
        self._read_file = read_observed_file
        self._cfg = cfg
        self._modules: list[tuple[str, str]] = []  # (mod_dir, mod_path)
        self._test_files_by_dir: dict[str, list[str]] = {}
        self._all_test_files: list[str] = []
        self._parsed_cache: dict[str, _ParsedGoTestFile | None] = {}
        self._initialized = False
        self._observed_paths = tuple(observed_paths)

    def _ensure_indexed(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        if self._read_file is None:
            return

        seen: set[str] = set()
        for raw in self._observed_paths:
            try:
                rel = normalize_relpath(raw)
            except ValueError:
                continue
            if rel in seen:
                continue
            seen.add(rel)
            p = PurePosixPath(rel)
            parent = "" if str(p.parent) == "." else p.parent.as_posix()
            if p.name == "go.mod":
                text = self._read_file(rel)
                if text:
                    mod = _parse_go_mod_module(text)
                    if mod:
                        self._modules.append((parent, mod))
            elif p.name.endswith("_test.go"):
                self._test_files_by_dir.setdefault(parent, []).append(rel)
                self._all_test_files.append(rel)

    def _parse_test_file(self, relpath: str) -> _ParsedGoTestFile | None:
        if relpath in self._parsed_cache:
            return self._parsed_cache[relpath]
        if self._read_file is None:
            self._parsed_cache[relpath] = None
            return None
        text = self._read_file(relpath)
        if text is None:
            self._parsed_cache[relpath] = None
            return None
        build_val = _eval_go_file_build_constraints(relpath, text, self._cfg)
        stripped = _strip_go_comments_and_strings(text)
        m_pkg = _GO_PACKAGE_DECL_RE.search(stripped)
        if m_pkg is None:
            self._parsed_cache[relpath] = None
            return None
        funcs = frozenset(m.group("name") for m in _GO_TOP_TEST_FUNC_RE.finditer(stripped))
        parent = PurePosixPath(relpath).parent
        dir_path = "" if str(parent) == "." else parent.as_posix()
        parsed = _ParsedGoTestFile(
            relpath=relpath,
            dir_path=dir_path,
            package_name=m_pkg.group(1),
            build_included=build_val,
            test_funcs=funcs,
        )
        self._parsed_cache[relpath] = parsed
        return parsed

    def package_inputs(self, pkg: str) -> tuple[str, tuple[str, ...]] | None:
        """Require a unique, actually opened module and package, never a suffix guess."""
        self._ensure_indexed()
        matches = []
        for root, module in self._modules:
            if pkg != module and not pkg.startswith(module + "/"):
                continue
            directory = posixpath.normpath(posixpath.join(root, pkg[len(module) :].lstrip("/")))
            sources = sorted(
                p for p in self._observed_paths if p.endswith(".go") and (posixpath.dirname(p) or ".") == directory
            )
            if sources:
                matches.append((directory, (posixpath.join(root, "go.mod"), *sources)))
        return matches[0] if len(matches) == 1 else None

    def _candidate_dirs_for_pkg(self, pkg: str) -> list[str]:
        self._ensure_indexed()
        if not self._all_test_files:
            return []

        if pkg in ("command-line-arguments", "."):
            return sorted(self._test_files_by_dir)

        if not pkg:
            return []

        # 1. Exact module-prefix match from observed `go.mod` files.
        matched_mods: list[tuple[int, str]] = []
        for mod_dir, mod_path in self._modules:
            if pkg == mod_path:
                cand_dir = mod_dir
                matched_mods.append((len(mod_path), cand_dir))
            elif pkg.startswith(mod_path + "/"):
                suffix = pkg[len(mod_path) + 1 :]
                cand_dir = posixpath.normpath(posixpath.join(mod_dir, suffix)) if mod_dir else posixpath.normpath(suffix)
                if cand_dir == ".":
                    cand_dir = ""
                matched_mods.append((len(mod_path), cand_dir))

        if matched_mods:
            best_len = max(m[0] for m in matched_mods)
            return sorted({d for length, d in matched_mods if length == best_len and d in self._test_files_by_dir})

        # 2. If no `go.mod` was observed, only match non-empty dirs that are an exact path suffix of `pkg`.
        if not self._modules:
            suffix_dirs = [
                d
                for d in self._test_files_by_dir
                if d and (pkg == d or pkg.endswith("/" + d))
            ]
            if suffix_dirs:
                best_len = max(len(d) for d in suffix_dirs)
                return sorted(d for d in suffix_dirs if len(d) == best_len)

        return []

    def resolve(self, pkg: str | None, test_name: str) -> tuple[str | None, str]:
        """Resolve `(file_path, definition_resolution)` for a Go test or subtest."""
        if self._read_file is None or not test_name:
            return None, str(DefinitionResolution.UNKNOWN)
        top_name = test_name.split("/", 1)[0].strip()
        if not top_name:
            return None, str(DefinitionResolution.UNKNOWN)

        cand_dirs = self._candidate_dirs_for_pkg(pkg or "")
        if not cand_dirs:
            return None, str(DefinitionResolution.UNKNOWN)

        true_matches: list[str] = []
        unknown_matches: list[str] = []
        for d in cand_dirs:
            for relpath in sorted(self._test_files_by_dir.get(d, ())):
                parsed = self._parse_test_file(relpath)
                if parsed is None:
                    continue
                if parsed.build_included is False:
                    continue
                if top_name not in parsed.test_funcs:
                    continue
                if parsed.build_included is True:
                    true_matches.append(relpath)
                else:
                    unknown_matches.append(relpath)

        if len(true_matches) == 1 and not unknown_matches:
            return true_matches[0], str(DefinitionResolution.UNIQUE_BUILD_RESOLVED)
        return None, str(DefinitionResolution.UNKNOWN)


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


def _test_args(argv: Sequence[str]) -> tuple[str | None, list[str] | None]:
    """Accept Go's global or subcommand -C, which must be the first flag."""
    args = list(argv[1:])
    change = None
    for before in (True, False):
        if args[:1] == ["-C"] and len(args) >= 2:
            change = args[1]
            args = args[2:]
        elif args and args[0].startswith("-C="):
            change = args.pop(0)[3:]
        if before and (not args or args.pop(0) != "test"):
            return None, None
    return change, args


def _target_context(ctx: TestParseContext, unit: ExecutionUnitSummary) -> TestParseContext:
    change, args = _test_args(unit.argv)
    root = ctx.extra.get("workspace_root")
    if ctx.extra.get("workspace_scope") == WorkspaceScope.SNAPSHOT_ISOLATED:
        return ctx
    if not root:
        return ctx
    cwd = posixpath.normpath(posixpath.join(str(root), ctx.cwd, change or "."))
    tree = PurePosixPath(str(root))
    scope = ctx.extra.get("workspace_scope")
    if not PurePosixPath(cwd).is_relative_to(tree):
        scope = WorkspaceScope.UNKNOWN if ctx.read_paths else WorkspaceScope.FOREIGN_TREE
    elif change:
        scope = WorkspaceScope.IN_TREE if ctx.read_paths else WorkspaceScope.UNKNOWN
    # File lists and overlays can mix implementations from multiple projects.
    for arg in args or ():
        if arg.startswith(("-overlay=", "--overlay=")) or arg in ("-overlay", "--overlay"):
            scope = WorkspaceScope.UNKNOWN
        if arg.startswith(("/", "../")):
            path = PurePosixPath(posixpath.normpath(posixpath.join(cwd, arg)))
            if not path.is_relative_to(tree):
                scope = WorkspaceScope.UNKNOWN if ctx.read_paths else WorkspaceScope.FOREIGN_TREE
    # External .go source reads outside GOROOT/system/GOMODCACHE indicate mixed external code
    # (e.g. `go.mod` local `replace` or `GOWORK` pointing to another workspace).
    if scope == WorkspaceScope.IN_TREE and unit.subtree_external_read_paths is not None:
        rt_prefixes = runtime_prefixes_from_unit(unit)
        for raw_ext in unit.subtree_external_read_paths:
            if raw_ext.endswith(".go") and not is_standard_system_or_runtime_path(
                raw_ext,
                runtime_prefixes=rt_prefixes,
                pkg_part_pairs=(("pkg", "mod"),),
            ):
                scope = WorkspaceScope.UNKNOWN
                break
    return replace(ctx, extra={**ctx.extra, "workspace_scope": scope})


def _package_evidence(
    ctx: TestParseContext,
    unit: ExecutionUnitSummary | None,
    resolver: _GoDefinitionResolver | None,
    pkg: str,
    execution: str,
    failed: bool,
) -> TestCaseOutcome:
    target = resolver.package_inputs(pkg) if resolver else None
    scope = ctx.extra.get("workspace_scope")
    cfg = _parse_go_build_config(ctx, unit=unit)
    env, args = _extract_go_env_and_args(ctx, unit=unit)
    checks: set[str] = set()
    inputs: tuple[str, ...] = ()
    conditions = None
    if (
        target
        and unit
        and unit.effective_exit_code in (0, 1)
        and not unit.signal
        and (not failed or unit.exit_code == 1)
    ):
        directory, inputs = target
        # A package summary alone cannot attest that a particular checker ran.
        # Bind child tool invocations to this Go process and this package only.
        for child in ctx.child_units:
            argv = child.argv
            if not argv or child.signal or child.effective_exit_code != int(failed):
                continue
            tool = PurePosixPath(child.exec_path).name
            if tool == "vet" and child.cwd == directory and argv[-1].endswith(".cfg"):
                checks.add(" ".join((child.exec_path, *argv[1:-1])))
                if not failed:
                    checks.add("compile")
            if tool == "compile" and "-p" in argv and argv[argv.index("-p") + 1 :][:1] == (pkg,):
                checks.add("compile")
        # Avoid persisting arbitrary flag values or process environment data.
        flags = []
        tokens = iter(args)
        for flag in tokens:
            if not flag.startswith("-") or flag in ("-v", "-json") or flag.startswith(("-count=", "-timeout=")):
                continue
            flags.append(flag)
            if flag.lstrip("-") in {
                "tags",
                "mod",
                "modfile",
                "compiler",
                "gcflags",
                "asmflags",
                "ldflags",
                "vet",
                "toolexec",
                "buildmode",
                "pkgdir",
                "pgo",
            }:
                flags.append(next(tokens, ""))
        extra_env_digest = (
            hashlib.sha256(
                json.dumps(
                    [
                        [k, env[k]]
                        for k in sorted(env)
                        if k in ("GOFLAGS", "GOEXPERIMENT", "GOWORK", "GOENV")
                    ]
                ).encode()
            ).hexdigest()
            if any(k in env for k in ("GOFLAGS", "GOEXPERIMENT", "GOWORK", "GOENV"))
            else None
        )
        flag_key = (
            hashlib.sha256(json.dumps([flags, extra_env_digest]).encode()).hexdigest()
            if flags or extra_env_digest
            else None
        )
        if "uncertain" not in env and checks and cfg.goos and cfg.goarch and execution != "cached":
            conditions = json.dumps(
                [
                    directory,
                    unit.exec_realpath or unit.exec_path,
                    cfg.goos,
                    cfg.goarch,
                    cfg.cgo_enabled,
                    sorted(cfg.tags),
                    flag_key,
                ],
                separators=(",", ":"),
            )
    return TestCaseOutcome(
        nodeid=f"build {pkg}",
        scope="build",
        workspace_scope=scope,
        status=TestCaseStatus.FAIL if failed else TestCaseStatus.PASS,
        verification=Verification(conditions, tuple(sorted(checks)), inputs, execution),
    )


def _parse_go_json(
    text: str,
    *,
    pkg_complete: bool = False,
    resolver: _GoDefinitionResolver | None = None,
    packages: dict[str, str],
) -> list[TestCaseOutcome]:
    outputs: dict[tuple[str, str], list[str]] = {}
    cases: list[TestCaseOutcome] = []
    parsed_any_json = False
    summaries: dict[str, str] = {}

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
            if not pkg:
                continue
            line = str(ev.get("Output") or "").strip()
            if action == "output":
                match = _GO_NO_FILES.fullmatch(line)
                if match and match[1] == pkg:
                    summaries[pkg] = "no_test_files"
                elif (match := _GO_BUILD_FAILED.fullmatch(line)) and match[1] == pkg:
                    summaries[pkg] = "build_failed"
                elif (match := _GO_PKG_SUMMARY_RE.match(line)) and match["pkg"] == pkg:
                    summaries[pkg] = "cached" if "(cached)" in line else "package"
            elif action == "skip" and summaries.get(pkg) == "no_test_files":
                packages[pkg] = "no_test_files"
            elif action == "fail" and (ev.get("FailedBuild") or summaries.get(pkg) == "build_failed"):
                packages[pkg] = "build_failed"
            elif action in ("pass", "fail") and summaries.get(pkg) in ("package", "cached"):
                packages[pkg] = summaries[pkg]
            continue
        key = (pkg, test_name)
        if action == "output":
            out_line = str(ev.get("Output") or "").strip()
            if out_line and not out_line.startswith(
                ("=== RUN", "--- PASS", "--- FAIL", "--- SKIP", "=== PAUSE", "=== CONT")
            ):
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
            fp, def_res = (
                resolver.resolve(pkg or None, test_name)
                if resolver is not None
                else (None, str(DefinitionResolution.UNKNOWN))
            )
            cases.append(
                make_case(
                    nodeid,
                    status,
                    duration_ms=dur_ms,
                    message_head=msg,
                    file_path=fp,
                    file_complete=bool(pkg_complete and pkg),
                    scope="case",
                    suite_key=pkg or None,
                    definition_resolution=def_res,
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
            _, rest = _test_args(toks)
            if base != "go" or rest is None:
                continue
            if all(not (tok in _GO_SKIP_FLAGS or tok.startswith("-list=")) for tok in rest):
                return True
        return False

    def match_unit(self, unit: ExecutionUnitSummary) -> bool:
        if not unit.exec_path:
            return False
        base = PurePosixPath(unit.exec_path).name.lower()
        if base != "go":
            return False
        _, rest = _test_args(unit.argv)
        if rest is None:
            return False
        return all(not (tok in _GO_SKIP_FLAGS or tok.startswith("-list=")) for tok in rest)

    def parse_unit(self, unit: ExecutionUnitSummary, ctx: TestParseContext) -> TestParseResult | None:
        if not self.match_unit(unit):
            return None
        ctx = _target_context(ctx, unit)
        _, args = _test_args(unit.argv)
        return self._parse_body(ctx, pkg_complete=not _has_go_test_filter(args or ()), unit=unit)

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        if not self.matches(ctx):
            return None
        return self._parse_body(ctx, pkg_complete=_is_go_test_pkg_complete(ctx))

    def _build_resolver(
        self,
        ctx: TestParseContext,
        *,
        unit: ExecutionUnitSummary | None = None,
    ) -> _GoDefinitionResolver | None:
        if is_foreign_workspace_scope(ctx.extra) or ctx.extra.get("workspace_scope") == WorkspaceScope.UNKNOWN:
            return None
        raw_reader = ctx.extra.get("read_observed_file") if ctx.extra else None
        if not callable(raw_reader):
            return None
        observed: list[str] = list(ctx.read_paths)
        for wp in ctx.write_paths:
            if wp.endswith("_test.go") or wp == "go.mod" or wp.endswith("/go.mod"):
                observed.append(wp)
        cfg = _parse_go_build_config(ctx, unit=unit)
        return _GoDefinitionResolver(observed, raw_reader, cfg)

    def _parse_body(
        self,
        ctx: TestParseContext,
        *,
        pkg_complete: bool = False,
        unit: ExecutionUnitSummary | None = None,
    ) -> TestParseResult | None:
        resolver = self._build_resolver(ctx, unit=unit)
        text = strip_ansi(ctx.combined_output)
        packages: dict[str, str] = {}

        def finish(rows: list[TestCaseOutcome]) -> TestParseResult | None:
            results = []
            scope = ctx.extra.get("workspace_scope")
            cfg = _parse_go_build_config(ctx, unit=unit)
            env, _ = _extract_go_env_and_args(ctx, unit=unit)
            extra_env_digest = (
                hashlib.sha256(
                    json.dumps(
                        [
                            [k, env[k]]
                            for k in sorted(env)
                            if k in ("GOFLAGS", "GOEXPERIMENT", "GOWORK", "GOENV")
                        ]
                    ).encode()
                ).hexdigest()
                if any(k in env for k in ("GOFLAGS", "GOEXPERIMENT", "GOWORK", "GOENV"))
                else None
            )
            key = (
                None
                if "uncertain" in env
                else json.dumps(
                    [cfg.goos, cfg.goarch, cfg.cgo_enabled, cfg.race, sorted(cfg.tags), extra_env_digest],
                    separators=(",", ":"),
                )
            )
            for row in fold_test_cases(rows):
                cached = packages.get(row.suite_key or "") == "cached"
                row_scope = scope
                if unit and row_scope == WorkspaceScope.IN_TREE and unit.subtree_read_paths is not None:
                    target = resolver.package_inputs(row.suite_key or "") if resolver else None
                    if not target or not any(not p.endswith("_test.go") for p in target[1][1:]):
                        row_scope = WorkspaceScope.UNKNOWN
                results.append(
                    replace(
                        row,
                        workspace_scope=row_scope,
                        verification=Verification(key, execution="cached" if cached else "test"),
                        file_complete=row.file_complete and not cached and row.status != TestCaseStatus.SKIP,
                    )
                )
            for pkg, execution in packages.items():
                if execution == "package" and unit is None:
                    continue
                results.append(_package_evidence(ctx, unit, resolver, pkg, execution, execution == "build_failed"))
            return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=tuple(results)) if results else None

        json_cases = _parse_go_json(text, pkg_complete=pkg_complete, resolver=resolver, packages=packages)
        if json_cases or packages:
            return finish(json_cases)

        lines = text.splitlines()
        cases: list[TestCaseOutcome] = []
        pkg_cases: list[TestCaseOutcome] = []
        active_test: str | None = None
        test_msgs: dict[str, str] = {}
        pending_tests: list[tuple[str, TestCaseStatus, int | None, str | None]] = []

        def _flush_pending(pkg: str | None) -> None:
            for name, status, dur_ms, msg in pending_tests:
                nid = f"{pkg}::{name}" if pkg else name
                fp, def_res = (
                    resolver.resolve(pkg, name)
                    if resolver is not None
                    else (None, str(DefinitionResolution.UNKNOWN))
                )
                cases.append(
                    make_case(
                        nid,
                        status,
                        duration_ms=dur_ms,
                        message_head=msg,
                        file_path=fp,
                        file_complete=bool(pkg_complete and pkg),
                        scope="case",
                        suite_key=pkg,
                        definition_resolution=def_res,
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

            if match := _GO_NO_FILES.fullmatch(raw.rstrip()):
                packages[match[1]] = "no_test_files"
                continue
            if match := _GO_BUILD_FAILED.fullmatch(raw.rstrip()):
                packages[match[1]] = "build_failed"
                continue
            m_pkg = _GO_PKG_SUMMARY_RE.match(stripped)
            if m_pkg:
                pkg = m_pkg.group("pkg").strip()
                packages[pkg] = "cached" if "(cached)" in stripped else "package"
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
                            file_path=None,
                            file_complete=bool(pkg_complete and status == TestCaseStatus.PASS),
                            scope="suite",
                            suite_key=pkg,
                            definition_resolution=str(DefinitionResolution.UNKNOWN),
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

        return finish([*cases, *pkg_cases])
