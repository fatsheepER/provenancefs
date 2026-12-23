"""Zero-heuristic explicit standalone test-script parser (`pf run --check` & `[tests]`).

Matches ONLY via two explicit opt-in contracts (never filenames or output regexes):
1. Explicit check (`pf run --check -- <cmd...>`).
2. Policy `[tests]` (`PolicyEngine.is_test_script` / `is_policy_test_path`), excluding
   info-only invocations (`--help`, `-h`, `--version`, `-V`).

Enforces strict single-key canonical `nodeid = script_rel` (no CLI arguments in `nodeid`)
and refuses derived deliverables (`[derived]` / `*.so` / etc.) and build units that write
derived deliverables.
"""

from __future__ import annotations

import os
import posixpath
import re
import shlex
from collections.abc import Callable, Sequence
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from pf_core.contracts import DefinitionResolution, normalize_relpath
from pf_core.plugin_api import (
    BaseTestParserPlugin,
    TestCaseOutcome,
    TestCaseStatus,
    TestParseContext,
    TestParseResult,
    clean_message_head,
    extract_explicit_check_unit_ids,
    extract_pf_run_args,
)

from ._cmd_utils import (
    is_foreign_workspace_scope,
    is_python_interpreter,
    split_command_segments,
    strip_ansi,
    strip_python_flags,
)

if TYPE_CHECKING:
    from pf_core.observer import ExecutionUnitSummary

_SCRIPT_INFO_FLAGS = frozenset({"--help", "-h", "--version", "-V"})
_SHELL_BASENAMES = frozenset({"sh", "bash", "dash", "zsh"})
_SHELL_VALUE_FLAGS = frozenset({"-o", "+o", "--rcfile", "--init-file"})
_NODE_BASENAMES = frozenset({"node", "nodejs"})
_NODE_INLINE_FLAGS = frozenset({"-e", "--eval", "-p", "--print", "-c", "--check"})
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
_DENO_NON_SCRIPT_SUBCMDS = frozenset(
    {
        "eval",
        "repl",
        "info",
        "doc",
        "fmt",
        "lint",
        "compile",
        "bundle",
        "task",
        "cache",
        "types",
        "upgrade",
        "completions",
        "help",
        "test",
        "bench",
        "check",
    }
)
_DENO_VALUE_FLAGS = frozenset(
    {"-c", "--config", "--import-map", "--env", "--env-file", "--lock", "--cert", "--ext", "--location", "--seed"}
)
_BUN_NON_SCRIPT_SUBCMDS = frozenset(
    {"eval", "repl", "init", "install", "add", "remove", "update", "build", "create", "upgrade", "pm", "x", "test"}
)
_BUN_VALUE_FLAGS = frozenset({"--cwd", "--env-file", "-c", "--config", "--preload", "-r"})
_RUBY_VALUE_FLAGS = frozenset(
    {"-I", "-r", "-E", "--encoding", "--external-encoding", "--internal-encoding", "-F", "-C", "-K", "-x"}
)
_PERL_VALUE_FLAGS = frozenset({"-I", "-M", "-m", "-x", "-C"})
_JULIA_INLINE_FLAGS = frozenset({"-e", "--eval", "-E", "--print"})
_JULIA_VALUE_FLAGS = frozenset(
    {"-p", "--procs", "-t", "--threads", "-O", "--optimize", "--project", "-L", "--load", "-J", "--sysimage", "-C", "--cpu-target"}
)
_PHP_INLINE_OR_NONRUN_FLAGS = frozenset({"-r", "-R", "-B", "-E", "-a", "-l"})
_PHP_VALUE_FLAGS = frozenset({"-c", "-d", "-z", "-S"})
_LUA_EXE_RE = re.compile(r"^(?:lua(?:\d+(?:\.\d+)*)?|luajit)$")
_RUBY_EXE_RE = re.compile(r"^ruby(?:\d+(?:\.\d+)*)?$")
_PERL_EXE_RE = re.compile(r"^perl(?:\d+(?:\.\d+)*)?$")
_PHP_EXE_RE = re.compile(r"^php(?:\d+(?:\.\d+)*)?$")
_JULIA_EXE_RE = re.compile(r"^julia(?:\d+(?:\.\d+)*)?$")


def _parse_workspace_root(extra: dict[str, Any] | object) -> PurePosixPath | None:
    if not isinstance(extra, dict) and not hasattr(extra, "get"):
        return None
    raw = extra.get("workspace_root")  # type: ignore[union-attr]
    if raw is None:
        return None
    text = os.fspath(raw)
    if not text or "\x00" in text:
        return None
    norm = posixpath.normpath(text)
    if not norm.startswith("/"):
        return None
    return PurePosixPath(norm)


def _resolve_raw_path(
    raw: str | None,
    raw_cwd: str | None,
    ws_root: PurePosixPath | None,
) -> str | None:
    if not raw or "\x00" in raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.startswith("/"):
        if ws_root is None:
            return None
        norm_abs = posixpath.normpath(cleaned)
        cand = PurePosixPath(norm_abs)
        if cand == ws_root or not cand.is_relative_to(ws_root):
            return None
        try:
            return normalize_relpath(cand.relative_to(ws_root).as_posix())
        except ValueError:
            return None

    if raw_cwd and raw_cwd.startswith("/"):
        if ws_root is None:
            return None
        joined_abs = posixpath.normpath(posixpath.join(posixpath.normpath(raw_cwd), cleaned))
        return _resolve_raw_path(joined_abs, None, ws_root)

    rel_base = "" if (not raw_cwd or raw_cwd == ".") else raw_cwd.strip("/")
    joined = posixpath.normpath(posixpath.join(rel_base, cleaned)) if rel_base else posixpath.normpath(cleaned)
    try:
        return normalize_relpath(joined)
    except ValueError:
        return None


def _extract_shell_script_arg(args: Sequence[str]) -> str | None:
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            return args[i + 1] if i + 1 < n else None
        if tok in ("-", "-s"):
            return None
        if tok in _SHELL_VALUE_FLAGS:
            i += 2
            continue
        if tok.startswith("--"):
            i += 1
            continue
        if tok.startswith(("-", "+")):
            body = tok[1:]
            if "c" in body or "s" in body:
                return None
            if body.endswith("o"):
                i += 2
                continue
            i += 1
            continue
        return tok
    return None


def _scan_script_arg(
    args: Sequence[str],
    *,
    inline_flags: frozenset[str] = frozenset(),
    inline_prefixes: tuple[str, ...] = (),
    value_flags: frozenset[str] = frozenset(),
    file_flag: str | None = None,
) -> str | None:
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if tok in inline_flags or (inline_prefixes and tok.startswith(inline_prefixes)):
            return None
        if file_flag is not None and tok == file_flag:
            return args[i + 1] if i + 1 < n else None
        if tok == "--":
            return args[i + 1] if i + 1 < n else None
        if tok in value_flags:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        return tok
    return None


def _scan_subcmd_script_arg(
    args: Sequence[str],
    *,
    non_script_subcmds: frozenset[str],
    inline_flags: frozenset[str] = frozenset(),
    value_flags: frozenset[str] = frozenset(),
) -> str | None:
    i = 0
    n = len(args)
    saw_run = False
    while i < n:
        tok = args[i]
        if tok in inline_flags:
            return None
        if tok == "--":
            return args[i + 1] if i + 1 < n else None
        if tok in value_flags:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        if not saw_run and tok == "run":
            saw_run = True
            i += 1
            continue
        if not saw_run and tok in non_script_subcmds:
            return None
        return tok
    return None


def _extract_perl_script_arg(args: Sequence[str]) -> str | None:
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            return args[i + 1] if i + 1 < n else None
        if tok in _PERL_VALUE_FLAGS:
            i += 2
            continue
        if tok.startswith("--"):
            i += 1
            continue
        if tok.startswith("-"):
            body = tok[1:]
            if "e" in body or "E" in body:
                return None
            i += 1
            continue
        return tok
    return None


def _extract_interpreter_script_arg(exe_name: str, args: Sequence[str]) -> tuple[bool, str | None]:
    """Return `(is_interpreter, raw_script_arg_or_None)` for recognized script interpreters."""
    lower = exe_name.lower()
    if is_python_interpreter(lower):
        stripped = strip_python_flags(args)
        if not stripped or stripped[0].startswith("-"):
            return True, None
        return True, stripped[0]
    if lower in _SHELL_BASENAMES:
        return True, _extract_shell_script_arg(args)
    if lower in _NODE_BASENAMES:
        return True, _scan_script_arg(args, inline_flags=_NODE_INLINE_FLAGS, value_flags=_NODE_VALUE_FLAGS)
    if lower == "deno":
        return True, _scan_subcmd_script_arg(
            args,
            non_script_subcmds=_DENO_NON_SCRIPT_SUBCMDS,
            value_flags=_DENO_VALUE_FLAGS,
        )
    if lower == "bun":
        return True, _scan_subcmd_script_arg(
            args,
            non_script_subcmds=_BUN_NON_SCRIPT_SUBCMDS,
            inline_flags=frozenset({"-e", "--eval", "-p", "--print"}),
            value_flags=_BUN_VALUE_FLAGS,
        )
    if _RUBY_EXE_RE.fullmatch(lower):
        return True, _scan_script_arg(
            args,
            inline_flags=frozenset({"-e"}),
            inline_prefixes=("-e",),
            value_flags=_RUBY_VALUE_FLAGS,
        )
    if _PERL_EXE_RE.fullmatch(lower):
        return True, _extract_perl_script_arg(args)
    if lower == "rscript":
        return True, _scan_script_arg(args, inline_flags=frozenset({"-e"}))
    if _JULIA_EXE_RE.fullmatch(lower):
        return True, _scan_script_arg(
            args,
            inline_flags=_JULIA_INLINE_FLAGS,
            inline_prefixes=("-e=", "--eval=", "-E=", "--print="),
            value_flags=_JULIA_VALUE_FLAGS,
        )
    if _LUA_EXE_RE.fullmatch(lower):
        return True, _scan_script_arg(
            args,
            inline_flags=frozenset({"-e"}),
            inline_prefixes=("-e",),
            value_flags=frozenset({"-l"}),
        )
    if _PHP_EXE_RE.fullmatch(lower):
        return True, _scan_script_arg(
            args,
            inline_flags=_PHP_INLINE_OR_NONRUN_FLAGS,
            inline_prefixes=("-r",),
            value_flags=_PHP_VALUE_FLAGS,
            file_flag="-f",
        )
    return False, None


def _extract_unit_script_rel(
    unit: ExecutionUnitSummary,
    ctx: TestParseContext,
    ws_root: PurePosixPath | None,
) -> str | None:
    raw_cwd = unit.cwd if unit.cwd is not None else ctx.cwd
    exe_token = unit.exec_path or (unit.argv[0] if unit.argv else "")
    if not exe_token:
        return None
    exe_name = PurePosixPath(exe_token).name
    args = list(unit.argv[1:]) if unit.argv else []

    is_interp, raw_script = _extract_interpreter_script_arg(exe_name, args)
    if is_interp:
        return _resolve_raw_path(raw_script, raw_cwd, ws_root)

    # Direct executable inside the workspace.
    if unit.exec_path:
        direct_rel = _resolve_raw_path(unit.exec_path, raw_cwd, ws_root)
        if direct_rel is not None:
            return direct_rel
        # When `workspace_root` was not supplied to a unit test, accept an explicit
        # relative path in `argv[0]` only if it matches the tail of `exec_path`.
        if ws_root is None and unit.exec_path.startswith("/") and unit.argv:
            tok0 = unit.argv[0]
            if tok0 and not tok0.startswith("/") and "/" in tok0:
                cand_rel = _resolve_raw_path(tok0, raw_cwd, None)
                if cand_rel and posixpath.normpath(unit.exec_path).endswith("/" + cand_rel):
                    return cand_rel
        return None

    if unit.argv and "/" in unit.argv[0]:
        return _resolve_raw_path(unit.argv[0], raw_cwd, ws_root)
    return None


def _extract_failure_message_head(stdout: str, stderr: str, exit_code: int) -> str:
    for stream in (stderr, stdout):
        if not stream:
            continue
        cleaned_text = strip_ansi(stream)
        lines = [ln.strip() for ln in cleaned_text.splitlines() if ln.strip()]
        if not lines:
            continue
        alnum_lines = [ln for ln in lines if any(ch.isalnum() for ch in ln)]
        chosen = alnum_lines[-1] if alnum_lines else lines[-1]
        msg = clean_message_head(chosen)
        if msg:
            return msg
    return f"exit={exit_code}"


def _resolve_policy_callables(
    ctx: TestParseContext,
) -> tuple[Callable[[str], bool] | None, Callable[[str], bool] | None]:
    extra = ctx.extra or {}
    policy = extra.get("policy")

    is_policy_test_path = extra.get("is_policy_test_path")
    if not callable(is_policy_test_path):
        cand = getattr(policy, "is_test_script", None) if policy is not None else None
        is_policy_test_path = cand if callable(cand) else None

    is_derived_fn = extra.get("is_derived_path")
    if not callable(is_derived_fn):
        cand = getattr(policy, "is_derived", None) if policy is not None else None
        is_derived_fn = cand if callable(cand) else None

    return is_policy_test_path, is_derived_fn


def _resolve_explicit_check_ids(ctx: TestParseContext) -> frozenset[int]:
    extra = ctx.extra or {}
    if "explicit_check_unit_ids" in extra:
        raw_ids = extra.get("explicit_check_unit_ids")
        return frozenset(int(x) for x in raw_ids) if raw_ids else frozenset()
    return extract_explicit_check_unit_ids(ctx.exec_units)


def _normalize_written_path(raw_w: str, ws_root: PurePosixPath | None) -> str | None:
    return (
        _resolve_raw_path(raw_w, None, ws_root)
        if raw_w.startswith("/")
        else _resolve_raw_path(raw_w, ".", None)
    )


def _unit_writes_derived(
    unit: ExecutionUnitSummary,
    ctx: TestParseContext,
    ws_root: PurePosixPath | None,
    is_derived_fn: Callable[[str], bool],
) -> bool:
    explicit_set: set[str] = set()
    for raw_w in unit.explicit_written_paths:
        w_rel = _normalize_written_path(raw_w, ws_root)
        if w_rel is not None:
            if is_derived_fn(w_rel):
                return True
            explicit_set.add(w_rel)

    if ctx.write_paths:
        ctx_writes = {
            w_rel
            for raw_w in ctx.write_paths
            if (w_rel := _normalize_written_path(raw_w, ws_root)) is not None
        }
        for raw_w in unit.written_paths:
            w_rel = _normalize_written_path(raw_w, ws_root)
            if w_rel is not None and w_rel not in explicit_set and w_rel in ctx_writes and is_derived_fn(w_rel):
                return True
    return False


class StandaloneTestScriptPlugin(BaseTestParserPlugin):
    """Fallback explicit parser for standalone check scripts (`pf run --check` & `[tests]`)."""

    name = "script"
    is_fallback_parser = True

    def _build_unit_outcome(
        self,
        unit: ExecutionUnitSummary,
        ctx: TestParseContext,
        *,
        explicit_ids: frozenset[int],
        require_exit_code: bool,
    ) -> TestCaseOutcome | None:
        if extract_pf_run_args(unit) is not None:
            return None
        args = list(unit.argv[1:]) if unit.argv else []

        extra = ctx.extra or {}
        ws_root = _parse_workspace_root(extra)
        is_policy_test_path, is_derived_fn = _resolve_policy_callables(ctx)

        is_explicit = (unit.unit_id in explicit_ids) or (
            bool(extra.get("explicit_check")) and not explicit_ids and unit.parent_unit_id is None
        )
        script_rel = _extract_unit_script_rel(unit, ctx, ws_root)

        is_policy = (
            script_rel is not None
            and is_policy_test_path is not None
            and bool(is_policy_test_path(script_rel))
            and not _SCRIPT_INFO_FLAGS.intersection(args)
        )
        if not is_explicit and not is_policy:
            return None

        if is_derived_fn is not None:
            if script_rel is not None and bool(is_derived_fn(script_rel)):
                return None
            if _unit_writes_derived(unit, ctx, ws_root, is_derived_fn):
                return None

        rc = unit.effective_exit_code if unit.effective_exit_code is not None else ctx.exit_code
        if rc is None:
            if require_exit_code:
                return None
            # Used only by `match_unit_in_context` when `unit` exit code is checked in `parse_unit`.
            return TestCaseOutcome(nodeid="__pending__", status=TestCaseStatus.PASS, framework=self.name)

        is_foreign = is_foreign_workspace_scope(extra)
        if script_rel is not None and not is_foreign:
            nodeid = script_rel
            file_path: str | None = script_rel
            file_complete = True
            scope = "file"
            def_res = str(DefinitionResolution.FRAMEWORK_DIRECT)
        else:
            canonical_exe_path = unit.exec_realpath or unit.exec_path
            if canonical_exe_path:
                canonical_exe = PurePosixPath(canonical_exe_path).name
                rest_args = list(unit.argv[1:]) if unit.argv else []
                unit_cmd = shlex.join([canonical_exe, *rest_args])
            else:
                unit_cmd = shlex.join(unit.argv) if unit.argv else ctx.cmd
            nodeid = clean_message_head(unit_cmd, max_chars=120) or "check"
            file_path = None
            file_complete = False
            scope = "case"
            def_res = str(DefinitionResolution.UNKNOWN)

        status = TestCaseStatus.PASS if rc == 0 else TestCaseStatus.FAIL
        duration_ms: int | None = None
        if unit.started_ns > 0 and unit.ended_ns >= unit.started_ns:
            duration_ms = max(0, round((unit.ended_ns - unit.started_ns) / 1_000_000.0))
        if unit.stdio_stdout or unit.stdio_stderr:
            eff_stdout, eff_stderr = unit.stdio_stdout, unit.stdio_stderr
        else:
            eff_stdout, eff_stderr = ctx.stdout, ctx.stderr
        msg = _extract_failure_message_head(eff_stdout, eff_stderr, rc) if status == TestCaseStatus.FAIL else None

        return TestCaseOutcome(
            nodeid=nodeid,
            status=status,
            duration_ms=duration_ms,
            message_head=msg,
            file_path=file_path,
            framework=self.name,
            file_complete=file_complete,
            scope=scope,
            definition_resolution=def_res,
        )

    def match_unit_in_context(self, unit: ExecutionUnitSummary, ctx: TestParseContext) -> bool:
        explicit_ids = _resolve_explicit_check_ids(ctx)
        return (
            self._build_unit_outcome(
                unit,
                ctx,
                explicit_ids=explicit_ids,
                require_exit_code=False,
            )
            is not None
        )

    def parse_unit(self, unit: ExecutionUnitSummary, ctx: TestParseContext) -> TestParseResult | None:
        explicit_ids = _resolve_explicit_check_ids(ctx)
        outcome = self._build_unit_outcome(
            unit,
            ctx,
            explicit_ids=explicit_ids,
            require_exit_code=True,
        )
        if outcome is None:
            return None
        return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=(outcome,))

    def _build_shell_fallback_cases(self, ctx: TestParseContext) -> tuple[TestCaseOutcome, ...]:
        extra = ctx.extra or {}
        ws_root = _parse_workspace_root(extra)
        is_policy_test_path, is_derived_fn = _resolve_policy_callables(ctx)
        is_explicit = bool(extra.get("explicit_check"))
        if not is_explicit and is_policy_test_path is None:
            return ()

        # If `is_derived_fn` is present, refuse when any workspace write target is derived.
        if is_derived_fn is not None:
            for raw_w in ctx.write_paths:
                w_rel = _normalize_written_path(raw_w, ws_root)
                if w_rel is not None and is_derived_fn(w_rel):
                    return ()

        if ctx.exit_code is None:
            return ()

        segments = [seg for seg in split_command_segments(ctx.cmd) if seg and seg[0] != "cd"]
        status = TestCaseStatus.PASS if ctx.exit_code == 0 else TestCaseStatus.FAIL
        msg = _extract_failure_message_head(ctx.stdout, ctx.stderr, ctx.exit_code) if status == TestCaseStatus.FAIL else None

        def _extract_seg_script(seg: Sequence[str]) -> str | None:
            exe_name = PurePosixPath(seg[0]).name
            is_interp, raw_script = _extract_interpreter_script_arg(exe_name, seg[1:])
            if is_interp:
                return _resolve_raw_path(raw_script, ctx.cwd, ws_root)
            if "/" in seg[0]:
                return _resolve_raw_path(seg[0], ctx.cwd, ws_root)
            return None

        is_foreign = is_foreign_workspace_scope(extra)
        if is_explicit:
            script_rel: str | None = None
            if len(segments) == 1 and not is_foreign:
                script_rel = _extract_seg_script(segments[0])
            if script_rel is not None:
                if is_derived_fn is not None and is_derived_fn(script_rel):
                    return ()
                return (
                    TestCaseOutcome(
                        nodeid=script_rel,
                        status=status,
                        message_head=msg,
                        file_path=script_rel,
                        framework=self.name,
                        file_complete=True,
                        scope="file",
                        definition_resolution=str(DefinitionResolution.FRAMEWORK_DIRECT),
                    ),
                )
            nodeid = clean_message_head(ctx.cmd, max_chars=120) or "check"
            return (
                TestCaseOutcome(
                    nodeid=nodeid,
                    status=status,
                    message_head=msg,
                    file_path=None,
                    framework=self.name,
                    file_complete=False,
                    definition_resolution=str(DefinitionResolution.UNKNOWN),
                ),
            )

        assert is_policy_test_path is not None
        if is_foreign:
            return ()
        cases: list[TestCaseOutcome] = []
        seen: set[str] = set()
        for seg in segments:
            if _SCRIPT_INFO_FLAGS.intersection(seg[1:]):
                continue
            s_rel = _extract_seg_script(seg)
            if s_rel is None or s_rel in seen:
                continue
            if is_derived_fn is not None and is_derived_fn(s_rel):
                continue
            if bool(is_policy_test_path(s_rel)):
                seen.add(s_rel)
                cases.append(
                    TestCaseOutcome(
                        nodeid=s_rel,
                        status=status,
                        message_head=msg,
                        file_path=s_rel,
                        framework=self.name,
                        file_complete=True,
                        scope="file",
                        definition_resolution=str(DefinitionResolution.FRAMEWORK_DIRECT),
                    )
                )
        return tuple(cases)

    def matches(self, ctx: TestParseContext) -> bool:
        extra = ctx.extra or {}
        if not extra.get("explicit_check") and _resolve_policy_callables(ctx)[0] is None:
            return False
        if ctx.exit_code is None:
            # Allow `matches` check when `exit_code` is provided only at parse time? No, fallback
            # still checks syntax/policy; if exit_code is None check with dummy 0 for eligibility.
            probe = TestParseContext(
                act_id=ctx.act_id,
                cmd=ctx.cmd,
                cwd=ctx.cwd,
                exit_code=0,
                stdout=ctx.stdout,
                stderr=ctx.stderr,
                read_paths=ctx.read_paths,
                write_paths=ctx.write_paths,
                exec_paths=ctx.exec_paths,
                extra=ctx.extra,
                exec_units=ctx.exec_units,
                has_stdio_capture=ctx.has_stdio_capture,
            )
            return bool(self._build_shell_fallback_cases(probe))
        return bool(self._build_shell_fallback_cases(ctx))

    def parse(self, ctx: TestParseContext) -> TestParseResult | None:
        cases = self._build_shell_fallback_cases(ctx)
        if not cases:
            return None
        return TestParseResult(framework=self.name, act_id=ctx.act_id, cases=cases)
