"""Deterministic four-group ledger telemetry, traceability, and PF side-channel helpers.

Strictly follows `VISION.md` and `TB4-R3-1.1`:
- Records ONLY deterministic objective facts (grading provenance, token/cost completeness,
  timing, host load, CPU, storage, CLI invocations, and exact cryptographic anchors).
- Contains ZERO regex/sliding-window heuristics inferring agent intent, adoption, or
  causal attribution.
- Separates shared cross-arm evidence from PF-only side-channel provenance (`pf_evidence`).
- Enforces Operator Sovereignty: every collector degrades safely and NEVER blocks launch
  or `--resume`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import posixpath
import resource
import shlex
import sqlite3
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pf_core.contracts import STORE_DB_FILENAME, PassiveNoticeKind
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    BOARD_SCHEMA_VERSION_V2,
    CLI_ARCHIVE_PROTOCOL_LEGACY_HEURISTIC,
    CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED,
    CLI_ARCHIVE_PROTOCOL_WINDOWED,
    CLI_ARCHIVE_STATE_FILENAME,
    CLI_EXEC_EVENT_KIND,
    CLI_EXEC_GAP_EVENT_KIND,
    CLI_EXEC_META_EVENT_KIND,
    CLI_EXEC_UNCOVERED_SCOPE,
    CLI_EXEC_WINDOW_EVENT_KIND,
    CLI_LEGACY_HEURISTIC_FIELDS,
    CLI_MEASUREMENT_LEGACY_VERSION,
    CLI_MEASUREMENT_SCHEMA_VERSION,
    CLI_MEASUREMENT_SOURCE_HOST_RPC,
    CLI_MEASUREMENT_SOURCE_LEGACY,
    PF_STATE_DIRNAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    BoardProtocol,
    CliArchiveIntegrityStatus,
    CliExecResult,
    IntegrityWarning,
    RunKind,
    RunMode,
    RunState,
    RunStatus,
    SubmissionType,
    step_submission_type,
    utc_now_iso,
)
from pf_runner.git_runtime import GIT_STATE_DIRNAME, _clean_git_env
from pf_runner.step_verification import (
    CURRENT_POINTER_FILENAME,
    MANIFEST_ALGORITHM_V1,
    compute_workspace_manifest_digest,
)

_CLI_FAMILIES = frozenset({"git", "board", "pf"})
_SHELL_SEPARATORS = frozenset({";", "&&", "||", "|", "|&", "&", "\n", "(", ")"})
_SHELL_PIPE_SEPARATORS = frozenset({"|", "|&"})
_SHELL_CHAIN_MASK_SEPARATORS = frozenset({";", "||", "\n", "&"})
_SHELL_REDIRECT_OPS = frozenset({">", ">>", ">&", "<", "<<", "<<<", "<&", "<>", "&>", "&>>", ">|"})
_SHELL_WRAPPER_CMDS = frozenset({"command", "nohup", "sudo", "exec"})
_TRIVIAL_SHELL_BUILTINS = frozenset({"cd", "pwd", "echo", "printf", "true", "false", ":", "export", "unset", "set"})
_PIPE_SINK_CMDS = frozenset({"head", "tail", "wc"})
_PF_RAW_CONTENT_SUBCMDS = frozenset({"cat", "show"})
_GIT_RAW_CONTENT_SUBCMDS = frozenset({"show", "cat-file", "grep", "blame", "log", "diff"})
_GIT_GLOBAL_OPTS_WITH_ARG = frozenset(
    {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env"}
)
_PF_GLOBAL_OPTS_WITH_ARG = frozenset({"--cwd", "--session", "--sock", "--format"})
_BOARD_GLOBAL_OPTS_WITH_ARG = frozenset({"--worker", "--sock", "--format"})
_TIMEOUT_OPTS_WITH_ARG = frozenset({"-k", "-s", "--kill-after", "--signal"})


def _open_ro_sqlite(path: Path) -> sqlite3.Connection | None:
    if not path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error:
        try:
            conn = sqlite3.connect(str(path), timeout=10.0)
            conn.row_factory = sqlite3.Row
            return conn
        except sqlite3.Error:
            return None


def _has_table(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    if not _has_table(conn, table_name):
        return set()
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Host load, process CPU, container cgroup CPU, and storage telemetry
# ---------------------------------------------------------------------------


def collect_host_load_snapshot(*, docker_bin: str = "docker") -> dict[str, Any]:
    """Capture an objective host load snapshot (`/proc/loadavg`, `MemAvailable`, active containers)."""
    snap: dict[str, Any] = {
        "captured_at": utc_now_iso(),
        "loadavg_1m": None,
        "loadavg_5m": None,
        "loadavg_15m": None,
        "mem_available_mb": None,
        "mem_total_mb": None,
        "active_containers": None,
    }
    with contextlib.suppress(OSError, ValueError):
        raw_load = Path("/proc/loadavg").read_text(encoding="utf-8", errors="ignore").split()
        if len(raw_load) >= 3:
            snap["loadavg_1m"] = round(float(raw_load[0]), 2)
            snap["loadavg_5m"] = round(float(raw_load[1]), 2)
            snap["loadavg_15m"] = round(float(raw_load[2]), 2)

    with contextlib.suppress(OSError, ValueError):
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    snap["mem_available_mb"] = round(int(parts[1]) / 1024.0, 1)
            elif line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    snap["mem_total_mb"] = round(int(parts[1]) / 1024.0, 1)

    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(
            [docker_bin, "ps", "-q"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0:
            snap["active_containers"] = len([ln for ln in proc.stdout.splitlines() if ln.strip()])

    return snap


def host_process_cpu_ms() -> int:
    """Return cumulative host runner user+sys CPU time (self + waited children) in milliseconds."""
    ru_self = resource.getrusage(resource.RUSAGE_SELF)
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    total_s = (ru_self.ru_utime + ru_self.ru_stime) + (ru_child.ru_utime + ru_child.ru_stime)
    return max(0, round(total_s * 1000.0))


def _read_cgroup_cpu_ms_from_path(cg_dir: Path) -> int | None:
    """Read cgroup v2 `cpu.stat` (`usage_usec`) or cgroup v1 `cpuacct.usage` (ns) as milliseconds."""
    cpu_stat = cg_dir / "cpu.stat"
    if cpu_stat.is_file():
        with contextlib.suppress(OSError, ValueError):
            for line in cpu_stat.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] == "usage_usec":
                    return max(0, int(parts[1]) // 1000)
    cpuacct = cg_dir / "cpuacct.usage"
    if cpuacct.is_file():
        with contextlib.suppress(OSError, ValueError):
            val = cpuacct.read_text(encoding="utf-8", errors="ignore").strip()
            if val.isdigit():
                return max(0, int(val) // 1_000_000)
    return None


def collect_container_cpu_ms(
    container_id_or_name: str | None,
    *,
    docker_bin: str = "docker",
) -> int | None:
    """Best-effort read of cumulative Docker container CPU time in milliseconds from host cgroups.

    Returns `None` when unavailable (never fabricates `0`).
    """
    ref = (container_id_or_name or "").strip()
    if not ref:
        return None
    try:
        proc = subprocess.run(
            [docker_bin, "inspect", "--format", "{{.State.Pid}} {{.Id}}", ref],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None

    parts = proc.stdout.strip().split()
    pid = int(parts[0]) if parts and parts[0].isdigit() else 0
    cid = parts[1].strip() if len(parts) >= 2 else ""

    candidate_dirs: list[Path] = []
    if pid > 0:
        proc_cg = Path(f"/proc/{pid}/cgroup")
        with contextlib.suppress(OSError):
            for line in proc_cg.read_text(encoding="utf-8", errors="ignore").splitlines():
                fields = line.split(":", 2)
                if len(fields) != 3:
                    continue
                _, controllers, rel_path = fields
                rel = rel_path.lstrip("/")
                if controllers == "":
                    # cgroup v2 unified hierarchy
                    candidate_dirs.append(Path("/sys/fs/cgroup") / rel)
                elif "cpuacct" in controllers.split(","):
                    candidate_dirs.append(Path("/sys/fs/cgroup/cpuacct") / rel)
                    candidate_dirs.append(Path("/sys/fs/cgroup/cpu,cpuacct") / rel)

    if cid:
        candidate_dirs.extend(
            [
                Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope"),
                Path(f"/sys/fs/cgroup/docker/{cid}"),
                Path(f"/sys/fs/cgroup/cpuacct/docker/{cid}"),
                Path(f"/sys/fs/cgroup/cpu,cpuacct/docker/{cid}"),
            ]
        )

    for cg_dir in candidate_dirs:
        ms = _read_cgroup_cpu_ms_from_path(cg_dir)
        if ms is not None:
            return ms
    return None


def _dir_size_bytes(root: Path, *, exclude_root_names: frozenset[str] = frozenset()) -> tuple[int, int]:
    """Return `(apparent_bytes, allocated_bytes)` for `root` without following symlinks."""
    if not root.exists():
        return 0, 0
    if root.is_file() or root.is_symlink():
        try:
            st = root.lstat()
        except OSError:
            return 0, 0
        blocks = getattr(st, "st_blocks", 0)
        return int(st.st_size), int(blocks) * 512

    apparent = 0
    allocated = 0
    seen_inodes: set[tuple[int, int]] = set()
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        is_root = current == root
        try:
            with os.scandir(current) as it:
                for entry in it:
                    if is_root and (
                        entry.name in exclude_root_names
                        or entry.name.startswith(".summary.json.")
                    ):
                        continue
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    else:
                        apparent += int(st.st_size)
                        ino_key = (int(st.st_dev), int(st.st_ino))
                        if ino_key not in seen_inodes:
                            seen_inodes.add(ino_key)
                            allocated += int(getattr(st, "st_blocks", 0)) * 512
        except OSError:
            continue
    return apparent, allocated


def _sqlite_files_bytes(db_path: Path) -> int | None:
    if not db_path.is_file():
        return None
    total = 0
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.is_file():
            with contextlib.suppress(OSError):
                total += int(p.lstat().st_size)
    return total


def collect_storage_bytes(run_dir: Path, *, arm: Arm) -> dict[str, int | None]:
    """Collect apparent and allocated storage byte footprints for `run_dir`."""
    root = Path(run_dir).resolve()
    total_app, total_alloc = _dir_size_bytes(root, exclude_root_names=frozenset({"summary.json"}))
    workers_app, workers_alloc = _dir_size_bytes(root / WORKERS_DIRNAME)

    git_state_dir = root / GIT_STATE_DIRNAME
    pf_state_dir = root / PF_STATE_DIRNAME

    git_state_bytes: int | None = None
    bare_git_bytes: int | None = None
    worktrees_bytes: int | None = None
    if git_state_dir.is_dir() or arm == Arm.GIT:
        git_state_bytes = _dir_size_bytes(git_state_dir)[0] if git_state_dir.is_dir() else 0
        bare_dir = git_state_dir / "bare.git"
        wt_dir = git_state_dir / "worktrees"
        bare_git_bytes = _dir_size_bytes(bare_dir)[0] if bare_dir.is_dir() else 0
        worktrees_bytes = _dir_size_bytes(wt_dir)[0] if wt_dir.is_dir() else 0

    pf_state_bytes: int | None = None
    store_sqlite3_bytes: int | None = None
    cas_bytes: int | None = None
    cas_allocated_bytes: int | None = None
    if pf_state_dir.is_dir() or arm == Arm.PF:
        pf_state_bytes = _dir_size_bytes(pf_state_dir)[0] if pf_state_dir.is_dir() else 0
        store_sqlite3_bytes = _sqlite_files_bytes(pf_state_dir / STORE_DB_FILENAME)
        cas_dir = pf_state_dir / "cas"
        if cas_dir.is_dir():
            cas_app, cas_alloc = _dir_size_bytes(cas_dir)
            cas_bytes = cas_app
            cas_allocated_bytes = cas_alloc
        else:
            cas_bytes = 0
            cas_allocated_bytes = 0

    return {
        "run_dir_total_bytes": total_app,
        "run_dir_allocated_bytes": total_alloc,
        "sessions_bytes": workers_app,
        "sessions_allocated_bytes": workers_alloc,
        "git_state_bytes": git_state_bytes,
        "bare_git_bytes": bare_git_bytes,
        "worktrees_bytes": worktrees_bytes,
        "pf_state_bytes": pf_state_bytes,
        "store_sqlite3_bytes": store_sqlite3_bytes,
        "cas_bytes": cas_bytes,
        "cas_allocated_bytes": cas_allocated_bytes,
        "board_sqlite3_bytes": _sqlite_files_bytes(root / BOARD_DB_FILENAME),
    }


# ---------------------------------------------------------------------------
# Deterministic POSIX shell CLI tokenizer (objective invocations only)
# ---------------------------------------------------------------------------


def _is_env_assignment(token: str) -> bool:
    if "=" not in token or token.startswith("="):
        return False
    name = token.split("=", 1)[0]
    return bool(name) and (name[0].isalpha() or name[0] == "_") and all(ch.isalnum() or ch == "_" for ch in name)


def _extract_subcommand(family: str, args: Sequence[str]) -> str:
    opts_with_arg = (
        _GIT_GLOBAL_OPTS_WITH_ARG
        if family == "git"
        else (_PF_GLOBAL_OPTS_WITH_ARG if family == "pf" else _BOARD_GLOBAL_OPTS_WITH_ARG)
    )
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--":
            idx += 1
            if idx < len(args):
                return args[idx]
            break
        if tok in opts_with_arg:
            idx += 2
            continue
        if tok in ("-h", "--help", "-v", "-V", "--version"):
            return tok.lstrip("-")
        if tok.startswith("-"):
            idx += 1
            continue
        return tok
    return "bare"


def _strip_shell_redirections(seg: Sequence[str]) -> list[str]:
    """Strip POSIX redirection operators (`>`, `2>&1`, `2>/dev/null`, etc.) and their targets."""
    cleaned: list[str] = []
    idx = 0
    n = len(seg)
    while idx < n:
        tok = seg[idx]
        if tok.isdigit() and idx + 1 < n and seg[idx + 1] in _SHELL_REDIRECT_OPS:
            idx += 2
            if idx < n and seg[idx] not in _SHELL_REDIRECT_OPS:
                idx += 1
            continue
        if tok in _SHELL_REDIRECT_OPS:
            idx += 1
            if idx < n and seg[idx] not in _SHELL_REDIRECT_OPS:
                idx += 1
            continue
        cleaned.append(tok)
        idx += 1
    return cleaned


def _extract_segment_command(seg: Sequence[str]) -> tuple[str | None, str | None]:
    """Return `(command_basename, subcommand_if_cli)` for one redirection-stripped shell segment."""
    idx = 0
    while idx < len(seg):
        tok = seg[idx]
        if _is_env_assignment(tok):
            idx += 1
            continue
        base = posixpath.basename(tok)
        if base == "env":
            idx += 1
            while idx < len(seg) and (seg[idx].startswith("-") or _is_env_assignment(seg[idx])):
                if seg[idx] in ("-u", "-C", "--unset", "--chdir"):
                    idx += 2
                else:
                    idx += 1
            if idx >= len(seg):
                return ("env", None)
            continue
        if base == "timeout":
            idx += 1
            while idx < len(seg) and seg[idx].startswith("-"):
                if seg[idx] in _TIMEOUT_OPTS_WITH_ARG:
                    idx += 2
                else:
                    idx += 1
            if idx < len(seg):
                idx += 1  # skip duration argument
            if idx >= len(seg):
                return ("timeout", None)
            continue
        if base in _SHELL_WRAPPER_CMDS:
            idx += 1
            while idx < len(seg) and seg[idx].startswith("-"):
                idx += 1
            if idx >= len(seg):
                return (base, None)
            continue
        if base in _CLI_FAMILIES:
            return (base, _extract_subcommand(base, seg[idx + 1 :]))
        return (base, None)
    return (None, None)


def _analyze_shell_cli_command(command: str) -> dict[str, Any]:
    """LEGACY ONLY: Lexically parse a shell command into CLI invocations for historical runs.

    Not used for new runs with `host_rpc_evidence` (`pf.cli_exec.v1`). Kept read-only so
    historical ledgers without host RPC execution events remain readable without rewriting.
    """
    if not command or not command.strip():
        return {
            "invocations": [],
            "pure_single_family": None,
            "has_non_cli_cmd": False,
            "multi_segment": False,
        }

    parse_fallback = False
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()<>")
        lexer.whitespace_split = False
        lexer.whitespace = " \t\r"
        tokens = list(lexer)
    except ValueError:
        # Unclosed quote fallback: deterministic whitespace split.
        parse_fallback = True
        tokens = command.split()

    raw_entries: list[dict[str, Any]] = []
    current: list[str] = []
    pending_prev_sep: str | None = None
    for tok in tokens:
        if tok in ("(", ")"):
            if current:
                raw_entries.append({"tokens": current, "prev_sep": pending_prev_sep, "next_sep": None})
                current = []
                pending_prev_sep = None
            continue
        if tok in _SHELL_SEPARATORS:
            if current:
                raw_entries.append({"tokens": current, "prev_sep": pending_prev_sep, "next_sep": tok})
                current = []
            elif raw_entries and raw_entries[-1]["next_sep"] is None:
                raw_entries[-1]["next_sep"] = tok
            pending_prev_sep = tok
        else:
            current.append(tok)
    if current:
        raw_entries.append({"tokens": current, "prev_sep": pending_prev_sep, "next_sep": None})

    parsed_entries: list[dict[str, Any]] = []
    for entry in raw_entries:
        cleaned = _strip_shell_redirections(entry["tokens"])
        cmd_base, subcmd = _extract_segment_command(cleaned)
        parsed_entries.append(
            {
                "cmd_base": cmd_base,
                "subcmd": subcmd,
                "prev_sep": entry["prev_sep"],
                "next_sep": entry["next_sep"],
            }
        )

    n_entries = len(parsed_entries)
    invocations: list[dict[str, Any]] = []
    families: set[str] = set()
    has_non_cli_cmd = False
    non_empty_segments = 0

    for idx, entry in enumerate(parsed_entries):
        cmd_base = entry["cmd_base"]
        if cmd_base is None:
            continue
        non_empty_segments += 1
        if cmd_base in _CLI_FAMILIES:
            families.add(cmd_base)
            exit_masked = any(
                parsed_entries[k]["next_sep"] in (_SHELL_PIPE_SEPARATORS | _SHELL_CHAIN_MASK_SEPARATORS)
                and (k + 1) < n_entries
                for k in range(idx, n_entries)
            )
            invocations.append(
                {
                    "family": cmd_base,
                    "subcommand": str(entry["subcmd"] or "bare"),
                    "exit_masked": exit_masked,
                }
            )
        elif cmd_base in _TRIVIAL_SHELL_BUILTINS or (
            cmd_base in _PIPE_SINK_CMDS and entry["prev_sep"] in _SHELL_PIPE_SEPARATORS
        ):
            continue
        else:
            has_non_cli_cmd = True

    pure_single_family: str | None = None
    if not parse_fallback and not has_non_cli_cmd and len(families) == 1:
        pure_single_family = next(iter(families))

    return {
        "invocations": invocations,
        "pure_single_family": pure_single_family,
        "has_non_cli_cmd": has_non_cli_cmd,
        "has_output_builtin": any(entry["cmd_base"] in ("echo", "printf") for entry in parsed_entries),
    }


def _line_is_deterministic_json_cli_error(line: str) -> bool:
    stripped = line.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    with contextlib.suppress(ValueError):
        obj = json.loads(stripped)
        if (
            isinstance(obj, dict)
            and isinstance(obj.get("error"), str)
            and obj["error"].strip()
            and ("error_code" in obj or "kind" in obj or "help" in obj or set(obj.keys()) == {"error"})
        ):
            return True
    return False


def _output_is_pure_cli_error_block(lines: Sequence[str], *, prefixes: tuple[str, ...]) -> bool:
    """Return True when non-empty output consists solely of a deterministic CLI error block."""
    body_lines = [ln for ln in lines if not ln.startswith("[BOARD NOTICE] ")]
    if not body_lines:
        return False
    first = body_lines[0]
    if _line_is_deterministic_json_cli_error(first):
        return len(body_lines) == 1
    if not first.startswith(prefixes):
        return False
    allowed_tail_prefixes = (*prefixes, "help:", "hint:", "usage:", "flags:", "  ", "exit:")
    return all(ln.startswith(allowed_tail_prefixes) for ln in body_lines[1:])


def _detect_masked_cli_error(
    family: str,
    subcommand: str,
    output: str,
    *,
    multi_cli_in_receipt: bool,
) -> bool:
    """LEGACY ONLY: Heuristic/text error detection for historical pre-L1 runs without host RPC evidence.

    Never invoked when real `host_rpc_evidence` (`pf.cli_exec.v1`) is active.
    """
    if not output:
        return False
    if family == "pf" and subcommand == "run":
        return False

    non_empty_lines = [ln for ln in output.splitlines() if ln.strip()]
    if not non_empty_lines:
        return False

    if family == "board":
        prefixes = ("error: ",)
        body_lines = [ln for ln in non_empty_lines if not ln.startswith("[BOARD NOTICE] ")]
        if not body_lines:
            return False
        if not multi_cli_in_receipt:
            first = body_lines[0]
            return first.startswith(prefixes) or _line_is_deterministic_json_cli_error(first)
        return any(
            ln.startswith(prefixes) or _line_is_deterministic_json_cli_error(ln)
            for ln in body_lines
        )

    if family == "pf":
        prefixes = ("error: ", "pf: error: ")
        if subcommand in _PF_RAW_CONTENT_SUBCMDS:
            return _output_is_pure_cli_error_block(non_empty_lines, prefixes=prefixes)
        return any(
            ln.startswith(prefixes) or _line_is_deterministic_json_cli_error(ln)
            for ln in non_empty_lines
        )

    if family == "git":
        prefixes = ("fatal: ", "error: ")
        if subcommand in _GIT_RAW_CONTENT_SUBCMDS:
            return _output_is_pure_cli_error_block(non_empty_lines, prefixes=prefixes)
        return any(ln.startswith(prefixes) for ln in non_empty_lines)

    return False


def extract_shell_cli_invocations(command: str) -> list[tuple[str, str]]:
    """LEGACY ONLY: Lexically extract `(family, subcommand)` invocations from shell text.

    Retained for historical ledger compatibility only; new runs measure CLI executions from
    real host RPC evidence (`cli_rpc_exec` events) rather than shell text parsing.
    """
    analysis = _analyze_shell_cli_command(command)
    return [(item["family"], item["subcommand"]) for item in analysis["invocations"]]


# ---------------------------------------------------------------------------
# Real Host RPC CLI Execution Evidence Collector & Idempotent Merger (L1)
# ---------------------------------------------------------------------------

_TERMINAL_CLI_RESULTS = frozenset(str(r) for r in CliExecResult)


def deduplicate_cli_exec_events(
    raw_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Idempotently merge and deduplicate host RPC `cli_rpc_exec` records by `invocation_id`.

    - Repeated identical or replayed records for the same `invocation_id` collapse to one record.
    - Terminal completion records supersede non-terminal (`entry`/`in_flight`) records.
    - Any orphaned non-terminal record without completion resolves to `result="no_response"`,
      `exit_code=None`.
    """
    ordered_ids: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}
    fallback_idx = 0

    for raw in raw_records:
        if not isinstance(raw, Mapping):
            continue
        inv_id = str(raw.get("invocation_id") or "").strip()
        if not inv_id:
            fallback_idx += 1
            inv_id = f"_anon_{fallback_idx}"

        family = str(raw.get("family") or "").strip().lower()
        if family not in _CLI_FAMILIES:
            continue

        raw_ec = raw.get("exit_code")
        exit_code = int(raw_ec) if isinstance(raw_ec, int) and not isinstance(raw_ec, bool) else None
        raw_dur = raw.get("duration_ms")
        duration_ms = (
            max(0, round(float(raw_dur)))
            if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool)
            else 0
        )
        raw_step = raw.get("step_index")
        step_val = int(raw_step) if isinstance(raw_step, int) and not isinstance(raw_step, bool) else None
        res_str = str(raw.get("result") or "").strip().lower()
        lid = str(raw.get("logical_id")).strip() if raw.get("logical_id") else None
        cid = str(raw.get("call_id")).strip() if raw.get("call_id") else None

        normalized: dict[str, Any] = {
            "invocation_id": inv_id,
            "run_id": str(raw.get("run_id") or ""),
            "step_index": step_val,
            "worker_id": str(raw.get("worker_id") or ""),
            "family": family,
            "subcommand": str(raw.get("subcommand") or "bare"),
            "started_at": str(raw.get("started_at") or ""),
            "ended_at": str(raw.get("ended_at") or ""),
            "duration_ms": duration_ms,
            "result": res_str,
            "exit_code": exit_code,
            "logical_id": lid or None,
            "call_id": cid or None,
            "source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "schema_version": str(raw.get("schema_version") or CLI_MEASUREMENT_SCHEMA_VERSION),
        }
        raw_wid = raw.get("window_id")
        if isinstance(raw_wid, str) and raw_wid.strip():
            normalized["window_id"] = raw_wid.strip()
        raw_seg = raw.get("segment_id")
        if isinstance(raw_seg, str) and raw_seg.strip():
            normalized["segment_id"] = raw_seg.strip()

        if inv_id not in by_id:
            ordered_ids.append(inv_id)
            by_id[inv_id] = normalized
            continue

        existing = by_id[inv_id]
        existing_term = existing["result"] in _TERMINAL_CLI_RESULTS
        new_term = normalized["result"] in _TERMINAL_CLI_RESULTS
        if not existing_term and new_term:
            # Completion supersedes entry record while preserving entry timestamps/context if missing.
            merged = dict(normalized)
            if not merged["started_at"] and existing["started_at"]:
                merged["started_at"] = existing["started_at"]
            if not merged["logical_id"] and existing["logical_id"]:
                merged["logical_id"] = existing["logical_id"]
            if not merged["call_id"] and existing["call_id"]:
                merged["call_id"] = existing["call_id"]
            if merged["step_index"] is None and existing["step_index"] is not None:
                merged["step_index"] = existing["step_index"]
            by_id[inv_id] = merged
        elif existing_term and new_term:
            # Duplicate terminal replay: idempotently preserve first complete record.
            continue

    out: list[dict[str, Any]] = []
    for inv_id in ordered_ids:
        rec = by_id[inv_id]
        if rec["result"] not in _TERMINAL_CLI_RESULTS:
            rec = {**rec, "result": str(CliExecResult.NO_RESPONSE), "exit_code": None}
        out.append(rec)
    return out


def _load_archive_state_from_db_path(db_path: Path) -> dict[str, Any]:
    """Best-effort read-only lookup of sibling `<run_dir>/cli_archive_state.json` from a worker DB path."""
    with contextlib.suppress(OSError, ValueError):
        if db_path.parent.parent.name == WORKERS_DIRNAME:
            cand = db_path.parent.parent.parent / CLI_ARCHIVE_STATE_FILENAME
            if cand.is_file():
                parsed = json.loads(cand.read_text(encoding="utf-8", errors="replace"))
                if isinstance(parsed, dict):
                    return parsed
    return {}


def _merge_window_record(prev: Mapping[str, Any] | None, incoming: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(prev) if isinstance(prev, Mapping) else {}
    prev_state = str(merged.get("state") or "")
    inc_state = str(incoming.get("state") or "")
    if prev_state in ("closed", "closed_incomplete") and inc_state == "open":
        for k, v in incoming.items():
            merged.setdefault(k, v)
    elif prev_state == "closed_incomplete" and inc_state == "closed":
        # Never allow a later clean record to overwrite a recorded incomplete close.
        for k, v in incoming.items():
            merged.setdefault(k, v)
    else:
        merged.update(incoming)
    return merged


def collect_cli_execution_evidence(
    conn: sqlite3.Connection,
    *,
    worker_id: str,
    step_index: int | None = None,
    archive_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read real host RPC CLI execution evidence (`cli_rpc_exec`, `cli_exec_window`, `cli_exec_gap`, `cli_exec_meta`)."""
    evidence: dict[str, Any] = {
        "has_real_evidence": False,
        "has_meta": False,
        "source": CLI_MEASUREMENT_SOURCE_LEGACY,
        "version": CLI_MEASUREMENT_LEGACY_VERSION,
        "legacy": True,
        "legacy_pre_7_6": True,
        "archive_protocol": CLI_ARCHIVE_PROTOCOL_LEGACY_HEURISTIC,
        "integrity_status": str(CliArchiveIntegrityStatus.UNKNOWN),
        "invocations": [],
        "cli_calls_by_family": {},
        "cli_exec_ms_by_family": {},
        "observed_calls_by_family": {},
        "observed_exec_ms_by_family": {},
        "result_counts_by_family": {},
        "observed_count": 0,
        "observed_total_count": 0,
        "trusted_total": None,
        "expected_total_count": None,
        "write_failures": 0,
        "last_error": None,
        "windows_total": 0,
        "windows_closed": 0,
        "windows_unclosed": 0,
        "windows_incomplete": 0,
        "gaps_count": 0,
        "gaps": [],
        "coverage_complete": False,
        "warnings": [],
    }
    has_events_tbl = _has_table(conn, "events")
    ev_cols = _table_columns(conn, "events") if has_events_tbl else set()
    has_step_col = "step_index" in ev_cols
    sel_step = "step_index" if has_step_col else "NULL AS step_index"

    meta_rows = (
        conn.execute(
            f"SELECT detail, {sel_step} FROM events WHERE kind = ? ORDER BY id ASC",
            (CLI_EXEC_META_EVENT_KIND,),
        ).fetchall()
        if has_events_tbl
        else []
    )
    has_meta = False
    has_legacy_meta = False
    write_failures = 0
    expected_total_count: int | None = None
    last_error: str | None = None
    for mr in meta_rows:
        raw_d = mr[0]
        if not isinstance(raw_d, str) or not raw_d:
            continue
        with contextlib.suppress(ValueError):
            d = json.loads(raw_d)
            if not isinstance(d, dict):
                continue
            if d.get("source") == CLI_MEASUREMENT_SOURCE_HOST_RPC:
                has_meta = True
                if d.get("archive_protocol") != CLI_ARCHIVE_PROTOCOL_WINDOWED:
                    has_legacy_meta = True
            wf = d.get("write_failures")
            if isinstance(wf, int) and not isinstance(wf, bool):
                write_failures = max(write_failures, wf)
            exp = d.get("expected_total_count")
            if isinstance(exp, int) and not isinstance(exp, bool):
                expected_total_count = max(expected_total_count or 0, exp)
            if isinstance(d.get("last_error"), str) and d["last_error"]:
                last_error = d["last_error"]

    # Collect windowed markers from SQLite AND optional sibling `cli_archive_state.json`.
    all_windows: dict[str, dict[str, Any]] = {}
    if has_events_tbl:
        win_rows = conn.execute(
            f"SELECT detail, {sel_step} FROM events WHERE kind = ? ORDER BY id ASC",
            (CLI_EXEC_WINDOW_EVENT_KIND,),
        ).fetchall()
        for wr in win_rows:
            raw_d = wr[0]
            if not isinstance(raw_d, str) or not raw_d:
                continue
            with contextlib.suppress(ValueError):
                wd = json.loads(raw_d)
                if isinstance(wd, dict) and wd.get("window_id"):
                    w_id = str(wd["window_id"])
                    if wd.get("step_index") is None and wr[1] is not None:
                        wd = {**wd, "step_index": int(wr[1])}
                    all_windows[w_id] = _merge_window_record(all_windows.get(w_id), wd)

    if isinstance(archive_state, Mapping) and isinstance(archive_state.get("windows"), Mapping):
        for w_id, raw_w in archive_state["windows"].items():
            if not isinstance(raw_w, Mapping):
                continue
            w_worker = str(raw_w.get("worker_id") or "")
            if w_worker != worker_id:
                continue
            all_windows[str(w_id)] = _merge_window_record(all_windows.get(str(w_id)), raw_w)

    # Collect persistent gaps from SQLite AND optional `cli_archive_state.json` (never dropped!).
    all_gaps_by_id: dict[str, dict[str, Any]] = {}
    anon_gaps: list[dict[str, Any]] = []
    if has_events_tbl:
        gap_rows = conn.execute(
            f"SELECT detail, {sel_step} FROM events WHERE kind = ? ORDER BY id ASC",
            (CLI_EXEC_GAP_EVENT_KIND,),
        ).fetchall()
        for gr in gap_rows:
            raw_d = gr[0]
            if not isinstance(raw_d, str) or not raw_d:
                continue
            with contextlib.suppress(ValueError):
                gd = json.loads(raw_d)
                if isinstance(gd, dict) and gd.get("code"):
                    if gd.get("step_index") is None and gr[1] is not None:
                        gd = {**gd, "step_index": int(gr[1])}
                    gid = str(gd.get("gap_id") or "")
                    if gid:
                        all_gaps_by_id.setdefault(gid, gd)
                    else:
                        anon_gaps.append(gd)

    if isinstance(archive_state, Mapping) and isinstance(archive_state.get("gaps"), Sequence):
        for raw_g in archive_state["gaps"]:
            if not isinstance(raw_g, Mapping) or not raw_g.get("code"):
                continue
            g_worker = raw_g.get("worker_id")
            if g_worker is not None and str(g_worker) != "" and str(g_worker) != worker_id:
                continue
            gd = dict(raw_g)
            gid = str(gd.get("gap_id") or "")
            if gid:
                all_gaps_by_id.setdefault(gid, gd)
            else:
                anon_gaps.append(gd)
    all_gaps = [*all_gaps_by_id.values(), *anon_gaps]

    exec_rows = (
        conn.execute(
            f"SELECT detail, {sel_step} FROM events WHERE kind = ? ORDER BY id ASC",
            (CLI_EXEC_EVENT_KIND,),
        ).fetchall()
        if has_events_tbl
        else []
    )
    all_raw: list[dict[str, Any]] = []
    for er in exec_rows:
        raw_d = er[0]
        if not isinstance(raw_d, str) or not raw_d:
            continue
        with contextlib.suppress(ValueError):
            d = json.loads(raw_d)
            if isinstance(d, dict):
                if d.get("step_index") is None and er[1] is not None:
                    d = {**d, "step_index": int(er[1])}
                if not d.get("worker_id"):
                    d = {**d, "worker_id": worker_id}
                all_raw.append(d)

    all_dedup = deduplicate_cli_exec_events(all_raw)
    observed_total_count = len(all_dedup)
    has_any_windows = bool(all_windows)
    has_real = bool(has_meta or observed_total_count > 0 or has_any_windows or all_gaps)

    if not has_real:
        return evidence

    if step_index is not None:
        scoped = [rec for rec in all_dedup if rec.get("step_index") == int(step_index)]
        scoped_windows = [w for w in all_windows.values() if w.get("step_index") == int(step_index)]
        scoped_gaps = [
            g
            for g in all_gaps
            if g.get("step_index") == int(step_index)
            or (g.get("step_index") is None and g.get("window_id") is None)
        ]
    else:
        scoped = all_dedup
        scoped_windows = list(all_windows.values())
        scoped_gaps = list(all_gaps)

    observed_count = len(scoped)
    calls_by_family: dict[str, int] = {}
    exec_ms_by_family: dict[str, int] = {}
    result_counts_by_family: dict[str, dict[str, int]] = {}
    observed_by_window: dict[str, int] = {}
    for rec in all_dedup:
        rw = rec.get("window_id")
        if isinstance(rw, str) and rw:
            observed_by_window[rw] = observed_by_window.get(rw, 0) + 1
    for rec in scoped:
        fam = str(rec["family"])
        res = str(rec["result"])
        calls_by_family[fam] = calls_by_family.get(fam, 0) + 1
        exec_ms_by_family[fam] = exec_ms_by_family.get(fam, 0) + int(rec["duration_ms"])
        fam_res = result_counts_by_family.setdefault(fam, {})
        fam_res[res] = fam_res.get(res, 0) + 1

    warnings: list[IntegrityWarning] = []
    seen_warn_keys: set[tuple[str, str]] = set()

    def _add_warn(
        code: str,
        message: str,
        expected: str | None = None,
        actual: str | None = None,
    ) -> None:
        k = (code, message)
        if k not in seen_warn_keys:
            seen_warn_keys.add(k)
            warnings.append(IntegrityWarning(code=code, message=message, expected=expected, actual=actual))

    # Track `(code, window_id)` already covered by persisted gaps to avoid duplicate warnings.
    persisted_gap_keys: set[tuple[str, str]] = set()
    for g in scoped_gaps:
        g_code = str(g.get("code") or "cli_exec_archive_gap")
        g_wid = str(g.get("window_id") or "")
        if g_wid:
            persisted_gap_keys.add((g_code, g_wid))
        _add_warn(
            g_code,
            str(g.get("message") or f"worker {worker_id}: persistent CLI archive gap recorded."),
            expected=g.get("expected"),
            actual=g.get("actual"),
        )

    # Audit every window in scope.
    windows_closed = 0
    windows_unclosed = 0
    windows_incomplete = 0
    window_write_failures = 0
    has_contradiction = False

    for w in scoped_windows:
        w_id = str(w.get("window_id") or "")
        w_state = str(w.get("state") or "")
        w_clean = bool(w.get("clean_close", False))
        w_wf = int(w.get("write_failures") or 0)
        w_timeout = bool(w.get("drain_timed_out", False))
        w_inflight = int(w.get("in_flight_at_close") or 0)
        window_write_failures += w_wf
        if w_state == "open":
            windows_unclosed += 1
            if ("cli_exec_unclosed_window", w_id) not in persisted_gap_keys:
                _add_warn(
                    "cli_exec_unclosed_window",
                    (
                        f"worker {worker_id}: archive window {w_id} (step={w.get('step_index')}) was opened "
                        f"and never closed cleanly; observed={observed_by_window.get(w_id, 0)}, trusted total null."
                    ),
                    expected="closed",
                    actual="open",
                )
        elif w_state != "closed" or not w_clean or w_timeout or w_inflight > 0 or w_wf > 0:
            windows_incomplete += 1
            code = (
                "cli_exec_drain_timeout"
                if w_timeout
                else ("cli_exec_recorder_write_failure" if w_wf > 0 else "cli_exec_incomplete_window")
            )
            if (code, w_id) not in persisted_gap_keys:
                _add_warn(
                    code,
                    (
                        f"worker {worker_id}: archive window {w_id} closed incompletely "
                        f"(state={w_state}, write_failures={w_wf}, drain_timed_out={w_timeout}, "
                        f"in_flight={w_inflight}); leaving trusted CLI total null."
                    ),
                    expected="clean_close",
                    actual=w_state or "incomplete",
                )
        else:
            windows_closed += 1
            claimed_committed = int(w.get("committed_count") or 0)
            w_obs = observed_by_window.get(w_id, 0)
            if claimed_committed > 0 and w_obs < claimed_committed:
                has_contradiction = True
                if ("cli_exec_missing_records", w_id) not in persisted_gap_keys and (
                    "cli_exec_consistency_contradiction",
                    w_id,
                ) not in persisted_gap_keys:
                    _add_warn(
                        "cli_exec_missing_records",
                        (
                            f"worker {worker_id}: closed window {w_id} committed {claimed_committed} RPC(s) "
                            f"but SQLite contains only {w_obs}; leaving trusted CLI total null."
                        ),
                        expected=str(claimed_committed),
                        actual=str(w_obs),
                    )
            elif w_obs > claimed_committed:
                has_contradiction = True
                if ("cli_exec_late_after_close", w_id) not in persisted_gap_keys:
                    _add_warn(
                        "cli_exec_late_after_close",
                        (
                            f"worker {worker_id}: closed window {w_id} committed {claimed_committed} RPC(s) "
                            f"but SQLite contains {w_obs} (post-close write); leaving trusted CLI total null."
                        ),
                        expected=str(claimed_committed),
                        actual=str(w_obs),
                    )

    # Check if any scoped RPC references an unknown window_id (contradiction).
    for rec in scoped:
        rw = rec.get("window_id")
        if isinstance(rw, str) and rw and rw not in all_windows:
            has_contradiction = True
            if ("cli_exec_consistency_contradiction", rw) not in persisted_gap_keys:
                _add_warn(
                    "cli_exec_consistency_contradiction",
                    (
                        f"worker {worker_id}: CLI RPC {rec.get('invocation_id')} references unknown/unclosed "
                        f"window_id={rw}; leaving trusted CLI total null."
                    ),
                    expected="closed_window_record",
                    actual="missing_window_record",
                )

    eff_write_failures = max(write_failures, window_write_failures) if step_index is None else window_write_failures
    if eff_write_failures > 0:
        _add_warn(
            "cli_exec_recorder_write_failure",
            (
                f"worker {worker_id}: host CLI execution recorder reported {eff_write_failures} write failure(s) "
                f"({last_error or 'unknown'}); leaving uncovered CLI totals null."
            ),
            expected="0",
            actual=str(eff_write_failures),
        )

    mismatch = (
        step_index is None
        and expected_total_count is not None
        and observed_total_count < expected_total_count
    )
    if mismatch:
        _add_warn(
            "cli_exec_missing_records",
            (
                f"worker {worker_id}: expected {expected_total_count} CLI RPC execution record(s) "
                f"but observed {observed_total_count}; leaving uncovered CLI totals null."
            ),
            expected=str(expected_total_count),
            actual=str(observed_total_count),
        )

    archive_legacy_flag = bool(isinstance(archive_state, Mapping) and archive_state.get("legacy_pre_7_6"))
    legacy_pre_7_6 = bool(
        archive_legacy_flag or ((has_legacy_meta or has_meta or observed_total_count > 0) and not has_any_windows)
    )
    archive_protocol = (
        CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED if legacy_pre_7_6 else CLI_ARCHIVE_PROTOCOL_WINDOWED
    )

    has_incomplete_reason = bool(
        windows_unclosed > 0
        or windows_incomplete > 0
        or scoped_gaps
        or eff_write_failures > 0
        or mismatch
        or has_contradiction
    )
    if has_incomplete_reason:
        integrity_status = str(CliArchiveIntegrityStatus.INCOMPLETE)
        trusted_total: int | None = None
        coverage_complete = False
    elif legacy_pre_7_6:
        integrity_status = str(CliArchiveIntegrityStatus.UNKNOWN)
        trusted_total = None
        coverage_complete = False
        _add_warn(
            "cli_exec_legacy_pre_7_6_unwindowed",
            (
                f"worker {worker_id}: legacy pre-TB4-R3-7.6 host RPC archive lacks open/close window markers; "
                f"preserving observed_count={observed_count} while leaving trusted_total null (integrity=unknown)."
            ),
            expected=CLI_ARCHIVE_PROTOCOL_WINDOWED,
            actual=CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED,
        )
    elif windows_closed > 0:
        integrity_status = str(CliArchiveIntegrityStatus.COMPLETE)
        trusted_total = observed_count
        coverage_complete = True
    else:
        integrity_status = str(CliArchiveIntegrityStatus.UNKNOWN)
        trusted_total = None
        coverage_complete = False

    sorted_calls = dict(sorted(calls_by_family.items()))
    sorted_ms = dict(sorted(exec_ms_by_family.items()))
    evidence.update(
        {
            "has_real_evidence": True,
            "has_meta": has_meta,
            "source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "legacy": False,
            "legacy_pre_7_6": legacy_pre_7_6,
            "archive_protocol": archive_protocol,
            "integrity_status": integrity_status,
            "invocations": scoped,
            "cli_calls_by_family": sorted_calls,
            "cli_exec_ms_by_family": sorted_ms,
            "observed_calls_by_family": sorted_calls,
            "observed_exec_ms_by_family": sorted_ms,
            "result_counts_by_family": {
                k: dict(sorted(v.items())) for k, v in sorted(result_counts_by_family.items())
            },
            "observed_count": observed_count,
            "observed_total_count": observed_total_count,
            "trusted_total": trusted_total,
            "expected_total_count": expected_total_count,
            "write_failures": eff_write_failures,
            "last_error": last_error,
            "windows_total": len(scoped_windows),
            "windows_closed": windows_closed,
            "windows_unclosed": windows_unclosed,
            "windows_incomplete": windows_incomplete,
            "gaps_count": len(scoped_gaps),
            "gaps": [dict(g) for g in scoped_gaps],
            "coverage_complete": coverage_complete,
            "warnings": warnings,
        }
    )
    return evidence


# ---------------------------------------------------------------------------
# Session, Board, Trunk, and PF Side-Channel Traceability Collectors
# ---------------------------------------------------------------------------


def collect_session_traceability(
    db_path: Path,
    *,
    worker_id: str,
    step_index: int | None = None,
    force_host_rpc_mode: bool = False,
    archive_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect deterministic input, receipt, tool-timing, and CLI-invocation anchors for one worker."""
    resolved_archive_state = (
        archive_state if archive_state is not None else _load_archive_state_from_db_path(db_path)
    )
    result: dict[str, Any] = {
        "worker_id": worker_id,
        "db_path": f"{WORKERS_DIRNAME}/{worker_id}/{db_path.name}",
        "present": db_path.is_file(),
        "attempts_count": 0,
        "distinct_body_hashes": 0,
        "resolved_body_attempts": 0,
        "unresolved_body_attempts": 0,
        "all_attempts_have_body": False,
        "body_entries_count": 0,
        "body_messages_count": 0,
        "receipts_count": 0,
        "distinct_logical_ids": 0,
        "error_receipts": 0,
        "events_count": 0,
        "tool_calls_total": 0,
        "tool_exec_ms_total": 0,
        "tool_calls_by_name": {},
        "tool_exec_ms_by_name": {},
        "cli_calls_by_family": None if force_host_rpc_mode else {},
        "cli_exec_ms_by_family": None if force_host_rpc_mode else {},
        "cli_invocations": [],
        "cli_measurement_source": (
            CLI_MEASUREMENT_SOURCE_HOST_RPC if force_host_rpc_mode else CLI_MEASUREMENT_SOURCE_LEGACY
        ),
        "cli_measurement_version": (
            CLI_MEASUREMENT_SCHEMA_VERSION if force_host_rpc_mode else CLI_MEASUREMENT_LEGACY_VERSION
        ),
        "cli_measurement_legacy": not force_host_rpc_mode,
        "cli_coverage": {
            "status": "missing" if force_host_rpc_mode else "legacy_heuristic",
            "complete": False,
            "integrity_status": str(CliArchiveIntegrityStatus.UNKNOWN),
            "archive_protocol": (
                CLI_ARCHIVE_PROTOCOL_WINDOWED if force_host_rpc_mode else CLI_ARCHIVE_PROTOCOL_LEGACY_HEURISTIC
            ),
            "legacy_pre_7_6": not force_host_rpc_mode,
            "observed_count": 0,
            "observed_total_count": 0,
            "trusted_total": None,
            "total": None,
            "observed_calls_by_family": {},
            "observed_exec_ms_by_family": {},
            "source": (
                CLI_MEASUREMENT_SOURCE_HOST_RPC if force_host_rpc_mode else CLI_MEASUREMENT_SOURCE_LEGACY
            ),
            "version": (
                CLI_MEASUREMENT_SCHEMA_VERSION if force_host_rpc_mode else CLI_MEASUREMENT_LEGACY_VERSION
            ),
            "legacy": not force_host_rpc_mode,
            "windows_total": 0,
            "windows_closed": 0,
            "windows_unclosed": 0,
            "windows_incomplete": 0,
            "gaps_count": 0,
            "gaps": [],
            "uncovered_scope": list(CLI_EXEC_UNCOVERED_SCOPE),
            "result_counts_by_family": {},
        },
        "cli_integrity_warnings": [],
        "pf_context_index": {},
    }
    conn = _open_ro_sqlite(db_path)
    if conn is None:
        if force_host_rpc_mode:
            result["cli_integrity_warnings"] = [
                IntegrityWarning(
                    code="cli_exec_missing_session_recorder",
                    message=(
                        f"worker {worker_id}: session database unavailable for host RPC CLI evidence; "
                        "leaving uncovered CLI totals null."
                    ),
                    expected="readable_session_db",
                    actual="missing_or_unreadable",
                )
            ]
        return result

    try:
        cli_ev = collect_cli_execution_evidence(
            conn,
            worker_id=worker_id,
            step_index=step_index,
            archive_state=resolved_archive_state,
        )
        use_host_rpc = bool(cli_ev["has_real_evidence"] or force_host_rpc_mode)

        logical_id_to_turn: dict[str, int] = {}
        if _has_table(conn, "attempts"):
            att_cols = _table_columns(conn, "attempts")
            sel_bh = "body_hash" if "body_hash" in att_cols else "NULL AS body_hash"
            if step_index is not None:
                if "step_index" in att_cols:
                    att_rows = conn.execute(
                        f"SELECT id, logical_id, {sel_bh} FROM attempts WHERE step_index = ? ORDER BY id ASC",
                        (int(step_index),),
                    ).fetchall()
                else:
                    att_rows = []
            else:
                att_rows = conn.execute(
                    f"SELECT id, logical_id, {sel_bh} FROM attempts ORDER BY id ASC"
                ).fetchall()
            seen_att_ids: set[int] = set()
            body_hashes: list[str] = []
            distinct_hashes: set[str] = set()
            for r in att_rows:
                aid = int(r["id"])
                if aid in seen_att_ids:
                    continue
                seen_att_ids.add(aid)
                lid = str(r["logical_id"] or "")
                if lid and lid not in logical_id_to_turn:
                    logical_id_to_turn[lid] = len(logical_id_to_turn) + 1
                bh = str(r["body_hash"] or "").strip()
                if bh:
                    body_hashes.append(bh)
                    distinct_hashes.add(bh)
            result["attempts_count"] = len(seen_att_ids)
            result["distinct_body_hashes"] = len(distinct_hashes)

            known_body_hashes: set[str] = set()
            if _has_table(conn, "body_entries"):
                result["body_entries_count"] = int(conn.execute("SELECT COUNT(*) FROM body_entries").fetchone()[0])
                for br in conn.execute("SELECT hash FROM body_entries").fetchall():
                    known_body_hashes.add(str(br[0]))
            if _has_table(conn, "body_messages"):
                result["body_messages_count"] = int(conn.execute("SELECT COUNT(*) FROM body_messages").fetchone()[0])
            if _has_table(conn, "bodies_legacy"):
                for br in conn.execute("SELECT hash FROM bodies_legacy").fetchall():
                    known_body_hashes.add(str(br[0]))
            # Fallback for old DBs where `bodies` was still a table.
            bodies_row = conn.execute("SELECT type FROM sqlite_master WHERE name='bodies'").fetchone()
            if bodies_row is not None and str(bodies_row[0]) == "table":
                for br in conn.execute("SELECT hash FROM bodies").fetchall():
                    known_body_hashes.add(str(br[0]))

            resolved = sum(1 for bh in body_hashes if bh in known_body_hashes)
            unresolved = len(seen_att_ids) - resolved
            result["resolved_body_attempts"] = resolved
            result["unresolved_body_attempts"] = unresolved
            result["all_attempts_have_body"] = len(seen_att_ids) > 0 and unresolved == 0

        telemetry_duration_by_call: dict[tuple[str, str], int] = {}
        if _has_table(conn, "events"):
            ev_cols = _table_columns(conn, "events")
            if step_index is not None:
                if "step_index" in ev_cols:
                    result["events_count"] = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM events WHERE step_index = ?",
                            (int(step_index),),
                        ).fetchone()[0]
                    )
                    ev_rows = conn.execute(
                        "SELECT detail FROM events WHERE kind = 'tool_telemetry' AND step_index = ? ORDER BY id ASC",
                        (int(step_index),),
                    ).fetchall()
                else:
                    ev_rows = []
            else:
                result["events_count"] = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
                ev_rows = conn.execute(
                    "SELECT detail FROM events WHERE kind = 'tool_telemetry' ORDER BY id ASC"
                ).fetchall()
            for er in ev_rows:
                raw_d = er[0]
                if not isinstance(raw_d, str) or not raw_d:
                    continue
                with contextlib.suppress(ValueError):
                    d = json.loads(raw_d)
                    if isinstance(d, dict):
                        lid = str(d.get("logical_id") or "")
                        cid = str(d.get("call_id") or "")
                        dms = d.get("duration_ms")
                        if lid and cid and isinstance(dms, (int, float)) and not isinstance(dms, bool):
                            telemetry_duration_by_call[(lid, cid)] = max(0, round(float(dms)))

        if _has_table(conn, "receipts"):
            rc_cols = _table_columns(conn, "receipts")
            sel_call_id = "call_id" if "call_id" in rc_cols else "'' AS call_id"
            sel_args = "arguments" if "arguments" in rc_cols else "'{}' AS arguments"
            if step_index is not None:
                if "step_index" in rc_cols:
                    rows = conn.execute(
                        f"SELECT id, logical_id, {sel_call_id}, name, {sel_args}, result "
                        "FROM receipts WHERE step_index = ? ORDER BY id ASC",
                        (int(step_index),),
                    ).fetchall()
                else:
                    rows = []
            else:
                rows = conn.execute(
                    f"SELECT id, logical_id, {sel_call_id}, name, {sel_args}, result FROM receipts ORDER BY id ASC"
                ).fetchall()
            seen_rc_ids: set[int] = set()
            seen_lids: set[str] = set()
            tool_calls_by_name: dict[str, int] = {}
            tool_exec_ms_by_name: dict[str, int] = {}
            legacy_cli_calls_by_family: dict[str, int] = {}
            legacy_cli_exec_ms_by_family: dict[str, int] = {}
            legacy_cli_invocations: list[dict[str, Any]] = []
            pf_context_index: dict[tuple[str, str, str], str] = {}
            error_receipts = 0

            for r in rows:
                rid = int(r["id"])
                if rid in seen_rc_ids:
                    continue
                seen_rc_ids.add(rid)
                lid = str(r["logical_id"] or "")
                cid = str(r["call_id"] or "")
                tname = str(r["name"] or "")
                if lid:
                    seen_lids.add(lid)
                if lid and lid not in logical_id_to_turn:
                    logical_id_to_turn[lid] = len(logical_id_to_turn) + 1

                args_obj: dict[str, Any] = {}
                with contextlib.suppress(ValueError):
                    parsed_a = json.loads(r["arguments"]) if r["arguments"] else {}
                    if isinstance(parsed_a, dict):
                        args_obj = parsed_a
                res_obj: dict[str, Any] = {}
                with contextlib.suppress(ValueError):
                    parsed_r = json.loads(r["result"]) if r["result"] else {}
                    if isinstance(parsed_r, dict):
                        res_obj = parsed_r

                if res_obj.get("error"):
                    error_receipts += 1

                pf_ctx = res_obj.get("pf_context")
                if isinstance(pf_ctx, str) and pf_ctx and lid and cid:
                    pf_context_index[(worker_id, lid, cid)] = _sha256_text(pf_ctx)

                dur_raw = res_obj.get("duration_ms")
                if isinstance(dur_raw, (int, float)) and not isinstance(dur_raw, bool):
                    dur_ms = max(0, round(float(dur_raw)))
                else:
                    dur_ms = telemetry_duration_by_call.get((lid, cid), 0)

                if tname:
                    tool_calls_by_name[tname] = tool_calls_by_name.get(tname, 0) + 1
                    tool_exec_ms_by_name[tname] = tool_exec_ms_by_name.get(tname, 0) + dur_ms

                # LEGACY FALLBACK ONLY: Never parse shell text when real host RPC evidence is active!
                if not use_host_rpc and tname == "bash":
                    cmd = str(args_obj.get("command") or "")
                    analysis = _analyze_shell_cli_command(cmd)
                    invocations = analysis["invocations"]
                    if invocations:
                        pure_family: str | None = analysis["pure_single_family"]
                        raw_ec = res_obj.get("exit_code")
                        exit_code = int(raw_ec) if isinstance(raw_ec, int) and not isinstance(raw_ec, bool) else None
                        output_text = str(res_obj.get("output") or "")
                        raw_bytes = res_obj.get("bytes")
                        if isinstance(raw_bytes, int) and not isinstance(raw_bytes, bool):
                            stdout_bytes = max(0, raw_bytes)
                        else:
                            stdout_bytes = len(output_text.encode("utf-8"))
                        turn_idx = logical_id_to_turn.get(lid, 0)
                        multi_cli = len(invocations) > 1 or bool(analysis["has_output_builtin"])
                        for inv in invocations:
                            family = str(inv["family"])
                            subcmd = str(inv["subcommand"])
                            seg_exit_masked = bool(inv["exit_masked"])
                            dur_attributed = pure_family == family
                            exit_code_masked = False
                            if dur_attributed:
                                if exit_code is not None and exit_code != 0:
                                    cli_error = True
                                elif (exit_code is None or exit_code == 0) and seg_exit_masked:
                                    exit_code_masked = _detect_masked_cli_error(
                                        family,
                                        subcmd,
                                        output_text,
                                        multi_cli_in_receipt=multi_cli,
                                    )
                                    cli_error = exit_code_masked
                                else:
                                    cli_error = False
                            else:
                                cli_error = False

                            legacy_cli_calls_by_family[family] = legacy_cli_calls_by_family.get(family, 0) + 1
                            legacy_cli_invocations.append(
                                {
                                    "worker_id": worker_id,
                                    "turn_idx": turn_idx,
                                    "logical_id": lid,
                                    "call_id": cid,
                                    "family": family,
                                    "subcommand": subcmd,
                                    "exit_code": exit_code,
                                    "cli_error": cli_error,
                                    "exit_code_masked": exit_code_masked,
                                    "duration_ms": dur_ms,
                                    "duration_attributed": dur_attributed,
                                    "stdout_bytes": stdout_bytes,
                                    "source": CLI_MEASUREMENT_SOURCE_LEGACY,
                                    "legacy": True,
                                }
                            )
                        if pure_family is not None:
                            legacy_cli_exec_ms_by_family[pure_family] = (
                                legacy_cli_exec_ms_by_family.get(pure_family, 0) + dur_ms
                            )

            result["receipts_count"] = len(seen_rc_ids)
            result["distinct_logical_ids"] = len(seen_lids)
            result["error_receipts"] = error_receipts
            result["tool_calls_total"] = sum(tool_calls_by_name.values())
            result["tool_exec_ms_total"] = sum(tool_exec_ms_by_name.values())
            result["tool_calls_by_name"] = dict(sorted(tool_calls_by_name.items()))
            result["tool_exec_ms_by_name"] = dict(sorted(tool_exec_ms_by_name.items()))
            result["pf_context_index"] = pf_context_index
            if not use_host_rpc:
                result["cli_calls_by_family"] = dict(sorted(legacy_cli_calls_by_family.items()))
                result["cli_exec_ms_by_family"] = dict(sorted(legacy_cli_exec_ms_by_family.items()))
                result["cli_invocations"] = legacy_cli_invocations

        if use_host_rpc:
            result["cli_measurement_source"] = CLI_MEASUREMENT_SOURCE_HOST_RPC
            result["cli_measurement_version"] = CLI_MEASUREMENT_SCHEMA_VERSION
            result["cli_measurement_legacy"] = False
            cli_warnings: list[IntegrityWarning] = list(cli_ev["warnings"])
            if not cli_ev["has_real_evidence"]:
                cli_warnings.append(
                    IntegrityWarning(
                        code="cli_exec_missing_session_recorder",
                        message=(
                            f"worker {worker_id}: host RPC CLI evidence expected but missing in session.sqlite3; "
                            "leaving uncovered CLI totals null."
                        ),
                        expected=CLI_MEASUREMENT_SOURCE_HOST_RPC,
                        actual="missing",
                    )
                )
            coverage_ok = bool(cli_ev["has_real_evidence"] and cli_ev["coverage_complete"])
            status_label = (
                "covered"
                if coverage_ok
                else ("missing" if not cli_ev["has_real_evidence"] else "degraded")
            )
            result["cli_invocations"] = list(cli_ev["invocations"])
            result["cli_calls_by_family"] = (
                dict(cli_ev["cli_calls_by_family"]) if coverage_ok else None
            )
            result["cli_exec_ms_by_family"] = (
                dict(cli_ev["cli_exec_ms_by_family"]) if coverage_ok else None
            )
            result["cli_integrity_warnings"] = cli_warnings
            result["cli_coverage"] = {
                "status": status_label,
                "complete": coverage_ok,
                "integrity_status": (
                    cli_ev["integrity_status"]
                    if cli_ev["has_real_evidence"]
                    else str(CliArchiveIntegrityStatus.UNKNOWN)
                ),
                "archive_protocol": (
                    cli_ev["archive_protocol"]
                    if cli_ev["has_real_evidence"]
                    else CLI_ARCHIVE_PROTOCOL_WINDOWED
                ),
                "legacy_pre_7_6": bool(cli_ev["legacy_pre_7_6"]) if cli_ev["has_real_evidence"] else False,
                "source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
                "version": CLI_MEASUREMENT_SCHEMA_VERSION,
                "legacy": False,
                "observed_count": int(cli_ev["observed_count"]),
                "observed_total_count": int(cli_ev["observed_total_count"]),
                "trusted_total": cli_ev["trusted_total"] if coverage_ok else None,
                "total": cli_ev["trusted_total"] if coverage_ok else None,
                "observed_calls_by_family": dict(cli_ev["observed_calls_by_family"]),
                "observed_exec_ms_by_family": dict(cli_ev["observed_exec_ms_by_family"]),
                "expected_total_count": cli_ev["expected_total_count"],
                "write_failures": int(cli_ev["write_failures"]),
                "last_error": cli_ev["last_error"],
                "windows_total": int(cli_ev["windows_total"]),
                "windows_closed": int(cli_ev["windows_closed"]),
                "windows_unclosed": int(cli_ev["windows_unclosed"]),
                "windows_incomplete": int(cli_ev["windows_incomplete"]),
                "gaps_count": int(cli_ev["gaps_count"]),
                "gaps": list(cli_ev["gaps"]),
                "result_counts_by_family": dict(cli_ev["result_counts_by_family"]),
                "uncovered_scope": list(CLI_EXEC_UNCOVERED_SCOPE),
                "subcommand_timing_excluded_from_tool_exec_ms_total": True,
            }
        else:
            legacy_obs_count = len(result["cli_invocations"])
            result["cli_measurement_source"] = CLI_MEASUREMENT_SOURCE_LEGACY
            result["cli_measurement_version"] = CLI_MEASUREMENT_LEGACY_VERSION
            result["cli_measurement_legacy"] = True
            result["cli_integrity_warnings"] = []
            result["cli_coverage"] = {
                "status": "legacy_heuristic",
                "complete": False,
                "integrity_status": str(CliArchiveIntegrityStatus.UNKNOWN),
                "archive_protocol": CLI_ARCHIVE_PROTOCOL_LEGACY_HEURISTIC,
                "legacy_pre_7_6": True,
                "source": CLI_MEASUREMENT_SOURCE_LEGACY,
                "version": CLI_MEASUREMENT_LEGACY_VERSION,
                "legacy": True,
                "observed_count": legacy_obs_count,
                "observed_total_count": legacy_obs_count,
                "trusted_total": None,
                "total": None,
                "observed_calls_by_family": dict(result["cli_calls_by_family"] or {}),
                "observed_exec_ms_by_family": dict(result["cli_exec_ms_by_family"] or {}),
                "windows_total": 0,
                "windows_closed": 0,
                "windows_unclosed": 0,
                "windows_incomplete": 0,
                "gaps_count": 0,
                "gaps": [],
                "legacy_heuristic_fields": list(CLI_LEGACY_HEURISTIC_FIELDS),
                "uncovered_scope": list(CLI_EXEC_UNCOVERED_SCOPE),
            }
    finally:
        conn.close()

    return result


def collect_board_traceability(board_conn: sqlite3.Connection | None) -> dict[str, Any]:
    """Collect deterministic objective metadata, messages, member states, and epochs from `board.sqlite3`."""
    out: dict[str, Any] = {
        "present": board_conn is not None,
        "protocol": None,
        "schema_version": None,
        "global_phase": None,
        "step_index": None,
        "finalized": False,
        "notes_count": 0,
        "events_count": 0,
        "notes": [],
        "isolated_workers": [],
        "isolation_reasons": {},
        "member_states": {},
        "final_acceptance_epoch": None,
        "latest_acceptance_epoch": None,
        "finalized_epochs_by_step": {},
    }
    if board_conn is None:
        return out

    meta: dict[str, str] = {}
    if _has_table(board_conn, "meta"):
        for r in board_conn.execute("SELECT key, value FROM meta").fetchall():
            meta[str(r["key"])] = str(r["value"])

    sv = meta.get("schema_version", "")
    pm = meta.get("protocol_mode", "")
    is_free = sv == BOARD_SCHEMA_VERSION_V2 or pm == str(BoardProtocol.FREE_COLLAB)
    out["schema_version"] = sv or None
    out["protocol"] = str(BoardProtocol.FREE_COLLAB) if is_free else str(BoardProtocol.CLAIM_BOARD)
    out["global_phase"] = meta.get("global_phase") or None
    if meta.get("step_index", "").isdigit():
        out["step_index"] = int(meta["step_index"])
    out["finalized"] = meta.get("finalized") == "1" or meta.get("global_phase") == "finalized"

    if _has_table(board_conn, "events"):
        out["events_count"] = int(board_conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])

    if is_free and _has_table(board_conn, "notes"):
        notes_rows = board_conn.execute(
            "SELECT id, event_seq, ts, worker_id, step_index, body FROM notes ORDER BY id ASC"
        ).fetchall()
        notes_list: list[dict[str, Any]] = []
        for nr in notes_rows:
            body_text = str(nr["body"] or "")
            notes_list.append(
                {
                    "id": int(nr["id"]),
                    "event_seq": int(nr["event_seq"]),
                    "ts": str(nr["ts"]),
                    "worker_id": str(nr["worker_id"]),
                    "step_index": int(nr["step_index"]),
                    "body_chars": len(body_text),
                    "body_sha256": _sha256_text(body_text),
                }
            )
        out["notes_count"] = len(notes_list)
        out["notes"] = notes_list
    elif _has_table(board_conn, "events"):
        ev_notes = board_conn.execute(
            "SELECT id, ts, worker_id, detail FROM events WHERE action = 'note' ORDER BY id ASC"
        ).fetchall()
        notes_list = []
        for idx, nr in enumerate(ev_notes, start=1):
            body_text = str(nr["detail"] or "")
            notes_list.append(
                {
                    "id": idx,
                    "event_seq": int(nr["id"]),
                    "ts": str(nr["ts"]),
                    "worker_id": str(nr["worker_id"]),
                    "step_index": 1,
                    "body_chars": len(body_text),
                    "body_sha256": _sha256_text(body_text),
                }
            )
        out["notes_count"] = len(notes_list)
        out["notes"] = notes_list

    if is_free and _has_table(board_conn, "members"):
        mem_cols = _table_columns(board_conn, "members")
        sel_iso = "isolated_reason" if "isolated_reason" in mem_cols else "'' AS isolated_reason"
        sel_rtv = "ready_trunk_version" if "ready_trunk_version" in mem_cols else "'' AS ready_trunk_version"
        sel_lpt = "last_published_trunk" if "last_published_trunk" in mem_cols else "'' AS last_published_trunk"
        for mr in board_conn.execute(
            f"SELECT worker_id, state, {sel_iso}, {sel_rtv}, {sel_lpt} FROM members ORDER BY worker_id ASC"
        ).fetchall():
            wid = str(mr["worker_id"])
            st = str(mr["state"])
            iso_reason = str(mr["isolated_reason"] or "").strip()
            out["member_states"][wid] = {
                "state": st,
                "ready_trunk_version": str(mr["ready_trunk_version"] or "") or None,
                "last_published_trunk": str(mr["last_published_trunk"] or "") or None,
                "isolated_reason": iso_reason or None,
            }
            if st == "isolated":
                out["isolated_workers"].append(wid)
                if iso_reason:
                    out["isolation_reasons"][wid] = iso_reason

    if is_free and _has_table(board_conn, "acceptance_epochs"):
        ep_rows = board_conn.execute(
            """
            SELECT epoch, step_index, verifier_id, available_members, bound_trunk_version,
                   review_manifest_digest, status, revoked_reason, export_state,
                   export_manifest_digest, created_at, updated_at
            FROM acceptance_epochs
            ORDER BY epoch ASC
            """
        ).fetchall()
        for er in ep_rows:
            avail: list[str] = []
            with contextlib.suppress(ValueError):
                parsed_av = json.loads(str(er["available_members"] or "[]"))
                if isinstance(parsed_av, list):
                    avail = [str(x) for x in parsed_av]
            rec = {
                "epoch": int(er["epoch"]),
                "step_index": int(er["step_index"]),
                "verifier_id": str(er["verifier_id"]),
                "available_members": avail,
                "bound_trunk_version": str(er["bound_trunk_version"] or "") or None,
                "review_manifest_digest": str(er["review_manifest_digest"] or "") or None,
                "status": str(er["status"]),
                "revoked_reason": str(er["revoked_reason"] or "") or None,
                "export_state": str(er["export_state"] or "") or None,
                "export_manifest_digest": str(er["export_manifest_digest"] or "") or None,
                "created_at": str(er["created_at"] or "") or None,
                "updated_at": str(er["updated_at"] or "") or None,
            }
            out["latest_acceptance_epoch"] = rec
            if rec["status"] == "finalized":
                out["finalized_epochs_by_step"][str(rec["step_index"])] = rec
                if out["step_index"] is None or rec["step_index"] == out["step_index"]:
                    out["final_acceptance_epoch"] = rec
                    out["finalized"] = True

    return out


def _resolve_multistep_export_fallback(root: Path) -> tuple[Path | None, str | None]:
    """Fallback export directory resolution for Multi-step-SWE runs when top-level export is absent."""
    # 1. Check persisted `chain_report.json` or `verifier/verification.json["multi_step"]` last step export_dir.
    report_sources: list[dict[str, Any]] = []
    for candidate in (
        root / "steps" / "chain_report.json",
        root / VERIFIER_DIRNAME / "steps" / "chain_report.json",
    ):
        if candidate.is_file():
            with contextlib.suppress(ValueError, OSError):
                parsed = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    report_sources.append(parsed)

    ver_json = root / VERIFIER_DIRNAME / "verification.json"
    if ver_json.is_file():
        with contextlib.suppress(ValueError, OSError):
            parsed = json.loads(ver_json.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and isinstance(parsed.get("multi_step"), dict):
                report_sources.append(parsed["multi_step"])

    for report in report_sources:
        raw_steps = report.get("steps")
        if isinstance(raw_steps, list):
            for step_rec in reversed(raw_steps):
                if not isinstance(step_rec, Mapping):
                    continue
                if step_submission_type(step_rec) == SubmissionType.PROVISIONAL_CAP:
                    continue
                for key in ("export_dir", "snapshot_dir", "workspace_dir"):
                    raw_dir = step_rec.get(key)
                    if not isinstance(raw_dir, str) or not raw_dir.strip():
                        continue
                    cand = Path(raw_dir)
                    cand = (root / cand).resolve() if not cand.is_absolute() else cand.resolve()
                    if cand.is_dir():
                        try:
                            rel = cand.relative_to(root).as_posix()
                        except ValueError:
                            rel = str(cand)
                        return cand, rel

    # 2. Fallback to latest `steps/*/workspace` directory.
    steps_root = root / "steps"
    if steps_root.is_dir():
        step_dirs = sorted(
            (p for p in steps_root.iterdir() if p.is_dir() and (p / "workspace").is_dir()),
            key=lambda p: p.name,
            reverse=True,
        )
        if step_dirs:
            ws_dir = step_dirs[0] / "workspace"
            return ws_dir, ws_dir.relative_to(root).as_posix()

    # 3. Fallback to latest `verifier/steps/*/trunk-export` directory.
    ver_steps_root = root / VERIFIER_DIRNAME / "steps"
    if ver_steps_root.is_dir():
        ver_step_dirs = sorted(
            (p for p in ver_steps_root.iterdir() if p.is_dir() and (p / "trunk-export").is_dir()),
            key=lambda p: p.name,
            reverse=True,
        )
        if ver_step_dirs:
            exp_dir = ver_step_dirs[0] / "trunk-export"
            return exp_dir, exp_dir.relative_to(root).as_posix()

    return None, None


def _git_rev_parse(git_dir: Path, ref: str = "HEAD") -> str | None:
    if not git_dir.exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-c", "safe.directory=*", f"--git-dir={git_dir}", "rev-parse", ref],
            env=_clean_git_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode == 0:
        val = proc.stdout.strip()
        if val:
            return val
    return None


def collect_trunk_provenance(
    run_dir: Path,
    *,
    arm: Arm,
    mode: RunMode,
    run_state: RunState,
    run_config: Mapping[str, Any] | None,
    board_trace: Mapping[str, Any],
    store_conn: sqlite3.Connection | None,
) -> dict[str, Any]:
    """Build deterministic provenance tying official grading back to the final submitted trunk version."""
    root = Path(run_dir).resolve()
    is_single = mode == RunMode.SINGLE or run_state.workers_count == 1
    delivery_mode = "direct_workspace" if is_single else "shared_trunk"

    board_step = board_trace.get("step_index")
    final_ep = board_trace.get("final_acceptance_epoch")
    latest_ep = board_trace.get("latest_acceptance_epoch")
    latest_matches_step = isinstance(latest_ep, dict) and (
        board_step is None or latest_ep.get("step_index") == board_step
    )
    latest_is_revoked = latest_matches_step and latest_ep.get("status") == "revoked"
    active_ep = (
        final_ep
        if isinstance(final_ep, dict)
        else (latest_ep if latest_matches_step and not latest_is_revoked else None)
    )

    if isinstance(active_ep, dict):
        verifier_id = active_ep.get("verifier_id")
        acceptance_epoch = active_ep.get("epoch")
        bound_trunk_version = active_ep.get("bound_trunk_version")
        export_manifest_digest = active_ep.get("export_manifest_digest")
    elif latest_is_revoked:
        # Authoritative board revoked the latest epoch and no finalized epoch exists:
        # never expose stale pre-revocation bindings from `run_state.json`.
        verifier_id = None
        acceptance_epoch = None
        bound_trunk_version = None
        export_manifest_digest = None
    else:
        verifier_id = run_state.verifier_id
        acceptance_epoch = run_state.acceptance_epoch
        bound_trunk_version = run_state.bound_trunk_version
        export_manifest_digest = None

    if is_single:
        finalized = run_state.status == RunStatus.COMPLETED
        export_candidate = root / "final-workspace"
        export_dir = "final-workspace" if export_candidate.is_dir() else None
    else:
        finalized = bool(board_trace.get("finalized"))
        export_candidate = root / VERIFIER_DIRNAME / "trunk-export"
        export_dir = f"{VERIFIER_DIRNAME}/trunk-export" if export_candidate.is_dir() else None

    if export_dir is None:
        fallback_path, fallback_rel = _resolve_multistep_export_fallback(root)
        if fallback_path is not None and fallback_rel is not None:
            export_candidate = fallback_path
            export_dir = fallback_rel

    export_manifest_algorithm: str | None = None
    if export_manifest_digest is None and export_dir is not None:
        with contextlib.suppress(OSError):
            export_manifest_digest = compute_workspace_manifest_digest(export_candidate)
            export_manifest_algorithm = MANIFEST_ALGORITHM_V1

    # Inspect `current.json` pointer (if present) for unified verification identity metadata.
    current_ptr: dict[str, Any] | None = None
    for ptr_candidate in (
        root / VERIFIER_DIRNAME / CURRENT_POINTER_FILENAME,
        (export_candidate.parent / VERIFIER_DIRNAME / CURRENT_POINTER_FILENAME) if export_dir else None,
    ):
        if ptr_candidate is not None and ptr_candidate.is_file():
            with contextlib.suppress(OSError, ValueError):
                parsed_ptr = json.loads(ptr_candidate.read_text(encoding="utf-8"))
                if isinstance(parsed_ptr, dict):
                    current_ptr = parsed_ptr
                    break
    if isinstance(current_ptr, dict):
        if export_manifest_algorithm is None and isinstance(current_ptr.get("manifest_algorithm"), str):
            export_manifest_algorithm = str(current_ptr["manifest_algorithm"])
        if export_manifest_digest is None and isinstance(current_ptr.get("manifest_digest"), str):
            export_manifest_digest = str(current_ptr["manifest_digest"])

    final_trunk_ref: str | None = None
    latest_publication_id: int | None = None
    if arm == Arm.GIT:
        bare_git = root / GIT_STATE_DIRNAME / "bare.git"
        main_sha = _git_rev_parse(bare_git, "refs/heads/main") or _git_rev_parse(bare_git, "HEAD")
        final_trunk_ref = (bound_trunk_version or main_sha) if (is_single or finalized) else main_sha
    else:
        if store_conn is not None and _has_table(store_conn, "publications"):
            row = store_conn.execute("SELECT MAX(id) FROM publications").fetchone()
            if row is not None and row[0] is not None:
                latest_publication_id = int(row[0])
        actual_pf_ref = f"pub:{latest_publication_id}" if latest_publication_id is not None else None
        final_trunk_ref = (bound_trunk_version or actual_pf_ref) if (is_single or finalized) else actual_pf_ref

    ver_json = root / VERIFIER_DIRNAME / "verification.json"
    step_index = (
        run_state.step_index
        if run_state.step_index is not None
        else (
            int(board_trace["step_index"])
            if isinstance(board_trace.get("step_index"), int)
            else (
                int(run_config["step_index"])
                if isinstance(run_config, Mapping)
                and isinstance(run_config.get("step_index"), int)
                and not isinstance(run_config.get("step_index"), bool)
                else None
            )
        )
    )
    step_name = run_state.step_name or (
        str(run_config["step_name"])
        if isinstance(run_config, Mapping) and isinstance(run_config.get("step_name"), str)
        else None
    )

    return {
        "delivery_mode": delivery_mode,
        "board_protocol": None if is_single else (board_trace.get("protocol") or run_state.board_protocol),
        "finalized": finalized,
        "verifier_id": verifier_id,
        "acceptance_epoch": acceptance_epoch,
        "bound_trunk_version": bound_trunk_version,
        "final_trunk_ref": final_trunk_ref,
        "latest_publication_id": latest_publication_id if arm == Arm.PF else None,
        "export_dir": export_dir,
        "export_manifest_digest": export_manifest_digest,
        "export_manifest_algorithm": export_manifest_algorithm,
        "verification_identity_digest": (
            current_ptr.get("identity_digest") if isinstance(current_ptr, dict) else None
        ),
        "submission_generation": (
            current_ptr.get("submission_generation") if isinstance(current_ptr, dict) else None
        ),
        "verification_attempt_id": (
            current_ptr.get("active_attempt_id") if isinstance(current_ptr, dict) else None
        ),
        "verification_path": f"{VERIFIER_DIRNAME}/verification.json" if ver_json.is_file() else None,
        "step_index": step_index,
        "step_name": step_name,
    }


def collect_pf_side_channel_evidence(
    store_conn: sqlite3.Connection | None,
    *,
    receipt_pf_context_index: Mapping[tuple[str, str, str], str],
) -> dict[str, Any]:
    """Collect PF-ONLY objective side-channel provenance facts (ZERO heuristic intent inference)."""
    out: dict[str, Any] = {
        "store_db_path": f"{PF_STATE_DIRNAME}/{STORE_DB_FILENAME}",
        "store_present": store_conn is not None,
        "publications_count": 0,
        "agent_publications_count": 0,
        "system_workspace_injections_count": 0,
        "latest_publication_id": None,
        "activities_count": 0,
        "pf_trace_overhead_ms": None,
        "passive_notices_by_kind": {str(k): 0 for k in PassiveNoticeKind},
        "passive_notice_anchors": [],
        "stale_notice_events_total": 0,
        "stale_notice_events": [],
        "notice_accounting": {
            "delivered": 0,
            "generated_undelivered": 0,
            "generated": 0,
            "selected_for_request": 0,
            "unknown": 0,
            "suppressed_dedup": 0,
            "ignored_not_eligible": 0,
        },
        "dead_ends": {"total": 0, "with_note": 0, "records": []},
        "sync_events": {"total": 0, "synced": 0, "noop": 0, "conflict": 0},
        "conflict_events": {"total": 0, "by_op": {"sync": 0, "publish": 0}},
    }
    if store_conn is None:
        return out

    # Map session_id -> worker_id so passive notice anchors join cleanly to `workers/<wid>/session.sqlite3`.
    session_to_worker: dict[str, str] = {}
    if _has_table(store_conn, "sessions"):
        sess_cols = _table_columns(store_conn, "sessions")
        if "worker_id" in sess_cols:
            for sr in store_conn.execute("SELECT id, worker_id FROM sessions").fetchall():
                sid = str(sr["id"])
                wid = str(sr["worker_id"] or sid)
                session_to_worker[sid] = wid
        else:
            for sr in store_conn.execute("SELECT id FROM sessions").fetchall():
                sid = str(sr["id"])
                session_to_worker[sid] = sid

    if _has_table(store_conn, "publications"):
        pub_row = store_conn.execute("SELECT COUNT(*), MAX(id) FROM publications").fetchone()
        if pub_row is not None:
            out["publications_count"] = int(pub_row[0] or 0)
            out["latest_publication_id"] = int(pub_row[1]) if pub_row[1] is not None else None
        pub_cols = _table_columns(store_conn, "publications")
        if "session" in pub_cols:
            agent_row = store_conn.execute(
                "SELECT COUNT(*) FROM publications WHERE id > 1 AND session IS NOT NULL"
            ).fetchone()
            if agent_row is not None:
                out["agent_publications_count"] = int(agent_row[0] or 0)
            if "origin" in pub_cols:
                sys_row = store_conn.execute(
                    "SELECT COUNT(*) FROM publications WHERE session IS NULL AND origin = 'step_workdir_overlay'"
                ).fetchone()
                if sys_row is not None:
                    out["system_workspace_injections_count"] = int(sys_row[0] or 0)

    if _has_table(store_conn, "activities"):
        out["activities_count"] = int(store_conn.execute("SELECT COUNT(*) FROM activities").fetchone()[0])
        act_cols = _table_columns(store_conn, "activities")
        if "trace_overhead_ms" in act_cols:
            ov_row = store_conn.execute(
                "SELECT COUNT(trace_overhead_ms), COALESCE(SUM(trace_overhead_ms), 0) "
                "FROM activities WHERE trace_overhead_ms IS NOT NULL"
            ).fetchone()
            if ov_row is not None and int(ov_row[0] or 0) > 0:
                out["pf_trace_overhead_ms"] = int(ov_row[1] or 0)

    if _has_table(store_conn, "pf_notice_deliveries"):
        nd_cols = _table_columns(store_conn, "pf_notice_deliveries")
        sel_lid = "logical_id" if "logical_id" in nd_cols else "NULL AS logical_id"
        sel_cid = "call_id" if "call_id" in nd_cols else "NULL AS call_id"
        sel_sha = "notice_sha256" if "notice_sha256" in nd_cols else "NULL AS notice_sha256"
        sel_eid = "event_id" if "event_id" in nd_cols else "NULL AS event_id"
        sel_ds = "delivery_state" if "delivery_state" in nd_cols else "NULL AS delivery_state"
        sel_dns = "delivered_at_ns" if "delivered_at_ns" in nd_cols else "NULL AS delivered_at_ns"
        anchors: list[dict[str, Any]] = []
        for nr in store_conn.execute(
            f"SELECT session, kind, target_key, delivered_at, {sel_lid}, {sel_cid}, {sel_sha}, "
            f"{sel_eid}, {sel_ds}, {sel_dns} "
            "FROM pf_notice_deliveries ORDER BY delivered_at ASC, session ASC, kind ASC, target_key ASC"
        ).fetchall():
            sess = str(nr["session"])
            wid = session_to_worker.get(sess, sess)
            kind = str(nr["kind"])
            raw_ds = str(nr["delivery_state"]) if nr["delivery_state"] else None
            eff_ds = raw_ds if raw_ds is not None else "unknown"
            # Legacy pre-R4 rows (delivery_state IS NULL) were only written after confirmation
            # or standalone emission; count delivered + legacy rows in passive_notices_by_kind
            # while tracking confirmed vs unknown separately in notice_accounting.
            if kind in out["passive_notices_by_kind"] and (raw_ds is None or raw_ds == "delivered"):
                out["passive_notices_by_kind"][kind] += 1
            acct = out["notice_accounting"]
            if raw_ds == "delivered":
                acct["delivered"] += 1
            elif raw_ds == "generated":
                acct["generated_undelivered"] += 1
                acct["generated"] += 1
            elif raw_ds == "selected_for_request":
                acct["generated_undelivered"] += 1
                acct["selected_for_request"] += 1
            else:
                acct["generated_undelivered"] += 1
                acct["unknown"] += 1
            lid = str(nr["logical_id"]) if nr["logical_id"] else None
            cid = str(nr["call_id"]) if nr["call_id"] else None
            sha = str(nr["notice_sha256"]) if nr["notice_sha256"] else None
            matched: bool | None = None
            if lid and cid:
                expected_sha = receipt_pf_context_index.get((wid, lid, cid)) or receipt_pf_context_index.get(
                    (sess, lid, cid)
                )
                if expected_sha is not None and sha is not None:
                    matched = expected_sha == sha
                elif expected_sha is not None:
                    matched = True
                else:
                    matched = False
            anchors.append(
                {
                    "session": sess,
                    "worker_id": wid,
                    "kind": kind,
                    "target_key": str(nr["target_key"]),
                    "delivered_at": str(nr["delivered_at"]),
                    "logical_id": lid,
                    "call_id": cid,
                    "notice_sha256": sha,
                    "event_id": str(nr["event_id"]) if nr["event_id"] else None,
                    "delivery_state": eff_ds,
                    "delivered_at_ns": int(nr["delivered_at_ns"]) if nr["delivered_at_ns"] is not None else None,
                    "receipt_matched": matched,
                }
            )
        out["passive_notice_anchors"] = anchors

    if _has_table(store_conn, "pf_stale_notice_events"):
        st_cols = _table_columns(store_conn, "pf_stale_notice_events")
        sel_eid = "event_id" if "event_id" in st_cols else "NULL AS event_id"
        sel_ds = "delivery_state" if "delivery_state" in st_cols else "NULL AS delivery_state"
        sel_fp = "target_fingerprint" if "target_fingerprint" in st_cols else "NULL AS target_fingerprint"
        sel_dns = "delivered_at_ns" if "delivered_at_ns" in st_cols else "NULL AS delivered_at_ns"
        sel_ch = "channel" if "channel" in st_cols else "NULL AS channel"
        sel_sup = "suppressed_count" if "suppressed_count" in st_cols else "NULL AS suppressed_count"
        sel_ign = "ignored_count" if "ignored_count" in st_cols else "NULL AS ignored_count"
        sel_lid = "logical_id" if "logical_id" in st_cols else "NULL AS logical_id"
        sel_cid = "call_id" if "call_id" in st_cols else "NULL AS call_id"
        st_rows = store_conn.execute(
            f"""
            SELECT id, session_id, cmd, attempt_id, stale_artifacts_count, stale_tests_count, created_at,
                   {sel_eid}, {sel_ds}, {sel_fp}, {sel_dns}, {sel_ch}, {sel_sup}, {sel_ign}, {sel_lid}, {sel_cid}
            FROM pf_stale_notice_events
            ORDER BY id ASC
            """
        ).fetchall()
        acct = out["notice_accounting"]
        emitted_events: list[dict[str, Any]] = []
        for r in st_rows:
            raw_ds = str(r["delivery_state"]) if r["delivery_state"] else None
            eff_ds = raw_ds if raw_ds is not None else "unknown"
            sup_cnt = int(r["suppressed_count"] or 0)
            ign_cnt = int(r["ignored_count"] or 0)
            if sup_cnt > 0:
                acct["suppressed_dedup"] += sup_cnt
            elif raw_ds == "suppressed_dedup":
                acct["suppressed_dedup"] += 1
            if ign_cnt > 0:
                acct["ignored_not_eligible"] += ign_cnt
            elif raw_ds == "ignored_not_eligible":
                acct["ignored_not_eligible"] += 1

            if raw_ds == "delivered":
                acct["delivered"] += 1
            elif raw_ds == "generated":
                acct["generated_undelivered"] += 1
                acct["generated"] += 1
            elif raw_ds == "selected_for_request":
                acct["generated_undelivered"] += 1
                acct["selected_for_request"] += 1
            elif raw_ds not in ("suppressed_dedup", "ignored_not_eligible"):
                acct["generated_undelivered"] += 1
                acct["unknown"] += 1

            emitted_events.append(
                {
                    "id": int(r["id"]),
                    "session_id": str(r["session_id"]),
                    "worker_id": session_to_worker.get(str(r["session_id"]), str(r["session_id"])),
                    "cmd": str(r["cmd"]),
                    "attempt_id": str(r["attempt_id"]) if r["attempt_id"] else None,
                    "stale_artifacts_count": int(r["stale_artifacts_count"]),
                    "stale_tests_count": int(r["stale_tests_count"]),
                    "created_at": float(r["created_at"]),
                    "event_id": str(r["event_id"]) if r["event_id"] else None,
                    "delivery_state": eff_ds,
                    "target_fingerprint": str(r["target_fingerprint"]) if r["target_fingerprint"] else None,
                    "delivered_at_ns": int(r["delivered_at_ns"]) if r["delivered_at_ns"] is not None else None,
                    "channel": str(r["channel"]) if r["channel"] else None,
                    "suppressed_count": sup_cnt,
                    "ignored_count": ign_cnt,
                    "logical_id": str(r["logical_id"]) if r["logical_id"] else None,
                    "call_id": str(r["call_id"]) if r["call_id"] else None,
                }
            )
        out["stale_notice_events_total"] = len(emitted_events)
        out["stale_notice_events"] = emitted_events

    if _has_table(store_conn, "pf_dead_ends"):
        de_rows = store_conn.execute(
            "SELECT dead_end_id, session_id, base_pub, note, created_at FROM pf_dead_ends ORDER BY created_at ASC"
        ).fetchall()
        records = []
        with_note = 0
        silent_discards = 0
        for r in de_rows:
            has_note = bool(str(r["note"] or "").strip())
            if has_note:
                with_note += 1
            else:
                silent_discards += 1
            records.append(
                {
                    "dead_end_id": str(r["dead_end_id"]),
                    "session_id": str(r["session_id"]),
                    "worker_id": session_to_worker.get(str(r["session_id"]), str(r["session_id"])),
                    "base_pub": int(r["base_pub"]),
                    "has_note": has_note,
                    "created_at": str(r["created_at"]),
                }
            )
        out["notice_accounting"]["ignored_not_eligible"] += silent_discards
        out["dead_ends"] = {"total": len(records), "with_note": with_note, "records": records}

    if _has_table(store_conn, "pf_sync_events"):
        sync_counts = {"total": 0, "synced": 0, "noop": 0, "conflict": 0}
        for r in store_conn.execute("SELECT state, COUNT(*) AS cnt FROM pf_sync_events GROUP BY state").fetchall():
            st = str(r["state"])
            cnt = int(r["cnt"])
            sync_counts["total"] += cnt
            if st in sync_counts:
                sync_counts[st] = cnt
        out["sync_events"] = sync_counts

    if _has_table(store_conn, "pf_conflict_events"):
        by_op = {"sync": 0, "publish": 0}
        total_cf = 0
        for r in store_conn.execute("SELECT op, COUNT(*) AS cnt FROM pf_conflict_events GROUP BY op").fetchall():
            op = str(r["op"])
            cnt = int(r["cnt"])
            total_cf += cnt
            if op in by_op:
                by_op[op] = cnt
        out["conflict_events"] = {"total": total_cf, "by_op": by_op}

    return out


# ---------------------------------------------------------------------------
# End-to-end Model Input Resolution Helper (for Audit & Verification)
# ---------------------------------------------------------------------------


def resolve_attempt_model_inputs(session_db_path: Path | str, attempt_id: int) -> dict[str, Any]:
    """Deterministically resolve an `attempts.id` back to its exact serialized LLM request messages.

    Follows the canonical `attempts.body_hash -> body_entries.message_ids -> body_messages`
    path (with `bodies` view fallback) strictly read-only.
    """
    db_path = Path(session_db_path).resolve()
    conn = _open_ro_sqlite(db_path)
    if conn is None:
        raise FileNotFoundError(f"Cannot open session database read-only: {db_path}")
    try:
        row = conn.execute(
            "SELECT id, logical_id, body_hash, status, purpose, observed FROM attempts WHERE id = ?",
            (int(attempt_id),),
        ).fetchone()
        if row is None:
            raise KeyError(f"Attempt {attempt_id} not found in {db_path}")
        body_hash = str(row["body_hash"])
        obs: dict[str, Any] = {}
        if isinstance(row["observed"], str) and row["observed"]:
            with contextlib.suppress(ValueError):
                parsed_obs = json.loads(row["observed"])
                if isinstance(parsed_obs, dict):
                    obs = parsed_obs

        messages: list[Any] = []
        request_body: dict[str, Any] | None = None
        if _has_table(conn, "body_entries") and _has_table(conn, "body_messages"):
            be = conn.execute(
                "SELECT template_hash, message_ids FROM body_entries WHERE hash = ?",
                (body_hash,),
            ).fetchone()
            if be is not None:
                msg_ids = json.loads(str(be["message_ids"] or "[]"))
                for mid in msg_ids:
                    mrow = conn.execute("SELECT json FROM body_messages WHERE id = ?", (int(mid),)).fetchone()
                    if mrow is not None and mrow["json"]:
                        messages.append(json.loads(str(mrow["json"])))
        if not messages:
            with contextlib.suppress(sqlite3.Error, ValueError):
                brow = conn.execute("SELECT json FROM bodies WHERE hash = ?", (body_hash,)).fetchone()
                if brow is not None and brow["json"]:
                    parsed_body = json.loads(str(brow["json"]))
                    if isinstance(parsed_body, dict):
                        request_body = parsed_body
                        raw_msgs = parsed_body.get("messages") or parsed_body.get("input") or []
                        if isinstance(raw_msgs, list):
                            messages = raw_msgs
        if request_body is None:
            with contextlib.suppress(sqlite3.Error, ValueError):
                brow = conn.execute("SELECT json FROM bodies WHERE hash = ?", (body_hash,)).fetchone()
                if brow is not None and brow["json"]:
                    parsed_body = json.loads(str(brow["json"]))
                    if isinstance(parsed_body, dict):
                        request_body = parsed_body

        return {
            "attempt_id": int(row["id"]),
            "logical_id": str(row["logical_id"]),
            "purpose": str(row["purpose"] or "turn"),
            "status": str(row["status"]),
            "body_hash": body_hash,
            "observed_model": obs.get("model"),
            "message_count": len(messages),
            "messages": messages,
            "request_body": request_body,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Resume-Segment & Pairing Metadata State Helpers
# ---------------------------------------------------------------------------


def normalize_run_kind(raw: str | None) -> str:
    if not raw:
        return str(RunKind.PRIMARY)
    cleaned = str(raw).strip().lower()
    valid = {str(k) for k in RunKind}
    return cleaned if cleaned in valid else str(RunKind.PRIMARY)


def init_segment_tracking(
    *,
    resume: bool,
    saved_cfg: Mapping[str, Any] | None,
    saved_state: RunState | None,
    git_commit_short: str,
    git_dirty: bool,
) -> dict[str, Any]:
    """Initialize per-segment commit, resume count, hold count, and CPU accumulation state."""
    prior_commits: list[str] = []
    if isinstance(saved_cfg, Mapping) and isinstance(saved_cfg.get("segment_commits"), list):
        prior_commits = [str(c) for c in saved_cfg["segment_commits"] if isinstance(c, str) and c]
    elif saved_state is not None and saved_state.segment_commits:
        prior_commits = list(saved_state.segment_commits)
    elif saved_state is not None and saved_state.git_commit_short:
        prior_commits = [saved_state.git_commit_short]
    elif (
        isinstance(saved_cfg, Mapping)
        and isinstance(saved_cfg.get("git_commit_short"), str)
        and saved_cfg["git_commit_short"]
    ):
        prior_commits = [str(saved_cfg["git_commit_short"])]

    if resume:
        if git_commit_short and (not prior_commits or prior_commits[-1] != git_commit_short):
            prior_commits.append(git_commit_short)
        elif not prior_commits and git_commit_short:
            prior_commits = [git_commit_short]
        prev_resume_count = 0
        if isinstance(saved_cfg, Mapping) and isinstance(saved_cfg.get("resume_count"), int):
            prev_resume_count = max(0, int(saved_cfg["resume_count"]))
        elif saved_state is not None:
            prev_resume_count = max(0, int(saved_state.resume_count))
        resume_count = prev_resume_count + 1
    else:
        prior_commits = [git_commit_short] if git_commit_short else []
        resume_count = 0

    hold_count = 0
    if resume:
        if isinstance(saved_cfg, Mapping) and isinstance(saved_cfg.get("hold_count"), int):
            hold_count = max(0, int(saved_cfg["hold_count"]))
        elif saved_state is not None:
            hold_count = max(0, int(saved_state.hold_count))

    prev_host_load_start: dict[str, Any] | None = None
    if resume and isinstance(saved_cfg, Mapping) and isinstance(saved_cfg.get("host_load_start"), dict):
        prev_host_load_start = dict(saved_cfg["host_load_start"])

    prev_container_cpu: dict[str, int] = {}
    if resume and isinstance(saved_cfg, Mapping) and isinstance(saved_cfg.get("container_cpu_ms_by_worker"), dict):
        for k, v in saved_cfg["container_cpu_ms_by_worker"].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                prev_container_cpu[str(k)] = max(0, int(v))

    prev_host_cpu = 0
    if (
        resume
        and isinstance(saved_cfg, Mapping)
        and isinstance(saved_cfg.get("host_runner_cpu_ms"), (int, float))
        and not isinstance(saved_cfg["host_runner_cpu_ms"], bool)
    ):
        prev_host_cpu = max(0, int(saved_cfg["host_runner_cpu_ms"]))

    prev_segments: list[dict[str, Any]] = []
    if resume and isinstance(saved_cfg, Mapping) and isinstance(saved_cfg.get("resume_segments"), list):
        prev_segments = [dict(s) for s in saved_cfg["resume_segments"] if isinstance(s, dict)]

    prior_dirty = bool(
        resume
        and (
            (isinstance(saved_cfg, Mapping) and bool(saved_cfg.get("git_dirty")))
            or (saved_state is not None and bool(saved_state.git_dirty))
        )
    )
    distinct_commits = {c for c in prior_commits if c and c != "unknown"}
    version_drift = bool(git_dirty or prior_dirty or len(distinct_commits) > 1)

    return {
        "segment_commits": prior_commits,
        "resume_count": resume_count,
        "resumed": resume_count > 0,
        "hold_count": hold_count,
        "version_drift": version_drift,
        "host_load_start": prev_host_load_start if prev_host_load_start is not None else collect_host_load_snapshot(),
        "prev_container_cpu_ms_by_worker": prev_container_cpu,
        "prev_host_runner_cpu_ms": prev_host_cpu,
        "segment_host_cpu_baseline_ms": host_process_cpu_ms(),
        "resume_segments": prev_segments,
    }


__all__ = [
    "collect_board_traceability",
    "collect_cli_execution_evidence",
    "collect_container_cpu_ms",
    "collect_host_load_snapshot",
    "collect_pf_side_channel_evidence",
    "collect_session_traceability",
    "collect_storage_bytes",
    "collect_trunk_provenance",
    "deduplicate_cli_exec_events",
    "extract_shell_cli_invocations",
    "host_process_cpu_ms",
    "init_segment_tracking",
    "normalize_run_kind",
    "resolve_attempt_model_inputs",
]
