"""5-group symmetric evaluation metrics ledger (`summary.json`) for ProvenanceFS v2.

Aggregates objective evidence from persisted run artifacts:
1. OutcomeMetrics: official verifier reward, CTRF counts, `reward-details.json`, `cap_reached`.
2. CostTimingMetrics: retained/compaction/waste tokens, logical LLM ms, wall-clock ms,
   and mean completed normal-task duration from `board.sqlite3`.
3. CollaborationMetrics: board action counts (`post`/`claim`/`done`/`release`/`note`),
   arm-symmetric trunk syncs/publishes, merge conflicts, and conflict resolution turns.
4. ArtifactFreshnessMetrics: repeated build/simulation commands, `STALE ARTIFACTS` /
   `STALE COMMANDS` notices, stale-triggered reruns within 3 turns, and `[INTEGRATION]`
   stale detections.
5. NegativeExpCompactionMetrics: `pf discard` totals (with/without `-m`), all 4 passive
   notice channels, within-3-turn causal behavior-change hit rate, Tier 1/2 compaction
   counts, and post-compaction rereads & repeated commands.
"""

from __future__ import annotations

import contextlib
import json
import posixpath
import re
import shlex
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pf_core.contracts import STORE_DB_FILENAME, PassiveNoticeKind, Tier
from pf_core.staleness import normalize_command_key
from pf_plugins.harbor.results import VerificationResult, parse_verifier_logs
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    SUMMARY_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    ArtifactFreshnessMetrics,
    CollaborationMetrics,
    CostTimingMetrics,
    IntegrityWarning,
    NegativeExpCompactionMetrics,
    OutcomeMetrics,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
)
from pf_runner.git_runtime import GIT_EVENTS_FILENAME, GIT_STATE_DIRNAME
from pf_runner.host_archive import summarize_session_usage

_PF_SYNC_RE = re.compile(r"(?:^|[;&|]\s*)(?:/\S*/)?pf\s+sync\b")
_PF_SYNC_HELP_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:/\S*/)?pf\s+sync(?:\s+[^;&|\n]*?)?(?:\s+(?:--help|-h)(?:\s|$|[;&|\n]))"
)
_PF_RUN_RE = re.compile(r"(?:^|[;&|]\s*)(?:/\S*/)?pf\s+run\b")
_PF_RUN_HELP_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:/\S*/)?pf\s+run(?:\s+[^;&|\n]*?)?(?:\s+(?:--help|-h)(?:\s|$|[;&|\n]))"
)
_PF_PUBLISH_RE = re.compile(r"(?:^|[;&|]\s*)(?:/\S*/)?pf\s+publish\b")
_GIT_LEGACY_SYNC_SUBCMDS = frozenset({"pull", "merge", "rebase", "cherry-pick"})
_GIT_GLOBAL_OPTS_WITH_ARG = frozenset(
    {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env"}
)
_GIT_PUSH_OPTS_WITH_ARG = frozenset({"--repo", "--receive-pack", "--exec", "-o", "--push-option"})
_GIT_PUSH_DISQUALIFYING_LONG_FLAGS = frozenset(
    {"--delete", "--tags", "--dry-run", "--all", "--branches", "--mirror", "--help"}
)
_GIT_PUSH_DISQUALIFYING_SHORT_FLAGS = frozenset({"d", "n", "h"})
_GIT_TRUNK_REF_TARGETS = frozenset({"main", "refs/heads/main"})
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_HEREDOC_START_RE = re.compile(r"<<-?\s*(?:'([^']+)'|\"([^\"]+)\"|\\?([A-Za-z0-9_.-]+))")
_STALE_FROM_DRIFT_RE = re.compile(r"\bfrom\s+([^\s,;()]+?)@v[0-9]+\b")
_STALE_VIA_RE = re.compile(r"\bvia\s+([^;)]+)")
_STALE_ACT_LINE_RE = re.compile(r"^(a[1-9][0-9]*)\s*:\s*(.+)$")
_STALE_ARTIFACT_LINE_RE = re.compile(r"^([^\s()@]+?)(?:@v[0-9]+)?(?:\s*\(.*)?$")
_STALE_TEST_LINE_RE = re.compile(r"^([^\s\[]+?)\s+\[[^,\]]+,\s*(a[1-9][0-9]*)\]")
_STALE_CMD_SUFFIX_RE = re.compile(r"\s+\((?:exit=-?[0-9]+|running)(?:;[^)]*)?\)\s*$")
_LIKELY_PATH_EXT_RE = re.compile(
    r"\.(?:py|sh|bash|c|cc|cpp|cxx|h|hpp|rs|go|js|ts|mjs|cjs|rb|pl|java|kt|"
    r"json|toml|ya?ml|xml|urdf|sdf|npz|npy|csv|txt|sql|db|sqlite3?|so|a|o|out|bin|exe|cfg|ini|md)$",
    re.IGNORECASE,
)
_SYSTEM_ABS_PREFIXES = (
    "/tmp/",
    "/dev/",
    "/usr/",
    "/bin/",
    "/sbin/",
    "/etc/",
    "/proc/",
    "/sys/",
    "/var/",
    "/lib/",
    "/lib64/",
    "/opt/",
    "/root/",
)
_CONTROL_PLANE_PF_SUBCMDS = frozenset(
    {
        "status",
        "sync",
        "publish",
        "discard",
        "note",
        "log",
        "show",
        "diff",
        "cat",
        "impact",
        "check",
        "help",
        "-h",
        "--help",
        "--version",
        "-V",
    }
)
_READONLY_INSPECTION_CMDS = frozenset(
    {
        "cd",
        "ls",
        "cat",
        "head",
        "tail",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "find",
        "wc",
        "stat",
        "file",
        "pwd",
        "echo",
        "printf",
        "which",
        "type",
        "command",
        "env",
        "printenv",
        "nproc",
        "free",
        "uname",
        "id",
        "whoami",
        "true",
        "false",
        "test",
        "[",
        "df",
        "du",
        "realpath",
        "readlink",
        "dirname",
        "basename",
        "date",
        "less",
        "more",
        "nl",
        "cut",
        "sort",
        "uniq",
        "tr",
        "diff",
        "cmp",
        "md5sum",
        "sha256sum",
        "tree",
        "ps",
        "awk",
        "sed",
    }
)
_SHELL_FILE_MUTATOR_CMDS = frozenset(
    {"mv", "cp", "rm", "mkdir", "rmdir", "touch", "chmod", "chown", "ln", "tee"}
)
_SHELL_REDIRECT_WRITE_OPS = frozenset({">", ">>", ">|", "&>", "&>>"})
_SHELL_REDIRECT_ALL_OPS = frozenset({"<", "<<", "<<<", "<>", ">", ">>", ">|", "&>", "&>>", ">&", "<&"})
_CD_DIR_RE = re.compile(r"""(?:^|[;&|]\s*)cd\s+(?:"([^"]+)"|'([^']+)'|([^\s;&|]+))""")
_PF_REACTIVE_PF_SUBCMDS = frozenset(
    {"sync", "show", "log", "diff", "status", "impact", "check", "discard", "note", "cat"}
)
_PF_REACTIVE_BOARD_SUBCMDS = frozenset({"list", "show", "note", "claim", "release", "cancel"})
_PF_REACTIVE_CMD_RE = re.compile(
    r"\bpf\s+(?:sync|show|log|diff|status|impact|check|discard|note|cat)\b"
    r"|\bboard\s+(?:list|show|note|claim|release|cancel)\b"
)
_IN_FLIGHT_ACTIONS = frozenset({"creating", "editing", "deleting", "modifying", "updating", "writing", "touching"})
_PF_CTX_PEER_UPDATE_RE = re.compile(r"^peer\s+update(?:\s*\([^)]*\))?:\s+([^\s@\[,]+)", re.IGNORECASE)
_PF_CTX_FILE_NOTE_RE = re.compile(r"^(?:file\s+)?note:\s+([^\s@\[,]+)", re.IGNORECASE)
_PF_CTX_DEAD_END_PREFIX_RE = re.compile(r"^dead-end(?=\s|:|$)", re.IGNORECASE)
_PF_CTX_IN_FLIGHT_PREFIX_RE = re.compile(r"^in-flight:\s*(.+)$", re.IGNORECASE)
_DEAD_END_HANDLE_RE = re.compile(r"^d[0-9]+$", re.IGNORECASE)
_DUPLICATE_WITHDRAWAL_LEAD_RE = re.compile(
    r"^(?:(?:\[[^\]]+\]\s*|(?:w\d+|worker[-_]?\d+)\s*[:\-]\s*))?"
    r"(?:"
    r"(?:duplicate|dup)(?:\s+(?:of|task)\b|\s*[:\-.,;(!]|\s*$)"
    r"|superseded\s+by\b"
    r"|(?:withdrawn|cancel(?:led|ed))(?:\s*[:\-.,;(]|\s+as\b|\s*$)"
    r"|(?:clos(?:e|ed|ing)|mark(?:ed|ing)?|drop(?:ped|ping)?|withdraw(?:n|ing)?)"
    r"\s+(?:as\s+)?(?:a\s+)?(?:duplicate|dup|cancel(?:led|ed)?|superseded)\b"
    r")",
    re.IGNORECASE,
)
_DUPLICATE_WITHDRAWAL_REF_RE = re.compile(
    r"\b(?:(?:duplicate|dup)\s+of|superseded\s+by)\s+(?:task\s+)?(?:t\d+|#\d+)\b"
    r"|\b(?:clos(?:e|ed|ing)|mark(?:ed|ing)?)\s+as\s+(?:a\s+)?(?:duplicate|dup)\b",
    re.IGNORECASE,
)
_GIT_CMD_RE = re.compile(r"(?:^|[;&|]\s*)(?:env\s+\S+=\S+\s+)*(?:/\S*/)?git\b")
_GIT_CONFLICT_SUBCMD_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:env\s+\S+=\S+\s+)*(?:/\S*/)?git\b[^;&|]*\b(pull|merge|rebase|cherry-pick)\b"
)
_GIT_RESOLVE_CMD_RE = re.compile(
    r"\bgit\s+(?:commit|push|merge\s+--(?:continue|abort)|rebase\s+--(?:continue|abort)|cherry-pick\s+--(?:continue|abort))\b"
)
_BUILD_SIM_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:env\s+\S+=\S+\s+)*(?:(?:/\S*/)?(?:python3?|pytest|py\.test|make|cmake|ninja|cargo|rustc|gcc|g\+\+|clang\+?\.?|go\s+(?:build|test)|npm\s+(?:run\s+build|test)|mvn|gradle|pf\s+run)\b)"
)
_STALE_ARTIFACTS_HEADER_RE = re.compile(r"STALE\s+ARTIFACTS\s*(?:\((\d+)\))?\s*:(.*)", re.IGNORECASE)
_STALE_COMMANDS_HEADER_RE = re.compile(r"STALE\s+(?:COMMANDS|TESTS)\s*(?:\((\d+)\))?\s*:(.*)", re.IGNORECASE)
_STALE_ARTIFACTS_SUMMARY_RE = re.compile(r"\bstale_artifacts\s*:\s*(\d+)\b", re.IGNORECASE)
_STALE_COMMANDS_SUMMARY_RE = re.compile(r"\bstale_(?:commands|tests)\s*:\s*(\d+)\b", re.IGNORECASE)
_LEADING_CD_PREFIX_RE = re.compile(r"""^cd\s+(?:"[^"]*"|'[^']*'|[^\s;&|]+)\s*&&\s*""")
_LEADING_TIMEOUT_PREFIX_RE = re.compile(
    r"^(?:/\S*/)?timeout\s+"
    r"(?:(?:--preserve-status|--foreground|--verbose|-v|"
    r"--kill-after(?:=|\s+)\S+|-k(?:\s*\S+)|"
    r"--signal(?:=|\s+)\S+|-s(?:\s*\S+))\s+)*"
    r"(?:--\s+)?"
    r"\d+(?:\.\d+)?[smhd]?\s+"
)
_BOARD_CLAIM_RE = re.compile(r"\bboard\s+claim\s+([A-Za-z0-9._-]+)")
_BOARD_FINALIZE_RE = re.compile(r"\bboard\s+finalize\b")
_BOARD_POST_RE = re.compile(r"\bboard\s+post\b")


def _parse_iso_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        cleaned = value.replace("Z", "+00:00")
        return datetime.fromisoformat(cleaned).timestamp()
    except ValueError:
        return None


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


def _normalize_cmd(cmd: str) -> str:
    return " ".join(cmd.strip().split())


def _is_git_conflict_output(text: str) -> bool:
    """Detect Git conflict indicators across canonical English and localized outputs."""
    if not text:
        return False
    if "CONFLICT" in text or "冲突" in text or "自动合并失败" in text or "未合并的路径" in text:
        return True
    lower = text.lower()
    return "automatic merge failed" in lower or "unmerged paths" in lower or "merge conflict" in lower


def _is_legacy_trunk_push(ev: dict[str, Any]) -> bool:
    """Fallback for legacy `git push` events lacking `effective_publish`: True iff `argv` targets trunk `main`."""
    raw_argv = ev.get("argv")
    if not isinstance(raw_argv, list) or not raw_argv:
        # Minimal synthetic legacy event without `argv` retains historical push counting.
        return True

    argv = [str(t) for t in raw_argv]
    i = 0
    push_idx: int | None = None
    while i < len(argv):
        tok = argv[i]
        if tok in _GIT_GLOBAL_OPTS_WITH_ARG:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        if tok == "push":
            push_idx = i
        break
    if push_idx is None:
        return False

    push_args = argv[push_idx + 1 :]
    has_repo_opt = False
    positionals: list[str] = []
    end_of_opts = False
    j = 0
    while j < len(push_args):
        tok = push_args[j]
        if end_of_opts:
            positionals.append(tok)
            j += 1
            continue
        if tok == "--":
            end_of_opts = True
            j += 1
            continue
        if tok in _GIT_PUSH_DISQUALIFYING_LONG_FLAGS:
            return False
        if tok == "--repo":
            has_repo_opt = True
            j += 2
            continue
        if tok.startswith("--repo="):
            has_repo_opt = True
            j += 1
            continue
        if tok in _GIT_PUSH_OPTS_WITH_ARG:
            j += 2
            continue
        if tok.startswith("--"):
            j += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            if tok.startswith("-o"):
                # `-o<push-option>` embeds its argument; do not scan its value for short flags.
                j += 1
                continue
            if any(ch in _GIT_PUSH_DISQUALIFYING_SHORT_FLAGS for ch in tok[1:]):
                return False
            j += 1
            continue
        positionals.append(tok)
        j += 1

    if has_repo_opt:
        refspecs = positionals
    elif len(positionals) <= 1:
        # Bare `git push` or `git push origin` pushes the worker branch to its tracking upstream (`origin/main`).
        return True
    else:
        refspecs = positionals[1:]

    if not refspecs:
        return True

    for raw_spec in refspecs:
        spec = raw_spec[1:] if raw_spec.startswith("+") else raw_spec
        if not spec or spec.startswith(":"):
            # Ref deletion (`:main`), never a trunk publish.
            continue
        if ":" in spec:
            src, dst = spec.split(":", 1)
            if src and dst in _GIT_TRUNK_REF_TARGETS:
                return True
        elif spec in _GIT_TRUNK_REF_TARGETS:
            return True
    return False


def _load_git_events(run_dir: Path) -> tuple[int, int, int, dict[str, list[dict[str, Any]]]]:
    """Parse `git-state/events.jsonl` for trunk syncs/publishes and per-worker conflict events."""
    trunk_syncs = 0
    trunk_publishes = 0
    merge_conflicts = 0
    conflict_events_by_worker: dict[str, list[dict[str, Any]]] = {}
    events_path = run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME
    if not events_path.is_file():
        return trunk_syncs, trunk_publishes, merge_conflicts, conflict_events_by_worker
    for raw_line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        try:
            ev = json.loads(raw_line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        subcmd = str(ev.get("subcommand") or "")
        rc = int(ev.get("exit_code", 1))
        if "effective_sync" in ev:
            if bool(ev.get("effective_sync")):
                trunk_syncs += 1
        elif subcmd in _GIT_LEGACY_SYNC_SUBCMDS and (rc == 0 or bool(ev.get("conflict_detected"))):
            trunk_syncs += 1
        if "effective_publish" in ev and ev.get("effective_publish") is not None:
            if bool(ev.get("effective_publish")):
                trunk_publishes += 1
        elif subcmd == "push" and rc == 0:
            if "trunk_head_changed" in ev and ev.get("trunk_head_changed") is not None:
                if bool(ev.get("trunk_head_changed")):
                    trunk_publishes += 1
            elif _is_legacy_trunk_push(ev):
                trunk_publishes += 1
        if ev.get("conflict_detected"):
            merge_conflicts += 1
            wid = str(ev.get("worker_id") or "")
            if wid:
                conflict_events_by_worker.setdefault(wid, []).append({"subcommand": subcmd, "exit_code": rc})
    return trunk_syncs, trunk_publishes, merge_conflicts, conflict_events_by_worker


def _canonicalize_build_sim_cmd(cmd: str) -> str:
    """Normalize trivial leading `cd <dir> &&` and `timeout <N>` prefixes before comparing build/sim commands."""
    cur = _normalize_cmd(cmd)
    while cur:
        nxt = _LEADING_CD_PREFIX_RE.sub("", cur, count=1)
        if nxt != cur and nxt:
            cur = nxt.lstrip()
            continue
        nxt = _LEADING_TIMEOUT_PREFIX_RE.sub("", cur, count=1)
        if nxt != cur and nxt:
            cur = nxt.lstrip()
            continue
        break
    return cur


def _is_build_or_sim_cmd(cmd: str) -> bool:
    canon = _canonicalize_build_sim_cmd(cmd)
    if not canon:
        return False
    # Exclude pure board / git / non-run pf queries.
    if re.match(r"^(?:/\S*/)?(?:board|git)\b", canon):
        return False
    if re.match(r"^(?:/\S*/)?pf\s+(?!run\b)", canon):
        return False
    return bool(_BUILD_SIM_CMD_RE.search(canon))


def _count_stale_mentions(text: str) -> tuple[int, int]:
    """Return `(stale_artifacts_hits, stale_commands_hits)` from a tool output string."""
    if not text:
        return 0, 0
    art_section_hits = 0
    cmd_section_hits = 0
    art_summary_hits = 0
    cmd_summary_hits = 0
    for line in text.splitlines():
        m_art = _STALE_ARTIFACTS_HEADER_RE.search(line)
        if m_art:
            cnt = int(m_art.group(1)) if m_art.group(1) else None
            rest = (m_art.group(2) or "").strip().lower()
            if (cnt is not None and cnt > 0) or (cnt is None and rest not in ("none", "(none)", "0", "[]")):
                art_section_hits += 1
        m_cmd = _STALE_COMMANDS_HEADER_RE.search(line)
        if m_cmd:
            cnt = int(m_cmd.group(1)) if m_cmd.group(1) else None
            rest = (m_cmd.group(2) or "").strip().lower()
            if (cnt is not None and cnt > 0) or (cnt is None and rest not in ("none", "(none)", "0", "[]")):
                cmd_section_hits += 1
        for m_art_sum in _STALE_ARTIFACTS_SUMMARY_RE.finditer(line):
            if int(m_art_sum.group(1)) > 0:
                art_summary_hits += 1
        for m_cmd_sum in _STALE_COMMANDS_SUMMARY_RE.finditer(line):
            if int(m_cmd_sum.group(1)) > 0:
                cmd_summary_hits += 1
    return max(art_section_hits, art_summary_hits), max(cmd_section_hits, cmd_summary_hits)


def _strip_heredoc_bodies(cmd: str) -> tuple[str, bool]:
    """Remove heredoc body lines so `shlex` parses only shell headers; report heredoc/here-string presence."""
    if not cmd:
        return "", False
    has_heredoc = "<<<" in cmd
    header_lines: list[str] = []
    pending_delims: list[tuple[str, bool]] = []
    for line in cmd.splitlines():
        if pending_delims:
            delim, strip_tabs = pending_delims[0]
            candidate = line.lstrip("\t") if strip_tabs else line
            if candidate.strip() == delim:
                pending_delims.pop(0)
            continue
        header_lines.append(line)
        for m in _HEREDOC_START_RE.finditer(line):
            # Avoid matching `<<<` as `<<` followed by `<`.
            if line[m.start() : m.start() + 3] == "<<<":
                has_heredoc = True
                continue
            delim = m.group(1) or m.group(2) or m.group(3)
            if delim:
                has_heredoc = True
                pending_delims.append((delim, line[m.start() : m.start() + 3] == "<<-"))
    return "\n".join(header_lines), has_heredoc


def _parse_shell_segments(header_text: str) -> list[list[str]] | None:
    """Split shell header text into pipeline/list command segments via POSIX `shlex`."""
    text = header_text.strip()
    if not text:
        return []
    try:
        lexer = shlex.shlex(text, posix=True, punctuation_chars=";&|<>\n")
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    segments: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in (";", "&&", "||", "&", "|", "|&") or (tok and set(tok) <= {"\n"}):
            if cur:
                segments.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        segments.append(cur)
    return segments


def _extract_segment_cmd(seg: list[str]) -> tuple[str, list[str], bool]:
    """Return `(cmd_name, args, has_file_write_redirect)` for a single parsed shell segment."""
    cleaned: list[str] = []
    has_file_write = False
    i = 0
    while i < len(seg):
        tok = seg[i]
        if tok in (">&", "<&"):
            if cleaned and cleaned[-1].isdigit():
                cleaned.pop()
            i += 2
            continue
        if tok in _SHELL_REDIRECT_WRITE_OPS:
            if cleaned and cleaned[-1].isdigit():
                cleaned.pop()
            target = seg[i + 1] if i + 1 < len(seg) else ""
            if target != "/dev/null":
                has_file_write = True
            i += 2
            continue
        if tok in _SHELL_REDIRECT_ALL_OPS:
            if cleaned and cleaned[-1].isdigit():
                cleaned.pop()
            i += 2
            continue
        cleaned.append(tok)
        i += 1

    idx = 0
    while idx < len(cleaned):
        if _ENV_ASSIGN_RE.match(cleaned[idx]):
            idx += 1
            continue
        name = PurePosixPath(cleaned[idx]).name
        if name == "env":
            idx += 1
            while idx < len(cleaned):
                t = cleaned[idx]
                if _ENV_ASSIGN_RE.match(t):
                    idx += 1
                elif t in ("-u", "--unset") and idx + 1 < len(cleaned):
                    idx += 2
                elif t.startswith("-"):
                    idx += 1
                else:
                    break
            continue
        if name == "timeout":
            idx += 1
            while idx < len(cleaned):
                t = cleaned[idx]
                if t == "--":
                    idx += 1
                    break
                if t in ("-k", "--kill-after", "-s", "--signal") and idx + 1 < len(cleaned):
                    idx += 2
                elif t.startswith("-"):
                    idx += 1
                else:
                    break
            # Skip duration token (e.g. `60`, `120s`).
            if idx < len(cleaned) and re.match(r"^\d+(?:\.\d+)?[smhd]?$", cleaned[idx]):
                idx += 1
            continue
        break

    if idx >= len(cleaned):
        return "", [], has_file_write
    return PurePosixPath(cleaned[idx]).name, cleaned[idx + 1 :], has_file_write


def _pf_subcommand_and_args(args: Sequence[str]) -> tuple[str | None, list[str]]:
    """Extract `(subcommand, remaining_args)` for a `pf` CLI invocation."""
    for idx, tok in enumerate(args):
        if tok in ("-h", "--help", "--version", "-V"):
            return tok, list(args[idx + 1 :])
        if tok.startswith("-"):
            continue
        return tok, list(args[idx + 1 :])
    return None, []


def _is_effective_pf_sync_receipt(cmd: str, out_txt: str, exit_code: int) -> bool:
    """Legacy fallback for PF `trunk_syncs` when `pf_sync_events` table is absent."""
    if not _PF_SYNC_RE.search(cmd):
        return False
    header, _ = _strip_heredoc_bodies(cmd)
    segments = _parse_shell_segments(header)
    if segments is not None:
        saw_non_help_sync = False
        for seg in segments:
            cmd_name, seg_args, _ = _extract_segment_cmd(seg)
            if cmd_name == "pf":
                subcmd, sub_args = _pf_subcommand_and_args(seg_args)
                if subcmd == "sync" and not any(t in ("-h", "--help") for t in sub_args):
                    saw_non_help_sync = True
                    break
        if not saw_non_help_sync:
            return False
    elif _PF_SYNC_HELP_RE.search(cmd):
        return False

    lower_out = out_txt.lower()
    if "(no-op)" in lower_out or "already up to date" in lower_out:
        return False
    return exit_code == 0 or "CONFLICT" in out_txt


def _is_explicit_pf_run(cmd: str) -> bool:
    """Return True if `cmd` invokes `pf run` (excluding `pf run --help`/`-h`)."""
    header, _ = _strip_heredoc_bodies(cmd)
    segments = _parse_shell_segments(header)
    if segments is not None:
        for seg in segments:
            cmd_name, seg_args, _ = _extract_segment_cmd(seg)
            if cmd_name != "pf":
                continue
            subcmd, sub_args = _pf_subcommand_and_args(seg_args)
            if subcmd != "run":
                continue
            # Check help flags before `--`.
            pre_sep = sub_args[: sub_args.index("--")] if "--" in sub_args else sub_args
            if any(t in ("-h", "--help") for t in pre_sep):
                continue
            return True
        return False
    return bool(_PF_RUN_RE.search(cmd)) and not bool(_PF_RUN_HELP_RE.search(cmd))


def _is_non_rerun_segment(cmd_name: str, seg_args: Sequence[str], has_file_write: bool) -> bool:
    """Return True if one parsed shell segment is pure control-plane, read-only inspection, or shell file mutation."""
    if not cmd_name:
        return True
    if cmd_name in ("board", "git"):
        return True
    if cmd_name == "pf":
        subcmd, _ = _pf_subcommand_and_args(seg_args)
        return subcmd is None or subcmd in _CONTROL_PLANE_PF_SUBCMDS
    if cmd_name in _SHELL_FILE_MUTATOR_CMDS:
        return True
    if cmd_name == "perl" and any(
        tok == "-i" or tok.startswith("-i") or tok == "--in-place" for tok in seg_args
    ):
        return True
    if cmd_name == "sed":
        if any(tok == "-i" or tok.startswith("-i") or tok.startswith("--in-place") for tok in seg_args):
            return True
        return not has_file_write
    if cmd_name == "cat":
        # Both read-only `cat file` and file-writing `cat > file` are non-rerun commands.
        return True
    if cmd_name in _READONLY_INSPECTION_CMDS:
        return not has_file_write
    return False


def _is_non_rerun_shell_cmd(cmd: str) -> bool:
    """Return True if `cmd` consists solely of control-plane, read-only inspection, or shell file-mutator segments."""
    header, has_heredoc = _strip_heredoc_bodies(cmd)
    if has_heredoc:
        return False
    segments = _parse_shell_segments(header)
    if not segments:
        return False
    return all(_is_non_rerun_segment(*_extract_segment_cmd(seg)) for seg in segments)


def _is_inline_script_segment(cmd_name: str, seg_args: Sequence[str]) -> bool:
    if cmd_name == "python" or cmd_name.startswith("python3"):
        for tok in seg_args:
            if tok == "--":
                break
            if tok == "-c" or (tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:]):
                return True
            if tok == "-":
                return True
            if not tok.startswith("-"):
                return False
        return False
    if cmd_name in ("sh", "bash", "dash", "zsh"):
        return any(tok == "-c" for tok in seg_args)
    if cmd_name == "node":
        return any(tok in ("-e", "--eval") for tok in seg_args)
    if cmd_name in ("perl", "ruby"):
        return any(tok in ("-e", "-E") for tok in seg_args)
    return False


def _is_anonymous_inline_probe(cmd: str) -> bool:
    """Return True if `cmd` is an anonymous one-off heredoc / `-c` / `-e` probe (no non-inline real script)."""
    header, has_heredoc = _strip_heredoc_bodies(cmd)
    segments = _parse_shell_segments(header)
    if segments is None:
        return has_heredoc or bool(
            re.search(r"\b(?:python3?(?:\.\d+)?\s+-(?:\S*c\S*|\s)|(?:ba|da|z)?sh\s+-c|(?:node|perl|ruby)\s+-e)\b", cmd)
        )
    if not segments:
        return has_heredoc
    saw_inline = has_heredoc
    for seg in segments:
        cmd_name, seg_args, has_file_write = _extract_segment_cmd(seg)
        if _is_non_rerun_segment(cmd_name, seg_args, has_file_write):
            continue
        if _is_inline_script_segment(cmd_name, seg_args):
            saw_inline = True
            continue
        # At least one concrete non-inline executable segment exists.
        return False
    return saw_inline


def _normalize_stale_path(raw: str) -> str | None:
    cleaned = raw.strip().strip("'\"`(),;:")
    if not cleaned or cleaned.endswith("...") or "*" in cleaned or "?" in cleaned:
        return None
    if cleaned.startswith(_SYSTEM_ABS_PREFIXES):
        return None
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    elif cleaned.startswith("/"):
        parts = [p for p in cleaned.split("/") if p]
        if len(parts) < 2:
            return None
        # Strip leading container workdir mount component (e.g. `/app/tools/check.py` -> `tools/check.py`).
        cleaned = "/".join(parts[1:])
    norm = posixpath.normpath(cleaned)
    if not norm or norm in (".", "..", "/") or norm.startswith("../"):
        return None
    return norm


def _extract_paths_from_cmd_preview(cmd_preview: str) -> set[str]:
    paths: set[str] = set()
    # Strip shell quoting/punctuation loosely without failing on truncated previews.
    for raw_tok in re.split(r"[\s;&|()<>]+", cmd_preview):
        tok = raw_tok.strip("'\"`,:")
        if not tok or tok.startswith("-") or tok.endswith("...") or "=" in tok:
            continue
        if tok.startswith(_SYSTEM_ABS_PREFIXES) or tok in ("/app", "/workspace"):
            continue
        if "/" in tok or _LIKELY_PATH_EXT_RE.search(tok):
            norm = _normalize_stale_path(tok)
            if norm and ("/" in norm or _LIKELY_PATH_EXT_RE.search(norm)):
                paths.add(norm)
    return paths


@dataclass(slots=True)
class _StaleNoticeContext:
    stale_act_ids: set[str] = field(default_factory=set)
    stale_artifact_paths: set[str] = field(default_factory=set)
    stale_drift_paths: set[str] = field(default_factory=set)
    stale_paths: set[str] = field(default_factory=set)
    stale_cmd_keys: set[tuple[str, bool]] = field(default_factory=set)
    stale_norm_cmd_keys: set[tuple[str, str]] = field(default_factory=set)


def _extract_stale_context(out_txt: str, store_conn: sqlite3.Connection | None) -> _StaleNoticeContext:
    """Extract stale activity IDs, artifact/drift/script paths, and command keys from a stale notice."""
    ctx = _StaleNoticeContext()
    section: str | None = None

    def _consume_entry(entry: str, sec: str) -> None:
        text = entry.strip()
        if not text or text.lower() in ("none", "(none)", "0", "[]") or text.startswith("(+"):
            return
        for m_from in _STALE_FROM_DRIFT_RE.finditer(text):
            p = _normalize_stale_path(m_from.group(1))
            if p:
                ctx.stale_drift_paths.add(p)
                ctx.stale_paths.add(p)
        for m_via in _STALE_VIA_RE.finditer(text):
            for part in m_via.group(1).split(","):
                p = _normalize_stale_path(part)
                if p:
                    ctx.stale_artifact_paths.add(p)
                    ctx.stale_paths.add(p)

        if sec == "artifacts":
            m_art = _STALE_ARTIFACT_LINE_RE.match(text)
            if m_art:
                p = _normalize_stale_path(m_art.group(1))
                if p:
                    ctx.stale_artifact_paths.add(p)
                    ctx.stale_paths.add(p)
        elif sec == "commands":
            m_act = _STALE_ACT_LINE_RE.match(text)
            if m_act:
                ctx.stale_act_ids.add(m_act.group(1))
                raw_cmd = _STALE_CMD_SUFFIX_RE.sub("", m_act.group(2)).strip()
                is_trunc = raw_cmd.endswith("...")
                clean_preview = raw_cmd[:-3].rstrip() if is_trunc else raw_cmd
                canon = _canonicalize_build_sim_cmd(clean_preview)
                if canon:
                    ctx.stale_cmd_keys.add((canon, is_trunc))
                ctx.stale_paths.update(_extract_paths_from_cmd_preview(clean_preview))
        elif sec == "tests":
            m_test = _STALE_TEST_LINE_RE.match(text)
            if m_test:
                nodeid = m_test.group(1)
                ctx.stale_act_ids.add(m_test.group(2))
                file_part = nodeid.split("::", 1)[0]
                p = _normalize_stale_path(file_part)
                if p:
                    ctx.stale_paths.add(p)

    for line in out_txt.splitlines():
        m_art_hdr = _STALE_ARTIFACTS_HEADER_RE.search(line)
        if m_art_hdr:
            section = "artifacts"
            rest = (m_art_hdr.group(2) or "").strip()
            if rest:
                _consume_entry(rest, section)
            continue
        m_cmd_hdr = _STALE_COMMANDS_HEADER_RE.search(line)
        if m_cmd_hdr:
            section = "tests" if "TESTS" in m_cmd_hdr.group(0).upper() else "commands"
            rest = (m_cmd_hdr.group(2) or "").strip()
            if rest:
                _consume_entry(rest, section)
            continue
        if section is not None:
            if line.startswith((" ", "\t")):
                _consume_entry(line, section)
            elif line.strip():
                section = None

    # Enrich stale command keys and Tier-2 artifact paths from PF store when available.
    if store_conn is not None:
        if ctx.stale_act_ids and _has_table(store_conn, "activities"):
            placeholders = ",".join("?" for _ in ctx.stale_act_ids)
            act_ids_sorted = sorted(ctx.stale_act_ids)
            for row in store_conn.execute(
                f"SELECT act_id, cmd, cwd FROM activities WHERE act_id IN ({placeholders})",
                act_ids_sorted,
            ):
                act_cmd = str(row["cmd"] or "")
                act_cwd = str(row["cwd"] or ".")
                ctx.stale_norm_cmd_keys.add(normalize_command_key(act_cmd, act_cwd))
                canon = _canonicalize_build_sim_cmd(act_cmd)
                if canon:
                    ctx.stale_cmd_keys.add((canon, False))
            if _has_table(store_conn, "pf_activity_writes") and _has_table(store_conn, "versions"):
                for row in store_conn.execute(
                    f"""
                    SELECT w.path, v.tier
                    FROM pf_activity_writes w
                    JOIN versions v ON v.id = w.version
                    WHERE w.act_id IN ({placeholders}) AND v.tier = ?
                    """,
                    [*act_ids_sorted, int(Tier.ARTIFACT)],
                ):
                    p = _normalize_stale_path(str(row["path"] or ""))
                    if p:
                        ctx.stale_artifact_paths.add(p)
                        ctx.stale_paths.add(p)

        if (
            ctx.stale_artifact_paths
            and _has_table(store_conn, "pf_activity_writes")
            and _has_table(store_conn, "activities")
            and _has_table(store_conn, "versions")
        ):
            placeholders = ",".join("?" for _ in ctx.stale_artifact_paths)
            art_paths_sorted = sorted(ctx.stale_artifact_paths)
            for row in store_conn.execute(
                f"""
                SELECT a.cmd, a.cwd
                FROM pf_activity_writes w
                JOIN versions v ON v.id = w.version
                JOIN activities a ON a.act_id = w.act_id
                WHERE w.path IN ({placeholders}) AND v.tier = ?
                """,
                [*art_paths_sorted, int(Tier.ARTIFACT)],
            ):
                act_cmd = str(row["cmd"] or "")
                act_cwd = str(row["cwd"] or ".")
                ctx.stale_norm_cmd_keys.add(normalize_command_key(act_cmd, act_cwd))
                canon = _canonicalize_build_sim_cmd(act_cmd)
                if canon:
                    ctx.stale_cmd_keys.add((canon, False))

    return ctx


def _cmd_references_any_path(cmd: str, paths: set[str]) -> bool:
    if not cmd or not paths:
        return False
    cd_dirs: list[str] = []
    for m in _CD_DIR_RE.finditer(cmd):
        d = (m.group(1) or m.group(2) or m.group(3) or "").rstrip("/")
        if d:
            cd_dirs.append(d)

    for p in paths:
        if not p:
            continue
        if re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(p)}(?![A-Za-z0-9_.-])", cmd):
            return True
        if "/" in p and cd_dirs:
            parent, base = p.rsplit("/", 1)
            if any(d == parent or d.endswith("/" + parent) for d in cd_dirs) and re.search(
                rf"(?<![A-Za-z0-9_.-]){re.escape(base)}(?![A-Za-z0-9_.-])", cmd
            ):
                return True
    return False


def _cmd_matches_stale_cmd_keys(cmd: str, stale_cmd_keys: set[tuple[str, bool]]) -> bool:
    if not cmd or not stale_cmd_keys:
        return False
    canon = _canonicalize_build_sim_cmd(cmd)
    if not canon:
        return False
    for key, is_trunc in stale_cmd_keys:
        if not key:
            continue
        if is_trunc:
            if len(key) >= 12 and canon.startswith(key):
                return True
        elif canon == key:
            return True
    return False


def _is_causal_stale_rerun(
    nxt: dict[str, Any],
    stale_ctx: _StaleNoticeContext,
    store_conn: sqlite3.Connection | None,
) -> bool:
    """Return True iff `nxt` receipt is a causally linked rerun triggered by a stale notice."""
    if nxt["name"] != "bash":
        return False
    nxt_cmd = str(nxt["args"].get("command") or "").strip()
    if not nxt_cmd:
        return False

    # (b) Explicit `pf run` rerun always counts.
    if _is_explicit_pf_run(nxt_cmd):
        return True

    # Skip pure control-plane (`pf` non-`run`, `board`, `git`), read-only inspection, & shell file mutators.
    if _is_non_rerun_shell_cmd(nxt_cmd):
        return False

    # Skip anonymous one-off heredoc / `-c` / `-e` probes that do not reference any stale path.
    if _is_anonymous_inline_probe(nxt_cmd) and not _cmd_references_any_path(nxt_cmd, stale_ctx.stale_paths):
        return False

    # (a) PF graph causal match (preferred when store_conn is open and nxt has act_id).
    nxt_act_id = str(nxt["result"].get("act_id") or "").strip()
    if (
        store_conn is not None
        and nxt_act_id
        and _has_table(store_conn, "activities")
        and _has_table(store_conn, "pf_activity_reads")
        and _has_table(store_conn, "pf_activity_writes")
        and _has_table(store_conn, "versions")
    ):
        act_row = store_conn.execute(
            "SELECT cmd, cwd FROM activities WHERE act_id = ?",
            (nxt_act_id,),
        ).fetchone()
        if act_row is not None:
            act_cmd = str(act_row["cmd"] or "")
            act_cwd = str(act_row["cwd"] or ".")
            nxt_reads: dict[str, Tier] = {}
            for rr in store_conn.execute(
                """
                SELECT r.path, v.tier
                FROM pf_activity_reads r
                JOIN versions v ON v.id = r.version
                WHERE r.act_id = ?
                """,
                (nxt_act_id,),
            ):
                nxt_reads[str(rr["path"])] = Tier(int(rr["tier"]))

            nxt_writes: dict[str, Tier] = {}
            for wr in store_conn.execute(
                """
                SELECT w.path, v.tier
                FROM pf_activity_writes w
                JOIN versions v ON v.id = w.version
                WHERE w.act_id = ?
                """,
                (nxt_act_id,),
            ):
                nxt_writes[str(wr["path"])] = Tier(int(wr["tier"]))

            has_test_cases = False
            if _has_table(store_conn, "pf_activity_test_cases"):
                has_test_cases = (
                    int(
                        store_conn.execute(
                            "SELECT COUNT(*) FROM pf_activity_test_cases WHERE act_id = ?",
                            (nxt_act_id,),
                        ).fetchone()[0]
                    )
                    > 0
                )

            produced_tier2 = any(tier == Tier.ARTIFACT for tier in nxt_writes.values())
            is_inplace_tier1_edit = any(
                p in nxt_reads and tier == Tier.SOURCE for p, tier in nxt_writes.items()
            )
            if is_inplace_tier1_edit and not produced_tier2 and not has_test_cases:
                return False

            target_read_paths = stale_ctx.stale_drift_paths | stale_ctx.stale_paths
            if set(nxt_reads) & target_read_paths:
                return True
            if set(nxt_writes) & stale_ctx.stale_artifact_paths:
                return True
            if normalize_command_key(act_cmd, act_cwd) in stale_ctx.stale_norm_cmd_keys:
                return True
            return _cmd_matches_stale_cmd_keys(act_cmd, stale_ctx.stale_cmd_keys)

    # (c) Controlled text fallback when no store_conn / act_id is available.
    if not _is_build_or_sim_cmd(nxt_cmd):
        return False
    return _cmd_references_any_path(nxt_cmd, stale_ctx.stale_paths) or _cmd_matches_stale_cmd_keys(
        nxt_cmd, stale_ctx.stale_cmd_keys
    )


def _parse_receipt_row(row: sqlite3.Row) -> dict[str, Any]:
    name = str(row["name"] or "")
    try:
        args = json.loads(row["arguments"]) if row["arguments"] else {}
    except ValueError:
        args = {}
    if not isinstance(args, dict):
        args = {}
    try:
        result = json.loads(row["result"]) if row["result"] else {}
    except ValueError:
        result = {"raw": str(row["result"] or "")}
    if not isinstance(result, dict):
        result = {"raw": str(result)}
    return {
        "id": int(row["id"]),
        "logical_id": str(row["logical_id"] or ""),
        "name": name,
        "args": args,
        "result": result,
    }


def _collect_worker_session_dirs(run_dir: Path) -> list[tuple[str, Path]]:
    workers_root = run_dir / WORKERS_DIRNAME
    if not workers_root.is_dir():
        return []
    out: list[tuple[str, Path]] = []
    for child in sorted(workers_root.iterdir()):
        db_path = child / SESSION_DB_FILENAME
        if child.is_dir() and db_path.is_file():
            out.append((child.name, db_path))
    return out


# ---------------------------------------------------------------------------
# Group 1: OutcomeMetrics
# ---------------------------------------------------------------------------


def _compute_outcome_metrics(
    run_dir: Path,
    *,
    verification: VerificationResult | None,
    cap_reached: bool,
) -> OutcomeMetrics:
    if verification is not None:
        return verification.to_outcome_metrics(cap_reached=cap_reached)

    verifier_dir = run_dir / VERIFIER_DIRNAME
    ver_json = verifier_dir / "verification.json"
    if ver_json.is_file():
        with contextlib.suppress(ValueError, OSError):
            data = json.loads(ver_json.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                om = data.get("outcome_metrics")
                if isinstance(om, dict):
                    return OutcomeMetrics.from_dict({**om, "cap_reached": bool(om.get("cap_reached") or cap_reached)})

    logs_dir = verifier_dir / "logs"
    if logs_dir.is_dir() and any(logs_dir.iterdir()):
        with contextlib.suppress(Exception):
            parsed = parse_verifier_logs(logs_dir)
            return parsed.to_outcome_metrics(cap_reached=cap_reached)

    return OutcomeMetrics(cap_reached=cap_reached)


# ---------------------------------------------------------------------------
# Group 2: CostTimingMetrics + Board task duration
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _PassiveNoticeContext:
    """Structured paths and notice kinds parsed from a `pf_context` reminder string."""

    all_paths: set[str] = field(default_factory=set)
    conflict_paths: set[str] = field(default_factory=set)
    notice_kinds: set[str] = field(default_factory=set)


def _strip_version_handle(raw: str) -> str:
    return re.sub(r"@v[0-9]+$", "", raw.strip())


def _parse_pf_context(pf_ctx: str) -> _PassiveNoticeContext:
    """Extract mentioned peer paths and notice kinds from a `pf_context` payload."""
    ctx = _PassiveNoticeContext()
    for raw_line in pf_ctx.splitlines():
        body = raw_line.strip().lstrip("!").strip()
        if not body:
            continue

        m_inf = _PF_CTX_IN_FLIGHT_PREFIX_RE.match(body)
        if m_inf:
            ctx.notice_kinds.add("in_flight")
            tokens = m_inf.group(1).strip().split()
            if len(tokens) >= 2:
                raw_path = (
                    tokens[2]
                    if len(tokens) >= 3 and tokens[1].lower() in _IN_FLIGHT_ACTIONS
                    else tokens[1]
                )
                raw_path = raw_path.split("(", 1)[0].split("[", 1)[0]
                norm = _normalize_stale_path(_strip_version_handle(raw_path))
                if norm:
                    ctx.all_paths.add(norm)
                    ctx.conflict_paths.add(norm)
            continue

        m_pu = _PF_CTX_PEER_UPDATE_RE.match(body)
        if m_pu:
            ctx.notice_kinds.add("peer_update")
            norm = _normalize_stale_path(_strip_version_handle(m_pu.group(1)))
            if norm:
                ctx.all_paths.add(norm)
            continue

        m_fn = _PF_CTX_FILE_NOTE_RE.match(body)
        if m_fn:
            ctx.notice_kinds.add("file_note")
            norm = _normalize_stale_path(_strip_version_handle(m_fn.group(1)))
            if norm:
                ctx.all_paths.add(norm)
            continue

        if _PF_CTX_DEAD_END_PREFIX_RE.match(body):
            ctx.notice_kinds.add("dead_end")
            rest = body[len("dead-end") :].lstrip()
            if not rest or rest.startswith(":"):
                continue
            # Optional handle `dN` (if immediately followed by `:`, no path is present).
            m_hdl = re.match(r"^(d[0-9]+)(:|\s+|$)", rest, re.IGNORECASE)
            if m_hdl:
                if m_hdl.group(2) == ":":
                    continue
                rest = rest[m_hdl.end() :].lstrip()
            # Optional author bracket `[w1]` (allowing spaces inside brackets).
            if rest.startswith("["):
                close_idx = rest.find("]")
                if close_idx != -1:
                    rest = rest[close_idx + 1 :].lstrip()
            if not rest or rest.startswith((":", '"', "'")):
                continue
            raw_tok = re.split(r"[\s(\[]", rest, maxsplit=1)[0].rstrip(":")
            if (
                raw_tok
                and not _DEAD_END_HANDLE_RE.match(raw_tok)
                and not raw_tok.lower().startswith("exit=")
            ):
                norm = _normalize_stale_path(_strip_version_handle(raw_tok))
                if norm:
                    ctx.all_paths.add(norm)
                    ctx.conflict_paths.add(norm)
            continue

    return ctx


def _has_help_flag(args: Sequence[str]) -> bool:
    """Return True if CLI args request `-h`/`--help` (ignoring option values after `-m`/`--message` and args after `--`)."""
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            return False
        if tok in ("-m", "--message", "-d", "--desc", "--description"):
            i += 2
            continue
        if tok in ("-h", "--help"):
            return True
        i += 1
    return False


def _is_pf_reactive_bash_cmd(cmd: str) -> bool:
    """Return True if a shell command invokes a reactive PF provenance or board coordination command."""
    header, _ = _strip_heredoc_bodies(cmd)
    segments = _parse_shell_segments(header)
    if segments is not None:
        for seg in segments:
            cmd_name, seg_args, _ = _extract_segment_cmd(seg)
            if cmd_name == "pf":
                subcmd, sub_args = _pf_subcommand_and_args(seg_args)
                if subcmd in _PF_REACTIVE_PF_SUBCMDS and not _has_help_flag(sub_args):
                    return True
            elif cmd_name == "board":
                subcmd, sub_args = _pf_subcommand_and_args(seg_args)
                if subcmd in _PF_REACTIVE_BOARD_SUBCMDS and not _has_help_flag(sub_args):
                    return True
        return False
    return bool(_PF_REACTIVE_CMD_RE.search(header))


def _is_passive_causal_hit(
    src_path_raw: str,
    pf_ctx: str,
    window: Sequence[dict[str, Any]],
) -> bool:
    """Return True iff the next receipts show a genuine causal reaction to `pf_ctx`."""
    if not window:
        return False
    notice_ctx = _parse_pf_context(pf_ctx)
    src_path = _normalize_stale_path(src_path_raw) if src_path_raw else None

    for nxt in window:
        nxt_name = nxt["name"]
        nxt_args = nxt["args"]
        if nxt_name == "bash":
            nxt_cmd = str(nxt_args.get("command") or "")
            if nxt_cmd and _is_pf_reactive_bash_cmd(nxt_cmd):
                return True
        elif nxt_name in ("read_file", "edit_file", "write_file"):
            nxt_path = _normalize_stale_path(str(nxt_args.get("path") or ""))
            if nxt_path and nxt_path in notice_ctx.all_paths and nxt_path != src_path:
                return True

    # (c) Conflict back-off: ONLY when `src_path` is non-empty and matches an in-flight/dead-end
    # path in `pf_ctx`, and the worker switches to a different path without continuing to edit `src_path`.
    if src_path is not None and src_path in notice_ctx.conflict_paths:
        continued_editing_src = False
        switched_to_other_path = False
        for nxt in window:
            nxt_name = nxt["name"]
            if nxt_name not in ("read_file", "edit_file", "write_file"):
                continue
            nxt_path = _normalize_stale_path(str(nxt["args"].get("path") or ""))
            if nxt_path is None:
                continue
            if nxt_path == src_path and nxt_name in ("edit_file", "write_file"):
                continued_editing_src = True
            elif nxt_path != src_path:
                switched_to_other_path = True
        if switched_to_other_path and not continued_editing_src:
            return True

    return False


def _extract_done_event_summary(detail: str) -> str:
    if not detail:
        return ""
    try:
        obj = json.loads(detail)
    except ValueError:
        return detail.strip()
    if isinstance(obj, dict):
        return str(obj.get("summary") or obj.get("result") or "").strip()
    return ""


def _is_duplicate_withdrawal_summary(summary: str) -> bool:
    """Detect legacy duplicate-withdrawal task closures while preserving genuine engineering summaries."""
    text = summary.strip()
    if not text:
        return False
    return bool(_DUPLICATE_WITHDRAWAL_LEAD_RE.search(text) or _DUPLICATE_WITHDRAWAL_REF_RE.search(text))


def _count_effective_board_dones(board_conn: sqlite3.Connection | None) -> int:
    """Count `done` events excluding `cancelled` tasks (Contract B) and legacy duplicate-withdrawal closures."""
    if board_conn is None or not _has_table(board_conn, "events"):
        return 0
    task_status: dict[str, str] = {}
    task_result: dict[str, str] = {}
    if _has_table(board_conn, "tasks"):
        task_cols = {str(r[1]) for r in board_conn.execute("PRAGMA table_info(tasks)").fetchall()}
        has_result = "result" in task_cols
        sel = "id, status, result" if has_result else "id, status"
        for row in board_conn.execute(f"SELECT {sel} FROM tasks"):
            tid = str(row["id"])
            task_status[tid] = str(row["status"] or "")
            if has_result:
                task_result[tid] = str(row["result"] or "").strip()

    ev_cols = {str(r[1]) for r in board_conn.execute("PRAGMA table_info(events)").fetchall()}
    has_detail = "detail" in ev_cols
    sel_ev = "task_id, detail" if has_detail else "task_id"
    count = 0
    for row in board_conn.execute(f"SELECT {sel_ev} FROM events WHERE action = 'done'"):
        tid = str(row["task_id"] or "")
        if tid and task_status.get(tid) == "cancelled":
            continue
        summary = _extract_done_event_summary(str(row["detail"] or "")) if has_detail else ""
        if not summary and tid:
            summary = task_result.get(tid, "")
        if _is_duplicate_withdrawal_summary(summary):
            continue
        count += 1
    return count


def _compute_avg_task_duration_ms(board_conn: sqlite3.Connection | None) -> float | None:
    if board_conn is None or not _has_table(board_conn, "tasks"):
        return None
    task_cols = {str(r[1]) for r in board_conn.execute("PRAGMA table_info(tasks)").fetchall()}
    has_result = "result" in task_cols
    select_cols = "id, created_at, completed_at, result" if has_result else "id, created_at, completed_at"
    tasks = board_conn.execute(
        f"SELECT {select_cols} FROM tasks "
        "WHERE is_integration = 0 AND status = 'done' AND completed_at IS NOT NULL"
    ).fetchall()
    if not tasks:
        return None

    claim_ts_by_task: dict[str, list[float]] = {}
    done_summary_by_task: dict[str, str] = {}
    if _has_table(board_conn, "events"):
        ev_cols = {str(r[1]) for r in board_conn.execute("PRAGMA table_info(events)").fetchall()}
        for ev in board_conn.execute("SELECT task_id, ts FROM events WHERE action = 'claim' AND task_id IS NOT NULL"):
            ts = _parse_iso_ts(str(ev["ts"]))
            if ts is not None:
                claim_ts_by_task.setdefault(str(ev["task_id"]), []).append(ts)
        if "detail" in ev_cols:
            for ev in board_conn.execute(
                "SELECT task_id, detail FROM events WHERE action = 'done' AND task_id IS NOT NULL ORDER BY id ASC"
            ):
                s = _extract_done_event_summary(str(ev["detail"] or ""))
                if s:
                    done_summary_by_task[str(ev["task_id"])] = s

    durations_ms: list[float] = []
    for task in tasks:
        tid = str(task["id"])
        summary = str(task["result"] or "").strip() if has_result else ""
        if not summary:
            summary = done_summary_by_task.get(tid, "")
        if _is_duplicate_withdrawal_summary(summary):
            continue
        end_ts = _parse_iso_ts(str(task["completed_at"]))
        if end_ts is None:
            continue
        claims = [t for t in claim_ts_by_task.get(tid, ()) if t <= end_ts]
        start_ts = max(claims) if claims else _parse_iso_ts(str(task["created_at"]))
        if start_ts is not None and end_ts >= start_ts:
            durations_ms.append((end_ts - start_ts) * 1000.0)

    if not durations_ms:
        return None
    return round(sum(durations_ms) / len(durations_ms), 2)


# ---------------------------------------------------------------------------
# Per-worker session analysis (Groups 2, 3, 4, 5)
# ---------------------------------------------------------------------------


def _analyze_worker_session(
    db_path: Path,
    *,
    arm: Arm,
    integration_task_ids: set[str],
    git_conflict_events: Sequence[dict[str, Any]] = (),
    worker_id: str = "",
    store_conn: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "retained_input_tokens": 0,
        "retained_output_tokens": 0,
        "retained_cached_tokens": 0,
        "compaction_tokens": 0,
        "waste_tokens": 0,
        "total_tokens": 0,
        "logical_llm_ms": 0,
        "pf_syncs": 0,
        "pf_conflicts": 0,
        "git_conflicts": 0,
        "conflict_resolution_turns": 0,
        "build_sim_cmds": [],
        "stale_artifacts_notices": 0,
        "stale_commands_notices": 0,
        "stale_triggered_reruns": 0,
        "integration_stale_detections": 0,
        "passive_delivered_receipts": 0,
        "passive_causal_hits": 0,
        "compaction_tier1_count": 0,
        "compaction_tier2_count": 0,
        "post_compaction_rereads": 0,
        "post_compaction_repeats": 0,
        "integrity_warnings": [],
    }
    conn = _open_ro_sqlite(db_path)
    if conn is None:
        return stats

    try:
        if _has_table(conn, "attempts"):
            usage = summarize_session_usage(conn)
            stats["retained_input_tokens"] = usage.retained_input_tokens
            stats["retained_output_tokens"] = usage.retained_output_tokens
            stats["retained_cached_tokens"] = usage.retained_cached_tokens
            stats["compaction_tokens"] = usage.compaction_tokens
            stats["waste_tokens"] = usage.waste_tokens
            stats["total_tokens"] = usage.total_tokens
            stats["logical_llm_ms"] = usage.logical_llm_ms
            stats["compaction_tier2_count"] = usage.compaction_attempts

        # Read checkpoint counters for Tier 1 / Tier 2 compaction.
        ckpt_t1: int | None = None
        if _has_table(conn, "checkpoint"):
            row = conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
            if row is not None and row["state"]:
                with contextlib.suppress(ValueError):
                    ckpt = json.loads(str(row["state"]))
                    if isinstance(ckpt, dict):
                        if "compaction_tier1_count" in ckpt and ckpt["compaction_tier1_count"] is not None:
                            ckpt_t1 = int(ckpt["compaction_tier1_count"])
                            stats["compaction_tier1_count"] = max(stats["compaction_tier1_count"], ckpt_t1)
                        stats["compaction_tier2_count"] = max(
                            stats["compaction_tier2_count"], int(ckpt.get("compaction_tier2_count") or 0)
                        )

        ev_t1: int | None = None
        if _has_table(conn, "events"):
            ev_t1 = int(conn.execute("SELECT COUNT(*) FROM events WHERE kind='compaction_tier1'").fetchone()[0])
            stats["compaction_tier1_count"] = max(stats["compaction_tier1_count"], ev_t1)

        if ckpt_t1 is not None and ev_t1 is not None and ckpt_t1 != ev_t1:
            wid_label = worker_id or db_path.parent.name
            stats["integrity_warnings"].append(
                IntegrityWarning(
                    code="compaction_tier1_count_drift",
                    message=(
                        f"worker {wid_label}: checkpoint.compaction_tier1_count ({ckpt_t1}) "
                        f"differs from events(kind='compaction_tier1') count ({ev_t1}); "
                        f"using max()={max(ckpt_t1, ev_t1)}"
                    ),
                    expected=str(ev_t1),
                    actual=str(ckpt_t1),
                )
            )

        # Determine which logical_ids occurred AFTER at least one Tier 2 compaction attempt.
        post_compaction_logical_ids: set[str] = set()
        if _has_table(conn, "attempts"):
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(attempts)").fetchall()}
            if "purpose" in cols:
                seen_compaction = False
                for arow in conn.execute("SELECT logical_id, purpose, status FROM attempts ORDER BY id ASC"):
                    if str(arow["purpose"] or "") == "compaction" and str(arow["status"] or "") == "ok":
                        seen_compaction = True
                    elif seen_compaction and str(arow["purpose"] or "turn") != "compaction":
                        post_compaction_logical_ids.add(str(arow["logical_id"] or ""))

        receipts: list[dict[str, Any]] = []
        if _has_table(conn, "receipts"):
            raw_rows = conn.execute("SELECT id, logical_id, name, arguments, result FROM receipts ORDER BY id ASC").fetchall()
            receipts = [_parse_receipt_row(r) for r in raw_rows]

        # Walk receipts chronologically to compute conflict turns, staleness, causal hits, & compaction repeats.
        in_conflict = False
        conflict_turns = 0
        holding_integration = False
        pre_compaction_reads: set[str] = set()
        pre_compaction_cmds: set[str] = set()
        remaining_git_conflicts = [dict(ev) for ev in git_conflict_events]

        def _consume_git_conflict_event(subcmd_name: str, rc: int) -> bool:
            for ev_idx, ev in enumerate(remaining_git_conflicts):
                ev_sub = str(ev.get("subcommand") or "")
                ev_rc = int(ev.get("exit_code", rc))
                if ev_sub == subcmd_name and (ev_rc == rc or rc != 0):
                    remaining_git_conflicts.pop(ev_idx)
                    return True
            return False

        for idx, rec in enumerate(receipts):
            name = rec["name"]
            args = rec["args"]
            res = rec["result"]
            lid = rec["logical_id"]
            is_post_comp = lid in post_compaction_logical_ids

            # Track read/command history before vs after Tier 2 compaction.
            if name == "read_file":
                fpath = str(args.get("path") or "").strip()
                if fpath:
                    if is_post_comp:
                        if fpath in pre_compaction_reads:
                            stats["post_compaction_rereads"] += 1
                    else:
                        pre_compaction_reads.add(fpath)
            elif name == "bash":
                cmd = _normalize_cmd(str(args.get("command") or ""))
                if cmd:
                    if is_post_comp:
                        if cmd in pre_compaction_cmds:
                            stats["post_compaction_repeats"] += 1
                    else:
                        pre_compaction_cmds.add(cmd)

                    if _is_build_or_sim_cmd(cmd):
                        stats["build_sim_cmds"].append(_canonicalize_build_sim_cmd(cmd))

                    # Track integration ownership window from board CLI commands.
                    m_claim = _BOARD_CLAIM_RE.search(cmd)
                    if m_claim and m_claim.group(1) in integration_task_ids and int(res.get("exit_code", 1)) == 0:
                        holding_integration = True
                    elif (_BOARD_FINALIZE_RE.search(cmd) or _BOARD_POST_RE.search(cmd)) and int(
                        res.get("exit_code", 1)
                    ) == 0:
                        holding_integration = False

                    out_txt = str(res.get("output") or "")
                    exit_code = int(res.get("exit_code", 0)) if isinstance(res.get("exit_code"), int) else 0

                    # Arm-specific sync & conflict detection.
                    if arm == Arm.PF:
                        if _is_effective_pf_sync_receipt(cmd, out_txt, exit_code):
                            stats["pf_syncs"] += 1
                        if "CONFLICT (text):" in out_txt or "CONFLICT (artifact):" in out_txt:
                            stats["pf_conflicts"] += 1
                            in_conflict = True
                            conflict_turns = 0
                        elif in_conflict:
                            conflict_turns += 1
                            if exit_code == 0 and (_PF_PUBLISH_RE.search(cmd) or _PF_SYNC_RE.search(cmd)):
                                stats["conflict_resolution_turns"] += conflict_turns
                                in_conflict = False
                                conflict_turns = 0
                    else:
                        is_git_cmd = bool(_GIT_CMD_RE.search(cmd))
                        m_conflict_sub = _GIT_CONFLICT_SUBCMD_RE.search(cmd)
                        output_conflict = is_git_cmd and _is_git_conflict_output(out_txt)
                        event_conflict = False
                        if m_conflict_sub is not None and exit_code != 0:
                            if output_conflict:
                                _consume_git_conflict_event(m_conflict_sub.group(1), exit_code)
                            else:
                                event_conflict = _consume_git_conflict_event(m_conflict_sub.group(1), exit_code)

                        if output_conflict or event_conflict:
                            if not in_conflict:
                                in_conflict = True
                                conflict_turns = 0
                                stats["git_conflicts"] += 1
                            else:
                                conflict_turns += 1
                        elif in_conflict:
                            conflict_turns += 1
                            if exit_code == 0 and _GIT_RESOLVE_CMD_RE.search(cmd):
                                stats["conflict_resolution_turns"] += conflict_turns
                                in_conflict = False
                                conflict_turns = 0

                    # Stale artifact / command detections & causal reruns within 3 turns.
                    art_hits, cmd_hits = _count_stale_mentions(out_txt)
                    if art_hits > 0 or cmd_hits > 0:
                        stats["stale_artifacts_notices"] += art_hits
                        stats["stale_commands_notices"] += cmd_hits
                        if holding_integration:
                            stats["integration_stale_detections"] += art_hits + cmd_hits
                        stale_ctx = _extract_stale_context(out_txt, store_conn)
                        # Check next 3 receipts for a causally linked rerun command.
                        for nxt in receipts[idx + 1 : idx + 4]:
                            if _is_causal_stale_rerun(nxt, stale_ctx, store_conn):
                                stats["stale_triggered_reruns"] += 1
                                break
            elif in_conflict:
                conflict_turns += 1

            # Passive `pf_context` reminder causal hit evaluation (within next 3 receipts).
            pf_ctx = res.get("pf_context")
            if isinstance(pf_ctx, str) and pf_ctx.strip():
                stats["passive_delivered_receipts"] += 1
                src_path = str(args.get("path") or "").strip()
                if _is_passive_causal_hit(src_path, pf_ctx, receipts[idx + 1 : idx + 4]):
                    stats["passive_causal_hits"] += 1

        if in_conflict and conflict_turns > 0:
            stats["conflict_resolution_turns"] += conflict_turns
    finally:
        conn.close()

    return stats


# ---------------------------------------------------------------------------
# Public SummaryMetrics builder
# ---------------------------------------------------------------------------


def collect_summary_metrics(
    run_dir: Path | str,
    *,
    run_state: RunState | None = None,
    verification: VerificationResult | None = None,
    wall_clock_ms: int | None = None,
    extra_warnings: Sequence[IntegrityWarning] = (),
) -> SummaryMetrics:
    """Compute and return the complete 5-group `SummaryMetrics` ledger for `run_dir`."""
    root = Path(run_dir).resolve()
    state = run_state
    if state is None:
        state_path = root / RUN_STATE_FILENAME
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing {RUN_STATE_FILENAME} under {root}")
        state = RunState.from_json(state_path.read_text(encoding="utf-8"))

    # Group 1: Outcome
    cap_reached = state.status == RunStatus.CAP_REACHED
    outcome = _compute_outcome_metrics(root, verification=verification, cap_reached=cap_reached)

    # Read board.sqlite3 (read-only).
    board_conn = _open_ro_sqlite(root / BOARD_DB_FILENAME)
    board_counts: dict[str, int] = {}
    effective_board_dones = 0
    integration_task_ids: set[str] = set()
    avg_task_duration_ms: float | None = None
    if board_conn is not None:
        try:
            if _has_table(board_conn, "events"):
                for row in board_conn.execute("SELECT action, COUNT(*) AS cnt FROM events GROUP BY action"):
                    board_counts[str(row["action"])] = int(row["cnt"])
            if _has_table(board_conn, "tasks"):
                for row in board_conn.execute("SELECT id FROM tasks WHERE is_integration = 1"):
                    integration_task_ids.add(str(row["id"]))
            effective_board_dones = _count_effective_board_dones(board_conn)
            avg_task_duration_ms = _compute_avg_task_duration_ms(board_conn)
        finally:
            board_conn.close()

    # Preload Git events (when Git arm) so worker conflict turns can cross-check events.jsonl.
    git_events_syncs = 0
    git_events_publishes = 0
    git_events_conflicts = 0
    git_conflict_events_by_worker: dict[str, list[dict[str, Any]]] = {}
    if state.arm == Arm.GIT:
        (
            git_events_syncs,
            git_events_publishes,
            git_events_conflicts,
            git_conflict_events_by_worker,
        ) = _load_git_events(root)

    # Open PF store (read-only) before worker session analysis so causal stale rerun matching can query graph edges.
    store_conn: sqlite3.Connection | None = (
        _open_ro_sqlite(root / PF_STATE_DIRNAME / STORE_DB_FILENAME) if state.arm == Arm.PF else None
    )

    # Aggregate across all worker session archives.
    retained_in = 0
    retained_out = 0
    retained_cached = 0
    comp_tokens = 0
    waste_tokens = 0
    total_tokens = 0
    logical_llm_ms = 0
    pf_syncs = 0
    pf_conflicts_from_receipts = 0
    git_conflicts_from_receipts = 0
    conflict_resolution_turns = 0
    all_build_sim_cmds: list[str] = []
    stale_artifacts_notices = 0
    stale_commands_notices = 0
    stale_triggered_reruns = 0
    integration_stale_detections = 0
    passive_delivered_receipts = 0
    passive_causal_hits = 0
    comp_t1 = 0
    comp_t2 = 0
    post_rereads = 0
    post_repeats = 0
    worker_warnings: list[IntegrityWarning] = []

    trunk_syncs = 0
    trunk_publishes = 0
    merge_conflicts = 0
    discard_total = 0
    discard_with_note = 0
    passive_notices_by_kind: dict[str, int] = {str(k): 0 for k in PassiveNoticeKind}

    try:
        for wid, db_path in _collect_worker_session_dirs(root):
            ws = _analyze_worker_session(
                db_path,
                arm=state.arm,
                integration_task_ids=integration_task_ids,
                git_conflict_events=git_conflict_events_by_worker.get(wid, ()),
                worker_id=wid,
                store_conn=store_conn,
            )
            retained_in += ws["retained_input_tokens"]
            retained_out += ws["retained_output_tokens"]
            retained_cached += ws["retained_cached_tokens"]
            comp_tokens += ws["compaction_tokens"]
            waste_tokens += ws["waste_tokens"]
            total_tokens += ws["total_tokens"]
            logical_llm_ms += ws["logical_llm_ms"]
            pf_syncs += ws["pf_syncs"]
            pf_conflicts_from_receipts += ws["pf_conflicts"]
            git_conflicts_from_receipts += ws["git_conflicts"]
            conflict_resolution_turns += ws["conflict_resolution_turns"]
            all_build_sim_cmds.extend(ws["build_sim_cmds"])
            stale_artifacts_notices += ws["stale_artifacts_notices"]
            stale_commands_notices += ws["stale_commands_notices"]
            stale_triggered_reruns += ws["stale_triggered_reruns"]
            integration_stale_detections += ws["integration_stale_detections"]
            passive_delivered_receipts += ws["passive_delivered_receipts"]
            passive_causal_hits += ws["passive_causal_hits"]
            comp_t1 += ws["compaction_tier1_count"]
            comp_t2 += ws["compaction_tier2_count"]
            post_rereads += ws["post_compaction_rereads"]
            post_repeats += ws["post_compaction_repeats"]
            worker_warnings.extend(ws["integrity_warnings"])

        # Arm-specific collaboration, artifact freshness, and negative experience stats.
        if state.arm == Arm.GIT:
            trunk_syncs = git_events_syncs
            trunk_publishes = git_events_publishes
            merge_conflicts = max(git_events_conflicts, git_conflicts_from_receipts)
        else:
            has_sync_events_table = False
            if store_conn is not None:
                if _has_table(store_conn, "pf_sync_events"):
                    has_sync_events_table = True
                    trunk_syncs = int(
                        store_conn.execute(
                            "SELECT COUNT(*) FROM pf_sync_events WHERE state IN ('synced', 'conflict')"
                        ).fetchone()[0]
                    )
                if _has_table(store_conn, "publications"):
                    trunk_publishes = int(
                        store_conn.execute("SELECT COUNT(*) FROM publications WHERE id > 1").fetchone()[0]
                    )
                if _has_table(store_conn, "pf_dead_ends"):
                    discard_total = int(store_conn.execute("SELECT COUNT(*) FROM pf_dead_ends").fetchone()[0])
                    discard_with_note = int(
                        store_conn.execute(
                            "SELECT COUNT(*) FROM pf_dead_ends WHERE TRIM(COALESCE(note, '')) != ''"
                        ).fetchone()[0]
                    )
                if _has_table(store_conn, "pf_notice_deliveries"):
                    for row in store_conn.execute("SELECT kind, COUNT(*) AS cnt FROM pf_notice_deliveries GROUP BY kind"):
                        k = str(row["kind"])
                        if k in passive_notices_by_kind:
                            passive_notices_by_kind[k] = int(row["cnt"])
                if _has_table(store_conn, "activities"):
                    act_cmds = [
                        _canonicalize_build_sim_cmd(str(r["cmd"] or ""))
                        for r in store_conn.execute("SELECT cmd FROM activities ORDER BY rowid ASC")
                    ]
                    pf_build_cmds = [c for c in act_cmds if _is_build_or_sim_cmd(c)]
                    if len(pf_build_cmds) > len(all_build_sim_cmds):
                        all_build_sim_cmds = pf_build_cmds
                db_conflicts = 0
                if _has_table(store_conn, "pf_conflicts"):
                    db_conflicts = int(store_conn.execute("SELECT COUNT(*) FROM pf_conflicts").fetchone()[0])
                merge_conflicts = max(pf_conflicts_from_receipts, db_conflicts)
            if not has_sync_events_table:
                trunk_syncs = pf_syncs
    finally:
        if store_conn is not None:
            store_conn.close()

    # Wall clock ms fallback from run_state timestamps if not passed explicitly.
    effective_wall_ms = wall_clock_ms
    if effective_wall_ms is None:
        s_ts = _parse_iso_ts(state.started_at)
        e_ts = _parse_iso_ts(state.ended_at or state.updated_at)
        effective_wall_ms = max(0, round((e_ts - s_ts) * 1000.0)) if (s_ts is not None and e_ts is not None) else 0

    cost_timing = CostTimingMetrics(
        retained_input_tokens=retained_in,
        retained_output_tokens=retained_out,
        retained_cached_tokens=retained_cached,
        compaction_tokens=comp_tokens,
        waste_tokens=waste_tokens,
        total_tokens=total_tokens,
        logical_llm_ms=logical_llm_ms,
        wall_clock_ms=int(effective_wall_ms),
        avg_task_duration_ms=avg_task_duration_ms,
    )

    collaboration = CollaborationMetrics(
        board_posts=board_counts.get("post", 0),
        board_claims=board_counts.get("claim", 0),
        board_dones=effective_board_dones,
        board_releases=board_counts.get("release", 0),
        board_notes=board_counts.get("note", 0),
        trunk_syncs=trunk_syncs,
        trunk_publishes=trunk_publishes,
        merge_conflicts=merge_conflicts,
        conflict_resolution_turns=conflict_resolution_turns,
    )

    # Repeated build/simulation commands across the team.
    cmd_counter = Counter(all_build_sim_cmds)
    repeated_builds_or_sims = sum(max(0, cnt - 1) for cnt in cmd_counter.values())

    artifact_freshness = ArtifactFreshnessMetrics(
        repeated_builds_or_sims=repeated_builds_or_sims,
        stale_artifacts_notices=stale_artifacts_notices,
        stale_commands_notices=stale_commands_notices,
        stale_triggered_reruns=stale_triggered_reruns,
        integration_stale_detections=integration_stale_detections,
    )

    total_passive_deliveries = max(sum(passive_notices_by_kind.values()), passive_delivered_receipts)
    causal_hit_rate = (
        round(min(passive_causal_hits, total_passive_deliveries) / total_passive_deliveries, 4)
        if total_passive_deliveries > 0
        else None
    )

    negative_exp_compaction = NegativeExpCompactionMetrics(
        discard_total=discard_total,
        discard_with_note=discard_with_note,
        passive_notices_by_kind=passive_notices_by_kind,
        passive_causal_hits_within_3_turns=min(passive_causal_hits, total_passive_deliveries)
        if total_passive_deliveries > 0
        else passive_causal_hits,
        passive_causal_hit_rate=causal_hit_rate,
        compaction_tier1_count=comp_t1,
        compaction_tier2_count=comp_t2,
        post_compaction_rereads=post_rereads,
        post_compaction_repeats=post_repeats,
    )

    merged_warnings: list[IntegrityWarning] = list(state.warnings)
    seen_warning_keys = {(w.code, w.message, w.expected, w.actual) for w in merged_warnings}
    for w in (*worker_warnings, *extra_warnings):
        k = (w.code, w.message, w.expected, w.actual)
        if k not in seen_warning_keys:
            merged_warnings.append(w)
            seen_warning_keys.add(k)

    return SummaryMetrics(
        run_id=state.run_id,
        task_slug=state.task_slug,
        arm=state.arm,
        mode=state.mode,
        status=state.status,
        workers_count=state.workers_count,
        model=state.model,
        provider=state.provider,
        git_commit_short=state.git_commit_short,
        started_at=state.started_at,
        ended_at=state.ended_at,
        outcome=outcome,
        cost_timing=cost_timing,
        collaboration=collaboration,
        artifact_freshness=artifact_freshness,
        negative_exp_compaction=negative_exp_compaction,
        integrity_warnings=tuple(merged_warnings),
    )


def write_summary_metrics(
    run_dir: Path | str,
    *,
    run_state: RunState | None = None,
    verification: VerificationResult | None = None,
    wall_clock_ms: int | None = None,
    extra_warnings: Sequence[IntegrityWarning] = (),
) -> tuple[SummaryMetrics, Path]:
    """Compute and atomically write `<run_dir>/summary.json`."""
    root = Path(run_dir).resolve()
    summary = collect_summary_metrics(
        root,
        run_state=run_state,
        verification=verification,
        wall_clock_ms=wall_clock_ms,
        extra_warnings=extra_warnings,
    )
    out_path = root / SUMMARY_FILENAME
    tmp_path = root / f".{SUMMARY_FILENAME}.tmp"
    tmp_path.write_text(summary.to_json(), encoding="utf-8")
    tmp_path.replace(out_path)
    return summary, out_path


__all__ = [
    "Arm",
    "RunMode",
    "RunStatus",
    "SummaryMetrics",
    "collect_summary_metrics",
    "write_summary_metrics",
]
