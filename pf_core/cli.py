"""Complete AXI CLI command dispatcher for ProvenanceFS v2 (`pf`).

Supports:
- `pf` / `pf status [--all] [--json]`
- `pf publish [paths...] -m "<note>" [--note PATH TEXT]... [--ours] [--resolve PATH]... [--json]`
- `pf sync [--ours | --theirs] [--resolve PATH]... [--json] [paths...]`
- `pf discard [paths...] [-m "<lesson>"] [--json]`
- `pf note <path>[@vN] "<note>"` / `pf note <path>[@vN] -m "<note>" [--json]`
- `pf log [<path>[@vN]] [--dead-ends] [--all] [--limit N] [--json]`
- `pf show <dN | aN | path@vN> [--json]`
- `pf diff [paths... | vA vB] [--stat] [--json]`
- `pf cat <path>[@vN] [--json]`
- `pf impact [paths...] [--json]`
- `pf check [paths...] [--json]`
- `pf run [--check | --at-base | --at PUB] [--cwd DIR] [--timeout SEC] [--json] [--] <cmd...>`
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import posixpath
import sqlite3
import stat
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from .checkpoint_queries import DEFAULT_FIELDS, FIELDS, CheckpointQueries, render_diff, render_diff_scope
from .checkpoints import Access, Features, parse_ref
from .checkpoints import error as checkpoint_error
from .cli_format import (
    DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT,
    DEFAULT_STATUS_STALE_TESTS_LIMIT,
    PF_CLI_VERSION,
    _split_stale_artifacts_by_tier,
    _split_stale_tests_by_tier,
    format_check_text,
    format_cli_error,
    format_diff_drafts_text,
    format_diff_versions_text,
    format_discard_text,
    format_impact_text,
    format_log_text,
    format_note_text,
    format_publish_text,
    format_show_activity_text,
    format_show_dead_end_text,
    format_show_version_text,
    format_status_text,
    format_sync_text,
    format_trunk_log_text,
    format_usage_error,
    to_toon,
)
from .contracts import NoticeDeliveryState, RpcRequestFrame, RpcResponseFrame
from .dead_ends import discard
from .history import HistoryError
from .observer import DEFAULT_COMMAND_TIMEOUT_SEC
from .publication import normalize_workspace_path, publish, sync
from .queries import LOG_DEFAULT_LIMIT, TRUNK_LOG_DEFAULT_LIMIT, FileQueries, parse_file_ref
from .staleness import StalenessEngine

_BOARD_MISUSE_ERROR = (
    "unknown command 'board' (board is a standalone CLI, not a pf subcommand)"
)
_BOARD_MISUSE_HINT = (
    'run \'board <subcmd>\' directly when available (e.g. \'board status\', \'board note "..."\'); '
    "run 'pf --help' for pf commands"
)

_BASE_TOP_HELP = """\
usage: pf [--json | --toon] [--cwd DIR] <command> [args...]

commands:
  status                  Recovery panel: drafts, peer updates, staleness, dead-ends (default)
  publish [paths...] -m   Atomically publish drafts (or file group) with 3-way merge
  sync [paths...]         Pull trunk updates into session (--theirs / --ours on conflicts)
  discard [paths...] [-m] Revert drafts to baseline and record dead-end (dN)
  note <path> "<note>"    Attach an explicit per-file note for peer sessions
  log [path] [--dead-ends] Show recent trunk publications or a file's version chain
  show <dN|aN|path@vN>    Show discard, activity, or file version
  PUB = N or pub:N. Paths are literal; the shell expands unquoted globs.
  diff [paths...|vA vB]   Drafts, versions or --from PUB --to PUB [--name-only]
  cat [--at PUB] <path>   Raw bytes (path@vN for a file version), errors on stderr
  impact [paths...]       Show artifacts, commands, and tests affected by paths
  check [paths...]        Non-blocking freshness & activity health summary
  run [opts] [--] <cmd>   Track explicit check (--check) or run at baseline (--at-base / --at PUB); normal bash is already traced

examples:
  pf status
  pf publish src/app.py -m "Handle empty input edge case"
  pf discard src/app.py -m "Caching approach failed concurrency test"
  pf log
  pf log src/app.py --dead-ends
  pf show d1
  pf run --check -- python3 verify.py
  pf run --at-base -- pytest tests/

config:
  pf.toml (repo root)     Configure scratch ([scratch] ignore = ["..."]) like .gitignore, derived ([derived] include = ["..."]), and tests ([tests] include = ["..."])
"""

_BASE_SUB_HELP: dict[str, str] = {
    "status": (
        "usage: pf status [--all] [--json | --toon]\n"
        "Show compact recovery panel: drafts, peer updates, in-flight peers, staleness, and recent dead-ends.\n"
        "Default view bounds risk summaries (<=1200 chars), hides silent discards, and collapses out-of-trunk tiers; "
        "`--all` expands all drafts, peer updates, drifts, in-flight/stale tiers, and silent discards.\n"
        "flags: --all, --json, --toon, --help\n"
    ),
    "publish": (
        "usage: pf publish [paths...] -m <note> [--note PATH TEXT]... [--ours] [--resolve PATH]... [--json | --toon]\n"
        "Atomically publish all session drafts (or specified file group) to trunk with 3-way merge.\n"
        "flags: -m/--message, --note PATH TEXT, --ours, --resolve PATH, --json, --toon, --help\n"
    ),
    "sync": (
        "usage: pf sync [--ours | --theirs] [--resolve PATH]... [--json | --toon] [--] [paths...]\n"
        "Pull trunk publications into this session and 3-way merge non-overlapping drafts.\n"
        "With `--theirs [paths...]`, adopt trunk on conflicts; with `--ours [paths...]`, keep local output on binary/artifact conflicts.\n"
        "flags: --ours, --theirs, --resolve PATH, --json, --toon, --help\n"
    ),
    "discard": (
        "usage: pf discard [paths...] [-m <lesson>] [--json | --toon]\n"
        "Revert specified draft paths (or all drafts) to baseline and persist in pf_dead_ends (dN).\n"
        "Only explicit -m lessons enter passive reminders; silent discards stay query-only.\n"
        "For throwaway unpublished scratch files/dirs, prefer plain `rm -rf` instead of `pf discard`.\n"
        "flags: -m/--message, --json, --toon, --help\n"
    ),
    "note": (
        "usage: pf note <path>[@vN] <note> [--json | --toon]\n"
        "       pf note <path>[@vN] -m <note> [--json | --toon]\n"
        "Attach an explicit per-file note delivered once to peer sessions touching this file.\n"
        "flags: -m/--message, --json, --toon, --help\n"
    ),
    "log": (
        "usage: pf log [<path>[@vN]] [--dead-ends] [--all] [--limit N] [--json | --toon]\n"
        "Without <path> (or with `.`), show recent trunk publications (default limit 10).\n"
        "With <path>[@vN], show single-file version history with symbol deltas, merge parents, and discarded attempts.\n"
        "flags: --dead-ends, --all, --limit N, --json, --toon, --help\n"
    ),
    "show": (
        "usage: pf show <dN | aN | path@vN> [--json | --toon]\n"
        "Inspect a dead-end record (author note and own diff), activity, or file version.\n"
        "Use 'pf cat <path>[@vN]' for raw file contents without metadata headers.\n"
        "flags: --json, --toon, --help\n"
    ),
    "diff": (
        "PUB = N or pub:N. Paths are literal.\n"
        "usage: pf diff [paths... | vA vB] [--stat] [--json | --toon]\n"
        "Show unified diff of current drafts or compare two file versions.\n"
        "       pf diff --from PUB --to PUB [paths...] [--name-only]\n"
        "Use literal:PATH for a literal version suffix, including in publication paths.\n"
        "flags: --stat, --from, --to, --name-only, --json, --toon, --help\n"
    ),
    "cat": (
        "PUB = N or pub:N. Paths are literal.\n"
        "usage: pf cat <path>[@vN] [--json | --toon]\n"
        "       pf cat --at PUB <path> [--json | --toon]\n"
        "Raw file bytes only. Check exit status (errors on stderr). Use literal:PATH for literal suffixes.\n"
        "flags: --at, --json, --toon, --help\n"
    ),
    "impact": (
        "usage: pf impact [--all] [--json | --toon] [paths...]\n"
        "Show recorded effects and coverage (`verified_clean`, `stale`, `failed`, `unverified`, `unknown`, `partial`) for paths (defaults to session drafts).\n"
        "A stale check means an input changed since that check ran; it may still pass and never blocks publish.\n"
        "An empty stale list does not mean verified when coverage is `unverified` or `unknown`. Default risk summaries are bounded (<=1200 chars); add `--all` or `--json`/`--toon` for full lists.\n"
        "flags: --all, --json, --toon, --help\n"
    ),
    "check": (
        "usage: pf check [--all] [--json | --toon] [paths...]\n"
        "Non-blocking freshness, coverage (`verified_clean`, `stale`, `failed`, `unverified`, `unknown`, `partial`), and recent command activity check (always exits 0).\n"
        "A stale check means an upstream input changed; it does not imply failure or block publish. Missing evidence leaves coverage `unknown`.\n"
        "Default risk summaries are bounded (<=1200 chars); add `--all` or `--json`/`--toon` for full lists, or `pf show <aN|path@vN>` for details.\n"
        "flags: --all, --json, --toon, --help\n"
    ),
    "run": (
        "PUB = N or pub:N. Paths are literal.\n"
        "usage: pf run [--check | --at-base | --at PUB] [--cwd DIR] [--timeout SEC] [--json | --toon] [--] <cmd...>\n"
        "Normal bash commands are already lineage-traced (nested `pf run` passes through directly).\n"
        "Use `--check` to track a custom verification command as an explicit test run.\n"
        "Use `--at-base` or `--at PUB` for isolated read-only baseline/publication inspection on an ephemeral writable copy; "
        "writes discard on exit and do not modify drafts or refresh current session staleness.\n"
        "examples:\n"
        "  pf run --check -- python3 verify.py\n"
        "  pf run --at-base -- pytest tests/\n"
        "  pf run --at 2 -- pytest tests/\n"
        "flags: --check, --at-base, --at PUB, --cwd DIR, --timeout SEC, --json, --toon, --help\n"
    ),
}


def _command_help(features: Features) -> tuple[str, dict[str, str]]:
    commands = _BASE_SUB_HELP.copy()
    if not (features.read or features.manual):
        return _BASE_TOP_HELP, commands
    summary = "  pf checkpoints          List visible workspace trees, newest first (`total: 0` when none exist)\n"
    if features.manual:
        summary += "  pf checkpoint [-m TEXT] Save tracked files and drafts privately (`cp:N`, cat/diff only)\n"
        commands["checkpoint"] = (
            "usage: pf checkpoint [-m TEXT] [--json | --toon]\n"
            "Save tracked files and drafts privately without publishing (`cp:N`, invisible to peers).\n"
            "Excludes `pf.toml` scratch paths. Manual checkpoints support `pf cat` and `pf diff` only (not `pf run --at`).\n"
            "flags: -m, --json, --toon, --help\n"
        )
    event_choices = (
        "manual|delivery"
        if (features.manual and features.read)
        else ("manual" if features.manual else "delivery")
    )
    visibility_desc = (
        "Manual checkpoints (`cp:N`) are private to your session; delivery checkpoints (`cp:tN`/`cp:N`, alias `cp:prev`) are confirmed host deliveries."
        if (features.manual and features.read)
        else (
            "Manual checkpoints (`cp:N`) are private to your session."
            if features.manual
            else "Delivery checkpoints (`cp:tN`/`cp:N`, alias `cp:prev`) are confirmed host deliveries."
        )
    )
    commands["checkpoints"] = (
        f"usage: pf checkpoints [--event {event_choices}] [--limit N] [--cursor N] [--fields LIST] [--json | --toon]\n"
        f"List visible checkpoints newest first (default limit 10; `total: 0` means none visible yet). {visibility_desc}\n"
        "Fields: " + ",".join(FIELDS) + ".\n"
        "flags: --event, --limit, --cursor, --fields, --json, --toon, --help\n"
    )
    ref_parts = ["N or pub:N for publications"]
    if features.manual:
        ref_parts.append("cp:N for private manual checkpoints")
    if features.read:
        ref_parts.append("cp:tN/cp:N for confirmed deliveries (`cp:prev` for the previous confirmed delivery; absent before a delivery: `no_previous_delivery`)")
    refs = (
        "pf cat --at REF PATH | pf diff --from REF --to REF|current [PATH...] [--name-only]\n"
        "REF: " + "; ".join(ref_parts) + ". `current` includes drafts (`incomparable_scope` if scratch rules exclude a path on one side).\n"
    )
    commands["cat"] = commands["cat"].replace("pf cat --at PUB <path>", "pf cat --at REF <path>")
    commands["diff"] = commands["diff"].replace("pf diff --from PUB --to PUB", "pf diff --from REF --to REF|current")
    for name in ("checkpoint", "checkpoints", "cat", "diff"):
        if name in commands:
            commands[name] += refs
    if features.read and features.execute:
        run_line = "pf run --at cp:prev -- COMMAND runs on an isolated ephemeral writable copy of a confirmed delivery."
        if features.manual:
            run_line += " Manual checkpoints support cat and diff only (`exact_delivery_required`)."
        commands["run"] = commands["run"].replace("--at PUB,", "--at PUB|cp:prev,")
        commands["run"] += run_line + "\n"
        summary += "  " + run_line + "\n"
    top = _BASE_TOP_HELP.replace(
        "diff [paths...|vA vB]   Drafts, versions or --from PUB --to PUB [--name-only]",
        "diff [paths...|vA vB]   Drafts, versions or --from REF --to REF|current [--name-only]",
    ).replace(
        "cat [--at PUB] <path>   Raw bytes (path@vN for a file version), errors on stderr",
        "cat [--at REF] <path>   Raw bytes (path@vN for a file version), errors on stderr",
    )
    return top.replace("\nexamples:", summary + "\nexamples:"), commands


def _command_hints(commands: dict[str, str]) -> tuple[str, str]:
    listing = f"commands: {', '.join(commands)} (run 'pf --help' for details)"
    return f"valid global flags: --json, --toon, --cwd DIR, --version, --help; {listing}", f"valid {listing}"


_TOP_HELP, _SUB_HELP = _command_help(Features())
VALID_COMMANDS = tuple(_SUB_HELP)
_GLOBAL_FLAGS_HINT, _UNKNOWN_COMMAND_HINT = _command_hints(_SUB_HELP)


def _relative_cwd(value: str | None) -> str:
    if value is None:
        return "."
    raw = str(value).strip()
    if not raw or raw == ".":
        return "."
    p = PurePosixPath(posixpath.normpath(raw))
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"cwd must stay within workspace root: {value!r}")
    return str(p)


def _cwd_relative_to_root(raw_cwd: str | None, workspace_root: str) -> str:
    if not raw_cwd:
        return "."
    root_norm = posixpath.normpath(os.fspath(workspace_root))
    cwd_norm = posixpath.normpath(raw_cwd)
    if not cwd_norm.startswith("/"):
        return _relative_cwd(cwd_norm)
    root_p = PurePosixPath(root_norm)
    cwd_p = PurePosixPath(cwd_norm)
    if cwd_p == root_p:
        return "."
    if cwd_p.is_relative_to(root_p):
        return cwd_p.relative_to(root_p).as_posix()
    return "."


def _resolves_to_workspace_root(
    raw_path: str,
    *,
    rel_cwd: str = ".",
    workspace_root: str | None = None,
) -> bool:
    """Return True iff `raw_path` (without `@vN`) resolves to the workspace root."""
    text = raw_path
    if rel_cwd is None and not text.startswith("/"):
        raise HistoryError("outside_workspace", "Relative path outside workspace", "Use pf --cwd . or an absolute workspace path.")
    if not text or "\x00" in text:
        return False
    if text.startswith("/"):
        if workspace_root:
            root_norm = posixpath.normpath(os.fspath(workspace_root))
            if root_norm != "/" and ".." not in PurePosixPath(text).parts and posixpath.normpath(text) == root_norm:
                return True
        stripped = text.lstrip("/")
        if not stripped:
            return True
        parts: list[str] = []
        for part in PurePosixPath(stripped).parts:
            if part in ("", "."):
                continue
            if part == "..":
                if not parts:
                    return False
                parts.pop()
            else:
                parts.append(part)
        return len(parts) == 0

    clean_cwd = (rel_cwd or ".").strip()
    combined = text if clean_cwd in ("", ".") else posixpath.join(clean_cwd.lstrip("/"), text)
    parts = []
    for part in PurePosixPath(combined).parts:
        if part in ("", "."):
            continue
        if part == "..":
            if not parts:
                return False
            parts.pop()
        else:
            parts.append(part)
    return len(parts) == 0


def _normalize_workspace_scope_paths(
    paths: Sequence[str],
    *,
    rel_cwd: str = ".",
    workspace_root: str | None = None,
) -> list[str]:
    """Normalize workspace-root path args (`.`, `./`, `/`, `..` from subdir) to workspace-wide (`[]`).

    Non-root paths are still validated via `normalize_workspace_path` so invalid or escaping
    paths fail loudly rather than being silently ignored.
    """
    if not paths:
        return []
    has_root = False
    kept: list[str] = []
    for raw in paths:
        if _resolves_to_workspace_root(raw, rel_cwd=rel_cwd, workspace_root=workspace_root):
            has_root = True
        else:
            normalize_workspace_path(raw, cwd=rel_cwd)
            kept.append(raw)
    return [] if has_root else kept


def _has_json_flag_before_dd(tokens: Sequence[str]) -> bool:
    for tok in tokens:
        if tok == "--":
            return False
        if tok == "--json":
            return True
    return False


def _has_toon_flag_before_dd(tokens: Sequence[str]) -> bool:
    for tok in tokens:
        if tok == "--":
            return False
        if tok == "--toon":
            return True
    return False


def _format_structured(payload: Any, *, json_mode: bool, toon_mode: bool) -> str:
    if json_mode:
        return json.dumps(payload, ensure_ascii=False) + "\n"
    if toon_mode:
        return to_toon(payload)
    raise ValueError("structured output requested without json_mode or toon_mode")


def _compact_subcmd_usage(subcmd: str, sub_help: Mapping[str, str] | None = None) -> str:
    """Return concise usage + flags lines (<= 3 lines) for subcommand errors."""
    help_map = _SUB_HELP if sub_help is None else sub_help
    full = help_map.get(subcmd)
    if not full:
        return f"hint: {_UNKNOWN_COMMAND_HINT}"
    kept: list[str] = []
    in_usage = False
    for line in full.splitlines():
        if line.startswith("usage:"):
            in_usage = True
            kept.append(line)
        elif in_usage and line.startswith("       "):
            kept.append(line)
        else:
            in_usage = False
            if line.startswith("flags:"):
                kept.append(line)
    return "\n".join(kept) + "\n" if kept else full


def _usage(msg: str, help_text: str, *, json_mode: bool, toon_mode: bool = False) -> RpcResponseFrame:
    return RpcResponseFrame(
        exit_code=2,
        stdout=format_usage_error(msg, help_text, json_mode=json_mode, toon_mode=(toon_mode and not json_mode)),
    )


def _usage_hint(msg: str, hint: str, *, json_mode: bool, toon_mode: bool = False) -> RpcResponseFrame:
    help_text = hint if (json_mode or toon_mode) else f"hint: {hint}"
    return _usage(msg, help_text, json_mode=json_mode, toon_mode=toon_mode)


def _subcmd_usage(
    subcmd: str,
    msg: str,
    *,
    json_mode: bool,
    toon_mode: bool = False,
    sub_help: Mapping[str, str] | None = None,
) -> RpcResponseFrame:
    eff_toon = toon_mode and not json_mode
    compact = _compact_subcmd_usage(subcmd, sub_help=sub_help)
    result = _usage(msg, compact, json_mode=json_mode, toon_mode=eff_toon)
    if (json_mode or eff_toon) and subcmd in {"cat", "diff", "log", "show"}:
        error = {
            "error": msg,
            "kind": "usage",
            "help": compact.strip(),
            "error_code": "usage",
            "complete": False,
        }
        return RpcResponseFrame(
            exit_code=2,
            stdout=json.dumps(error, ensure_ascii=False) + "\n" if json_mode else to_toon(error),
        )
    return result


def _consume_value(
    tokens: list[str],
    idx: int,
    flag: str,
    subcmd: str,
    *,
    json_mode: bool,
    toon_mode: bool = False,
) -> tuple[str | None, int, RpcResponseFrame | None]:
    tok = tokens[idx]
    if "=" in tok:
        return tok.split("=", 1)[1], idx + 1, None
    if idx + 1 >= len(tokens):
        return None, idx + 1, _subcmd_usage(subcmd, f"{flag} requires a value", json_mode=json_mode, toon_mode=toon_mode)
    return tokens[idx + 1], idx + 2, None


def _with_policy_warning_line(rendered: str, warning: str) -> str:
    """Insert a compact 1-line repo `pf.toml` warning directly after the header line(s)."""
    warn_line = f"WARNING: {warning} (using fallback policy)"
    lines = rendered.splitlines()
    if not lines:
        return warn_line + "\n"
    insert_at = 2 if (len(lines) >= 2 and lines[0].startswith("session:") and lines[1].startswith("drafts:")) else 1
    lines.insert(insert_at, warn_line)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Stale-notice recipient/delta deduplication & stable event_id helpers (TB4-R4-4.1)
# ---------------------------------------------------------------------------


def _drift_token(prefix: str, drift: Any) -> str:
    in_path = str(getattr(drift, "input_path", "") or "")
    built_vid = getattr(drift, "built_from_version_id", None)
    cur_vid = getattr(drift, "current_version_id", None)
    deleted = 1 if bool(getattr(drift, "deleted", False)) else 0
    return f"{prefix}:{in_path}:{built_vid}->{cur_vid}:del={deleted}"


def _drift_fingerprint(tokens: Sequence[str]) -> str:
    canonical = "\n".join(sorted({str(t) for t in tokens if t}))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _stale_item_drift_entries(item: Any) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]], list[str]]:
    direct = [(_drift_token("d", d), d) for d in (getattr(item, "direct_drifts", ()) or ())]
    roots = [(_drift_token("r", d), d) for d in (getattr(item, "root_drifts", ()) or ())]
    via_tokens: list[str] = []
    if not direct and not roots:
        via_tokens = [f"v:{p}" for p in (getattr(item, "transitive_via", ()) or ()) if p]
    return direct, roots, via_tokens


def stale_artifact_target_spec(art: Any) -> tuple[str, str, str, tuple[str, ...]]:
    """Return `(target_key, basis_act_id, drift_fingerprint, drift_tokens)` for a stale artifact."""
    target_key = f"artifact:{getattr(art, 'artifact_path', '')}"
    basis_act_id = str(getattr(art, "producer_act_id", "") or "")
    direct, roots, via = _stale_item_drift_entries(art)
    tokens = tuple(sorted({*(t for t, _ in direct), *(t for t, _ in roots), *via}))
    return target_key, basis_act_id, _drift_fingerprint(tokens), tokens


def stale_test_target_spec(test: Any) -> tuple[str, str, str, tuple[str, ...]]:
    """Return `(target_key, basis_act_id, drift_fingerprint, drift_tokens)` for a stale test."""
    target_key = f"test:{getattr(test, 'framework', '')}:{getattr(test, 'nodeid', '')}"
    basis_act_id = str(getattr(test, "act_id", "") or "")
    direct, roots, via = _stale_item_drift_entries(test)
    tokens = tuple(sorted({*(t for t, _ in direct), *(t for t, _ in roots), *via}))
    return target_key, basis_act_id, _drift_fingerprint(tokens), tokens


def _filter_new_stale_items(
    items: Sequence[Any],
    prior_drifts: Mapping[tuple[str, str], set[str]],
    *,
    is_test: bool,
) -> tuple[list[Any], list[tuple[str, str, str, tuple[str, ...]]], int]:
    """Filter stale items against already-notified drifts, emitting only new delta causes.

    Returns `(delta_items, target_specs_for_delta_items, suppressed_item_count)`.
    Each spec in `target_specs_for_delta_items` records the FULL current drift tokens so
    subsequent calls know every notified cause for `(target_key, basis_act_id)`.
    """
    delta_items: list[Any] = []
    target_specs: list[tuple[str, str, str, tuple[str, ...]]] = []
    suppressed = 0
    for item in items:
        target_key, basis_act_id, drift_fp, all_tokens = (
            stale_test_target_spec(item) if is_test else stale_artifact_target_spec(item)
        )
        seen = prior_drifts.get((target_key, basis_act_id)) or set()
        if all_tokens and set(all_tokens).issubset(seen):
            suppressed += 1
            continue
        if not all_tokens and seen:
            suppressed += 1
            continue
        if seen and dataclasses.is_dataclass(item):
            direct, roots, _ = _stale_item_drift_entries(item)
            new_direct = tuple(d for tok, d in direct if tok not in seen)
            new_roots = tuple(d for tok, d in roots if tok not in seen)
            if direct or roots:
                if not new_direct and not new_roots:
                    suppressed += 1
                    continue
                delta_item = dataclasses.replace(
                    item,
                    direct_drifts=new_direct if new_direct else (),
                    root_drifts=new_roots if new_roots else (),
                )
            else:
                delta_item = item
        else:
            delta_item = item
        delta_items.append(delta_item)
        target_specs.append((target_key, basis_act_id, drift_fp, all_tokens))
    return delta_items, target_specs, suppressed


def compute_stale_target_fingerprint(
    target_specs: Sequence[tuple[str, str, str, Sequence[str]]],
) -> str:
    canonical = "\n".join(sorted(f"{tk}@{basis}#{fp}" for tk, basis, fp, _ in target_specs))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def stable_stale_notice_event_id(
    session_id: str,
    channel: str,
    target_fingerprint: str,
    *,
    cmd: str | None = None,
    attempt_id: str | None = None,
) -> str:
    """Return a stable, crash-retry-reusable `event_id` for a stale notice event."""
    if channel == "auto_mutation":
        raw = f"sne\0{session_id}\0{channel}\0{target_fingerprint}".encode()
        return f"sne_{hashlib.sha256(raw).hexdigest()[:16]}"
    nonce = attempt_id if attempt_id else uuid.uuid4().hex[:12]
    raw = f"sne\0{session_id}\0{channel}\0{cmd or ''}\0{nonce}\0{target_fingerprint}".encode()
    return f"sne_{hashlib.sha256(raw).hexdigest()[:16]}"


class PFCliDispatcher:
    """Full ProvenanceFS v2 AXI command dispatcher wired to `ValidationRunner`, `publication`, `dead_ends`, and `queries`."""

    def __init__(
        self,
        runner: Any,
        *,
        on_policy_published: Callable[[], None] | None = None,
        client_workspace_root: str | None = None,
        checkpoints: Features | None = None,
        checkpoint_context: Callable[[], Access] = Access,
        managed_delivery: bool = False,
    ) -> None:
        self.runner = runner
        self.features = checkpoints or Features.from_env()
        self.checkpoint_context = checkpoint_context
        self._top_help, self._sub_help = _command_help(self.features)
        self._global_hint, self._unknown_hint = _command_hints(self._sub_help)
        # A host-executed validator and a container client may name the same mount differently.
        self.client_workspace_root = client_workspace_root or getattr(runner, "workspace_root", "/")
        self._on_policy_published = on_policy_published
        self.managed_delivery = bool(managed_delivery)
        self._pending_notices: list[dict[str, Any]] | None = None

    def bind_pending_notices(self, pending: list[dict[str, Any]] | None) -> None:
        """Bind host-runner `pending_notices` so in-turn stale notices dedupe without premature `delivered`."""
        self._pending_notices = pending
        if pending is not None:
            self.managed_delivery = True

    @property
    def store(self) -> Any:
        return self.runner.store

    @property
    def session(self) -> str:
        return str(self.runner.session)

    @property
    def boundary(self) -> Any:
        return getattr(self.runner, "boundary", None)

    def _trees(self) -> CheckpointQueries:
        return CheckpointQueries(self.store, self.session, self.boundary, self.features, self.checkpoint_context)

    def _help(self, target: str = "") -> str:
        return self._sub_help[target] if target else self._top_help

    def _subcmd_usage(self, subcmd: str, msg: str, *, json_mode: bool, toon_mode: bool = False) -> RpcResponseFrame:
        return _subcmd_usage(subcmd, msg, json_mode=json_mode, toon_mode=toon_mode, sub_help=self._sub_help)

    def _unknown_command_error(self, subcmd: str, *, json_mode: bool, toon_mode: bool = False) -> RpcResponseFrame:
        if subcmd == "board":
            return _usage_hint(_BOARD_MISUSE_ERROR, _BOARD_MISUSE_HINT, json_mode=json_mode, toon_mode=toon_mode)
        return _usage_hint(f"unknown command {subcmd!r}", self._unknown_hint, json_mode=json_mode, toon_mode=toon_mode)

    def _queries(self) -> FileQueries:
        return FileQueries(self.store, self.session, self.boundary)

    def _mutation_state(self) -> dict[str, Any]:
        """Observe the resulting session without recomputing the dependency graph."""
        with self.store.read_transaction():
            row = self.store.db.execute(
                """SELECT basis, (SELECT max(id) FROM publications),
                          (SELECT count(*) FROM changes WHERE session=s.id),
                          (SELECT count(*) FROM pf_conflicts WHERE session=s.id)
                   FROM sessions s WHERE id=?""", (self.session,),
            ).fetchone()
            return dict(basis=row[0], head=row[1], drafts=row[2], conflicts=row[3])

    def _mutation_text(self, text: str) -> str:
        return text + "local: basis #{basis}, head #{head}, drafts {drafts}, conflicts {conflicts}\n".format(
            **self._mutation_state()
        )

    def _policy_warning(self) -> str | None:
        validator = getattr(self.store, "validate_repo_policy", None)
        if not callable(validator):
            return None
        return validator(self.session)

    def _shared_policy_status(self) -> tuple[tuple[str, ...], bool]:
        store = self.store
        if store is None or getattr(store, "db", None) is None or not callable(getattr(store, "resolve_policy", None)):
            return (), False
        try:
            return self._queries().shared_policy_status()
        except Exception:
            return (), False

    def _at_base_basis_behind_note(self, res: Any) -> str | None:
        store = self.store
        if store is None:
            return None
        db = getattr(store, "db", None)
        if db is None:
            return None
        basis_raw = getattr(res, "basis", None)
        if isinstance(basis_raw, int) and not isinstance(basis_raw, bool):
            basis = basis_raw
        else:
            session_fn = getattr(store, "session", None)
            if not callable(session_fn):
                return None
            info = session_fn(self.session)
            basis = int(info["basis"])
        head_row = db.execute("SELECT MAX(id) FROM publications").fetchone()
        if head_row is None or head_row[0] is None:
            return None
        trunk_head = int(head_row[0])
        if basis >= trunk_head:
            return None
        return (
            f"note: --at-base ran at session basis #{basis} "
            f"(behind trunk head #{trunk_head}; use --at {trunk_head} or pf sync first)"
        )

    def _load_prior_notified_drifts(self, attempt_id: str | None) -> dict[tuple[str, str], set[str]]:
        loader = getattr(self.store, "load_notified_stale_drifts", None)
        prior: dict[tuple[str, str], set[str]] = {}
        if callable(loader):
            with contextlib.suppress(Exception):
                prior = loader(
                    self.session,
                    managed_delivery=self.managed_delivery,
                    attempt_id=attempt_id,
                )
        if self._pending_notices:
            for group in list(self._pending_notices):
                if group.get("session") != self.session or group.get("channel") != "stale_notice":
                    continue
                for tgt in group.get("targets") or ():
                    tk = str(tgt.get("target_key") or "")
                    basis = str(tgt.get("basis_act_id") or "")
                    if tk and basis:
                        prior.setdefault((tk, basis), set()).update(
                            str(d) for d in (tgt.get("drifts") or ()) if d
                        )
        return prior

    def _record_stale_notice(
        self,
        cmd: str,
        *,
        attempt_id: str | None,
        stale_artifacts_count: int,
        stale_tests_count: int,
        target_specs: Sequence[tuple[str, str, str, Sequence[str]]] = (),
        channel: str = "explicit_query",
        delivery_state: str = str(NoticeDeliveryState.GENERATED),
        suppressed_count: int | None = None,
        ignored_count: int | None = None,
        event_id: str | None = None,
    ) -> str | None:
        if (
            stale_artifacts_count <= 0
            and stale_tests_count <= 0
            and delivery_state not in (
                str(NoticeDeliveryState.SUPPRESSED_DEDUP),
                str(NoticeDeliveryState.IGNORED_NOT_ELIGIBLE),
            )
        ):
            return None
        recorder = getattr(self.store, "record_stale_notice_event", None)
        if not callable(recorder):
            return None
        target_fp = compute_stale_target_fingerprint(target_specs) if target_specs else None
        eff_event_id = event_id
        if not eff_event_id and target_fp:
            if delivery_state in (
                str(NoticeDeliveryState.SUPPRESSED_DEDUP),
                str(NoticeDeliveryState.IGNORED_NOT_ELIGIBLE),
            ):
                eff_event_id = f"sne_{delivery_state[:4]}_{uuid.uuid4().hex[:12]}"
            else:
                eff_event_id = stable_stale_notice_event_id(
                    self.session,
                    channel,
                    target_fp,
                    cmd=cmd,
                    attempt_id=attempt_id,
                )
        persisted_eid: str | None = None
        with contextlib.suppress(Exception):
            persisted_eid = recorder(
                self.session,
                cmd,
                attempt_id,
                int(stale_artifacts_count),
                int(stale_tests_count),
                event_id=eff_event_id,
                delivery_state=delivery_state,
                target_fingerprint=target_fp,
                channel=channel,
                suppressed_count=suppressed_count,
                ignored_count=ignored_count,
            )
        if (
            persisted_eid
            and target_specs
            and delivery_state not in (
                str(NoticeDeliveryState.SUPPRESSED_DEDUP),
                str(NoticeDeliveryState.IGNORED_NOT_ELIGIBLE),
            )
        ):
            rec_targets = getattr(self.store, "record_stale_notice_targets", None)
            if callable(rec_targets):
                with contextlib.suppress(Exception):
                    rec_targets(
                        self.session,
                        persisted_eid,
                        target_specs,
                        delivery_state=delivery_state,
                        attempt_id=attempt_id,
                    )
        return persisted_eid

    def dispatch(
        self,
        argv: Sequence[str],
        *,
        cwd: str = ".",
        stdin_bytes: bytes | None = None,
        cancel_event: threading.Event | None = None,
        attempt_id: str | None = None,
        request_id: str | None = None,
    ) -> RpcResponseFrame:
        tokens = [str(t) for t in argv]
        if len(tokens) == 1 and tokens[0] in ("-v", "-V", "--version"):
            return RpcResponseFrame(exit_code=0, stdout=f"{PF_CLI_VERSION}\n")

        json_mode = False
        toon_mode = False
        cwd_override: str | None = None

        i = 0
        while i < len(tokens) and tokens[i].startswith("-"):
            tok = tokens[i]
            if tok == "--":
                i += 1
                break
            if tok in ("-h", "--help"):
                return RpcResponseFrame(exit_code=0, stdout=self._help())
            if tok in ("-v", "-V", "--version"):
                return RpcResponseFrame(exit_code=0, stdout=f"{PF_CLI_VERSION}\n")
            if tok == "--json":
                json_mode = True
                i += 1
            elif tok == "--toon":
                toon_mode = True
                i += 1
            elif tok == "--cwd":
                if i + 1 >= len(tokens):
                    return _usage_hint(
                        "--cwd requires a value",
                        self._global_hint,
                        json_mode=json_mode,
                        toon_mode=toon_mode,
                    )
                cwd_override = tokens[i + 1]
                i += 2
            elif tok.startswith("--cwd="):
                cwd_override = tok.split("=", 1)[1]
                i += 1
            else:
                eff_json = json_mode or _has_json_flag_before_dd(tokens[i + 1 :])
                eff_toon = (not eff_json) and (toon_mode or _has_toon_flag_before_dd(tokens[i + 1 :]))
                return _usage_hint(
                    f"unknown flag {tok!r}",
                    self._global_hint,
                    json_mode=eff_json,
                    toon_mode=eff_toon,
                )

        if json_mode and toon_mode:
            return _usage_hint(
                "cannot combine --json and --toon",
                self._global_hint,
                json_mode=True,
            )

        # AXI §8 Content-first: bare `pf` runs live `status`.
        if i >= len(tokens):
            subcmd = "status"
            rest: list[str] = []
        else:
            subcmd = tokens[i]
            rest = tokens[i + 1 :]

        if subcmd in {
            "status",
            "publish",
            "sync",
            "discard",
            "note",
            "log",
            "show",
            "diff",
            "cat",
            "impact",
            "check",
            "checkpoint",
            "checkpoints",
        }:
            json_mode |= _has_json_flag_before_dd(rest)
            toon_mode |= _has_toon_flag_before_dd(rest)
            if json_mode and toon_mode:
                if subcmd in self._sub_help:
                    return self._subcmd_usage(subcmd, "cannot combine --json and --toon", json_mode=True)
                return self._unknown_command_error(subcmd, json_mode=True)
        if subcmd == "help":
            return self._handle_help(rest, json_mode=json_mode, toon_mode=toon_mode)

        try:
            rel_cwd = (
                _relative_cwd(cwd_override)
                if cwd_override is not None
                else _cwd_relative_to_root(cwd, self.client_workspace_root)
            )
            if subcmd in {"cat", "diff", "log", "show"} and cwd_override is None:
                root = PurePosixPath(self.client_workspace_root)
                outside = bool(cwd) and os.fspath(cwd).startswith("/") and not PurePosixPath(posixpath.normpath(cwd)).is_relative_to(root)
                # Convert only complete absolute workspace paths, never a common string prefix.
                for index, token in enumerate(rest):
                    path = token.removeprefix("literal:")
                    if not path.startswith("/"):
                        continue
                    absolute = PurePosixPath(path)
                    if absolute.is_relative_to(root):
                        rest[index] = token[:-len(path)] + "/" + str(absolute.relative_to(root))
                    elif outside:
                        raise HistoryError("outside_workspace", "Path outside workspace", f"Use a path under {root}.")
                if outside:
                    rel_cwd = None
            if subcmd in ("checkpoint", "checkpoints"):
                return self._handle_checkpoint(subcmd, rest, json_mode, request_id, toon_mode=toon_mode)
            if subcmd == "status":
                return self._handle_status(rest, json_mode=json_mode, toon_mode=toon_mode, attempt_id=attempt_id)
            if subcmd == "publish":
                return self._handle_publish(
                    rest, rel_cwd=rel_cwd, json_mode=json_mode, toon_mode=toon_mode, attempt_id=attempt_id
                )
            if subcmd == "sync":
                return self._handle_sync(
                    rest, rel_cwd=rel_cwd, json_mode=json_mode, toon_mode=toon_mode, attempt_id=attempt_id
                )
            if subcmd == "discard":
                return self._handle_discard(rest, rel_cwd=rel_cwd, json_mode=json_mode, toon_mode=toon_mode)
            if subcmd == "note":
                return self._handle_note(rest, rel_cwd=rel_cwd, json_mode=json_mode, toon_mode=toon_mode)
            if subcmd == "log":
                return self._handle_log(rest, rel_cwd=rel_cwd, json_mode=json_mode, toon_mode=toon_mode)
            if subcmd == "show":
                return self._handle_show(
                    rest, rel_cwd=rel_cwd, json_mode=json_mode, toon_mode=toon_mode, attempt_id=attempt_id
                )
            if subcmd == "diff":
                return self._handle_history("diff", rest, rel_cwd=rel_cwd, json_mode=json_mode, toon_mode=toon_mode)
            if subcmd == "cat":
                frame = self._handle_history("cat", rest, rel_cwd=rel_cwd, json_mode=json_mode, toon_mode=toon_mode)
                if frame.exit_code and not (json_mode or toon_mode):
                    return RpcResponseFrame(exit_code=frame.exit_code, stderr=frame.stdout)
                return frame
            if subcmd == "impact":
                return self._handle_impact(
                    rest, rel_cwd=rel_cwd, json_mode=json_mode, toon_mode=toon_mode, attempt_id=attempt_id
                )
            if subcmd == "check":
                return self._handle_check(
                    rest, rel_cwd=rel_cwd, json_mode=json_mode, toon_mode=toon_mode, attempt_id=attempt_id
                )
            if subcmd == "run":
                return self._handle_run(
                    rest,
                    rel_cwd=rel_cwd,
                    json_mode=json_mode,
                    toon_mode=toon_mode,
                    stdin_bytes=stdin_bytes,
                    cancel_event=cancel_event,
                )
            eff_json = json_mode or _has_json_flag_before_dd(rest)
            eff_toon = (not eff_json) and (toon_mode or _has_toon_flag_before_dd(rest))
            return self._unknown_command_error(subcmd, json_mode=eff_json, toon_mode=eff_toon)
        except (ValueError, FileNotFoundError, OSError, sqlite3.Error) as exc:
            if isinstance(exc, sqlite3.Error) and subcmd not in ("checkpoint", "checkpoints", "cat", "diff", "run"):
                raise
            if isinstance(exc, sqlite3.Error) or (
                subcmd in ("checkpoint", "checkpoints") and not isinstance(exc, HistoryError)
            ):
                exc = checkpoint_error()
            code = exc.code if isinstance(exc, HistoryError) else "invalid_path"
            hint = exc.hint if isinstance(exc, HistoryError) else None
            eff_toon = toon_mode and not json_mode
            error = format_cli_error(str(exc), hint=hint, json_mode=json_mode, toon_mode=eff_toon)
            if subcmd in {"cat", "diff", "log", "show", "checkpoint", "checkpoints"}:
                if json_mode or eff_toon:
                    err_obj: dict[str, Any] = {"error": str(exc), "kind": "error", "error_code": code, "complete": False}
                    if hint:
                        err_obj["help"] = hint
                    error = _format_structured(err_obj, json_mode=json_mode, toon_mode=eff_toon)
                else:
                    error = f"code: {code}\n" + error
                    if subcmd == "cat":
                        return RpcResponseFrame(exit_code=1, stderr=error)
            return RpcResponseFrame(exit_code=1, stdout=error)

    def dispatch_request(
        self,
        req: RpcRequestFrame,
        *,
        cancel_event: threading.Event | None = None,
    ) -> RpcResponseFrame:
        return self.dispatch(
            req.argv,
            cwd=req.cwd,
            stdin_bytes=req.decode_stdin(),
            cancel_event=cancel_event,
            attempt_id=req.attempt_id,
            request_id=req.request_id,
        )

    # ------------------------------------------------------------------
    # Subcommand handlers
    # ------------------------------------------------------------------

    def _handle_help(self, rest: list[str], *, json_mode: bool, toon_mode: bool = False) -> RpcResponseFrame:
        pos: list[str] = []
        end_opts = False
        for idx, tok in enumerate(rest):
            if not end_opts and tok == "--":
                end_opts = True
                continue
            if not end_opts and tok.startswith("-"):
                if tok in ("-h", "--help"):
                    return RpcResponseFrame(exit_code=0, stdout=self._help())
                if tok == "--json":
                    json_mode = True
                    continue
                if tok == "--toon":
                    toon_mode = True
                    continue
                eff_json = json_mode or _has_json_flag_before_dd(rest[idx + 1 :])
                eff_toon = (not eff_json) and (toon_mode or _has_toon_flag_before_dd(rest[idx + 1 :]))
                return _usage_hint(
                    f"unknown flag {tok!r} for `help`",
                    "usage: pf help [<command>] (run 'pf --help' for all commands)",
                    json_mode=eff_json,
                    toon_mode=eff_toon,
                )
            pos.append(tok)

        if not pos:
            return RpcResponseFrame(exit_code=0, stdout=self._help())
        if len(pos) > 1:
            return _usage_hint(
                "help accepts at most one <command> argument",
                f"usage: pf help [<command>]; {self._unknown_hint}",
                json_mode=json_mode,
                toon_mode=toon_mode,
            )
        target = pos[0]
        if target == "help":
            return RpcResponseFrame(exit_code=0, stdout=self._help())
        if target in self._sub_help:
            return RpcResponseFrame(exit_code=0, stdout=self._help(target))
        return self._unknown_command_error(target, json_mode=json_mode, toon_mode=toon_mode)

    def _handle_status(
        self,
        rest: list[str],
        *,
        json_mode: bool,
        toon_mode: bool = False,
        attempt_id: str | None = None,
    ) -> RpcResponseFrame:
        show_all = False
        for tok in rest:
            if tok in ("-h", "--help"):
                return RpcResponseFrame(exit_code=0, stdout=self._sub_help["status"])
            if tok == "--json":
                json_mode = True
            elif tok == "--toon":
                toon_mode = True
            elif tok == "--all":
                show_all = True
            else:
                return _subcmd_usage(
                    "status", f"unknown argument {tok!r} for `status`", json_mode=json_mode, toon_mode=toon_mode
                )
        if json_mode and toon_mode:
            return _subcmd_usage("status", "cannot combine --json and --toon", json_mode=True)

        report = self.runner.status(
            attempt_id=attempt_id,
            include_silent_dead_ends=show_all,
            dead_ends_limit=None if show_all else 5,
        )
        shared_patterns, pending_shared_change = self._shared_policy_status()
        if shared_patterns and dataclasses.is_dataclass(report) and getattr(report, "drafts", None):
            trunk_policy = self.store.resolve_policy(None)
            filtered_drafts = tuple(
                d
                for d in report.drafts
                if not trunk_policy.is_shared(
                    str(d.path),
                    mode=(int(d.mode) if int(d.mode) else (stat.S_IFREG | 0o644)),
                )
            )
            if len(filtered_drafts) != len(report.drafts):
                report = dataclasses.replace(report, drafts=filtered_drafts)
        tier_a_stale, _ = _split_stale_artifacts_by_tier(report.staleness.stale_artifacts)
        tier_a_tests, _ = _split_stale_tests_by_tier(report.staleness.stale_tests)
        structured = json_mode or toon_mode
        rendered_art = (
            tier_a_stale
            if (show_all or structured)
            else tier_a_stale[:DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT]
        )
        rendered_tests = (
            tier_a_tests
            if (show_all or structured)
            else tier_a_tests[:DEFAULT_STATUS_STALE_TESTS_LIMIT]
        )
        status_target_specs = [
            *(stale_artifact_target_spec(a) for a in rendered_art),
            *(stale_test_target_spec(t) for t in rendered_tests),
        ]
        self._record_stale_notice(
            "status",
            attempt_id=attempt_id,
            stale_artifacts_count=len(tier_a_stale),
            stale_tests_count=len(tier_a_tests),
            target_specs=status_target_specs,
            channel="explicit_query",
        )
        policy_warning = self._policy_warning()
        if structured:
            payload = report.to_dict()
            payload["shared_patterns"] = list(shared_patterns)
            payload["pending_shared_change"] = bool(pending_shared_change)
            if policy_warning is not None:
                payload["policy_warning"] = policy_warning
            return RpcResponseFrame(
                exit_code=0,
                stdout=_format_structured(payload, json_mode=json_mode, toon_mode=toon_mode),
            )
        out = format_status_text(
            report,
            show_all=show_all,
            shared_patterns=shared_patterns,
            pending_shared_change=pending_shared_change,
        )
        if policy_warning is not None:
            out = _with_policy_warning_line(out, policy_warning)
        return RpcResponseFrame(exit_code=0, stdout=out)

    def _handle_publish(
        self,
        rest: list[str],
        *,
        rel_cwd: str,
        json_mode: bool,
        toon_mode: bool = False,
        attempt_id: str | None = None,
    ) -> RpcResponseFrame:
        reason: str | None = None
        paths: list[str] = []
        notes: dict[str, str] = {}
        resolved: list[str] = []
        ours = False
        end_opts = False

        i = 0
        while i < len(rest):
            tok = rest[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-"):
                flag = tok.split("=", 1)[0]
                if flag in ("-h", "--help"):
                    return RpcResponseFrame(exit_code=0, stdout=self._sub_help["publish"])
                if flag == "--json":
                    json_mode = True
                    i += 1
                elif flag == "--toon":
                    toon_mode = True
                    i += 1
                elif flag == "--ours":
                    ours = True
                    i += 1
                elif flag in ("-m", "--message"):
                    val, i, err = _consume_value(rest, i, flag, "publish", json_mode=json_mode, toon_mode=toon_mode)
                    if err is not None:
                        return err
                    reason = val
                elif flag == "--resolve":
                    val, i, err = _consume_value(rest, i, flag, "publish", json_mode=json_mode, toon_mode=toon_mode)
                    if err is not None:
                        return err
                    assert val is not None
                    resolved.append(val)
                elif flag == "--note":
                    if "=" in tok or i + 2 >= len(rest):
                        return _subcmd_usage(
                            "publish",
                            "--note requires two arguments: PATH TEXT",
                            json_mode=json_mode,
                            toon_mode=toon_mode,
                        )
                    notes[rest[i + 1]] = rest[i + 2]
                    i += 3
                else:
                    return _subcmd_usage(
                        "publish", f"unknown flag {flag!r} for `publish`", json_mode=json_mode, toon_mode=toon_mode
                    )
            else:
                paths.append(tok)
                i += 1

        if json_mode and toon_mode:
            return _subcmd_usage("publish", "cannot combine --json and --toon", json_mode=True)

        if reason is None or not reason.strip():
            return _subcmd_usage(
                "publish", "-m/--message is required for `publish`", json_mode=json_mode, toon_mode=toon_mode
            )

        scope_paths = _normalize_workspace_scope_paths(
            paths, rel_cwd=rel_cwd, workspace_root=self.client_workspace_root
        )
        res = publish(
            self.store,
            self.session,
            reason,
            scope_paths,
            notes=notes,
            ours=ours,
            resolved=resolved,
            cwd=rel_cwd,
            boundary=self.boundary,
            on_policy_published=(
                self._on_policy_published
                or getattr(self.runner, "on_policy_published", None)
            ),
        )
        stale_artifacts: tuple[Any, ...] = ()
        stale_tests: tuple[Any, ...] = ()
        new_stale_artifacts: list[Any] = []
        new_stale_tests: list[Any] = []
        suppressed_art_count = 0
        suppressed_test_count = 0
        notice_event_id: str | None = None
        notice_delivery_state = "none"
        text_stale_artifacts: Sequence[Any] = ()
        text_stale_tests: Sequence[Any] = ()
        if res.state == "published":
            try:
                staleness_report = StalenessEngine(self.store, self.session).analyze(
                    active_trace=self.runner.resolve_active_trace(attempt_id),
                    attempt_id=attempt_id,
                )
                stale_artifacts = staleness_report.stale_artifacts
                stale_tests = staleness_report.stale_tests
            except Exception:
                stale_artifacts = ()
                stale_tests = ()
            if stale_artifacts or stale_tests:
                tier_a_stale, tier_b_stale = _split_stale_artifacts_by_tier(stale_artifacts)
                tier_a_tests, tier_b_tests = _split_stale_tests_by_tier(stale_tests)
                prior_drifts = self._load_prior_notified_drifts(attempt_id)
                new_stale_artifacts, new_art_specs, suppressed_art_count = _filter_new_stale_items(
                    tier_a_stale, prior_drifts, is_test=False
                )
                new_stale_tests, new_test_specs, suppressed_test_count = _filter_new_stale_items(
                    tier_a_tests, prior_drifts, is_test=True
                )
                total_suppressed = suppressed_art_count + suppressed_test_count
                total_ignored = len(tier_b_stale) + len(tier_b_tests)
                if new_stale_artifacts or new_stale_tests:
                    notice_delivery_state = str(NoticeDeliveryState.GENERATED)
                    notice_event_id = self._record_stale_notice(
                        "publish",
                        attempt_id=attempt_id,
                        stale_artifacts_count=len(new_stale_artifacts),
                        stale_tests_count=len(new_stale_tests),
                        target_specs=[*new_art_specs, *new_test_specs],
                        channel="auto_mutation",
                        delivery_state=notice_delivery_state,
                        suppressed_count=total_suppressed or None,
                        ignored_count=total_ignored or None,
                    )
                    text_stale_artifacts = [*new_stale_artifacts, *tier_b_stale] if new_stale_artifacts else ()
                    text_stale_tests = [*new_stale_tests, *tier_b_tests] if new_stale_tests else ()
                elif total_suppressed > 0:
                    notice_delivery_state = str(NoticeDeliveryState.SUPPRESSED_DEDUP)
                    all_specs = [
                        *(stale_artifact_target_spec(a) for a in tier_a_stale),
                        *(stale_test_target_spec(t) for t in tier_a_tests),
                    ]
                    notice_event_id = self._record_stale_notice(
                        "publish",
                        attempt_id=attempt_id,
                        stale_artifacts_count=0,
                        stale_tests_count=0,
                        target_specs=all_specs,
                        channel="auto_mutation",
                        delivery_state=notice_delivery_state,
                        suppressed_count=total_suppressed,
                        ignored_count=total_ignored or None,
                    )
                elif total_ignored > 0:
                    notice_delivery_state = str(NoticeDeliveryState.IGNORED_NOT_ELIGIBLE)
                    notice_event_id = self._record_stale_notice(
                        "publish",
                        attempt_id=attempt_id,
                        stale_artifacts_count=0,
                        stale_tests_count=0,
                        channel="auto_mutation",
                        delivery_state=notice_delivery_state,
                        ignored_count=total_ignored,
                    )
        exit_code = 1 if res.state == "conflict" else 0
        if json_mode or toon_mode:
            payload = res.to_dict()
            payload["local"] = self._mutation_state()
            if res.state == "published":
                payload["stale_artifacts"] = [a.to_dict() for a in stale_artifacts]
                payload["stale_tests"] = [t.to_dict() for t in stale_tests]
                payload["new_stale_artifacts"] = [a.to_dict() for a in new_stale_artifacts]
                payload["new_stale_tests"] = [t.to_dict() for t in new_stale_tests]
                payload["suppressed_stale_artifact_count"] = suppressed_art_count
                payload["suppressed_stale_test_count"] = suppressed_test_count
                payload["notice_event_id"] = notice_event_id
                payload["notice_delivery_state"] = notice_delivery_state
            return RpcResponseFrame(
                exit_code=exit_code,
                stdout=_format_structured(payload, json_mode=json_mode, toon_mode=toon_mode),
            )
        return RpcResponseFrame(
            exit_code=exit_code,
            stdout=self._mutation_text(
                format_publish_text(res, stale_artifacts=text_stale_artifacts, stale_tests=text_stale_tests)
            ),
        )

    def _handle_sync(
        self,
        rest: list[str],
        *,
        rel_cwd: str,
        json_mode: bool,
        toon_mode: bool = False,
        attempt_id: str | None = None,
    ) -> RpcResponseFrame:
        resolved: list[str] = []
        paths: list[str] = []
        ours = False
        theirs = False
        end_opts = False
        i = 0
        while i < len(rest):
            tok = rest[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-"):
                flag = tok.split("=", 1)[0]
                if flag in ("-h", "--help"):
                    return RpcResponseFrame(exit_code=0, stdout=self._sub_help["sync"])
                if flag == "--json":
                    json_mode = True
                    i += 1
                elif flag == "--toon":
                    toon_mode = True
                    i += 1
                elif flag == "--ours":
                    ours = True
                    i += 1
                elif flag == "--theirs":
                    theirs = True
                    i += 1
                elif flag == "--resolve":
                    val, i, err = _consume_value(rest, i, flag, "sync", json_mode=json_mode, toon_mode=toon_mode)
                    if err is not None:
                        return err
                    assert val is not None
                    resolved.append(val)
                else:
                    return _subcmd_usage(
                        "sync", f"unknown argument {tok!r} for `sync`", json_mode=json_mode, toon_mode=toon_mode
                    )
            else:
                paths.append(tok)
                i += 1

        if json_mode and toon_mode:
            return _subcmd_usage("sync", "cannot combine --json and --toon", json_mode=True)
        if ours and theirs:
            return _subcmd_usage(
                "sync", "cannot combine --ours and --theirs for `sync`", json_mode=json_mode, toon_mode=toon_mode
            )
        if paths and not (ours or theirs):
            return _subcmd_usage(
                "sync",
                f"positional path argument(s) for `sync` require --ours or --theirs (got {paths[0]!r})",
                json_mode=json_mode,
                toon_mode=toon_mode,
            )

        scope_paths = _normalize_workspace_scope_paths(
            paths, rel_cwd=rel_cwd, workspace_root=self.client_workspace_root
        )
        res = sync(
            self.store,
            self.session,
            ours=ours,
            theirs=theirs,
            paths=scope_paths,
            resolved=resolved,
            cwd=rel_cwd,
            boundary=self.boundary,
        )
        stale_artifacts: tuple[Any, ...] = ()
        stale_tests: tuple[Any, ...] = ()
        new_stale_artifacts: list[Any] = []
        new_stale_tests: list[Any] = []
        suppressed_art_count = 0
        suppressed_test_count = 0
        notice_event_id: str | None = None
        notice_delivery_state = "none"
        text_stale_artifacts: Sequence[Any] = ()
        text_stale_tests: Sequence[Any] = ()
        if res.state == "synced" and (res.pulled or res.merged):
            try:
                staleness_report = StalenessEngine(self.store, self.session).analyze(
                    active_trace=self.runner.resolve_active_trace(attempt_id),
                    attempt_id=attempt_id,
                )
                stale_artifacts = staleness_report.stale_artifacts
                stale_tests = staleness_report.stale_tests
            except Exception:
                stale_artifacts = ()
                stale_tests = ()
            if stale_artifacts or stale_tests:
                tier_a_stale, tier_b_stale = _split_stale_artifacts_by_tier(stale_artifacts)
                tier_a_tests, tier_b_tests = _split_stale_tests_by_tier(stale_tests)
                prior_drifts = self._load_prior_notified_drifts(attempt_id)
                new_stale_artifacts, new_art_specs, suppressed_art_count = _filter_new_stale_items(
                    tier_a_stale, prior_drifts, is_test=False
                )
                new_stale_tests, new_test_specs, suppressed_test_count = _filter_new_stale_items(
                    tier_a_tests, prior_drifts, is_test=True
                )
                total_suppressed = suppressed_art_count + suppressed_test_count
                total_ignored = len(tier_b_stale) + len(tier_b_tests)
                if new_stale_artifacts or new_stale_tests:
                    notice_delivery_state = str(NoticeDeliveryState.GENERATED)
                    notice_event_id = self._record_stale_notice(
                        "sync",
                        attempt_id=attempt_id,
                        stale_artifacts_count=len(new_stale_artifacts),
                        stale_tests_count=len(new_stale_tests),
                        target_specs=[*new_art_specs, *new_test_specs],
                        channel="auto_mutation",
                        delivery_state=notice_delivery_state,
                        suppressed_count=total_suppressed or None,
                        ignored_count=total_ignored or None,
                    )
                    text_stale_artifacts = [*new_stale_artifacts, *tier_b_stale] if new_stale_artifacts else ()
                    text_stale_tests = [*new_stale_tests, *tier_b_tests] if new_stale_tests else ()
                elif total_suppressed > 0:
                    notice_delivery_state = str(NoticeDeliveryState.SUPPRESSED_DEDUP)
                    all_specs = [
                        *(stale_artifact_target_spec(a) for a in tier_a_stale),
                        *(stale_test_target_spec(t) for t in tier_a_tests),
                    ]
                    notice_event_id = self._record_stale_notice(
                        "sync",
                        attempt_id=attempt_id,
                        stale_artifacts_count=0,
                        stale_tests_count=0,
                        target_specs=all_specs,
                        channel="auto_mutation",
                        delivery_state=notice_delivery_state,
                        suppressed_count=total_suppressed,
                        ignored_count=total_ignored or None,
                    )
                elif total_ignored > 0:
                    notice_delivery_state = str(NoticeDeliveryState.IGNORED_NOT_ELIGIBLE)
                    notice_event_id = self._record_stale_notice(
                        "sync",
                        attempt_id=attempt_id,
                        stale_artifacts_count=0,
                        stale_tests_count=0,
                        channel="auto_mutation",
                        delivery_state=notice_delivery_state,
                        ignored_count=total_ignored,
                    )
        exit_code = 1 if res.state == "conflict" else 0
        if json_mode or toon_mode:
            payload = res.to_dict()
            payload["local"] = self._mutation_state()
            if res.state == "synced":
                payload["stale_artifacts"] = [a.to_dict() for a in stale_artifacts]
                payload["stale_tests"] = [t.to_dict() for t in stale_tests]
                payload["new_stale_artifacts"] = [a.to_dict() for a in new_stale_artifacts]
                payload["new_stale_tests"] = [t.to_dict() for t in new_stale_tests]
                payload["suppressed_stale_artifact_count"] = suppressed_art_count
                payload["suppressed_stale_test_count"] = suppressed_test_count
                payload["notice_event_id"] = notice_event_id
                payload["notice_delivery_state"] = notice_delivery_state
            return RpcResponseFrame(
                exit_code=exit_code,
                stdout=_format_structured(payload, json_mode=json_mode, toon_mode=toon_mode),
            )
        return RpcResponseFrame(
            exit_code=exit_code,
            stdout=self._mutation_text(
                format_sync_text(res, stale_artifacts=text_stale_artifacts, stale_tests=text_stale_tests)
            ),
        )

    def _handle_discard(
        self, rest: list[str], *, rel_cwd: str, json_mode: bool, toon_mode: bool = False
    ) -> RpcResponseFrame:
        note = ""
        paths: list[str] = []
        end_opts = False
        i = 0
        while i < len(rest):
            tok = rest[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-"):
                flag = tok.split("=", 1)[0]
                if flag in ("-h", "--help"):
                    return RpcResponseFrame(exit_code=0, stdout=self._sub_help["discard"])
                if flag == "--json":
                    json_mode = True
                    i += 1
                elif flag == "--toon":
                    toon_mode = True
                    i += 1
                elif flag in ("-m", "--message"):
                    val, i, err = _consume_value(rest, i, flag, "discard", json_mode=json_mode, toon_mode=toon_mode)
                    if err is not None:
                        return err
                    assert val is not None
                    note = val
                else:
                    return _subcmd_usage(
                        "discard", f"unknown flag {flag!r} for `discard`", json_mode=json_mode, toon_mode=toon_mode
                    )
            else:
                paths.append(tok)
                i += 1

        if json_mode and toon_mode:
            return _subcmd_usage("discard", "cannot combine --json and --toon", json_mode=True)

        scope_paths = _normalize_workspace_scope_paths(
            paths, rel_cwd=rel_cwd, workspace_root=self.client_workspace_root
        )
        res = discard(
            self.store,
            self.session,
            scope_paths,
            note=note,
            cwd=rel_cwd,
            boundary=self.boundary,
        )
        if json_mode or toon_mode:
            payload = {**res.to_dict(), "local": self._mutation_state()}
            return RpcResponseFrame(
                exit_code=0, stdout=_format_structured(payload, json_mode=json_mode, toon_mode=toon_mode)
            )
        return RpcResponseFrame(exit_code=0, stdout=self._mutation_text(format_discard_text(res)))

    def _handle_note(
        self, rest: list[str], *, rel_cwd: str, json_mode: bool, toon_mode: bool = False
    ) -> RpcResponseFrame:
        msg_flag: str | None = None
        pos: list[str] = []
        end_opts = False
        i = 0
        while i < len(rest):
            tok = rest[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-"):
                flag = tok.split("=", 1)[0]
                if flag in ("-h", "--help"):
                    return RpcResponseFrame(exit_code=0, stdout=self._sub_help["note"])
                if flag == "--json":
                    json_mode = True
                    i += 1
                elif flag == "--toon":
                    toon_mode = True
                    i += 1
                elif flag in ("-m", "--message"):
                    val, i, err = _consume_value(rest, i, flag, "note", json_mode=json_mode, toon_mode=toon_mode)
                    if err is not None:
                        return err
                    msg_flag = val
                else:
                    return _subcmd_usage(
                        "note", f"unknown flag {flag!r} for `note`", json_mode=json_mode, toon_mode=toon_mode
                    )
            else:
                pos.append(tok)
                i += 1

        if json_mode and toon_mode:
            return _subcmd_usage("note", "cannot combine --json and --toon", json_mode=True)

        if msg_flag is not None:
            if len(pos) != 1:
                return _subcmd_usage(
                    "note",
                    "note with -m requires exactly one <path> argument",
                    json_mode=json_mode,
                    toon_mode=toon_mode,
                )
            ref, message = pos[0], msg_flag
        else:
            if len(pos) != 2:
                return _subcmd_usage(
                    "note",
                    'note requires <path> "<note>" (or <path> -m "<note>")',
                    json_mode=json_mode,
                    toon_mode=toon_mode,
                )
            ref, message = pos[0], pos[1]

        res = self._queries().note(ref, message, cwd=rel_cwd)
        if json_mode or toon_mode:
            return RpcResponseFrame(
                exit_code=0, stdout=_format_structured(res, json_mode=json_mode, toon_mode=toon_mode)
            )
        return RpcResponseFrame(exit_code=0, stdout=format_note_text(res))

    def _handle_log(
        self, rest: list[str], *, rel_cwd: str, json_mode: bool, toon_mode: bool = False
    ) -> RpcResponseFrame:
        dead_ends = False
        show_all = False
        limit: int | None = None
        pos: list[str] = []
        end_opts = False
        i = 0
        while i < len(rest):
            tok = rest[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-"):
                flag = tok.split("=", 1)[0]
                if flag in ("-h", "--help"):
                    return RpcResponseFrame(exit_code=0, stdout=self._sub_help["log"])
                if flag == "--json":
                    json_mode = True
                    i += 1
                elif flag == "--toon":
                    toon_mode = True
                    i += 1
                elif flag == "--dead-ends":
                    dead_ends = True
                    i += 1
                elif flag == "--all":
                    show_all = True
                    i += 1
                elif flag == "--limit":
                    val, i, err = _consume_value(rest, i, flag, "log", json_mode=json_mode, toon_mode=toon_mode)
                    if err is not None:
                        return err
                    assert val is not None
                    try:
                        limit = int(val)
                        if limit <= 0:
                            raise ValueError
                    except ValueError:
                        return _subcmd_usage(
                            "log",
                            f"--limit must be a positive integer (got {val!r})",
                            json_mode=json_mode,
                            toon_mode=toon_mode,
                        )
                else:
                    return _subcmd_usage(
                        "log", f"unknown flag {flag!r} for `log`", json_mode=json_mode, toon_mode=toon_mode
                    )
            else:
                pos.append(tok)
                i += 1

        if json_mode and toon_mode:
            return _subcmd_usage("log", "cannot combine --json and --toon", json_mode=True)

        if len(pos) > 1:
            return _subcmd_usage(
                "log", "log accepts at most one <path>[@vN] argument", json_mode=json_mode, toon_mode=toon_mode
            )

        if not pos or _resolves_to_workspace_root(
            pos[0], rel_cwd=rel_cwd, workspace_root=self.client_workspace_root
        ):
            trunk_res = self._queries().trunk_log(
                dead_ends=dead_ends,
                show_all=show_all,
                limit=TRUNK_LOG_DEFAULT_LIMIT if limit is None else limit,
            )
            if json_mode or toon_mode:
                return RpcResponseFrame(
                    exit_code=0,
                    stdout=_format_structured(trunk_res.to_dict(), json_mode=json_mode, toon_mode=toon_mode),
                )
            return RpcResponseFrame(exit_code=0, stdout=format_trunk_log_text(trunk_res))

        res = self._queries().log(
            pos[0],
            dead_ends=dead_ends,
            show_all=show_all,
            limit=LOG_DEFAULT_LIMIT if limit is None else limit,
            cwd=rel_cwd,
        )
        if json_mode or toon_mode:
            return RpcResponseFrame(
                exit_code=0, stdout=_format_structured(res.to_dict(), json_mode=json_mode, toon_mode=toon_mode)
            )
        return RpcResponseFrame(exit_code=0, stdout=format_log_text(res))

    def _handle_show(
        self,
        rest: list[str],
        *,
        rel_cwd: str,
        json_mode: bool,
        toon_mode: bool = False,
        attempt_id: str | None = None,
    ) -> RpcResponseFrame:
        pos: list[str] = []
        end_opts = False
        for tok in rest:
            if not end_opts and tok == "--":
                end_opts = True
                continue
            if not end_opts and tok.startswith("-"):
                if tok in ("-h", "--help"):
                    return RpcResponseFrame(exit_code=0, stdout=self._sub_help["show"])
                if tok == "--json":
                    json_mode = True
                    continue
                if tok == "--toon":
                    toon_mode = True
                    continue
                return _subcmd_usage(
                    "show", f"unknown flag {tok!r} for `show`", json_mode=json_mode, toon_mode=toon_mode
                )
            pos.append(tok)

        if json_mode and toon_mode:
            return _subcmd_usage("show", "cannot combine --json and --toon", json_mode=True)

        if len(pos) != 1:
            return _subcmd_usage(
                "show",
                "show requires exactly one handle (<dN>, <aN>, or <path>[@vN])",
                json_mode=json_mode,
                toon_mode=toon_mode,
            )

        active_trace = (
            self.runner.resolve_active_trace(attempt_id)
            if attempt_id and hasattr(self.runner, "resolve_active_trace")
            else None
        )
        kind, payload = self._queries().show(
            pos[0],
            cwd=rel_cwd,
            active_trace=active_trace,
            attempt_id=attempt_id,
        )
        if json_mode or toon_mode:
            data = payload.to_dict() if hasattr(payload, "to_dict") else payload
            return RpcResponseFrame(
                exit_code=0,
                stdout=_format_structured({"kind": kind, **data}, json_mode=json_mode, toon_mode=toon_mode),
            )
        if kind == "pending":
            return RpcResponseFrame(exit_code=0, stdout=to_toon(payload))
        if kind == "dead_end":
            return RpcResponseFrame(exit_code=0, stdout=format_show_dead_end_text(payload))
        if kind == "activity":
            return RpcResponseFrame(exit_code=0, stdout=format_show_activity_text(payload))
        return RpcResponseFrame(exit_code=0, stdout=format_show_version_text(payload))

    def _handle_checkpoint(
        self,
        cmd: str,
        rest: list[str],
        json_mode: bool,
        request_id: str | None,
        *,
        toon_mode: bool = False,
    ) -> RpcResponseFrame:
        manual = cmd == "checkpoint"
        if not (self.features.manual or (not manual and self.features.read)):
            return self._unknown_command_error(cmd, json_mode=json_mode, toon_mode=toon_mode)
        options = {}
        args = iter(rest)
        allowed = {"-m"} if manual else {"--event", "--limit", "--cursor", "--fields"}
        for token in args:
            if token == "--json":
                continue
            if token == "--toon":
                continue
            if token in ("-h", "--help"):
                return RpcResponseFrame(exit_code=0, stdout=self._help(cmd))
            key, sep, value = token.partition("=")
            value = value if sep else next(args, "")
            if key not in allowed or key in options or not value or len(value.encode()) > 1024:
                return self._subcmd_usage(cmd, f"invalid option {key!r}", json_mode=json_mode, toon_mode=toon_mode)
            options[key] = value
        q = self._trees()
        if manual:
            data = q.save(request_id or uuid.uuid4().hex, options.get("-m"))
        else:
            event = options.get("--event")
            fields = options["--fields"].split(",") if "--fields" in options else DEFAULT_FIELDS
            limit, cursor = options.get("--limit", "10"), options.get("--cursor", "0")
            if (
                event not in (None, "manual", "delivery")
                or not set(fields) <= set(FIELDS)
                or not all(v.isascii() and v.isdigit() and len(v) <= 18 for v in (limit, cursor))
                or not 1 <= int(limit) <= 100
            ):
                return _usage_hint(
                    "invalid list options", "pf checkpoints --help", json_mode=json_mode, toon_mode=toon_mode
                )
            data = q.listing(event, int(limit), int(cursor), fields)
        return RpcResponseFrame(
            exit_code=0, stdout=json.dumps(data, ensure_ascii=False) + "\n" if json_mode else to_toon(data)
        )

    def _handle_history(
        self, cmd: str, rest: list[str], *, rel_cwd: str, json_mode: bool, toon_mode: bool = False
    ) -> RpcResponseFrame:
        pos: list[str] = []
        flags: set[str] = set()
        pubs: dict[str, int | str] = {}
        seen_json = False
        seen_toon = False
        args = iter(rest)
        for tok in args:
            if tok == "--":
                pos.extend(args)
                break
            if tok in ("-h", "--help"):
                return RpcResponseFrame(exit_code=0, stdout=self._help(cmd))
            if tok == "--json":
                if seen_json:
                    return self._subcmd_usage(cmd, "duplicate --json", json_mode=json_mode, toon_mode=toon_mode)
                seen_json = True
                continue
            if tok == "--toon":
                if seen_toon:
                    return self._subcmd_usage(cmd, "duplicate --toon", json_mode=json_mode, toon_mode=toon_mode)
                seen_toon = True
                continue
            key, sep, value = tok.partition("=")
            if key in ({"--at"} if cmd == "cat" else {"--from", "--to"}):
                raw = value if sep else next(args, "")
                try:
                    ref = parse_ref(raw, current=key == "--to")
                    if key in pubs or (isinstance(ref, str) and not (self.features.read or self.features.manual)):
                        raise ValueError
                except ValueError:
                    expected = "one positive publication number"
                    if self.features.read or self.features.manual:
                        expected += " or checkpoint reference"
                    return self._subcmd_usage(
                        cmd, f"{key} requires {expected}", json_mode=json_mode, toon_mode=toon_mode
                    )
                pubs[key] = ref
            elif cmd == "diff" and tok in ("--stat", "--name-only"):
                if flags:
                    return self._subcmd_usage(
                        cmd, "choose one of --stat or --name-only", json_mode=json_mode, toon_mode=toon_mode
                    )
                flags.add(tok)
            elif tok.startswith("-"):
                return self._subcmd_usage(
                    cmd, f"unknown flag {tok!r} for `{cmd}`", json_mode=json_mode, toon_mode=toon_mode
                )
            else:
                pos.append(tok)

        structured = json_mode or toon_mode
        q = self._queries()
        if cmd == "cat":
            if len(pos) != 1:
                return self._subcmd_usage(
                    "cat",
                    "cat requires exactly one <path>[@vN] argument",
                    json_mode=json_mode,
                    toon_mode=toon_mode,
                )
            at = pubs.get("--at")
            if isinstance(at, str):
                if "@" in pos[0] and parse_file_ref(pos[0], cwd=rel_cwd)[1] is not None:
                    return self._subcmd_usage(
                        cmd, "Cannot combine file version and tree", json_mode=json_mode, toon_mode=toon_mode
                    )
                handle, data = self._trees().cat(at, pos[0], rel_cwd)
                state = "readable" if data else "empty"
            else:
                handle, content = q.read_file(pos[0], cwd=rel_cwd, at=at)
                data = content.require_bytes(handle)
                state = content.state
            raw = RpcResponseFrame.from_raw_bytes(exit_code=0, stdout=data)
            if not structured:
                return raw
            result = dict(
                ref=pos[0],
                handle=handle,
                state=state,
                complete=True,
                publication=at if isinstance(at, int) else None,
                size=len(data),
                pending=at is None and handle == parse_file_ref(pos[0], cwd=rel_cwd)[0],
            )
            if raw.stdout_b64 is None:
                result["content"] = raw.stdout
            else:
                result["content_b64"] = raw.stdout_b64
            return RpcResponseFrame(
                exit_code=0, stdout=_format_structured(result, json_mode=json_mode, toon_mode=toon_mode)
            )

        stat_only = bool(flags)
        names = "--name-only" in flags
        if pubs:
            if len(pubs) != 2:
                return self._subcmd_usage(
                    "diff",
                    "Use both --from REF and --to REF|current"
                    if (self.features.read or self.features.manual)
                    else "Use both --from PUB and --to PUB",
                    json_mode=json_mode,
                    toon_mode=toon_mode,
                )
            if any(isinstance(ref, str) for ref in pubs.values()):
                result = self._trees().diff(pubs["--from"], pubs["--to"], pos, rel_cwd, stat_only)
                if names:
                    result["paths"] = [item["path"] for item in result["items"]]
                rendered = (
                    _format_structured(result, json_mode=json_mode, toon_mode=toon_mode)
                    if structured
                    else render_diff(result, names)
                )
                scope_notice = render_diff_scope(result) if names and not structured else ""
                return RpcResponseFrame(exit_code=0, stdout=rendered, stderr=scope_notice)
            result = q.diff_publications(pubs["--from"], pubs["--to"], pos, cwd=rel_cwd, stat_only=stat_only)
            changes = [item for item in result["items"] if item["action"] != "unchanged"]
            if not result["complete"] and not structured:
                raise HistoryError("incomplete", "Unknown comparison input", "Use --json for per-path states.")
            rendered = (
                "\n".join(
                    f"{i['path']} ({i['action']}, {i.get('delta', 'unknown')})\n{i.get('diff', '')}".rstrip()
                    for i in changes
                )
                or "diff: 0 publication changes"
            )
            rendered += "\n"
        elif len(pos) == 2 and any(parse_file_ref(r, cwd=rel_cwd)[1] is not None for r in pos):
            result = q.diff_versions(*pos, stat_only=stat_only, cwd=rel_cwd)
            if names:
                return _subcmd_usage(
                    cmd, "--name-only requires drafts or publications", json_mode=json_mode, toon_mode=toon_mode
                )
            rendered = format_diff_versions_text(result, stat_only=stat_only)
        else:
            if any(parse_file_ref(r, cwd=rel_cwd)[1] is not None for r in pos if r not in (".", "/", "..", "./")):
                return _subcmd_usage(
                    cmd, "Compare exactly two file references", json_mode=json_mode, toon_mode=toon_mode
                )
            scope_paths = _normalize_workspace_scope_paths(
                [r.removeprefix("literal:") for r in pos], rel_cwd=rel_cwd, workspace_root=self.client_workspace_root
            )
            result = q.diff_drafts(scope_paths, stat_only=stat_only, cwd=rel_cwd)
            changes = result["changes"]
            rendered = format_diff_drafts_text(result, stat_only=stat_only)
        if names:
            paths = [item["path"] for item in changes]
            result["paths"] = paths
            rendered = "".join(path + "\n" for path in paths)
        if structured:
            rendered = _format_structured(result, json_mode=json_mode, toon_mode=toon_mode)
        return RpcResponseFrame(exit_code=0 if result.get("complete", True) else 1, stdout=rendered)

    def _handle_impact(
        self,
        rest: list[str],
        *,
        rel_cwd: str,
        json_mode: bool,
        toon_mode: bool = False,
        attempt_id: str | None = None,
    ) -> RpcResponseFrame:
        show_all = False
        paths: list[str] = []
        end_opts = False
        for tok in rest:
            if not end_opts and tok == "--":
                end_opts = True
                continue
            if not end_opts and tok in ("-h", "--help"):
                return RpcResponseFrame(exit_code=0, stdout=self._sub_help["impact"])
            if not end_opts and tok == "--json":
                json_mode = True
                continue
            if not end_opts and tok == "--toon":
                toon_mode = True
                continue
            if not end_opts and tok == "--all":
                show_all = True
                continue
            if not end_opts and tok.startswith("-"):
                return _subcmd_usage(
                    "impact", f"unknown flag {tok!r} for `impact`", json_mode=json_mode, toon_mode=toon_mode
                )
            paths.append(tok)

        if json_mode and toon_mode:
            return _subcmd_usage("impact", "cannot combine --json and --toon", json_mode=True)

        scope_paths = _normalize_workspace_scope_paths(
            paths, rel_cwd=rel_cwd, workspace_root=self.client_workspace_root
        )
        report = self.runner.impact(scope_paths, cwd=rel_cwd, attempt_id=attempt_id)
        impact_specs = [
            *(stale_artifact_target_spec(a) for a in report.stale_artifacts),
            *(stale_test_target_spec(t) for t in report.stale_tests),
        ]
        self._record_stale_notice(
            "impact",
            attempt_id=attempt_id,
            stale_artifacts_count=len(report.stale_artifacts),
            stale_tests_count=len(report.stale_tests),
            target_specs=impact_specs,
            channel="explicit_query",
        )
        if json_mode or toon_mode:
            return RpcResponseFrame(
                exit_code=0,
                stdout=_format_structured(report.to_dict(), json_mode=json_mode, toon_mode=toon_mode),
            )
        return RpcResponseFrame(exit_code=0, stdout=format_impact_text(report, show_all=show_all))

    def _handle_check(
        self,
        rest: list[str],
        *,
        rel_cwd: str,
        json_mode: bool,
        toon_mode: bool = False,
        attempt_id: str | None = None,
    ) -> RpcResponseFrame:
        show_all = False
        paths: list[str] = []
        end_opts = False
        for tok in rest:
            if not end_opts and tok == "--":
                end_opts = True
                continue
            if not end_opts and tok in ("-h", "--help"):
                return RpcResponseFrame(exit_code=0, stdout=self._sub_help["check"])
            if not end_opts and tok == "--json":
                json_mode = True
                continue
            if not end_opts and tok == "--toon":
                toon_mode = True
                continue
            if not end_opts and tok == "--all":
                show_all = True
                continue
            if not end_opts and tok.startswith("-"):
                return _subcmd_usage(
                    "check", f"unknown flag {tok!r} for `check`", json_mode=json_mode, toon_mode=toon_mode
                )
            paths.append(tok)

        if json_mode and toon_mode:
            return _subcmd_usage("check", "cannot combine --json and --toon", json_mode=True)

        scope_paths = _normalize_workspace_scope_paths(
            paths, rel_cwd=rel_cwd, workspace_root=self.client_workspace_root
        )
        report = self.runner.check(scope_paths, cwd=rel_cwd, attempt_id=attempt_id)
        check_specs = [
            *(stale_artifact_target_spec(a) for a in report.staleness.stale_artifacts),
            *(stale_test_target_spec(t) for t in report.staleness.stale_tests),
        ]
        self._record_stale_notice(
            "check",
            attempt_id=attempt_id,
            stale_artifacts_count=len(report.staleness.stale_artifacts),
            stale_tests_count=len(report.staleness.stale_tests),
            target_specs=check_specs,
            channel="explicit_query",
        )
        policy_warning = self._policy_warning()
        if json_mode or toon_mode:
            payload = report.to_dict()
            if policy_warning is not None:
                payload["policy_warning"] = policy_warning
            return RpcResponseFrame(
                exit_code=0,
                stdout=_format_structured(payload, json_mode=json_mode, toon_mode=toon_mode),
            )
        out = format_check_text(report, show_all=show_all)
        if policy_warning is not None:
            out = _with_policy_warning_line(out, policy_warning)
        return RpcResponseFrame(exit_code=0, stdout=out)

    def _handle_run(
        self,
        rest: list[str],
        *,
        rel_cwd: str,
        json_mode: bool,
        toon_mode: bool = False,
        stdin_bytes: bytes | None,
        cancel_event: threading.Event | None,
    ) -> RpcResponseFrame:
        at_base = False
        explicit_check = False
        publication: int | str | None = None
        timeout: float | None = DEFAULT_COMMAND_TIMEOUT_SEC
        run_cwd = rel_cwd
        seen_options = set()

        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok == "--":
                i += 1
                break
            if not tok.startswith("-"):
                break
            if tok in ("-h", "--help"):
                return RpcResponseFrame(exit_code=0, stdout=self._help("run"))
            option = tok.partition("=")[0]
            if option in seen_options:
                return self._subcmd_usage("run", f"duplicate {option}", json_mode=json_mode, toon_mode=toon_mode)
            seen_options.add(option)
            if tok == "--json":
                json_mode = True
                i += 1
            elif tok == "--toon":
                toon_mode = True
                i += 1
            elif tok == "--check":
                explicit_check = True
                i += 1
            elif tok in ("--at-base", "--at") or tok.startswith("--at="):
                if at_base:
                    return self._subcmd_usage("run", "choose one tree reference", json_mode=json_mode, toon_mode=toon_mode)
                i += 1
                if tok == "--at-base":
                    at_base = True
                    continue
                if tok == "--at":
                    if i == len(rest):
                        return self._subcmd_usage("run", "--at requires a value", json_mode=json_mode, toon_mode=toon_mode)
                    raw_pub = rest[i]
                    i += 1
                else:
                    raw_pub = tok.split("=", 1)[1]
                try:
                    publication = parse_ref(raw_pub)
                    if isinstance(publication, str) and (at_base or not (self.features.read and self.features.execute)):
                        raise ValueError
                except ValueError:
                    return self._subcmd_usage(
                        "run", f"invalid --at reference: {raw_pub!r}", json_mode=json_mode, toon_mode=toon_mode
                    )
                at_base = True
            elif tok == "--cwd":
                if i + 1 >= len(rest):
                    return self._subcmd_usage("run", "--cwd requires a value", json_mode=json_mode, toon_mode=toon_mode)
                run_cwd = _relative_cwd(rest[i + 1])
                i += 2
            elif tok.startswith("--cwd="):
                run_cwd = _relative_cwd(tok.split("=", 1)[1])
                i += 1
            elif tok == "--timeout":
                if i + 1 >= len(rest):
                    return self._subcmd_usage("run", "--timeout requires a value", json_mode=json_mode, toon_mode=toon_mode)
                try:
                    timeout = float(rest[i + 1])
                except ValueError:
                    return self._subcmd_usage(
                        "run", f"invalid --timeout value: {rest[i + 1]!r}", json_mode=json_mode, toon_mode=toon_mode
                    )
                i += 2
            elif tok.startswith("--timeout="):
                raw_t = tok.split("=", 1)[1]
                try:
                    timeout = float(raw_t)
                except ValueError:
                    return self._subcmd_usage(
                        "run", f"invalid --timeout value: {raw_t!r}", json_mode=json_mode, toon_mode=toon_mode
                    )
                i += 1
            else:
                eff_json = json_mode or _has_json_flag_before_dd(rest[i + 1 :])
                eff_toon = (not eff_json) and (toon_mode or _has_toon_flag_before_dd(rest[i + 1 :]))
                return self._subcmd_usage("run", f"unknown flag {tok!r} for `run`", json_mode=eff_json, toon_mode=eff_toon)

        if json_mode and toon_mode:
            return self._subcmd_usage("run", "cannot combine --json and --toon", json_mode=True)

        if at_base and explicit_check:
            return self._subcmd_usage(
                "run", "cannot combine --check with --at-base or --at", json_mode=json_mode, toon_mode=toon_mode
            )

        cmd_argv = rest[i:]
        if not cmd_argv:
            return self._subcmd_usage("run", "missing command to execute", json_mode=json_mode, toon_mode=toon_mode)

        structured = json_mode or toon_mode
        if isinstance(publication, str):
            try:
                ref, res = self.runner.run_at_checkpoint(
                    self._trees(),
                    publication,
                    cmd_argv,
                    cwd=run_cwd,
                    timeout=timeout,
                    stdin_bytes=stdin_bytes,
                    cancel_event=cancel_event,
                )
            except HistoryError:
                raise
            except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
                raise checkpoint_error("isolation_failed") from exc
            if structured:
                data = dict(
                    ref=ref,
                    exit_code=res.returncode,
                    duration_ms=res.duration_ms,
                    timed_out=res.timed_out,
                    cancelled=res.cancelled,
                    stdout=res.stdout.decode("utf-8", "replace"),
                    stderr=res.stderr.decode("utf-8", "replace"),
                )
                return RpcResponseFrame(
                    exit_code=res.returncode,
                    stdout=_format_structured(data, json_mode=json_mode, toon_mode=toon_mode),
                    cancelled=res.cancelled,
                )
            return RpcResponseFrame.from_raw_bytes(
                exit_code=res.returncode, stdout=res.stdout, stderr=res.stderr, cancelled=res.cancelled
            )
        try:
            if at_base:
                res = self.runner.run_at_base(
                    cmd_argv,
                    cwd=run_cwd,
                    publication=publication,
                    timeout=timeout,
                    stdin_bytes=stdin_bytes,
                    cancel_event=cancel_event,
                )
                if structured:
                    return RpcResponseFrame(
                        exit_code=res.returncode,
                        stdout=_format_structured(res.to_dict(), json_mode=json_mode, toon_mode=toon_mode),
                        cancelled=res.cancelled,
                    )
                stdout = res.stdout
                if publication is None:
                    note = self._at_base_basis_behind_note(res)
                    if note is not None:
                        if stdout and not stdout.endswith("\n"):
                            stdout += "\n"
                        stdout += note + "\n"
                return RpcResponseFrame(
                    exit_code=res.returncode,
                    stdout=stdout,
                    stderr=res.stderr,
                    cancelled=res.cancelled,
                )

            res = self.runner.run(
                cmd_argv,
                cwd=run_cwd,
                timeout=timeout,
                stdin_bytes=stdin_bytes,
                cancel_event=cancel_event,
                explicit_check=explicit_check,
            )
            if structured:
                return RpcResponseFrame(
                    exit_code=res.returncode,
                    stdout=_format_structured(res.to_dict(), json_mode=json_mode, toon_mode=toon_mode),
                    cancelled=res.cancelled,
                )
            return RpcResponseFrame(
                exit_code=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
                cancelled=res.cancelled,
            )
        except (RuntimeError, ValueError, FileNotFoundError, OSError) as exc:
            hint = (
                "run the command directly without `pf run`, or use `pf run --at-base -- <cmd>`"
                if "command window already active" in str(exc).lower()
                else None
            )
            return RpcResponseFrame(
                exit_code=1,
                stdout=format_cli_error(str(exc), hint=hint, json_mode=json_mode, toon_mode=toon_mode),
            )
