"""5-group symmetric evaluation metrics ledger (`summary.json`) for ProvenanceFS v2.

Aggregates deterministic objective facts from persisted run artifacts:
1. OutcomeMetrics: official verifier reward, CTRF counts, `reward-details.json`, `cap_reached`.
2. CostTimingMetrics: retained/compaction/waste tokens, logical LLM ms, wall-clock ms,
   and mean completed normal-task duration from `board.sqlite3`.
3. CollaborationMetrics: board action counts (`post`/`claim`/`done`/`release`/`note`),
   arm-symmetric trunk syncs/publishes, and merge conflicts.
4. ArtifactFreshnessMetrics: `STALE ARTIFACTS` and `STALE TESTS` notice counts.
5. NegativeExpCompactionMetrics: `pf discard` totals (with/without `-m`), all 4 passive
   notice channels, and Tier 1/2 compaction counts.
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pf_core.contracts import STORE_DB_FILENAME, PassiveNoticeKind
from pf_plugins.harbor.results import VerificationResult, parse_breakdown_json, parse_verifier_logs
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    BOARD_SCHEMA_VERSION_V2,
    CLI_ARCHIVE_PROTOCOL_LEGACY_HEURISTIC,
    CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED,
    CLI_ARCHIVE_PROTOCOL_WINDOWED,
    CLI_EXEC_UNCOVERED_SCOPE,
    CLI_LEGACY_HEURISTIC_FIELDS,
    CLI_MEASUREMENT_LEGACY_VERSION,
    CLI_MEASUREMENT_SCHEMA_VERSION,
    CLI_MEASUREMENT_SOURCE_HOST_RPC,
    CLI_MEASUREMENT_SOURCE_LEGACY,
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    STEPS_DIRNAME,
    SUMMARY_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    ArtifactFreshnessMetrics,
    BoardProtocol,
    CliArchiveIntegrityStatus,
    CollaborationMetrics,
    CostTimingMetrics,
    IntegrityWarning,
    NegativeExpCompactionMetrics,
    OutcomeMetrics,
    RunKind,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    WorkerStatus,
    load_run_config,
)
from pf_runner.git_runtime import GIT_EVENTS_FILENAME, GIT_STATE_DIRNAME
from pf_runner.host_archive import SessionUsageSummary, load_cli_archive_state, summarize_session_usage
from pf_runner.ledger import (
    collect_board_traceability,
    collect_pf_side_channel_evidence,
    collect_session_traceability,
    collect_storage_bytes,
    collect_trunk_provenance,
    normalize_run_kind,
)
from pf_runner.run_lock import load_chain_state
from pf_runner.step_verification import (
    CURRENT_POINTER_FILENAME,
    load_verified_receipt_for_dir,
    rebuild_chain_summary_from_receipts,
)

_PF_CMD_RE = re.compile(
    r"(?:^|[;&|(\n]\s*)(?:(?:[A-Za-z_][A-Za-z0-9_]*=\S*\s+|env\s+(?:\S+=\S+\s+)*))*(?:/\S*/)?pf(?=$|\s|[;&|)])"
)
_PF_SYNC_RE = re.compile(r"(?:^|[;&|]\s*)(?:/\S*/)?pf\s+sync\b")
_PF_SYNC_HELP_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:/\S*/)?pf\s+sync(?:\s+[^;&|\n]*?)?(?:\s+(?:--help|-h)(?:\s|$|[;&|\n]))"
)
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
_GIT_CONFLICT_SUBCMD_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:env\s+\S+=\S+\s+)*(?:/\S*/)?git\b[^;&|]*\b(pull|merge|rebase|cherry-pick)\b"
)
_PF_CONFLICT_RECEIPT_RE = re.compile(
    r"CONFLICT \((?:text|artifact|binary|delete/modify|type|mode|link target|directory/file)\):"
    r"|^(?:sync|publish): conflict \(",
    re.MULTILINE,
)
_STALE_ARTIFACTS_HEADER_RE = re.compile(r"^\s*STALE\s+ARTIFACTS\s*(?:\((\d+)\))?\s*:(.*)$", re.IGNORECASE)
_STALE_TESTS_HEADER_RE = re.compile(r"^\s*STALE\s+TESTS\s*(?:\((\d+)\))?\s*:(.*)$", re.IGNORECASE)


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


def _load_git_events(
    run_dir: Path,
    *,
    start_index: int = 0,
    end_index: int | None = None,
) -> tuple[int, int, int]:
    """Parse `git-state/events.jsonl` (optionally sliced by 0-based event index) for syncs, publishes, conflicts."""
    trunk_syncs = 0
    trunk_publishes = 0
    merge_conflicts = 0
    events_path = run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME
    if not events_path.is_file():
        return trunk_syncs, trunk_publishes, merge_conflicts
    non_empty_idx = 0
    for raw_line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        cur_idx = non_empty_idx
        non_empty_idx += 1
        if cur_idx < start_index:
            continue
        if end_index is not None and cur_idx >= end_index:
            break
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
    return trunk_syncs, trunk_publishes, merge_conflicts


def _count_stale_mentions(text: str) -> tuple[int, int]:
    """Return `(stale_artifacts_hit, stale_tests_hit)` (0 or 1 each) from line-anchored stale section headers."""
    if not text:
        return 0, 0
    art_hit = False
    test_hit = False
    for line in text.splitlines():
        if not art_hit:
            m_art = _STALE_ARTIFACTS_HEADER_RE.match(line)
            if m_art:
                cnt = int(m_art.group(1)) if m_art.group(1) else None
                rest = (m_art.group(2) or "").strip().lower()
                if (cnt is not None and cnt > 0) or (cnt is None and rest not in ("none", "(none)", "0", "[]")):
                    art_hit = True
        if not test_hit:
            m_test = _STALE_TESTS_HEADER_RE.match(line)
            if m_test:
                cnt = int(m_test.group(1)) if m_test.group(1) else None
                rest = (m_test.group(2) or "").strip().lower()
                if (cnt is not None and cnt > 0) or (cnt is None and rest not in ("none", "(none)", "0", "[]")):
                    test_hit = True
        if art_hit and test_hit:
            break
    return (1 if art_hit else 0), (1 if test_hit else 0)


def _is_effective_pf_sync_receipt(cmd: str, out_txt: str, exit_code: int) -> bool:
    """Legacy fallback for PF `trunk_syncs` when `pf_sync_events` table is absent."""
    if not _PF_SYNC_RE.search(cmd) or _PF_SYNC_HELP_RE.search(cmd):
        return False
    lower_out = out_txt.lower()
    if "(no-op)" in lower_out or "already up to date" in lower_out:
        return False
    return exit_code == 0 or "CONFLICT" in out_txt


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


def _load_offline_multi_step_summary(
    run_dir: Path,
) -> tuple[dict[str, Any] | None, list[IntegrityWarning]]:
    """Load persisted multi-step chain summary, falling back to verified receipts when ledger is missing."""
    for candidate in (
        run_dir / "steps" / "chain_report.json",
        run_dir / VERIFIER_DIRNAME / "steps" / "chain_report.json",
    ):
        if candidate.is_file():
            with contextlib.suppress(ValueError, OSError):
                parsed = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and ("steps" in parsed or "total_steps" in parsed):
                    return parsed, []

    ver_json = run_dir / VERIFIER_DIRNAME / "verification.json"
    if ver_json.is_file():
        with contextlib.suppress(ValueError, OSError):
            parsed = json.loads(ver_json.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and isinstance(parsed.get("multi_step"), dict):
                return dict(parsed["multi_step"]), []

    # Fallback: rebuild multi-step ledger directly from verified per-step receipts on disk.
    rebuilt, warns = rebuild_chain_summary_from_receipts(run_dir)
    if rebuilt is not None:
        return rebuilt, warns
    return None, warns


def _compute_outcome_metrics(
    run_dir: Path,
    *,
    verification: VerificationResult | None,
    cap_reached: bool,
    multi_step_summary: Mapping[str, Any] | None = None,
) -> OutcomeMetrics:
    base_outcome: OutcomeMetrics | None = None
    if verification is not None:
        base_outcome = verification.to_outcome_metrics(cap_reached=cap_reached)
    else:
        verifier_dir = run_dir / VERIFIER_DIRNAME
        current_ptr = verifier_dir / CURRENT_POINTER_FILENAME
        quarantined_pending = False
        if current_ptr.is_file():
            compat_ws = (
                run_dir / "final-workspace"
                if (run_dir / "final-workspace").exists()
                else (verifier_dir / "trunk-export")
            )
            _rec_doc, loaded_ver, _mcheck, status_reason = load_verified_receipt_for_dir(
                verifier_dir,
                verifier_root=verifier_dir,
                compat_workspace_path=compat_ws,
                verify_live_snapshot=True,
            )
            if status_reason == "ok" and loaded_ver is not None:
                base_outcome = loaded_ver.to_outcome_metrics(cap_reached=cap_reached)
            elif status_reason == "quarantined_pending":
                quarantined_pending = True
                base_outcome = OutcomeMetrics(reward=None, verified=False, cap_reached=cap_reached)

        ver_json = verifier_dir / "verification.json"
        if base_outcome is None and not quarantined_pending and ver_json.is_file():
            with contextlib.suppress(ValueError, OSError):
                data = json.loads(ver_json.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if data.get("quarantined") or data.get("status") == "verification_pending":
                        quarantined_pending = True
                        base_outcome = OutcomeMetrics(reward=None, verified=False, cap_reached=cap_reached)
                    else:
                        om = data.get("outcome_metrics")
                        if isinstance(om, dict):
                            base_outcome = OutcomeMetrics.from_dict(
                                {**om, "cap_reached": bool(om.get("cap_reached") or cap_reached)}
                            )

        if base_outcome is None and not quarantined_pending:
            logs_dir = verifier_dir / "logs"
            if logs_dir.is_dir() and any(logs_dir.iterdir()):
                with contextlib.suppress(Exception):
                    parsed = parse_verifier_logs(logs_dir)
                    base_outcome = parsed.to_outcome_metrics(cap_reached=cap_reached)

    if multi_step_summary is None:
        return base_outcome if base_outcome is not None else OutcomeMetrics(cap_reached=cap_reached)

    raw_chain = multi_step_summary.get("chain_mean_reward")
    raw_partial = multi_step_summary.get("partial_mean_reward")
    if isinstance(raw_chain, (int, float)) and not isinstance(raw_chain, bool):
        ms_reward: float | None = float(raw_chain)
    elif isinstance(raw_partial, (int, float)) and not isinstance(raw_partial, bool):
        ms_reward = float(raw_partial)
    else:
        ms_reward = None

    raw_verified_steps = multi_step_summary.get("verified_steps")
    if isinstance(raw_verified_steps, int) and not isinstance(raw_verified_steps, bool):
        ms_verified = raw_verified_steps > 0
    else:
        ms_verified = ms_reward is not None

    ctrf_passed = base_outcome.ctrf_passed if base_outcome is not None else 0
    ctrf_failed = base_outcome.ctrf_failed if base_outcome is not None else 0
    ctrf_skipped = base_outcome.ctrf_skipped if base_outcome is not None else 0
    ctrf_total = base_outcome.ctrf_total if base_outcome is not None else 0
    if ctrf_total == 0 and isinstance(multi_step_summary.get("steps"), list):
        for st in multi_step_summary["steps"]:
            if isinstance(st, Mapping):
                ctrf_passed += int(st.get("ctrf_passed") or 0)
                ctrf_failed += int(st.get("ctrf_failed") or 0)
                ctrf_skipped += int(st.get("ctrf_skipped") or 0)
                ctrf_total += int(st.get("ctrf_total") or 0)

    return OutcomeMetrics(
        reward=ms_reward,
        verified=ms_verified,
        cap_reached=bool((base_outcome.cap_reached if base_outcome is not None else False) or cap_reached),
        ctrf_passed=ctrf_passed,
        ctrf_failed=ctrf_failed,
        ctrf_skipped=ctrf_skipped,
        ctrf_total=ctrf_total,
        reward_details=dict(base_outcome.reward_details) if base_outcome is not None else {},
    )


# ---------------------------------------------------------------------------
# Group 2 & 3: Board task counts & duration
# ---------------------------------------------------------------------------


def _count_effective_board_dones(board_conn: sqlite3.Connection | None) -> int:
    """Count `done` events excluding tasks whose current status is `cancelled`."""
    if board_conn is None or not _has_table(board_conn, "events"):
        return 0
    cancelled_task_ids: set[str] = set()
    if _has_table(board_conn, "tasks"):
        for row in board_conn.execute("SELECT id FROM tasks WHERE status = 'cancelled'"):
            cancelled_task_ids.add(str(row["id"]))

    count = 0
    for row in board_conn.execute("SELECT task_id FROM events WHERE action = 'done'"):
        tid = str(row["task_id"] or "")
        if tid and tid in cancelled_task_ids:
            continue
        count += 1
    return count


def _compute_avg_task_duration_ms(board_conn: sqlite3.Connection | None) -> float | None:
    if board_conn is None or not _has_table(board_conn, "tasks"):
        return None
    tasks = board_conn.execute(
        "SELECT id, created_at, completed_at FROM tasks "
        "WHERE is_integration = 0 AND status = 'done' AND completed_at IS NOT NULL"
    ).fetchall()
    if not tasks:
        return None

    claim_ts_by_task: dict[str, list[float]] = {}
    if _has_table(board_conn, "events"):
        for ev in board_conn.execute(
            "SELECT task_id, ts FROM events WHERE action = 'claim' AND task_id IS NOT NULL"
        ):
            ts = _parse_iso_ts(str(ev["ts"]))
            if ts is not None:
                claim_ts_by_task.setdefault(str(ev["task_id"]), []).append(ts)

    durations_ms: list[float] = []
    for task in tasks:
        tid = str(task["id"])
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
    worker_id: str = "",
    step_index: int | None = None,
    force_host_rpc_mode: bool = False,
    archive_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "usage": SessionUsageSummary(),
        "retained_input_tokens": 0,
        "retained_output_tokens": 0,
        "retained_cached_tokens": 0,
        "retained_reasoning_tokens": 0,
        "compaction_tokens": 0,
        "waste_tokens": 0,
        "total_tokens": 0,
        "logical_llm_ms": 0,
        "pf_syncs": 0,
        "pf_conflicts": 0,
        "git_conflicts": 0,
        "stale_artifacts_notices": 0,
        "stale_tests_notices": 0,
        "compaction_tier1_count": 0,
        "compaction_tier2_count": 0,
        "checkpoint_turns": 0,
        "integrity_warnings": [],
        "traceability": {},
    }
    conn = _open_ro_sqlite(db_path)
    if conn is None:
        return stats

    try:
        if _has_table(conn, "attempts"):
            usage = summarize_session_usage(conn, step_index=step_index)
            stats["usage"] = usage
            stats["retained_input_tokens"] = usage.retained_input_tokens
            stats["retained_output_tokens"] = usage.retained_output_tokens
            stats["retained_cached_tokens"] = usage.retained_cached_tokens
            stats["retained_reasoning_tokens"] = usage.retained_reasoning_tokens
            stats["compaction_tokens"] = usage.compaction_tokens
            stats["waste_tokens"] = usage.waste_tokens
            stats["total_tokens"] = usage.total_tokens
            stats["logical_llm_ms"] = usage.logical_llm_ms
            stats["compaction_tier2_count"] = usage.compaction_attempts

        # Read checkpoint counters for Tier 1 / Tier 2 compaction and turns (whole-session only).
        ckpt_t1: int | None = None
        if step_index is None and _has_table(conn, "checkpoint"):
            row = conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
            if row is not None and row["state"]:
                with contextlib.suppress(ValueError):
                    ckpt = json.loads(str(row["state"]))
                    if isinstance(ckpt, dict):
                        if isinstance(ckpt.get("turns"), int) and not isinstance(ckpt.get("turns"), bool):
                            stats["checkpoint_turns"] = max(0, int(ckpt["turns"]))
                        if "compaction_tier1_count" in ckpt and ckpt["compaction_tier1_count"] is not None:
                            ckpt_t1 = int(ckpt["compaction_tier1_count"])
                            stats["compaction_tier1_count"] = max(stats["compaction_tier1_count"], ckpt_t1)
                        stats["compaction_tier2_count"] = max(
                            stats["compaction_tier2_count"], int(ckpt.get("compaction_tier2_count") or 0)
                        )

        ev_t1: int | None = None
        if _has_table(conn, "events"):
            if step_index is not None:
                ev_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(events)").fetchall()}
                if "step_index" in ev_cols:
                    ev_t1 = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM events WHERE kind='compaction_tier1' AND step_index = ?",
                            (int(step_index),),
                        ).fetchone()[0]
                    )
                    stats["compaction_tier1_count"] = max(stats["compaction_tier1_count"], ev_t1)
            else:
                ev_t1 = int(conn.execute("SELECT COUNT(*) FROM events WHERE kind='compaction_tier1'").fetchone()[0])
                stats["compaction_tier1_count"] = max(stats["compaction_tier1_count"], ev_t1)

        if step_index is None and ckpt_t1 is not None and ev_t1 is not None and ckpt_t1 != ev_t1:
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

        if _has_table(conn, "receipts"):
            if step_index is not None:
                rc_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(receipts)").fetchall()}
                if "step_index" in rc_cols:
                    raw_rows = conn.execute(
                        "SELECT id, logical_id, name, arguments, result FROM receipts "
                        "WHERE step_index = ? ORDER BY id ASC",
                        (int(step_index),),
                    ).fetchall()
                else:
                    raw_rows = []
            else:
                raw_rows = conn.execute(
                    "SELECT id, logical_id, name, arguments, result FROM receipts ORDER BY id ASC"
                ).fetchall()
            for raw_row in raw_rows:
                rec = _parse_receipt_row(raw_row)
                if rec["name"] != "bash":
                    continue
                args = rec["args"]
                res = rec["result"]
                cmd = _normalize_cmd(str(args.get("command") or ""))
                if not cmd:
                    continue

                out_txt = str(res.get("output") or "")
                exit_code = int(res.get("exit_code", 0)) if isinstance(res.get("exit_code"), int) else 0

                if arm == Arm.PF:
                    if _is_effective_pf_sync_receipt(cmd, out_txt, exit_code):
                        stats["pf_syncs"] += 1
                    if _PF_CONFLICT_RECEIPT_RE.search(out_txt):
                        stats["pf_conflicts"] += 1
                    if _PF_CMD_RE.search(cmd):
                        art_hits, test_hits = _count_stale_mentions(out_txt)
                        stats["stale_artifacts_notices"] += art_hits
                        stats["stale_tests_notices"] += test_hits
                elif _GIT_CONFLICT_SUBCMD_RE.search(cmd) and _is_git_conflict_output(out_txt):
                    stats["git_conflicts"] += 1
    finally:
        conn.close()

    stats["traceability"] = collect_session_traceability(
        db_path,
        worker_id=worker_id or db_path.parent.name,
        step_index=step_index,
        force_host_rpc_mode=force_host_rpc_mode,
        archive_state=archive_state,
    )
    return stats


def _aggregate_team_cli_metrics(
    worker_stats_by_id: Mapping[str, dict[str, Any]],
    *,
    expected_worker_ids: Sequence[str],
    run_cfg: Mapping[str, Any] | None,
    step_index: int | None = None,
    archive_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate team-level CLI execution counts/timings with windowed integrity & legacy separation.

    - Windowed 7.6+ runs (`host_rpc_evidence` / `windowed.v1`): distinguishes `observed_count` vs
      `trusted_total` (`None` whenever unclosed windows, write failures, drain timeouts, contradictions,
      or historical gaps exist).
    - Legacy pre-7.6 host-RPC runs (`legacy_pre_7_6`): tagged separately with `observed_count`
      preserved and `trusted_total=None` (`integrity_status="unknown"` unless concrete failures make
      it `"incomplete"`).
    - Pre-L1 runs (`legacy_shell_receipt_heuristic` / `legacy.v0`): remains readable without rewriting
      old runs, clearly tagged as legacy.
    - Host RPC subcommand timings (`cli_exec_ms_by_family`) are NEVER added to `tool_exec_ms_total`.
    """
    arch_state = archive_state if isinstance(archive_state, Mapping) else {}
    cfg_is_host_rpc = (
        isinstance(run_cfg, Mapping)
        and run_cfg.get("cli_measurement_source") == CLI_MEASUREMENT_SOURCE_HOST_RPC
    )
    any_worker_host_rpc = any(
        (ws.get("traceability") or {}).get("cli_measurement_source") == CLI_MEASUREMENT_SOURCE_HOST_RPC
        for ws in worker_stats_by_id.values()
    )
    has_archive_state = bool(arch_state.get("windows") or arch_state.get("gaps") or arch_state.get("schema_version"))
    is_host_rpc = cfg_is_host_rpc or any_worker_host_rpc or has_archive_state

    if not is_host_rpc:
        legacy_calls: dict[str, int] = {}
        legacy_ms: dict[str, int] = {}
        legacy_obs = 0
        for ws in worker_stats_by_id.values():
            tr = ws.get("traceability") or {}
            for k, v in (tr.get("cli_calls_by_family") or {}).items():
                legacy_calls[k] = legacy_calls.get(k, 0) + int(v)
                legacy_obs += int(v)
            for k, v in (tr.get("cli_exec_ms_by_family") or {}).items():
                legacy_ms[k] = legacy_ms.get(k, 0) + int(v)
        sorted_leg_calls = dict(sorted(legacy_calls.items()))
        sorted_leg_ms = dict(sorted(legacy_ms.items()))
        return {
            "cli_calls_by_family": sorted_leg_calls,
            "cli_exec_ms_by_family": sorted_leg_ms,
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_LEGACY,
            "cli_measurement_version": CLI_MEASUREMENT_LEGACY_VERSION,
            "cli_measurement_legacy": True,
            "cli_coverage": {
                "status": "legacy_heuristic",
                "complete": False,
                "integrity_status": str(CliArchiveIntegrityStatus.UNKNOWN),
                "archive_protocol": CLI_ARCHIVE_PROTOCOL_LEGACY_HEURISTIC,
                "legacy_pre_7_6": True,
                "source": CLI_MEASUREMENT_SOURCE_LEGACY,
                "version": CLI_MEASUREMENT_LEGACY_VERSION,
                "legacy": True,
                "observed_count": legacy_obs,
                "observed_total_count": legacy_obs,
                "trusted_total": None,
                "total": None,
                "observed_calls_by_family": sorted_leg_calls,
                "observed_exec_ms_by_family": sorted_leg_ms,
                "windows_total": 0,
                "windows_closed": 0,
                "windows_unclosed": 0,
                "windows_incomplete": 0,
                "gaps_count": 0,
                "gaps": [],
                "legacy_heuristic_fields": list(CLI_LEGACY_HEURISTIC_FIELDS),
                "uncovered_scope": list(CLI_EXEC_UNCOVERED_SCOPE),
            },
            "warnings": [],
        }

    warnings: list[IntegrityWarning] = []
    seen_warn_keys: set[tuple[str, str]] = set()

    def _add_warn(w: IntegrityWarning) -> None:
        k = (w.code, w.message)
        if k not in seen_warn_keys:
            seen_warn_keys.add(k)
            warnings.append(w)

    covered_workers: list[str] = []
    missing_workers: list[str] = []
    degraded_workers: list[str] = []
    mismatched_workers: list[str] = []
    observed_calls_by_family: dict[str, int] = {}
    observed_exec_ms_by_family: dict[str, int] = {}
    result_counts_by_family: dict[str, dict[str, int]] = {}
    observed_count_total = 0
    total_write_failures = 0
    windows_total = 0
    windows_closed = 0
    windows_unclosed = 0
    windows_incomplete = 0
    merged_gaps_by_id: dict[str, dict[str, Any]] = {}
    anon_gaps: list[dict[str, Any]] = []
    any_legacy_pre_7_6 = bool(arch_state.get("legacy_pre_7_6", False))

    def _collect_gap(raw_g: Mapping[str, Any]) -> None:
        gd = dict(raw_g)
        gid = str(gd.get("gap_id") or "")
        if gid:
            merged_gaps_by_id.setdefault(gid, gd)
        else:
            anon_gaps.append(gd)

    all_expected = list(dict.fromkeys([*expected_worker_ids, *sorted(worker_stats_by_id.keys())]))
    cfg_cov = (
        run_cfg.get("cli_exec_coverage")
        if isinstance(run_cfg, Mapping) and isinstance(run_cfg.get("cli_exec_coverage"), Mapping)
        else {}
    )
    if bool(cfg_cov.get("legacy_pre_7_6", False)):
        any_legacy_pre_7_6 = True
    cfg_workers = cfg_cov.get("workers") if isinstance(cfg_cov.get("workers"), Mapping) else {}
    hub_write_failures = int(cfg_cov.get("write_failures") or 0) if step_index is None else 0
    hub_unattributed = max(
        int(cfg_cov.get("unattributed_worker_records") or 0),
        int(arch_state.get("unattributed_worker_records") or 0),
    )

    arch_windows = arch_state.get("windows") if isinstance(arch_state.get("windows"), Mapping) else {}
    arch_gaps = arch_state.get("gaps") if isinstance(arch_state.get("gaps"), Sequence) else ()
    cfg_gaps = cfg_cov.get("gaps") if isinstance(cfg_cov.get("gaps"), Sequence) else ()

    # Collect run-level / step-matching persistent gaps from archive_state and run_config.
    for raw_g in (*arch_gaps, *cfg_gaps):
        if not isinstance(raw_g, Mapping) or not raw_g.get("code"):
            continue
        g_step = raw_g.get("step_index")
        if step_index is not None:
            if g_step is not None and g_step != int(step_index):
                continue
            if g_step is None and raw_g.get("window_id") is not None:
                continue
        _collect_gap(raw_g)
        _add_warn(
            IntegrityWarning(
                code=str(raw_g["code"]),
                message=str(raw_g.get("message") or f"CLI archive integrity gap ({raw_g['code']})."),
                expected=raw_g.get("expected"),
                actual=raw_g.get("actual"),
            )
        )

    for wid in all_expected:
        ws = worker_stats_by_id.get(wid)
        cfg_w = cfg_workers.get(wid) if isinstance(cfg_workers.get(wid), Mapping) else {}
        if ws is None:
            # Worker has no `session.sqlite3`: check `cli_archive_state.json` windows for this worker!
            w_arch_wins = [
                w
                for w in arch_windows.values()
                if isinstance(w, Mapping)
                and str(w.get("worker_id") or "") == wid
                and (step_index is None or w.get("step_index") == int(step_index))
            ]
            w_unclosed = 0
            w_incomplete = 0
            w_closed_clean = 0
            w_claimed_committed = 0
            w_wf = 0
            for w in w_arch_wins:
                windows_total += 1
                w_st = str(w.get("state") or "")
                w_clean = bool(w.get("clean_close", False))
                w_wf += int(w.get("write_failures") or 0)
                if w_st == "open":
                    w_unclosed += 1
                    windows_unclosed += 1
                    _add_warn(
                        IntegrityWarning(
                            code="cli_exec_unclosed_window",
                            message=(
                                f"worker {wid}: archive window {w.get('window_id')} was opened and never closed "
                                "(session.sqlite3 absent); leaving trusted CLI total null."
                            ),
                            expected="closed",
                            actual="open",
                        )
                    )
                elif w_st != "closed" or not w_clean or bool(w.get("drain_timed_out")) or int(w.get("in_flight_at_close") or 0) > 0:
                    w_incomplete += 1
                    windows_incomplete += 1
                    _add_warn(
                        IntegrityWarning(
                            code="cli_exec_drain_timeout" if w.get("drain_timed_out") else "cli_exec_incomplete_window",
                            message=(
                                f"worker {wid}: archive window {w.get('window_id')} closed incompletely "
                                "(session.sqlite3 absent); leaving trusted CLI total null."
                            ),
                            expected="clean_close",
                            actual=w_st or "incomplete",
                        )
                    )
                else:
                    w_closed_clean += 1
                    windows_closed += 1
                    w_claimed_committed += int(w.get("committed_count") or 0)

            cfg_w_failures = int(cfg_w.get("write_failures") or 0) if cfg_w else 0
            eff_w_fail = max(w_wf, cfg_w_failures)
            total_write_failures += eff_w_fail

            if w_unclosed > 0 or w_incomplete > 0 or eff_w_fail > 0:
                if wid not in degraded_workers:
                    degraded_workers.append(wid)
                continue
            if w_claimed_committed > 0:
                mismatched_workers.append(wid)
                _add_warn(
                    IntegrityWarning(
                        code="cli_exec_missing_records",
                        message=(
                            f"worker {wid}: closed archive window(s) claim {w_claimed_committed} committed RPC(s) "
                            "but session.sqlite3 is missing; leaving trusted CLI total null."
                        ),
                        expected=str(w_claimed_committed),
                        actual="0",
                    )
                )
                continue
            if w_closed_clean > 0:
                # Clean empty window (0 calls, cleanly closed, zero failures) with lazy non-created DB.
                covered_workers.append(wid)
                continue
            cfg_w_expected = cfg_w.get("expected_total_count") if cfg_w else None
            if cfg_w and cfg_w_expected == 0 and cfg_w_failures == 0 and not arch_windows:
                # Pre-7.6 unstarted worker with 0 expected calls in legacy run_config snapshot.
                any_legacy_pre_7_6 = True
                if wid not in degraded_workers:
                    degraded_workers.append(wid)
                continue
            missing_workers.append(wid)
            _add_warn(
                IntegrityWarning(
                    code="cli_exec_missing_worker_session",
                    message=(
                        f"worker {wid}: session archive missing for host RPC CLI evidence; "
                        "leaving uncovered team CLI totals null."
                    ),
                    expected="present",
                    actual="missing",
                )
            )
            continue

        tr = ws.get("traceability") or {}
        w_cov = tr.get("cli_coverage") if isinstance(tr.get("cli_coverage"), Mapping) else {}
        for iw in tr.get("cli_integrity_warnings") or ():
            _add_warn(iw)
        for wg in w_cov.get("gaps") or ():
            if isinstance(wg, Mapping):
                _collect_gap(wg)

        if bool(w_cov.get("legacy_pre_7_6", False)):
            any_legacy_pre_7_6 = True
        windows_total += int(w_cov.get("windows_total") or 0)
        windows_closed += int(w_cov.get("windows_closed") or 0)
        windows_unclosed += int(w_cov.get("windows_unclosed") or 0)
        windows_incomplete += int(w_cov.get("windows_incomplete") or 0)

        # Always accumulate observed counts & family breakdowns even when incomplete/unknown!
        w_obs_count = int(w_cov.get("observed_count") or 0)
        observed_count_total += w_obs_count
        w_obs_calls = w_cov.get("observed_calls_by_family")
        if not isinstance(w_obs_calls, Mapping):
            w_obs_calls = tr.get("cli_calls_by_family") or {}
        for k, v in w_obs_calls.items():
            observed_calls_by_family[str(k)] = observed_calls_by_family.get(str(k), 0) + int(v)
        w_obs_ms = w_cov.get("observed_exec_ms_by_family")
        if not isinstance(w_obs_ms, Mapping):
            w_obs_ms = tr.get("cli_exec_ms_by_family") or {}
        for k, v in w_obs_ms.items():
            observed_exec_ms_by_family[str(k)] = observed_exec_ms_by_family.get(str(k), 0) + int(v)
        for fam, res_map in (w_cov.get("result_counts_by_family") or {}).items():
            if isinstance(res_map, Mapping):
                dst = result_counts_by_family.setdefault(str(fam), {})
                for rk, rv in res_map.items():
                    dst[str(rk)] = dst.get(str(rk), 0) + int(rv)

        w_failures = int(w_cov.get("write_failures") or 0)
        total_write_failures += w_failures

        # Cross-check against persisted hub coverage snapshot (catches total SQLite write failure!).
        cfg_w_failures = int(cfg_w.get("write_failures") or 0) if step_index is None else 0
        if cfg_w_failures > w_failures:
            total_write_failures += cfg_w_failures - w_failures
            _add_warn(
                IntegrityWarning(
                    code="cli_exec_recorder_write_failure",
                    message=(
                        f"worker {wid}: host CLI recorder snapshot reported {cfg_w_failures} write failure(s) "
                        f"({cfg_w.get('last_error') or 'unknown'}); leaving uncovered team CLI totals null."
                    ),
                    expected="0",
                    actual=str(cfg_w_failures),
                )
            )
            if wid not in degraded_workers:
                degraded_workers.append(wid)

        if step_index is None and isinstance(cfg_w.get("expected_total_count"), int):
            hub_expected = int(cfg_w["expected_total_count"])
            db_observed = int(w_cov.get("observed_total_count") or 0)
            if db_observed < hub_expected:
                mismatched_workers.append(wid)
                _add_warn(
                    IntegrityWarning(
                        code="cli_exec_missing_records",
                        message=(
                            f"worker {wid}: host CLI recorder expected {hub_expected} record(s) "
                            f"but session.sqlite3 contains {db_observed}; leaving uncovered team CLI totals null."
                        ),
                        expected=str(hub_expected),
                        actual=str(db_observed),
                    )
                )

        if tr.get("cli_measurement_source") != CLI_MEASUREMENT_SOURCE_HOST_RPC or not w_cov.get("complete"):
            if w_cov.get("status") == "missing":
                if wid not in missing_workers:
                    missing_workers.append(wid)
            else:
                if wid not in degraded_workers:
                    degraded_workers.append(wid)
            continue

        if wid not in degraded_workers and wid not in mismatched_workers:
            covered_workers.append(wid)

    effective_write_failures = max(total_write_failures, hub_write_failures)
    if effective_write_failures > 0 and not any(w.code == "cli_exec_recorder_write_failure" for w in warnings):
        _add_warn(
            IntegrityWarning(
                code="cli_exec_recorder_write_failure",
                message=(
                    f"host CLI execution recorder reported {effective_write_failures} write failure(s); "
                    "leaving uncovered team CLI totals null."
                ),
                expected="0",
                actual=str(effective_write_failures),
            )
        )
    if hub_unattributed > 0 and not any(w.code == "cli_exec_unattributed_worker_records" for w in warnings):
        _add_warn(
            IntegrityWarning(
                code="cli_exec_unattributed_worker_records",
                message=(
                    f"host CLI execution recorder observed {hub_unattributed} RPC(s) with unregistered worker_id; "
                    "leaving uncovered team CLI totals null."
                ),
                expected="0",
                actual=str(hub_unattributed),
            )
        )

    all_gaps = [*merged_gaps_by_id.values(), *anon_gaps]
    has_concrete_incompleteness = bool(
        missing_workers
        or mismatched_workers
        or windows_unclosed > 0
        or windows_incomplete > 0
        or all_gaps
        or effective_write_failures > 0
        or hub_unattributed > 0
        or any(
            (worker_stats_by_id.get(wid, {}).get("traceability") or {})
            .get("cli_coverage", {})
            .get("integrity_status")
            == str(CliArchiveIntegrityStatus.INCOMPLETE)
            for wid in degraded_workers
        )
    )

    if has_concrete_incompleteness:
        integrity_status = str(CliArchiveIntegrityStatus.INCOMPLETE)
        coverage_complete = False
    elif any_legacy_pre_7_6:
        integrity_status = str(CliArchiveIntegrityStatus.UNKNOWN)
        coverage_complete = False
        if not any(w.code == "cli_exec_legacy_pre_7_6_unwindowed" for w in warnings):
            _add_warn(
                IntegrityWarning(
                    code="cli_exec_legacy_pre_7_6_unwindowed",
                    message=(
                        "Legacy pre-TB4-R3-7.6 host RPC archive lacks open/close window markers; "
                        f"preserving observed_count={observed_count_total} while leaving trusted_total null."
                    ),
                    expected=CLI_ARCHIVE_PROTOCOL_WINDOWED,
                    actual=CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED,
                )
            )
    elif not degraded_workers and (windows_closed > 0 or (len(all_expected) == 0)):
        integrity_status = str(CliArchiveIntegrityStatus.COMPLETE)
        coverage_complete = True
    else:
        integrity_status = str(CliArchiveIntegrityStatus.UNKNOWN)
        coverage_complete = False

    status_label = (
        "covered"
        if coverage_complete
        else ("missing" if (missing_workers and not covered_workers and observed_count_total == 0) else "degraded")
    )
    archive_protocol = (
        CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED if any_legacy_pre_7_6 else CLI_ARCHIVE_PROTOCOL_WINDOWED
    )
    sorted_obs_calls = dict(sorted(observed_calls_by_family.items()))
    sorted_obs_ms = dict(sorted(observed_exec_ms_by_family.items()))
    trusted_total: int | None = observed_count_total if coverage_complete else None

    return {
        "cli_calls_by_family": sorted_obs_calls if coverage_complete else None,
        "cli_exec_ms_by_family": sorted_obs_ms if coverage_complete else None,
        "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
        "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
        "cli_measurement_legacy": False,
        "cli_coverage": {
            "status": status_label,
            "complete": coverage_complete,
            "integrity_status": integrity_status,
            "archive_protocol": archive_protocol,
            "legacy_pre_7_6": any_legacy_pre_7_6,
            "source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "legacy": False,
            "observed_count": observed_count_total,
            "observed_total_count": observed_count_total,
            "trusted_total": trusted_total,
            "total": trusted_total,
            "observed_calls_by_family": sorted_obs_calls,
            "observed_exec_ms_by_family": sorted_obs_ms,
            "expected_workers": sorted(set(expected_worker_ids)),
            "covered_workers": sorted(set(covered_workers)),
            "missing_workers": sorted(set(missing_workers)),
            "degraded_workers": sorted(set(degraded_workers)),
            "mismatched_workers": sorted(set(mismatched_workers)),
            "windows_total": windows_total,
            "windows_closed": windows_closed,
            "windows_unclosed": windows_unclosed,
            "windows_incomplete": windows_incomplete,
            "gaps_count": len(all_gaps),
            "gaps": all_gaps,
            "write_failures": effective_write_failures,
            "unattributed_worker_records": hub_unattributed,
            "result_counts_by_family": {
                k: dict(sorted(v.items())) for k, v in sorted(result_counts_by_family.items())
            },
            "uncovered_scope": list(CLI_EXEC_UNCOVERED_SCOPE),
            "subcommand_timing_excluded_from_tool_exec_ms_total": True,
        },
        "warnings": warnings,
    }


def _opt_str_field(cfg: dict[str, Any] | None, key: str) -> str | None:
    if not isinstance(cfg, dict):
        return None
    val = cfg.get(key)
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _opt_int_field(cfg: dict[str, Any] | None, key: str) -> int | None:
    if not isinstance(cfg, dict):
        return None
    val = cfg.get(key)
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    return None


def _opt_bool_field(cfg: dict[str, Any] | None, key: str) -> bool | None:
    if not isinstance(cfg, dict):
        return None
    val = cfg.get(key)
    if isinstance(val, bool):
        return val
    return None


# ---------------------------------------------------------------------------
# Per-step independent accounting (Multi-step-SWE TB4-R3-4.6)
# ---------------------------------------------------------------------------


def _slice_pf_store_step_counts(
    run_dir: Path,
    *,
    watermarks_start: Mapping[str, Any] | None,
    watermarks_end: Mapping[str, Any] | None,
) -> tuple[int, int, int, int, int]:
    """Return `(trunk_syncs, trunk_publishes, merge_conflicts, discard_total, discard_with_note)` for one step."""
    if not isinstance(watermarks_start, Mapping) or not watermarks_start:
        return 0, 0, 0, 0, 0
    store_conn = _open_ro_sqlite(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
    if store_conn is None:
        return 0, 0, 0, 0, 0

    def _range_clause(col: str, key: str) -> tuple[str, tuple[Any, ...]]:
        lo = int(watermarks_start.get(key) or 0)
        hi_raw = watermarks_end.get(key) if isinstance(watermarks_end, Mapping) else None
        if isinstance(hi_raw, int) and not isinstance(hi_raw, bool):
            return f"{col} > ? AND {col} <= ?", (lo, hi_raw)
        return f"{col} > ?", (lo,)

    trunk_syncs = 0
    trunk_publishes = 0
    sync_conflicts = 0
    conflict_events = 0
    discard_total = 0
    discard_with_note = 0
    try:
        if _has_table(store_conn, "pf_sync_events"):
            clause, params = _range_clause("id", "pf_sync_events_max_id")
            trunk_syncs = int(
                store_conn.execute(
                    f"SELECT COUNT(*) FROM pf_sync_events WHERE {clause} AND state IN ('synced', 'conflict')",
                    params,
                ).fetchone()[0]
            )
            sync_conflicts = int(
                store_conn.execute(
                    f"SELECT COUNT(*) FROM pf_sync_events WHERE {clause} AND state = 'conflict'",
                    params,
                ).fetchone()[0]
            )
        if _has_table(store_conn, "pf_conflict_events"):
            clause, params = _range_clause("id", "pf_conflict_events_max_id")
            conflict_events = int(
                store_conn.execute(
                    f"SELECT COUNT(*) FROM pf_conflict_events WHERE {clause}",
                    params,
                ).fetchone()[0]
            )
        if _has_table(store_conn, "publications"):
            clause, params = _range_clause("id", "publications_max_id")
            trunk_publishes = int(
                store_conn.execute(
                    f"SELECT COUNT(*) FROM publications WHERE {clause} AND id > 1 AND session IS NOT NULL",
                    params,
                ).fetchone()[0]
            )
        if _has_table(store_conn, "pf_dead_ends"):
            clause, params = _range_clause("dead_end_id", "pf_dead_ends_max_id")
            discard_total = int(
                store_conn.execute(
                    f"SELECT COUNT(*) FROM pf_dead_ends WHERE {clause}",
                    params,
                ).fetchone()[0]
            )
            discard_with_note = int(
                store_conn.execute(
                    f"SELECT COUNT(*) FROM pf_dead_ends WHERE {clause} AND TRIM(COALESCE(note, '')) != ''",
                    params,
                ).fetchone()[0]
            )
    finally:
        store_conn.close()

    return trunk_syncs, trunk_publishes, max(conflict_events, sync_conflicts), discard_total, discard_with_note


def collect_step_accounting(
    run_dir: Path | str,
    *,
    arm: Arm,
    workers_count: int,
    expected_worker_ids: Sequence[str],
    step_index: int,
    step_name: str,
    agent_wall_clock_ms: int = 0,
    verifier_duration_ms: int = 0,
    watermarks_start: Mapping[str, Any] | None = None,
    watermarks_end: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute deterministic independent per-step cost/timing, collaboration, and per-worker metrics.

    Partitions `session.sqlite3` strictly by `step_index`, `board.sqlite3:events` by `step_index`,
    and PF/Git workspace events by monotonic step watermarks so step totals sum cleanly with zero
    double-counting across crashes or `--resume`, and unknown usage/cost remains `None`.
    """
    root = Path(run_dir).resolve()
    run_cfg = load_run_config(root)
    archive_state = load_cli_archive_state(root)
    cfg_is_host_rpc = (
        isinstance(run_cfg, dict)
        and run_cfg.get("cli_measurement_source") == CLI_MEASUREMENT_SOURCE_HOST_RPC
    ) or bool(archive_state.get("windows") or archive_state.get("gaps") or archive_state.get("schema_version"))
    worker_sessions = _collect_worker_session_dirs(root)
    worker_stats_by_id: dict[str, dict[str, Any]] = {}

    retained_in = 0
    retained_out = 0
    retained_cached = 0
    retained_cw = 0
    retained_reasoning = 0
    comp_in = 0
    comp_out = 0
    comp_tokens = 0
    failed_exact_in = 0
    failed_exact_out = 0
    failed_est_in = 0
    failed_est_out = 0
    waste_tokens = 0
    total_tokens = 0
    total_fuse_charge = 0
    turn_attempts_ok = 0
    compaction_attempts_ok = 0
    failed_attempts = 0
    attempts_total = 0
    exact_usage_attempts = 0
    failed_exact_attempts = 0
    usage_estimated_attempts = 0
    failed_no_usage_attempts = 0
    unknown_usage_attempts = 0
    confirmed_zero_attempts = 0
    missing_ok_usage_attempts = 0
    direct_cost_sum = 0.0
    direct_cost_attempts = 0
    missing_cost_attempts = 0
    subscription_attempts = 0
    oc_list_cost_sum = 0.0
    oc_list_cost_present = False
    oc_allowance_sum = 0.0
    oc_allowance_present = False
    turn_llm_ms = 0
    compaction_llm_ms = 0
    logical_llm_ms = 0
    failed_request_ms = 0
    cancelled_request_ms = 0
    retry_wait_sum = 0
    retry_wait_unknown = False
    comp_t1 = 0
    comp_t2 = 0
    pf_conflicts_from_receipts = 0
    git_conflicts_from_receipts = 0
    tool_calls_by_name: dict[str, int] = {}
    tool_exec_ms_by_name: dict[str, int] = {}

    for wid, db_path in worker_sessions:
        ws = _analyze_worker_session(
            db_path,
            arm=arm,
            worker_id=wid,
            step_index=step_index,
            force_host_rpc_mode=cfg_is_host_rpc,
            archive_state=archive_state,
        )
        worker_stats_by_id[wid] = ws
        u: SessionUsageSummary = ws["usage"]
        tr: dict[str, Any] = ws["traceability"]

        retained_in += u.retained_input_tokens
        retained_out += u.retained_output_tokens
        retained_cached += u.retained_cached_tokens
        retained_cw += u.retained_cache_write_tokens
        retained_reasoning += u.retained_reasoning_tokens
        comp_in += u.compaction_input_tokens
        comp_out += u.compaction_output_tokens
        comp_tokens += u.compaction_tokens
        failed_exact_in += u.failed_exact_input_tokens
        failed_exact_out += u.failed_exact_output_tokens
        failed_est_in += u.failed_estimated_input_tokens
        failed_est_out += u.failed_estimated_output_tokens
        waste_tokens += u.waste_tokens
        total_tokens += u.total_tokens
        total_fuse_charge += u.total_fuse_charge
        turn_attempts_ok += u.turn_attempts_ok
        compaction_attempts_ok += u.compaction_attempts
        failed_attempts += u.failed_attempts
        attempts_total += u.attempts_total
        exact_usage_attempts += u.exact_usage_attempts
        failed_exact_attempts += u.failed_exact_attempts
        usage_estimated_attempts += u.usage_estimated_attempts
        failed_no_usage_attempts += u.failed_no_usage_attempts
        unknown_usage_attempts += u.unknown_usage_attempts
        confirmed_zero_attempts += u.confirmed_zero_attempts
        missing_ok_usage_attempts += u.missing_ok_usage_attempts

        if u.billed_cost_usd is not None and u.direct_cost_attempts > 0:
            direct_cost_sum += u.billed_cost_usd
        direct_cost_attempts += u.direct_cost_attempts
        missing_cost_attempts += u.missing_cost_attempts
        subscription_attempts += u.subscription_attempts
        if u.opencode_list_cost_usd is not None:
            oc_list_cost_sum += u.opencode_list_cost_usd
            oc_list_cost_present = True
        if u.opencode_allowance_usd is not None:
            oc_allowance_sum += u.opencode_allowance_usd
            oc_allowance_present = True

        turn_llm_ms += u.turn_llm_ms
        compaction_llm_ms += u.compaction_llm_ms
        logical_llm_ms += u.logical_llm_ms
        failed_request_ms += u.failed_request_ms
        cancelled_request_ms += u.cancelled_request_ms
        if u.retry_wait_ms is None:
            retry_wait_unknown = True
        else:
            retry_wait_sum += u.retry_wait_ms

        comp_t1 += ws["compaction_tier1_count"]
        comp_t2 += ws["compaction_tier2_count"]
        pf_conflicts_from_receipts += ws["pf_conflicts"]
        git_conflicts_from_receipts += ws["git_conflicts"]
        for k, v in (tr.get("tool_calls_by_name") or {}).items():
            tool_calls_by_name[k] = tool_calls_by_name.get(k, 0) + int(v)
        for k, v in (tr.get("tool_exec_ms_by_name") or {}).items():
            tool_exec_ms_by_name[k] = tool_exec_ms_by_name.get(k, 0) + int(v)

    step_cli = _aggregate_team_cli_metrics(
        worker_stats_by_id,
        expected_worker_ids=expected_worker_ids,
        run_cfg=run_cfg,
        step_index=step_index,
        archive_state=archive_state,
    )

    present_worker_ids = set(worker_stats_by_id.keys())
    all_expected_sessions_present = (
        len(present_worker_ids) >= workers_count
        and all(wid in present_worker_ids for wid in expected_worker_ids)
    )

    exact_sum = retained_in + retained_out + comp_tokens + failed_exact_in + failed_exact_out
    est_sum = failed_est_in + failed_est_out
    total_tokens_exact = exact_sum if exact_usage_attempts > 0 else None
    total_tokens_with_estimated = (
        (exact_sum + est_sum) if (exact_usage_attempts > 0 or usage_estimated_attempts > 0) else None
    )
    usage_complete = (
        attempts_total > 0
        and all_expected_sessions_present
        and unknown_usage_attempts == 0
        and usage_estimated_attempts == 0
        and missing_ok_usage_attempts == 0
    )
    total_tokens_complete = total_tokens_exact if usage_complete else None
    cost_complete = (
        usage_complete
        and subscription_attempts == 0
        and missing_cost_attempts == 0
        and direct_cost_attempts > 0
        and all(
            worker_stats_by_id[wid]["usage"].cost_complete
            or worker_stats_by_id[wid]["usage"].attempts_total
            == worker_stats_by_id[wid]["usage"].confirmed_zero_attempts
            for wid in worker_stats_by_id
        )
    )
    billed_cost_usd = round(direct_cost_sum, 6) if cost_complete else None
    opencode_list_cost_usd = round(oc_list_cost_sum, 6) if oc_list_cost_present else None
    opencode_allowance_usd = round(oc_allowance_sum, 6) if oc_allowance_present else None
    pricing_source: str | None = None
    if subscription_attempts > 0:
        pricing_source = "opencode_go_subscription"
    elif cost_complete:
        pricing_source = "provider_reported_usage_cost"
    retry_wait_ms: int | None = None if retry_wait_unknown else retry_wait_sum

    # Board collaboration counts partitioned by `board.sqlite3:events.step_index`.
    board_counts: dict[str, int] = {}
    board_conn = _open_ro_sqlite(root / BOARD_DB_FILENAME)
    if board_conn is not None:
        try:
            if _has_table(board_conn, "events"):
                ev_cols = {str(r[1]) for r in board_conn.execute("PRAGMA table_info(events)").fetchall()}
                if "step_index" in ev_cols:
                    for row in board_conn.execute(
                        "SELECT action, COUNT(*) AS cnt FROM events WHERE step_index = ? GROUP BY action",
                        (int(step_index),),
                    ):
                        board_counts[str(row["action"])] = int(row["cnt"])
        finally:
            board_conn.close()

    # Arm-symmetric trunk syncs / publishes / conflicts sliced by monotonic step watermarks.
    trunk_syncs = 0
    trunk_publishes = 0
    merge_conflicts = 0
    discard_total = 0
    discard_with_note = 0
    if arm == Arm.GIT:
        if isinstance(watermarks_start, Mapping) and "git_events_count" in watermarks_start:
            start_idx = max(0, int(watermarks_start.get("git_events_count") or 0))
            end_raw = watermarks_end.get("git_events_count") if isinstance(watermarks_end, Mapping) else None
            end_idx = int(end_raw) if isinstance(end_raw, int) and not isinstance(end_raw, bool) else None
            g_sync, g_pub, g_conf = _load_git_events(root, start_index=start_idx, end_index=end_idx)
            trunk_syncs = g_sync
            trunk_publishes = g_pub
            merge_conflicts = max(g_conf, git_conflicts_from_receipts)
        else:
            merge_conflicts = git_conflicts_from_receipts
    else:
        p_sync, p_pub, p_conf, discard_total, discard_with_note = _slice_pf_store_step_counts(
            root,
            watermarks_start=watermarks_start,
            watermarks_end=watermarks_end,
        )
        trunk_syncs = p_sync
        trunk_publishes = p_pub
        merge_conflicts = max(p_conf, pf_conflicts_from_receipts)

    all_wids = sorted(set(expected_worker_ids) | set(worker_stats_by_id.keys()))
    per_worker_rows: list[dict[str, Any]] = []
    for wid in all_wids:
        ws = worker_stats_by_id.get(wid)
        u = ws["usage"] if ws is not None else SessionUsageSummary()
        tr = ws["traceability"] if ws is not None else {}
        per_worker_rows.append(
            {
                "worker_id": wid,
                "session_present": wid in worker_stats_by_id,
                "attempts_total": u.attempts_total,
                "turn_attempts_ok": u.turn_attempts_ok,
                "compaction_attempts_ok": u.compaction_attempts,
                "failed_attempts": u.failed_attempts,
                "retained_input_tokens": u.retained_input_tokens,
                "retained_output_tokens": u.retained_output_tokens,
                "retained_cached_tokens": u.retained_cached_tokens,
                "retained_cache_write_tokens": u.retained_cache_write_tokens,
                "retained_reasoning_tokens": u.retained_reasoning_tokens,
                "compaction_tokens": u.compaction_tokens,
                "waste_tokens": u.waste_tokens,
                "total_tokens": u.total_tokens,
                "total_tokens_exact": u.total_tokens_exact,
                "total_tokens_with_estimated": u.total_tokens_with_estimated,
                "total_tokens_complete": u.total_tokens_complete,
                "usage_complete": u.usage_complete,
                "cost_complete": u.cost_complete,
                "billed_cost_usd": u.billed_cost_usd,
                "logical_llm_ms": u.logical_llm_ms,
                "failed_request_ms": u.failed_request_ms,
                "cancelled_request_ms": u.cancelled_request_ms,
                "tool_calls_total": int(tr.get("tool_calls_total", 0)),
                "tool_exec_ms_total": int(tr.get("tool_exec_ms_total", 0)),
            }
        )

    step_logs_dir = root / STEPS_DIRNAME / step_name / VERIFIER_DIRNAME / "logs"
    breakdown = parse_breakdown_json(step_logs_dir) if step_logs_dir.is_dir() else None

    cost_timing_dict: dict[str, Any] = {
        "retained_input_tokens": retained_in,
        "retained_output_tokens": retained_out,
        "retained_cached_tokens": retained_cached,
        "retained_cache_write_tokens": retained_cw,
        "retained_reasoning_tokens": retained_reasoning,
        "compaction_input_tokens": comp_in,
        "compaction_output_tokens": comp_out,
        "compaction_tokens": comp_tokens,
        "failed_exact_input_tokens": failed_exact_in,
        "failed_exact_output_tokens": failed_exact_out,
        "failed_estimated_input_tokens": failed_est_in,
        "failed_estimated_output_tokens": failed_est_out,
        "waste_tokens": waste_tokens,
        "total_tokens": total_tokens,
        "total_tokens_exact": total_tokens_exact,
        "total_tokens_with_estimated": total_tokens_with_estimated,
        "total_tokens_complete": total_tokens_complete,
        "total_fuse_charge": total_fuse_charge,
        "attempts_total": attempts_total,
        "turn_attempts_ok": turn_attempts_ok,
        "compaction_attempts_ok": compaction_attempts_ok,
        "failed_attempts": failed_attempts,
        "failed_exact_attempts": failed_exact_attempts,
        "usage_estimated_attempts": usage_estimated_attempts,
        "failed_no_usage_attempts": failed_no_usage_attempts,
        "unknown_usage_attempts": unknown_usage_attempts,
        "confirmed_zero_attempts": confirmed_zero_attempts,
        "missing_ok_usage_attempts": missing_ok_usage_attempts,
        "usage_complete": usage_complete,
        "cost_complete": cost_complete,
        "billed_cost_usd": billed_cost_usd,
        "estimated_cost_usd": None,
        "subscription_billed_usd": None,
        "pricing_source": pricing_source,
        "opencode_list_cost_usd": opencode_list_cost_usd,
        "opencode_allowance_usd": opencode_allowance_usd,
        "turn_llm_ms": turn_llm_ms,
        "compaction_llm_ms": compaction_llm_ms,
        "logical_llm_ms": logical_llm_ms,
        "failed_request_ms": failed_request_ms,
        "cancelled_request_ms": cancelled_request_ms,
        "retry_wait_ms": retry_wait_ms,
        "agent_wall_clock_ms": max(0, int(agent_wall_clock_ms)),
        "verifier_duration_ms": max(0, int(verifier_duration_ms)),
        "tool_calls_total": sum(tool_calls_by_name.values()),
        "tool_exec_ms_total": sum(tool_exec_ms_by_name.values()),
        "tool_calls_by_name": dict(sorted(tool_calls_by_name.items())),
        "tool_exec_ms_by_name": dict(sorted(tool_exec_ms_by_name.items())),
        "cli_calls_by_family": step_cli["cli_calls_by_family"],
        "cli_exec_ms_by_family": step_cli["cli_exec_ms_by_family"],
        "cli_measurement_source": step_cli["cli_measurement_source"],
        "cli_measurement_version": step_cli["cli_measurement_version"],
        "cli_measurement_legacy": step_cli["cli_measurement_legacy"],
        "cli_coverage": step_cli["cli_coverage"],
        "compaction_tier1_count": comp_t1,
        "compaction_tier2_count": comp_t2,
    }
    collaboration_dict: dict[str, Any] = {
        "board_notes": board_counts.get("note", 0),
        "board_waits": board_counts.get("member_wait", 0),
        "board_readies": board_counts.get("member_ready", 0),
        "board_wakes": board_counts.get("wake", 0),
        "board_finalize_attempts": board_counts.get("finalize_attempt", 0),
        "board_finalize_success": board_counts.get("finalized", 0),
        "verifier_assignments": board_counts.get("verifier_assigned", 0),
        "verifier_revocations": board_counts.get("verifier_revoked", 0),
        "all_waiting_breaks": board_counts.get("all_waiting_break", 0),
        "trunk_syncs": trunk_syncs,
        "trunk_publishes": trunk_publishes,
        "merge_conflicts": merge_conflicts,
        "discard_total": discard_total if arm == Arm.PF else 0,
        "discard_with_note": discard_with_note if arm == Arm.PF else 0,
    }
    payload: dict[str, Any] = {
        "cost_timing": cost_timing_dict,
        "collaboration": collaboration_dict,
        "per_worker": per_worker_rows,
        "cli_integrity_warnings": [w.to_dict() for w in step_cli["warnings"]],
    }
    if breakdown is not None:
        payload["breakdown"] = breakdown
    return payload


def _enrich_multi_step_summary(
    run_dir: Path,
    multi_step_summary: dict[str, Any],
    *,
    state: RunState,
    expected_worker_ids: Sequence[str],
) -> dict[str, Any]:
    """Ensure every step record in `multi_step_summary` carries fresh per-step accounting & optional breakdown."""
    raw_steps = multi_step_summary.get("steps")
    if not isinstance(raw_steps, list):
        return multi_step_summary

    chain_state = load_chain_state(run_dir)
    chain_steps_meta = chain_state.get("steps") if isinstance(chain_state.get("steps"), dict) else {}

    enriched_steps: list[dict[str, Any]] = []
    for raw_rec in raw_steps:
        if not isinstance(raw_rec, Mapping):
            continue
        rec = dict(raw_rec)
        step_idx = rec.get("step_index")
        step_nm = str(rec.get("step_name") or "")
        if isinstance(step_idx, int) and not isinstance(step_idx, bool) and step_idx >= 1 and step_nm:
            cs_entry = chain_steps_meta.get(str(step_idx))
            wm_start = cs_entry.get("watermarks_start") if isinstance(cs_entry, dict) else None
            wm_end = cs_entry.get("watermarks_end") if isinstance(cs_entry, dict) else None
            if isinstance(cs_entry, dict):
                cs_prep = cs_entry.get("workspace_prep")
                if isinstance(cs_prep, Mapping):
                    if "workspace_prep" not in rec:
                        rec["workspace_prep"] = {
                            "status": cs_prep.get("status"),
                            "generation": cs_prep.get("generation"),
                            "input_digest": cs_prep.get("input_digest"),
                            "target_baseline": cs_prep.get("target_baseline"),
                            "trunk_target_version": cs_prep.get("trunk_target_version"),
                            "trunk_committed": cs_prep.get("trunk_committed"),
                            "trunk_adopted": cs_prep.get("trunk_adopted"),
                            "trunk_advanced": cs_prep.get("trunk_advanced"),
                            "members": dict(cs_prep.get("members") or {}),
                        }
                    if "system_workspace_injection" not in rec and isinstance(
                        cs_prep.get("system_injection"), Mapping
                    ):
                        rec["system_workspace_injection"] = dict(cs_prep["system_injection"])
            acc = collect_step_accounting(
                run_dir,
                arm=state.arm,
                workers_count=state.workers_count,
                expected_worker_ids=expected_worker_ids,
                step_index=step_idx,
                step_name=step_nm,
                agent_wall_clock_ms=int(rec.get("agent_wall_clock_ms") or 0),
                verifier_duration_ms=int(rec.get("duration_ms") or 0),
                watermarks_start=wm_start,
                watermarks_end=wm_end,
            )
            rec["cost_timing"] = acc["cost_timing"]
            rec["collaboration"] = acc["collaboration"]
            rec["per_worker"] = acc["per_worker"]
            if "breakdown" in acc:
                rec["breakdown"] = acc["breakdown"]
            elif isinstance(rec.get("reward_details"), Mapping) and isinstance(
                rec["reward_details"].get("breakdown"), Mapping
            ):
                rec["breakdown"] = dict(rec["reward_details"]["breakdown"])
        enriched_steps.append(rec)

    out = dict(multi_step_summary)
    out["steps"] = enriched_steps
    return out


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
    multi_step_summary: Mapping[str, Any] | None = None,
) -> SummaryMetrics:
    """Compute and return the complete 4-group `SummaryMetrics` ledger for `run_dir`."""
    root = Path(run_dir).resolve()
    state = run_state
    if state is None:
        state_path = root / RUN_STATE_FILENAME
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing {RUN_STATE_FILENAME} under {root}")
        state = RunState.from_json(state_path.read_text(encoding="utf-8"))

    run_cfg = load_run_config(root)

    # Group 1: Outcome (+ optional Multi-step-SWE chain summary)
    receipt_rebuild_warnings: list[IntegrityWarning] = []
    if isinstance(multi_step_summary, Mapping):
        resolved_multi_step: dict[str, Any] | None = dict(multi_step_summary)
    else:
        resolved_multi_step, receipt_rebuild_warnings = _load_offline_multi_step_summary(root)
    cap_reached = state.status == RunStatus.CAP_REACHED
    outcome = _compute_outcome_metrics(
        root,
        verification=verification,
        cap_reached=cap_reached,
        multi_step_summary=resolved_multi_step,
    )

    # Read board.sqlite3 (read-only), branching by schema_version (`pf.board.v1` vs `pf.board.v2`).
    board_conn = _open_ro_sqlite(root / BOARD_DB_FILENAME)
    board_counts: dict[str, int] = {}
    board_status_calls = 0
    is_free_board = False
    effective_board_dones = 0
    avg_task_duration_ms: float | None = None
    board_trace: dict[str, Any] = collect_board_traceability(board_conn)
    if board_conn is not None:
        try:
            if _has_table(board_conn, "meta"):
                sv_row = board_conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
                pm_row = board_conn.execute("SELECT value FROM meta WHERE key = 'protocol_mode'").fetchone()
                sv = str(sv_row["value"]).strip() if sv_row is not None else ""
                pm = str(pm_row["value"]).strip() if pm_row is not None else ""
                is_free_board = sv == BOARD_SCHEMA_VERSION_V2 or pm == str(BoardProtocol.FREE_COLLAB)
                sc_row = board_conn.execute("SELECT value FROM meta WHERE key = 'status_calls_count'").fetchone()
                if sc_row is not None and str(sc_row["value"]).strip().isdigit():
                    board_status_calls = int(str(sc_row["value"]).strip())
            if _has_table(board_conn, "events"):
                for row in board_conn.execute("SELECT action, COUNT(*) AS cnt FROM events GROUP BY action"):
                    board_counts[str(row["action"])] = int(row["cnt"])
            if not is_free_board and _has_table(board_conn, "tasks"):
                effective_board_dones = _count_effective_board_dones(board_conn)
                avg_task_duration_ms = _compute_avg_task_duration_ms(board_conn)
        finally:
            board_conn.close()

    # Aggregate across all worker session archives.
    retained_in = 0
    retained_out = 0
    retained_cached = 0
    retained_cw = 0
    retained_cw_30m = 0
    retained_cw_12h = 0
    retained_uncached_in = 0
    retained_reg_uncached_in = 0
    retained_reasoning = 0
    retained_visible_out = 0
    comp_in = 0
    comp_out = 0
    comp_cached = 0
    comp_cw = 0
    comp_reasoning = 0
    comp_tokens = 0
    failed_exact_in = 0
    failed_exact_out = 0
    failed_exact_cached = 0
    failed_exact_reasoning = 0
    failed_est_in = 0
    failed_est_out = 0
    waste_tokens = 0
    total_tokens = 0
    total_fuse_charge = 0
    turn_attempts_ok = 0
    compaction_attempts_ok = 0
    failed_attempts = 0
    attempts_total = 0
    exact_usage_attempts = 0
    failed_exact_attempts = 0
    usage_estimated_attempts = 0
    failed_no_usage_attempts = 0
    unknown_usage_attempts = 0
    confirmed_zero_attempts = 0
    missing_ok_usage_attempts = 0
    direct_cost_sum = 0.0
    direct_cost_attempts = 0
    missing_cost_attempts = 0
    subscription_attempts = 0
    oc_list_cost_sum = 0.0
    oc_list_cost_present = False
    oc_allowance_sum = 0.0
    oc_allowance_present = False
    turn_llm_ms = 0
    compaction_llm_ms = 0
    logical_llm_ms = 0
    failed_request_ms = 0
    cancelled_request_ms = 0
    retry_wait_sum = 0
    retry_wait_unknown = False

    pf_syncs = 0
    pf_conflicts_from_receipts = 0
    git_conflicts_from_receipts = 0
    stale_artifacts_notices = 0
    stale_tests_notices = 0
    comp_t1 = 0
    comp_t2 = 0
    worker_warnings: list[IntegrityWarning] = []

    observed_models_set: set[str] = set()
    observed_fps_set: set[str] = set()
    observed_tiers_set: set[str] = set()
    retry_counts_by_code: dict[str, int] = {}
    rate_limit_429_count = 0

    tool_calls_by_name: dict[str, int] = {}
    tool_exec_ms_by_name: dict[str, int] = {}
    all_cli_invocations: list[dict[str, Any]] = []
    receipt_pf_context_index: dict[tuple[str, str, str], str] = {}
    session_archives_meta: list[dict[str, Any]] = []

    archive_state = load_cli_archive_state(root)
    cfg_is_host_rpc = (
        isinstance(run_cfg, dict)
        and run_cfg.get("cli_measurement_source") == CLI_MEASUREMENT_SOURCE_HOST_RPC
    ) or bool(archive_state.get("windows") or archive_state.get("gaps") or archive_state.get("schema_version"))
    worker_sessions = _collect_worker_session_dirs(root)
    worker_stats_by_id: dict[str, dict[str, Any]] = {}
    for wid, db_path in worker_sessions:
        ws = _analyze_worker_session(
            db_path,
            arm=state.arm,
            worker_id=wid,
            force_host_rpc_mode=cfg_is_host_rpc,
            archive_state=archive_state,
        )
        worker_stats_by_id[wid] = ws
        u: SessionUsageSummary = ws["usage"]
        tr: dict[str, Any] = ws["traceability"]

        retained_in += u.retained_input_tokens
        retained_out += u.retained_output_tokens
        retained_cached += u.retained_cached_tokens
        retained_cw += u.retained_cache_write_tokens
        retained_cw_30m += u.retained_cache_write_ttl_30m_tokens
        retained_cw_12h += u.retained_cache_write_ttl_12h_tokens
        retained_uncached_in += u.retained_uncached_input_tokens
        retained_reg_uncached_in += u.retained_regular_uncached_input_tokens
        retained_reasoning += u.retained_reasoning_tokens
        retained_visible_out += u.retained_visible_output_tokens
        comp_in += u.compaction_input_tokens
        comp_out += u.compaction_output_tokens
        comp_cached += u.compaction_cached_tokens
        comp_cw += u.compaction_cache_write_tokens
        comp_reasoning += u.compaction_reasoning_tokens
        comp_tokens += u.compaction_tokens
        failed_exact_in += u.failed_exact_input_tokens
        failed_exact_out += u.failed_exact_output_tokens
        failed_exact_cached += u.failed_exact_cached_tokens
        failed_exact_reasoning += u.failed_exact_reasoning_tokens
        failed_est_in += u.failed_estimated_input_tokens
        failed_est_out += u.failed_estimated_output_tokens
        waste_tokens += u.waste_tokens
        total_tokens += u.total_tokens
        total_fuse_charge += u.total_fuse_charge
        turn_attempts_ok += u.turn_attempts_ok
        compaction_attempts_ok += u.compaction_attempts
        failed_attempts += u.failed_attempts
        attempts_total += u.attempts_total
        exact_usage_attempts += u.exact_usage_attempts
        failed_exact_attempts += u.failed_exact_attempts
        usage_estimated_attempts += u.usage_estimated_attempts
        failed_no_usage_attempts += u.failed_no_usage_attempts
        unknown_usage_attempts += u.unknown_usage_attempts
        confirmed_zero_attempts += u.confirmed_zero_attempts
        missing_ok_usage_attempts += u.missing_ok_usage_attempts

        if u.billed_cost_usd is not None and u.direct_cost_attempts > 0:
            direct_cost_sum += u.billed_cost_usd
        direct_cost_attempts += u.direct_cost_attempts
        missing_cost_attempts += u.missing_cost_attempts
        subscription_attempts += u.subscription_attempts
        if u.opencode_list_cost_usd is not None:
            oc_list_cost_sum += u.opencode_list_cost_usd
            oc_list_cost_present = True
        if u.opencode_allowance_usd is not None:
            oc_allowance_sum += u.opencode_allowance_usd
            oc_allowance_present = True

        turn_llm_ms += u.turn_llm_ms
        compaction_llm_ms += u.compaction_llm_ms
        logical_llm_ms += u.logical_llm_ms
        failed_request_ms += u.failed_request_ms
        cancelled_request_ms += u.cancelled_request_ms
        if u.retry_wait_ms is None:
            retry_wait_unknown = True
        else:
            retry_wait_sum += u.retry_wait_ms

        observed_models_set.update(u.observed_models)
        observed_fps_set.update(u.observed_system_fingerprints)
        observed_tiers_set.update(u.observed_service_tiers)
        for code_k, cnt in u.retry_counts_by_code:
            retry_counts_by_code[code_k] = retry_counts_by_code.get(code_k, 0) + cnt
        rate_limit_429_count += u.rate_limit_429_count

        pf_syncs += ws["pf_syncs"]
        pf_conflicts_from_receipts += ws["pf_conflicts"]
        git_conflicts_from_receipts += ws["git_conflicts"]
        stale_artifacts_notices += ws["stale_artifacts_notices"]
        stale_tests_notices += ws["stale_tests_notices"]
        comp_t1 += ws["compaction_tier1_count"]
        comp_t2 += ws["compaction_tier2_count"]
        worker_warnings.extend(ws["integrity_warnings"])

        for k, v in (tr.get("tool_calls_by_name") or {}).items():
            tool_calls_by_name[k] = tool_calls_by_name.get(k, 0) + int(v)
        for k, v in (tr.get("tool_exec_ms_by_name") or {}).items():
            tool_exec_ms_by_name[k] = tool_exec_ms_by_name.get(k, 0) + int(v)
        all_cli_invocations.extend(tr.get("cli_invocations") or ())
        receipt_pf_context_index.update(tr.get("pf_context_index") or {})
        session_archives_meta.append(
            {
                "worker_id": wid,
                "db_path": tr.get("db_path"),
                "present": bool(tr.get("present")),
                "attempts_count": int(tr.get("attempts_count", 0)),
                "distinct_body_hashes": int(tr.get("distinct_body_hashes", 0)),
                "resolved_body_attempts": int(tr.get("resolved_body_attempts", 0)),
                "unresolved_body_attempts": int(tr.get("unresolved_body_attempts", 0)),
                "all_attempts_have_body": bool(tr.get("all_attempts_have_body")),
                "body_entries_count": int(tr.get("body_entries_count", 0)),
                "body_messages_count": int(tr.get("body_messages_count", 0)),
                "receipts_count": int(tr.get("receipts_count", 0)),
                "distinct_logical_ids": int(tr.get("distinct_logical_ids", 0)),
                "error_receipts": int(tr.get("error_receipts", 0)),
                "events_count": int(tr.get("events_count", 0)),
            }
        )

    # Verify all expected workers have readable session archives (blank-when-missing invariant).
    expected_worker_ids: list[str] = (
        [w.worker_id for w in state.workers]
        if state.workers
        else [f"w{i}" for i in range(1, state.workers_count + 1)]
    )
    present_worker_ids = set(worker_stats_by_id.keys())
    all_expected_sessions_present = (
        len(present_worker_ids) >= state.workers_count
        and all(wid in present_worker_ids for wid in expected_worker_ids)
    )
    team_cli = _aggregate_team_cli_metrics(
        worker_stats_by_id,
        expected_worker_ids=expected_worker_ids,
        run_cfg=run_cfg,
        step_index=None,
        archive_state=archive_state,
    )
    worker_warnings.extend(team_cli["warnings"])

    # Team-level deduplicated token & billing completeness (TB4-R3-1.1 §2.2–2.3)
    exact_sum = retained_in + retained_out + comp_tokens + failed_exact_in + failed_exact_out
    est_sum = failed_est_in + failed_est_out
    total_tokens_exact = exact_sum if exact_usage_attempts > 0 else None
    total_tokens_with_estimated = (
        (exact_sum + est_sum) if (exact_usage_attempts > 0 or usage_estimated_attempts > 0) else None
    )
    usage_complete = (
        attempts_total > 0
        and all_expected_sessions_present
        and unknown_usage_attempts == 0
        and usage_estimated_attempts == 0
        and missing_ok_usage_attempts == 0
    )
    total_tokens_complete = total_tokens_exact if usage_complete else None
    cost_complete = (
        usage_complete
        and subscription_attempts == 0
        and missing_cost_attempts == 0
        and direct_cost_attempts > 0
        and all(
            worker_stats_by_id[wid]["usage"].cost_complete
            or worker_stats_by_id[wid]["usage"].attempts_total == worker_stats_by_id[wid]["usage"].confirmed_zero_attempts
            for wid in worker_stats_by_id
        )
    )
    billed_cost_usd = round(direct_cost_sum, 6) if cost_complete else None
    opencode_list_cost_usd = round(oc_list_cost_sum, 6) if oc_list_cost_present else None
    opencode_allowance_usd = round(oc_allowance_sum, 6) if oc_allowance_present else None
    pricing_source: str | None = None
    if subscription_attempts > 0:
        pricing_source = "opencode_go_subscription"
    elif cost_complete:
        pricing_source = "provider_reported_usage_cost"
    retry_wait_ms: int | None = None if retry_wait_unknown else retry_wait_sum

    # Arm-specific collaboration, negative-experience facts, trunk provenance, and PF side-channel evidence.
    trunk_syncs = 0
    trunk_publishes = 0
    merge_conflicts = 0
    discard_total = 0
    discard_with_note = 0
    passive_notices_by_kind: dict[str, int] = {str(k): 0 for k in PassiveNoticeKind}
    pf_evidence: dict[str, Any] | None = None
    pf_trace_overhead_ms: int | None = None
    trunk_provenance: dict[str, Any] = {}

    if state.arm == Arm.GIT:
        git_events_syncs, git_events_publishes, git_events_conflicts = _load_git_events(root)
        trunk_syncs = git_events_syncs
        trunk_publishes = git_events_publishes
        merge_conflicts = max(git_events_conflicts, git_conflicts_from_receipts)
        stale_artifacts_notices = 0
        stale_tests_notices = 0
        trunk_provenance = collect_trunk_provenance(
            root,
            arm=state.arm,
            mode=state.mode,
            run_state=state,
            run_config=run_cfg,
            board_trace=board_trace,
            store_conn=None,
        )
    else:
        store_conn = _open_ro_sqlite(root / PF_STATE_DIRNAME / STORE_DB_FILENAME)
        has_sync_events_table = False
        has_conflict_events_table = False
        conflict_events_cnt = 0
        sync_conflict_cnt = 0
        live_pf_conflicts = 0
        try:
            if store_conn is not None:
                if _has_table(store_conn, "pf_stale_notice_events"):
                    row = store_conn.execute(
                        """
                        SELECT
                            SUM(CASE WHEN max_art > 0 THEN 1 ELSE 0 END) AS art_cnt,
                            SUM(CASE WHEN max_test > 0 THEN 1 ELSE 0 END) AS test_cnt
                        FROM (
                            SELECT
                                MAX(stale_artifacts_count) AS max_art,
                                MAX(stale_tests_count) AS max_test
                            FROM pf_stale_notice_events
                            GROUP BY session_id, COALESCE(NULLIF(attempt_id, ''), 'id:' || id)
                        )
                        """
                    ).fetchone()
                    stale_artifacts_notices = int(row["art_cnt"] or 0) if row is not None else 0
                    stale_tests_notices = int(row["test_cnt"] or 0) if row is not None else 0
                if _has_table(store_conn, "pf_sync_events"):
                    has_sync_events_table = True
                    trunk_syncs = int(
                        store_conn.execute(
                            "SELECT COUNT(*) FROM pf_sync_events WHERE state IN ('synced', 'conflict')"
                        ).fetchone()[0]
                    )
                    sync_conflict_cnt = int(
                        store_conn.execute(
                            "SELECT COUNT(*) FROM pf_sync_events WHERE state = 'conflict'"
                        ).fetchone()[0]
                    )
                if _has_table(store_conn, "pf_conflict_events"):
                    has_conflict_events_table = True
                    conflict_events_cnt = int(
                        store_conn.execute("SELECT COUNT(*) FROM pf_conflict_events").fetchone()[0]
                    )
                if _has_table(store_conn, "publications"):
                    trunk_publishes = int(
                        store_conn.execute(
                            "SELECT COUNT(*) FROM publications WHERE id > 1 AND session IS NOT NULL"
                        ).fetchone()[0]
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
                if _has_table(store_conn, "pf_conflicts"):
                    live_pf_conflicts = int(store_conn.execute("SELECT COUNT(*) FROM pf_conflicts").fetchone()[0])

            pf_evidence = collect_pf_side_channel_evidence(
                store_conn,
                receipt_pf_context_index=receipt_pf_context_index,
            )
            pf_trace_overhead_ms = pf_evidence.get("pf_trace_overhead_ms")
            trunk_provenance = collect_trunk_provenance(
                root,
                arm=state.arm,
                mode=state.mode,
                run_state=state,
                run_config=run_cfg,
                board_trace=board_trace,
                store_conn=store_conn,
            )
        finally:
            if store_conn is not None:
                store_conn.close()
        if not has_sync_events_table:
            trunk_syncs = pf_syncs
        if has_conflict_events_table or has_sync_events_table:
            merge_conflicts = max(conflict_events_cnt, sync_conflict_cnt, pf_conflicts_from_receipts)
        else:
            merge_conflicts = max(pf_conflicts_from_receipts, 1 if live_pf_conflicts > 0 else 0)

    # DEF-1.1-01: Prefer accumulated active wall clock over calendar span when recomputed offline.
    s_ts = _parse_iso_ts(state.started_at)
    e_ts = _parse_iso_ts(state.ended_at or state.updated_at)
    calendar_span_ms: int | None = (
        max(0, round((e_ts - s_ts) * 1000.0)) if (s_ts is not None and e_ts is not None) else None
    )
    if wall_clock_ms is not None:
        active_wall_clock_ms = max(0, int(wall_clock_ms))
    elif (
        isinstance(run_cfg, dict)
        and isinstance(run_cfg.get("accumulated_wall_ms"), (int, float))
        and not isinstance(run_cfg.get("accumulated_wall_ms"), bool)
    ):
        active_wall_clock_ms = max(0, round(float(run_cfg["accumulated_wall_ms"])))
    elif calendar_span_ms is not None:
        active_wall_clock_ms = calendar_span_ms
    else:
        active_wall_clock_ms = 0

    # Degraded / isolated member reconciliation across RunState and board.sqlite3
    state_workers_by_id = {w.worker_id: w for w in state.workers}
    board_members = board_trace.get("member_states") or {}
    isolation_reasons: dict[str, str] = dict(board_trace.get("isolation_reasons") or {})
    isolated_set: set[str] = set(state.isolated_workers) | set(board_trace.get("isolated_workers") or ())
    if state.workers_count > 1:
        for w in state.workers:
            if w.status == WorkerStatus.ISOLATED or (
                w.status == WorkerStatus.FAILED and state.status == RunStatus.COMPLETED
            ):
                isolated_set.add(w.worker_id)
                if w.worker_id not in isolation_reasons and w.pause_reason is not None:
                    isolation_reasons[w.worker_id] = str(w.pause_reason)
    isolated_workers = tuple(sorted(isolated_set))
    if state.workers_count == 1:
        degraded = False
        available_workers_count = 0 if state.status == RunStatus.FAILED else 1
    else:
        degraded = bool(state.degraded or len(isolated_workers) > 0)
        available_workers_count = (
            state.available_workers_count
            if (state.available_workers_count is not None and not isolated_workers)
            else max(0, state.workers_count - len(isolated_workers))
        )

    # Container / host CPU telemetry from run_config.json (never fabricated when absent)
    raw_ctr_cpu_map = (
        run_cfg.get("container_cpu_ms_by_worker")
        if isinstance(run_cfg, dict) and isinstance(run_cfg.get("container_cpu_ms_by_worker"), dict)
        else {}
    )
    ctr_cpu_by_worker: dict[str, int] = {}
    for k, v in raw_ctr_cpu_map.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            ctr_cpu_by_worker[str(k)] = max(0, round(float(v)))

    container_cpu_ms_total: int | None = None
    if (
        isinstance(run_cfg, dict)
        and isinstance(run_cfg.get("container_cpu_ms_total"), (int, float))
        and not isinstance(run_cfg.get("container_cpu_ms_total"), bool)
    ):
        container_cpu_ms_total = max(0, round(float(run_cfg["container_cpu_ms_total"])))
    elif ctr_cpu_by_worker:
        container_cpu_ms_total = sum(ctr_cpu_by_worker.values())

    host_runner_cpu_ms: int | None = None
    if (
        isinstance(run_cfg, dict)
        and isinstance(run_cfg.get("host_runner_cpu_ms"), (int, float))
        and not isinstance(run_cfg.get("host_runner_cpu_ms"), bool)
    ):
        host_runner_cpu_ms = max(0, round(float(run_cfg["host_runner_cpu_ms"])))

    total_cpu_ms: int | None = (
        (container_cpu_ms_total + host_runner_cpu_ms)
        if (container_cpu_ms_total is not None and host_runner_cpu_ms is not None)
        else None
    )

    # Per-worker objective breakdown
    all_worker_ids = sorted(set(expected_worker_ids) | set(worker_stats_by_id.keys()) | set(board_members.keys()))
    per_worker_rows: list[dict[str, Any]] = []
    total_worker_active_ms = 0
    for wid in all_worker_ids:
        ws = worker_stats_by_id.get(wid)
        u = ws["usage"] if ws is not None else SessionUsageSummary()
        tr = ws["traceability"] if ws is not None else {}
        w_snap = state_workers_by_id.get(wid)
        b_mem = board_members.get(wid) if isinstance(board_members, dict) else None
        tool_exec_ms = int(tr.get("tool_exec_ms_total", 0))
        active_ms = u.logical_llm_ms + u.failed_request_ms + u.cancelled_request_ms + tool_exec_ms
        total_worker_active_ms += active_ms
        per_worker_rows.append(
            {
                "worker_id": wid,
                "session_id": w_snap.session_id if w_snap is not None else wid,
                "status": str(w_snap.status) if w_snap is not None else None,
                "logical_state": (
                    (b_mem.get("state") if isinstance(b_mem, dict) else None)
                    or (w_snap.logical_state if w_snap is not None else None)
                ),
                "isolated": wid in isolated_set,
                "isolated_reason": isolation_reasons.get(wid),
                "session_present": wid in worker_stats_by_id,
                "turns": max(w_snap.turns if w_snap is not None else 0, ws["checkpoint_turns"] if ws else 0),
                "turn_attempts_ok": u.turn_attempts_ok,
                "compaction_attempts_ok": u.compaction_attempts,
                "failed_attempts": u.failed_attempts,
                "retained_input_tokens": u.retained_input_tokens,
                "retained_cached_tokens": u.retained_cached_tokens,
                "retained_cache_write_tokens": u.retained_cache_write_tokens,
                "retained_output_tokens": u.retained_output_tokens,
                "retained_reasoning_tokens": u.retained_reasoning_tokens,
                "compaction_tokens": u.compaction_tokens,
                "failed_exact_tokens": u.failed_exact_input_tokens + u.failed_exact_output_tokens,
                "failed_estimated_tokens": u.failed_estimated_input_tokens + u.failed_estimated_output_tokens,
                "total_tokens": u.total_tokens,
                "total_tokens_exact": u.total_tokens_exact,
                "total_tokens_with_estimated": u.total_tokens_with_estimated,
                "total_tokens_complete": u.total_tokens_complete,
                "usage_complete": u.usage_complete,
                "cost_complete": u.cost_complete,
                "billed_cost_usd": u.billed_cost_usd,
                "opencode_list_cost_usd": u.opencode_list_cost_usd,
                "opencode_allowance_usd": u.opencode_allowance_usd,
                "unknown_usage_attempts": u.unknown_usage_attempts,
                "usage_estimated_attempts": u.usage_estimated_attempts,
                "missing_ok_usage_attempts": u.missing_ok_usage_attempts,
                "logical_llm_ms": u.logical_llm_ms,
                "failed_request_ms": u.failed_request_ms,
                "cancelled_request_ms": u.cancelled_request_ms,
                "retry_wait_ms": u.retry_wait_ms,
                "tool_calls_total": int(tr.get("tool_calls_total", 0)),
                "tool_exec_ms_total": tool_exec_ms,
                "active_ms": active_ms,
                "container_cpu_ms": ctr_cpu_by_worker.get(wid),
                "observed_models": list(u.observed_models),
                "retry_counts_by_code": dict(u.retry_counts_by_code),
                "compaction_tier1_count": ws["compaction_tier1_count"] if ws else 0,
                "compaction_tier2_count": ws["compaction_tier2_count"] if ws else 0,
                "ready_trunk_version": (
                    (b_mem.get("ready_trunk_version") if isinstance(b_mem, dict) else None)
                    or (w_snap.ready_trunk_version if w_snap is not None else None)
                ),
            }
        )

    llm_concurrency: float | None = (
        round(logical_llm_ms / active_wall_clock_ms, 4) if active_wall_clock_ms > 0 else None
    )
    effective_worker_concurrency: float | None = (
        round(total_worker_active_ms / active_wall_clock_ms, 4) if active_wall_clock_ms > 0 else None
    )

    storage_bytes = collect_storage_bytes(root, arm=state.arm)

    cost_timing = CostTimingMetrics(
        retained_input_tokens=retained_in,
        retained_output_tokens=retained_out,
        retained_cached_tokens=retained_cached,
        retained_reasoning_tokens=retained_reasoning,
        compaction_tokens=comp_tokens,
        waste_tokens=waste_tokens,
        total_tokens=total_tokens,
        logical_llm_ms=logical_llm_ms,
        wall_clock_ms=active_wall_clock_ms,
        avg_task_duration_ms=avg_task_duration_ms,
        retained_cache_write_tokens=retained_cw,
        retained_cache_write_ttl_30m_tokens=retained_cw_30m,
        retained_cache_write_ttl_12h_tokens=retained_cw_12h,
        retained_uncached_input_tokens=retained_uncached_in,
        retained_regular_uncached_input_tokens=retained_reg_uncached_in,
        retained_visible_output_tokens=retained_visible_out,
        compaction_input_tokens=comp_in,
        compaction_output_tokens=comp_out,
        compaction_cached_tokens=comp_cached,
        compaction_cache_write_tokens=comp_cw,
        compaction_reasoning_tokens=comp_reasoning,
        failed_exact_input_tokens=failed_exact_in,
        failed_exact_output_tokens=failed_exact_out,
        failed_exact_cached_tokens=failed_exact_cached,
        failed_exact_reasoning_tokens=failed_exact_reasoning,
        failed_estimated_input_tokens=failed_est_in,
        failed_estimated_output_tokens=failed_est_out,
        total_tokens_exact=total_tokens_exact,
        total_tokens_with_estimated=total_tokens_with_estimated,
        total_tokens_complete=total_tokens_complete,
        total_fuse_charge=total_fuse_charge,
        turn_attempts_ok=turn_attempts_ok,
        compaction_attempts_ok=compaction_attempts_ok,
        failed_attempts=failed_attempts,
        failed_exact_attempts=failed_exact_attempts,
        usage_estimated_attempts=usage_estimated_attempts,
        failed_no_usage_attempts=failed_no_usage_attempts,
        unknown_usage_attempts=unknown_usage_attempts,
        confirmed_zero_attempts=confirmed_zero_attempts,
        missing_ok_usage_attempts=missing_ok_usage_attempts,
        usage_complete=usage_complete,
        cost_complete=cost_complete,
        billed_cost_usd=billed_cost_usd,
        estimated_cost_usd=None,
        subscription_billed_usd=None,
        pricing_source=pricing_source,
        opencode_list_cost_usd=opencode_list_cost_usd,
        opencode_allowance_usd=opencode_allowance_usd,
        active_wall_clock_ms=active_wall_clock_ms,
        calendar_span_ms=calendar_span_ms,
        turn_llm_ms=turn_llm_ms,
        compaction_llm_ms=compaction_llm_ms,
        failed_request_ms=failed_request_ms,
        cancelled_request_ms=cancelled_request_ms,
        retry_wait_ms=retry_wait_ms,
        llm_concurrency=llm_concurrency,
        effective_worker_concurrency=effective_worker_concurrency,
        container_cpu_ms_total=container_cpu_ms_total,
        host_runner_cpu_ms=host_runner_cpu_ms,
        total_cpu_ms=total_cpu_ms,
        tool_calls_total=sum(tool_calls_by_name.values()),
        tool_exec_ms_total=sum(tool_exec_ms_by_name.values()),
        tool_calls_by_name=dict(sorted(tool_calls_by_name.items())),
        tool_exec_ms_by_name=dict(sorted(tool_exec_ms_by_name.items())),
        cli_calls_by_family=team_cli["cli_calls_by_family"],
        cli_exec_ms_by_family=team_cli["cli_exec_ms_by_family"],
        cli_measurement_source=team_cli["cli_measurement_source"],
        cli_measurement_version=team_cli["cli_measurement_version"],
        cli_measurement_legacy=team_cli["cli_measurement_legacy"],
        cli_coverage=team_cli["cli_coverage"],
        pf_trace_overhead_ms=pf_trace_overhead_ms if state.arm == Arm.PF else None,
        retry_counts_by_code=dict(sorted(retry_counts_by_code.items())),
        rate_limit_429_count=rate_limit_429_count,
        storage_bytes=storage_bytes,
    )

    collaboration = CollaborationMetrics(
        board_posts=0 if is_free_board else board_counts.get("post", 0),
        board_claims=0 if is_free_board else board_counts.get("claim", 0),
        board_dones=0 if is_free_board else effective_board_dones,
        board_releases=0 if is_free_board else board_counts.get("release", 0),
        board_notes=board_counts.get("note", 0),
        board_status_calls=board_status_calls if is_free_board else 0,
        board_waits=board_counts.get("member_wait", 0) if is_free_board else 0,
        board_readies=board_counts.get("member_ready", 0) if is_free_board else 0,
        board_wakes=board_counts.get("wake", 0) if is_free_board else 0,
        board_finalize_attempts=board_counts.get("finalize_attempt", 0) if is_free_board else 0,
        board_finalize_success=board_counts.get("finalized", 0) if is_free_board else 0,
        verifier_assignments=board_counts.get("verifier_assigned", 0) if is_free_board else 0,
        verifier_revocations=board_counts.get("verifier_revoked", 0) if is_free_board else 0,
        all_waiting_breaks=board_counts.get("all_waiting_break", 0) if is_free_board else 0,
        trunk_syncs=trunk_syncs,
        trunk_publishes=trunk_publishes,
        merge_conflicts=merge_conflicts,
    )

    artifact_freshness = ArtifactFreshnessMetrics(
        stale_artifacts_notices=stale_artifacts_notices,
        stale_tests_notices=stale_tests_notices,
    )

    negative_exp_compaction = NegativeExpCompactionMetrics(
        discard_total=discard_total,
        discard_with_note=discard_with_note,
        passive_notices_by_kind=passive_notices_by_kind,
        compaction_tier1_count=comp_t1,
        compaction_tier2_count=comp_t2,
    )

    merged_warnings: list[IntegrityWarning] = list(state.warnings)
    seen_warning_keys = {(w.code, w.message, w.expected, w.actual) for w in merged_warnings}
    for w in (*worker_warnings, *receipt_rebuild_warnings, *extra_warnings):
        k = (w.code, w.message, w.expected, w.actual)
        if k not in seen_warning_keys:
            merged_warnings.append(w)
            seen_warning_keys.add(k)

    # Pairing, batch, version-drift, resume, and host-load metadata
    git_dirty = bool(
        state.git_dirty
        or (isinstance(run_cfg, dict) and bool(run_cfg.get("git_dirty")))
        or any(w.code == "git_dirty" for w in merged_warnings)
    )
    seg_commits_raw: list[str] = []
    if isinstance(run_cfg, dict) and isinstance(run_cfg.get("segment_commits"), list):
        seg_commits_raw = [str(c) for c in run_cfg["segment_commits"] if isinstance(c, str) and c]
    elif state.segment_commits:
        seg_commits_raw = list(state.segment_commits)
    elif state.git_commit_short:
        seg_commits_raw = [state.git_commit_short]
    if state.git_commit_short and (not seg_commits_raw or seg_commits_raw[-1] != state.git_commit_short):
        seg_commits_raw.append(state.git_commit_short)
    distinct_commits = {c for c in seg_commits_raw if c and c != "unknown"}
    version_drift = bool(
        state.version_drift
        or (isinstance(run_cfg, dict) and bool(run_cfg.get("version_drift")))
        or git_dirty
        or len(distinct_commits) > 1
        or any(w.code in ("git_commit_drift", "git_dirty") for w in merged_warnings)
    )

    resume_count = max(
        int(state.resume_count),
        int(run_cfg.get("resume_count", 0))
        if isinstance(run_cfg, dict) and isinstance(run_cfg.get("resume_count"), int)
        else 0,
    )
    resumed = bool(state.resumed or (isinstance(run_cfg, dict) and bool(run_cfg.get("resumed"))) or resume_count > 0)
    hold_count = max(
        int(state.hold_count),
        int(run_cfg.get("hold_count", 0))
        if isinstance(run_cfg, dict) and isinstance(run_cfg.get("hold_count"), int)
        else 0,
    )

    is_single = state.mode == RunMode.SINGLE or state.workers_count == 1
    board_protocol = None if is_single else (board_trace.get("protocol") or state.board_protocol)

    host_load_start = (
        dict(run_cfg["host_load_start"])
        if isinstance(run_cfg, dict) and isinstance(run_cfg.get("host_load_start"), dict)
        else None
    )
    host_load_end = (
        dict(run_cfg["host_load_end"])
        if isinstance(run_cfg, dict) and isinstance(run_cfg.get("host_load_end"), dict)
        else None
    )

    traceability: dict[str, Any] = {
        "session_archives": session_archives_meta,
        "all_expected_sessions_present": all_expected_sessions_present,
        "all_attempts_have_body": bool(
            session_archives_meta
            and all_expected_sessions_present
            and all(
                bool(sa["all_attempts_have_body"]) or int(sa["attempts_count"]) == 0
                for sa in session_archives_meta
            )
            and attempts_total > 0
        ),
        "cli_measurement_source": team_cli["cli_measurement_source"],
        "cli_measurement_version": team_cli["cli_measurement_version"],
        "cli_measurement_legacy": team_cli["cli_measurement_legacy"],
        "cli_coverage": team_cli["cli_coverage"],
        "cli_invocations": all_cli_invocations,
        "board_anchors": {
            "present": bool(board_trace.get("present")),
            "protocol": board_trace.get("protocol"),
            "notes_count": int(board_trace.get("notes_count", 0)),
            "events_count": int(board_trace.get("events_count", 0)),
            "finalized": bool(board_trace.get("finalized")),
            "final_acceptance_epoch": board_trace.get("final_acceptance_epoch"),
            "notes": list(board_trace.get("notes") or ()),
        },
    }

    agent_allow_internet = _opt_bool_field(run_cfg, "agent_allow_internet")
    if agent_allow_internet is None:
        agent_allow_internet = _opt_bool_field(run_cfg, "allow_internet")
    verifier_allow_internet = _opt_bool_field(run_cfg, "verifier_allow_internet")

    if isinstance(resolved_multi_step, dict):
        resolved_multi_step = _enrich_multi_step_summary(
            root,
            resolved_multi_step,
            state=state,
            expected_worker_ids=expected_worker_ids,
        )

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
        comparison_unit_id=state.comparison_unit_id or _opt_str_field(run_cfg, "comparison_unit_id"),
        model_batch_id=state.model_batch_id or _opt_str_field(run_cfg, "model_batch_id"),
        order_seed=state.order_seed or _opt_str_field(run_cfg, "order_seed"),
        order_slot=state.order_slot if state.order_slot is not None else _opt_int_field(run_cfg, "order_slot"),
        run_kind=normalize_run_kind(state.run_kind or _opt_str_field(run_cfg, "run_kind") or str(RunKind.PRIMARY)),
        repeat_idx=(
            state.repeat_idx
            if state.repeat_idx is not None
            else (_opt_int_field(run_cfg, "repeat_idx") or 1)
        ),
        parent_unit_id=state.parent_unit_id or _opt_str_field(run_cfg, "parent_unit_id"),
        board_protocol=board_protocol,
        step_index=trunk_provenance.get("step_index"),
        step_name=trunk_provenance.get("step_name"),
        git_dirty=git_dirty,
        segment_commits=tuple(seg_commits_raw),
        version_drift=version_drift,
        resumed=resumed,
        resume_count=resume_count,
        hold_count=hold_count,
        degraded=degraded,
        available_workers_count=available_workers_count,
        isolated_workers=isolated_workers,
        isolation_reasons=isolation_reasons,
        endpoint=_opt_str_field(run_cfg, "endpoint"),
        protocol=_opt_str_field(run_cfg, "protocol"),
        reasoning_effort=_opt_str_field(run_cfg, "reasoning_effort"),
        reasoning_summary=_opt_str_field(run_cfg, "reasoning_summary"),
        network_policy=_opt_str_field(run_cfg, "network_policy"),
        agent_network_mode=_opt_str_field(run_cfg, "agent_network_mode"),
        verifier_network_mode=_opt_str_field(run_cfg, "verifier_network_mode"),
        agent_allow_internet=agent_allow_internet,
        verifier_allow_internet=verifier_allow_internet,
        observed_models=tuple(sorted(observed_models_set)),
        observed_system_fingerprints=tuple(sorted(observed_fps_set)),
        observed_service_tiers=tuple(sorted(observed_tiers_set)),
        host_load_start=host_load_start,
        host_load_end=host_load_end,
        per_worker=tuple(per_worker_rows),
        trunk_provenance=trunk_provenance,
        traceability=traceability,
        pf_evidence=pf_evidence if state.arm == Arm.PF else None,
        multi_step=resolved_multi_step,
    )


def write_summary_metrics(
    run_dir: Path | str,
    *,
    run_state: RunState | None = None,
    verification: VerificationResult | None = None,
    wall_clock_ms: int | None = None,
    extra_warnings: Sequence[IntegrityWarning] = (),
    multi_step_summary: Mapping[str, Any] | None = None,
) -> tuple[SummaryMetrics, Path]:
    """Compute and atomically write `<run_dir>/summary.json`."""
    root = Path(run_dir).resolve()
    summary = collect_summary_metrics(
        root,
        run_state=run_state,
        verification=verification,
        wall_clock_ms=wall_clock_ms,
        extra_warnings=extra_warnings,
        multi_step_summary=multi_step_summary,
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
    "collect_step_accounting",
    "collect_summary_metrics",
    "write_summary_metrics",
]
