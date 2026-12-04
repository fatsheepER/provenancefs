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
import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pf_core.contracts import STORE_DB_FILENAME, PassiveNoticeKind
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
_PF_PUBLISH_RE = re.compile(r"(?:^|[;&|]\s*)(?:/\S*/)?pf\s+publish\b")
_PF_REACTIVE_CMD_RE = re.compile(
    r"\bpf\s+(?:sync|show|log|diff|status|impact|check|discard|note)\b|\bboard\s+note\b"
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
        if subcmd in ("pull", "fetch", "merge"):
            trunk_syncs += 1
        elif subcmd == "push" and rc == 0:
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


def _compute_avg_task_duration_ms(board_conn: sqlite3.Connection | None) -> float | None:
    if board_conn is None or not _has_table(board_conn, "tasks"):
        return None
    tasks = board_conn.execute(
        "SELECT id, created_at, completed_at FROM tasks WHERE is_integration = 0 AND status = 'done' AND completed_at IS NOT NULL"
    ).fetchall()
    if not tasks:
        return None

    claim_ts_by_task: dict[str, list[float]] = {}
    if _has_table(board_conn, "events"):
        for ev in board_conn.execute("SELECT task_id, ts FROM events WHERE action = 'claim' AND task_id IS NOT NULL"):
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
    integration_task_ids: set[str],
    git_conflict_events: Sequence[dict[str, Any]] = (),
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
        if _has_table(conn, "checkpoint"):
            row = conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
            if row is not None and row["state"]:
                with contextlib.suppress(ValueError):
                    ckpt = json.loads(str(row["state"]))
                    if isinstance(ckpt, dict):
                        stats["compaction_tier1_count"] = max(
                            stats["compaction_tier1_count"], int(ckpt.get("compaction_tier1_count") or 0)
                        )
                        stats["compaction_tier2_count"] = max(
                            stats["compaction_tier2_count"], int(ckpt.get("compaction_tier2_count") or 0)
                        )

        if _has_table(conn, "events"):
            t1_cnt = int(conn.execute("SELECT COUNT(*) FROM events WHERE kind='compaction_tier1'").fetchone()[0])
            stats["compaction_tier1_count"] = max(stats["compaction_tier1_count"], t1_cnt)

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
                        if _PF_SYNC_RE.search(cmd):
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

                    # Stale artifact / command detections & reruns within 3 turns.
                    art_hits, cmd_hits = _count_stale_mentions(out_txt)
                    if art_hits > 0 or cmd_hits > 0:
                        stats["stale_artifacts_notices"] += art_hits
                        stats["stale_commands_notices"] += cmd_hits
                        if holding_integration:
                            stats["integration_stale_detections"] += art_hits + cmd_hits
                        # Check next 3 receipts for a rerun command.
                        for nxt in receipts[idx + 1 : idx + 4]:
                            if nxt["name"] == "bash" and _is_build_or_sim_cmd(str(nxt["args"].get("command") or "")):
                                stats["stale_triggered_reruns"] += 1
                                break
            elif in_conflict:
                conflict_turns += 1

            # Passive `pf_context` reminder causal hit evaluation (within next 3 receipts).
            pf_ctx = res.get("pf_context")
            if isinstance(pf_ctx, str) and pf_ctx.strip():
                stats["passive_delivered_receipts"] += 1
                src_path = str(args.get("path") or "").strip()
                causal_hit = False
                for nxt in receipts[idx + 1 : idx + 4]:
                    nxt_name = nxt["name"]
                    nxt_args = nxt["args"]
                    if nxt_name == "bash":
                        nxt_cmd = str(nxt_args.get("command") or "")
                        if _PF_REACTIVE_CMD_RE.search(nxt_cmd):
                            causal_hit = True
                            break
                    elif nxt_name in ("read_file", "edit_file", "write_file"):
                        nxt_path = str(nxt_args.get("path") or "").strip()
                        # Switching target file after an in-flight / dead-end notice counts as causal adaptation.
                        if ("in-flight:" in pf_ctx or "dead-end" in pf_ctx) and nxt_path and nxt_path != src_path:
                            causal_hit = True
                            break
                if causal_hit:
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

    for wid, db_path in _collect_worker_session_dirs(root):
        ws = _analyze_worker_session(
            db_path,
            arm=state.arm,
            integration_task_ids=integration_task_ids,
            git_conflict_events=git_conflict_events_by_worker.get(wid, ()),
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

    # Arm-specific collaboration, artifact freshness, and negative experience stats.
    trunk_syncs = 0
    trunk_publishes = 0
    merge_conflicts = 0
    discard_total = 0
    discard_with_note = 0
    passive_notices_by_kind: dict[str, int] = {str(k): 0 for k in PassiveNoticeKind}

    if state.arm == Arm.GIT:
        trunk_syncs = git_events_syncs
        trunk_publishes = git_events_publishes
        merge_conflicts = max(git_events_conflicts, git_conflicts_from_receipts)
    else:
        store_conn = _open_ro_sqlite(root / PF_STATE_DIRNAME / STORE_DB_FILENAME)
        if store_conn is not None:
            try:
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
            finally:
                store_conn.close()
        trunk_syncs = pf_syncs

    collaboration = CollaborationMetrics(
        board_posts=board_counts.get("post", 0),
        board_claims=board_counts.get("claim", 0),
        board_dones=board_counts.get("done", 0),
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
    for w in extra_warnings:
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
