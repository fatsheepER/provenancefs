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
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pf_core.contracts import STORE_DB_FILENAME, PassiveNoticeKind
from pf_plugins.harbor.results import VerificationResult, parse_verifier_logs
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    BOARD_SCHEMA_VERSION_V2,
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    SUMMARY_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    ArtifactFreshnessMetrics,
    BoardProtocol,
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


def _load_git_events(run_dir: Path) -> tuple[int, int, int]:
    """Parse `git-state/events.jsonl` for trunk syncs, publishes, and merge conflicts."""
    trunk_syncs = 0
    trunk_publishes = 0
    merge_conflicts = 0
    events_path = run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME
    if not events_path.is_file():
        return trunk_syncs, trunk_publishes, merge_conflicts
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
) -> dict[str, Any]:
    stats: dict[str, Any] = {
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
            stats["retained_reasoning_tokens"] = usage.retained_reasoning_tokens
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

        if _has_table(conn, "receipts"):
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

    # Read board.sqlite3 (read-only), branching by schema_version (`pf.board.v1` vs `pf.board.v2`).
    board_conn = _open_ro_sqlite(root / BOARD_DB_FILENAME)
    board_counts: dict[str, int] = {}
    board_status_calls = 0
    is_free_board = False
    effective_board_dones = 0
    avg_task_duration_ms: float | None = None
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
    retained_reasoning = 0
    comp_tokens = 0
    waste_tokens = 0
    total_tokens = 0
    logical_llm_ms = 0
    pf_syncs = 0
    pf_conflicts_from_receipts = 0
    git_conflicts_from_receipts = 0
    stale_artifacts_notices = 0
    stale_tests_notices = 0
    comp_t1 = 0
    comp_t2 = 0
    worker_warnings: list[IntegrityWarning] = []

    for wid, db_path in _collect_worker_session_dirs(root):
        ws = _analyze_worker_session(db_path, arm=state.arm, worker_id=wid)
        retained_in += ws["retained_input_tokens"]
        retained_out += ws["retained_output_tokens"]
        retained_cached += ws["retained_cached_tokens"]
        retained_reasoning += ws["retained_reasoning_tokens"]
        comp_tokens += ws["compaction_tokens"]
        waste_tokens += ws["waste_tokens"]
        total_tokens += ws["total_tokens"]
        logical_llm_ms += ws["logical_llm_ms"]
        pf_syncs += ws["pf_syncs"]
        pf_conflicts_from_receipts += ws["pf_conflicts"]
        git_conflicts_from_receipts += ws["git_conflicts"]
        stale_artifacts_notices += ws["stale_artifacts_notices"]
        stale_tests_notices += ws["stale_tests_notices"]
        comp_t1 += ws["compaction_tier1_count"]
        comp_t2 += ws["compaction_tier2_count"]
        worker_warnings.extend(ws["integrity_warnings"])

    # Arm-specific collaboration and negative-experience facts.
    trunk_syncs = 0
    trunk_publishes = 0
    merge_conflicts = 0
    discard_total = 0
    discard_with_note = 0
    passive_notices_by_kind: dict[str, int] = {str(k): 0 for k in PassiveNoticeKind}

    if state.arm == Arm.GIT:
        git_events_syncs, git_events_publishes, git_events_conflicts = _load_git_events(root)
        trunk_syncs = git_events_syncs
        trunk_publishes = git_events_publishes
        merge_conflicts = max(git_events_conflicts, git_conflicts_from_receipts)
        stale_artifacts_notices = 0
        stale_tests_notices = 0
    else:
        store_conn = _open_ro_sqlite(root / PF_STATE_DIRNAME / STORE_DB_FILENAME)
        has_sync_events_table = False
        has_conflict_events_table = False
        conflict_events_cnt = 0
        sync_conflict_cnt = 0
        live_pf_conflicts = 0
        if store_conn is not None:
            try:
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
                if _has_table(store_conn, "pf_conflicts"):
                    live_pf_conflicts = int(store_conn.execute("SELECT COUNT(*) FROM pf_conflicts").fetchone()[0])
            finally:
                store_conn.close()
        if not has_sync_events_table:
            trunk_syncs = pf_syncs
        if has_conflict_events_table or has_sync_events_table:
            merge_conflicts = max(conflict_events_cnt, sync_conflict_cnt, pf_conflicts_from_receipts)
        else:
            merge_conflicts = max(pf_conflicts_from_receipts, 1 if live_pf_conflicts > 0 else 0)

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
        retained_reasoning_tokens=retained_reasoning,
        compaction_tokens=comp_tokens,
        waste_tokens=waste_tokens,
        total_tokens=total_tokens,
        logical_llm_ms=logical_llm_ms,
        wall_clock_ms=int(effective_wall_ms),
        avg_task_duration_ms=avg_task_duration_ms,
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
