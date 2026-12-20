"""Decentralized attachment-free SQLite WAL task board and UDS RPC server.

Implements TB4-R1-3.2:
- Host-side SQLite WAL database (`board.sqlite3`) conforming to
  `RUNNER_REQUIRED_TABLES["board"]` in `pf_runner/contracts.py`.
- Atomic transactional board operations (`BEGIN IMMEDIATE` + in-process lock)
  for `list`, `post`, `claim`, `done`, `note`, `release`, and `finalize`.
- Hard invariants: at most 1 `in_progress` task per worker, strictly
  attachment-free tasks/notes, configurable character cap
  (`DEFAULT_BOARD_NOTE_MAX_CHARS`) on `board note`.
- Cold-start coordination: 2-sentence Worker 1 kickoff prompt helper and
  sub-200ms event-driven blocking waiter for Worker 2..N.
- `[INTEGRATION]` finalization state machine with automatic unlock, clean
  rework reversion on gap discovery (zero deadlock, zero duplicate active
  integration tasks), and team-wide graceful shutdown broadcast on `finalize`.
- Host AF_UNIX RPC server (`BoardRpcServer`) speaking `pf.rpc.v2` JSONL frames
  directly compatible with the static C11 `native/build/board` binary.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pf_core.contracts import (
    MAX_RPC_REQUEST_BYTES,
    RpcCancelFrame,
    RpcRequestFrame,
    RpcResponseFrame,
    parse_rpc_client_frame,
    validate_identifier,
)
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    BOARD_SCHEMA_VERSION,
    BOARD_SCHEMA_VERSION_V2,
    DEFAULT_BOARD_NOTE_MAX_CHARS,
    INTEGRATION_TASK_TAG,
    BoardAction,
    BoardProtocol,
    BoardTaskStatus,
    CliExecFamily,
    CliExecResult,
    CollaborationMetrics,
    IntegrityWarning,
    RunMode,
    utc_now_iso,
)
from pf_runner.free_board import (
    FREE_BOARD_SUBCOMMANDS,
    AcceptanceEpochRecord,
    FinalizeGateResult,
    FreeBoardError,
    FreeBoardEvent,
    FreeBoardEventAction,
    FreeBoardNote,
    FreeBoardSummary,
    FreeCollabBoardService,
    FreeShutdownSignal,
    FreeWakeupResult,
    MemberRecord,
    dispatch_free_collab_cli,
    format_free_help_text,
)
from pf_runner.host_archive import CliExecRecorderHub

# ---------------------------------------------------------------------------
# Enums, value types, and structured errors
# ---------------------------------------------------------------------------

_ATTACHMENT_FLAGS = frozenset({"--file", "--attach", "--attachment", "-f", "-a"})
DEFAULT_HOLD_REMINDER_MIN_AGE_SEC = 15 * 60.0
INTEGRATION_TOPOLOGY_HINT = (
    f"{INTEGRATION_TASK_TAG} unlocks only when all open/in_progress normal tasks close; "
    "avoid spawning non-essential polish tasks"
)
_DEFAULT_INTEGRATION_TITLE = f"{INTEGRATION_TASK_TAG} Final integration verification & sign-off"
_DEFAULT_INTEGRATION_DESC = (
    "Verify end-to-end integration across all completed tasks. "
    "If any gap remains, post a new normal task with `board post`; "
    "otherwise complete sign-off with `board finalize -m \"<summary>\"`."
)


class BoardEventAction(StrEnum):
    """Canonical event actions logged to `events` in `board.sqlite3`."""

    POST = "post"
    CLAIM = "claim"
    DONE = "done"
    CANCEL = "cancel"
    REWORK = "rework"
    RELEASE = "release"
    NOTE = "note"
    INTEGRATION_UNLOCK = "integration_unlock"
    FINALIZE = "finalize"


class IntegrationState(StrEnum):
    """High-level state of the `[INTEGRATION]` finalization protocol."""

    PENDING = "pending"
    UNLOCKED = "unlocked"
    IN_PROGRESS = "in_progress"
    FINALIZED = "finalized"


@dataclass(frozen=True, slots=True)
class BoardTask:
    """Single task row persisted in `board.sqlite3:tasks`."""

    id: str
    seq: int
    title: str
    description: str
    status: BoardTaskStatus
    claimed_by: str | None
    created_by: str
    result: str
    is_integration: bool
    created_at: str
    updated_at: str
    completed_at: str | None = None
    claimed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "seq": self.seq,
            "title": self.title,
            "description": self.description,
            "status": str(self.status),
            "claimed_by": self.claimed_by,
            "claimed_at": self.claimed_at,
            "created_by": self.created_by,
            "result": self.result,
            "is_integration": self.is_integration,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
        }


@dataclass(frozen=True, slots=True)
class BoardNote:
    """Short attachment-free broadcast or task note persisted in `board.sqlite3:notes`."""

    id: int
    ts: str
    worker_id: str
    task_id: str | None
    body: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "ts": self.ts,
            "worker_id": self.worker_id,
            "task_id": self.task_id,
            "body": self.body,
        }


@dataclass(frozen=True, slots=True)
class BoardEvent:
    """Immutable audit event row persisted in `board.sqlite3:events`."""

    id: int
    ts: str
    worker_id: str
    action: str
    task_id: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "ts": self.ts,
            "worker_id": self.worker_id,
            "action": self.action,
            "task_id": self.task_id,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class ShutdownSignal:
    """Team-wide graceful shutdown broadcast payload."""

    reason: str
    triggered_by: str
    summary: str
    task_id: str | None
    ts: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "triggered_by": self.triggered_by,
            "summary": self.summary,
            "task_id": self.task_id,
            "ts": self.ts,
        }


@dataclass(frozen=True, slots=True)
class WakeupResult:
    """Result returned by the host-side cold-start / idle event waiter."""

    woken: bool
    reason: str  # "open_task", "finalized", "shutdown", "timeout"
    open_task_ids: tuple[str, ...] = ()
    integration_unlocked: bool = False
    waited_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "woken": self.woken,
            "reason": self.reason,
            "open_task_ids": list(self.open_task_ids),
            "integration_unlocked": self.integration_unlocked,
            "waited_ms": round(self.waited_ms, 3),
        }


@dataclass(frozen=True, slots=True)
class BoardSummary:
    """Aggregate board state and event breakdown aligned with `CollaborationMetrics`."""

    integration_state: IntegrationState
    finalized: bool
    finalized_by: str | None
    finalize_summary: str
    integration_rounds: int
    tasks_total: int
    tasks_open: int
    tasks_in_progress: int
    tasks_done: int
    board_posts: int
    board_claims: int
    board_dones: int
    board_releases: int
    board_notes: int
    board_reworks: int
    integration_unlocks: int
    finalizes: int
    tasks_cancelled: int = 0
    board_cancels: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "integration_state": str(self.integration_state),
            "finalized": self.finalized,
            "finalized_by": self.finalized_by,
            "finalize_summary": self.finalize_summary,
            "integration_rounds": self.integration_rounds,
            "tasks_total": self.tasks_total,
            "tasks_open": self.tasks_open,
            "tasks_in_progress": self.tasks_in_progress,
            "tasks_done": self.tasks_done,
            "tasks_cancelled": self.tasks_cancelled,
            "board_posts": self.board_posts,
            "board_claims": self.board_claims,
            "board_dones": self.board_dones,
            "board_cancels": self.board_cancels,
            "board_releases": self.board_releases,
            "board_notes": self.board_notes,
            "board_reworks": self.board_reworks,
            "integration_unlocks": self.integration_unlocks,
            "finalizes": self.finalizes,
        }


@dataclass(slots=True)
class BoardError(Exception):
    """Structured AXI error raised by board validation or transactional invariants."""

    message: str
    help_text: str = ""
    code: str = "board_error"
    exit_code: int = 1
    extra: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.message


# ---------------------------------------------------------------------------
# Cold-start kickoff prompt helper (strictly 2 sentences, arm-symmetric)
# ---------------------------------------------------------------------------


def build_worker1_kickoff_prompt(*, workers_count: int = 3) -> str:
    """Return a symmetric 2-sentence cold-start kickoff prompt for Worker 1."""
    if workers_count < 1:
        raise ValueError(f"workers_count must be >= 1: {workers_count}")
    return (
        f"You are Worker 1 of {workers_count} peer workers sharing a decentralized task board; "
        'first do a brief read-only structural inspection (task statement, config, entrypoints), quickly post all 3-6 concrete, independent subtasks (including independent verification / edge-case testing where helpful) together in a single batch/turn using chained `board post "<title>" --desc "<scope & acceptance>"` commands so waiting peers can start immediately, and save deep investigation, prototyping, or editing source files for AFTER posting and claiming your own subtask. '
        'Then claim ONE task with `board claim <id>` (or atomically post and claim follow-up work via `board post "<title>" --claim`; each worker may hold at most 1 `in_progress` task at a time—never chain multiple `board claim` commands or claim/announce ownership of tasks you have not successfully claimed; if broadcasting a note after claiming, chain with `&&`, not `;`, and only announce the task actually claimed), finish with `board done <id> -m "<summary>"` or release with `board release <id>` before claiming another (use `board note "<short broadcast>"` for announcements, never `board post`, and `board cancel <id> -m "<reason>"` to withdraw duplicates), and converge through the automatic `[INTEGRATION]` task and `board finalize`.'
    )


# ---------------------------------------------------------------------------
# SQLite WAL coordination board service
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL UNIQUE,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (status IN ('open', 'in_progress', 'done', 'cancelled')),
    claimed_by TEXT,
    claimed_at TEXT,
    created_by TEXT NOT NULL DEFAULT 'host',
    result TEXT NOT NULL DEFAULT '',
    is_integration INTEGER NOT NULL DEFAULT 0 CHECK (is_integration IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_tasks_status_seq ON tasks (status, seq);
CREATE INDEX IF NOT EXISTS idx_tasks_claimed_status ON tasks (claimed_by, status);

CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    task_id TEXT,
    body TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_notes_task_id ON notes (task_id, id);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    action TEXT NOT NULL,
    task_id TEXT,
    detail TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_events_action ON events (action, id);
CREATE INDEX IF NOT EXISTS idx_events_task_id ON events (task_id, id);

CREATE TABLE IF NOT EXISTS worker_notices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    worker_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    delivered_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_worker_notices_worker_undelivered
    ON worker_notices (worker_id, delivered_at, id);
"""


def _parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    raw = ts.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _hold_age_seconds(
    claimed_at: str | None,
    updated_at: str | None,
    *,
    now_dt: datetime | None = None,
) -> float | None:
    ref = _parse_iso_utc(claimed_at) or _parse_iso_utc(updated_at)
    if ref is None:
        return None
    current = now_dt if now_dt is not None else datetime.now(UTC)
    return max(0.0, (current - ref).total_seconds())


def _format_compact_age(age_sec: float | None) -> str:
    if age_sec is None:
        return "-"
    secs = max(0, int(age_sec))
    if secs < 60:
        return f"{secs}s"
    mins = secs // 60
    if mins < 60:
        return f"{mins}m"
    hours = mins // 60
    rem_mins = mins % 60
    if rem_mins == 0:
        return f"{hours}h"
    return f"{hours}h{rem_mins}m"


def _short_title(title: str, max_chars: int = 60) -> str:
    cleaned = " ".join(title.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _row_to_task(row: sqlite3.Row) -> BoardTask:
    keys = row.keys()
    raw_claimed_at = row["claimed_at"] if "claimed_at" in keys else None
    return BoardTask(
        id=str(row["id"]),
        seq=int(row["seq"]),
        title=str(row["title"]),
        description=str(row["description"]),
        status=BoardTaskStatus(row["status"]),
        claimed_by=str(row["claimed_by"]) if row["claimed_by"] is not None else None,
        created_by=str(row["created_by"]),
        result=str(row["result"]),
        is_integration=bool(row["is_integration"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        completed_at=str(row["completed_at"]) if row["completed_at"] is not None else None,
        claimed_at=str(raw_claimed_at) if raw_claimed_at is not None else None,
    )


def _row_to_note(row: sqlite3.Row) -> BoardNote:
    return BoardNote(
        id=int(row["id"]),
        ts=str(row["ts"]),
        worker_id=str(row["worker_id"]),
        task_id=str(row["task_id"]) if row["task_id"] is not None else None,
        body=str(row["body"]),
    )


def _row_to_event(row: sqlite3.Row) -> BoardEvent:
    return BoardEvent(
        id=int(row["id"]),
        ts=str(row["ts"]),
        worker_id=str(row["worker_id"]),
        action=str(row["action"]),
        task_id=str(row["task_id"]) if row["task_id"] is not None else None,
        detail=str(row["detail"]),
    )


class BoardService:
    """Host-side SQLite WAL task board with atomic transactions & event wakeup (`pf.board.v1`)."""

    protocol_mode: BoardProtocol = BoardProtocol.CLAIM_BOARD
    schema_version: str = BOARD_SCHEMA_VERSION

    def __init__(
        self,
        db_path: Path | str,
        *,
        max_note_chars: int = DEFAULT_BOARD_NOTE_MAX_CHARS,
        active_offboard_peers_fn: Callable[[str | None], Sequence[dict[str, Any]]] | None = None,
    ) -> None:
        if max_note_chars <= 0:
            raise ValueError(f"max_note_chars must be > 0: {max_note_chars}")
        path = Path(db_path)
        if path.is_dir():
            path = path / BOARD_DB_FILENAME
        self.db_path = path
        self.max_note_chars = max_note_chars

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._shutdown_event = threading.Event()
        self._shutdown_signal: ShutdownSignal | None = None
        self._shutdown_listeners: list[Callable[[ShutdownSignal], None]] = []
        self._integration_unlock_listeners: list[Callable[[BoardTask, str], None]] = []
        self._active_offboard_peers_fn: Callable[[str | None], Sequence[dict[str, Any]]] | None = (
            active_offboard_peers_fn
        )
        self._closed = False

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        try:
            self._init_db()
        except Exception:
            with contextlib.suppress(sqlite3.Error):
                self._conn.close()
            raise

    def _init_db(self) -> None:
        with self._lock:
            # Guard: never destructively add `tasks` to an existing `pf.board.v2` database.
            existing_tables = {
                str(r["name"])
                for r in self._conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
            }
            if "meta" in existing_tables:
                sv_row = self._conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
                pm_row = self._conn.execute("SELECT value FROM meta WHERE key = 'protocol_mode'").fetchone()
                sv = str(sv_row["value"]) if sv_row is not None else ""
                pm = str(pm_row["value"]) if pm_row is not None else ""
                if sv == BOARD_SCHEMA_VERSION_V2 or pm == str(BoardProtocol.FREE_COLLAB):
                    raise BoardError(
                        f"database {self.db_path} uses free-collaboration protocol ({sv or 'pf.board.v2'}); "
                        "open with FreeCollabBoardService or open_board_service()",
                        code="board_protocol_mismatch",
                        exit_code=1,
                    )

            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.execute("PRAGMA busy_timeout = 10000;")
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.executescript(_SCHEMA_SQL)

            self._begin_immediate()
            try:
                self._migrate_tasks_status_check()
                self._migrate_tasks_claimed_at()
                self._ensure_meta("schema_version", BOARD_SCHEMA_VERSION)
                self._ensure_meta("finalized", "0")
                self._ensure_meta("finalized_at", "")
                self._ensure_meta("finalized_by", "")
                self._ensure_meta("finalize_summary", "")
                self._ensure_meta("integration_round", "0")
                row = self._conn.execute("SELECT COALESCE(MAX(seq), 0) AS max_seq FROM tasks").fetchone()
                next_seq = int(row["max_seq"]) + 1 if row is not None else 1
                self._ensure_meta("next_task_seq", str(next_seq))
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise

            if self._get_meta("finalized") == "1":
                self._shutdown_signal = ShutdownSignal(
                    reason="finalized",
                    triggered_by=self._get_meta("finalized_by") or "board",
                    summary=self._get_meta("finalize_summary") or "",
                    task_id=self._find_latest_integration_task_id(),
                    ts=self._get_meta("finalized_at") or utc_now_iso(),
                )
                self._shutdown_event.set()

    def __enter__(self) -> BoardService:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
            with contextlib.suppress(sqlite3.Error):
                self._conn.close()

    # ------------------------------------------------------------------
    # Low-level SQLite transaction & metadata helpers
    # ------------------------------------------------------------------

    def _migrate_tasks_status_check(self) -> None:
        """Transparently widen legacy `tasks` CHECK constraints to allow `'cancelled'` on `--resume`."""
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'tasks'"
        ).fetchone()
        if row is None or not row["sql"]:
            return
        ddl = str(row["sql"])
        if "'cancelled'" in ddl:
            return
        cols = {str(r["name"]) for r in self._conn.execute("PRAGMA table_info(tasks)").fetchall()}
        claimed_at_expr = "claimed_at" if "claimed_at" in cols else "NULL"
        self._conn.execute(
            """
            CREATE TABLE tasks__migrated (
                id TEXT PRIMARY KEY,
                seq INTEGER NOT NULL UNIQUE,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL CHECK (status IN ('open', 'in_progress', 'done', 'cancelled')),
                claimed_by TEXT,
                claimed_at TEXT,
                created_by TEXT NOT NULL DEFAULT 'host',
                result TEXT NOT NULL DEFAULT '',
                is_integration INTEGER NOT NULL DEFAULT 0 CHECK (is_integration IN (0, 1)),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                completed_at TEXT
            )
            """
        )
        self._conn.execute(
            f"""
            INSERT INTO tasks__migrated (
                id, seq, title, description, status, claimed_by, claimed_at,
                created_by, result, is_integration, created_at, updated_at, completed_at
            )
            SELECT
                id, seq, title, description, status, claimed_by, {claimed_at_expr},
                created_by, result, is_integration, created_at, updated_at, completed_at
            FROM tasks
            """
        )
        self._conn.execute("DROP TABLE tasks")
        self._conn.execute("ALTER TABLE tasks__migrated RENAME TO tasks")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status_seq ON tasks (status, seq)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_claimed_status ON tasks (claimed_by, status)")

    def _migrate_tasks_claimed_at(self) -> None:
        """Transparently add nullable `claimed_at` column to existing `tasks` tables on open."""
        cols = {str(r["name"]) for r in self._conn.execute("PRAGMA table_info(tasks)").fetchall()}
        if not cols or "claimed_at" in cols:
            return
        self._conn.execute("ALTER TABLE tasks ADD COLUMN claimed_at TEXT")

    def _maybe_unlock_integration(
        self,
        *,
        now: str,
        triggered_by_task_id: str,
        triggered_by_worker: str,
    ) -> BoardTask | None:
        """Auto-unlock `[INTEGRATION]` when all normal tasks are `done`/`cancelled` and >= 1 is `done`."""
        counts = self._conn.execute(
            """
            SELECT
                SUM(CASE WHEN is_integration = 0 AND status = 'done' THEN 1 ELSE 0 END) AS normal_done,
                SUM(CASE WHEN is_integration = 0 AND status NOT IN ('done', 'cancelled') THEN 1 ELSE 0 END) AS normal_unfinished,
                SUM(CASE WHEN is_integration = 1 AND status NOT IN ('done', 'cancelled') THEN 1 ELSE 0 END) AS integ_active
            FROM tasks
            """
        ).fetchone()
        normal_done = int(counts["normal_done"] or 0) if counts is not None else 0
        normal_unfinished = int(counts["normal_unfinished"] or 0) if counts is not None else 0
        integ_active = int(counts["integ_active"] or 0) if counts is not None else 0

        if normal_done >= 1 and normal_unfinished == 0 and integ_active == 0:
            integ_round = int(self._get_meta("integration_round") or "0") + 1
            self._set_meta("integration_round", str(integ_round))
            integ_id, integ_seq = self._allocate_task_id()
            self._conn.execute(
                """
                INSERT INTO tasks (
                    id, seq, title, description, status, claimed_by,
                    created_by, result, is_integration, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, NULL, 'board', '', 1, ?, ?, NULL)
                """,
                (
                    integ_id,
                    integ_seq,
                    _DEFAULT_INTEGRATION_TITLE,
                    _DEFAULT_INTEGRATION_DESC,
                    str(BoardTaskStatus.OPEN),
                    now,
                    now,
                ),
            )
            self._record_event(
                ts=now,
                worker_id="board",
                action=BoardEventAction.INTEGRATION_UNLOCK,
                task_id=integ_id,
                detail={
                    "integration_round": integ_round,
                    "completed_normal_tasks": normal_done,
                    "triggered_by_task_id": triggered_by_task_id,
                    "triggered_by_worker": triggered_by_worker,
                },
            )
            integ_row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (integ_id,)).fetchone()
            assert integ_row is not None
            return _row_to_task(integ_row)
        return None

    def _begin_immediate(self) -> None:
        if self._closed:
            raise BoardError("board service is closed", code="board_closed", exit_code=1)
        for attempt in range(5):
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                return
            except sqlite3.OperationalError as exc:
                if "locked" in str(exc).lower() and attempt < 4:
                    time.sleep(0.01 * (attempt + 1))
                    continue
                raise

    def _rollback_quietly(self) -> None:
        if self._conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                self._conn.execute("ROLLBACK")

    def _ensure_meta(self, key: str, default: str) -> None:
        self._conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)", (key, default))

    def _get_meta(self, key: str) -> str:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else ""

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def _allocate_task_id(self) -> tuple[str, int]:
        raw_next = self._get_meta("next_task_seq")
        seq = int(raw_next) if raw_next else 1
        row = self._conn.execute("SELECT COALESCE(MAX(seq), 0) AS max_seq FROM tasks").fetchone()
        max_existing = int(row["max_seq"]) if row is not None else 0
        if seq <= max_existing:
            seq = max_existing + 1
        self._set_meta("next_task_seq", str(seq + 1))
        return f"t{seq}", seq

    def _record_event(
        self,
        *,
        ts: str,
        worker_id: str,
        action: BoardEventAction,
        task_id: str | None,
        detail: dict[str, Any] | str = "",
    ) -> int:
        detail_str = json.dumps(detail, separators=(",", ":"), ensure_ascii=False) if isinstance(detail, dict) else detail
        cur = self._conn.execute(
            "INSERT INTO events (ts, worker_id, action, task_id, detail) VALUES (?, ?, ?, ?, ?)",
            (ts, worker_id, str(action), task_id, detail_str),
        )
        return int(cur.lastrowid or 0)

    def _find_latest_integration_task_id(self) -> str | None:
        row = self._conn.execute(
            "SELECT id FROM tasks WHERE is_integration = 1 AND status = 'done' ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        if row is None:
            row = self._conn.execute(
                "SELECT id FROM tasks WHERE is_integration = 1 ORDER BY seq DESC LIMIT 1"
            ).fetchone()
        return str(row["id"]) if row is not None else None

    def _get_active_integration_row(self) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM tasks WHERE is_integration = 1 AND status NOT IN ('done', 'cancelled') ORDER BY seq DESC LIMIT 1"
        ).fetchone()

    def _insert_worker_notice_in_tx(
        self,
        *,
        worker_id: str,
        kind: str,
        message: str,
        created_at: str,
    ) -> int:
        cur = self._conn.execute(
            """
            INSERT INTO worker_notices (worker_id, kind, message, created_at, delivered_at)
            VALUES (?, ?, ?, ?, NULL)
            """,
            (worker_id, kind, message, created_at),
        )
        return int(cur.lastrowid or 0)

    def enqueue_worker_notice(self, worker_id: str, kind: str, message: str) -> int:
        """Atomically enqueue an undelivered board notice for `worker_id`."""
        clean_worker = self._validate_worker(worker_id)
        clean_kind = kind.strip()
        clean_message = message.strip()
        if not clean_kind:
            raise ValueError("notice kind cannot be empty")
        if not clean_message:
            raise ValueError("notice message cannot be empty")
        with self._cond:
            self._begin_immediate()
            try:
                notice_id = self._insert_worker_notice_in_tx(
                    worker_id=clean_worker,
                    kind=clean_kind,
                    message=clean_message,
                    created_at=utc_now_iso(),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise
            self._cond.notify_all()
            return notice_id

    def consume_worker_notices(self, worker_id: str) -> list[dict[str, Any]]:
        """Atomically fetch undelivered notices for `worker_id` in id order and mark delivered."""
        clean_worker = self._validate_worker(worker_id)
        with self._lock:
            self._begin_immediate()
            try:
                rows = self._conn.execute(
                    """
                    SELECT id, worker_id, kind, message, created_at
                    FROM worker_notices
                    WHERE worker_id = ? AND delivered_at IS NULL
                    ORDER BY id ASC
                    """,
                    (clean_worker,),
                ).fetchall()
                if not rows:
                    self._conn.execute("COMMIT")
                    return []
                now = utc_now_iso()
                ids = [int(r["id"]) for r in rows]
                placeholders = ",".join("?" for _ in ids)
                self._conn.execute(
                    f"UPDATE worker_notices SET delivered_at = ? WHERE id IN ({placeholders})",
                    (now, *ids),
                )
                self._conn.execute("COMMIT")
                return [
                    {
                        "id": int(r["id"]),
                        "worker_id": str(r["worker_id"]),
                        "kind": str(r["kind"]),
                        "message": str(r["message"]),
                        "created_at": str(r["created_at"]),
                        "delivered_at": now,
                    }
                    for r in rows
                ]
            except Exception:
                self._rollback_quietly()
                raise

    def _ensure_not_finalized(self) -> None:
        if self._get_meta("finalized") == "1":
            by = self._get_meta("finalized_by") or "unknown"
            raise BoardError(
                f"board is already finalized (by '{by}'); no further mutations allowed",
                help_text="Run `board list` to inspect final state and exit gracefully",
                code="board_finalized",
                exit_code=1,
            )

    @staticmethod
    def _validate_worker(worker_id: str) -> str:
        try:
            return validate_identifier(worker_id, field_name="worker_id")
        except ValueError as exc:
            raise BoardError(
                str(exc),
                help_text="Set PF_WORKER_ID (e.g. w1) or pass `--worker <id>`",
                code="invalid_worker_id",
                exit_code=2,
            ) from exc

    def _broadcast_shutdown(self, signal: ShutdownSignal) -> None:
        listeners: list[Callable[[ShutdownSignal], None]]
        with self._cond:
            if self._shutdown_signal is None:
                self._shutdown_signal = signal
            self._shutdown_event.set()
            self._cond.notify_all()
            listeners = list(self._shutdown_listeners)
        for cb in listeners:
            with contextlib.suppress(Exception):
                cb(signal)

    def _notify_integration_unlocked(self, task: BoardTask, triggered_by_worker: str) -> None:
        with self._lock:
            listeners = list(self._integration_unlock_listeners)
        for cb in listeners:
            with contextlib.suppress(Exception):
                cb(task, triggered_by_worker)

    def register_integration_unlock_listener(self, callback: Callable[[BoardTask, str], None]) -> None:
        """Register a host callback invoked whenever `complete_task`/`cancel_task` unlocks `[INTEGRATION]`."""
        with self._lock:
            self._integration_unlock_listeners.append(callback)

    def get_active_offboard_peers(self, exclude_worker: str | None = None) -> list[dict[str, Any]]:
        """Invoke the injected read-only off-board peer activity callback, if configured."""
        fn = self._active_offboard_peers_fn
        if fn is None:
            return []
        try:
            peers = fn(exclude_worker)
        except Exception:
            return []
        return [dict(p) for p in peers if isinstance(p, dict)]

    # ------------------------------------------------------------------
    # Atomic transactional board operations
    # ------------------------------------------------------------------

    def post_task(
        self,
        title: str,
        *,
        desc: str = "",
        worker_id: str = "host",
        claim: bool = False,
    ) -> tuple[BoardTask, str | None]:
        """Atomically post a new normal task (optionally claiming it in the same transaction).

        When `claim=True`, verifies the caller holds no active normal `in_progress` task
        (raising `worker_already_has_active_task` and rolling back with zero orphan rows
        if one exists), cancels any active `[INTEGRATION]` task via the existing rework
        path, inserts the new task directly as `in_progress` claimed by `worker_id`, and
        sequentially records both `post` and `claim` audit events in one `BEGIN IMMEDIATE`
        transaction.

        If the board is currently in integration state (an uncompleted
        `[INTEGRATION]` task exists), cleanly reverts from integration back to
        normal collaboration (freeing any integration claimer) and logs a
        `rework` event. Returns `(created_task, reverted_integration_task_id)`.
        """
        clean_worker = self._validate_worker(worker_id)
        clean_title = title.strip()
        if not clean_title:
            raise BoardError(
                "task title cannot be empty",
                help_text='Run `board post "<title>" --desc "<scope & acceptance>"`',
                code="empty_title",
                exit_code=2,
            )
        if clean_title.upper().startswith(INTEGRATION_TASK_TAG.upper()):
            raise BoardError(
                f"{INTEGRATION_TASK_TAG} tasks are managed automatically by the board once all normal tasks are done",
                help_text='Post a normal task title without the `[INTEGRATION]` prefix',
                code="reserved_integration_tag",
                exit_code=1,
            )
        clean_desc = desc.strip()

        with self._cond:
            self._begin_immediate()
            try:
                self._ensure_not_finalized()
                if claim:
                    held = self._conn.execute(
                        """
                        SELECT id, title FROM tasks
                        WHERE status = 'in_progress' AND claimed_by = ? AND is_integration = 0
                        ORDER BY seq ASC LIMIT 1
                        """,
                        (clean_worker,),
                    ).fetchone()
                    if held is not None:
                        held_id = str(held["id"])
                        raise BoardError(
                            f"worker '{clean_worker}' already holds active task '{held_id}' "
                            "(cannot post with --claim: max 1 in_progress task per worker)",
                            help_text=(
                                f'Finish it with `board done {held_id} -m "<summary>"` '
                                f"or release it with `board release {held_id}` before posting with `--claim`, "
                                "or omit `--claim` to post an open task"
                            ),
                            code="worker_already_has_active_task",
                            exit_code=1,
                            extra={"active_task_id": held_id},
                        )

                now = utc_now_iso()
                task_id, seq = self._allocate_task_id()
                reverted_id: str | None = None
                active_integ = self._get_active_integration_row()
                if active_integ is not None:
                    reverted_id = str(active_integ["id"])
                    prev_claimer = str(active_integ["claimed_by"]) if active_integ["claimed_by"] is not None else None
                    prev_status = str(active_integ["status"])
                    rework_result = f"cancelled for rework: {clean_worker} posted {task_id} ({clean_title})"
                    self._conn.execute(
                        """
                        UPDATE tasks
                        SET status = ?, claimed_by = NULL, claimed_at = NULL, result = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (str(BoardTaskStatus.CANCELLED), rework_result, now, reverted_id),
                    )
                else:
                    prev_claimer = None
                    prev_status = None

                if claim:
                    still_held = self._conn.execute(
                        "SELECT id FROM tasks WHERE status = 'in_progress' AND claimed_by = ? ORDER BY seq ASC LIMIT 1",
                        (clean_worker,),
                    ).fetchone()
                    if still_held is not None:
                        held_id = str(still_held["id"])
                        raise BoardError(
                            f"worker '{clean_worker}' already holds active task '{held_id}' "
                            "(cannot post with --claim: max 1 in_progress task per worker)",
                            help_text=(
                                f'Finish it with `board done {held_id} -m "<summary>"` '
                                f"or release it with `board release {held_id}` before posting with `--claim`"
                            ),
                            code="worker_already_has_active_task",
                            exit_code=1,
                            extra={"active_task_id": held_id},
                        )

                initial_status = str(BoardTaskStatus.IN_PROGRESS if claim else BoardTaskStatus.OPEN)
                initial_claimed_by = clean_worker if claim else None
                initial_claimed_at = now if claim else None

                self._conn.execute(
                    """
                    INSERT INTO tasks (
                        id, seq, title, description, status, claimed_by, claimed_at,
                        created_by, result, is_integration, created_at, updated_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', 0, ?, ?, NULL)
                    """,
                    (
                        task_id,
                        seq,
                        clean_title,
                        clean_desc,
                        initial_status,
                        initial_claimed_by,
                        initial_claimed_at,
                        clean_worker,
                        now,
                        now,
                    ),
                )
                post_detail: dict[str, Any] = {"title": clean_title, "has_desc": bool(clean_desc)}
                if claim:
                    post_detail["claimed"] = True
                self._record_event(
                    ts=now,
                    worker_id=clean_worker,
                    action=BoardEventAction.POST,
                    task_id=task_id,
                    detail=post_detail,
                )
                if claim:
                    self._record_event(
                        ts=now,
                        worker_id=clean_worker,
                        action=BoardEventAction.CLAIM,
                        task_id=task_id,
                        detail={"is_integration": False, "via_post_claim": True},
                    )
                if reverted_id is not None:
                    self._record_event(
                        ts=now,
                        worker_id=clean_worker,
                        action=BoardEventAction.REWORK,
                        task_id=reverted_id,
                        detail={
                            "reverted_integration_task_id": reverted_id,
                            "previous_status": prev_status,
                            "previous_claimer": prev_claimer,
                            "triggered_by_task_id": task_id,
                        },
                    )
                    if prev_claimer and prev_claimer != clean_worker:
                        self._insert_worker_notice_in_tx(
                            worker_id=prev_claimer,
                            kind="rework",
                            message=(
                                f"Integration task {reverted_id} was cancelled because {clean_worker} posted "
                                f'{task_id} ("{clean_title}"); stop integration work and check `board list`.'
                            ),
                            created_at=now,
                        )
                row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise

            self._cond.notify_all()
            assert row is not None
            return _row_to_task(row), reverted_id

    def claim_task(self, task_id: str, *, worker_id: str) -> BoardTask:
        """Atomically claim an `open` task, enforcing at most 1 `in_progress` task per worker."""
        clean_worker = self._validate_worker(worker_id)
        clean_id = task_id.strip()
        if not clean_id:
            raise BoardError(
                "task_id is required",
                help_text="Run `board list` to see open task IDs, then `board claim <id>`",
                code="missing_task_id",
                exit_code=2,
            )

        with self._cond:
            self._begin_immediate()
            try:
                self._ensure_not_finalized()
                target = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (clean_id,)).fetchone()
                if target is None:
                    raise BoardError(
                        f"task '{clean_id}' not found",
                        help_text="Run `board list` to inspect current task IDs",
                        code="task_not_found",
                        exit_code=1,
                    )

                held = self._conn.execute(
                    "SELECT id, title FROM tasks WHERE status = 'in_progress' AND claimed_by = ? ORDER BY seq ASC LIMIT 1",
                    (clean_worker,),
                ).fetchone()
                if held is not None:
                    held_id = str(held["id"])
                    raise BoardError(
                        f"worker '{clean_worker}' already holds active task '{held_id}' "
                        f"(cannot claim '{clean_id}': max 1 in_progress task per worker)",
                        help_text=(
                            f'Finish it with `board done {held_id} -m "<summary>"` '
                            f"or release it with `board release {held_id}` before claiming '{clean_id}'; "
                            f"do NOT announce ownership of '{clean_id}'"
                        ),
                        code="worker_already_has_active_task",
                        exit_code=1,
                        extra={"active_task_id": held_id, "requested_task_id": clean_id},
                    )

                status = BoardTaskStatus(target["status"])
                if status == BoardTaskStatus.DONE:
                    raise BoardError(
                        f"task '{clean_id}' is already done",
                        help_text="Run `board list --status open` to find an available task",
                        code="task_already_done",
                        exit_code=1,
                    )
                if status == BoardTaskStatus.CANCELLED:
                    raise BoardError(
                        f"task '{clean_id}' is cancelled and cannot be claimed",
                        help_text="Run `board list --status open` to find an available task",
                        code="task_cancelled",
                        exit_code=1,
                    )
                if status == BoardTaskStatus.IN_PROGRESS:
                    holder = str(target["claimed_by"] or "unknown")
                    total_open_row = self._conn.execute(
                        "SELECT COUNT(*) AS cnt FROM tasks WHERE status = 'open'"
                    ).fetchone()
                    total_open = int(total_open_row["cnt"] or 0) if total_open_row is not None else 0
                    open_rows = self._conn.execute(
                        "SELECT id, title FROM tasks WHERE status = 'open' ORDER BY seq ASC LIMIT 5"
                    ).fetchall()
                    remaining_open = [
                        {"id": str(r["id"]), "title": _short_title(str(r["title"]))}
                        for r in open_rows
                    ]
                    if remaining_open:
                        items_str = ", ".join(f'{item["id"]} ("{item["title"]}")' for item in remaining_open)
                        more_suffix = (
                            f" (+{total_open - len(remaining_open)} more)"
                            if total_open > len(remaining_open)
                            else ""
                        )
                        help_text = (
                            f"Remaining open tasks: {items_str}{more_suffix}; "
                            f"run `board claim --next` or `board claim {remaining_open[0]['id']}`"
                        )
                    else:
                        help_text = (
                            "No open tasks remain; run `board list` to inspect active tasks "
                            "or `board post` if additional work is needed"
                        )
                    raise BoardError(
                        f"task '{clean_id}' is already claimed by '{holder}'",
                        help_text=help_text,
                        code="task_already_claimed",
                        exit_code=1,
                        extra={
                            "claimed_by": holder,
                            "task_id": clean_id,
                            "open_tasks": remaining_open,
                            "open_tasks_total": total_open,
                        },
                    )

                now = utc_now_iso()
                cur = self._conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, claimed_by = ?, claimed_at = ?, updated_at = ?
                    WHERE id = ? AND status = ?
                    """,
                    (
                        str(BoardTaskStatus.IN_PROGRESS),
                        clean_worker,
                        now,
                        now,
                        clean_id,
                        str(BoardTaskStatus.OPEN),
                    ),
                )
                if cur.rowcount != 1:
                    raise BoardError(
                        f"task '{clean_id}' could not be claimed concurrently",
                        help_text="Run `board claim --next` or `board list --status open` to retry on an open task",
                        code="claim_conflict",
                        exit_code=1,
                    )

                self._record_event(
                    ts=now,
                    worker_id=clean_worker,
                    action=BoardEventAction.CLAIM,
                    task_id=clean_id,
                    detail={"is_integration": bool(target["is_integration"])},
                )
                row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (clean_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise

            self._cond.notify_all()
            assert row is not None
            return _row_to_task(row)

    def claim_next_task(self, worker_id: str) -> BoardTask:
        """Atomically claim the lowest-seq `open` task, enforcing 1 `in_progress` task per worker."""
        clean_worker = self._validate_worker(worker_id)

        with self._cond:
            self._begin_immediate()
            try:
                self._ensure_not_finalized()
                held = self._conn.execute(
                    "SELECT id, title FROM tasks WHERE status = 'in_progress' AND claimed_by = ? ORDER BY seq ASC LIMIT 1",
                    (clean_worker,),
                ).fetchone()
                if held is not None:
                    held_id = str(held["id"])
                    raise BoardError(
                        f"worker '{clean_worker}' already holds active task '{held_id}' "
                        "(cannot claim next task: max 1 in_progress task per worker)",
                        help_text=(
                            f'Finish it with `board done {held_id} -m "<summary>"` '
                            f"or release it with `board release {held_id}` before claiming another task; "
                            "do NOT announce ownership of any unclaimed task"
                        ),
                        code="worker_already_has_active_task",
                        exit_code=1,
                        extra={"active_task_id": held_id},
                    )

                target = self._conn.execute(
                    "SELECT * FROM tasks WHERE status = 'open' ORDER BY seq ASC LIMIT 1"
                ).fetchone()
                if target is None:
                    raise BoardError(
                        "no open tasks available to claim",
                        help_text="Run `board list` to inspect active tasks or wait for peers to finish",
                        code="no_open_tasks",
                        exit_code=1,
                    )

                clean_id = str(target["id"])
                now = utc_now_iso()
                cur = self._conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, claimed_by = ?, claimed_at = ?, updated_at = ?
                    WHERE id = ? AND status = ?
                    """,
                    (
                        str(BoardTaskStatus.IN_PROGRESS),
                        clean_worker,
                        now,
                        now,
                        clean_id,
                        str(BoardTaskStatus.OPEN),
                    ),
                )
                if cur.rowcount != 1:
                    raise BoardError(
                        f"task '{clean_id}' could not be claimed concurrently",
                        help_text="Retry `board claim --next` or run `board list --status open`",
                        code="claim_conflict",
                        exit_code=1,
                    )

                self._record_event(
                    ts=now,
                    worker_id=clean_worker,
                    action=BoardEventAction.CLAIM,
                    task_id=clean_id,
                    detail={"is_integration": bool(target["is_integration"]), "via_next": True},
                )
                row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (clean_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise

            self._cond.notify_all()
            assert row is not None
            return _row_to_task(row)

    def complete_task(
        self,
        task_id: str,
        *,
        worker_id: str,
        summary: str = "",
    ) -> tuple[BoardTask, bool, BoardTask | None]:
        """Mark the worker's active normal task `done` and auto-unlock `[INTEGRATION]` when ready.

        Returns `(task, already_done, newly_unlocked_integration_task)`.
        """
        clean_worker = self._validate_worker(worker_id)
        clean_id = task_id.strip()
        if not clean_id:
            raise BoardError(
                "task_id is required",
                help_text='Run `board done <id> -m "<summary>"`',
                code="missing_task_id",
                exit_code=2,
            )
        clean_summary = summary.strip()

        unlocked_integration: BoardTask | None = None
        with self._cond:
            self._begin_immediate()
            try:
                self._ensure_not_finalized()
                target = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (clean_id,)).fetchone()
                if target is None:
                    raise BoardError(
                        f"task '{clean_id}' not found",
                        help_text="Run `board list` to inspect current task IDs",
                        code="task_not_found",
                        exit_code=1,
                    )

                if bool(target["is_integration"]):
                    raise BoardError(
                        f"task '{clean_id}' is the {INTEGRATION_TASK_TAG} task; use `board finalize` instead of `board done`",
                        help_text='Run `board finalize -m "<summary>"` to complete integration and broadcast shutdown',
                        code="use_finalize_for_integration",
                        exit_code=1,
                    )

                status = BoardTaskStatus(target["status"])
                holder = str(target["claimed_by"]) if target["claimed_by"] is not None else None
                if status == BoardTaskStatus.DONE:
                    if holder == clean_worker:
                        self._conn.execute("COMMIT")
                        return _row_to_task(target), True, None
                    raise BoardError(
                        f"task '{clean_id}' is already done (by '{holder or 'unknown'}')",
                        help_text="Run `board list` to see remaining tasks",
                        code="task_already_done",
                        exit_code=1,
                    )
                if status == BoardTaskStatus.CANCELLED:
                    raise BoardError(
                        f"task '{clean_id}' is cancelled and cannot be marked done",
                        help_text="Run `board list --status open` to inspect active tasks",
                        code="task_cancelled",
                        exit_code=1,
                    )
                if status == BoardTaskStatus.OPEN:
                    raise BoardError(
                        f"task '{clean_id}' is still open and not claimed by '{clean_worker}'",
                        help_text=f"Claim it first with `board claim {clean_id}`",
                        code="task_not_claimed",
                        exit_code=1,
                    )
                if holder != clean_worker:
                    raise BoardError(
                        f"task '{clean_id}' is claimed by '{holder}', not '{clean_worker}'",
                        help_text="You can only complete a task that you hold",
                        code="not_task_owner",
                        exit_code=1,
                    )

                now = utc_now_iso()
                self._conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, result = ?, updated_at = ?, completed_at = ?
                    WHERE id = ?
                    """,
                    (str(BoardTaskStatus.DONE), clean_summary, now, now, clean_id),
                )
                self._record_event(
                    ts=now,
                    worker_id=clean_worker,
                    action=BoardEventAction.DONE,
                    task_id=clean_id,
                    detail={"summary": clean_summary},
                )

                # Check [INTEGRATION] auto-unlock invariant inside the same transaction.
                unlocked_integration = self._maybe_unlock_integration(
                    now=now,
                    triggered_by_task_id=clean_id,
                    triggered_by_worker=clean_worker,
                )

                done_row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (clean_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise

            assert done_row is not None
            done_task = _row_to_task(done_row)

        if unlocked_integration is not None:
            self._notify_integration_unlocked(unlocked_integration, clean_worker)
        with self._cond:
            self._cond.notify_all()
        return done_task, False, unlocked_integration

    def cancel_task(
        self,
        task_id: str,
        *,
        worker_id: str,
        reason: str = "",
    ) -> tuple[BoardTask, bool, BoardTask | None]:
        """Withdraw an `open` task (or the caller's own `in_progress` task) as `cancelled`.

        Does NOT require claiming the task first and is NOT blocked by holding another
        `in_progress` task. Idempotent when the task is already `cancelled`. Also checks
        whether cancelling this task unlocks `[INTEGRATION]` (requires >= 1 `done` normal task).

        Returns `(task, already_cancelled, newly_unlocked_integration_task)`.
        """
        clean_worker = self._validate_worker(worker_id)
        clean_id = task_id.strip()
        if not clean_id:
            raise BoardError(
                "task_id is required",
                help_text='Run `board cancel <id> -m "<reason>"`',
                code="missing_task_id",
                exit_code=2,
            )
        clean_reason = reason.strip()

        unlocked_integration: BoardTask | None = None
        with self._cond:
            self._begin_immediate()
            try:
                self._ensure_not_finalized()
                target = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (clean_id,)).fetchone()
                if target is None:
                    raise BoardError(
                        f"task '{clean_id}' not found",
                        help_text="Run `board list` to inspect current task IDs",
                        code="task_not_found",
                        exit_code=1,
                    )

                if bool(target["is_integration"]):
                    raise BoardError(
                        f"task '{clean_id}' is the {INTEGRATION_TASK_TAG} task and cannot be cancelled",
                        help_text='Post a new normal task with `board post "<title>" --desc "<scope>"` to revert integration if gaps remain',
                        code="cannot_cancel_integration",
                        exit_code=1,
                    )

                status = BoardTaskStatus(target["status"])
                holder = str(target["claimed_by"]) if target["claimed_by"] is not None else None
                if status == BoardTaskStatus.CANCELLED:
                    self._conn.execute("COMMIT")
                    return _row_to_task(target), True, None
                if status == BoardTaskStatus.DONE:
                    raise BoardError(
                        f"task '{clean_id}' is already done and cannot be cancelled",
                        help_text="Run `board list` to inspect current tasks",
                        code="task_already_done",
                        exit_code=1,
                    )
                if status == BoardTaskStatus.IN_PROGRESS and holder != clean_worker:
                    raise BoardError(
                        f"task '{clean_id}' is claimed by '{holder}', not '{clean_worker}'",
                        help_text="Only the active claimer can cancel an in_progress task",
                        code="not_task_owner",
                        exit_code=1,
                    )

                now = utc_now_iso()
                self._conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, claimed_by = NULL, claimed_at = NULL, result = ?, updated_at = ?, completed_at = NULL
                    WHERE id = ?
                    """,
                    (str(BoardTaskStatus.CANCELLED), clean_reason, now, clean_id),
                )
                self._record_event(
                    ts=now,
                    worker_id=clean_worker,
                    action=BoardEventAction.CANCEL,
                    task_id=clean_id,
                    detail={
                        "reason": clean_reason,
                        "previous_status": str(status),
                        "previous_claimer": holder,
                    },
                )

                unlocked_integration = self._maybe_unlock_integration(
                    now=now,
                    triggered_by_task_id=clean_id,
                    triggered_by_worker=clean_worker,
                )

                cancelled_row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (clean_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise

            assert cancelled_row is not None
            cancelled_task = _row_to_task(cancelled_row)

        if unlocked_integration is not None:
            self._notify_integration_unlocked(unlocked_integration, clean_worker)
        with self._cond:
            self._cond.notify_all()
        return cancelled_task, False, unlocked_integration

    def post_note(
        self,
        body: str,
        *,
        worker_id: str,
        task_id: str | None = None,
    ) -> BoardNote:
        """Record a short attachment-free broadcast or task note (enforcing character cap)."""
        clean_worker = self._validate_worker(worker_id)
        clean_body = body.strip()
        if not clean_body:
            raise BoardError(
                "note text cannot be empty",
                help_text=f'Run `board note "<short broadcast>"` (max {self.max_note_chars} chars)',
                code="empty_note",
                exit_code=2,
            )
        if len(clean_body) > self.max_note_chars:
            raise BoardError(
                f"note exceeds {self.max_note_chars} character limit (got {len(clean_body)} chars); "
                "keep board notes concise and attachment-free",
                help_text=f'Shorten your note to <= {self.max_note_chars} characters and retry `board note "..."`',
                code="note_too_long",
                exit_code=1,
                extra={"max_chars": self.max_note_chars, "actual_chars": len(clean_body)},
            )
        clean_task_id = task_id.strip() if task_id is not None and task_id.strip() else None

        with self._cond:
            self._begin_immediate()
            try:
                self._ensure_not_finalized()
                if clean_task_id is not None:
                    exists = self._conn.execute("SELECT 1 FROM tasks WHERE id = ?", (clean_task_id,)).fetchone()
                    if exists is None:
                        raise BoardError(
                            f"task '{clean_task_id}' not found",
                            help_text='Run `board list` for valid task IDs, or broadcast with `board note "<message>"`',
                            code="task_not_found",
                            exit_code=1,
                        )
                now = utc_now_iso()
                cur = self._conn.execute(
                    "INSERT INTO notes (ts, worker_id, task_id, body) VALUES (?, ?, ?, ?)",
                    (now, clean_worker, clean_task_id, clean_body),
                )
                note_id = int(cur.lastrowid or 0)
                self._record_event(
                    ts=now,
                    worker_id=clean_worker,
                    action=BoardEventAction.NOTE,
                    task_id=clean_task_id,
                    detail={"note_id": note_id, "chars": len(clean_body), "body": clean_body},
                )
                row = self._conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise

            self._cond.notify_all()
            assert row is not None
            return _row_to_note(row)

    def release_task(
        self,
        task_id: str,
        *,
        worker_id: str,
        reason: str = "",
    ) -> tuple[BoardTask, bool]:
        """Revert a worker's `in_progress` task back to `open`.

        Returns `(task, already_open)`.
        """
        clean_worker = self._validate_worker(worker_id)
        clean_id = task_id.strip()
        if not clean_id:
            raise BoardError(
                "task_id is required",
                help_text="Run `board release <id>`",
                code="missing_task_id",
                exit_code=2,
            )
        clean_reason = reason.strip()

        with self._cond:
            self._begin_immediate()
            try:
                self._ensure_not_finalized()
                target = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (clean_id,)).fetchone()
                if target is None:
                    raise BoardError(
                        f"task '{clean_id}' not found",
                        help_text="Run `board list` to inspect current task IDs",
                        code="task_not_found",
                        exit_code=1,
                    )
                status = BoardTaskStatus(target["status"])
                holder = str(target["claimed_by"]) if target["claimed_by"] is not None else None
                if status == BoardTaskStatus.OPEN:
                    self._conn.execute("COMMIT")
                    return _row_to_task(target), True
                if status == BoardTaskStatus.DONE:
                    raise BoardError(
                        f"task '{clean_id}' is already done and cannot be released",
                        help_text="Post a follow-up task with `board post` if more work is needed",
                        code="task_already_done",
                        exit_code=1,
                    )
                if status == BoardTaskStatus.CANCELLED:
                    raise BoardError(
                        f"task '{clean_id}' is cancelled and cannot be released",
                        help_text="Run `board list` to inspect active tasks",
                        code="task_cancelled",
                        exit_code=1,
                    )
                if holder != clean_worker:
                    raise BoardError(
                        f"task '{clean_id}' is claimed by '{holder}', not '{clean_worker}'",
                        help_text="Only the active claimer (or host recovery) can release this task",
                        code="not_task_owner",
                        exit_code=1,
                    )

                now = utc_now_iso()
                self._conn.execute(
                    "UPDATE tasks SET status = ?, claimed_by = NULL, claimed_at = NULL, updated_at = ? WHERE id = ?",
                    (str(BoardTaskStatus.OPEN), now, clean_id),
                )
                self._record_event(
                    ts=now,
                    worker_id=clean_worker,
                    action=BoardEventAction.RELEASE,
                    task_id=clean_id,
                    detail={"reason": clean_reason, "source": "worker"},
                )
                row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (clean_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise

            self._cond.notify_all()
            assert row is not None
            return _row_to_task(row), False

    def release_worker_tasks(self, worker_id: str, *, reason: str = "worker_isolated") -> list[str]:
        """Host recovery API: atomically release all `in_progress` tasks held by `worker_id`."""
        clean_worker = self._validate_worker(worker_id)
        clean_reason = reason.strip() or "worker_isolated"
        released_ids: list[str] = []

        with self._cond:
            self._begin_immediate()
            try:
                if self._get_meta("finalized") == "1":
                    self._conn.execute("COMMIT")
                    return []
                rows = self._conn.execute(
                    "SELECT id FROM tasks WHERE status = 'in_progress' AND claimed_by = ? ORDER BY seq ASC",
                    (clean_worker,),
                ).fetchall()
                if not rows:
                    self._conn.execute("COMMIT")
                    return []

                now = utc_now_iso()
                for row in rows:
                    tid = str(row["id"])
                    self._conn.execute(
                        "UPDATE tasks SET status = ?, claimed_by = NULL, claimed_at = NULL, updated_at = ? WHERE id = ?",
                        (str(BoardTaskStatus.OPEN), now, tid),
                    )
                    self._record_event(
                        ts=now,
                        worker_id=clean_worker,
                        action=BoardEventAction.RELEASE,
                        task_id=tid,
                        detail={"reason": clean_reason, "source": "host_recovery"},
                    )
                    released_ids.append(tid)
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise

            if released_ids:
                self._cond.notify_all()
            return released_ids

    def release_unowned_in_progress_tasks(
        self,
        *,
        valid_workers: Sequence[str],
        reason: str = "orphan_owner",
    ) -> list[tuple[str, str | None]]:
        """Host recovery API: release any `in_progress` task whose owner is NULL or not in `valid_workers`."""
        valid_set = {w.strip() for w in valid_workers if w and w.strip()}
        clean_reason = reason.strip() or "orphan_owner"
        released: list[tuple[str, str | None]] = []

        with self._cond:
            self._begin_immediate()
            try:
                if self._get_meta("finalized") == "1":
                    self._conn.execute("COMMIT")
                    return []
                rows = self._conn.execute(
                    "SELECT id, claimed_by FROM tasks WHERE status = 'in_progress' ORDER BY seq ASC"
                ).fetchall()
                orphans = [
                    (str(r["id"]), str(r["claimed_by"]) if r["claimed_by"] is not None else None)
                    for r in rows
                    if r["claimed_by"] is None or str(r["claimed_by"]) not in valid_set
                ]
                if not orphans:
                    self._conn.execute("COMMIT")
                    return []

                now = utc_now_iso()
                for tid, prev_owner in orphans:
                    self._conn.execute(
                        "UPDATE tasks SET status = ?, claimed_by = NULL, claimed_at = NULL, updated_at = ? WHERE id = ?",
                        (str(BoardTaskStatus.OPEN), now, tid),
                    )
                    self._record_event(
                        ts=now,
                        worker_id=prev_owner or "host",
                        action=BoardEventAction.RELEASE,
                        task_id=tid,
                        detail={
                            "reason": clean_reason,
                            "source": "host_recovery",
                            "previous_claimer": prev_owner,
                        },
                    )
                    released.append((tid, prev_owner))
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise

            if released:
                self._cond.notify_all()
            return released

    def ensure_integration_unlocked(self, *, triggered_by_worker: str = "host") -> BoardTask | None:
        """Idempotently repair missing `[INTEGRATION]` unlock when all normal tasks are already closed."""
        unlocked_integration: BoardTask | None = None
        with self._cond:
            self._begin_immediate()
            try:
                if self._get_meta("finalized") == "1":
                    self._conn.execute("COMMIT")
                    return None
                now = utc_now_iso()
                unlocked_integration = self._maybe_unlock_integration(
                    now=now,
                    triggered_by_task_id="repair",
                    triggered_by_worker=triggered_by_worker,
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise

        if unlocked_integration is not None:
            self._notify_integration_unlocked(unlocked_integration, triggered_by_worker)
            with self._cond:
                self._cond.notify_all()
        return unlocked_integration

    def notify_waiters(self) -> None:
        """Wake any threads blocked in `wait_for_open_task()` or `wait_for_board_change()`."""
        with self._cond:
            self._cond.notify_all()

    def finalize(self, *, worker_id: str, summary: str = "") -> tuple[BoardTask, ShutdownSignal]:
        """Complete `[INTEGRATION]` and broadcast team-wide graceful shutdown.

        Callable ONLY by the worker currently holding the active `[INTEGRATION]` task.
        """
        clean_worker = self._validate_worker(worker_id)
        clean_summary = summary.strip()

        with self._cond:
            self._begin_immediate()
            try:
                self._ensure_not_finalized()
                integ = self._get_active_integration_row()
                if integ is None:
                    raise BoardError(
                        f"{INTEGRATION_TASK_TAG} task is not unlocked yet; complete all normal tasks first",
                        help_text="Run `board list` to see remaining open or in_progress tasks",
                        code="integration_not_unlocked",
                        exit_code=1,
                    )

                integ_id = str(integ["id"])
                integ_status = BoardTaskStatus(integ["status"])
                integ_holder = str(integ["claimed_by"]) if integ["claimed_by"] is not None else None
                if integ_status != BoardTaskStatus.IN_PROGRESS:
                    raise BoardError(
                        f"{INTEGRATION_TASK_TAG} task '{integ_id}' is open and must be claimed before finalizing",
                        help_text=f"Run `board claim {integ_id}` first, verify integration, then run `board finalize -m \"<summary>\"`",
                        code="integration_not_claimed",
                        exit_code=1,
                    )
                if integ_holder != clean_worker:
                    raise BoardError(
                        f"only the active {INTEGRATION_TASK_TAG} claimer '{integ_holder}' can finalize "
                        f"(caller: '{clean_worker}')",
                        help_text="Run `board list` to inspect integration ownership",
                        code="not_integration_claimer",
                        exit_code=1,
                    )

                normal_counts = self._conn.execute(
                    """
                    SELECT
                        SUM(CASE WHEN is_integration = 0 AND status = 'done' THEN 1 ELSE 0 END) AS normal_done,
                        SUM(CASE WHEN is_integration = 0 AND status NOT IN ('done', 'cancelled') THEN 1 ELSE 0 END) AS normal_unfinished
                    FROM tasks
                    """
                ).fetchone()
                normal_done = int(normal_counts["normal_done"] or 0) if normal_counts is not None else 0
                normal_unfinished = int(normal_counts["normal_unfinished"] or 0) if normal_counts is not None else 0
                if normal_unfinished > 0 or normal_done < 1:
                    raise BoardError(
                        "cannot finalize while normal tasks remain unfinished",
                        help_text="Run `board list` to inspect open or in_progress normal tasks",
                        code="normal_tasks_unfinished",
                        exit_code=1,
                    )

                now = utc_now_iso()
                self._conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, result = ?, updated_at = ?, completed_at = ?
                    WHERE id = ?
                    """,
                    (str(BoardTaskStatus.DONE), clean_summary, now, now, integ_id),
                )
                self._set_meta("finalized", "1")
                self._set_meta("finalized_at", now)
                self._set_meta("finalized_by", clean_worker)
                self._set_meta("finalize_summary", clean_summary)
                self._record_event(
                    ts=now,
                    worker_id=clean_worker,
                    action=BoardEventAction.FINALIZE,
                    task_id=integ_id,
                    detail={"summary": clean_summary},
                )
                done_row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (integ_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._rollback_quietly()
                raise

            signal = ShutdownSignal(
                reason="finalized",
                triggered_by=clean_worker,
                summary=clean_summary,
                task_id=integ_id,
                ts=now,
            )
            assert done_row is not None
            task = _row_to_task(done_row)

        self._broadcast_shutdown(signal)
        return task, signal

    # ------------------------------------------------------------------
    # Event-driven cold-start wakeup & graceful shutdown broadcast
    # ------------------------------------------------------------------

    def wait_for_open_task(
        self,
        timeout: float | None = None,
        *,
        min_open_tasks: int = 1,
        poll_fallback_sec: float = 0.05,
    ) -> WakeupResult:
        """Block until >= `min_open_tasks` open tasks exist or finalize/shutdown occurs.

        Uses an in-process `threading.Condition` notified immediately on every
        board write (< 1ms typical latency) plus a short fallback poll interval
        in case an external process writes directly to `board.sqlite3`.
        """
        if min_open_tasks < 1:
            raise ValueError(f"min_open_tasks must be >= 1: {min_open_tasks}")
        if poll_fallback_sec <= 0:
            raise ValueError(f"poll_fallback_sec must be > 0: {poll_fallback_sec}")

        start = time.monotonic()
        deadline = None if timeout is None else start + max(0.0, timeout)

        with self._cond:
            while True:
                if self._closed:
                    return WakeupResult(
                        woken=True,
                        reason="shutdown",
                        waited_ms=(time.monotonic() - start) * 1000.0,
                    )
                if self._get_meta("finalized") == "1":
                    return WakeupResult(
                        woken=True,
                        reason="finalized",
                        waited_ms=(time.monotonic() - start) * 1000.0,
                    )
                if self._shutdown_event.is_set():
                    reason = self._shutdown_signal.reason if self._shutdown_signal else "shutdown"
                    return WakeupResult(
                        woken=True,
                        reason=reason,
                        waited_ms=(time.monotonic() - start) * 1000.0,
                    )

                rows = self._conn.execute(
                    "SELECT id, is_integration FROM tasks WHERE status = 'open' ORDER BY seq ASC"
                ).fetchall()
                if len(rows) >= min_open_tasks:
                    return WakeupResult(
                        woken=True,
                        reason="open_task",
                        open_task_ids=tuple(str(r["id"]) for r in rows),
                        integration_unlocked=any(bool(r["is_integration"]) for r in rows),
                        waited_ms=(time.monotonic() - start) * 1000.0,
                    )

                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return WakeupResult(
                            woken=False,
                            reason="timeout",
                            waited_ms=(time.monotonic() - start) * 1000.0,
                        )
                    wait_slice = min(remaining, poll_fallback_sec)
                else:
                    wait_slice = poll_fallback_sec

                self._cond.wait(timeout=wait_slice)

    def wait_for_board_change(
        self,
        *,
        since_event_id: int,
        timeout: float | None = None,
        worker_id: str | None = None,
        poll_fallback_sec: float = 0.05,
    ) -> WakeupResult:
        """Block until a new board event (`events.id > since_event_id`), undelivered notice, or shutdown occurs."""
        if poll_fallback_sec <= 0:
            raise ValueError(f"poll_fallback_sec must be > 0: {poll_fallback_sec}")

        start = time.monotonic()
        deadline = None if timeout is None else start + max(0.0, timeout)

        with self._cond:
            while True:
                if self._closed:
                    return WakeupResult(
                        woken=True,
                        reason="shutdown",
                        waited_ms=(time.monotonic() - start) * 1000.0,
                    )
                if self._get_meta("finalized") == "1":
                    return WakeupResult(
                        woken=True,
                        reason="finalized",
                        waited_ms=(time.monotonic() - start) * 1000.0,
                    )
                if self._shutdown_event.is_set():
                    reason = self._shutdown_signal.reason if self._shutdown_signal else "shutdown"
                    return WakeupResult(
                        woken=True,
                        reason=reason,
                        waited_ms=(time.monotonic() - start) * 1000.0,
                    )

                ev_row = self._conn.execute("SELECT COALESCE(MAX(id), 0) AS max_id FROM events").fetchone()
                cur_max_id = int(ev_row["max_id"] or 0) if ev_row is not None else 0
                if cur_max_id > since_event_id:
                    open_rows = self._conn.execute(
                        "SELECT id, is_integration FROM tasks WHERE status = 'open' ORDER BY seq ASC"
                    ).fetchall()
                    return WakeupResult(
                        woken=True,
                        reason="board_event",
                        open_task_ids=tuple(str(r["id"]) for r in open_rows),
                        integration_unlocked=any(bool(r["is_integration"]) for r in open_rows),
                        waited_ms=(time.monotonic() - start) * 1000.0,
                    )

                if worker_id:
                    notice_row = self._conn.execute(
                        "SELECT 1 FROM worker_notices WHERE worker_id = ? AND delivered_at IS NULL LIMIT 1",
                        (worker_id,),
                    ).fetchone()
                    if notice_row is not None:
                        return WakeupResult(
                            woken=True,
                            reason="worker_notice",
                            waited_ms=(time.monotonic() - start) * 1000.0,
                        )

                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return WakeupResult(
                            woken=False,
                            reason="timeout",
                            waited_ms=(time.monotonic() - start) * 1000.0,
                        )
                    wait_slice = min(remaining, poll_fallback_sec)
                else:
                    wait_slice = poll_fallback_sec

                self._cond.wait(timeout=wait_slice)

    def request_shutdown(self, *, reason: str = "host_shutdown", triggered_by: str = "host", summary: str = "") -> None:
        """Host control API: unblock all waiting workers on wall timeout / HOLD / operator stop."""
        signal = ShutdownSignal(
            reason=reason,
            triggered_by=triggered_by,
            summary=summary,
            task_id=None,
            ts=utc_now_iso(),
        )
        self._broadcast_shutdown(signal)

    def wait_for_shutdown(self, timeout: float | None = None) -> bool:
        """Wait until team-wide shutdown (via `finalize` or `request_shutdown`) is broadcast."""
        return self._shutdown_event.wait(timeout=timeout)

    def is_shutdown_requested(self) -> bool:
        return self._shutdown_event.is_set()

    def shutdown_signal(self) -> ShutdownSignal | None:
        with self._lock:
            return self._shutdown_signal

    def register_shutdown_listener(self, callback: Callable[[ShutdownSignal], None]) -> None:
        """Register a host callback invoked when team-wide graceful shutdown fires."""
        immediate: ShutdownSignal | None = None
        with self._lock:
            self._shutdown_listeners.append(callback)
            immediate = self._shutdown_signal
        if immediate is not None:
            with contextlib.suppress(Exception):
                callback(immediate)

    # ------------------------------------------------------------------
    # Read-only queries, state inspection, and CollaborationMetrics
    # ------------------------------------------------------------------

    def get_task(self, task_id: str) -> BoardTask | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return _row_to_task(row) if row is not None else None

    def show_task(self, task_id: str, *, notes_limit: int = 20) -> dict[str, Any]:
        """Return full task details and recent notes for `board show <task_id>`."""
        clean_id = task_id.strip()
        if not clean_id:
            raise BoardError(
                "task_id is required for `show`",
                help_text="Run `board show <task_id>`",
                code="missing_task_id",
                exit_code=2,
            )
        with self._lock:
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (clean_id,)).fetchone()
            if row is None:
                raise BoardError(
                    f"task '{clean_id}' not found",
                    help_text="Run `board list` to inspect current task IDs",
                    code="task_not_found",
                    exit_code=1,
                )
            task = _row_to_task(row)
            notes = self.list_notes(limit=notes_limit, task_id=clean_id) if notes_limit > 0 else []
            notes_total_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM notes WHERE task_id = ?",
                (clean_id,),
            ).fetchone()
            notes_total = int(notes_total_row["cnt"] or 0) if notes_total_row is not None else 0
            return {
                "task": task.to_dict(),
                "notes": [n.to_dict() for n in notes],
                "notes_total": notes_total,
            }

    def list_tasks(
        self,
        *,
        status: BoardTaskStatus | None = None,
        limit: int = 100,
    ) -> list[BoardTask]:
        with self._lock:
            if status is not None:
                rows = self._conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY seq ASC LIMIT ?",
                    (str(status), limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM tasks ORDER BY seq ASC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [_row_to_task(r) for r in rows]

    def list_notes(self, *, limit: int = 20, task_id: str | None = None) -> list[BoardNote]:
        with self._lock:
            if task_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM notes WHERE task_id = ? ORDER BY id DESC LIMIT ?",
                    (task_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM notes ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [_row_to_note(r) for r in reversed(rows)]

    def list_events(
        self,
        *,
        limit: int | None = None,
        action: BoardEventAction | str | None = None,
        worker_id: str | None = None,
    ) -> list[BoardEvent]:
        clauses: list[str] = []
        params: list[Any] = []
        if action is not None:
            clauses.append("action = ?")
            params.append(str(action))
        if worker_id is not None:
            clauses.append("worker_id = ?")
            params.append(worker_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = " LIMIT ?" if limit is not None else ""
        if limit is not None:
            params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM events {where} ORDER BY id ASC{limit_sql}",
                tuple(params),
            ).fetchall()
            return [_row_to_event(r) for r in rows]

    def max_event_id(self, worker_id: str | None = None) -> int:
        """Return the highest audit event id recorded in `events` (optionally scoped to `worker_id`)."""
        with self._lock:
            if worker_id is not None:
                row = self._conn.execute(
                    "SELECT COALESCE(MAX(id), 0) AS max_id FROM events WHERE worker_id = ?",
                    (worker_id,),
                ).fetchone()
            else:
                row = self._conn.execute("SELECT COALESCE(MAX(id), 0) AS max_id FROM events").fetchone()
            return int(row["max_id"] or 0) if row is not None else 0

    def worker_board_status(self, worker_id: str) -> dict[str, Any]:
        """Return lightweight board status for off-board work awareness checks."""
        with self._lock:
            finalized = self._get_meta("finalized") == "1"
            non_cancelled_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM tasks WHERE status != 'cancelled'"
            ).fetchone()
            non_cancelled = int(non_cancelled_row["cnt"] or 0) if non_cancelled_row is not None else 0
            active_row = self._conn.execute(
                "SELECT id FROM tasks WHERE status = 'in_progress' AND claimed_by = ? ORDER BY seq ASC LIMIT 1",
                (worker_id,),
            ).fetchone()
            active_task_id = str(active_row["id"]) if active_row is not None else None
            integ_row = self._get_active_integration_row()
            integ_active = integ_row is not None
            integ_id = str(integ_row["id"]) if integ_row is not None else None
            integ_status = str(integ_row["status"]) if integ_row is not None else None
            integ_claimer = (
                str(integ_row["claimed_by"])
                if (integ_row is not None and integ_row["claimed_by"] is not None)
                else None
            )
            return {
                "finalized": finalized,
                "non_cancelled_tasks": non_cancelled,
                "active_task_id": active_task_id,
                "integration_active": integ_active,
                "integration_task_id": integ_id,
                "integration_status": integ_status,
                "integration_claimer": integ_claimer,
            }

    def is_finalized(self) -> bool:
        with self._lock:
            return self._get_meta("finalized") == "1"

    def integration_state(self) -> tuple[IntegrationState, BoardTask | None]:
        with self._lock:
            if self._get_meta("finalized") == "1":
                row = self._conn.execute(
                    "SELECT * FROM tasks WHERE is_integration = 1 AND status = 'done' ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                return IntegrationState.FINALIZED, (_row_to_task(row) if row is not None else None)
            active = self._get_active_integration_row()
            if active is None:
                return IntegrationState.PENDING, None
            task = _row_to_task(active)
            if task.status == BoardTaskStatus.IN_PROGRESS:
                return IntegrationState.IN_PROGRESS, task
            return IntegrationState.UNLOCKED, task

    def list_long_held_normal_tasks(self, min_age_sec: float) -> list[dict[str, Any]]:
        """Return normal `in_progress` tasks held for at least `min_age_sec` seconds."""
        now_dt = datetime.now(UTC)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, title, claimed_by, claimed_at, updated_at
                FROM tasks
                WHERE is_integration = 0 AND status = 'in_progress'
                ORDER BY seq ASC
                """
            ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                raw_claimed_at = row["claimed_at"]
                raw_updated_at = row["updated_at"]
                effective_claimed_at = (
                    str(raw_claimed_at)
                    if raw_claimed_at is not None
                    else (str(raw_updated_at) if raw_updated_at is not None else None)
                )
                age_sec = _hold_age_seconds(
                    str(raw_claimed_at) if raw_claimed_at is not None else None,
                    str(raw_updated_at) if raw_updated_at is not None else None,
                    now_dt=now_dt,
                )
                if age_sec is None or age_sec < min_age_sec:
                    continue
                results.append(
                    {
                        "task_id": str(row["id"]),
                        "title": str(row["title"]),
                        "claimed_by": str(row["claimed_by"]) if row["claimed_by"] is not None else None,
                        "age_sec": round(age_sec, 3),
                        "claimed_at": effective_claimed_at,
                    }
                )
            return results

    def build_hold_age_reminder(
        self,
        worker_id: str,
        *,
        min_age_sec: float = DEFAULT_HOLD_REMINDER_MIN_AGE_SEC,
    ) -> str | None:
        """Return 1-line objective reminder when `worker_id` holds a normal task >= `min_age_sec` with 0 open tasks."""
        clean_worker = self._validate_worker(worker_id)
        now_dt = datetime.now(UTC)
        with self._lock:
            if self._get_meta("finalized") == "1":
                return None
            open_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM tasks WHERE status = 'open'"
            ).fetchone()
            open_cnt = int(open_row["cnt"] or 0) if open_row is not None else 0
            if open_cnt != 0:
                return None
            held = self._conn.execute(
                """
                SELECT id, claimed_at, updated_at
                FROM tasks
                WHERE is_integration = 0 AND status = 'in_progress' AND claimed_by = ?
                ORDER BY seq ASC LIMIT 1
                """,
                (clean_worker,),
            ).fetchone()
            if held is None:
                return None
            age_sec = _hold_age_seconds(
                str(held["claimed_at"]) if held["claimed_at"] is not None else None,
                str(held["updated_at"]) if held["updated_at"] is not None else None,
                now_dt=now_dt,
            )
            if age_sec is None or age_sec < min_age_sec:
                return None
            tid = str(held["id"])
            age_str = _format_compact_age(age_sec)
            return (
                f'notice: you have held {tid} for {age_str} (0 open tasks); '
                f'run `board done {tid} -m "..."` if finished or `board release {tid}` to hand off. '
                f"{INTEGRATION_TOPOLOGY_HINT}."
            )

    def list_state(
        self,
        *,
        status: BoardTaskStatus | None = None,
        limit: int = 100,
        notes_limit: int = 5,
    ) -> dict[str, Any]:
        """Return a coherent snapshot for `board list`."""
        with self._lock:
            integ_state, integ_task = self.integration_state()
            finalized = self._get_meta("finalized") == "1"
            finalized_by = self._get_meta("finalized_by") or None
            finalize_summary = self._get_meta("finalize_summary") or ""

            counts_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'open' THEN 1 ELSE 0 END) AS open_cnt,
                    SUM(CASE WHEN status = 'in_progress' THEN 1 ELSE 0 END) AS in_progress_cnt,
                    SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done_cnt,
                    SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_cnt
                FROM tasks
                """
            ).fetchone()
            total = int(counts_row["total"] or 0) if counts_row is not None else 0
            open_cnt = int(counts_row["open_cnt"] or 0) if counts_row is not None else 0
            in_prog_cnt = int(counts_row["in_progress_cnt"] or 0) if counts_row is not None else 0
            done_cnt = int(counts_row["done_cnt"] or 0) if counts_row is not None else 0
            cancelled_cnt = int(counts_row["cancelled_cnt"] or 0) if counts_row is not None else 0

            tasks = self.list_tasks(status=status, limit=limit)
            notes = self.list_notes(limit=notes_limit) if notes_limit > 0 else []
            notes_total_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM notes").fetchone()
            notes_total = int(notes_total_row["cnt"] or 0) if notes_total_row is not None else 0

            return {
                "schema_version": BOARD_SCHEMA_VERSION,
                "integration_state": str(integ_state),
                "integration_task_id": integ_task.id if integ_task is not None else None,
                "integration_claimer": integ_task.claimed_by if integ_task is not None else None,
                "finalized": finalized,
                "finalized_by": finalized_by,
                "finalize_summary": finalize_summary,
                "counts": {
                    "total": total,
                    "open": open_cnt,
                    "in_progress": in_prog_cnt,
                    "done": done_cnt,
                    "cancelled": cancelled_cnt,
                },
                "tasks": [t.to_dict() for t in tasks],
                "tasks_shown": len(tasks),
                "notes": [n.to_dict() for n in notes],
                "notes_total": notes_total,
            }

    def summary(self) -> BoardSummary:
        """Compute aggregate board counters and event counts from `board.sqlite3`."""
        with self._lock:
            integ_state, _ = self.integration_state()
            finalized = self._get_meta("finalized") == "1"
            finalized_by = self._get_meta("finalized_by") or None
            finalize_summary = self._get_meta("finalize_summary") or ""
            integ_rounds = int(self._get_meta("integration_round") or "0")

            t_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'open' THEN 1 ELSE 0 END) AS open_cnt,
                    SUM(CASE WHEN status = 'in_progress' THEN 1 ELSE 0 END) AS in_progress_cnt,
                    SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done_cnt,
                    SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_cnt
                FROM tasks
                """
            ).fetchone()

            event_counts: dict[str, int] = {}
            for row in self._conn.execute("SELECT action, COUNT(*) AS cnt FROM events GROUP BY action"):
                event_counts[str(row["action"])] = int(row["cnt"])

            return BoardSummary(
                integration_state=integ_state,
                finalized=finalized,
                finalized_by=finalized_by,
                finalize_summary=finalize_summary,
                integration_rounds=integ_rounds,
                tasks_total=int(t_row["total"] or 0) if t_row is not None else 0,
                tasks_open=int(t_row["open_cnt"] or 0) if t_row is not None else 0,
                tasks_in_progress=int(t_row["in_progress_cnt"] or 0) if t_row is not None else 0,
                tasks_done=int(t_row["done_cnt"] or 0) if t_row is not None else 0,
                board_posts=event_counts.get(str(BoardEventAction.POST), 0),
                board_claims=event_counts.get(str(BoardEventAction.CLAIM), 0),
                board_dones=event_counts.get(str(BoardEventAction.DONE), 0),
                board_releases=event_counts.get(str(BoardEventAction.RELEASE), 0),
                board_notes=event_counts.get(str(BoardEventAction.NOTE), 0),
                board_reworks=event_counts.get(str(BoardEventAction.REWORK), 0),
                integration_unlocks=event_counts.get(str(BoardEventAction.INTEGRATION_UNLOCK), 0),
                finalizes=event_counts.get(str(BoardEventAction.FINALIZE), 0),
                tasks_cancelled=int(t_row["cancelled_cnt"] or 0) if t_row is not None else 0,
                board_cancels=event_counts.get(str(BoardEventAction.CANCEL), 0),
            )

    def collaboration_metrics(
        self,
        *,
        trunk_syncs: int = 0,
        trunk_publishes: int = 0,
        merge_conflicts: int = 0,
    ) -> CollaborationMetrics:
        """Build a `CollaborationMetrics` record from board events plus optional trunk stats."""
        s = self.summary()
        return CollaborationMetrics(
            board_posts=s.board_posts,
            board_claims=s.board_claims,
            board_dones=s.board_dones,
            board_releases=s.board_releases,
            board_notes=s.board_notes,
            trunk_syncs=trunk_syncs,
            trunk_publishes=trunk_publishes,
            merge_conflicts=merge_conflicts,
        )


def _probe_existing_board_db_protocol(db_path: Path) -> tuple[BoardProtocol | None, str]:
    """Read-only probe of an existing `board.sqlite3` file without creating or mutating it."""
    if not db_path.is_file():
        return None, "missing_db"

    conn: sqlite3.Connection | None = None
    try:
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        except sqlite3.Error:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        tables = {
            str(r["name"])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        sv = ""
        pm = ""
        if "meta" in tables:
            sv_row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            pm_row = conn.execute("SELECT value FROM meta WHERE key = 'protocol_mode'").fetchone()
            sv = str(sv_row["value"]).strip() if sv_row is not None else ""
            pm = str(pm_row["value"]).strip() if pm_row is not None else ""
        if sv == BOARD_SCHEMA_VERSION_V2 or pm == str(BoardProtocol.FREE_COLLAB):
            return BoardProtocol.FREE_COLLAB, "board_db_v2"
        if sv == BOARD_SCHEMA_VERSION or pm == str(BoardProtocol.CLAIM_BOARD):
            return BoardProtocol.CLAIM_BOARD, "board_db_v1"
        if "tasks" in tables:
            return BoardProtocol.CLAIM_BOARD, "board_db_v1_tables"
        if "members" in tables:
            return BoardProtocol.FREE_COLLAB, "board_db_v2_tables"
        return None, "board_db_empty"
    except sqlite3.Error:
        return None, "board_db_unreadable"
    finally:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()


def detect_board_protocol(
    db_path: Path | str,
    *,
    run_config: dict[str, Any] | None = None,
    run_state: dict[str, Any] | None = None,
    default_protocol: BoardProtocol = BoardProtocol.FREE_COLLAB,
) -> tuple[BoardProtocol, str]:
    """Detect the coordination board protocol following NOTE-531 §1.2 priority order."""
    path = Path(db_path)
    if path.is_dir():
        path = path / BOARD_DB_FILENAME

    # Priority 1: self-describing `board.sqlite3` on disk.
    db_proto, source = _probe_existing_board_db_protocol(path)
    if db_proto is not None:
        return db_proto, source

    # Priority 2: `run_config.json` / `run_state.json` metadata.
    for meta_src, meta_obj in (("run_config", run_config), ("run_state", run_state)):
        if not isinstance(meta_obj, dict):
            continue
        bp = str(meta_obj.get("board_protocol") or "").strip().lower()
        mode = str(meta_obj.get("mode") or "").strip().lower()
        if bp == str(BoardProtocol.FREE_COLLAB) or mode == str(RunMode.FREE_COLLAB):
            return BoardProtocol.FREE_COLLAB, meta_src
        if bp == str(BoardProtocol.CLAIM_BOARD) or mode == str(RunMode.TRACK_A):
            return BoardProtocol.CLAIM_BOARD, meta_src

    return default_protocol, "default"


def resolve_board_protocol_for_resume(
    db_path: Path | str,
    *,
    explicit_mode: RunMode | str | None = None,
    run_config: dict[str, Any] | None = None,
    run_state: dict[str, Any] | None = None,
    default_protocol: BoardProtocol = BoardProtocol.FREE_COLLAB,
) -> tuple[BoardProtocol, list[IntegrityWarning]]:
    """Resolve protocol for `--resume` under zero-hard-block operator sovereignty.

    When an existing `board.sqlite3` is present on disk, its actual schema is authoritative
    (never destructively mutating `pf.board.v1` into `pf.board.v2` or vice versa), and any
    mismatch with an explicit `--mode` produces a structured `IntegrityWarning` instead of
    blocking resume.
    """
    warnings: list[IntegrityWarning] = []
    detected, source = detect_board_protocol(
        db_path,
        run_config=run_config,
        run_state=run_state,
        default_protocol=default_protocol,
    )
    requested: BoardProtocol | None = None
    if explicit_mode is not None:
        mode_str = str(explicit_mode).strip().lower()
        if mode_str == str(RunMode.FREE_COLLAB):
            requested = BoardProtocol.FREE_COLLAB
        elif mode_str == str(RunMode.TRACK_A):
            requested = BoardProtocol.CLAIM_BOARD

    if requested is not None and requested != detected:
        if source.startswith("board_db"):
            warnings.append(
                IntegrityWarning(
                    code="board_protocol_drift",
                    message=(
                        f"explicit mode requested {requested}, but existing board.sqlite3 uses {detected}; "
                        f"preserving on-disk {detected} schema without destructive migration"
                    ),
                    expected=str(detected),
                    actual=str(requested),
                )
            )
            return detected, warnings
        warnings.append(
            IntegrityWarning(
                code="board_protocol_drift",
                message=(
                    f"explicit mode requested {requested} (saved metadata indicated {detected}); "
                    f"using {requested} under operator sovereignty"
                ),
                expected=str(detected),
                actual=str(requested),
            )
        )
        return requested, warnings
    return detected, warnings


def open_board_service(
    db_path: Path | str,
    *,
    protocol: BoardProtocol | None = None,
    run_config: dict[str, Any] | None = None,
    run_state: dict[str, Any] | None = None,
    default_protocol: BoardProtocol = BoardProtocol.FREE_COLLAB,
    worker_ids: Sequence[str] = (),
    max_note_chars: int = DEFAULT_BOARD_NOTE_MAX_CHARS,
    **kwargs: Any,
) -> FreeCollabBoardService | BoardService:
    """Dual-mode board factory returning `FreeCollabBoardService` (`v2`) or `BoardService` (`v1`)."""
    path = Path(db_path)
    if path.is_dir():
        path = path / BOARD_DB_FILENAME

    disk_proto, _ = _probe_existing_board_db_protocol(path)
    if disk_proto is not None:
        effective = disk_proto
    elif protocol is not None:
        effective = protocol
    else:
        effective, _ = detect_board_protocol(
            path,
            run_config=run_config,
            run_state=run_state,
            default_protocol=default_protocol,
        )

    if effective == BoardProtocol.FREE_COLLAB:
        free_kwargs = {k: v for k, v in kwargs.items() if k != "active_offboard_peers_fn"}
        return FreeCollabBoardService(
            path,
            worker_ids=worker_ids,
            max_note_chars=max_note_chars,
            **free_kwargs,
        )
    return BoardService(
        path,
        max_note_chars=max_note_chars,
        active_offboard_peers_fn=kwargs.get("active_offboard_peers_fn"),
    )


def load_collaboration_metrics(
    db_path: Path | str,
    *,
    trunk_syncs: int = 0,
    trunk_publishes: int = 0,
    merge_conflicts: int = 0,
) -> CollaborationMetrics:
    """Offline helper: load `CollaborationMetrics` from an existing `v1` or `v2` `board.sqlite3`."""
    proto, _ = detect_board_protocol(db_path, default_protocol=BoardProtocol.CLAIM_BOARD)
    if proto == BoardProtocol.FREE_COLLAB:
        with FreeCollabBoardService(db_path) as free_board:
            return free_board.collaboration_metrics(
                trunk_syncs=trunk_syncs,
                trunk_publishes=trunk_publishes,
                merge_conflicts=merge_conflicts,
            )
    with BoardService(db_path) as board:
        return board.collaboration_metrics(
            trunk_syncs=trunk_syncs,
            trunk_publishes=trunk_publishes,
            merge_conflicts=merge_conflicts,
        )


# ---------------------------------------------------------------------------
# AXI CLI argument parser & TOON/JSON output formatter
# ---------------------------------------------------------------------------


def _toon_cell(value: str | None) -> str:
    if value is None or value == "":
        return "-"
    cleaned = value.replace("\r", " ").replace("\n", " ").strip()
    if not cleaned:
        return "-"
    if "," in cleaned or '"' in cleaned or cleaned.startswith(" ") or cleaned.endswith(" "):
        escaped = cleaned.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return cleaned


def _format_error_response(err: BoardError, *, json_mode: bool) -> RpcResponseFrame:
    if json_mode:
        payload: dict[str, Any] = {
            "error": err.message,
            "error_code": err.code,
        }
        if err.help_text:
            payload["help"] = err.help_text
        if err.extra:
            payload.update(err.extra)
        return RpcResponseFrame(
            exit_code=err.exit_code,
            stdout=json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n",
        )
    lines = [f"error: {err.message}"]
    if err.help_text:
        lines.append(f"help: {err.help_text}")
    return RpcResponseFrame(exit_code=err.exit_code, stdout="\n".join(lines) + "\n")


def _format_ok_json(payload: dict[str, Any]) -> RpcResponseFrame:
    return RpcResponseFrame(
        exit_code=0,
        stdout=json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n",
    )


def _extract_global_flags(argv: Sequence[str]) -> tuple[list[str], bool, str | None, bool]:
    """Extract `--json`, `--help`/`-h`, and `--worker <id>` from any position before `--`."""
    remaining: list[str] = []
    json_mode = False
    help_requested = False
    worker_override: str | None = None
    i = 0
    end_of_flags = False
    while i < len(argv):
        tok = argv[i]
        if end_of_flags:
            remaining.append(tok)
            i += 1
            continue
        if tok == "--":
            end_of_flags = True
            remaining.append(tok)
            i += 1
            continue
        if tok == "--json":
            json_mode = True
            i += 1
            continue
        if tok in ("-h", "--help"):
            help_requested = True
            i += 1
            continue
        if tok == "--worker":
            if i + 1 >= len(argv):
                raise BoardError(
                    "flag --worker requires a value",
                    help_text="Pass `--worker <id>` (e.g. `--worker w1`)",
                    code="missing_flag_value",
                    exit_code=2,
                )
            worker_override = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--worker="):
            worker_override = tok.split("=", 1)[1]
            i += 1
            continue
        remaining.append(tok)
        i += 1
    return remaining, json_mode, worker_override, help_requested


def _format_help_text(subcmd: str | None = None, *, max_note_chars: int = DEFAULT_BOARD_NOTE_MAX_CHARS) -> str:
    """Return concise AXI help text for `board --help` or `board <subcommand> --help`."""
    if subcmd == "list":
        return (
            "usage: board list [--status <all|open|in_progress|done|cancelled>] [--limit <N>] [--notes <N>] [--json]\n"
            "examples:\n"
            "  board list\n"
            "  board list --status open\n"
            "  board list --status cancelled --json\n"
        )
    if subcmd == "show":
        return (
            "usage: board show <task_id> [--notes <N>] [--json]\n"
            "examples:\n"
            "  board show t1\n"
            "  board show t1 --json\n"
        )
    if subcmd == "post":
        return (
            'usage: board post "<title>" [--desc "<scope & acceptance>"] [--claim|-c] [--json]\n'
            'note: Pass `--claim` (`-c`) to atomically post and claim the task in one transaction (and cleanly pause `[INTEGRATION]` if active).\n'
            '  Use `board note "<short broadcast>"` for announcements or status updates, not `board post`.\n'
            "examples:\n"
            '  board post "Implement parser unit tests" --desc "Cover edge cases"\n'
            '  board post "Stress-test hidden configs" --claim\n'
            '  board post "Fix solver boundary condition" --json\n'
        )
    if subcmd == "claim":
        return (
            "usage: board claim <task_id> [--json]\n"
            "       board claim --next [--json]\n"
            "rules: Each worker may hold at most 1 in_progress task at a time.\n"
            "  Finish with `board done <id>` or release with `board release <id>` before claiming another.\n"
            "  Never pass multiple task IDs, chain multiple `board claim` commands, or announce unclaimed tasks.\n"
            "  If broadcasting a note after claiming, chain with `&&` (not `;`) and only announce the claimed task.\n"
            "examples:\n"
            "  board claim --next\n"
            "  board claim t1\n"
            "  board claim t2 --json\n"
        )
    if subcmd == "done":
        return (
            'usage: board done <task_id> [-m "<summary>"] [--note "<summary>"] [--json]\n'
            "examples:\n"
            "  board done t1\n"
            '  board done t1 -m "Verified with pytest"\n'
        )
    if subcmd == "cancel":
        return (
            'usage: board cancel <task_id> [-m "<reason>"] [--reason "<reason>"] [--json]\n'
            "description: Withdraw an open or self-claimed duplicate/mistaken task without claiming first.\n"
            "examples:\n"
            '  board cancel t5 -m "duplicate of t1"\n'
            '  board cancel t6 --reason "posted as note by mistake" --json\n'
        )
    if subcmd == "note":
        return (
            'usage: board note "<short broadcast>" [--json]\n'
            '       board note <task_id> "<message>" [--json]\n'
            f"description: Post a concise attachment-free announcement (max {max_note_chars} chars) globally or on a task.\n"
            "note: Only announce ownership of a task you have successfully claimed (chain with `&&`, not `;`).\n"
            "examples:\n"
            '  board note "API schema frozen; check src/api.py before editing"\n'
            '  board note t1 "Blocked on schema update"\n'
        )
    if subcmd == "release":
        return (
            "usage: board release <task_id> [--note <reason>] [--json]\n"
            "examples:\n"
            '  board release t1 --note "Switching to integration task"\n'
        )
    if subcmd == "finalize":
        return (
            "usage: board finalize [--note <summary>] [--json]\n"
            "examples:\n"
            "  board finalize\n"
            "  board finalize --json\n"
        )
    return (
        "usage: board [--json] <subcommand> [args...]\n"
        "description: Decentralized attachment-free task board RPC client\n"
        "subcommands:\n"
        "  list      List tasks on the board (default when run with no args)\n"
        "  show      Show full details and notes for a task\n"
        "  post      Post a new work task to the board (use `note` for announcements)\n"
        "  claim     Claim ONE open task (max 1 in_progress task per worker)\n"
        "  done      Mark a claimed task as done\n"
        "  cancel    Cancel an open or self-claimed duplicate/withdrawn task\n"
        f'  note      Broadcast a concise note (`board note "<msg>"`) or attach to a task (max {max_note_chars} chars)\n'
        "  release   Release a claimed task back to open\n"
        "  finalize  Finalize the board after all tasks are complete\n"
        "rules:\n"
        "  - Hold at most 1 in_progress task per worker (`done` or `release` before claiming another).\n"
        "  - Never pass multiple task IDs, chain multiple `board claim` calls, or announce unclaimed tasks.\n"
        "  - Chain post-claim `board note` with `&&` (not `;`) and only announce the task actually claimed.\n"
        "flags:\n"
        "  --json          Output structured JSON\n"
        "  -h, --help      Show help (use `board <subcommand> --help` for details)\n"
    )


def _parse_subcommand_args(
    subcmd: str,
    args: Sequence[str],
    *,
    value_flags: dict[str, str],
    valid_flags_help: str,
    bool_flags: dict[str, str] | None = None,
    forbid_attachments: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Strict AXI flag parser: rejects unknown flags and forbidden attachment flags."""
    positionals: list[str] = []
    values: dict[str, str] = {}
    i = 0
    end_of_flags = False
    while i < len(args):
        tok = args[i]
        if end_of_flags:
            positionals.append(tok)
            i += 1
            continue
        if tok == "--":
            end_of_flags = True
            i += 1
            continue
        if tok.startswith("-") and tok != "-":
            flag_name, eq_sep, eq_val = tok.partition("=")
            if forbid_attachments and flag_name in _ATTACHMENT_FLAGS:
                raise BoardError(
                    f"flag {flag_name} is forbidden: the task board is strictly attachment-free",
                    help_text=f"Provide short plain text only; valid flags for `{subcmd}`: {valid_flags_help}",
                    code="attachments_forbidden",
                    exit_code=2,
                )
            if bool_flags and flag_name in bool_flags:
                if eq_sep:
                    raise BoardError(
                        f"flag {flag_name} does not accept a value",
                        help_text=f"valid flags for `{subcmd}`: {valid_flags_help}",
                        code="unexpected_flag_value",
                        exit_code=2,
                    )
                values[bool_flags[flag_name]] = "1"
                i += 1
                continue
            canonical = value_flags.get(flag_name)
            if canonical is None:
                raise BoardError(
                    f"unknown flag {flag_name} for `{subcmd}`",
                    help_text=f"valid flags for `{subcmd}`: {valid_flags_help}",
                    code="unknown_flag",
                    exit_code=2,
                )
            if eq_sep:
                values[canonical] = eq_val
                i += 1
            else:
                if i + 1 >= len(args):
                    raise BoardError(
                        f"flag {flag_name} requires a value",
                        help_text=f"valid flags for `{subcmd}`: {valid_flags_help}",
                        code="missing_flag_value",
                        exit_code=2,
                    )
                values[canonical] = args[i + 1]
                i += 2
            continue
        positionals.append(tok)
        i += 1
    return positionals, values


def _require_worker(worker_id: str | None, action: str) -> str:
    if not worker_id or not worker_id.strip():
        raise BoardError(
            f"worker_id is required for `board {action}`",
            help_text="Set PF_WORKER_ID in container environment or pass `--worker <id>`",
            code="missing_worker_id",
            exit_code=2,
        )
    return worker_id.strip()


def _format_active_offboard_peers_warning(peers: Sequence[dict[str, Any]]) -> str | None:
    """Format a 1-line non-blocking objective warning for active off-board peers, or None."""
    entries: list[str] = []
    for peer in peers:
        wid = str(peer.get("worker_id") or "").strip()
        if not wid:
            continue
        in_flight_tool = peer.get("in_flight_tool")
        in_flight_sec = peer.get("in_flight_sec")
        last_tool_ago_sec = peer.get("last_tool_ago_sec")
        if isinstance(in_flight_tool, str) and in_flight_tool.strip():
            dur = _format_compact_age(float(in_flight_sec) if in_flight_sec is not None else 0.0)
            entries.append(f"{wid} (in-flight {in_flight_tool.strip()} {dur}, no claimed task)")
        elif last_tool_ago_sec is not None:
            ago = _format_compact_age(float(last_tool_ago_sec))
            entries.append(f"{wid} (last tool {ago} ago, no claimed task)")
        else:
            entries.append(f"{wid} (running, no claimed task)")
    if not entries:
        return None
    return f"warning: active off-board peer(s): {', '.join(entries)}"


def _format_list_text(state: dict[str, Any], *, status_filter: BoardTaskStatus | None) -> str:
    integ_state = state["integration_state"]
    integ_id = state["integration_task_id"]
    integ_claimer = state["integration_claimer"]
    if integ_state == str(IntegrationState.FINALIZED):
        integ_line = f"integration: finalized (by {state['finalized_by'] or 'unknown'})"
    elif integ_state == str(IntegrationState.IN_PROGRESS):
        integ_line = f"integration: in_progress ({integ_id} by {integ_claimer})"
    elif integ_state == str(IntegrationState.UNLOCKED):
        integ_line = f"integration: unlocked ({integ_id} open)"
    else:
        integ_line = "integration: pending"

    counts = state["counts"]
    cancelled_cnt = int(counts.get("cancelled", 0))
    cancelled_suffix = f", {cancelled_cnt} cancelled" if cancelled_cnt > 0 else ""
    summary_line = (
        f"summary: {counts['total']} total "
        f"({counts['open']} open, {counts['in_progress']} in_progress, {counts['done']} done{cancelled_suffix})"
    )

    lines = [integ_line]
    offboard_warning = state.get("offboard_peers_warning")
    if isinstance(offboard_warning, str) and offboard_warning.strip():
        lines.append(offboard_warning.strip())
    lines.append(summary_line)
    tasks: list[dict[str, Any]] = state["tasks"]
    if not tasks:
        if status_filter is not None:
            lines.append(f"tasks: 0 {status_filter} tasks found")
        else:
            lines.append("tasks: 0 tasks on the board")
    else:
        now_dt = datetime.now(UTC)
        lines.append(f"tasks[{len(tasks)}]{{id,status,claimed_by,age,title}}:")
        for t in tasks:
            if t["status"] == str(BoardTaskStatus.IN_PROGRESS):
                age_cell = _format_compact_age(
                    _hold_age_seconds(t.get("claimed_at"), t.get("updated_at"), now_dt=now_dt)
                )
            else:
                age_cell = "-"
            lines.append(
                f"  {_toon_cell(t['id'])},{_toon_cell(t['status'])},"
                f"{_toon_cell(t['claimed_by'])},{_toon_cell(age_cell)},{_toon_cell(t['title'])}"
            )
        if status_filter is None and len(tasks) < counts["total"]:
            lines.append(f"showing: {len(tasks)} of {counts['total']} total tasks")

    notes: list[dict[str, Any]] = state["notes"]
    if notes:
        lines.append(f"notes[{len(notes)}]{{id,worker,task,body}}:")
        for n in notes:
            lines.append(
                f"  {n['id']},{_toon_cell(n['worker_id'])},"
                f"{_toon_cell(n['task_id'])},{_toon_cell(n['body'])}"
            )
        if state["notes_total"] > len(notes):
            lines.append(f"notes_showing: {len(notes)} of {state['notes_total']} total")

    help_hints: list[str] = []
    if state["finalized"]:
        help_hints.append("Board is finalized; wrap up and exit cleanly")
    elif integ_state == str(IntegrationState.UNLOCKED) and integ_id:
        help_hints.append(f"Run `board claim {integ_id}` to verify integration")
        help_hints.append('Run `board post "<title>" --desc "<scope>"` if a gap remains')
    elif integ_state == str(IntegrationState.IN_PROGRESS):
        help_hints.append('Run `board finalize -m "<summary>"` once integration passes')
        help_hints.append('Run `board post "<title>" --desc "<scope>"` if a gap is discovered')
    elif counts["total"] == 0:
        help_hints.append('Run `board post "<title>" --desc "<scope & acceptance>"` to post the first task')
        help_hints.append('Run `board note "<short broadcast>"` for announcements (not `board post`)')
        help_hints.append(INTEGRATION_TOPOLOGY_HINT)
    else:
        if counts["open"] > 0:
            help_hints.append(
                "Run `board claim --next` (or `board claim <id>`) to claim ONE open task "
                "(max 1 in_progress task per worker; finish with `board done` or `board release` first, "
                "never chain multiple claims or announce unclaimed tasks—chain notes with `&&`, not `;`)"
            )
        help_hints.append(
            'Run `board post "<title>" --desc "<scope & acceptance>"` to add a work task, '
            'or `board note "<short broadcast>"` for announcements'
        )
        help_hints.append('Run `board cancel <id> -m "<reason>"` to withdraw an open or self-claimed duplicate')
        help_hints.append(INTEGRATION_TOPOLOGY_HINT)

    if help_hints:
        lines.append(f"help[{len(help_hints)}]:")
        for h in help_hints:
            lines.append(f"  {h}")

    return "\n".join(lines) + "\n"


def _format_show_text(detail: dict[str, Any]) -> str:
    task: dict[str, Any] = detail["task"]
    lines = [
        "task:",
        f"  id: {task['id']}",
        f"  title: {task['title']}",
        f"  status: {task['status']}",
        f"  claimed_by: {task['claimed_by'] or '-'}",
        f"  created_by: {task['created_by']}",
        f"  created_at: {task['created_at']}",
        f"  updated_at: {task['updated_at']}",
    ]
    if task.get("claimed_at"):
        lines.append(f"  claimed_at: {task['claimed_at']}")
    if task.get("completed_at"):
        lines.append(f"  completed_at: {task['completed_at']}")
    if task.get("result"):
        lines.append(f"  result: {task['result']}")
    desc = str(task.get("description") or "")
    if "\n" in desc:
        lines.append("  description:")
        for dline in desc.splitlines():
            lines.append(f"    {dline}")
    elif desc:
        lines.append(f"  description: {desc}")
    else:
        lines.append("  description: (none)")

    notes: list[dict[str, Any]] = detail["notes"]
    notes_total = int(detail.get("notes_total", len(notes)))
    if not notes:
        lines.append(f"notes: 0 notes for task {task['id']}")
    else:
        lines.append(f"notes[{len(notes)}]{{id,worker,ts,body}}:")
        for n in notes:
            lines.append(
                f"  {n['id']},{_toon_cell(n['worker_id'])},"
                f"{_toon_cell(n['ts'])},{_toon_cell(n['body'])}"
            )
        if notes_total > len(notes):
            lines.append(f"notes_showing: {len(notes)} of {notes_total} total")

    return "\n".join(lines) + "\n"


def _consume_notices_for_cli(board: BoardService, worker_id: str | None) -> list[dict[str, Any]]:
    if not worker_id or not worker_id.strip():
        return []
    try:
        return board.consume_worker_notices(worker_id)
    except BoardError:
        return []


def _apply_worker_notices(
    resp: RpcResponseFrame,
    notices: list[dict[str, Any]],
    *,
    json_mode: bool,
) -> RpcResponseFrame:
    if not notices:
        return resp
    if json_mode:
        payload = json.loads(resp.stdout)
        payload["board_notices"] = notices
        return RpcResponseFrame(
            exit_code=resp.exit_code,
            stdout=json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n",
            stderr=resp.stderr,
            cancelled=resp.cancelled,
        )
    prefix = "".join(f"[BOARD NOTICE] {item['message']}\n" for item in notices)
    return RpcResponseFrame(
        exit_code=resp.exit_code,
        stdout=prefix + resp.stdout,
        stderr=resp.stderr,
        cancelled=resp.cancelled,
    )


def dispatch_board_cli(
    board: BoardService | FreeCollabBoardService,
    argv: Sequence[str],
    *,
    worker_id: str | None = None,
    claimed_worker_id: str | None = None,
    session_id: str | None = None,
) -> RpcResponseFrame:
    """Execute a `board` CLI invocation against a `v1` or `v2` board and return an `RpcResponseFrame`."""
    if isinstance(board, FreeCollabBoardService):
        return dispatch_free_collab_cli(
            board,
            argv,
            worker_id=worker_id,
            claimed_worker_id=claimed_worker_id,
            session_id=session_id,
        )
    _ = claimed_worker_id
    _ = session_id  # Reserved for future trace correlation; worker identity comes from worker_id.
    json_mode = "--json" in argv
    effective_worker: str | None = worker_id
    try:
        tokens, json_mode, worker_override, help_requested = _extract_global_flags(argv)
        effective_worker = worker_override if worker_override is not None else worker_id

        if help_requested:
            target_subcmd = tokens[0] if tokens else None
            return RpcResponseFrame(
                exit_code=0,
                stdout=_format_help_text(target_subcmd, max_note_chars=board.max_note_chars),
            )

        if not tokens:
            subcmd = str(BoardAction.LIST)
            sub_args: list[str] = []
        else:
            subcmd = tokens[0]
            sub_args = tokens[1:]

        resp: RpcResponseFrame | None = None

        if subcmd == str(BoardAction.LIST):
            pos, opts = _parse_subcommand_args(
                "list",
                sub_args,
                value_flags={"--status": "status", "--limit": "limit", "--notes": "notes"},
                valid_flags_help="--status <all|open|in_progress|done|cancelled>, --limit <N>, --notes <N>, --json",
            )
            if pos:
                raise BoardError(
                    f"unexpected positional argument(s) for `list`: {' '.join(pos)}",
                    help_text="Run `board list [--status <all|open|in_progress|done|cancelled>] [--limit <N>] [--json]`",
                    code="unexpected_args",
                    exit_code=2,
                )
            status_filter: BoardTaskStatus | None = None
            if "status" in opts:
                raw_status = opts["status"].strip().lower()
                if raw_status == "all":
                    status_filter = None
                else:
                    try:
                        status_filter = BoardTaskStatus(raw_status)
                    except ValueError as exc:
                        raise BoardError(
                            f"invalid --status value '{opts['status']}'",
                            help_text="Valid statuses: all, open, in_progress, done, cancelled",
                            code="invalid_status",
                            exit_code=2,
                        ) from exc
            limit = 100
            if "limit" in opts:
                try:
                    limit = int(opts["limit"])
                    if limit <= 0:
                        raise ValueError("limit must be > 0")
                except ValueError as exc:
                    raise BoardError(
                        f"invalid --limit value '{opts['limit']}' (must be positive integer)",
                        help_text="Run `board list --limit 50`",
                        code="invalid_limit",
                        exit_code=2,
                    ) from exc
            notes_limit = 5
            if "notes" in opts:
                try:
                    notes_limit = int(opts["notes"])
                    if notes_limit < 0:
                        raise ValueError("notes must be >= 0")
                except ValueError as exc:
                    raise BoardError(
                        f"invalid --notes value '{opts['notes']}' (must be >= 0 integer)",
                        help_text="Run `board list --notes 10`",
                        code="invalid_notes_limit",
                        exit_code=2,
                    ) from exc

            state = board.list_state(status=status_filter, limit=limit, notes_limit=notes_limit)
            if state["integration_state"] in (str(IntegrationState.UNLOCKED), str(IntegrationState.IN_PROGRESS)):
                offboard_peers = board.get_active_offboard_peers(exclude_worker=effective_worker)
                offboard_warning = _format_active_offboard_peers_warning(offboard_peers)
                if offboard_peers:
                    state["active_offboard_peers"] = offboard_peers
                if offboard_warning:
                    state["offboard_peers_warning"] = offboard_warning
            hold_notice: str | None = None
            if effective_worker and effective_worker.strip():
                with contextlib.suppress(BoardError):
                    hold_notice = board.build_hold_age_reminder(effective_worker)
            if json_mode:
                if hold_notice:
                    state["hold_notice"] = hold_notice
                resp = _format_ok_json(state)
            else:
                text = _format_list_text(state, status_filter=status_filter)
                if hold_notice:
                    text += f"{hold_notice}\n"
                resp = RpcResponseFrame(exit_code=0, stdout=text)

        elif subcmd == "show":
            pos, opts = _parse_subcommand_args(
                "show",
                sub_args,
                value_flags={"--notes": "notes"},
                valid_flags_help="--notes <N>, --json",
            )
            if len(pos) != 1:
                raise BoardError(
                    "exactly one <task_id> is required for `show`",
                    help_text="Run `board show <task_id>`",
                    code="missing_task_id",
                    exit_code=2,
                )
            notes_limit = 20
            if "notes" in opts:
                try:
                    notes_limit = int(opts["notes"])
                    if notes_limit < 0:
                        raise ValueError("notes must be >= 0")
                except ValueError as exc:
                    raise BoardError(
                        f"invalid --notes value '{opts['notes']}' (must be >= 0 integer)",
                        help_text="Run `board show <task_id> --notes 20`",
                        code="invalid_notes_limit",
                        exit_code=2,
                    ) from exc
            detail = board.show_task(pos[0], notes_limit=notes_limit)
            if json_mode:
                resp = _format_ok_json(detail)
            else:
                resp = RpcResponseFrame(exit_code=0, stdout=_format_show_text(detail))

        elif subcmd == str(BoardAction.POST):
            pos, opts = _parse_subcommand_args(
                "post",
                sub_args,
                value_flags={"--desc": "desc", "--description": "desc"},
                bool_flags={"--claim": "claim", "-c": "claim"},
                valid_flags_help='--desc "<scope & acceptance>", --claim (-c), --json',
                forbid_attachments=True,
            )
            if not pos:
                raise BoardError(
                    "task title is required for `post`",
                    help_text='Run `board post "<title>" --desc "<scope & acceptance>"` (add `--claim` to claim atomically)',
                    code="missing_title",
                    exit_code=2,
                )
            if len(pos) > 1:
                raise BoardError(
                    "too many positional arguments for `post`; quote the title string",
                    help_text='Run `board post "<title>" --desc "<scope & acceptance>"` (add `--claim` to claim atomically)',
                    code="unexpected_args",
                    exit_code=2,
                )
            actor = _require_worker(effective_worker, "post")
            auto_claim = "claim" in opts
            task, reverted_id = board.post_task(
                pos[0], desc=opts.get("desc", ""), worker_id=actor, claim=auto_claim
            )
            all_other = [
                t
                for t in board.list_tasks(limit=1000)
                if t.id != task.id and t.status != BoardTaskStatus.CANCELLED
            ]
            if len(all_other) > 6:
                active_other = [t for t in all_other if t.status != BoardTaskStatus.DONE]
                done_other = [t for t in all_other if t.status == BoardTaskStatus.DONE]
                if len(active_other) >= 6:
                    shown_other = active_other[-6:]
                else:
                    need_done = 6 - len(active_other)
                    shown_other = sorted(
                        [*active_other, *done_other[-need_done:]],
                        key=lambda item: item.seq,
                    )
            else:
                shown_other = all_other

            existing_entries = [
                {
                    "id": item.id,
                    "status": str(item.status),
                    "claimed_by": item.claimed_by,
                    "title": item.title,
                }
                for item in shown_other
            ]

            if json_mode:
                payload: dict[str, Any] = {
                    "task": task.to_dict(),
                    "reverted_integration_task_id": reverted_id,
                    "integration_topology_hint": INTEGRATION_TOPOLOGY_HINT,
                }
                if auto_claim:
                    payload["claimed"] = True
                if existing_entries:
                    payload["existing_tasks"] = existing_entries
                resp = _format_ok_json(payload)
            else:
                if auto_claim:
                    lines = [f'posted & claimed: {task.id} ({task.status} by {task.claimed_by}) "{task.title}"']
                else:
                    lines = [f'posted: {task.id} ({task.status}) "{task.title}"']
                if reverted_id is not None:
                    lines.append(
                        f"rework: reverted {INTEGRATION_TASK_TAG} task {reverted_id}; "
                        "integration will re-unlock once all normal tasks are done"
                    )
                if existing_entries:
                    lines.append(f"existing_tasks[{len(existing_entries)}]{{id,status,claimed_by,title}}:")
                    for item in existing_entries:
                        lines.append(
                            f"  {_toon_cell(item['id'])},{_toon_cell(item['status'])},"
                            f"{_toon_cell(item['claimed_by'])},{_toon_cell(item['title'])}"
                        )
                    if len(all_other) > len(existing_entries):
                        lines.append(
                            f"showing: {len(existing_entries)} of {len(all_other)} other tasks; "
                            "run `board list` to see all"
                        )
                    if auto_claim:
                        lines.append(
                            f'help: Run `board done {task.id} -m "<summary>"` when finished, '
                            f"`board release {task.id}` to release, or if {task.id} duplicates an existing task "
                            f'withdraw it via `board cancel {task.id} -m "duplicate of <existing_id>"`'
                        )
                    else:
                        lines.append(
                            f"help: Run `board claim {task.id}` to start, or if {task.id} duplicates an existing task "
                            f'withdraw it via `board cancel {task.id} -m "duplicate of <existing_id>"` '
                            '(use `board note "<short broadcast>"` for announcements, not `board post`)'
                        )
                elif auto_claim:
                    lines.append(
                        f'help: Run `board done {task.id} -m "<summary>"` when finished, '
                        f"or `board release {task.id}` to release (max 1 in_progress task per worker)"
                    )
                else:
                    lines.append(
                        f"help: Run `board claim {task.id}` to claim this task "
                        '(use `board note "<short broadcast>"` for announcements, not `board post`)'
                    )
                lines.append(f"topology: {INTEGRATION_TOPOLOGY_HINT}")
                resp = RpcResponseFrame(exit_code=0, stdout="\n".join(lines) + "\n")

        elif subcmd == str(BoardAction.CLAIM):
            pos, opts = _parse_subcommand_args(
                "claim",
                sub_args,
                value_flags={},
                bool_flags={"--next": "next"},
                valid_flags_help="--next, --json",
            )
            use_next = "next" in opts
            if use_next and pos:
                raise BoardError(
                    "cannot combine --next with explicit task ID(s)",
                    help_text="Run either `board claim --next` or `board claim <task_id>`",
                    code="conflicting_args",
                    exit_code=2,
                )
            if not use_next and len(pos) == 0:
                raise BoardError(
                    "<task_id> or --next is required for `claim`",
                    help_text="Run `board claim --next` or `board claim <task_id>` (max 1 in_progress task per worker)",
                    code="missing_task_id",
                    exit_code=2,
                )
            if len(pos) > 1:
                joined = ", ".join(pos)
                first_id = pos[0]
                raise BoardError(
                    f"cannot claim multiple tasks at once ({joined}): "
                    "each worker may hold at most 1 in_progress task at a time",
                    help_text=(
                        f"Claim one task first with `board claim {first_id}`; finish it with "
                        f'`board done {first_id} -m "<summary>"` or release it with '
                        f"`board release {first_id}` before claiming another "
                        "(never chain multiple claims or announce ownership of unclaimed tasks)"
                    ),
                    code="multiple_claim_not_allowed",
                    exit_code=2,
                    extra={"requested_task_ids": list(pos)},
                )
            actor = _require_worker(effective_worker, "claim")
            task = board.claim_next_task(actor) if use_next else board.claim_task(pos[0], worker_id=actor)
            offboard_peers = board.get_active_offboard_peers(exclude_worker=actor) if task.is_integration else []
            offboard_warning = _format_active_offboard_peers_warning(offboard_peers) if task.is_integration else None
            if json_mode:
                claim_payload: dict[str, Any] = {"task": task.to_dict()}
                if task.is_integration:
                    if offboard_peers:
                        claim_payload["active_offboard_peers"] = offboard_peers
                    if offboard_warning:
                        claim_payload["offboard_peers_warning"] = offboard_warning
                resp = _format_ok_json(claim_payload)
            else:
                lines = [f'claimed: {task.id} ({task.status} by {task.claimed_by}) "{task.title}"']
                if task.description:
                    desc_preview = task.description
                    if len(desc_preview) > 500:
                        desc_preview = (
                            f"{desc_preview[:500]}... (truncated, {len(task.description)} chars total; "
                            f"run `board show {task.id}` for full description)"
                        )
                    lines.append(f"desc: {desc_preview}")
                if task.is_integration:
                    if offboard_warning:
                        lines.append(offboard_warning)
                    lines.append(
                        "help: WARNING: board finalize immediately terminates ALL peer workers and exports trunk for grading. "
                        "Coordinate via board note or wait for active peers before running board finalize. "
                        'Run `board finalize -m "<summary>"` when integration passes, '
                        'or `board post "<title>" --desc "<scope>"` if a gap is found'
                    )
                else:
                    lines.append(
                        f'help: Run `board done {task.id} -m "<summary>"` when finished, '
                        f"or `board release {task.id}` to release before claiming another task "
                        "(max 1 in_progress task per worker)"
                    )
                resp = RpcResponseFrame(exit_code=0, stdout="\n".join(lines) + "\n")

        elif subcmd == str(BoardAction.DONE):
            pos, opts = _parse_subcommand_args(
                "done",
                sub_args,
                value_flags={"-m": "summary", "--message": "summary", "--note": "summary"},
                valid_flags_help='-m "<summary>", --note "<summary>", --json',
            )
            if len(pos) != 1:
                raise BoardError(
                    "exactly one <task_id> is required for `done`",
                    help_text='Run `board done <task_id> -m "<summary>"`',
                    code="missing_task_id",
                    exit_code=2,
                )
            actor = _require_worker(effective_worker, "done")
            task, already_done, unlocked = board.complete_task(
                pos[0], worker_id=actor, summary=opts.get("summary", "")
            )
            if json_mode:
                done_payload: dict[str, Any] = {
                    "task": task.to_dict(),
                    "already_done": already_done,
                    "integration_task": unlocked.to_dict() if unlocked is not None else None,
                }
                if not already_done and unlocked is None:
                    open_tasks = board.list_tasks(status=BoardTaskStatus.OPEN, limit=1000)
                    if open_tasks:
                        done_payload["open_tasks_total"] = len(open_tasks)
                        done_payload["open_tasks"] = [
                            {"id": item.id, "title": _short_title(item.title)} for item in open_tasks[:3]
                        ]
                    else:
                        now_dt = datetime.now(UTC)
                        peer_active = [
                            item
                            for item in board.list_tasks(status=BoardTaskStatus.IN_PROGRESS, limit=1000)
                            if item.claimed_by != actor
                        ]
                        if peer_active:
                            done_payload["peer_in_progress"] = [
                                {
                                    "id": item.id,
                                    "claimed_by": item.claimed_by,
                                    "age": _format_compact_age(
                                        _hold_age_seconds(item.claimed_at, item.updated_at, now_dt=now_dt)
                                    ),
                                    "title": _short_title(item.title),
                                }
                                for item in peer_active
                            ]
                resp = _format_ok_json(done_payload)
            elif already_done:
                resp = RpcResponseFrame(exit_code=0, stdout=f"done: {task.id} already done (no-op)\n")
            else:
                lines = [f'done: {task.id} (by {actor}) "{task.title}"']
                if unlocked is not None:
                    lines.append(f'integration_unlocked: {unlocked.id} "{unlocked.title}"')
                    lines.append(f"help: All normal tasks are done; run `board claim {unlocked.id}` to verify integration")
                else:
                    open_tasks = board.list_tasks(status=BoardTaskStatus.OPEN, limit=1000)
                    if open_tasks:
                        top_open = open_tasks[:3]
                        lines.append(f"open_tasks[{len(top_open)}]{{id,title}}:")
                        for item in top_open:
                            lines.append(f"  {_toon_cell(item.id)},{_toon_cell(_short_title(item.title))}")
                        if len(open_tasks) > len(top_open):
                            lines.append(
                                f"showing: {len(top_open)} of {len(open_tasks)} open tasks; "
                                "run `board list --status open` to see all"
                            )
                        lines.append(
                            f"help: {len(open_tasks)} open task(s) remain; "
                            f"run `board claim --next` (or `board claim {top_open[0].id}`) to claim the next open task"
                        )
                    else:
                        now_dt = datetime.now(UTC)
                        peer_active = [
                            item
                            for item in board.list_tasks(status=BoardTaskStatus.IN_PROGRESS, limit=1000)
                            if item.claimed_by != actor
                        ]
                        if peer_active:
                            lines.append(f"peer_in_progress[{len(peer_active)}]{{id,claimed_by,age,title}}:")
                            for item in peer_active:
                                age_cell = _format_compact_age(
                                    _hold_age_seconds(item.claimed_at, item.updated_at, now_dt=now_dt)
                                )
                                lines.append(
                                    f"  {_toon_cell(item.id)},{_toon_cell(item.claimed_by)},"
                                    f"{_toon_cell(age_cell)},{_toon_cell(_short_title(item.title))}"
                                )
                            lines.append(
                                'help: Before starting follow-up edits/stress-tests, register atomically via '
                                'board post "<title>" --claim (so peers & [INTEGRATION] see you are active); '
                                "otherwise reply briefly with no tool calls to wait idle. "
                                "Avoid `sleep` polling loops (the harness wakes you automatically)."
                            )
                        else:
                            integ_state, integ_task = board.integration_state()
                            if integ_state == IntegrationState.UNLOCKED and integ_task is not None:
                                lines.append(f'integration_unlocked: {integ_task.id} "{integ_task.title}"')
                                lines.append(
                                    f"help: All normal tasks are done; run `board claim {integ_task.id}` to verify integration"
                                )
                            else:
                                lines.append(
                                    'help: No open tasks remain; run `board list` to inspect board state '
                                    'or register follow-up work via board post "<title>" --claim'
                                )
                resp = RpcResponseFrame(exit_code=0, stdout="\n".join(lines) + "\n")

        elif subcmd == str(BoardAction.CANCEL):
            pos, opts = _parse_subcommand_args(
                "cancel",
                sub_args,
                value_flags={"-m": "reason", "--message": "reason", "--note": "reason", "--reason": "reason"},
                valid_flags_help='-m "<reason>", --reason "<reason>", --json',
            )
            if len(pos) != 1:
                raise BoardError(
                    "exactly one <task_id> is required for `cancel`",
                    help_text='Run `board cancel <task_id> [-m "<reason>"]`',
                    code="missing_task_id",
                    exit_code=2,
                )
            actor = _require_worker(effective_worker, "cancel")
            task, already_cancelled, unlocked = board.cancel_task(
                pos[0], worker_id=actor, reason=opts.get("reason", "")
            )
            if json_mode:
                resp = _format_ok_json(
                    {
                        "task": task.to_dict(),
                        "already_cancelled": already_cancelled,
                        "integration_task": unlocked.to_dict() if unlocked is not None else None,
                    }
                )
            elif already_cancelled:
                resp = RpcResponseFrame(exit_code=0, stdout=f"cancel: {task.id} already cancelled (no-op)\n")
            else:
                reason_suffix = f' — "{task.result}"' if task.result else ""
                lines = [f'cancelled: {task.id} (by {actor}) "{task.title}"{reason_suffix}']
                if unlocked is not None:
                    lines.append(f'integration_unlocked: {unlocked.id} "{unlocked.title}"')
                    lines.append(
                        f"help: All remaining normal tasks are done; run `board claim {unlocked.id}` to verify integration"
                    )
                else:
                    lines.append("help: Run `board list --status open` to inspect remaining open tasks")
                resp = RpcResponseFrame(exit_code=0, stdout="\n".join(lines) + "\n")

        elif subcmd == str(BoardAction.NOTE):
            pos, opts = _parse_subcommand_args(
                "note",
                sub_args,
                value_flags={"--task": "task_id"},
                valid_flags_help="--task <task_id>, --json",
                forbid_attachments=True,
            )
            if not pos:
                raise BoardError(
                    "note message is required for `note`",
                    help_text=f'Run `board note "<short broadcast>"` (max {board.max_note_chars} chars)',
                    code="missing_note",
                    exit_code=2,
                )
            if len(pos) == 1:
                note_task_id = opts.get("task_id")
                note_body = pos[0]
            elif len(pos) == 2 and "task_id" not in opts:
                note_task_id = pos[0]
                note_body = pos[1]
            else:
                raise BoardError(
                    "too many positional arguments for `note`; quote the message string",
                    help_text='Run `board note "<short broadcast>"` or `board note <task_id> "<message>"`',
                    code="unexpected_args",
                    exit_code=2,
                )
            actor = _require_worker(effective_worker, "note")
            note = board.post_note(note_body, worker_id=actor, task_id=note_task_id)
            hold_notice = board.build_hold_age_reminder(actor)
            if json_mode:
                note_payload: dict[str, Any] = {"note": note.to_dict()}
                if hold_notice:
                    note_payload["hold_notice"] = hold_notice
                resp = _format_ok_json(note_payload)
            else:
                scope = f", task {note.task_id}" if note.task_id else ""
                text = f'note: #{note.id} (by {note.worker_id}{scope}) "{note.body}"\n'
                if hold_notice:
                    text += f"{hold_notice}\n"
                resp = RpcResponseFrame(exit_code=0, stdout=text)

        elif subcmd == str(BoardAction.RELEASE):
            pos, opts = _parse_subcommand_args(
                "release",
                sub_args,
                value_flags={"-m": "reason", "--message": "reason", "--note": "reason", "--reason": "reason"},
                valid_flags_help='-m "<reason>", --note "<reason>", --json',
            )
            if len(pos) != 1:
                raise BoardError(
                    "exactly one <task_id> is required for `release`",
                    help_text="Run `board release <task_id>`",
                    code="missing_task_id",
                    exit_code=2,
                )
            actor = _require_worker(effective_worker, "release")
            task, already_open = board.release_task(pos[0], worker_id=actor, reason=opts.get("reason", ""))
            if json_mode:
                resp = _format_ok_json({"task": task.to_dict(), "already_open": already_open})
            elif already_open:
                resp = RpcResponseFrame(exit_code=0, stdout=f"release: {task.id} already open (no-op)\n")
            else:
                resp = RpcResponseFrame(exit_code=0, stdout=f'released: {task.id} (open) "{task.title}"\n')

        elif subcmd == str(BoardAction.FINALIZE):
            pos, opts = _parse_subcommand_args(
                "finalize",
                sub_args,
                value_flags={"-m": "summary", "--message": "summary", "--note": "summary"},
                valid_flags_help='-m "<summary>", --note "<summary>", --json',
            )
            if pos:
                raise BoardError(
                    f"unexpected positional argument(s) for `finalize`: {' '.join(pos)}",
                    help_text='Run `board finalize -m "<summary>"`',
                    code="unexpected_args",
                    exit_code=2,
                )
            actor = _require_worker(effective_worker, "finalize")
            task, signal = board.finalize(worker_id=actor, summary=opts.get("summary", ""))
            if json_mode:
                resp = _format_ok_json(
                    {
                        "finalized": True,
                        "task": task.to_dict(),
                        "finalized_by": signal.triggered_by,
                        "finalized_at": signal.ts,
                        "summary": signal.summary,
                        "shutdown_broadcast": True,
                    }
                )
            else:
                summary_suffix = f' — "{signal.summary}"' if signal.summary else ""
                resp = RpcResponseFrame(
                    exit_code=0,
                    stdout=(
                        f"finalized: {task.id} (by {signal.triggered_by}){summary_suffix}\n"
                        "broadcast: graceful team shutdown signaled\n"
                    ),
                )

        if resp is None:
            raise BoardError(
                f"unknown subcommand '{subcmd}'",
                help_text="valid subcommands: list, show, post, claim, done, cancel, note, release, finalize",
                code="unknown_subcommand",
                exit_code=2,
            )

        notices = _consume_notices_for_cli(board, effective_worker)
        return _apply_worker_notices(resp, notices, json_mode=json_mode)
    except BoardError as err:
        resp = _format_error_response(err, json_mode=json_mode)
        if err.exit_code == 1:
            notices = _consume_notices_for_cli(board, effective_worker)
            resp = _apply_worker_notices(resp, notices, json_mode=json_mode)
        return resp
    except Exception as exc:  # pragma: no cover - defensive guard
        err = BoardError(
            f"internal board error: {exc}",
            help_text="Retry or inspect host board logs",
            code="internal_error",
            exit_code=1,
        )
        return _format_error_response(err, json_mode=json_mode)


# ---------------------------------------------------------------------------
# Host AF_UNIX RPC server (`pf.rpc.v2` <-> C11 `native/build/board`)
# ---------------------------------------------------------------------------


def _bind_unix_socket(sock: socket.socket, path: Path) -> None:
    """Bind AF_UNIX socket with `/proc/self/fd/<dirfd>/<name>` fallback for paths > 104 bytes."""
    raw = os.fsencode(str(path))
    if len(raw) <= 104:
        sock.bind(str(path))
        return
    dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        sock.bind(f"/proc/self/fd/{dfd}/{path.name}")
    finally:
        os.close(dfd)


def _read_jsonl_line(conn: socket.socket, *, max_bytes: int = MAX_RPC_REQUEST_BYTES) -> bytes:
    """Read a single newline-terminated frame up to `max_bytes`."""
    buf = bytearray()
    while True:
        chunk = conn.recv(65536)
        if not chunk:
            return bytes(buf)
        buf.extend(chunk)
        nl = buf.find(b"\n")
        if nl >= 0:
            if nl + 1 > max_bytes:
                raise ValueError(f"RPC request frame exceeds {max_bytes} bytes")
            return bytes(buf[: nl + 1])
        if len(buf) > max_bytes:
            raise ValueError(f"RPC request frame exceeds {max_bytes} bytes")


_BOARD_RPC_OPTS_WITH_ARG = frozenset({"--worker", "--sock", "--format"})


def _detect_board_rpc_subcommand(argv: Sequence[str], *, is_free: bool) -> str:
    """Extract the managed `board` subcommand from RPC `argv` without altering arguments."""
    idx = 0
    tokens = [str(t) for t in argv]
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--":
            idx += 1
            if idx < len(tokens):
                return tokens[idx]
            break
        if tok in _BOARD_RPC_OPTS_WITH_ARG:
            idx += 2
            continue
        if tok in ("-h", "--help"):
            return "help"
        if tok in ("-v", "-V", "--version"):
            return "version"
        if tok.startswith("-"):
            idx += 1
            continue
        return tok
    return "status" if is_free else "list"


def _board_argv_has_worker_override(argv: Sequence[str]) -> bool:
    for tok in argv:
        if tok == "--":
            break
        if tok == "--worker" or tok.startswith("--worker="):
            return True
    return False


class BoardRpcServer:
    """Host AF_UNIX JSONL RPC server backing the static C11 `board` binary (`v1` & `v2`).

    For `FreeCollabBoardService` (`pf.board.v2`), `bound_worker_id` is mandatory: every
    container connects to its own dedicated host-bound socket, and caller identity is
    derived strictly from the connection while rejecting conflicting `frame.worker_id`
    or `--worker` override attempts (NOTE-531 §3.2, T-19).
    """

    def __init__(
        self,
        board: BoardService | FreeCollabBoardService,
        sock_path: Path | str,
        *,
        bound_worker_id: str | None = None,
        socket_mode: int = 0o666,
        backlog: int = 64,
        cli_recorder: CliExecRecorderHub | None = None,
    ) -> None:
        if isinstance(board, FreeCollabBoardService):
            if not bound_worker_id or not bound_worker_id.strip():
                raise ValueError(
                    "bound_worker_id is required for FreeCollabBoardService RPC endpoints "
                    "(each container must bind an authenticated per-worker socket)"
                )
            bound_worker_id = validate_identifier(bound_worker_id.strip(), field_name="bound_worker_id")
        elif bound_worker_id is not None:
            bound_worker_id = validate_identifier(bound_worker_id.strip(), field_name="bound_worker_id")

        self.board = board
        self.sock_path = Path(sock_path)
        self.bound_worker_id = bound_worker_id
        self.socket_mode = socket_mode
        self.backlog = backlog
        self._cli_recorder = cli_recorder

        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._conn_lock = threading.Lock()
        self._conn_threads: set[threading.Thread] = set()

    def start(self) -> BoardRpcServer:
        if self._sock is not None:
            return self
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        self.sock_path.unlink(missing_ok=True)

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            _bind_unix_socket(sock, self.sock_path)
            os.chmod(self.sock_path, self.socket_mode)
            sock.listen(self.backlog)
            sock.settimeout(0.1)
        except Exception:
            sock.close()
            raise

        self._stop.clear()
        self._sock = sock
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="pf-board-rpc-accept",
            daemon=True,
        )
        self._accept_thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=3.0)
            self._accept_thread = None
        with self._conn_lock:
            threads = list(self._conn_threads)
        for t in threads:
            t.join(timeout=3.0)
        self.sock_path.unlink(missing_ok=True)

    def __enter__(self) -> BoardRpcServer:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            worker = threading.Thread(
                target=self._handle_connection,
                args=(conn,),
                name="pf-board-rpc-conn",
                daemon=True,
            )
            with self._conn_lock:
                self._conn_threads.add(worker)
            worker.start()

    def _handle_connection(self, conn: socket.socket) -> None:
        current = threading.current_thread()
        recorder = self._cli_recorder
        try:
            with conn:
                conn.settimeout(5.0)
                try:
                    raw_line = _read_jsonl_line(conn)
                except (TimeoutError, OSError):
                    return
                except ValueError as exc:
                    inv = (
                        recorder.begin_invocation(
                            family=str(CliExecFamily.BOARD),
                            subcommand="invalid",
                            worker_id=self.bound_worker_id,
                        )
                        if recorder is not None
                        else None
                    )
                    resp = _format_error_response(
                        BoardError(str(exc), code="invalid_rpc_frame", exit_code=2),
                        json_mode=False,
                    )
                    send_ok = True
                    try:
                        conn.sendall(resp.to_jsonl())
                    except OSError:
                        send_ok = False
                    if recorder is not None and inv is not None:
                        recorder.finish_invocation(
                            inv,
                            result=CliExecResult.REJECTED if send_ok else CliExecResult.NO_RESPONSE,
                            exit_code=resp.exit_code,
                        )
                    return

                if not raw_line:
                    return

                try:
                    frame = parse_rpc_client_frame(raw_line)
                except ValueError as exc:
                    inv = (
                        recorder.begin_invocation(
                            family=str(CliExecFamily.BOARD),
                            subcommand="invalid",
                            worker_id=self.bound_worker_id,
                        )
                        if recorder is not None
                        else None
                    )
                    resp = _format_error_response(
                        BoardError(f"invalid RPC request: {exc}", code="invalid_rpc_frame", exit_code=2),
                        json_mode=False,
                    )
                    send_ok = True
                    try:
                        conn.sendall(resp.to_jsonl())
                    except OSError:
                        send_ok = False
                    if recorder is not None and inv is not None:
                        recorder.finish_invocation(
                            inv,
                            result=CliExecResult.REJECTED if send_ok else CliExecResult.NO_RESPONSE,
                            exit_code=resp.exit_code,
                        )
                    return

                if isinstance(frame, RpcCancelFrame):
                    inv = (
                        recorder.begin_invocation(
                            family=str(CliExecFamily.BOARD),
                            subcommand="cancel",
                            worker_id=self.bound_worker_id,
                        )
                        if recorder is not None
                        else None
                    )
                    resp = RpcResponseFrame(exit_code=130, cancelled=True)
                    send_ok = True
                    try:
                        conn.sendall(resp.to_jsonl())
                    except OSError:
                        send_ok = False
                    if recorder is not None and inv is not None:
                        recorder.finish_invocation(
                            inv,
                            result=CliExecResult.CANCELLED if send_ok else CliExecResult.NO_RESPONSE,
                            exit_code=resp.exit_code,
                        )
                    return

                assert isinstance(frame, RpcRequestFrame)
                is_free = isinstance(self.board, FreeCollabBoardService)
                if recorder is not None:
                    eff_worker = (
                        self.bound_worker_id
                        if self.bound_worker_id is not None
                        else (frame.worker_id or frame.session_id)
                    )
                    inv = recorder.begin_invocation(
                        family=str(CliExecFamily.BOARD),
                        subcommand=_detect_board_rpc_subcommand(frame.argv, is_free=is_free),
                        worker_id=eff_worker,
                        attempt_id=frame.attempt_id,
                    )
                else:
                    inv = None
                rec_result: CliExecResult
                try:
                    if is_free:
                        assert isinstance(self.board, FreeCollabBoardService)
                        resp = dispatch_free_collab_cli(
                            self.board,
                            frame.argv,
                            worker_id=self.bound_worker_id,
                            claimed_worker_id=frame.worker_id,
                            session_id=frame.session_id,
                        )
                    else:
                        resp = dispatch_board_cli(
                            self.board,
                            frame.argv,
                            worker_id=frame.worker_id if self.bound_worker_id is None else self.bound_worker_id,
                            session_id=frame.session_id,
                        )
                except Exception as exc:
                    resp = _format_error_response(
                        BoardError(f"internal board RPC error: {exc}", code="internal_error", exit_code=1),
                        json_mode=False,
                    )
                    rec_result = CliExecResult.ERROR
                else:
                    is_auth_reject = (
                        is_free
                        and resp.exit_code != 0
                        and (
                            _board_argv_has_worker_override(frame.argv)
                            or (
                                bool(frame.worker_id and frame.worker_id.strip())
                                and frame.worker_id.strip() != self.bound_worker_id
                            )
                        )
                    )
                    if is_auth_reject:
                        rec_result = CliExecResult.REJECTED
                    elif resp.cancelled:
                        rec_result = CliExecResult.CANCELLED
                    elif resp.exit_code == 0:
                        rec_result = CliExecResult.OK
                    else:
                        rec_result = CliExecResult.NONZERO

                send_ok = True
                try:
                    conn.sendall(resp.to_jsonl())
                except OSError:
                    send_ok = False
                if recorder is not None and inv is not None:
                    recorder.finish_invocation(
                        inv,
                        result=rec_result if send_ok else CliExecResult.NO_RESPONSE,
                        exit_code=resp.exit_code,
                    )
        finally:
            with self._conn_lock:
                self._conn_threads.discard(current)


class PerWorkerBoardRpcPool:
    """Manage one isolated, connection-authenticated `BoardRpcServer` per worker (`<base_dir>/<wid>/board.sock`)."""

    def __init__(
        self,
        board: FreeCollabBoardService,
        base_dir: Path | str,
        worker_ids: Sequence[str],
        *,
        socket_mode: int = 0o666,
        backlog: int = 64,
        cli_recorder: CliExecRecorderHub | None = None,
    ) -> None:
        self.board = board
        self.base_dir = Path(base_dir)
        self.worker_ids = tuple(validate_identifier(w, field_name="worker_id") for w in worker_ids)
        self.socket_mode = socket_mode
        self.backlog = backlog
        self._cli_recorder = cli_recorder
        self._servers: dict[str, BoardRpcServer] = {}

    def worker_dir(self, worker_id: str) -> Path:
        return self.base_dir / worker_id

    def socket_path_for(self, worker_id: str) -> Path:
        return self.worker_dir(worker_id) / "board.sock"

    def start(self) -> PerWorkerBoardRpcPool:
        started: list[BoardRpcServer] = []
        try:
            for wid in self.worker_ids:
                if wid in self._servers:
                    continue
                wdir = self.worker_dir(wid)
                wdir.mkdir(parents=True, exist_ok=True)
                srv = BoardRpcServer(
                    self.board,
                    wdir / "board.sock",
                    bound_worker_id=wid,
                    socket_mode=self.socket_mode,
                    backlog=self.backlog,
                    cli_recorder=self._cli_recorder,
                ).start()
                self._servers[wid] = srv
                started.append(srv)
        except Exception:
            for srv in started:
                with contextlib.suppress(Exception):
                    srv.close()
            raise
        return self

    def close(self) -> None:
        servers = list(self._servers.values())
        self._servers.clear()
        for srv in servers:
            with contextlib.suppress(Exception):
                srv.close()

    def __enter__(self) -> PerWorkerBoardRpcPool:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = [
    "DEFAULT_HOLD_REMINDER_MIN_AGE_SEC",
    "FREE_BOARD_SUBCOMMANDS",
    "INTEGRATION_TOPOLOGY_HINT",
    "AcceptanceEpochRecord",
    "BoardError",
    "BoardEvent",
    "BoardEventAction",
    "BoardNote",
    "BoardRpcServer",
    "BoardService",
    "BoardSummary",
    "BoardTask",
    "FinalizeGateResult",
    "FreeBoardError",
    "FreeBoardEvent",
    "FreeBoardEventAction",
    "FreeBoardNote",
    "FreeBoardSummary",
    "FreeCollabBoardService",
    "FreeShutdownSignal",
    "FreeWakeupResult",
    "IntegrationState",
    "MemberRecord",
    "PerWorkerBoardRpcPool",
    "ShutdownSignal",
    "WakeupResult",
    "build_worker1_kickoff_prompt",
    "detect_board_protocol",
    "dispatch_board_cli",
    "dispatch_free_collab_cli",
    "format_free_help_text",
    "load_collaboration_metrics",
    "open_board_service",
    "resolve_board_protocol_for_resume",
]
