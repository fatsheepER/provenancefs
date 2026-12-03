"""Host-only SQLite session archive (`session.sqlite3`) with Operator Sovereignty checks.

Conforms strictly to `RUNNER_REQUIRED_TABLES["session"]` in `pf_runner/contracts.py`:
- `attempts(id, logical_id, started, status, charge_for_fuse, ...)`
- `events(id, kind, detail, ...)`
- `receipts(id, logical_id, name, result, ...)`
- `checkpoint(id, state)`

All integrity / drift validations emit clear `IntegrityWarning` logs and metadata records
and NEVER hard-block startup or `--resume`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pf_runner.contracts import (
    RUNNER_REQUIRED_TABLES,
    SESSION_DB_FILENAME,
    IntegrityWarning,
)
from pf_runner.host_provider import ModelUsage

logger = logging.getLogger(__name__)


def encode(value: Any) -> str:
    """Canonical compact JSON serialization (rejecting NaN/Infinity)."""
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def redact(value: Any, secrets: set[str] | frozenset[str]) -> Any:
    """Recursively redact host secret strings before persisting to SQLite."""
    if not secrets:
        return value
    if isinstance(value, str):
        for key in secrets:
            if key:
                value = value.replace(key, "[REDACTED]")
        return value
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if isinstance(value, dict):
        return {redact(key, secrets): redact(item, secrets) for key, item in value.items()}
    return value


def _ensure_body_storage(db: sqlite3.Connection) -> None:
    row = db.execute("SELECT type FROM sqlite_master WHERE name='bodies'").fetchone()
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS body_messages(
            id INTEGER PRIMARY KEY,
            hash TEXT UNIQUE NOT NULL,
            json TEXT NOT NULL
        )
        """
    )
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS body_templates(
            hash TEXT PRIMARY KEY,
            prefix TEXT NOT NULL,
            suffix TEXT NOT NULL
        )
        """
    )
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS body_entries(
            hash TEXT PRIMARY KEY,
            template_hash TEXT NOT NULL,
            message_ids TEXT NOT NULL
        )
        """
    )
    if row is not None and row[0] == "table":
        db.execute("ALTER TABLE bodies RENAME TO bodies_legacy")
    has_legacy = (
        db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='bodies_legacy'").fetchone() is not None
    )
    if row is None or row[0] == "table":
        if has_legacy:
            db.execute(
                """
                CREATE VIEW IF NOT EXISTS bodies AS
                SELECT hash, json FROM bodies_legacy
                UNION ALL
                SELECT
                    e.hash AS hash,
                    t.prefix || COALESCE((
                        SELECT group_concat(m.json, ',' ORDER BY je.key)
                        FROM json_each(e.message_ids) AS je
                        JOIN body_messages AS m ON m.id = je.value
                    ), '') || t.suffix AS json
                FROM body_entries AS e
                JOIN body_templates AS t ON t.hash = e.template_hash
                WHERE NOT EXISTS (SELECT 1 FROM bodies_legacy AS lb WHERE lb.hash = e.hash)
                """
            )
        else:
            db.execute(
                """
                CREATE VIEW IF NOT EXISTS bodies AS
                SELECT
                    e.hash AS hash,
                    t.prefix || COALESCE((
                        SELECT group_concat(m.json, ',' ORDER BY je.key)
                        FROM json_each(e.message_ids) AS je
                        JOIN body_messages AS m ON m.id = je.value
                    ), '') || t.suffix AS json
                FROM body_entries AS e
                JOIN body_templates AS t ON t.hash = e.template_hash
                """
            )


def _ensure_attempt_columns(db: sqlite3.Connection) -> None:
    """Idempotently add v2 accounting columns (`purpose`, token breakdown) on existing DBs."""
    existing = {str(r[1]) for r in db.execute("PRAGMA table_info(attempts)").fetchall()}
    additions = [
        ("purpose", "TEXT NOT NULL DEFAULT 'turn'"),
        ("input_tokens", "INTEGER"),
        ("output_tokens", "INTEGER"),
        ("cached_tokens", "INTEGER"),
        ("reasoning_tokens", "INTEGER"),
    ]
    for col, spec in additions:
        if col not in existing:
            db.execute(f"ALTER TABLE attempts ADD COLUMN {col} {spec}")


def store_body(db: sqlite3.Connection, digest: str, body: str, parsed: Any = None) -> None:
    """Store a serialized request body with lossless message/item-level deduplication."""
    if db.execute("SELECT 1 FROM body_entries WHERE hash=?", (digest,)).fetchone() is not None:
        return
    if (
        db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='bodies_legacy'").fetchone() is not None
        and db.execute("SELECT 1 FROM bodies_legacy WHERE hash=?", (digest,)).fetchone() is not None
    ):
        return
    if parsed is None:
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
    list_key: str | None = None
    if isinstance(parsed, dict):
        if isinstance(parsed.get("messages"), list):
            list_key = "messages"
        elif isinstance(parsed.get("input"), list):
            list_key = "input"
    if list_key is not None:
        items = parsed[list_key]
        encoded_items = [encode(m) for m in items]
        placeholder = f"__PF_BODY_MESSAGES_SLOT_{digest}__"
        skeleton = dict(parsed)
        skeleton[list_key] = placeholder
        encoded_skeleton = encode(skeleton)
        slot = encode(placeholder)
        if encoded_skeleton.count(slot) == 1:
            raw_prefix, raw_suffix = encoded_skeleton.split(slot, 1)
            prefix = raw_prefix + "["
            suffix = "]" + raw_suffix
            if prefix + ",".join(encoded_items) + suffix == body:
                template_hash = hashlib.sha256((prefix + "\0" + suffix).encode()).hexdigest()
                db.execute(
                    "INSERT OR IGNORE INTO body_templates(hash, prefix, suffix) VALUES(?,?,?)",
                    (template_hash, prefix, suffix),
                )
                msg_ids: list[int] = []
                for mj in encoded_items:
                    mh = hashlib.sha256(mj.encode()).hexdigest()
                    existing = db.execute("SELECT id FROM body_messages WHERE hash=?", (mh,)).fetchone()
                    if existing is None:
                        cur = db.execute("INSERT INTO body_messages(hash, json) VALUES(?,?)", (mh, mj))
                        assert cur.lastrowid is not None
                        msg_ids.append(int(cur.lastrowid))
                    else:
                        msg_ids.append(int(existing[0]))
                db.execute(
                    "INSERT OR IGNORE INTO body_entries(hash, template_hash, message_ids) VALUES(?,?,?)",
                    (digest, template_hash, encode(msg_ids)),
                )
                return
    template_hash = hashlib.sha256((body + "\0").encode()).hexdigest()
    db.execute(
        "INSERT OR IGNORE INTO body_templates(hash, prefix, suffix) VALUES(?,?,?)",
        (template_hash, body, ""),
    )
    db.execute(
        "INSERT OR IGNORE INTO body_entries(hash, template_hash, message_ids) VALUES(?,?,?)",
        (digest, template_hash, "[]"),
    )


@contextmanager
def archive(directory: str | Path) -> Iterator[sqlite3.Connection]:
    """Open and exclusively lock `session.sqlite3` under `directory`."""
    path = Path(directory)
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (path / ".session.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another process owns this session") from None
        dbpath = path / SESSION_DB_FILENAME
        fd = os.open(dbpath, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        db = sqlite3.connect(dbpath, timeout=30.0)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA busy_timeout=30000")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS checkpoint(
                    id INTEGER PRIMARY KEY CHECK(id=1),
                    state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS attempts(
                    id INTEGER PRIMARY KEY,
                    logical_id TEXT NOT NULL,
                    body_hash TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    started REAL NOT NULL,
                    latency_s REAL,
                    status TEXT NOT NULL,
                    observed TEXT,
                    usage TEXT,
                    cost REAL,
                    charge_for_fuse INTEGER NOT NULL,
                    response TEXT,
                    error TEXT,
                    purpose TEXT NOT NULL DEFAULT 'turn',
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    cached_tokens INTEGER,
                    reasoning_tokens INTEGER
                );
                CREATE TABLE IF NOT EXISTS receipts(
                    id INTEGER PRIMARY KEY,
                    logical_id TEXT NOT NULL,
                    call_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    arguments TEXT NOT NULL,
                    result TEXT NOT NULL,
                    UNIQUE(logical_id, call_id)
                );
                CREATE TABLE IF NOT EXISTS events(
                    id INTEGER PRIMARY KEY,
                    kind TEXT NOT NULL,
                    detail TEXT NOT NULL
                );
                """
            )
            with db:
                _ensure_attempt_columns(db)
                _ensure_body_storage(db)
            yield db
        finally:
            with suppress(sqlite3.Error):
                db.execute("PRAGMA wal_checkpoint(PASSIVE)")
            db.close()


def event(db: sqlite3.Connection, kind: str, detail: Any) -> None:
    """Append an event row to `events`."""
    db.execute("INSERT INTO events(kind, detail) VALUES(?, ?)", (kind, encode(detail)))


def save(db: sqlite3.Connection, state: dict[str, Any]) -> None:
    """Persist the latest serialized checkpoint state."""
    db.execute("INSERT OR REPLACE INTO checkpoint(id, state) VALUES(1, ?)", (encode(state),))


def estimate_body_tokens(body: str) -> int:
    """Estimate input token count for a serialized request body (~4 UTF-8 bytes/token)."""
    return (len(body.encode("utf-8")) + 3) // 4


def _is_valid_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def fuse_charge_from_usage(usage: dict[str, Any] | None) -> int | None:
    """Compute uncached input plus output tokens from a provider usage object."""
    if not isinstance(usage, dict):
        return None
    mu = ModelUsage.from_usage_dict(usage)
    if (
        usage.get("prompt_tokens") is not None
        or usage.get("completion_tokens") is not None
        or usage.get("input_tokens") is not None
        or usage.get("output_tokens") is not None
        or usage.get("total_tokens") is not None
    ):
        return mu.fuse_charge
    return None


def start_attempt(
    db: sqlite3.Connection,
    logical_id: str,
    body: str,
    identity: dict[str, Any],
    now: float | None = None,
    *,
    purpose: str = "turn",
) -> tuple[int, str]:
    """Record a physical LLM attempt row (`status='in_flight'`) before sending."""
    ts = time.time() if now is None else float(now)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    parsed = json.loads(body)
    max_output = 0
    if isinstance(parsed, dict):
        for key in ("max_output_tokens", "max_completion_tokens", "max_tokens"):
            if key in parsed and _is_valid_int(parsed[key]):
                max_output = max(0, int(parsed[key]))
                break
    store_body(db, digest, body, parsed=parsed)
    cur = db.execute(
        """
        INSERT INTO attempts(logical_id, body_hash, provider, started, status, charge_for_fuse, purpose)
        VALUES(?, ?, ?, ?, 'in_flight', ?, ?)
        """,
        (logical_id, digest, encode(identity), ts, estimate_body_tokens(body) + max_output, purpose),
    )
    assert cur.lastrowid is not None
    return int(cur.lastrowid), digest


def finish_attempt(
    db: sqlite3.Connection,
    number: int,
    elapsed: float,
    status: str,
    observed: dict[str, Any] | None,
    response: dict[str, Any] | None = None,
    error: str | None = None,
) -> ModelUsage:
    """Finalize a physical LLM attempt row with exact `ModelUsage` and fuse charge."""
    raw_usage = observed.get("usage") if isinstance(observed, dict) else None
    usage_obj = ModelUsage.from_usage_dict(raw_usage) if isinstance(raw_usage, dict) else ModelUsage()
    charge = fuse_charge_from_usage(raw_usage)
    if charge is None and (
        status in ("configuration", "quota", "usage_limit", "rejected", "context_length", "incompatible_history")
        or (
            status in ("transient", "interrupted")
            and (not isinstance(observed, dict) or observed.get("http_status") != 200)
        )
    ):
        charge = 0

    has_usage = isinstance(raw_usage, dict)
    db.execute(
        """
        UPDATE attempts
        SET latency_s = ?,
            status = ?,
            observed = ?,
            usage = ?,
            cost = ?,
            response = ?,
            error = ?,
            charge_for_fuse = COALESCE(?, charge_for_fuse),
            input_tokens = ?,
            output_tokens = ?,
            cached_tokens = ?,
            reasoning_tokens = ?
        WHERE id = ?
        """,
        (
            float(elapsed),
            status,
            encode(observed) if observed is not None else encode({}),
            encode(raw_usage) if has_usage else None,
            usage_obj.cost,
            encode(response) if response is not None else None,
            error,
            charge,
            usage_obj.input_tokens if has_usage else None,
            usage_obj.output_tokens if has_usage else None,
            usage_obj.cached_tokens if has_usage else None,
            usage_obj.reasoning_tokens if has_usage else None,
            number,
        ),
    )
    return usage_obj


# ---------------------------------------------------------------------------
# Operator Sovereignty: warn-only integrity & drift verification
# ---------------------------------------------------------------------------


def check_session_integrity(
    db: sqlite3.Connection,
    *,
    saved_state: dict[str, Any] | None = None,
    expected_workspace: dict[str, Any] | None = None,
    expected_provider: dict[str, Any] | None = None,
    expected_git_commit: str | None = None,
    record_events: bool = True,
) -> list[IntegrityWarning]:
    """Audit session schema and checkpoint drift.

    Enforces Operator Sovereignty: ALWAYS emits clear `IntegrityWarning` logs and
    metadata records, and NEVER raises or hard-blocks startup or `--resume`.
    """
    warnings: list[IntegrityWarning] = []

    # 1. Verify required SQLite tables & columns against contracts.
    required = RUNNER_REQUIRED_TABLES["session"]
    existing_tables = {
        str(r[0]) for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    for table_name, req_cols in required.items():
        if table_name not in existing_tables:
            warnings.append(
                IntegrityWarning(
                    code="schema_missing_table",
                    message=f"Required session table '{table_name}' is missing; proceeding under operator sovereignty.",
                    expected=table_name,
                    actual="missing",
                )
            )
            continue
        actual_cols = {str(r[1]) for r in db.execute(f"PRAGMA table_info({table_name})").fetchall()}
        missing_cols = sorted(req_cols - actual_cols)
        if missing_cols:
            warnings.append(
                IntegrityWarning(
                    code="schema_missing_columns",
                    message=f"Session table '{table_name}' missing expected columns {missing_cols}; continuing.",
                    expected=",".join(sorted(req_cols)),
                    actual=",".join(sorted(actual_cols)),
                )
            )

    # 2. Check for orphaned in_flight attempts from an unclean previous exit.
    in_flight_count = int(
        db.execute("SELECT COUNT(*) FROM attempts WHERE status='in_flight'").fetchone()[0]
    )
    if in_flight_count > 0:
        warnings.append(
            IntegrityWarning(
                code="orphaned_in_flight_attempts",
                message=f"Found {in_flight_count} interrupted in_flight attempt(s) on resume; marking interrupted and continuing.",
                expected="0",
                actual=str(in_flight_count),
            )
        )

    # 3. Check saved checkpoint drift (workspace, git commit, provider).
    if isinstance(saved_state, dict):
        saved_ws = saved_state.get("workspace")
        if expected_workspace is not None and saved_ws is not None and saved_ws != expected_workspace:
            warnings.append(
                IntegrityWarning(
                    code="workspace_identity_drift",
                    message="Workspace identity differs from saved checkpoint; allowing resume under operator sovereignty.",
                    expected=encode(saved_ws),
                    actual=encode(expected_workspace),
                )
            )
        saved_commit = saved_state.get("git_commit_short")
        if expected_git_commit and saved_commit and saved_commit != expected_git_commit:
            warnings.append(
                IntegrityWarning(
                    code="git_commit_drift",
                    message="Repository git commit differs from saved checkpoint; allowing resume under operator sovereignty.",
                    expected=str(saved_commit),
                    actual=str(expected_git_commit),
                )
            )
        saved_prov = saved_state.get("provider")
        if expected_provider is not None and saved_prov is not None and saved_prov != expected_provider:
            warnings.append(
                IntegrityWarning(
                    code="provider_config_drift",
                    message="Provider configuration differs from saved checkpoint; allowing resume under operator sovereignty.",
                    expected=encode(saved_prov),
                    actual=encode(expected_provider),
                )
            )

    for w in warnings:
        logger.warning("[%s] %s (expected=%s actual=%s)", w.code, w.message, w.expected, w.actual)
        if record_events:
            try:
                with db:
                    event(db, "integrity_warning", w.to_dict())
            except sqlite3.Error:
                pass

    return warnings


# ---------------------------------------------------------------------------
# Usage & compaction ledger aggregation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SessionUsageSummary:
    """Aggregated token, compaction, fuse, and timing totals read from `attempts`."""

    retained_input_tokens: int = 0
    retained_output_tokens: int = 0
    retained_cached_tokens: int = 0
    compaction_input_tokens: int = 0
    compaction_output_tokens: int = 0
    compaction_cached_tokens: int = 0
    compaction_tokens: int = 0
    compaction_attempts: int = 0
    waste_tokens: int = 0
    total_tokens: int = 0
    total_fuse_charge: int = 0
    logical_llm_ms: int = 0
    turn_attempts_ok: int = 0
    failed_attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "retained_input_tokens": self.retained_input_tokens,
            "retained_output_tokens": self.retained_output_tokens,
            "retained_cached_tokens": self.retained_cached_tokens,
            "compaction_input_tokens": self.compaction_input_tokens,
            "compaction_output_tokens": self.compaction_output_tokens,
            "compaction_cached_tokens": self.compaction_cached_tokens,
            "compaction_tokens": self.compaction_tokens,
            "compaction_attempts": self.compaction_attempts,
            "waste_tokens": self.waste_tokens,
            "total_tokens": self.total_tokens,
            "total_fuse_charge": self.total_fuse_charge,
            "logical_llm_ms": self.logical_llm_ms,
            "turn_attempts_ok": self.turn_attempts_ok,
            "failed_attempts": self.failed_attempts,
        }


def summarize_session_usage(db: sqlite3.Connection) -> SessionUsageSummary:
    """Aggregate exact token & compaction accounting from `session.sqlite3` `attempts`."""
    cols = {str(r[1]) for r in db.execute("PRAGMA table_info(attempts)").fetchall()}
    has_purpose = "purpose" in cols
    select_sql = (
        "SELECT status, usage, latency_s, charge_for_fuse, purpose FROM attempts ORDER BY id ASC"
        if has_purpose
        else "SELECT status, usage, latency_s, charge_for_fuse, 'turn' AS purpose FROM attempts ORDER BY id ASC"
    )
    rows = db.execute(select_sql).fetchall()

    retained_in = 0
    retained_out = 0
    retained_cached = 0
    comp_in = 0
    comp_out = 0
    comp_cached = 0
    comp_attempts = 0
    waste = 0
    total_fuse = 0
    llm_ms = 0
    ok_turns = 0
    failed = 0

    for row in rows:
        status = str(row["status"])
        purpose = str(row["purpose"] or "turn")
        charge = int(row["charge_for_fuse"] or 0)
        total_fuse += charge
        lat_s = row["latency_s"]
        if isinstance(lat_s, (int, float)) and status == "ok":
            llm_ms += max(0, round(float(lat_s) * 1000.0))

        raw_usage_str = row["usage"]
        usage_dict: dict[str, Any] | None = None
        if isinstance(raw_usage_str, str) and raw_usage_str:
            try:
                parsed = json.loads(raw_usage_str)
                if isinstance(parsed, dict):
                    usage_dict = parsed
            except ValueError:
                usage_dict = None
        mu = ModelUsage.from_usage_dict(usage_dict) if usage_dict is not None else ModelUsage()

        if purpose == "compaction":
            if status == "ok":
                comp_attempts += 1
                comp_in += mu.input_tokens
                comp_out += mu.output_tokens
                comp_cached += mu.cached_tokens
            else:
                failed += 1
                waste += mu.input_tokens + mu.output_tokens
        else:
            if status == "ok":
                ok_turns += 1
                retained_in += mu.input_tokens
                retained_out += mu.output_tokens
                retained_cached += mu.cached_tokens
            else:
                failed += 1
                waste += mu.input_tokens + mu.output_tokens

    comp_total = comp_in + comp_out
    grand_total = retained_in + retained_out + comp_total + waste

    return SessionUsageSummary(
        retained_input_tokens=retained_in,
        retained_output_tokens=retained_out,
        retained_cached_tokens=retained_cached,
        compaction_input_tokens=comp_in,
        compaction_output_tokens=comp_out,
        compaction_cached_tokens=comp_cached,
        compaction_tokens=comp_total,
        compaction_attempts=comp_attempts,
        waste_tokens=waste,
        total_tokens=grand_total,
        total_fuse_charge=total_fuse,
        logical_llm_ms=llm_ms,
        turn_attempts_ok=ok_turns,
        failed_attempts=failed,
    )
