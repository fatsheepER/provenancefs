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
import itertools
import json
import logging
import os
import queue
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pf_runner.contracts import (
    CLI_EXEC_EVENT_KIND,
    CLI_EXEC_META_EVENT_KIND,
    CLI_EXEC_UNCOVERED_SCOPE,
    CLI_MEASUREMENT_SCHEMA_VERSION,
    CLI_MEASUREMENT_SOURCE_HOST_RPC,
    RUNNER_REQUIRED_TABLES,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
    CliExecResult,
    IntegrityWarning,
    utc_now_iso,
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
    """Idempotently add v2/v3/multi-step accounting columns on existing DBs."""
    existing = {str(r[1]) for r in db.execute("PRAGMA table_info(attempts)").fetchall()}
    additions = [
        ("purpose", "TEXT NOT NULL DEFAULT 'turn'"),
        ("input_tokens", "INTEGER"),
        ("output_tokens", "INTEGER"),
        ("cached_tokens", "INTEGER"),
        ("cache_write_tokens", "INTEGER"),
        ("reasoning_tokens", "INTEGER"),
        ("usage_estimated", "INTEGER NOT NULL DEFAULT 0"),
        ("billing_source", "TEXT"),
        ("opencode_list_cost", "REAL"),
        ("opencode_allowance", "REAL"),
        ("step_index", "INTEGER"),
    ]
    for col, spec in additions:
        if col not in existing:
            db.execute(f"ALTER TABLE attempts ADD COLUMN {col} {spec}")
    for table_name in ("receipts", "events"):
        tbl_cols = {str(r[1]) for r in db.execute(f"PRAGMA table_info({table_name})").fetchall()}
        if "step_index" not in tbl_cols:
            db.execute(f"ALTER TABLE {table_name} ADD COLUMN step_index INTEGER")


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


_SESSION_SCHEMA_SQL = """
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
    cache_write_tokens INTEGER,
    reasoning_tokens INTEGER,
    usage_estimated INTEGER NOT NULL DEFAULT 0,
    billing_source TEXT,
    opencode_list_cost REAL,
    opencode_allowance REAL,
    step_index INTEGER
);
CREATE TABLE IF NOT EXISTS receipts(
    id INTEGER PRIMARY KEY,
    logical_id TEXT NOT NULL,
    call_id TEXT NOT NULL,
    name TEXT NOT NULL,
    arguments TEXT NOT NULL,
    result TEXT NOT NULL,
    step_index INTEGER,
    UNIQUE(logical_id, call_id)
);
CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL,
    step_index INTEGER
);
"""


def init_session_db_schema(db: sqlite3.Connection) -> None:
    """Idempotently initialize all required `session.sqlite3` tables and migrations."""
    db.executescript(_SESSION_SCHEMA_SQL)
    with db:
        _ensure_attempt_columns(db)
        _ensure_body_storage(db)


def has_saved_session_checkpoint(session_db: Path | str) -> bool:
    """Return True iff `session.sqlite3` has a saved `checkpoint` row (`id = 1`) or is an unreadable non-empty file.

    - Missing or 0-byte file -> `False`.
    - Readable SQLite DB with a `checkpoint` row (`id = 1`) -> `True`.
    - Readable SQLite DB lacking a `checkpoint` table or row (e.g. events-only CLI telemetry) -> `False`.
    - Corrupt/unreadable non-empty file -> `True` (conservatively treated as an unfinished saved
      session so `--resume` passes `task=None` without silently discarding it).
    """
    path = Path(session_db)
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
    except (sqlite3.Error, OSError):
        return True
    try:
        row = conn.execute("SELECT 1 FROM checkpoint WHERE id = 1").fetchone()
        return row is not None
    except sqlite3.OperationalError as exc:
        return "no such table" not in str(exc).lower()
    except sqlite3.Error:
        return True
    finally:
        conn.close()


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
            init_session_db_schema(db)
            yield db
        finally:
            with suppress(sqlite3.Error):
                db.execute("PRAGMA wal_checkpoint(PASSIVE)")
            db.close()


def event(
    db: sqlite3.Connection,
    kind: str,
    detail: Any,
    *,
    step_index: int | None = None,
) -> int:
    """Append an event row to `events`."""
    if step_index is None:
        cur = db.execute("INSERT INTO events(kind, detail) VALUES(?, ?)", (kind, encode(detail)))
    else:
        cur = db.execute(
            "INSERT INTO events(kind, detail, step_index) VALUES(?, ?, ?)",
            (kind, encode(detail), int(step_index)),
        )
    assert cur.lastrowid is not None
    return cur.lastrowid


def save(db: sqlite3.Connection, state: dict[str, Any]) -> None:
    """Persist the latest serialized checkpoint state."""
    db.execute("INSERT OR REPLACE INTO checkpoint(id, state) VALUES(1, ?)", (encode(state),))


def last_turn_delivery(db: sqlite3.Connection, state: dict[str, Any]) -> dict[str, Any] | None:
    """Only the latest committed turn can still need reconciliation.

    The event is immutable evidence. Pending work is its difference against
    the board's confirmed keys, never a second durable acknowledgement flag.
    """
    event_id = state.get("last_delivery_event_id")
    if not event_id:
        return None
    row = db.execute(
        "SELECT detail FROM events WHERE id=? AND kind='delivery_received'", (event_id,)
    ).fetchone()
    if row:
        return json.loads(row[0])
    logger.warning("Missing delivery event %s; keeping board events unread", event_id)
    return None


def _strip_body_encrypted_content(parsed: Any) -> Any | None:
    """Return a shallow copy of a Responses payload without `encrypted_content` strings, or None if unchanged."""
    if not isinstance(parsed, dict):
        return None
    items = parsed.get("input")
    if not isinstance(items, list):
        return None
    changed = False
    cleaned_items: list[Any] = []
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("encrypted_content"), str):
            cleaned_items.append({k: v for k, v in item.items() if k != "encrypted_content"})
            changed = True
        else:
            cleaned_items.append(item)
    if not changed:
        return None
    cleaned = dict(parsed)
    cleaned["input"] = cleaned_items
    return cleaned


def estimate_body_tokens(body: str, *, parsed: Any = None) -> int:
    """Estimate input token count for a serialized request body (~4 UTF-8 bytes/token).

    Strips opaque Responses API `encrypted_content` blobs from `input` items so
    large encrypted reasoning payloads do not inflate estimated input tokens,
    waste tokens, or fuse charges.
    """
    if not body:
        return 0
    if parsed is None and '"encrypted_content"' in body:
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
    if parsed is not None:
        stripped = _strip_body_encrypted_content(parsed)
        if stripped is not None:
            return (len(encode(stripped).encode("utf-8")) + 3) // 4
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


def load_frozen_body(db: sqlite3.Connection, digest: str) -> str | None:
    """Reconstruct an exact retry from the archive; damaged history is advisory."""
    try:
        row = db.execute("SELECT json FROM bodies WHERE hash=?", (digest,)).fetchone()
    except sqlite3.Error:
        return None
    if row and isinstance(row[0], str) and hashlib.sha256(row[0].encode()).hexdigest() == digest:
        return row[0]
    return None


def start_attempt(
    db: sqlite3.Connection,
    logical_id: str,
    body: str,
    identity: dict[str, Any],
    now: float | None = None,
    *,
    purpose: str = "turn",
    step_index: int | None = None,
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
    charge = estimate_body_tokens(body, parsed=parsed) + max_output
    if step_index is None:
        cur = db.execute(
            """
            INSERT INTO attempts(logical_id, body_hash, provider, started, status, charge_for_fuse, purpose)
            VALUES(?, ?, ?, ?, 'in_flight', ?, ?)
            """,
            (logical_id, digest, encode(identity), ts, charge, purpose),
        )
    else:
        cur = db.execute(
            """
            INSERT INTO attempts(
                logical_id, body_hash, provider, started, status, charge_for_fuse, purpose, step_index
            )
            VALUES(?, ?, ?, ?, 'in_flight', ?, ?, ?)
            """,
            (logical_id, digest, encode(identity), ts, charge, purpose, int(step_index)),
        )
    assert cur.lastrowid is not None
    return int(cur.lastrowid), digest


def _estimate_http200_missing_usage(
    db: sqlite3.Connection,
    body_hash: str | None,
    observed: dict[str, Any] | None,
    response: dict[str, Any] | None,
) -> tuple[int, int]:
    """Estimate `(input_tokens, output_tokens)` for an HTTP-200 attempt missing upstream `usage`."""
    est_in = 0
    if isinstance(body_hash, str) and body_hash:
        try:
            body_row = db.execute("SELECT json FROM bodies WHERE hash = ?", (body_hash,)).fetchone()
        except sqlite3.Error:
            body_row = None
        if body_row is not None and isinstance(body_row[0], str) and body_row[0]:
            est_in = estimate_body_tokens(body_row[0])

    out_bytes = 0
    stream_stats = observed.get("stream_stats") if isinstance(observed, dict) else None
    has_stream_counts = isinstance(stream_stats, dict) and (
        "partial_content_chars" in stream_stats or "partial_reasoning_chars" in stream_stats
    )
    if has_stream_counts:
        assert isinstance(stream_stats, dict)
        c_chars = stream_stats.get("partial_content_chars")
        r_chars = stream_stats.get("partial_reasoning_chars")
        if _is_valid_int(c_chars) and c_chars > 0:
            out_bytes += int(c_chars)
        if _is_valid_int(r_chars) and r_chars > 0:
            out_bytes += int(r_chars)
    elif isinstance(response, dict):
        content = response.get("content")
        if isinstance(content, str) and content:
            out_bytes += len(content.encode("utf-8"))
        reasoning = response.get("reasoning_content")
        if not isinstance(reasoning, str) or not reasoning:
            reasoning = response.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            out_bytes += len(reasoning.encode("utf-8"))

    if isinstance(response, dict) and isinstance(response.get("tool_calls"), list):
        for tc in response["tool_calls"]:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            fn_name = fn.get("name")
            if isinstance(fn_name, str) and fn_name:
                out_bytes += len(fn_name.encode("utf-8"))
            fn_args = fn.get("arguments")
            if isinstance(fn_args, str) and fn_args:
                out_bytes += len(fn_args.encode("utf-8"))
            elif isinstance(fn_args, dict):
                out_bytes += len(encode(fn_args).encode("utf-8"))

    est_out = (out_bytes + 3) // 4 if out_bytes > 0 else 0
    return est_in, est_out


def finish_attempt(
    db: sqlite3.Connection,
    number: int,
    elapsed: float,
    status: str,
    observed: dict[str, Any] | None,
    response: dict[str, Any] | None = None,
    error: str | None = None,
) -> ModelUsage:
    """Finalize a physical LLM attempt row with exact or HTTP-200 estimated usage and fuse charge."""
    observed_to_store: dict[str, Any] = dict(observed) if isinstance(observed, dict) else {}
    raw_usage = observed_to_store.get("usage")
    has_usage = isinstance(raw_usage, dict)

    usage_obj = ModelUsage()
    usage_json: str | None = None
    usage_estimated = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    billing_source: str | None = None
    opencode_list_cost: float | None = None
    opencode_allowance: float | None = None
    charge: int | None = None

    if has_usage:
        assert isinstance(raw_usage, dict)
        usage_obj = ModelUsage.from_usage_dict(raw_usage)
        usage_json = encode(raw_usage)
        usage_estimated = 0
        has_inp = _is_valid_int(raw_usage.get("prompt_tokens")) or _is_valid_int(raw_usage.get("input_tokens"))
        has_out = _is_valid_int(raw_usage.get("completion_tokens")) or _is_valid_int(raw_usage.get("output_tokens"))
        input_tokens = usage_obj.input_tokens if has_inp else None
        output_tokens = usage_obj.output_tokens if has_out else None
        cached_tokens = usage_obj.cached_tokens if has_inp else None
        cache_write_tokens = usage_obj.cache_write_tokens if has_inp else None
        reasoning_tokens = usage_obj.reasoning_tokens if has_out else None
        billing_source = usage_obj.billing_source
        opencode_list_cost = usage_obj.opencode_list_cost
        opencode_allowance = usage_obj.opencode_allowance
        charge = fuse_charge_from_usage(raw_usage)
        if charge is None and status != "ok":
            charge = 0
    elif observed_to_store.get("http_status") == 200 and status in ("transient", "interrupted", "incomplete"):
        row = db.execute("SELECT body_hash FROM attempts WHERE id = ?", (number,)).fetchone()
        body_hash = str(row[0]) if row is not None and row[0] else None
        est_in, est_out = _estimate_http200_missing_usage(db, body_hash, observed_to_store, response)
        observed_to_store["estimated_usage"] = {
            "input_tokens": est_in,
            "output_tokens": est_out,
            "method": "utf8_bytes_div_4",
            "estimated": True,
        }
        usage_obj = ModelUsage(input_tokens=est_in, output_tokens=est_out, total_tokens=est_in + est_out)
        usage_json = None
        usage_estimated = 1
        input_tokens = est_in
        output_tokens = est_out
        cached_tokens = None
        cache_write_tokens = None
        reasoning_tokens = None
        charge = est_in + est_out
    else:
        usage_obj = ModelUsage()
        usage_json = None
        usage_estimated = 0
        input_tokens = None
        output_tokens = None
        cached_tokens = None
        cache_write_tokens = None
        reasoning_tokens = None
        charge = 0 if status != "ok" else None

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
            cache_write_tokens = ?,
            reasoning_tokens = ?,
            usage_estimated = ?,
            billing_source = ?,
            opencode_list_cost = ?,
            opencode_allowance = ?
        WHERE id = ?
        """,
        (
            float(elapsed),
            status,
            encode(observed_to_store),
            usage_json,
            usage_obj.cost,
            encode(response) if response is not None else None,
            error,
            charge,
            input_tokens,
            output_tokens,
            cached_tokens,
            cache_write_tokens,
            reasoning_tokens,
            usage_estimated,
            billing_source,
            opencode_list_cost,
            opencode_allowance,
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
    """Aggregated deduplicated token, billing, timing, and telemetry totals read from `attempts` & `events`."""

    retained_input_tokens: int = 0
    retained_output_tokens: int = 0
    retained_cached_tokens: int = 0
    retained_reasoning_tokens: int = 0
    compaction_input_tokens: int = 0
    compaction_output_tokens: int = 0
    compaction_cached_tokens: int = 0
    compaction_reasoning_tokens: int = 0
    compaction_tokens: int = 0
    compaction_attempts: int = 0
    waste_tokens: int = 0
    total_tokens: int = 0
    total_fuse_charge: int = 0
    logical_llm_ms: int = 0
    turn_attempts_ok: int = 0
    failed_attempts: int = 0
    # Extended TB4-R3-1.1 / 2.6 deduplicated accounting & blank-when-missing fields
    retained_cache_write_tokens: int = 0
    retained_cache_write_ttl_30m_tokens: int = 0
    retained_cache_write_ttl_12h_tokens: int = 0
    retained_uncached_input_tokens: int = 0
    retained_regular_uncached_input_tokens: int = 0
    retained_visible_output_tokens: int = 0
    compaction_cache_write_tokens: int = 0
    failed_exact_input_tokens: int = 0
    failed_exact_output_tokens: int = 0
    failed_exact_cached_tokens: int = 0
    failed_exact_reasoning_tokens: int = 0
    failed_estimated_input_tokens: int = 0
    failed_estimated_output_tokens: int = 0
    total_tokens_exact: int | None = None
    total_tokens_with_estimated: int | None = None
    total_tokens_complete: int | None = None
    attempts_total: int = 0
    exact_usage_attempts: int = 0
    failed_exact_attempts: int = 0
    usage_estimated_attempts: int = 0
    failed_no_usage_attempts: int = 0
    unknown_usage_attempts: int = 0
    confirmed_zero_attempts: int = 0
    missing_ok_usage_attempts: int = 0
    usage_complete: bool = False
    cost_complete: bool = False
    billed_cost_usd: float | None = None
    subscription_billed_usd: float | None = None
    estimated_cost_usd: float | None = None
    pricing_source: str | None = None
    opencode_list_cost_usd: float | None = None
    opencode_allowance_usd: float | None = None
    direct_cost_attempts: int = 0
    missing_cost_attempts: int = 0
    subscription_attempts: int = 0
    turn_llm_ms: int = 0
    compaction_llm_ms: int = 0
    failed_request_ms: int = 0
    cancelled_request_ms: int = 0
    retry_wait_ms: int | None = None
    observed_models: tuple[str, ...] = ()
    observed_system_fingerprints: tuple[str, ...] = ()
    observed_service_tiers: tuple[str, ...] = ()
    retry_counts_by_code: tuple[tuple[str, int], ...] = ()
    rate_limit_429_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "retained_input_tokens": self.retained_input_tokens,
            "retained_output_tokens": self.retained_output_tokens,
            "retained_cached_tokens": self.retained_cached_tokens,
            "retained_cache_write_tokens": self.retained_cache_write_tokens,
            "retained_cache_write_ttl_30m_tokens": self.retained_cache_write_ttl_30m_tokens,
            "retained_cache_write_ttl_12h_tokens": self.retained_cache_write_ttl_12h_tokens,
            "retained_uncached_input_tokens": self.retained_uncached_input_tokens,
            "retained_regular_uncached_input_tokens": self.retained_regular_uncached_input_tokens,
            "retained_reasoning_tokens": self.retained_reasoning_tokens,
            "retained_visible_output_tokens": self.retained_visible_output_tokens,
            "compaction_input_tokens": self.compaction_input_tokens,
            "compaction_output_tokens": self.compaction_output_tokens,
            "compaction_cached_tokens": self.compaction_cached_tokens,
            "compaction_cache_write_tokens": self.compaction_cache_write_tokens,
            "compaction_reasoning_tokens": self.compaction_reasoning_tokens,
            "compaction_tokens": self.compaction_tokens,
            "compaction_attempts": self.compaction_attempts,
            "failed_exact_input_tokens": self.failed_exact_input_tokens,
            "failed_exact_output_tokens": self.failed_exact_output_tokens,
            "failed_exact_cached_tokens": self.failed_exact_cached_tokens,
            "failed_exact_reasoning_tokens": self.failed_exact_reasoning_tokens,
            "failed_estimated_input_tokens": self.failed_estimated_input_tokens,
            "failed_estimated_output_tokens": self.failed_estimated_output_tokens,
            "waste_tokens": self.waste_tokens,
            "total_tokens": self.total_tokens,
            "total_tokens_exact": self.total_tokens_exact,
            "total_tokens_with_estimated": self.total_tokens_with_estimated,
            "total_tokens_complete": self.total_tokens_complete,
            "total_fuse_charge": self.total_fuse_charge,
            "logical_llm_ms": self.logical_llm_ms,
            "turn_llm_ms": self.turn_llm_ms,
            "compaction_llm_ms": self.compaction_llm_ms,
            "failed_request_ms": self.failed_request_ms,
            "cancelled_request_ms": self.cancelled_request_ms,
            "retry_wait_ms": self.retry_wait_ms,
            "turn_attempts_ok": self.turn_attempts_ok,
            "failed_attempts": self.failed_attempts,
            "attempts_total": self.attempts_total,
            "exact_usage_attempts": self.exact_usage_attempts,
            "failed_exact_attempts": self.failed_exact_attempts,
            "usage_estimated_attempts": self.usage_estimated_attempts,
            "failed_no_usage_attempts": self.failed_no_usage_attempts,
            "unknown_usage_attempts": self.unknown_usage_attempts,
            "confirmed_zero_attempts": self.confirmed_zero_attempts,
            "missing_ok_usage_attempts": self.missing_ok_usage_attempts,
            "usage_complete": self.usage_complete,
            "cost_complete": self.cost_complete,
            "billed_cost_usd": self.billed_cost_usd,
            "subscription_billed_usd": self.subscription_billed_usd,
            "estimated_cost_usd": self.estimated_cost_usd,
            "pricing_source": self.pricing_source,
            "opencode_list_cost_usd": self.opencode_list_cost_usd,
            "opencode_allowance_usd": self.opencode_allowance_usd,
            "observed_models": list(self.observed_models),
            "observed_system_fingerprints": list(self.observed_system_fingerprints),
            "observed_service_tiers": list(self.observed_service_tiers),
            "retry_counts_by_code": dict(self.retry_counts_by_code),
            "rate_limit_429_count": self.rate_limit_429_count,
        }


def _summarize_retry_wait_ms(
    db: sqlite3.Connection,
    *,
    failed_attempts: int,
    step_index: int | None = None,
) -> int | None:
    """Aggregate explicitly recorded retry backoff waits from `events` (None when unrecorded)."""
    has_events = (
        db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone() is not None
    )
    if not has_events:
        return None if failed_attempts > 0 else 0

    try:
        if step_index is not None:
            ev_cols = {str(r[1]) for r in db.execute("PRAGMA table_info(events)").fetchall()}
            if "step_index" not in ev_cols:
                return None if failed_attempts > 0 else 0
            rows = db.execute(
                "SELECT id, kind, detail FROM events "
                "WHERE step_index = ? "
                "AND kind IN ('retry_wait', 'retry_wait_done', 'interrupted', 'wall_timeout', 'operator_stop') "
                "ORDER BY id ASC",
                (int(step_index),),
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT id, kind, detail FROM events "
                "WHERE kind IN ('retry_wait', 'retry_wait_done', 'interrupted', 'wall_timeout', 'operator_stop') "
                "ORDER BY id ASC"
            ).fetchall()
    except sqlite3.Error:
        return None if failed_attempts > 0 else 0

    done_by_key: dict[tuple[int, int], int] = {}
    planned_by_key: dict[tuple[int, int], int] = {}
    interrupted_backoff_attempts: set[int] = set()
    extra_done_ms = 0
    saw_any_wait_record = False

    for row in rows:
        kind = str(row[1] or "")
        raw_detail = row[2]
        detail: dict[str, Any] = {}
        if isinstance(raw_detail, str) and raw_detail:
            with suppress(ValueError):
                parsed = json.loads(raw_detail)
                if isinstance(parsed, dict):
                    detail = parsed
        pa = detail.get("physical_attempt")
        pa_int = int(pa) if isinstance(pa, int) and not isinstance(pa, bool) else None
        retry_val = detail.get("retry")
        retry_int = int(retry_val) if isinstance(retry_val, int) and not isinstance(retry_val, bool) else 0

        if kind == "retry_wait_done":
            actual_ms = detail.get("actual_wait_ms")
            if isinstance(actual_ms, (int, float)) and not isinstance(actual_ms, bool):
                saw_any_wait_record = True
                ms_val = max(0, round(float(actual_ms)))
                if pa_int is not None:
                    done_by_key[(pa_int, retry_int)] = ms_val
                else:
                    extra_done_ms += ms_val
        elif kind == "retry_wait":
            secs = detail.get("seconds")
            if isinstance(secs, (int, float)) and not isinstance(secs, bool) and pa_int is not None:
                saw_any_wait_record = True
                planned_by_key[(pa_int, retry_int)] = max(0, round(float(secs) * 1000.0))
        elif detail.get("during") == "backoff" and pa_int is not None:
            interrupted_backoff_attempts.add(pa_int)

    if not saw_any_wait_record:
        return None if failed_attempts > 0 else 0

    total_ms = extra_done_ms
    all_keys = set(done_by_key.keys()) | set(planned_by_key.keys())
    has_resolved_entry = bool(done_by_key or extra_done_ms > 0)
    for key in sorted(all_keys):
        if key in done_by_key:
            total_ms += done_by_key[key]
            has_resolved_entry = True
        elif key[0] not in interrupted_backoff_attempts:
            total_ms += planned_by_key[key]
            has_resolved_entry = True
    if not has_resolved_entry:
        return None
    return total_ms


def summarize_session_usage(
    db: sqlite3.Connection,
    *,
    step_index: int | None = None,
) -> SessionUsageSummary:
    """Aggregate exact and HTTP-200 estimated token, billing, and timing accounting from `attempts`."""
    cols = {str(r[1]) for r in db.execute("PRAGMA table_info(attempts)").fetchall()}
    if step_index is not None and "step_index" not in cols:
        return SessionUsageSummary()
    sel_id = "id" if "id" in cols else "rowid AS id"
    sel_usage = "usage" if "usage" in cols else "NULL AS usage"
    sel_latency = "latency_s" if "latency_s" in cols else "NULL AS latency_s"
    sel_purpose = "purpose" if "purpose" in cols else "'turn' AS purpose"
    sel_body_hash = "body_hash" if "body_hash" in cols else "NULL AS body_hash"
    sel_observed = "observed" if "observed" in cols else "NULL AS observed"
    sel_response = "response" if "response" in cols else "NULL AS response"
    sel_in = "input_tokens" if "input_tokens" in cols else "NULL AS input_tokens"
    sel_out = "output_tokens" if "output_tokens" in cols else "NULL AS output_tokens"
    sel_cached = "cached_tokens" if "cached_tokens" in cols else "NULL AS cached_tokens"
    sel_cache_write = "cache_write_tokens" if "cache_write_tokens" in cols else "NULL AS cache_write_tokens"
    sel_reasoning = "reasoning_tokens" if "reasoning_tokens" in cols else "NULL AS reasoning_tokens"
    sel_estimated = "usage_estimated" if "usage_estimated" in cols else "0 AS usage_estimated"
    sel_cost = "cost" if "cost" in cols else "NULL AS cost"
    sel_billing = "billing_source" if "billing_source" in cols else "NULL AS billing_source"
    sel_oc_list = "opencode_list_cost" if "opencode_list_cost" in cols else "NULL AS opencode_list_cost"
    sel_oc_allow = "opencode_allowance" if "opencode_allowance" in cols else "NULL AS opencode_allowance"
    where_clause = "WHERE step_index = ? " if step_index is not None else ""
    select_sql = (
        f"SELECT {sel_id}, status, {sel_usage}, {sel_latency}, charge_for_fuse, {sel_purpose}, "
        f"{sel_body_hash}, {sel_observed}, {sel_response}, {sel_in}, {sel_out}, {sel_cached}, "
        f"{sel_cache_write}, {sel_reasoning}, {sel_estimated}, {sel_cost}, {sel_billing}, "
        f"{sel_oc_list}, {sel_oc_allow} "
        f"FROM attempts {where_clause}ORDER BY id ASC"
    )
    rows = db.execute(select_sql, (int(step_index),)).fetchall() if step_index is not None else db.execute(select_sql).fetchall()

    seen_ids: set[int] = set()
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
    comp_attempts = 0
    failed_exact_in = 0
    failed_exact_out = 0
    failed_exact_cached = 0
    failed_exact_reasoning = 0
    failed_est_in = 0
    failed_est_out = 0
    waste = 0
    total_fuse = 0
    turn_llm_ms = 0
    comp_llm_ms = 0
    failed_request_ms = 0
    cancelled_request_ms = 0
    ok_turns = 0
    failed = 0
    retryable_failed = 0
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
    opencode_list_cost_sum = 0.0
    opencode_list_cost_rows = 0
    opencode_allowance_sum = 0.0
    opencode_allowance_rows = 0

    observed_models_set: set[str] = set()
    observed_fps_set: set[str] = set()
    observed_tiers_set: set[str] = set()
    retry_counts_by_code: dict[str, int] = {}
    rate_limit_429_count = 0

    for row in rows:
        (
            raw_id,
            raw_status,
            raw_usage_str,
            lat_s,
            raw_charge,
            raw_purpose,
            body_hash,
            raw_observed,
            raw_response,
            col_in,
            col_out,
            col_cached,
            col_cw,
            col_reasoning,
            col_estimated,
            col_cost,
            col_billing,
            col_oc_list,
            col_oc_allow,
        ) = row
        att_id = int(raw_id) if raw_id is not None else len(seen_ids) + 1
        if att_id in seen_ids:
            continue
        seen_ids.add(att_id)
        attempts_total += 1

        status = str(raw_status)
        purpose = str(raw_purpose or "turn")
        charge = int(raw_charge or 0)
        total_fuse += charge
        lat_ms = max(0, round(float(lat_s) * 1000.0)) if isinstance(lat_s, (int, float)) and not isinstance(lat_s, bool) else 0
        if status == "ok":
            if purpose == "compaction":
                comp_llm_ms += lat_ms
            else:
                turn_llm_ms += lat_ms
        elif status == "interrupted":
            cancelled_request_ms += lat_ms
        else:
            failed_request_ms += lat_ms

        obs_dict: dict[str, Any] | None = None
        if isinstance(raw_observed, str) and raw_observed:
            with suppress(ValueError):
                parsed_obs = json.loads(raw_observed)
                if isinstance(parsed_obs, dict):
                    obs_dict = parsed_obs
        if obs_dict is not None:
            obs_model = obs_dict.get("model")
            if isinstance(obs_model, str) and obs_model.strip():
                observed_models_set.add(obs_model.strip())
            obs_fp = obs_dict.get("system_fingerprint")
            if isinstance(obs_fp, str) and obs_fp.strip():
                observed_fps_set.add(obs_fp.strip())
            obs_tier = obs_dict.get("service_tier")
            if isinstance(obs_tier, str) and obs_tier.strip():
                observed_tiers_set.add(obs_tier.strip())

        if status != "ok":
            raw_http = obs_dict.get("http_status") if obs_dict is not None else None
            if isinstance(raw_http, int) and not isinstance(raw_http, bool):
                code_key = str(raw_http)
                if raw_http == 429:
                    rate_limit_429_count += 1
            else:
                code_key = f"no_http_status:{status}"
            retry_counts_by_code[code_key] = retry_counts_by_code.get(code_key, 0) + 1

        # 3-tier token resolution with strict exact vs estimated vs confirmed-zero vs unknown separation.
        usage_dict: dict[str, Any] | None = None
        if isinstance(raw_usage_str, str) and raw_usage_str:
            with suppress(ValueError):
                parsed = json.loads(raw_usage_str)
                if isinstance(parsed, dict):
                    usage_dict = parsed

        row_is_estimated = bool(col_estimated)
        has_exact_usage = False
        has_estimated_usage = False
        is_confirmed_zero = False
        row_in = 0
        row_out = 0
        row_cached = 0
        row_cw = 0
        row_cw_30m = 0
        row_cw_12h = 0
        row_reasoning = 0
        mu: ModelUsage | None = None

        if usage_dict is not None and not row_is_estimated:
            has_inp = _is_valid_int(usage_dict.get("prompt_tokens")) or _is_valid_int(usage_dict.get("input_tokens"))
            has_out = _is_valid_int(usage_dict.get("completion_tokens")) or _is_valid_int(usage_dict.get("output_tokens"))
            mu = ModelUsage.from_usage_dict(usage_dict)
            if has_inp and has_out:
                has_exact_usage = True
                row_in = mu.input_tokens
                row_out = mu.output_tokens
                row_cached = mu.cached_tokens
                row_cw = mu.cache_write_tokens
                row_cw_30m = mu.cache_write_ttl_30m_tokens
                row_cw_12h = mu.cache_write_ttl_12h_tokens
                row_reasoning = mu.reasoning_tokens
                if row_reasoning == 0 and col_reasoning is not None:
                    row_reasoning = max(0, int(col_reasoning))
                if row_cw == 0 and col_cw is not None:
                    row_cw = max(0, int(col_cw))
        elif not row_is_estimated and col_in is not None and col_out is not None:
            has_exact_usage = True
            row_in = max(0, int(col_in))
            row_out = max(0, int(col_out))
            row_cached = max(0, int(col_cached or 0))
            row_cw = max(0, int(col_cw or 0))
            row_reasoning = max(0, int(col_reasoning or 0))
        elif row_is_estimated and (col_in is not None or col_out is not None):
            has_estimated_usage = True
            row_in = max(0, int(col_in or 0))
            row_out = max(0, int(col_out or 0))
        elif status != "ok" and obs_dict is not None and obs_dict.get("http_status") == 200:
            resp_dict: dict[str, Any] | None = None
            if isinstance(raw_response, str) and raw_response:
                with suppress(ValueError):
                    parsed_resp = json.loads(raw_response)
                    if isinstance(parsed_resp, dict):
                        resp_dict = parsed_resp
            est_in, est_out = _estimate_http200_missing_usage(
                db,
                body_hash if isinstance(body_hash, str) else None,
                obs_dict,
                resp_dict,
            )
            if est_in > 0 or est_out > 0:
                has_estimated_usage = True
                row_in = est_in
                row_out = est_out
        elif (
            obs_dict is not None
            and obs_dict.get("confirmed_zero_usage") is True
            and obs_dict.get("http_status") is None
            and isinstance(obs_dict.get("zero_usage_reason"), str)
            and bool(obs_dict["zero_usage_reason"].strip())
        ):
            is_confirmed_zero = True

        # Mutually exclusive bucket assignment (A: retained ok turn, B: ok compaction, C: non-ok)
        if purpose == "compaction" and status == "ok":
            comp_attempts += 1
            if has_exact_usage:
                exact_usage_attempts += 1
                comp_in += row_in
                comp_out += row_out
                comp_cached += row_cached
                comp_cw += row_cw
                comp_reasoning += row_reasoning
            else:
                missing_ok_usage_attempts += 1
                unknown_usage_attempts += 1
        elif status == "ok":
            ok_turns += 1
            if has_exact_usage:
                exact_usage_attempts += 1
                retained_in += row_in
                retained_out += row_out
                retained_cached += row_cached
                retained_cw += row_cw
                retained_cw_30m += row_cw_30m
                retained_cw_12h += row_cw_12h
                retained_uncached_in += max(0, row_in - row_cached)
                retained_reg_uncached_in += max(0, row_in - row_cached - row_cw)
                retained_reasoning += row_reasoning
                retained_visible_out += max(0, row_out - row_reasoning)
            else:
                missing_ok_usage_attempts += 1
                unknown_usage_attempts += 1
        else:
            failed += 1
            if status not in ("interrupted", "cancelled") and not is_confirmed_zero:
                retryable_failed += 1
            if has_exact_usage:
                exact_usage_attempts += 1
                failed_exact_attempts += 1
                failed_exact_in += row_in
                failed_exact_out += row_out
                failed_exact_cached += row_cached
                failed_exact_reasoning += row_reasoning
                waste += row_in + row_out
            elif has_estimated_usage:
                usage_estimated_attempts += 1
                failed_est_in += row_in
                failed_est_out += row_out
                waste += row_in + row_out
            elif is_confirmed_zero:
                failed_no_usage_attempts += 1
                confirmed_zero_attempts += 1
            else:
                failed_no_usage_attempts += 1
                unknown_usage_attempts += 1

        # Cost & billing channel classification (never fold missing cost into 0.0!)
        if not is_confirmed_zero:
            row_billing = (
                mu.billing_source
                if (mu is not None and mu.billing_source)
                else (str(col_billing).strip().lower() if isinstance(col_billing, str) and col_billing.strip() else None)
            )
            if row_billing == "go":
                subscription_attempts += 1
                oc_l = mu.opencode_list_cost if (mu is not None and mu.opencode_list_cost is not None) else (
                    float(col_oc_list) if isinstance(col_oc_list, (int, float)) and not isinstance(col_oc_list, bool) else None
                )
                oc_a = mu.opencode_allowance if (mu is not None and mu.opencode_allowance is not None) else (
                    float(col_oc_allow) if isinstance(col_oc_allow, (int, float)) and not isinstance(col_oc_allow, bool) else None
                )
                if oc_l is not None:
                    opencode_list_cost_sum += oc_l
                    opencode_list_cost_rows += 1
                if oc_a is not None:
                    opencode_allowance_sum += oc_a
                    opencode_allowance_rows += 1
            else:
                row_cost: float | None = None
                if has_exact_usage:
                    if mu is not None:
                        row_cost = mu.cost
                    elif isinstance(col_cost, (int, float)) and not isinstance(col_cost, bool):
                        row_cost = float(col_cost)
                if row_cost is not None:
                    direct_cost_sum += row_cost
                    direct_cost_attempts += 1
                else:
                    missing_cost_attempts += 1

    comp_total = comp_in + comp_out
    exact_sum = retained_in + retained_out + comp_total + failed_exact_in + failed_exact_out
    est_sum = failed_est_in + failed_est_out
    grand_total = retained_in + retained_out + comp_total + waste

    total_tokens_exact = exact_sum if exact_usage_attempts > 0 else None
    total_tokens_with_estimated = (
        (exact_sum + est_sum) if (exact_usage_attempts > 0 or usage_estimated_attempts > 0) else None
    )
    usage_complete = (
        attempts_total > 0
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
    )
    billed_cost_usd = round(direct_cost_sum, 6) if cost_complete else None
    opencode_list_cost_usd = round(opencode_list_cost_sum, 6) if opencode_list_cost_rows > 0 else None
    opencode_allowance_usd = round(opencode_allowance_sum, 6) if opencode_allowance_rows > 0 else None
    pricing_source: str | None = None
    if subscription_attempts > 0:
        pricing_source = "opencode_go_subscription"
    elif cost_complete:
        pricing_source = "provider_reported_usage_cost"

    retry_wait_ms = _summarize_retry_wait_ms(
        db,
        failed_attempts=retryable_failed,
        step_index=step_index,
    )

    return SessionUsageSummary(
        retained_input_tokens=retained_in,
        retained_output_tokens=retained_out,
        retained_cached_tokens=retained_cached,
        retained_reasoning_tokens=retained_reasoning,
        compaction_input_tokens=comp_in,
        compaction_output_tokens=comp_out,
        compaction_cached_tokens=comp_cached,
        compaction_reasoning_tokens=comp_reasoning,
        compaction_tokens=comp_total,
        compaction_attempts=comp_attempts,
        waste_tokens=waste,
        total_tokens=grand_total,
        total_fuse_charge=total_fuse,
        logical_llm_ms=turn_llm_ms + comp_llm_ms,
        turn_attempts_ok=ok_turns,
        failed_attempts=failed,
        retained_cache_write_tokens=retained_cw,
        retained_cache_write_ttl_30m_tokens=retained_cw_30m,
        retained_cache_write_ttl_12h_tokens=retained_cw_12h,
        retained_uncached_input_tokens=retained_uncached_in,
        retained_regular_uncached_input_tokens=retained_reg_uncached_in,
        retained_visible_output_tokens=retained_visible_out,
        compaction_cache_write_tokens=comp_cw,
        failed_exact_input_tokens=failed_exact_in,
        failed_exact_output_tokens=failed_exact_out,
        failed_exact_cached_tokens=failed_exact_cached,
        failed_exact_reasoning_tokens=failed_exact_reasoning,
        failed_estimated_input_tokens=failed_est_in,
        failed_estimated_output_tokens=failed_est_out,
        total_tokens_exact=total_tokens_exact,
        total_tokens_with_estimated=total_tokens_with_estimated,
        total_tokens_complete=total_tokens_complete,
        attempts_total=attempts_total,
        exact_usage_attempts=exact_usage_attempts,
        failed_exact_attempts=failed_exact_attempts,
        usage_estimated_attempts=usage_estimated_attempts,
        failed_no_usage_attempts=failed_no_usage_attempts,
        unknown_usage_attempts=unknown_usage_attempts,
        confirmed_zero_attempts=confirmed_zero_attempts,
        missing_ok_usage_attempts=missing_ok_usage_attempts,
        usage_complete=usage_complete,
        cost_complete=cost_complete,
        billed_cost_usd=billed_cost_usd,
        subscription_billed_usd=None,
        estimated_cost_usd=None,
        pricing_source=pricing_source,
        opencode_list_cost_usd=opencode_list_cost_usd,
        opencode_allowance_usd=opencode_allowance_usd,
        direct_cost_attempts=direct_cost_attempts,
        missing_cost_attempts=missing_cost_attempts,
        subscription_attempts=subscription_attempts,
        turn_llm_ms=turn_llm_ms,
        compaction_llm_ms=comp_llm_ms,
        failed_request_ms=failed_request_ms,
        cancelled_request_ms=cancelled_request_ms,
        retry_wait_ms=retry_wait_ms,
        observed_models=tuple(sorted(observed_models_set)),
        observed_system_fingerprints=tuple(sorted(observed_fps_set)),
        observed_service_tiers=tuple(sorted(observed_tiers_set)),
        retry_counts_by_code=tuple(sorted(retry_counts_by_code.items())),
        rate_limit_429_count=rate_limit_429_count,
    )


# ---------------------------------------------------------------------------
# Per-member isolated host RPC CLI execution evidence recorder (L1)
# ---------------------------------------------------------------------------

_TERMINAL_CLI_EXEC_RESULTS = frozenset(str(r) for r in CliExecResult)
_CLI_EXEC_BATCH_MAX_SIZE = 128
_CLI_EXEC_BATCH_MAX_WAIT_S = 0.05


def _format_wall_ns_iso(wall_ns: int) -> str:
    """Format an epoch wall-clock nanosecond timestamp as ISO-8601 UTC (`...Z`)."""
    sec, rem_ns = divmod(wall_ns, 1_000_000_000)
    return datetime.fromtimestamp(sec, tz=UTC).replace(microsecond=rem_ns // 1_000).isoformat().replace("+00:00", "Z")


_RawCliExecEvent = tuple[
    str,          # invocation_id
    str,          # run_id
    int | None,   # step_index
    str | None,   # worker_id
    str,          # family
    str,          # subcommand
    int,          # started_wall_ns
    int,          # ended_wall_ns
    int,          # duration_ms
    str,          # result
    int | None,   # exit_code
    str | None,   # logical_id
    str | None,   # call_id
]


def _materialize_raw_cli_exec(item: _RawCliExecEvent) -> dict[str, Any]:
    (
        inv_id,
        run_id,
        step_index,
        worker_id,
        family,
        subcommand,
        started_wall_ns,
        ended_wall_ns,
        duration_ms,
        result_str,
        exit_code,
        logical_id,
        call_id,
    ) = item
    return {
        "schema_version": CLI_MEASUREMENT_SCHEMA_VERSION,
        "invocation_id": inv_id,
        "run_id": run_id,
        "step_index": step_index,
        "worker_id": worker_id,
        "family": family,
        "subcommand": subcommand,
        "started_at": _format_wall_ns_iso(started_wall_ns),
        "ended_at": _format_wall_ns_iso(ended_wall_ns),
        "duration_ms": duration_ms,
        "result": result_str,
        "exit_code": exit_code,
        "logical_id": logical_id,
        "call_id": call_id,
    }


class CliExecCallContextRegistry:
    """Thread-safe active-token attribution registry mapping `(worker_id, attempt_id)` -> `(logical_id, call_id)`.

    Only resolves when an RPC frame explicitly carries a currently active `attempt_id`
    bound by the worker's in-flight tool call. Detached background processes or RPCs
    lacking a matching active token resolve to `(None, None)` — NEVER guessed via time windows.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[tuple[str, str], tuple[str | None, str | None]] = {}

    def bind(
        self,
        worker_id: str,
        attempt_id: str,
        logical_id: str | None,
        call_id: str | None,
    ) -> None:
        wid = str(worker_id or "").strip()
        aid = str(attempt_id or "").strip()
        if not wid or not aid:
            return
        lid = str(logical_id).strip() if logical_id else None
        cid = str(call_id).strip() if call_id else None
        if not lid or not cid:
            return
        with self._lock:
            self._active[(wid, aid)] = (lid, cid)

    def unbind(self, worker_id: str, attempt_id: str) -> None:
        wid = str(worker_id or "").strip()
        aid = str(attempt_id or "").strip()
        if not wid or not aid:
            return
        with self._lock:
            self._active.pop((wid, aid), None)

    def resolve(
        self,
        worker_id: str | None,
        attempt_id: str | None,
    ) -> tuple[str | None, str | None]:
        if not worker_id or not attempt_id or not self._active:
            return (None, None)
        wid = worker_id.strip() if isinstance(worker_id, str) else str(worker_id).strip()
        aid = attempt_id.strip() if isinstance(attempt_id, str) else str(attempt_id).strip()
        if not wid or not aid:
            return (None, None)
        with self._lock:
            return self._active.get((wid, aid), (None, None))


@dataclass(frozen=True, slots=True)
class CliExecInvocationHandle:
    """Stable entry handle created when a host RPC server receives a managed CLI request."""

    invocation_id: str
    run_id: str
    step_index: int | None
    worker_id: str | None
    family: str
    subcommand: str
    started_wall_ns: int
    started_mono_ns: int
    logical_id: str | None = None
    call_id: str | None = None

    @property
    def started_at(self) -> str:
        return _format_wall_ns_iso(self.started_wall_ns)


class WorkerCliExecRecorder:
    """Per-member isolated host recorder persisting `cli_rpc_exec` rows into `workers/<wid>/session.sqlite3`.

    Concurrency & safety guarantees:
    - Owns a single dedicated background writer thread (`check_same_thread=True` SQLite connection);
      active SQLite connections are NEVER shared across threads.
    - RPC threads call `enqueue()` / `enqueue_raw()` which performs an O(1) wait-free `SimpleQueue.put()`
      strictly outside trunk locks and never waits on SQLite I/O.
    - Micro-batches WAL writes with `PRAGMA synchronous=NORMAL` (flushing immediately on `flush`/`close`)
      and idempotently deduplicates by `invocation_id`.
    - All SQLite/OS write errors are caught, counted, logged as warnings, and NEVER propagate to
      RPC return values, publish, HOLD, or `--resume`.
    """

    def __init__(
        self,
        session_dir: Path | str,
        *,
        run_id: str,
        worker_id: str,
        step_index: int | None = None,
        write_observer: Callable[[dict[str, Any]], None] | None = None,
        batch_max_size: int = _CLI_EXEC_BATCH_MAX_SIZE,
        batch_max_wait_s: float = _CLI_EXEC_BATCH_MAX_WAIT_S,
    ) -> None:
        self.session_dir = Path(session_dir)
        self.db_path = self.session_dir / SESSION_DB_FILENAME
        self.run_id = str(run_id)
        self.worker_id = str(worker_id)
        self._step_index = int(step_index) if step_index is not None else None
        self._write_observer = write_observer
        self._batch_max_size = max(1, int(batch_max_size))
        self._batch_max_wait_s = max(0.0, float(batch_max_wait_s))

        self._queue: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self._stats_lock = threading.Lock()
        self._closed = False
        self._prior_count = 0
        self._enqueued_count = 0
        self._committed_count = 0
        self._dedup_skipped_count = 0
        self._write_failures = 0
        self._last_error: str | None = None
        self._init_done = threading.Event()

        self._thread = threading.Thread(
            target=self._writer_loop,
            name=f"pf-cli-rec-{self.worker_id}",
            daemon=True,
        )
        self._thread.start()

    def set_step_index(self, step_index: int | None) -> None:
        with self._stats_lock:
            self._step_index = int(step_index) if step_index is not None else None

    def enqueue(self, record: dict[str, Any]) -> None:
        """Non-blocking wait-free enqueue for a materialized CLI RPC event dict (never raises)."""
        self._enqueue_item("event", record)

    def enqueue_raw(self, raw_record: _RawCliExecEvent) -> None:
        """Non-blocking wait-free hot-path enqueue deferring ISO formatting & JSON dict build to writer thread."""
        self._enqueue_item("raw", raw_record)

    def _enqueue_item(self, kind: str, payload: Any) -> None:
        try:
            with self._stats_lock:
                if self._closed:
                    self._write_failures += 1
                    self._last_error = "recorder_closed"
                    return
                self._enqueued_count += 1
            self._queue.put((kind, payload))
        except Exception as exc:
            with self._stats_lock:
                self._write_failures += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "CLI execution recorder enqueue failed for worker %s: %s",
                self.worker_id,
                exc,
            )

    def flush(self, *, timeout: float = 5.0) -> bool:
        """Wait until all previously enqueued events are written and checkpointed (never raises)."""
        with self._stats_lock:
            if self._closed:
                return True
        done = threading.Event()
        try:
            self._queue.put(("flush", done))
            return done.wait(timeout=max(0.1, float(timeout)))
        except Exception as exc:
            logger.warning("CLI execution recorder flush failed for worker %s: %s", self.worker_id, exc)
            return False

    def close(self, *, timeout: float = 5.0) -> None:
        """Drain remaining events, write final coverage metadata, and close writer connection."""
        with self._stats_lock:
            if self._closed:
                return
            self._closed = True
        done = threading.Event()
        with suppress(Exception):
            self._queue.put(("close", done))
        done.wait(timeout=max(0.1, float(timeout)))
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=max(0.1, float(timeout)))

    def stats_snapshot(self) -> dict[str, Any]:
        with self._stats_lock:
            expected_total = max(0, self._prior_count + self._enqueued_count - self._dedup_skipped_count)
            return {
                "worker_id": self.worker_id,
                "prior_count": self._prior_count,
                "enqueued_count": self._enqueued_count,
                "committed_count": self._committed_count,
                "dedup_skipped_count": self._dedup_skipped_count,
                "expected_total_count": expected_total,
                "write_failures": self._write_failures,
                "last_error": self._last_error,
            }

    def _open_writer_db(self) -> tuple[sqlite3.Connection | None, dict[str, str]]:
        seen_results: dict[str, str] = {}
        try:
            self.session_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            fd = os.open(self.db_path, os.O_CREAT | os.O_RDWR, 0o600)
            os.close(fd)
            conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=True)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            init_session_db_schema(conn)
            for row in conn.execute(
                "SELECT detail FROM events WHERE kind = ? ORDER BY id ASC",
                (CLI_EXEC_EVENT_KIND,),
            ).fetchall():
                raw = row[0]
                if not isinstance(raw, str) or not raw:
                    continue
                with suppress(ValueError):
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        inv_id = str(parsed.get("invocation_id") or "").strip()
                        res_val = str(parsed.get("result") or "").strip()
                        if inv_id and (inv_id not in seen_results or res_val in _TERMINAL_CLI_EXEC_RESULTS):
                            seen_results[inv_id] = res_val
            with self._stats_lock:
                self._prior_count = len(seen_results)
            return conn, seen_results
        except Exception as exc:
            with self._stats_lock:
                self._write_failures += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "CLI execution recorder failed to open %s for worker %s: %s",
                self.db_path,
                self.worker_id,
                exc,
            )
            return None, seen_results

    def _write_meta(self, conn: sqlite3.Connection | None, phase: str) -> None:
        if conn is None:
            return
        snap = self.stats_snapshot()
        with self._stats_lock:
            step_idx = self._step_index
        payload: dict[str, Any] = {
            "schema_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "phase": phase,
            "run_id": self.run_id,
            "worker_id": self.worker_id,
            "ts": utc_now_iso(),
            "prior_count": snap["prior_count"],
            "enqueued_count": snap["enqueued_count"],
            "committed_count": snap["committed_count"],
            "dedup_skipped_count": snap["dedup_skipped_count"],
            "expected_total_count": snap["expected_total_count"],
            "write_failures": snap["write_failures"],
            "last_error": snap["last_error"],
            "uncovered_scope": list(CLI_EXEC_UNCOVERED_SCOPE),
        }
        try:
            with conn:
                event(conn, CLI_EXEC_META_EVENT_KIND, payload, step_index=step_idx)
        except Exception as exc:
            with self._stats_lock:
                self._write_failures += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "CLI execution recorder failed to write meta (%s) for worker %s: %s",
                phase,
                self.worker_id,
                exc,
            )

    def _commit_batch(
        self,
        conn: sqlite3.Connection | None,
        seen_results: dict[str, str],
        batch: list[tuple[str, Any]],
    ) -> sqlite3.Connection | None:
        if not batch:
            return conn
        if conn is None:
            conn, reloaded = self._open_writer_db()
            if reloaded:
                seen_results.update(reloaded)
        if conn is None:
            with self._stats_lock:
                self._write_failures += len(batch)
                if not self._last_error:
                    self._last_error = "session_db_unavailable"
            return None

        rows_to_insert: list[tuple[str, str, int | None]] = []
        pending_seen: list[tuple[str, str]] = []
        dedup_skipped = 0
        for item_kind, item_payload in batch:
            rec = _materialize_raw_cli_exec(item_payload) if item_kind == "raw" else item_payload
            inv_id = str(rec.get("invocation_id") or "").strip()
            res_val = str(rec.get("result") or "").strip()
            if inv_id and inv_id in seen_results and seen_results[inv_id] in _TERMINAL_CLI_EXEC_RESULTS:
                dedup_skipped += 1
                continue
            if self._write_observer is not None:
                try:
                    self._write_observer(rec)
                except Exception as exc:
                    with self._stats_lock:
                        self._write_failures += 1
                        self._last_error = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "CLI execution recorder write observer failed for worker %s: %s",
                        self.worker_id,
                        exc,
                    )
                    continue
            raw_step = rec.get("step_index")
            step_val = int(raw_step) if isinstance(raw_step, int) and not isinstance(raw_step, bool) else None
            rows_to_insert.append((CLI_EXEC_EVENT_KIND, encode(rec), step_val))
            if inv_id:
                pending_seen.append((inv_id, res_val))

        if dedup_skipped:
            with self._stats_lock:
                self._dedup_skipped_count += dedup_skipped

        if not rows_to_insert:
            return conn

        try:
            with conn:
                conn.executemany(
                    "INSERT INTO events(kind, detail, step_index) VALUES(?, ?, ?)",
                    rows_to_insert,
                )
            for inv_id, res_val in pending_seen:
                seen_results[inv_id] = res_val
            with self._stats_lock:
                self._committed_count += len(rows_to_insert)
        except Exception as exc:
            with self._stats_lock:
                self._write_failures += len(rows_to_insert)
                self._last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "CLI execution recorder failed to persist %d event(s) for worker %s: %s",
                len(rows_to_insert),
                self.worker_id,
                exc,
            )
            with suppress(sqlite3.Error):
                conn.close()
            return None
        return conn

    def _writer_loop(self) -> None:
        # Lazy DB open: never create an empty/metadata-only `session.sqlite3` on `__init__`
        # for workers that have not started or recorded any CLI RPC yet.
        conn: sqlite3.Connection | None = None
        seen_results: dict[str, str] = {}
        self._init_done.set()

        pending: list[tuple[str, Any]] = []
        batch_deadline: float | None = None
        try:
            while True:
                flush_events: list[threading.Event] = []
                close_events: list[threading.Event] = []

                if not pending:
                    kind, payload = self._queue.get()
                    if kind in ("raw", "event"):
                        pending.append((kind, payload))
                        batch_deadline = time.monotonic() + self._batch_max_wait_s
                    elif kind == "flush":
                        flush_events.append(payload)
                    elif kind == "close":
                        close_events.append(payload)
                else:
                    assert batch_deadline is not None
                    remaining = batch_deadline - time.monotonic()
                    if remaining > 0.0 and len(pending) < self._batch_max_size:
                        try:
                            kind, payload = self._queue.get(timeout=remaining)
                        except queue.Empty:
                            pass
                        else:
                            if kind in ("raw", "event"):
                                pending.append((kind, payload))
                            elif kind == "flush":
                                flush_events.append(payload)
                            elif kind == "close":
                                close_events.append(payload)

                while True:
                    try:
                        nk, np = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if nk in ("raw", "event"):
                        if not pending:
                            batch_deadline = time.monotonic() + self._batch_max_wait_s
                        pending.append((nk, np))
                    elif nk == "flush":
                        flush_events.append(np)
                    elif nk == "close":
                        close_events.append(np)

                should_commit = bool(pending) and (
                    bool(flush_events)
                    or bool(close_events)
                    or len(pending) >= self._batch_max_size
                    or (batch_deadline is not None and time.monotonic() >= batch_deadline)
                )
                if should_commit:
                    conn = self._commit_batch(conn, seen_results, pending)
                    pending.clear()
                    batch_deadline = None

                if flush_events:
                    if conn is None and self.db_path.is_file():
                        conn, reloaded = self._open_writer_db()
                        if reloaded:
                            seen_results.update(reloaded)
                    if conn is not None:
                        self._write_meta(conn, "flush")
                    for ev in flush_events:
                        ev.set()
                if close_events:
                    if conn is None and self.db_path.is_file():
                        conn, reloaded = self._open_writer_db()
                        if reloaded:
                            seen_results.update(reloaded)
                    if conn is not None:
                        self._write_meta(conn, "close")
                        with suppress(sqlite3.Error):
                            conn.close()
                        conn = None
                    for ev in close_events:
                        ev.set()
                    return
        finally:
            if conn is not None:
                with suppress(sqlite3.Error):
                    conn.close()


class CliExecRecorderHub:
    """Host coordinator for per-member isolated CLI RPC execution recorders and call-context attribution."""

    def __init__(
        self,
        *,
        run_dir: Path | str,
        run_id: str,
        worker_ids: Sequence[str] = (),
        step_index: int | None = None,
        write_observer: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = str(run_id)
        self._boot_id = uuid.uuid4().hex[:12]
        self._inv_prefix = f"inv_{self._boot_id}_"
        self._inv_counter = itertools.count(1)
        self._step_index = int(step_index) if step_index is not None else None
        self._write_observer = write_observer
        self._lock = threading.RLock()
        self._workers: dict[str, WorkerCliExecRecorder] = {}
        self._call_ctx = CliExecCallContextRegistry()
        self._unattributed_worker_records = 0
        self._hub_write_failures = 0

        for wid in worker_ids:
            self.register_worker(str(wid))

    def register_worker(
        self,
        worker_id: str,
        *,
        session_dir: Path | str | None = None,
    ) -> WorkerCliExecRecorder:
        wid = str(worker_id or "").strip()
        if not wid:
            raise ValueError("worker_id must be non-empty")
        with self._lock:
            existing = self._workers.get(wid)
            if existing is not None:
                return existing
            sdir = (
                Path(session_dir)
                if session_dir is not None
                else (self.run_dir / WORKERS_DIRNAME / wid)
            )
            rec = WorkerCliExecRecorder(
                sdir,
                run_id=self.run_id,
                worker_id=wid,
                step_index=self._step_index,
                write_observer=self._write_observer,
            )
            self._workers[wid] = rec
            return rec

    def set_step_index(self, step_index: int | None) -> None:
        norm = int(step_index) if step_index is not None else None
        with self._lock:
            self._step_index = norm
            workers = list(self._workers.values())
        for rec in workers:
            rec.set_step_index(norm)

    def current_step_index(self) -> int | None:
        with self._lock:
            return self._step_index

    def bind_call_context(
        self,
        worker_id: str,
        attempt_id: str,
        logical_id: str | None,
        call_id: str | None,
    ) -> None:
        self._call_ctx.bind(worker_id, attempt_id, logical_id, call_id)

    def unbind_call_context(self, worker_id: str, attempt_id: str) -> None:
        self._call_ctx.unbind(worker_id, attempt_id)

    def begin_invocation(
        self,
        *,
        family: str,
        subcommand: str,
        worker_id: str | None,
        attempt_id: str | None = None,
    ) -> CliExecInvocationHandle:
        """Allocate a stable `invocation_id` at host RPC entry (O(1), wait-free, never raises)."""
        inv_id = f"{self._inv_prefix}{next(self._inv_counter)}"
        eff_wid = (
            worker_id.strip() if isinstance(worker_id, str) else str(worker_id).strip()
        ) if worker_id else None
        lid, cid = self._call_ctx.resolve(eff_wid, attempt_id)
        return CliExecInvocationHandle(
            invocation_id=inv_id,
            run_id=self.run_id,
            step_index=self._step_index,
            worker_id=eff_wid,
            family=family if isinstance(family, str) else str(family),
            subcommand=subcommand if isinstance(subcommand, str) and subcommand else str(subcommand or "bare"),
            started_wall_ns=time.time_ns(),
            started_mono_ns=time.monotonic_ns(),
            logical_id=lid,
            call_id=cid,
        )

    def finish_invocation(
        self,
        handle: CliExecInvocationHandle,
        *,
        result: str | CliExecResult,
        exit_code: int | None,
        subcommand: str | None = None,
        worker_id: str | None = None,
    ) -> None:
        """Record completed RPC execution evidence (strictly outside trunk locks; never raises)."""
        try:
            ended_mono_ns = time.monotonic_ns()
            ended_wall_ns = time.time_ns()
            duration_ms = max(0, round((ended_mono_ns - handle.started_mono_ns) / 1_000_000.0))
            eff_wid = (
                (worker_id.strip() if isinstance(worker_id, str) else str(worker_id).strip()) or handle.worker_id
                if worker_id
                else handle.worker_id
            )
            eff_subcmd = (
                subcommand
                if isinstance(subcommand, str) and subcommand
                else (str(subcommand) if subcommand else (handle.subcommand or "bare"))
            )
            eff_ec = int(exit_code) if isinstance(exit_code, int) and not isinstance(exit_code, bool) else None
            rec = self._workers.get(eff_wid) if eff_wid else None
            if rec is None:
                with self._lock:
                    if eff_wid:
                        rec = self._workers.get(eff_wid)
                    if rec is None:
                        self._unattributed_worker_records += 1
                if rec is None:
                    logger.warning(
                        "CLI execution recorder received RPC (%s/%s inv=%s) with unregistered worker_id=%r",
                        handle.family,
                        eff_subcmd,
                        handle.invocation_id,
                        eff_wid,
                    )
                    return
            rec.enqueue_raw(
                (
                    handle.invocation_id,
                    handle.run_id,
                    handle.step_index,
                    eff_wid,
                    handle.family,
                    eff_subcmd,
                    handle.started_wall_ns,
                    ended_wall_ns,
                    duration_ms,
                    str(result),
                    eff_ec,
                    handle.logical_id,
                    handle.call_id,
                )
            )
        except Exception as exc:
            with self._lock:
                self._hub_write_failures += 1
            logger.warning("CLI execution recorder finish_invocation failed: %s", exc)

    def flush(self, *, timeout: float = 5.0) -> None:
        with self._lock:
            workers = list(self._workers.values())
        for rec in workers:
            rec.flush(timeout=timeout)

    def close(self, *, timeout: float = 5.0) -> None:
        with self._lock:
            workers = list(self._workers.values())
        for rec in workers:
            rec.close(timeout=timeout)

    def coverage_snapshot(self) -> dict[str, Any]:
        with self._lock:
            workers = dict(self._workers)
            unattr = self._unattributed_worker_records
            hub_fail = self._hub_write_failures
        per_worker: dict[str, dict[str, Any]] = {}
        total_failures = hub_fail
        for wid, rec in sorted(workers.items()):
            st = rec.stats_snapshot()
            per_worker[wid] = st
            total_failures += int(st.get("write_failures") or 0)
        return {
            "schema_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "write_failures": total_failures,
            "unattributed_worker_records": unattr,
            "uncovered_scope": list(CLI_EXEC_UNCOVERED_SCOPE),
            "workers": per_worker,
        }
