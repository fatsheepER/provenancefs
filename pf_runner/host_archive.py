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
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pf_runner import cache_observations
from pf_runner.contracts import (
    CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED,
    CLI_ARCHIVE_PROTOCOL_WINDOWED,
    CLI_ARCHIVE_SCHEMA_VERSION,
    CLI_ARCHIVE_STATE_FILENAME,
    CLI_EXEC_EVENT_KIND,
    CLI_EXEC_GAP_EVENT_KIND,
    CLI_EXEC_META_EVENT_KIND,
    CLI_EXEC_UNCOVERED_SCOPE,
    CLI_EXEC_WINDOW_EVENT_KIND,
    CLI_MEASUREMENT_SCHEMA_VERSION,
    CLI_MEASUREMENT_SOURCE_HOST_RPC,
    RUNNER_REQUIRED_TABLES,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
    CliArchiveIntegrityStatus,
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
        try:
            db.execute("""CREATE TABLE IF NOT EXISTS cache_observations(
                attempt_id INTEGER PRIMARY KEY, schema_version INTEGER, fact TEXT,
                completed REAL, model TEXT, tier TEXT, diagnostic TEXT)""")
        except sqlite3.Error:
            logging.warning("Optional cache observations unavailable", exc_info=True)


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


def review_input(view: dict[str, Any]) -> dict[str, str]:
    return {"role": "user", "content": (
        "Read-only review: " + json.dumps(view, separators=(",", ":"))
        + f"\nAfter review, confirm this trunk with board finalize --epoch {view['epoch']} or wake the team."
    )}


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
        receipt = json.loads(row[0])
        match = db.execute(
            "SELECT 1 FROM attempts WHERE id=? AND logical_id=? AND body_hash=? AND status='ok' AND purpose='turn'",
            (receipt["attempt_id"], receipt["logical_id"], receipt["body_hash"]),
        ).fetchone()
        body = load_frozen_body(db, receipt["body_hash"]) if match else None
        if body:
            data = json.loads(body)
            if receipt.get("review") and review_input(receipt["review"]) not in (data.get("messages") or data.get("input", [])):
                return None
            return receipt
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
        details = raw_usage.get("prompt_tokens_details") or raw_usage.get("input_tokens_details") or {}
        if not isinstance(details, dict):
            details = {}
        hit = details.get("cached_tokens", raw_usage.get("cached_tokens", raw_usage.get("prompt_cache_hit_tokens")))
        write = details.get("cache_write_tokens")
        cached_tokens = hit if has_inp and type(hit) is int and 0 <= hit <= input_tokens else None
        cache_write_tokens = (
            write if has_inp and type(write) is int and 0 <= write <= input_tokens - (cached_tokens or 0) else None
        )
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
    cache_observations.finish(db, number, observed_to_store)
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
_CLI_EXEC_DEFAULT_DRAIN_TIMEOUT_S = 5.0
_UNSET_STEP = object()


def load_cli_archive_state(run_dir: Path | str) -> dict[str, Any]:
    """Read `<run_dir>/cli_archive_state.json` strictly read-only, returning `{}` if absent/corrupt."""
    path = Path(run_dir) / CLI_ARCHIVE_STATE_FILENAME
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _atomic_save_cli_archive_state(run_dir: Path, payload: Mapping[str, Any]) -> bool:
    """Atomically persist `<run_dir>/cli_archive_state.json` via write + atomic rename (never raises)."""
    target = run_dir / CLI_ARCHIVE_STATE_FILENAME
    tmp_path = run_dir / f".{CLI_ARCHIVE_STATE_FILENAME}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        raw = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        fd = os.open(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            view = memoryview(raw)
            written = 0
            while written < len(raw):
                n = os.write(fd, view[written:])
                if n <= 0:
                    break
                written += n
        finally:
            os.close(fd)
        os.replace(tmp_path, target)
        return True
    except Exception as exc:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        logger.warning("Failed to persist %s: %s", target, exc)
        return False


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
    str | None,   # window_id
    str | None,   # segment_id
    str | None,   # attempt_id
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
        window_id,
        segment_id,
        attempt_id,
    ) = item
    rec: dict[str, Any] = {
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
    if attempt_id is not None:
        rec["attempt_id"] = attempt_id
    if not logical_id or not call_id:
        rec["link_status"] = "unbound_attempt" if attempt_id else "no_attempt"
    if window_id is not None:
        rec["window_id"] = window_id
    if segment_id is not None:
        rec["segment_id"] = segment_id
    return rec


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
    window_id: str | None = None
    segment_id: str | None = None
    accepted: bool = True
    attempt_id: str | None = None

    @property
    def started_at(self) -> str:
        return _format_wall_ns_iso(self.started_wall_ns)


@dataclass
class _WindowCloseRequest:
    window_id: str
    window_seq: int
    step_index: int | None
    opened_at: str | None
    reason: str
    accepted_count: int
    in_flight_at_close: int
    in_flight_timed_out: bool
    timed_out: bool = False
    committed: bool = False
    clean_close: bool = False
    window_record: dict[str, Any] | None = None
    gap_records: list[dict[str, Any]] = field(default_factory=list)
    done: threading.Event = field(default_factory=threading.Event)


def _make_gap_record(
    *,
    code: str,
    run_id: str,
    segment_id: str | None,
    worker_id: str | None,
    step_index: int | None,
    window_id: str | None,
    message: str,
    expected: str | None = None,
    actual: str | None = None,
    observed_count: int | None = None,
) -> dict[str, Any]:
    gap_key_parts = [
        str(code),
        str(segment_id or ""),
        str(worker_id or ""),
        str(step_index if step_index is not None else ""),
        str(window_id or ""),
    ]
    gap_id = "gap_" + hashlib.sha256("|".join(gap_key_parts).encode("utf-8")).hexdigest()[:16]
    rec: dict[str, Any] = {
        "schema_version": CLI_ARCHIVE_SCHEMA_VERSION,
        "gap_id": gap_id,
        "code": str(code),
        "run_id": str(run_id),
        "segment_id": segment_id,
        "worker_id": worker_id,
        "step_index": step_index,
        "window_id": window_id,
        "message": str(message),
        "expected": expected,
        "actual": actual,
        "detected_at": utc_now_iso(),
    }
    if observed_count is not None:
        rec["observed_count"] = int(observed_count)
    return rec


class WorkerCliExecRecorder:
    """Per-member isolated host recorder persisting `cli_rpc_exec` & windowed integrity markers.

    Concurrency & safety guarantees:
    - Scopes archive windows by `(run_id, segment_id, worker_id, writer_thread_id, step_index)`.
    - Persists an `open` marker durably BEFORE accepting the first RPC in a window; subsequent
      RPCs in the same open window hit an O(1) wait-free in-memory fast path.
    - Owns a single dedicated background writer thread (`check_same_thread=True` SQLite connection);
      active SQLite connections are NEVER shared across threads.
    - Micro-batches WAL writes (`PRAGMA synchronous=NORMAL`), deduplicating by `invocation_id`.
    - On step transition, pause/HOLD, and exit (`close_window` / `close`), stops accepting new RPCs
      for the closing window, releases locks needed by the writer thread while waiting for in-flight
      RPCs & queue drain under an explicit timeout, verifies SQLite commit & failure counts, and
      persists a `closed` (or `closed_incomplete`) marker.
    - All SQLite/OS write errors are caught, counted, logged as warnings, and NEVER propagate to
      RPC return values, publish, HOLD, or `--resume`.
    """

    def __init__(
        self,
        session_dir: Path | str,
        *,
        run_id: str,
        worker_id: str,
        segment_id: str | None = None,
        step_index: int | None = None,
        write_observer: Callable[[dict[str, Any]], None] | None = None,
        on_window_update: Callable[[dict[str, Any] | None, Sequence[dict[str, Any]]], None] | None = None,
        batch_max_size: int = _CLI_EXEC_BATCH_MAX_SIZE,
        batch_max_wait_s: float = _CLI_EXEC_BATCH_MAX_WAIT_S,
        drain_timeout_s: float = _CLI_EXEC_DEFAULT_DRAIN_TIMEOUT_S,
    ) -> None:
        self.session_dir = Path(session_dir)
        self.db_path = self.session_dir / SESSION_DB_FILENAME
        self.run_id = str(run_id)
        self.worker_id = str(worker_id)
        self.segment_id = str(segment_id or f"seg_{uuid.uuid4().hex[:12]}")
        self._step_index = int(step_index) if step_index is not None else None
        self._write_observer = write_observer
        self._on_window_update = on_window_update
        self._batch_max_size = max(1, int(batch_max_size))
        self._batch_max_wait_s = max(0.0, float(batch_max_wait_s))
        self._drain_timeout_s = max(0.01, float(drain_timeout_s))

        self._queue: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self._stats_lock = threading.Lock()
        self._in_flight_cond = threading.Condition(self._stats_lock)
        self._open_cond = threading.Condition(self._stats_lock)
        self._closed = False
        self._prior_count = 0
        self._enqueued_count = 0
        self._committed_count = 0
        self._dedup_skipped_count = 0
        self._write_failures = 0
        self._last_error: str | None = None
        self._init_done = threading.Event()
        self._writer_thread_id: int | None = None

        # Active archive window state (integer fast-path counters avoid per-RPC dict churn)
        self._window_seq = 1
        self._window_id = self._format_window_id(self._step_index, self._window_seq)
        self._window_state = "unopened"  # "unopened" | "opening" | "open" | "closing" | "closed"
        self._fast_open = False
        self._waiting_for_in_flight = False
        self._window_opened_at: str | None = None
        self._window_open_persisted = False
        self._window_open_failed = False
        self._window_start_rowid: dict[str, int] = {}
        self._window_accepted = 0
        self._cur_in_flight = 0
        self._cur_enqueued = 0
        self._in_flight_by_window: dict[str, int] = {}
        self._enqueued_by_window: dict[str, int] = {}
        self._committed_by_window: dict[str, int] = {}
        self._dedup_by_window: dict[str, int] = {}
        self._failures_by_window: dict[str, int] = {}
        self._cleanly_closed_windows: set[str] = set()
        self._window_step_by_id: dict[str, int | None] = {self._window_id: self._step_index}
        self._gaps: list[dict[str, Any]] = []

        self._thread = threading.Thread(
            target=self._writer_loop,
            name=f"pf-cli-rec-{self.worker_id}",
            daemon=True,
        )
        self._thread.start()

    def _format_window_id(self, step_index: int | None, seq: int) -> str:
        step_tag = f"s{step_index}" if step_index is not None else "snone"
        return f"win_{self.segment_id}_{self.worker_id}_{step_tag}_{seq}"

    def _notify_window_update(
        self,
        window_record: dict[str, Any] | None,
        gaps: Sequence[dict[str, Any]] = (),
    ) -> None:
        cb = self._on_window_update
        if cb is None:
            return
        try:
            cb(window_record, gaps)
        except Exception as exc:
            logger.warning("CLI archive state callback failed for worker %s: %s", self.worker_id, exc)

    def _record_local_gap(self, gap: dict[str, Any]) -> None:
        with self._stats_lock:
            if not any(g.get("gap_id") == gap.get("gap_id") for g in self._gaps):
                self._gaps.append(gap)

    def current_window_id(self) -> str:
        with self._stats_lock:
            return self._window_id

    def _ensure_window_open_locked_or_sync(self, *, count_as_accepted: bool) -> tuple[str | None, int | None, bool]:
        """Ensure the active window has a durably persisted `open` marker BEFORE accepting its first RPC.

        Releases `self._stats_lock` whenever waiting on the writer thread or another opener.
        """
        while True:
            open_payload: dict[str, Any] | None = None
            open_done: threading.Event | None = None
            open_result: dict[str, Any] | None = None

            with self._stats_lock:
                if self._closed or self._window_state in ("closing", "closed"):
                    return (self._window_id, self._step_index, False)
                if self._window_state == "open":
                    wid = self._window_id
                    step_idx = self._step_index
                    if count_as_accepted:
                        self._cur_in_flight += 1
                        self._window_accepted += 1
                    return (wid, step_idx, True)
                if self._window_state == "opening":
                    self._open_cond.wait(timeout=self._drain_timeout_s)
                    continue

                # Transition "unopened" -> "opening" as the sole opener for this window.
                self._window_state = "opening"
                opened_at = utc_now_iso()
                self._window_opened_at = opened_at
                wid = self._window_id
                step_idx = self._step_index
                seq = self._window_seq
                self._window_step_by_id[wid] = step_idx
                open_payload = {
                    "schema_version": CLI_ARCHIVE_SCHEMA_VERSION,
                    "window_id": wid,
                    "run_id": self.run_id,
                    "segment_id": self.segment_id,
                    "worker_id": self.worker_id,
                    "caller_thread_id": threading.get_ident(),
                    "writer_thread_id": self._writer_thread_id,
                    "step_index": step_idx,
                    "window_seq": seq,
                    "state": "open",
                    "clean_close": False,
                    "opened_at": opened_at,
                }
                open_done = threading.Event()
                open_result = {"ok": False, "error": None}

            # Strictly OUTSIDE `_stats_lock`: persist durable `open` marker to run-level state
            # AND to per-worker `session.sqlite3` via writer thread BEFORE accepting RPC #1!
            assert open_payload is not None and open_done is not None and open_result is not None
            self._notify_window_update(open_payload, ())
            self._queue.put(("open_window", (open_payload, open_result, open_done)))
            waited = open_done.wait(timeout=self._drain_timeout_s)
            open_ok = bool(waited and open_result.get("ok"))
            open_err = open_result.get("error") if not open_ok else None
            if not waited:
                open_err = "open_window_timeout"

            open_gap: dict[str, Any] | None = None
            with self._stats_lock:
                if not open_ok:
                    self._window_open_failed = True
                    self._failures_by_window[wid] = self._failures_by_window.get(wid, 0) + 1
                    if not waited:
                        self._write_failures += 1
                        self._last_error = str(open_err)
                    open_gap = _make_gap_record(
                        code="cli_exec_window_open_failed",
                        run_id=self.run_id,
                        segment_id=self.segment_id,
                        worker_id=self.worker_id,
                        step_index=step_idx,
                        window_id=wid,
                        message=(
                            f"worker {self.worker_id}: failed to persist open marker for window {wid} "
                            f"({open_err or 'unknown'}); continuing without blocking RPC."
                        ),
                        expected="open_persisted",
                        actual=str(open_err or "open_failed"),
                    )
                    if not any(g.get("gap_id") == open_gap["gap_id"] for g in self._gaps):
                        self._gaps.append(open_gap)
                else:
                    self._window_open_persisted = True

                if self._window_state == "opening":
                    self._window_state = "open"
                    self._fast_open = True
                self._open_cond.notify_all()

                # Check if closed concurrently during open wait.
                if self._closed or self._window_state != "open":
                    admitted = False
                else:
                    admitted = True
                    if count_as_accepted:
                        self._cur_in_flight += 1
                        self._window_accepted += 1
                bound_step = self._step_index

            if open_gap is not None:
                self._notify_window_update(None, (open_gap,))
            return (wid, bound_step, admitted)

    def open_window(self, *, eager: bool = True) -> bool:
        """Explicitly persist an `open` marker for the current window (optional; lazy open happens on RPC #1)."""
        if not eager:
            return True
        _wid, _step, ok = self._ensure_window_open_locked_or_sync(count_as_accepted=False)
        return ok

    def accept_invocation(self) -> tuple[str | None, int | None, bool]:
        """Atomically admit an RPC into the current window, persisting `open` before RPC #1."""
        if self._fast_open:
            with self._stats_lock:
                if self._fast_open:
                    self._cur_in_flight += 1
                    self._window_accepted += 1
                    return (self._window_id, self._step_index, True)
        return self._ensure_window_open_locked_or_sync(count_as_accepted=True)

    def complete_invocation(
        self,
        handle: CliExecInvocationHandle,
        raw_record: _RawCliExecEvent,
    ) -> None:
        """Finish an in-flight RPC invocation and enqueue it onto the async batch writer."""
        wid = handle.window_id
        # Ultra-fast steady-state path: active open window, accepted handle, not closing!
        if self._fast_open and handle.accepted and wid == self._window_id:
            fast_ok = False
            try:
                with self._stats_lock:
                    if self._fast_open and wid == self._window_id:
                        self._cur_in_flight -= 1
                        self._enqueued_count += 1
                        self._cur_enqueued += 1
                        fast_ok = True
                if fast_ok:
                    self._queue.put(("raw", raw_record))
                    return
            except Exception as exc:
                with self._stats_lock:
                    self._write_failures += 1
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    if wid:
                        self._failures_by_window[wid] = self._failures_by_window.get(wid, 0) + 1
                logger.warning(
                    "CLI execution recorder complete_invocation failed for worker %s: %s",
                    self.worker_id,
                    exc,
                )
                return

        late_gap: dict[str, Any] | None = None
        should_enqueue = True
        try:
            with self._stats_lock:
                if wid == self._window_id:
                    if self._cur_in_flight > 0:
                        self._cur_in_flight -= 1
                    if self._cur_in_flight == 0 and self._waiting_for_in_flight:
                        self._in_flight_cond.notify_all()
                elif wid and wid in self._in_flight_by_window:
                    rem = self._in_flight_by_window[wid] - 1
                    if rem <= 0:
                        self._in_flight_by_window.pop(wid, None)
                        if self._waiting_for_in_flight:
                            self._in_flight_cond.notify_all()
                    else:
                        self._in_flight_by_window[wid] = rem

                if not handle.accepted:
                    # RPC arrived while window was closing/closed; record gap & do not contaminate window.
                    should_enqueue = False
                    late_gap = _make_gap_record(
                        code="cli_exec_rpc_during_close",
                        run_id=self.run_id,
                        segment_id=self.segment_id,
                        worker_id=self.worker_id,
                        step_index=handle.step_index,
                        window_id=wid,
                        message=(
                            f"worker {self.worker_id}: RPC {handle.invocation_id} ({handle.family}/{handle.subcommand}) "
                            "arrived while archive window was closing/closed."
                        ),
                        expected="accepted_in_open_window",
                        actual="rejected_during_close",
                    )
                    if not any(g.get("gap_id") == late_gap["gap_id"] for g in self._gaps):
                        self._gaps.append(late_gap)
                elif wid and wid in self._cleanly_closed_windows:
                    late_gap = _make_gap_record(
                        code="cli_exec_late_after_close",
                        run_id=self.run_id,
                        segment_id=self.segment_id,
                        worker_id=self.worker_id,
                        step_index=handle.step_index,
                        window_id=wid,
                        message=(
                            f"worker {self.worker_id}: RPC {handle.invocation_id} finished after window {wid} "
                            "had already closed cleanly; attributing to originating step and marking gap."
                        ),
                        expected="finished_before_close",
                        actual="late_after_close",
                    )
                    if not any(g.get("gap_id") == late_gap["gap_id"] for g in self._gaps):
                        self._gaps.append(late_gap)

                if should_enqueue:
                    if self._closed:
                        self._write_failures += 1
                        self._last_error = "recorder_closed"
                        if wid:
                            self._failures_by_window[wid] = self._failures_by_window.get(wid, 0) + 1
                        should_enqueue = False
                        if late_gap is None:
                            late_gap = _make_gap_record(
                                code="cli_exec_late_after_close",
                                run_id=self.run_id,
                                segment_id=self.segment_id,
                                worker_id=self.worker_id,
                                step_index=handle.step_index,
                                window_id=wid,
                                message=(
                                    f"worker {self.worker_id}: RPC {handle.invocation_id} completed after "
                                    "recorder was already closed."
                                ),
                                expected="recorder_open",
                                actual="recorder_closed",
                            )
                            if not any(g.get("gap_id") == late_gap["gap_id"] for g in self._gaps):
                                self._gaps.append(late_gap)
                    else:
                        self._enqueued_count += 1
                        if wid == self._window_id:
                            self._cur_enqueued += 1
                        elif wid:
                            self._enqueued_by_window[wid] = self._enqueued_by_window.get(wid, 0) + 1

            if late_gap is not None:
                self._notify_window_update(None, (late_gap,))
                if not self._closed:
                    with suppress(Exception):
                        self._queue.put(("gap", late_gap))

            if should_enqueue:
                self._queue.put(("raw", raw_record))
        except Exception as exc:
            with self._stats_lock:
                self._write_failures += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                if wid:
                    self._failures_by_window[wid] = self._failures_by_window.get(wid, 0) + 1
            logger.warning(
                "CLI execution recorder complete_invocation failed for worker %s: %s",
                self.worker_id,
                exc,
            )

    def set_step_index(self, step_index: int | None, *, timeout: float | None = None) -> bool:
        """Transition to `step_index`, closing & draining the prior window if step changed."""
        norm = int(step_index) if step_index is not None else None
        with self._stats_lock:
            if self._closed:
                return False
            if self._step_index == norm and self._window_state != "closed":
                return True
        return self.close_window(
            reason="step_transition",
            timeout=timeout,
            next_step_index=norm,
            keep_closed=False,
        )

    def enqueue(self, record: dict[str, Any]) -> None:
        """Non-blocking enqueue for a materialized CLI RPC event dict (opens window if unopened; never raises)."""
        wid, _step, accepted = self._ensure_window_open_locked_or_sync(count_as_accepted=True)
        rec = dict(record)
        if wid and "window_id" not in rec:
            rec["window_id"] = wid
        if "segment_id" not in rec:
            rec["segment_id"] = self.segment_id
        self._enqueue_direct("event", (rec, wid), window_id=wid, accepted=accepted)

    def enqueue_raw(self, raw_record: _RawCliExecEvent) -> None:
        """Non-blocking wait-free hot-path enqueue deferring ISO formatting & JSON dict build to writer thread."""
        wid, _step, accepted = self._ensure_window_open_locked_or_sync(count_as_accepted=True)
        self._enqueue_direct("raw", raw_record, window_id=wid, accepted=accepted)

    def _enqueue_direct(
        self,
        kind: str,
        payload: Any,
        *,
        window_id: str | None,
        accepted: bool,
    ) -> None:
        try:
            with self._stats_lock:
                if window_id == self._window_id:
                    if self._cur_in_flight > 0:
                        self._cur_in_flight -= 1
                    if self._cur_in_flight == 0 and self._waiting_for_in_flight:
                        self._in_flight_cond.notify_all()
                elif window_id and window_id in self._in_flight_by_window:
                    rem = self._in_flight_by_window[window_id] - 1
                    if rem <= 0:
                        self._in_flight_by_window.pop(window_id, None)
                        if self._waiting_for_in_flight:
                            self._in_flight_cond.notify_all()
                    else:
                        self._in_flight_by_window[window_id] = rem
                if not accepted or self._closed:
                    self._write_failures += 1
                    self._last_error = "recorder_closed"
                    if window_id:
                        self._failures_by_window[window_id] = self._failures_by_window.get(window_id, 0) + 1
                    return
                self._enqueued_count += 1
                if window_id == self._window_id:
                    self._cur_enqueued += 1
                elif window_id:
                    self._enqueued_by_window[window_id] = self._enqueued_by_window.get(window_id, 0) + 1
            self._queue.put((kind, payload))
        except Exception as exc:
            with self._stats_lock:
                self._write_failures += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                if window_id:
                    self._failures_by_window[window_id] = self._failures_by_window.get(window_id, 0) + 1
            logger.warning(
                "CLI execution recorder enqueue failed for worker %s: %s",
                self.worker_id,
                exc,
            )

    def flush(self, *, timeout: float | None = None) -> bool:
        """Wait until all previously enqueued events are written and checkpointed (never raises)."""
        eff_timeout = max(0.05, float(self._drain_timeout_s if timeout is None else timeout))
        with self._stats_lock:
            if self._closed:
                return True
        done = threading.Event()
        try:
            self._queue.put(("flush", done))
            return done.wait(timeout=eff_timeout)
        except Exception as exc:
            logger.warning("CLI execution recorder flush failed for worker %s: %s", self.worker_id, exc)
            return False

    def close_window(
        self,
        *,
        reason: str = "window_close",
        timeout: float | None = None,
        next_step_index: Any = _UNSET_STEP,
        keep_closed: bool = False,
    ) -> bool:
        """Stop accepting RPCs for the active window, drain in-flight & queue, verify SQLite, persist `closed`.

        Releases all locks needed by RPC threads and the writer thread while waiting, and enforces
        an explicit drain timeout. Returns True iff the window closed cleanly with zero gaps.
        """
        eff_timeout = max(0.01, float(self._drain_timeout_s if timeout is None else timeout))
        deadline = time.monotonic() + eff_timeout

        with self._stats_lock:
            # Wait if another thread is currently finishing initial window open.
            while self._window_state == "opening":
                rem_open = deadline - time.monotonic()
                if rem_open <= 0.0:
                    break
                self._open_cond.wait(timeout=rem_open)

            if self._window_state == "closed":
                if not keep_closed and next_step_index is not _UNSET_STEP and not self._closed:
                    self._advance_to_fresh_window_locked(next_step_index)
                return True

            if self._window_state == "closing":
                # Another close_window is already running; wait briefly or return False.
                return False

            # Step 1: Stop accepting new RPCs for the active window.
            self._fast_open = False
            self._window_state = "closing"
            target_wid = self._window_id
            target_seq = self._window_seq
            target_step = self._step_index
            target_opened_at = self._window_opened_at

            # Step 2: Wait for in-flight RPCs belonging to target_wid (Condition.wait RELEASES `_stats_lock`!).
            in_flight_timed_out = False
            self._waiting_for_in_flight = True
            try:
                while (self._cur_in_flight + self._in_flight_by_window.get(target_wid, 0)) > 0:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        in_flight_timed_out = True
                        break
                    self._in_flight_cond.wait(timeout=rem)
            finally:
                self._waiting_for_in_flight = False

            in_flight_remaining = self._cur_in_flight + self._in_flight_by_window.get(target_wid, 0)
            if in_flight_remaining > 0:
                in_flight_timed_out = True
                # Move leftover active in-flight count into overflow dict so next window starts at 0.
                self._in_flight_by_window[target_wid] = in_flight_remaining
                self._cur_in_flight = 0
            # Snapshot active window's enqueued count into per-window map for writer thread verification.
            self._enqueued_by_window[target_wid] = self._enqueued_by_window.get(target_wid, 0) + self._cur_enqueued
            self._cur_enqueued = 0
            accepted_cnt = self._window_accepted

        # Step 3: Strictly OUTSIDE `_stats_lock`, wait for async queue drain & SQLite close marker!
        close_req = _WindowCloseRequest(
            window_id=target_wid,
            window_seq=target_seq,
            step_index=target_step,
            opened_at=target_opened_at,
            reason=str(reason),
            accepted_count=accepted_cnt,
            in_flight_at_close=in_flight_remaining,
            in_flight_timed_out=in_flight_timed_out,
        )
        self._queue.put(("close_window", close_req))
        rem_queue = max(0.0, deadline - time.monotonic())
        # Give the writer a minimal bounded slice if in-flight wait already consumed budget.
        wait_s = min(0.05, eff_timeout) if (in_flight_timed_out and rem_queue <= 0.0) else max(0.01, rem_queue)

        finished_in_time = close_req.done.wait(timeout=wait_s)

        timed_out_gap: dict[str, Any] | None = None
        fallback_win_rec: dict[str, Any] | None = None
        clean = False
        win_rec_to_publish: dict[str, Any] | None = None
        gaps_to_publish: list[dict[str, Any]] = []

        with self._stats_lock:
            if not finished_in_time and not close_req.committed:
                close_req.timed_out = True
                self._failures_by_window[target_wid] = self._failures_by_window.get(target_wid, 0) + 1
                self._write_failures += 1
                self._last_error = "drain_timeout"
                timed_out_gap = _make_gap_record(
                    code="cli_exec_drain_timeout",
                    run_id=self.run_id,
                    segment_id=self.segment_id,
                    worker_id=self.worker_id,
                    step_index=target_step,
                    window_id=target_wid,
                    message=(
                        f"worker {self.worker_id}: timed out after {eff_timeout:.3f}s draining archive "
                        f"window {target_wid} (in_flight={in_flight_remaining}, reason={reason}); "
                        "refusing to mark window clean."
                    ),
                    expected="drained_within_timeout",
                    actual=f"timeout_{eff_timeout:.3f}s",
                    observed_count=self._committed_by_window.get(target_wid, 0),
                )
                if not any(g.get("gap_id") == timed_out_gap["gap_id"] for g in self._gaps):
                    self._gaps.append(timed_out_gap)
                fallback_win_rec = {
                    "schema_version": CLI_ARCHIVE_SCHEMA_VERSION,
                    "window_id": target_wid,
                    "run_id": self.run_id,
                    "segment_id": self.segment_id,
                    "worker_id": self.worker_id,
                    "writer_thread_id": self._writer_thread_id,
                    "step_index": target_step,
                    "window_seq": target_seq,
                    "state": "closed_incomplete",
                    "clean_close": False,
                    "close_reason": str(reason),
                    "opened_at": target_opened_at,
                    "closed_at": utc_now_iso(),
                    "accepted_count": accepted_cnt,
                    "enqueued_count": self._enqueued_by_window.get(target_wid, 0),
                    "committed_count": self._committed_by_window.get(target_wid, 0),
                    "dedup_skipped_count": self._dedup_by_window.get(target_wid, 0),
                    "write_failures": self._failures_by_window.get(target_wid, 0),
                    "in_flight_at_close": in_flight_remaining,
                    "drain_timed_out": True,
                    "sqlite_verified": False,
                    "last_error": self._last_error,
                }
                win_rec_to_publish = fallback_win_rec
                gaps_to_publish = [timed_out_gap]
                clean = False
            else:
                clean = bool(close_req.clean_close)
                win_rec_to_publish = close_req.window_record
                gaps_to_publish = list(close_req.gap_records)
                for g in gaps_to_publish:
                    if not any(ex.get("gap_id") == g.get("gap_id") for ex in self._gaps):
                        self._gaps.append(g)

            if keep_closed or self._closed:
                self._window_state = "closed"
            elif next_step_index is not _UNSET_STEP:
                self._advance_to_fresh_window_locked(next_step_index)
            else:
                self._window_state = "closed"

        if win_rec_to_publish is not None or gaps_to_publish:
            self._notify_window_update(win_rec_to_publish, gaps_to_publish)
        return clean

    def _advance_to_fresh_window_locked(self, next_step_index: int | None) -> None:
        self._step_index = int(next_step_index) if next_step_index is not None else None
        self._window_seq += 1
        self._window_id = self._format_window_id(self._step_index, self._window_seq)
        self._window_state = "unopened"
        self._fast_open = False
        self._window_opened_at = None
        self._window_open_persisted = False
        self._window_open_failed = False
        self._window_start_rowid: dict[str, int] = {}
        self._window_accepted = 0
        self._cur_in_flight = 0
        self._cur_enqueued = 0
        self._window_step_by_id[self._window_id] = self._step_index

    def close(self, *, reason: str = "close", timeout: float | None = None) -> None:
        """Stop accepting RPCs, drain & close active window with explicit timeout, and stop writer thread."""
        eff_timeout = max(0.05, float(self._drain_timeout_s if timeout is None else timeout))
        with self._stats_lock:
            if self._closed:
                return
        self.close_window(reason=reason, timeout=eff_timeout, keep_closed=True)
        with self._stats_lock:
            self._fast_open = False
            self._closed = True
            self._window_state = "closed"
            self._open_cond.notify_all()
            self._in_flight_cond.notify_all()
        done = threading.Event()
        with suppress(Exception):
            self._queue.put(("shutdown", done))
        done.wait(timeout=min(eff_timeout, 1.0))
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=min(eff_timeout, 1.0))

    def stats_snapshot(self) -> dict[str, Any]:
        with self._stats_lock:
            expected_total = max(0, self._prior_count + self._enqueued_count - self._dedup_skipped_count)
            return {
                "worker_id": self.worker_id,
                "segment_id": self.segment_id,
                "window_id": self._window_id,
                "window_state": self._window_state,
                "prior_count": self._prior_count,
                "enqueued_count": self._enqueued_count,
                "committed_count": self._committed_count,
                "dedup_skipped_count": self._dedup_skipped_count,
                "expected_total_count": expected_total,
                "write_failures": self._write_failures,
                "last_error": self._last_error,
                "gaps_count": len(self._gaps),
                "gaps": [dict(g) for g in self._gaps],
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
            "archive_protocol": CLI_ARCHIVE_PROTOCOL_WINDOWED,
            "source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "phase": phase,
            "run_id": self.run_id,
            "segment_id": self.segment_id,
            "worker_id": self.worker_id,
            "window_id": snap["window_id"],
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

    def _handle_open_window(
        self,
        conn: sqlite3.Connection | None,
        seen_results: dict[str, str],
        open_payload: dict[str, Any],
        open_result: dict[str, Any],
        open_done: threading.Event,
    ) -> sqlite3.Connection | None:
        open_payload["writer_thread_id"] = threading.get_ident()
        if conn is None:
            conn, reloaded = self._open_writer_db()
            if reloaded:
                seen_results.update(reloaded)
        if conn is None:
            with self._stats_lock:
                open_result["ok"] = False
                open_result["error"] = self._last_error or "session_db_unavailable"
            open_done.set()
            return None
        try:
            step_val = open_payload.get("step_index")
            w_id = str(open_payload.get("window_id") or "")
            with conn:
                open_rowid = event(
                    conn,
                    CLI_EXEC_WINDOW_EVENT_KIND,
                    open_payload,
                    step_index=int(step_val) if isinstance(step_val, int) else None,
                )
            if w_id:
                self._window_start_rowid[w_id] = int(open_rowid)
            open_result["ok"] = True
        except Exception as exc:
            with self._stats_lock:
                self._write_failures += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
            open_result["ok"] = False
            open_result["error"] = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "CLI execution recorder failed to write open marker for worker %s: %s",
                self.worker_id,
                exc,
            )
            with suppress(sqlite3.Error):
                conn.close()
            conn = None
        finally:
            open_done.set()
        return conn

    def _handle_close_window(
        self,
        conn: sqlite3.Connection | None,
        seen_results: dict[str, str],
        close_req: _WindowCloseRequest,
    ) -> sqlite3.Connection | None:
        wid = close_req.window_id
        with self._stats_lock:
            caller_timed_out = close_req.timed_out
            win_committed = self._committed_by_window.get(wid, 0)
            win_dedup = self._dedup_by_window.get(wid, 0)
            win_failures = self._failures_by_window.get(wid, 0)
            win_enqueued = self._enqueued_by_window.get(wid, 0)
            open_failed = self._window_open_failed if wid == self._window_id else False
            last_err = self._last_error

        win_accepted = close_req.accepted_count
        in_flight_at_close = close_req.in_flight_at_close
        drain_timed_out = bool(caller_timed_out or close_req.in_flight_timed_out)

        # Clean empty window with no existing session.sqlite3: preserve lazy DB non-creation.
        is_clean_empty_no_db = (
            win_accepted == 0
            and win_enqueued == 0
            and win_committed == 0
            and win_failures == 0
            and in_flight_at_close == 0
            and not open_failed
            and not drain_timed_out
            and conn is None
            and not self.db_path.is_file()
        )
        if is_clean_empty_no_db:
            win_payload: dict[str, Any] = {
                "schema_version": CLI_ARCHIVE_SCHEMA_VERSION,
                "window_id": wid,
                "run_id": self.run_id,
                "segment_id": self.segment_id,
                "worker_id": self.worker_id,
                "writer_thread_id": threading.get_ident(),
                "step_index": close_req.step_index,
                "window_seq": close_req.window_seq,
                "state": "closed",
                "clean_close": True,
                "close_reason": close_req.reason,
                "opened_at": close_req.opened_at,
                "closed_at": utc_now_iso(),
                "accepted_count": 0,
                "enqueued_count": 0,
                "committed_count": 0,
                "dedup_skipped_count": 0,
                "write_failures": 0,
                "in_flight_at_close": 0,
                "drain_timed_out": False,
                "sqlite_verified": True,
                "empty_window": True,
                "last_error": None,
            }
            with self._stats_lock:
                if not close_req.timed_out:
                    close_req.committed = True
                    close_req.clean_close = True
                    close_req.window_record = win_payload
                    close_req.gap_records = []
                    self._cleanly_closed_windows.add(wid)
            close_req.done.set()
            return conn

        if conn is None and self.db_path.is_file():
            conn, reloaded = self._open_writer_db()
            if reloaded:
                seen_results.update(reloaded)

        # Verify SQLite persistence for committed rows in this window (PK-indexed scan!).
        sqlite_verified = True
        sqlite_window_rows = 0
        if win_committed > 0:
            if conn is None:
                sqlite_verified = False
            else:
                try:
                    start_rowid = self._window_start_rowid.get(wid)
                    if start_rowid is not None:
                        row = conn.execute(
                            "SELECT COUNT(*) FROM events WHERE id > ? AND kind = ?",
                            (start_rowid, CLI_EXEC_EVENT_KIND),
                        ).fetchone()
                    else:
                        row = conn.execute(
                            "SELECT COUNT(*) FROM events WHERE kind = ? AND detail LIKE ?",
                            (CLI_EXEC_EVENT_KIND, f'%"window_id":"{wid}"%'),
                        ).fetchone()
                    sqlite_window_rows = int(row[0]) if row is not None else 0
                    if sqlite_window_rows < win_committed:
                        sqlite_verified = False
                except sqlite3.Error as exc:
                    sqlite_verified = False
                    last_err = f"{type(exc).__name__}: {exc}"
        elif open_failed:
            sqlite_verified = False

        counts_match = (
            in_flight_at_close == 0
            and win_enqueued == win_accepted
            and (win_committed + win_dedup) == win_enqueued
            and sqlite_verified
        )
        clean_close = (
            not drain_timed_out
            and not open_failed
            and win_failures == 0
            and counts_match
        )

        gaps: list[dict[str, Any]] = []
        if drain_timed_out:
            gaps.append(
                _make_gap_record(
                    code="cli_exec_drain_timeout",
                    run_id=self.run_id,
                    segment_id=self.segment_id,
                    worker_id=self.worker_id,
                    step_index=close_req.step_index,
                    window_id=wid,
                    message=(
                        f"worker {self.worker_id}: archive window {wid} timed out during drain "
                        f"(in_flight={in_flight_at_close}, committed={win_committed}, accepted={win_accepted})."
                    ),
                    expected="drained_cleanly",
                    actual=f"in_flight={in_flight_at_close}",
                    observed_count=win_committed,
                )
            )
        if win_failures > 0:
            gaps.append(
                _make_gap_record(
                    code="cli_exec_recorder_write_failure",
                    run_id=self.run_id,
                    segment_id=self.segment_id,
                    worker_id=self.worker_id,
                    step_index=close_req.step_index,
                    window_id=wid,
                    message=(
                        f"worker {self.worker_id}: archive window {wid} recorded {win_failures} write failure(s) "
                        f"({last_err or 'unknown'})."
                    ),
                    expected="0",
                    actual=str(win_failures),
                    observed_count=win_committed,
                )
            )
        if not counts_match and not drain_timed_out and win_failures == 0:
            gaps.append(
                _make_gap_record(
                    code="cli_exec_consistency_contradiction",
                    run_id=self.run_id,
                    segment_id=self.segment_id,
                    worker_id=self.worker_id,
                    step_index=close_req.step_index,
                    window_id=wid,
                    message=(
                        f"worker {self.worker_id}: window {wid} close verification mismatch "
                        f"(accepted={win_accepted}, enqueued={win_enqueued}, committed={win_committed}, "
                        f"dedup={win_dedup}, sqlite_rows={sqlite_window_rows}, in_flight={in_flight_at_close})."
                    ),
                    expected=str(win_accepted),
                    actual=str(win_committed),
                    observed_count=sqlite_window_rows if win_committed > 0 else win_committed,
                )
            )

        win_payload = {
            "schema_version": CLI_ARCHIVE_SCHEMA_VERSION,
            "window_id": wid,
            "run_id": self.run_id,
            "segment_id": self.segment_id,
            "worker_id": self.worker_id,
            "writer_thread_id": threading.get_ident(),
            "step_index": close_req.step_index,
            "window_seq": close_req.window_seq,
            "state": "closed" if clean_close else "closed_incomplete",
            "clean_close": clean_close,
            "close_reason": close_req.reason,
            "opened_at": close_req.opened_at,
            "closed_at": utc_now_iso(),
            "accepted_count": win_accepted,
            "enqueued_count": win_enqueued,
            "committed_count": win_committed,
            "dedup_skipped_count": win_dedup,
            "write_failures": win_failures,
            "in_flight_at_close": in_flight_at_close,
            "drain_timed_out": drain_timed_out,
            "sqlite_verified": sqlite_verified,
            "empty_window": (win_accepted == 0 and win_enqueued == 0 and win_committed == 0),
            "last_error": last_err,
        }

        if conn is not None:
            try:
                snap = self.stats_snapshot()
                meta_payload: dict[str, Any] = {
                    "schema_version": CLI_MEASUREMENT_SCHEMA_VERSION,
                    "archive_protocol": CLI_ARCHIVE_PROTOCOL_WINDOWED,
                    "source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
                    "phase": close_req.reason,
                    "run_id": self.run_id,
                    "segment_id": self.segment_id,
                    "worker_id": self.worker_id,
                    "window_id": wid,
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
                with conn:
                    event(conn, CLI_EXEC_WINDOW_EVENT_KIND, win_payload, step_index=close_req.step_index)
                    event(conn, CLI_EXEC_META_EVENT_KIND, meta_payload, step_index=close_req.step_index)
                    for g in gaps:
                        event(conn, CLI_EXEC_GAP_EVENT_KIND, g, step_index=close_req.step_index)
            except Exception as exc:
                with self._stats_lock:
                    self._write_failures += 1
                    self._failures_by_window[wid] = self._failures_by_window.get(wid, 0) + 1
                    self._last_error = f"{type(exc).__name__}: {exc}"
                clean_close = False
                win_payload["state"] = "closed_incomplete"
                win_payload["clean_close"] = False
                win_payload["write_failures"] = int(win_payload["write_failures"]) + 1
                win_payload["last_error"] = f"{type(exc).__name__}: {exc}"
                gaps.append(
                    _make_gap_record(
                        code="cli_exec_recorder_write_failure",
                        run_id=self.run_id,
                        segment_id=self.segment_id,
                        worker_id=self.worker_id,
                        step_index=close_req.step_index,
                        window_id=wid,
                        message=(
                            f"worker {self.worker_id}: failed to persist close marker for window {wid}: {exc}"
                        ),
                        expected="close_marker_persisted",
                        actual=type(exc).__name__,
                        observed_count=win_committed,
                    )
                )
                with suppress(sqlite3.Error):
                    conn.close()
                conn = None

        with self._stats_lock:
            if close_req.timed_out:
                # Caller already timed out waiting; never retrospectively claim a clean close!
                clean_close = False
                win_payload["state"] = "closed_incomplete"
                win_payload["clean_close"] = False
                win_payload["drain_timed_out"] = True
            else:
                close_req.committed = True
                close_req.clean_close = clean_close
                close_req.window_record = win_payload
                close_req.gap_records = gaps
                if clean_close:
                    self._cleanly_closed_windows.add(wid)
        close_req.done.set()
        return conn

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
                for item_kind, item_payload in batch:
                    if item_kind == "raw" and len(item_payload) > 13:
                        w_id = item_payload[13]
                    elif item_kind == "event" and isinstance(item_payload, tuple) and len(item_payload) == 2:
                        w_id = item_payload[1]
                    elif isinstance(item_payload, dict):
                        w_id = item_payload.get("window_id")
                    else:
                        w_id = None
                    if w_id:
                        self._failures_by_window[w_id] = self._failures_by_window.get(w_id, 0) + 1
                if not self._last_error:
                    self._last_error = "session_db_unavailable"
            return None

        rows_to_insert: list[tuple[str, str, int | None]] = []
        pending_seen: list[tuple[str, str, str | None]] = []
        dedup_skipped = 0
        dedup_by_window: dict[str, int] = {}
        for item_kind, item_payload in batch:
            if item_kind == "raw":
                rec = _materialize_raw_cli_exec(item_payload)
                enq_wid = item_payload[13] if len(item_payload) > 13 else None
            elif isinstance(item_payload, tuple) and len(item_payload) == 2:
                rec, enq_wid = item_payload
            else:
                rec = item_payload
                enq_wid = str(rec.get("window_id")) if isinstance(rec, dict) and rec.get("window_id") else None
            inv_id = str(rec.get("invocation_id") or "").strip()
            res_val = str(rec.get("result") or "").strip()
            rec_wid = str(enq_wid or rec.get("window_id") or "") or None
            if inv_id and inv_id in seen_results and seen_results[inv_id] in _TERMINAL_CLI_EXEC_RESULTS:
                dedup_skipped += 1
                if rec_wid:
                    dedup_by_window[rec_wid] = dedup_by_window.get(rec_wid, 0) + 1
                continue
            if self._write_observer is not None:
                try:
                    self._write_observer(rec)
                except Exception as exc:
                    with self._stats_lock:
                        self._write_failures += 1
                        self._last_error = f"{type(exc).__name__}: {exc}"
                        if rec_wid:
                            self._failures_by_window[rec_wid] = self._failures_by_window.get(rec_wid, 0) + 1
                    logger.warning(
                        "CLI execution recorder write observer failed for worker %s: %s",
                        self.worker_id,
                        exc,
                    )
                    continue
            raw_step = rec.get("step_index")
            step_val = int(raw_step) if isinstance(raw_step, int) and not isinstance(raw_step, bool) else None
            rows_to_insert.append((CLI_EXEC_EVENT_KIND, encode(rec), step_val))
            pending_seen.append((inv_id, res_val, rec_wid))

        if dedup_skipped:
            with self._stats_lock:
                self._dedup_skipped_count += dedup_skipped
                for w_id, cnt in dedup_by_window.items():
                    self._dedup_by_window[w_id] = self._dedup_by_window.get(w_id, 0) + cnt

        if not rows_to_insert:
            return conn

        try:
            with conn:
                conn.executemany(
                    "INSERT INTO events(kind, detail, step_index) VALUES(?, ?, ?)",
                    rows_to_insert,
                )
            committed_by_win: dict[str, int] = {}
            for inv_id, res_val, rec_wid in pending_seen:
                if inv_id:
                    seen_results[inv_id] = res_val
                if rec_wid:
                    committed_by_win[rec_wid] = committed_by_win.get(rec_wid, 0) + 1
            with self._stats_lock:
                self._committed_count += len(rows_to_insert)
                for w_id, cnt in committed_by_win.items():
                    self._committed_by_window[w_id] = self._committed_by_window.get(w_id, 0) + cnt
        except Exception as exc:
            with self._stats_lock:
                self._write_failures += len(rows_to_insert)
                self._last_error = f"{type(exc).__name__}: {exc}"
                for _inv, _res, rec_wid in pending_seen:
                    if rec_wid:
                        self._failures_by_window[rec_wid] = self._failures_by_window.get(rec_wid, 0) + 1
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
        self._writer_thread_id = threading.get_ident()
        self._init_done.set()

        pending: list[tuple[str, Any]] = []
        batch_deadline: float | None = None
        try:
            while True:
                control_ops: list[tuple[str, Any]] = []

                if not pending:
                    kind, payload = self._queue.get()
                    if kind in ("raw", "event"):
                        pending.append((kind, payload))
                        batch_deadline = time.monotonic() + self._batch_max_wait_s
                    else:
                        control_ops.append((kind, payload))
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
                            else:
                                control_ops.append((kind, payload))

                # Drain immediately available queue items; stop draining into `pending`
                # as soon as a control op is encountered so strict FIFO ordering is preserved!
                while not control_ops:
                    try:
                        nk, np = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if nk in ("raw", "event"):
                        if not pending:
                            batch_deadline = time.monotonic() + self._batch_max_wait_s
                        pending.append((nk, np))
                    else:
                        control_ops.append((nk, np))

                should_commit = bool(pending) and (
                    bool(control_ops)
                    or len(pending) >= self._batch_max_size
                    or (batch_deadline is not None and time.monotonic() >= batch_deadline)
                )
                if should_commit:
                    conn = self._commit_batch(conn, seen_results, pending)
                    pending.clear()
                    batch_deadline = None

                for op_kind, op_payload in control_ops:
                    if op_kind == "open_window":
                        open_payload, open_result, open_done = op_payload
                        conn = self._handle_open_window(conn, seen_results, open_payload, open_result, open_done)
                    elif op_kind == "close_window":
                        conn = self._handle_close_window(conn, seen_results, op_payload)
                    elif op_kind == "gap":
                        if conn is None and self.db_path.is_file():
                            conn, reloaded = self._open_writer_db()
                            if reloaded:
                                seen_results.update(reloaded)
                        if conn is not None:
                            try:
                                step_val = op_payload.get("step_index")
                                with conn:
                                    event(
                                        conn,
                                        CLI_EXEC_GAP_EVENT_KIND,
                                        op_payload,
                                        step_index=int(step_val) if isinstance(step_val, int) else None,
                                    )
                            except Exception:
                                pass
                    elif op_kind == "flush":
                        if conn is None and self.db_path.is_file():
                            conn, reloaded = self._open_writer_db()
                            if reloaded:
                                seen_results.update(reloaded)
                        if conn is not None:
                            self._write_meta(conn, "flush")
                        op_payload.set()
                    elif op_kind == "shutdown":
                        if conn is not None:
                            with suppress(sqlite3.Error):
                                conn.close()
                            conn = None
                        op_payload.set()
                        return
        finally:
            if conn is not None:
                with suppress(sqlite3.Error):
                    conn.close()


class CliExecRecorderHub:
    """Host coordinator for per-member isolated CLI RPC execution recorders, windows & gap reconciliation."""

    def __init__(
        self,
        *,
        run_dir: Path | str,
        run_id: str,
        worker_ids: Sequence[str] = (),
        step_index: int | None = None,
        segment_id: str | None = None,
        write_observer: Callable[[dict[str, Any]], None] | None = None,
        batch_max_size: int = _CLI_EXEC_BATCH_MAX_SIZE,
        batch_max_wait_s: float = _CLI_EXEC_BATCH_MAX_WAIT_S,
        drain_timeout_s: float = _CLI_EXEC_DEFAULT_DRAIN_TIMEOUT_S,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = str(run_id)
        self._boot_id = uuid.uuid4().hex[:12]
        self.segment_id = str(segment_id or f"seg_{self._boot_id}")
        self._inv_prefix = f"inv_{self._boot_id}_"
        self._inv_counter = itertools.count(1)
        self._step_index = int(step_index) if step_index is not None else None
        self._write_observer = write_observer
        self._batch_max_size = max(1, int(batch_max_size))
        self._batch_max_wait_s = max(0.0, float(batch_max_wait_s))
        self._drain_timeout_s = max(0.01, float(drain_timeout_s))
        self._lock = threading.RLock()
        self._state_io_lock = threading.Lock()
        self._workers: dict[str, WorkerCliExecRecorder] = {}
        self._call_ctx = CliExecCallContextRegistry()
        self._unattributed_worker_records = 0
        self._hub_write_failures = 0
        self._resume_warnings: list[IntegrityWarning] = []
        self._archive_state: dict[str, Any] = self._init_archive_state(worker_ids)

        for wid in worker_ids:
            self.register_worker(str(wid))

        self._reconcile_prior_archive_state(worker_ids)

    def _init_archive_state(self, worker_ids: Sequence[str]) -> dict[str, Any]:
        existing = load_cli_archive_state(self.run_dir)
        windows = dict(existing.get("windows")) if isinstance(existing.get("windows"), dict) else {}
        gaps = [dict(g) for g in existing.get("gaps", ()) if isinstance(g, dict)]
        segments = [str(s) for s in existing.get("segments", ()) if isinstance(s, str) and s]
        if self.segment_id not in segments:
            segments.append(self.segment_id)
        prior_unattr = int(existing.get("unattributed_worker_records") or 0)
        prior_legacy = bool(existing.get("legacy_pre_7_6", False))
        expected_wids = sorted(
            set(str(w) for w in existing.get("worker_ids", ()) if w)
            | {str(w).strip() for w in worker_ids if str(w).strip()}
        )
        return {
            "schema_version": CLI_ARCHIVE_SCHEMA_VERSION,
            "archive_protocol": CLI_ARCHIVE_PROTOCOL_WINDOWED,
            "run_id": self.run_id,
            "worker_ids": expected_wids,
            "segments": segments,
            "legacy_pre_7_6": prior_legacy,
            "unattributed_worker_records": prior_unattr,
            "windows": windows,
            "gaps": gaps,
            "updated_at": utc_now_iso(),
        }

    def _persist_archive_state(self) -> bool:
        with self._state_io_lock:
            with self._lock:
                self._archive_state["updated_at"] = utc_now_iso()
                self._archive_state["worker_ids"] = sorted(
                    set(self._archive_state.get("worker_ids") or ()) | set(self._workers.keys())
                )
                snapshot = json.loads(json.dumps(self._archive_state))
            ok = _atomic_save_cli_archive_state(self.run_dir, snapshot)
            if not ok:
                with self._lock:
                    self._hub_write_failures += 1
            return ok

    def _append_gaps_locked(self, gaps: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        added: list[dict[str, Any]] = []
        existing_ids = {str(g.get("gap_id") or "") for g in self._archive_state.get("gaps") or ()}
        for raw in gaps:
            g = dict(raw)
            gid = str(g.get("gap_id") or "")
            if gid and gid in existing_ids:
                continue
            if gid:
                existing_ids.add(gid)
            self._archive_state.setdefault("gaps", []).append(g)
            added.append(g)
        return added

    def _on_worker_window_update(
        self,
        window_record: dict[str, Any] | None,
        gaps: Sequence[dict[str, Any]] = (),
    ) -> None:
        changed = False
        with self._lock:
            if isinstance(window_record, dict) and window_record.get("window_id"):
                wid = str(window_record["window_id"])
                prev = self._archive_state["windows"].get(wid)
                merged = dict(prev) if isinstance(prev, dict) else {}
                merged.update(window_record)
                self._archive_state["windows"][wid] = merged
                changed = True
            if gaps and self._append_gaps_locked(gaps):
                changed = True
        if changed:
            self._persist_archive_state()

    def _reconcile_prior_archive_state(self, worker_ids: Sequence[str]) -> None:
        """Audit prior windows/DBs on startup/`--resume` and persistently record any gaps (never blocks!)."""
        new_gaps: list[dict[str, Any]] = []
        gaps_by_worker_db: dict[str, list[dict[str, Any]]] = {}
        found_legacy_pre_7_6 = False

        # Collect all worker dirs (registered + on-disk).
        all_wids: set[str] = {str(w).strip() for w in worker_ids if str(w).strip()}
        workers_root = self.run_dir / WORKERS_DIRNAME
        if workers_root.is_dir():
            with suppress(OSError):
                for child in workers_root.iterdir():
                    if child.is_dir() and (child / SESSION_DB_FILENAME).is_file():
                        all_wids.add(child.name)

        # 1. Inspect existing per-worker `session.sqlite3` files for prior windows, gaps, metas, and RPCs.
        db_windows_by_id: dict[str, dict[str, Any]] = {}
        db_observed_by_window: dict[str, set[str]] = {}
        db_observed_total_by_worker: dict[str, int] = {}

        for wid in sorted(all_wids):
            db_path = workers_root / wid / SESSION_DB_FILENAME
            if not db_path.is_file():
                continue
            conn: sqlite3.Connection | None = None
            try:
                conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True, timeout=5.0)
                has_events = (
                    conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone()
                    is not None
                )
                if not has_events:
                    continue

                # Prior gaps already persisted in SQLite -> merge into archive_state (NEVER drop!).
                for (raw_d,) in conn.execute(
                    "SELECT detail FROM events WHERE kind = ? ORDER BY id ASC",
                    (CLI_EXEC_GAP_EVENT_KIND,),
                ).fetchall():
                    if not isinstance(raw_d, str):
                        continue
                    with suppress(ValueError):
                        gd = json.loads(raw_d)
                        if isinstance(gd, dict) and gd.get("code"):
                            new_gaps.append(gd)

                # Prior windows in SQLite.
                worker_win_ids: set[str] = set()
                for (raw_d,) in conn.execute(
                    "SELECT detail FROM events WHERE kind = ? ORDER BY id ASC",
                    (CLI_EXEC_WINDOW_EVENT_KIND,),
                ).fetchall():
                    if not isinstance(raw_d, str):
                        continue
                    with suppress(ValueError):
                        wd = json.loads(raw_d)
                        if isinstance(wd, dict) and wd.get("window_id"):
                            w_id = str(wd["window_id"])
                            worker_win_ids.add(w_id)
                            prev = db_windows_by_id.get(w_id)
                            merged = dict(prev) if isinstance(prev, dict) else {}
                            merged.update(wd)
                            db_windows_by_id[w_id] = merged

                # Prior RPC rows in SQLite (dedup by invocation_id).
                seen_invs: set[str] = set()
                unwindowed_rpc_count = 0
                for (raw_d,) in conn.execute(
                    "SELECT detail FROM events WHERE kind = ? ORDER BY id ASC",
                    (CLI_EXEC_EVENT_KIND,),
                ).fetchall():
                    if not isinstance(raw_d, str):
                        continue
                    with suppress(ValueError):
                        ed = json.loads(raw_d)
                        if not isinstance(ed, dict):
                            continue
                        inv_id = str(ed.get("invocation_id") or "").strip()
                        if inv_id:
                            if inv_id in seen_invs:
                                continue
                            seen_invs.add(inv_id)
                        row_wid = ed.get("window_id")
                        if isinstance(row_wid, str) and row_wid:
                            db_observed_by_window.setdefault(row_wid, set()).add(inv_id or f"_row_{len(seen_invs)}")
                        else:
                            unwindowed_rpc_count += 1
                db_observed_total_by_worker[wid] = len(seen_invs)

                # Prior `cli_exec_meta` rows (for legacy pre-7.6 detection & write failure check).
                has_legacy_meta = False
                max_meta_wf = 0
                max_meta_exp: int | None = None
                meta_err: str | None = None
                for (raw_d,) in conn.execute(
                    "SELECT detail FROM events WHERE kind = ? ORDER BY id ASC",
                    (CLI_EXEC_META_EVENT_KIND,),
                ).fetchall():
                    if not isinstance(raw_d, str):
                        continue
                    with suppress(ValueError):
                        md = json.loads(raw_d)
                        if not isinstance(md, dict):
                            continue
                        if (
                            md.get("source") == CLI_MEASUREMENT_SOURCE_HOST_RPC
                            and md.get("archive_protocol") != CLI_ARCHIVE_PROTOCOL_WINDOWED
                        ):
                            has_legacy_meta = True
                        wf = md.get("write_failures")
                        if isinstance(wf, int) and not isinstance(wf, bool):
                            max_meta_wf = max(max_meta_wf, wf)
                        exp = md.get("expected_total_count")
                        if isinstance(exp, int) and not isinstance(exp, bool):
                            max_meta_exp = max(max_meta_exp or 0, exp)
                        if isinstance(md.get("last_error"), str) and md["last_error"]:
                            meta_err = md["last_error"]

                if (has_legacy_meta or unwindowed_rpc_count > 0) and not worker_win_ids:
                    found_legacy_pre_7_6 = True

                if max_meta_wf > 0:
                    g = _make_gap_record(
                        code="cli_exec_recorder_write_failure",
                        run_id=self.run_id,
                        segment_id="prior",
                        worker_id=wid,
                        step_index=None,
                        window_id=None,
                        message=(
                            f"worker {wid}: prior segment recorded {max_meta_wf} CLI archive write failure(s) "
                            f"({meta_err or 'unknown'})."
                        ),
                        expected="0",
                        actual=str(max_meta_wf),
                        observed_count=len(seen_invs),
                    )
                    new_gaps.append(g)
                    gaps_by_worker_db.setdefault(wid, []).append(g)

                if max_meta_exp is not None and len(seen_invs) < max_meta_exp:
                    g = _make_gap_record(
                        code="cli_exec_missing_records",
                        run_id=self.run_id,
                        segment_id="prior",
                        worker_id=wid,
                        step_index=None,
                        window_id=None,
                        message=(
                            f"worker {wid}: prior metadata expected {max_meta_exp} CLI RPC record(s) "
                            f"but SQLite contains {len(seen_invs)}."
                        ),
                        expected=str(max_meta_exp),
                        actual=str(len(seen_invs)),
                        observed_count=len(seen_invs),
                    )
                    new_gaps.append(g)
                    gaps_by_worker_db.setdefault(wid, []).append(g)
            except sqlite3.Error as exc:
                logger.warning("CLI archive resume scan failed for %s: %s", db_path, exc)
            finally:
                if conn is not None:
                    with suppress(sqlite3.Error):
                        conn.close()

        # 2. Merge SQLite windows into `self._archive_state["windows"]` and audit every prior window.
        with self._lock:
            for w_id, wd in db_windows_by_id.items():
                prev = self._archive_state["windows"].get(w_id)
                merged = dict(prev) if isinstance(prev, dict) else {}
                # Prefer closed/closed_incomplete over open if both exist across sources.
                if merged.get("state") in ("closed", "closed_incomplete") and wd.get("state") == "open":
                    for k, v in wd.items():
                        merged.setdefault(k, v)
                else:
                    merged.update(wd)
                self._archive_state["windows"][w_id] = merged

            if found_legacy_pre_7_6:
                self._archive_state["legacy_pre_7_6"] = True

            all_prior_windows = list(self._archive_state["windows"].values())

        for w in all_prior_windows:
            if not isinstance(w, dict):
                continue
            if w.get("segment_id") == self.segment_id:
                continue
            w_id = str(w.get("window_id") or "")
            w_worker = str(w.get("worker_id") or "") or None
            w_seg = str(w.get("segment_id") or "") or None
            raw_step = w.get("step_index")
            w_step = int(raw_step) if isinstance(raw_step, int) and not isinstance(raw_step, bool) else None
            w_state = str(w.get("state") or "")
            w_obs = len(db_observed_by_window.get(w_id, ()))

            if w_state == "open":
                g = _make_gap_record(
                    code="cli_exec_unclosed_window",
                    run_id=self.run_id,
                    segment_id=w_seg,
                    worker_id=w_worker,
                    step_index=w_step,
                    window_id=w_id,
                    message=(
                        f"worker {w_worker or 'unknown'}: archive window {w_id} (segment={w_seg}, step={w_step}) "
                        f"was opened and never closed cleanly (observed={w_obs}); marking archive incomplete."
                    ),
                    expected="closed",
                    actual="open",
                    observed_count=w_obs,
                )
                new_gaps.append(g)
                if w_worker:
                    gaps_by_worker_db.setdefault(w_worker, []).append(g)
            elif w_state == "closed_incomplete" or not bool(w.get("clean_close", False)):
                code = "cli_exec_drain_timeout" if bool(w.get("drain_timed_out")) else (
                    "cli_exec_recorder_write_failure"
                    if int(w.get("write_failures") or 0) > 0
                    else "cli_exec_incomplete_window"
                )
                g = _make_gap_record(
                    code=code,
                    run_id=self.run_id,
                    segment_id=w_seg,
                    worker_id=w_worker,
                    step_index=w_step,
                    window_id=w_id,
                    message=(
                        f"worker {w_worker or 'unknown'}: prior archive window {w_id} closed incompletely "
                        f"(write_failures={w.get('write_failures')}, drain_timed_out={w.get('drain_timed_out')}, "
                        f"in_flight={w.get('in_flight_at_close')})."
                    ),
                    expected="clean_close",
                    actual=w_state or "incomplete",
                    observed_count=w_obs,
                )
                new_gaps.append(g)
                if w_worker:
                    gaps_by_worker_db.setdefault(w_worker, []).append(g)
            else:
                # Window claims clean close: verify committed count against actual SQLite rows!
                claimed_committed = int(w.get("committed_count") or 0)
                if claimed_committed > 0 and w_obs < claimed_committed:
                    g = _make_gap_record(
                        code="cli_exec_consistency_contradiction",
                        run_id=self.run_id,
                        segment_id=w_seg,
                        worker_id=w_worker,
                        step_index=w_step,
                        window_id=w_id,
                        message=(
                            f"worker {w_worker or 'unknown'}: closed window {w_id} claims {claimed_committed} "
                            f"committed RPC(s) but SQLite contains only {w_obs}."
                        ),
                        expected=str(claimed_committed),
                        actual=str(w_obs),
                        observed_count=w_obs,
                    )
                    new_gaps.append(g)
                    if w_worker:
                        gaps_by_worker_db.setdefault(w_worker, []).append(g)
                elif claimed_committed >= 0 and w_obs > claimed_committed:
                    g = _make_gap_record(
                        code="cli_exec_late_after_close",
                        run_id=self.run_id,
                        segment_id=w_seg,
                        worker_id=w_worker,
                        step_index=w_step,
                        window_id=w_id,
                        message=(
                            f"worker {w_worker or 'unknown'}: closed window {w_id} claims {claimed_committed} "
                            f"committed RPC(s) but SQLite contains {w_obs} (late post-close write)."
                        ),
                        expected=str(claimed_committed),
                        actual=str(w_obs),
                        observed_count=w_obs,
                    )
                    new_gaps.append(g)
                    if w_worker:
                        gaps_by_worker_db.setdefault(w_worker, []).append(g)

        # 3. Check for any RPC rows tagged with a window_id missing from window records.
        known_win_ids = {str(w.get("window_id") or "") for w in all_prior_windows if isinstance(w, dict)}
        for row_wid, inv_ids in db_observed_by_window.items():
            if row_wid not in known_win_ids:
                g = _make_gap_record(
                    code="cli_exec_consistency_contradiction",
                    run_id=self.run_id,
                    segment_id="unknown",
                    worker_id=None,
                    step_index=None,
                    window_id=row_wid,
                    message=(
                        f"Found {len(inv_ids)} CLI RPC row(s) referencing unknown/unclosed window_id={row_wid}."
                    ),
                    expected="closed_window_record",
                    actual="missing_window_record",
                    observed_count=len(inv_ids),
                )
                new_gaps.append(g)

        # Persist newly discovered gaps into `cli_archive_state.json` AND existing worker DBs.
        added_gaps: list[dict[str, Any]] = []
        with self._lock:
            added_gaps = self._append_gaps_locked(new_gaps)
            all_gaps = list(self._archive_state.get("gaps") or ())
            has_legacy_flag = bool(self._archive_state.get("legacy_pre_7_6", False))
            should_persist = bool(added_gaps or db_windows_by_id or found_legacy_pre_7_6)

        if should_persist:
            self._persist_archive_state()

        # Persist new gaps into affected existing worker `session.sqlite3` files (never create new DBs!).
        for wid, w_gaps in gaps_by_worker_db.items():
            db_path = workers_root / wid / SESSION_DB_FILENAME
            if not db_path.is_file():
                continue
            try:
                conn = sqlite3.connect(db_path, timeout=5.0)
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA busy_timeout=5000")
                    init_session_db_schema(conn)
                    existing_gids: set[str] = set()
                    for (raw_d,) in conn.execute(
                        "SELECT detail FROM events WHERE kind = ?",
                        (CLI_EXEC_GAP_EVENT_KIND,),
                    ).fetchall():
                        with suppress(ValueError):
                            parsed = json.loads(raw_d)
                            if isinstance(parsed, dict) and parsed.get("gap_id"):
                                existing_gids.add(str(parsed["gap_id"]))
                    to_insert = [g for g in w_gaps if str(g.get("gap_id") or "") not in existing_gids]
                    if to_insert:
                        with conn:
                            for g in to_insert:
                                s_val = g.get("step_index")
                                event(
                                    conn,
                                    CLI_EXEC_GAP_EVENT_KIND,
                                    g,
                                    step_index=int(s_val) if isinstance(s_val, int) else None,
                                )
                finally:
                    conn.close()
            except sqlite3.Error as exc:
                logger.warning("Failed to persist CLI archive gap into %s: %s", db_path, exc)

        # Build IntegrityWarning list for operator visibility (warn-only, NEVER hard-blocks!).
        warns: list[IntegrityWarning] = []
        seen_warn_keys: set[tuple[str, str]] = set()
        for g in all_gaps:
            code = str(g.get("code") or "cli_exec_archive_gap")
            msg = str(g.get("message") or f"CLI archive integrity gap detected ({code}).")
            k = (code, msg)
            if k in seen_warn_keys:
                continue
            seen_warn_keys.add(k)
            w_obj = IntegrityWarning(
                code=code,
                message=msg,
                expected=g.get("expected"),
                actual=g.get("actual"),
            )
            warns.append(w_obj)
            logger.warning("[%s] %s", w_obj.code, w_obj.message)
        if has_legacy_flag:
            lw = IntegrityWarning(
                code="cli_exec_legacy_pre_7_6_unwindowed",
                message=(
                    "Run contains pre-TB4-R3-7.6 host RPC archive records without open/close window markers; "
                    "observed counts are preserved while trusted totals remain null (integrity=unknown)."
                ),
                expected=CLI_ARCHIVE_PROTOCOL_WINDOWED,
                actual=CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED,
            )
            warns.append(lw)
            logger.warning("[%s] %s", lw.code, lw.message)
        with self._lock:
            self._resume_warnings = warns

    def resume_warnings(self) -> list[IntegrityWarning]:
        """Return warn-only IntegrityWarnings detected during resume reconciliation (never hard-blocks)."""
        with self._lock:
            return list(self._resume_warnings)

    def integrity_warnings(self) -> list[IntegrityWarning]:
        """Return all IntegrityWarnings accumulated across prior & current segments."""
        with self._lock:
            gaps = list(self._archive_state.get("gaps") or ())
            has_legacy = bool(self._archive_state.get("legacy_pre_7_6", False))
            unattr = int(self._archive_state.get("unattributed_worker_records") or 0) + self._unattributed_worker_records
        out: list[IntegrityWarning] = []
        seen: set[tuple[str, str]] = set()
        for g in gaps:
            code = str(g.get("code") or "cli_exec_archive_gap")
            msg = str(g.get("message") or f"CLI archive integrity gap detected ({code}).")
            if (code, msg) not in seen:
                seen.add((code, msg))
                out.append(
                    IntegrityWarning(
                        code=code,
                        message=msg,
                        expected=g.get("expected"),
                        actual=g.get("actual"),
                    )
                )
        if unattr > 0 and not any(w.code == "cli_exec_unattributed_worker_records" for w in out):
            out.append(
                IntegrityWarning(
                    code="cli_exec_unattributed_worker_records",
                    message=(
                        f"host CLI execution recorder observed {unattr} RPC(s) with unregistered worker_id; "
                        "leaving uncovered CLI totals null."
                    ),
                    expected="0",
                    actual=str(unattr),
                )
            )
        if has_legacy and not any(w.code == "cli_exec_legacy_pre_7_6_unwindowed" for w in out):
            out.append(
                IntegrityWarning(
                    code="cli_exec_legacy_pre_7_6_unwindowed",
                    message=(
                        "Run contains pre-TB4-R3-7.6 host RPC archive records without open/close window markers; "
                        "observed counts are preserved while trusted totals remain null (integrity=unknown)."
                    ),
                    expected=CLI_ARCHIVE_PROTOCOL_WINDOWED,
                    actual=CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED,
                )
            )
        return out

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
                segment_id=self.segment_id,
                step_index=self._step_index,
                write_observer=self._write_observer,
                on_window_update=self._on_worker_window_update,
                batch_max_size=self._batch_max_size,
                batch_max_wait_s=self._batch_max_wait_s,
                drain_timeout_s=self._drain_timeout_s,
            )
            self._workers[wid] = rec
            if wid not in self._archive_state["worker_ids"]:
                self._archive_state["worker_ids"].append(wid)
                self._archive_state["worker_ids"].sort()
            return rec

    def transition_step(
        self,
        step_index: int | None,
        *,
        reason: str = "step_transition",
        timeout: float | None = None,
    ) -> bool:
        """Close & drain current step window across all workers, then open the new step window."""
        norm = int(step_index) if step_index is not None else None
        with self._lock:
            workers = list(self._workers.values())
            self._step_index = norm
        all_clean = True
        for rec in workers:
            ok = rec.close_window(
                reason=reason,
                timeout=timeout,
                next_step_index=norm,
                keep_closed=False,
            )
            if not ok:
                all_clean = False
        return all_clean

    def set_step_index(self, step_index: int | None, *, timeout: float | None = None) -> None:
        norm = int(step_index) if step_index is not None else None
        with self._lock:
            if norm == self._step_index:
                workers = list(self._workers.values())
                # Ensure any previously closed window reopens for the same step if needed.
                needs_reopen = any(w._window_state == "closed" and not w._closed for w in workers)
                if not needs_reopen:
                    return
        self.transition_step(norm, reason="step_transition", timeout=timeout)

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
        """Allocate a stable `invocation_id` & bind `(step, window_id)` at RPC entry (never raises)."""
        inv_id = f"{self._inv_prefix}{next(self._inv_counter)}"
        eff_wid = (
            worker_id.strip() if isinstance(worker_id, str) else str(worker_id).strip()
        ) if worker_id else None
        lid, cid = self._call_ctx.resolve(eff_wid, attempt_id)

        rec = self._workers.get(eff_wid) if eff_wid else None
        if rec is None and eff_wid:
            with self._lock:
                rec = self._workers.get(eff_wid)

        if rec is not None:
            window_id, bound_step, accepted = rec.accept_invocation()
        else:
            window_id = None
            bound_step = self._step_index
            accepted = True

        return CliExecInvocationHandle(
            invocation_id=inv_id,
            run_id=self.run_id,
            step_index=bound_step,
            worker_id=eff_wid,
            family=family if isinstance(family, str) else str(family),
            subcommand=subcommand if isinstance(subcommand, str) and subcommand else str(subcommand or "bare"),
            started_wall_ns=time.time_ns(),
            started_mono_ns=time.monotonic_ns(),
            logical_id=lid,
            call_id=cid,
            window_id=window_id,
            segment_id=self.segment_id,
            accepted=accepted,
            attempt_id=attempt_id,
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
        """Record completed RPC execution evidence attributed to originating step (strictly outside trunk locks)."""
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
                        self._archive_state["unattributed_worker_records"] = (
                            int(self._archive_state.get("unattributed_worker_records") or 0) + 1
                        )
                        unattr_gap = _make_gap_record(
                            code="cli_exec_unattributed_worker_records",
                            run_id=self.run_id,
                            segment_id=self.segment_id,
                            worker_id=eff_wid,
                            step_index=handle.step_index,
                            window_id=handle.window_id,
                            message=(
                                f"CLI execution recorder received RPC ({handle.family}/{eff_subcmd} "
                                f"inv={handle.invocation_id}) with unregistered worker_id={eff_wid!r}."
                            ),
                            expected="registered_worker_id",
                            actual=str(eff_wid),
                        )
                        self._append_gaps_locked((unattr_gap,))
                if rec is None:
                    self._persist_archive_state()
                    logger.warning(
                        "CLI execution recorder received RPC (%s/%s inv=%s) with unregistered worker_id=%r",
                        handle.family,
                        eff_subcmd,
                        handle.invocation_id,
                        eff_wid,
                    )
                    return

            eff_handle = handle
            if handle.window_id is None:
                # Worker was supplied late at finish_invocation rather than begin_invocation.
                wid_late, _step_late, accepted_late = rec.accept_invocation()
                eff_handle = CliExecInvocationHandle(
                    invocation_id=handle.invocation_id,
                    run_id=handle.run_id,
                    step_index=handle.step_index,
                    worker_id=eff_wid,
                    family=handle.family,
                    subcommand=eff_subcmd,
                    started_wall_ns=handle.started_wall_ns,
                    started_mono_ns=handle.started_mono_ns,
                    logical_id=handle.logical_id,
                    call_id=handle.call_id,
                    window_id=wid_late,
                    segment_id=self.segment_id,
                    accepted=accepted_late,
                )

            rec.complete_invocation(
                eff_handle,
                (
                    eff_handle.invocation_id,
                    eff_handle.run_id,
                    eff_handle.step_index,
                    eff_wid,
                    eff_handle.family,
                    eff_subcmd,
                    eff_handle.started_wall_ns,
                    ended_wall_ns,
                    duration_ms,
                    str(result),
                    eff_ec,
                    eff_handle.logical_id,
                    eff_handle.call_id,
                    eff_handle.window_id,
                    eff_handle.segment_id,
                    handle.attempt_id,
                ),
            )
        except Exception as exc:
            with self._lock:
                self._hub_write_failures += 1
            logger.warning("CLI execution recorder finish_invocation failed: %s", exc)

    def flush(self, *, timeout: float | None = None) -> None:
        with self._lock:
            workers = list(self._workers.values())
        for rec in workers:
            rec.flush(timeout=timeout)

    def close_window(
        self,
        *,
        reason: str = "window_close",
        timeout: float | None = None,
    ) -> bool:
        """Stop accepting, drain & close the active window across all workers (does not kill writer threads)."""
        with self._lock:
            workers = list(self._workers.values())
        all_clean = True
        for rec in workers:
            if not rec.close_window(reason=reason, timeout=timeout, keep_closed=True):
                all_clean = False
        self._persist_archive_state()
        return all_clean

    def close(self, *, reason: str = "exit", timeout: float | None = None) -> None:
        with self._lock:
            workers = list(self._workers.values())
        for rec in workers:
            rec.close(reason=reason, timeout=timeout)
        if not workers:
            self._persist_archive_state()

    def integrity_summary(self) -> dict[str, Any]:
        """Compact run-state / monitor-ready integrity summary for this recorder hub."""
        with self._lock:
            workers = dict(self._workers)
            windows = list(self._archive_state.get("windows", {}).values())
            gaps = list(self._archive_state.get("gaps") or ())
            has_legacy = bool(self._archive_state.get("legacy_pre_7_6", False))
            unattr = int(self._archive_state.get("unattributed_worker_records") or 0)
            hub_fail = self._hub_write_failures
        win_open = 0
        win_closed = 0
        win_incomplete = 0
        for w in windows:
            if not isinstance(w, dict):
                continue
            st = str(w.get("state") or "")
            if st == "open":
                win_open += 1
            elif st == "closed" and bool(w.get("clean_close", False)):
                win_closed += 1
            else:
                win_incomplete += 1
        worker_failures = sum(int(rec.stats_snapshot().get("write_failures") or 0) for rec in workers.values())
        total_failures = hub_fail + worker_failures
        has_gap = bool(gaps) or win_incomplete > 0 or total_failures > 0 or unattr > 0
        if has_gap:
            status = str(CliArchiveIntegrityStatus.INCOMPLETE)
        elif has_legacy:
            status = str(CliArchiveIntegrityStatus.UNKNOWN)
        elif win_closed > 0 and win_open == 0:
            status = str(CliArchiveIntegrityStatus.COMPLETE)
        else:
            status = str(CliArchiveIntegrityStatus.UNKNOWN)
        return {
            "schema_version": CLI_ARCHIVE_SCHEMA_VERSION,
            "archive_protocol": (
                CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED if has_legacy else CLI_ARCHIVE_PROTOCOL_WINDOWED
            ),
            "integrity_status": status,
            "legacy_pre_7_6": has_legacy,
            "windows_total": len(windows),
            "windows_open": win_open,
            "windows_closed": win_closed,
            "windows_incomplete": win_incomplete,
            "gaps_count": len(gaps),
            "write_failures": total_failures,
            "unattributed_worker_records": unattr,
            "warning_codes": sorted({str(g.get("code") or "") for g in gaps if g.get("code")}),
        }

    def coverage_snapshot(self) -> dict[str, Any]:
        with self._lock:
            workers = dict(self._workers)
            unattr = int(self._archive_state.get("unattributed_worker_records") or 0)
            hub_fail = self._hub_write_failures
            gaps = [dict(g) for g in self._archive_state.get("gaps") or ()]
            windows = {str(k): dict(v) for k, v in (self._archive_state.get("windows") or {}).items()}
            has_legacy = bool(self._archive_state.get("legacy_pre_7_6", False))
        per_worker: dict[str, dict[str, Any]] = {}
        total_failures = hub_fail
        for wid, rec in sorted(workers.items()):
            st = rec.stats_snapshot()
            per_worker[wid] = st
            total_failures += int(st.get("write_failures") or 0)
        return {
            "schema_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "archive_schema_version": CLI_ARCHIVE_SCHEMA_VERSION,
            "archive_protocol": (
                CLI_ARCHIVE_PROTOCOL_LEGACY_UNWINDOWED if has_legacy else CLI_ARCHIVE_PROTOCOL_WINDOWED
            ),
            "legacy_pre_7_6": has_legacy,
            "segment_id": self.segment_id,
            "source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "write_failures": total_failures,
            "unattributed_worker_records": unattr,
            "gaps_count": len(gaps),
            "gaps": gaps,
            "windows": windows,
            "uncovered_scope": list(CLI_EXEC_UNCOVERED_SCOPE),
            "workers": per_worker,
        }
