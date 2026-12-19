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
            )
            with db:
                _ensure_attempt_columns(db)
                _ensure_body_storage(db)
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
