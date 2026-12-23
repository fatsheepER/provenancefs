"""Immutable workspace trees. One Store is one workspace and authorization domain.

Only the mount may capture a live session. Delivery proofs and grants come from
the host, never from the public command parser. A version id is provenance only.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import stat
import time
import uuid
import zlib
from dataclasses import asdict, dataclass
from typing import Any

from .contracts import CHECKPOINT_SCHEMA_VERSION
from .history import HistoryError, require_publication
from .store import Store

_SCHEMA = """
CREATE TABLE IF NOT EXISTS checkpoints(
 id INTEGER PRIMARY KEY, event_key TEXT NOT NULL UNIQUE,
 owner TEXT NOT NULL, publication INTEGER, event TEXT NOT NULL,
 state TEXT NOT NULL, number INTEGER, policy TEXT NOT NULL, excluded TEXT NOT NULL,
 digest TEXT NOT NULL, created_ns INTEGER NOT NULL, visible_ns INTEGER, label TEXT,
 UNIQUE(owner,number)
);
CREATE TABLE IF NOT EXISTS checkpoint_entries(
 checkpoint INTEGER NOT NULL REFERENCES checkpoints(id), path BLOB NOT NULL,
 original_mode INTEGER NOT NULL, mode INTEGER NOT NULL, size INTEGER NOT NULL,
 tier INTEGER NOT NULL, sha256 TEXT, target BLOB, version_id INTEGER NOT NULL,
 PRIMARY KEY(checkpoint,path)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS checkpoint_cas ON checkpoint_entries(sha256) WHERE tier=2;
CREATE TABLE IF NOT EXISTS checkpoint_bindings(
 session TEXT NOT NULL, context TEXT NOT NULL, checkpoint INTEGER NOT NULL REFERENCES checkpoints(id),
 previous INTEGER NOT NULL, PRIMARY KEY(session,context,checkpoint)
) WITHOUT ROWID;
CREATE UNIQUE INDEX IF NOT EXISTS checkpoint_prev ON checkpoint_bindings(session,context) WHERE previous=1;
"""
TRACKED = "tracked.v1"
HELP = "pf checkpoints"
EMPTY = hashlib.sha256(b"").hexdigest()

_ERROR_DETAILS: dict[str, tuple[str, str]] = {
    "checkpoint_unavailable": (
        "checkpoint_unavailable: requested checkpoint is not visible or unavailable in this session",
        "Run 'pf checkpoints' to list visible references.",
    ),
    "no_previous_delivery": (
        "no_previous_delivery: no confirmed previous delivery is available yet",
        "Run 'pf checkpoints' to list visible references.",
    ),
    "exact_delivery_required": (
        "exact_delivery_required: manual checkpoints support cat/diff only; isolated execution requires a confirmed delivery (cp:prev) or publication (PUB)",
        "Run 'pf checkpoints --event delivery' or 'pf log' to list executable references.",
    ),
    "unsafe_link": (
        "unsafe_link: checkpoint contains an absolute or escaping symlink and cannot run in isolation",
        "Inspect files with 'pf cat --at <ref> <path>' or 'pf diff --from <ref> --to current'.",
    ),
    "incomparable_scope": (
        "incomparable_scope: trees have incompatible scratch/export scope for the requested path",
        "Compare tracked paths present in both scopes, or inspect files individually with 'pf cat --at <ref> <path>'.",
    ),
    "path_missing": (
        "path_missing: path does not exist in that snapshot",
        "Run 'pf checkpoints --fields ref,paths' or 'pf diff --from <ref> --to current --name-only' to inspect paths.",
    ),
    "is_directory": (
        "is_directory: target path is a directory, not a regular file",
        "List paths with 'pf checkpoints --fields ref,paths' or compare trees with 'pf diff'.",
    ),
    "is_symlink": (
        "is_symlink: target path is a symlink, not a regular file",
        "Use 'pf diff --from <ref> --to current <path>' to inspect symlink targets.",
    ),
    "intermediate_symlink": (
        "intermediate_symlink: path traverses a symlink inside the snapshot",
        "Resolve the symlink target first and pass the canonical workspace path.",
    ),
    "outside_workspace": (
        "outside_workspace: path escapes the workspace root",
        "Pass a path inside the workspace root.",
    ),
    "conflicting_reference": (
        "conflicting_reference: cannot combine a tree ref (--at/--from/--to) with a @vN suffix",
        "Omit @vN when using --at/--from/--to, or use 'literal:PATH' for a literal '@' in the filename.",
    ),
    "checkpoint_quota": (
        "checkpoint_quota: private manual checkpoint count or byte quota exceeded",
        "Use 'pf checkpoints' to review existing manual checkpoints.",
    ),
    "isolation_unavailable": (
        "isolation_unavailable: isolated snapshot execution is unavailable in this environment",
        "Inspect the checkpoint with 'pf cat --at <ref> <path>' or 'pf diff'.",
    ),
    "isolation_failed": (
        "isolation_failed: isolated snapshot execution failed to start",
        "Retry or inspect the checkpoint with 'pf cat --at <ref> <path>' or 'pf diff'.",
    ),
    "integrity_error": (
        "integrity_error: stored checkpoint content failed integrity verification",
        "Inspect history with 'pf log' or 'pf checkpoints'.",
    ),
    "event_conflict": (
        "event_conflict: checkpoint event key collided with a different source",
        "Run 'pf checkpoints' to list currently valid references.",
    ),
    "invalid_source": (
        "invalid_source: invalid checkpoint source specification",
        "Run 'pf checkpoints --help' for valid options.",
    ),
    "unsupported_node": (
        "unsupported_node: unsupported non-regular filesystem node in snapshot",
        "Inspect tracked regular files with 'pf status' or 'pf diff'.",
    ),
}


def error(code: str = "checkpoint_unavailable") -> HistoryError:
    message, hint = _ERROR_DETAILS.get(code, (code, HELP))
    return HistoryError(code, message, hint)


@dataclass(frozen=True)
class Features:
    capture: bool = True
    read: bool = True
    manual: bool = True
    execute: bool = True

    @classmethod
    def from_env(cls, defaults: Features | None = None) -> Features:
        values = asdict(defaults or cls())
        for key in values:
            name = "PF_CHECKPOINT_" + key.upper()
            value = os.getenv(name)
            if value in ("0", "1"):
                values[key] = value == "1"
            elif value is not None:
                logging.getLogger(__name__).warning("Ignoring invalid %s. Expected 0 or 1.", name)
        return cls(**values)


@dataclass(frozen=True)
class Access:
    context: str = ""
    first: bool = False


@dataclass(frozen=True)
class Projection:
    """A versioned, host-specified export transform. No implicit mode repairs."""

    policy: str = TRACKED
    exclude: str = ""
    file_add: int = 0
    dir_add: int = 0
    file_default: int = 0


@dataclass(frozen=True, slots=True)
class Entry:
    path: str
    original_mode: int
    mode: int
    size: int
    tier: int
    sha256: str | None
    target: bytes | None
    version_id: int | None
    pending: bytes | None = None
    pending_digest_only: bool = False

    def data(self, store: Store) -> bytes:
        if stat.S_ISDIR(self.mode):
            raise error("is_directory")
        if self.size == 0 and self.sha256 == EMPTY and stat.S_ISREG(self.mode):
            # Newly created empty nodes can have no backing blob yet.
            return b""
        if self.pending is not None:
            data = self.pending
        elif self.target is not None:
            data = self.target
        else:
            try:
                if self.tier == 1:
                    data = store.read_tier1_bytes(self.sha256)
                elif self.tier == 2 and self.sha256:
                    data = store.cas.read_bytes(self.sha256)
                else:
                    raise error("integrity_error")
            except (OSError, ValueError, zlib.error, sqlite3.Error) as exc:
                raise error("integrity_error") from exc
        if len(data) != self.size or hashlib.sha256(data).hexdigest() != self.sha256:
            raise error("integrity_error")
        return data


@dataclass(frozen=True)
class Tree:
    ref: str
    policy: str
    excluded: str
    entries: dict[str, Entry]

    def digest(self) -> str:
        h = hashlib.sha256()

        def add(value: bytes) -> None:
            h.update(len(value).to_bytes(8, "big"))
            h.update(value)

        add(CHECKPOINT_SCHEMA_VERSION.encode())
        add(self.policy.encode())
        add(os.fsencode(self.excluded))
        for path in sorted(self.entries, key=os.fsencode):
            e = self.entries[path]
            add(os.fsencode(path))
            add(e.mode.to_bytes(4, "big"))
            add(e.size.to_bytes(8, "big"))
            add(e.target if e.target is not None else (e.sha256 or "").encode())
        return h.hexdigest()


def snapshot(store: Store, rows: list[dict], ref: str, transform: Projection = Projection()) -> Tree:
    entries = {}
    for r in rows:
        path = r["path"]
        if path == "/" or (transform.exclude and path.split("/", 1)[0] == transform.exclude):
            continue
        original = mode = int(r["mode"])
        size, sha, target = int(r["size"]), r["sha256"], None
        if stat.S_ISDIR(mode):
            size, sha = 0, None
            mode |= transform.dir_add
        elif stat.S_ISREG(mode):
            mode |= transform.file_add | (transform.file_default if not stat.S_IMODE(original) else 0)
            if not size and sha is None:
                sha = EMPTY
        elif stat.S_ISLNK(mode):
            target = (
                r["data"]
                if r.get("pending")
                else (store.read_tier1_bytes(sha) if r["tier"] == 1 else store.cas.read_bytes(sha))
            )
            if len(target) != size or hashlib.sha256(target).hexdigest() != sha:
                raise error("integrity_error")
        else:
            raise error("unsupported_node")
        entries[path] = Entry(
            path,
            original,
            mode,
            size,
            r["tier"],
            sha,
            target,
            r.get("version_id"),
            r.get("data"),
            bool(r.get("pending") and r.get("data") is None),
        )
    return Tree(ref, transform.policy, transform.exclude, entries)


def parse_ref(value: str, *, current: bool = False) -> int | str:
    if value == "cp:prev" or (current and value == "current"):
        return value
    publication = re.fullmatch(r"(?:pub:)?([0-9]{1,19})", value)
    if publication and 0 < int(publication[1]) < 2**63:
        return int(publication[1])
    match = re.fullmatch(r"(cp:t?)([1-9][0-9]{0,18})", value)
    if not match or int(match[2]) >= 2**63:
        raise ValueError("expected a publication number or checkpoint reference")
    return value


def _ref(row: sqlite3.Row) -> str:
    return f"cp:{'' if row['owner'] else 't'}{row['number']}"


class Checkpoints:
    def __init__(self, store: Store):
        self.store = store
        self.db = store.db

    def install(self) -> None:
        # Lazy, additive migration. A failure here must not prevent opening the store.
        if self.db.in_transaction:
            raise RuntimeError("checkpoint installation requires a clean connection")
        self.db.executescript(_SCHEMA)

    def _allocate(self, row: sqlite3.Row) -> str:
        if row["number"] is None:
            self.db.execute(
                """UPDATE checkpoints SET number=(
              SELECT coalesce(max(number),0)+1 FROM checkpoints WHERE owner=?),
              visible_ns=?,state='visible' WHERE id=?""",
                (row["owner"], time.time_ns(), row["id"]),
            )
            row = self._row(row["event_key"])
        return _ref(row)

    def _row(self, key: str) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM checkpoints WHERE event_key=?", (key,)).fetchone()
        if row is None:
            raise error()
        return row

    def prepare(
        self,
        key: str,
        *,
        session: str = "",
        publication: int | None = None,
        transform: Projection = Projection(),
        manual: bool = False,
        label: str | None = None,
        max_count: int = 100,
        max_bytes: int = 1024**3,
    ) -> str:
        if bool(session) == (publication is not None) or not key or (manual and not session):
            raise error("invalid_source")
        event = "manual" if manual else "delivery"
        if manual:
            key = f"manual/{session}/{key}"
        self.install()
        with self.store.cas_ingest_guard(), self.store.transaction(invalidate_meta=False):
            old = self.db.execute("SELECT * FROM checkpoints WHERE event_key=?", (key,)).fetchone()
            if old is None:
                return self._insert(key, session, publication, transform, event, label, max_count, max_bytes)
            if (old["owner"], old["publication"], old["policy"], old["excluded"], old["event"], old["label"]) == (
                session,
                publication,
                transform.policy,
                transform.exclude,
                event,
                label,
            ) and old["state"] not in ("revoked", "conflict"):
                return _ref(old) if manual else old["digest"]
            # Commit isolation before reporting the collision. Preserve the original
            # objects for recovery, but neither source can authorize this key now.
            if old["event"] == "delivery" and old["state"] != "revoked":
                self.db.execute("DELETE FROM checkpoint_bindings WHERE checkpoint=?", (old["id"],))
                self.db.execute("UPDATE checkpoints SET state='conflict' WHERE id=?", (old["id"],))
        raise error("event_conflict")

    def _insert(
        self,
        key: str,
        session: str,
        publication: int | None,
        transform: Projection,
        event: str,
        label: str | None,
        max_count: int,
        max_bytes: int,
    ) -> str:
        manual = event == "manual"
        rows = self.store.snapshot(session) if session else self.store.publication_snapshot(publication)
        tree = snapshot(self.store, rows, "", transform)
        if manual:
            self._quota(session, tree, max_count, max_bytes)
        digest = tree.digest()
        cp = self.db.execute(
            """INSERT INTO checkpoints
            (event_key,owner,publication,event,state,policy,excluded,digest,created_ns,label)
            VALUES(?,?,?,?,'prepared',?,?,?,?,?)""",
            (key, session, publication, event, tree.policy, tree.excluded, digest, time.time_ns(), label),
        ).lastrowid
        self.db.executemany(
            "INSERT INTO checkpoint_entries VALUES(?,?,?,?,?,?,?,?,?)",
            (
                (cp, os.fsencode(e.path), e.original_mode, e.mode, e.size, e.tier, e.sha256, e.target, e.version_id)
                for e in tree.entries.values()
            ),
        )
        return self._allocate(self._row(key)) if manual else digest

    def _quota(self, owner: str, tree: Tree, count: int, budget: int) -> None:
        if (
            self.db.execute(
                """SELECT count(*) FROM checkpoints WHERE owner=? AND event='manual'
                               AND state='visible'""",
                (owner,),
            ).fetchone()[0]
            >= count
        ):
            raise error("checkpoint_quota")
        # Published objects are permanent roots already. Count private retained bytes once per tier.
        sizes = {(e.tier, e.sha256): e.size for e in tree.entries.values() if e.sha256}
        sizes.update(
            {
                (r[0], r[1]): r[2]
                for r in self.db.execute(
                    """SELECT DISTINCT tier,sha256,size
            FROM checkpoint_entries e JOIN checkpoints c ON c.id=e.checkpoint
            WHERE c.owner=? AND c.event='manual' AND sha256 IS NOT NULL""",
                    (owner,),
                )
            }
        )
        for key in self.db.execute("""SELECT DISTINCT tier,sha256 FROM versions v
                                    JOIN history h ON h.version=v.id WHERE sha256 IS NOT NULL"""):
            sizes.pop(tuple(key), None)
        if sum(sizes.values()) > budget:
            raise error("checkpoint_quota")

    def _tree(self, row: sqlite3.Row) -> Tree:
        entries = {}
        for r in self.db.execute("SELECT * FROM checkpoint_entries WHERE checkpoint=?", (row["id"],)):
            path = os.fsdecode(r["path"])
            entries[path] = Entry(path, *tuple(r)[2:])
        tree = Tree(_ref(row) if row["number"] else "", row["policy"], row["excluded"], entries)
        if tree.digest() != row["digest"]:
            raise error("integrity_error")
        return tree

    def prepared(self, key: str) -> Tree:
        row = self._row(key)
        if row["state"] in ("revoked", "conflict"):
            raise error()
        return self._tree(row)

    def retire_prepared(self, key: str) -> None:
        if (
            self.db.execute("SELECT 1 FROM sqlite_master WHERE name='checkpoints'").fetchone()
            and self.db.execute("SELECT 1 FROM checkpoints WHERE event_key=? AND state='prepared'", (key,)).fetchone()
        ):
            self.revoke(key)

    def delivery_source(self, key: str, owner: str, publication: int | None) -> Tree:
        row = self._row(key)
        if (row["owner"], row["publication"], row["event"]) != (owner, publication, "delivery"):
            raise error("event_conflict")
        return self.prepared(key)

    def bind(self, key: str, *, digest: str, policy: str) -> None:
        with self.store.transaction(invalidate_meta=False):
            row = self._row(key)
            if (row["digest"], row["policy"], row["event"]) != (digest, policy, "delivery") or row["state"] in (
                "revoked",
                "conflict",
            ):
                raise error()
            self.db.execute("UPDATE checkpoints SET state='bound' WHERE id=? AND state='prepared'", (row["id"],))

    def expose(self, members: tuple[str, ...], events: list[str | None]) -> Access:
        """Reissue a fresh context from revalidated events in order, including gaps."""
        access = Access(uuid.uuid4().hex, not events)
        with self.store.transaction(invalidate_meta=False):
            for member in members:
                self.store.session(member)
                self.db.execute("DELETE FROM checkpoint_bindings WHERE session=?", (member,))
            for i, key in enumerate(events):
                if not key:
                    continue
                row = self._row(key)
                if row["event"] != "delivery" or row["state"] not in ("bound", "visible"):
                    raise error()
                if row["owner"] and members != (row["owner"],):
                    raise error()
                self._allocate(row)
                self.db.executemany(
                    "INSERT INTO checkpoint_bindings VALUES(?,?,?,?)",
                    ((member, access.context, row["id"], int(i == len(events) - 1)) for member in members),
                )
        return access

    def revoke(self, key: str) -> None:
        """Host-confirmed retirement. Keep the number tombstone forever."""
        with self.store.transaction(invalidate_meta=False):
            cp = self._row(key)["id"]
            self.db.execute("DELETE FROM checkpoint_bindings WHERE checkpoint=?", (cp,))
            self.db.execute("UPDATE checkpoints SET state='revoked' WHERE id=?", (cp,))
        with self.store.cas.gc_lock(), self.store.transaction(invalidate_meta=False):
            self.db.execute("DELETE FROM checkpoint_entries WHERE checkpoint=?", (cp,))

    def visible(
        self, session: str, access: Access, manual: bool, delivery: bool, event: str | None = None
    ) -> list[sqlite3.Row]:
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoints'").fetchone():
            return []
        return self.db.execute(
            """SELECT c.*,coalesce(b.previous,0) AS prev FROM checkpoints c
            LEFT JOIN checkpoint_bindings b ON b.checkpoint=c.id AND b.session=? AND b.context=?
            WHERE c.state='visible' AND (? IS NULL OR c.event=?) AND
            ((? AND c.owner=? AND c.event='manual') OR (? AND b.checkpoint IS NOT NULL))
            ORDER BY c.visible_ns DESC,c.id DESC""",
            (session, access.context, event, event, manual, session, delivery),
        ).fetchall()

    def resolve(self, ref: int | str, session: str, access: Access, features: Features) -> Tree:
        if isinstance(ref, int):
            require_publication(self.db, ref)
            return snapshot(self.store, self.store.publication_snapshot(ref), str(ref))
        if ref == "cp:prev" and features.read and access.first:
            raise error("no_previous_delivery")
        for row in self.visible(session, access, features.manual, features.read):
            if ref == _ref(row) or (ref == "cp:prev" and row["prev"]):
                return self._tree(row)
        raise error()


def capture(store: Store, session: str, boundary: Any, **kwargs: Any) -> str | list[dict]:
    """Route through the owning mount. Never issue a second scan after its barrier."""
    if boundary is not None:
        return boundary.capture_checkpoint(**kwargs)
    if not kwargs:
        return store.snapshot(session)
    return Checkpoints(store).prepare(session=session, **kwargs)
