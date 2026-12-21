"""Lossless history reads. Absence is evidence only within a known snapshot."""

from __future__ import annotations

import hashlib
import sqlite3
import stat
from dataclasses import dataclass

from .store import Store


class HistoryError(ValueError):
    def __init__(self, code: str, message: str, hint: str = "Use pf log <path> to list visible versions."):
        super().__init__(message)
        self.code = code
        self.hint = hint


@dataclass(frozen=True, slots=True)
class HistoricalContent:
    state: str
    data: bytes | None = None

    def require_bytes(self, ref: str) -> bytes:
        if self.data is None:
            raise HistoryError(self.state, f"{ref}: {self.state}", "Use pf show <ref> for metadata.")
        return self.data


def read_content(store: Store, row: sqlite3.Row | None) -> HistoricalContent:
    if row is None:
        return HistoricalContent("absent")
    mode = int(row["mode"])
    if not mode:
        return HistoricalContent("deleted")
    if not stat.S_ISREG(mode):
        return HistoricalContent("metadata_only")
    size = int(row["size"])
    if size == 0:
        return HistoricalContent("empty", b"")
    if isinstance(row, dict) and row.get("pending"):
        return (
            HistoricalContent("readable", row["data"]) if row["data"] is not None else HistoricalContent("unavailable")
        )
    if row["sha256"]:
        try:
            data = store.read_version_range(row, 0, size)
        except (OSError, ValueError, KeyError):
            pass
        else:
            if len(data) == size and hashlib.sha256(data).hexdigest() == row["sha256"]:
                return HistoricalContent("readable", data)
    return HistoricalContent("unavailable")


def require_publication(db: sqlite3.Connection, publication: int) -> None:
    if (
        not 0 < publication < 2**63
        or not db.execute("SELECT 1 FROM publications WHERE id=?", (publication,)).fetchone()
    ):
        raise HistoryError(
            "invalid_publication", f"unknown publication #{publication}", "Use pf log to list publications."
        )


def published_row(db: sqlite3.Connection, path: str, publication: int) -> sqlite3.Row | None:
    row = db.execute(
        """SELECT v.*, h.publication FROM history h LEFT JOIN versions v ON v.id=h.version
           WHERE h.path=? AND h.publication<=? ORDER BY h.publication DESC LIMIT 1""",
        (path, publication),
    ).fetchone()
    if row is not None and row["id"] is None:
        raise HistoryError("unavailable", f"Missing archived version for {path!r}")
    return row
