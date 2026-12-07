"""Universal reverse dependency and non-blocking staleness engine for ProvenanceFS v2.

Completely language- and test-framework-agnostic:
- Derives `STALE ARTIFACTS` (direct and transitive) by walking `pf_activity_writes`
  and `pf_activity_reads` against the session's live workspace versions, keeping each
  artifact's exact `producer_act_id` and `producer_cmd` intact.
- Derives `STALE TESTS` from deterministic `(framework, nodeid)` outcomes recorded in
  `pf_activity_test_cases` (via `pf_plugins/test_parsers/`), naturally deduplicated by
  `(framework, nodeid)` with zero shell-string heuristics.
- Powers `pf status`, `pf impact [paths...]`, and `pf check` without ever blocking
  execution or publication.
"""

from __future__ import annotations

import posixpath
import sqlite3
import stat
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .contracts import StaleArtifactRecord, Tier, normalize_relpath, validate_identifier
from .plugin_api import TestCaseOutcome, TestCaseStatus
from .policy import PolicyEngine
from .store import Store, parent_path


def compact_cmd(cmd: str, max_chars: int = 120) -> str:
    """Collapse multiline/excessive whitespace in a command string and bound its length."""
    cleaned = " ".join(str(cmd or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[: max(0, max_chars)]
    return cleaned[: max_chars - 3] + "..."


@dataclass(frozen=True, slots=True)
class LiveFileNode:
    """Snapshot of a live non-directory file in a session."""

    path: str
    version_id: int
    version: int
    tier: Tier
    mode: int
    sha256: str | None = None

    @property
    def handle(self) -> str:
        return f"{self.path}@v{self.version}"


@dataclass(frozen=True, slots=True)
class InputDrift:
    """An upstream input whose live version has moved (or been deleted) since an activity ran."""

    input_path: str
    built_from_version_id: int
    built_from_version: int
    current_version_id: int | None
    current_version: int | None
    deleted: bool = False

    def format_short(self) -> str:
        if self.deleted or self.current_version is None:
            return f"from {self.input_path}@v{self.built_from_version}, now deleted"
        return f"from {self.input_path}@v{self.built_from_version}, now @v{self.current_version}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_path": self.input_path,
            "built_from_version_id": self.built_from_version_id,
            "built_from_version": self.built_from_version,
            "current_version_id": self.current_version_id,
            "current_version": self.current_version,
            "deleted": self.deleted,
        }


@dataclass(frozen=True, slots=True)
class StaleArtifactDetail:
    """Rich non-blocking staleness record for a derived workspace artifact."""

    artifact_path: str
    artifact_version_id: int
    artifact_version: int
    artifact_tier: Tier
    producer_act_id: str
    producer_cmd: str
    producer_exit_code: int | None
    direct_drifts: tuple[InputDrift, ...] = ()
    transitive_via: tuple[str, ...] = ()
    root_drifts: tuple[InputDrift, ...] = ()
    in_trunk: bool = False
    in_trunk_dir: bool = True

    @property
    def handle(self) -> str:
        return f"{self.artifact_path}@v{self.artifact_version}"

    @property
    def is_transitive(self) -> bool:
        return not self.direct_drifts and bool(self.transitive_via)

    @property
    def scope_rank(self) -> int:
        """Objective trunk-membership ranking (zero hardcoded directory/filename rules).

        0 (Tier A): tracked on trunk (`in_trunk == True`).
        1 (Tier A): unpublished artifact inside an existing trunk subdirectory.
        2 (Tier A): unpublished artifact at workspace root (no directory slash).
        3 (Tier B): unpublished artifact inside a private subdirectory never tracked on trunk.
        """
        if self.in_trunk:
            return 0
        if "/" not in self.artifact_path:
            return 2
        if self.in_trunk_dir:
            return 1
        return 3

    @property
    def tier(self) -> str:
        return "A" if self.scope_rank < 3 else "B"

    def to_contract_records(self) -> list[StaleArtifactRecord]:
        """Convert to canonical `pf_core.contracts.StaleArtifactRecord` entries."""
        source_drifts = self.direct_drifts if self.direct_drifts else self.root_drifts
        records: list[StaleArtifactRecord] = []
        for drift in source_drifts:
            records.append(
                StaleArtifactRecord(
                    artifact_path=self.artifact_path,
                    artifact_version=self.artifact_version,
                    producer_act_id=self.producer_act_id,
                    input_path=drift.input_path,
                    built_from_version=drift.built_from_version,
                    current_version=drift.current_version if drift.current_version is not None else 0,
                )
            )
        return records

    def format_compact(self) -> str:
        """Render exact compact AXI representation matching `StaleArtifactRecord.format_compact()`."""
        if self.direct_drifts:
            reasons = "; ".join(d.format_short() for d in self.direct_drifts)
            return f"{self.artifact_path}@v{self.artifact_version} ({reasons})"
        via_str = ", ".join(self.transitive_via)
        if self.root_drifts:
            root_str = "; ".join(d.format_short() for d in self.root_drifts)
            return f"{self.artifact_path}@v{self.artifact_version} (via {via_str}; {root_str})"
        return f"{self.artifact_path}@v{self.artifact_version} (via {via_str})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_path": self.artifact_path,
            "artifact_version_id": self.artifact_version_id,
            "artifact_version": self.artifact_version,
            "handle": self.handle,
            "artifact_tier": int(self.artifact_tier),
            "producer_act_id": self.producer_act_id,
            "producer_cmd": self.producer_cmd,
            "producer_exit_code": self.producer_exit_code,
            "is_transitive": self.is_transitive,
            "direct_drifts": [d.to_dict() for d in self.direct_drifts],
            "transitive_via": list(self.transitive_via),
            "root_drifts": [d.to_dict() for d in self.root_drifts],
            "in_trunk": self.in_trunk,
            "in_trunk_dir": self.in_trunk_dir,
            "scope_rank": self.scope_rank,
            "tier": self.tier,
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class DependentArtifact:
    """A currently fresh artifact known to depend on a queried target path."""

    artifact_path: str
    artifact_version: int
    artifact_tier: Tier
    producer_act_id: str
    producer_cmd: str
    via_paths: tuple[str, ...] = ()

    @property
    def handle(self) -> str:
        return f"{self.artifact_path}@v{self.artifact_version}"

    def format_compact(self, *, max_cmd_chars: int = 120) -> str:
        cmd_preview = compact_cmd(self.producer_cmd, max_chars=max_cmd_chars)
        return f"{self.handle} (by {self.producer_act_id}: {cmd_preview})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_path": self.artifact_path,
            "artifact_version": self.artifact_version,
            "handle": self.handle,
            "artifact_tier": int(self.artifact_tier),
            "producer_act_id": self.producer_act_id,
            "producer_cmd": self.producer_cmd,
            "via_paths": list(self.via_paths),
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class StaleTestRecord:
    """Non-blocking case-level staleness record derived when a TestParserPlugin matched."""

    act_id: str
    framework: str
    nodeid: str
    last_status: TestCaseStatus
    message_head: str | None = None
    file_path: str | None = None
    direct_drifts: tuple[InputDrift, ...] = ()
    transitive_via: tuple[str, ...] = ()
    root_drifts: tuple[InputDrift, ...] = ()

    @property
    def is_transitive(self) -> bool:
        return not self.direct_drifts and bool(self.transitive_via)

    def format_compact(self) -> str:
        badge = f"[{self.last_status}, {self.act_id}]"
        if self.direct_drifts:
            reasons = "; ".join(d.format_short() for d in self.direct_drifts)
            return f"{self.nodeid} {badge} ({reasons})"
        via_str = ", ".join(self.transitive_via)
        if self.root_drifts:
            root_str = "; ".join(d.format_short() for d in self.root_drifts)
            return f"{self.nodeid} {badge} (via {via_str}; {root_str})"
        return f"{self.nodeid} {badge} (via {via_str})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "framework": self.framework,
            "nodeid": self.nodeid,
            "last_status": str(self.last_status),
            "message_head": self.message_head,
            "file_path": self.file_path,
            "is_transitive": self.is_transitive,
            "direct_drifts": [d.to_dict() for d in self.direct_drifts],
            "transitive_via": list(self.transitive_via),
            "root_drifts": [d.to_dict() for d in self.root_drifts],
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class DependentTest:
    """A currently fresh test case whose latest run depended on a queried target path."""

    act_id: str
    framework: str
    nodeid: str
    status: TestCaseStatus
    message_head: str | None = None
    file_path: str | None = None
    via_paths: tuple[str, ...] = ()

    def format_compact(self) -> str:
        tail = f" - {self.message_head}" if self.message_head and self.status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR) else ""
        return f"{self.nodeid} [{self.status}, {self.act_id}]{tail}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "framework": self.framework,
            "nodeid": self.nodeid,
            "status": str(self.status),
            "message_head": self.message_head,
            "file_path": self.file_path,
            "via_paths": list(self.via_paths),
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class StalenessReport:
    """Complete non-blocking staleness snapshot for a session."""

    session_id: str
    stale_artifacts: tuple[StaleArtifactDetail, ...]
    stale_tests: tuple[StaleTestRecord, ...] = ()

    @property
    def is_fresh(self) -> bool:
        return not self.stale_artifacts and not self.stale_tests

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "fresh": self.is_fresh,
            "stale_artifact_count": len(self.stale_artifacts),
            "stale_test_count": len(self.stale_tests),
            "stale_artifacts": [a.to_dict() for a in self.stale_artifacts],
            "stale_tests": [t.to_dict() for t in self.stale_tests],
        }


@dataclass(frozen=True, slots=True)
class ImpactReport:
    """Path-scoped reverse dependency & staleness report (`pf impact [paths...]`)."""

    session_id: str
    target_paths: tuple[str, ...]
    stale_artifacts: tuple[StaleArtifactDetail, ...]
    fresh_artifacts: tuple[DependentArtifact, ...] = ()
    stale_tests: tuple[StaleTestRecord, ...] = ()
    fresh_tests: tuple[DependentTest, ...] = ()

    @property
    def is_fresh(self) -> bool:
        return not self.stale_artifacts and not self.stale_tests

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "target_paths": list(self.target_paths),
            "fresh": self.is_fresh,
            "stale_artifact_count": len(self.stale_artifacts),
            "stale_test_count": len(self.stale_tests),
            "stale_artifacts": [a.to_dict() for a in self.stale_artifacts],
            "stale_tests": [t.to_dict() for t in self.stale_tests],
            "fresh_artifacts": [a.to_dict() for a in self.fresh_artifacts],
            "fresh_tests": [t.to_dict() for t in self.fresh_tests],
        }


@dataclass(frozen=True, slots=True)
class _InFlightWrite:
    """A Tier-2 artifact write flushed to SQLite/CAS inside a still-running activity."""

    act_id: str
    session_id: str
    cmd: str
    cwd: str
    started_ns: int
    rowid: int
    path: str
    version_id: int
    basis: int
    ts_ns: int
    event_id: int


@dataclass(slots=True)
class _ActivityInfo:
    act_id: str
    session_id: str
    cmd: str
    cwd: str
    exit_code: int | None
    duration_ms: int | None
    started_ns: int
    ended_ns: int | None
    rowid: int
    reads: dict[str, tuple[int, int, Tier]]  # path -> (version_id, version_num, tier)
    writes: dict[str, tuple[int, int, Tier]]  # path -> (version_id, version_num, tier)
    read_first_ns: dict[str, int | None] = field(default_factory=dict)
    write_done_ns: dict[str, int | None] = field(default_factory=dict)
    exact_artifact_inputs: dict[str, dict[str, tuple[int, int, Tier]]] = field(default_factory=dict)
    test_inputs: dict[str, dict[str, tuple[int, int, Tier]]] = field(default_factory=dict)
    test_framework: str | None = None
    test_cases: list[TestCaseOutcome] = field(default_factory=list)


def _causal_read_items_for_artifact(
    act: _ActivityInfo,
    artifact_path: str,
) -> list[tuple[str, tuple[int, int, Tier]]]:
    """Return sorted `(input_path, (version_id, version_num, tier))` causal inputs for `artifact_path`.

    Prefers exact per-artifact causal edges persisted in `pf_artifact_inputs`
    (distinguishing an explicitly empty exact input set from missing metadata),
    falling back seamlessly to `pf_activity_reads` filtered by `first_read_ns <= write_done_ns`
    on legacy stores or synthetic activities without `pf-trace` causal graphs.
    """
    exact = act.exact_artifact_inputs.get(artifact_path)
    if exact is not None:
        return [(in_path, exact[in_path]) for in_path in sorted(exact) if in_path != artifact_path]
    write_ns = act.write_done_ns.get(artifact_path)
    items: list[tuple[str, tuple[int, int, Tier]]] = []
    for in_path in sorted(act.reads):
        if in_path == artifact_path:
            continue
        read_ns = act.read_first_ns.get(in_path)
        if read_ns is None or write_ns is None or read_ns <= write_ns:
            items.append((in_path, act.reads[in_path]))
    return items


def _causal_reads_for_artifact(act: _ActivityInfo, artifact_path: str) -> list[str]:
    """Return sorted read paths of `act` that causally precede `artifact_path`."""
    return [in_path for in_path, _ in _causal_read_items_for_artifact(act, artifact_path)]


def _dedupe_drifts(drifts: Sequence[InputDrift]) -> tuple[InputDrift, ...]:
    seen: dict[tuple[str, int, int | None, bool], InputDrift] = {}
    for d in drifts:
        key = (d.input_path, d.built_from_version, d.current_version, d.deleted)
        seen.setdefault(key, d)
    return tuple(sorted(seen.values(), key=lambda x: (x.input_path, x.built_from_version)))


class StalenessEngine:
    """Computes objective `STALE ARTIFACTS`, `STALE TESTS`, and reverse impact graphs."""

    def __init__(self, store: Store, session: str) -> None:
        self.store = store
        self.session = validate_identifier(session, field_name="session")
        self.store.session(self.session)

    def _version_tuple_by_id(self, version_id: int) -> tuple[int, int, Tier] | None:
        row = self.store.db.execute(
            "SELECT id, version, tier, mode FROM versions WHERE id = ?",
            (int(version_id),),
        ).fetchone()
        if row is None or int(row["mode"]) == 0:
            return None
        return (int(row["id"]), int(row["version"]), Tier(int(row["tier"])))

    def _draft_merge_parent_id(self, version_id: int) -> int | None:
        try:
            row = self.store.db.execute(
                "SELECT parent FROM pf_merge_parents WHERE version = ? AND role = 'draft' LIMIT 1",
                (int(version_id),),
            ).fetchone()
        except sqlite3.OperationalError:
            return None
        return int(row["parent"]) if row is not None else None

    def _resolve_version_before_in_flight(
        self,
        in_path: str,
        iw: _InFlightWrite,
        live_node: LiveFileNode | None,
        post_ev: sqlite3.Row | None,
        post_pub: sqlite3.Row | None,
        fallback: tuple[int, int, Tier],
    ) -> tuple[int, int, Tier]:
        """Resolve the version of `in_path` that was live in `self.session` when `iw` wrote its artifact."""

        def _from_post_ev() -> tuple[int, int, Tier] | None:
            if post_ev is None:
                return None
            if str(post_ev["op"]) == "discard":
                prev_ev = self.store.db.execute(
                    """
                    SELECT version
                    FROM events
                    WHERE session = ? AND path = ?
                      AND op IN ('create', 'write', 'rename_to', 'discard')
                      AND version IS NOT NULL
                      AND (ts_ns < ? OR (ts_ns = ? AND id < ?))
                    ORDER BY ts_ns DESC, id DESC
                    LIMIT 1
                    """,
                    (self.session, in_path, iw.ts_ns, iw.ts_ns, iw.event_id),
                ).fetchone()
                if prev_ev is not None and prev_ev["version"] is not None:
                    resolved = self._version_tuple_by_id(int(prev_ev["version"]))
                    if resolved is not None:
                        return resolved
                return None
            if post_ev["version"] is not None:
                v_row = self.store.db.execute(
                    "SELECT previous FROM versions WHERE id = ?",
                    (int(post_ev["version"]),),
                ).fetchone()
                if v_row is not None and v_row["previous"] is not None:
                    resolved = self._version_tuple_by_id(int(v_row["previous"]))
                    if resolved is not None:
                        return resolved
            return None

        def _from_post_pub() -> tuple[int, int, Tier] | None:
            if post_pub is None:
                return None
            if live_node is not None:
                draft_parent = self._draft_merge_parent_id(live_node.version_id)
                if draft_parent is not None:
                    resolved = self._version_tuple_by_id(draft_parent)
                    if resolved is not None:
                        return resolved
            hist_row = self.store.db.execute(
                """
                SELECT v.id, v.version, v.tier, v.mode
                FROM history h
                JOIN versions v ON v.id = h.version
                WHERE h.path = ? AND h.publication <= ?
                ORDER BY h.publication DESC
                LIMIT 1
                """,
                (in_path, iw.basis),
            ).fetchone()
            if hist_row is not None and int(hist_row["mode"]) != 0:
                return (int(hist_row["id"]), int(hist_row["version"]), Tier(int(hist_row["tier"])))
            return None

        ev_before_pub = post_pub is None or (
            post_ev is not None and post_ev["basis"] is not None and int(post_ev["basis"]) <= iw.basis
        )
        first, second = (_from_post_ev, _from_post_pub) if ev_before_pub else (_from_post_pub, _from_post_ev)
        resolved = first()
        if resolved is not None:
            return resolved
        resolved = second()
        if resolved is not None:
            return resolved
        return fallback

    @staticmethod
    def _is_tracked_artifact(node: LiveFileNode, policy: PolicyEngine) -> bool:
        """Return True iff `node` enters `STALE ARTIFACTS` (Tier 2 or orthogonal `[derived]`)."""
        return node.tier == Tier.ARTIFACT or policy.is_derived(node.path, mode=node.mode)

    def _overlay_in_flight_producers_in_tx(
        self,
        *,
        session_basis: int,
        live: dict[str, LiveFileNode],
        producers: dict[str, _ActivityInfo],
        latest_prior_producer_by_path: dict[str, _ActivityInfo],
        policy: PolicyEngine,
    ) -> None:
        """Overlay live tracked artifacts (Tier 2 or `[derived]`) flushed during an active in-flight command.

        Inside compound shell commands (e.g. `python build.py && pf publish && pf status`),
        `View.freeze_all()` flushes newly generated or byte-identically rewritten artifacts
        to SQLite/CAS before the outer shell exits and calls `finish_activity()`. Without
        incorporating those flushed FUSE write events, `StalenessEngine` would evaluate
        staleness against the superseded prior activity and emit false `STALE ARTIFACTS`.

        At the same time, any causal upstream input modified locally strictly after the
        artifact's FUSE write timestamp (`ts_ns > iw.ts_ns`) or pulled from a peer
        publication strictly after its basis (`iw.basis < pub <= session_basis`) still
        marks the artifact stale accurately.
        """
        open_rows = self.store.db.execute(
            """
            SELECT rowid, act_id, session_id, cmd, cwd, started_ns
            FROM activities
            WHERE session_id = ? AND ended_ns IS NULL
            ORDER BY started_ns ASC, rowid ASC
            """,
            (self.session,),
        ).fetchall()
        if not open_rows:
            return

        open_by_id = {str(r["act_id"]): r for r in open_rows}
        placeholders = ",".join("?" for _ in open_by_id)
        ev_rows = self.store.db.execute(
            f"""
            SELECT id, command_id, path, version, basis, ts_ns
            FROM events
            WHERE session = ?
              AND command_id IN ({placeholders})
              AND op IN ('create', 'write', 'rewrite')
              AND version IS NOT NULL
            ORDER BY ts_ns ASC, id ASC
            """,
            (self.session, *open_by_id.keys()),
        ).fetchall()
        if not ev_rows:
            return

        in_flight_writes: dict[str, _InFlightWrite] = {}
        draft_parent_cache: dict[int, int | None] = {}
        for er in ev_rows:
            path = str(er["path"])
            live_node = live.get(path)
            if live_node is None or not self._is_tracked_artifact(live_node, policy):
                continue
            ev_vid = int(er["version"])
            if live_node.version_id != ev_vid:
                if live_node.version_id not in draft_parent_cache:
                    draft_parent_cache[live_node.version_id] = self._draft_merge_parent_id(live_node.version_id)
                if draft_parent_cache[live_node.version_id] != ev_vid:
                    continue
            aid = str(er["command_id"])
            arow = open_by_id[aid]
            in_flight_writes[path] = _InFlightWrite(
                act_id=aid,
                session_id=str(arow["session_id"]),
                cmd=str(arow["cmd"]),
                cwd=str(arow["cwd"]),
                started_ns=int(arow["started_ns"]),
                rowid=int(arow["rowid"]),
                path=path,
                version_id=ev_vid,
                basis=int(er["basis"]) if er["basis"] is not None else session_basis,
                ts_ns=int(er["ts_ns"]),
                event_id=int(er["id"]),
            )

        for art_path, iw in in_flight_writes.items():
            # Guard against an abandoned/crashed older open activity superseded by a newer completed producer.
            existing_prod = producers.get(art_path)
            if existing_prod is not None and (existing_prod.ended_ns or existing_prod.started_ns) > iw.ts_ns:
                continue

            prior_prod = existing_prod if existing_prod is not None else latest_prior_producer_by_path.get(art_path)
            in_flight_reads: dict[str, tuple[int, int, Tier]] = {}
            in_flight_read_ns: dict[str, int | None] = {}

            if prior_prod is not None:
                for in_path, prior_ver_tuple in _causal_read_items_for_artifact(prior_prod, art_path):
                    post_ev = self.store.db.execute(
                        """
                        SELECT id, op, version, basis, ts_ns
                        FROM events
                        WHERE session = ?
                          AND path = ?
                          AND op IN ('create', 'write', 'unlink', 'rmdir', 'rename_from', 'rename_to', 'discard')
                          AND (
                              ts_ns > ?
                              OR (ts_ns = ? AND (command_id IS NULL OR command_id != ?) AND id > ?)
                          )
                        ORDER BY ts_ns ASC, id ASC
                        LIMIT 1
                        """,
                        (self.session, in_path, iw.ts_ns, iw.ts_ns, iw.act_id, iw.event_id),
                    ).fetchone()
                    post_pub = None
                    if session_basis > iw.basis:
                        post_pub = self.store.db.execute(
                            """
                            SELECT h.publication, h.version
                            FROM history h
                            JOIN publications p ON p.id = h.publication
                            WHERE h.path = ?
                              AND h.publication > ?
                              AND h.publication <= ?
                              AND (p.session IS NULL OR p.session != ?)
                            ORDER BY h.publication ASC
                            LIMIT 1
                            """,
                            (in_path, iw.basis, session_basis, self.session),
                        ).fetchone()

                    in_live = live.get(in_path)
                    if post_ev is None and post_pub is None:
                        if in_live is not None:
                            in_flight_reads[in_path] = (in_live.version_id, in_live.version, in_live.tier)
                            in_flight_read_ns[in_path] = iw.ts_ns
                    else:
                        in_flight_reads[in_path] = self._resolve_version_before_in_flight(
                            in_path,
                            iw,
                            in_live,
                            post_ev,
                            post_pub,
                            prior_ver_tuple,
                        )
                        in_flight_read_ns[in_path] = iw.ts_ns

            live_art = live[art_path]
            in_flight_exact: dict[str, dict[str, tuple[int, int, Tier]]] = {}
            if prior_prod is not None and art_path in prior_prod.exact_artifact_inputs:
                in_flight_exact[art_path] = dict(in_flight_reads)
            producers[art_path] = _ActivityInfo(
                act_id=iw.act_id,
                session_id=iw.session_id,
                cmd=iw.cmd,
                cwd=iw.cwd,
                exit_code=None,
                duration_ms=None,
                started_ns=iw.started_ns,
                ended_ns=None,
                rowid=iw.rowid,
                reads=in_flight_reads,
                writes={art_path: (live_art.version_id, live_art.version, live_art.tier)},
                read_first_ns=in_flight_read_ns,
                write_done_ns={art_path: iw.ts_ns},
                exact_artifact_inputs=in_flight_exact,
            )

    def _load_graph_state(
        self,
    ) -> tuple[
        dict[str, LiveFileNode],
        dict[str, _ActivityInfo],
        dict[str, _ActivityInfo],
        set[str],
        set[str],
        set[str],
    ]:
        """Load live files, activities, live-artifact producers, known/trunk paths & trunk dirs."""
        with self.store.read_transaction():
            sess_row = self.store.session(self.session)
            session_basis = int(sess_row["basis"])
            max_pub = max(session_basis, int(sess_row["dispatch"]))

            # 1. Live non-directory files in this session.
            live: dict[str, LiveFileNode] = {}
            for row in self.store.snapshot(self.session):
                path = str(row["path"])
                mode = int(row["mode"])
                if path == "/" or not mode or stat.S_ISDIR(mode):
                    continue
                live[path] = LiveFileNode(
                    path=path,
                    version_id=int(row["version_id"]),
                    version=int(row["version"]),
                    tier=Tier(int(row["tier"])),
                    mode=mode,
                    sha256=row["sha256"],
                )

            # Collect paths that actually existed in this session's trunk history/dispatch
            # or in this session itself so cross-session unpublished private drafts are
            # never leaked as "now deleted".
            known_paths: set[str] = set(live)
            trunk_paths: set[str] = set()
            trunk_dirs: set[str] = {"/"}
            for hr in self.store.db.execute(
                """
                SELECT DISTINCT h.path
                FROM history h
                JOIN versions v ON v.id = h.version
                WHERE h.publication <= ? AND v.mode != 0
                """,
                (max_pub,),
            ).fetchall():
                known_paths.add(str(hr["path"]))
            for thr in self.store.db.execute(
                """
                WITH latest_h AS (
                    SELECT path, MAX(publication) AS pub
                    FROM history
                    GROUP BY path
                )
                SELECT h.path, v.mode
                FROM latest_h lh
                JOIN history h ON h.path = lh.path AND h.publication = lh.pub
                JOIN versions v ON v.id = h.version
                WHERE v.mode != 0
                """
            ).fetchall():
                rel = str(thr["path"])
                mode = int(thr["mode"])
                if stat.S_ISDIR(mode):
                    trunk_dirs.add(rel)
                else:
                    trunk_paths.add(rel)
                anc = parent_path(rel)
                while anc and anc != "/":
                    trunk_dirs.add(anc)
                    anc = parent_path(anc)
            for cr in self.store.db.execute(
                "SELECT DISTINCT path FROM changes WHERE session = ?",
                (self.session,),
            ).fetchall():
                known_paths.add(str(cr["path"]))
            for er in self.store.db.execute(
                "SELECT DISTINCT path FROM events WHERE session = ?",
                (self.session,),
            ).fetchall():
                known_paths.add(str(er["path"]))

            # 2. Load completed activities (ended_ns IS NOT NULL) along with their read/write edges.
            act_rows = self.store.db.execute(
                """
                SELECT rowid, act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns
                FROM activities
                WHERE ended_ns IS NOT NULL
                ORDER BY COALESCE(ended_ns, started_ns) ASC, rowid ASC
                """
            ).fetchall()

            activities: dict[str, _ActivityInfo] = {}
            for r in act_rows:
                aid = str(r["act_id"])
                activities[aid] = _ActivityInfo(
                    act_id=aid,
                    session_id=str(r["session_id"]),
                    cmd=str(r["cmd"]),
                    cwd=str(r["cwd"]),
                    exit_code=int(r["exit_code"]) if r["exit_code"] is not None else None,
                    duration_ms=int(r["duration_ms"]) if r["duration_ms"] is not None else None,
                    started_ns=int(r["started_ns"]),
                    ended_ns=int(r["ended_ns"]) if r["ended_ns"] is not None else None,
                    rowid=int(r["rowid"]),
                    reads={},
                    writes={},
                )

            if activities:
                read_cols = {
                    str(r["name"])
                    for r in self.store.db.execute("PRAGMA table_info(pf_activity_reads)").fetchall()
                }
                read_ts_select = "r.first_read_ns" if "first_read_ns" in read_cols else "NULL AS first_read_ns"
                read_rows = self.store.db.execute(
                    f"""
                    SELECT r.act_id, r.path, v.id AS version_id, v.version, v.tier, {read_ts_select}
                    FROM pf_activity_reads r
                    JOIN versions v ON v.id = r.version
                    """
                ).fetchall()
                for rr in read_rows:
                    info = activities.get(str(rr["act_id"]))
                    if info is not None:
                        rpath = str(rr["path"])
                        info.reads[rpath] = (
                            int(rr["version_id"]),
                            int(rr["version"]),
                            Tier(int(rr["tier"])),
                        )
                        info.read_first_ns[rpath] = (
                            int(rr["first_read_ns"]) if rr["first_read_ns"] is not None else None
                        )

                write_cols = {
                    str(r["name"])
                    for r in self.store.db.execute("PRAGMA table_info(pf_activity_writes)").fetchall()
                }
                write_ts_select = "w.write_done_ns" if "write_done_ns" in write_cols else "NULL AS write_done_ns"
                exact_select = "w.exact_causal" if "exact_causal" in write_cols else "NULL AS exact_causal"
                write_rows = self.store.db.execute(
                    f"""
                    SELECT w.act_id, w.path, v.id AS version_id, v.version, v.tier,
                           {write_ts_select}, {exact_select}
                    FROM pf_activity_writes w
                    JOIN versions v ON v.id = w.version
                    """
                ).fetchall()
                for wr in write_rows:
                    info = activities.get(str(wr["act_id"]))
                    if info is not None:
                        wpath = str(wr["path"])
                        info.writes[wpath] = (
                            int(wr["version_id"]),
                            int(wr["version"]),
                            Tier(int(wr["tier"])),
                        )
                        info.write_done_ns[wpath] = (
                            int(wr["write_done_ns"]) if wr["write_done_ns"] is not None else None
                        )
                        if wr["exact_causal"]:
                            info.exact_artifact_inputs.setdefault(wpath, {})

                try:
                    ai_rows = self.store.db.execute(
                        """
                        SELECT ai.act_id, ai.artifact_path, ai.artifact_version,
                               ai.input_path, v.id AS input_version_id,
                               v.version AS input_version_num, v.tier AS input_tier
                        FROM pf_artifact_inputs ai
                        JOIN versions v ON v.id = ai.input_version
                        """
                    ).fetchall()
                    for air in ai_rows:
                        info = activities.get(str(air["act_id"]))
                        if info is None:
                            continue
                        apath = str(air["artifact_path"])
                        avid = int(air["artifact_version"])
                        w_entry = info.writes.get(apath)
                        if w_entry is not None and w_entry[0] != avid:
                            continue
                        info.exact_artifact_inputs.setdefault(apath, {})[str(air["input_path"])] = (
                            int(air["input_version_id"]),
                            int(air["input_version_num"]),
                            Tier(int(air["input_tier"])),
                        )
                except sqlite3.OperationalError:
                    pass

                try:
                    ti_rows = self.store.db.execute(
                        """
                        SELECT ti.act_id, ti.test_group, ti.input_path,
                               v.id AS input_version_id, v.version AS input_version_num,
                               v.tier AS input_tier
                        FROM pf_test_inputs ti
                        JOIN versions v ON v.id = ti.input_version
                        """
                    ).fetchall()
                    for tir in ti_rows:
                        info = activities.get(str(tir["act_id"]))
                        if info is None:
                            continue
                        info.test_inputs.setdefault(str(tir["test_group"]), {})[str(tir["input_path"])] = (
                            int(tir["input_version_id"]),
                            int(tir["input_version_num"]),
                            Tier(int(tir["input_tier"])),
                        )
                except sqlite3.OperationalError:
                    pass

                try:
                    tc_cols = {
                        str(r["name"])
                        for r in self.store.db.execute("PRAGMA table_info(pf_activity_test_cases)").fetchall()
                    }
                    tg_select = "test_group" if "test_group" in tc_cols else "NULL AS test_group"
                    te_select = "test_ended_ns" if "test_ended_ns" in tc_cols else "NULL AS test_ended_ns"
                    case_rows = self.store.db.execute(
                        f"""
                        SELECT act_id, framework, nodeid, status, duration_ms, message_head, file_path,
                               {tg_select}, {te_select}
                        FROM pf_activity_test_cases
                        ORDER BY rowid ASC
                        """
                    ).fetchall()
                    for cr in case_rows:
                        info = activities.get(str(cr["act_id"]))
                        if info is not None:
                            fw = str(cr["framework"])
                            if info.test_framework is None:
                                info.test_framework = fw
                            info.test_cases.append(
                                TestCaseOutcome(
                                    nodeid=str(cr["nodeid"]),
                                    status=TestCaseStatus(str(cr["status"])),
                                    duration_ms=int(cr["duration_ms"]) if cr["duration_ms"] is not None else None,
                                    message_head=cr["message_head"],
                                    file_path=cr["file_path"],
                                    test_group=str(cr["test_group"]) if cr["test_group"] is not None else None,
                                    test_ended_ns=int(cr["test_ended_ns"]) if cr["test_ended_ns"] is not None else None,
                                    framework=fw,
                                )
                            )
                except sqlite3.OperationalError:
                    pass

            # Record paths observed in this session's own activities as session-known.
            for act in activities.values():
                if act.session_id == self.session:
                    known_paths.update(act.reads)
                    known_paths.update(act.writes)
                    for exact_map in act.exact_artifact_inputs.values():
                        known_paths.update(exact_map)
                    for test_in_map in act.test_inputs.values():
                        known_paths.update(test_in_map)

            # 3. For each live tracked artifact (Tier 2 or orthogonal `[derived]`), identify
            #    the latest producer activity that wrote its current version_id. Prefer
            #    activities from this session when tied, otherwise latest ended_ns / rowid.
            #    Non-derived Tier-1 source files edited via shell commands are human-authored
            #    sources, not derived artifacts.
            policy = self.store.resolve_policy(self.session)
            producers: dict[str, _ActivityInfo] = {}
            latest_prior_producer_by_path: dict[str, _ActivityInfo] = {}
            ordered_acts = sorted(
                activities.values(),
                key=lambda a: (
                    1 if a.session_id == self.session else 0,
                    a.ended_ns or a.started_ns,
                    a.rowid,
                ),
            )
            for act in ordered_acts:
                for wpath, (wvid, _, _) in act.writes.items():
                    node = live.get(wpath)
                    if node is not None and self._is_tracked_artifact(node, policy):
                        latest_prior_producer_by_path[wpath] = act
                        if node.version_id == wvid:
                            producers[wpath] = act

            # 3b. Incorporate live tracked artifact writes flushed inside an active in-flight
            #     compound command (same atomic read transaction).
            self._overlay_in_flight_producers_in_tx(
                session_basis=session_basis,
                live=live,
                producers=producers,
                latest_prior_producer_by_path=latest_prior_producer_by_path,
                policy=policy,
            )

        return live, activities, producers, known_paths, trunk_paths, trunk_dirs

    def live_artifact_upstream_reads(
        self,
        artifact_paths: Collection[str] | None = None,
    ) -> dict[str, tuple[str, ...]]:
        """Map live Tier 2 artifact path -> sorted causal upstream read paths (direct + transitive)."""
        _, _, producers, _, _, _ = self._load_graph_state()
        targets = (
            [p for p in artifact_paths if p in producers]
            if artifact_paths is not None
            else sorted(producers)
        )
        result: dict[str, tuple[str, ...]] = {}
        for art_path in targets:
            visited: set[str] = {art_path}
            upstream: set[str] = set()
            stack: list[str] = [art_path]
            while stack:
                cur = stack.pop()
                prod = producers.get(cur)
                if prod is None:
                    continue
                for in_path in _causal_reads_for_artifact(prod, cur):
                    upstream.add(in_path)
                    if in_path not in visited and in_path in producers:
                        visited.add(in_path)
                        stack.append(in_path)
            if upstream:
                result[art_path] = tuple(sorted(upstream))
        return result

    def _direct_drifts_for_activity(
        self,
        act: _ActivityInfo,
        live: dict[str, LiveFileNode],
        *,
        exclude_self_path: str | None = None,
        known_paths: set[str] | None = None,
        max_read_ns: int | None = None,
        input_override: Mapping[str, tuple[int, int, Tier]] | None = None,
    ) -> list[InputDrift]:
        drifts: list[InputDrift] = []
        if input_override is not None:
            exact_inputs: Mapping[str, tuple[int, int, Tier]] | None = input_override
        elif exclude_self_path is not None:
            exact_inputs = act.exact_artifact_inputs.get(exclude_self_path)
        else:
            exact_inputs = None
        input_items = sorted(exact_inputs.items()) if exact_inputs is not None else sorted(act.reads.items())
        for in_path, (read_vid, read_vnum, _) in input_items:
            if exclude_self_path is not None and in_path == exclude_self_path:
                continue
            if exact_inputs is None and max_read_ns is not None:
                read_ns = act.read_first_ns.get(in_path)
                if read_ns is not None and read_ns > max_read_ns:
                    continue
            live_node = live.get(in_path)
            # If the activity itself produced the current live version of `in_path` (in-place edit),
            # do not treat its own pre-edit read as staleness unless `in_path` was written strictly
            # after the artifact whose freshness is being evaluated (`max_read_ns`).
            written = act.writes.get(in_path)
            if written is not None and live_node is not None and live_node.version_id == written[0]:
                in_write_ns = act.write_done_ns.get(in_path)
                if max_read_ns is None or in_write_ns is None or in_write_ns <= max_read_ns:
                    continue
            if live_node is None:
                # Never leak another session's unpublished private draft paths as "now deleted":
                # only report cross-session deletion if `in_path` existed in this session's
                # trunk history/dispatch or in this session itself.
                if (
                    act.session_id != self.session
                    and known_paths is not None
                    and in_path not in known_paths
                ):
                    continue
                drifts.append(
                    InputDrift(
                        input_path=in_path,
                        built_from_version_id=read_vid,
                        built_from_version=read_vnum,
                        current_version_id=None,
                        current_version=None,
                        deleted=True,
                    )
                )
            elif live_node.version_id != read_vid:
                drifts.append(
                    InputDrift(
                        input_path=in_path,
                        built_from_version_id=read_vid,
                        built_from_version=read_vnum,
                        current_version_id=live_node.version_id,
                        current_version=live_node.version,
                        deleted=False,
                    )
                )
        return drifts

    def _compute_stale_artifacts(
        self,
        live: dict[str, LiveFileNode],
        producers: dict[str, _ActivityInfo],
        known_paths: set[str] | None = None,
        trunk_paths: set[str] | None = None,
        trunk_dirs: set[str] | None = None,
    ) -> dict[str, StaleArtifactDetail]:
        trunk_path_set = trunk_paths or set()
        trunk_dir_set = trunk_dirs if trunk_dirs is not None else {"/"}

        def _scope_flags(path: str) -> tuple[bool, bool]:
            in_trunk = path in trunk_path_set
            in_trunk_dir = in_trunk or (parent_path(path) in trunk_dir_set)
            return in_trunk, in_trunk_dir

        # Pass 1: Direct artifact staleness (OS-level happens-before filtered).
        stale_artifacts: dict[str, StaleArtifactDetail] = {}
        for art_path, prod_act in sorted(producers.items()):
            node = live[art_path]
            direct = self._direct_drifts_for_activity(
                prod_act,
                live,
                exclude_self_path=art_path,
                known_paths=known_paths,
                max_read_ns=prod_act.write_done_ns.get(art_path),
            )
            if direct:
                deduped = _dedupe_drifts(direct)
                in_trunk, in_trunk_dir = _scope_flags(art_path)
                stale_artifacts[art_path] = StaleArtifactDetail(
                    artifact_path=art_path,
                    artifact_version_id=node.version_id,
                    artifact_version=node.version,
                    artifact_tier=node.tier,
                    producer_act_id=prod_act.act_id,
                    producer_cmd=prod_act.cmd,
                    producer_exit_code=prod_act.exit_code,
                    direct_drifts=deduped,
                    transitive_via=(),
                    root_drifts=deduped,
                    in_trunk=in_trunk,
                    in_trunk_dir=in_trunk_dir,
                )

        # Pass 2: Transitive artifact staleness propagation (fixed-point, happens-before filtered).
        changed = True
        while changed:
            changed = False
            for art_path, prod_act in sorted(producers.items()):
                if art_path in stale_artifacts:
                    continue
                node = live[art_path]
                via: list[str] = []
                roots: list[InputDrift] = []
                for in_path in _causal_reads_for_artifact(prod_act, art_path):
                    upstream_stale = stale_artifacts.get(in_path)
                    if upstream_stale is not None:
                        via.append(in_path)
                        roots.extend(upstream_stale.root_drifts)
                if via:
                    in_trunk, in_trunk_dir = _scope_flags(art_path)
                    stale_artifacts[art_path] = StaleArtifactDetail(
                        artifact_path=art_path,
                        artifact_version_id=node.version_id,
                        artifact_version=node.version,
                        artifact_tier=node.tier,
                        producer_act_id=prod_act.act_id,
                        producer_cmd=prod_act.cmd,
                        producer_exit_code=prod_act.exit_code,
                        direct_drifts=(),
                        transitive_via=tuple(sorted(set(via))),
                        root_drifts=_dedupe_drifts(roots),
                        in_trunk=in_trunk,
                        in_trunk_dir=in_trunk_dir,
                    )
                    changed = True

        return stale_artifacts

    def _latest_test_cases(
        self,
        activities: dict[str, _ActivityInfo],
        producers: dict[str, _ActivityInfo],
    ) -> dict[tuple[str, str], tuple[_ActivityInfo, TestCaseOutcome]]:
        """Map each observed `(framework, nodeid)` to its latest relevant `(activity, case)` execution."""
        relevant_act_ids: set[str] = {a.act_id for a in activities.values() if a.session_id == self.session}
        relevant_act_ids.update(p.act_id for p in producers.values() if p.act_id in activities)
        latest: dict[tuple[str, str], tuple[_ActivityInfo, TestCaseOutcome]] = {}
        ordered = sorted(
            (activities[aid] for aid in relevant_act_ids if activities[aid].test_cases),
            key=lambda a: (
                a.ended_ns or a.started_ns,
                1 if a.session_id == self.session else 0,
                a.rowid,
            ),
        )
        for act in ordered:
            for case in act.test_cases:
                fw = case.framework or act.test_framework or "unknown"
                fp = case.file_path
                if fp and case.nodeid == fp and case.status == TestCaseStatus.PASS:
                    # A later file-level PASS supersedes earlier case-level records for the same (framework, file_path).
                    to_drop = [
                        key
                        for key, (old_act, old_case) in latest.items()
                        if key[0] == fw
                        and (old_act.act_id, old_case.test_group) != (act.act_id, case.test_group)
                        and "::" in key[1]
                        and (old_case.file_path == fp or key[1].split("::", 1)[0] == fp)
                    ]
                    for key in to_drop:
                        del latest[key]
                elif "::" in case.nodeid:
                    # A later case-level result supersedes any earlier file-level record (PASS/FAIL/ERROR) for that file.
                    case_fp = fp or case.nodeid.split("::", 1)[0]
                    if case_fp:
                        file_key = (fw, case_fp)
                        prev = latest.get(file_key)
                        if (
                            prev is not None
                            and (prev[0].act_id, prev[1].test_group) != (act.act_id, case.test_group)
                            and prev[1].file_path == case_fp
                            and prev[1].nodeid == prev[1].file_path
                        ):
                            del latest[file_key]
                latest[(fw, case.nodeid)] = (act, case)
        return latest

    def _activity_staleness_detail(
        self,
        act: _ActivityInfo,
        live: dict[str, LiveFileNode],
        stale_artifacts: dict[str, StaleArtifactDetail],
        known_paths: set[str] | None = None,
        *,
        test_group: str | None = None,
        test_ended_ns: int | None = None,
    ) -> tuple[tuple[InputDrift, ...], tuple[str, ...], tuple[InputDrift, ...]]:
        group_inputs = act.test_inputs.get(test_group) if test_group is not None else None
        active_inputs = group_inputs if group_inputs is not None else act.reads
        if not active_inputs:
            return (), (), ()
        direct = self._direct_drifts_for_activity(
            act,
            live,
            known_paths=known_paths,
            max_read_ns=test_ended_ns,
            input_override=group_inputs,
        )
        via: list[str] = []
        roots: list[InputDrift] = list(direct)
        for in_path in sorted(active_inputs):
            if (
                in_path in act.writes
                and live.get(in_path) is not None
                and live[in_path].version_id == act.writes[in_path][0]
            ):
                in_write_ns = act.write_done_ns.get(in_path)
                if test_ended_ns is None or in_write_ns is None or in_write_ns <= test_ended_ns:
                    continue
            upstream = stale_artifacts.get(in_path)
            if upstream is not None:
                via.append(in_path)
                roots.extend(upstream.root_drifts)
        return _dedupe_drifts(direct), tuple(sorted(set(via))), _dedupe_drifts(roots)

    @staticmethod
    def _group_cases(act: _ActivityInfo, case: TestCaseOutcome) -> list[TestCaseOutcome]:
        if case.test_group is None:
            return [c for c in act.test_cases if c.test_group is None]
        return [c for c in act.test_cases if c.test_group == case.test_group]

    @classmethod
    def _sibling_case_files(cls, act: _ActivityInfo, case: TestCaseOutcome) -> set[str]:
        """Return other test files executed in the same `(act_id, test_group)`."""
        if not case.file_path:
            return set()
        return {
            c.file_path
            for c in cls._group_cases(act, case)
            if c.file_path and c.file_path != case.file_path
        }

    @classmethod
    def _case_matches_paths(
        cls,
        act: _ActivityInfo,
        case: TestCaseOutcome,
        paths: set[str],
    ) -> bool:
        """Precision filter: if ONLY specific test file(s) in this group changed, pinpoint only their cases."""
        if not paths:
            return False
        known_case_files = {c.file_path for c in cls._group_cases(act, case) if c.file_path}
        if known_case_files and paths.issubset(known_case_files):
            return case.file_path in paths
        return True

    def _compute_stale_tests(
        self,
        live: dict[str, LiveFileNode],
        activities: dict[str, _ActivityInfo],
        producers: dict[str, _ActivityInfo],
        stale_artifacts: dict[str, StaleArtifactDetail],
        known_paths: set[str] | None = None,
    ) -> list[StaleTestRecord]:
        latest_cases = self._latest_test_cases(activities, producers)
        stale_tests: list[StaleTestRecord] = []
        act_cache: dict[
            tuple[str, str | None],
            tuple[tuple[InputDrift, ...], tuple[str, ...], tuple[InputDrift, ...]],
        ] = {}
        for (framework, _nodeid), (act, case) in sorted(latest_cases.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            cache_key = (act.act_id, case.test_group)
            if cache_key not in act_cache:
                act_cache[cache_key] = self._activity_staleness_detail(
                    act,
                    live,
                    stale_artifacts,
                    known_paths=known_paths,
                    test_group=case.test_group,
                    test_ended_ns=case.test_ended_ns,
                )
            direct, via, roots = act_cache[cache_key]
            if not direct and not via:
                continue
            drift_paths = {d.input_path for d in (direct if direct else roots)}
            if not self._case_matches_paths(act, case, drift_paths):
                continue
            siblings = self._sibling_case_files(act, case)
            if siblings:
                case_direct = tuple(d for d in direct if d.input_path not in siblings)
                case_via = tuple(p for p in via if p not in siblings)
                case_roots = tuple(d for d in roots if d.input_path not in siblings)
            else:
                case_direct, case_via, case_roots = direct, via, roots
            if not case_direct and not case_via:
                continue
            stale_tests.append(
                StaleTestRecord(
                    act_id=act.act_id,
                    framework=framework,
                    nodeid=case.nodeid,
                    last_status=case.status,
                    message_head=case.message_head,
                    file_path=case.file_path,
                    direct_drifts=case_direct,
                    transitive_via=case_via,
                    root_drifts=case_roots,
                )
            )
        return stale_tests

    def analyze(self) -> StalenessReport:
        """Return full non-blocking `STALE ARTIFACTS` and `STALE TESTS` for the session."""
        live, activities, producers, known_paths, trunk_paths, trunk_dirs = self._load_graph_state()
        stale_artifacts_map = self._compute_stale_artifacts(
            live,
            producers,
            known_paths=known_paths,
            trunk_paths=trunk_paths,
            trunk_dirs=trunk_dirs,
        )
        stale_tests = self._compute_stale_tests(
            live,
            activities,
            producers,
            stale_artifacts_map,
            known_paths=known_paths,
        )
        ordered_artifacts = tuple(
            sorted(stale_artifacts_map.values(), key=lambda a: (a.scope_rank, a.artifact_path))
        )
        return StalenessReport(
            session_id=self.session,
            stale_artifacts=ordered_artifacts,
            stale_tests=tuple(stale_tests),
        )

    def _resolve_target_paths(self, paths: Sequence[str], *, cwd: str = ".") -> tuple[str, ...]:
        if not paths:
            drafts = self.store.drafts(self.session)
            return tuple(sorted({str(d["path"]) for d in drafts if d["path"] != "/"}))

        norm_cwd = "" if cwd in ("", ".", "/") else cwd.strip("/")
        resolved: list[str] = []
        seen: set[str] = set()
        for raw in paths:
            cleaned = raw.strip()
            if not cleaned:
                continue
            if cleaned.startswith("/") or not norm_cwd:
                candidate = normalize_relpath(cleaned)
            else:
                joined = posixpath.normpath(posixpath.join(norm_cwd, cleaned))
                candidate = normalize_relpath(joined)
            if candidate not in seen:
                seen.add(candidate)
                resolved.append(candidate)
        return tuple(resolved)

    def impact(self, paths: Sequence[str] = (), *, cwd: str = ".") -> ImpactReport:
        """Compute impacted stale & fresh artifacts and test cases for `paths` (or current drafts)."""
        live, activities, producers, known_paths, trunk_paths, trunk_dirs = self._load_graph_state()
        stale_artifacts_map = self._compute_stale_artifacts(
            live,
            producers,
            known_paths=known_paths,
            trunk_paths=trunk_paths,
            trunk_dirs=trunk_dirs,
        )
        all_stale_tests = self._compute_stale_tests(
            live,
            activities,
            producers,
            stale_artifacts_map,
            known_paths=known_paths,
        )
        targets = self._resolve_target_paths(paths, cwd=cwd)

        if not paths and not targets:
            # No explicit paths and no local drafts: return global session staleness (e.g. from peer updates).
            return ImpactReport(
                session_id=self.session,
                target_paths=(),
                stale_artifacts=tuple(
                    sorted(stale_artifacts_map.values(), key=lambda a: (a.scope_rank, a.artifact_path))
                ),
                fresh_artifacts=(),
                stale_tests=tuple(all_stale_tests),
                fresh_tests=(),
            )

        target_set = set(targets)

        # Build forward dependency closure from `target_set` across live artifact producers.
        # artifact_via[artifact_path] = set of direct upstream paths in closure that led to it.
        closure_paths: set[str] = set(target_set)
        artifact_via: dict[str, set[str]] = {}
        changed = True
        while changed:
            changed = False
            for art_path, prod_act in sorted(producers.items()):
                matching_inputs = {
                    p for p in _causal_reads_for_artifact(prod_act, art_path) if p in closure_paths
                }
                if matching_inputs:
                    prev_via = artifact_via.setdefault(art_path, set())
                    if not matching_inputs.issubset(prev_via):
                        prev_via.update(matching_inputs)
                        changed = True
                    if art_path not in closure_paths:
                        closure_paths.add(art_path)
                        changed = True

        # Select impacted stale vs fresh artifacts.
        impacted_stale_artifacts: list[StaleArtifactDetail] = []
        impacted_fresh_artifacts: list[DependentArtifact] = []

        # Include any queried path itself if it is a stale artifact, plus all downstream closure artifacts.
        candidate_artifact_paths = sorted(set(artifact_via) | (target_set & set(stale_artifacts_map)))
        for art_path in candidate_artifact_paths:
            stale_detail = stale_artifacts_map.get(art_path)
            if stale_detail is not None:
                impacted_stale_artifacts.append(stale_detail)
            elif art_path in producers and art_path in live:
                node = live[art_path]
                prod = producers[art_path]
                impacted_fresh_artifacts.append(
                    DependentArtifact(
                        artifact_path=art_path,
                        artifact_version=node.version,
                        artifact_tier=node.tier,
                        producer_act_id=prod.act_id,
                        producer_cmd=prod.cmd,
                        via_paths=tuple(sorted(artifact_via.get(art_path, ()))),
                    )
                )

        # Select impacted stale vs fresh latest test cases (per (framework, nodeid)).
        stale_test_by_key = {(st.framework, st.nodeid): st for st in all_stale_tests}
        latest_cases = self._latest_test_cases(activities, producers)
        impacted_stale_tests: list[StaleTestRecord] = []
        impacted_fresh_tests: list[DependentTest] = []

        for (framework, nodeid), (act, case) in sorted(latest_cases.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            case_inputs = (
                act.test_inputs[case.test_group]
                if case.test_group is not None and case.test_group in act.test_inputs
                else act.reads
            )
            matched_reads = sorted(p for p in case_inputs if p in closure_paths)
            if not matched_reads:
                continue
            if not self._case_matches_paths(act, case, set(matched_reads)):
                continue
            siblings = self._sibling_case_files(act, case)
            if siblings:
                matched_reads = [p for p in matched_reads if p not in siblings]
                if not matched_reads:
                    continue
            st = stale_test_by_key.get((framework, nodeid))
            if st is not None:
                impacted_stale_tests.append(st)
            else:
                impacted_fresh_tests.append(
                    DependentTest(
                        act_id=act.act_id,
                        framework=framework,
                        nodeid=case.nodeid,
                        status=case.status,
                        message_head=case.message_head,
                        file_path=case.file_path,
                        via_paths=tuple(matched_reads),
                    )
                )

        impacted_stale_artifacts.sort(key=lambda a: (a.scope_rank, a.artifact_path))

        return ImpactReport(
            session_id=self.session,
            target_paths=targets,
            stale_artifacts=tuple(impacted_stale_artifacts),
            fresh_artifacts=tuple(impacted_fresh_artifacts),
            stale_tests=tuple(impacted_stale_tests),
            fresh_tests=tuple(impacted_fresh_tests),
        )
