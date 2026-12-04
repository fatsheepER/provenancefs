"""Universal reverse dependency and non-blocking staleness engine for ProvenanceFS v2.

Completely language- and test-framework-agnostic:
- Derives `STALE ARTIFACTS` (direct and transitive) by walking `pf_activity_writes`
  and `pf_activity_reads` against the session's live workspace versions.
- Derives `STALE COMMANDS` across the latest run of each normalized `(cmd, cwd)`,
  automatically clearing staleness when a command is re-executed against current inputs
  (even if the rebuilt artifact happens to be byte-identical).
- Powers `pf status`, `pf impact [paths...]`, and `pf check` without ever blocking
  execution or publication.
"""

from __future__ import annotations

import posixpath
import sqlite3
import stat
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .contracts import StaleArtifactRecord, Tier, normalize_relpath, validate_identifier
from .plugin_api import TestCaseOutcome, TestCaseStatus
from .store import Store


def normalize_command_key(cmd: str, cwd: str = ".") -> tuple[str, str]:
    """Return a canonical `(cmd, cwd)` identity for deduplicating repeated runs."""
    norm_cmd = " ".join(cmd.strip().split())
    raw_cwd = (cwd or ".").strip()
    norm_cwd = posixpath.normpath(raw_cwd) if raw_cwd else "."
    if not norm_cwd:
        norm_cwd = "."
    return (norm_cmd, norm_cwd)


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

    @property
    def handle(self) -> str:
        return f"{self.artifact_path}@v{self.artifact_version}"

    @property
    def is_transitive(self) -> bool:
        return not self.direct_drifts and bool(self.transitive_via)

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
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class StaleCommandRecord:
    """Non-blocking staleness record for the latest run of an observed command."""

    act_id: str
    session_id: str
    cmd: str
    cwd: str
    exit_code: int | None
    duration_ms: int | None
    direct_drifts: tuple[InputDrift, ...] = ()
    transitive_via: tuple[str, ...] = ()
    root_drifts: tuple[InputDrift, ...] = ()
    produced_paths: tuple[str, ...] = ()

    @property
    def is_transitive(self) -> bool:
        return not self.direct_drifts and bool(self.transitive_via)

    def format_compact(self, *, max_cmd_chars: int = 120) -> str:
        rc = "running" if self.exit_code is None else f"exit={self.exit_code}"
        cmd_preview = compact_cmd(self.cmd, max_chars=max_cmd_chars)
        if self.direct_drifts:
            reasons = "; ".join(d.format_short() for d in self.direct_drifts)
            return f"{self.act_id}: {cmd_preview} ({rc}; {reasons})"
        via_str = ", ".join(self.transitive_via)
        if self.root_drifts:
            root_str = "; ".join(d.format_short() for d in self.root_drifts)
            return f"{self.act_id}: {cmd_preview} ({rc}; via {via_str}; {root_str})"
        return f"{self.act_id}: {cmd_preview} ({rc}; via {via_str})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "session_id": self.session_id,
            "cmd": self.cmd,
            "cwd": self.cwd,
            "exit_code": self.exit_code,
            "duration_ms": self.duration_ms,
            "is_transitive": self.is_transitive,
            "direct_drifts": [d.to_dict() for d in self.direct_drifts],
            "transitive_via": list(self.transitive_via),
            "root_drifts": [d.to_dict() for d in self.root_drifts],
            "produced_paths": list(self.produced_paths),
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
class DependentCommand:
    """A currently fresh latest command known to read a queried target path (directly or via artifact)."""

    act_id: str
    cmd: str
    cwd: str
    exit_code: int | None
    via_paths: tuple[str, ...] = ()

    def format_compact(self, *, max_cmd_chars: int = 120) -> str:
        cmd_preview = compact_cmd(self.cmd, max_chars=max_cmd_chars)
        rc = self.exit_code if self.exit_code is not None else "running"
        return f"{self.act_id}: {cmd_preview} (exit={rc})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "cmd": self.cmd,
            "cwd": self.cwd,
            "exit_code": self.exit_code,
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
    stale_commands: tuple[StaleCommandRecord, ...]
    stale_tests: tuple[StaleTestRecord, ...] = ()

    @property
    def is_fresh(self) -> bool:
        return not self.stale_artifacts and not self.stale_commands and not self.stale_tests

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "fresh": self.is_fresh,
            "stale_artifact_count": len(self.stale_artifacts),
            "stale_command_count": len(self.stale_commands),
            "stale_test_count": len(self.stale_tests),
            "stale_artifacts": [a.to_dict() for a in self.stale_artifacts],
            "stale_commands": [c.to_dict() for c in self.stale_commands],
            "stale_tests": [t.to_dict() for t in self.stale_tests],
        }


@dataclass(frozen=True, slots=True)
class ImpactReport:
    """Path-scoped reverse dependency & staleness report (`pf impact [paths...]`)."""

    session_id: str
    target_paths: tuple[str, ...]
    stale_artifacts: tuple[StaleArtifactDetail, ...]
    stale_commands: tuple[StaleCommandRecord, ...]
    fresh_artifacts: tuple[DependentArtifact, ...] = ()
    fresh_commands: tuple[DependentCommand, ...] = ()
    stale_tests: tuple[StaleTestRecord, ...] = ()
    fresh_tests: tuple[DependentTest, ...] = ()

    @property
    def is_fresh(self) -> bool:
        return not self.stale_artifacts and not self.stale_commands and not self.stale_tests

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "target_paths": list(self.target_paths),
            "fresh": self.is_fresh,
            "stale_artifact_count": len(self.stale_artifacts),
            "stale_command_count": len(self.stale_commands),
            "stale_test_count": len(self.stale_tests),
            "stale_artifacts": [a.to_dict() for a in self.stale_artifacts],
            "stale_commands": [c.to_dict() for c in self.stale_commands],
            "stale_tests": [t.to_dict() for t in self.stale_tests],
            "fresh_artifacts": [a.to_dict() for a in self.fresh_artifacts],
            "fresh_commands": [c.to_dict() for c in self.fresh_commands],
            "fresh_tests": [t.to_dict() for t in self.fresh_tests],
        }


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
    test_framework: str | None = None
    test_cases: list[TestCaseOutcome] = field(default_factory=list)


def _dedupe_drifts(drifts: Sequence[InputDrift]) -> tuple[InputDrift, ...]:
    seen: dict[tuple[str, int, int | None, bool], InputDrift] = {}
    for d in drifts:
        key = (d.input_path, d.built_from_version, d.current_version, d.deleted)
        seen.setdefault(key, d)
    return tuple(sorted(seen.values(), key=lambda x: (x.input_path, x.built_from_version)))


class StalenessEngine:
    """Computes `STALE ARTIFACTS`, `STALE COMMANDS`, and reverse impact graphs."""

    def __init__(self, store: Store, session: str) -> None:
        self.store = store
        self.session = validate_identifier(session, field_name="session")
        self.store.session(self.session)

    def _load_graph_state(
        self,
    ) -> tuple[
        dict[str, LiveFileNode],
        dict[str, _ActivityInfo],
        dict[str, _ActivityInfo],
        dict[tuple[str, str], _ActivityInfo],
        set[str],
    ]:
        """Load live files, activities, live-artifact producers, latest-per-command map, and session-known paths."""
        with self.store.read_transaction():
            sess_row = self.store.session(self.session)
            max_pub = max(int(sess_row["basis"]), int(sess_row["dispatch"]))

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
                read_rows = self.store.db.execute(
                    """
                    SELECT r.act_id, r.path, v.id AS version_id, v.version, v.tier
                    FROM pf_activity_reads r
                    JOIN versions v ON v.id = r.version
                    """
                ).fetchall()
                for rr in read_rows:
                    info = activities.get(str(rr["act_id"]))
                    if info is not None:
                        info.reads[str(rr["path"])] = (
                            int(rr["version_id"]),
                            int(rr["version"]),
                            Tier(int(rr["tier"])),
                        )

                write_rows = self.store.db.execute(
                    """
                    SELECT w.act_id, w.path, v.id AS version_id, v.version, v.tier
                    FROM pf_activity_writes w
                    JOIN versions v ON v.id = w.version
                    """
                ).fetchall()
                for wr in write_rows:
                    info = activities.get(str(wr["act_id"]))
                    if info is not None:
                        info.writes[str(wr["path"])] = (
                            int(wr["version_id"]),
                            int(wr["version"]),
                            Tier(int(wr["tier"])),
                        )

                try:
                    case_rows = self.store.db.execute(
                        """
                        SELECT act_id, framework, nodeid, status, duration_ms, message_head, file_path
                        FROM pf_activity_test_cases
                        ORDER BY rowid ASC
                        """
                    ).fetchall()
                    for cr in case_rows:
                        info = activities.get(str(cr["act_id"]))
                        if info is not None:
                            if info.test_framework is None:
                                info.test_framework = str(cr["framework"])
                            info.test_cases.append(
                                TestCaseOutcome(
                                    nodeid=str(cr["nodeid"]),
                                    status=TestCaseStatus(str(cr["status"])),
                                    duration_ms=int(cr["duration_ms"]) if cr["duration_ms"] is not None else None,
                                    message_head=cr["message_head"],
                                    file_path=cr["file_path"],
                                )
                            )
                except sqlite3.OperationalError:
                    pass

        # Record paths observed in this session's own activities as session-known.
        for act in activities.values():
            if act.session_id == self.session:
                known_paths.update(act.reads)
                known_paths.update(act.writes)

        # 3. For each live Tier-2 derived artifact, identify the latest producer activity
        #    that wrote its current version_id. Prefer activities from this session when
        #    tied, otherwise latest ended_ns / rowid. Tier-1 source files edited via shell
        #    commands are human-authored sources, not derived artifacts.
        producers: dict[str, _ActivityInfo] = {}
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
                if node is not None and node.tier == Tier.ARTIFACT and node.version_id == wvid:
                    producers[wpath] = act

        # 4. Determine latest run per normalized (cmd, cwd) relevant to this session:
        #    all activities run in this session + producer activities of currently live artifacts.
        relevant_act_ids: set[str] = {a.act_id for a in activities.values() if a.session_id == self.session}
        relevant_act_ids.update(p.act_id for p in producers.values())

        latest_by_cmd: dict[tuple[str, str], _ActivityInfo] = {}
        for act in sorted(
            (activities[aid] for aid in relevant_act_ids),
            key=lambda a: (
                a.ended_ns or a.started_ns,
                1 if a.session_id == self.session else 0,
                a.rowid,
            ),
        ):
            key = normalize_command_key(act.cmd, act.cwd)
            latest_by_cmd[key] = act

        return live, activities, producers, latest_by_cmd, known_paths

    def _direct_drifts_for_activity(
        self,
        act: _ActivityInfo,
        live: dict[str, LiveFileNode],
        *,
        exclude_self_path: str | None = None,
        known_paths: set[str] | None = None,
    ) -> list[InputDrift]:
        drifts: list[InputDrift] = []
        for in_path, (read_vid, read_vnum, _) in sorted(act.reads.items()):
            if exclude_self_path is not None and in_path == exclude_self_path:
                continue
            live_node = live.get(in_path)
            # If the activity itself produced the current live version of `in_path` (in-place edit),
            # do not treat its own pre-edit read as staleness.
            written = act.writes.get(in_path)
            if written is not None and live_node is not None and live_node.version_id == written[0]:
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

    def _compute_staleness(
        self,
        live: dict[str, LiveFileNode],
        producers: dict[str, _ActivityInfo],
        latest_by_cmd: dict[tuple[str, str], _ActivityInfo],
        known_paths: set[str] | None = None,
    ) -> tuple[dict[str, StaleArtifactDetail], list[StaleCommandRecord]]:
        # Pass 1: Direct artifact staleness.
        stale_artifacts: dict[str, StaleArtifactDetail] = {}
        for art_path, prod_act in sorted(producers.items()):
            node = live[art_path]
            direct = self._direct_drifts_for_activity(
                prod_act,
                live,
                exclude_self_path=art_path,
                known_paths=known_paths,
            )
            if direct:
                deduped = _dedupe_drifts(direct)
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
                )

        # Pass 2: Transitive artifact staleness propagation (fixed-point).
        changed = True
        while changed:
            changed = False
            for art_path, prod_act in sorted(producers.items()):
                if art_path in stale_artifacts:
                    continue
                node = live[art_path]
                via: list[str] = []
                roots: list[InputDrift] = []
                for in_path in sorted(prod_act.reads):
                    if in_path == art_path:
                        continue
                    upstream_stale = stale_artifacts.get(in_path)
                    if upstream_stale is not None:
                        via.append(in_path)
                        roots.extend(upstream_stale.root_drifts)
                if via:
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
                    )
                    changed = True

        # Pass 3: Stale commands across latest run of each normalized (cmd, cwd).
        stale_commands: list[StaleCommandRecord] = []
        for _, act in sorted(latest_by_cmd.items(), key=lambda kv: (kv[1].started_ns, kv[1].act_id)):
            if not act.reads:
                continue
            direct = self._direct_drifts_for_activity(act, live, known_paths=known_paths)
            via: list[str] = []
            roots: list[InputDrift] = list(direct)
            for in_path in sorted(act.reads):
                # Do not treat a file this command itself produced as a transitive input stall.
                if in_path in act.writes and live.get(in_path) is not None and live[in_path].version_id == act.writes[in_path][0]:
                    continue
                upstream = stale_artifacts.get(in_path)
                if upstream is not None:
                    via.append(in_path)
                    roots.extend(upstream.root_drifts)
            if direct or via:
                stale_commands.append(
                    StaleCommandRecord(
                        act_id=act.act_id,
                        session_id=act.session_id,
                        cmd=act.cmd,
                        cwd=act.cwd,
                        exit_code=act.exit_code,
                        duration_ms=act.duration_ms,
                        direct_drifts=_dedupe_drifts(direct),
                        transitive_via=tuple(sorted(set(via))),
                        root_drifts=_dedupe_drifts(roots),
                        produced_paths=tuple(sorted(act.writes)),
                    )
                )

        return stale_artifacts, stale_commands

    def _latest_test_cases(
        self,
        activities: dict[str, _ActivityInfo],
        producers: dict[str, _ActivityInfo],
    ) -> dict[str, tuple[_ActivityInfo, TestCaseOutcome]]:
        """Map each observed `nodeid` to its latest relevant `(activity, case)` execution."""
        relevant_act_ids: set[str] = {a.act_id for a in activities.values() if a.session_id == self.session}
        relevant_act_ids.update(p.act_id for p in producers.values())
        latest: dict[str, tuple[_ActivityInfo, TestCaseOutcome]] = {}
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
                latest[case.nodeid] = (act, case)
        return latest

    def _activity_staleness_detail(
        self,
        act: _ActivityInfo,
        live: dict[str, LiveFileNode],
        stale_artifacts: dict[str, StaleArtifactDetail],
        known_paths: set[str] | None = None,
    ) -> tuple[tuple[InputDrift, ...], tuple[str, ...], tuple[InputDrift, ...]]:
        if not act.reads:
            return (), (), ()
        direct = self._direct_drifts_for_activity(act, live, known_paths=known_paths)
        via: list[str] = []
        roots: list[InputDrift] = list(direct)
        for in_path in sorted(act.reads):
            if in_path in act.writes and live.get(in_path) is not None and live[in_path].version_id == act.writes[in_path][0]:
                continue
            upstream = stale_artifacts.get(in_path)
            if upstream is not None:
                via.append(in_path)
                roots.extend(upstream.root_drifts)
        return _dedupe_drifts(direct), tuple(sorted(set(via))), _dedupe_drifts(roots)

    @staticmethod
    def _case_matches_paths(
        act: _ActivityInfo,
        case: TestCaseOutcome,
        paths: set[str],
    ) -> bool:
        """Precision filter: if ONLY specific test file(s) changed, pinpoint only their cases."""
        if not paths:
            return False
        known_case_files = {c.file_path for c in act.test_cases if c.file_path}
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
        act_cache: dict[str, tuple[tuple[InputDrift, ...], tuple[str, ...], tuple[InputDrift, ...]]] = {}
        for nodeid in sorted(latest_cases):
            act, case = latest_cases[nodeid]
            if act.act_id not in act_cache:
                act_cache[act.act_id] = self._activity_staleness_detail(
                    act,
                    live,
                    stale_artifacts,
                    known_paths=known_paths,
                )
            direct, via, roots = act_cache[act.act_id]
            if not direct and not via:
                continue
            drift_paths = {d.input_path for d in (direct if direct else roots)}
            if not self._case_matches_paths(act, case, drift_paths):
                continue
            stale_tests.append(
                StaleTestRecord(
                    act_id=act.act_id,
                    framework=act.test_framework or "unknown",
                    nodeid=case.nodeid,
                    last_status=case.status,
                    message_head=case.message_head,
                    file_path=case.file_path,
                    direct_drifts=direct,
                    transitive_via=via,
                    root_drifts=roots,
                )
            )
        return stale_tests

    def analyze(self) -> StalenessReport:
        """Return full non-blocking `STALE ARTIFACTS`, `STALE COMMANDS`, and `STALE TESTS` for the session."""
        live, activities, producers, latest_by_cmd, known_paths = self._load_graph_state()
        stale_artifacts_map, stale_commands = self._compute_staleness(
            live,
            producers,
            latest_by_cmd,
            known_paths=known_paths,
        )
        stale_tests = self._compute_stale_tests(
            live,
            activities,
            producers,
            stale_artifacts_map,
            known_paths=known_paths,
        )
        ordered_artifacts = tuple(
            stale_artifacts_map[p] for p in sorted(stale_artifacts_map)
        )
        return StalenessReport(
            session_id=self.session,
            stale_artifacts=ordered_artifacts,
            stale_commands=tuple(stale_commands),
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
        """Compute impacted stale & fresh artifacts, commands, and test cases for `paths` (or current drafts)."""
        live, activities, producers, latest_by_cmd, known_paths = self._load_graph_state()
        stale_artifacts_map, stale_commands = self._compute_staleness(
            live,
            producers,
            latest_by_cmd,
            known_paths=known_paths,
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
                stale_artifacts=tuple(stale_artifacts_map[p] for p in sorted(stale_artifacts_map)),
                stale_commands=tuple(stale_commands),
                fresh_artifacts=(),
                fresh_commands=(),
                stale_tests=tuple(all_stale_tests),
                fresh_tests=(),
            )

        target_set = set(targets)

        # Build forward dependency closure from `target_set` across live artifact producers.
        # impacted_chain[artifact_path] = set of direct upstream paths in closure that led to it.
        closure_paths: set[str] = set(target_set)
        artifact_via: dict[str, set[str]] = {}
        changed = True
        while changed:
            changed = False
            for art_path, prod_act in sorted(producers.items()):
                matching_inputs = {p for p in prod_act.reads if p != art_path and p in closure_paths}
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

        # Select impacted stale vs fresh latest commands.
        stale_cmd_by_id = {sc.act_id: sc for sc in stale_commands}
        impacted_stale_commands: list[StaleCommandRecord] = []
        impacted_fresh_commands: list[DependentCommand] = []

        for _, act in sorted(latest_by_cmd.items(), key=lambda kv: (kv[1].started_ns, kv[1].act_id)):
            matched_reads = sorted(p for p in act.reads if p in closure_paths)
            if not matched_reads:
                continue
            sc = stale_cmd_by_id.get(act.act_id)
            if sc is not None:
                impacted_stale_commands.append(sc)
            else:
                impacted_fresh_commands.append(
                    DependentCommand(
                        act_id=act.act_id,
                        cmd=act.cmd,
                        cwd=act.cwd,
                        exit_code=act.exit_code,
                        via_paths=tuple(matched_reads),
                    )
                )

        # Select impacted stale vs fresh latest test cases (per nodeid).
        stale_test_by_nodeid = {st.nodeid: st for st in all_stale_tests}
        latest_cases = self._latest_test_cases(activities, producers)
        impacted_stale_tests: list[StaleTestRecord] = []
        impacted_fresh_tests: list[DependentTest] = []

        for nodeid in sorted(latest_cases):
            act, case = latest_cases[nodeid]
            matched_reads = sorted(p for p in act.reads if p in closure_paths)
            if not matched_reads:
                continue
            if not self._case_matches_paths(act, case, set(matched_reads)):
                continue
            st = stale_test_by_nodeid.get(nodeid)
            if st is not None:
                impacted_stale_tests.append(st)
            else:
                impacted_fresh_tests.append(
                    DependentTest(
                        act_id=act.act_id,
                        framework=act.test_framework or "unknown",
                        nodeid=case.nodeid,
                        status=case.status,
                        message_head=case.message_head,
                        file_path=case.file_path,
                        via_paths=tuple(matched_reads),
                    )
                )

        return ImpactReport(
            session_id=self.session,
            target_paths=targets,
            stale_artifacts=tuple(impacted_stale_artifacts),
            stale_commands=tuple(impacted_stale_commands),
            fresh_artifacts=tuple(impacted_fresh_artifacts),
            fresh_commands=tuple(impacted_fresh_commands),
            stale_tests=tuple(impacted_stale_tests),
            fresh_tests=tuple(impacted_fresh_tests),
        )
