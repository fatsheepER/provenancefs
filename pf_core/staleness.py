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

import os
import posixpath
import sqlite3
import stat
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any

from .active_trace import ActiveTraceEntry
from .activity import (
    classify_activity_completeness,
    classify_workspace_scope,
    resolve_persisted_activity_completeness,
    resolve_persisted_workspace_scope,
)
from .contracts import (
    DEFAULT_MAX_TEXT_BYTES,
    PARTIAL_READ_OBSERVATION_KINDS,
    AccessMode,
    CoverageStatus,
    DefinitionResolution,
    InputCompleteness,
    ReadEvidence,
    StaleArtifactRecord,
    Tier,
    TraceEventFrame,
    TraceEventKind,
    WorkspaceScope,
    format_version_handle,
    format_version_tag,
    normalize_relpath,
    validate_identifier,
)
from .observer import ExecutionUnitSummary, StdioWriteFrame, parse_trace_file, read_stdio_frames, summarize_trace
from .plugin_api import (
    PluginRegistry,
    TestCaseOutcome,
    TestCaseStatus,
    TestParseContext,
    extract_explicit_check_unit_ids,
)
from .policy import PolicyEngine
from .read_evidence import normalize_read_evidence
from .reconcile import short_session_label
from .shell_syntax import is_unseparated_compound_command
from .store import Store, parent_path

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_SQLITE_IN_CHUNK = 500


def _iter_chunks(items: Sequence[str], chunk_size: int = _SQLITE_IN_CHUNK) -> Iterator[Sequence[str]]:
    for idx in range(0, len(items), chunk_size):
        yield items[idx : idx + chunk_size]


def _parse_iso_to_ns(iso_str: str | None) -> int | None:
    """Convert an ISO-8601 UTC timestamp string to exact integer nanoseconds since Unix epoch."""
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    delta = dt.astimezone(UTC) - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _safe_relpath(raw: str) -> str | None:
    if not raw or raw == "/":
        return None
    try:
        return normalize_relpath(raw)
    except ValueError:
        return None


def _is_file_mode(mode: int) -> bool:
    return bool(mode) and (stat.S_ISREG(mode) or stat.S_ISLNK(mode))


def compact_cmd(cmd: str, max_chars: int = 120) -> str:
    """Collapse multiline/excessive whitespace in a command string and bound its length."""
    cleaned = " ".join(str(cmd or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[: max(0, max_chars)]
    return cleaned[: max_chars - 3] + "..."


def _coverage_empty_reason(
    coverage_status: str,
    *,
    has_results: bool,
) -> str | None:
    """Distinguish why an active query returned zero proven dependents/risks."""
    if has_results:
        return None
    if coverage_status == str(CoverageStatus.UNVERIFIED):
        return "no_recorded_dependents"
    if coverage_status == str(CoverageStatus.UNKNOWN):
        return "missing_evidence"
    if coverage_status == str(CoverageStatus.RETIRED):
        return "target_retired"
    return None


def _format_input_edge(path: str, entry: tuple[int, int, Tier, bool]) -> dict[str, Any]:
    vid, disp_ver, tier, is_draft = entry
    handle = path if vid <= 0 else format_version_handle(path, disp_ver, is_draft=is_draft)
    return {
        "path": path,
        "version_id": vid if vid > 0 else None,
        "version": disp_ver if vid > 0 else None,
        "is_draft": is_draft,
        "tier": int(tier),
        "handle": handle,
    }


def _record_retained_over(
    retained: list[dict[str, str]],
    act_id: str,
    reason: str,
) -> None:
    item = {"act_id": act_id, "reason": reason}
    if item not in retained:
        retained.append(item)


@dataclass(frozen=True, slots=True)
class LiveFileNode:
    """Snapshot of a live non-directory file in a session."""

    path: str
    version_id: int
    version: int
    tier: Tier
    mode: int
    sha256: str | None = None
    is_draft: bool = False

    @property
    def handle(self) -> str:
        return (
            self.path if self.version_id < 0 else format_version_handle(self.path, self.version, is_draft=self.is_draft)
        )


_NATIVE_EXEC_MAGICS: tuple[bytes, ...] = (b"\x7fELF", b"\x00asm")


def is_tracked_derived(
    node: LiveFileNode,
    policy: PolicyEngine,
    *,
    in_trunk: bool,
    store: Store,
) -> bool:
    """Canonical Axis-2 derived predicate: return True iff live regular file `node` is tracked as derived.

    Resolution order:
      1. Highest priority exclude: Tier 3 ignore or explicit `[derived]` `!pattern` -> False.
      2. Condition 1 (explicit policy): `HOST_TASK` or `REPO_PF_TOML` `[derived]` -> True (Tier 1 or Tier 2).
      3. Condition 2 (unambiguous builtin): `BUILTIN_DERIVED_INCLUDE` -> True.
      4. Condition 3 (native compiled executable binary): `Tier.ARTIFACT`, executable bit (`mode & 0o111`),
         and CAS object magic bytes match `b"\\x7fELF"` or `b"\\x00asm"` -> True (missing CAS -> False).
      5. Condition 4 (published trunk Tier 2 artifact): `in_trunk and node.tier == Tier.ARTIFACT` -> True.
      6. Otherwise -> False.
    """
    if not stat.S_ISREG(node.mode):
        return False
    if node.tier == Tier.SCRATCH or policy.is_untracked(node.path, mode=node.mode):
        return False
    if policy.is_explicit_not_derived(node.path, mode=node.mode):
        return False
    if policy.is_explicit_derived(node.path, mode=node.mode):
        return True
    if policy.is_builtin_derived(node.path, mode=node.mode):
        return True
    if node.tier == Tier.ARTIFACT and bool(node.mode & 0o111) and node.sha256:
        try:
            magic = store.cas.read_range(node.sha256, 0, 4)
        except (OSError, ValueError):
            magic = b""
        if magic in _NATIVE_EXEC_MAGICS:
            return True
    return bool(in_trunk and node.tier == Tier.ARTIFACT)


def compute_scope_rank(
    path: str,
    *,
    in_trunk: bool,
    in_trunk_dir: bool,
    is_explicit_derived: bool = False,
) -> int:
    """Compute objective Tier A/B scope rank for a derived workspace file.

    0 (Tier A): tracked on trunk (`in_trunk == True`).
    1 (Tier A): explicit `[derived]` deliverable OR unpublished file inside an existing trunk subdir.
    2 (Tier A): unpublished file at workspace root (no directory slash, not explicit derived).
    3 (Tier B): unpublished non-explicit file inside a private subdirectory never tracked on trunk.
    """
    if in_trunk:
        return 0
    if is_explicit_derived:
        return 1
    if "/" not in path:
        return 2
    if in_trunk_dir:
        return 1
    return 3


@dataclass(frozen=True, slots=True)
class InputDrift:
    """An upstream input whose live version has moved (or been deleted) since an activity ran."""

    input_path: str
    built_from_version_id: int
    built_from_version: int
    current_version_id: int | None
    current_version: int | None
    deleted: bool = False
    is_draft: bool = False
    built_from_is_draft: bool = False

    def format_short(self) -> str:
        built_h = (
            self.input_path + " (pending)"
            if self.built_from_version_id <= 0
            else format_version_handle(self.input_path, self.built_from_version, is_draft=self.built_from_is_draft)
        )
        if self.deleted or self.current_version is None:
            return f"from {built_h}, now deleted"
        cur_tag = (
            "pending"
            if self.current_version_id is not None and self.current_version_id < 0
            else format_version_tag(self.current_version, is_draft=self.is_draft)
        )
        return f"from {built_h}, now {cur_tag}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_path": self.input_path,
            "built_from_version_id": self.built_from_version_id if self.built_from_version_id > 0 else None,
            "built_from_version": self.built_from_version if self.built_from_version_id > 0 else None,
            "built_from_pending": self.built_from_version_id <= 0,
            "built_from_is_draft": self.built_from_is_draft,
            "current_version_id": self.current_version_id if (self.current_version_id or 0) > 0 else None,
            "current_version": self.current_version if (self.current_version_id or 0) > 0 else None,
            "pending": (self.current_version_id or 0) < 0,
            "is_draft": self.is_draft,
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
    definition_resolution: str | None = None
    is_explicit_derived: bool = False
    is_draft: bool = False
    # Producer's read-edge evidence (`ReadEvidence`); `legacy_open` for pre-TB4-R3-7.7 rows.
    producer_read_evidence: str | None = None

    @property
    def handle(self) -> str:
        if self.artifact_version <= 0:
            return self.artifact_path
        return format_version_handle(self.artifact_path, self.artifact_version, is_draft=self.is_draft)

    @property
    def is_transitive(self) -> bool:
        return not self.direct_drifts and bool(self.transitive_via)

    @property
    def scope_rank(self) -> int:
        """Objective trunk-membership & explicit-policy ranking.

        0 (Tier A): tracked on trunk (`in_trunk == True`).
        1 (Tier A): explicit `[derived]` deliverable OR unpublished artifact inside an existing trunk subdir.
        2 (Tier A): unpublished artifact at workspace root (no directory slash, not explicit derived).
        3 (Tier B): unpublished non-explicit artifact inside a private subdirectory never tracked on trunk.
        """
        return compute_scope_rank(
            self.artifact_path,
            in_trunk=self.in_trunk,
            in_trunk_dir=self.in_trunk_dir,
            is_explicit_derived=self.is_explicit_derived,
        )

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
                    is_draft=self.is_draft,
                    built_from_is_draft=drift.built_from_is_draft,
                    current_is_draft=drift.is_draft,
                )
            )
        return records

    def format_compact(self) -> str:
        """Render exact compact AXI representation matching `StaleArtifactRecord.format_compact()`."""
        art_h = self.handle
        if self.direct_drifts:
            reasons = "; ".join(d.format_short() for d in self.direct_drifts)
            return f"{art_h} ({reasons})"
        via_str = ", ".join(self.transitive_via)
        if self.root_drifts:
            root_str = "; ".join(d.format_short() for d in self.root_drifts)
            return f"{art_h} (via {via_str}; {root_str})"
        return f"{art_h} (via {via_str})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_path": self.artifact_path,
            "artifact_version_id": self.artifact_version_id if self.artifact_version_id > 0 else None,
            "artifact_version": self.artifact_version or None,
            "pending": self.artifact_version <= 0,
            "is_draft": self.is_draft,
            "handle": self.handle,
            "artifact_tier": int(self.artifact_tier),
            "producer_act_id": self.producer_act_id,
            "producer_cmd": self.producer_cmd,
            "producer_exit_code": self.producer_exit_code,
            "producer_read_evidence": self.producer_read_evidence,
            "is_transitive": self.is_transitive,
            "direct_drifts": [d.to_dict() for d in self.direct_drifts],
            "transitive_via": list(self.transitive_via),
            "root_drifts": [d.to_dict() for d in self.root_drifts],
            "in_trunk": self.in_trunk,
            "in_trunk_dir": self.in_trunk_dir,
            "is_explicit_derived": self.is_explicit_derived,
            "scope_rank": self.scope_rank,
            "tier": self.tier,
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class LiveArtifactUpstreamInfo:
    """Causal upstream read paths and objective scope rank for a live tracked derived file."""

    artifact_path: str
    upstream_reads: tuple[str, ...]
    scope_rank: int
    in_trunk: bool
    in_trunk_dir: bool
    is_explicit_derived: bool

    @property
    def tier(self) -> str:
        return "A" if self.scope_rank < 3 else "B"


@dataclass(frozen=True, slots=True)
class DependentArtifact:
    """A currently fresh artifact known to depend on a queried target path."""

    artifact_path: str
    artifact_version: int
    artifact_tier: Tier
    producer_act_id: str
    producer_cmd: str
    via_paths: tuple[str, ...] = ()
    is_draft: bool = False

    @property
    def handle(self) -> str:
        if self.artifact_version <= 0:
            return self.artifact_path
        return format_version_handle(self.artifact_path, self.artifact_version, is_draft=self.is_draft)

    def format_compact(self, *, max_cmd_chars: int = 120) -> str:
        cmd_preview = compact_cmd(self.producer_cmd, max_chars=max_cmd_chars)
        return f"{self.handle} (by {self.producer_act_id}: {cmd_preview})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_path": self.artifact_path,
            "artifact_version": self.artifact_version or None,
            "pending": self.artifact_version <= 0,
            "is_draft": self.is_draft,
            "handle": self.handle,
            "artifact_tier": int(self.artifact_tier),
            "producer_act_id": self.producer_act_id,
            "producer_cmd": self.producer_cmd,
            "via_paths": list(self.via_paths),
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class TestEvidenceRef:
    """Compact reference to a test execution record (`latest_attempt` or `last_trusted_evidence`)."""

    act_id: str
    status: TestCaseStatus
    workspace_scope: str = str(WorkspaceScope.UNKNOWN)
    input_completeness: str = str(InputCompleteness.UNOBSERVED)
    definition_resolution: str | None = None
    file_path: str | None = None
    message_head: str | None = None
    session_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "act_id": self.act_id,
            "status": str(self.status),
            "workspace_scope": self.workspace_scope,
            "input_completeness": self.input_completeness,
        }
        if self.session_id is not None:
            payload["session_id"] = self.session_id
        if self.definition_resolution is not None:
            payload["definition_resolution"] = self.definition_resolution
        if self.file_path is not None:
            payload["file_path"] = self.file_path
        if self.message_head is not None:
            payload["message_head"] = self.message_head
        return payload


@dataclass(frozen=True, slots=True)
class FailedTestRecord:
    """Non-blocking current failing/erroring test case on current non-drifted in-tree inputs."""

    act_id: str
    framework: str
    nodeid: str
    status: TestCaseStatus
    message_head: str | None = None
    file_path: str | None = None
    via_paths: tuple[str, ...] = ()
    in_trunk: bool = False
    in_trunk_dir: bool = True
    definition_resolution: str | None = None
    workspace_scope: str = str(WorkspaceScope.UNKNOWN)
    input_completeness: str = str(InputCompleteness.OBSERVED)
    latest_attempt: TestEvidenceRef | None = None
    last_trusted_evidence: TestEvidenceRef | None = None
    selection_reason: str | None = None
    retained_over: tuple[dict[str, str], ...] = ()
    verification_conditions: str | None = None

    @property
    def scope_rank(self) -> int:
        if self.in_trunk:
            return 0
        if not self.file_path or "/" not in self.file_path:
            return 2
        if self.in_trunk_dir:
            return 1
        if self.framework == "script":
            return 3
        return 2

    @property
    def tier(self) -> str:
        return "A" if self.scope_rank < 3 else "B"

    def format_compact(self) -> str:
        tail = f" - {self.message_head}" if self.message_head else ""
        prior = (
            f" (last pass: {self.last_trusted_evidence.act_id})"
            if self.last_trusted_evidence is not None and self.last_trusted_evidence.act_id != self.act_id
            else ""
        )
        return f"{self.nodeid} [{self.status}, {self.act_id}]{tail}{prior}"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "act_id": self.act_id,
            "framework": self.framework,
            "nodeid": self.nodeid,
            "status": str(self.status),
            "message_head": self.message_head,
            "file_path": self.file_path,
            "via_paths": list(self.via_paths),
            "in_trunk": self.in_trunk,
            "in_trunk_dir": self.in_trunk_dir,
            "scope_rank": self.scope_rank,
            "tier": self.tier,
            "workspace_scope": self.workspace_scope,
            "input_completeness": self.input_completeness,
            "compact": self.format_compact(),
        }
        if self.definition_resolution is not None:
            payload["definition_resolution"] = self.definition_resolution
        if self.latest_attempt is not None:
            payload["latest_attempt"] = self.latest_attempt.to_dict()
        if self.last_trusted_evidence is not None:
            payload["last_trusted_evidence"] = self.last_trusted_evidence.to_dict()
        if self.selection_reason is not None:
            payload["selection_reason"] = self.selection_reason
        if self.retained_over:
            payload["retained_over"] = [dict(r) for r in self.retained_over]
        return payload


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
    in_trunk: bool = False
    in_trunk_dir: bool = True
    definition_resolution: str | None = None
    latest_attempt: TestEvidenceRef | None = None
    last_trusted_evidence: TestEvidenceRef | None = None
    selection_reason: str | None = None
    retained_over: tuple[dict[str, str], ...] = ()
    verification_conditions: str | None = None

    @property
    def is_transitive(self) -> bool:
        return not self.direct_drifts and bool(self.transitive_via)

    @property
    def scope_rank(self) -> int:
        """Objective trunk-membership & script/framework scoping rank.

        0 (Tier A): tracked on trunk (`in_trunk == True`).
        1 (Tier A): unpublished test inside an existing trunk subdir (`in_trunk_dir` with `/`).
        2 (Tier A): root-level test, `file_path=None`, or structured framework test in new dir.
        3 (Tier B): standalone script (`framework == "script"`) in unpublished private subdir.
        """
        if self.in_trunk:
            return 0
        if not self.file_path or "/" not in self.file_path:
            return 2
        if self.in_trunk_dir:
            return 1
        if self.framework == "script":
            return 3
        return 2

    @property
    def tier(self) -> str:
        return "A" if self.scope_rank < 3 else "B"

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
        payload: dict[str, Any] = {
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
            "in_trunk": self.in_trunk,
            "in_trunk_dir": self.in_trunk_dir,
            "scope_rank": self.scope_rank,
            "tier": self.tier,
            "compact": self.format_compact(),
        }
        if self.definition_resolution is not None:
            payload["definition_resolution"] = self.definition_resolution
        if self.latest_attempt is not None:
            payload["latest_attempt"] = self.latest_attempt.to_dict()
        if self.last_trusted_evidence is not None:
            payload["last_trusted_evidence"] = self.last_trusted_evidence.to_dict()
        if self.selection_reason is not None:
            payload["selection_reason"] = self.selection_reason
        if self.retained_over:
            payload["retained_over"] = [dict(r) for r in self.retained_over]
        return payload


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
    definition_resolution: str | None = None
    latest_attempt: TestEvidenceRef | None = None
    last_trusted_evidence: TestEvidenceRef | None = None
    session_id: str | None = None
    author_label: str | None = None
    peer_verified: bool = False
    selection_reason: str | None = None
    retained_over: tuple[dict[str, str], ...] = ()
    verification_conditions: str | None = None

    def format_compact(self) -> str:
        tail = (
            f" - {self.message_head}"
            if self.message_head and self.status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR)
            else ""
        )
        peer_label = self.author_label or self.session_id
        peer_tag = f", peer {peer_label}" if self.peer_verified and peer_label else ""
        return f"{self.nodeid} [{self.status}, {self.act_id}{peer_tag}]{tail}"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "act_id": self.act_id,
            "framework": self.framework,
            "nodeid": self.nodeid,
            "status": str(self.status),
            "message_head": self.message_head,
            "file_path": self.file_path,
            "via_paths": list(self.via_paths),
            "compact": self.format_compact(),
        }
        if self.session_id is not None:
            payload["session_id"] = self.session_id
        if self.peer_verified:
            payload["peer_verified"] = True
            if self.author_label is not None:
                payload["author_label"] = self.author_label
        if self.definition_resolution is not None:
            payload["definition_resolution"] = self.definition_resolution
        if self.latest_attempt is not None:
            payload["latest_attempt"] = self.latest_attempt.to_dict()
        if self.last_trusted_evidence is not None:
            payload["last_trusted_evidence"] = self.last_trusted_evidence.to_dict()
        if self.selection_reason is not None:
            payload["selection_reason"] = self.selection_reason
        if self.retained_over:
            payload["retained_over"] = [dict(r) for r in self.retained_over]
        return payload


@dataclass(frozen=True, slots=True)
class UnknownCoverageRecord:
    """Explicit evidence-gap record for a live target whose causal inputs or definition are unknown/partial."""

    act_id: str
    target_kind: str  # "test" | "artifact"
    target_id: str
    reason: str  # "unobserved_inputs" | "legacy_missing_evidence" | "unseparated_compound" | "partial_inputs" | "unknown_definition"
    input_completeness: str
    framework: str | None = None
    file_path: str | None = None
    last_status: TestCaseStatus | None = None
    workspace_scope: str = str(WorkspaceScope.UNKNOWN)
    definition_resolution: str | None = None

    def format_compact(self) -> str:
        status_part = f"{self.last_status}, " if self.last_status is not None else ""
        return f"{self.target_id} [{status_part}{self.act_id}] ({self.input_completeness}: {self.reason})"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "act_id": self.act_id,
            "target_kind": self.target_kind,
            "target_id": self.target_id,
            "reason": self.reason,
            "input_completeness": self.input_completeness,
            "framework": self.framework,
            "file_path": self.file_path,
            "last_status": str(self.last_status) if self.last_status is not None else None,
            "workspace_scope": self.workspace_scope,
            "compact": self.format_compact(),
        }
        if self.definition_resolution is not None:
            payload["definition_resolution"] = self.definition_resolution
        return payload


@dataclass(frozen=True, slots=True)
class ProducerCandidate:
    """One visible candidate producer activity matching a live artifact's content+exec lineage."""

    act_id: str
    session_id: str
    cmd: str
    exit_code: int | None
    input_paths: tuple[str, ...] = ()
    input_completeness: str = str(InputCompleteness.UNOBSERVED)
    is_primary: bool = False
    direct_drifts: tuple[InputDrift, ...] = ()
    transitive_via: tuple[str, ...] = ()
    root_drifts: tuple[InputDrift, ...] = ()

    @property
    def is_stale(self) -> bool:
        return bool(self.direct_drifts or self.transitive_via)

    def format_compact(self, *, max_cmd_chars: int = 80) -> str:
        tags: list[str] = []
        if self.is_primary:
            tags.append("primary")
        tags.append("stale" if self.is_stale else "fresh")
        tag_str = ", ".join(tags)
        inputs_str = ", ".join(self.input_paths[:4]) if self.input_paths else "(0 inputs)"
        if len(self.input_paths) > 4:
            inputs_str += f" (+{len(self.input_paths) - 4})"
        cmd_preview = compact_cmd(self.cmd, max_chars=max_cmd_chars)
        if self.direct_drifts:
            reasons = "; ".join(d.format_short() for d in self.direct_drifts[:3])
            if len(self.direct_drifts) > 3:
                reasons += f" (+{len(self.direct_drifts) - 3})"
            return f"{self.act_id} [{tag_str}]: {cmd_preview} (inputs: {inputs_str}; {reasons})"
        if self.transitive_via:
            via_str = ", ".join(self.transitive_via[:3])
            return f"{self.act_id} [{tag_str}]: {cmd_preview} (inputs: {inputs_str}; via {via_str})"
        return f"{self.act_id} [{tag_str}]: {cmd_preview} (inputs: {inputs_str})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "session_id": self.session_id,
            "cmd": self.cmd,
            "exit_code": self.exit_code,
            "input_paths": list(self.input_paths),
            "input_completeness": self.input_completeness,
            "is_primary": self.is_primary,
            "is_stale": self.is_stale,
            "direct_drifts": [d.to_dict() for d in self.direct_drifts],
            "transitive_via": list(self.transitive_via),
            "root_drifts": [d.to_dict() for d in self.root_drifts],
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class AmbiguousArtifactDetail:
    """Live tracked artifact matched by multiple visible producers with distinct causal input sets."""

    artifact_path: str
    artifact_version_id: int
    artifact_version: int
    artifact_tier: Tier
    primary_act_id: str
    candidates: tuple[ProducerCandidate, ...]
    in_trunk: bool = False
    in_trunk_dir: bool = True
    is_explicit_derived: bool = False
    is_draft: bool = False

    @property
    def handle(self) -> str:
        if self.artifact_version <= 0:
            return self.artifact_path
        return format_version_handle(self.artifact_path, self.artifact_version, is_draft=self.is_draft)

    @property
    def scope_rank(self) -> int:
        return compute_scope_rank(
            self.artifact_path,
            in_trunk=self.in_trunk,
            in_trunk_dir=self.in_trunk_dir,
            is_explicit_derived=self.is_explicit_derived,
        )

    @property
    def tier(self) -> str:
        return "A" if self.scope_rank < 3 else "B"

    @property
    def has_stale_candidate(self) -> bool:
        return any(c.is_stale for c in self.candidates)

    def format_compact(self) -> str:
        parts: list[str] = []
        for c in self.candidates:
            state = "stale" if c.is_stale else "fresh"
            if c.is_primary:
                state = f"primary, {state}"
            if c.direct_drifts:
                drift_summary = "; ".join(d.format_short() for d in c.direct_drifts[:2])
                if len(c.direct_drifts) > 2:
                    drift_summary += f" (+{len(c.direct_drifts) - 2})"
                parts.append(f"{c.act_id} [{state}: {drift_summary}]")
            else:
                in_preview = ", ".join(c.input_paths[:2]) if c.input_paths else "0 inputs"
                if len(c.input_paths) > 2:
                    in_preview += f" (+{len(c.input_paths) - 2})"
                parts.append(f"{c.act_id} [{state}: {in_preview}]")
        return f"{self.handle} ({len(self.candidates)} candidate producers: {'; '.join(parts)})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_path": self.artifact_path,
            "artifact_version_id": self.artifact_version_id if self.artifact_version_id > 0 else None,
            "artifact_version": self.artifact_version or None,
            "pending": self.artifact_version <= 0,
            "is_draft": self.is_draft,
            "handle": self.handle,
            "artifact_tier": int(self.artifact_tier),
            "primary_act_id": self.primary_act_id,
            "has_stale_candidate": self.has_stale_candidate,
            "producer_candidates": [c.to_dict() for c in self.candidates],
            "in_trunk": self.in_trunk,
            "in_trunk_dir": self.in_trunk_dir,
            "is_explicit_derived": self.is_explicit_derived,
            "scope_rank": self.scope_rank,
            "tier": self.tier,
            "compact": self.format_compact(),
        }


@dataclass(frozen=True, slots=True)
class StalenessReport:
    """Complete non-blocking staleness snapshot for a session."""

    session_id: str
    stale_artifacts: tuple[StaleArtifactDetail, ...]
    stale_tests: tuple[StaleTestRecord, ...] = ()
    enclosing_in_flight_act_id: str | None = None
    unknown_coverage: tuple[UnknownCoverageRecord, ...] = ()
    ambiguous_artifacts: tuple[AmbiguousArtifactDetail, ...] = ()
    failed_tests: tuple[FailedTestRecord, ...] = ()
    coverage_status: str | None = None
    verified_artifact_count: int = 0
    verified_test_count: int = 0
    builds_without_tests: int = 0
    changed_builds: tuple[StaleTestRecord, ...] = ()
    empty_reason: str | None = None

    @property
    def is_fresh(self) -> bool:
        return (
            not self.stale_artifacts
            and not self.stale_tests
            and not self.changed_builds
            and not any(a.has_stale_candidate for a in self.ambiguous_artifacts)
        )

    @property
    def effective_coverage_status(self) -> str:
        if self.coverage_status is not None:
            return self.coverage_status
        if self.failed_tests:
            return str(CoverageStatus.FAILED)
        if not self.is_fresh:
            return str(CoverageStatus.STALE)
        has_verified = self.verified_artifact_count > 0 or self.verified_test_count > 0
        if self.unknown_coverage:
            return str(CoverageStatus.PARTIAL if has_verified else CoverageStatus.UNKNOWN)
        if self.ambiguous_artifacts:
            return str(CoverageStatus.PARTIAL)
        if has_verified:
            return str(CoverageStatus.VERIFIED_CLEAN)
        return str(CoverageStatus.UNVERIFIED)

    @property
    def effective_empty_reason(self) -> str | None:
        if self.empty_reason is not None:
            return self.empty_reason
        has_results = bool(
            self.stale_artifacts
            or self.stale_tests
            or self.failed_tests
            or self.ambiguous_artifacts
            or self.verified_artifact_count > 0
            or self.verified_test_count > 0
            or self.changed_builds
            or self.builds_without_tests > 0
        )
        return _coverage_empty_reason(self.effective_coverage_status, has_results=has_results)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "fresh": self.is_fresh,
            "coverage_status": self.effective_coverage_status,
            "verified_artifact_count": self.verified_artifact_count,
            "verified_test_count": self.verified_test_count,
            "builds_without_tests": self.builds_without_tests,
            "changed_builds": [b.to_dict() for b in self.changed_builds],
            "stale_artifact_count": len(self.stale_artifacts),
            "stale_test_count": len(self.stale_tests),
            "stale_artifacts": [a.to_dict() for a in self.stale_artifacts],
            "stale_tests": [t.to_dict() for t in self.stale_tests],
        }
        eff_empty = self.effective_empty_reason
        if eff_empty is not None:
            payload["empty_reason"] = eff_empty
        if self.failed_tests:
            payload["failed_test_count"] = len(self.failed_tests)
            payload["failed_tests"] = [t.to_dict() for t in self.failed_tests]
        if self.ambiguous_artifacts:
            payload["ambiguous_artifact_count"] = len(self.ambiguous_artifacts)
            payload["ambiguous_artifacts"] = [a.to_dict() for a in self.ambiguous_artifacts]
        if self.unknown_coverage:
            payload["unknown_coverage_count"] = len(self.unknown_coverage)
            payload["unknown_coverage"] = [u.to_dict() for u in self.unknown_coverage]
        if self.enclosing_in_flight_act_id is not None:
            payload["enclosing_in_flight_act_id"] = self.enclosing_in_flight_act_id
        return payload


@dataclass(frozen=True, slots=True)
class ImpactReport:
    """Path-scoped reverse dependency & staleness report (`pf impact [paths...]`)."""

    session_id: str
    target_paths: tuple[str, ...]
    stale_artifacts: tuple[StaleArtifactDetail, ...]
    fresh_artifacts: tuple[DependentArtifact, ...] = ()
    stale_tests: tuple[StaleTestRecord, ...] = ()
    fresh_tests: tuple[DependentTest, ...] = ()
    builds_without_tests: int = 0
    changed_builds: tuple[StaleTestRecord, ...] = ()
    enclosing_in_flight_act_id: str | None = None
    unknown_coverage: tuple[UnknownCoverageRecord, ...] = ()
    ambiguous_artifacts: tuple[AmbiguousArtifactDetail, ...] = ()
    failed_tests: tuple[FailedTestRecord, ...] = ()
    coverage_status: str | None = None
    empty_reason: str | None = None

    @property
    def is_fresh(self) -> bool:
        return (
            not self.stale_artifacts
            and not self.stale_tests
            and not self.changed_builds
            and not any(a.has_stale_candidate for a in self.ambiguous_artifacts)
        )

    @property
    def verified_artifact_count(self) -> int:
        return len(self.fresh_artifacts)

    @property
    def verified_test_count(self) -> int:
        return sum(1 for t in self.fresh_tests if t.status == TestCaseStatus.PASS)

    @property
    def effective_coverage_status(self) -> str:
        if self.coverage_status is not None:
            return self.coverage_status
        if self.failed_tests or any(
            t.status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR) for t in self.fresh_tests
        ):
            return str(CoverageStatus.FAILED)
        if not self.is_fresh:
            return str(CoverageStatus.STALE)
        has_verified = bool(self.fresh_artifacts) or any(
            t.status not in (TestCaseStatus.FAIL, TestCaseStatus.ERROR) for t in self.fresh_tests
        )
        if self.unknown_coverage:
            return str(CoverageStatus.PARTIAL if has_verified else CoverageStatus.UNKNOWN)
        if self.ambiguous_artifacts:
            return str(CoverageStatus.PARTIAL)
        if has_verified:
            return str(CoverageStatus.VERIFIED_CLEAN)
        return str(CoverageStatus.UNVERIFIED)

    @property
    def effective_empty_reason(self) -> str | None:
        if self.empty_reason is not None:
            return self.empty_reason
        has_results = bool(
            self.stale_artifacts
            or self.fresh_artifacts
            or self.stale_tests
            or self.fresh_tests
            or self.changed_builds
            or self.builds_without_tests
            or self.failed_tests
            or self.ambiguous_artifacts
        )
        return _coverage_empty_reason(self.effective_coverage_status, has_results=has_results)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "target_paths": list(self.target_paths),
            "fresh": self.is_fresh,
            "coverage_status": self.effective_coverage_status,
            "verified_artifact_count": self.verified_artifact_count,
            "verified_test_count": self.verified_test_count,
            "builds_without_tests": self.builds_without_tests,
            "changed_builds": [b.to_dict() for b in self.changed_builds],
            "stale_artifact_count": len(self.stale_artifacts),
            "stale_test_count": len(self.stale_tests),
            "stale_artifacts": [a.to_dict() for a in self.stale_artifacts],
            "stale_tests": [t.to_dict() for t in self.stale_tests],
            "fresh_artifacts": [a.to_dict() for a in self.fresh_artifacts],
            "fresh_tests": [t.to_dict() for t in self.fresh_tests],
        }
        eff_empty = self.effective_empty_reason
        if eff_empty is not None:
            payload["empty_reason"] = eff_empty
        if self.failed_tests:
            payload["failed_test_count"] = len(self.failed_tests)
            payload["failed_tests"] = [t.to_dict() for t in self.failed_tests]
        if self.ambiguous_artifacts:
            payload["ambiguous_artifact_count"] = len(self.ambiguous_artifacts)
            payload["ambiguous_artifacts"] = [a.to_dict() for a in self.ambiguous_artifacts]
        if self.unknown_coverage:
            payload["unknown_coverage_count"] = len(self.unknown_coverage)
            payload["unknown_coverage"] = [u.to_dict() for u in self.unknown_coverage]
        if self.enclosing_in_flight_act_id is not None:
            payload["enclosing_in_flight_act_id"] = self.enclosing_in_flight_act_id
        return payload


@dataclass(frozen=True, slots=True)
class _OverlayReconcilePoint:
    """Mid-command trunk reconciliation point (`pf sync` / `pf publish`) for read-only overlay."""

    ts_ns: int | None
    from_basis: int
    to_basis: int
    kind: str  # "sync" | "publish" | "publish_conflict" | "basis_advance"


@dataclass(frozen=True, slots=True)
class _OverlayTransition:
    """Discrete mid-command change to a session's visible version of a path for read-only overlay."""

    ts_ns: int | None
    version: tuple[int, int, Tier, bool] | None
    source: str  # "sync" | "publish" | "publish_conflict" | "basis_advance" | "discard" | "self_write" | "external"
    basis_after: int | None = None
    event_id: int | None = None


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
    reads: dict[str, tuple[int, int, Tier, bool]]  # path -> (version_id, display_version, tier, is_draft)
    writes: dict[str, tuple[int, int, Tier, bool]]  # path -> (version_id, display_version, tier, is_draft)
    read_first_ns: dict[str, int | None] = field(default_factory=dict)
    write_done_ns: dict[str, int | None] = field(default_factory=dict)
    exact_artifact_inputs: dict[str, dict[str, tuple[int, int, Tier, bool]]] = field(default_factory=dict)
    artifact_input_group_by_path: dict[str, str] = field(default_factory=dict)
    artifact_input_groups: dict[str, dict[str, tuple[int, int, Tier, bool]]] = field(default_factory=dict)
    test_inputs: dict[str, dict[str, tuple[int, int, Tier, bool]]] = field(default_factory=dict)
    test_framework: str | None = None
    test_cases: list[TestCaseOutcome] = field(default_factory=list)
    read_evidence: str | None = None
    input_completeness: str = str(InputCompleteness.UNOBSERVED)
    workspace_scope: str = str(WorkspaceScope.UNKNOWN)
    raw_input_completeness: str | None = None
    write_exact_causal: dict[str, bool] = field(default_factory=dict)
    write_has_input_group: dict[str, bool] = field(default_factory=dict)


@dataclass(slots=True)
class _TargetTestState:
    """Resolved active-tree evidence state for a single `(framework, nodeid)` test target."""

    governing_act: _ActivityInfo
    governing_case: TestCaseOutcome
    latest_attempt_act: _ActivityInfo
    latest_attempt_case: TestCaseOutcome
    last_trusted_act: _ActivityInfo | None = None
    last_trusted_case: TestCaseOutcome | None = None
    failed_override_act: _ActivityInfo | None = None
    failed_override_case: TestCaseOutcome | None = None
    extra_unknown_records: list[UnknownCoverageRecord] = field(default_factory=list)
    selection_reason: str = "latest_in_tree_proven"
    retained_over: list[dict[str, str]] = field(default_factory=list)


@dataclass(slots=True)
class _TestDecisionRecord:
    """Non-governing or retired test outcome recorded for detail/reverse inspection (`pf show`)."""

    act_id: str
    framework: str
    nodeid: str
    status: TestCaseStatus
    file_path: str | None
    definition_resolution: str | None
    workspace_scope: str
    input_completeness: str
    role: str  # "retained_history" | "superseded" | "retired" | "partial_override_fail"
    reason: str
    superseded_by: str | None = None
    case: TestCaseOutcome | None = None
    condition_key: str | None = None


@dataclass(slots=True)
class _SessionEvaluation:
    """Single unified session snapshot evaluation shared by status, impact, check, and show."""

    ctx: _GraphState
    stale_artifacts_map: dict[str, StaleArtifactDetail]
    ambiguous_artifacts_map: dict[str, AmbiguousArtifactDetail]
    ambig_acts_by_path: dict[str, list[_ActivityInfo]]
    artifact_unknown: list[UnknownCoverageRecord]
    resolved_targets: dict[tuple[str, str, str | None], _TargetTestState]
    stale_tests: list[StaleTestRecord]
    failed_tests: list[FailedTestRecord]
    fresh_tests: list[DependentTest]
    test_unknown: list[UnknownCoverageRecord]
    verified_artifact_paths: list[str]
    decision_log: list[_TestDecisionRecord] = field(default_factory=list)
    changed_builds: list[StaleTestRecord] = field(default_factory=list)
    builds_without_tests: int = 0


def _case_condition_slot(act_id: str, case: TestCaseOutcome) -> str | None:
    """Return the verification-condition slot key for `(act_id, case)`.

    - Legacy/unconditioned test cases (`case.verification is None`) map to `None`.
    - Confirmed verification conditions map to their canonical `conditions` string so distinct
      configurations (e.g. default vs `-tags=green`) never collide or silently evict each other.
    - Unconfirmed verification failures (`case.verification.conditions is None`) get a unique
      non-colliding slot so unresolved risk is preserved without masking confirmed slots.
    """
    if case.verification is None:
        return None
    if case.verification.conditions is not None:
        return case.verification.conditions
    return f"unconfirmed:{act_id}:{case.test_group or ''}"


@dataclass(slots=True)
class _GraphState:
    """Loaded session workspace & activity graph for staleness, impact, and producer queries."""

    live: dict[str, LiveFileNode]
    activities: dict[str, _ActivityInfo]
    producers: dict[str, _ActivityInfo]
    producer_candidates: dict[str, list[tuple[_ActivityInfo, int]]]
    known_paths: set[str]
    trunk_paths: set[str]
    trunk_dirs: set[str]
    enclosing_in_flight_act_id: str | None
    policy: PolicyEngine
    version_meta: dict[int, tuple[str | None, int]]
    published_min_pub: dict[int, int]
    max_pub: int
    merge_parents: dict[int, list[int]]
    version_previous: dict[int, int | None]
    session_draft_paths: set[str] = field(default_factory=set)
    session_conflict_paths: set[str] = field(default_factory=set)
    session_labels: dict[str, str] = field(default_factory=dict)
    peer_unpublished_obs_acts: set[str] = field(default_factory=set)


def _producer_read_evidence(act: _ActivityInfo) -> str | None:
    """Persisted `ReadEvidence`; NULL rows with read edges predate TB4-R3-7.7 (legacy open semantics)."""
    if act.read_evidence is not None:
        return act.read_evidence
    return "legacy_open" if (act.ended_ns is not None and act.reads) else None


def _causal_read_items_for_artifact(
    act: _ActivityInfo,
    artifact_path: str,
) -> list[tuple[str, tuple[int, int, Tier, bool]]]:
    """Return sorted `(input_path, (version_id, display_version, tier, is_draft))` causal inputs for `artifact_path`.

    Prefers exact per-artifact causal edges persisted in `pf_artifact_input_groups` (or legacy
    `pf_artifact_inputs`), distinguishing an explicitly empty exact input set from missing
    metadata, falling back seamlessly to `pf_activity_reads` filtered by
    `first_read_ns <= write_done_ns` on legacy stores or synthetic activities without `pf-trace`
    causal graphs.
    """
    exact = act.exact_artifact_inputs.get(artifact_path)
    if exact is not None:
        return [(in_path, exact[in_path]) for in_path in sorted(exact) if in_path != artifact_path]
    write_ns = act.write_done_ns.get(artifact_path)
    items: list[tuple[str, tuple[int, int, Tier, bool]]] = []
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
    seen: dict[tuple[str, int, bool, int | None, bool, bool], InputDrift] = {}
    for d in drifts:
        key = (d.input_path, d.built_from_version, d.built_from_is_draft, d.current_version, d.is_draft, d.deleted)
        seen.setdefault(key, d)
    return tuple(
        sorted(seen.values(), key=lambda x: (x.input_path, x.built_from_is_draft, x.built_from_version))
    )


class StalenessEngine:
    """Computes objective `STALE ARTIFACTS`, `STALE TESTS`, and reverse impact graphs."""

    def __init__(
        self,
        store: Store,
        session: str,
        *,
        plugins: PluginRegistry | None = None,
    ) -> None:
        self.store = store
        self.session = validate_identifier(session, field_name="session")
        self.store.session(self.session)
        self._plugins = plugins
        from contextvars import ContextVar

        self._pending = ContextVar("pending", default=None)

    @property
    def pending(self):
        return self._pending.get() or {}

    @pending.setter
    def pending(self, rows):
        self._pending.set(rows)

    @property
    def plugins(self) -> PluginRegistry:
        return self._plugins if self._plugins is not None else self.store.plugins

    def _version_tuple_by_id(self, version_id: int) -> tuple[int, int, Tier, bool] | None:
        v_cols = self.store.version_handle_cols("v")
        row = self.store.db.execute(
            f"SELECT v.id, v.version, {v_cols}, v.tier, v.mode FROM versions v WHERE v.id = ?",
            (int(version_id),),
        ).fetchone()
        if row is None or int(row["mode"]) == 0:
            return None
        disp_ver, is_draft = self.store.resolve_row_display_version(row)
        return (int(row["id"]), disp_ver, Tier(int(row["tier"])), is_draft)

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
        fallback: tuple[int, int, Tier, bool],
    ) -> tuple[int, int, Tier, bool]:
        """Resolve the version of `in_path` that was live in `self.session` when `iw` wrote its artifact."""

        def _from_post_ev() -> tuple[int, int, Tier, bool] | None:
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

        def _from_post_pub() -> tuple[int, int, Tier, bool] | None:
            if post_pub is None:
                return None
            if live_node is not None:
                draft_parent = self._draft_merge_parent_id(live_node.version_id)
                if draft_parent is not None:
                    resolved = self._version_tuple_by_id(draft_parent)
                    if resolved is not None:
                        return resolved
            v_cols = self.store.version_handle_cols("v")
            hist_row = self.store.db.execute(
                f"""
                SELECT v.id, v.version, {v_cols}, v.tier, v.mode
                FROM history h
                JOIN versions v ON v.id = h.version
                WHERE h.path = ? AND h.publication <= ?
                ORDER BY h.publication DESC
                LIMIT 1
                """,
                (in_path, iw.basis),
            ).fetchone()
            if hist_row is not None and int(hist_row["mode"]) != 0:
                disp_ver, is_draft = self.store.resolve_row_display_version(hist_row)
                return (int(hist_row["id"]), disp_ver, Tier(int(hist_row["tier"])), is_draft)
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

    def _overlay_in_flight_producers_in_tx(
        self,
        *,
        session_basis: int,
        live: dict[str, LiveFileNode],
        producers: dict[str, _ActivityInfo],
        latest_prior_producer_by_path: dict[str, _ActivityInfo],
        policy: PolicyEngine,
        trunk_paths: Collection[str] = (),
    ) -> None:
        """Overlay live tracked derived files flushed during an active in-flight command.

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
        for path, row in self.pending.items():
            if row["command_id"] in open_by_id and row["last_write"] and path in live:
                ev_rows.append(
                    dict(
                        command_id=row["command_id"],
                        path=path,
                        version=live[path].version_id,
                        basis=session_basis,
                        ts_ns=row["last_write"],
                        id=0,
                    )
                )
        if not ev_rows:
            return

        trunk_path_set = trunk_paths if isinstance(trunk_paths, set) else set(trunk_paths)
        in_flight_writes: dict[str, _InFlightWrite] = {}
        draft_parent_cache: dict[int, int | None] = {}
        for er in ev_rows:
            path = str(er["path"])
            live_node = live.get(path)
            if live_node is None or not is_tracked_derived(
                live_node, policy, in_trunk=(path in trunk_path_set), store=self.store
            ):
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
            in_flight_reads: dict[str, tuple[int, int, Tier, bool]] = {}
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
                    pending = self.pending.get(in_path)
                    if post_ev is None and post_pub is None and pending and (pending["last_write"] or 0) > iw.ts_ns:
                        if (pending["first_write"] or 0) <= iw.ts_ns:
                            prior = (0, 0, Tier(pending["tier"]), True)
                        else:
                            node = self.store.db.execute(
                                "SELECT version FROM nodes WHERE session=? AND path=?", (self.session, in_path)
                            ).fetchone()
                            prior = self._file_version_tuple_by_id(node[0]) if node else None
                        if prior:
                            in_flight_reads[in_path] = prior
                            in_flight_read_ns[in_path] = iw.ts_ns
                    elif post_ev is None and post_pub is None:
                        if in_live is not None:
                            in_flight_reads[in_path] = (
                                in_live.version_id,
                                in_live.version,
                                in_live.tier,
                                in_live.is_draft,
                            )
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
            in_flight_exact: dict[str, dict[str, tuple[int, int, Tier, bool]]] = {}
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
                writes={art_path: (live_art.version_id, live_art.version, live_art.tier, live_art.is_draft)},
                read_first_ns=in_flight_read_ns,
                write_done_ns={art_path: iw.ts_ns},
                exact_artifact_inputs=in_flight_exact,
                read_evidence=prior_prod.read_evidence if prior_prod is not None else None,
                input_completeness=(
                    prior_prod.input_completeness
                    if prior_prod is not None
                    else (
                        str(InputCompleteness.OBSERVED)
                        if in_flight_reads
                        else str(InputCompleteness.UNOBSERVED)
                    )
                ),
                workspace_scope=str(WorkspaceScope.IN_TREE),
            )

    def _file_version_tuple_by_id(self, version_id: int) -> tuple[int, int, Tier, bool] | None:
        v_cols = self.store.version_handle_cols("v")
        row = self.store.db.execute(
            f"SELECT v.id, v.version, {v_cols}, v.tier, v.mode FROM versions v WHERE v.id = ?",
            (int(version_id),),
        ).fetchone()
        if row is None or not _is_file_mode(int(row["mode"])):
            return None
        disp_ver, is_draft = self.store.resolve_row_display_version(row)
        return (int(row["id"]), disp_ver, Tier(int(row["tier"])), is_draft)

    def _pre_snapshot_file_version_in_tx(
        self,
        snap: Mapping[str, Any] | None,
    ) -> tuple[int, int, Tier, bool] | None:
        if not snap:
            return None
        mode = snap.get("mode")
        if mode is not None and not _is_file_mode(int(mode)):
            return None
        vid = snap.get("version_id")
        if vid is None:
            return None
        vnum = snap.get("version")
        tier = snap.get("tier")
        if (
            vnum is not None
            and tier is not None
            and mode is not None
            and (not self.store.is_split_handle_mode or "trunk_version" in snap or "draft_seq" in snap)
        ):
            disp_ver, is_draft = self.store.resolve_display_version(
                int(vnum),
                snap.get("trunk_version"),
                snap.get("draft_seq"),
            )
            return (int(vid), disp_ver, Tier(int(tier)), is_draft)
        return self._file_version_tuple_by_id(int(vid))

    @staticmethod
    def _extract_overlay_read_ts(
        events: Sequence[TraceEventFrame],
        workspace_root: str | None,
    ) -> dict[str, list[int]]:
        """Extract sorted wall-clock read/exec timestamps per workspace-relative path."""
        root_path: PurePosixPath | None = None
        if workspace_root is not None:
            raw_root = os.fspath(workspace_root)
            if raw_root:
                root_path = PurePosixPath(posixpath.normpath(raw_root))

        def _scope(raw: str | None) -> str | None:
            if not raw:
                return None
            norm = posixpath.normpath(raw)
            if root_path is not None:
                if not norm.startswith("/"):
                    return None
                cand = PurePosixPath(norm)
                if cand == root_path or not cand.is_relative_to(root_path):
                    return None
                return _safe_relpath(cand.relative_to(root_path).as_posix())
            return _safe_relpath(norm)

        read_ts_by_path: dict[str, list[int]] = {}
        for ev in events:
            if (
                ev.kind == TraceEventKind.OPEN
                and ev.mode in (AccessMode.READ, AccessMode.READ_WRITE, AccessMode.EXEC)
            ) or ev.kind == TraceEventKind.EXEC:
                rel = _scope(ev.path)
                if rel is not None:
                    read_ts_by_path.setdefault(rel, []).append(int(ev.ts_ns))
        return read_ts_by_path

    @staticmethod
    def _filter_exited_terminal_units(
        events: Sequence[TraceEventFrame],
        exec_units: Sequence[ExecutionUnitSummary],
    ) -> tuple[ExecutionUnitSummary, ...]:
        """Return only terminal execution units whose thread-group leader has ALREADY exited."""
        if not exec_units:
            return ()
        ordered = [ev for _, ev in sorted(enumerate(events), key=lambda pair: (pair[1].ts_ns, pair[0]))]
        exec_events: list[tuple[int, TraceEventFrame]] = []
        proc_exit_indices_by_pid: dict[int, list[int]] = {}
        for idx, ev in enumerate(ordered):
            if ev.kind == TraceEventKind.EXEC:
                exec_events.append((idx, ev))
            elif ev.kind == TraceEventKind.PROC_EXIT:
                proc_exit_indices_by_pid.setdefault(ev.pid, []).append(idx)

        has_1to1 = len(exec_events) == len(exec_units)
        exited: list[ExecutionUnitSummary] = []
        for pos, unit in enumerate(exec_units):
            if not unit.is_terminal:
                continue
            if unit.ended_ns is None or unit.ended_ns <= 0:
                continue
            if unit.exit_code is None and unit.signal is None:
                continue
            if has_1to1:
                exec_idx, exec_ev = exec_events[pos]
                leader_pid = exec_ev.tgid if (exec_ev.tgid is not None and exec_ev.tgid > 0) else exec_ev.pid
                leader_exits = proc_exit_indices_by_pid.get(leader_pid)
                if not leader_exits or not any(ex_idx > exec_idx for ex_idx in leader_exits):
                    continue
            exited.append(unit)
        return tuple(exited)

    def _collect_overlay_transitions_in_tx(
        self,
        active_trace: ActiveTraceEntry,
        *,
        session_basis: int,
        session_dispatch: int,
        pre_versions: Mapping[str, tuple[int, int, Tier, bool]],
        live: Mapping[str, LiveFileNode],
    ) -> tuple[dict[str, list[_OverlayTransition]], set[str]]:
        """Reconstruct mid-command per-path version transitions since `active_trace.started_ns` (read-only)."""
        transitions_by_path: dict[str, list[_OverlayTransition]] = {}
        events_by_path: set[str] = set()
        started_ns = int(active_trace.started_ns)

        ev_rows = self.store.db.execute(
            """
            SELECT id, op, path, version, basis, command_id, ts_ns
            FROM events
            WHERE session = ? AND (ts_ns >= ? OR command_id = ?)
            ORDER BY ts_ns ASC, id ASC
            """,
            (self.session, started_ns, active_trace.act_id),
        ).fetchall()

        for ev in ev_rows:
            path = str(ev["path"])
            if path == "/":
                continue
            op = str(ev["op"])
            ev_id = int(ev["id"])
            ev_ts = int(ev["ts_ns"])
            ev_basis = int(ev["basis"]) if ev["basis"] is not None else None
            cmd_id = str(ev["command_id"]) if ev["command_id"] is not None else None
            ev_vid = int(ev["version"]) if ev["version"] is not None else None
            events_by_path.add(path)

            if op == "discard":
                eff_basis = ev_basis if ev_basis is not None else session_basis
                hist_row = self.store.db.execute(
                    """
                    SELECT h.version, v.mode
                    FROM history h
                    JOIN versions v ON v.id = h.version
                    WHERE h.path = ? AND h.publication <= ?
                    ORDER BY h.publication DESC
                    LIMIT 1
                    """,
                    (path, eff_basis),
                ).fetchone()
                reverted_ver: tuple[int, int, Tier, bool] | None = None
                if (
                    ev_vid is not None
                    and hist_row is not None
                    and int(hist_row["version"]) == ev_vid
                    and _is_file_mode(int(hist_row["mode"]))
                ):
                    reverted_ver = self._file_version_tuple_by_id(ev_vid)
                transitions_by_path.setdefault(path, []).append(
                    _OverlayTransition(
                        ts_ns=ev_ts,
                        version=reverted_ver,
                        source="discard",
                        basis_after=ev_basis,
                        event_id=ev_id,
                    )
                )
            elif op in ("create", "write", "rename_to"):
                if ev_vid is not None:
                    ver = self._file_version_tuple_by_id(ev_vid)
                    src = "self_write" if cmd_id == active_trace.act_id else "external"
                    transitions_by_path.setdefault(path, []).append(
                        _OverlayTransition(
                            ts_ns=ev_ts,
                            version=ver,
                            source=src,
                            basis_after=ev_basis,
                            event_id=ev_id,
                        )
                    )
            elif op in ("unlink", "rmdir", "rename_from"):
                src = "self_write" if cmd_id == active_trace.act_id else "external"
                transitions_by_path.setdefault(path, []).append(
                    _OverlayTransition(
                        ts_ns=ev_ts,
                        version=None,
                        source=src,
                        basis_after=ev_basis,
                        event_id=ev_id,
                    )
                )

        # Reconstruct mid-command trunk reconciliation points (`pf sync` / `pf publish`).
        min_iso_ns = (started_ns // 1_000) * 1_000
        pre_basis = int(session_dispatch)
        raw_entries: list[tuple[int, int, int, int, str, dict[str, Any]]] = []

        try:
            sync_rows = self.store.db.execute(
                """
                SELECT id, from_basis, to_basis, created_at
                FROM pf_sync_events
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (self.session,),
            ).fetchall()
        except sqlite3.OperationalError:
            sync_rows = []
        for r in sync_rows:
            ts = _parse_iso_to_ns(r["created_at"])
            fb = int(r["from_basis"])
            tb = int(r["to_basis"])
            if ts is not None and ts < min_iso_ns:
                pre_basis = max(pre_basis, tb)
            else:
                raw_entries.append(
                    (
                        ts if ts is not None else 0,
                        fb,
                        tb,
                        0,
                        "sync",
                        {"ts_ns": ts, "from_basis": fb, "to_basis": tb},
                    )
                )

        pub_rows = self.store.db.execute(
            """
            SELECT id, parent_pub, created_at
            FROM publications
            WHERE session = ?
            ORDER BY id ASC
            """,
            (self.session,),
        ).fetchall()
        for r in pub_rows:
            ts = _parse_iso_to_ns(r["created_at"])
            pid = int(r["id"])
            parent_pub = int(r["parent_pub"]) if r["parent_pub"] is not None else pid
            if ts is not None and ts < min_iso_ns:
                pre_basis = max(pre_basis, pid)
            else:
                raw_entries.append(
                    (
                        ts if ts is not None else 0,
                        parent_pub,
                        pid,
                        1,
                        "publish",
                        {"ts_ns": ts, "pub_id": pid, "parent_pub": parent_pub},
                    )
                )

        try:
            conf_rows = self.store.db.execute(
                """
                SELECT id, from_basis, head_pub, created_at
                FROM pf_conflict_events
                WHERE session_id = ? AND op = 'publish'
                ORDER BY id ASC
                """,
                (self.session,),
            ).fetchall()
        except sqlite3.OperationalError:
            conf_rows = []
        for r in conf_rows:
            ts = _parse_iso_to_ns(r["created_at"])
            fb = int(r["from_basis"])
            hp = int(r["head_pub"])
            if ts is not None and ts < min_iso_ns:
                pre_basis = max(pre_basis, hp)
            else:
                raw_entries.append(
                    (
                        ts if ts is not None else 0,
                        fb,
                        hp,
                        2,
                        "publish_conflict",
                        {"ts_ns": ts, "from_basis": fb, "to_basis": hp},
                    )
                )

        raw_entries.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        reconcile_points: list[_OverlayReconcilePoint] = []
        running_basis = pre_basis
        for _, _, _, _, kind, data in raw_entries:
            if kind == "sync":
                fb = int(data["from_basis"])
                tb = int(data["to_basis"])
                reconcile_points.append(
                    _OverlayReconcilePoint(ts_ns=data["ts_ns"], from_basis=fb, to_basis=tb, kind="sync")
                )
                running_basis = max(running_basis, tb)
            elif kind == "publish":
                pub_id = int(data["pub_id"])
                parent_pub = int(data["parent_pub"])
                reconcile_points.append(
                    _OverlayReconcilePoint(
                        ts_ns=data["ts_ns"],
                        from_basis=running_basis,
                        to_basis=parent_pub,
                        kind="publish",
                    )
                )
                running_basis = max(running_basis, pub_id)
            else:
                fb = int(data["from_basis"])
                tb = int(data["to_basis"])
                reconcile_points.append(
                    _OverlayReconcilePoint(
                        ts_ns=data["ts_ns"],
                        from_basis=fb,
                        to_basis=tb,
                        kind="publish_conflict",
                    )
                )
                running_basis = max(running_basis, tb)

        if session_basis > running_basis:
            reconcile_points.append(
                _OverlayReconcilePoint(
                    ts_ns=None,
                    from_basis=running_basis,
                    to_basis=session_basis,
                    kind="basis_advance",
                )
            )

        # Dual-parent merge versions created during this command.
        merge_by_path_peer: dict[tuple[str, int], tuple[tuple[int, int, Tier, bool] | None, int]] = {}
        all_mid_merges: list[tuple[str, int, tuple[int, int, Tier, bool] | None, int]] = []
        v_cols = self.store.version_handle_cols("v")
        try:
            merge_rows = self.store.db.execute(
                f"""
                SELECT v.path, v.id AS version_id, v.version, {v_cols}, v.tier, v.mode, v.mtime_ns, m.parent AS peer_vid
                FROM pf_merge_parents m
                JOIN versions v ON v.id = m.version
                WHERE m.role = 'public' AND v.author = ? AND v.mtime_ns >= ?
                ORDER BY v.id ASC
                """,
                (self.session, started_ns),
            ).fetchall()
        except sqlite3.OperationalError:
            merge_rows = []
        for mr in merge_rows:
            mpath = str(mr["path"])
            mvid = int(mr["version_id"])
            peer_vid = int(mr["peer_vid"])
            mmode = int(mr["mode"])
            if _is_file_mode(mmode):
                m_disp, m_draft = self.store.resolve_row_display_version(mr)
                mver: tuple[int, int, Tier, bool] | None = (mvid, m_disp, Tier(int(mr["tier"])), m_draft)
            else:
                mver = None
            mmtime = int(mr["mtime_ns"])
            merge_by_path_peer[(mpath, peer_vid)] = (mver, mvid)
            all_mid_merges.append((mpath, mvid, mver, mmtime))

        conflicts_by_path_peer: dict[tuple[str, int], int | None] = {}
        try:
            conf_state_rows = self.store.db.execute(
                "SELECT path, work, peer FROM pf_conflicts WHERE session = ?",
                (self.session,),
            ).fetchall()
        except sqlite3.OperationalError:
            conf_state_rows = []
        for cr in conf_state_rows:
            if cr["peer"] is not None:
                conflicts_by_path_peer[(str(cr["path"]), int(cr["peer"]))] = (
                    int(cr["work"]) if cr["work"] is not None else None
                )

        consumed_merge_vids: set[int] = set()
        for rp in reconcile_points:
            if rp.to_basis <= rp.from_basis:
                continue
            hist_rows = self.store.db.execute(
                f"""
                SELECT h.path, v.id AS version_id, v.version, {v_cols}, v.tier, v.mode
                FROM (
                    SELECT path, MAX(publication) AS pub
                    FROM history
                    WHERE publication > ? AND publication <= ?
                    GROUP BY path
                ) latest
                JOIN history h ON h.path = latest.path AND h.publication = latest.pub
                JOIN versions v ON v.id = h.version
                """,
                (rp.from_basis, rp.to_basis),
            ).fetchall()
            for hr in hist_rows:
                hpath = str(hr["path"])
                if hpath == "/":
                    continue
                peer_vid = int(hr["version_id"])
                peer_mode = int(hr["mode"])
                merged_entry = merge_by_path_peer.get((hpath, peer_vid))
                if merged_entry is not None:
                    installed, mvid = merged_entry
                    consumed_merge_vids.add(mvid)
                else:
                    if (hpath, peer_vid) in conflicts_by_path_peer:
                        work_vid = conflicts_by_path_peer[(hpath, peer_vid)]
                        if work_vid != peer_vid:
                            continue
                    pre_v = pre_versions.get(hpath)
                    live_n = live.get(hpath)
                    if (
                        pre_v is not None
                        and live_n is not None
                        and pre_v[0] == live_n.version_id
                        and pre_v[0] != peer_vid
                        and hpath not in events_by_path
                    ):
                        continue
                    if _is_file_mode(peer_mode):
                        p_disp, p_draft = self.store.resolve_row_display_version(hr)
                        installed = (peer_vid, p_disp, Tier(int(hr["tier"])), p_draft)
                    else:
                        installed = None
                transitions_by_path.setdefault(hpath, []).append(
                    _OverlayTransition(
                        ts_ns=rp.ts_ns,
                        version=installed,
                        source=rp.kind,
                        basis_after=rp.to_basis,
                    )
                )

        for mpath, mvid, mver, mmtime in all_mid_merges:
            if mvid in consumed_merge_vids:
                continue
            transitions_by_path.setdefault(mpath, []).append(
                _OverlayTransition(
                    ts_ns=mmtime,
                    version=mver,
                    source="sync",
                    basis_after=session_basis,
                )
            )

        for path, row in self.pending.items():
            node = live.get(path)
            first, last = row["first_write"], row["last_write"]
            if first is None or last is None:
                continue
            transitions = transitions_by_path.setdefault(path, [])
            if node and first < last:
                # Earlier pending bytes were overwritten, not archived. A
                # request-local key keeps them distinct from the current bytes.
                transitions.append(
                    _OverlayTransition(ts_ns=first, version=(0, 0, node.tier, True), source="self_write")
                )
            version = (node.version_id, node.version, node.tier, node.is_draft) if node else None
            transitions.append(_OverlayTransition(ts_ns=last, version=version, source="self_write"))

        for trs in transitions_by_path.values():
            trs.sort(
                key=lambda tr: (
                    tr.ts_ns is None,
                    tr.ts_ns if tr.ts_ns is not None else 0,
                    tr.event_id if tr.event_id is not None else 0,
                    tr.basis_after if tr.basis_after is not None else 0,
                )
            )

        externally_introduced: set[str] = set()
        for path, trs in transitions_by_path.items():
            if path in pre_versions:
                continue
            if any(tr.source != "self_write" and tr.version is not None for tr in trs):
                externally_introduced.add(path)

        return transitions_by_path, externally_introduced

    def _overlay_in_flight_tests_in_tx(
        self,
        active_trace: ActiveTraceEntry,
        *,
        session_basis: int,
        session_dispatch: int,
        live: dict[str, LiveFileNode],
        activities: dict[str, _ActivityInfo],
        known_paths: set[str],
        policy: PolicyEngine,
    ) -> bool:
        """Read-only in-memory overlay of already-exited terminal test units from `active_trace`.

        Returns `True` when live trace coverage is present (or the activity is already committed
        in SQLite), and `False` when no readable trace file is available. NEVER mutates SQLite.
        """
        if active_trace.session_id != self.session:
            return False
        # If `finish_activity()` already committed `ended_ns IS NOT NULL`, prefer committed DB rows.
        if active_trace.act_id in activities:
            return True
        if not active_trace.host_trace_path.is_file():
            return False

        try:
            parsed = parse_trace_file(active_trace.host_trace_path)
        except OSError:
            return False

        stdio_frames: tuple[StdioWriteFrame, ...] = ()
        if active_trace.host_stdio_path is not None and active_trace.host_stdio_path.is_file():
            try:
                stdio_frames = read_stdio_frames(active_trace.host_stdio_path)
            except (OSError, ValueError):
                stdio_frames = ()

        if not parsed.events:
            return True

        # Same read-evidence boundary as `finish_activity()`: v3 open-only frames never count.
        normalized = normalize_read_evidence(parsed.events)
        obs = summarize_trace(
            normalized,
            workspace_root=active_trace.workspace_root,
            is_scratch=policy.is_untracked,
            is_shared=policy.is_shared,
            stdio_frames=stdio_frames,
        )
        # Compute explicit --check unit IDs on unfiltered exec_units BEFORE dropping non-terminal `u_pf`.
        explicit_check_unit_ids = extract_explicit_check_unit_ids(obs.exec_units)
        exited_units = self._filter_exited_terminal_units(normalized.events, obs.exec_units)
        if not exited_units:
            return True

        # Build pre-snapshot version map and mid-command transitions (strictly read-only).
        pre_versions: dict[str, tuple[int, int, Tier, bool]] = {}
        pre_modes: dict[str, int] = {}
        for raw_p, snap in active_trace.pre_snapshot.items():
            rel = _safe_relpath(raw_p)
            if not rel:
                continue
            ver = self._pre_snapshot_file_version_in_tx(snap)
            if ver is not None:
                pre_versions[rel] = ver
                if snap.get("mode") is not None:
                    pre_modes[rel] = int(snap["mode"])

        transitions_by_path, externally_introduced = self._collect_overlay_transitions_in_tx(
            active_trace,
            session_basis=session_basis,
            session_dispatch=session_dispatch,
            pre_versions=pre_versions,
            live=live,
        )

        all_trace_ts: list[int] = [int(ev.ts_ns) for ev in parsed.events]
        now_ns = time.time_ns()
        clock_slack_ns = 60_000_000_000  # 60 s slack
        trace_uses_wall_clock = bool(all_trace_ts) and (
            (int(active_trace.started_ns) - clock_slack_ns) <= min(all_trace_ts)
            and max(all_trace_ts) <= (max(now_ns, int(active_trace.started_ns)) + clock_slack_ns)
        )

        in_flight_writes: set[str] = set()
        for u in exited_units:
            for raw_w in u.explicit_written_paths:
                w_rel = _safe_relpath(raw_w)
                if w_rel:
                    in_flight_writes.add(w_rel)
            for raw_w in u.written_paths:
                w_rel = _safe_relpath(raw_w)
                if w_rel and any(tr.source == "self_write" for tr in transitions_by_path.get(w_rel, ())):
                    in_flight_writes.add(w_rel)

        all_unit_reads = sorted({p for u in exited_units for p in u.causal_read_paths})
        all_unit_execs = sorted({u.exec_path for u in exited_units if u.exec_path})
        # Resolve indirect artifact reads (e.g. `.pyc -> .py`, `.so -> .pyx`) BEFORE parsing tests
        # so per-unit parse contexts carry real source paths even with pre-warmed `__pycache__`.
        known_read_paths = set(pre_versions) | externally_introduced | set(live) | set(transitions_by_path)
        resolved_read_map = self.plugins.resolve_read_paths(all_unit_reads, known_read_paths)
        expanded_all_reads = sorted(
            {
                *all_unit_reads,
                *(target for targets in resolved_read_map.values() for target in targets),
            }
        )
        pre_overlay_scope = classify_workspace_scope(
            cmd=active_trace.cmd,
            cwd=active_trace.cwd,
            workspace_root=active_trace.workspace_root,
            exec_units=exited_units,
            has_workspace_io=bool(expanded_all_reads or in_flight_writes),
        )
        overlay_text_vids: dict[str, int] = {}
        for rel in (*expanded_all_reads, *in_flight_writes):
            norm_rel = _safe_relpath(rel)
            if not norm_rel or norm_rel in overlay_text_vids:
                continue
            pre_v = pre_versions.get(norm_rel)
            if pre_v is not None and pre_v[2] == Tier.SOURCE:
                overlay_text_vids[norm_rel] = pre_v[0]
            else:
                live_n = live.get(norm_rel)
                if live_n is not None and live_n.tier == Tier.SOURCE and live_n.version_id > 0:
                    overlay_text_vids[norm_rel] = live_n.version_id
        overlay_text_cache: dict[str, str | None] = {}

        def _read_overlay_file(raw_path: str) -> str | None:
            rel = _safe_relpath(raw_path)
            if rel is None or rel not in overlay_text_vids:
                return None
            if rel in overlay_text_cache:
                return overlay_text_cache[rel]
            text: str | None = None
            try:
                raw_bytes = self.store.read_version_bytes(overlay_text_vids[rel])
                if len(raw_bytes) <= DEFAULT_MAX_TEXT_BYTES and b"\x00" not in raw_bytes:
                    text = raw_bytes.decode("utf-8")
            except Exception:
                text = None
            overlay_text_cache[rel] = text
            return text

        parse_ctx = TestParseContext(
            act_id=active_trace.act_id,
            cmd=active_trace.cmd,
            cwd=active_trace.cwd,
            exit_code=None,
            stdout="",
            stderr="",
            read_paths=tuple(expanded_all_reads),
            write_paths=tuple(sorted(in_flight_writes)),
            exec_paths=tuple(all_unit_execs),
            extra={
                "policy": policy,
                "is_derived_path": policy.is_derived,
                "is_policy_test_path": policy.is_test_script,
                "explicit_check": bool(active_trace.explicit_check),
                "explicit_check_unit_ids": explicit_check_unit_ids,
                "workspace_root": active_trace.workspace_root,
                "workspace_scope": str(pre_overlay_scope),
                "resolved_read_map": resolved_read_map,
                "workspace_has_path": known_read_paths.__contains__,
                "read_observed_file": _read_overlay_file,
            },
            exec_units=exited_units,
            has_stdio_capture=obs.has_stdio_capture,
        )
        parsed_test = self.plugins.parse_test_activity(parse_ctx)
        if parsed_test is None or not parsed_test.cases:
            return True

        read_ts_by_path = self._extract_overlay_read_ts(normalized.events, active_trace.workspace_root)
        for raw_p, first_ts in obs.read_first_ns:
            rel = _safe_relpath(raw_p)
            if rel:
                ts_list = read_ts_by_path.setdefault(rel, [])
                if int(first_ts) not in ts_list:
                    ts_list.append(int(first_ts))
        for raw_obs_path, targets in resolved_read_map.items():
            raw_rel = _safe_relpath(raw_obs_path)
            raw_ts_list = read_ts_by_path.get(raw_rel or raw_obs_path)
            if raw_ts_list:
                for target in targets:
                    read_ts_by_path.setdefault(target, []).extend(raw_ts_list)
        for rel in list(read_ts_by_path):
            read_ts_by_path[rel] = sorted(set(read_ts_by_path[rel]))

        unit_by_group = {f"u{u.unit_id}": u for u in exited_units}
        seen_groups: dict[str, None] = {}
        for case in parsed_test.cases:
            if case.test_group and case.test_group in unit_by_group:
                seen_groups.setdefault(case.test_group, None)

        test_inputs: dict[str, dict[str, tuple[int, int, Tier, bool]]] = {}
        combined_reads: dict[str, tuple[int, int, Tier, bool]] = {}
        for group in seen_groups:
            unit = unit_by_group[group]
            unit_end_ns = int(unit.ended_ns)
            unit_written = {_safe_relpath(p) for p in unit.written_paths if _safe_relpath(p)}
            unit_explicit_written = {
                _safe_relpath(p) for p in unit.explicit_written_paths if _safe_relpath(p)
            }
            unit_input_paths: set[str] = set()
            for raw_in in unit.causal_read_paths:
                in_rel = _safe_relpath(raw_in)
                if not in_rel:
                    continue
                unit_input_paths.add(in_rel)
                for mapped_target in resolved_read_map.get(in_rel, ()):
                    unit_input_paths.add(mapped_target)

            group_map: dict[str, tuple[int, int, Tier, bool]] = {}
            for in_rel in sorted(unit_input_paths):
                if in_rel in unit_explicit_written:
                    continue
                live_node = live.get(in_rel)
                mode = (
                    live_node.mode
                    if live_node is not None
                    else pre_modes.get(in_rel, stat.S_IFREG | 0o644)
                )
                if policy.is_untracked(in_rel, mode=mode):
                    continue
                pre_ver = pre_versions.get(in_rel)
                trs = transitions_by_path.get(in_rel, ())
                if in_rel in unit_written and (
                    (pre_ver is None and in_rel not in externally_introduced)
                    or any(
                        tr.source == "self_write"
                        and (
                            tr.ts_ns is None
                            or not trace_uses_wall_clock
                            or unit.started_ns <= 0
                            or (unit.started_ns <= tr.ts_ns <= unit_end_ns)
                        )
                        for tr in trs
                    )
                ):
                    continue
                if pre_ver is None and in_rel not in externally_introduced and not trs:
                    continue

                if not trs:
                    resolved_ver = pre_ver
                elif trace_uses_wall_clock:
                    in_ts_list = read_ts_by_path.get(in_rel, ())
                    causal_ts = [t for t in in_ts_list if t <= unit_end_ns]
                    eff_ts = causal_ts[-1] if causal_ts else unit_end_ns
                    active_ver = pre_ver
                    for tr in trs:
                        if tr.ts_ns is not None:
                            if tr.ts_ns <= eff_ts:
                                active_ver = tr.version
                        elif tr.source != "self_write" and active_ver is None and tr.version is not None:
                            active_ver = tr.version
                    if active_ver is None and pre_ver is None and in_rel in externally_introduced:
                        for tr in trs:
                            if tr.source != "self_write" and tr.version is not None:
                                active_ver = tr.version
                                break
                    resolved_ver = active_ver
                else:
                    if pre_ver is not None:
                        resolved_ver = pre_ver
                    elif in_rel in externally_introduced:
                        ext_vers = [tr.version for tr in trs if tr.source != "self_write" and tr.version is not None]
                        resolved_ver = ext_vers[-1] if ext_vers else None
                    else:
                        resolved_ver = None

                if resolved_ver is None:
                    continue
                group_map[in_rel] = resolved_ver
                combined_reads[in_rel] = resolved_ver
                known_paths.add(in_rel)
            test_inputs[group] = group_map

        open_row = self.store.db.execute(
            """
            SELECT rowid, started_ns
            FROM activities
            WHERE act_id = ? AND session_id = ? AND ended_ns IS NULL
            LIMIT 1
            """,
            (active_trace.act_id, self.session),
        ).fetchone()
        rowid = (
            int(open_row["rowid"])
            if open_row is not None
            else (max((a.rowid for a in activities.values()), default=0) + 1)
        )
        started_ns = int(open_row["started_ns"]) if open_row is not None else int(active_trace.started_ns)

        has_partial_overlay = bool(
            obs.truncated
            or parsed.malformed_lines > 0
            or any(kind in PARTIAL_READ_OBSERVATION_KINDS for _, kind, _ in obs.read_observations)
        )
        overlay_read_evidence = (
            str(normalized.read_evidence) if normalized.read_evidence is not None else None
        )
        overlay_compound = is_unseparated_compound_command(active_trace.cmd)
        overlay_scope = classify_workspace_scope(
            cmd=active_trace.cmd,
            cwd=active_trace.cwd,
            workspace_root=active_trace.workspace_root,
            exec_units=exited_units,
            has_workspace_io=bool(combined_reads or in_flight_writes),
        )
        tagged_overlay_cases: list[TestCaseOutcome] = []
        for case in parsed_test.cases:
            if case.test_group is not None and case.test_group in unit_by_group:
                unit = unit_by_group[case.test_group]
                if has_partial_overlay:
                    c_comp = InputCompleteness.PARTIAL
                elif test_inputs.get(case.test_group):
                    c_comp = InputCompleteness.OBSERVED
                elif overlay_read_evidence == str(ReadEvidence.SYSCALL):
                    c_comp = InputCompleteness.CONFIRMED_EMPTY
                else:
                    c_comp = InputCompleteness.UNOBSERVED
                c_scope = (
                    case.workspace_scope
                    if case.workspace_scope is not None
                    else str(
                        classify_workspace_scope(
                            cmd=active_trace.cmd,
                            cwd=active_trace.cwd,
                            workspace_root=active_trace.workspace_root,
                            exec_units=(unit,),
                            has_workspace_io=bool(unit.subtree_read_paths),
                        )
                    )
                )
            else:
                if has_partial_overlay or overlay_compound:
                    c_comp = InputCompleteness.PARTIAL
                elif combined_reads:
                    c_comp = InputCompleteness.OBSERVED
                elif overlay_read_evidence == str(ReadEvidence.SYSCALL):
                    c_comp = InputCompleteness.CONFIRMED_EMPTY
                else:
                    c_comp = InputCompleteness.UNOBSERVED
                c_scope = case.workspace_scope or str(overlay_scope)

            if c_scope in (WorkspaceScope.FOREIGN_TREE, WorkspaceScope.UNKNOWN):
                eff_file_path: str | None = None
                eff_def_res = str(DefinitionResolution.UNKNOWN)
            else:
                eff_file_path = case.file_path
                if eff_file_path is None:
                    eff_def_res = str(DefinitionResolution.UNKNOWN)
                elif case.definition_resolution is not None:
                    eff_def_res = str(case.definition_resolution)
                else:
                    eff_def_res = str(DefinitionResolution.FRAMEWORK_DIRECT)

            tagged_overlay_cases.append(
                replace(
                    case,
                    file_path=eff_file_path,
                    input_completeness=str(c_comp),
                    definition_resolution=eff_def_res,
                    workspace_scope=c_scope,
                )
            )

        overlay_unseparated = bool(
            overlay_compound
            and any(c.test_group is None or c.test_group not in unit_by_group for c in tagged_overlay_cases)
        )
        overlay_completeness = classify_activity_completeness(
            has_trace_stream=True,
            has_cmd_start=obs.has_cmd_start,
            has_cmd_end=True,  # All overlaid units are already-exited terminal units
            read_evidence=overlay_read_evidence,
            has_proven_reads=bool(combined_reads or any(test_inputs.values())),
            has_partial_trace=has_partial_overlay,
            unseparated_compound=overlay_unseparated,
        )

        activities[active_trace.act_id] = _ActivityInfo(
            act_id=active_trace.act_id,
            session_id=self.session,
            cmd=active_trace.cmd,
            cwd=active_trace.cwd,
            exit_code=None,
            duration_ms=None,
            started_ns=started_ns,
            ended_ns=None,
            rowid=rowid,
            reads=combined_reads,
            writes={},
            read_evidence=overlay_read_evidence,
            input_completeness=str(overlay_completeness),
            workspace_scope=str(overlay_scope),
            raw_input_completeness=str(overlay_completeness),
            test_inputs=test_inputs,
            test_framework=parsed_test.framework,
            test_cases=tagged_overlay_cases,
        )
        return True

    def _load_graph_context(
        self,
        *,
        active_trace: ActiveTraceEntry | None = None,
        attempt_id: str | None = None,
    ) -> _GraphState:
        """Load complete session graph state including candidate producers and publication metadata."""
        with self.store.read_transaction():
            sess_row = self.store.session(self.session)
            session_basis = int(sess_row["basis"])
            session_dispatch = int(sess_row["dispatch"])
            max_pub = max(session_basis, session_dispatch)
            version_meta: dict[int, tuple[str | None, int]] = {}
            version_previous: dict[int, int | None] = {}

            # 1. Live non-directory files in this session.
            live: dict[str, LiveFileNode] = {}
            for row in self.store.snapshot(self.session):
                path = str(row["path"])
                mode = int(row["mode"])
                if path == "/" or not mode or stat.S_ISDIR(mode):
                    continue
                disp_ver, is_draft = self.store.resolve_row_display_version(row)
                live[path] = LiveFileNode(
                    path=path,
                    version_id=int(row["version_id"]),
                    version=disp_ver,
                    tier=Tier(int(row["tier"])),
                    mode=mode,
                    sha256=row["sha256"],
                    is_draft=is_draft,
                )

            for i, (path, row) in enumerate(sorted(self.pending.items()), 1):
                if not row["mode"] or stat.S_ISDIR(row["mode"]):
                    live.pop(path, None)
                elif path not in live or (live[path].sha256, live[path].mode) != (row["sha256"], row["mode"]):
                    # Request-local key only; never persisted or formatted as a version.
                    live[path] = LiveFileNode(path, -i, 0, Tier(row["tier"]), row["mode"], row["sha256"], True)
            # Collect paths that actually existed in this session's trunk history/dispatch
            # or in this session itself so cross-session unpublished private drafts are
            # never leaked as "now deleted".
            known_paths: set[str] = set(live)
            trunk_paths: set[str] = set()
            trunk_dirs: set[str] = {"/"}
            published_min_pub: dict[int, int] = {}
            for pvr in self.store.db.execute(
                "SELECT version, MIN(publication) AS min_pub FROM history GROUP BY version"
            ).fetchall():
                published_min_pub[int(pvr["version"])] = int(pvr["min_pub"])
            merge_parents: dict[int, list[int]] = {}
            try:
                for mpr in self.store.db.execute(
                    "SELECT version, parent FROM pf_merge_parents"
                ).fetchall():
                    merge_parents.setdefault(int(mpr["version"]), []).append(int(mpr["parent"]))
            except sqlite3.OperationalError:
                pass
            published_paths_at_max_pub: set[str] = set()
            for hr in self.store.db.execute(
                """
                SELECT DISTINCT h.path
                FROM history h
                JOIN versions v ON v.id = h.version
                WHERE h.publication <= ? AND v.mode != 0
                """,
                (max_pub,),
            ).fetchall():
                h_rel = str(hr["path"])
                known_paths.add(h_rel)
                published_paths_at_max_pub.add(h_rel)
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
            session_draft_paths: set[str] = set(self.pending.keys())
            for cr in self.store.db.execute(
                "SELECT DISTINCT path FROM changes WHERE session = ?",
                (self.session,),
            ).fetchall():
                c_rel = str(cr["path"])
                known_paths.add(c_rel)
                session_draft_paths.add(c_rel)
            session_conflict_paths: set[str] = set()
            try:
                for pcr in self.store.db.execute(
                    "SELECT DISTINCT path FROM pf_conflicts WHERE session = ?",
                    (self.session,),
                ).fetchall():
                    session_conflict_paths.add(str(pcr["path"]))
            except sqlite3.OperationalError:
                pass
            session_labels: dict[str, str] = {}
            for sr in self.store.db.execute("SELECT id, worker_id FROM sessions").fetchall():
                sid = str(sr["id"])
                session_labels[sid] = short_session_label(sid, sr["worker_id"])
            for er in self.store.db.execute(
                "SELECT DISTINCT path FROM events WHERE session = ?",
                (self.session,),
            ).fetchall():
                known_paths.add(str(er["path"]))

            # 2. Load completed activities (ended_ns IS NOT NULL) along with their read/write edges.
            act_cols = {
                str(c["name"]) for c in self.store.db.execute("PRAGMA table_info(activities)").fetchall()
            }
            evidence_select = "read_evidence" if "read_evidence" in act_cols else "NULL AS read_evidence"
            comp_select = "input_completeness" if "input_completeness" in act_cols else "NULL AS input_completeness"
            scope_select = "workspace_scope" if "workspace_scope" in act_cols else "NULL AS workspace_scope"
            act_rows = self.store.db.execute(
                f"""
                SELECT rowid, act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns,
                       {evidence_select}, {comp_select}, {scope_select}
                FROM activities
                WHERE ended_ns IS NOT NULL
                ORDER BY COALESCE(ended_ns, started_ns) ASC, rowid ASC
                """
            ).fetchall()

            activities: dict[str, _ActivityInfo] = {}
            for r in act_rows:
                aid = str(r["act_id"])
                raw_comp = str(r["input_completeness"]) if r["input_completeness"] is not None else None
                raw_scope = str(r["workspace_scope"]) if r["workspace_scope"] is not None else None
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
                    read_evidence=str(r["read_evidence"]) if r["read_evidence"] is not None else None,
                    input_completeness=raw_comp or str(InputCompleteness.UNOBSERVED),
                    workspace_scope=resolve_persisted_workspace_scope(raw_scope),
                    raw_input_completeness=raw_comp,
                )

            if activities:
                act_ids = list(activities.keys())
                v_cols = self.store.version_handle_cols("v")
                in_v_cols = self.store.version_handle_cols("v", prefix="input_")
                read_cols = {
                    str(r["name"])
                    for r in self.store.db.execute("PRAGMA table_info(pf_activity_reads)").fetchall()
                }
                read_ts_select = "r.first_read_ns" if "first_read_ns" in read_cols else "NULL AS first_read_ns"
                for chunk in _iter_chunks(act_ids):
                    placeholders = ",".join("?" for _ in chunk)
                    read_rows = self.store.db.execute(
                        f"""
                        SELECT r.act_id, r.path, v.id AS version_id, v.version, {v_cols}, v.tier,
                               v.sha256, v.mode, {read_ts_select}
                        FROM pf_activity_reads r
                        JOIN versions v ON v.id = r.version
                        WHERE r.act_id IN ({placeholders})
                        """,
                        chunk,
                    ).fetchall()
                    for rr in read_rows:
                        info = activities.get(str(rr["act_id"]))
                        if info is not None:
                            rpath = str(rr["path"])
                            rvid = int(rr["version_id"])
                            r_disp, r_draft = self.store.resolve_row_display_version(rr)
                            version_meta[rvid] = (
                                str(rr["sha256"]) if rr["sha256"] is not None else None,
                                int(rr["mode"]),
                            )
                            info.reads[rpath] = (
                                rvid,
                                r_disp,
                                Tier(int(rr["tier"])),
                                r_draft,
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
                group_select = "w.input_group" if "input_group" in write_cols else "NULL AS input_group"
                for chunk in _iter_chunks(act_ids):
                    placeholders = ",".join("?" for _ in chunk)
                    write_rows = self.store.db.execute(
                        f"""
                        SELECT w.act_id, w.path, v.id AS version_id, v.version, {v_cols}, v.tier,
                               v.sha256, v.mode,
                               {write_ts_select}, {exact_select}, {group_select}
                        FROM pf_activity_writes w
                        JOIN versions v ON v.id = w.version
                        WHERE w.act_id IN ({placeholders})
                        """,
                        chunk,
                    ).fetchall()
                    for wr in write_rows:
                        info = activities.get(str(wr["act_id"]))
                        if info is not None:
                            wpath = str(wr["path"])
                            wvid = int(wr["version_id"])
                            w_disp, w_draft = self.store.resolve_row_display_version(wr)
                            version_meta[wvid] = (
                                str(wr["sha256"]) if wr["sha256"] is not None else None,
                                int(wr["mode"]),
                            )
                            info.writes[wpath] = (
                                wvid,
                                w_disp,
                                Tier(int(wr["tier"])),
                                w_draft,
                            )
                            info.write_done_ns[wpath] = (
                                int(wr["write_done_ns"]) if wr["write_done_ns"] is not None else None
                            )
                            if wr["exact_causal"] is not None:
                                info.write_exact_causal[wpath] = bool(wr["exact_causal"])
                            if wr["exact_causal"]:
                                info.exact_artifact_inputs.setdefault(wpath, {})
                            raw_group = wr["input_group"]
                            if raw_group is not None:
                                info.write_has_input_group[wpath] = True
                                if raw_group:
                                    info.artifact_input_group_by_path[wpath] = str(raw_group)
                                else:
                                    info.exact_artifact_inputs.setdefault(wpath, {})
                                    info.artifact_input_group_by_path.pop(wpath, None)
                            else:
                                info.artifact_input_group_by_path.pop(wpath, None)

                group_act_ids = [aid for aid, info in activities.items() if info.artifact_input_group_by_path]
                if group_act_ids:
                    try:
                        for chunk in _iter_chunks(group_act_ids):
                            placeholders = ",".join("?" for _ in chunk)
                            grp_rows = self.store.db.execute(
                                f"""
                                SELECT g.act_id, g.input_group, g.input_path,
                                       v.id AS input_version_id, v.version AS input_version_num,
                                       {in_v_cols},
                                       v.tier AS input_tier, v.sha256 AS input_sha256,
                                       v.mode AS input_mode
                                FROM pf_artifact_input_groups g
                                JOIN versions v ON v.id = g.input_version
                                WHERE g.act_id IN ({placeholders})
                                """,
                                chunk,
                            ).fetchall()
                            for gr in grp_rows:
                                info = activities.get(str(gr["act_id"]))
                                if info is None:
                                    continue
                                ivid = int(gr["input_version_id"])
                                i_disp, i_draft = self.store.resolve_row_display_version(
                                    gr,
                                    version_col="input_version_num",
                                    trunk_col="input_trunk_version",
                                    draft_col="input_draft_seq",
                                )
                                version_meta[ivid] = (
                                    str(gr["input_sha256"]) if gr["input_sha256"] is not None else None,
                                    int(gr["input_mode"]),
                                )
                                info.artifact_input_groups.setdefault(str(gr["input_group"]), {})[
                                    str(gr["input_path"])
                                ] = (
                                    ivid,
                                    i_disp,
                                    Tier(int(gr["input_tier"])),
                                    i_draft,
                                )
                        for aid in group_act_ids:
                            info = activities[aid]
                            for wpath, gid in info.artifact_input_group_by_path.items():
                                gmap = info.artifact_input_groups.get(gid)
                                if gmap is not None:
                                    info.exact_artifact_inputs[wpath] = gmap
                    except sqlite3.OperationalError:
                        pass

                try:
                    for chunk in _iter_chunks(act_ids):
                        placeholders = ",".join("?" for _ in chunk)
                        ai_rows = self.store.db.execute(
                            f"""
                            SELECT ai.act_id, ai.artifact_path, ai.artifact_version,
                                   ai.input_path, v.id AS input_version_id,
                                   v.version AS input_version_num, {in_v_cols}, v.tier AS input_tier,
                                   v.sha256 AS input_sha256, v.mode AS input_mode
                            FROM pf_artifact_inputs ai
                            JOIN versions v ON v.id = ai.input_version
                            WHERE ai.act_id IN ({placeholders})
                            """,
                            chunk,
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
                            ivid = int(air["input_version_id"])
                            i_disp, i_draft = self.store.resolve_row_display_version(
                                air,
                                version_col="input_version_num",
                                trunk_col="input_trunk_version",
                                draft_col="input_draft_seq",
                            )
                            version_meta[ivid] = (
                                str(air["input_sha256"]) if air["input_sha256"] is not None else None,
                                int(air["input_mode"]),
                            )
                            existing = info.exact_artifact_inputs.get(apath)
                            if existing is None:
                                target_map: dict[str, tuple[int, int, Tier, bool]] = {}
                                info.exact_artifact_inputs[apath] = target_map
                            elif apath in info.artifact_input_group_by_path and existing is info.artifact_input_groups.get(
                                info.artifact_input_group_by_path[apath]
                            ):
                                target_map = dict(existing)
                                info.exact_artifact_inputs[apath] = target_map
                            else:
                                target_map = existing
                            target_map[str(air["input_path"])] = (
                                ivid,
                                i_disp,
                                Tier(int(air["input_tier"])),
                                i_draft,
                            )
                except sqlite3.OperationalError:
                    pass

                try:
                    for chunk in _iter_chunks(act_ids):
                        placeholders = ",".join("?" for _ in chunk)
                        ti_rows = self.store.db.execute(
                            f"""
                            SELECT ti.act_id, ti.test_group, ti.input_path,
                                   v.id AS input_version_id, v.version AS input_version_num,
                                   {in_v_cols},
                                   v.tier AS input_tier, v.sha256 AS input_sha256,
                                   v.mode AS input_mode
                            FROM pf_test_inputs ti
                            JOIN versions v ON v.id = ti.input_version
                            WHERE ti.act_id IN ({placeholders})
                            """,
                            chunk,
                        ).fetchall()
                        for tir in ti_rows:
                            info = activities.get(str(tir["act_id"]))
                            if info is None:
                                continue
                            ivid = int(tir["input_version_id"])
                            i_disp, i_draft = self.store.resolve_row_display_version(
                                tir,
                                version_col="input_version_num",
                                trunk_col="input_trunk_version",
                                draft_col="input_draft_seq",
                            )
                            version_meta[ivid] = (
                                str(tir["input_sha256"]) if tir["input_sha256"] is not None else None,
                                int(tir["input_mode"]),
                            )
                            info.test_inputs.setdefault(str(tir["test_group"]), {})[str(tir["input_path"])] = (
                                ivid,
                                i_disp,
                                Tier(int(tir["input_tier"])),
                                i_draft,
                            )
                except sqlite3.OperationalError:
                    pass

                try:
                    for chunk in _iter_chunks(act_ids):
                        for aid, case in self.store.iter_test_cases(chunk):
                            info = activities.get(aid)
                            if info is not None:
                                if info.test_framework is None:
                                    info.test_framework = case.framework
                                info.test_cases.append(case)
                except sqlite3.OperationalError:
                    pass

                # Resolve persisted `input_completeness` on every loaded activity (including legacy NULL rows).
                partial_obs_acts: set[str] = set()
                try:
                    obs_tbl = self.store.db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'pf_activity_read_observations'"
                    ).fetchone()
                    if obs_tbl is not None:
                        partial_kinds = tuple(str(k) for k in sorted(PARTIAL_READ_OBSERVATION_KINDS))
                        kind_ph = ",".join("?" for _ in partial_kinds)
                        for chunk in _iter_chunks(act_ids):
                            aid_ph = ",".join("?" for _ in chunk)
                            for pr in self.store.db.execute(
                                f"""
                                SELECT DISTINCT act_id
                                FROM pf_activity_read_observations
                                WHERE kind IN ({kind_ph}) AND act_id IN ({aid_ph})
                                """,
                                (*partial_kinds, *chunk),
                            ).fetchall():
                                partial_obs_acts.add(str(pr["act_id"]))
                except sqlite3.OperationalError:
                    pass
                for aid, info in activities.items():
                    has_any_reads = bool(info.reads or info.test_inputs or info.exact_artifact_inputs)
                    info.input_completeness = resolve_persisted_activity_completeness(
                        info.raw_input_completeness,
                        info.read_evidence,
                        has_reads=has_any_reads,
                        has_partial_observations=(aid in partial_obs_acts),
                    )

            # Record paths observed in this session's own activities as session-known.
            seen_exact_maps: set[int] = set()
            for act in activities.values():
                if act.session_id == self.session:
                    known_paths.update(act.reads)
                    known_paths.update(act.writes)
                    for exact_map in act.exact_artifact_inputs.values():
                        mid = id(exact_map)
                        if mid not in seen_exact_maps:
                            seen_exact_maps.add(mid)
                            known_paths.update(exact_map)
                    for test_in_map in act.test_inputs.values():
                        known_paths.update(test_in_map)

            # 3. For each live tracked derived file (explicit `[derived]`, `BUILTIN_DERIVED_INCLUDE`,
            #    native ELF/wasm binary, or published trunk Tier 2 artifact), identify the best
            #    producer activity that wrote its current `version_id` (or a content+exec-equivalent
            #    merge ancestor recorded in `pf_merge_parents`, e.g. a `--ours` conflict resolution
            #    carrying an artifact forward unchanged). When multiple activities qualify (e.g. a
            #    peer later re-ran with an unpublished private draft input and wrote byte-identical
            #    output that reused the published `version_id`), prefer producers whose visible
            #    inputs are published/in-basis and produce zero drift against this session's live
            #    workspace before breaking ties by own-session priority, exact version_id match,
            #    and recency.
            policy = self.store.resolve_policy(self.session)
            peer_unpublished_obs_acts: set[str] = set()
            peer_candidate_test_aids = [
                aid
                for aid, info in activities.items()
                if info.session_id != self.session
                and info.test_cases
                and info.workspace_scope == str(WorkspaceScope.IN_TREE)
                and info.input_completeness == str(InputCompleteness.OBSERVED)
            ]
            if peer_candidate_test_aids:
                try:
                    obs_tbl = self.store.db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'pf_activity_read_observations'"
                    ).fetchone()
                    if obs_tbl is not None:
                        for chunk in _iter_chunks(peer_candidate_test_aids):
                            aid_ph = ",".join("?" for _ in chunk)
                            for orow in self.store.db.execute(
                                f"""
                                SELECT DISTINCT act_id, path
                                FROM pf_activity_read_observations
                                WHERE act_id IN ({aid_ph})
                                """,
                                chunk,
                            ).fetchall():
                                obs_path = str(orow["path"])
                                if not policy.is_shared(obs_path) and obs_path not in published_paths_at_max_pub:
                                    peer_unpublished_obs_acts.add(str(orow["act_id"]))
                except sqlite3.OperationalError:
                    pass
            producers: dict[str, _ActivityInfo] = {}
            latest_prior_producer_by_path: dict[str, _ActivityInfo] = {}
            producer_candidates: dict[str, list[tuple[_ActivityInfo, int]]] = {}
            lineage_vids_cache: dict[str, set[int]] = {}
            ordered_acts = sorted(
                activities.values(),
                key=lambda a: (
                    1 if a.session_id == self.session else 0,
                    a.ended_ns or a.started_ns,
                    a.rowid,
                ),
            )
            for act in ordered_acts:
                for wpath, (wvid, _, _, _) in act.writes.items():
                    node = live.get(wpath)
                    if node is not None and is_tracked_derived(
                        node, policy, in_trunk=(wpath in trunk_paths), store=self.store
                    ):
                        latest_prior_producer_by_path[wpath] = act
                        lineage_vids = lineage_vids_cache.get(wpath)
                        if lineage_vids is None:
                            lineage_vids = self._same_content_merge_lineage_vids(
                                node, merge_parents, version_meta, version_previous=version_previous
                            )
                            lineage_vids_cache[wpath] = lineage_vids
                        if wvid in lineage_vids:
                            producer_candidates.setdefault(wpath, []).append((act, wvid))

            for wpath, cands in producer_candidates.items():
                if len(cands) == 1:
                    producers[wpath] = cands[0][0]
                else:
                    producers[wpath] = self._select_best_producer(
                        wpath,
                        cands,
                        live=live,
                        known_paths=known_paths,
                        version_meta=version_meta,
                        policy=policy,
                        published_min_pub=published_min_pub,
                        max_pub=max_pub,
                    )

            # 3b. Incorporate live tracked derived writes flushed inside an active in-flight
            #     compound command (same atomic read transaction).
            self._overlay_in_flight_producers_in_tx(
                session_basis=session_basis,
                live=live,
                producers=producers,
                latest_prior_producer_by_path=latest_prior_producer_by_path,
                policy=policy,
                trunk_paths=trunk_paths,
            )

            # 3c. Read-only in-memory overlay of already-exited terminal test units from the
            #     enclosing in-flight command's live `pf-trace` + `.stdio` files (never mutates SQLite).
            overlay_available = False
            if active_trace is not None:
                overlay_available = self._overlay_in_flight_tests_in_tx(
                    active_trace,
                    session_basis=session_basis,
                    session_dispatch=session_dispatch,
                    live=live,
                    activities=activities,
                    known_paths=known_paths,
                    policy=policy,
                )

            enclosing_in_flight_act_id: str | None = None
            if not overlay_available:
                eff_attempt_id = attempt_id or (
                    active_trace.act_id
                    if active_trace is not None and active_trace.session_id == self.session
                    else None
                )
                if eff_attempt_id and eff_attempt_id not in activities:
                    open_act = self.store.db.execute(
                        """
                        SELECT act_id
                        FROM activities
                        WHERE act_id = ? AND session_id = ? AND ended_ns IS NULL
                        LIMIT 1
                        """,
                        (eff_attempt_id, self.session),
                    ).fetchone()
                    if open_act is not None:
                        enclosing_in_flight_act_id = str(open_act["act_id"])

        return _GraphState(
            live=live,
            activities=activities,
            producers=producers,
            producer_candidates=producer_candidates,
            known_paths=known_paths,
            trunk_paths=trunk_paths,
            trunk_dirs=trunk_dirs,
            enclosing_in_flight_act_id=enclosing_in_flight_act_id,
            policy=policy,
            version_meta=version_meta,
            published_min_pub=published_min_pub,
            max_pub=max_pub,
            merge_parents=merge_parents,
            version_previous=version_previous,
            session_draft_paths=session_draft_paths,
            session_conflict_paths=session_conflict_paths,
            session_labels=session_labels,
            peer_unpublished_obs_acts=peer_unpublished_obs_acts,
        )

    def _load_graph_state(
        self,
        *,
        active_trace: ActiveTraceEntry | None = None,
        attempt_id: str | None = None,
    ) -> tuple[
        dict[str, LiveFileNode],
        dict[str, _ActivityInfo],
        dict[str, _ActivityInfo],
        set[str],
        set[str],
        set[str],
        str | None,
        PolicyEngine,
        dict[int, tuple[str | None, int]],
    ]:
        """Load live files, activities, derived producers, known/trunk paths, trunk dirs, enclosing note, policy & version meta."""
        ctx = self._load_graph_context(active_trace=active_trace, attempt_id=attempt_id)
        return (
            ctx.live,
            ctx.activities,
            ctx.producers,
            ctx.known_paths,
            ctx.trunk_paths,
            ctx.trunk_dirs,
            ctx.enclosing_in_flight_act_id,
            ctx.policy,
            ctx.version_meta,
        )

    def live_artifact_upstream_details(
        self,
        artifact_paths: Collection[str] | None = None,
        *,
        tier_a_only: bool = False,
    ) -> dict[str, LiveArtifactUpstreamInfo]:
        """Map live tracked derived path -> `LiveArtifactUpstreamInfo` ordered by `(scope_rank, path)`."""
        ctx = self._load_graph_context()
        live = ctx.live
        producers = ctx.producers
        trunk_paths = ctx.trunk_paths
        trunk_dirs = ctx.trunk_dirs
        policy = ctx.policy
        ambig_acts_by_path = self._visible_distinct_producer_acts_by_path(ctx)
        targets = (
            list(dict.fromkeys(p for p in artifact_paths if p in producers))
            if artifact_paths is not None
            else sorted(producers)
        )
        items: list[LiveArtifactUpstreamInfo] = []
        for art_path in targets:
            node = live.get(art_path)
            if node is None:
                continue
            in_trunk = art_path in trunk_paths
            in_trunk_dir = in_trunk or (parent_path(art_path) in trunk_dirs)
            is_explicit = policy.is_explicit_derived(art_path, mode=node.mode)
            rank = compute_scope_rank(
                art_path,
                in_trunk=in_trunk,
                in_trunk_dir=in_trunk_dir,
                is_explicit_derived=is_explicit,
            )
            if tier_a_only and rank >= 3:
                continue

            visited: set[str] = {art_path}
            upstream: set[str] = set()
            stack: list[str] = [art_path]
            while stack:
                cur = stack.pop()
                prod = producers.get(cur)
                if prod is None:
                    continue
                for in_path in _causal_reads_for_artifact(prod, cur):
                    if policy.is_shared(in_path):
                        continue
                    upstream.add(in_path)
                    if in_path not in visited and in_path in producers:
                        visited.add(in_path)
                        stack.append(in_path)
                for cand_act in ambig_acts_by_path.get(cur, ()):
                    if cand_act.act_id == prod.act_id:
                        continue
                    for in_path in _causal_reads_for_artifact(cand_act, cur):
                        if policy.is_shared(in_path):
                            continue
                        upstream.add(in_path)
                        if in_path not in visited and in_path in producers:
                            visited.add(in_path)
                            stack.append(in_path)
            if upstream:
                items.append(
                    LiveArtifactUpstreamInfo(
                        artifact_path=art_path,
                        upstream_reads=tuple(sorted(upstream)),
                        scope_rank=rank,
                        in_trunk=in_trunk,
                        in_trunk_dir=in_trunk_dir,
                        is_explicit_derived=is_explicit,
                    )
                )
        items.sort(key=lambda item: (item.scope_rank, item.artifact_path))
        return {item.artifact_path: item for item in items}

    def live_artifact_upstream_reads(
        self,
        artifact_paths: Collection[str] | None = None,
        *,
        tier_a_only: bool = False,
    ) -> dict[str, tuple[str, ...]]:
        """Map live tracked derived path -> sorted causal upstream read paths (direct + transitive)."""
        details = self.live_artifact_upstream_details(artifact_paths, tier_a_only=tier_a_only)
        return {path: info.upstream_reads for path, info in details.items()}

    def _version_meta_for_id(
        self,
        vid: int,
        version_meta: dict[int, tuple[str | None, int]],
    ) -> tuple[str | None, int]:
        cached = version_meta.get(vid)
        if cached is not None:
            return cached
        row = self.store.db.execute(
            "SELECT sha256, mode FROM versions WHERE id = ?",
            (int(vid),),
        ).fetchone()
        if row is None:
            meta: tuple[str | None, int] = (None, 0)
        else:
            meta = (str(row["sha256"]) if row["sha256"] is not None else None, int(row["mode"]))
        version_meta[vid] = meta
        return meta

    def _is_content_and_exec_equivalent(
        self,
        live_node: LiveFileNode,
        target_vid: int,
        version_meta: dict[int, tuple[str | None, int]],
    ) -> bool:
        if live_node.version_id == target_vid:
            return True
        target_sha, target_mode = self._version_meta_for_id(target_vid, version_meta)
        return (
            bool(live_node.sha256)
            and bool(target_sha)
            and live_node.sha256 == target_sha
            and stat.S_IFMT(live_node.mode) == stat.S_IFMT(target_mode)
            and (live_node.mode & 0o111) == (target_mode & 0o111)
        )

    def _version_previous_for_id(
        self,
        vid: int,
        version_previous: dict[int, int | None],
    ) -> int | None:
        if vid in version_previous:
            return version_previous[vid]
        row = self.store.db.execute(
            "SELECT previous FROM versions WHERE id = ?",
            (int(vid),),
        ).fetchone()
        prev_id = int(row["previous"]) if (row is not None and row["previous"] is not None) else None
        version_previous[vid] = prev_id
        return prev_id

    def _producer_input_visibility_level(
        self,
        act: _ActivityInfo,
        artifact_path: str,
        *,
        live: Mapping[str, LiveFileNode],
        known_paths: set[str],
        version_meta: dict[int, tuple[str | None, int]],
        policy: PolicyEngine,
        published_min_pub: Mapping[int, int],
        max_pub: int,
    ) -> int:
        """Rank how visible a candidate producer's causal inputs are to `self.session`.

        Returns:
          2: own-session activity, or foreign activity whose causal inputs were all
             published at or before `max_pub`.
          1: foreign activity whose causal inputs are all published to trunk,
             but at least one was first published strictly after `max_pub`.
          0: foreign activity referencing at least one unpublished private draft version.
        """
        if act.session_id == self.session:
            return 2
        exact_inputs = act.exact_artifact_inputs.get(artifact_path)
        input_items = exact_inputs.items() if exact_inputs is not None else act.reads.items()
        max_read_ns = act.write_done_ns.get(artifact_path)
        level = 2
        for in_path, (read_vid, _, _, _) in input_items:
            if in_path == artifact_path or policy.is_shared(in_path):
                continue
            if exact_inputs is None and max_read_ns is not None:
                read_ns = act.read_first_ns.get(in_path)
                if read_ns is not None and read_ns > max_read_ns:
                    continue
            live_node = live.get(in_path)
            written = act.writes.get(in_path)
            if (
                written is not None
                and live_node is not None
                and self._is_content_and_exec_equivalent(live_node, written[0], version_meta)
            ):
                in_write_ns = act.write_done_ns.get(in_path)
                if max_read_ns is None or in_write_ns is None or in_write_ns <= max_read_ns:
                    continue
            min_pub = published_min_pub.get(read_vid)
            if min_pub is None:
                return 0
            if min_pub > max_pub:
                level = min(level, 1)
        return level

    def _same_content_merge_lineage_vids(
        self,
        node: LiveFileNode,
        merge_parents: Mapping[int, Sequence[int]],
        version_meta: dict[int, tuple[str | None, int]],
        *,
        version_previous: dict[int, int | None] | None = None,
    ) -> set[int]:
        """Return `{node.version_id}` plus consecutive content+exec-equivalent merge/previous ancestors.

        Stops immediately at any deletion tombstone (`mode == 0`) or different-content/exec version so
        deleted-then-recreated or modified-then-rebuilt artifacts never inherit retired producers.
        """
        lineage: set[int] = {node.version_id}
        stack: list[int] = [node.version_id]
        prev_cache = version_previous if version_previous is not None else {}
        while stack:
            cur = stack.pop()
            next_vids: list[int] = list(merge_parents.get(cur, ()))
            if cur > 0:
                p_prev = self._version_previous_for_id(cur, prev_cache)
                if p_prev is not None:
                    next_vids.append(p_prev)
            for pvid in next_vids:
                if pvid in lineage:
                    continue
                if self._is_content_and_exec_equivalent(node, pvid, version_meta):
                    lineage.add(pvid)
                    stack.append(pvid)
        return lineage

    def _visible_candidate_input_paths(
        self,
        act: _ActivityInfo,
        artifact_path: str,
        *,
        policy: PolicyEngine,
    ) -> tuple[str, ...]:
        """Return sorted non-shared causal input paths of `act` for `artifact_path`."""
        return tuple(
            in_path
            for in_path in _causal_reads_for_artifact(act, artifact_path)
            if not policy.is_shared(in_path)
        )

    def _dedupe_visible_producer_candidates(
        self,
        artifact_path: str,
        raw_candidates: Sequence[tuple[_ActivityInfo, int]],
        *,
        primary_act: _ActivityInfo | None,
        live: dict[str, LiveFileNode],
        known_paths: set[str],
        version_meta: dict[int, tuple[str | None, int]],
        policy: PolicyEngine,
        published_min_pub: Mapping[int, int],
        max_pub: int,
    ) -> list[_ActivityInfo]:
        """Filter to visible candidates and keep one representative per distinct causal input path set.

        Two activities with identical causal input path sets (e.g. a deterministic rebuild after
        editing the same source file) collapse to their best representative rather than raising
        false ambiguity. Activities with distinct causal input path sets (e.g. `src/a.c` vs
        `src/b.c` producing byte-identical output) are ALL retained.
        """
        visible: list[tuple[_ActivityInfo, int, frozenset[str]]] = []
        seen_act_ids: set[str] = set()
        for act, wvid in raw_candidates:
            if act.act_id in seen_act_ids:
                continue
            vis = self._producer_input_visibility_level(
                act,
                artifact_path,
                live=live,
                known_paths=known_paths,
                version_meta=version_meta,
                policy=policy,
                published_min_pub=published_min_pub,
                max_pub=max_pub,
            )
            if act.session_id != self.session and vis < 2:
                continue
            seen_act_ids.add(act.act_id)
            in_set = frozenset(self._visible_candidate_input_paths(act, artifact_path, policy=policy))
            visible.append((act, wvid, in_set))

        if primary_act is not None and primary_act.act_id not in seen_act_ids:
            p_vis = self._producer_input_visibility_level(
                primary_act,
                artifact_path,
                live=live,
                known_paths=known_paths,
                version_meta=version_meta,
                policy=policy,
                published_min_pub=published_min_pub,
                max_pub=max_pub,
            )
            if primary_act.session_id == self.session or p_vis >= 2:
                w_entry = primary_act.writes.get(artifact_path)
                p_wvid = w_entry[0] if w_entry is not None else -1
                in_set = frozenset(
                    self._visible_candidate_input_paths(primary_act, artifact_path, policy=policy)
                )
                visible.append((primary_act, p_wvid, in_set))

        if len(visible) <= 1:
            return [item[0] for item in visible]

        by_input_set: dict[frozenset[str], list[tuple[_ActivityInfo, int]]] = {}
        for act, wvid, in_set in visible:
            by_input_set.setdefault(in_set, []).append((act, wvid))

        primary_id = primary_act.act_id if primary_act is not None else None
        reps: list[_ActivityInfo] = []
        for group_cands in by_input_set.values():
            if primary_id is not None and any(a.act_id == primary_id for a, _ in group_cands):
                assert primary_act is not None
                reps.append(primary_act)
            elif len(group_cands) == 1:
                reps.append(group_cands[0][0])
            elif artifact_path in live:
                reps.append(
                    self._select_best_producer(
                        artifact_path,
                        group_cands,
                        live=live,
                        known_paths=known_paths,
                        version_meta=version_meta,
                        policy=policy,
                        published_min_pub=published_min_pub,
                        max_pub=max_pub,
                    )
                )
            else:
                reps.append(
                    max(
                        group_cands,
                        key=lambda item: (
                            1 if item[0].session_id == self.session else 0,
                            item[0].ended_ns or item[0].started_ns,
                            item[0].rowid,
                        ),
                    )[0]
                )

        reps.sort(
            key=lambda a: (
                0 if (primary_id is not None and a.act_id == primary_id) else 1,
                -(a.ended_ns or a.started_ns),
                -a.rowid,
                a.act_id,
            )
        )
        return reps

    def _visible_distinct_producer_acts_by_path(
        self,
        ctx: _GraphState,
    ) -> dict[str, list[_ActivityInfo]]:
        """Map live artifact path -> distinct-input-set visible producer activities (only when >= 2)."""
        result: dict[str, list[_ActivityInfo]] = {}
        for art_path, raw_cands in ctx.producer_candidates.items():
            if len(raw_cands) < 2 or art_path not in ctx.live:
                continue
            reps = self._dedupe_visible_producer_candidates(
                art_path,
                raw_cands,
                primary_act=ctx.producers.get(art_path),
                live=ctx.live,
                known_paths=ctx.known_paths,
                version_meta=ctx.version_meta,
                policy=ctx.policy,
                published_min_pub=ctx.published_min_pub,
                max_pub=ctx.max_pub,
            )
            if len(reps) >= 2:
                result[art_path] = reps
        return result

    def _build_producer_candidate_record(
        self,
        art_path: str,
        act: _ActivityInfo,
        *,
        is_primary: bool,
        live: dict[str, LiveFileNode],
        stale_artifacts: Mapping[str, StaleArtifactDetail],
        known_paths: set[str],
        policy: PolicyEngine,
        version_meta: dict[int, tuple[str | None, int]],
    ) -> ProducerCandidate:
        input_paths = self._visible_candidate_input_paths(act, art_path, policy=policy)
        direct = _dedupe_drifts(
            self._direct_drifts_for_activity(
                act,
                live,
                exclude_self_path=art_path,
                known_paths=known_paths,
                max_read_ns=act.write_done_ns.get(art_path),
                version_meta=version_meta,
                policy=policy,
            )
        )
        via: list[str] = []
        roots: list[InputDrift] = list(direct)
        for in_path in input_paths:
            upstream_stale = stale_artifacts.get(in_path)
            if upstream_stale is not None:
                via.append(in_path)
                roots.extend(upstream_stale.root_drifts)
        return ProducerCandidate(
            act_id=act.act_id,
            session_id=act.session_id,
            cmd=act.cmd,
            exit_code=act.exit_code,
            input_paths=input_paths,
            input_completeness=act.input_completeness,
            is_primary=is_primary,
            direct_drifts=direct,
            transitive_via=tuple(sorted(set(via))),
            root_drifts=_dedupe_drifts(roots),
        )

    def _compute_ambiguous_artifacts(
        self,
        ctx: _GraphState,
        stale_artifacts_map: Mapping[str, StaleArtifactDetail],
        distinct_acts_by_path: Mapping[str, Sequence[_ActivityInfo]] | None = None,
    ) -> dict[str, AmbiguousArtifactDetail]:
        """Build `AmbiguousArtifactDetail` for live tracked artifacts with >= 2 distinct-input producers."""
        ambig_acts = (
            distinct_acts_by_path
            if distinct_acts_by_path is not None
            else self._visible_distinct_producer_acts_by_path(ctx)
        )
        out: dict[str, AmbiguousArtifactDetail] = {}
        for art_path, reps in sorted(ambig_acts.items()):
            node = ctx.live.get(art_path)
            if node is None or len(reps) < 2:
                continue
            primary_act = ctx.producers.get(art_path)
            primary_id = primary_act.act_id if primary_act is not None else reps[0].act_id
            cand_records = tuple(
                self._build_producer_candidate_record(
                    art_path,
                    act,
                    is_primary=(act.act_id == primary_id),
                    live=ctx.live,
                    stale_artifacts=stale_artifacts_map,
                    known_paths=ctx.known_paths,
                    policy=ctx.policy,
                    version_meta=ctx.version_meta,
                )
                for act in reps
            )
            in_trunk = art_path in ctx.trunk_paths
            in_trunk_dir = in_trunk or (parent_path(art_path) in ctx.trunk_dirs)
            is_explicit = ctx.policy.is_explicit_derived(art_path, mode=node.mode)
            out[art_path] = AmbiguousArtifactDetail(
                artifact_path=art_path,
                artifact_version_id=node.version_id,
                artifact_version=node.version,
                artifact_tier=node.tier,
                primary_act_id=primary_id,
                candidates=cand_records,
                in_trunk=in_trunk,
                in_trunk_dir=in_trunk_dir,
                is_explicit_derived=is_explicit,
                is_draft=node.is_draft,
            )
        return out

    def _compute_artifact_unknown_coverage(
        self,
        ctx: _GraphState,
    ) -> list[UnknownCoverageRecord]:
        """Surface live artifacts whose producer recorded explicitly partial/incomplete causal inputs."""
        gaps: list[UnknownCoverageRecord] = []
        for art_path, prod in sorted(ctx.producers.items()):
            if art_path not in ctx.live:
                continue
            explicit_incomplete = (
                prod.write_exact_causal.get(art_path) is False
                and prod.write_has_input_group.get(art_path, False)
            )
            if prod.input_completeness == str(InputCompleteness.PARTIAL) or explicit_incomplete:
                reason = (
                    "unseparated_compound"
                    if (
                        is_unseparated_compound_command(prod.cmd)
                        and not prod.write_has_input_group.get(art_path, False)
                        and prod.write_exact_causal.get(art_path) is not True
                    )
                    else "partial_inputs"
                )
                gaps.append(
                    UnknownCoverageRecord(
                        act_id=prod.act_id,
                        target_kind="artifact",
                        target_id=art_path,
                        reason=reason,
                        input_completeness=(
                            str(InputCompleteness.PARTIAL)
                            if explicit_incomplete
                            else prod.input_completeness
                        ),
                        file_path=art_path,
                        workspace_scope=prod.workspace_scope,
                    )
                )
        return gaps

    def _producer_candidates_for_version_in_ctx(
        self,
        ctx: _GraphState,
        norm: str,
        version_id: int,
        *,
        stale_artifacts_map: Mapping[str, StaleArtifactDetail] | None = None,
    ) -> tuple[tuple[ProducerCandidate, ...], bool, bool]:
        """Return `(visible_candidates, is_ambiguous, is_live_target)` using an already-loaded graph."""
        with self.store.read_transaction():
            v_cols = self.store.version_handle_cols("v")
            v_row = self.store.db.execute(
                f"SELECT v.id, v.version, {v_cols}, v.tier, v.mode, v.sha256 FROM versions v WHERE v.id = ?",
                (int(version_id),),
            ).fetchone()
            if v_row is None or not _is_file_mode(int(v_row["mode"])):
                return (), False, False
            disp_ver, is_draft = self.store.resolve_row_display_version(v_row)
            target_node = LiveFileNode(
                path=norm,
                version_id=int(v_row["id"]),
                version=disp_ver,
                tier=Tier(int(v_row["tier"])),
                mode=int(v_row["mode"]),
                sha256=v_row["sha256"],
                is_draft=is_draft,
            )
            lineage_vids = self._same_content_merge_lineage_vids(
                target_node,
                ctx.merge_parents,
                ctx.version_meta,
                version_previous=ctx.version_previous,
            )

        live_node = ctx.live.get(norm)
        is_live_target = live_node is not None and live_node.version_id == target_node.version_id

        raw_cands: list[tuple[_ActivityInfo, int]] = []
        for act in sorted(
            ctx.activities.values(),
            key=lambda a: (
                1 if a.session_id == self.session else 0,
                a.ended_ns or a.started_ns,
                a.rowid,
            ),
        ):
            w_entry = act.writes.get(norm)
            if w_entry is not None and w_entry[0] in lineage_vids:
                raw_cands.append((act, w_entry[0]))
        if not raw_cands:
            return (), False, is_live_target

        primary_act = ctx.producers.get(norm) if is_live_target else None
        reps = self._dedupe_visible_producer_candidates(
            norm,
            raw_cands,
            primary_act=primary_act,
            live=ctx.live,
            known_paths=ctx.known_paths,
            version_meta=ctx.version_meta,
            policy=ctx.policy,
            published_min_pub=ctx.published_min_pub,
            max_pub=ctx.max_pub,
        )
        if not reps:
            return (), False, is_live_target
        if stale_artifacts_map is None:
            eff_stale_map = (
                self._compute_stale_artifacts(
                    ctx.live,
                    ctx.producers,
                    known_paths=ctx.known_paths,
                    trunk_paths=ctx.trunk_paths,
                    trunk_dirs=ctx.trunk_dirs,
                    policy=ctx.policy,
                    version_meta=ctx.version_meta,
                )
                if is_live_target
                else {}
            )
        else:
            eff_stale_map = stale_artifacts_map if is_live_target else {}
        primary_id = primary_act.act_id if primary_act is not None else reps[0].act_id
        candidates = tuple(
            self._build_producer_candidate_record(
                norm,
                act,
                is_primary=(act.act_id == primary_id),
                live=ctx.live,
                stale_artifacts=eff_stale_map,
                known_paths=ctx.known_paths,
                policy=ctx.policy,
                version_meta=ctx.version_meta,
            )
            for act in reps
        )
        return candidates, len(candidates) >= 2, is_live_target

    def producer_candidates_for_version(
        self,
        path: str,
        version_id: int,
    ) -> tuple[tuple[ProducerCandidate, ...], bool]:
        """Return `(visible_candidates, is_ambiguous)` for `(path, version_id)` (used by `pf show`)."""
        norm = _safe_relpath(path)
        if not norm:
            return (), False
        with self.store.read_transaction():
            has_write = self.store.db.execute(
                "SELECT 1 FROM pf_activity_writes WHERE path = ? LIMIT 1",
                (norm,),
            ).fetchone()
            if has_write is None:
                return (), False
        ctx = self._load_graph_context()
        candidates, is_ambig, _ = self._producer_candidates_for_version_in_ctx(ctx, norm, version_id)
        return candidates, is_ambig

    def _select_best_producer(
        self,
        artifact_path: str,
        candidates: Sequence[tuple[_ActivityInfo, int]],
        *,
        live: dict[str, LiveFileNode],
        known_paths: set[str],
        version_meta: dict[int, tuple[str | None, int]],
        policy: PolicyEngine,
        published_min_pub: Mapping[int, int],
        max_pub: int,
    ) -> _ActivityInfo:
        """Disambiguate multiple activities matching the live artifact's version lineage."""
        live_vid = live[artifact_path].version_id

        def _score(item: tuple[_ActivityInfo, int]) -> tuple[int, int, int, int, int, int]:
            act, wvid = item
            vis = self._producer_input_visibility_level(
                act,
                artifact_path,
                live=live,
                known_paths=known_paths,
                version_meta=version_meta,
                policy=policy,
                published_min_pub=published_min_pub,
                max_pub=max_pub,
            )
            drifts = self._direct_drifts_for_activity(
                act,
                live,
                exclude_self_path=artifact_path,
                known_paths=known_paths,
                max_read_ns=act.write_done_ns.get(artifact_path),
                version_meta=version_meta,
                policy=policy,
            )
            is_zero_drift = 1 if not drifts else 0
            is_own = 1 if act.session_id == self.session else 0
            is_exact_vid = 1 if wvid == live_vid else 0
            return (vis, is_zero_drift, is_own, is_exact_vid, act.ended_ns or act.started_ns, act.rowid)

        return max(candidates, key=_score)[0]

    def _direct_drifts_for_activity(
        self,
        act: _ActivityInfo,
        live: dict[str, LiveFileNode],
        *,
        exclude_self_path: str | None = None,
        known_paths: set[str] | None = None,
        max_read_ns: int | None = None,
        input_override: Mapping[str, tuple[int, int, Tier, bool]] | None = None,
        version_meta: dict[int, tuple[str | None, int]] | None = None,
        policy: PolicyEngine | None = None,
    ) -> list[InputDrift]:
        drifts: list[InputDrift] = []
        eff_version_meta = version_meta if version_meta is not None else {}
        if input_override is not None:
            exact_inputs: Mapping[str, tuple[int, int, Tier, bool]] | None = input_override
        elif exclude_self_path is not None:
            exact_inputs = act.exact_artifact_inputs.get(exclude_self_path)
        else:
            exact_inputs = None
        input_items = sorted(exact_inputs.items()) if exact_inputs is not None else sorted(act.reads.items())
        for in_path, (read_vid, read_vnum, _, read_is_draft) in input_items:
            if exclude_self_path is not None and in_path == exclude_self_path:
                continue
            if policy is not None and policy.is_shared(in_path):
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
            if (
                written is not None
                and live_node is not None
                and self._is_content_and_exec_equivalent(live_node, written[0], eff_version_meta)
            ):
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
                        is_draft=False,
                        built_from_is_draft=read_is_draft,
                    )
                )
            elif not self._is_content_and_exec_equivalent(live_node, read_vid, eff_version_meta):
                drifts.append(
                    InputDrift(
                        input_path=in_path,
                        built_from_version_id=read_vid,
                        built_from_version=read_vnum,
                        current_version_id=live_node.version_id,
                        current_version=live_node.version,
                        deleted=False,
                        is_draft=live_node.is_draft,
                        built_from_is_draft=read_is_draft,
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
        policy: PolicyEngine | None = None,
        version_meta: dict[int, tuple[str | None, int]] | None = None,
    ) -> dict[str, StaleArtifactDetail]:
        trunk_path_set = trunk_paths or set()
        trunk_dir_set = trunk_dirs if trunk_dirs is not None else {"/"}
        eff_policy = policy if policy is not None else self.store.resolve_policy(self.session)
        eff_version_meta = version_meta if version_meta is not None else {}

        def _scope_flags(path: str, mode: int) -> tuple[bool, bool, bool]:
            in_trunk = path in trunk_path_set
            in_trunk_dir = in_trunk or (parent_path(path) in trunk_dir_set)
            is_explicit = eff_policy.is_explicit_derived(path, mode=mode)
            return in_trunk, in_trunk_dir, is_explicit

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
                version_meta=eff_version_meta,
                policy=eff_policy,
            )
            if direct:
                deduped = _dedupe_drifts(direct)
                in_trunk, in_trunk_dir, is_explicit = _scope_flags(art_path, node.mode)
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
                    is_explicit_derived=is_explicit,
                    is_draft=node.is_draft,
                    producer_read_evidence=_producer_read_evidence(prod_act),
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
                    in_trunk, in_trunk_dir, is_explicit = _scope_flags(art_path, node.mode)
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
                        is_explicit_derived=is_explicit,
                        is_draft=node.is_draft,
                        producer_read_evidence=_producer_read_evidence(prod_act),
                    )
                    changed = True

        return stale_artifacts

    @staticmethod
    def _is_live_test_case(case: TestCaseOutcome, live: Mapping[str, LiveFileNode]) -> bool:
        """Return False when a test case's known workspace file no longer exists in `live`."""
        if not case.file_path:
            return True
        norm = _safe_relpath(case.file_path)
        if norm is None:
            return True
        return norm in live

    @staticmethod
    def _effective_case_scope(case: TestCaseOutcome) -> str:
        """Return canonical scope (`case | file | suite`), preserving legacy file-level rows."""
        if case.scope in ("file", "suite", "build"):
            return case.scope
        if case.file_path and case.nodeid == case.file_path and "::" not in case.nodeid:
            return "file"
        return "case"

    @classmethod
    def _case_fp(cls, case: TestCaseOutcome) -> str | None:
        if case.file_path:
            return _safe_relpath(case.file_path) or case.file_path
        if case.definition_resolution == str(DefinitionResolution.UNKNOWN):
            return None
        if cls._effective_case_scope(case) != "suite" and "::" in case.nodeid and case.suite_key is None:
            head = case.nodeid.split("::", 1)[0]
            if head.endswith(
                (".py", ".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs", ".rs", ".go")
            ):
                return _safe_relpath(head) or head
        return None

    @staticmethod
    def _parse_dir_suite_key(suite_key: str) -> tuple[str, str, str] | None:
        """Parse `<prefix>:<dir>[|p=<pat>]` into `(prefix, norm_dir, pattern)` for directory-scoped suites."""
        if ":" not in suite_key:
            return None
        prefix, rest = suite_key.split(":", 1)
        if prefix not in ("discover", "pytest", "jest", "vitest"):
            return None
        if "," in rest:
            return None
        if "|p=" in rest:
            raw_dir, pat = rest.split("|p=", 1)
        else:
            raw_dir, pat = rest, ""
        norm_dir = "." if raw_dir in ("", ".", "/") else raw_dir.strip("/")
        return prefix, norm_dir, pat

    @classmethod
    def _suite_key_is_superset(cls, new_key: str | None, old_key: str | None) -> tuple[bool, str | None]:
        """Return `(True, old_dir)` iff `new_key` is a deterministic strict parent/superset of `old_key`."""
        if not new_key or not old_key or new_key == old_key:
            return False, None
        new_parsed = cls._parse_dir_suite_key(new_key)
        old_parsed = cls._parse_dir_suite_key(old_key)
        if new_parsed is None or old_parsed is None:
            return False, None
        new_prefix, new_dir, new_pat = new_parsed
        old_prefix, old_dir, old_pat = old_parsed
        if new_prefix != old_prefix or new_pat != old_pat:
            return False, None
        if new_dir == ".":
            return True, old_dir
        if old_dir != "." and old_dir.startswith(new_dir + "/"):
            return True, old_dir
        return False, None

    def _file_incarnation_roots(
        self,
        vid: int,
        ctx: _GraphState,
        roots_cache: dict[int, frozenset[int]],
    ) -> frozenset[int]:
        """Return non-tombstone root version IDs of `vid`'s live file incarnation.

        Walks `versions.previous` and `pf_merge_parents`, stopping at any deletion tombstone
        (`mode == 0`). Two versions belong to the same live incarnation iff their root sets
        intersect; unlink/discard-of-new-file followed by recreate yields disjoint root sets.
        """
        cached = roots_cache.get(vid)
        if cached is not None:
            return cached
        visited: set[int] = set()
        roots: set[int] = set()
        stack: list[int] = [vid]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            _, cur_mode = self._version_meta_for_id(cur, ctx.version_meta)
            if cur_mode == 0:
                continue
            parents: list[int] = []
            prev_id = self._version_previous_for_id(cur, ctx.version_previous)
            if prev_id is not None:
                parents.append(prev_id)
            for mp in ctx.merge_parents.get(cur, ()):
                if mp not in parents:
                    parents.append(mp)
            live_parents: list[int] = []
            for pvid in parents:
                _, p_mode = self._version_meta_for_id(pvid, ctx.version_meta)
                if p_mode != 0:
                    live_parents.append(pvid)
            if not live_parents:
                roots.add(cur)
            else:
                for pvid in live_parents:
                    if pvid not in visited:
                        stack.append(pvid)
        result = frozenset(roots)
        roots_cache[vid] = result
        return result

    def _is_case_live_and_same_incarnation(
        self,
        act: _ActivityInfo,
        case: TestCaseOutcome,
        case_inputs: Mapping[str, tuple[int, int, Tier, bool]],
        ctx: _GraphState,
        roots_cache: dict[int, frozenset[int]],
    ) -> bool:
        """Return True iff `case`'s proven `file_path` is live AND in the same incarnation."""
        if not case.file_path:
            return True
        fp = _safe_relpath(case.file_path)
        if fp is None:
            return True
        live_node = ctx.live.get(fp)
        if live_node is None:
            return False
        fp_entry = case_inputs.get(fp)
        if fp_entry is None:
            fp_entry = act.writes.get(fp)
        case_fp_vid = fp_entry[0] if fp_entry is not None else None
        if case_fp_vid is not None and case_fp_vid > 0:
            if live_node.version_id > 0:
                if live_node.version_id == case_fp_vid:
                    return True
                live_roots = self._file_incarnation_roots(live_node.version_id, ctx, roots_cache)
                case_roots = self._file_incarnation_roots(case_fp_vid, ctx, roots_cache)
                return bool(live_roots & case_roots)
            node_row = self.store.db.execute(
                """
                SELECT n.version, v.mode
                FROM nodes n
                JOIN versions v ON v.id = n.version
                WHERE n.session = ? AND n.path = ?
                """,
                (self.session, fp),
            ).fetchone()
            if node_row is None or int(node_row["mode"]) == 0:
                return False
            comm_vid = int(node_row["version"])
            if comm_vid == case_fp_vid:
                return True
            live_roots = self._file_incarnation_roots(comm_vid, ctx, roots_cache)
            case_roots = self._file_incarnation_roots(case_fp_vid, ctx, roots_cache)
            return bool(live_roots & case_roots)
        act_ts = act.ended_ns if act.ended_ns is not None else act.started_ns
        del_ev = self.store.db.execute(
            """
            SELECT 1 FROM events
            WHERE session = ? AND path = ? AND op = 'unlink' AND ts_ns > ?
            LIMIT 1
            """,
            (self.session, fp, act_ts),
        ).fetchone()
        return del_ev is None

    @staticmethod
    def _make_evidence_ref(
        act: _ActivityInfo,
        case: TestCaseOutcome,
        *,
        resolved_comp: str | None = None,
    ) -> TestEvidenceRef:
        eff_scope = case.workspace_scope or act.workspace_scope
        eff_comp = resolved_comp if resolved_comp is not None else (case.input_completeness or act.input_completeness)
        eff_def = (
            case.definition_resolution
            if case.definition_resolution is not None
            else (str(DefinitionResolution.UNKNOWN) if case.file_path is None else None)
        )
        return TestEvidenceRef(
            act_id=act.act_id,
            status=case.status,
            workspace_scope=eff_scope,
            input_completeness=eff_comp,
            definition_resolution=eff_def,
            file_path=case.file_path,
            message_head=case.message_head,
            session_id=act.session_id,
        )

    @staticmethod
    def _has_proven_test_inputs(
        inputs: Mapping[str, tuple[int, int, Tier, bool]],
        is_unknown: bool,
        comp: str,
    ) -> bool:
        return bool(inputs) and (not is_unknown) and comp != str(InputCompleteness.UNOBSERVED)

    def _case_has_effective_drift(
        self,
        act: _ActivityInfo,
        case: TestCaseOutcome,
        active_inputs: Mapping[str, tuple[int, int, Tier, bool]],
        ctx: _GraphState,
        stale_artifacts: dict[str, StaleArtifactDetail],
    ) -> bool:
        direct, via, _ = self._activity_staleness_detail(
            act,
            ctx.live,
            stale_artifacts,
            known_paths=ctx.known_paths,
            test_group=case.test_group,
            test_ended_ns=case.test_ended_ns,
            resolved_inputs=active_inputs,
            version_meta=ctx.version_meta,
            policy=ctx.policy,
        )
        norm_case_fp = _safe_relpath(case.file_path) if case.file_path else None
        filtered_direct = tuple(
            d
            for d in direct
            if self._keep_test_input_drift(
                d,
                case_file_path=norm_case_fp,
                active_inputs=active_inputs,
                live=ctx.live,
                trunk_paths=ctx.trunk_paths,
                trunk_dirs=ctx.trunk_dirs,
                policy=ctx.policy,
            )
        )
        if not filtered_direct and not via:
            return False
        drift_paths = (
            {d.input_path for d in filtered_direct}
            if filtered_direct
            else {
                d.input_path
                for p in via
                if p in stale_artifacts
                for d in stale_artifacts[p].root_drifts
            }
        )
        if drift_paths and not self._case_matches_paths(act, case, drift_paths):
            return False
        siblings = self._sibling_case_files(act, case)
        if siblings:
            case_direct = tuple(d for d in filtered_direct if d.input_path not in siblings)
            case_via = tuple(p for p in via if p not in siblings)
            return bool(case_direct or case_via)
        return True

    def _is_peer_case_shareable(
        self,
        act: _ActivityInfo,
        case: TestCaseOutcome,
        peer_inputs: Mapping[str, tuple[int, int, Tier, bool]],
        peer_is_unknown: bool,
        peer_comp: str,
        ctx: _GraphState,
        stale_artifacts: dict[str, StaleArtifactDetail],
        roots_cache: dict[int, frozenset[int]],
    ) -> bool:
        """Enforce the 5-condition peer re-verification sharing gate and zero-leakage boundary.

        A peer's passing test case `R_peer` may update `self.session`'s conclusion ONLY when:
          1. All non-shared causal inputs (and all reads/writes/observations of `act`) are
             published trunk versions at `publication <= ctx.max_pub` (zero unpublished drafts).
          2. Target identity and scope are verifiable (no unknown-definition case-level runs;
             suite-level runs require `suite_key` and `file_complete=True`).
          3. Every non-shared input in `peer_inputs` exists in `ctx.live`, has NO local draft or
             conflict in `self.session`, is content+exec equivalent to `R_peer`'s read version,
             and is not itself a stale artifact in `self.session`.
          4. Evidence is complete and trustworthy (`ended_ns is not None`, `in_tree`, `observed`,
             `status == PASS`, non-empty non-shared inputs, same live incarnation).
          5. Zero private leakage: unpublished peer paths, directories, or bytes never enter.
        """
        if act.session_id == self.session:
            return False
        # Condition 4: complete, in-tree, observed, passing activity.
        if act.ended_ns is None or case.status != TestCaseStatus.PASS:
            return False
        if act.act_id in ctx.peer_unpublished_obs_acts:
            return False
        eff_scope = case.workspace_scope or act.workspace_scope
        if eff_scope != str(WorkspaceScope.IN_TREE) or act.workspace_scope != str(WorkspaceScope.IN_TREE):
            return False
        if peer_is_unknown or peer_comp != str(InputCompleteness.OBSERVED):
            return False
        if act.input_completeness != str(InputCompleteness.OBSERVED):
            return False

        # Condition 2 (definition & scope certifiability: unknown never turns into pass).
        scope = self._effective_case_scope(case)
        fp = self._case_fp(case)
        if case.verification and case.verification.execution == "cached":
            return False
        if scope == "build":
            if not case.verification or not case.verification.conditions:
                return False
        elif scope == "suite":
            if not case.suite_key or not case.file_complete:
                return False
        else:
            if fp is None or case.file_path is None:
                return False
            if case.definition_resolution == str(DefinitionResolution.UNKNOWN):
                return False
            fp_live = ctx.live.get(fp)
            if (
                fp_live is None
                or fp_live.is_draft
                or fp in ctx.session_draft_paths
                or fp in ctx.session_conflict_paths
            ):
                return False
            if fp not in ctx.trunk_paths and fp not in peer_inputs:
                return False

        non_shared_inputs = [
            (in_path, entry)
            for in_path, entry in peer_inputs.items()
            if not ctx.policy.is_shared(in_path)
        ]
        if not non_shared_inputs:
            return False

        # Condition 1: every non-shared read, write, and case input of `act` is published <= max_pub.
        for _in_path, (read_vid, _, _, _) in non_shared_inputs:
            min_pub = ctx.published_min_pub.get(read_vid)
            if read_vid <= 0 or min_pub is None or min_pub > ctx.max_pub:
                return False
        for r_path, (r_vid, _, _, _) in act.reads.items():
            if ctx.policy.is_shared(r_path):
                continue
            min_pub = ctx.published_min_pub.get(r_vid)
            if r_vid <= 0 or min_pub is None or min_pub > ctx.max_pub:
                return False
        for w_path, (w_vid, _, _, _) in act.writes.items():
            if ctx.policy.is_shared(w_path):
                continue
            min_pub = ctx.published_min_pub.get(w_vid)
            if w_vid <= 0 or min_pub is None or min_pub > ctx.max_pub:
                return False

        # Condition 3: 100% live content+exec equivalence in `self.session` with zero local drafts/conflicts.
        for in_path, (read_vid, _, _, _) in non_shared_inputs:
            live_node = ctx.live.get(in_path)
            if live_node is None:
                return False
            if (
                live_node.is_draft
                or in_path in ctx.session_draft_paths
                or in_path in ctx.session_conflict_paths
            ):
                return False
            if not self._is_content_and_exec_equivalent(live_node, read_vid, ctx.version_meta):
                return False
            if in_path in stale_artifacts:
                return False

        # Liveness & same-incarnation guard on the test definition file (if known).
        return self._is_case_live_and_same_incarnation(act, case, peer_inputs, ctx, roots_cache)

    def _has_uncovered_local_inputs(
        self,
        old_act: _ActivityInfo,
        old_case: TestCaseOutcome,
        old_inputs: Mapping[str, tuple[int, int, Tier, bool]],
        peer_inputs: Mapping[str, tuple[int, int, Tier, bool]],
        ctx: _GraphState,
        stale_artifacts: Mapping[str, StaleArtifactDetail],
    ) -> bool:
        """Return True iff `old_inputs` contains any live local-draft, conflicted, non-trunk,
        or locally-stale artifact path not in `peer_inputs` (excluding sibling test files)."""
        siblings = self._sibling_case_files(old_act, old_case)
        for p in old_inputs:
            if ctx.policy.is_shared(p) or p in peer_inputs or p in siblings:
                continue
            live_node = ctx.live.get(p)
            if live_node is None:
                continue
            if (
                live_node.is_draft
                or p in ctx.session_draft_paths
                or p in ctx.session_conflict_paths
                or p not in ctx.trunk_paths
                or p in stale_artifacts
            ):
                return True
        return False

    def _resolve_test_targets(
        self,
        ctx: _GraphState,
        stale_artifacts: dict[str, StaleArtifactDetail],
        *,
        decision_log: list[_TestDecisionRecord] | None = None,
    ) -> dict[tuple[str, str, str | None], _TargetTestState]:
        """Resolve each live active-tree `(framework, nodeid, condition_slot)` target under the 4-factor
        superseding gate and 5-condition peer re-verification sharing gate.

        Phase 1 resolves `self.session`'s own activities strictly in chronological order.
        Phase 2 applies qualifying shareable peer `PASS` runs (all inputs published <= max_pub,
        100% equivalent to `self.session`'s live view with zero local drafts/conflicts) without
        ever overwriting `self.session`'s own non-drifted results or leaking private peer state.
        """
        activities = ctx.activities
        live = ctx.live
        roots_cache: dict[int, frozenset[int]] = {}

        own_ordered = sorted(
            (a for a in activities.values() if a.session_id == self.session and a.test_cases),
            key=lambda a: (
                a.ended_ns
                if a.ended_ns is not None
                else max(
                    a.started_ns,
                    max(
                        (c.test_ended_ns for c in a.test_cases if c.test_ended_ns is not None),
                        default=a.started_ns,
                    ),
                ),
                a.rowid,
            ),
        )
        targets: dict[tuple[str, str, str | None], _TargetTestState] = {}

        def _log_decision(
            d_act: _ActivityInfo,
            d_case: TestCaseOutcome,
            *,
            role: str,
            reason: str,
            superseded_by: str | None = None,
            resolved_comp: str | None = None,
        ) -> None:
            if decision_log is None:
                return
            d_fw = d_case.framework or d_act.test_framework or "unknown"
            d_scope = d_case.workspace_scope or d_act.workspace_scope
            if resolved_comp is None:
                _, _, _, resolved_comp = self._resolve_test_case_inputs(d_act, d_case)
            d_def = (
                d_case.definition_resolution
                if d_case.definition_resolution is not None
                else (str(DefinitionResolution.UNKNOWN) if d_case.file_path is None else None)
            )
            decision_log.append(
                _TestDecisionRecord(
                    act_id=d_act.act_id,
                    framework=d_fw,
                    nodeid=d_case.nodeid,
                    status=d_case.status,
                    file_path=d_case.file_path,
                    definition_resolution=d_def,
                    workspace_scope=d_scope,
                    input_completeness=resolved_comp,
                    role=role,
                    reason=reason,
                    superseded_by=superseded_by,
                    case=d_case,
                    condition_key=_case_condition_slot(d_act.act_id, d_case),
                )
            )

        def _case_inputs_set(a: _ActivityInfo, c: TestCaseOutcome) -> set[str]:
            m, _, _, _ = self._resolve_test_case_inputs(a, c)
            return set(m)

        def _covers_old_suite_dir(
            old_act: _ActivityInfo,
            old_case: TestCaseOutcome,
            old_dir: str,
            new_inputs: set[str],
        ) -> bool:
            old_inputs = _case_inputs_set(old_act, old_case)
            if not old_inputs:
                return True
            if old_dir == ".":
                scoped_old = old_inputs
            else:
                scoped_old = {p for p in old_inputs if p == old_dir or p.startswith(old_dir + "/")}
            if not scoped_old:
                return old_inputs.issubset(new_inputs)
            live_scoped = {p for p in scoped_old if p in live}
            return live_scoped.issubset(new_inputs)

        def _concurrent_blocked(
            inc_act: _ActivityInfo,
            inc_case: TestCaseOutcome,
            inc_inputs: Mapping[str, tuple[int, int, Tier, bool]],
            new_act: _ActivityInfo,
            new_case: TestCaseOutcome,
            new_inputs: Mapping[str, tuple[int, int, Tier, bool]],
        ) -> bool:
            if new_act.act_id == inc_act.act_id:
                return False
            new_end = new_act.ended_ns if new_act.ended_ns is not None else new_act.started_ns
            inc_end = inc_act.ended_ns if inc_act.ended_ns is not None else inc_act.started_ns
            if not (new_act.started_ns < inc_end and inc_act.started_ns < new_end):
                return False
            inc_drifted = self._case_has_effective_drift(inc_act, inc_case, inc_inputs, ctx, stale_artifacts)
            new_drifted = self._case_has_effective_drift(new_act, new_case, new_inputs, ctx, stale_artifacts)
            if not inc_drifted and new_drifted:
                return True
            return inc_drifted == new_drifted and new_act.started_ns < inc_act.started_ns

        def _can_prune_old(
            old_state: _TargetTestState,
            new_act: _ActivityInfo,
            new_case: TestCaseOutcome,
            new_inputs: Mapping[str, tuple[int, int, Tier, bool]],
            new_proven: bool,
        ) -> bool:
            if not new_case.covers(old_state.governing_case):
                return False
            old_inputs, old_unknown, _, old_comp = self._resolve_test_case_inputs(
                old_state.governing_act, old_state.governing_case
            )
            old_proven = self._has_proven_test_inputs(old_inputs, old_unknown, old_comp)
            if old_proven and not new_proven:
                return False
            return not _concurrent_blocked(
                old_state.governing_act,
                old_state.governing_case,
                old_inputs,
                new_act,
                new_case,
                new_inputs,
            )

        for act in own_ordered:
            grouped: dict[str | None, list[TestCaseOutcome]] = {}
            group_order: dict[str | None, int] = {}
            for idx, case in enumerate(act.test_cases):
                if case.test_group not in grouped:
                    grouped[case.test_group] = []
                    group_order[case.test_group] = idx
                grouped[case.test_group].append(case)

            ordered_groups = sorted(
                grouped.items(),
                key=lambda kv: (
                    max((c.test_ended_ns for c in kv[1] if c.test_ended_ns is not None), default=act.started_ns),
                    group_order[kv[0]],
                ),
            )
            for tg, group_cases in ordered_groups:
                group_in_map = (
                    act.test_inputs.get(tg)
                    if tg is not None and tg in act.test_inputs
                    else act.reads
                )
                prior_trusted_by_key: dict[tuple[str, str, str | None], tuple[_ActivityInfo, TestCaseOutcome]] = {
                    k: (st.last_trusted_act, st.last_trusted_case)
                    for k, st in targets.items()
                    if st.last_trusted_act is not None and st.last_trusted_case is not None
                }
                current_group_inputs: set[str] = set(group_in_map)
                for gc in group_cases:
                    if gc.file_path:
                        current_group_inputs.add(_safe_relpath(gc.file_path) or gc.file_path)

                for case in group_cases:
                    fw = case.framework or act.test_framework or "unknown"
                    cond_key = _case_condition_slot(act.act_id, case)
                    key = (fw, case.nodeid, cond_key)
                    eff_scope = case.workspace_scope or act.workspace_scope

                    if case.workspace_scope == WorkspaceScope.UNKNOWN:
                        _log_decision(act, case, role="retained_history", reason="unknown_workspace")
                        continue
                    # Gate 1: Tree scope — foreign-tree and snapshot-isolated runs never govern active tree.
                    if eff_scope in (str(WorkspaceScope.FOREIGN_TREE), str(WorkspaceScope.SNAPSHOT_ISOLATED)):
                        scope_reason = (
                            "foreign_tree_non_governing"
                            if eff_scope == str(WorkspaceScope.FOREIGN_TREE)
                            else "snapshot_isolated_non_governing"
                        )
                        for tk, inc_existing in targets.items():
                            if tk[0] == fw and tk[1] == case.nodeid:
                                _record_retained_over(inc_existing.retained_over, act.act_id, scope_reason)
                                inc_existing.selection_reason = "retained_over_non_superseding"
                        _log_decision(act, case, role="retained_history", reason=scope_reason)
                        continue

                    cur_group_id = (act.act_id, case.test_group)
                    scope = self._effective_case_scope(case)
                    fp = self._case_fp(case)

                    new_inputs, new_is_unknown, new_unknown_reason, new_comp = self._resolve_test_case_inputs(
                        act, case
                    )
                    new_proven = self._has_proven_test_inputs(new_inputs, new_is_unknown, new_comp)

                    inc = targets.get(key)
                    if case.verification and (
                        case.verification.execution == "cached"
                        or (
                            case.status == TestCaseStatus.PASS
                            and (
                                not case.verification.conditions
                                or (case.scope == "build" and not new_proven)
                                or (
                                    new_comp == InputCompleteness.PARTIAL
                                    and inc is not None
                                    and inc.governing_case.status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR)
                                )
                            )
                        )
                    ):
                        _log_decision(act, case, role="retained_history", reason="unconfirmed_execution")
                        continue
                    if inc is None and case.status not in (TestCaseStatus.FAIL, TestCaseStatus.ERROR):
                        has_same_cond_covered = any(
                            tk[0] == fw and tk[2] == cond_key and case.covers(ost.governing_case)
                            for tk, ost in targets.items()
                        )
                        if not has_same_cond_covered:
                            other_live_states: list[_TargetTestState] = []
                            for tk, ost in targets.items():
                                if tk[0] == fw and tk[1] == case.nodeid and tk[2] != cond_key:
                                    o_in, _, _, _ = self._resolve_test_case_inputs(
                                        ost.governing_act, ost.governing_case
                                    )
                                    if self._is_case_live_and_same_incarnation(
                                        ost.governing_act, ost.governing_case, o_in, ctx, roots_cache
                                    ):
                                        other_live_states.append(ost)
                            if other_live_states:
                                for ost in other_live_states:
                                    _record_retained_over(ost.retained_over, act.act_id, "different_verification")
                                _log_decision(act, case, role="retained_history", reason="different_verification")
                                continue
                    if inc is not None:
                        if not case.covers(inc.governing_case) and not (
                            case.status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR)
                            and inc.governing_case.status not in (TestCaseStatus.FAIL, TestCaseStatus.ERROR)
                        ):
                            _record_retained_over(inc.retained_over, act.act_id, "different_verification")
                            _log_decision(act, case, role="retained_history", reason="different_verification")
                            continue
                        inc_inputs, inc_unknown, _, inc_comp = self._resolve_test_case_inputs(
                            inc.governing_act, inc.governing_case
                        )
                        inc_same_incarnation = self._is_case_live_and_same_incarnation(
                            inc.governing_act, inc.governing_case, inc_inputs, ctx, roots_cache
                        )
                        inc_proven = inc_same_incarnation and self._has_proven_test_inputs(
                            inc_inputs, inc_unknown, inc_comp
                        )

                        if (
                            scope == "build"
                            and case.status == TestCaseStatus.PASS
                            and (any(p in live and p not in new_inputs for p in inc_inputs))
                        ):
                            _log_decision(act, case, role="retained_history", reason="incomplete_build_coverage")
                            continue

                        # Gate 3a: Unobserved or 0-input confirmed_empty must never mask proven in-tree evidence.
                        if inc_proven and (
                            new_comp == str(InputCompleteness.UNOBSERVED)
                            or (new_comp == str(InputCompleteness.CONFIRMED_EMPTY) and not new_inputs)
                        ):
                            gate3a_reason = (
                                "unobserved_does_not_mask_proven"
                                if new_comp == str(InputCompleteness.UNOBSERVED)
                                else "confirmed_empty_does_not_mask_proven"
                            )
                            _record_retained_over(inc.retained_over, act.act_id, gate3a_reason)
                            inc.selection_reason = "retained_over_non_superseding"
                            if (
                                eff_scope == str(WorkspaceScope.IN_TREE)
                                and new_is_unknown
                                and new_unknown_reason is not None
                            ):
                                inc.latest_attempt_act = act
                                inc.latest_attempt_case = case
                                gap = UnknownCoverageRecord(
                                    act_id=act.act_id,
                                    target_kind="test",
                                    target_id=case.nodeid,
                                    reason=new_unknown_reason,
                                    input_completeness=new_comp,
                                    framework=fw,
                                    file_path=case.file_path,
                                    last_status=case.status,
                                    workspace_scope=eff_scope,
                                    definition_resolution=case.definition_resolution,
                                )
                                if gap not in inc.extra_unknown_records:
                                    inc.extra_unknown_records.append(gap)
                            _log_decision(
                                act,
                                case,
                                role="retained_history",
                                reason=gate3a_reason,
                                resolved_comp=new_comp,
                            )
                            continue

                        # Gate 3b: Coverage-shrinking partial run keeps proven incumbent dependencies
                        # while surfacing latest_attempt, unknown_coverage, and any new FAIL/ERROR.
                        if inc_proven and new_comp == str(InputCompleteness.PARTIAL) and new_is_unknown:
                            inc_live_inputs = {p for p in inc_inputs if p in live}
                            coverage_shrunk = (not new_inputs) or (
                                bool(inc_live_inputs) and not inc_live_inputs.issubset(set(new_inputs))
                            )
                            if coverage_shrunk:
                                _record_retained_over(inc.retained_over, act.act_id, "partial_coverage_shrunk")
                                inc.selection_reason = "retained_over_non_superseding"
                                inc.latest_attempt_act = act
                                inc.latest_attempt_case = case
                                gap = UnknownCoverageRecord(
                                    act_id=act.act_id,
                                    target_kind="test",
                                    target_id=case.nodeid,
                                    reason=new_unknown_reason or "partial_inputs",
                                    input_completeness=new_comp,
                                    framework=fw,
                                    file_path=case.file_path,
                                    last_status=case.status,
                                    workspace_scope=eff_scope,
                                    definition_resolution=case.definition_resolution,
                                )
                                if gap not in inc.extra_unknown_records:
                                    inc.extra_unknown_records.append(gap)
                                is_fail_override = case.status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR)
                                if is_fail_override:
                                    inc.failed_override_act = act
                                    inc.failed_override_case = case
                                _log_decision(
                                    act,
                                    case,
                                    role="partial_override_fail" if is_fail_override else "retained_history",
                                    reason="partial_coverage_shrunk",
                                    resolved_comp=new_comp,
                                )
                                continue

                        # Gate 4: Concurrent completion ordering.
                        if inc_same_incarnation and _concurrent_blocked(
                            inc.governing_act,
                            inc.governing_case,
                            inc_inputs,
                            act,
                            case,
                            new_inputs,
                        ):
                            _record_retained_over(inc.retained_over, act.act_id, "concurrent_older_snapshot")
                            inc.selection_reason = "retained_over_non_superseding"
                            _log_decision(
                                act,
                                case,
                                role="retained_history",
                                reason="concurrent_older_snapshot",
                                resolved_comp=new_comp,
                            )
                            continue

                    # Rule A & Rule B scope pruning (guarded by non-degradation & concurrency checks).
                    if scope == "file":
                        if fp and case.status == TestCaseStatus.PASS and case.file_complete:
                            to_drop = [
                                old_key
                                for old_key, old_state in targets.items()
                                if old_key[0] == fw
                                and (old_state.governing_act.act_id, old_state.governing_case.test_group)
                                != cur_group_id
                                and self._effective_case_scope(old_state.governing_case) in ("case", "file")
                                and self._case_fp(old_state.governing_case) == fp
                                and _can_prune_old(old_state, act, case, new_inputs, new_proven)
                            ]
                            for old_key in to_drop:
                                dropped = targets.pop(old_key)
                                _log_decision(
                                    dropped.governing_act,
                                    dropped.governing_case,
                                    role="superseded",
                                    reason="superseded_by_full_scope_rerun",
                                    superseded_by=act.act_id,
                                )
                        if case.status == TestCaseStatus.PASS and case.file_complete and case.suite_key:
                            to_drop = []
                            for old_key, old_state in targets.items():
                                old_act = old_state.governing_act
                                old_case = old_state.governing_case
                                if (
                                    old_key[0] != fw
                                    or (old_act.act_id, old_case.test_group) == cur_group_id
                                    or self._effective_case_scope(old_case) != "suite"
                                ):
                                    continue
                                if not _can_prune_old(old_state, act, case, new_inputs, new_proven):
                                    continue
                                if old_case.suite_key == case.suite_key:
                                    to_drop.append(old_key)
                                    continue
                                is_sup, old_dir = self._suite_key_is_superset(case.suite_key, old_case.suite_key)
                                if (
                                    is_sup
                                    and old_dir is not None
                                    and _covers_old_suite_dir(old_act, old_case, old_dir, current_group_inputs)
                                ):
                                    to_drop.append(old_key)
                            for old_key in to_drop:
                                dropped = targets.pop(old_key)
                                _log_decision(
                                    dropped.governing_act,
                                    dropped.governing_case,
                                    role="superseded",
                                    reason="superseded_by_full_scope_rerun",
                                    superseded_by=act.act_id,
                                )
                    elif scope == "case":
                        if fp and case.file_complete:
                            to_drop = [
                                old_key
                                for old_key, old_state in targets.items()
                                if old_key[0] == fw
                                and (old_state.governing_act.act_id, old_state.governing_case.test_group)
                                != cur_group_id
                                and self._effective_case_scope(old_state.governing_case) in ("case", "file")
                                and self._case_fp(old_state.governing_case) == fp
                                and _can_prune_old(old_state, act, case, new_inputs, new_proven)
                            ]
                            for old_key in to_drop:
                                dropped = targets.pop(old_key)
                                _log_decision(
                                    dropped.governing_act,
                                    dropped.governing_case,
                                    role="superseded",
                                    reason="superseded_by_full_scope_rerun",
                                    superseded_by=act.act_id,
                                )
                        elif fp is None and case.file_complete and case.suite_key:
                            to_drop = [
                                old_key
                                for old_key, old_state in targets.items()
                                if old_key[0] == fw
                                and (old_state.governing_act.act_id, old_state.governing_case.test_group)
                                != cur_group_id
                                and self._effective_case_scope(old_state.governing_case) == "case"
                                and self._case_fp(old_state.governing_case) is None
                                and old_state.governing_case.suite_key == case.suite_key
                                and _can_prune_old(old_state, act, case, new_inputs, new_proven)
                            ]
                            for old_key in to_drop:
                                dropped = targets.pop(old_key)
                                _log_decision(
                                    dropped.governing_act,
                                    dropped.governing_case,
                                    role="superseded",
                                    reason="superseded_by_full_scope_rerun",
                                    superseded_by=act.act_id,
                                )
                        if case.file_complete and case.suite_key:
                            to_drop = []
                            for old_key, old_state in targets.items():
                                old_act = old_state.governing_act
                                old_case = old_state.governing_case
                                if (
                                    old_key[0] != fw
                                    or (old_act.act_id, old_case.test_group) == cur_group_id
                                    or self._effective_case_scope(old_case) != "suite"
                                ):
                                    continue
                                if not _can_prune_old(old_state, act, case, new_inputs, new_proven):
                                    continue
                                if old_case.suite_key == case.suite_key:
                                    to_drop.append(old_key)
                                    continue
                                is_sup, old_dir = self._suite_key_is_superset(case.suite_key, old_case.suite_key)
                                if (
                                    is_sup
                                    and old_dir is not None
                                    and _covers_old_suite_dir(old_act, old_case, old_dir, current_group_inputs)
                                ):
                                    to_drop.append(old_key)
                            for old_key in to_drop:
                                dropped = targets.pop(old_key)
                                _log_decision(
                                    dropped.governing_act,
                                    dropped.governing_case,
                                    role="superseded",
                                    reason="superseded_by_full_scope_rerun",
                                    superseded_by=act.act_id,
                                )
                    elif scope == "suite" and case.status == TestCaseStatus.PASS and case.file_complete:
                        to_drop = []
                        for old_key, old_state in targets.items():
                            old_act = old_state.governing_act
                            old_case = old_state.governing_case
                            if old_key[0] != fw or (old_act.act_id, old_case.test_group) == cur_group_id:
                                continue
                            if not _can_prune_old(old_state, act, case, new_inputs, new_proven):
                                continue
                            old_scope = self._effective_case_scope(old_case)
                            if old_scope == "suite":
                                if case.suite_key and old_case.suite_key == case.suite_key:
                                    to_drop.append(old_key)
                                    continue
                                is_sup, old_dir = self._suite_key_is_superset(
                                    case.suite_key, old_case.suite_key
                                )
                                if (
                                    is_sup
                                    and old_dir is not None
                                    and _covers_old_suite_dir(
                                        old_act, old_case, old_dir, current_group_inputs
                                    )
                                ):
                                    to_drop.append(old_key)
                            else:
                                old_fp = self._case_fp(old_case)
                                if old_fp is not None and old_fp in current_group_inputs:
                                    to_drop.append(old_key)
                                    continue
                                if case.suite_key is not None and old_case.suite_key == case.suite_key:
                                    to_drop.append(old_key)
                                    continue
                                if case.suite_key is not None and old_case.suite_key is not None:
                                    is_sup, _ = self._suite_key_is_superset(
                                        case.suite_key, old_case.suite_key
                                    )
                                    if is_sup and (old_fp is None or old_fp in current_group_inputs):
                                        to_drop.append(old_key)
                        for old_key in to_drop:
                            dropped = targets.pop(old_key)
                            _log_decision(
                                dropped.governing_act,
                                dropped.governing_case,
                                role="superseded",
                                reason="superseded_by_full_scope_rerun",
                                superseded_by=act.act_id,
                            )

                    # Safety guard: a filtered (`file_complete=False`) passing file/suite record must never
                    # overwrite an earlier unfiltered (`file_complete=True`) file/suite record.
                    if scope in ("file", "suite") and not case.file_complete and case.status == TestCaseStatus.PASS:
                        prev_state = targets.get(key)
                        if (
                            prev_state is not None
                            and (prev_state.governing_act.act_id, prev_state.governing_case.test_group)
                            != cur_group_id
                            and prev_state.governing_case.file_complete
                            and self._effective_case_scope(prev_state.governing_case) in ("file", "suite")
                        ):
                            _record_retained_over(
                                prev_state.retained_over,
                                act.act_id,
                                "filtered_subset_does_not_mask_full",
                            )
                            prev_state.selection_reason = "retained_over_non_superseding"
                            _log_decision(
                                act,
                                case,
                                role="retained_history",
                                reason="filtered_subset_does_not_mask_full",
                                resolved_comp=new_comp,
                            )
                            continue

                    prev_for_key = targets.get(key)
                    if (
                        prev_for_key is not None
                        and (prev_for_key.governing_act.act_id, prev_for_key.governing_case.test_group) != cur_group_id
                    ):
                        _log_decision(
                            prev_for_key.governing_act,
                            prev_for_key.governing_case,
                            role="superseded",
                            reason="superseded_by_in_tree_rerun",
                            superseded_by=act.act_id,
                        )

                    if inc is not None and inc.last_trusted_act is not None:
                        prev_trusted_act = inc.last_trusted_act
                        prev_trusted_case = inc.last_trusted_case
                    elif key in prior_trusted_by_key:
                        prev_trusted_act, prev_trusted_case = prior_trusted_by_key[key]
                    else:
                        prev_trusted_act = None
                        prev_trusted_case = None
                    is_trusted_pass = (
                        case.status == TestCaseStatus.PASS
                        and not new_is_unknown
                        and new_comp in (str(InputCompleteness.OBSERVED), str(InputCompleteness.CONFIRMED_EMPTY))
                    )
                    if new_is_unknown:
                        sel_reason = new_unknown_reason or "incomplete_evidence"
                    elif case.scope == "build":
                        sel_reason = "confirmed_build_stage"
                    elif case.file_path is None or case.definition_resolution == str(DefinitionResolution.UNKNOWN):
                        sel_reason = "in_tree_unknown_definition"
                    elif case.status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR):
                        sel_reason = "latest_in_tree_failure"
                    else:
                        sel_reason = "latest_in_tree_proven"
                    targets[key] = _TargetTestState(
                        governing_act=act,
                        governing_case=case,
                        latest_attempt_act=act,
                        latest_attempt_case=case,
                        last_trusted_act=act if is_trusted_pass else prev_trusted_act,
                        last_trusted_case=case if is_trusted_pass else prev_trusted_case,
                        selection_reason=sel_reason,
                    )

        # Gate 2 (after Phase 1): retain only live same-incarnation own targets before Phase 2.
        own_live_targets: dict[tuple[str, str, str | None], _TargetTestState] = {}
        for key, state in targets.items():
            gov_inputs, _, _, gov_comp = self._resolve_test_case_inputs(state.governing_act, state.governing_case)
            if self._is_case_live_and_same_incarnation(
                state.governing_act, state.governing_case, gov_inputs, ctx, roots_cache
            ):
                own_live_targets[key] = state
            else:
                fp = _safe_relpath(state.governing_case.file_path) if state.governing_case.file_path else None
                retire_reason = (
                    "definition_deleted"
                    if (fp is not None and fp not in live)
                    else "definition_recreated_new_incarnation"
                )
                _log_decision(
                    state.governing_act,
                    state.governing_case,
                    role="retired",
                    reason=retire_reason,
                    resolved_comp=gov_comp,
                )
        targets = own_live_targets

        # Phase 2: Qualifying shareable peer PASS activities (strictly gated by the 5 sharing conditions).
        peer_ordered = sorted(
            (
                a
                for a in activities.values()
                if a.session_id != self.session
                and a.ended_ns is not None
                and a.test_cases
                and a.workspace_scope == str(WorkspaceScope.IN_TREE)
                and a.input_completeness == str(InputCompleteness.OBSERVED)
            ),
            key=lambda a: (a.ended_ns or a.started_ns, a.rowid),
        )

        def _can_peer_replace_or_prune_state(
            old_state: _TargetTestState,
            case: TestCaseOutcome,
            peer_inputs: Mapping[str, tuple[int, int, Tier, bool]],
            *,
            require_file_in_inputs: bool = False,
            allow_unknown_case_prune: bool = False,
        ) -> bool:
            if not case.covers(old_state.governing_case):
                return False
            if old_state.governing_act.session_id != self.session:
                return True
            old_act = old_state.governing_act
            old_case = old_state.governing_case
            old_inputs, old_unknown, _, _ = self._resolve_test_case_inputs(old_act, old_case)
            old_fp = self._case_fp(old_case)
            old_scope = self._effective_case_scope(old_case)
            if require_file_in_inputs and old_fp is not None and old_fp not in peer_inputs:
                return False
            if not allow_unknown_case_prune and old_scope == "case" and old_fp is None:
                return False
            if self._has_uncovered_local_inputs(
                old_act, old_case, old_inputs, peer_inputs, ctx, stale_artifacts
            ):
                return False
            old_drifted = self._case_has_effective_drift(old_act, old_case, old_inputs, ctx, stale_artifacts)
            # Never overwrite `self.session`'s own non-drifted FAIL/ERROR or verified clean PASS.
            return bool(
                old_drifted
                or (
                    old_state.failed_override_act is None
                    and old_case.status not in (TestCaseStatus.FAIL, TestCaseStatus.ERROR)
                    and not (old_case.status == TestCaseStatus.PASS and not old_unknown)
                )
            )

        for act in peer_ordered:
            grouped_peer: dict[str | None, list[TestCaseOutcome]] = {}
            group_order_peer: dict[str | None, int] = {}
            for idx, case in enumerate(act.test_cases):
                if case.test_group not in grouped_peer:
                    grouped_peer[case.test_group] = []
                    group_order_peer[case.test_group] = idx
                grouped_peer[case.test_group].append(case)

            ordered_peer_groups = sorted(
                grouped_peer.items(),
                key=lambda kv: (
                    max((c.test_ended_ns for c in kv[1] if c.test_ended_ns is not None), default=act.started_ns),
                    group_order_peer[kv[0]],
                ),
            )
            for tg, group_cases in ordered_peer_groups:
                group_in_map = (
                    act.test_inputs.get(tg)
                    if tg is not None and tg in act.test_inputs
                    else act.reads
                )
                current_group_inputs: set[str] = set(group_in_map)
                for gc in group_cases:
                    if gc.file_path:
                        current_group_inputs.add(_safe_relpath(gc.file_path) or gc.file_path)

                for case in group_cases:
                    peer_inputs, peer_is_unknown, _, peer_comp = self._resolve_test_case_inputs(act, case)
                    if not self._is_peer_case_shareable(
                        act,
                        case,
                        peer_inputs,
                        peer_is_unknown,
                        peer_comp,
                        ctx,
                        stale_artifacts,
                        roots_cache,
                    ):
                        continue

                    fw = case.framework or act.test_framework or "unknown"
                    cond_key = _case_condition_slot(act.act_id, case)
                    key = (fw, case.nodeid, cond_key)
                    cur_group_id = (act.act_id, case.test_group)
                    scope = self._effective_case_scope(case)
                    fp = self._case_fp(case)

                    inc = targets.get(key)
                    if inc is None and (
                        scope == "build" or any(tk[0] == fw and tk[1] == case.nodeid for tk in targets)
                    ):
                        continue
                    if inc is not None:
                        if not _can_peer_replace_or_prune_state(
                            inc,
                            case,
                            peer_inputs,
                            require_file_in_inputs=False,
                            allow_unknown_case_prune=True,
                        ):
                            continue
                        if (
                            scope in ("file", "suite")
                            and not case.file_complete
                            and inc.governing_case.file_complete
                            and self._effective_case_scope(inc.governing_case) in ("file", "suite")
                        ):
                            continue
                        _log_decision(
                            inc.governing_act,
                            inc.governing_case,
                            role="superseded",
                            reason="superseded_by_shareable_peer_pass",
                            superseded_by=act.act_id,
                        )

                    # Scoped Rule A / Rule B pruning for complete peer runs (strictly bounded to covered drifted targets).
                    if scope in ("file", "case") and case.file_complete:
                        if fp:
                            # A peer `scope="file"` pass may prune covered drifted cases/files in `fp`;
                            # a peer `scope="case"` pass only prunes coarser `file` summaries (never
                            # unmentioned sibling `case` entries, since covered cases match by exact key).
                            prunable_scopes = ("case", "file") if scope == "file" else ("file",)
                            to_drop = [
                                old_key
                                for old_key, old_state in targets.items()
                                if old_key != key
                                and old_key[0] == fw
                                and (old_state.governing_act.act_id, old_state.governing_case.test_group)
                                != cur_group_id
                                and self._effective_case_scope(old_state.governing_case) in prunable_scopes
                                and self._case_fp(old_state.governing_case) == fp
                                and _can_peer_replace_or_prune_state(
                                    old_state,
                                    case,
                                    peer_inputs,
                                    require_file_in_inputs=True,
                                    allow_unknown_case_prune=False,
                                )
                            ]
                            for old_key in to_drop:
                                old_st = targets.pop(old_key)
                                _log_decision(
                                    old_st.governing_act,
                                    old_st.governing_case,
                                    role="superseded",
                                    reason="superseded_by_shareable_peer_pass",
                                    superseded_by=act.act_id,
                                )
                        if case.suite_key:
                            to_drop = []
                            for old_key, old_state in targets.items():
                                old_act = old_state.governing_act
                                old_case = old_state.governing_case
                                if (
                                    old_key == key
                                    or old_key[0] != fw
                                    or (old_act.act_id, old_case.test_group) == cur_group_id
                                    or self._effective_case_scope(old_case) != "suite"
                                ):
                                    continue
                                if not _can_peer_replace_or_prune_state(
                                    old_state,
                                    case,
                                    peer_inputs,
                                    require_file_in_inputs=True,
                                    allow_unknown_case_prune=False,
                                ):
                                    continue
                                if old_case.suite_key == case.suite_key:
                                    to_drop.append(old_key)
                                    continue
                                is_sup, old_dir = self._suite_key_is_superset(case.suite_key, old_case.suite_key)
                                if (
                                    is_sup
                                    and old_dir is not None
                                    and _covers_old_suite_dir(old_act, old_case, old_dir, current_group_inputs)
                                ):
                                    to_drop.append(old_key)
                            for old_key in to_drop:
                                old_st = targets.pop(old_key)
                                _log_decision(
                                    old_st.governing_act,
                                    old_st.governing_case,
                                    role="superseded",
                                    reason="superseded_by_shareable_peer_pass",
                                    superseded_by=act.act_id,
                                )
                    elif scope == "suite" and case.file_complete:
                        to_drop = []
                        for old_key, old_state in targets.items():
                            old_act = old_state.governing_act
                            old_case = old_state.governing_case
                            if (
                                old_key == key
                                or old_key[0] != fw
                                or (old_act.act_id, old_case.test_group) == cur_group_id
                            ):
                                continue
                            if not _can_peer_replace_or_prune_state(
                                old_state,
                                case,
                                peer_inputs,
                                require_file_in_inputs=True,
                                allow_unknown_case_prune=False,
                            ):
                                continue
                            old_scope = self._effective_case_scope(old_case)
                            if old_scope == "suite":
                                if case.suite_key and old_case.suite_key == case.suite_key:
                                    to_drop.append(old_key)
                                    continue
                                is_sup, old_dir = self._suite_key_is_superset(case.suite_key, old_case.suite_key)
                                if (
                                    is_sup
                                    and old_dir is not None
                                    and _covers_old_suite_dir(old_act, old_case, old_dir, current_group_inputs)
                                ):
                                    to_drop.append(old_key)
                            else:
                                old_fp = self._case_fp(old_case)
                                if old_fp is not None and old_fp in current_group_inputs:
                                    to_drop.append(old_key)
                                    continue
                                if (
                                    case.suite_key is not None
                                    and old_case.suite_key is not None
                                    and old_fp is not None
                                    and old_fp in current_group_inputs
                                ):
                                    is_sup, _ = self._suite_key_is_superset(case.suite_key, old_case.suite_key)
                                    if is_sup:
                                        to_drop.append(old_key)
                        for old_key in to_drop:
                            old_st = targets.pop(old_key)
                            _log_decision(
                                old_st.governing_act,
                                old_st.governing_case,
                                role="superseded",
                                reason="superseded_by_shareable_peer_pass",
                                superseded_by=act.act_id,
                            )

                    targets[key] = _TargetTestState(
                        governing_act=act,
                        governing_case=case,
                        latest_attempt_act=act,
                        latest_attempt_case=case,
                        last_trusted_act=act,
                        last_trusted_case=case,
                        selection_reason="adopted_shareable_peer_pass",
                    )

        return targets

    def _latest_test_cases(
        self,
        activities: dict[str, _ActivityInfo],
        producers: dict[str, _ActivityInfo],
        live: Mapping[str, LiveFileNode] | None = None,
    ) -> dict[tuple[str, str], tuple[_ActivityInfo, TestCaseOutcome]]:
        """Compatibility wrapper returning `{key: (governing_act, governing_case)}`."""
        ctx = _GraphState(
            live=dict(live) if live is not None else {},
            activities=activities,
            producers=producers,
            producer_candidates={},
            known_paths=set(live) if live is not None else set(),
            trunk_paths=set(),
            trunk_dirs={"/"},
            enclosing_in_flight_act_id=None,
            policy=self.store.resolve_policy(self.session),
            version_meta={},
            published_min_pub={},
            max_pub=0,
            merge_parents={},
            version_previous={},
        )
        resolved = self._resolve_test_targets(ctx, {})
        out: dict[tuple[str, str], tuple[_ActivityInfo, TestCaseOutcome]] = {}
        for (fw, nid, _cond), st in resolved.items():
            pair = (fw, nid)
            if pair not in out or st.governing_case.status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR):
                out[pair] = (st.governing_act, st.governing_case)
        return out

    @staticmethod
    def _resolve_test_case_inputs(
        act: _ActivityInfo,
        case: TestCaseOutcome,
    ) -> tuple[Mapping[str, tuple[int, int, Tier, bool]], bool, str | None, str]:
        """Resolve `(causal_inputs, is_unknown_or_partial, unknown_reason, completeness)` for `(act, case)`.

        Enforces unified semantics across in-flight overlay, committed stores, reopened stores,
        and legacy read-only DBs:
        - `confirmed_empty` test units keep an empty input map and NEVER fall back to `act.reads`.
        - Unseparated compound commands without per-unit `test_group` isolation keep unrelated
          reads at the activity layer rather than fabricating direct per-test edges, while
          surfacing an explicit `unseparated_compound` gap in `unknown_coverage`.
        - Legacy rows with NULL `read_evidence` and 0 inputs surface as `legacy_missing_evidence`
          in `unknown_coverage` instead of silently appearing `verified_clean`.
        """
        if act.read_evidence is None and not act.reads and not act.test_inputs:
            eff_comp = str(InputCompleteness.UNOBSERVED)
        elif case.input_completeness is not None:
            eff_comp = str(case.input_completeness)
        else:
            eff_comp = str(act.input_completeness)

        if case.scope == "build":
            proof = case.verification
            source = act.test_inputs.get(case.test_group, {}) if case.test_group else act.reads
            inputs = {p: source[p] for p in proof.inputs if p in source} if proof else {}
            if not proof or not proof.conditions or not proof.checks:
                return inputs or source, True, "unknown_build_conditions", eff_comp
            if not inputs or len(inputs) != len(proof.inputs) or eff_comp != InputCompleteness.OBSERVED:
                return inputs, True, "partial_inputs", eff_comp
            return inputs, False, None, eff_comp

        if case.verification is not None and not case.verification.conditions:
            source = act.test_inputs.get(case.test_group, {}) if case.test_group else act.reads
            return source, True, "unknown_verification_conditions", eff_comp

        if case.test_group is not None:
            if case.test_group in act.test_inputs:
                group_map = act.test_inputs[case.test_group]
                if eff_comp == str(InputCompleteness.PARTIAL):
                    return group_map, True, "partial_inputs", eff_comp
                return group_map, False, None, eff_comp
            if case.input_completeness == str(InputCompleteness.CONFIRMED_EMPTY):
                return {}, False, None, eff_comp
            if case.input_completeness == str(InputCompleteness.UNOBSERVED):
                reason = "legacy_missing_evidence" if act.read_evidence is None else "unobserved_inputs"
                return {}, True, reason, eff_comp
            if case.input_completeness == str(InputCompleteness.PARTIAL):
                return {}, True, "partial_inputs", eff_comp
            # Legacy/manual rows with explicit `test_group` and NULL `case.input_completeness`
            if act.reads:
                return act.reads, False, None, eff_comp
            if eff_comp == str(InputCompleteness.UNOBSERVED):
                reason = "legacy_missing_evidence" if act.read_evidence is None else "unobserved_inputs"
                return {}, True, reason, eff_comp
            return {}, False, None, eff_comp

        # No per-unit test_group isolation
        if eff_comp == str(InputCompleteness.CONFIRMED_EMPTY):
            return {}, False, None, eff_comp
        if eff_comp == str(InputCompleteness.UNOBSERVED):
            reason = "legacy_missing_evidence" if act.read_evidence is None else "unobserved_inputs"
            return {}, True, reason, eff_comp
        if eff_comp == str(InputCompleteness.PARTIAL):
            is_unseparated_case = is_unseparated_compound_command(act.cmd) and (
                case.input_completeness == str(InputCompleteness.PARTIAL)
                or (case.input_completeness is None and act.raw_input_completeness is None)
            )
            if is_unseparated_case:
                # Do NOT fabricate direct per-test edges from unrelated compound-command reads.
                # Only the test's own proven definition file (if explicitly known and read) is kept.
                narrow: dict[str, tuple[int, int, Tier, bool]] = {}
                if case.file_path:
                    norm_fp = _safe_relpath(case.file_path)
                    if norm_fp and norm_fp in act.reads:
                        narrow[norm_fp] = act.reads[norm_fp]
                return narrow, True, "unseparated_compound", eff_comp
            if case.input_completeness is None and act.reads:
                # Legacy/manual row without per-case partial tagging: keep recorded reads.
                return act.reads, False, None, eff_comp
            return act.reads, True, "partial_inputs", eff_comp
        if not act.reads and act.read_evidence is None:
            return {}, True, "legacy_missing_evidence", str(InputCompleteness.UNOBSERVED)
        return act.reads, False, None, eff_comp

    def _activity_staleness_detail(
        self,
        act: _ActivityInfo,
        live: dict[str, LiveFileNode],
        stale_artifacts: dict[str, StaleArtifactDetail],
        known_paths: set[str] | None = None,
        *,
        test_group: str | None = None,
        test_ended_ns: int | None = None,
        resolved_inputs: Mapping[str, tuple[int, int, Tier, bool]] | None = None,
        version_meta: dict[int, tuple[str | None, int]] | None = None,
        policy: PolicyEngine | None = None,
    ) -> tuple[tuple[InputDrift, ...], tuple[str, ...], tuple[InputDrift, ...]]:
        if resolved_inputs is not None:
            group_inputs: Mapping[str, tuple[int, int, Tier, bool]] | None = resolved_inputs
            active_inputs = resolved_inputs
        else:
            group_inputs = act.test_inputs.get(test_group) if test_group is not None else None
            active_inputs = group_inputs if group_inputs is not None else act.reads
        if not active_inputs:
            return (), (), ()
        eff_version_meta = version_meta if version_meta is not None else {}
        direct = self._direct_drifts_for_activity(
            act,
            live,
            known_paths=known_paths,
            max_read_ns=test_ended_ns,
            input_override=group_inputs,
            version_meta=eff_version_meta,
            policy=policy,
        )
        via: list[str] = []
        roots: list[InputDrift] = list(direct)
        for in_path in sorted(active_inputs):
            if policy is not None and policy.is_shared(in_path):
                continue
            live_in = live.get(in_path)
            if (
                in_path in act.writes
                and live_in is not None
                and self._is_content_and_exec_equivalent(live_in, act.writes[in_path][0], eff_version_meta)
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

    def _keep_test_input_drift(
        self,
        drift: InputDrift,
        *,
        case_file_path: str | None,
        active_inputs: Mapping[str, tuple[int, int, Tier, bool]],
        live: Mapping[str, LiveFileNode],
        trunk_paths: set[str],
        trunk_dirs: set[str],
        policy: PolicyEngine,
    ) -> bool:
        """Keep trunk, self-script, tracked-derived, or live trunk-dir inputs; drop private/deleted scratch."""
        p = drift.input_path
        if policy.is_shared(p):
            return False
        if p in trunk_paths:
            return True
        if case_file_path is not None and p == case_file_path:
            return True
        live_node = live.get(p)
        if live_node is not None:
            if is_tracked_derived(live_node, policy, in_trunk=(p in trunk_paths), store=self.store):
                return True
        else:
            entry = active_inputs.get(p)
            read_tier = entry[2] if entry is not None else None
            if not policy.is_untracked(p) and (policy.is_derived(p) or read_tier == Tier.ARTIFACT):
                return True
        return bool(not drift.deleted and parent_path(p) in trunk_dirs)

    def _effective_causal_inputs_for_case(
        self,
        act: _ActivityInfo,
        case: TestCaseOutcome,
        *,
        policy: PolicyEngine,
    ) -> tuple[list[dict[str, Any]], bool, str | None, str]:
        """Return `(causal_inputs_list, is_unknown, unknown_reason, eff_comp)` aligned with `impact()`."""
        active_inputs, is_unknown, unknown_reason, eff_comp = self._resolve_test_case_inputs(act, case)
        siblings = self._sibling_case_files(act, case)
        edges = [
            _format_input_edge(p, entry)
            for p, entry in sorted(active_inputs.items())
            if not policy.is_shared(p) and p not in siblings
        ]
        return edges, is_unknown, unknown_reason, eff_comp

    def _evaluate_test_targets(
        self,
        ctx: _GraphState,
        stale_artifacts: dict[str, StaleArtifactDetail],
        *,
        resolved_targets: Mapping[tuple[str, str, str | None], _TargetTestState] | None = None,
    ) -> tuple[
        list[StaleTestRecord],
        list[FailedTestRecord],
        list[DependentTest],
        list[UnknownCoverageRecord],
    ]:
        live = ctx.live
        known_paths = ctx.known_paths
        trunk_path_set = ctx.trunk_paths
        trunk_dir_set = ctx.trunk_dirs
        eff_policy = ctx.policy
        eff_version_meta = ctx.version_meta

        def _build_case_roots(
            direct_drifts: Sequence[InputDrift],
            via_paths: Sequence[str],
        ) -> tuple[InputDrift, ...]:
            return _dedupe_drifts(
                [
                    *direct_drifts,
                    *(
                        d
                        for p in via_paths
                        if p in stale_artifacts
                        for d in stale_artifacts[p].root_drifts
                    ),
                ]
            )

        targets_map = (
            resolved_targets
            if resolved_targets is not None
            else self._resolve_test_targets(ctx, stale_artifacts)
        )
        stale_tests: list[StaleTestRecord] = []
        failed_tests: list[FailedTestRecord] = []
        fresh_tests: list[DependentTest] = []
        unknown_coverage: list[UnknownCoverageRecord] = []
        seen_unknown: set[tuple[str, str, str, str]] = set()
        act_cache: dict[
            tuple[str, str | None, str | None],
            tuple[tuple[InputDrift, ...], tuple[str, ...], tuple[InputDrift, ...]],
        ] = {}

        def _add_unknown(rec: UnknownCoverageRecord) -> None:
            uk = (rec.act_id, rec.target_kind, rec.target_id, rec.reason)
            if uk not in seen_unknown:
                seen_unknown.add(uk)
                unknown_coverage.append(rec)

        for (framework, _nodeid, cond_key), state in sorted(
            targets_map.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2] or "")
        ):
            act = state.governing_act
            case = state.governing_case
            active_inputs, is_unknown, unknown_reason, eff_comp = self._resolve_test_case_inputs(act, case)
            eff_scope = case.workspace_scope or act.workspace_scope
            has_unknown_def = case.scope != "build" and (
                case.file_path is None or case.definition_resolution == str(DefinitionResolution.UNKNOWN)
            )
            eff_def_res = (
                case.definition_resolution
                if case.definition_resolution is not None
                else (str(DefinitionResolution.UNKNOWN) if case.file_path is None else None)
            )
            latest_ref = self._make_evidence_ref(state.latest_attempt_act, state.latest_attempt_case)
            trusted_ref = (
                self._make_evidence_ref(state.last_trusted_act, state.last_trusted_case)
                if state.last_trusted_act is not None and state.last_trusted_case is not None
                else None
            )
            sel_reason = state.selection_reason
            ret_over = tuple(dict(r) for r in state.retained_over)

            for extra_u in state.extra_unknown_records:
                _add_unknown(extra_u)

            if is_unknown and unknown_reason is not None:
                _add_unknown(
                    UnknownCoverageRecord(
                        act_id=act.act_id,
                        target_kind="test",
                        target_id=case.nodeid,
                        reason=unknown_reason,
                        input_completeness=eff_comp,
                        framework=framework,
                        file_path=case.file_path,
                        last_status=case.status,
                        workspace_scope=eff_scope,
                        definition_resolution=eff_def_res,
                    )
                )
            elif has_unknown_def and eff_scope not in (
                str(WorkspaceScope.FOREIGN_TREE),
                str(WorkspaceScope.SNAPSHOT_ISOLATED),
            ):
                _add_unknown(
                    UnknownCoverageRecord(
                        act_id=act.act_id,
                        target_kind="test",
                        target_id=case.nodeid,
                        reason="unknown_definition",
                        input_completeness=eff_comp,
                        framework=framework,
                        file_path=None,
                        last_status=case.status,
                        workspace_scope=eff_scope,
                        definition_resolution=str(DefinitionResolution.UNKNOWN),
                    )
                )

            norm_case_fp = _safe_relpath(case.file_path) if case.file_path else None
            if norm_case_fp is not None:
                in_trunk = norm_case_fp in trunk_path_set
                in_trunk_dir = (
                    in_trunk
                    or ("/" not in norm_case_fp)
                    or (parent_path(norm_case_fp) in trunk_dir_set)
                )
            else:
                in_trunk = False
                in_trunk_dir = True

            # Surface any coverage-shrinking partial failure override immediately without dropping
            # incumbent drift detection below.
            if state.failed_override_act is not None and state.failed_override_case is not None:
                f_act = state.failed_override_act
                f_case = state.failed_override_case
                f_inputs, _, _, f_comp = self._resolve_test_case_inputs(f_act, f_case)
                f_scope = f_case.workspace_scope or f_act.workspace_scope
                f_def = (
                    f_case.definition_resolution
                    if f_case.definition_resolution is not None
                    else (str(DefinitionResolution.UNKNOWN) if f_case.file_path is None else None)
                )
                failed_tests.append(
                    FailedTestRecord(
                        act_id=f_act.act_id,
                        framework=framework,
                        nodeid=f_case.nodeid,
                        status=f_case.status,
                        message_head=f_case.message_head,
                        file_path=f_case.file_path or case.file_path,
                        via_paths=tuple(sorted(set(f_inputs) | set(active_inputs))),
                        in_trunk=in_trunk,
                        in_trunk_dir=in_trunk_dir,
                        definition_resolution=f_def,
                        workspace_scope=f_scope,
                        input_completeness=f_comp,
                        latest_attempt=latest_ref,
                        last_trusted_evidence=trusted_ref,
                        selection_reason="partial_coverage_shrunk_fail_override",
                        retained_over=ret_over,
                        verification_conditions=cond_key,
                    )
                )

            narrow_key = norm_case_fp if unknown_reason == "unseparated_compound" else None
            if case.scope == "build":
                narrow_key = case.nodeid
            cache_key = (act.act_id, case.test_group, narrow_key)
            if cache_key not in act_cache:
                act_cache[cache_key] = self._activity_staleness_detail(
                    act,
                    live,
                    stale_artifacts,
                    known_paths=known_paths,
                    test_group=case.test_group,
                    test_ended_ns=case.test_ended_ns,
                    resolved_inputs=active_inputs,
                    version_meta=eff_version_meta,
                    policy=eff_policy,
                )
            direct, via, _roots = act_cache[cache_key]
            filtered_direct = tuple(
                d
                for d in direct
                if self._keep_test_input_drift(
                    d,
                    case_file_path=norm_case_fp,
                    active_inputs=active_inputs,
                    live=live,
                    trunk_paths=trunk_path_set,
                    trunk_dirs=trunk_dir_set,
                    policy=eff_policy,
                )
            )
            has_drift = bool(filtered_direct or via)
            case_direct: tuple[InputDrift, ...] = ()
            case_via: tuple[str, ...] = ()
            case_roots: tuple[InputDrift, ...] = ()
            siblings = self._sibling_case_files(act, case)
            if has_drift:
                filtered_roots = _build_case_roots(filtered_direct, via)
                drift_paths = {d.input_path for d in (filtered_direct if filtered_direct else filtered_roots)}
                if self._case_matches_paths(act, case, drift_paths):
                    if siblings:
                        case_direct = tuple(d for d in filtered_direct if d.input_path not in siblings)
                        case_via = tuple(p for p in via if p not in siblings)
                        case_roots = _build_case_roots(case_direct, case_via)
                    else:
                        case_direct, case_via, case_roots = filtered_direct, via, filtered_roots

            if case_direct or case_via:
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
                        in_trunk=in_trunk,
                        in_trunk_dir=in_trunk_dir,
                        definition_resolution=eff_def_res,
                        latest_attempt=latest_ref,
                        last_trusted_evidence=trusted_ref,
                        selection_reason=sel_reason,
                        retained_over=ret_over,
                        verification_conditions=cond_key,
                    )
                )
            elif case.status in (TestCaseStatus.FAIL, TestCaseStatus.ERROR):
                if state.failed_override_act is None:
                    failed_tests.append(
                        FailedTestRecord(
                            act_id=act.act_id,
                            framework=framework,
                            nodeid=case.nodeid,
                            status=case.status,
                            message_head=case.message_head,
                            file_path=case.file_path,
                            via_paths=tuple(
                                sorted(
                                    p for p in active_inputs if not eff_policy.is_shared(p) and p not in siblings
                                )
                            ),
                            in_trunk=in_trunk,
                            in_trunk_dir=in_trunk_dir,
                            definition_resolution=eff_def_res,
                            workspace_scope=eff_scope,
                            input_completeness=eff_comp,
                            latest_attempt=latest_ref,
                            last_trusted_evidence=trusted_ref,
                            selection_reason=sel_reason,
                            retained_over=ret_over,
                            verification_conditions=cond_key,
                        )
                    )
            elif (
                case.status == TestCaseStatus.PASS
                and not is_unknown
                and not has_unknown_def
                and case.scope != "build"
                and state.failed_override_act is None
            ):
                fresh_tests.append(
                    DependentTest(
                        act_id=act.act_id,
                        framework=framework,
                        nodeid=case.nodeid,
                        status=case.status,
                        message_head=case.message_head,
                        file_path=case.file_path,
                        via_paths=tuple(
                            sorted(p for p in active_inputs if not eff_policy.is_shared(p) and p not in siblings)
                        ),
                        definition_resolution=eff_def_res,
                        latest_attempt=latest_ref,
                        last_trusted_evidence=trusted_ref,
                        selection_reason=sel_reason,
                        retained_over=ret_over,
                        verification_conditions=cond_key,
                    )
                )

        stale_tests.sort(key=lambda t: (t.scope_rank, t.nodeid, t.framework, t.verification_conditions or "", t.act_id))
        failed_tests.sort(key=lambda t: (t.scope_rank, t.nodeid, t.framework, t.verification_conditions or "", t.act_id))
        fresh_tests.sort(key=lambda t: (t.nodeid, t.framework, t.verification_conditions or "", t.act_id))
        unknown_coverage.sort(key=lambda u: (u.target_kind, u.target_id, u.act_id))
        return stale_tests, failed_tests, fresh_tests, unknown_coverage

    def _compute_stale_tests(
        self,
        live: dict[str, LiveFileNode],
        activities: dict[str, _ActivityInfo],
        producers: dict[str, _ActivityInfo],
        stale_artifacts: dict[str, StaleArtifactDetail],
        known_paths: set[str] | None = None,
        trunk_paths: set[str] | None = None,
        trunk_dirs: set[str] | None = None,
        policy: PolicyEngine | None = None,
        version_meta: dict[int, tuple[str | None, int]] | None = None,
    ) -> tuple[list[StaleTestRecord], list[UnknownCoverageRecord]]:
        ctx = _GraphState(
            live=live,
            activities=activities,
            producers=producers,
            producer_candidates={},
            known_paths=known_paths or set(live),
            trunk_paths=trunk_paths or set(),
            trunk_dirs=trunk_dirs if trunk_dirs is not None else {"/"},
            enclosing_in_flight_act_id=None,
            policy=policy if policy is not None else self.store.resolve_policy(self.session),
            version_meta=version_meta if version_meta is not None else {},
            published_min_pub={},
            max_pub=0,
            merge_parents={},
            version_previous={},
        )
        stale_tests, _, _, unknown_coverage = self._evaluate_test_targets(ctx, stale_artifacts)
        return stale_tests, unknown_coverage

    def _evaluate_session(
        self,
        *,
        active_trace: ActiveTraceEntry | None = None,
        attempt_id: str | None = None,
        collect_decisions: bool = False,
    ) -> _SessionEvaluation:
        """Compute one canonical session evaluation shared across `analyze`, `impact`, `check`, and `show`."""
        ctx = self._load_graph_context(active_trace=active_trace, attempt_id=attempt_id)
        stale_artifacts_map = self._compute_stale_artifacts(
            ctx.live,
            ctx.producers,
            known_paths=ctx.known_paths,
            trunk_paths=ctx.trunk_paths,
            trunk_dirs=ctx.trunk_dirs,
            policy=ctx.policy,
            version_meta=ctx.version_meta,
        )
        ambig_acts_by_path = self._visible_distinct_producer_acts_by_path(ctx)
        ambiguous_artifacts_map = self._compute_ambiguous_artifacts(
            ctx,
            stale_artifacts_map,
            distinct_acts_by_path=ambig_acts_by_path,
        )
        artifact_unknown = self._compute_artifact_unknown_coverage(ctx)
        decision_log: list[_TestDecisionRecord] | None = [] if collect_decisions else None
        resolved_targets = self._resolve_test_targets(ctx, stale_artifacts_map, decision_log=decision_log)
        stale_tests, failed_tests, fresh_tests, test_unknown = self._evaluate_test_targets(
            ctx,
            stale_artifacts_map,
            resolved_targets=resolved_targets,
        )
        # A successful build is not a passed test. If it later drifts, retain
        # the evidence for active inspection without emitting a duplicate test alert.
        changed_builds = []
        stale_keys: set[tuple[str, str, str | None]] = set()
        unhealthy_build_targets: set[tuple[str, str]] = {
            (ft.framework, ft.nodeid) for ft in failed_tests
        }
        for record in stale_tests:
            key = (record.framework, record.nodeid, record.verification_conditions)
            case = resolved_targets[key].governing_case
            if case.scope == "build":
                unhealthy_build_targets.add((record.framework, record.nodeid))
                if case.status == TestCaseStatus.PASS:
                    stale_keys.add(key)
                    changed_builds.append(record)
        if stale_keys:
            stale_tests = [
                t for t in stale_tests if (t.framework, t.nodeid, t.verification_conditions) not in stale_keys
            ]
        builds_without_tests = len(
            {
                (key[0], key[1])
                for key, state in resolved_targets.items()
                if key not in stale_keys
                and (key[0], key[1]) not in unhealthy_build_targets
                and state.governing_case.scope == "build"
                and state.governing_case.status == TestCaseStatus.PASS
                and state.governing_case.verification
                and state.governing_case.verification.execution == "no_test_files"
            }
        )
        artifact_unknown_paths = {u.target_id for u in artifact_unknown}
        verified_artifact_paths = sorted(
            art_path
            for art_path in ctx.producers
            if art_path in ctx.live
            and art_path not in stale_artifacts_map
            and art_path not in ambiguous_artifacts_map
            and art_path not in artifact_unknown_paths
        )
        return _SessionEvaluation(
            ctx=ctx,
            stale_artifacts_map=stale_artifacts_map,
            ambiguous_artifacts_map=ambiguous_artifacts_map,
            ambig_acts_by_path=ambig_acts_by_path,
            artifact_unknown=artifact_unknown,
            resolved_targets=resolved_targets,
            changed_builds=changed_builds,
            builds_without_tests=builds_without_tests,
            stale_tests=stale_tests,
            failed_tests=failed_tests,
            fresh_tests=fresh_tests,
            test_unknown=test_unknown,
            verified_artifact_paths=verified_artifact_paths,
            decision_log=decision_log if decision_log is not None else [],
        )

    def _staleness_report_from_eval(self, ev: _SessionEvaluation) -> StalenessReport:
        ordered_artifacts = tuple(
            sorted(ev.stale_artifacts_map.values(), key=lambda a: (a.scope_rank, a.artifact_path))
        )
        ordered_ambiguous = tuple(
            sorted(ev.ambiguous_artifacts_map.values(), key=lambda a: (a.scope_rank, a.artifact_path))
        )
        all_unknown = tuple(
            sorted(
                [*ev.artifact_unknown, *ev.test_unknown],
                key=lambda u: (u.target_kind, u.target_id, u.act_id),
            )
        )
        ver_a = len(ev.verified_artifact_paths)
        ver_t = len(ev.fresh_tests)
        builds_without_tests = ev.builds_without_tests
        has_verified_clean_target = ver_a > 0 or ver_t > 0
        if ev.failed_tests:
            cov_status = str(CoverageStatus.FAILED)
        elif (
            ordered_artifacts
            or ev.stale_tests
            or ev.changed_builds
            or any(a.has_stale_candidate for a in ordered_ambiguous)
        ):
            cov_status = str(CoverageStatus.STALE)
        elif all_unknown:
            cov_status = str(CoverageStatus.PARTIAL if has_verified_clean_target else CoverageStatus.UNKNOWN)
        elif ordered_ambiguous:
            cov_status = str(CoverageStatus.PARTIAL)
        elif has_verified_clean_target:
            cov_status = str(CoverageStatus.VERIFIED_CLEAN)
        else:
            cov_status = str(CoverageStatus.UNVERIFIED)
        has_results = bool(
            ordered_artifacts
            or ev.stale_tests
            or ev.failed_tests
            or ordered_ambiguous
            or has_verified_clean_target
            or builds_without_tests
        )
        return StalenessReport(
            session_id=self.session,
            stale_artifacts=ordered_artifacts,
            stale_tests=tuple(ev.stale_tests),
            enclosing_in_flight_act_id=ev.ctx.enclosing_in_flight_act_id,
            unknown_coverage=all_unknown,
            ambiguous_artifacts=ordered_ambiguous,
            failed_tests=tuple(ev.failed_tests),
            coverage_status=cov_status,
            verified_artifact_count=ver_a,
            verified_test_count=ver_t,
            changed_builds=tuple(ev.changed_builds),
            builds_without_tests=builds_without_tests,
            empty_reason=_coverage_empty_reason(cov_status, has_results=has_results),
        )

    def analyze(
        self,
        *,
        active_trace: ActiveTraceEntry | None = None,
        attempt_id: str | None = None,
    ) -> StalenessReport:
        """Return full non-blocking `STALE ARTIFACTS`, `STALE TESTS`, `FAILED TESTS`, and coverage status."""
        ev = self._evaluate_session(active_trace=active_trace, attempt_id=attempt_id)
        return self._staleness_report_from_eval(ev)

    def _resolve_target_paths(self, paths: Sequence[str], *, cwd: str = ".") -> tuple[str, ...]:
        if not paths:
            policy = self.store.resolve_policy(self.session)
            drafts = [*self.store.drafts(self.session), *self.pending.values()]
            return tuple(
                sorted(
                    {
                        str(d["path"])
                        for d in drafts
                        if d["path"] != "/"
                        and not policy.is_shared(
                            str(d["path"]),
                            mode=(int(d["mode"]) if int(d["mode"]) else (stat.S_IFREG | 0o644)),
                        )
                    }
                )
            )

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

    def _deleted_intermediate_reaches_closure(
        self,
        start_path: str,
        start_vid: int,
        closure_paths: set[str],
        hist_producers: Mapping[tuple[str, int], Sequence[_ActivityInfo]],
        *,
        policy: PolicyEngine,
        cache: dict[tuple[str, int], bool],
    ) -> bool:
        """Return True iff deleted intermediate `(start_path, start_vid)` was built from `closure_paths`."""
        key = (start_path, start_vid)
        cached = cache.get(key)
        if cached is not None:
            return cached
        visited: set[tuple[str, int]] = {key}
        stack: list[tuple[str, int]] = [key]
        while stack:
            cur_path, cur_vid = stack.pop()
            for h_act in hist_producers.get((cur_path, cur_vid), ()):
                for in_path, (in_vid, _, _, _) in _causal_read_items_for_artifact(h_act, cur_path):
                    if policy.is_shared(in_path):
                        continue
                    if in_path in closure_paths:
                        cache[key] = True
                        return True
                    nxt = (in_path, in_vid)
                    if nxt not in visited and nxt in hist_producers:
                        visited.add(nxt)
                        stack.append(nxt)
        cache[key] = False
        return False

    def _impact_from_eval(
        self,
        ev: _SessionEvaluation,
        paths: Sequence[str] = (),
        *,
        cwd: str = ".",
    ) -> ImpactReport:
        """Compute path-scoped `ImpactReport` from an already-evaluated session snapshot."""
        ctx = ev.ctx
        live = ctx.live
        activities = ctx.activities
        producers = ctx.producers
        known_paths = ctx.known_paths
        enclosing_act_id = ctx.enclosing_in_flight_act_id
        policy = ctx.policy
        version_meta = ctx.version_meta

        stale_artifacts_map = ev.stale_artifacts_map
        ambig_acts_by_path = ev.ambig_acts_by_path
        ambiguous_artifacts_map = ev.ambiguous_artifacts_map
        all_artifact_unknown = ev.artifact_unknown
        resolved_targets = ev.resolved_targets
        all_stale_tests = ev.stale_tests
        all_failed_tests = ev.failed_tests
        all_fresh_tests = ev.fresh_tests
        all_unknown_coverage = sorted(
            [*ev.artifact_unknown, *ev.test_unknown],
            key=lambda u: (u.target_kind, u.target_id, u.act_id),
        )
        targets = self._resolve_target_paths(paths, cwd=cwd)

        if not paths and not targets:
            # No explicit paths and no local drafts: return global session staleness + verified scope.
            global_fresh_artifacts = tuple(
                DependentArtifact(
                    artifact_path=art_path,
                    artifact_version=live[art_path].version,
                    artifact_tier=live[art_path].tier,
                    producer_act_id=producers[art_path].act_id,
                    producer_cmd=producers[art_path].cmd,
                    via_paths=(),
                    is_draft=live[art_path].is_draft,
                )
                for art_path in ev.verified_artifact_paths
            )
            builds_without_tests = ev.builds_without_tests
            has_global_verified = bool(global_fresh_artifacts) or bool(all_fresh_tests)
            if all_failed_tests:
                global_cov = str(CoverageStatus.FAILED)
            elif (
                stale_artifacts_map
                or all_stale_tests
                or ev.changed_builds
                or any(a.has_stale_candidate for a in ambiguous_artifacts_map.values())
            ):
                global_cov = str(CoverageStatus.STALE)
            elif all_unknown_coverage:
                global_cov = str(CoverageStatus.PARTIAL if has_global_verified else CoverageStatus.UNKNOWN)
            elif ambiguous_artifacts_map:
                global_cov = str(CoverageStatus.PARTIAL)
            elif has_global_verified:
                global_cov = str(CoverageStatus.VERIFIED_CLEAN)
            else:
                global_cov = str(CoverageStatus.UNVERIFIED)
            has_results = bool(
                stale_artifacts_map
                or global_fresh_artifacts
                or all_stale_tests
                or ev.changed_builds
                or all_fresh_tests
                or builds_without_tests
                or all_failed_tests
                or ambiguous_artifacts_map
            )
            return ImpactReport(
                session_id=self.session,
                target_paths=(),
                changed_builds=tuple(ev.changed_builds),
                builds_without_tests=builds_without_tests,
                stale_artifacts=tuple(
                    sorted(stale_artifacts_map.values(), key=lambda a: (a.scope_rank, a.artifact_path))
                ),
                fresh_artifacts=global_fresh_artifacts,
                stale_tests=tuple(all_stale_tests),
                fresh_tests=tuple(all_fresh_tests),
                enclosing_in_flight_act_id=enclosing_act_id,
                unknown_coverage=tuple(all_unknown_coverage),
                ambiguous_artifacts=tuple(
                    sorted(ambiguous_artifacts_map.values(), key=lambda a: (a.scope_rank, a.artifact_path))
                ),
                failed_tests=tuple(all_failed_tests),
                coverage_status=global_cov,
                empty_reason=_coverage_empty_reason(global_cov, has_results=has_results),
            )

        target_set = set(targets)

        # Lazily index historical producers by exact `(path, version_id)` ONLY if any live artifact
        # directly depends on a currently-deleted input (retains downstream risk across deleted
        # intermediates without ever re-surfacing the deleted intermediate itself).
        has_deleted_ref = any(
            in_path not in live
            for art_path, prod_act in producers.items()
            for in_path, _ in _causal_read_items_for_artifact(prod_act, art_path)
        )
        hist_producers: dict[tuple[str, int], list[_ActivityInfo]] = {}
        if has_deleted_ref:
            for h_act in activities.values():
                for wpath, (wvid, _, _, _) in h_act.writes.items():
                    if h_act.session_id != self.session:
                        vis = self._producer_input_visibility_level(
                            h_act,
                            wpath,
                            live=live,
                            known_paths=known_paths,
                            version_meta=version_meta,
                            policy=policy,
                            published_min_pub=ctx.published_min_pub,
                            max_pub=ctx.max_pub,
                        )
                        if vis < 2:
                            continue
                    hist_producers.setdefault((wpath, wvid), []).append(h_act)

        # Build forward dependency closure from `target_set` across live artifact producers
        # (including all visible distinct-input producer candidates and version-exact deleted intermediates).
        closure_paths: set[str] = set(target_set)
        artifact_via: dict[str, set[str]] = {}
        primary_matched_artifacts: set[str] = set()
        changed = True
        while changed:
            changed = False
            del_cache: dict[tuple[str, int], bool] = {}
            for art_path, prod_act in sorted(producers.items()):
                matching_inputs: set[str] = set()
                primary_hit = False
                for in_path, (in_vid, _, _, _) in _causal_read_items_for_artifact(prod_act, art_path):
                    if policy.is_shared(in_path):
                        continue
                    if in_path in closure_paths or (
                        in_path not in live
                        and hist_producers
                        and self._deleted_intermediate_reaches_closure(
                            in_path,
                            in_vid,
                            closure_paths,
                            hist_producers,
                            policy=policy,
                            cache=del_cache,
                        )
                    ):
                        matching_inputs.add(in_path)
                        primary_hit = True

                for cand_act in ambig_acts_by_path.get(art_path, ()):
                    if cand_act.act_id == prod_act.act_id:
                        continue
                    for in_path, (in_vid, _, _, _) in _causal_read_items_for_artifact(cand_act, art_path):
                        if policy.is_shared(in_path):
                            continue
                        if in_path in closure_paths or (
                            in_path not in live
                            and hist_producers
                            and self._deleted_intermediate_reaches_closure(
                                in_path,
                                in_vid,
                                closure_paths,
                                hist_producers,
                                policy=policy,
                                cache=del_cache,
                            )
                        ):
                            matching_inputs.add(in_path)

                if primary_hit:
                    primary_matched_artifacts.add(art_path)
                if matching_inputs:
                    prev_via = artifact_via.setdefault(art_path, set())
                    if not matching_inputs.issubset(prev_via):
                        prev_via.update(matching_inputs)
                        changed = True
                    if art_path not in closure_paths:
                        closure_paths.add(art_path)
                        changed = True

        # Select impacted stale, ambiguous, and fresh artifacts.
        impacted_stale_artifacts: list[StaleArtifactDetail] = []
        impacted_fresh_artifacts: list[DependentArtifact] = []
        impacted_ambiguous_artifacts: list[AmbiguousArtifactDetail] = []

        # Include any queried live tracked artifact itself (fresh, stale, or ambiguous), plus downstream closure.
        candidate_artifact_paths = sorted(
            set(artifact_via)
            | (target_set & set(producers))
            | (target_set & set(stale_artifacts_map))
            | (target_set & set(ambiguous_artifacts_map))
        )
        for art_path in candidate_artifact_paths:
            stale_detail = stale_artifacts_map.get(art_path)
            ambig_detail = ambiguous_artifacts_map.get(art_path)
            if ambig_detail is not None:
                impacted_ambiguous_artifacts.append(ambig_detail)
            if stale_detail is not None:
                impacted_stale_artifacts.append(stale_detail)
            elif art_path in producers and art_path in live:
                # Never falsely classify an ambiguous artifact as fresh when matched solely via an
                # alternate candidate producer (or when queried directly while ambiguous).
                if ambig_detail is not None and (
                    art_path not in primary_matched_artifacts and art_path not in target_set
                ):
                    continue
                if ambig_detail is not None and ambig_detail.has_stale_candidate and art_path in target_set:
                    continue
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
                        is_draft=node.is_draft,
                    )
                )

        # Select impacted stale, failed, and fresh resolved test cases (per (framework, nodeid, condition_slot)).
        all_targets_retired = bool(targets) and all(
            (p not in live) and (p in known_paths) for p in targets
        )
        stale_test_by_key = {(st.framework, st.nodeid, st.verification_conditions): st for st in all_stale_tests}
        failed_test_by_key = {(ft.framework, ft.nodeid, ft.verification_conditions): ft for ft in all_failed_tests}
        impacted_stale_tests: list[StaleTestRecord] = []
        impacted_failed_tests: list[FailedTestRecord] = []
        impacted_fresh_tests: list[DependentTest] = []
        impacted_builds: list[StaleTestRecord] = []
        changed_by_key = {(t.framework, t.nodeid, t.verification_conditions): t for t in ev.changed_builds}
        clean_no_test_builds: set[tuple[str, str]] = set()
        unhealthy_impacted_builds: set[tuple[str, str]] = set()
        impacted_unknown: list[UnknownCoverageRecord] = [
            u
            for u in all_artifact_unknown
            if u.target_id in closure_paths or u.target_id in target_set
        ]
        seen_impacted_unknown: set[tuple[str, str, str, str]] = {
            (u.act_id, u.target_kind, u.target_id, u.reason) for u in impacted_unknown
        }

        def _add_impacted_unknown(rec: UnknownCoverageRecord) -> None:
            uk = (rec.act_id, rec.target_kind, rec.target_id, rec.reason)
            if uk not in seen_impacted_unknown:
                seen_impacted_unknown.add(uk)
                impacted_unknown.append(rec)

        for (framework, nodeid, cond_key), state in sorted(
            resolved_targets.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2] or "")
        ):
            act = state.governing_act
            case = state.governing_case
            case_inputs, is_unknown, unknown_reason, eff_comp = self._resolve_test_case_inputs(act, case)
            eff_scope = case.workspace_scope or act.workspace_scope
            has_unknown_def = case.scope != "build" and (
                case.file_path is None or case.definition_resolution == str(DefinitionResolution.UNKNOWN)
            )
            eff_def_res = (
                case.definition_resolution
                if case.definition_resolution is not None
                else (str(DefinitionResolution.UNKNOWN) if case.file_path is None else None)
            )
            norm_fp = _safe_relpath(case.file_path) if case.file_path else None
            if is_unknown and unknown_reason is not None:
                touches_target = (
                    (norm_fp is not None and norm_fp in closure_paths)
                    or any(p in closure_paths for p in act.reads)
                    or (
                        not all_targets_retired
                        and unknown_reason in ("unobserved_inputs", "legacy_missing_evidence")
                    )
                )
                if touches_target:
                    _add_impacted_unknown(
                        UnknownCoverageRecord(
                            act_id=act.act_id,
                            target_kind="test",
                            target_id=case.nodeid,
                            reason=unknown_reason,
                            input_completeness=eff_comp,
                            framework=framework,
                            file_path=case.file_path,
                            last_status=case.status,
                            workspace_scope=eff_scope,
                            definition_resolution=eff_def_res,
                        )
                    )
            elif has_unknown_def and eff_scope not in (
                str(WorkspaceScope.FOREIGN_TREE),
                str(WorkspaceScope.SNAPSHOT_ISOLATED),
            ):
                touches_target = any(p in closure_paths for p in case_inputs) or any(
                    p in closure_paths for p in act.reads
                )
                if touches_target:
                    _add_impacted_unknown(
                        UnknownCoverageRecord(
                            act_id=act.act_id,
                            target_kind="test",
                            target_id=case.nodeid,
                            reason="unknown_definition",
                            input_completeness=eff_comp,
                            framework=framework,
                            file_path=None,
                            last_status=case.status,
                            workspace_scope=eff_scope,
                            definition_resolution=str(DefinitionResolution.UNKNOWN),
                        )
                    )
            matched_reads = sorted(p for p in case_inputs if p in closure_paths and not policy.is_shared(p))
            if not matched_reads and norm_fp is not None and norm_fp in closure_paths and not is_unknown:
                matched_reads = [norm_fp]
            if not matched_reads:
                continue
            if not self._case_matches_paths(act, case, set(matched_reads)):
                continue
            siblings = self._sibling_case_files(act, case)
            if siblings:
                matched_reads = [p for p in matched_reads if p not in siblings]
                if not matched_reads:
                    continue

            for extra_u in state.extra_unknown_records:
                _add_impacted_unknown(extra_u)

            latest_ref = self._make_evidence_ref(state.latest_attempt_act, state.latest_attempt_case)
            trusted_ref = (
                self._make_evidence_ref(state.last_trusted_act, state.last_trusted_case)
                if state.last_trusted_act is not None and state.last_trusted_case is not None
                else None
            )
            sel_reason = state.selection_reason
            ret_over = tuple(dict(r) for r in state.retained_over)
            t_key = (framework, nodeid, cond_key)
            st = stale_test_by_key.get(t_key)
            ft = failed_test_by_key.get(t_key)
            if ft is not None:
                if case.scope == "build":
                    unhealthy_impacted_builds.add((framework, nodeid))
                impacted_failed_tests.append(
                    FailedTestRecord(
                        act_id=ft.act_id,
                        framework=ft.framework,
                        nodeid=ft.nodeid,
                        status=ft.status,
                        message_head=ft.message_head,
                        file_path=ft.file_path,
                        via_paths=tuple(matched_reads),
                        in_trunk=ft.in_trunk,
                        in_trunk_dir=ft.in_trunk_dir,
                        definition_resolution=ft.definition_resolution,
                        workspace_scope=ft.workspace_scope,
                        input_completeness=ft.input_completeness,
                        latest_attempt=ft.latest_attempt,
                        last_trusted_evidence=ft.last_trusted_evidence,
                        selection_reason=ft.selection_reason,
                        retained_over=ft.retained_over,
                        verification_conditions=ft.verification_conditions,
                    )
                )
            if st is not None:
                if case.scope == "build":
                    unhealthy_impacted_builds.add((framework, nodeid))
                impacted_stale_tests.append(st)
            elif case.scope == "build":
                if t_key in changed_by_key:
                    unhealthy_impacted_builds.add((framework, nodeid))
                    impacted_builds.append(changed_by_key[t_key])
                elif not ft and case.verification and case.verification.execution == "no_test_files":
                    clean_no_test_builds.add((framework, nodeid))
                continue
            elif ft is not None:
                impacted_fresh_tests.append(
                    DependentTest(
                        act_id=ft.act_id,
                        framework=framework,
                        nodeid=ft.nodeid,
                        status=ft.status,
                        message_head=ft.message_head,
                        file_path=ft.file_path,
                        via_paths=tuple(matched_reads),
                        definition_resolution=ft.definition_resolution,
                        latest_attempt=latest_ref,
                        last_trusted_evidence=trusted_ref,
                        session_id=act.session_id,
                        author_label=ctx.session_labels.get(act.session_id),
                        peer_verified=(act.session_id != self.session),
                        selection_reason=ft.selection_reason,
                        retained_over=ft.retained_over,
                        verification_conditions=ft.verification_conditions,
                    )
                )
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
                        definition_resolution=eff_def_res,
                        latest_attempt=latest_ref,
                        last_trusted_evidence=trusted_ref,
                        session_id=act.session_id,
                        author_label=ctx.session_labels.get(act.session_id),
                        peer_verified=(act.session_id != self.session),
                        selection_reason=sel_reason,
                        retained_over=ret_over,
                        verification_conditions=cond_key,
                    )
                )

        builds_without_tests = len(clean_no_test_builds - unhealthy_impacted_builds)
        impacted_stale_artifacts.sort(key=lambda a: (a.scope_rank, a.artifact_path))
        impacted_ambiguous_artifacts.sort(key=lambda a: (a.scope_rank, a.artifact_path))
        impacted_stale_tests.sort(
            key=lambda t: (t.scope_rank, t.nodeid, t.framework, t.verification_conditions or "", t.act_id)
        )
        impacted_failed_tests.sort(
            key=lambda t: (t.scope_rank, t.nodeid, t.framework, t.verification_conditions or "", t.act_id)
        )
        impacted_unknown.sort(key=lambda u: (u.target_kind, u.target_id, u.act_id))

        has_verified_clean = bool(impacted_fresh_artifacts) or any(
            t.status == TestCaseStatus.PASS for t in impacted_fresh_tests
        )
        if impacted_failed_tests:
            cov_status = str(CoverageStatus.FAILED)
        elif (
            impacted_stale_artifacts
            or impacted_stale_tests
            or impacted_builds
            or any(a.has_stale_candidate for a in impacted_ambiguous_artifacts)
        ):
            cov_status = str(CoverageStatus.STALE)
        elif impacted_unknown:
            cov_status = str(CoverageStatus.PARTIAL if has_verified_clean else CoverageStatus.UNKNOWN)
        elif impacted_ambiguous_artifacts:
            cov_status = str(CoverageStatus.PARTIAL)
        elif has_verified_clean:
            cov_status = str(CoverageStatus.VERIFIED_CLEAN)
        elif all_targets_retired:
            cov_status = str(CoverageStatus.RETIRED)
        else:
            cov_status = str(CoverageStatus.UNVERIFIED)

        has_results = bool(
            impacted_stale_artifacts
            or impacted_fresh_artifacts
            or impacted_stale_tests
            or impacted_builds
            or impacted_fresh_tests
            or builds_without_tests
            or impacted_failed_tests
            or impacted_ambiguous_artifacts
        )
        return ImpactReport(
            session_id=self.session,
            target_paths=targets,
            changed_builds=tuple(impacted_builds),
            builds_without_tests=builds_without_tests,
            stale_artifacts=tuple(impacted_stale_artifacts),
            fresh_artifacts=tuple(impacted_fresh_artifacts),
            stale_tests=tuple(impacted_stale_tests),
            fresh_tests=tuple(impacted_fresh_tests),
            enclosing_in_flight_act_id=enclosing_act_id,
            unknown_coverage=tuple(impacted_unknown),
            ambiguous_artifacts=tuple(impacted_ambiguous_artifacts),
            failed_tests=tuple(impacted_failed_tests),
            coverage_status=cov_status,
            empty_reason=_coverage_empty_reason(cov_status, has_results=has_results),
        )

    def impact(
        self,
        paths: Sequence[str] = (),
        *,
        cwd: str = ".",
        active_trace: ActiveTraceEntry | None = None,
        attempt_id: str | None = None,
    ) -> ImpactReport:
        """Compute impacted stale & fresh artifacts and test cases for `paths` (or current drafts)."""
        ev = self._evaluate_session(active_trace=active_trace, attempt_id=attempt_id)
        return self._impact_from_eval(ev, paths, cwd=cwd)

    def _build_governing_test_evidence_dict(
        self,
        framework: str,
        cond_key: str | None,
        state: _TargetTestState,
        ev: _SessionEvaluation,
        stale_test_by_key: Mapping[tuple[str, str, str | None], StaleTestRecord],
        failed_test_by_key: Mapping[tuple[str, str, str | None], FailedTestRecord],
    ) -> dict[str, Any]:
        act = state.governing_act
        case = state.governing_case
        causal_inputs, is_unknown, unknown_reason, eff_comp = self._effective_causal_inputs_for_case(
            act, case, policy=ev.ctx.policy
        )
        eff_scope = case.workspace_scope or act.workspace_scope
        has_unknown_def = case.scope != "build" and (
            case.file_path is None or case.definition_resolution == str(DefinitionResolution.UNKNOWN)
        )
        eff_def_res = (
            case.definition_resolution
            if case.definition_resolution is not None
            else (str(DefinitionResolution.UNKNOWN) if case.file_path is None else None)
        )
        key = (framework, case.nodeid, cond_key)
        st = stale_test_by_key.get(key)
        ft = failed_test_by_key.get(key)
        unknown_reasons: list[str] = []
        if is_unknown and unknown_reason is not None:
            unknown_reasons.append(unknown_reason)
        elif has_unknown_def:
            unknown_reasons.append("unknown_definition")
        for extra_u in state.extra_unknown_records:
            if extra_u.reason not in unknown_reasons:
                unknown_reasons.append(extra_u.reason)

        if ft is not None:
            cov = str(CoverageStatus.FAILED)
        elif st is not None:
            cov = str(CoverageStatus.STALE)
        elif unknown_reasons:
            cov = str(CoverageStatus.PARTIAL if (causal_inputs and not is_unknown) else CoverageStatus.UNKNOWN)
        elif case.status == TestCaseStatus.PASS:
            cov = str(CoverageStatus.VERIFIED_CLEAN)
        else:
            cov = str(CoverageStatus.UNVERIFIED)

        latest_ref = self._make_evidence_ref(state.latest_attempt_act, state.latest_attempt_case)
        trusted_ref = (
            self._make_evidence_ref(state.last_trusted_act, state.last_trusted_case)
            if state.last_trusted_act is not None and state.last_trusted_case is not None
            else None
        )
        entry: dict[str, Any] = {
            "act_id": act.act_id,
            "framework": framework,
            "nodeid": case.nodeid,
            "status": str(case.status),
            "file_path": case.file_path,
            "definition_resolution": eff_def_res,
            "workspace_scope": eff_scope,
            "input_completeness": eff_comp,
            "evidence_role": "governing",
            "coverage_status": cov,
            "selection_reason": state.selection_reason,
            "causal_inputs": causal_inputs,
            "latest_attempt": latest_ref.to_dict(),
        }
        entry.update(self._verification_detail(case))
        if trusted_ref is not None:
            entry["last_trusted_evidence"] = trusted_ref.to_dict()
        if state.retained_over:
            entry["retained_over"] = [dict(r) for r in state.retained_over]
        if unknown_reasons:
            entry["unknown_reasons"] = unknown_reasons
        if st is not None:
            entry["direct_drifts"] = [d.to_dict() for d in st.direct_drifts]
            entry["transitive_via"] = list(st.transitive_via)
            entry["root_drifts"] = [d.to_dict() for d in st.root_drifts]
        if ft is not None and ft.act_id != act.act_id:
            entry["failed_override_act_id"] = ft.act_id
        return entry

    @staticmethod
    def _verification_detail(case: TestCaseOutcome) -> dict[str, Any]:
        stage = (
            "build"
            if case.scope == "build"
            else "unknown"
            if case.scope == "suite" and not case.verification
            else "test"
        )
        return {
            "stage": stage,
            "test_group": case.test_group,
            "verification": case.verification.to_dict() if case.verification else None,
        }

    def inspect_activity(
        self,
        act_id: str,
        *,
        active_trace: ActiveTraceEntry | None = None,
        attempt_id: str | None = None,
    ) -> dict[str, Any]:
        """Reverse/detail evidence inspection for an activity `aN` using the unified session evaluation."""
        ev = self._evaluate_session(
            active_trace=active_trace,
            attempt_id=attempt_id,
            collect_decisions=True,
        )
        act = ev.ctx.activities.get(act_id)
        if act is None:
            return {"test_evaluations": [], "artifact_evaluations": []}

        stale_test_by_key = {
            (st.framework, st.nodeid, st.verification_conditions): st
            for st in (*ev.stale_tests, *ev.changed_builds)
        }
        failed_test_by_key = {(ft.framework, ft.nodeid, ft.verification_conditions): ft for ft in ev.failed_tests}
        artifact_unknown_by_path = {u.target_id: u for u in ev.artifact_unknown}

        test_evals: list[dict[str, Any]] = []
        seen_test_keys: set[tuple[str, str, str | None, str | None]] = set()

        # 1. Governing live test cases produced by this activity.
        for (framework, nodeid, cond_key), state in sorted(
            ev.resolved_targets.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2] or "")
        ):
            if state.governing_act.act_id == act_id:
                seen_test_keys.add((framework, nodeid, cond_key, state.governing_case.test_group))
                test_evals.append(
                    self._build_governing_test_evidence_dict(
                        framework, cond_key, state, ev, stale_test_by_key, failed_test_by_key
                    )
                )
            elif state.failed_override_act is not None and state.failed_override_act.act_id == act_id:
                f_case = state.failed_override_case
                assert f_case is not None
                seen_test_keys.add((framework, nodeid, cond_key, f_case.test_group))
                f_inputs, _, _, f_comp = self._effective_causal_inputs_for_case(act, f_case, policy=ev.ctx.policy)
                test_evals.append(
                    {
                        "act_id": act_id,
                        "framework": framework,
                        "nodeid": nodeid,
                        "status": str(f_case.status),
                        "file_path": f_case.file_path,
                        "definition_resolution": f_case.definition_resolution,
                        "workspace_scope": f_case.workspace_scope or act.workspace_scope,
                        "input_completeness": f_comp,
                        "evidence_role": "partial_override_fail",
                        "coverage_status": str(CoverageStatus.FAILED),
                        "selection_reason": "partial_coverage_shrunk_fail_override",
                        "governed_by": state.governing_act.act_id,
                        "causal_inputs": f_inputs,
                    }
                )

        # 2. Non-governing / superseded / retired test cases produced by this activity.
        for dec in ev.decision_log:
            if dec.act_id != act_id:
                continue
            key = (dec.framework, dec.nodeid, dec.condition_key)
            record = (*key, dec.case.test_group if dec.case else None)
            if record in seen_test_keys:
                continue
            seen_test_keys.add(record)
            cur_state = ev.resolved_targets.get(key)
            causal_inputs: list[dict[str, Any]] = []
            if dec.case is not None:
                causal_inputs, _, _, _ = self._effective_causal_inputs_for_case(
                    act, dec.case, policy=ev.ctx.policy
                )
            item: dict[str, Any] = {
                "act_id": act_id,
                "framework": dec.framework,
                "nodeid": dec.nodeid,
                "status": str(dec.status),
                "file_path": dec.file_path,
                "definition_resolution": dec.definition_resolution,
                "workspace_scope": dec.workspace_scope,
                "input_completeness": dec.input_completeness,
                "evidence_role": dec.role,
                "coverage_status": str(CoverageStatus.RETIRED) if dec.role == "retired" else "non_governing",
                "selection_reason": dec.reason,
                "causal_inputs": causal_inputs,
            }
            if dec.case:
                item.update(self._verification_detail(dec.case))
            if dec.superseded_by is not None:
                item["superseded_by"] = dec.superseded_by
            if cur_state is not None:
                item["governed_by"] = cur_state.governing_act.act_id
            test_evals.append(item)

        # 3. Artifact evaluations for tracked derived outputs written by this activity.
        artifact_evals: list[dict[str, Any]] = []
        policy = ev.ctx.policy
        for wpath, (wvid, wver, wtier, wis_draft) in sorted(act.writes.items()):
            live_node = ev.ctx.live.get(wpath)
            is_live_derived = live_node is not None and is_tracked_derived(
                live_node, policy, in_trunk=(wpath in ev.ctx.trunk_paths), store=self.store
            )
            is_hist_derived = (
                wpath in ev.ctx.producers
                or wpath in ev.ambiguous_artifacts_map
                or wtier == Tier.ARTIFACT
                or policy.is_derived(wpath)
            )
            if not (is_live_derived or is_hist_derived):
                continue
            causal_inputs = [
                _format_input_edge(in_path, in_entry)
                for in_path, in_entry in sorted(_causal_read_items_for_artifact(act, wpath))
                if not policy.is_shared(in_path)
            ]
            art_handle = wpath if wvid <= 0 else format_version_handle(wpath, wver, is_draft=wis_draft)
            amb = ev.ambiguous_artifacts_map.get(wpath)
            primary = ev.ctx.producers.get(wpath)
            art_item: dict[str, Any] = {
                "artifact_path": wpath,
                "artifact_handle": art_handle,
                "input_completeness": act.input_completeness,
                "causal_inputs": causal_inputs,
            }
            if live_node is None:
                art_item["evidence_role"] = "retired"
                art_item["coverage_status"] = str(CoverageStatus.RETIRED)
                art_item["selection_reason"] = "artifact_deleted_or_renamed"
            elif primary is not None and primary.act_id == act_id:
                art_item["evidence_role"] = "primary_producer"
                st_art = ev.stale_artifacts_map.get(wpath)
                unk_art = artifact_unknown_by_path.get(wpath)
                if st_art is not None:
                    art_item["coverage_status"] = str(CoverageStatus.STALE)
                    art_item["direct_drifts"] = [d.to_dict() for d in st_art.direct_drifts]
                    art_item["transitive_via"] = list(st_art.transitive_via)
                    art_item["root_drifts"] = [d.to_dict() for d in st_art.root_drifts]
                elif amb is not None:
                    art_item["coverage_status"] = (
                        str(CoverageStatus.STALE) if amb.has_stale_candidate else str(CoverageStatus.PARTIAL)
                    )
                    art_item["ambiguous_candidates"] = [c.act_id for c in amb.candidates]
                elif unk_art is not None:
                    art_item["coverage_status"] = str(CoverageStatus.PARTIAL)
                    art_item["unknown_reason"] = unk_art.reason
                else:
                    art_item["coverage_status"] = str(CoverageStatus.VERIFIED_CLEAN)
                art_item["selection_reason"] = (
                    "primary_producer_ambiguous_multi_source"
                    if amb is not None
                    else "primary_producer_selected"
                )
            elif amb is not None and any(c.act_id == act_id for c in amb.candidates):
                cand = next(c for c in amb.candidates if c.act_id == act_id)
                art_item["evidence_role"] = "ambiguous_candidate"
                art_item["coverage_status"] = (
                    str(CoverageStatus.STALE) if cand.is_stale else str(CoverageStatus.PARTIAL)
                )
                art_item["primary_act_id"] = amb.primary_act_id
                art_item["selection_reason"] = "byte_identical_distinct_inputs_candidate"
                if cand.direct_drifts:
                    art_item["direct_drifts"] = [d.to_dict() for d in cand.direct_drifts]
                if cand.transitive_via:
                    art_item["transitive_via"] = list(cand.transitive_via)
                if cand.root_drifts:
                    art_item["root_drifts"] = [d.to_dict() for d in cand.root_drifts]
            elif primary is not None:
                art_item["evidence_role"] = "superseded"
                art_item["coverage_status"] = "non_governing"
                art_item["primary_act_id"] = primary.act_id
                art_item["selection_reason"] = "superseded_by_newer_artifact_version"
            else:
                art_item["evidence_role"] = "retired"
                art_item["coverage_status"] = str(CoverageStatus.RETIRED)
                art_item["selection_reason"] = "artifact_recreated_new_incarnation"
            artifact_evals.append(art_item)

        return {
            "test_evaluations": test_evals,
            "artifact_evaluations": artifact_evals,
        }

    def inspect_path(
        self,
        path: str,
        version_id: int,
        *,
        active_trace: ActiveTraceEntry | None = None,
        attempt_id: str | None = None,
    ) -> dict[str, Any]:
        """Unified reverse-evidence & impact inspection for `pf show <path[@vN]>` in a single graph pass."""
        norm = _safe_relpath(path)
        if not norm:
            return {}
        with self.store.read_transaction():
            has_any_act = self.store.db.execute("SELECT 1 FROM activities LIMIT 1").fetchone() is not None
        if not has_any_act:
            with self.store.read_transaction():
                node_row = self.store.db.execute(
                    "SELECT version FROM nodes WHERE session = ? AND path = ?",
                    (self.session, norm),
                ).fetchone()
                chg_row = self.store.db.execute(
                    "SELECT version FROM changes WHERE session = ? AND path = ?",
                    (self.session, norm),
                ).fetchone()
            cur_vid = int(chg_row["version"]) if chg_row is not None else (int(node_row["version"]) if node_row is not None else None)
            if cur_vid == int(version_id):
                return {
                    "is_live_target": True,
                    "coverage_status": str(CoverageStatus.UNVERIFIED),
                    "empty_reason": "no_recorded_dependents",
                }
            return {"is_live_target": False}

        ev = self._evaluate_session(active_trace=active_trace, attempt_id=attempt_id)
        candidates, is_ambig, is_live_target = self._producer_candidates_for_version_in_ctx(
            ev.ctx,
            norm,
            version_id,
            stale_artifacts_map=ev.stale_artifacts_map,
        )
        out: dict[str, Any] = {"is_live_target": is_live_target}
        if candidates:
            out["producer_candidates"] = [c.to_dict() for c in candidates]
            out["producer_ambiguous"] = is_ambig

        if not is_live_target:
            return out

        # 1. Artifact evidence (when `norm` is a live tracked artifact with producer(s)).
        primary = ev.ctx.producers.get(norm)
        if primary is not None:
            causal_inputs = [
                _format_input_edge(in_path, in_entry)
                for in_path, in_entry in sorted(_causal_read_items_for_artifact(primary, norm))
                if not ev.ctx.policy.is_shared(in_path)
            ]
            st_art = ev.stale_artifacts_map.get(norm)
            amb_art = ev.ambiguous_artifacts_map.get(norm)
            art_unknowns = [u.to_dict() for u in ev.artifact_unknown if u.target_id == norm]
            if st_art is not None:
                art_cov = str(CoverageStatus.STALE)
            elif amb_art is not None:
                art_cov = str(CoverageStatus.STALE) if amb_art.has_stale_candidate else str(CoverageStatus.PARTIAL)
            elif art_unknowns:
                art_cov = str(CoverageStatus.PARTIAL)
            else:
                art_cov = str(CoverageStatus.VERIFIED_CLEAN)
            art_ev: dict[str, Any] = {
                "primary_act_id": primary.act_id,
                "primary_cmd": primary.cmd,
                "input_completeness": primary.input_completeness,
                "coverage_status": art_cov,
                "producer_ambiguous": bool(amb_art is not None),
                "selection_reason": (
                    "primary_producer_ambiguous_multi_source"
                    if amb_art is not None
                    else "primary_producer_selected"
                ),
                "causal_inputs": causal_inputs,
            }
            if st_art is not None:
                art_ev["direct_drifts"] = [d.to_dict() for d in st_art.direct_drifts]
                art_ev["transitive_via"] = list(st_art.transitive_via)
                art_ev["root_drifts"] = [d.to_dict() for d in st_art.root_drifts]
            if art_unknowns:
                art_ev["unknown_coverage"] = art_unknowns
            out["artifact_evidence"] = art_ev

        # 2. Live test cases defined in `norm`.
        stale_test_by_key = {
            (st.framework, st.nodeid, st.verification_conditions): st
            for st in (*ev.stale_tests, *ev.changed_builds)
        }
        failed_test_by_key = {(ft.framework, ft.nodeid, ft.verification_conditions): ft for ft in ev.failed_tests}
        defined_tests: list[dict[str, Any]] = []
        for (framework, _nodeid, cond_key), state in sorted(
            ev.resolved_targets.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2] or "")
        ):
            fp = _safe_relpath(state.governing_case.file_path) if state.governing_case.file_path else None
            if fp == norm:
                defined_tests.append(
                    self._build_governing_test_evidence_dict(
                        framework, cond_key, state, ev, stale_test_by_key, failed_test_by_key
                    )
                )
        if defined_tests:
            out["defined_tests"] = defined_tests

        # 3. Unified forward impact summary from the exact same evaluation snapshot.
        imp = self._impact_from_eval(ev, [norm])
        out["coverage_status"] = imp.effective_coverage_status
        if imp.effective_empty_reason is not None:
            out["empty_reason"] = imp.effective_empty_reason
        out["impact_summary"] = imp.to_dict()
        return out
