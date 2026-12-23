"""Compact AXI text and TOON formatters for ProvenanceFS v2 `pf` CLI responses."""

from __future__ import annotations

import json
import re
import stat
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .contracts import Tier
from .dead_ends import DeadEndDetail, DeadEndSummary, DiscardResult
from .publication import PublishResult, SyncResult
from .queries import LogResult, TrunkLogResult
from .staleness import ImpactReport

PF_CLI_VERSION = "0.2.0"

DEFAULT_CMD_PREVIEW_CHARS = 120
DEFAULT_DISPLAY_PATH_CHARS = 120
DEFAULT_ACTIVITY_EDGES_LIMIT = 10
DEFAULT_STATUS_DRAFTS_LIMIT = 8
DEFAULT_STATUS_PEER_UPDATES_LIMIT = 5
DEFAULT_STATUS_IN_FLIGHT_LIMIT = 5
DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT = 5
DEFAULT_STATUS_STALE_TESTS_LIMIT = 10
DEFAULT_STATUS_DEAD_ENDS_LIMIT = 3
DEFAULT_STATUS_DEAD_END_PATHS_LIMIT = 3
DEFAULT_STATUS_HELP_LIMIT = 2
DEFAULT_MUTATION_STALE_ARTIFACTS_LIMIT = 3
DEFAULT_MUTATION_STALE_TESTS_LIMIT = 5
_TRACK_TESTS_HINT = (
    "Use `pf run --check -- <cmd>` or `pf.toml [tests]` to track custom verification scripts"
)

_TOON_SCALAR_UNSAFE_RE = re.compile(r'[:\"\\\n\r\t]')
_TOON_CELL_UNSAFE_RE = re.compile(r'[,:\"\\\n\r\t]')
_DISPLAY_HANDLE_SUFFIX_RE = re.compile(r"@[v~][0-9]+$")


def compact_text(text: Any, limit: int = 160) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)] + "..."


def _escape_path_controls(raw: str) -> str:
    out: list[str] = []
    for ch in raw:
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 32 or ord(ch) == 127:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def format_display_path(path: Any, *, max_len: int | None = DEFAULT_DISPLAY_PATH_CHARS) -> str:
    """Escape control characters (e.g. embedded newlines) and bound pathological path lengths for text CLI output."""
    escaped = _escape_path_controls(str(path or ""))
    if max_len is None or len(escaped) <= max_len:
        return escaped
    if max_len <= 5:
        return escaped[:max_len]
    tail_len = min(40, max(8, (max_len - 3) // 3))
    head_len = max(1, max_len - 3 - tail_len)
    return f"{escaped[:head_len]}...{escaped[-tail_len:]}"


def format_display_handle(handle: Any, *, max_len: int | None = DEFAULT_DISPLAY_PATH_CHARS) -> str:
    """Sanitize and bound `path@vN` / `path@~N` handles while preserving the version suffix."""
    text = str(handle or "")
    match = _DISPLAY_HANDLE_SUFFIX_RE.search(text)
    if match is not None and match.start() > 0:
        suffix = match.group(0)
        path_max = None if max_len is None else max(16, max_len - len(suffix))
        return f"{format_display_path(text[: match.start()], max_len=path_max)}{suffix}"
    return format_display_path(text, max_len=max_len)


def _is_bare_dir_draft(draft: Any) -> bool:
    mode = getattr(draft, "mode", 0)
    return bool(mode) and stat.S_ISDIR(int(mode))


def _report_has_tracked_tests(report: Any) -> bool:
    explicit = getattr(report, "has_tracked_tests", None)
    if explicit is not None:
        return bool(explicit)
    staleness = getattr(report, "staleness", None)
    if staleness is not None and getattr(staleness, "stale_tests", ()):
        return True
    return any(
        getattr(act, "test_result", None) is not None
        for act in (getattr(report, "recent_activities", ()) or ())
    )


def _is_silent_dead_end(item: dict[str, Any]) -> bool:
    if "eligible_for_passive_notice" in item:
        return not bool(item["eligible_for_passive_notice"])
    return not bool(str(item.get("note") or "").strip())


def _format_dead_end_paths(paths: Sequence[Any] | None, *, show_all: bool) -> str:
    path_limit = None if show_all else DEFAULT_DISPLAY_PATH_CHARS
    clean = [format_display_path(p, max_len=path_limit) for p in (paths or ()) if p]
    if not clean:
        return "-"
    if show_all or len(clean) <= DEFAULT_STATUS_DEAD_END_PATHS_LIMIT:
        return ", ".join(clean)
    shown = ", ".join(clean[:DEFAULT_STATUS_DEAD_END_PATHS_LIMIT])
    return f"{shown} (+{len(clean) - DEFAULT_STATUS_DEAD_END_PATHS_LIMIT} more)"


def _stale_artifact_sort_key(art: Any) -> tuple[int, str]:
    rank = getattr(art, "scope_rank", None)
    path = str(getattr(art, "artifact_path", ""))
    if rank is not None:
        return (int(rank), path)
    if getattr(art, "in_trunk", False):
        return (0, path)
    if "/" not in path:
        return (2, path)
    if getattr(art, "in_trunk_dir", True):
        return (1, path)
    return (3, path)


def _stale_test_sort_key(test: Any) -> tuple[int, str, str]:
    rank = getattr(test, "scope_rank", None)
    nodeid = str(getattr(test, "nodeid", ""))
    framework = str(getattr(test, "framework", ""))
    if rank is not None:
        return (int(rank), nodeid, framework)
    file_path = getattr(test, "file_path", None)
    if not file_path or "/" not in str(file_path):
        return (2, nodeid, framework)
    if getattr(test, "in_trunk", False):
        return (0, nodeid, framework)
    if getattr(test, "in_trunk_dir", True):
        return (1, nodeid, framework)
    if framework == "script":
        return (3, nodeid, framework)
    return (2, nodeid, framework)


def _split_by_tier(
    items: Sequence[Any],
    sort_key_fn: Callable[[Any], tuple[Any, ...]],
) -> tuple[list[Any], list[Any]]:
    ordered = sorted(items, key=sort_key_fn)
    tier_a: list[Any] = []
    tier_b: list[Any] = []
    for item in ordered:
        t = getattr(item, "tier", None)
        if t == "B" or (t is None and int(sort_key_fn(item)[0]) >= 3):
            tier_b.append(item)
        else:
            tier_a.append(item)
    return tier_a, tier_b


def _split_stale_artifacts_by_tier(stale_artifacts: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    return _split_by_tier(stale_artifacts, _stale_artifact_sort_key)


def _split_stale_tests_by_tier(stale_tests: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    return _split_by_tier(stale_tests, _stale_test_sort_key)


def _append_tiered_stale_section(
    lines: list[str],
    header: str,
    tier_a: Sequence[Any],
    tier_b: Sequence[Any],
    *,
    show_all: bool,
    limit: int,
    zero_tier_a_msg: str,
    tier_b_footer_noun: str,
    emit_when_empty: bool,
) -> None:
    if show_all:
        if not tier_a and not tier_b and not emit_when_empty:
            return
        _append_section_lines(
            lines,
            header,
            [item.format_compact() for item in (*tier_a, *tier_b)],
            limit=None,
        )
    elif not tier_a and not tier_b:
        if emit_when_empty:
            lines.append(f"{header}: none")
    elif not tier_a and tier_b:
        lines.append(f"{header} (0): +{len(tier_b)} {zero_tier_a_msg}")
    elif len(tier_a) == 1 and not tier_b:
        lines.append(f"{header}: {tier_a[0].format_compact()}")
    else:
        lines.append(f"{header} ({len(tier_a)}):")
        for item in tier_a[:limit]:
            lines.append(f"  {item.format_compact()}")
        if len(tier_a) > limit:
            lines.append(f"  ... (+{len(tier_a) - limit} more; run `pf status --all`)")
        if tier_b:
            lines.append(
                f"  +{len(tier_b)} unpublished local {tier_b_footer_noun} outside trunk dirs (pf status --all)"
            )


def _append_section_lines(
    lines: list[str],
    header: str,
    items: Sequence[str],
    *,
    empty: str = "none",
    limit: int | None = None,
    overflow_cmd: str = "pf status --all",
) -> None:
    total = len(items)
    if total == 0:
        lines.append(f"{header}: {empty}")
    elif total == 1:
        lines.append(f"{header}: {items[0]}")
    else:
        lines.append(f"{header} ({total}):")
        shown = items if (limit is None or total <= limit) else items[:limit]
        for item in shown:
            lines.append(f"  {item}")
        if limit is not None and total > limit:
            lines.append(f"  ... (+{total - limit} more; run `{overflow_cmd}`)")


# ---------------------------------------------------------------------------
# Lightweight TOON serializer (AXI §1)
# ---------------------------------------------------------------------------


def _toon_scalar(value: Any, *, in_table: bool = False) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if text == "":
        return '""'
    unsafe = _TOON_CELL_UNSAFE_RE if in_table else _TOON_SCALAR_UNSAFE_RE
    if (
        text[0].isspace()
        or text[-1].isspace()
        or bool(unsafe.search(text))
        or text in ("true", "false", "null")
        or text.startswith(("-", "[", "{"))
    ):
        return json.dumps(text, ensure_ascii=False)
    return text


def _uniform_table_cols(items: list[Any]) -> list[str] | None:
    if not items or not all(isinstance(row, dict) for row in items):
        return None
    cols = list(items[0].keys())
    if not cols:
        return None
    for row in items:
        if list(row.keys()) != cols:
            return None
        if any(isinstance(v, (dict, list)) for v in row.values()):
            return None
    return cols


def _render_toon(value: Any, indent: int = 0) -> list[str]:
    pad = " " * indent
    if isinstance(value, dict):
        lines: list[str] = []
        for k, v in value.items():
            if isinstance(v, dict):
                if not v:
                    lines.append(f"{pad}{k}: {{}}")
                else:
                    lines.append(f"{pad}{k}:")
                    lines.extend(_render_toon(v, indent + 2))
            elif isinstance(v, list):
                if not v:
                    lines.append(f"{pad}{k}[0]:")
                else:
                    cols = _uniform_table_cols(v)
                    if cols is not None:
                        lines.append(f"{pad}{k}[{len(v)}]{{{','.join(cols)}}}:")
                        for row in v:
                            lines.append(f"{pad}  " + ",".join(_toon_scalar(row[c], in_table=True) for c in cols))
                    elif all(not isinstance(it, (dict, list)) for it in v):
                        lines.append(f"{pad}{k}[{len(v)}]:")
                        for it in v:
                            lines.append(f"{pad}  {_toon_scalar(it)}")
                    else:
                        lines.append(f"{pad}{k}[{len(v)}]:")
                        for it in v:
                            if isinstance(it, dict):
                                sub = _render_toon(it, indent + 4)
                                if sub:
                                    lines.append(f"{pad}  - {sub[0].lstrip()}")
                                    lines.extend(sub[1:])
                            else:
                                lines.append(f"{pad}  - {_toon_scalar(it)}")
            else:
                lines.append(f"{pad}{k}: {_toon_scalar(v)}")
        return lines
    if isinstance(value, list):
        return [f"{pad}{_toon_scalar(it)}" for it in value]
    return [f"{pad}{_toon_scalar(value)}"]


def to_toon(data: Any) -> str:
    return "\n".join(_render_toon(data)) + "\n"


# ---------------------------------------------------------------------------
# Structured errors (AXI §6)
# ---------------------------------------------------------------------------


def format_usage_error(message: str, help_text: str, *, json_mode: bool = False) -> str:
    if json_mode:
        return json.dumps({"error": message, "kind": "usage", "help": help_text.strip()}, ensure_ascii=False) + "\n"
    return f"error: {message}\n{help_text.rstrip()}\n"


def format_cli_error(message: str, *, hint: str | None = None, json_mode: bool = False) -> str:
    if json_mode:
        payload: dict[str, Any] = {"error": message, "kind": "error"}
        if hint:
            payload["help"] = hint
        return json.dumps(payload, ensure_ascii=False) + "\n"
    lines = [f"error: {message}"]
    if hint:
        lines.append(f"help: {hint}")
    return "\n".join(lines) + "\n"


_EMPTY_REASON_TEXT: dict[str, str] = {
    "no_recorded_dependents": "no recorded artifacts or tests depend on this scope",
    "missing_evidence": "evidence incomplete (see UNKNOWN COVERAGE; do not assume verified_clean)",
    "target_retired": "target path is no longer live (history remains queryable via pf log / pf show)",
}


def _format_empty_reason_text(empty_reason: str | None) -> str | None:
    if not empty_reason:
        return None
    return _EMPTY_REASON_TEXT.get(empty_reason, empty_reason)


def _format_evidence_inputs_preview(inputs: Sequence[Mapping[str, Any]] | None, *, limit: int = 6) -> str:
    if not inputs:
        return "(0 inputs)"
    handles = [format_display_handle(it.get("handle") or it.get("path")) for it in inputs]
    if len(handles) <= limit:
        return ", ".join(handles)
    return ", ".join(handles[:limit]) + f" (+{len(handles) - limit} more)"


def _format_evidence_drifts_preview(
    direct_drifts: Sequence[Mapping[str, Any]] | None,
    transitive_via: Sequence[str] | None,
    *,
    limit: int = 3,
) -> str:
    parts: list[str] = []
    if direct_drifts:
        for d in direct_drifts[:limit]:
            in_p = format_display_path(d.get("input_path"))
            if d.get("deleted"):
                parts.append(f"{in_p} (deleted)")
            else:
                parts.append(in_p)
        if len(direct_drifts) > limit:
            parts.append(f"+{len(direct_drifts) - limit} more")
    if transitive_via:
        parts.append("via " + ", ".join(format_display_path(p) for p in transitive_via[:limit]))
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Upgraded `pf status` compact objective recovery panel
# ---------------------------------------------------------------------------


def format_status_text(
    report: Any,
    *,
    show_all: bool = False,
    shared_patterns: Sequence[str] = (),
    pending_shared_change: bool = False,
) -> str:
    visible_drafts = [d for d in report.drafts if not _is_bare_dir_draft(d)]
    tier_a_stale, tier_b_stale = _split_stale_artifacts_by_tier(report.staleness.stale_artifacts)
    stale_art_summary = (
        f"{len(tier_a_stale)} (+{len(tier_b_stale)} local)"
        if tier_b_stale
        else str(len(tier_a_stale))
    )
    tier_a_tests, tier_b_tests = _split_stale_tests_by_tier(report.staleness.stale_tests)
    stale_test_summary = (
        f"{len(tier_a_tests)} (+{len(tier_b_tests)} local)"
        if tier_b_tests
        else str(len(tier_a_tests))
    )
    cov_status = getattr(report.staleness, "effective_coverage_status", None)
    ver_a = int(getattr(report.staleness, "verified_artifact_count", 0) or 0)
    ver_t = int(getattr(report.staleness, "verified_test_count", 0) or 0)
    unknown_cov = tuple(getattr(report.staleness, "unknown_coverage", ()) or ())
    cov_part = (
        f" | coverage: {cov_status} | verified: {ver_a}a/{ver_t}t | unknown: {len(unknown_cov)}"
        if cov_status
        else ""
    )
    behind = f" (behind by {report.trunk_head - report.basis})" if report.behind_trunk else ""
    lines: list[str] = [
        f"session: {report.session_id} | basis: #{report.basis} | head: #{report.trunk_head}{behind}",
        (
            f"drafts: {len(visible_drafts)} | stale_artifacts: {stale_art_summary} "
            f"| stale_tests: {stale_test_summary}{cov_part} | scope: local workspace"
        ),
    ]
    eff_shared = tuple(shared_patterns) if shared_patterns else tuple(getattr(report, "shared_patterns", ()) or ())
    if eff_shared:
        lines.append(f"SHARED: {', '.join(eff_shared)}")
    eff_pending_shared = bool(pending_shared_change or getattr(report, "pending_shared_change", False))
    if eff_pending_shared:
        lines.append(
            'pending [shared] change in pf.toml (run pf publish pf.toml -m "..." to activate workspace-wide)'
        )

    # 1. CONFLICTS (highest urgency).
    path_limit = None if show_all else DEFAULT_DISPLAY_PATH_CHARS
    conflicts = tuple(getattr(report, "conflicts", ()) or ())
    if conflicts:
        conf_items = []
        for c in conflicts:
            peer_label = (c.get("peer") or {}).get("author_label") or "peer"
            c_path = format_display_path(c.get("path"), max_len=path_limit)
            c_draft = format_display_handle(c.get("draft"), max_len=path_limit) if c.get("draft") else "absent"
            c_pub = format_display_handle(c.get("public"), max_len=path_limit) if c.get("public") else "absent"
            conf_items.append(
                f"{c_path} [{c.get('kind')}] draft={c_draft} "
                f"vs public={c_pub} ({peer_label})"
            )
        _append_section_lines(lines, "CONFLICTS", conf_items)

    # 2. STALE ARTIFACTS (Tier A default max 5 + Tier B collapsed summary; lossless on --all).
    _append_tiered_stale_section(
        lines,
        "STALE ARTIFACTS",
        tier_a_stale,
        tier_b_stale,
        show_all=show_all,
        limit=DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT,
        zero_tier_a_msg="unpublished local outside trunk dirs (pf status --all)",
        tier_b_footer_noun="stale artifact(s)",
        emit_when_empty=True,
    )

    # 2b. AMBIGUOUS ARTIFACTS (multiple visible producers with distinct causal inputs).
    ambig_artifacts = tuple(getattr(report.staleness, "ambiguous_artifacts", ()) or ())
    if ambig_artifacts:
        ordered_ambig = sorted(ambig_artifacts, key=_stale_artifact_sort_key)
        _append_section_lines(
            lines,
            "AMBIGUOUS ARTIFACTS",
            [a.format_compact() for a in ordered_ambig],
            limit=None if show_all else DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT,
        )

    # 3. PEER UPDATES (default max 5; collapse non-overlapping unsynced peer files).
    peer_updates = tuple(getattr(report, "peer_updates", ()) or ())
    other_peers = int(getattr(report, "other_peer_updates_count", 0) or 0)
    if peer_updates or other_peers:
        peer_items: list[str] = []
        p_limit = len(peer_updates) if show_all else DEFAULT_STATUS_PEER_UPDATES_LIMIT
        for p in peer_updates[:p_limit]:
            syms = p.get("symbols") or []
            cl = p.get("changed_lines") or "+0/-0"
            delta_str = f"{', '.join(syms[:4])} ({cl})" if syms else cl
            note = p.get("note") or p.get("reason") or ""
            note_part = f' | "{compact_text(note, 100)}"' if note else ""
            peer_handle = format_display_handle(p.get("peer_handle"), max_len=path_limit)
            peer_items.append(
                f"{peer_handle} [{p.get('author_label')}, pub #{p.get('publication')}] {delta_str}{note_part}"
            )
        if len(peer_updates) > p_limit:
            peer_items.append(f"... (+{len(peer_updates) - p_limit} more; run `pf status --all`)")
        if other_peers > 0:
            peer_items.append(f"+{other_peers} other unsynced peer file(s); run pf log")
        _append_section_lines(lines, "PEER UPDATES", peer_items)

    # 4. IN-FLIGHT (Tier A max 5 + Tier B summary; zero draft content leak).
    in_flight = tuple(getattr(report, "in_flight_peers", ()) or ())
    if in_flight:
        def _fmt_in_flight(item: dict[str, Any]) -> str:
            syms = item.get("symbols") or []
            sym_part = f" ({', '.join(syms[:4])})" if syms else ""
            disp_path = format_display_path(item.get("path"), max_len=path_limit)
            ck = item.get("collision_kind")
            tag = f"[{ck}; unpublished]" if ck else "[unpublished]"
            return f"{item.get('author_label')} {item.get('action')} {disp_path}{sym_part} {tag}"

        tier_a = [item for item in in_flight if item.get("tier", "A") != "B"]
        tier_b = [item for item in in_flight if item.get("tier", "A") == "B"]
        if show_all:
            inf_items = [_fmt_in_flight(item) for item in (*tier_a, *tier_b)]
            _append_section_lines(lines, "IN-FLIGHT", inf_items, limit=None)
        elif not tier_a and tier_b:
            lines.append(
                f"IN-FLIGHT: +{len(tier_b)} unpublished peer draft(s) outside trunk dirs (pf status --all)"
            )
        elif len(tier_a) == 1 and not tier_b:
            lines.append(f"IN-FLIGHT: {_fmt_in_flight(tier_a[0])}")
        else:
            lines.append(f"IN-FLIGHT ({len(tier_a)}):")
            for item in tier_a[:DEFAULT_STATUS_IN_FLIGHT_LIMIT]:
                lines.append(f"  {_fmt_in_flight(item)}")
            if len(tier_a) > DEFAULT_STATUS_IN_FLIGHT_LIMIT:
                lines.append(
                    f"  ... (+{len(tier_a) - DEFAULT_STATUS_IN_FLIGHT_LIMIT} more; run `pf status --all`)"
                )
            if tier_b:
                lines.append(
                    f"  +{len(tier_b)} unpublished peer draft(s) outside trunk dirs (pf status --all)"
                )

    # 5. DRAFTS (default max 8, prioritizing trunk edits, explicit derived, and trunk-dir/root drafts).
    draft_evo: dict[str, dict[str, Any]] = getattr(report, "draft_evolution", {}) or {}
    if visible_drafts:
        def _draft_sort_key(d: Any) -> tuple[int, str]:
            evo = draft_evo.get(d.path) or {}
            if getattr(d, "base_version", None) is not None:
                return (0, d.path)
            if bool(evo.get("is_explicit_derived")):
                return (1, d.path)
            if evo.get("in_trunk_dir") or "/" not in str(getattr(d, "path", "")):
                return (2, d.path)
            return (3, d.path)

        ordered_drafts = visible_drafts if show_all else sorted(visible_drafts, key=_draft_sort_key)
        draft_items: list[str] = []
        for d in ordered_drafts:
            evo = draft_evo.get(d.path)
            evo_parts: list[str] = [d.tier.label]
            if d.deleted:
                evo_parts.append("deleted")
            else:
                if d.tier == Tier.SOURCE and evo and evo.get("is_explicit_derived"):
                    evo_parts.append("derived")
                if evo:
                    cl = evo.get("changed_lines")
                    syms = evo.get("symbols") or []
                    if cl:
                        evo_parts.append(str(cl))
                    if syms:
                        shown_s = " ".join(str(s) for s in syms[:4])
                        if len(syms) > 4:
                            shown_s += f" (+{len(syms) - 4})"
                        evo_parts.append(shown_s)
            draft_handle = format_display_handle(d.handle, max_len=path_limit)
            draft_items.append(f"{draft_handle} [{', '.join(evo_parts)}]")
        _append_section_lines(
            lines,
            "DRAFTS",
            draft_items,
            limit=None if show_all else DEFAULT_STATUS_DRAFTS_LIMIT,
        )
    else:
        lines.append("DRAFTS: none")

    # 6. STALE TESTS (Tier A default max 10 + Tier B collapsed summary; lossless on --all).
    _append_tiered_stale_section(
        lines,
        "STALE TESTS",
        tier_a_tests,
        tier_b_tests,
        show_all=show_all,
        limit=DEFAULT_STATUS_STALE_TESTS_LIMIT,
        zero_tier_a_msg="unpublished local stale test(s) outside trunk dirs (pf status --all)",
        tier_b_footer_noun="stale test(s)",
        emit_when_empty=False,
    )

    # 6b. FAILED TESTS (explicit non-drifted in-tree FAIL/ERROR; never masked by foreign passes).
    failed_tests = tuple(getattr(report.staleness, "failed_tests", ()) or ())
    if failed_tests:
        ordered_failed = sorted(failed_tests, key=_stale_test_sort_key)
        _append_section_lines(
            lines,
            "FAILED TESTS",
            [t.format_compact() for t in ordered_failed],
            limit=None if show_all else DEFAULT_STATUS_STALE_TESTS_LIMIT,
        )

    # 6c. UNKNOWN COVERAGE (explicit evidence gaps; never silently treated as verified_clean).
    if unknown_cov:
        _append_section_lines(
            lines,
            "UNKNOWN COVERAGE",
            [u.format_compact() for u in unknown_cov],
            limit=None if show_all else DEFAULT_STATUS_STALE_TESTS_LIMIT,
        )

    # 7. RECENT DEAD-ENDS (max 3; hide silent cleanup discards unless --all).
    raw_recent_de = tuple(getattr(report, "recent_dead_ends", ()) or ())
    recent_de = raw_recent_de if show_all else tuple(d for d in raw_recent_de if not _is_silent_dead_end(d))
    if recent_de:
        de_items = []
        for d in recent_de:
            paths_str = _format_dead_end_paths(d.get("target_paths"), show_all=show_all)
            rc_str = f" exit={d['last_exit_code']}" if d.get("last_exit_code") is not None else ""
            raw_note = str(d.get("note") or "").strip()
            note = compact_text(raw_note or "(silent discard)", 100)
            silenced_tag = " [silenced]" if d.get("auto_silenced") else ""
            de_items.append(f'{d["dead_end_id"]} [{d["author_label"]}] {paths_str}{rc_str}: "{note}"{silenced_tag}')
        _append_section_lines(
            lines,
            "RECENT DEAD-ENDS",
            de_items,
            limit=None if show_all else DEFAULT_STATUS_DEAD_ENDS_LIMIT,
        )

    # 7b. Objective note when enclosing in-flight activity lacks live trace overlay.
    enclosing_act_id = getattr(report, "enclosing_in_flight_act_id", None) or getattr(
        getattr(report, "staleness", None), "enclosing_in_flight_act_id", None
    )
    if enclosing_act_id:
        lines.append(f"note: enclosing activity {enclosing_act_id} is still running")

    # 8. Contextual next-step hints (AXI §9, max 2 lines).
    hints: list[str] = []
    if conflicts:
        hints.append("Resolve conflicts above and re-run `pf publish -m \"...\"`")
    elif peer_updates or other_peers:
        hints.append("Run `pf sync` to merge unsynced peer updates")
    if not report.is_fresh:
        hints.append("Run `pf impact <path>` to inspect downstream dependencies")
        hints.append("Rebuild stale artifacts or re-run stale tests directly to refresh lineage")
    if recent_de:
        hints.append("Run `pf show <dN>` to inspect a discard and its author note")
    if not _report_has_tracked_tests(report) and (
        visible_drafts or getattr(report, "recent_activities", ())
    ):
        hints.append(_TRACK_TESTS_HINT)
    hints = hints[:DEFAULT_STATUS_HELP_LIMIT]
    if hints:
        lines.append("help:")
        for h in hints:
            lines.append(f"  {h}")

    return "\n".join(lines) + "\n"


def format_impact_text(report: ImpactReport) -> str:
    lines: list[str] = []
    targets_label = ", ".join(report.target_paths) if report.target_paths else "(workspace)"
    cov_status = getattr(report, "effective_coverage_status", None)
    ver_a = int(getattr(report, "verified_artifact_count", len(report.fresh_artifacts)) or 0)
    ver_t = int(getattr(report, "verified_test_count", 0) or 0)
    unknown_cov = tuple(getattr(report, "unknown_coverage", ()) or ())
    cov_part = (
        f" | coverage: {cov_status} | verified: {ver_a}a/{ver_t}t | unknown: {len(unknown_cov)}"
        if cov_status
        else ""
    )
    lines.append(
        f"impact: {targets_label}{cov_part} | stale_artifacts: {len(report.stale_artifacts)} | stale_tests: {len(report.stale_tests)}"
    )
    ordered_stale = sorted(report.stale_artifacts, key=_stale_artifact_sort_key)
    _append_section_lines(
        lines,
        "STALE ARTIFACTS",
        [a.format_compact() for a in ordered_stale],
    )
    ambig_artifacts = tuple(getattr(report, "ambiguous_artifacts", ()) or ())
    if ambig_artifacts:
        ordered_ambig = sorted(ambig_artifacts, key=_stale_artifact_sort_key)
        _append_section_lines(
            lines,
            "AMBIGUOUS ARTIFACTS",
            [a.format_compact() for a in ordered_ambig],
        )
    if report.stale_tests:
        ordered_stale_tests = sorted(report.stale_tests, key=_stale_test_sort_key)
        _append_section_lines(
            lines,
            "STALE TESTS",
            [t.format_compact() for t in ordered_stale_tests],
        )
    failed_tests = tuple(getattr(report, "failed_tests", ()) or ())
    if failed_tests:
        ordered_failed = sorted(failed_tests, key=_stale_test_sort_key)
        _append_section_lines(
            lines,
            "FAILED TESTS",
            [t.format_compact() for t in ordered_failed],
        )
    if report.fresh_artifacts:
        _append_section_lines(
            lines,
            "FRESH ARTIFACTS",
            [a.format_compact() for a in report.fresh_artifacts],
        )
    if report.fresh_tests:
        _append_section_lines(
            lines,
            "FRESH TESTS",
            [t.format_compact() for t in report.fresh_tests],
        )
    if unknown_cov:
        _append_section_lines(
            lines,
            "UNKNOWN COVERAGE",
            [u.format_compact() for u in unknown_cov],
        )
    reason_txt = _format_empty_reason_text(getattr(report, "effective_empty_reason", None))
    if reason_txt:
        lines.append(f"reason: {reason_txt}")
    return "\n".join(lines) + "\n"


def format_check_text(report: Any) -> str:
    failed_tests = tuple(getattr(report.staleness, "failed_tests", ()) or ())
    state = "failed" if failed_tests else ("fresh" if report.is_fresh else "stale")
    scope = ", ".join(report.target_paths) if report.target_paths else "all"
    visible_drafts = [d for d in report.drafts if not _is_bare_dir_draft(d)]
    cov_status = getattr(report.staleness, "effective_coverage_status", None)
    unknown_cov = tuple(getattr(report.staleness, "unknown_coverage", ()) or ())
    cov_part = f" | coverage: {cov_status} | unknown: {len(unknown_cov)}" if cov_status else ""
    lines: list[str] = [
        f"check: {state} (scope={scope}) | drafts: {len(visible_drafts)} | stale_artifacts: {len(report.staleness.stale_artifacts)} | stale_tests: {len(report.staleness.stale_tests)}{cov_part}",
    ]
    ordered_stale = sorted(report.staleness.stale_artifacts, key=_stale_artifact_sort_key)
    _append_section_lines(
        lines,
        "STALE ARTIFACTS",
        [a.format_compact() for a in ordered_stale],
    )
    ambig_artifacts = tuple(getattr(report.staleness, "ambiguous_artifacts", ()) or ())
    if ambig_artifacts:
        ordered_ambig = sorted(ambig_artifacts, key=_stale_artifact_sort_key)
        _append_section_lines(
            lines,
            "AMBIGUOUS ARTIFACTS",
            [a.format_compact() for a in ordered_ambig],
        )
    if report.staleness.stale_tests:
        ordered_stale_tests = sorted(report.staleness.stale_tests, key=_stale_test_sort_key)
        _append_section_lines(
            lines,
            "STALE TESTS",
            [t.format_compact() for t in ordered_stale_tests],
        )
    if failed_tests:
        ordered_failed = sorted(failed_tests, key=_stale_test_sort_key)
        _append_section_lines(
            lines,
            "FAILED TESTS",
            [t.format_compact() for t in ordered_failed],
        )
    if unknown_cov:
        _append_section_lines(
            lines,
            "UNKNOWN COVERAGE",
            [u.format_compact() for u in unknown_cov],
        )
    reason_txt = _format_empty_reason_text(getattr(report.staleness, "effective_empty_reason", None))
    if reason_txt:
        lines.append(f"reason: {reason_txt}")
    if report.recent_activities:
        act_items = [
            (
                f"{a.act_id}: {compact_text(a.cmd, DEFAULT_CMD_PREVIEW_CHARS)} (in-flight)"
                if getattr(a, "ended_ns", -1) is None
                else f"{a.act_id}: {compact_text(a.cmd, DEFAULT_CMD_PREVIEW_CHARS)} (exit={a.exit_code}, {a.duration_ms}ms, r={len(a.reads)}, w={len(a.writes)})"
            )
            for a in report.recent_activities
        ]
        _append_section_lines(lines, "RECENT ACTIVITIES", act_items, limit=5, overflow_cmd="pf check --json")
    enclosing_act_id = getattr(report, "enclosing_in_flight_act_id", None) or getattr(
        getattr(report, "staleness", None), "enclosing_in_flight_act_id", None
    )
    if enclosing_act_id:
        lines.append(f"note: enclosing activity {enclosing_act_id} is still running")
    if not _report_has_tracked_tests(report):
        lines.append(f"help: {_TRACK_TESTS_HINT}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Conflict, Publish & Sync formatters
# ---------------------------------------------------------------------------


def _format_validation_summary(ver: dict[str, Any] | None) -> str:
    if not isinstance(ver, dict):
        return "unverified"
    status = str(ver.get("status") or "unverified")
    if ver.get("act_id"):
        test_part = f" [{ver['test_summary']}]" if ver.get("test_summary") else ""
        return (
            f"{status} ({ver['act_id']}: {compact_text(ver.get('cmd'), 100)}, "
            f"exit={ver.get('exit_code')}){test_part}"
        )
    return status


def _format_freshness_summary(freshness: dict[str, Any] | None) -> str | None:
    if not isinstance(freshness, dict):
        return None
    status = str(freshness.get("status") or "unknown")
    trunk_head = freshness.get("trunk_head")
    head_tag = f"trunk #{trunk_head}" if trunk_head is not None else "trunk"
    total = int(freshness.get("total_inputs") or 0)
    source = str(freshness.get("source") or "none")

    if status == "unknown":
        return f"unknown vs {head_tag} (no tracked upstream inputs; source={source})"
    if status == "no_inputs":
        return f"fresh vs {head_tag} (0 workspace inputs; source={source})"

    if status == "stale":
        stale_items = freshness.get("stale_inputs") or []
        shown = [
            f"{it['built_version']} -> {it['trunk_version']}"
            for it in stale_items[:4]
        ]
        more = f", +{len(stale_items) - 4} more" if len(stale_items) > 4 else ""
        return (
            f"stale vs {head_tag} ({len(stale_items)}/{total} input(s) behind trunk: "
            f"{', '.join(shown)}{more})"
        )

    if status == "local_draft":
        draft_items = freshness.get("local_draft_inputs") or []
        shown = [
            f"{it['built_version']} ({it['state']}, trunk={it['trunk_version']})"
            for it in draft_items[:4]
        ]
        more = f", +{len(draft_items) - 4} more" if len(draft_items) > 4 else ""
        return (
            f"local_draft vs {head_tag} ({len(draft_items)}/{total} unpublished input(s): "
            f"{', '.join(shown)}{more})"
        )

    fresh_items = freshness.get("fresh_inputs") or []
    shown = [str(it) for it in fresh_items[:4]]
    more = f", +{len(fresh_items) - 4} more" if len(fresh_items) > 4 else ""
    return f"fresh vs {head_tag} ({total}/{total} input(s) match trunk: {', '.join(shown)}{more})"


def _append_conflict_producer_lines(
    lines: list[str],
    side: str,
    producer: dict[str, Any],
    *,
    fallback_ver: dict[str, Any] | None = None,
) -> None:
    cmd = compact_text(producer.get("cmd") or "(direct write)", DEFAULT_CMD_PREVIEW_CHARS)
    lines.append(
        f"  {side} producer: {producer.get('version') or 'absent'} "
        f"({producer.get('size', 0)}B, sha256={producer.get('sha256_short', 'none')}) "
        f"cmd={cmd} exit={producer.get('exit_code')} "
        f"at={producer.get('timestamp') or 'unknown'}"
    )
    lines.append(f"    {side} validation: {_format_validation_summary(producer.get('verification') or fallback_ver)}")
    fresh = _format_freshness_summary(producer.get("freshness"))
    if fresh:
        lines.append(f"    {side} freshness: {fresh}")


def _format_conflict_block(item: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    kind = str(item.get("kind") or "conflict")
    path = str(item.get("path") or "")
    peer = item.get("peer") or {}
    peer_label = peer.get("author_label") or "peer"
    pub_str = f"pub #{peer['publication']}" if peer.get("publication") is not None else "trunk"

    lines.append(
        f"CONFLICT ({kind}): {path} | base={item.get('base') or 'absent'} "
        f"| draft={item.get('draft') or 'absent'} | public={item.get('public') or 'absent'}"
    )
    peer_note = peer.get("note") or peer.get("reason") or ""
    if peer_note:
        lines.append(f'  peer ({peer_label}, {pub_str}) note: "{compact_text(peer_note, 200)}"')
    else:
        lines.append(f"  peer ({peer_label}, {pub_str})")

    ver = peer.get("verification") or {}
    lines.append(f"  peer verification: {_format_validation_summary(ver)}")

    ours_raw = item.get("ours_producer")
    peer_raw = item.get("peer_producer")
    has_ours = isinstance(ours_raw, dict) and bool(ours_raw)
    has_peer = isinstance(peer_raw, dict) and bool(peer_raw)
    if kind in ("artifact", "binary") or has_ours or has_peer:
        if kind in ("artifact", "binary") or has_ours:
            _append_conflict_producer_lines(
                lines,
                "ours",
                ours_raw if isinstance(ours_raw, dict) else {},
            )
        if kind in ("artifact", "binary") or has_peer:
            _append_conflict_producer_lines(
                lines,
                "peer",
                peer_raw if isinstance(peer_raw, dict) else {},
                fallback_ver=ver,
            )

    diff_slice = item.get("diff") or []
    if diff_slice:
        lines.append("  conflict slice:")
        for dl in diff_slice:
            lines.append(f"    {dl}")

    if item.get("next"):
        lines.append(f"  next: {item['next']}")
    return lines


def _append_mutation_stale_artifacts(lines: list[str], stale_artifacts: Sequence[Any]) -> None:
    tier_a, tier_b = _split_stale_artifacts_by_tier(stale_artifacts)
    if not tier_a:
        return
    lines.append(f"STALE ARTIFACTS ({len(tier_a)}):")
    for art in tier_a[:DEFAULT_MUTATION_STALE_ARTIFACTS_LIMIT]:
        lines.append(f"  {art.format_compact()}")
    if len(tier_a) > DEFAULT_MUTATION_STALE_ARTIFACTS_LIMIT:
        lines.append(f"  ... (+{len(tier_a) - DEFAULT_MUTATION_STALE_ARTIFACTS_LIMIT} more; run `pf status`)")
    if tier_b:
        lines.append(
            f"  +{len(tier_b)} unpublished local stale artifact(s) outside trunk dirs (pf status --all)"
        )


def _append_mutation_stale_tests(lines: list[str], stale_tests: Sequence[Any]) -> None:
    tier_a, tier_b = _split_stale_tests_by_tier(stale_tests)
    if not tier_a:
        return
    lines.append(f"STALE TESTS ({len(tier_a)}):")
    for test in tier_a[:DEFAULT_MUTATION_STALE_TESTS_LIMIT]:
        lines.append(f"  {test.format_compact()}")
    if len(tier_a) > DEFAULT_MUTATION_STALE_TESTS_LIMIT:
        lines.append(f"  ... (+{len(tier_a) - DEFAULT_MUTATION_STALE_TESTS_LIMIT} more; run `pf status`)")
    if tier_b:
        lines.append(
            f"  +{len(tier_b)} unpublished local stale test(s) outside trunk dirs (pf status --all)"
        )


def format_publish_text(
    result: PublishResult,
    *,
    stale_artifacts: Sequence[Any] = (),
    stale_tests: Sequence[Any] = (),
) -> str:
    if result.state == "no_changes":
        return f"publish: 0 draft changes to publish (head #{result.head}, no-op)\n"

    if result.state == "conflict":
        lines = [
            f"publish: conflict ({len(result.conflicts)} path(s)) | basis #{result.from_basis} -> head #{result.head}"
        ]
        if result.merged:
            _append_section_lines(
                lines,
                "AUTO-MERGED",
                [f"{m['path']} -> {m['merged']} (with {m['peer']})" for m in result.merged],
            )
        for c in result.conflicts:
            lines.extend(_format_conflict_block(c))
        return "\n".join(lines) + "\n"

    lines = [
        f"published: #{result.publication} | changes: {len(result.changes)} | merged: {len(result.merged)} | note: \"{compact_text(result.reason, 120)}\""
    ]
    change_items = []
    for c in result.changes:
        delta_parts = [c.action, c.tier.label]
        if c.changed_lines:
            delta_parts.append(c.changed_lines)
        if c.symbols:
            delta_parts.append(" ".join(c.symbols[:4]))
        change_items.append(f"{c.handle} [{', '.join(delta_parts)}]")
    _append_section_lines(lines, "CHANGES", change_items)
    if result.merged:
        _append_section_lines(
            lines,
            "AUTO-MERGED",
            [f"{m['path']} -> {m['merged']} (draft {m['draft']} + public {m['public']})" for m in result.merged],
        )
    if result.pulled:
        _append_section_lines(
            lines,
            "PULLED",
            [f"{p['version']} [{p['peer']}, {p['action']}]" for p in result.pulled],
        )
    _append_mutation_stale_artifacts(lines, stale_artifacts)
    _append_mutation_stale_tests(lines, stale_tests)
    return "\n".join(lines) + "\n"


def _format_pulled_entry(p: dict[str, Any]) -> str:
    if p.get("resolution") == "theirs":
        dropped = f", dropped {p['dropped_draft']}" if p.get("dropped_draft") else ""
        return f"{p['version']} [{p['peer']}, adopt-theirs{dropped}]"
    return f"{p['version']} [{p['peer']}, {p['action']}]"


def format_sync_text(
    result: SyncResult,
    *,
    stale_artifacts: Sequence[Any] = (),
    stale_tests: Sequence[Any] = (),
) -> str:
    if result.state == "conflict":
        lines = [
            f"sync: conflict ({len(result.conflicts)} path(s)) | basis #{result.from_basis} -> head #{result.head}"
        ]
        if result.pulled:
            _append_section_lines(
                lines,
                "PULLED",
                [_format_pulled_entry(p) for p in result.pulled],
            )
        if result.merged:
            _append_section_lines(
                lines,
                "AUTO-MERGED",
                [f"{m['path']} -> {m['merged']} (with {m['peer']})" for m in result.merged],
            )
        for c in result.conflicts:
            lines.extend(_format_conflict_block(c))
        return "\n".join(lines) + "\n"

    if not result.pulled and not result.merged and result.from_basis == result.head:
        return f"sync: already up to date at head #{result.head} (no-op)\n"

    lines = [
        f"synced: basis #{result.from_basis} -> head #{result.head} | pulled: {len(result.pulled)} | merged: {len(result.merged)}"
    ]
    if result.pulled:
        _append_section_lines(
            lines,
            "PULLED",
            [_format_pulled_entry(p) for p in result.pulled],
        )
    if result.merged:
        _append_section_lines(
            lines,
            "AUTO-MERGED",
            [f"{m['path']} -> {m['merged']} (draft {m['draft']} + public {m['public']})" for m in result.merged],
        )
    _append_mutation_stale_artifacts(lines, stale_artifacts)
    _append_mutation_stale_tests(lines, stale_tests)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Discard, Log, Show, Note, Diff formatters
# ---------------------------------------------------------------------------


def format_discard_text(result: DiscardResult) -> str:
    if not result.discarded or result.record is None:
        return "discard: 0 draft changes to discard (no-op)\n"
    rec = result.record
    passive_label = "passive-reminder" if rec.eligible_for_passive_notice else "silent (query-only)"
    lines = [
        f"discarded: {rec.dead_end_id} | base: #{rec.base_pub} | paths: {len(rec.target_paths)} | mode: {passive_label}"
    ]
    if result.reverted_paths:
        _append_section_lines(lines, "REVERTED", [format_display_path(p) for p in result.reverted_paths])
    if result.removed_paths:
        _append_section_lines(lines, "REMOVED", [format_display_path(p) for p in result.removed_paths])
    if rec.touched_symbols:
        lines.append(f"symbols: {', '.join(rec.touched_symbols[:8])}")
    if rec.note:
        lines.append(f'note: "{compact_text(rec.note, 200)}"')
    if not rec.note and result.removed_paths and not result.reverted_paths:
        lines.append(
            f"help: Run `pf show {rec.dead_end_id}` to inspect diff "
            "(for throwaway scratch files, prefer `rm`)"
        )
    else:
        lines.append(f"help: Run `pf show {rec.dead_end_id}` to inspect discarded diff")
    return "\n".join(lines) + "\n"


def _format_dead_end_row(item: DeadEndSummary) -> str:
    rec = item.record
    syms = f" ({', '.join(rec.touched_symbols[:4])})" if rec.touched_symbols else ""
    note = f'"{compact_text(rec.note, 140)}"' if rec.note else "(silent discard)"
    silenced = " [auto-silenced]" if item.auto_silenced else ""
    return f"{rec.dead_end_id} [{item.author_label}, base #{rec.base_pub}]{syms}: {note}{silenced}"


def _format_compact_timestamp(iso_ts: Any) -> str:
    raw = str(iso_ts or "").strip()
    if not raw:
        return "unknown"
    if "." in raw:
        head, tail = raw.split(".", 1)
        if tail.endswith("Z"):
            return f"{head}Z"
        for sep in ("+", "-"):
            if sep in tail:
                tz = sep + tail.split(sep, 1)[1]
                return f"{head}{tz}"
        return head
    return raw


def format_trunk_log_text(result: TrunkLogResult) -> str:
    if result.total == 0:
        seed_id = result.seed_publication["publication"] if result.seed_publication else result.trunk_head
        lines: list[str] = [
            f"log: 0 worker publications on trunk (head #{seed_id}, seed only; basis #{result.basis})"
        ]
        if result.include_dead_ends:
            _append_section_lines(
                lines,
                "DEAD-ENDS",
                [_format_dead_end_row(d) for d in result.dead_ends],
                empty="0 discarded attempts",
            )
        elif result.dead_end_count > 0:
            lines.append(f"{result.dead_end_count} discarded attempts (run `pf log --dead-ends`)")
        lines.extend(
            [
                "help:",
                '  Run `pf publish -m "<msg>"` to publish verified drafts to trunk',
                "  Run `pf log <path>[@vN]` to inspect single-file version history",
            ]
        )
        return "\n".join(lines) + "\n"

    behind = f", {result.trunk_head - result.basis} unsynced" if result.trunk_head > result.basis else ""
    lines = [
        f"log: trunk publications ({result.shown} of {result.total}, head #{result.trunk_head}, basis #{result.basis}{behind})"
    ]
    for entry in result.entries:
        pub = entry["publication"]
        ts = _format_compact_timestamp(entry.get("created_at"))
        n_files = int(entry.get("file_count") or 0)
        files_label = "1 file" if n_files == 1 else f"{n_files} files"
        unsynced_tag = ", unsynced" if (not entry.get("synced") and not entry.get("is_self")) else ""
        paths = entry.get("paths") or []
        if paths:
            preview = ", ".join(str(p) for p in paths[:3])
            if len(paths) > 3:
                preview += f" (+{len(paths) - 3})"
        else:
            preview = "(no files)"
        reason = str(entry.get("reason") or "").strip()
        msg_str = f' | "{compact_text(reason, 140)}"' if reason else ""
        lines.append(f"  #{pub} [{entry['author_label']}, {ts}, {files_label}{unsynced_tag}] {preview}{msg_str}")

    if result.truncated:
        lines.append(f"  (+{result.total - result.shown} earlier; run `pf log --all`)")

    if result.include_dead_ends:
        _append_section_lines(
            lines,
            "DEAD-ENDS",
            [_format_dead_end_row(d) for d in result.dead_ends],
            empty="0 discarded attempts",
        )
    elif result.dead_end_count > 0:
        lines.append(f"{result.dead_end_count} discarded attempts (run `pf log --dead-ends`)")

    hints: list[str] = []
    if result.trunk_head > result.basis:
        hints.append("Run `pf sync` to merge unsynced trunk publications")
    hints.append("Run `pf log <path>[@vN]` to inspect single-file version history")
    hints.append("Run `pf show <path@vN|dN|aN>` to inspect a version, dead-end, or activity")
    lines.append("help:")
    for h in hints:
        lines.append(f"  {h}")
    return "\n".join(lines) + "\n"


def format_log_text(result: LogResult) -> str:
    lines: list[str] = [
        f"log: {result.path} ({result.shown} of {result.total} versions)"
    ]
    for entry in result.entries:
        pub_tag = f"pub #{entry['publication']}" if entry["publication"] is not None else entry["status"]
        syms = entry.get("symbols") or []
        delta = f"{entry['changed_lines']} {' '.join(syms[:4])}".strip() if syms else str(entry["changed_lines"])
        mp = entry.get("merge_parents") or []
        merge_str = ""
        if mp:
            parts = [f"{p['role']}:{p['handle']}({p['author_label']})" for p in mp]
            merge_str = f" merge({', '.join(parts)})"
        msg_parts: list[str] = []
        if entry.get("note"):
            msg_parts.append(f'[note] "{compact_text(entry["note"], 140)}"')
        if entry.get("reason") and entry.get("reason") != entry.get("note"):
            msg_parts.append(compact_text(entry["reason"], 100))
        msg_str = f" | {' | '.join(msg_parts)}" if msg_parts else ""
        lines.append(f"  {entry['handle']} [{entry['author_label']}, {pub_tag}] {delta}{merge_str}{msg_str}")

    if result.truncated:
        lines.append(f"  (+{result.total - result.shown} earlier; run `pf log {result.path} --all`)")

    if result.include_dead_ends:
        _append_section_lines(
            lines,
            "DEAD-ENDS",
            [_format_dead_end_row(d) for d in result.dead_ends],
            empty="0 discarded attempts",
        )
    else:
        suffix = f" (run `pf log {result.path} --dead-ends`)" if result.dead_end_count > 0 else ""
        lines.append(f"{result.dead_end_count} discarded attempts{suffix}")

    return "\n".join(lines) + "\n"


def format_show_dead_end_text(detail: DeadEndDetail) -> str:
    rec = detail.record
    lines = [
        f"dead-end: {rec.dead_end_id} | author: {detail.author_label} | base: #{rec.base_pub} | created: {rec.created_at}",
        f"paths: {', '.join(rec.target_paths) or '-'}",
    ]
    if rec.touched_symbols:
        lines.append(f"symbols: {', '.join(rec.touched_symbols)}")
    lines.append(f'note: "{rec.note}"' if rec.note else "note: (silent discard)")
    adv_parts = [f"{p} (+{n} trunk)" for p, n in sorted(detail.trunk_advances_by_path.items())]
    silenced_label = "auto-silenced" if detail.auto_silenced else "active"
    lines.append(f"passive_status: {silenced_label} ({', '.join(adv_parts) if adv_parts else 'no paths'})")

    for item in detail.discarded:
        readers = ", ".join(item["readers"]) or "none recorded"
        lines.append(f"discarded: {item['ref']} | read by: {readers}")
    if detail.diff_text:
        lines.append("DIFF:")
        lines.append(detail.diff_text.rstrip("\n"))
    return "\n".join(lines) + "\n"


def format_show_activity_text(data: dict[str, Any]) -> str:
    act = data["activity"]
    lines = [
        f"activity: {act['act_id']} | session: {act['session_id']} | exit={act['exit_code']} | {act['duration_ms']}ms",
        f"cmd: {act['cmd']} (cwd={act['cwd']})",
    ]
    reads = act.get("reads") or ()
    writes = act.get("writes") or ()
    lines.append(f"scope: {len(reads)} reads, {len(writes)} writes")
    expand = f"pf show {act['act_id']} --json"
    _append_section_lines(
        lines, "READS", [r["handle"] for r in reads], limit=DEFAULT_ACTIVITY_EDGES_LIMIT, overflow_cmd=expand
    )
    if act.get("read_evidence") == "legacy_open":
        lines.append("read_evidence: legacy_open (recorded before read-syscall tracing; opens counted as reads)")
    comp = act.get("input_completeness")
    ws_scope = act.get("workspace_scope")
    if comp or (ws_scope and ws_scope != "in_tree"):
        meta_parts: list[str] = []
        if comp:
            meta_parts.append(f"input_completeness={comp}")
        if ws_scope and ws_scope != "in_tree":
            meta_parts.append(f"workspace_scope={ws_scope}")
        lines.append("evidence: " + ", ".join(meta_parts))
    observed = act.get("read_observations") or ()
    if observed:
        _append_section_lines(
            lines,
            "NO READ EDGE",
            [f"{o.get('handle') or o['path']} ({o['kind']}{', partial' if o.get('partial') else ''})" for o in observed],
            limit=DEFAULT_ACTIVITY_EDGES_LIMIT,
            overflow_cmd=expand,
        )
    _append_section_lines(
        lines, "WRITES", [w["handle"] for w in writes], limit=DEFAULT_ACTIVITY_EDGES_LIMIT, overflow_cmd=expand
    )
    evidence = data.get("evidence") or {}
    art_evals = evidence.get("artifact_evaluations") or ()
    if art_evals:
        art_lines: list[str] = []
        for ae in art_evals:
            in_str = _format_evidence_inputs_preview(ae.get("causal_inputs"))
            parts = [f"inputs: {in_str}", f"why: {ae.get('selection_reason')}"]
            if ae.get("primary_act_id"):
                parts.append(f"primary: {ae['primary_act_id']}")
            drifts_str = _format_evidence_drifts_preview(ae.get("direct_drifts"), ae.get("transitive_via"))
            if drifts_str:
                parts.append(f"drifted: {drifts_str}")
            art_lines.append(
                f"{format_display_handle(ae.get('artifact_handle'))} "
                f"[{ae.get('evidence_role')}, coverage={ae.get('coverage_status')}] ({'; '.join(parts)})"
            )
        _append_section_lines(lines, "ARTIFACT LINEAGE", art_lines, limit=DEFAULT_ACTIVITY_EDGES_LIMIT, overflow_cmd=expand)
    test_evals = evidence.get("test_evaluations") or ()
    if test_evals:
        test_lines: list[str] = []
        for te in test_evals:
            in_str = _format_evidence_inputs_preview(te.get("causal_inputs"))
            parts = [f"inputs: {in_str}", f"why: {te.get('selection_reason')}"]
            if te.get("retained_over"):
                ret_str = ", ".join(f"{r['act_id']} ({r['reason']})" for r in te["retained_over"][:3])
                parts.append(f"retained over: {ret_str}")
            if te.get("governed_by"):
                parts.append(f"governed_by: {te['governed_by']}")
            if te.get("superseded_by"):
                parts.append(f"superseded_by: {te['superseded_by']}")
            drifts_str = _format_evidence_drifts_preview(te.get("direct_drifts"), te.get("transitive_via"))
            if drifts_str:
                parts.append(f"drifted: {drifts_str}")
            test_lines.append(
                f"{te.get('nodeid')} [{te.get('status')}, {te.get('evidence_role')}, "
                f"coverage={te.get('coverage_status')}] ({'; '.join(parts)})"
            )
        _append_section_lines(lines, "TEST RESULTS", test_lines, limit=DEFAULT_ACTIVITY_EDGES_LIMIT, overflow_cmd=expand)
    elif act.get("test_result"):
        tr = act["test_result"]
        cases = tr.get("cases") or ()
        if cases:
            _append_section_lines(
                lines,
                "TEST RESULTS",
                [f"{c.get('nodeid')} [{c.get('status')}]" for c in cases],
                limit=DEFAULT_ACTIVITY_EDGES_LIMIT,
                overflow_cmd=expand,
            )
    if data.get("stdout", "").strip():
        lines.append("STDOUT:")
        lines.append(data["stdout"].rstrip("\n"))
    if data.get("stderr", "").strip():
        lines.append("STDERR:")
        lines.append(data["stderr"].rstrip("\n"))
    return "\n".join(lines) + "\n"


def format_show_version_text(data: dict[str, Any]) -> str:
    explicit_version = bool(data.get("explicit_version", False))
    behind_trunk = bool(data.get("behind_trunk", False))
    trunk_head_handle = data.get("trunk_head_handle")
    trunk_head_pub = data.get("trunk_head_pub")
    trunk_head_author = data.get("trunk_head_author")
    trunk_head_deleted = bool(data.get("trunk_head_deleted", False))

    view_tag = ""
    if not explicit_version and behind_trunk:
        basis_pub = data.get("basis_pub")
        if data.get("is_local_draft"):
            view_tag = f" [local draft, basis pub #{basis_pub}]"
        else:
            view_tag = f" [local basis, pub #{basis_pub}]"

    lines = [
        f"version: {data['handle']}{view_tag} | tier={data['tier']} | size={data['size']}B | sha256={data['sha256_short']}"
    ]

    if data.get("state") in {"empty", "deleted", "metadata_only", "unavailable"}:
        lines[0] += f" | state={data['state']}"
    head_meta_parts: list[str] = []
    if trunk_head_author:
        head_meta_parts.append(str(trunk_head_author))
    if trunk_head_pub is not None:
        head_meta_parts.append(f"pub #{trunk_head_pub}")
    head_meta = f" [{', '.join(head_meta_parts)}]" if head_meta_parts else ""

    if not explicit_version and behind_trunk and trunk_head_handle:
        if trunk_head_deleted:
            lines.append(
                f"warning: trunk head deleted this path at {trunk_head_handle}{head_meta} (run `pf sync`)"
            )
        else:
            lines.append(
                f"warning: trunk head is ahead at {trunk_head_handle}{head_meta} "
                f"(run `pf show {trunk_head_handle}` or `pf sync`)"
            )
    elif explicit_version and trunk_head_handle and trunk_head_handle != data.get("handle"):
        if trunk_head_deleted:
            lines.append(f"note: trunk head deleted this path at {trunk_head_handle}{head_meta}")
        else:
            lines.append(f"note: trunk head is {trunk_head_handle}{head_meta}")

    if data.get("symbols"):
        lines.append(f"symbols: {', '.join(data['symbols'])}")
    if data.get("merge_parents"):
        mp = ", ".join(f"{p['role']}:{p['handle']}({p['author_label']})" for p in data["merge_parents"])
        lines.append(f"merge_parents: {mp}")
    prod_cands = data.get("producer_candidates") or ()
    art_ev = data.get("artifact_evidence")
    if prod_cands and data.get("producer_ambiguous"):
        lines.append(f"PRODUCER CANDIDATES (ambiguous, {len(prod_cands)}):")
        for cand in prod_cands:
            lines.append(f"  {cand.get('compact') or cand.get('act_id')}")
    elif isinstance(art_ev, dict):
        in_str = _format_evidence_inputs_preview(art_ev.get("causal_inputs"))
        parts = [f"inputs: {in_str}", f"why: {art_ev.get('selection_reason')}"]
        drifts_str = _format_evidence_drifts_preview(art_ev.get("direct_drifts"), art_ev.get("transitive_via"))
        if drifts_str:
            parts.append(f"drifted: {drifts_str}")
        lines.append(
            f"PRODUCER: {art_ev.get('primary_act_id')} [coverage={art_ev.get('coverage_status')}] ({'; '.join(parts)})"
        )
    defined_tests = data.get("defined_tests") or ()
    if defined_tests:
        dt_lines: list[str] = []
        for dt in defined_tests:
            in_str = _format_evidence_inputs_preview(dt.get("causal_inputs"))
            parts = [f"inputs: {in_str}", f"why: {dt.get('selection_reason')}"]
            if dt.get("retained_over"):
                ret_str = ", ".join(f"{r['act_id']} ({r['reason']})" for r in dt["retained_over"][:3])
                parts.append(f"retained over: {ret_str}")
            drifts_str = _format_evidence_drifts_preview(dt.get("direct_drifts"), dt.get("transitive_via"))
            if drifts_str:
                parts.append(f"drifted: {drifts_str}")
            dt_lines.append(
                f"{dt.get('nodeid')} [{dt.get('status')}, {dt.get('act_id')}, "
                f"coverage={dt.get('coverage_status')}] ({'; '.join(parts)})"
            )
        _append_section_lines(
            lines,
            "DEFINED TESTS",
            dt_lines,
            limit=DEFAULT_ACTIVITY_EDGES_LIMIT,
            overflow_cmd=f"pf show {data['handle']} --json",
        )
    imp_sum = data.get("impact_summary")
    if isinstance(imp_sum, dict):
        dep_items: list[str] = []
        for item in imp_sum.get("stale_artifacts") or ():
            dep_items.append(f"stale artifact: {item.get('compact') or item.get('handle')}")
        for item in imp_sum.get("ambiguous_artifacts") or ():
            dep_items.append(f"ambiguous artifact: {item.get('compact') or item.get('handle')}")
        for item in imp_sum.get("stale_tests") or ():
            dep_items.append(f"stale test: {item.get('compact') or item.get('nodeid')}")
        for item in imp_sum.get("failed_tests") or ():
            dep_items.append(f"failed test: {item.get('compact') or item.get('nodeid')}")
        for item in imp_sum.get("fresh_artifacts") or ():
            dep_items.append(f"fresh artifact: {item.get('compact') or item.get('handle')}")
        for item in imp_sum.get("fresh_tests") or ():
            if item.get("status") not in ("fail", "error"):
                dep_items.append(f"fresh test: {item.get('compact') or item.get('nodeid')}")
        for item in imp_sum.get("unknown_coverage") or ():
            dep_items.append(f"unknown: {item.get('compact') or item.get('target_id')}")
        if dep_items:
            _append_section_lines(
                lines,
                f"DEPENDENTS (coverage={imp_sum.get('coverage_status')})",
                dep_items,
                limit=5,
                overflow_cmd=f"pf impact {data['path']}",
            )
    for n in data.get("notes") or ():
        lines.append(f'note [{n["session"]}]: "{n["note"]}"')
    if data.get("content"):
        if int(data.get("tier", 1)) == 1:
            lines.append(f"hint: raw content without headers -> pf cat {data['handle']}")
        lines.append("CONTENT:")
        lines.append(str(data["content"]).rstrip("\n"))
    return "\n".join(lines) + "\n"


def format_note_text(result: dict[str, Any]) -> str:
    return f"Saved {result['scope']} for {result['handle']}: \"{compact_text(result['note'], 160)}\"\n"


def format_diff_drafts_text(data: dict[str, Any], *, stat_only: bool = False) -> str:
    changes = data.get("changes") or []
    if not changes:
        return "diff: 0 draft changes in this session\n"
    blocks: list[str] = []
    for entry in changes:
        syms = entry.get("symbols") or []
        sym_tag = f" [{' '.join(syms[:6])}]" if syms else ""
        header = f"{entry['path']} ({entry['action']}, {entry['draft']}, {entry['delta']}){sym_tag}"
        if stat_only or not entry.get("diff"):
            blocks.append(header)
        else:
            blocks.append(f"{header}\n{entry['diff'].rstrip()}")
    return "\n\n".join(blocks) + "\n"


def format_diff_versions_text(data: dict[str, Any], *, stat_only: bool = False) -> str:
    syms = data.get("symbols") or []
    sym_tag = f" [{' '.join(syms[:6])}]" if syms else ""
    header = f"{data['left']} -> {data['right']}  {data['delta']}  mode {data['mode_before']} -> {data['mode_after']}{sym_tag}"
    if stat_only or not data.get("diff"):
        return header + "\n"
    return f"{header}\n{data['diff'].rstrip()}\n"


# ---------------------------------------------------------------------------
# Multi-command bash receipt automatic-reminder deduplication (TB4-R4-4.1)
# ---------------------------------------------------------------------------

_MUTATION_HEADER_RE = re.compile(r"^(?:synced: |published: #)")
_EXPLICIT_HEADER_RE = re.compile(r"^(?:session: |check: |impact: )")
_STALE_SECTION_RE = re.compile(r"^(STALE ARTIFACTS|STALE TESTS)(?: \(\d+\))?:(.*)$")


def _extract_stale_section_items(lines: Sequence[str], start_idx: int) -> tuple[str, list[str], int]:
    """Return `(section_kind, item_lines, end_idx)` for a `STALE ARTIFACTS`/`STALE TESTS` block."""
    match = _STALE_SECTION_RE.match(lines[start_idx])
    assert match is not None
    kind = match.group(1)
    inline = match.group(2).strip()
    items: list[str] = []
    if inline and inline != "none" and not inline.startswith("+"):
        items.append(inline)
    end_idx = start_idx + 1
    while end_idx < len(lines) and lines[end_idx].startswith("  "):
        stripped = lines[end_idx].strip()
        if stripped and not stripped.startswith("... (+") and not stripped.startswith("+"):
            items.append(stripped)
        end_idx += 1
    return kind, items, end_idx


def dedupe_multi_command_receipt_output(output: str) -> str:
    """Remove duplicate automatic stale blocks from earlier `pf sync`/`pf publish` outputs in one receipt.

    Preserves every command's own result (`synced:`, `published:`, `PULLED:`, `CHANGES:`, `local:`),
    all stderr/error lines, and every explicit `pf status` / `pf check` / `pf impact` snapshot verbatim.
    Only strips an earlier mutation's `STALE ARTIFACTS` / `STALE TESTS` auto-reminder block when a later
    explicit snapshot in the same receipt already covers all of its listed stale items.
    """
    if not output or ("STALE TESTS" not in output and "STALE ARTIFACTS" not in output):
        return output
    trailing_nl = output.endswith("\n")
    lines = output.splitlines()

    # Collect items shown by explicit snapshot sections (`session:` / `check:` / `impact:`).
    explicit_items_by_kind: dict[str, set[str]] = {"STALE ARTIFACTS": set(), "STALE TESTS": set()}
    explicit_sections_after: dict[str, int] = {}
    in_explicit = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if _EXPLICIT_HEADER_RE.match(line):
            in_explicit = True
            i += 1
            continue
        if _MUTATION_HEADER_RE.match(line) or line.startswith("local: basis #"):
            in_explicit = False
            i += 1
            continue
        if in_explicit and _STALE_SECTION_RE.match(line):
            kind, items, end_idx = _extract_stale_section_items(lines, i)
            if items:
                explicit_items_by_kind[kind].update(items)
                explicit_sections_after[kind] = max(explicit_sections_after.get(kind, -1), i)
            i = end_idx
            continue
        i += 1

    if not explicit_sections_after:
        return output

    # Strip duplicate auto-reminder blocks inside earlier `synced:` / `published:` outputs.
    out_lines: list[str] = []
    in_mutation = False
    changed = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if _MUTATION_HEADER_RE.match(line):
            in_mutation = True
            out_lines.append(line)
            i += 1
            continue
        if line.startswith("local: basis #"):
            in_mutation = False
            out_lines.append(line)
            i += 1
            continue
        if _EXPLICIT_HEADER_RE.match(line):
            in_mutation = False
            out_lines.append(line)
            i += 1
            continue
        if in_mutation and _STALE_SECTION_RE.match(line):
            kind, items, end_idx = _extract_stale_section_items(lines, i)
            later_pos = explicit_sections_after.get(kind, -1)
            if later_pos > i and items and set(items).issubset(explicit_items_by_kind[kind]):
                changed = True
                i = end_idx
                continue
        out_lines.append(line)
        i += 1

    if not changed:
        return output
    return "\n".join(out_lines) + ("\n" if trailing_nl else "")
