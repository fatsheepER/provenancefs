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
AUTO_REMINDER_MAX_CHARS = 600
EXPLICIT_RISK_SUMMARY_MAX_CHARS = 1200
AUTO_REMINDER_MAX_PATH_CHARS = 64
AUTO_REMINDER_CJK_MAX_PATH_CHARS = 48
EXPLICIT_SUMMARY_MAX_PATH_CHARS = 96
EXPLICIT_SUMMARY_CJK_MAX_PATH_CHARS = 72
AUTO_MAX_DRIFTS_PER_ITEM = 2
EXPLICIT_MAX_DRIFTS_PER_ITEM = 3
DEFAULT_ACTIVITY_EDGES_LIMIT = 10
DEFAULT_IMPACT_FRESH_LIMIT = 10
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


def _has_multibyte_chars(text: str) -> bool:
    return any(ord(ch) > 127 for ch in text)


def _effective_path_limit(text: str, *, ascii_max: int | None, cjk_max: int | None = None) -> int | None:
    if ascii_max is None:
        return None
    if cjk_max is not None and _has_multibyte_chars(text):
        return min(ascii_max, cjk_max)
    return ascii_max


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
        path_max = None if max_len is None else max(8, max_len - len(suffix))
        return f"{format_display_path(text[: match.start()], max_len=path_max)}{suffix}"
    return format_display_path(text, max_len=max_len)


def format_display_nodeid(nodeid: Any, *, max_len: int | None = None) -> str:
    """Sanitize and bound `path::case_name` nodeids while preserving the test case suffix."""
    escaped = _escape_path_controls(str(nodeid or ""))
    if max_len is None or len(escaped) <= max_len:
        return escaped
    if "::" in escaped:
        path_part, case_part = escaped.split("::", 1)
        suffix = f"::{case_part}"
        if len(suffix) < max_len - 8:
            path_budget = max_len - len(suffix)
            return f"{format_display_path(path_part, max_len=path_budget)}{suffix}"
    return format_display_path(escaped, max_len=max_len)


def format_display_drift(
    drift: Any,
    *,
    max_path_len: int | None = None,
    cjk_path_len: int | None = None,
) -> str:
    """Format an `InputDrift` with optional path elision while preserving version/deleted facts."""
    if max_path_len is None:
        return drift.format_short()
    raw_path = str(getattr(drift, "input_path", "") or "")
    eff_max = _effective_path_limit(raw_path, ascii_max=max_path_len, cjk_max=cjk_path_len)
    disp_path = format_display_path(raw_path, max_len=eff_max)
    built_vid = int(getattr(drift, "built_from_version_id", 0) or 0)
    built_ver = getattr(drift, "built_from_version", None)
    built_is_draft = bool(getattr(drift, "built_from_is_draft", False))
    if built_vid <= 0:
        built_h = f"{disp_path} (pending)"
    else:
        tag = f"@~{built_ver}" if built_is_draft else f"@v{built_ver}"
        built_h = f"{disp_path}{tag}"
    deleted = bool(getattr(drift, "deleted", False))
    cur_ver = getattr(drift, "current_version", None)
    cur_vid = getattr(drift, "current_version_id", None)
    cur_is_draft = bool(getattr(drift, "is_draft", False))
    if deleted or cur_ver is None:
        return f"from {built_h}, now deleted"
    if cur_vid is not None and int(cur_vid) < 0:
        cur_tag = "pending"
    else:
        cur_tag = f"@~{cur_ver}" if cur_is_draft else f"@v{cur_ver}"
    return f"from {built_h}, now {cur_tag}"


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


def _stale_test_sort_key(test: Any) -> tuple[int, int, str, str]:
    rank = getattr(test, "scope_rank", None)
    nodeid = str(getattr(test, "nodeid", ""))
    framework = str(getattr(test, "framework", ""))
    raw_status = str(getattr(test, "last_status", getattr(test, "status", "")) or "").lower()
    severity = 0 if raw_status in ("fail", "error") else 1
    if rank is not None:
        return (int(rank), severity, nodeid, framework)
    file_path = getattr(test, "file_path", None)
    if not file_path or "/" not in str(file_path):
        return (2, severity, nodeid, framework)
    if getattr(test, "in_trunk", False):
        return (0, severity, nodeid, framework)
    if getattr(test, "in_trunk_dir", True):
        return (1, severity, nodeid, framework)
    if framework == "script":
        return (3, severity, nodeid, framework)
    return (2, severity, nodeid, framework)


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


def _format_stale_artifact_line(
    art: Any,
    *,
    show_all: bool,
    max_path_len: int | None,
    cjk_path_len: int | None,
    max_drifts: int | None,
) -> tuple[str, bool, str]:
    """Return `(formatted_line, had_collapsed_drifts, expand_handle)` for a stale artifact."""
    handle = str(getattr(art, "handle", getattr(art, "artifact_path", "")) or "")
    if show_all or max_path_len is None:
        return art.format_compact(), False, handle
    eff_target_max = _effective_path_limit(handle, ascii_max=max_path_len, cjk_max=cjk_path_len)
    art_h = format_display_handle(handle, max_len=eff_target_max)
    drift_path_max = max(24, max_path_len - 12)
    drift_cjk_max = max(20, (cjk_path_len or max_path_len) - 10)
    direct = tuple(getattr(art, "direct_drifts", ()) or ())
    collapsed = False
    if direct:
        limit = len(direct) if max_drifts is None else max(1, max_drifts)
        shown = [format_display_drift(d, max_path_len=drift_path_max, cjk_path_len=drift_cjk_max) for d in direct[:limit]]
        rem = len(direct) - len(shown)
        reasons = "; ".join(shown)
        if rem > 0:
            reasons += f" (+{rem} more)"
            collapsed = True
        return f"{art_h} ({reasons})", collapsed, handle
    via = tuple(getattr(art, "transitive_via", ()) or ())
    via_limit = len(via) if max_drifts is None else max(1, max_drifts)
    via_shown = [
        format_display_path(p, max_len=_effective_path_limit(str(p), ascii_max=drift_path_max, cjk_max=drift_cjk_max))
        for p in via[:via_limit]
    ]
    via_str = ", ".join(via_shown)
    if len(via) > len(via_shown):
        via_str += f" (+{len(via) - len(via_shown)} more)"
        collapsed = True
    roots = tuple(getattr(art, "root_drifts", ()) or ())
    if roots:
        r_limit = len(roots) if max_drifts is None else max(1, max_drifts)
        r_shown = [format_display_drift(d, max_path_len=drift_path_max, cjk_path_len=drift_cjk_max) for d in roots[:r_limit]]
        r_str = "; ".join(r_shown)
        if len(roots) > len(r_shown):
            r_str += f" (+{len(roots) - len(r_shown)} more)"
            collapsed = True
        return f"{art_h} (via {via_str}; {r_str})", collapsed, handle
    return f"{art_h} (via {via_str})", collapsed, handle


def _format_stale_test_line(
    test: Any,
    *,
    show_all: bool,
    max_path_len: int | None,
    cjk_path_len: int | None,
    max_drifts: int | None,
) -> tuple[str, bool, str]:
    """Return `(formatted_line, had_collapsed_drifts, act_id)` for a stale test."""
    act_id = str(getattr(test, "act_id", "") or "")
    if show_all or max_path_len is None:
        return test.format_compact(), False, act_id
    raw_nid = str(getattr(test, "nodeid", "") or "")
    eff_target_max = _effective_path_limit(raw_nid, ascii_max=max_path_len, cjk_max=cjk_path_len)
    disp_nid = format_display_nodeid(raw_nid, max_len=eff_target_max)
    badge = f"[{getattr(test, 'last_status', '')}, {act_id}]"
    drift_path_max = max(24, max_path_len - 12)
    drift_cjk_max = max(20, (cjk_path_len or max_path_len) - 10)
    direct = tuple(getattr(test, "direct_drifts", ()) or ())
    collapsed = False
    if direct:
        limit = len(direct) if max_drifts is None else max(1, max_drifts)
        shown = [format_display_drift(d, max_path_len=drift_path_max, cjk_path_len=drift_cjk_max) for d in direct[:limit]]
        rem = len(direct) - len(shown)
        reasons = "; ".join(shown)
        if rem > 0:
            reasons += f" (+{rem} more)"
            collapsed = True
        return f"{disp_nid} {badge} ({reasons})", collapsed, act_id
    via = tuple(getattr(test, "transitive_via", ()) or ())
    via_limit = len(via) if max_drifts is None else max(1, max_drifts)
    via_shown = [
        format_display_path(p, max_len=_effective_path_limit(str(p), ascii_max=drift_path_max, cjk_max=drift_cjk_max))
        for p in via[:via_limit]
    ]
    via_str = ", ".join(via_shown)
    if len(via) > len(via_shown):
        via_str += f" (+{len(via) - len(via_shown)} more)"
        collapsed = True
    roots = tuple(getattr(test, "root_drifts", ()) or ())
    if roots:
        r_limit = len(roots) if max_drifts is None else max(1, max_drifts)
        r_shown = [format_display_drift(d, max_path_len=drift_path_max, cjk_path_len=drift_cjk_max) for d in roots[:r_limit]]
        r_str = "; ".join(r_shown)
        if len(roots) > len(r_shown):
            r_str += f" (+{len(roots) - len(r_shown)} more)"
            collapsed = True
        return f"{disp_nid} {badge} (via {via_str}; {r_str})", collapsed, act_id
    return f"{disp_nid} {badge} (via {via_str})", collapsed, act_id


def _format_failed_test_line(
    test: Any,
    *,
    show_all: bool,
    max_path_len: int | None,
    cjk_path_len: int | None,
) -> str:
    if show_all or max_path_len is None:
        return test.format_compact()
    raw_nid = str(getattr(test, "nodeid", "") or "")
    disp_nid = format_display_nodeid(
        raw_nid,
        max_len=_effective_path_limit(raw_nid, ascii_max=max_path_len, cjk_max=cjk_path_len),
    )
    msg_head = getattr(test, "message_head", None)
    tail = f" - {compact_text(msg_head, 64)}" if msg_head else ""
    last_ev = getattr(test, "last_trusted_evidence", None)
    act_id = getattr(test, "act_id", "")
    prior = f" (last pass: {last_ev.act_id})" if last_ev is not None and last_ev.act_id != act_id else ""
    return f"{disp_nid} [{getattr(test, 'status', '')}, {act_id}]{tail}{prior}"


def _format_ambiguous_artifact_line(
    art: Any,
    *,
    show_all: bool,
    max_path_len: int | None,
    cjk_path_len: int | None,
) -> str:
    if show_all or max_path_len is None:
        return art.format_compact()
    handle = str(getattr(art, "handle", getattr(art, "artifact_path", "")) or "")
    disp_h = format_display_handle(
        handle,
        max_len=_effective_path_limit(handle, ascii_max=max_path_len, cjk_max=cjk_path_len),
    )
    cands = tuple(getattr(art, "candidates", ()) or ())
    parts: list[str] = []
    drift_max = max(24, max_path_len - 16)
    for c in cands[:2]:
        state = "stale" if c.is_stale else "fresh"
        if c.is_primary:
            state = f"primary, {state}"
        if c.direct_drifts:
            d0 = format_display_drift(c.direct_drifts[0], max_path_len=drift_max, cjk_path_len=cjk_path_len)
            extra = f" (+{len(c.direct_drifts) - 1})" if len(c.direct_drifts) > 1 else ""
            parts.append(f"{c.act_id} [{state}: {d0}{extra}]")
        else:
            in_p = [
                format_display_path(p, max_len=_effective_path_limit(str(p), ascii_max=drift_max, cjk_max=cjk_path_len))
                for p in c.input_paths[:1]
            ]
            in_str = ", ".join(in_p) if in_p else "0 inputs"
            if len(c.input_paths) > 1:
                in_str += f" (+{len(c.input_paths) - 1})"
            parts.append(f"{c.act_id} [{state}: {in_str}]")
    if len(cands) > 2:
        parts.append(f"+{len(cands) - 2} more")
    return f"{disp_h} ({len(cands)} candidate producers: {'; '.join(parts)})"


def _format_unknown_coverage_line(
    item: Any,
    *,
    show_all: bool,
    max_path_len: int | None,
    cjk_path_len: int | None,
) -> str:
    if show_all or max_path_len is None:
        return item.format_compact()
    raw_tid = str(getattr(item, "target_id", "") or "")
    disp_tid = format_display_nodeid(
        raw_tid,
        max_len=_effective_path_limit(raw_tid, ascii_max=max_path_len, cjk_max=cjk_path_len),
    )
    last_status = getattr(item, "last_status", None)
    status_part = f"{last_status}, " if last_status is not None else ""
    return f"{disp_tid} [{status_part}{getattr(item, 'act_id', '')}] ({getattr(item, 'input_completeness', '')}: {getattr(item, 'reason', '')})"


def _format_fresh_artifact_line(
    art: Any,
    *,
    show_all: bool,
    max_path_len: int | None,
    cjk_path_len: int | None,
) -> str:
    if show_all or max_path_len is None:
        return art.format_compact()
    handle = str(getattr(art, "handle", getattr(art, "artifact_path", "")) or "")
    disp_h = format_display_handle(
        handle,
        max_len=_effective_path_limit(handle, ascii_max=max_path_len, cjk_max=cjk_path_len),
    )
    cmd_preview = compact_text(getattr(art, "producer_cmd", ""), 80)
    return f"{disp_h} (by {getattr(art, 'producer_act_id', '')}: {cmd_preview})"


def _format_fresh_test_line(
    test: Any,
    *,
    show_all: bool,
    max_path_len: int | None,
    cjk_path_len: int | None,
) -> str:
    if show_all or max_path_len is None:
        return test.format_compact()
    raw_nid = str(getattr(test, "nodeid", "") or "")
    disp_nid = format_display_nodeid(
        raw_nid,
        max_len=_effective_path_limit(raw_nid, ascii_max=max_path_len, cjk_max=cjk_path_len),
    )
    status = getattr(test, "status", "")
    msg_head = getattr(test, "message_head", None)
    tail = f" - {compact_text(msg_head, 64)}" if msg_head and str(status) in ("fail", "error") else ""
    peer_label = getattr(test, "author_label", None) or getattr(test, "session_id", None)
    peer_tag = f", peer {peer_label}" if getattr(test, "peer_verified", False) and peer_label else ""
    return f"{disp_nid} [{status}, {getattr(test, 'act_id', '')}{peer_tag}]{tail}"


def _shrink_single_item_preserving_handle(line: str, max_chars: int) -> str:
    """Trim an oversized single item line to `<= max_chars` while keeping `[status, aN]` or `@vN/@~N` intact."""
    if len(line) <= max_chars:
        return line
    if max_chars <= 8:
        return line[:max_chars]
    # Preserve `[pass, a1]` / `[fail, a10]` badge if present.
    badge_match = re.search(r" \[[^\]]+\]", line)
    if badge_match is not None:
        prefix_raw = line[: badge_match.start()]
        badge = badge_match.group(0)
        rest = line[badge_match.end() :]
        # Keep drift count tail like `(+23 more))` if present.
        more_match = re.search(r"\(\+\d+ more\)\)?$", rest)
        tail_note = f" ({more_match.group(0).rstrip(')')})" if more_match else ""
        fixed_len = len(badge) + len(tail_note)
        if fixed_len + 10 <= max_chars:
            avail_prefix = max_chars - fixed_len
            indent = "  " if prefix_raw.startswith("  ") else ""
            body_prefix = prefix_raw[len(indent) :]
            short_prefix = indent + format_display_nodeid(body_prefix, max_len=max(8, avail_prefix - len(indent)))
            cand = f"{short_prefix}{badge}{tail_note}"
            if len(cand) <= max_chars:
                return cand
        if len(badge) + 10 <= max_chars:
            avail_prefix = max_chars - len(badge)
            indent = "  " if prefix_raw.startswith("  ") else ""
            body_prefix = prefix_raw[len(indent) :]
            short_prefix = indent + format_display_nodeid(body_prefix, max_len=max(8, avail_prefix - len(indent)))
            return f"{short_prefix}{badge}"
    # Preserve leading artifact handle `path@vN` / `path@~N`.
    handle_match = re.match(r"^(\s*)(\S+@[v~]\d+)(.*)$", line)
    if handle_match is not None:
        indent, handle, rest = handle_match.groups()
        more_match = re.search(r"\(\+\d+ more\)\)?$", rest)
        tail_note = f" ({more_match.group(0).rstrip(')')})" if more_match else ""
        avail_h = max_chars - len(indent) - len(tail_note)
        if avail_h >= 12:
            cand = f"{indent}{format_display_handle(handle, max_len=avail_h)}{tail_note}"
            if len(cand) <= max_chars:
                return cand
    return format_display_path(line, max_len=max_chars)


def _render_budgeted_list_section(
    header: str,
    item_lines: Sequence[str],
    *,
    total_count: int,
    budget_chars: int,
    item_limit: int,
    expand_cmd: str,
    tier_b_footer: str | None = None,
    allow_inline_single: bool = True,
    collapsed_single_hint: str | None = None,
) -> tuple[list[str], int]:
    """Render a section strictly within `budget_chars`, keeping counts, short handles, and expand hints."""
    if total_count == 0 and not tier_b_footer:
        return [], 0
    if total_count == 0 and tier_b_footer:
        line = f"{header} (0): {tier_b_footer}"
        if len(line) > budget_chars:
            line = _shrink_single_item_preserving_handle(line, budget_chars)
        return [line], 0

    if allow_inline_single and total_count == 1 and not tier_b_footer and item_lines:
        inline = f"{header}: {item_lines[0]}"
        hint_line = f"  hint: {collapsed_single_hint}" if collapsed_single_hint else None
        if hint_line and len(inline) + 1 + len(hint_line) <= budget_chars:
            return [inline, hint_line], 1
        if len(inline) <= budget_chars:
            return [inline], 1
        avail = max(16, budget_chars - len(header) - 2)
        if hint_line and budget_chars - len(header) - 2 - 1 - len(hint_line) >= 28:
            shrunk = _shrink_single_item_preserving_handle(
                item_lines[0], budget_chars - len(header) - 2 - 1 - len(hint_line)
            )
            return [f"{header}: {shrunk}", hint_line], 1
        shrunk = _shrink_single_item_preserving_handle(item_lines[0], avail)
        return [f"{header}: {shrunk}"], 1

    head_line = f"{header} ({total_count}):"
    if len(head_line) >= budget_chars:
        return [head_line[:budget_chars]], 0

    lines: list[str] = [head_line]
    used = len(head_line)
    tb_line = f"  {tier_b_footer}" if tier_b_footer else None
    tb_cost = (1 + len(tb_line)) if tb_line else 0

    capped = list(item_lines[:item_limit])
    kept = 0
    reserve_tb = tb_cost if (tb_line and used + tb_cost <= budget_chars) else 0
    for raw_item in capped:
        item_line = f"  {raw_item}"
        rem_after = total_count - (kept + 1)
        overflow_line = f"  ... (+{rem_after} more; run `{expand_cmd}`)" if rem_after > 0 else None
        ov_cost = (1 + len(overflow_line)) if overflow_line else 0
        projected = used + 1 + len(item_line) + ov_cost + reserve_tb
        if projected <= budget_chars:
            lines.append(item_line)
            used += 1 + len(item_line)
            kept += 1
        else:
            if kept == 0:
                rem_after_one = max(0, total_count - 1)
                ov_one = f"  ... (+{rem_after_one} more; run `{expand_cmd}`)" if rem_after_one > 0 else None
                ov_one_cost = (1 + len(ov_one)) if ov_one else 0
                avail_one = budget_chars - used - 1 - ov_one_cost - reserve_tb
                if avail_one < 18:
                    avail_one = budget_chars - used - 1 - ov_one_cost
                if avail_one >= 18:
                    shrunk = _shrink_single_item_preserving_handle(item_line, avail_one)
                    lines.append(shrunk)
                    used += 1 + len(shrunk)
                    kept = 1
                elif budget_chars - used - 1 >= 18:
                    # Drop overflow footer only if even minimal item + footer cannot both fit;
                    # prefer compact summary line with expand command.
                    compact_ov = f"  (+{total_count} item(s); run `{expand_cmd}`)"
                    if used + 1 + len(compact_ov) <= budget_chars:
                        lines.append(compact_ov)
                        used += 1 + len(compact_ov)
                        return lines, 0
            break

    rem_final = total_count - kept
    if rem_final > 0:
        ov_line = f"  ... (+{rem_final} more; run `{expand_cmd}`)"
        if used + 1 + len(ov_line) <= budget_chars:
            lines.append(ov_line)
            used += 1 + len(ov_line)
        else:
            short_ov = f"  (+{rem_final} more; `{expand_cmd}`)"
            if used + 1 + len(short_ov) <= budget_chars:
                lines.append(short_ov)
                used += 1 + len(short_ov)
    elif collapsed_single_hint and kept == 1:
        hint_line = f"  hint: {collapsed_single_hint}"
        if used + 1 + len(hint_line) <= budget_chars:
            lines.append(hint_line)
            used += 1 + len(hint_line)

    if tb_line and used + 1 + len(tb_line) <= budget_chars:
        lines.append(tb_line)
        used += 1 + len(tb_line)

    return lines, kept


def _render_explicit_risk_sections(
    *,
    tier_a_stale_art: Sequence[Any],
    tier_b_stale_art: Sequence[Any],
    ambig_artifacts: Sequence[Any],
    tier_a_stale_tests: Sequence[Any],
    tier_b_stale_tests: Sequence[Any],
    failed_tests: Sequence[Any],
    unknown_cov: Sequence[Any],
    show_all: bool,
    expand_cmd: str,
    emit_empty_stale_artifacts: bool = True,
    budget_chars: int = EXPLICIT_RISK_SUMMARY_MAX_CHARS,
) -> dict[str, list[str]]:
    """Render all 5 explicit risk summary sections within the frozen 1,200-char budget (lossless on `--all`)."""
    ordered_ambig = sorted(ambig_artifacts, key=_stale_artifact_sort_key)
    ordered_failed = sorted(failed_tests, key=_stale_test_sort_key)

    if show_all:
        out: dict[str, list[str]] = {
            "stale_artifacts": [],
            "ambiguous_artifacts": [],
            "stale_tests": [],
            "failed_tests": [],
            "unknown_coverage": [],
        }
        all_art = [*tier_a_stale_art, *tier_b_stale_art]
        if all_art or emit_empty_stale_artifacts:
            _append_section_lines(out["stale_artifacts"], "STALE ARTIFACTS", [a.format_compact() for a in all_art], limit=None)
        if ordered_ambig:
            _append_section_lines(
                out["ambiguous_artifacts"], "AMBIGUOUS ARTIFACTS", [a.format_compact() for a in ordered_ambig], limit=None
            )
        all_tests = [*tier_a_stale_tests, *tier_b_stale_tests]
        if all_tests:
            _append_section_lines(out["stale_tests"], "STALE TESTS", [t.format_compact() for t in all_tests], limit=None)
        if ordered_failed:
            _append_section_lines(
                out["failed_tests"], "FAILED TESTS", [t.format_compact() for t in ordered_failed], limit=None
            )
        if unknown_cov:
            _append_section_lines(
                out["unknown_coverage"], "UNKNOWN COVERAGE", [u.format_compact() for u in unknown_cov], limit=None
            )
        return out

    # Prepare compact formatted lines for each risk section.
    art_lines: list[str] = []
    art_collapsed = False
    art_first_handle = ""
    for idx, art in enumerate(tier_a_stale_art):
        ln, col, handle = _format_stale_artifact_line(
            art,
            show_all=False,
            max_path_len=EXPLICIT_SUMMARY_MAX_PATH_CHARS,
            cjk_path_len=EXPLICIT_SUMMARY_CJK_MAX_PATH_CHARS,
            max_drifts=EXPLICIT_MAX_DRIFTS_PER_ITEM,
        )
        art_lines.append(ln)
        if idx == 0:
            art_collapsed = col
            art_first_handle = handle

    test_lines: list[str] = []
    test_collapsed = False
    test_first_act = ""
    for idx, t in enumerate(tier_a_stale_tests):
        ln, col, act_id = _format_stale_test_line(
            t,
            show_all=False,
            max_path_len=EXPLICIT_SUMMARY_MAX_PATH_CHARS,
            cjk_path_len=EXPLICIT_SUMMARY_CJK_MAX_PATH_CHARS,
            max_drifts=EXPLICIT_MAX_DRIFTS_PER_ITEM,
        )
        test_lines.append(ln)
        if idx == 0:
            test_collapsed = col
            test_first_act = act_id

    failed_lines = [
        _format_failed_test_line(
            t,
            show_all=False,
            max_path_len=EXPLICIT_SUMMARY_MAX_PATH_CHARS,
            cjk_path_len=EXPLICIT_SUMMARY_CJK_MAX_PATH_CHARS,
        )
        for t in ordered_failed
    ]
    ambig_lines = [
        _format_ambiguous_artifact_line(
            a,
            show_all=False,
            max_path_len=EXPLICIT_SUMMARY_MAX_PATH_CHARS,
            cjk_path_len=EXPLICIT_SUMMARY_CJK_MAX_PATH_CHARS,
        )
        for a in ordered_ambig
    ]
    unknown_lines = [
        _format_unknown_coverage_line(
            u,
            show_all=False,
            max_path_len=EXPLICIT_SUMMARY_MAX_PATH_CHARS,
            cjk_path_len=EXPLICIT_SUMMARY_CJK_MAX_PATH_CHARS,
        )
        for u in unknown_cov
    ]

    tb_art_footer = (
        f"+{len(tier_b_stale_art)} unpublished local stale artifact(s) outside trunk dirs ({expand_cmd})"
        if tier_b_stale_art
        else None
    )
    tb_art_zero = (
        f"+{len(tier_b_stale_art)} unpublished local outside trunk dirs ({expand_cmd})"
        if tier_b_stale_art
        else None
    )
    tb_test_footer = (
        f"+{len(tier_b_stale_tests)} unpublished local stale test(s) outside trunk dirs ({expand_cmd})"
        if tier_b_stale_tests
        else None
    )

    specs: dict[str, dict[str, Any]] = {}
    if tier_a_stale_art or tier_b_stale_art:
        specs["stale_artifacts"] = dict(
            header="STALE ARTIFACTS",
            items=art_lines,
            total=len(tier_a_stale_art),
            limit=DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT,
            tier_b_footer=tb_art_zero if not tier_a_stale_art else tb_art_footer,
            collapsed_hint=(
                f"run `pf show {art_first_handle}` or `{expand_cmd}` for full drifts"
                if (art_collapsed and len(tier_a_stale_art) == 1 and art_first_handle)
                else None
            ),
        )
    if ambig_lines:
        specs["ambiguous_artifacts"] = dict(
            header="AMBIGUOUS ARTIFACTS",
            items=ambig_lines,
            total=len(ambig_lines),
            limit=DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT,
            tier_b_footer=None,
            collapsed_hint=None,
        )
    if tier_a_stale_tests or tier_b_stale_tests:
        specs["stale_tests"] = dict(
            header="STALE TESTS",
            items=test_lines,
            total=len(tier_a_stale_tests),
            limit=DEFAULT_STATUS_STALE_TESTS_LIMIT,
            tier_b_footer=tb_test_footer,
            collapsed_hint=(
                f"run `pf show {test_first_act}` or `{expand_cmd}` for full drifts"
                if (test_collapsed and len(tier_a_stale_tests) == 1 and test_first_act)
                else None
            ),
        )
    if failed_lines:
        specs["failed_tests"] = dict(
            header="FAILED TESTS",
            items=failed_lines,
            total=len(failed_lines),
            limit=DEFAULT_STATUS_STALE_TESTS_LIMIT,
            tier_b_footer=None,
            collapsed_hint=None,
        )
    if unknown_lines:
        specs["unknown_coverage"] = dict(
            header="UNKNOWN COVERAGE",
            items=unknown_lines,
            total=len(unknown_lines),
            limit=DEFAULT_STATUS_STALE_TESTS_LIMIT,
            tier_b_footer=None,
            collapsed_hint=None,
        )

    out = {
        "stale_artifacts": ["STALE ARTIFACTS: none"] if (emit_empty_stale_artifacts and "stale_artifacts" not in specs) else [],
        "ambiguous_artifacts": [],
        "stale_tests": [],
        "failed_tests": [],
        "unknown_coverage": [],
    }
    if not specs:
        return out

    # Account for fixed `STALE ARTIFACTS: none` line if present alongside other risk sections.
    fixed_none_chars = (len("STALE ARTIFACTS: none") + 1) if out["stale_artifacts"] else 0
    sep_chars = max(0, len(specs) - 1)
    avail_total = max(64, budget_chars - fixed_none_chars - sep_chars)

    # First pass: natural bounded size per section.
    natural: dict[str, tuple[list[str], int]] = {}
    for key, sp in specs.items():
        natural[key] = _render_budgeted_list_section(
            sp["header"],
            sp["items"],
            total_count=sp["total"],
            budget_chars=avail_total,
            item_limit=sp["limit"],
            expand_cmd=expand_cmd,
            tier_b_footer=sp["tier_b_footer"],
            collapsed_single_hint=sp["collapsed_hint"],
        )

    def _sec_len(lines_list: Sequence[str]) -> int:
        return len("\n".join(lines_list)) if lines_list else 0

    if sum(_sec_len(v[0]) for v in natural.values()) <= avail_total:
        for key, (sec_lines, _) in natural.items():
            out[key] = sec_lines
        return out

    # Priority order: failing > stale tests > stale artifacts > ambiguous > unknown.
    priority_order = [
        k
        for k in ("failed_tests", "stale_tests", "stale_artifacts", "ambiguous_artifacts", "unknown_coverage")
        if k in specs
    ]
    desired = {k: _sec_len(natural[k][0]) for k in priority_order}
    base_floor = min(160, max(80, avail_total // len(priority_order)))
    alloc = {k: min(desired[k], base_floor) for k in priority_order}
    surplus = avail_total - sum(alloc.values())
    for k in priority_order:
        if surplus <= 0:
            break
        need = max(0, desired[k] - alloc[k])
        give = min(need, surplus)
        alloc[k] += give
        surplus -= give

    rendered: dict[str, tuple[list[str], int]] = {}
    for k in priority_order:
        sp = specs[k]
        rendered[k] = _render_budgeted_list_section(
            sp["header"],
            sp["items"],
            total_count=sp["total"],
            budget_chars=alloc[k],
            item_limit=sp["limit"],
            expand_cmd=expand_cmd,
            tier_b_footer=sp["tier_b_footer"],
            collapsed_single_hint=sp["collapsed_hint"],
        )

    # Redistribute unused chars (from discrete line boundaries) to still-truncated higher-priority sections.
    leftover = avail_total - sum(_sec_len(rendered[k][0]) for k in priority_order)
    if leftover > 24:
        for k in priority_order:
            if leftover <= 24:
                break
            cur_lines, cur_kept = rendered[k]
            sp = specs[k]
            if cur_kept >= min(sp["total"], sp["limit"]):
                continue
            cur_used = _sec_len(cur_lines)
            new_budget = cur_used + leftover
            new_lines, new_kept = _render_budgeted_list_section(
                sp["header"],
                sp["items"],
                total_count=sp["total"],
                budget_chars=new_budget,
                item_limit=sp["limit"],
                expand_cmd=expand_cmd,
                tier_b_footer=sp["tier_b_footer"],
                collapsed_single_hint=sp["collapsed_hint"],
            )
            new_used = _sec_len(new_lines)
            if new_used <= new_budget and new_kept >= cur_kept:
                leftover -= new_used - cur_used
                rendered[k] = (new_lines, new_kept)

    for k in priority_order:
        out[k] = rendered[k][0]
    return out


def render_mutation_stale_blocks(
    stale_artifacts: Sequence[Any],
    stale_tests: Sequence[Any],
    *,
    max_chars: int = AUTO_REMINDER_MAX_CHARS,
) -> tuple[list[str], int, int]:
    """Render automatic mutation stale blocks (`publish` / `sync`) strictly within `max_chars` (frozen 600)."""
    tier_a_art, tier_b_art = _split_stale_artifacts_by_tier(stale_artifacts)
    tier_a_test, tier_b_test = _split_stale_tests_by_tier(stale_tests)
    if not tier_a_art and not tier_a_test:
        return [], 0, 0
    if max_chars <= 0:
        return [], 0, 0

    art_lines: list[str] = []
    art_collapsed = False
    art_first_handle = ""
    for idx, art in enumerate(tier_a_art):
        ln, col, handle = _format_stale_artifact_line(
            art,
            show_all=False,
            max_path_len=AUTO_REMINDER_MAX_PATH_CHARS,
            cjk_path_len=AUTO_REMINDER_CJK_MAX_PATH_CHARS,
            max_drifts=AUTO_MAX_DRIFTS_PER_ITEM,
        )
        art_lines.append(ln)
        if idx == 0:
            art_collapsed = col
            art_first_handle = handle

    test_lines: list[str] = []
    test_collapsed = False
    test_first_act = ""
    for idx, t in enumerate(tier_a_test):
        ln, col, act_id = _format_stale_test_line(
            t,
            show_all=False,
            max_path_len=AUTO_REMINDER_MAX_PATH_CHARS,
            cjk_path_len=AUTO_REMINDER_CJK_MAX_PATH_CHARS,
            max_drifts=AUTO_MAX_DRIFTS_PER_ITEM,
        )
        test_lines.append(ln)
        if idx == 0:
            test_collapsed = col
            test_first_act = act_id

    tb_art_footer = (
        f"+{len(tier_b_art)} unpublished local stale artifact(s) outside trunk dirs (pf status --all)"
        if tier_b_art
        else None
    )
    tb_test_footer = (
        f"+{len(tier_b_test)} unpublished local stale test(s) outside trunk dirs (pf status --all)"
        if tier_b_test
        else None
    )

    art_hint = (
        f"run `pf show {art_first_handle}` or `pf status --all` for all drifts"
        if (art_collapsed and len(tier_a_art) == 1 and art_first_handle)
        else None
    )
    test_hint = (
        f"run `pf show {test_first_act}` or `pf status --all` for all drifts"
        if (test_collapsed and len(tier_a_test) == 1 and test_first_act)
        else None
    )

    if tier_a_art and not tier_a_test:
        lines, kept_a = _render_budgeted_list_section(
            "STALE ARTIFACTS",
            art_lines,
            total_count=len(tier_a_art),
            budget_chars=max_chars,
            item_limit=DEFAULT_MUTATION_STALE_ARTIFACTS_LIMIT,
            expand_cmd="pf status",
            tier_b_footer=tb_art_footer,
            allow_inline_single=False,
            collapsed_single_hint=art_hint,
        )
        return lines, kept_a, 0

    if tier_a_test and not tier_a_art:
        lines, kept_t = _render_budgeted_list_section(
            "STALE TESTS",
            test_lines,
            total_count=len(tier_a_test),
            budget_chars=max_chars,
            item_limit=DEFAULT_MUTATION_STALE_TESTS_LIMIT,
            expand_cmd="pf status",
            tier_b_footer=tb_test_footer,
            allow_inline_single=False,
            collapsed_single_hint=test_hint,
        )
        return lines, 0, kept_t

    # Both non-empty: share `max_chars - 1` (newline between blocks), prioritizing STALE TESTS on surplus.
    avail = max(32, max_chars - 1)
    nat_a, kept_a_nat = _render_budgeted_list_section(
        "STALE ARTIFACTS",
        art_lines,
        total_count=len(tier_a_art),
        budget_chars=avail,
        item_limit=DEFAULT_MUTATION_STALE_ARTIFACTS_LIMIT,
        expand_cmd="pf status",
        tier_b_footer=tb_art_footer,
        allow_inline_single=False,
        collapsed_single_hint=art_hint,
    )
    nat_t, kept_t_nat = _render_budgeted_list_section(
        "STALE TESTS",
        test_lines,
        total_count=len(tier_a_test),
        budget_chars=avail,
        item_limit=DEFAULT_MUTATION_STALE_TESTS_LIMIT,
        expand_cmd="pf status",
        tier_b_footer=tb_test_footer,
        allow_inline_single=False,
        collapsed_single_hint=test_hint,
    )
    len_a = len("\n".join(nat_a))
    len_t = len("\n".join(nat_t))
    if len_a + len_t <= avail:
        return [*nat_a, *nat_t], kept_a_nat, kept_t_nat

    half = avail // 2
    bud_a = min(len_a, half)
    bud_t = min(len_t, avail - bud_a)
    if bud_a + bud_t < avail:
        extra = avail - (bud_a + bud_t)
        bud_a += min(extra, max(0, len_a - bud_a))

    out_a, kept_a = _render_budgeted_list_section(
        "STALE ARTIFACTS",
        art_lines,
        total_count=len(tier_a_art),
        budget_chars=bud_a,
        item_limit=DEFAULT_MUTATION_STALE_ARTIFACTS_LIMIT,
        expand_cmd="pf status",
        tier_b_footer=tb_art_footer,
        allow_inline_single=False,
        collapsed_single_hint=art_hint,
    )
    rem_for_t = max(0, avail - len("\n".join(out_a)))
    out_t, kept_t = _render_budgeted_list_section(
        "STALE TESTS",
        test_lines,
        total_count=len(tier_a_test),
        budget_chars=rem_for_t,
        item_limit=DEFAULT_MUTATION_STALE_TESTS_LIMIT,
        expand_cmd="pf status",
        tier_b_footer=tb_test_footer,
        allow_inline_single=False,
        collapsed_single_hint=test_hint,
    )
    return [*out_a, *out_t], kept_a, kept_t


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


def format_usage_error(
    message: str,
    help_text: str,
    *,
    json_mode: bool = False,
    toon_mode: bool = False,
) -> str:
    payload = {"error": message, "kind": "usage", "help": help_text.strip()}
    if json_mode:
        return json.dumps(payload, ensure_ascii=False) + "\n"
    if toon_mode:
        return to_toon(payload)
    return f"error: {message}\n{help_text.rstrip()}\n"


def format_cli_error(
    message: str,
    *,
    hint: str | None = None,
    json_mode: bool = False,
    toon_mode: bool = False,
) -> str:
    payload: dict[str, Any] = {"error": message, "kind": "error"}
    if hint:
        payload["help"] = hint
    if json_mode:
        return json.dumps(payload, ensure_ascii=False) + "\n"
    if toon_mode:
        return to_toon(payload)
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

    # Pre-compute the 5 explicit risk sections under the frozen 1,200-char budget (lossless on `--all`).
    ambig_artifacts = tuple(getattr(report.staleness, "ambiguous_artifacts", ()) or ())
    failed_tests = tuple(getattr(report.staleness, "failed_tests", ()) or ())
    risk_sections = _render_explicit_risk_sections(
        tier_a_stale_art=tier_a_stale,
        tier_b_stale_art=tier_b_stale,
        ambig_artifacts=ambig_artifacts,
        tier_a_stale_tests=tier_a_tests,
        tier_b_stale_tests=tier_b_tests,
        failed_tests=failed_tests,
        unknown_cov=unknown_cov,
        show_all=show_all,
        expand_cmd="pf status --all",
        emit_empty_stale_artifacts=True,
    )

    # 2. STALE ARTIFACTS (Tier A default max 5 + Tier B collapsed summary; lossless on --all).
    lines.extend(risk_sections["stale_artifacts"])

    # 2b. AMBIGUOUS ARTIFACTS (multiple visible producers with distinct causal inputs).
    lines.extend(risk_sections["ambiguous_artifacts"])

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
    lines.extend(risk_sections["stale_tests"])

    # 6b. FAILED TESTS (explicit non-drifted in-tree FAIL/ERROR; never masked by foreign passes).
    lines.extend(risk_sections["failed_tests"])

    # 6c. UNKNOWN COVERAGE (explicit evidence gaps; never silently treated as verified_clean).
    lines.extend(risk_sections["unknown_coverage"])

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


def format_impact_text(report: ImpactReport, *, show_all: bool = False) -> str:
    lines: list[str] = []
    if report.target_paths:
        if show_all:
            targets_label = ", ".join(report.target_paths)
        else:
            disp_targets = [
                format_display_path(
                    p,
                    max_len=_effective_path_limit(
                        str(p),
                        ascii_max=EXPLICIT_SUMMARY_MAX_PATH_CHARS,
                        cjk_max=EXPLICIT_SUMMARY_CJK_MAX_PATH_CHARS,
                    ),
                )
                for p in report.target_paths[:5]
            ]
            targets_label = ", ".join(disp_targets)
            if len(report.target_paths) > 5:
                targets_label += f" (+{len(report.target_paths) - 5} more)"
    else:
        targets_label = "(workspace)"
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
    ordered_stale_tests = sorted(report.stale_tests, key=_stale_test_sort_key)
    ambig_artifacts = tuple(getattr(report, "ambiguous_artifacts", ()) or ())
    failed_tests = tuple(getattr(report, "failed_tests", ()) or ())
    risk_sections = _render_explicit_risk_sections(
        tier_a_stale_art=ordered_stale,
        tier_b_stale_art=(),
        ambig_artifacts=ambig_artifacts,
        tier_a_stale_tests=ordered_stale_tests,
        tier_b_stale_tests=(),
        failed_tests=failed_tests,
        unknown_cov=unknown_cov,
        show_all=show_all,
        expand_cmd="pf impact --all",
        emit_empty_stale_artifacts=True,
    )
    lines.extend(risk_sections["stale_artifacts"])
    lines.extend(risk_sections["ambiguous_artifacts"])
    lines.extend(risk_sections["stale_tests"])
    lines.extend(risk_sections["failed_tests"])
    if report.fresh_artifacts:
        _append_section_lines(
            lines,
            "FRESH ARTIFACTS",
            [
                _format_fresh_artifact_line(
                    a,
                    show_all=show_all,
                    max_path_len=None if show_all else EXPLICIT_SUMMARY_MAX_PATH_CHARS,
                    cjk_path_len=None if show_all else EXPLICIT_SUMMARY_CJK_MAX_PATH_CHARS,
                )
                for a in report.fresh_artifacts
            ],
            limit=None if show_all else DEFAULT_IMPACT_FRESH_LIMIT,
            overflow_cmd="pf impact --all",
        )
    if report.fresh_tests:
        _append_section_lines(
            lines,
            "FRESH TESTS",
            [
                _format_fresh_test_line(
                    t,
                    show_all=show_all,
                    max_path_len=None if show_all else EXPLICIT_SUMMARY_MAX_PATH_CHARS,
                    cjk_path_len=None if show_all else EXPLICIT_SUMMARY_CJK_MAX_PATH_CHARS,
                )
                for t in report.fresh_tests
            ],
            limit=None if show_all else DEFAULT_IMPACT_FRESH_LIMIT,
            overflow_cmd="pf impact --all",
        )
    lines.extend(risk_sections["unknown_coverage"])
    reason_txt = _format_empty_reason_text(getattr(report, "effective_empty_reason", None))
    if reason_txt:
        lines.append(f"reason: {reason_txt}")
    return "\n".join(lines) + "\n"


def format_check_text(report: Any, *, show_all: bool = False) -> str:
    failed_tests = tuple(getattr(report.staleness, "failed_tests", ()) or ())
    state = "failed" if failed_tests else ("fresh" if report.is_fresh else "stale")
    if report.target_paths:
        if show_all:
            scope = ", ".join(report.target_paths)
        else:
            disp_scope = [
                format_display_path(
                    p,
                    max_len=_effective_path_limit(
                        str(p),
                        ascii_max=EXPLICIT_SUMMARY_MAX_PATH_CHARS,
                        cjk_max=EXPLICIT_SUMMARY_CJK_MAX_PATH_CHARS,
                    ),
                )
                for p in report.target_paths[:5]
            ]
            scope = ", ".join(disp_scope)
            if len(report.target_paths) > 5:
                scope += f" (+{len(report.target_paths) - 5} more)"
    else:
        scope = "all"
    visible_drafts = [d for d in report.drafts if not _is_bare_dir_draft(d)]
    cov_status = getattr(report.staleness, "effective_coverage_status", None)
    unknown_cov = tuple(getattr(report.staleness, "unknown_coverage", ()) or ())
    cov_part = f" | coverage: {cov_status} | unknown: {len(unknown_cov)}" if cov_status else ""
    lines: list[str] = [
        f"check: {state} (scope={scope}) | drafts: {len(visible_drafts)} | stale_artifacts: {len(report.staleness.stale_artifacts)} | stale_tests: {len(report.staleness.stale_tests)}{cov_part}",
    ]
    ordered_stale = sorted(report.staleness.stale_artifacts, key=_stale_artifact_sort_key)
    ordered_stale_tests = sorted(report.staleness.stale_tests, key=_stale_test_sort_key)
    ambig_artifacts = tuple(getattr(report.staleness, "ambiguous_artifacts", ()) or ())
    risk_sections = _render_explicit_risk_sections(
        tier_a_stale_art=ordered_stale,
        tier_b_stale_art=(),
        ambig_artifacts=ambig_artifacts,
        tier_a_stale_tests=ordered_stale_tests,
        tier_b_stale_tests=(),
        failed_tests=failed_tests,
        unknown_cov=unknown_cov,
        show_all=show_all,
        expand_cmd="pf check --all",
        emit_empty_stale_artifacts=True,
    )
    lines.extend(risk_sections["stale_artifacts"])
    lines.extend(risk_sections["ambiguous_artifacts"])
    lines.extend(risk_sections["stale_tests"])
    lines.extend(risk_sections["failed_tests"])
    lines.extend(risk_sections["unknown_coverage"])
    reason_txt = _format_empty_reason_text(getattr(report.staleness, "effective_empty_reason", None))
    if reason_txt:
        lines.append(f"reason: {reason_txt}")
    if report.recent_activities:
        act_items = [
            (
                f"{a.act_id}: {compact_text(a.cmd, DEFAULT_CMD_PREVIEW_CHARS) if not show_all else a.cmd} (in-flight)"
                if getattr(a, "ended_ns", -1) is None
                else f"{a.act_id}: {compact_text(a.cmd, DEFAULT_CMD_PREVIEW_CHARS) if not show_all else a.cmd} (exit={a.exit_code}, {a.duration_ms}ms, r={len(a.reads)}, w={len(a.writes)})"
            )
            for a in report.recent_activities
        ]
        _append_section_lines(
            lines,
            "RECENT ACTIVITIES",
            act_items,
            limit=None if show_all else 5,
            overflow_cmd="pf check --all",
        )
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


def _append_mutation_stale_blocks(
    lines: list[str],
    stale_artifacts: Sequence[Any],
    stale_tests: Sequence[Any],
    *,
    max_chars: int = AUTO_REMINDER_MAX_CHARS,
) -> None:
    block_lines, _, _ = render_mutation_stale_blocks(
        stale_artifacts,
        stale_tests,
        max_chars=max_chars,
    )
    lines.extend(block_lines)


def format_publish_text(
    result: PublishResult,
    *,
    stale_artifacts: Sequence[Any] = (),
    stale_tests: Sequence[Any] = (),
    auto_budget_chars: int = AUTO_REMINDER_MAX_CHARS,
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
        change_items.append(f"{format_display_handle(c.handle)} [{', '.join(delta_parts)}]")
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
    _append_mutation_stale_blocks(lines, stale_artifacts, stale_tests, max_chars=auto_budget_chars)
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
    auto_budget_chars: int = AUTO_REMINDER_MAX_CHARS,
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
    _append_mutation_stale_blocks(lines, stale_artifacts, stale_tests, max_chars=auto_budget_chars)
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
# Multi-command bash receipt automatic-reminder deduplication & shared budget (TB4-R4-4.1 / 4.3)
# ---------------------------------------------------------------------------

_MUTATION_HEADER_RE = re.compile(r"^(?:synced: |published: #)")
_EXPLICIT_HEADER_RE = re.compile(r"^(?:session: |check: |impact: )")
_STALE_SECTION_RE = re.compile(r"^(STALE ARTIFACTS|STALE TESTS)(?: \(\d+\))?:(.*)$")
_TOOL_TRUNCATION_MARKER_RE = re.compile(r"^\.\.\. \[truncated \d+ chars; total \d+ chars\] \.\.\.$")
_TEST_ITEM_KEY_RE = re.compile(r"^(\S+)\s+(\[[^\]]+\])")
_ARTIFACT_ITEM_KEY_RE = re.compile(r"^(\S+@[v~]\d+)\b")


def _canonical_stale_item_key(kind: str, item_line: str) -> str:
    """Build an elision-resilient identity key for matching auto (64-char) vs explicit (96-char) stale lines."""
    clean = item_line.strip()
    if kind == "STALE TESTS":
        m = _TEST_ITEM_KEY_RE.match(clean)
        if m is not None:
            target, badge = m.group(1), m.group(2)
            if "::" in target:
                path_part, case_part = target.split("::", 1)
                tail = f"{path_part[-8:]}::{case_part}"
            else:
                tail = target[-12:]
            return f"T:{tail}:{badge}"
    elif kind == "STALE ARTIFACTS":
        m = _ARTIFACT_ITEM_KEY_RE.match(clean)
        if m is not None:
            handle = m.group(1)
            path_part, _, ver = handle.rpartition("@")
            return f"A:{path_part[-8:]}@{ver}"
    return clean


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
        if (
            stripped
            and not stripped.startswith("... (+")
            and not stripped.startswith("(+")
            and not stripped.startswith("+")
            and not stripped.startswith("hint:")
        ):
            items.append(stripped)
        end_idx += 1
    return kind, items, end_idx


def dedupe_multi_command_receipt_output(output: str) -> str:
    """Remove duplicate automatic stale blocks from earlier `pf sync`/`pf publish` outputs in one receipt.

    Preserves every command's own result (`synced:`, `published:`, `PULLED:`, `CHANGES:`, `local:`),
    all stderr/error lines, tool-layer truncation markers, and every explicit `pf status` / `pf check` /
    `pf impact` snapshot verbatim. Handles both exact line matches and path-elided handle matches across
    auto (64-char) and explicit (96-char) formatting, as well as repeated identical mutation blocks.
    """
    if not output or ("STALE TESTS" not in output and "STALE ARTIFACTS" not in output):
        return output
    trailing_nl = output.endswith("\n")
    lines = output.splitlines()

    # Collect items shown by explicit snapshot sections (`session:` / `check:` / `impact:`).
    explicit_keys_by_kind: dict[str, set[str]] = {"STALE ARTIFACTS": set(), "STALE TESTS": set()}
    explicit_sections_after: dict[str, int] = {}
    in_explicit = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if _TOOL_TRUNCATION_MARKER_RE.match(line):
            in_explicit = False
            i += 1
            continue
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
                explicit_keys_by_kind[kind].update(_canonical_stale_item_key(kind, it) for it in items)
                explicit_sections_after[kind] = max(explicit_sections_after.get(kind, -1), i)
            i = end_idx
            continue
        i += 1

    # Also track seen mutation auto-stale keys to strip duplicate earlier/repeated mutation blocks.
    seen_mutation_keys: dict[str, set[str]] = {"STALE ARTIFACTS": set(), "STALE TESTS": set()}
    out_lines: list[str] = []
    in_mutation = False
    changed = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if _TOOL_TRUNCATION_MARKER_RE.match(line):
            in_mutation = False
            out_lines.append(line)
            i += 1
            continue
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
            item_keys = {_canonical_stale_item_key(kind, it) for it in items}
            later_pos = explicit_sections_after.get(kind, -1)
            if later_pos > i and item_keys and item_keys.issubset(explicit_keys_by_kind[kind]):
                changed = True
                i = end_idx
                continue
            if item_keys and item_keys.issubset(seen_mutation_keys[kind]):
                changed = True
                i = end_idx
                continue
            seen_mutation_keys[kind].update(item_keys)
            out_lines.extend(lines[i:end_idx])
            i = end_idx
            continue
        out_lines.append(line)
        i += 1

    if not changed:
        return output
    return "\n".join(out_lines) + ("\n" if trailing_nl else "")


def extract_mutation_auto_stale_blocks(output: str) -> list[tuple[int, int, str, list[str]]]:
    """Locate `(start_line_idx, end_line_idx, kind, block_lines)` for mutation auto-stale blocks in `output`."""
    if not output or ("STALE TESTS" not in output and "STALE ARTIFACTS" not in output):
        return []
    lines = output.splitlines()
    blocks: list[tuple[int, int, str, list[str]]] = []
    in_mutation = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if _TOOL_TRUNCATION_MARKER_RE.match(line) or _EXPLICIT_HEADER_RE.match(line) or line.startswith("local: basis #"):
            in_mutation = False
            i += 1
            continue
        if _MUTATION_HEADER_RE.match(line):
            in_mutation = True
            i += 1
            continue
        if in_mutation and _STALE_SECTION_RE.match(line):
            kind, _, end_idx = _extract_stale_section_items(lines, i)
            blocks.append((i, end_idx, kind, lines[i:end_idx]))
            i = end_idx
            continue
        i += 1
    return blocks


def _shrink_rendered_auto_stale_block(block_lines: Sequence[str], budget_chars: int) -> list[str]:
    """Shrink an already-rendered mutation auto-stale block strictly to `<= budget_chars`."""
    if not block_lines or budget_chars <= 0:
        return []
    raw_len = len("\n".join(block_lines))
    if raw_len <= budget_chars:
        return list(block_lines)
    header = block_lines[0]
    m = _STALE_SECTION_RE.match(header)
    if m is None:
        return []
    kind = m.group(1)
    cnt_match = re.search(r"\((\d+)\):$", header)
    total_count = int(cnt_match.group(1)) if cnt_match else max(1, len(block_lines) - 1)
    if len(header) > budget_chars:
        return []
    raw_items = [
        ln[2:] if ln.startswith("  ") else ln
        for ln in block_lines[1:]
        if ln.strip()
        and not ln.strip().startswith("... (+")
        and not ln.strip().startswith("(+")
        and not ln.strip().startswith("+")
        and not ln.strip().startswith("hint:")
    ]
    shrunk, _ = _render_budgeted_list_section(
        kind,
        raw_items,
        total_count=total_count,
        budget_chars=budget_chars,
        item_limit=len(raw_items) or 1,
        expand_cmd="pf status",
        allow_inline_single=False,
    )
    if shrunk and len("\n".join(shrunk)) <= budget_chars:
        return shrunk
    return []


def enforce_receipt_auto_reminder_budget(
    output: str,
    *,
    pf_context: str = "",
    max_chars: int = AUTO_REMINDER_MAX_CHARS,
) -> str:
    """Enforce the frozen 600-char shared auto-reminder budget across `pf_context` + mutation auto-stale blocks.

    Priority order (frozen TB4-R4-1.3): `conflict > in_flight > peer_update/file_note > dead_end > new stale delta`.
    NEVER truncates command stdout/stderr, errors, `published:`/`synced:`/`CHANGES:`/`PULLED:`/`local:` lines,
    tool-layer truncation markers, or explicit `pf status`/`pf impact`/`pf check` outputs.
    """
    blocks = extract_mutation_auto_stale_blocks(output)
    if not blocks:
        return output
    pf_ctx_len = len(pf_context)
    total_block_chars = sum(len("\n".join(b[3])) for b in blocks) + max(0, len(blocks) - 1)
    sep = 2 if (pf_ctx_len > 0 and total_block_chars > 0) else 0
    if pf_ctx_len + sep + total_block_chars <= max_chars:
        return output

    rem_total = max(0, max_chars - pf_ctx_len - (2 if pf_ctx_len > 0 else 0))
    # Allocate remaining budget across mutation auto-stale blocks (prioritizing STALE TESTS).
    n_blocks = len(blocks)
    avail_for_blocks = max(0, rem_total - max(0, n_blocks - 1))
    replacements: dict[int, list[str]] = {}
    if avail_for_blocks < 32:
        for idx in range(n_blocks):
            replacements[idx] = []
    else:
        # Prioritize STALE TESTS over STALE ARTIFACTS when budget is tight.
        order = sorted(range(n_blocks), key=lambda idx: (0 if blocks[idx][2] == "STALE TESTS" else 1, idx))
        remaining = avail_for_blocks
        for pos, idx in enumerate(order):
            left_blocks = len(order) - pos
            share = remaining if left_blocks == 1 else max(0, remaining // left_blocks)
            block_len = len("\n".join(blocks[idx][3]))
            alloc = min(block_len, share)
            shrunk = _shrink_rendered_auto_stale_block(blocks[idx][3], alloc)
            replacements[idx] = shrunk
            used = len("\n".join(shrunk)) if shrunk else 0
            remaining = max(0, remaining - used)

    trailing_nl = output.endswith("\n")
    lines = output.splitlines()
    out_lines: list[str] = []
    cursor = 0
    for idx, (start_i, end_i, _, _) in enumerate(blocks):
        out_lines.extend(lines[cursor:start_i])
        out_lines.extend(replacements[idx])
        cursor = end_i
    out_lines.extend(lines[cursor:])
    return "\n".join(out_lines) + ("\n" if trailing_nl else "")
