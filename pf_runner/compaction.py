"""Symmetric Codex CLI-style two-tier context compaction for `pf_runner`.

Tier 1 (zero-LLM, deterministic):
- Bounded head/tail truncation of oversized tool outputs.
- Collapsing older bulky raw tool outputs into short structured summaries that retain
  tool name, command/path, exit code/counts, original size, and key head/tail excerpts.

Tier 2 (provider-driven structured handoff):
- Triggered when input tokens reach configurable `--compact-threshold-tokens`
  (default 70% of model context window, lowerable e.g. to 64,000).
- Calls the SAME `Provider` (fully accounted in `session.sqlite3` `attempts` with
  `purpose='compaction'`) to produce a fixed 5-section structured handoff summary:
    1. 当前目标与进展
    2. 已完成改动与产物
    3. 已验证通过与失败项
    4. 已排除的死胡同与约束
    5. 未决问题与下一步
- Rebuilds messages strictly per template:
    [System Prompt]
    + [5-section structured summary + Host objective workspace snapshot (single user message)]
    + [Recent ~16K tokens raw tail] (`DEFAULT_COMPACT_TAIL_TOKENS`)
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import pf_runner.host_provider as host_provider
from pf_runner.contracts import DEFAULT_COMPACT_TAIL_TOKENS
from pf_runner.host_archive import encode, event, finish_attempt, start_attempt
from pf_runner.host_provider import (
    ModelUsage,
    Provider,
    ProviderError,
    send,
    send_with_retry,
)

COMPACTION_SECTION_TITLES: tuple[str, ...] = (
    "当前目标与进展",
    "已完成改动与产物",
    "已验证通过与失败项",
    "已排除的死胡同与约束",
    "未决问题与下一步",
)
LEGACY_COMPACTION_SECTION_TITLES: tuple[str, ...] = (
    "当前目标与子单",
    "已完成改动与产物",
    "已验证通过与失败项",
    "已排除的死胡同与约束",
    "未决问题与下一步",
)
_COMPACTION_SECTION_TITLE_ALIASES: dict[str, str] = {
    "当前目标与子单": "当前目标与进展",
}

DEFAULT_TIER1_MAX_TOOL_CHARS = 12_000
DEFAULT_TIER1_FOLD_MIN_CHARS = 800
DEFAULT_TIER1_KEEP_RECENT_TOOLS = 4
DEFAULT_TIER1_SNIPPET_CHARS = 240
DEFAULT_TIER1_FOLD_TRIGGER_TOKENS = 40_000
DEFAULT_TIER1_FOLD_TRIGGER_FRACTION = 0.50
DEFAULT_TIER1_FOLD_MIN_BATCH_CHARS = 16_000
DEFAULT_TIER1_FOLD_MIN_SAVINGS_RATIO = 0.25

logger = logging.getLogger(__name__)

ORIGINAL_TASK_HEADER = "[Original Task Requirements]"
FORK_CONTINUATION_HEADER = "[Session Continuation Handoff]"

_COMPACTION_SUMMARY_HEADER = "[Compacted Session Handoff Summary]"
_WORKSPACE_SNAPSHOT_HEADER = "[Host Objective Workspace Snapshot]"
_SYNTHETIC_BLOCK_HEADERS: tuple[str, ...] = (
    _COMPACTION_SUMMARY_HEADER,
    _WORKSPACE_SNAPSHOT_HEADER,
    ORIGINAL_TASK_HEADER,
    FORK_CONTINUATION_HEADER,
)

_COMPACTION_SYSTEM_PROMPT = (
    "You are performing a lossless session context compaction handoff for an autonomous coding agent. "
    "Summarize the conversation transcript objectively and concisely using EXACTLY the following 5 Markdown "
    "level-2 section headings in order (do not add, rename, or omit any section):\n"
    "## 当前目标与进展\n"
    "## 已完成改动与产物\n"
    "## 已验证通过与失败项\n"
    "## 已排除的死胡同与约束\n"
    "## 未决问题与下一步\n\n"
    "Rules:\n"
    "- Preserve concrete file paths, line ranges, symbol names, command invocations, exit codes, and error messages.\n"
    "- Explicitly list approaches that were tried and failed so they are not repeated.\n"
    "- Be concise and factual; never invent unverified results."
)


# ---------------------------------------------------------------------------
# Token estimation helpers
# ---------------------------------------------------------------------------


def _strip_encrypted_for_estimate(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "assistant" and isinstance(msg.get("responses_output"), list):
            stripped_items = [
                {k: v for k, v in item.items() if k != "encrypted_content"} if isinstance(item, dict) else item
                for item in msg["responses_output"]
            ]
            cleaned.append({"role": "assistant", "responses_output": stripped_items})
        else:
            cleaned.append(msg)
    return cleaned


def estimate_text_tokens(text: str) -> int:
    """Estimate token count for UTF-8 text (~4 UTF-8 bytes per token)."""
    if not text:
        return 0
    return (len(text.encode("utf-8")) + 3) // 4


def estimate_messages_tokens(messages: Sequence[dict[str, Any]]) -> int:
    """Estimate total input tokens across a list of canonical messages."""
    if not messages:
        return 0
    cleaned = _strip_encrypted_for_estimate(messages)
    return (len(encode(cleaned).encode("utf-8")) + 3) // 4


# ---------------------------------------------------------------------------
# Tier 1: Bounded head/tail truncation & older bulky tool output folding
# ---------------------------------------------------------------------------


def retained_ends(max_chars: int, head_ratio: float = 0.55) -> tuple[int, int]:
    """Lengths of the original prefix and suffix kept when truncation is required."""
    available = max_chars - 64  # reserve space for the marker
    if available <= 0:
        return max_chars, 0
    head = max(1, int(available * head_ratio))
    return head, max(1, available - head)


def truncate_head_tail(
    text: str,
    max_chars: int = DEFAULT_TIER1_MAX_TOOL_CHARS,
    *,
    head_ratio: float = 0.55,
) -> tuple[str, bool]:
    """Deterministically truncate `text` keeping bounded head and tail slices."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    head_len, tail_len = retained_ends(max_chars, head_ratio)
    if not tail_len:
        return text[:head_len], True
    omitted = len(text) - head_len - tail_len
    marker = f"\n... [truncated {omitted} chars; total {len(text)} chars] ...\n"
    return f"{text[:head_len]}{marker}{text[-tail_len:]}", True


def _extract_head_tail_snippet(text: str, snippet_chars: int = DEFAULT_TIER1_SNIPPET_CHARS) -> tuple[str, str]:
    clean = text.strip()
    if len(clean) <= snippet_chars * 2:
        return clean, ""
    return clean[:snippet_chars], clean[-snippet_chars:]


def _build_tool_call_index(messages: Sequence[dict[str, Any]]) -> dict[str, tuple[str, dict[str, Any]]]:
    """Map `tool_call_id` -> `(tool_name, parsed_args)` from assistant messages."""
    index: dict[str, tuple[str, dict[str, Any]]] = {}
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or ():
            if not isinstance(tc, dict):
                continue
            cid = tc.get("id")
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            parsed_args: dict[str, Any] = {}
            if isinstance(raw_args, str) and raw_args:
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                except ValueError:
                    parsed_args = {}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            if isinstance(cid, str) and cid:
                index[cid] = (name, parsed_args)
    return index


def _fold_tool_payload(
    raw_content: str,
    tool_name: str,
    tool_args: dict[str, Any],
    *,
    snippet_chars: int = DEFAULT_TIER1_SNIPPET_CHARS,
) -> str | None:
    """Collapse a bulky raw tool message payload into a compact summary JSON string.

    Returns `None` if the payload is already folded.
    """
    parsed: Any = None
    try:
        parsed = json.loads(raw_content)
    except ValueError:
        parsed = None

    if isinstance(parsed, dict) and parsed.get("folded_tier1") is True:
        return None

    summary: dict[str, Any] = {
        "folded_tier1": True,
        "tool": tool_name or "tool",
        "original_chars": len(raw_content),
    }

    if tool_name == "bash":
        cmd = tool_args.get("command")
        if isinstance(cmd, str) and cmd:
            summary["command"] = cmd[:240]
        if isinstance(parsed, dict):
            if "exit_code" in parsed:
                summary["exit_code"] = parsed["exit_code"]
            if parsed.get("timeout"):
                summary["timeout"] = True
            if "error" in parsed:
                summary["error"] = str(parsed["error"])[:300]
            body_text = str(parsed.get("output") or "")
            if parsed.get("stderr"):
                body_text = (body_text + "\n[stderr]\n" + str(parsed["stderr"])).strip()
        else:
            body_text = raw_content
    else:
        path = (parsed.get("path") if isinstance(parsed, dict) else None) or tool_args.get("path")
        if isinstance(path, str) and path:
            summary["path"] = path
        if tool_name in ("search_files", "glob_files") and isinstance(tool_args.get("pattern"), str):
            summary["pattern"] = tool_args["pattern"][:120]
        if isinstance(parsed, dict):
            for key in ("start_line", "end_line", "total_lines", "count", "total_matches", "bytes", "bytes_written", "replacements", "truncated"):
                if key in parsed and parsed[key] is not None:
                    summary[key] = parsed[key]
            if "error" in parsed:
                summary["error"] = str(parsed["error"])[:300]
            body_text = str(parsed.get("output") or "")
        else:
            body_text = raw_content

    if body_text:
        head, tail = _extract_head_tail_snippet(body_text, snippet_chars=snippet_chars)
        summary["head"] = head
        if tail:
            summary["tail"] = tail
    return encode(summary)


def truncate_tool_result(
    result: dict[str, Any],
    *,
    max_chars: int = DEFAULT_TIER1_MAX_TOOL_CHARS,
) -> tuple[dict[str, Any], bool]:
    """Apply bounded head/tail truncation to bulky text fields in a tool result dict."""
    if not isinstance(result, dict):
        return result, False
    out = dict(result)
    changed = False
    for key in ("output", "stdout", "stderr"):
        val = out.get(key)
        if isinstance(val, str) and len(val) > max_chars:
            truncated_val, did_trunc = truncate_head_tail(val, max_chars=max_chars)
            if did_trunc:
                out[key] = truncated_val
                out["tier1_truncated"] = True
                changed = True
    return out, changed


def _is_folded_tier1_payload(raw_content: str) -> bool:
    if '"folded_tier1"' not in raw_content:
        return False
    try:
        parsed = json.loads(raw_content)
    except ValueError:
        return False
    return isinstance(parsed, dict) and parsed.get("folded_tier1") is True


def estimate_tier1_foldable_savings(
    messages: Sequence[dict[str, Any]],
    *,
    fold_min_chars: int = DEFAULT_TIER1_FOLD_MIN_CHARS,
    keep_recent_tools: int = DEFAULT_TIER1_KEEP_RECENT_TOOLS,
    snippet_chars: int = DEFAULT_TIER1_SNIPPET_CHARS,
    min_msg_index: int = 0,
) -> tuple[int, int, int]:
    """Count older unfolded tool messages eligible for Tier 1 folding and measure net savings.

    Returns `(foldable_count, raw_chars, net_chars_saved)` for tool messages with
    `idx >= min_msg_index` outside the newest `keep_recent_tools` tool messages
    whose folded payload is strictly shorter than `raw_content`.
    """
    floor_idx = max(0, int(min_msg_index))
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    protected_start = max(0, len(tool_indices) - max(0, int(keep_recent_tools)))
    eligible_indices = [idx for idx in tool_indices[:protected_start] if idx >= floor_idx]
    if not eligible_indices:
        return 0, 0, 0

    call_index = _build_tool_call_index(messages)
    foldable_count = 0
    raw_chars = 0
    net_chars_saved = 0
    for idx in eligible_indices:
        msg = messages[idx]
        raw_content = msg.get("content")
        if not isinstance(raw_content, str) or len(raw_content) < fold_min_chars:
            continue
        if _is_folded_tier1_payload(raw_content):
            continue
        cid = str(msg.get("tool_call_id") or "")
        tool_name, tool_args = call_index.get(cid, ("", {}))
        folded = _fold_tool_payload(raw_content, tool_name, tool_args, snippet_chars=snippet_chars)
        if folded is None or len(folded) >= len(raw_content):
            continue
        orig_len = len(raw_content)
        foldable_count += 1
        raw_chars += orig_len
        net_chars_saved += orig_len - len(folded)
    return foldable_count, raw_chars, net_chars_saved


def estimate_tier1_foldable_chars(
    messages: Sequence[dict[str, Any]],
    *,
    fold_min_chars: int = DEFAULT_TIER1_FOLD_MIN_CHARS,
    keep_recent_tools: int = DEFAULT_TIER1_KEEP_RECENT_TOOLS,
    min_msg_index: int = 0,
) -> tuple[int, int]:
    """Count older unfolded tool messages eligible for Tier 1 folding and their total chars.

    Read-only helper used to gate Tier 1 folding into coarse cache-friendly batches.
    """
    floor_idx = max(0, int(min_msg_index))
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    protected_start = max(0, len(tool_indices) - max(0, int(keep_recent_tools)))
    foldable_count = 0
    foldable_chars = 0
    for idx in tool_indices[:protected_start]:
        if idx < floor_idx:
            continue
        raw_content = messages[idx].get("content")
        if not isinstance(raw_content, str) or len(raw_content) < fold_min_chars:
            continue
        if _is_folded_tier1_payload(raw_content):
            continue
        foldable_count += 1
        foldable_chars += len(raw_content)
    return foldable_count, foldable_chars


def should_run_tier1_fold(
    messages: Sequence[dict[str, Any]],
    *,
    estimated_prompt_tokens: int,
    trigger_tokens: int = DEFAULT_TIER1_FOLD_TRIGGER_TOKENS,
    min_batch_chars: int = DEFAULT_TIER1_FOLD_MIN_BATCH_CHARS,
    fold_min_chars: int = DEFAULT_TIER1_FOLD_MIN_CHARS,
    keep_recent_tools: int = DEFAULT_TIER1_KEEP_RECENT_TOOLS,
    min_savings_ratio: float = DEFAULT_TIER1_FOLD_MIN_SAVINGS_RATIO,
    min_msg_index: int = 0,
    snippet_chars: int = DEFAULT_TIER1_SNIPPET_CHARS,
) -> bool:
    """Return True when prompt size and accumulated foldable older tool output justify a batch fold.

    Gating historical message mutation behind a prompt-token floor, a minimum net-char
    batch size, and a minimum prompt savings ratio prevents premature KV prefix cache
    invalidation.
    """
    if estimated_prompt_tokens < trigger_tokens:
        return False
    foldable_count, _raw_chars, net_chars_saved = estimate_tier1_foldable_savings(
        messages,
        fold_min_chars=fold_min_chars,
        keep_recent_tools=keep_recent_tools,
        snippet_chars=snippet_chars,
        min_msg_index=min_msg_index,
    )
    if foldable_count <= 0:
        return False
    if net_chars_saved < min_batch_chars:
        return False
    return min_savings_ratio <= 0 or ((net_chars_saved + 3) // 4) >= int(estimated_prompt_tokens * min_savings_ratio)


@dataclass(frozen=True, slots=True)
class Tier1CompactionResult:
    """Outcome of Tier 1 deterministic tool-output truncation and folding."""

    messages: list[dict[str, Any]]
    folded_count: int
    truncated_count: int
    chars_saved: int
    tokens_saved_est: int


def compact_tier1(
    messages: Sequence[dict[str, Any]],
    *,
    max_tool_chars: int = DEFAULT_TIER1_MAX_TOOL_CHARS,
    fold_min_chars: int = DEFAULT_TIER1_FOLD_MIN_CHARS,
    keep_recent_tools: int = DEFAULT_TIER1_KEEP_RECENT_TOOLS,
    snippet_chars: int = DEFAULT_TIER1_SNIPPET_CHARS,
    min_batch_chars: int = 0,
    min_msg_index: int = 0,
) -> Tier1CompactionResult:
    """Apply Tier 1 compaction in-memory without invoking any LLM.

    1. Truncates oversized text fields in any tool message at `idx >= min_msg_index`
       exceeding `max_tool_chars` using bounded head/tail preservation.
    2. Folds older bulky tool messages at `idx >= min_msg_index` (outside the newest
       `keep_recent_tools` tool messages and longer than `fold_min_chars`) into concise
       structured summaries retaining command/path, exit code, and head/tail snippets.
       When `min_batch_chars > 0`, historical folding is skipped unless net chars saved
       across eligible older tool outputs reaches `min_batch_chars`.
    """
    floor_idx = max(0, int(min_msg_index))
    copied = [copy.deepcopy(m) for m in messages]
    call_index = _build_tool_call_index(copied)

    tool_indices = [i for i, m in enumerate(copied) if m.get("role") == "tool"]
    protected_start = max(0, len(tool_indices) - max(0, int(keep_recent_tools)))
    foldable_indices = set(tool_indices[:protected_start])

    allow_fold = True
    if min_batch_chars > 0:
        _cnt, _raw_chars, net_chars_saved = estimate_tier1_foldable_savings(
            copied,
            fold_min_chars=fold_min_chars,
            keep_recent_tools=keep_recent_tools,
            snippet_chars=snippet_chars,
            min_msg_index=floor_idx,
        )
        allow_fold = net_chars_saved >= min_batch_chars

    folded_count = 0
    truncated_count = 0
    chars_saved = 0

    for idx in tool_indices:
        if idx < floor_idx:
            continue
        msg = copied[idx]
        raw_content = msg.get("content")
        if not isinstance(raw_content, str):
            continue
        orig_len = len(raw_content)

        if allow_fold and idx in foldable_indices and orig_len >= fold_min_chars:
            cid = str(msg.get("tool_call_id") or "")
            tool_name, tool_args = call_index.get(cid, ("", {}))
            folded = _fold_tool_payload(raw_content, tool_name, tool_args, snippet_chars=snippet_chars)
            if folded is not None and len(folded) < orig_len:
                msg["content"] = folded
                folded_count += 1
                chars_saved += orig_len - len(folded)
                continue

        # Bounded head/tail truncation for oversized recent or non-folded tool outputs.
        if orig_len > max_tool_chars:
            try:
                parsed = json.loads(raw_content)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                new_dict, did_trunc = truncate_tool_result(parsed, max_chars=max_tool_chars)
                if did_trunc:
                    new_content = encode(new_dict)
                    if len(new_content) < orig_len:
                        msg["content"] = new_content
                        truncated_count += 1
                        chars_saved += orig_len - len(new_content)
                continue
            # Fallback for raw string or non-dict oversized payload
            new_text, did_trunc = truncate_head_tail(raw_content, max_chars=max_tool_chars)
            if did_trunc and len(new_text) < orig_len:
                msg["content"] = new_text
                truncated_count += 1
                chars_saved += orig_len - len(new_text)

    return Tier1CompactionResult(
        messages=copied,
        folded_count=folded_count,
        truncated_count=truncated_count,
        chars_saved=chars_saved,
        tokens_saved_est=(chars_saved + 3) // 4,
    )


# ---------------------------------------------------------------------------
# Objective workspace snapshot builders (Git arm vs PF arm)
# ---------------------------------------------------------------------------


def build_git_workspace_snapshot(
    git_status_fn: Callable[[], str],
    *,
    board_list_fn: Callable[[], str] | None = None,
    board_section_title: str = "board list",
    board_empty_text: str = "(no board tasks)",
) -> str:
    """Build host-side objective workspace snapshot for the Git arm (`git status -s` + optional board)."""
    sections: list[str] = ["[Arm: git]"]
    try:
        git_out = (git_status_fn() or "").strip()
    except Exception as exc:
        git_out = f"(error collecting git status: {exc})"
    sections.append("### git status -s\n" + (git_out if git_out else "(clean working tree)"))
    if board_list_fn is not None:
        try:
            board_out = (board_list_fn() or "").strip()
        except Exception as exc:
            board_out = f"(error collecting {board_section_title}: {exc})"
        sections.append(f"### {board_section_title}\n" + (board_out if board_out else board_empty_text))
    return "\n\n".join(sections)


def build_pf_workspace_snapshot(
    pf_status_fn: Callable[[], str],
    *,
    board_list_fn: Callable[[], str] | None = None,
    board_section_title: str = "board list",
    board_empty_text: str = "(no board tasks)",
) -> str:
    """Build host-side objective workspace snapshot for the PF arm (`pf status` panel + optional board)."""
    sections: list[str] = ["[Arm: pf]"]
    try:
        pf_out = (pf_status_fn() or "").strip()
    except Exception as exc:
        pf_out = f"(error collecting pf status: {exc})"
    sections.append("### pf status\n" + (pf_out if pf_out else "(empty pf status)"))
    if board_list_fn is not None:
        try:
            board_out = (board_list_fn() or "").strip()
        except Exception as exc:
            board_out = f"(error collecting {board_section_title}: {exc})"
        sections.append(f"### {board_section_title}\n" + (board_out if board_out else board_empty_text))
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Tier 2: 5-section structured handoff summary & message rebuild
# ---------------------------------------------------------------------------


def parse_five_section_summary(raw_text: str) -> dict[str, str]:
    """Parse LLM output into the 5 canonical handoff sections (accepting legacy aliases)."""
    sections: dict[str, list[str]] = {title: [] for title in COMPACTION_SECTION_TITLES}
    current: str | None = None
    preamble: list[str] = []

    match_titles: list[tuple[str, str]] = [(title, title) for title in COMPACTION_SECTION_TITLES]
    for alias, canonical in _COMPACTION_SECTION_TITLE_ALIASES.items():
        match_titles.append((canonical, alias))

    heading_patterns = [
        (canonical, re.compile(rf"^\s*#{{1,4}}\s*(?:\d+[\.\)]\s*)?{re.escape(label)}\s*[:：]?\s*$"))
        for canonical, label in match_titles
    ]
    inline_patterns = [
        (
            canonical,
            re.compile(rf"^\s*(?:#{{1,4}}\s*)?(?:\*\*)?(?:\d+[\.\)]\s*)?{re.escape(label)}(?:\*\*)?\s*[:：]\s*(.+)$"),
        )
        for canonical, label in match_titles
    ]

    for line in (raw_text or "").splitlines():
        matched = False
        for title, pat in heading_patterns:
            if pat.match(line):
                current = title
                matched = True
                break
        if matched:
            continue
        for title, pat in inline_patterns:
            m = pat.match(line)
            if m:
                current = title
                sections[title].append(m.group(1).strip())
                matched = True
                break
        if matched:
            continue
        if current is not None:
            sections[current].append(line)
        elif line.strip():
            preamble.append(line)

    result: dict[str, str] = {}
    for title in COMPACTION_SECTION_TITLES:
        body = "\n".join(sections[title]).strip()
        result[title] = body
    if preamble and not any(result.values()):
        result[COMPACTION_SECTION_TITLES[0]] = "\n".join(preamble).strip()
    elif preamble:
        existing = result[COMPACTION_SECTION_TITLES[0]]
        result[COMPACTION_SECTION_TITLES[0]] = ("\n".join(preamble).strip() + ("\n" + existing if existing else "")).strip()

    for title in COMPACTION_SECTION_TITLES:
        if not result[title]:
            result[title] = "- (无)"
    return result


def format_five_section_summary(sections: dict[str, str]) -> str:
    """Format the 5 canonical sections in deterministic order."""
    blocks = [_COMPACTION_SUMMARY_HEADER]
    for title in COMPACTION_SECTION_TITLES:
        body = (sections.get(title) or "- (无)").strip()
        blocks.append(f"## {title}\n{body}")
    return "\n\n".join(blocks)


def _find_header_offset(content: str, header: str) -> int:
    """Return start index of `header` at string start or line boundary, or -1 if absent."""
    if content.startswith(header):
        return 0
    idx = content.find(f"\n{header}")
    return (idx + 1) if idx != -1 else -1


def _is_synthetic_compaction_message(content: str) -> bool:
    """Return True when a user message is a synthetic compaction/handoff/pinned block."""
    stripped = content.lstrip()
    if stripped.startswith(_SYNTHETIC_BLOCK_HEADERS):
        return True
    return (
        _find_header_offset(stripped, _COMPACTION_SUMMARY_HEADER) != -1
        or _find_header_offset(stripped, FORK_CONTINUATION_HEADER) != -1
    )


_COMPACTION_POST_PINNED_HEADERS: tuple[str, ...] = (
    FORK_CONTINUATION_HEADER,
    _COMPACTION_SUMMARY_HEADER,
    _WORKSPACE_SNAPSHOT_HEADER,
)


def replace_compacted_pinned_context(
    content: str,
    pinned_task_context: str,
    *,
    previous_pinned: str | None = None,
) -> tuple[str, bool]:
    """Rebuild ONLY the leading `[Original Task Requirements]` block of a synthetic compaction message.

    Uses exact prefix matching against `previous_pinned` or exact synthetic section header
    boundaries — NEVER regex-strips or rewrites task instruction text.
    """
    if not isinstance(content, str) or not content:
        return content, False
    new_pinned = (pinned_task_context or "").strip()
    if not new_pinned:
        return content, False

    if content.startswith(_COMPACTION_SUMMARY_HEADER):
        updated = f"{new_pinned}\n\n{content}"
        return updated, True

    if not content.startswith(ORIGINAL_TASK_HEADER):
        return content, False

    if previous_pinned:
        prev = previous_pinned.strip()
        if prev and content.startswith(prev):
            rest = content[len(prev) :]
            if rest == "" or (rest.startswith("\n\n") and rest[2:].startswith(_COMPACTION_POST_PINNED_HEADERS)):
                updated = f"{new_pinned}{rest}"
                return updated, updated != content

    candidates: list[int] = []
    fork_idx = content.rfind(f"\n\n{FORK_CONTINUATION_HEADER}\n")
    if fork_idx != -1:
        candidates.append(fork_idx)
    summary_idx = content.rfind(f"\n\n{_COMPACTION_SUMMARY_HEADER}\n")
    if summary_idx != -1:
        after_summary = content[summary_idx + len(f"\n\n{_COMPACTION_SUMMARY_HEADER}\n") :]
        if after_summary.startswith("## "):
            candidates.append(summary_idx)
    if not candidates:
        snap_idx = content.rfind(f"\n\n{_WORKSPACE_SNAPSHOT_HEADER}\n")
        if snap_idx != -1:
            candidates.append(snap_idx)
    if not candidates:
        return content, False

    boundary = min(candidates)
    updated = f"{new_pinned}{content[boundary:]}"
    return updated, updated != content


def _extract_prior_compaction_sections(messages: Sequence[dict[str, Any]]) -> dict[str, str] | None:
    """Return parsed 5 sections from the most recent prior compaction handoff message, if any."""
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = str(msg.get("content") or "")
        summary_idx = _find_header_offset(content, _COMPACTION_SUMMARY_HEADER)
        if summary_idx != -1:
            body = content[summary_idx + len(_COMPACTION_SUMMARY_HEADER) :]
        else:
            cont_idx = _find_header_offset(content, FORK_CONTINUATION_HEADER)
            if cont_idx == -1:
                continue
            cont_body = content[cont_idx + len(FORK_CONTINUATION_HEADER) :]
            snap_idx = cont_body.find(_WORKSPACE_SNAPSHOT_HEADER)
            if snap_idx != -1:
                cont_body = cont_body[:snap_idx]
            heading_positions = [
                pos
                for title in (*COMPACTION_SECTION_TITLES, *LEGACY_COMPACTION_SECTION_TITLES)
                if (pos := cont_body.find(f"## {title}")) != -1
            ]
            if not heading_positions:
                continue
            body = cont_body[min(heading_positions) :]
        snap_idx = body.find(_WORKSPACE_SNAPSHOT_HEADER)
        if snap_idx != -1:
            body = body[:snap_idx]
        parsed = parse_five_section_summary(body.strip())
        if any(v.strip() and v.strip() != "- (无)" for v in parsed.values()):
            return parsed
    return None


def _build_empty_summary_fallback(messages: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Construct a deterministic non-empty 5-section summary when the summarizer returns empty content."""
    prior = _extract_prior_compaction_sections(messages)
    section_lines: dict[str, list[str]] = {title: [] for title in COMPACTION_SECTION_TITLES}
    if prior is not None:
        for title in COMPACTION_SECTION_TITLES:
            val = (prior.get(title) or "").strip()
            if val and val != "- (无)":
                section_lines[title].append(val)

    t_goal, t_changes, t_verif, t_dead, t_next = COMPACTION_SECTION_TITLES
    if not section_lines[t_goal]:
        for msg in messages:
            if msg.get("role") != "user":
                continue
            content = str(msg.get("content") or "").strip()
            if not content or content.startswith(
                (_COMPACTION_SUMMARY_HEADER, _WORKSPACE_SNAPSHOT_HEADER, FORK_CONTINUATION_HEADER)
            ):
                continue
            excerpt = " ".join(line.strip() for line in content.splitlines()[:6] if line.strip()).strip()
            if len(excerpt) > 500:
                excerpt = excerpt[:497] + "..."
            if excerpt:
                section_lines[t_goal].append(f"- 原始任务摘要: {excerpt}")
                break

    call_index = _build_tool_call_index(messages)
    modified_paths: list[str] = []
    seen_paths: set[str] = set()
    bash_results: list[str] = []
    failed_cmds: list[str] = []

    for msg in messages:
        if msg.get("role") != "tool":
            continue
        cid = str(msg.get("tool_call_id") or "")
        tool_name, tool_args = call_index.get(cid, ("", {}))
        raw_content = str(msg.get("content") or "")
        parsed: Any = None
        try:
            parsed = json.loads(raw_content)
        except ValueError:
            parsed = None

        if tool_name in ("write_file", "edit_file"):
            has_err = isinstance(parsed, dict) and bool(parsed.get("error"))
            path = str((parsed.get("path") if isinstance(parsed, dict) else None) or tool_args.get("path") or "").strip()
            if path and not has_err and path not in seen_paths:
                seen_paths.add(path)
                modified_paths.append(path)
        elif tool_name == "bash":
            cmd = " ".join(str(tool_args.get("command") or "").split())
            if not cmd:
                continue
            if len(cmd) > 140:
                cmd = cmd[:137] + "..."
            exit_code = parsed.get("exit_code") if isinstance(parsed, dict) else None
            entry = f"- `{cmd}` (exit={exit_code})" if exit_code is not None else f"- `{cmd}`"
            bash_results.append(entry)
            if isinstance(exit_code, int) and exit_code != 0:
                failed_cmds.append(entry)

    if modified_paths:
        recent_paths = modified_paths[-12:]
        section_lines[t_changes].append("- 近期写入/编辑文件: " + ", ".join(f"`{p}`" for p in recent_paths))

    if bash_results:
        section_lines[t_verif].extend(bash_results[-8:])

    if failed_cmds and not section_lines[t_dead]:
        section_lines[t_dead].extend(failed_cmds[-4:])

    section_lines[t_next].append(
        "- [Fallback Notice] 本次 Tier 2 压缩模型返回空正文，已自动保留先前压缩摘要与近期工具执行事实；请结合下方实时工作区快照与近期原始对话尾部继续推进。"
    )

    result: dict[str, str] = {}
    for title in COMPACTION_SECTION_TITLES:
        body = "\n".join(line for line in section_lines[title] if line.strip()).strip()
        result[title] = body if body else "- (无)"
    return result


def _group_atomic_messages(messages: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group non-system messages into atomic turns so assistant(tool_calls) and tool replies never split."""
    groups: list[list[dict[str, Any]]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg.get("role") == "system":
            i += 1
            continue
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            group = [msg]
            j = i + 1
            while j < n and messages[j].get("role") == "tool":
                group.append(messages[j])
                j += 1
            groups.append(group)
            i = j
        else:
            groups.append([msg])
            i += 1
    return groups


def _sanitize_tail_group(group: list[dict[str, Any]], *, portable: bool) -> list[dict[str, Any]]:
    """Copy a tail group; drop raw Responses API output items and, if portable, reasoning fields."""
    cleaned: list[dict[str, Any]] = []
    for msg in group:
        cp = copy.deepcopy(msg)
        if cp.get("role") == "assistant":
            # Always drop raw `responses_output` across Tier 2 prefix rewrites so
            # `_messages_to_responses_input()` reconstructs stateless, ID-free
            # assistant/function_call items instead of sending orphaned `fc_*`/`msg_*` IDs.
            cp.pop("responses_output", None)
            if portable:
                cp.pop("reasoning_content", None)
                cp.pop("reasoning", None)
        cleaned.append(cp)
    return cleaned


def select_raw_tail(
    messages: Sequence[dict[str, Any]],
    *,
    tail_tokens: int = DEFAULT_COMPACT_TAIL_TOKENS,
    portable: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Select the newest raw message tail bounded by `tail_tokens` without splitting tool groups."""
    if tail_tokens <= 0:
        return [], 0

    groups = _group_atomic_messages(messages)
    # Skip prior synthetic compaction headers if they sit at the very front, while keeping actual conversation turns.
    selected_reversed: list[list[dict[str, Any]]] = []
    used_tokens = 0

    for group in reversed(groups):
        sanitized = _sanitize_tail_group(group, portable=portable)
        # Do not carry forward old synthetic compaction/handoff/pinned blocks into the new raw tail.
        if len(sanitized) == 1 and sanitized[0].get("role") == "user":
            content = str(sanitized[0].get("content") or "")
            if _is_synthetic_compaction_message(content):
                continue
        group_tokens = estimate_messages_tokens(sanitized)
        if used_tokens + group_tokens <= tail_tokens:
            selected_reversed.append(sanitized)
            used_tokens += group_tokens
        else:
            if not selected_reversed:
                # Try shrinking oversized tool outputs inside the single newest group to fit tail_tokens.
                budget_chars = max(256, tail_tokens * 3)
                shrunk: list[dict[str, Any]] = []
                for m in sanitized:
                    m2 = copy.deepcopy(m)
                    if m2.get("role") == "tool" and isinstance(m2.get("content"), str) and len(m2["content"]) > budget_chars:
                        m2["content"], _ = truncate_head_tail(m2["content"], max_chars=budget_chars)
                    shrunk.append(m2)
                shrunk_tokens = estimate_messages_tokens(shrunk)
                if shrunk_tokens <= tail_tokens:
                    selected_reversed.append(shrunk)
                    used_tokens = shrunk_tokens
            break

    selected_reversed.reverse()
    flat = [m for grp in selected_reversed for m in grp]
    return flat, estimate_messages_tokens(flat)


def _render_transcript_for_compaction(
    messages: Sequence[dict[str, Any]],
    *,
    max_chars: int = 120_000,
) -> str:
    """Render conversation history into a compact plain-text transcript for the summarizer LLM."""
    # Pre-fold bulky raw tool outputs with Tier 1 so the summarizer prompt itself stays bounded.
    t1 = compact_tier1(messages, keep_recent_tools=2, fold_min_chars=400, max_tool_chars=4_000)
    lines: list[str] = []
    for idx, msg in enumerate(t1.messages):
        role = str(msg.get("role") or "unknown")
        if role == "system":
            continue
        content = msg.get("content") or ""
        if role == "assistant":
            parts: list[str] = []
            if content:
                parts.append(str(content))
            for tc in msg.get("tool_calls") or ():
                fn = tc.get("function") if isinstance(tc, dict) else {}
                if isinstance(fn, dict):
                    parts.append(f"[tool_call {fn.get('name')}({str(fn.get('arguments') or '')[:300]})]")
            body = "\n".join(parts)
        elif role == "tool":
            body = f"[tool_result {msg.get('tool_call_id', '')}] {content}"
        else:
            body = str(content)
        lines.append(f"#{idx} [{role}]: {body}")
    transcript = "\n".join(lines)
    if len(transcript) > max_chars:
        transcript, _ = truncate_head_tail(transcript, max_chars=max_chars)
    return transcript


@dataclass(frozen=True, slots=True)
class Tier2CompactionResult:
    """Outcome of a provider-driven Tier 2 structured compaction."""

    messages: list[dict[str, Any]]
    summary_text: str
    sections: dict[str, str]
    workspace_snapshot: str
    replaced_messages: int
    kept_tail_messages: int
    tail_tokens_est: int
    compaction_usage: ModelUsage
    attempt_id: int | None = None


def _callable_accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == kwarg_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _is_cancelled_exception(exc: BaseException, *, should_stop: Callable[[], bool] | None = None) -> bool:
    req_cancelled_cls = getattr(host_provider, "RequestCancelled", None)
    if isinstance(req_cancelled_cls, type) and isinstance(exc, req_cancelled_cls):
        return True
    if type(exc).__name__ == "RequestCancelled":
        return True
    return isinstance(exc, ProviderError) and should_stop is not None and should_stop()


def compact_tier2(
    messages: Sequence[dict[str, Any]],
    provider: Provider,
    *,
    session_id: str,
    db: sqlite3.Connection | None = None,
    snapshot_callback: Callable[[], str] | None = None,
    tail_tokens: int = DEFAULT_COMPACT_TAIL_TOKENS,
    transport: Callable[[Provider, str, str, dict[str, Any]], dict[str, Any]] = send,
    wait: Callable[[float], None] = time.sleep,
    clean: Callable[[Any], Any] = lambda x: x,
    portable: bool = False,
    reason: str = "tier2_threshold",
    should_stop: Callable[[], bool] | None = None,
    pinned_task_context: str | None = None,
    step_index: int | None = None,
) -> Tier2CompactionResult:
    """Run Tier 2 compaction using `provider`, accounting tokens in `attempts`, and rebuild messages.

    Rebuilt message layout:
        [System Prompt]
        + [[Optional pinned task context] + 5-section structured summary + Host objective workspace snapshot (single user message)]
        + [Recent ~16K tokens raw tail]
    """
    if not messages:
        raise ValueError("Cannot compact an empty message list")

    system_msg = copy.deepcopy(messages[0])
    transcript = _render_transcript_for_compaction(messages)
    compaction_prompt_messages = [
        {"role": "system", "content": _COMPACTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Compact the following agent session history into the required 5-section handoff summary:\n\n"
                + transcript
            ),
        },
    ]

    compaction_provider = replace(provider, reasoning_effort="low", reasoning_summary=None)
    # The provider's generation budget covers reasoning and visible text together.
    # Use the normal request budget and ask for brevity in the handoff prompt.
    req_body = encode(compaction_provider.body(compaction_prompt_messages, tools=None))
    logical_id = f"compact-{uuid.uuid4().hex[:12]}"
    observed: dict[str, Any] = {"done": False, "finish": None, "model": None, "usage": None}

    attempt_id: int | None = None
    start_ts = time.monotonic()
    if db is not None:
        with db:
            attempt_id, _ = start_attempt(
                db,
                logical_id,
                req_body,
                compaction_provider.identity,
                time.time(),
                purpose="compaction",
                step_index=step_index,
            )

    try:
        retry_kwargs: dict[str, Any] = {
            "transport": transport,
            "wait": wait,
            "should_stop": should_stop,
        }
        if should_stop is not None and _callable_accepts_kwarg(send_with_retry, "should_cancel"):
            retry_kwargs["should_cancel"] = should_stop
        response_msg = clean(
            send_with_retry(
                compaction_provider,
                session_id,
                req_body,
                observed,
                **retry_kwargs,
            )
        )
    except BaseException as exc:
        if db is not None and attempt_id is not None:
            cancelled = _is_cancelled_exception(exc, should_stop=should_stop)
            status = (
                "interrupted"
                if (cancelled or isinstance(exc, KeyboardInterrupt))
                else getattr(exc, "kind", "interrupted")
            )
            partial = (
                clean(exc.partial_response)
                if isinstance(exc, ProviderError) and exc.partial_response is not None
                else None
            )
            with db:
                finish_attempt(
                    db,
                    attempt_id,
                    time.monotonic() - start_ts,
                    status,
                    clean(observed),
                    response=partial,
                    error=clean(str(exc)),
                )
        raise

    raw_summary = str(response_msg.get("content") or "")
    used_empty_fallback = False
    if not raw_summary.strip():
        used_empty_fallback = True
        sections = _build_empty_summary_fallback(messages)
    else:
        sections = parse_five_section_summary(raw_summary)
        if all(v.strip() == "- (无)" for v in sections.values()):
            used_empty_fallback = True
            sections = _build_empty_summary_fallback(messages)
    if used_empty_fallback:
        logger.warning(
            "Tier 2 compaction returned empty summary content (session_id=%s, attempt_id=%s, reason=%s); "
            "using deterministic fallback preserving prior summary and recent tool facts.",
            session_id,
            attempt_id,
            reason,
        )
    summary_text = format_five_section_summary(sections)

    if db is not None and attempt_id is not None:
        with db:
            compaction_usage = finish_attempt(
                db,
                attempt_id,
                time.monotonic() - start_ts,
                "ok",
                clean(observed),
                response=response_msg,
            )
    else:
        compaction_usage = ModelUsage.from_usage_dict(observed.get("usage"))

    # Collect host-side objective workspace snapshot via callback.
    if snapshot_callback is not None:
        try:
            snapshot_body = str(clean(snapshot_callback()) or "").strip()
        except Exception as exc:
            snapshot_body = f"(workspace snapshot callback failed: {exc})"
    else:
        snapshot_body = "(no workspace snapshot callback configured)"
    snapshot_text = f"{_WORKSPACE_SNAPSHOT_HEADER}\n{snapshot_body}" if snapshot_body else ""

    raw_tail, tail_tokens_est = select_raw_tail(messages, tail_tokens=tail_tokens, portable=portable)

    pinned_text = str(clean(pinned_task_context) or "").strip() if pinned_task_context else ""
    rebuilt_parts: list[str] = []
    if pinned_text:
        rebuilt_parts.append(pinned_text)
    if summary_text:
        rebuilt_parts.append(summary_text)
    if snapshot_text:
        rebuilt_parts.append(snapshot_text)
    compacted_user_content = "\n\n".join(rebuilt_parts)

    rebuilt: list[dict[str, Any]] = [
        system_msg,
        {"role": "user", "content": compacted_user_content},
        *raw_tail,
    ]

    if db is not None:
        event_payload: dict[str, Any] = {
            "reason": reason,
            "attempt_id": attempt_id,
            "replaced_messages": len(messages),
            "kept_tail_messages": len(raw_tail),
            "tail_tokens_est": tail_tokens_est,
            "compaction_usage": compaction_usage.to_dict(),
            "sections": list(COMPACTION_SECTION_TITLES),
            "empty_summary_fallback": used_empty_fallback,
            "has_pinned_task_context": bool(pinned_text),
        }
        if used_empty_fallback:
            event_payload["fallback_note"] = (
                "provider returned empty compaction summary content; "
                "preserved prior compaction summary and deterministic recent tool facts"
            )
        with db:
            event(db, "compaction_tier2", event_payload)

    return Tier2CompactionResult(
        messages=rebuilt,
        summary_text=summary_text,
        sections=sections,
        workspace_snapshot=snapshot_text,
        replaced_messages=len(messages),
        kept_tail_messages=len(raw_tail),
        tail_tokens_est=tail_tokens_est,
        compaction_usage=compaction_usage,
        attempt_id=attempt_id,
    )
