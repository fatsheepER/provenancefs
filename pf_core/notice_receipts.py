"""Join CLI render evidence to a single tool result. Never parse arbitrary shell text as PF."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .cli_format import AUTO_REMINDER_MAX_CHARS

Target = tuple[str, str, str, tuple[str, ...]]


@dataclass(frozen=True)
class Notice:
    event_id: str
    targets: tuple[Target, ...]
    # For a mutation this is a complete rendered item, including indentation.
    line: str = ""


@dataclass(frozen=True)
class NoticeFrame:
    attempt_id: str
    stdout: str
    notices: tuple[Notice, ...]
    # Only this interval of a mutation response may be edited. Explicit responses are immutable.
    block_start: int = 0
    block: str = ""


def _facts(notice: Notice) -> set[tuple[str, str, str]]:
    return {(key, basis, token) for key, basis, _, tokens in notice.targets for token in tokens}


def _witness(notice: Notice, text: str, start: int) -> dict:
    return {
        "event_ids": [notice.event_id],
        "targets": [
            dict(target_key=key, basis_act_id=basis, drift_fingerprint=fp, drifts=list(tokens))
            for key, basis, fp, tokens in notice.targets
        ],
        "start": start,
        "length": len(text),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def _locate(output: str, frames: list[NoticeFrame], attempt_id: str) -> list[tuple[int, NoticeFrame]]:
    matches = []
    for frame in frames:
        if not attempt_id or frame.attempt_id != attempt_id or not frame.stdout:
            continue
        at = output.find(frame.stdout)
        if at >= 0 and output.find(frame.stdout, at + 1) < 0:
            matches.append((at, frame))
    matches.sort(key=lambda pair: pair[0])
    # Reject overlapping matches, including two indistinguishable RPC responses.
    unique = []
    end = 0
    for i, (at, frame) in enumerate(matches):
        stop = at + len(frame.stdout)
        if at >= end and (i + 1 == len(matches) or stop <= matches[i + 1][0]):
            unique.append((at, frame))
        end = max(end, stop)

    return unique


def _select_rows(frame: NoticeFrame, seen: set, remaining: int) -> list[tuple[Notice | None, str]]:
    """Keep complete items, never a bare heading or a partial cause."""
    selected = []
    # Use the original block verbatim if it fits and no explicit query covers it.
    intact = len(frame.block.rstrip("\n")) <= remaining and all(
        not _facts(n) or not _facts(n) <= seen for n in frame.notices
    )
    if intact:
        cursor = 0
        for notice in frame.notices:
            start = frame.block.index(notice.line, cursor)
            selected.extend(((None, frame.block[cursor:start]), (notice, notice.line)))
            cursor = start + len(notice.line)
            seen.update(_facts(notice))
        selected.append((None, frame.block[cursor:]))
        return selected

    for kind, header in (("test:", "STALE TESTS"), ("artifact:", "STALE ARTIFACTS")):
        rows = [n for n in frame.notices if n.targets[0][0].startswith(kind) and not _facts(n) <= seen]
        if not rows:
            continue
        heading = f"{header} ({len(rows)}):\n"
        hint = "  ... (more; run `pf status --all`)\n"
        kept = []
        available = remaining - len(heading)
        for i, notice in enumerate(rows):
            reserve = len(hint) if i + 1 < len(rows) else 0
            if len(notice.line) + reserve > available:
                break
            kept.append((notice, notice.line))
            seen.update(_facts(notice))
            available -= len(notice.line)
        if len(kept) < len(rows) and available >= len(hint):
            kept.append((None, hint))
        if kept:
            selected.append((None, heading))
            selected.extend(kept)
            remaining -= len(heading) + sum(len(line) for _, line in kept)
    return selected


def assemble_receipt(
    output: str, frames: list[NoticeFrame], attempt_id: str, pf_context: str = ""
) -> tuple[str, list[dict]]:
    """Use the current RPCs as the source of identity and offsets, never path or badge matches.

    Pipes, redirections, and ambiguous copies need not preserve a frame. Leave those bytes
    alone and decline to acknowledge the corresponding events.
    """
    unique = _locate(output, frames, attempt_id)
    seen = set()
    for _, frame in unique:
        if not frame.block:
            for notice in frame.notices:
                seen.update(_facts(notice))
    remaining = AUTO_REMINDER_MAX_CHARS - (len(pf_context) + 2 if pf_context else 0)
    result = []
    witnesses = []
    cursor = shift = 0
    for at, frame in unique:
        if not frame.block:
            witnesses.extend(_witness(n, frame.stdout, at + shift) for n in frame.notices)
            continue
        start = at + frame.block_start
        result.append(output[cursor:start])
        cursor = start + len(frame.block)
        kept = _select_rows(frame, seen, remaining)
        block_size = 0
        for notice, line in kept:
            if notice:
                witnesses.append(_witness(notice, line, start + shift + block_size))
            result.append(line)
            block_size += len(line)
        remaining -= block_size
        shift += block_size - len(frame.block)
    result.append(output[cursor:])
    combined = "".join(result)
    for witness in witnesses:
        witness["output_length"] = len(combined)
    return combined, witnesses
