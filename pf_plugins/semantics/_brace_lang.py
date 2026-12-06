"""Shared comment/string-aware lexer and brace-matching helpers for C/C++, Rust, and JS/TS."""

from __future__ import annotations

import bisect


def compute_line_offsets(text: str) -> list[int]:
    """Return sorted 0-based character offsets for the start of each 1-based line."""
    offsets = [0]
    idx = 0
    while True:
        nl = text.find("\n", idx)
        if nl < 0:
            break
        offsets.append(nl + 1)
        idx = nl + 1
    return offsets


def offset_to_line(offsets: list[int], pos: int) -> int:
    """Convert a 0-based character offset to a 1-based line number."""
    if pos <= 0:
        return 1
    return bisect.bisect_right(offsets, pos)


def mask_comments_and_strings(
    text: str,
    *,
    nested_block_comments: bool = False,
    rust_lifetimes: bool = False,
    backticks: bool = False,
    cpp_raw_strings: bool = False,
) -> str:
    """Replace comments and string/char literal bodies with spaces while preserving every newline.

    The returned string has the exact same length and line boundaries as `text`, making
    regex declaration scanning and brace matching immune to braces/keywords inside comments
    or string literals.
    """
    n = len(text)
    out = list(text)
    i = 0

    def _blank(start: int, end: int) -> None:
        for k in range(start, end):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        ch = text[i]

        # Line comment: // ...
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            end = text.find("\n", i + 2)
            if end < 0:
                end = n
            _blank(i, end)
            i = end
            continue

        # Block comment: /* ... */ (supports Rust nested block comments)
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            start = i
            i += 2
            depth = 1
            while i < n and depth > 0:
                if nested_block_comments and text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            _blank(start, i)
            continue

        # C++ raw string literal: R"delim(...)delim"
        if (
            cpp_raw_strings
            and ch == "R"
            and i + 1 < n
            and text[i + 1] == '"'
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        ):
            paren = text.find("(", i + 2)
            if paren > i + 1 and paren - (i + 2) <= 16:
                delim = text[i + 2 : paren]
                if all(c not in " \t\r\n()\\" for c in delim):
                    close_seq = f"){delim}\""
                    end_pos = text.find(close_seq, paren + 1)
                    end = (end_pos + len(close_seq)) if end_pos >= 0 else n
                    _blank(i + 2, min(end, n))
                    if end_pos >= 0:
                        out[end - 1] = '"'
                    i = end
                    continue

        # Rust raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#
        if rust_lifetimes and ch in ("r", "b", "c"):
            r_pos = i
            if ch in ("b", "c") and i + 1 < n and text[i + 1] == "r":
                r_pos = i + 1
            if text[r_pos] == "r" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
                j = r_pos + 1
                while j < n and text[j] == "#":
                    j += 1
                if j < n and text[j] == '"':
                    hashes = j - (r_pos + 1)
                    close_seq = '"' + ("#" * hashes)
                    end_pos = text.find(close_seq, j + 1)
                    end = (end_pos + len(close_seq)) if end_pos >= 0 else n
                    _blank(j + 1, end)
                    i = end
                    continue

        # Double-quoted string literal: "..."
        if ch == '"':
            start = i
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                if c == '"':
                    i += 1
                    break
                i += 1
            _blank(start + 1, max(start + 1, i - 1))
            continue

        # Single-quoted literal: '...' (careful with Rust lifetimes `'a` / `'static`!)
        if ch == "'":
            if rust_lifetimes:
                # Rust char literal is `'x'`, `'\n'`, `'\x41'`, `'\u{1F600}'`.
                # Lifetime is `'ident` NOT followed immediately by `'`.
                if i + 2 < n and text[i + 1] != "\\" and text[i + 2] == "'":
                    _blank(i + 1, i + 2)
                    i += 3
                    continue
                if i + 1 < n and text[i + 1] == "\\":
                    j = i + 2
                    while j < n and j < i + 14 and text[j] != "'" and text[j] != "\n":
                        j += 1
                    if j < n and text[j] == "'":
                        _blank(i + 1, j)
                        i = j + 1
                        continue
                # Otherwise it's a Rust lifetime (e.g. `'a`, `'static`) -> leave intact!
                i += 1
                continue

            start = i
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                if c == "'":
                    i += 1
                    break
                if c == "\n":
                    break
                i += 1
            _blank(start + 1, max(start + 1, i - 1))
            continue

        # JS/TS template literal: `...` (mask body while handling nested ${...} conservatively)
        if backticks and ch == "`":
            start = i
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                if c == "`":
                    i += 1
                    break
                i += 1
            _blank(start + 1, max(start + 1, i - 1))
            continue

        i += 1

    return "".join(out)


def find_matching_delim(masked: str, open_pos: int, open_ch: str, close_ch: str, *, end: int | None = None) -> int:
    """Return the index of the matching `close_ch` for `masked[open_pos] == open_ch`, or `-1`."""
    limit = len(masked) if end is None else min(end, len(masked))
    if open_pos < 0 or open_pos >= limit or masked[open_pos] != open_ch:
        return -1
    depth = 0
    for i in range(open_pos, limit):
        c = masked[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def find_matching_brace(masked: str, open_pos: int, *, end: int | None = None) -> int:
    """Return index of matching `}` for `{` at `open_pos`, or `limit - 1` if unclosed."""
    limit = len(masked) if end is None else min(end, len(masked))
    pos = find_matching_delim(masked, open_pos, "{", "}", end=limit)
    return pos if pos >= 0 else max(open_pos, limit - 1)


def skip_ws(text: str, pos: int, end: int) -> int:
    while pos < end and text[pos].isspace():
        pos += 1
    return pos


def find_top_level_char(masked: str, start: int, end: int, targets: str) -> int:
    """Find first occurrence of any char in `targets` at paren/bracket/angle depth 0."""
    p_depth = 0
    b_depth = 0
    for i in range(start, end):
        c = masked[i]
        if c == "(":
            p_depth += 1
        elif c == ")" and p_depth > 0:
            p_depth -= 1
        elif c == "[":
            b_depth += 1
        elif c == "]" and b_depth > 0:
            b_depth -= 1
        elif p_depth == 0 and b_depth == 0 and c in targets:
            return i
    return -1
