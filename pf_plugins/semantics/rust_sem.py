"""Rust semantic symbol extraction plugin (fn, struct, enum, trait, impl, mod, type)."""

from __future__ import annotations

import re

from pf_core.plugin_api import BaseSemanticsPlugin, SymbolSpan

from ._brace_lang import (
    compute_line_offsets,
    find_matching_brace,
    find_matching_delim,
    mask_comments_and_strings,
    offset_to_line,
)

_RS_EXTS = (".rs",)

_VIS_PREFIX = r"(?:pub(?:\s*\([^)]*\))?\s+)?"
_FN_RE = re.compile(
    rf"^{_VIS_PREFIX}(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?"
    rf'(?:extern(?:\s+"[^"]*")?\s+)?fn\s+([A-Za-z_]\w*)\b'
)
_TYPE_ITEM_RE = re.compile(rf"^{_VIS_PREFIX}(?:unsafe\s+)?(struct|enum|union|trait)\s+([A-Za-z_]\w*)\b")
_MOD_RE = re.compile(rf"^{_VIS_PREFIX}mod\s+([A-Za-z_]\w*)\b")
_TYPE_ALIAS_RE = re.compile(rf"^{_VIS_PREFIX}type\s+([A-Za-z_]\w*)\b")
_IMPL_RE = re.compile(r"^(?:default\s+)?(?:unsafe\s+)?impl\b")
_MACRO_RE = re.compile(r"^macro_rules!\s*([A-Za-z_]\w*)\b")


def _strip_leading_attributes(header: str) -> str:
    """Strip leading Rust outer attributes `#[...]` (including multiline) from a declaration header."""
    pos = 0
    n = len(header)
    while pos < n:
        while pos < n and header[pos].isspace():
            pos += 1
        if pos + 1 < n and header[pos] == "#" and header[pos + 1] == "[":
            close = find_matching_delim(header, pos + 1, "[", "]")
            if close >= 0:
                pos = close + 1
                continue
        if pos + 2 < n and header[pos] == "#" and header[pos + 1] == "!" and header[pos + 2] == "[":
            close = find_matching_delim(header, pos + 2, "[", "]")
            if close >= 0:
                pos = close + 1
                continue
        break
    return header[pos:].strip()


def _strip_generics(expr: str) -> str:
    """Remove angle-bracket generic parameter lists `<...>` from a Rust type or trait path."""
    out: list[str] = []
    depth = 0
    for ch in expr:
        if ch == "<":
            depth += 1
        elif ch == ">":
            if depth > 0:
                depth -= 1
        elif depth == 0:
            out.append(ch)
    return " ".join("".join(out).split()).strip()


def _parse_impl_header(cleaned: str) -> tuple[str, str]:
    """Return `(impl_symbol_name, method_prefix)` for a Rust `impl` header.

    Examples:
    - `impl Solver` -> `("impl Solver", "Solver")`
    - `impl<T: Clone> Solver<T> where T: Debug` -> `("impl Solver", "Solver")`
    - `impl Display for Solver` -> `("impl Display for Solver", "<Solver as Display>")`
    """
    m = _IMPL_RE.match(cleaned)
    assert m is not None
    rest = cleaned[m.end() :].strip()
    # Strip optional leading generic params `impl<T, U>`
    if rest.startswith("<"):
        gt = find_matching_delim(rest, 0, "<", ">")
        if gt >= 0:
            rest = rest[gt + 1 :].strip()
    # Strip trailing `where ...` clause
    where_m = re.search(r"\bwhere\b", rest)
    if where_m:
        rest = rest[: where_m.start()].strip()

    # Look for top-level ` for ` outside `<...>` and `(...)`.
    angle = 0
    paren = 0
    for_idx = -1
    i = 0
    while i < len(rest):
        c = rest[i]
        if c == "<":
            angle += 1
        elif c == ">" and angle > 0:
            angle -= 1
        elif c == "(":
            paren += 1
        elif c == ")" and paren > 0:
            paren -= 1
        elif angle == 0 and paren == 0 and rest.startswith("for", i):
            prev_ok = i == 0 or not (rest[i - 1].isalnum() or rest[i - 1] == "_")
            next_ok = (i + 3 == len(rest)) or not (rest[i + 3].isalnum() or rest[i + 3] == "_")
            if prev_ok and next_ok:
                for_idx = i
                break
        i += 1

    if for_idx >= 0:
        trait_name = _strip_generics(rest[:for_idx]).lstrip("!").strip()
        target_type = _strip_generics(rest[for_idx + 3 :]).strip()
        if trait_name and target_type:
            return f"impl {trait_name} for {target_type}", f"<{target_type} as {trait_name}>"
    target_type = _strip_generics(rest).strip() or "Anonymous"
    return f"impl {target_type}", target_type


def _qualify(prefix: str | None, name: str) -> str:
    return f"{prefix}::{name}" if prefix else name


def _scan_rust_scope(
    masked: str,
    offsets: list[int],
    start: int,
    end: int,
    *,
    scope_prefix: str | None,
    parent_symbol: str | None,
    in_member_container: bool,
    spans: list[SymbolSpan],
) -> None:
    i = start
    stmt_start: int | None = None
    paren_depth = 0
    bracket_depth = 0

    while i < end:
        ch = masked[i]
        if stmt_start is None:
            if ch.isspace() or ch == ";":
                i += 1
                continue
            stmt_start = i

        if ch == "(":
            paren_depth += 1
            i += 1
            continue
        if ch == ")":
            if paren_depth > 0:
                paren_depth -= 1
            i += 1
            continue
        if ch == "[":
            bracket_depth += 1
            i += 1
            continue
        if ch == "]":
            if bracket_depth > 0:
                bracket_depth -= 1
            i += 1
            continue

        if paren_depth == 0 and bracket_depth == 0:
            if ch == ";":
                raw_hdr = masked[stmt_start:i].strip()
                cleaned = _strip_leading_attributes(raw_hdr)
                s_line = offset_to_line(offsets, stmt_start)
                e_line = offset_to_line(offsets, i)

                # Tuple/unit struct (`struct Point(f64, f64);` or `struct Marker;`)
                m_type = _TYPE_ITEM_RE.match(cleaned)
                if m_type and m_type.group(1) == "struct":
                    name = _qualify(scope_prefix, m_type.group(2))
                    spans.append(
                        SymbolSpan(name=name, kind="struct", start_line=s_line, end_line=e_line, parent=parent_symbol)
                    )
                # Trait method declaration (`fn step(&mut self, dt: f64);`)
                elif in_member_container:
                    m_fn = _FN_RE.match(cleaned)
                    if m_fn:
                        name = _qualify(scope_prefix, m_fn.group(1))
                        spans.append(
                            SymbolSpan(
                                name=name, kind="method", start_line=s_line, end_line=e_line, parent=parent_symbol
                            )
                        )
                # Module-level type alias (`pub type Result<T> = ...;`)
                elif not in_member_container:
                    m_alias = _TYPE_ALIAS_RE.match(cleaned)
                    if m_alias:
                        name = _qualify(scope_prefix, m_alias.group(1))
                        spans.append(
                            SymbolSpan(name=name, kind="type", start_line=s_line, end_line=e_line, parent=parent_symbol)
                        )

                stmt_start = None
                i += 1
                continue

            if ch == "{":
                close_brace = find_matching_brace(masked, i, end=end)
                raw_hdr = masked[stmt_start:i].strip()
                cleaned = _strip_leading_attributes(raw_hdr)
                s_line = offset_to_line(offsets, stmt_start)
                e_line = offset_to_line(offsets, close_brace)

                # 1. `fn name(...) { ... }`
                m_fn = _FN_RE.match(cleaned)
                if m_fn:
                    fname = _qualify(scope_prefix, m_fn.group(1))
                    kind = "method" if in_member_container else "function"
                    spans.append(
                        SymbolSpan(name=fname, kind=kind, start_line=s_line, end_line=e_line, parent=parent_symbol)
                    )
                    stmt_start = None
                    i = close_brace + 1
                    continue

                # 2. `impl ... { ... }`
                if _IMPL_RE.match(cleaned):
                    impl_name, method_owner = _parse_impl_header(cleaned)
                    qualified_impl = f"{scope_prefix}::{impl_name}" if scope_prefix else impl_name
                    qualified_owner = f"{scope_prefix}::{method_owner}" if scope_prefix else method_owner
                    spans.append(
                        SymbolSpan(
                            name=qualified_impl,
                            kind="impl",
                            start_line=s_line,
                            end_line=e_line,
                            parent=parent_symbol,
                        )
                    )
                    _scan_rust_scope(
                        masked,
                        offsets,
                        i + 1,
                        close_brace,
                        scope_prefix=qualified_owner,
                        parent_symbol=qualified_impl,
                        in_member_container=True,
                        spans=spans,
                    )
                    stmt_start = None
                    i = close_brace + 1
                    continue

                # 3. `struct` / `enum` / `union` / `trait`
                m_type = _TYPE_ITEM_RE.match(cleaned)
                if m_type:
                    kind, tname = m_type.group(1), m_type.group(2)
                    qualified = _qualify(scope_prefix, tname)
                    spans.append(
                        SymbolSpan(name=qualified, kind=kind, start_line=s_line, end_line=e_line, parent=parent_symbol)
                    )
                    if kind == "trait":
                        _scan_rust_scope(
                            masked,
                            offsets,
                            i + 1,
                            close_brace,
                            scope_prefix=qualified,
                            parent_symbol=qualified,
                            in_member_container=True,
                            spans=spans,
                        )
                    stmt_start = None
                    i = close_brace + 1
                    continue

                # 4. Inline `mod name { ... }`
                m_mod = _MOD_RE.match(cleaned)
                if m_mod:
                    mname = _qualify(scope_prefix, m_mod.group(1))
                    spans.append(
                        SymbolSpan(name=mname, kind="mod", start_line=s_line, end_line=e_line, parent=parent_symbol)
                    )
                    _scan_rust_scope(
                        masked,
                        offsets,
                        i + 1,
                        close_brace,
                        scope_prefix=mname,
                        parent_symbol=mname,
                        in_member_container=False,
                        spans=spans,
                    )
                    stmt_start = None
                    i = close_brace + 1
                    continue

                # 5. `macro_rules! name { ... }`
                m_mac = _MACRO_RE.match(cleaned)
                if m_mac:
                    mac_name = _qualify(scope_prefix, m_mac.group(1))
                    spans.append(
                        SymbolSpan(
                            name=mac_name, kind="macro", start_line=s_line, end_line=e_line, parent=parent_symbol
                        )
                    )
                    stmt_start = None
                    i = close_brace + 1
                    continue

                stmt_start = None
                i = close_brace + 1
                continue

        i += 1


class RustSemanticsPlugin(BaseSemanticsPlugin):
    """Rust lightweight symbol extractor (`fn`, `struct`, `enum`, `trait`, `impl`, `mod`, `type`)."""

    name = "rust"
    extensions = _RS_EXTS

    def extract_symbols(self, path: str, text: str) -> tuple[SymbolSpan, ...]:
        if not text or not text.strip():
            return ()
        masked = mask_comments_and_strings(text, nested_block_comments=True, rust_lifetimes=True)
        offsets = compute_line_offsets(text)
        spans: list[SymbolSpan] = []
        _scan_rust_scope(
            masked,
            offsets,
            0,
            len(masked),
            scope_prefix=None,
            parent_symbol=None,
            in_member_container=False,
            spans=spans,
        )
        return tuple(spans)
