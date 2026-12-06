"""TypeScript and JavaScript semantic symbol extraction plugin."""

from __future__ import annotations

import re

from pf_core.plugin_api import BaseSemanticsPlugin, SymbolSpan

from ._brace_lang import (
    compute_line_offsets,
    find_matching_brace,
    mask_comments_and_strings,
    offset_to_line,
)

_TS_JS_EXTS = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")

_JS_KEYWORDS = frozenset(
    {
        "if",
        "else",
        "for",
        "while",
        "do",
        "switch",
        "case",
        "catch",
        "finally",
        "try",
        "return",
        "throw",
        "new",
        "super",
        "typeof",
        "delete",
        "void",
        "await",
        "yield",
        "import",
        "export",
        "default",
    }
)

_TS_CLASS_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)\b"
)
_TS_INTERFACE_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:declare\s+)?interface\s+([A-Za-z_$][\w$]*)\b"
)
_TS_ENUM_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:const\s+)?enum\s+([A-Za-z_$][\w$]*)\b"
)
_TS_NAMESPACE_RE = re.compile(
    r"^(?:export\s+)?(?:declare\s+)?(?:namespace|module)\s+([A-Za-z_$][\w$.]*)\b"
)
_TS_FUNC_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\b"
)
_TS_VAR_FUNC_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*"
    r"(?:(?:async\s+)?function\b|(?:async\s+)?(?:<[^>]*>\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>)",
    re.DOTALL,
)
_TS_TYPE_ALIAS_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:declare\s+)?type\s+([A-Za-z_$][\w$]*)\b"
)
_TS_EXPORT_CONST_RE = re.compile(
    r"^export\s+(?:declare\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\b"
)
_TS_METHOD_RE = re.compile(
    r"^(?:(?:public|private|protected|static|readonly|override|abstract|async|get|set)\s+)*"
    r"\*?\s*([A-Za-z_$#][\w$]*)\s*(?:<[^>]*>)?\s*\(",
    re.DOTALL,
)
_TS_ARROW_FIELD_RE = re.compile(
    r"^(?:(?:public|private|protected|static|readonly|override)\s+)*"
    r"([A-Za-z_$#][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>",
    re.DOTALL,
)


def _qualify(prefix: str | None, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _scan_ts_scope(
    masked: str,
    offsets: list[int],
    start: int,
    end: int,
    *,
    scope_prefix: str | None,
    parent_symbol: str | None,
    in_class: bool,
    spans: list[SymbolSpan],
) -> None:
    i = start
    stmt_start: int | None = None
    paren_depth = 0
    bracket_depth = 0

    def _emit_stmt_without_brace(raw_hdr: str, s_off: int, e_off: int) -> None:
        cleaned = raw_hdr.strip()
        if not cleaned:
            return
        s_line = offset_to_line(offsets, s_off)
        e_line = offset_to_line(offsets, e_off)
        if in_class:
            m_af = _TS_ARROW_FIELD_RE.match(cleaned)
            if m_af and m_af.group(1) not in _JS_KEYWORDS:
                spans.append(
                    SymbolSpan(
                        name=_qualify(scope_prefix, m_af.group(1)),
                        kind="method",
                        start_line=s_line,
                        end_line=e_line,
                        parent=parent_symbol,
                    )
                )
            return

        m_type = _TS_TYPE_ALIAS_RE.match(cleaned)
        if m_type:
            spans.append(
                SymbolSpan(
                    name=_qualify(scope_prefix, m_type.group(1)),
                    kind="type",
                    start_line=s_line,
                    end_line=e_line,
                    parent=parent_symbol,
                )
            )
            return
        m_vf = _TS_VAR_FUNC_RE.match(cleaned)
        if m_vf:
            spans.append(
                SymbolSpan(
                    name=_qualify(scope_prefix, m_vf.group(1)),
                    kind="function",
                    start_line=s_line,
                    end_line=e_line,
                    parent=parent_symbol,
                )
            )
            return
        m_ec = _TS_EXPORT_CONST_RE.match(cleaned)
        if m_ec:
            spans.append(
                SymbolSpan(
                    name=_qualify(scope_prefix, m_ec.group(1)),
                    kind="const",
                    start_line=s_line,
                    end_line=e_line,
                    parent=parent_symbol,
                )
            )

    while i < end:
        ch = masked[i]
        if stmt_start is None:
            if ch.isspace() or ch == ";":
                i += 1
                continue
            # Skip TypeScript/JS decorators `@Decorator(...)` line-by-line while preserving start_line?
            # Keeping stmt_start at `@` automatically includes decorator lines in the declaration range!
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
                _emit_stmt_without_brace(masked[stmt_start:i], stmt_start, i)
                stmt_start = None
                i += 1
                continue

            if ch == "{":
                close_brace = find_matching_brace(masked, i, end=end)
                raw_hdr = masked[stmt_start:i].strip()
                # Strip leading `@decorator(...)` lines from the header for matching while keeping stmt_start for line!
                hdr_lines = [ln.strip() for ln in raw_hdr.splitlines() if ln.strip() and not ln.strip().startswith("@")]
                cleaned = "\n".join(hdr_lines).strip()
                s_line = offset_to_line(offsets, stmt_start)
                e_line = offset_to_line(offsets, close_brace)

                if not in_class:
                    m_cls = _TS_CLASS_RE.match(cleaned)
                    if m_cls:
                        cname = _qualify(scope_prefix, m_cls.group(1))
                        spans.append(
                            SymbolSpan(name=cname, kind="class", start_line=s_line, end_line=e_line, parent=parent_symbol)
                        )
                        _scan_ts_scope(
                            masked,
                            offsets,
                            i + 1,
                            close_brace,
                            scope_prefix=cname,
                            parent_symbol=cname,
                            in_class=True,
                            spans=spans,
                        )
                        stmt_start = None
                        i = close_brace + 1
                        continue

                    m_iface = _TS_INTERFACE_RE.match(cleaned)
                    if m_iface:
                        spans.append(
                            SymbolSpan(
                                name=_qualify(scope_prefix, m_iface.group(1)),
                                kind="interface",
                                start_line=s_line,
                                end_line=e_line,
                                parent=parent_symbol,
                            )
                        )
                        stmt_start = None
                        i = close_brace + 1
                        continue

                    m_enum = _TS_ENUM_RE.match(cleaned)
                    if m_enum:
                        spans.append(
                            SymbolSpan(
                                name=_qualify(scope_prefix, m_enum.group(1)),
                                kind="enum",
                                start_line=s_line,
                                end_line=e_line,
                                parent=parent_symbol,
                            )
                        )
                        stmt_start = None
                        i = close_brace + 1
                        continue

                    m_ns = _TS_NAMESPACE_RE.match(cleaned)
                    if m_ns:
                        ns_name = _qualify(scope_prefix, m_ns.group(1))
                        spans.append(
                            SymbolSpan(
                                name=ns_name, kind="namespace", start_line=s_line, end_line=e_line, parent=parent_symbol
                            )
                        )
                        _scan_ts_scope(
                            masked,
                            offsets,
                            i + 1,
                            close_brace,
                            scope_prefix=ns_name,
                            parent_symbol=ns_name,
                            in_class=False,
                            spans=spans,
                        )
                        stmt_start = None
                        i = close_brace + 1
                        continue

                    m_fn = _TS_FUNC_RE.match(cleaned) or _TS_VAR_FUNC_RE.match(cleaned)
                    if m_fn:
                        spans.append(
                            SymbolSpan(
                                name=_qualify(scope_prefix, m_fn.group(1)),
                                kind="function",
                                start_line=s_line,
                                end_line=e_line,
                                parent=parent_symbol,
                            )
                        )
                        stmt_start = None
                        i = close_brace + 1
                        continue

                    m_type = _TS_TYPE_ALIAS_RE.match(cleaned)
                    if m_type:
                        spans.append(
                            SymbolSpan(
                                name=_qualify(scope_prefix, m_type.group(1)),
                                kind="type",
                                start_line=s_line,
                                end_line=e_line,
                                parent=parent_symbol,
                            )
                        )
                        stmt_start = None
                        i = close_brace + 1
                        continue

                    m_ec = _TS_EXPORT_CONST_RE.match(cleaned)
                    if m_ec:
                        spans.append(
                            SymbolSpan(
                                name=_qualify(scope_prefix, m_ec.group(1)),
                                kind="const",
                                start_line=s_line,
                                end_line=e_line,
                                parent=parent_symbol,
                            )
                        )
                        stmt_start = None
                        i = close_brace + 1
                        continue
                else:
                    # Inside class body: method or arrow-function field.
                    m_method = _TS_ARROW_FIELD_RE.match(cleaned) or _TS_METHOD_RE.match(cleaned)
                    if m_method:
                        mname = m_method.group(1)
                        if mname not in _JS_KEYWORDS and mname != "constructor":
                            spans.append(
                                SymbolSpan(
                                    name=_qualify(scope_prefix, mname),
                                    kind="method",
                                    start_line=s_line,
                                    end_line=e_line,
                                    parent=parent_symbol,
                                )
                            )
                        elif mname == "constructor":
                            spans.append(
                                SymbolSpan(
                                    name=_qualify(scope_prefix, "constructor"),
                                    kind="method",
                                    start_line=s_line,
                                    end_line=e_line,
                                    parent=parent_symbol,
                                )
                            )

                stmt_start = None
                i = close_brace + 1
                continue

            # Handle semicolon-less single-line arrow functions or type aliases terminated by newline.
            if ch == "\n":
                seg = masked[stmt_start:i].strip()
                # Only flush semicolon-less single-line statement if it looks complete (e.g., `export const x = (a) => a + 1`
                # or `export type Foo = string | number`) and next non-blank line begins a new declaration.
                if seg and (
                    _TS_TYPE_ALIAS_RE.match(seg)
                    or _TS_VAR_FUNC_RE.match(seg)
                    or _TS_EXPORT_CONST_RE.match(seg)
                ):
                    # Peek ahead past whitespace to see if `{` continues this statement.
                    j = i + 1
                    while j < end and masked[j].isspace():
                        j += 1
                    if (j >= end or masked[j] not in ("{", "|", "&", "?", ":", "+", ".", "=")) and not seg.endswith(
                        ("=", "=>", "(", "[", ",", "|", "&", "{")
                    ):
                        _emit_stmt_without_brace(seg, stmt_start, i)
                        stmt_start = None

        i += 1

    if stmt_start is not None:
        _emit_stmt_without_brace(masked[stmt_start:end], stmt_start, end)


class TypeScriptSemanticsPlugin(BaseSemanticsPlugin):
    """TypeScript / JavaScript lightweight symbol extractor."""

    name = "typescript"
    extensions = _TS_JS_EXTS

    def extract_symbols(self, path: str, text: str) -> tuple[SymbolSpan, ...]:
        if not text or not text.strip():
            return ()
        masked = mask_comments_and_strings(text, backticks=True)
        offsets = compute_line_offsets(text)
        spans: list[SymbolSpan] = []
        _scan_ts_scope(
            masked,
            offsets,
            0,
            len(masked),
            scope_prefix=None,
            parent_symbol=None,
            in_class=False,
            spans=spans,
        )
        return tuple(spans)
