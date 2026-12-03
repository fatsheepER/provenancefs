"""C and C++ semantic symbol extraction plugin (functions, classes, structs, enums, methods)."""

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

_CPP_EXTS = (".c", ".h", ".cc", ".cpp", ".cxx", ".hh", ".hpp", ".hxx", ".ipp", ".tpp")
_HEADER_EXTS = (".h", ".hh", ".hpp", ".hxx", ".ipp", ".tpp")

_CPP_CONTROL_KEYWORDS = frozenset(
    {
        "if",
        "else",
        "for",
        "while",
        "do",
        "switch",
        "case",
        "default",
        "catch",
        "try",
        "return",
        "sizeof",
        "alignof",
        "alignas",
        "decltype",
        "static_assert",
        "throw",
        "delete",
        "new",
        "typedef",
        "using",
        "namespace",
        "extern",
        "friend",
        "requires",
        "co_return",
        "co_yield",
        "co_await",
    }
)

_NAMESPACE_RE = re.compile(r"^\s*namespace(?:\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*))?\s*$")
_EXTERN_C_RE = re.compile(r'^\s*extern\s+"[^"]*"\s*$')
_TYPE_DECL_RE = re.compile(
    r"(?:^|\s)(class|struct|union|enum(?:\s+(?:class|struct))?)\s+"
    r"(?:(?:alignas\s*\([^)]*\)|\[\[[^\]]*\]\]|[A-Z_][A-Z0-9_]*_API)\s+)*"
    r"([A-Za-z_]\w*)\b"
)
_TEMPLATE_PREFIX_RE = re.compile(r"^\s*template\s*<")
_FUNC_NAME_RE = re.compile(
    r"((?:[A-Za-z_]\w*(?:<[^<>]*>)?::)*"
    r"(?:operator\s*(?:\(\)|\[\]|new\[\]|delete\[\]|new|delete|[+\-*/%^&|~!=<>]+|<<|>>|&&|\|\||->\*|->|,)"
    r"|~?[A-Za-z_]\w*))\s*$"
)


def _strip_preprocessor_lines(masked: str) -> str:
    """Blank `#...` preprocessor directives (including `\\` line continuations) while keeping newlines."""
    lines = masked.splitlines(keepends=True)
    out: list[str] = []
    in_pp = False
    for line in lines:
        stripped = line.lstrip(" \t")
        if in_pp or stripped.startswith("#"):
            ending = "\n" if line.endswith("\n") else ""
            body = line[:-1] if ending else line
            in_pp = body.rstrip().endswith("\\")
            out.append((" " * len(body)) + ending)
        else:
            out.append(line)
    return "".join(out)


def _strip_access_specifiers(header: str) -> str:
    return re.sub(r"^\s*(?:public|private|protected)\s*:\s*", "", header).strip()


def _clean_cpp_name(raw_name: str) -> str:
    # Normalize spaces in `operator +` -> `operator+` and strip template arguments in qualifiers `Foo<T>::bar` -> `Foo::bar`.
    name = re.sub(r"<[^<>]*>", "", raw_name)
    name = re.sub(r"\boperator\s+", "operator", name)
    return name.strip()


def _extract_callable_name(header: str) -> str | None:
    """Extract function/method/constructor/operator name from a declaration header before `{` or `;`."""
    cleaned = _strip_access_specifiers(header)
    if not cleaned:
        return None
    # Strip trailing C++ constructor member-initializer list `: a(1), b(2)` or `-> ReturnType` or `noexcept/const/override`.
    # First locate the parameter list `(...)` by scanning from the start (skipping `template<...>` and `[[...]]`).
    pos = 0
    n = len(cleaned)
    while pos < n:
        while pos < n and cleaned[pos].isspace():
            pos += 1
        if cleaned.startswith("template", pos) and (pos + 8 == n or not (cleaned[pos + 8].isalnum() or cleaned[pos + 8] == "_")):
            lt = cleaned.find("<", pos + 8)
            if lt >= 0:
                gt = find_matching_delim(cleaned, lt, "<", ">")
                if gt >= 0:
                    pos = gt + 1
                    continue
        if cleaned.startswith("[[", pos):
            end_attr = cleaned.find("]]", pos + 2)
            if end_attr >= 0:
                pos = end_attr + 2
                continue
        break

    rest = cleaned[pos:]
    if not rest:
        return None

    # Find parameter list `(` belonging to the callable (handling `operator()` specially).
    search_from = 0
    op_paren = re.search(r"\boperator\s*\(\s*\)\s*\(", rest)
    if op_paren:
        paren_idx = op_paren.end() - 1
    else:
        paren_idx = rest.find("(", search_from)
        # Skip `alignas(...)` or `decltype(...)` or `__attribute__((...))` before function name.
        while paren_idx >= 0:
            prefix_word_m = re.search(r"([A-Za-z_]\w*)\s*$", rest[:paren_idx])
            if prefix_word_m and prefix_word_m.group(1) in ("alignas", "decltype", "__attribute__", "noexcept"):
                close = find_matching_delim(rest, paren_idx, "(", ")")
                if close < 0:
                    return None
                paren_idx = rest.find("(", close + 1)
            else:
                break

    if paren_idx < 0:
        return None

    close_paren = find_matching_delim(rest, paren_idx, "(", ")")
    if close_paren < 0:
        return None

    before_paren = rest[:paren_idx].strip()
    if not before_paren:
        return None

    # Reject variable assignments like `int x = foo(1)` or `auto f = ...` (handled only if function body, not `=`).
    # Allow `operator=` or `= 0` / `= default` / `= delete` AFTER the parameter list, not before `(`.
    if "=" in before_paren and "operator" not in before_paren:
        return None

    m = _FUNC_NAME_RE.search(before_paren)
    if not m:
        return None

    raw_name = _clean_cpp_name(m.group(1))
    leaf = raw_name.rsplit("::", 1)[-1].lstrip("~")
    if not leaf or leaf in _CPP_CONTROL_KEYWORDS:
        return None

    return raw_name


def _scan_cpp_scope(
    masked: str,
    offsets: list[int],
    start: int,
    end: int,
    *,
    scope_prefix: str | None,
    parent_symbol: str | None,
    in_type_body: bool,
    is_header: bool,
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
            # Handle access specifiers (`public:`, `private:`, `protected:`) inside class/struct bodies.
            if in_type_body and ch == ":":
                seg = masked[stmt_start:i].strip()
                if seg in ("public", "private", "protected"):
                    stmt_start = None
                    i += 1
                    continue

            if ch == ";":
                header = masked[stmt_start:i].strip()
                if header and (is_header or "= 0" in header):
                    # Capture clean function/method prototypes in headers (and pure-virtual methods anywhere).
                    # Avoid mistaking member variable initializers or `using`/`typedef`/`return`.
                    cleaned_hdr = _strip_access_specifiers(header)
                    first_tok = cleaned_hdr.split(None, 1)[0] if cleaned_hdr else ""
                    if first_tok not in _CPP_CONTROL_KEYWORDS and not _TYPE_DECL_RE.match(cleaned_hdr):
                        fn_name = _extract_callable_name(cleaned_hdr)
                        # Require either a return type/specifier before name OR `= 0` / constructor in type body.
                        if fn_name:
                            # Reject plain statements like `foo(x);` by checking that something precedes `fn_name`
                            # or we are inside a class body with `~Name` / `= 0` / `= default`.
                            before_fn = cleaned_hdr.split("(", 1)[0].strip()
                            has_prefix = len(before_fn) > len(fn_name)
                            is_ctor_or_dtor = in_type_body and parent_symbol is not None and (
                                fn_name == parent_symbol.rsplit("::", 1)[-1]
                                or fn_name == f"~{parent_symbol.rsplit('::', 1)[-1]}"
                            )
                            if has_prefix or is_ctor_or_dtor:
                                qualified = (
                                    f"{scope_prefix}::{fn_name}"
                                    if (scope_prefix and "::" not in fn_name)
                                    else fn_name
                                )
                                s_line = offset_to_line(offsets, stmt_start)
                                e_line = offset_to_line(offsets, i)
                                kind = "method" if in_type_body else "function"
                                spans.append(
                                    SymbolSpan(
                                        name=qualified,
                                        kind=kind,
                                        start_line=s_line,
                                        end_line=e_line,
                                        parent=parent_symbol,
                                    )
                                )
                stmt_start = None
                i += 1
                continue

            if ch == "{":
                close_brace = find_matching_brace(masked, i, end=end)
                header = masked[stmt_start:i].strip()
                s_line = offset_to_line(offsets, stmt_start)
                e_line = offset_to_line(offsets, close_brace)

                # 1. `extern "C" { ... }` wrapper: recurse transparently.
                if _EXTERN_C_RE.match(header):
                    _scan_cpp_scope(
                        masked,
                        offsets,
                        i + 1,
                        close_brace,
                        scope_prefix=scope_prefix,
                        parent_symbol=parent_symbol,
                        in_type_body=in_type_body,
                        is_header=is_header,
                        spans=spans,
                    )
                    stmt_start = None
                    i = close_brace + 1
                    continue

                # 2. `namespace foo { ... }`
                m_ns = _NAMESPACE_RE.match(header)
                if m_ns:
                    ns_name = m_ns.group(1)
                    next_prefix = (
                        f"{scope_prefix}::{ns_name}"
                        if (scope_prefix and ns_name)
                        else (ns_name or scope_prefix)
                    )
                    _scan_cpp_scope(
                        masked,
                        offsets,
                        i + 1,
                        close_brace,
                        scope_prefix=next_prefix,
                        parent_symbol=parent_symbol,
                        in_type_body=False,
                        is_header=is_header,
                        spans=spans,
                    )
                    stmt_start = None
                    i = close_brace + 1
                    continue

                # 3. `class` / `struct` / `union` / `enum` definition (not a function returning `struct Foo`).
                cleaned_hdr = _strip_access_specifiers(header)
                m_type = _TYPE_DECL_RE.search(cleaned_hdr)
                # Ensure it's actually a type definition (no `(` before `{` except in `alignas(...)`).
                is_type_def = False
                if m_type:
                    # Check there isn't a function parameter list after the type name.
                    after_name = cleaned_hdr[m_type.end() :]
                    if "(" not in after_name:
                        is_type_def = True

                if is_type_def and m_type:
                    raw_kind = m_type.group(1).split()[0]
                    tname = m_type.group(2)
                    qualified = f"{scope_prefix}::{tname}" if scope_prefix else tname
                    spans.append(
                        SymbolSpan(
                            name=qualified,
                            kind=raw_kind,
                            start_line=s_line,
                            end_line=e_line,
                            parent=parent_symbol,
                        )
                    )
                    if raw_kind in ("class", "struct", "union"):
                        _scan_cpp_scope(
                            masked,
                            offsets,
                            i + 1,
                            close_brace,
                            scope_prefix=qualified,
                            parent_symbol=qualified,
                            in_type_body=True,
                            is_header=is_header,
                            spans=spans,
                        )
                    stmt_start = None
                    i = close_brace + 1
                    # Consume optional trailing `;` after `class Foo { ... };`
                    while i < end and masked[i].isspace():
                        i += 1
                    if i < end and masked[i] == ";":
                        i += 1
                    continue

                # 4. Function or method definition `{ ... }`
                fn_name = _extract_callable_name(cleaned_hdr)
                if fn_name:
                    qualified = f"{scope_prefix}::{fn_name}" if scope_prefix and "::" not in fn_name else fn_name
                    kind = "method" if (in_type_body or "::" in fn_name) else "function"
                    spans.append(
                        SymbolSpan(
                            name=qualified,
                            kind=kind,
                            start_line=s_line,
                            end_line=e_line,
                            parent=parent_symbol,
                        )
                    )

                stmt_start = None
                i = close_brace + 1
                continue

        i += 1


class CppSemanticsPlugin(BaseSemanticsPlugin):
    """C and C++ lightweight symbol extractor (functions, methods, classes, structs, enums)."""

    name = "cpp"
    extensions = _CPP_EXTS

    def extract_symbols(self, path: str, text: str) -> tuple[SymbolSpan, ...]:
        if not text or not text.strip():
            return ()
        masked = mask_comments_and_strings(text, cpp_raw_strings=True)
        masked = _strip_preprocessor_lines(masked)
        offsets = compute_line_offsets(text)
        is_header = path.lower().endswith(_HEADER_EXTS)
        spans: list[SymbolSpan] = []
        _scan_cpp_scope(
            masked,
            offsets,
            0,
            len(masked),
            scope_prefix=None,
            parent_symbol=None,
            in_type_body=False,
            is_header=is_header,
            spans=spans,
        )
        return tuple(spans)
