"""TypeScript and JavaScript semantic symbol extraction plugin backed by Tree-sitter AST."""

from __future__ import annotations

from functools import lru_cache

import tree_sitter_javascript as _ts_javascript
import tree_sitter_typescript as _ts_typescript
from tree_sitter import Language, Node, Parser

from pf_core.plugin_api import BaseSemanticsPlugin, SymbolSpan

_TS_EXTS = (".ts", ".mts", ".cts")
_TSX_EXTS = (".tsx",)
_JS_EXTS = (".js", ".jsx", ".mjs", ".cjs")
_TS_JS_EXTS = _TS_EXTS + _TSX_EXTS + _JS_EXTS

_FUNC_VALUE_TYPES = frozenset(
    {
        "arrow_function",
        "function_expression",
        "generator_function",
        "function",
    }
)
_VALUE_WRAPPER_TYPES = frozenset(
    {
        "parenthesized_expression",
        "as_expression",
        "satisfies_expression",
        "type_assertion",
        "non_null_expression",
    }
)


@lru_cache(maxsize=4)
def _get_language(kind: str) -> Language:
    if kind == "tsx":
        return Language(_ts_typescript.language_tsx())
    if kind == "typescript":
        return Language(_ts_typescript.language_typescript())
    return Language(_ts_javascript.language())


def _language_for_path(path: str) -> Language:
    lower = path.lower()
    if lower.endswith(_TSX_EXTS):
        return _get_language("tsx")
    if lower.endswith(_TS_EXTS):
        return _get_language("typescript")
    return _get_language("javascript")


def _qualify(prefix: str | None, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _node_text(node: Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode("utf-8", errors="replace").strip()


def _unwrap_value(node: Node | None) -> Node | None:
    cur = node
    while cur is not None and cur.type in _VALUE_WRAPPER_TYPES:
        inner = cur.child_by_field_name("expression")
        if inner is None:
            named = [c for c in cur.named_children if c.type != "type_annotation"]
            inner = named[0] if named else None
        if inner is None or inner == cur:
            break
        cur = inner
    return cur


def _span_lines(outer: Node, fallback: Node) -> tuple[int, int]:
    start_line = min(outer.start_point.row, fallback.start_point.row) + 1
    end_line = max(outer.end_point.row, fallback.end_point.row) + 1
    return start_line, max(start_line, end_line)


def _extract_class_members(
    class_body: Node,
    *,
    scope_prefix: str,
    parent_symbol: str,
    spans: list[SymbolSpan],
) -> None:
    for child in class_body.named_children:
        ctype = child.type
        if ctype in ("method_definition", "abstract_method_signature", "method_signature"):
            name_node = child.child_by_field_name("name")
            mname = _node_text(name_node)
            if not mname:
                continue
            s_line, e_line = _span_lines(child, child)
            spans.append(
                SymbolSpan(
                    name=_qualify(scope_prefix, mname),
                    kind="method",
                    start_line=s_line,
                    end_line=e_line,
                    parent=parent_symbol,
                )
            )
            continue

        if ctype in ("public_field_definition", "field_definition"):
            val = _unwrap_value(child.child_by_field_name("value"))
            if val is None or val.type not in _FUNC_VALUE_TYPES:
                continue
            name_node = child.child_by_field_name("name") or child.child_by_field_name("property")
            mname = _node_text(name_node)
            if not mname:
                continue
            s_line, e_line = _span_lines(child, child)
            spans.append(
                SymbolSpan(
                    name=_qualify(scope_prefix, mname),
                    kind="method",
                    start_line=s_line,
                    end_line=e_line,
                    parent=parent_symbol,
                )
            )


def _visit_declaration(
    node: Node,
    *,
    outer: Node,
    is_exported: bool,
    scope_prefix: str | None,
    parent_symbol: str | None,
    spans: list[SymbolSpan],
) -> None:
    ntype = node.type

    if ntype == "export_statement":
        decl = node.child_by_field_name("declaration")
        if decl is not None:
            _visit_declaration(
                decl,
                outer=outer,
                is_exported=True,
                scope_prefix=scope_prefix,
                parent_symbol=parent_symbol,
                spans=spans,
            )
            return
        # `export default function Foo() {}` / `export default class Foo {}` may place the
        # declaration as a direct named child (without a `declaration` field) in some grammars.
        for child in node.named_children:
            if child.type in (
                "function_declaration",
                "generator_function_declaration",
                "class_declaration",
                "abstract_class_declaration",
                "interface_declaration",
                "type_alias_declaration",
                "enum_declaration",
                "internal_module",
                "module",
                "lexical_declaration",
                "variable_declaration",
            ):
                _visit_declaration(
                    child,
                    outer=outer,
                    is_exported=True,
                    scope_prefix=scope_prefix,
                    parent_symbol=parent_symbol,
                    spans=spans,
                )
                return
        return

    if ntype == "ambient_declaration":
        for child in node.named_children:
            _visit_declaration(
                child,
                outer=outer,
                is_exported=is_exported,
                scope_prefix=scope_prefix,
                parent_symbol=parent_symbol,
                spans=spans,
            )
        return

    if ntype in ("class_declaration", "abstract_class_declaration"):
        cname_raw = _node_text(node.child_by_field_name("name"))
        if not cname_raw:
            return
        cname = _qualify(scope_prefix, cname_raw)
        s_line, e_line = _span_lines(outer, node)
        spans.append(
            SymbolSpan(
                name=cname,
                kind="class",
                start_line=s_line,
                end_line=e_line,
                parent=parent_symbol,
            )
        )
        body = node.child_by_field_name("body")
        if body is not None:
            _extract_class_members(body, scope_prefix=cname, parent_symbol=cname, spans=spans)
        return

    if ntype == "interface_declaration":
        iname = _node_text(node.child_by_field_name("name"))
        if not iname:
            return
        s_line, e_line = _span_lines(outer, node)
        spans.append(
            SymbolSpan(
                name=_qualify(scope_prefix, iname),
                kind="interface",
                start_line=s_line,
                end_line=e_line,
                parent=parent_symbol,
            )
        )
        return

    if ntype == "enum_declaration":
        ename = _node_text(node.child_by_field_name("name"))
        if not ename:
            return
        s_line, e_line = _span_lines(outer, node)
        spans.append(
            SymbolSpan(
                name=_qualify(scope_prefix, ename),
                kind="enum",
                start_line=s_line,
                end_line=e_line,
                parent=parent_symbol,
            )
        )
        return

    if ntype == "type_alias_declaration":
        tname = _node_text(node.child_by_field_name("name"))
        if not tname:
            return
        s_line, e_line = _span_lines(outer, node)
        spans.append(
            SymbolSpan(
                name=_qualify(scope_prefix, tname),
                kind="type",
                start_line=s_line,
                end_line=e_line,
                parent=parent_symbol,
            )
        )
        return

    if ntype in ("internal_module", "module"):
        raw_ns = _node_text(node.child_by_field_name("name")).strip("\"'")
        if not raw_ns:
            return
        ns_name = _qualify(scope_prefix, raw_ns)
        s_line, e_line = _span_lines(outer, node)
        spans.append(
            SymbolSpan(
                name=ns_name,
                kind="namespace",
                start_line=s_line,
                end_line=e_line,
                parent=parent_symbol,
            )
        )
        body = node.child_by_field_name("body")
        if body is not None:
            _visit_statement_list(
                body,
                scope_prefix=ns_name,
                parent_symbol=ns_name,
                spans=spans,
            )
        return

    if ntype in ("function_declaration", "generator_function_declaration", "function_signature"):
        fname = _node_text(node.child_by_field_name("name"))
        if not fname:
            return
        s_line, e_line = _span_lines(outer, node)
        spans.append(
            SymbolSpan(
                name=_qualify(scope_prefix, fname),
                kind="function",
                start_line=s_line,
                end_line=e_line,
                parent=parent_symbol,
            )
        )
        return

    if ntype in ("lexical_declaration", "variable_declaration"):
        declarators = [c for c in node.named_children if c.type == "variable_declarator"]
        single = len(declarators) == 1
        for decl in declarators:
            name_node = decl.child_by_field_name("name")
            if name_node is None or name_node.type != "identifier":
                continue
            vname = _node_text(name_node)
            if not vname:
                continue
            val = _unwrap_value(decl.child_by_field_name("value"))
            is_func = val is not None and val.type in _FUNC_VALUE_TYPES
            if not is_func and not is_exported:
                continue
            anchor = outer if single else decl
            s_line, e_line = _span_lines(anchor, decl)
            spans.append(
                SymbolSpan(
                    name=_qualify(scope_prefix, vname),
                    kind="function" if is_func else "const",
                    start_line=s_line,
                    end_line=e_line,
                    parent=parent_symbol,
                )
            )


def _visit_statement_list(
    container: Node,
    *,
    scope_prefix: str | None,
    parent_symbol: str | None,
    spans: list[SymbolSpan],
) -> None:
    for child in container.named_children:
        _visit_declaration(
            child,
            outer=child,
            is_exported=False,
            scope_prefix=scope_prefix,
            parent_symbol=parent_symbol,
            spans=spans,
        )


class TypeScriptSemanticsPlugin(BaseSemanticsPlugin):
    """TypeScript / TSX / JavaScript / JSX AST symbol extractor powered by Tree-sitter."""

    name = "typescript"
    extensions = _TS_JS_EXTS

    def extract_symbols(self, path: str, text: str) -> tuple[SymbolSpan, ...]:
        if not text or not text.strip():
            return ()
        parser = Parser(_language_for_path(path))
        tree = parser.parse(text.encode("utf-8"))
        spans: list[SymbolSpan] = []
        _visit_statement_list(
            tree.root_node,
            scope_prefix=None,
            parent_symbol=None,
            spans=spans,
        )
        return tuple(spans)
