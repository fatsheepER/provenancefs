"""Python (stdlib `ast`) and Cython semantic symbol extraction plugin."""

from __future__ import annotations

import ast
import re

from pf_core.plugin_api import BaseSemanticsPlugin, SymbolSpan

_PY_EXTS = (".py", ".pyi")
_CYTHON_EXTS = (".pyx.tp", ".pxd.tp", ".pyx", ".pxd")

_PY_CLASS_RE = re.compile(r"^([ \t]*)class\s+([A-Za-z_]\w*)\b")
_PY_DEF_RE = re.compile(r"^([ \t]*)(?:(async)\s+)?def\s+([A-Za-z_]\w*)\s*\(")

_CYTHON_CLASS_RE = re.compile(r"^([ \t]*)(?:(?:cdef|cpdef)\s+(?:public\s+|readonly\s+)?)?class\s+([A-Za-z_]\w*)\b")
_CYTHON_DEF_RE = re.compile(r"^([ \t]*)(?:(async)\s+)?def\s+([A-Za-z_]\w*)\s*\(")
_CYTHON_CDEF_FUNC_RE = re.compile(
    r"^([ \t]*)(?:cdef|cpdef)\s+(?!class\b|struct\b|enum\b|union\b|extern\b|from\b|ctypedef\b)"
    r"[^\n#:=]*?\b([A-Za-z_]\w*)\s*\("
)


def _indent_width(prefix: str) -> int:
    return len(prefix.expandtabs(4))


def _line_end_for_indent_block(lines: list[str], start_idx: int, base_indent: int) -> int:
    """Return 1-based inclusive end line for an indentation-delimited block."""
    end_idx = start_idx
    n = len(lines)
    for idx in range(start_idx + 1, n):
        stripped = lines[idx].strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = _indent_width(lines[idx][: len(lines[idx]) - len(lines[idx].lstrip(" \t"))])
        if indent <= base_indent:
            break
        end_idx = idx
    return end_idx + 1


def _extract_python_ast(text: str) -> tuple[SymbolSpan, ...]:
    tree = ast.parse(text)
    spans: list[SymbolSpan] = []

    def _node_bounds(node: ast.AST) -> tuple[int, int]:
        start = int(getattr(node, "lineno", 1))
        for dec in getattr(node, "decorator_list", ()):
            dec_line = getattr(dec, "lineno", None)
            if dec_line is not None and int(dec_line) < start:
                start = int(dec_line)
        end = int(getattr(node, "end_lineno", None) or getattr(node, "lineno", start))
        return start, max(start, end)

    def _visit(body: list[ast.stmt], parent: str | None = None) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{parent}.{node.name}" if parent else node.name
                start, end = _node_bounds(node)
                kind = (
                    "method"
                    if parent
                    else ("async_function" if isinstance(node, ast.AsyncFunctionDef) else "function")
                )
                spans.append(SymbolSpan(name=name, kind=kind, start_line=start, end_line=end, parent=parent))
            elif isinstance(node, ast.ClassDef):
                name = f"{parent}.{node.name}" if parent else node.name
                start, end = _node_bounds(node)
                spans.append(SymbolSpan(name=name, kind="class", start_line=start, end_line=end, parent=parent))
                _visit(node.body, parent=name)

    _visit(tree.body)
    return tuple(spans)


def _extract_indent_fallback(lines: list[str], *, cython: bool = False) -> tuple[SymbolSpan, ...]:
    spans: list[SymbolSpan] = []
    class_stack: list[tuple[int, str]] = []
    class_re = _CYTHON_CLASS_RE if cython else _PY_CLASS_RE
    def_re = _CYTHON_DEF_RE if cython else _PY_DEF_RE

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = _indent_width(line[: len(line) - len(line.lstrip(" \t"))])
        while class_stack and indent <= class_stack[-1][0]:
            class_stack.pop()

        m_class = class_re.match(line)
        if m_class:
            cname = m_class.group(2)
            parent = class_stack[-1][1] if class_stack else None
            full_name = f"{parent}.{cname}" if parent else cname
            end_line = _line_end_for_indent_block(lines, idx, indent)
            spans.append(SymbolSpan(name=full_name, kind="class", start_line=idx + 1, end_line=end_line, parent=parent))
            class_stack.append((indent, full_name))
            continue

        m_def = def_re.match(line)
        is_async = bool(m_def and m_def.group(2))
        fname = m_def.group(3) if m_def else None
        if fname is None and cython:
            m_cdef = _CYTHON_CDEF_FUNC_RE.match(line)
            if m_cdef:
                fname = m_cdef.group(2)
        if fname:
            if indent == 0:
                end_line = _line_end_for_indent_block(lines, idx, indent)
                kind = "async_function" if is_async else "function"
                spans.append(SymbolSpan(name=fname, kind=kind, start_line=idx + 1, end_line=end_line, parent=None))
            elif class_stack and indent > class_stack[-1][0]:
                parent_indent, parent_name = class_stack[-1]
                if indent <= parent_indent + 8:
                    full_name = f"{parent_name}.{fname}"
                    end_line = _line_end_for_indent_block(lines, idx, indent)
                    spans.append(
                        SymbolSpan(name=full_name, kind="method", start_line=idx + 1, end_line=end_line, parent=parent_name)
                    )

    return tuple(spans)


class PythonSemanticsPlugin(BaseSemanticsPlugin):
    """Python (`ast` with syntax-error fallback) & Cython symbol extractor."""

    name = "python"
    extensions = (*_PY_EXTS, *_CYTHON_EXTS)

    def extract_symbols(self, path: str, text: str) -> tuple[SymbolSpan, ...]:
        if not text or not text.strip():
            return ()
        lower = path.lower()
        if lower.endswith(_PY_EXTS):
            try:
                return _extract_python_ast(text)
            except SyntaxError:
                return _extract_indent_fallback(text.splitlines(), cython=False)
        if lower.endswith(_CYTHON_EXTS):
            return _extract_indent_fallback(text.splitlines(), cython=True)
        return ()
