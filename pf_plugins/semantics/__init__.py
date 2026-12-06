"""Multi-language AST/symbol delta extractors."""

from __future__ import annotations

from pf_core.plugin_api import SemanticsPlugin

from .cpp_sem import CppSemanticsPlugin
from .python_sem import PythonSemanticsPlugin
from .rust_sem import RustSemanticsPlugin
from .ts_sem import TypeScriptSemanticsPlugin


def default_semantics_plugins() -> tuple[SemanticsPlugin, ...]:
    """Return the built-in suite of multi-language AST/symbol extractor plugins."""
    return (
        PythonSemanticsPlugin(),
        CppSemanticsPlugin(),
        RustSemanticsPlugin(),
        TypeScriptSemanticsPlugin(),
    )


__all__ = [
    "CppSemanticsPlugin",
    "PythonSemanticsPlugin",
    "RustSemanticsPlugin",
    "TypeScriptSemanticsPlugin",
    "default_semantics_plugins",
]
