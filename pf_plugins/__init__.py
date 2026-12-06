"""Ecosystem and benchmark plugins for ProvenanceFS v2.

Provides optional, decoupled plugins registered into `pf_core.plugin_api.PluginRegistry`:
- `pf_plugins.test_parsers`: pytest/unittest (with `.pyc -> .py` & Cython `.so -> .pyx` read resolution),
  jest/vitest, cargo test, and go test.
- `pf_plugins.semantics`: Python (`ast`), C/C++, Rust, and TypeScript/JS symbol delta extractors.
- `pf_plugins.harbor`: self-contained Harbor benchmark adapter.
"""

from __future__ import annotations

from pf_core.plugin_api import PluginRegistry

from .semantics import default_semantics_plugins
from .test_parsers import default_test_parsers


def register_default_plugins(registry: PluginRegistry) -> PluginRegistry:
    """Register all built-in test-parser and semantics plugins on `registry`."""
    for parser in default_test_parsers():
        registry.register_test_parser(parser)
    for sem in default_semantics_plugins():
        registry.register_semantics_plugin(sem)
    return registry


def build_default_registry() -> PluginRegistry:
    """Create a fresh `PluginRegistry` populated with all built-in ecosystem plugins."""
    return register_default_plugins(PluginRegistry())


__all__ = [
    "build_default_registry",
    "default_semantics_plugins",
    "default_test_parsers",
    "register_default_plugins",
]
