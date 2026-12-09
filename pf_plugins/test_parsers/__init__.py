"""Optional test-framework output parsers refining command lineage to case checks."""

from __future__ import annotations

from pf_core.plugin_api import TestParserPlugin

from .cargo_test import CargoTestParserPlugin
from .go_test import GoTestParserPlugin
from .js_tests import JestParserPlugin, VitestParserPlugin
from .python_tests import PytestParserPlugin, UnittestParserPlugin, resolve_python_artifact_reads
from .standalone_script import StandaloneTestScriptPlugin


def default_test_parsers() -> tuple[TestParserPlugin, ...]:
    """Return the built-in suite of optional test-framework parser plugins."""
    return (
        PytestParserPlugin(),
        UnittestParserPlugin(),
        VitestParserPlugin(),
        JestParserPlugin(),
        CargoTestParserPlugin(),
        GoTestParserPlugin(),
        StandaloneTestScriptPlugin(),
    )


__all__ = [
    "CargoTestParserPlugin",
    "GoTestParserPlugin",
    "JestParserPlugin",
    "PytestParserPlugin",
    "StandaloneTestScriptPlugin",
    "UnittestParserPlugin",
    "VitestParserPlugin",
    "default_test_parsers",
    "resolve_python_artifact_reads",
]
