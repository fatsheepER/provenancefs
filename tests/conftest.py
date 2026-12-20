"""Shared pytest fixtures for ProvenanceFS tests."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture
def short_sock_dir() -> Iterator[Path]:
    """Provide a short temporary directory under /tmp for AF_UNIX sockets (108-byte sun_path limit)."""
    path = Path(tempfile.mkdtemp(prefix="pf-sock-"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
