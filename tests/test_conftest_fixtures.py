"""Tests for shared pytest fixtures in tests/conftest.py."""

from __future__ import annotations

import socket
from pathlib import Path


def test_short_sock_dir_supports_af_unix_bind(short_sock_dir: Path) -> None:
    assert short_sock_dir.is_dir()
    sock_path = short_sock_dir / "mount-ctl.sock"
    assert len(str(sock_path).encode("utf-8")) < 64
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
        srv.bind(str(sock_path))
        assert sock_path.exists()
