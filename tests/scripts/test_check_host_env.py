"""Unit and live-host tests for scripts/check_host_env.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_host_env

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_parse_fuse_conf_user_allow_other() -> None:
    assert check_host_env.parse_fuse_conf_user_allow_other("#user_allow_other\n") is False
    assert check_host_env.parse_fuse_conf_user_allow_other("  user_allow_other  # enabled\n") is True
    assert check_host_env.parse_fuse_conf_user_allow_other("mount_max = 1000\n") is False
    assert check_host_env.parse_fuse_conf_user_allow_other("user_allow_other_extra\n") is False


def test_check_fuse_conf_is_strictly_read_only(tmp_path: Path) -> None:
    conf = tmp_path / "fuse.conf"
    original = "#user_allow_other\n#mount_max = 1000\n"
    conf.write_text(original, encoding="utf-8")

    warn_res = check_host_env.check_fuse_user_allow_other(conf)
    assert warn_res.status == "warn"
    assert warn_res.details["user_allow_other"] is False
    assert warn_res.remediation is not None
    # File must never be modified by the check script.
    assert conf.read_text(encoding="utf-8") == original

    conf.write_text("user_allow_other\n", encoding="utf-8")
    ok_res = check_host_env.check_fuse_user_allow_other(conf)
    assert ok_res.status == "ok"
    assert ok_res.details["user_allow_other"] is True


def test_check_host_env_cli_json_on_real_host() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_host_env.py"), "--workspace", str(REPO_ROOT), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    payload = json.loads(proc.stdout)
    by_name = {item["name"]: item for item in payload["checks"]}
    assert set(by_name) == {
        "python_env",
        "btrfs_ficlone",
        "gcc_static",
        "docker",
        "fusermount3",
        "fuse_user_allow_other",
    }
    assert by_name["python_env"]["status"] == "ok"
    assert by_name["btrfs_ficlone"]["status"] == "ok"
    assert by_name["gcc_static"]["status"] == "ok"
    assert by_name["docker"]["status"] == "ok"
    assert by_name["fusermount3"]["status"] == "ok"
    assert by_name["fuse_user_allow_other"]["status"] in {"ok", "warn"}
