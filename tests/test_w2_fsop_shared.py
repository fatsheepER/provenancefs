"""Host and real Python-less Docker tests for pf-fsop whitelisted PF_SHARED_DIR symlinks."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_BUILD_DIR = REPO_ROOT / "native" / "build"
FSOP_BIN = NATIVE_BUILD_DIR / "pf-fsop"
PYTHONLESS_IMAGE = "swe-milestone-preflight/busybox:1.37.0"


def _run_fsop(
    args: list[str],
    *,
    cwd: Path,
    shared_dir: str | None = None,
    unset_shared_dir: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if unset_shared_dir:
        env.pop("PF_SHARED_DIR", None)
    elif shared_dir is not None:
        env["PF_SHARED_DIR"] = shared_dir
    return subprocess.run(
        [str(FSOP_BIN), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=check,
    )


def _setup_workspace_with_symlinks(tmp_path: Path) -> tuple[Path, Path, Path]:
    ws = tmp_path / "workspace"
    shared = tmp_path / "pf-shared"
    outside = tmp_path / "outside"
    shared_sibling = tmp_path / "pf-shared-evil"

    ws.mkdir()
    (ws / "local.txt").write_text("TOKEN_LOCAL\n", encoding="utf-8")

    # Shared files & directories
    (shared / "output").mkdir(parents=True)
    (shared / "output" / "audit.log").write_text("line1\nTOKEN_FILE_SHARED\nline3\n", encoding="utf-8")
    (shared / "data" / "nested").mkdir(parents=True)
    (shared / "data" / "root.txt").write_text("TOKEN_DIR_ROOT\n", encoding="utf-8")
    (shared / "data" / "nested" / "deep.txt").write_text("TOKEN_DIR_DEEP\n", encoding="utf-8")

    # Outside & prefix-collision sibling targets (must NEVER be traversed)
    outside.mkdir()
    (outside / "secret.txt").write_text("TOKEN_OUTSIDE_FILE\n", encoding="utf-8")
    (outside / "dir").mkdir()
    (outside / "dir" / "inside.txt").write_text("TOKEN_OUTSIDE_DIR\n", encoding="utf-8")
    shared_sibling.mkdir()
    (shared_sibling / "fake.txt").write_text("TOKEN_PREFIX_COLLISION\n", encoding="utf-8")

    # Workspace symlinks
    (ws / "output").mkdir()
    os.symlink(str(shared / "output" / "audit.log"), ws / "output" / "audit.log")
    os.symlink(str(shared / "data"), ws / "data")
    os.symlink(str(shared / "output" / "dangling.log"), ws / "output" / "dangling.log")

    # Non-whitelisted symlinks (must be skipped)
    os.symlink(str(outside / "secret.txt"), ws / "outside_file.txt")
    os.symlink(str(outside / "dir"), ws / "outside_dir")
    os.symlink(str(ws), ws / "cycle_self")
    os.symlink(str(shared_sibling / "fake.txt"), ws / "prefix_collision.txt")
    os.symlink(f"{shared}/output/../../outside/secret.txt", ws / "dotdot_mid.txt")
    os.symlink(f"{shared}/output/..", ws / "dotdot_end")
    os.symlink(str(shared), ws / "shared_root_link")
    os.symlink(f"{shared}/", ws / "shared_root_slash_link")

    return ws, shared, outside


def test_host_glob_and_search_traverse_only_whitelisted_shared_symlinks(tmp_path: Path) -> None:
    ws, shared, _outside = _setup_workspace_with_symlinks(tmp_path)

    for shared_env in (str(shared), f"{shared}/", f"{shared}///"):
        glob_res = _run_fsop(["glob_files", "**/*", "--path", ".", "--json"], cwd=ws, shared_dir=shared_env)
        glob_data = json.loads(glob_res.stdout)
        found = set(glob_data["output"].splitlines())

        assert "local.txt" in found
        assert "output/audit.log" in found
        assert "data" in found
        assert "data/root.txt" in found
        assert "data/nested" in found
        assert "data/nested/deep.txt" in found

        # Non-whitelisted, traversal, prefix-collision, root, cycle, and dangling symlinks skipped
        for forbidden in (
            "output/dangling.log",
            "outside_file.txt",
            "outside_dir",
            "outside_dir/inside.txt",
            "cycle_self",
            "prefix_collision.txt",
            "dotdot_mid.txt",
            "dotdot_end",
            "shared_root_link",
            "shared_root_slash_link",
        ):
            assert forbidden not in found, f"unexpectedly included {forbidden} for PF_SHARED_DIR={shared_env!r}"

        search_res = _run_fsop(
            ["search_files", "TOKEN_", "--path", ".", "--literal", "--json"],
            cwd=ws,
            shared_dir=shared_env,
        )
        search_data = json.loads(search_res.stdout)
        output = search_data["output"]
        assert search_data["matches"] == 4
        assert "local.txt:1:TOKEN_LOCAL" in output
        assert "output/audit.log:2:TOKEN_FILE_SHARED" in output
        assert "data/root.txt:1:TOKEN_DIR_ROOT" in output
        assert "data/nested/deep.txt:1:TOKEN_DIR_DEEP" in output
        assert "TOKEN_OUTSIDE_FILE" not in output
        assert "TOKEN_OUTSIDE_DIR" not in output
        assert "TOKEN_PREFIX_COLLISION" not in output


def test_host_rejects_root_and_relative_shared_dir_prefixes(tmp_path: Path) -> None:
    ws, shared, _outside = _setup_workspace_with_symlinks(tmp_path)

    for bad_prefix in ("/", "///", "relative/pf-shared", ""):
        glob_res = _run_fsop(["glob_files", "**/*", "--path", ".", "--json"], cwd=ws, shared_dir=bad_prefix)
        found = set(json.loads(glob_res.stdout)["output"].splitlines())
        assert "local.txt" in found
        assert "output/audit.log" not in found
        assert "data" not in found
        assert "data/root.txt" not in found
        assert "outside_file.txt" not in found

        search_res = _run_fsop(
            ["search_files", "TOKEN_", "--path", ".", "--literal", "--json"],
            cwd=ws,
            shared_dir=bad_prefix,
        )
        search_data = json.loads(search_res.stdout)
        assert search_data["matches"] == 1
        assert "local.txt:1:TOKEN_LOCAL" in search_data["output"]

    # Sanity check: valid shared prefix still works for the same tree
    ok_res = _run_fsop(
        ["search_files", "TOKEN_FILE_SHARED", "--path", ".", "--literal", "--json"],
        cwd=ws,
        shared_dir=str(shared),
    )
    assert json.loads(ok_res.stdout)["matches"] == 1


def test_host_write_and_edit_on_shared_dir_and_file_symlinks(tmp_path: Path) -> None:
    ws, shared, outside = _setup_workspace_with_symlinks(tmp_path)
    shared_env = str(shared)

    # 1. File-level whitelisted symlink: edit_file + write_file update real target and preserve symlink
    audit_link = ws / "output" / "audit.log"
    audit_real = shared / "output" / "audit.log"
    os.chmod(audit_real, 0o640)

    edit_res = _run_fsop(
        [
            "edit_file",
            "output/audit.log",
            "--old",
            "TOKEN_FILE_SHARED",
            "--new",
            "TOKEN_FILE_EDITED",
            "--json",
        ],
        cwd=ws,
        shared_dir=shared_env,
    )
    assert json.loads(edit_res.stdout)["replacements"] == 1
    assert audit_link.is_symlink()
    assert os.readlink(audit_link) == str(audit_real)
    assert audit_real.read_text(encoding="utf-8") == "line1\nTOKEN_FILE_EDITED\nline3\n"
    assert (audit_real.stat().st_mode & 0o777) == 0o640
    assert not list((ws / "output").glob(".pf-fsop.tmp.*"))
    assert not list((shared / "output").glob(".pf-fsop.tmp.*"))

    write_res = _run_fsop(
        ["write_file", "output/audit.log", "--content", "rewritten_shared_file\n", "--json"],
        cwd=ws,
        shared_dir=shared_env,
    )
    assert json.loads(write_res.stdout)["bytes_written"] == len("rewritten_shared_file\n")
    assert audit_link.is_symlink()
    assert os.readlink(audit_link) == str(audit_real)
    assert audit_real.read_text(encoding="utf-8") == "rewritten_shared_file\n"
    assert (audit_real.stat().st_mode & 0o777) == 0o640

    # 2. Dangling file-level whitelisted symlink: write_file materializes shared target & keeps symlink
    dangling_link = ws / "output" / "dangling.log"
    dangling_real = shared / "output" / "dangling.log"
    assert dangling_link.is_symlink()
    assert not dangling_real.exists()
    _run_fsop(
        ["write_file", "output/dangling.log", "--content", "created_via_symlink\n", "--json"],
        cwd=ws,
        shared_dir=shared_env,
    )
    assert dangling_link.is_symlink()
    assert dangling_real.read_text(encoding="utf-8") == "created_via_symlink\n"

    # 3. Directory-level whitelisted symlink: write_file & edit_file inside shared dir
    _run_fsop(
        ["write_file", "data/sub/report.txt", "--content", "alpha=1\nbeta=2\n", "--json"],
        cwd=ws,
        shared_dir=shared_env,
    )
    assert (ws / "data").is_symlink()
    report_real = shared / "data" / "sub" / "report.txt"
    assert report_real.read_text(encoding="utf-8") == "alpha=1\nbeta=2\n"

    _run_fsop(
        ["edit_file", "data/sub/report.txt", "--old", "beta=2", "--new", "beta=99", "--json"],
        cwd=ws,
        shared_dir=shared_env,
    )
    assert (ws / "data").is_symlink()
    assert report_real.read_text(encoding="utf-8") == "alpha=1\nbeta=99\n"
    assert not list(report_real.parent.glob(".pf-fsop.tmp.*"))

    # 4. Writing directly to a whitelisted directory symlink fails cleanly and preserves symlink
    dir_write = _run_fsop(
        ["write_file", "data", "--content", "nope\n", "--json"],
        cwd=ws,
        shared_dir=shared_env,
        check=False,
    )
    assert dir_write.returncode == 1
    assert "cannot overwrite directory" in json.loads(dir_write.stdout)["error"]
    assert (ws / "data").is_symlink()

    # 5. Non-whitelisted file symlink: outside target MUST NOT be modified
    outside_real = outside / "secret.txt"
    outside_before = outside_real.read_text(encoding="utf-8")
    _run_fsop(
        ["write_file", "outside_file.txt", "--content", "local_only\n", "--json"],
        cwd=ws,
        shared_dir=shared_env,
    )
    assert outside_real.read_text(encoding="utf-8") == outside_before


def test_docker_pythonless_container_shared_symlink_end_to_end(tmp_path: Path) -> None:
    """Verify static pf-fsop inside a real Python-less BusyBox container with /e2e_workspace/pf-shared."""
    # Confirm container truly has NO python3/python
    chk = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            PYTHONLESS_IMAGE,
            "sh",
            "-c",
            "command -v python3 || command -v python || echo NO_PYTHON",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert chk.stdout.strip() == "NO_PYTHON"

    ws_host = tmp_path / "workspace"
    shared_host = tmp_path / "pf-shared"
    ws_host.mkdir()
    shared_host.mkdir()
    (shared_host / "output").mkdir(parents=True)
    (shared_host / "output" / "audit.log").write_text("header\nCONTAINER_AUDIT_V1\n", encoding="utf-8")
    (shared_host / "data" / "nested").mkdir(parents=True)
    (shared_host / "data" / "nested" / "item.txt").write_text("CONTAINER_DATA_V1\n", encoding="utf-8")
    (ws_host / "local.txt").write_text("CONTAINER_LOCAL\n", encoding="utf-8")

    # Container runs as root in BusyBox; make host dirs writable and clean
    for p in (tmp_path, ws_host, shared_host, shared_host / "output", shared_host / "data", shared_host / "data" / "nested"):
        os.chmod(p, 0o777)
    for f in (shared_host / "output" / "audit.log", shared_host / "data" / "nested" / "item.txt", ws_host / "local.txt"):
        os.chmod(f, 0o666)

    # Deliberately omit PF_SHARED_DIR env to verify default /e2e_workspace/pf-shared works in container
    script = r"""
set -eu
FSOP=/e2e_workspace/bin/pf-fsop

mkdir -p /workspace/output
ln -s /e2e_workspace/pf-shared/output/audit.log /workspace/output/audit.log
ln -s /e2e_workspace/pf-shared/data /workspace/data
ln -s /e2e_workspace/pf-shared/output/dangling.log /workspace/output/dangling.log
ln -s /etc/hosts /workspace/outside_hosts.txt
ln -s /workspace /workspace/loop_self

# 1. glob_files finds local + whitelisted file/dir symlinks, skips outside/loop/dangling
GLOB_OUT="$($FSOP glob_files '**/*' --path /workspace --json)"
echo "GLOB=$GLOB_OUT"
echo "$GLOB_OUT" | grep -q '/workspace/local.txt'
echo "$GLOB_OUT" | grep -q '/workspace/output/audit.log'
echo "$GLOB_OUT" | grep -q '/workspace/data/nested/item.txt'
if echo "$GLOB_OUT" | grep -q 'outside_hosts.txt'; then exit 11; fi
if echo "$GLOB_OUT" | grep -q 'loop_self'; then exit 12; fi
if echo "$GLOB_OUT" | grep -q 'dangling.log'; then exit 13; fi

# 2. search_files finds tokens in local + file-level symlink + nested dir symlink
SEARCH_OUT="$($FSOP search_files 'CONTAINER_' --path /workspace --literal --json)"
echo "SEARCH=$SEARCH_OUT"
echo "$SEARCH_OUT" | grep -q '"matches":3'
echo "$SEARCH_OUT" | grep -q 'CONTAINER_LOCAL'
echo "$SEARCH_OUT" | grep -q 'CONTAINER_AUDIT_V1'
echo "$SEARCH_OUT" | grep -q 'CONTAINER_DATA_V1'

# 2b. empty PF_SHARED_DIR="" also defaults to /e2e_workspace/pf-shared
EMPTY_ENV_SEARCH="$(PF_SHARED_DIR='' $FSOP search_files 'CONTAINER_AUDIT_V1' --path /workspace --literal --json)"
echo "$EMPTY_ENV_SEARCH" | grep -q '"matches":1'

# 3. edit_file & write_file on file-level whitelisted symlink preserve symlink & update target
$FSOP edit_file /workspace/output/audit.log --old 'CONTAINER_AUDIT_V1' --new 'CONTAINER_AUDIT_V2' --json >/dev/null
test -L /workspace/output/audit.log
grep -q 'CONTAINER_AUDIT_V2' /e2e_workspace/pf-shared/output/audit.log

printf 'header\nCONTAINER_AUDIT_V3\n' | $FSOP write_file /workspace/output/audit.log --content-stdin --json >/dev/null
test -L /workspace/output/audit.log
$FSOP read_file /workspace/output/audit.log --json | grep -q 'CONTAINER_AUDIT_V3'

# 4. write_file & edit_file inside directory-level whitelisted symlink
$FSOP edit_file /workspace/data/nested/item.txt --old 'CONTAINER_DATA_V1' --new 'CONTAINER_DATA_V2' --json >/dev/null
$FSOP write_file /workspace/data/created.txt --content "CREATED_IN_CONTAINER" --json >/dev/null
test -L /workspace/data
echo "ALL_CONTAINER_CHECKS_OK"
"""

    res = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-u",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            f"{NATIVE_BUILD_DIR}:/e2e_workspace/bin:ro",
            "-v",
            f"{shared_host}:/e2e_workspace/pf-shared",
            "-v",
            f"{ws_host}:/workspace",
            "-w",
            "/workspace",
            PYTHONLESS_IMAGE,
            "sh",
            "-c",
            script,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ALL_CONTAINER_CHECKS_OK" in res.stdout

    # Verify results directly on host-mounted shared directory and workspace symlinks
    assert (ws_host / "output" / "audit.log").is_symlink()
    assert (ws_host / "data").is_symlink()
    assert (shared_host / "output" / "audit.log").read_text(encoding="utf-8") == "header\nCONTAINER_AUDIT_V3\n"
    assert (shared_host / "data" / "nested" / "item.txt").read_text(encoding="utf-8") == "CONTAINER_DATA_V2\n"
    assert (shared_host / "data" / "created.txt").read_text(encoding="utf-8") == "CREATED_IN_CONTAINER"
    assert not list((shared_host / "output").glob(".pf-fsop.tmp.*"))
    assert not list((shared_host / "data").glob(".pf-fsop.tmp.*"))
    assert not list((ws_host / "output").glob(".pf-fsop.tmp.*"))
