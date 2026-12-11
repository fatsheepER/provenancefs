"""Regression tests for TB4-R2-3.4-010 Git-arm `.git-rpc` binary stdout preservation.

In TB4-R2-3.4-pp-Git-010, `GitRpcServer._execute_git` decoded `git` stdout as UTF-8
with `errors="replace"`, silently corrupting binary outputs from `git show <ref>:<db>`
and `git cat-file blob <sha>` (inflating 86,016B SQLite databases to 88,680/88,740B
with U+FFFD replacement characters).

These tests verify:
1. `RpcResponseFrame.from_raw_bytes` keeps clean UTF-8 text in plain `stdout`/`stderr`
   (zero overhead, backwards-compatible wire format) and losslessly base64-encodes
   binary payloads (NUL bytes or invalid UTF-8) into `stdout_b64`/`stderr_b64`.
2. Real end-to-end `GitRpcServer` + compiled C11 static `native/build/pf` (`.git-rpc`)
   preserves real SQLite databases, all-256-byte payloads, and multi-hundred-KiB binary
   blobs byte-for-byte over AF_UNIX UDS without corruption.
3. Invalid base64 frames in the C11 client are rejected cleanly with exit code 2.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sqlite3
import subprocess
import threading
from pathlib import Path

import pytest

from pf_core.contracts import RpcResponseFrame
from pf_runner.git_runtime import (
    GIT_SHIM_MARKER,
    GitRpcServer,
    _run_host_git,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PF_NATIVE_BIN = REPO_ROOT / "native" / "build" / "pf"


def test_rpc_response_frame_text_vs_binary_roundtrip() -> None:
    # Plain UTF-8 text stays in `stdout` with no `stdout_b64` key on wire.
    text_frame = RpcResponseFrame.from_raw_bytes(
        exit_code=0,
        stdout="hello 世界\n".encode(),
        stderr=b"warn\n",
    )
    assert text_frame.stdout == "hello 世界\n"
    assert text_frame.stdout_b64 is None
    assert text_frame.stderr == "warn\n"
    assert text_frame.stderr_b64 is None
    wire = json.loads(text_frame.to_jsonl().decode("utf-8"))
    assert "stdout_b64" not in wire
    assert "stderr_b64" not in wire
    assert RpcResponseFrame.from_jsonl(text_frame.to_jsonl()) == text_frame
    assert text_frame.stdout_bytes() == "hello 世界\n".encode()

    # Binary stdout (NUL + invalid UTF-8) and binary stderr round-trip losslessly.
    all_bytes = bytes(range(256))
    nul_only = b"SQLite format 3\x00"
    bin_frame = RpcResponseFrame.from_raw_bytes(
        exit_code=0,
        stdout=all_bytes,
        stderr=nul_only,
    )
    assert bin_frame.stdout == ""
    assert bin_frame.stdout_b64 is not None
    assert bin_frame.stderr == ""
    assert bin_frame.stderr_b64 is not None
    restored = RpcResponseFrame.from_jsonl(bin_frame.to_jsonl())
    assert restored == bin_frame
    assert restored.stdout_bytes() == all_bytes
    assert restored.stderr_bytes() == nul_only


@pytest.mark.skipif(not PF_NATIVE_BIN.is_file(), reason="native/build/pf not built")
def test_git_rpc_c11_preserves_sqlite_and_binary_blobs_byte_for_byte(tmp_path: Path) -> None:
    bare_dir = tmp_path / "bare.git"
    wt_dir = tmp_path / "wt-w1"
    events_log = tmp_path / "git_events.jsonl"
    sock_path = tmp_path / "git.sock"

    _run_host_git(["init", "--bare", "--initial-branch=main", str(bare_dir)], cwd=tmp_path)
    _run_host_git(["clone", str(bare_dir), str(wt_dir)], cwd=tmp_path)
    _run_host_git(["config", "user.name", "test"], cwd=wt_dir)
    _run_host_git(["config", "user.email", "test@local"], cwd=wt_dir)

    data_dir = wt_dir / "data"
    data_dir.mkdir(parents=True)

    # 1. Create a real SQLite 3 database (~90 KiB) mimicking production-planning erp.db.
    db_path = data_dir / "erp.db"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE orders(id INTEGER PRIMARY KEY, sku TEXT, payload BLOB)")
    con.executemany(
        "INSERT INTO orders(sku, payload) VALUES (?, ?)",
        [(f"MB-{i:04d}", bytes((i + j) % 256 for j in range(512))) for i in range(150)],
    )
    con.commit()
    con.close()
    orig_db_bytes = db_path.read_bytes()
    assert len(orig_db_bytes) > 65536
    assert orig_db_bytes.startswith(b"SQLite format 3\x00")

    # 2. Exact all-256-byte pattern and larger 256 KiB binary blob.
    all_bytes = bytes(range(256))
    (data_dir / "all_bytes.bin").write_bytes(all_bytes)
    large_blob = os.urandom(256 * 1024 + 13)
    (data_dir / "large.bin").write_bytes(large_blob)
    (data_dir / "readme.txt").write_text("plain text ok\n", encoding="utf-8")

    _run_host_git(["add", "data"], cwd=wt_dir)
    _run_host_git(["commit", "-m", "seed binaries"], cwd=wt_dir)
    _run_host_git(["push", "-u", "origin", "main"], cwd=wt_dir)
    seed_sha = _run_host_git(["rev-parse", "HEAD"], cwd=wt_dir).stdout.strip()
    db_blob_sha = _run_host_git(["rev-parse", "HEAD:data/erp.db"], cwd=wt_dir).stdout.strip()

    server = GitRpcServer(
        sock_path,
        events_log_path=events_log,
        container_workdir="/app",
        bare_repo_dir=bare_dir,
    )
    server.register_worker("w1", wt_dir)
    server.start()
    try:
        rpc_env = {
            **os.environ,
            "PF_RPC_SOCK": str(sock_path),
            "PF_WORKER_ID": "w1",
        }

        def run_rpc_git(*git_args: str) -> subprocess.CompletedProcess[bytes]:
            return subprocess.run(
                [str(PF_NATIVE_BIN), GIT_SHIM_MARKER, *git_args],
                cwd=str(wt_dir),
                env=rpc_env,
                capture_output=True,
                check=False,
                timeout=30.0,
            )

        # (a) `git show <sha>:data/erp.db` matches byte-for-byte and opens cleanly in SQLite.
        res_show_db = run_rpc_git("show", f"{seed_sha}:data/erp.db")
        assert res_show_db.returncode == 0
        assert len(res_show_db.stdout) == len(orig_db_bytes)
        assert hashlib.sha256(res_show_db.stdout).hexdigest() == hashlib.sha256(orig_db_bytes).hexdigest()

        extracted_db = tmp_path / "extracted_erp.db"
        extracted_db.write_bytes(res_show_db.stdout)
        check_con = sqlite3.connect(extracted_db)
        assert check_con.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert check_con.execute("SELECT COUNT(*) FROM orders").fetchone() == (150,)
        check_con.close()

        # (b) `git cat-file blob <sha>` matches `git cat-file -s <sha>` and original bytes.
        res_size = run_rpc_git("cat-file", "-s", db_blob_sha)
        assert res_size.returncode == 0
        assert int(res_size.stdout.decode("ascii").strip()) == len(orig_db_bytes)

        res_cat = run_rpc_git("cat-file", "blob", db_blob_sha)
        assert res_cat.returncode == 0
        assert res_cat.stdout == orig_db_bytes

        # (c) Exact all-256-byte sequence and >256 KiB random binary blob.
        res_all = run_rpc_git("show", "HEAD:data/all_bytes.bin")
        assert res_all.returncode == 0
        assert res_all.stdout == all_bytes

        res_large = run_rpc_git("show", "HEAD:data/large.bin")
        assert res_large.returncode == 0
        assert res_large.stdout == large_blob

        # (d) Normal text output remains untouched.
        res_txt = run_rpc_git("show", "HEAD:data/readme.txt")
        assert res_txt.returncode == 0
        assert res_txt.stdout == b"plain text ok\n"
    finally:
        server.close()


@pytest.mark.skipif(not PF_NATIVE_BIN.is_file(), reason="native/build/pf not built")
def test_c11_rpc_client_rejects_malformed_stdout_b64(tmp_path: Path) -> None:
    sock_path = tmp_path / "bad.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(1)

    def serve_once() -> None:
        conn, _ = srv.accept()
        with conn:
            conn.recv(4096)
            bad = json.dumps({"exit_code": 0, "stdout": "", "stdout_b64": "not!valid!b64", "stderr": ""}) + "\n"
            conn.sendall(bad.encode("utf-8"))

    t = threading.Thread(target=serve_once, daemon=True)
    t.start()
    try:
        proc = subprocess.run(
            [str(PF_NATIVE_BIN), "__pf_git__", "status"],
            env={**os.environ, "PF_RPC_SOCK": str(sock_path), "PF_WORKER_ID": "w1"},
            capture_output=True,
            timeout=10.0,
            check=False,
        )
        assert proc.returncode == 2
        assert b"invalid stdout_b64" in proc.stderr
    finally:
        t.join(timeout=5.0)
        srv.close()
