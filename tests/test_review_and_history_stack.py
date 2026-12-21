"""Exercise the static client and host-only trace streams across a real container boundary."""

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from pf_core.cli import PFCliDispatcher
from pf_core.contracts import PF_RPC_SOCK_ENV, PF_SESSION_ENV
from pf_core.observer import run_observed_command
from pf_core.rpc import PFRpcServer
from pf_core.trace_stream import new_trace_channel
from pf_core.validation import ValidationRunner
from tests.test_w1_cli_axi import _make_store

pytestmark = pytest.mark.real_stack
IMAGE = "swe-milestone-preflight/busybox:1.37.0"


@pytest.fixture(scope="module")
def binaries():
    root = Path(__file__).resolve().parents[1] / "native"
    subprocess.run(["make", "-C", root, "all"], check=True)
    return root / "build"


def docker_command(binaries, image=IMAGE):
    if (
        not shutil.which("docker")
        or subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode
    ):
        pytest.skip(f"requires Docker with {image}")
    return ["docker", "run", "--rm", "--network=none", "-v", f"{binaries}:/native:ro"]


@pytest.mark.parametrize("user", ["0", "1001:1001"])
def test_private_trace_stream(tmp_path, binaries, user):
    pipe = new_trace_channel(tmp_path)
    prefix = [
        *docker_command(binaries),
        "--cap-add=SYS_PTRACE",
        "--security-opt",
        "seccomp=unconfined",
        "--user",
        user,
        "-v",
        f"{pipe}:/trace:ro",
        IMAGE,
    ]
    for i, cmd in enumerate(
        (
            "echo success; ! command -v python",
            "test ! -e /trace/0.stdio && test ! -e /trace/0.jsonl && yes X | head -c 200000",
        )
    ):
        r = run_observed_command(
            ["/bin/sh", "-c", cmd],
            exec_prefix=prefix,
            host_trace_path=tmp_path / f"{i}.jsonl",
            container_trace_path=f"/trace/{i}.jsonl",
            trace_channel=pipe,
            trace_bin="/native/pf-trace",
            attempt_id=str(i),
        )
        assert r.returncode == 0 and r.events and r.stdio_frames and not list(pipe.iterdir())
        assert r.stdout == (b"X\n" * 100000 if i else b"success\n")


@pytest.mark.parametrize("shell", ["dash", "bash", "busybox"])
def test_static_cat_streams(tmp_path, short_sock_dir, binaries, shell):
    data = b"\x00\xff" + b"x" * 18200
    store = _make_store(tmp_path, {"data": data})
    try:
        store.dispatch("w1", worker_id="w1")
        cli = PFCliDispatcher(ValidationRunner(store, "w1", "/workspace"))
        sock = short_sock_dir / "pf.sock"
        env = {
            **os.environ,
            PF_RPC_SOCK_ENV: str(sock),
            PF_SESSION_ENV: "w1",
            "PATH": f"{binaries}:{os.environ['PATH']}",
        }
        cmd = [shell, "-c"]
        if shell in {"busybox", "dash"}:
            image = IMAGE if shell == "busybox" else "debian:bookworm-slim"
            cmd = [
                *docker_command(binaries, image),
                "-v",
                f"{short_sock_dir}:/rpc:ro",
                "-e",
                f"{PF_RPC_SOCK_ENV}=/rpc/pf.sock",
                "-e",
                f"{PF_SESSION_ENV}=w1",
                "-e",
                "PATH=/native:/bin:/usr/bin",
                image,
                "/bin/sh" if shell == "busybox" else "/bin/dash",
                "-c",
            ]
        with PFRpcServer(sock, session_dispatchers={"w1": cli}):

            def run(script):
                return subprocess.run([*cmd, script], env=env, cwd=tmp_path, capture_output=True, timeout=20)

            raw = run("pf --cwd . cat data@v1 | cat")
            assert raw.returncode == 0 and raw.stdout == data, raw.stderr
            bad = run("pf --cwd . cat @v1 >invalid; rc=$?; cat invalid; rm invalid; exit $rc")
            assert bad.returncode and bad.stdout == b"" and bad.stderr
            encoded = run("pf --cwd . cat --at 1 data --json")
            assert encoded.returncode == 0 and base64.b64decode(json.loads(encoded.stdout)["content_b64"]) == data
    finally:
        store.close()
