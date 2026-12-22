"""Live FUSE/CAS plus static client and isolated no-Python container."""

import os
import stat
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pf_core.checkpoints import Checkpoints, Features
from pf_core.cli import PFCliDispatcher
from pf_core.mount import MountedSession
from pf_core.rpc import PFRpcServer
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_runner.delivery_checkpoints import PRIVATE
from pf_runner.pf_runtime import make_container_at_base_runner

pytestmark = pytest.mark.real_stack
IMAGE = "swe-milestone-preflight/busybox:1.37.0"


def test_checkpoint_live_stack(tmp_path, short_sock_dir):
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "pf.toml").write_text('[derived]\ninclude=["*.bin"]\n')
    (seed / "src").mkdir()
    (seed / "src/empty").touch()
    (seed / "src/main.py").write_text("old")
    (seed / "src/link").symlink_to("main.py")
    mp = tmp_path / "mp"
    mp.mkdir()
    db = tmp_path / "store.sqlite3"
    with Store.initialize(db, seed) as store:
        store.dispatch("w1")
        with MountedSession(db, "w1", mp, control_sock=short_sock_dir / "mount.sock") as mounted:
            binary = b"\x00\xff" + b"a" * 8192
            with (mp / "go.bin").open("wb", buffering=0) as fd:
                fd.write(binary)
                mounted.capture_checkpoint(key="del", transform=PRIVATE)
                fd.truncate(0)
                fd.write(b"latest")
            cp = Checkpoints(store)
            tree = cp.prepared("del")
            cp.bind("del", digest=tree.digest(), policy=PRIVATE.policy)
            access = cp.expose(("w1",), ["del"])
            (mp / "src/main.py").write_text("active")
            (mp / "secret").write_text("unpublished")
            mounted.freeze()
            store.gc_cas()
            runner = ValidationRunner(
                store,
                "w1",
                "/workspace",
                boundary=mounted,
                at_base_runner=make_container_at_base_runner(
                    docker_image=IMAGE,
                    run_id="cp-test",
                    worker_id="w1",
                    session_id="w1",
                    pf_state_dir=tmp_path,
                    fuse_uid=0,
                    fuse_gid=0,
                    effective_allow_other=True,
                ),
            )
            cli = PFCliDispatcher(
                runner, checkpoints=Features(True, True, True, True), checkpoint_context=lambda: access
            )
            sock = short_sock_dir / "rpc/pf.sock"
            server = PFRpcServer(sock, session_dispatchers={"w1": cli}, sock_mode=0o666, dir_mode=0o755).start()
            try:
                before = store.snapshot("w1")
                args = [
                    "docker",
                    "run",
                    "--rm",
                    "-i",
                    "--network",
                    "none",
                    "-v",
                    f"{sock.parent}:/rpc:ro",
                    "-v",
                    f"{Path('native/build/pf').resolve()}:/pf:ro",
                    "-e",
                    "PF_SESSION_ID=w1",
                    "-e",
                    "PF_RPC_SOCK=/rpc/pf.sock",
                    "-w",
                    "/workspace",
                    IMAGE,
                    "sh",
                    "-ec",
                ]
                script = """
                    ! command -v python && ! command -v python3
                    /pf checkpoint -m test | grep -q cp:2
                    /pf checkpoints --event delivery | grep -q cp:prev
                    /pf cat --at cp:prev src/empty
                    if /pf cat --at cp:prev ../secret >/tmp/out 2>/tmp/err; then exit 11; fi
                    test ! -s /tmp/out && test -s /tmp/err
                    if PF_SESSION_ID=w2 /pf checkpoints >/tmp/out 2>&1; then exit 12; fi
                    /pf cat --at cp:prev go.bin
                """
                proc = subprocess.run([*args, script], capture_output=True, timeout=30)
                assert proc.returncode == 0 and proc.stdout == binary, (proc.returncode, proc.stderr, proc.stdout[:110])
                script = """/pf run --at cp:prev --cwd src -- sh -ec '
                  test ! -e ../secret && test ! -e /rpc/pf.sock && test ! -e /e2e_workspace/pf-rpc/pf.sock
                  cat link; cat; echo temporary >main.py; exit 7'"""
                proc = subprocess.run([*args, script], input=b"stdin", capture_output=True, timeout=45)
                assert (proc.returncode, proc.stdout) == (7, b"oldstdin"), proc.stderr + proc.stdout
                res = cli.dispatch(["run", "--at", "cp:prev", "--timeout", "0.15", "--", "sleep", "10"])
                assert res.exit_code == 124, res
                event = threading.Event()
                timer = threading.Timer(1.0, event.set)
                timer.start()
                try:
                    res = cli.dispatch(["run", "--at", "cp:prev", "--", "sleep", "10"], cancel_event=event)
                    assert res.cancelled and res.exit_code == 143
                finally:
                    timer.cancel()
                assert not list(tmp_path.glob(".pf-replay-*"))
                assert not list((tmp_path / "snapshots-tmp").iterdir())
                assert store.snapshot("w1") == before
                assert (mp / "src/main.py").read_text() == "active"
                assert store.db.execute("SELECT count(*) FROM publications").fetchone()[0] == 1
                assert store.db.execute("SELECT count(*) FROM history").fetchone()[0] == len(
                    store.publication_snapshot(1)
                )
            finally:
                server.stop()


def test_checkpoint_fuse_concurrent_gc(tmp_path, short_sock_dir):
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "pf.toml").write_text('[derived]\ninclude=["*.bin"]\n')
    mp = tmp_path / "mp"
    mp.mkdir()
    (seed / "go.mod").write_text("module demo\n")
    (seed / "main.go").write_text("package main\nfunc main() {}\n")
    db = tmp_path / "store.sqlite3"
    with Store.initialize(db, seed) as store, Store(db) as gc:
        store.dispatch("w1")
        with MountedSession(db, "w1", mp, control_sock=short_sock_dir / "mount.sock") as mounted:
            path = mp / "go.bin"
            values = {i: bytes([i]) * 65536 for i in range(32)}
            with path.open("w+b", buffering=0) as fd, ThreadPoolExecutor(2) as pool:
                fd.write(values[0])

                def mutate():
                    for i in range(1, 32):
                        os.pwrite(fd.fileno(), values[i], 0)
                        path.rename(mp / "renamed.bin")
                        (mp / "renamed.bin").rename(path)

                writer = pool.submit(mutate)
                collector = pool.submit(lambda: [gc.gc_cas() for _ in range(32)])
                for i in range(12):
                    mounted.capture_checkpoint(key=f"p{i}", manual=True)
                writer.result()
                collector.result()
                fd.truncate(0)
            path.unlink()
            store.gc_cas()
            cp = Checkpoints(store)
            for i in range(12):
                key = f"manual/w1/p{i}"
                tree = cp.prepared(key)
                objs = [e for e in tree.entries.values() if stat.S_ISREG(e.mode) and e.tier == 2]
                assert len(objs) == 1 and objs[0].data(store) in values.values()
                cp.revoke(key)
            store.gc_cas()
            assert not store.referenced_cas_hashes()


@pytest.mark.parametrize("count", [1, 3])
def test_checkpoint_multistep_live_model_inputs(tmp_path, monkeypatch, count):
    from tests import test_tb4_r3_4_5_multistep_progression as fixture

    for flag in ("CAPTURE", "READ", "MANUAL", "EXECUTE"):
        monkeypatch.delenv("PF_CHECKPOINT_" + flag, raising=False)
    original = fixture._tool_call_msg

    def scripted(call_id, cmd):
        for step in (2, 3):
            if call_id in (f"l3-n1-s{step}", *(f"l3-w{i}-s{step}-1" for i in (1, 2, 3))):
                cmd = f'printf "previous=%s\\n" "$(pf cat --at cp:prev out_step{step - 1}.txt)"; ' + cmd
        return original(call_id, cmd)

    monkeypatch.setattr(fixture, "_tool_call_msg", scripted)
    fixture.test_layer3_real_docker_fuse_four_arm_synthetic_workdir_progression(tmp_path, count, fixture.Arm.PF)
    run = tmp_path / f"run-l3-n{count}-pf"
    members = tuple(f"w{i + 1}" for i in range(count))
    records = fixture._extract_worker_attempt_records(run, members)
    assert set(records) == set(members)
    for attempts in records.values():
        for command in ("pf checkpoint [", "pf checkpoints", "pf run --at cp:prev", "pf run --at PUB"):
            assert all(command in row["blob"] for row in attempts)
        for value in ("S1_PASS", "S2_FAIL"):
            assert any(f"previous={value}" in row["blob"] for row in attempts)
    with Store(run / "pf-state/store.sqlite3", read_only=True) as store:
        assert [tuple(r) for r in store.db.execute("SELECT state,number FROM checkpoints ORDER BY id")] == [
            ("visible", 1),
            ("visible", 2),
            ("bound", None),
        ]


def test_pending_publication_live_shell(tmp_path, short_sock_dir):
    import json

    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "x").write_text("before")
    mp = tmp_path / "mp"
    mp.mkdir()
    db = tmp_path / "store.sqlite3"
    with Store.initialize(db, seed) as store:
        store.dispatch("w1")
        with MountedSession(db, "w1", mp, allow_other=True, control_sock=short_sock_dir / "m.sock") as mounted:
            cli = PFCliDispatcher(
                ValidationRunner(store, "w1", "/workspace", boundary=mounted),
                checkpoints=Features(True, True, True, True),
            )
            sock = short_sock_dir / "rpc/pf.sock"
            server = PFRpcServer(sock, session_dispatchers={"w1": cli}, sock_mode=0o666, dir_mode=0o755).start()
            try:
                cid = mounted.begin_command()
                script = """
                ! command -v python && ! command -v python3
                printf after > x
                test "$(cat x)" = after
                test "$(/pf cat x)" = after
                test "$(/pf cat --at pub:1 x)" = before
                /pf diff --json
                /pf diff --from pub:1 --to current --json
                /pf note x private >/dev/null
                /pf publish -m change >/dev/null
                /pf diff --from 1 --to pub:2 --json
                /pf cat --at pub:0 x >/tmp/out 2>/tmp/error && exit 17
                test ! -s /tmp/out && test -s /tmp/error
                printf after > x
                /pf note x same-bytes >/dev/null
                /pf sync >/dev/null
                /pf publish -m explanation >/dev/null
                /pf cat --at pub:2 x
                """
                args = [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--user",
                    f"{os.getuid()}:{os.getgid()}",
                    "-v",
                    f"{mp}:/workspace",
                    "-v",
                    f"{sock.parent}:/rpc:ro",
                    "-v",
                    f"{Path('native/build/pf').resolve()}:/pf:ro",
                    "-e",
                    "PF_SESSION_ID=w1",
                    "-e",
                    "PF_RPC_SOCK=/rpc/pf.sock",
                    "-w",
                    "/workspace",
                    IMAGE,
                    "sh",
                    "-ec",
                    script,
                ]
                proc = subprocess.run(args, capture_output=True, timeout=35)
                assert not proc.returncode, (proc.stdout, proc.stderr)
                *reports, final = proc.stdout.splitlines()
                assert final == b"after" and len(reports) == 3
                for line in reports:
                    report = json.loads(line)
                    item = report.get("items", report.get("changes"))[0]
                    assert report["complete"] and item["action"] == "modify" and item["kind"] == "text"
                mounted.end_command(cid)
                assert cli.dispatch(["cat", "x@v2"]).stdout == "after"
                assert "same-bytes" not in cli.dispatch(["show", "x@v2", "--json"]).stdout
                assert "same-bytes" in cli.dispatch(["show", "x@v3", "--json"]).stdout
            finally:
                server.stop()
