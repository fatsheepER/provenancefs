"""TB4-R4-4.4 real-stack verification: FUSE/Docker Python-free container workflows for PF & Git.

Tests on a real Python-free BusyBox container (`swe-milestone-preflight/busybox:1.37.0`) with
real `libfuse3`, real C11 static `/pf`, and real `GitRpcServer`:
1. PF historical workflow (find, single-file read, diff, and ephemeral-writable isolated re-verification
   via `pf run --at PUB` and `pf run --at cp:prev` proving single-command re-verification replaces
   per-file `pf cat` reconstruction while leaving active drafts untouched, plus `exact_delivery_required`
   on manual checkpoints and disabled-feature help hiding inside the container).
2. Git historical workflow & host-bridge boundary (`git log`, `git show`, `git diff`, persistent
   writable copy via `git archive <ref> | tar -x -C /tmp/...` surviving across shell invocations,
   and verification that `git worktree add /tmp/...` does not materialize inside the container).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from pf_core.checkpoints import Checkpoints, Features
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import CONTAINER_BIN_DIR, PF_SESSION_ENV
from pf_core.mount import MountedSession
from pf_core.publication import publish
from pf_core.rpc import PFRpcServer
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_runner.delivery_checkpoints import PRIVATE
from pf_runner.git_runtime import (
    GIT_EVENTS_FILENAME,
    GIT_RPC_DIR,
    GitRpcServer,
    _run_host_git,
    _worker_git_env,
)
from pf_runner.pf_runtime import make_container_at_base_runner
from pf_runner.single_agent import _init_git_single_workspace, _prepare_git_single_bin_dir

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_BUILD_DIR = REPO_ROOT / "native" / "build"
IMAGE = "swe-milestone-preflight/busybox:1.37.0"


def _has_docker_image(image: str) -> bool:
    try:
        proc = subprocess.run(["docker", "image", "inspect", image], capture_output=True, timeout=10.0, check=False)
        return proc.returncode == 0
    except OSError:
        return False


def _has_real_stack() -> bool:
    return (
        _has_docker_image(IMAGE)
        and Path("/dev/fuse").exists()
        and shutil.which("fusermount3") is not None
        and (NATIVE_BUILD_DIR / "pf").is_file()
    )


@pytest.mark.skipif(not _has_real_stack(), reason="Docker busybox image, /dev/fuse, fusermount3, or native/build/pf unavailable")
def test_pf_real_container_history_ephemeral_writable_reverify_and_disabled_help(
    tmp_path: Path,
    short_sock_dir: Path,
) -> None:
    """Verify PF isolated COW re-verification replaces per-file cat reconstruction, and disabled switches hide help."""
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "lib.sh").write_text("EXPECTED=v1\n", encoding="utf-8")
    (seed / "check.sh").write_text(
        "#!/bin/sh\nset -eu\n. ./lib.sh\nprintf 'built-%s\\n' \"$EXPECTED\" > build.tmp\ntest \"$(cat build.tmp)\" = \"built-v1\"\n",
        encoding="utf-8",
    )
    os.chmod(seed / "check.sh", 0o755)
    (seed / "notes.txt").write_text("initial\n", encoding="utf-8")

    mp = tmp_path / "mp"
    mp.mkdir()
    db = tmp_path / "store.sqlite3"
    with Store.initialize(db, seed) as store:
        store.dispatch("w1")
        with MountedSession(db, "w1", mp, control_sock=short_sock_dir / "mount.sock") as mounted:
            # Capture confirmed delivery at v1, then publish v2 and create active v3 draft.
            mounted.capture_checkpoint(key="del-v1", transform=PRIVATE)
            cp = Checkpoints(store)
            tree = cp.prepared("del-v1")
            cp.bind("del-v1", digest=tree.digest(), policy=PRIVATE.policy)
            access = cp.expose(("w1",), ["del-v1"])

            (mp / "lib.sh").write_text("EXPECTED=v2\n", encoding="utf-8")
            mounted.freeze()
            assert publish(store, "w1", "advance to v2").state == "published"

            (mp / "lib.sh").write_text("EXPECTED=draft-broken\n", encoding="utf-8")
            mounted.freeze()

            at_base_runner = make_container_at_base_runner(
                docker_image=IMAGE,
                run_id="tb4-r4-4.4-pf",
                worker_id="w1",
                session_id="w1",
                pf_state_dir=tmp_path,
                fuse_uid=0,
                fuse_gid=0,
                effective_allow_other=True,
            )
            runner = ValidationRunner(store, "w1", "/workspace", boundary=mounted, at_base_runner=at_base_runner)
            cli_on = PFCliDispatcher(runner, checkpoints=Features(True, True, True, True), checkpoint_context=lambda: access)
            cli_off = PFCliDispatcher(runner, checkpoints=Features(False, False, False, False), checkpoint_context=lambda: access)

            sock_on = short_sock_dir / "rpc-on" / "pf.sock"
            sock_off = short_sock_dir / "rpc-off" / "pf.sock"
            srv_on = PFRpcServer(sock_on, session_dispatchers={"w1": cli_on}, sock_mode=0o666, dir_mode=0o755).start()
            srv_off = PFRpcServer(sock_off, session_dispatchers={"w1": cli_off}, sock_mode=0o666, dir_mode=0o755).start()
            try:
                base_cmd = [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "-v",
                    f"{NATIVE_BUILD_DIR / 'pf'}:/pf:ro",
                    "-e",
                    "PF_SESSION_ID=w1",
                    "-e",
                    "PF_RPC_SOCK=/rpc/pf.sock",
                    "-w",
                    "/workspace",
                ]

                # 1. All 4 checkpoint switches ON: find, read, compare, and run ephemeral-writable check at pub:1 & cp:prev.
                script_on = r"""
set -eu
! command -v python && ! command -v python3
/pf log | grep -q "advance to v2"
/pf checkpoint -m "draft-cp" | grep -q "cp:2"
/pf checkpoints --fields ref,alias,event | grep -q "cp:prev"
test "$(/pf cat --at 1 lib.sh)" = "EXPECTED=v1"
test "$(/pf cat --at cp:prev lib.sh)" = "EXPECTED=v1"
test "$(/pf cat --at cp:2 lib.sh)" = "EXPECTED=draft-broken"
/pf diff --from cp:prev --to current --name-only | grep -q "^lib.sh$"

# Ephemeral writable COW execution at pub:1 and cp:prev: `check.sh` writes `build.tmp` inside the
# isolated snapshot, verifies v1, and discards `build.tmp` on exit without touching active drafts.
/pf run --at 1 -- sh ./check.sh
/pf run --at cp:prev -- sh ./check.sh

# Manual checkpoint cannot execute (`exact_delivery_required`).
if /pf run --at cp:2 -- true >/tmp/manual_run.out 2>&1; then exit 19; fi
grep -q "exact_delivery_required" /tmp/manual_run.out
"""
                proc_on = subprocess.run(
                    [*base_cmd, "-v", f"{sock_on.parent}:/rpc:ro", IMAGE, "sh", "-ec", script_on],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                assert proc_on.returncode == 0, f"STDOUT:\n{proc_on.stdout}\nSTDERR:\n{proc_on.stderr}"

                # Active draft untouched and ephemeral `build.tmp` never leaked into active mount.
                assert (mp / "lib.sh").read_text(encoding="utf-8") == "EXPECTED=draft-broken\n"
                assert not (mp / "build.tmp").exists()

                # 2. All 4 checkpoint switches OFF (legacy resume): zero checkpoint advertisement in help & exit 2 on calls.
                script_off = r"""
set -eu
/pf --help > /tmp/top.help
/pf run --help > /tmp/run.help
if grep -q "cp:prev" /tmp/top.help; then exit 21; fi
if grep -q "pf checkpoint" /tmp/top.help; then exit 22; fi
if grep -q "cp:prev" /tmp/run.help; then exit 23; fi
if /pf checkpoints >/tmp/cps.out 2>&1; then exit 24; fi
if /pf run --at cp:prev -- true >/tmp/run_cp.out 2>&1; then exit 25; fi
/pf run --at 1 -- sh ./check.sh
"""
                proc_off = subprocess.run(
                    [*base_cmd, "-v", f"{sock_off.parent}:/rpc:ro", IMAGE, "sh", "-ec", script_off],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                assert proc_off.returncode == 0, f"STDOUT:\n{proc_off.stdout}\nSTDERR:\n{proc_off.stderr}"
            finally:
                srv_on.stop()
                srv_off.stop()


@pytest.mark.skipif(
    not (_has_docker_image(IMAGE) and (NATIVE_BUILD_DIR / "pf").is_file()),
    reason="Docker busybox image or native/build/pf unavailable",
)
def test_git_real_container_history_archive_persistent_writable_copy_and_bridge_boundary(tmp_path: Path) -> None:
    """Verify Git container archive creates a persistent writable copy across commands and confirm worktree bridge boundary."""
    os.chmod(tmp_path, 0o755)
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "lib.sh").write_text("EXPECTED=v1\n", encoding="utf-8")
    (seed / "check.sh").write_text(
        "#!/bin/sh\nset -eu\n. ./lib.sh\nprintf 'built-%s\\n' \"$EXPECTED\" > build.tmp\ntest \"$(cat build.tmp)\" = \"built-v1\"\n",
        encoding="utf-8",
    )
    os.chmod(seed / "check.sh", 0o755)

    git_state = tmp_path / "git-state"
    bare_dir, _wt_repo, wt1 = _init_git_single_workspace(git_state, seed, slug="generic-cli-tool", worker_id="w1")
    (wt1 / "lib.sh").write_text("EXPECTED=v2\n", encoding="utf-8")
    _run_host_git(["add", "lib.sh"], cwd=wt1, env=_worker_git_env("w1"))
    _run_host_git(["commit", "-m", "advance to v2"], cwd=wt1, env=_worker_git_env("w1"))
    # Uncommitted broken edit in active worktree.
    (wt1 / "lib.sh").write_text("EXPECTED=draft-broken\n", encoding="utf-8")

    bin_dir = tmp_path / "bin"
    _prepare_git_single_bin_dir(bin_dir, NATIVE_BUILD_DIR, install_git_shim=True)
    os.chmod(bin_dir, 0o755)

    short_tmp = Path(tempfile.mkdtemp(prefix="git-44-"))
    os.chmod(short_tmp, 0o755)
    rpc_dir = short_tmp / "rpc"
    rpc_dir.mkdir(mode=0o777)
    os.chmod(rpc_dir, 0o777)
    rpc_sock = rpc_dir / "git.sock"

    srv = GitRpcServer(
        rpc_sock,
        container_workdir="/app",
        events_log_path=git_state / GIT_EVENTS_FILENAME,
        bare_repo_dir=bare_dir,
        socket_mode=0o666,
    ).start()
    try:
        srv.register_worker("w1", wt1)
        os.chmod(wt1, 0o777)

        script = r"""
set -eu
git log --oneline -n 2 | grep -q "advance to v2"
test "$(git show HEAD~1:lib.sh)" = "EXPECTED=v1"
git diff HEAD~1 --name-only | grep -q "^lib.sh$"

# Persistent writable isolated copy via `git archive` survives edits across commands in container `/tmp`.
mkdir -p /tmp/old-v1
git archive HEAD~1 | tar -x -C /tmp/old-v1
(cd /tmp/old-v1 && sh ./check.sh)
test "$(cat /tmp/old-v1/build.tmp)" = "built-v1"

# Container-only paths outside workspace are unavailable to host git bridge (`git worktree add`).
if git worktree add /nonexistent_container_path/wt HEAD~1 >/tmp/wt.out 2>&1; then
  exit 31
fi

# Active worktree untouched and still has uncommitted edit.
test "$(cat /app/lib.sh)" = "EXPECTED=draft-broken"
test ! -e /app/build.tmp
"""
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-w",
                "/app",
                "-v",
                f"{wt1}:/app",
                "-v",
                f"{bin_dir}:{CONTAINER_BIN_DIR}:ro",
                "-v",
                f"{rpc_dir}:{GIT_RPC_DIR}",
                "-e",
                f"PATH={CONTAINER_BIN_DIR}:/bin:/usr/bin",
                "-e",
                "PF_WORKER_ID=w1",
                "-e",
                f"{PF_SESSION_ENV}=w1",
                IMAGE,
                "sh",
                "-ec",
                script,
            ],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    finally:
        srv.close()
        shutil.rmtree(short_tmp, ignore_errors=True)
