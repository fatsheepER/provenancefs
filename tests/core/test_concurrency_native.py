"""Real dual-FUSE + dual-Docker-container + C11 static `pf` concurrency tests for TB4-R1-2.4 (no mocks!).

Verifies all four acceptance scenarios end-to-end on Linux libfuse3 + Btrfs FICLONE + C11 `native/build/pf`
+ C11 `native/build/pf-trace` + host `PFRpcServer`:
  (a) W1 edits `solve.py` unpublished -> W2 reads `solve.py` and receives 1-time read-only in-flight
      "施工牌" notice (zero draft content leak);
  (b) W1 runs `pf publish solve.py -m "..."` -> W2 first read/write receives symbol-level update notice;
  (c) W1 breaks a function and runs `pf discard solve.py -m "Euler diverged"` -> W2 touches it, receives
      1-line dead-end signpost, inspects diff + failed command output via `pf show d1`, then 3 consecutive
      trunk publishes auto-silence the old dead-end signpost;
  (d) Tier 1 non-overlapping 3-way auto-merge, overlapping local conflict slice (+ peer note & verification
      status), and Tier 2 `.npz` concurrent update conflict report (both sides' producer cmd/exit/timestamp)
      + `--ours` override.
Also exercises dual Docker containers invoking C11 static `/e2e_workspace/bin/pf` over host AF_UNIX
`PFRpcServer` and asserts zero residual FUSE mounts or Docker containers after cleanup.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    CONTAINER_BIN_DIR,
    PF_RPC_DIR,
    PF_RPC_SOCK_ENV,
    PF_SESSION_ENV,
    PassiveNoticeKind,
    Tier,
)
from pf_core.mount import MountedSession
from pf_core.queries import FileQueries
from pf_core.reconcile import lineage
from pf_core.rpc import PFRpcServer
from pf_core.store import Store
from pf_core.validation import ValidationRunner

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "native"
BUILD_DIR = NATIVE_DIR / "build"
PF_BIN = BUILD_DIR / "pf"
PF_TRACE_BIN = BUILD_DIR / "pf-trace"

DOCKER_CANDIDATE_IMAGES = (
    "pf-harbor-agent/biped-contact-dynamics:37f553f3ce7d",
    "pf-harbor-agent/wal-recovery-ordering:7ff066cdfb41",
    "busybox:latest",
    "alpine:latest",
)


def _is_btrfs(path: Path) -> bool:
    proc = subprocess.run(["stat", "-f", "-c", "%T", str(path)], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and proc.stdout.strip().lower() == "btrfs"


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


def _pick_docker_image() -> str | None:
    if shutil.which("docker") is None:
        return None
    for img in DOCKER_CANDIDATE_IMAGES:
        proc = subprocess.run(["docker", "image", "inspect", img], capture_output=True, check=False)
        if proc.returncode == 0:
            return img
    return None


def _active_fuse_mounts_under(root: Path) -> list[str]:
    prefix = str(root.resolve())
    found: list[str] = []
    with Path("/proc/self/mountinfo").open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 5 and parts[4].startswith(prefix):
                found.append(parts[4])
    return found


@pytest.fixture(scope="module")
def native_bins() -> tuple[Path, Path]:
    res = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"make failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert PF_BIN.is_file()
    assert PF_TRACE_BIN.is_file()
    return PF_BIN, PF_TRACE_BIN


@pytest.fixture
def btrfs_fuse_dir() -> Iterator[Path]:
    if not _has_fuse3():
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    if not _is_btrfs(base):
        pytest.skip(f"{base} is not on Btrfs")
    work = Path(tempfile.mkdtemp(prefix="pf-collab-e2e-", dir=base))
    try:
        yield work
    finally:
        assert _active_fuse_mounts_under(work) == [], f"residual FUSE mounts under {work}"
        shutil.rmtree(work, ignore_errors=True)


def _run_pf(
    pf_bin: Path,
    sock_path: Path,
    args: list[str],
    *,
    cwd: Path,
    session_id: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, PF_RPC_SOCK_ENV: str(sock_path)}
    if session_id is not None:
        env[PF_SESSION_ENV] = session_id
    return subprocess.run(
        [str(pf_bin), *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )


def test_real_dual_fuse_concurrency_scenarios_abcd(
    btrfs_fuse_dir: Path,
    native_bins: tuple[Path, Path],
) -> None:
    pf_bin, pf_trace_bin = native_bins

    initial_solve = (
        "from pathlib import Path\n"
        "\n"
        "def integrate_top(x, dt):\n"
        "    return x + dt\n"
        "\n"
        "def integrate_mid(x, dt):\n"
        "    return x + 2.0 * dt\n"
        "\n"
        "def integrate_bot(x, dt):\n"
        "    return x + 3.0 * dt\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    val = integrate_top(1.0, 0.1) + integrate_mid(1.0, 0.1) + integrate_bot(1.0, 0.1)\n"
        "    Path('results').mkdir(exist_ok=True)\n"
        "    Path('results/walk.npz').write_bytes(b'PK\\x03\\x04\\x00' + f'VAL={val:.3f}'.encode() * 512)\n"
        "    print(f'SOLVE_OK val={val:.3f}')\n"
    )
    seed = btrfs_fuse_dir / "seed"
    (seed / "results").mkdir(parents=True)
    (seed / "solve.py").write_text(initial_solve, encoding="utf-8")
    (seed / "results" / "walk.npz").write_bytes(b"PK\x03\x04\x00" + b"SEED_WALK" * 512)

    state_dir = btrfs_fuse_dir / "pf-state"
    db_path = state_dir / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r1-2.4-dual-fuse")
    for sid in ("w1", "w2", "w3"):
        store.dispatch(sid, worker_id=sid)
    store.close()

    mnt_w1 = btrfs_fuse_dir / "mnt-w1"
    mnt_w2 = btrfs_fuse_dir / "mnt-w2"
    rpc_sock = btrfs_fuse_dir / "rpc" / "pf.sock"

    with (
        MountedSession(db_path, "w1", mnt_w1, allow_other=False) as m1,
        MountedSession(db_path, "w2", mnt_w2, allow_other=False) as m2,
        Store(db_path) as host_store,
    ):
        runner_w1 = ValidationRunner(host_store, "w1", mnt_w1, boundary=m1, trace_bin=pf_trace_bin)
        runner_w2 = ValidationRunner(host_store, "w2", mnt_w2, boundary=m2, trace_bin=pf_trace_bin)
        disp_w1 = PFCliDispatcher(runner_w1)
        disp_w2 = PFCliDispatcher(runner_w2)
        q_w2 = FileQueries(host_store, "w2")
        q_w3 = FileQueries(host_store, "w3")

        with PFRpcServer(rpc_sock, session_dispatchers={"w1": disp_w1, "w2": disp_w2}):
            # ==============================================================
            # Scenario (a): W1 edits solve.py unpublished -> W2 reads solve.py
            # receives 1-time read-only in-flight "施工牌" (ZERO draft leak!)
            # ==============================================================
            secret_draft = "UNPUBLISHED_SECRET_EULER_DRAFT_XYZ"
            (mnt_w1 / "solve.py").write_text(
                initial_solve.replace("return x + dt", f"# {secret_draft}\n    return x + 1.5 * dt"),
                encoding="utf-8",
            )
            # W2 reads solve.py on its own FUSE mount (sees original baseline, NEVER W1's draft!).
            w2_disk_read = (mnt_w2 / "solve.py").read_text(encoding="utf-8")
            assert secret_draft not in w2_disk_read
            assert w2_disk_read == initial_solve

            ctx_a1 = q_w2.on_file_touch("solve.py", op="read")
            inf_a = [n for n in ctx_a1.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
            assert len(inf_a) == 1
            assert "w1" in inf_a[0].line and "solve.py" in inf_a[0].line
            assert "integrate_top" in inf_a[0].line
            assert secret_draft not in ctx_a1.text

            # Second read by W2 -> zero repeat in-flight notice!
            ctx_a2 = q_w2.on_file_touch("solve.py", op="read")
            assert not [n for n in ctx_a2.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]

            # ==============================================================
            # Scenario (b): W1 runs `pf publish solve.py -m "..."` -> W2 first
            # read/write receives symbol-level update notice!
            # ==============================================================
            r_note = _run_pf(
                pf_bin,
                rpc_sock,
                ["note", "solve.py", "Keep integrate_top linear"],
                cwd=mnt_w1,
                session_id="w1",
            )
            assert r_note.returncode == 0, r_note.stdout + r_note.stderr

            r_pub1 = _run_pf(
                pf_bin,
                rpc_sock,
                ["publish", "solve.py", "-m", "Refine integrate_top gain to 1.5"],
                cwd=mnt_w1,
                session_id="w1",
            )
            assert r_pub1.returncode == 0, r_pub1.stdout + r_pub1.stderr
            assert "published: #2" in r_pub1.stdout

            ctx_b1 = q_w2.on_file_touch("solve.py", op="read")
            peer_b = [n for n in ctx_b1.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
            assert len(peer_b) == 1
            assert "solve.py@v2" in peer_b[0].line
            assert "~integrate_top" in peer_b[0].line
            assert "Keep integrate_top linear" in peer_b[0].line

            # Second touch by W2 -> zero repeat peer update notice!
            ctx_b2 = q_w2.on_file_touch("solve.py", op="read")
            assert ctx_b2.is_empty

            # ==============================================================
            # Scenario (c): W1 breaks function, runs failing cmd, runs
            # `pf discard solve.py -m "Euler diverged"` -> W2 gets 1-line
            # signpost, inspects `pf show d1`, then 3 trunk publishes auto-silence!
            # ==============================================================
            w1_cur = (mnt_w1 / "solve.py").read_text(encoding="utf-8")
            (mnt_w1 / "solve.py").write_text(
                w1_cur.replace("return x + 2.0 * dt", "raise RuntimeError('EULER_EXPLODED')"),
                encoding="utf-8",
            )
            r_fail = _run_pf(
                pf_bin,
                rpc_sock,
                ["run", "--", "python3", "solve.py"],
                cwd=mnt_w1,
                session_id="w1",
            )
            assert r_fail.returncode != 0
            assert "EULER_EXPLODED" in r_fail.stderr

            r_disc = _run_pf(
                pf_bin,
                rpc_sock,
                ["discard", "solve.py", "-m", "Euler diverged"],
                cwd=mnt_w1,
                session_id="w1",
            )
            assert r_disc.returncode == 0, r_disc.stdout + r_disc.stderr
            assert "discarded: d1" in r_disc.stdout
            # Live FUSE mount in W1 immediately reflects reverted baseline!
            assert (mnt_w1 / "solve.py").read_text(encoding="utf-8") == w1_cur

            # W2 touches solve.py -> receives 1-line dead-end signpost ONCE!
            ctx_c1 = q_w2.on_file_touch("solve.py", op="write")
            de_c = [n for n in ctx_c1.notices if n.kind == PassiveNoticeKind.DEAD_END]
            assert len(de_c) == 1
            assert "d1" in de_c[0].line
            assert "Euler diverged" in de_c[0].line
            assert "pf show d1" in de_c[0].line

            # W2 inspects `pf log solve.py`, `pf log solve.py --dead-ends`, and `pf show d1` via C11 `pf`!
            r_log = _run_pf(pf_bin, rpc_sock, ["log", "solve.py"], cwd=mnt_w2, session_id="w2")
            assert r_log.returncode == 0
            assert "1 discarded attempts" in r_log.stdout

            r_log_de = _run_pf(pf_bin, rpc_sock, ["log", "solve.py", "--dead-ends"], cwd=mnt_w2, session_id="w2")
            assert r_log_de.returncode == 0
            assert "Euler diverged" in r_log_de.stdout

            r_show = _run_pf(pf_bin, rpc_sock, ["show", "d1"], cwd=mnt_w2, session_id="w2")
            assert r_show.returncode == 0
            assert "EULER_EXPLODED" in r_show.stdout
            assert "FAILED COMMAND:" in r_show.stdout
            assert "DIFF:" in r_show.stdout

            # ==============================================================
            # Scenario (d1): Tier 1 non-overlapping 3-way auto-merge!
            # W2 (still at basis #1) edits integrate_bot -> `pf publish` auto-merges W1's integrate_top!
            # ==============================================================
            w2_edit_bot = initial_solve.replace("return x + 3.0 * dt", "return x + 3.5 * dt")
            (mnt_w2 / "solve.py").write_text(w2_edit_bot, encoding="utf-8")
            r_pub2 = _run_pf(
                pf_bin,
                rpc_sock,
                ["publish", "solve.py", "-m", "Refine integrate_bot to 3.5"],
                cwd=mnt_w2,
                session_id="w2",
            )
            assert r_pub2.returncode == 0, r_pub2.stdout + r_pub2.stderr
            assert "published: #3" in r_pub2.stdout
            assert "AUTO-MERGED:" in r_pub2.stdout
            merged_w2_disk = (mnt_w2 / "solve.py").read_text(encoding="utf-8")
            assert "return x + 1.5 * dt" in merged_w2_disk
            assert "return x + 3.5 * dt" in merged_w2_disk

            # Verify dual-parent DAG merge recorded in SQLite!
            latest_vid = host_store.versions_for_path("solve.py")[-1]["id"]
            assert {p["role"] for p in lineage(host_store, latest_vid)} == {"draft", "public"}

            # ==============================================================
            # Scenario (d2): Tier 1 overlapping conflict slice + peer note & verification status!
            # ==============================================================
            r_sync1 = _run_pf(pf_bin, rpc_sock, ["sync"], cwd=mnt_w1, session_id="w1")
            assert r_sync1.returncode == 0
            w1_after_sync = (mnt_w1 / "solve.py").read_text(encoding="utf-8")
            assert "return x + 3.5 * dt" in w1_after_sync

            # W1 edits integrate_mid, runs passing verification, publishes (trunk advance #2 after d1).
            (mnt_w1 / "solve.py").write_text(
                w1_after_sync.replace("return x + 2.0 * dt", "return x + 2.25 * dt"),
                encoding="utf-8",
            )
            r_run_w1 = _run_pf(pf_bin, rpc_sock, ["run", "--", "python3", "solve.py"], cwd=mnt_w1, session_id="w1")
            assert r_run_w1.returncode == 0
            r_pub3 = _run_pf(
                pf_bin,
                rpc_sock,
                ["publish", "solve.py", "-m", "W1 sets mid gain 2.25"],
                cwd=mnt_w1,
                session_id="w1",
            )
            assert r_pub3.returncode == 0, r_pub3.stdout

            # W2 also edits integrate_mid -> overlapping conflict!
            (mnt_w2 / "solve.py").write_text(
                merged_w2_disk.replace("return x + 2.0 * dt", "return x + 2.75 * dt"),
                encoding="utf-8",
            )
            r_conf = _run_pf(
                pf_bin,
                rpc_sock,
                ["publish", "solve.py", "-m", "W2 sets mid gain 2.75"],
                cwd=mnt_w2,
                session_id="w2",
            )
            assert r_conf.returncode == 1
            assert "CONFLICT (text): solve.py" in r_conf.stdout
            assert "<<<<<<< PF draft" in r_conf.stdout
            assert ">>>>>>> PF public" in r_conf.stdout
            assert "W1 sets mid gain 2.25" in r_conf.stdout
            assert "peer verification: passed" in r_conf.stdout
            # Conflict markers are materialized into W2's live FUSE view!
            assert "<<<<<<< PF draft" in (mnt_w2 / "solve.py").read_text(encoding="utf-8")

            # W2 resolves conflict and publishes (trunk advance #3 after d1 -> auto-silences d1!).
            (mnt_w2 / "solve.py").write_text(
                merged_w2_disk.replace("return x + 2.0 * dt", "return x + 2.50 * dt"),
                encoding="utf-8",
            )
            r_pub4 = _run_pf(
                pf_bin,
                rpc_sock,
                ["publish", "solve.py", "-m", "Resolve mid gain to 2.50"],
                cwd=mnt_w2,
                session_id="w2",
            )
            assert r_pub4.returncode == 0, r_pub4.stdout

            # Verify 3 consecutive trunk publishes (#3, #4, #5 after d1.base_pub=#2) auto-silenced d1 for W3!
            ctx_w3_after = q_w3.on_file_touch("solve.py", op="read")
            assert not [n for n in ctx_w3_after.notices if n.kind == PassiveNoticeKind.DEAD_END]

            # ==============================================================
            # Scenario (d3): Tier 2 `.npz` concurrent update conflict + `--ours`!
            # ==============================================================
            # W1 already generated `results/walk.npz` via `pf run -- python3 solve.py` above -> publish it!
            r_pub_npz1 = _run_pf(
                pf_bin,
                rpc_sock,
                ["publish", "results/walk.npz", "-m", "W1 walk artifact"],
                cwd=mnt_w1,
                session_id="w1",
            )
            assert r_pub_npz1.returncode == 0, r_pub_npz1.stdout

            # W2 generates its own `results/walk.npz` via `pf run -- python3 solve.py` -> Tier 2 conflict!
            r_run_w2 = _run_pf(pf_bin, rpc_sock, ["run", "--", "python3", "solve.py"], cwd=mnt_w2, session_id="w2")
            assert r_run_w2.returncode == 0
            w2_npz_bytes = (mnt_w2 / "results" / "walk.npz").read_bytes()

            r_npz_conf = _run_pf(
                pf_bin,
                rpc_sock,
                ["publish", "results/walk.npz", "-m", "W2 walk artifact"],
                cwd=mnt_w2,
                session_id="w2",
            )
            assert r_npz_conf.returncode == 1
            assert "CONFLICT (artifact): results/walk.npz" in r_npz_conf.stdout
            assert "ours producer:" in r_npz_conf.stdout
            assert "peer producer:" in r_npz_conf.stdout
            assert "python3 solve.py" in r_npz_conf.stdout
            assert "exit=0" in r_npz_conf.stdout
            assert (mnt_w2 / "results" / "walk.npz").read_bytes() == w2_npz_bytes

            # Explicit `--ours` override succeeds and publishes W2's Tier 2 artifact cleanly!
            r_npz_ours = _run_pf(
                pf_bin,
                rpc_sock,
                ["publish", "results/walk.npz", "--ours", "-m", "W2 walk override"],
                cwd=mnt_w2,
                session_id="w2",
            )
            assert r_npz_ours.returncode == 0, r_npz_ours.stdout
            walk_versions = host_store.versions_for_path("results/walk.npz")
            assert walk_versions[-1]["tier"] == int(Tier.ARTIFACT)
            assert host_store.cas.contains(walk_versions[-1]["sha256"])


def test_real_dual_docker_containers_c11_pf_over_uds_rpc(
    btrfs_fuse_dir: Path,
    native_bins: tuple[Path, Path],
) -> None:
    docker_image = _pick_docker_image()
    if docker_image is None:
        pytest.skip("No local Docker image available for dual-container test")
    _, pf_trace_bin = native_bins

    seed = btrfs_fuse_dir / "seed-docker"
    seed.mkdir(parents=True)
    (seed / "solve.py").write_text(
        "def alpha():\n    return 1\n\ndef beta():\n    return 2\n",
        encoding="utf-8",
    )

    state_dir = btrfs_fuse_dir / "pf-state-docker"
    db_path = state_dir / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r1-2.4-docker")
    store.dispatch("w1", worker_id="w1")
    store.dispatch("w2", worker_id="w2")
    store.close()

    mnt_w1 = btrfs_fuse_dir / "mnt-dc-w1"
    mnt_w2 = btrfs_fuse_dir / "mnt-dc-w2"
    rpc_dir = btrfs_fuse_dir / "rpc-docker"
    rpc_sock = rpc_dir / "pf.sock"

    tag = uuid.uuid4().hex[:8]
    c1 = f"pf-tb4-24-w1-{tag}"
    c2 = f"pf-tb4-24-w2-{tag}"
    uid_gid = f"{os.getuid()}:{os.getgid()}"

    with (
        MountedSession(db_path, "w1", mnt_w1, allow_other=False) as m1,
        MountedSession(db_path, "w2", mnt_w2, allow_other=False) as m2,
        Store(db_path) as host_store,
    ):
        r1 = ValidationRunner(host_store, "w1", mnt_w1, boundary=m1, trace_bin=pf_trace_bin)
        r2 = ValidationRunner(host_store, "w2", mnt_w2, boundary=m2, trace_bin=pf_trace_bin)
        d1 = PFCliDispatcher(r1)
        d2 = PFCliDispatcher(r2)

        with PFRpcServer(rpc_sock, session_dispatchers={"w1": d1, "w2": d2}, sock_mode=0o600):
            try:
                for cname, sid in ((c1, "w1"), (c2, "w2")):
                    start = subprocess.run(
                        [
                            "docker",
                            "run",
                            "-d",
                            "--name",
                            cname,
                            "--network=none",
                            "--user",
                            uid_gid,
                            "-e",
                            f"{PF_SESSION_ENV}={sid}",
                            "-v",
                            f"{BUILD_DIR}:{CONTAINER_BIN_DIR}:ro",
                            "-v",
                            f"{rpc_dir}:{PF_RPC_DIR}",
                            docker_image,
                            "sleep",
                            "60",
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    assert start.returncode == 0, f"failed to start {cname}: {start.stderr}"

                # W1 modifies alpha() on its FUSE workspace, then invokes C11 `pf` INSIDE Docker container c1!
                (mnt_w1 / "solve.py").write_text(
                    "def alpha():\n    return 11\n\ndef beta():\n    return 2\n",
                    encoding="utf-8",
                )
                pub_c1 = subprocess.run(
                    [
                        "docker",
                        "exec",
                        c1,
                        f"{CONTAINER_BIN_DIR}/pf",
                        "publish",
                        "solve.py",
                        "-m",
                        "Container W1 updates alpha",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert pub_c1.returncode == 0, pub_c1.stdout + pub_c1.stderr
                assert "published: #2" in pub_c1.stdout

                # W2 modifies beta() on its FUSE workspace, then invokes C11 `pf` INSIDE Docker container c2!
                (mnt_w2 / "solve.py").write_text(
                    "def alpha():\n    return 1\n\ndef beta():\n    return 22\n",
                    encoding="utf-8",
                )
                status_c2 = subprocess.run(
                    ["docker", "exec", c2, f"{CONTAINER_BIN_DIR}/pf", "status", "--json"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert status_c2.returncode == 0, status_c2.stdout + status_c2.stderr
                st2 = json.loads(status_c2.stdout)
                assert st2["session_id"] == "w2"
                assert st2["behind_trunk"] is True

                pub_c2 = subprocess.run(
                    [
                        "docker",
                        "exec",
                        c2,
                        f"{CONTAINER_BIN_DIR}/pf",
                        "publish",
                        "solve.py",
                        "-m",
                        "Container W2 updates beta",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert pub_c2.returncode == 0, pub_c2.stdout + pub_c2.stderr
                assert "published: #3" in pub_c2.stdout
                assert "AUTO-MERGED:" in pub_c2.stdout
                final_text = (mnt_w2 / "solve.py").read_text(encoding="utf-8")
                assert "return 11" in final_text
                assert "return 22" in final_text
            finally:
                for cname in (c1, c2):
                    subprocess.run(["docker", "rm", "-f", cname], capture_output=True, check=False)

    # Verify zero residual test containers.
    ps = subprocess.run(
        ["docker", "ps", "-a", "--filter", "name=pf-tb4-24-", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ps.stdout.strip() == ""
