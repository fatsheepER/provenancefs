"""Real Linux libfuse3 + C11 `pf-trace` + C11 `pf` CLI acceptance tests for TB4-R4-4.2.

Verifies in-flight cycle re-arm (publish / discard -> re-edit), `read_then_peer_write` vs
`both_writing` collision distinction, Tier B & zero-draft-leak privacy, and 110-file bulk
read aggregation without dropping OS-level `pf_activity_reads` over real concurrent FUSE mounts.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from pf_core.contracts import PF_RPC_SOCK_ENV, PassiveNoticeKind
from pf_core.mount import MountedSession
from pf_core.queries import FileQueries
from pf_core.store import Store
from pf_core.validation import PfCommandDispatcher, PfRpcServer, ValidationRunner

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
PF_BIN = NATIVE_DIR / "build" / "pf"
PF_TRACE_BIN = NATIVE_DIR / "build" / "pf-trace"


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


@pytest.fixture(scope="module")
def native_bins() -> tuple[Path, Path]:
    res = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"make failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert PF_BIN.is_file()
    assert PF_TRACE_BIN.is_file()
    return PF_BIN, PF_TRACE_BIN


@pytest.fixture
def fuse_work_dir() -> Iterator[Path]:
    if not _has_fuse3():
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pf-r4-42-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run_pf(pf_bin: Path, sock_path: Path, args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[bytes]:
    env = {**os.environ, PF_RPC_SOCK_ENV: str(sock_path)}
    return subprocess.run(
        [str(pf_bin), *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        timeout=30.0,
        check=False,
    )


def test_real_fuse_in_flight_lifecycle_collision_kinds_and_bulk_read_aggregation(
    fuse_work_dir: Path,
    short_sock_dir: Path,
    native_bins: tuple[Path, Path],
) -> None:
    """Real FUSE + real `pf-trace` + C11 `pf` CLI test on a C/shell workspace (non-Python)."""
    pf_bin, pf_trace_bin = native_bins
    seed = fuse_work_dir / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "engine.c").write_text("int step(int x) { return x + 1; }\n", encoding="utf-8")
    for idx in range(110):
        (seed / "src" / f"unit_{idx:03d}.c").write_text(
            f"/* TOKEN_SCAN */\nint unit_{idx}(void) {{ return {idx}; }}\n",
            encoding="utf-8",
        )

    db_path = fuse_work_dir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r4-4.2-real")
    store.dispatch("w1", worker_id="w1")
    store.dispatch("w2", worker_id="w2")
    store.close()

    mnt_w1 = fuse_work_dir / "mnt-w1"
    mnt_w2 = fuse_work_dir / "mnt-w2"
    sock_w1 = short_sock_dir / "pf-42-w1.sock"
    sock_w2 = short_sock_dir / "pf-42-w2.sock"

    with (
        MountedSession(db_path, "w1", mnt_w1, allow_other=False) as m1,
        MountedSession(db_path, "w2", mnt_w2, allow_other=False) as m2,
        Store(db_path) as host_store,
    ):
        runner_w1 = ValidationRunner(host_store, "w1", mnt_w1, boundary=m1, trace_bin=pf_trace_bin)
        runner_w2 = ValidationRunner(host_store, "w2", mnt_w2, boundary=m2, trace_bin=pf_trace_bin)
        q1 = FileQueries(host_store, "w1", boundary=m1)

        with (
            PfRpcServer(sock_w1, PfCommandDispatcher(runner_w1)),
            PfRpcServer(sock_w2, PfCommandDispatcher(runner_w2)),
        ):
            # 1) Cycle 1: w2 edits src/engine.c + private Tier B dir via real FUSE.
            (mnt_w2 / "src" / "engine.c").write_text(
                "int step(int x) { /* REAL_SECRET_C1 */ return x + 11; }\n",
                encoding="utf-8",
            )
            (mnt_w2 / "priv_sandbox").mkdir()
            (mnt_w2 / "priv_sandbox" / "scratch.c").write_text(
                "int priv(void) { /* REAL_SECRET_PRIV */ return 0; }\n",
                encoding="utf-8",
            )

            # w1 reads src/engine.c via real `pf-trace` (`cat src/engine.c`) -> read_then_peer_write!
            r1 = _run_pf(pf_bin, sock_w1, ["run", "--", "cat", "src/engine.c"], cwd=mnt_w1)
            assert r1.returncode == 0
            act1 = host_store.db.execute(
                "SELECT act_id FROM activities WHERE session_id='w1' ORDER BY started_ns DESC LIMIT 1"
            ).fetchone()[0]
            ctx1 = q1.passive_context_for_activity(act1, max_chars=600)
            inf1 = [n for n in ctx1.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
            assert len(inf1) == 1
            assert inf1[0].path == "src/engine.c"
            assert inf1[0].metadata["collision_kind"] == "read_then_peer_write"
            assert "REAL_SECRET_C1" not in ctx1.text
            assert "priv_sandbox" not in ctx1.text

            # Repeat read in Cycle 1 -> ZERO duplicate!
            r1_rep = _run_pf(pf_bin, sock_w1, ["run", "--", "cat", "src/engine.c"], cwd=mnt_w1)
            assert r1_rep.returncode == 0
            act1_rep = host_store.db.execute(
                "SELECT act_id FROM activities WHERE session_id='w1' ORDER BY started_ns DESC LIMIT 1"
            ).fetchone()[0]
            assert q1.passive_context_for_activity(act1_rep, max_chars=600).is_empty

            # 2) w2 discards src/engine.c via real C11 `pf discard`, then starts Cycle 2!
            r_disc = _run_pf(pf_bin, sock_w2, ["discard", "src/engine.c"], cwd=mnt_w2)
            assert r_disc.returncode == 0, r_disc.stdout.decode() + r_disc.stderr.decode()
            (mnt_w2 / "src" / "engine.c").write_text(
                "int step(int x) { /* REAL_SECRET_C2 */ return x + 22; }\n",
                encoding="utf-8",
            )

            # w1 writes src/engine.c via real traced shell -> fresh Cycle 2 notice with `both_writing`!
            r2 = _run_pf(
                pf_bin,
                sock_w1,
                ["run", "--", "sh", "-c", "printf 'int step(int x) { return x + 99; }\\n' > src/engine.c"],
                cwd=mnt_w1,
            )
            assert r2.returncode == 0
            act2 = host_store.db.execute(
                "SELECT act_id FROM activities WHERE session_id='w1' ORDER BY started_ns DESC LIMIT 1"
            ).fetchone()[0]
            ctx2 = q1.passive_context_for_activity(act2, max_chars=600)
            inf2 = [n for n in ctx2.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
            assert len(inf2) == 1
            assert inf2[0].metadata["collision_kind"] == "both_writing"
            assert "[both_writing; unpublished draft]" in inf2[0].line
            assert "REAL_SECRET_C2" not in ctx2.text

            # Real C11 `pf status --json` exposes collision_kind & draft_cycle_id with 0 content leak.
            r_st = _run_pf(pf_bin, sock_w1, ["status", "--json"], cwd=mnt_w1)
            assert r_st.returncode == 0
            st_payload = json.loads(r_st.stdout.decode("utf-8"))
            eng_peer = next(p for p in st_payload["in_flight_peers"] if p["path"] == "src/engine.c")
            assert eng_peer["collision_kind"] == "both_writing"
            assert eng_peer["draft_cycle_id"] is not None
            assert "REAL_SECRET_C2" not in r_st.stdout.decode("utf-8")

            # 3) Real 110-file bulk read (`grep -rl TOKEN_SCAN src/`) while w2 edits 10 of those files!
            for idx in range(10):
                (mnt_w2 / "src" / f"unit_{idx:03d}.c").write_text(
                    f"/* TOKEN_SCAN SECRET_U_{idx} */\nint unit_{idx}(void) {{ return {idx + 500}; }}\n",
                    encoding="utf-8",
                )

            r_bulk = _run_pf(pf_bin, sock_w1, ["run", "--", "grep", "-rl", "TOKEN_SCAN", "src"], cwd=mnt_w1)
            assert r_bulk.returncode == 0
            act_bulk = host_store.db.execute(
                "SELECT act_id FROM activities WHERE session_id='w1' ORDER BY started_ns DESC LIMIT 1"
            ).fetchone()[0]
            ctx_bulk = q1.passive_context_for_activity(act_bulk, max_chars=600)
            assert len(ctx_bulk.text) <= 600

            # All 110 unit_*.c reads MUST be preserved in pf_activity_reads & named_touches!
            bulk_reads = int(
                host_store.db.execute(
                    "SELECT COUNT(DISTINCT path) FROM pf_activity_reads WHERE act_id = ? AND path LIKE 'src/unit_%.c'",
                    (act_bulk,),
                ).fetchone()[0]
            )
            bulk_touches = int(
                host_store.db.execute(
                    "SELECT COUNT(DISTINCT path) FROM named_touches WHERE session = 'w1' AND path LIKE 'src/unit_%.c'",
                ).fetchone()[0]
            )
            assert bulk_reads == 110
            assert bulk_touches == 110

            # Display aggregates all 10 peer-edited files into ONE compact line!
            inf_bulk = [n for n in ctx_bulk.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
            assert len(inf_bulk) == 1
            assert inf_bulk[0].metadata["aggregated"] is True
            assert inf_bulk[0].metadata["count"] == 10
            assert inf_bulk[0].metadata["collision_kind"] == "read_then_peer_write"
            assert "SECRET_U_" not in ctx_bulk.text

            # Repeat bulk grep -> ZERO repeat in-flight notices!
            r_bulk2 = _run_pf(pf_bin, sock_w1, ["run", "--", "grep", "-rl", "TOKEN_SCAN", "src"], cwd=mnt_w1)
            assert r_bulk2.returncode == 0
            act_bulk2 = host_store.db.execute(
                "SELECT act_id FROM activities WHERE session_id='w1' ORDER BY started_ns DESC LIMIT 1"
            ).fetchone()[0]
            assert q1.passive_context_for_activity(act_bulk2, max_chars=600).is_empty
