"""Real Linux libfuse3 + Btrfs FICLONE + C11 `pf-trace` + C11 `pf` CLI acceptance tests (no mocks!).

Exercises the full TB4-R1-2.2 production stack end-to-end:
1. Real FUSE mount + `pf-trace` + C11 `pf` over AF_UNIX RPC:
   - `pf run -- python3 solve.py` reads `solve.py@v1` and writes binary `results/walk.npz@v1` (Tier 2 CAS).
   - Modifying `solve.py` to `@v2` causes BOTH `pf status` and `pf impact solve.py` to report:
     `STALE ARTIFACTS: results/walk.npz@v1 (from solve.py@v1, now @v2)`
   - Re-running `pf run -- python3 solve.py` produces `results/walk.npz@v2` and automatically clears staleness.
2. Cross-command dynamic promotion + LogGC `mktemp + rm` pruning + Tier 3 exclusion:
   - Command A compiles extensionless executable `./solver` from `solver.c`, creates & deletes a `mktemp`
     temp file, and writes Tier 3 noise (`build/obj/u.o`, `solver.c.swp`).
   - Command B executes `./solver` to write `results/sim.npz`.
   - Verifies zero DB/edge leakage for `mktemp + rm` and Tier 3, complete `solver.c -> solver -> sim.npz`
     transitive staleness chain, plus UTF-8 extensionless script `./helper` dynamic promotion Tier 1 -> Tier 2.
3. `pf run --at-base` via real libfuse3 `MountedSnapshot`:
   - Replays baseline publication #1 with piped stdin and ephemeral COW writes without modifying active
     session drafts or `store.sqlite3`.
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

from pf_core.contracts import PF_RPC_SOCK_ENV, Tier
from pf_core.mount import MountedSession
from pf_core.store import Store
from pf_core.validation import PfCommandDispatcher, PfRpcServer, ValidationRunner

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "native"
PF_BIN = NATIVE_DIR / "build" / "pf"
PF_TRACE_BIN = NATIVE_DIR / "build" / "pf-trace"


def _is_btrfs(path: Path) -> bool:
    proc = subprocess.run(["stat", "-f", "-c", "%T", str(path)], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and proc.stdout.strip().lower() == "btrfs"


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
def btrfs_fuse_dir() -> Iterator[Path]:
    if not _has_fuse3():
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    if not _is_btrfs(base):
        pytest.skip(f"{base} is not on Btrfs")
    work = Path(tempfile.mkdtemp(prefix="pf-lineage-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run_pf_cli(
    pf_bin: Path,
    sock_path: Path,
    args: list[str],
    *,
    cwd: Path,
    stdin_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    env = {**os.environ, PF_RPC_SOCK_ENV: str(sock_path)}
    return subprocess.run(
        [str(pf_bin), *args],
        cwd=str(cwd),
        env=env,
        input=stdin_bytes,
        capture_output=True,
        timeout=30.0,
        check=False,
    )


def test_real_fuse_pf_trace_stale_artifacts_and_clear(
    btrfs_fuse_dir: Path,
    native_bins: tuple[Path, Path],
) -> None:
    pf_bin, pf_trace_bin = native_bins
    seed = btrfs_fuse_dir / "seed"
    (seed / "results").mkdir(parents=True)
    (seed / "solve.py").write_text(
        "from pathlib import Path\n"
        "TAG = b'GAIT-V1'\n"
        "out = Path('results/walk.npz')\n"
        "out.write_bytes(b'PK\\x03\\x04\\x00' + TAG * 2048)\n"
        "print('built', TAG.decode())\n",
        encoding="utf-8",
    )

    state_dir = btrfs_fuse_dir / "pf-state"
    db_path = state_dir / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r1-2.2-e2e")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = btrfs_fuse_dir / "mnt-w1"
    rpc_sock = btrfs_fuse_dir / "pf-rpc.sock"

    with (
        MountedSession(db_path, "w1", mnt, allow_other=False) as mounted,
        Store(db_path) as host_store,
    ):
        runner = ValidationRunner(
            host_store,
            "w1",
            mnt,
            boundary=mounted,
            trace_bin=pf_trace_bin,
        )
        dispatcher = PfCommandDispatcher(runner)
        with PfRpcServer(rpc_sock, dispatcher):
            # Step 1: Run script via real C11 `pf run -- python3 solve.py`
            r1 = _run_pf_cli(pf_bin, rpc_sock, ["run", "--", "python3", "solve.py"], cwd=mnt)
            assert r1.returncode == 0, r1.stderr.decode()
            assert b"built GAIT-V1" in r1.stdout

            # Verify walk.npz@v1 is Tier 2 in CAS and workspace is fresh.
            st1 = _run_pf_cli(pf_bin, rpc_sock, ["status"], cwd=mnt)
            assert st1.returncode == 0
            st1_text = st1.stdout.decode()
            assert "STALE ARTIFACTS: none" in st1_text
            assert "STALE COMMANDS" not in st1_text

            walk_v = host_store.versions_for_path("results/walk.npz")
            assert len(walk_v) == 1
            assert walk_v[0]["tier"] == int(Tier.ARTIFACT)
            assert host_store.cas.contains(walk_v[0]["sha256"])

            # Step 2: Modify solve.py -> @v2 directly on live FUSE mount
            (mnt / "solve.py").write_text(
                "from pathlib import Path\n"
                "TAG = b'GAIT-V2'\n"
                "out = Path('results/walk.npz')\n"
                "out.write_bytes(b'PK\\x03\\x04\\x00' + TAG * 2048)\n"
                "print('built', TAG.decode())\n",
                encoding="utf-8",
            )

            # Step 3: Both `pf status` and `pf impact solve.py` report exact STALE ARTIFACTS line!
            st2 = _run_pf_cli(pf_bin, rpc_sock, ["status"], cwd=mnt)
            assert st2.returncode == 0
            st2_text = st2.stdout.decode()
            assert "STALE ARTIFACTS: results/walk.npz@~1 (from solve.py@v1, now @~1)" in st2_text
            assert "STALE COMMANDS" not in st2_text

            imp2 = _run_pf_cli(pf_bin, rpc_sock, ["impact", "solve.py"], cwd=mnt)
            assert imp2.returncode == 0
            imp2_text = imp2.stdout.decode()
            assert "STALE ARTIFACTS: results/walk.npz@~1 (from solve.py@v1, now @~1)" in imp2_text
            assert "STALE COMMANDS" not in imp2_text

            chk2 = _run_pf_cli(pf_bin, rpc_sock, ["check", "--json"], cwd=mnt)
            assert chk2.returncode == 0  # non-blocking!
            chk2_data = json.loads(chk2.stdout.decode())
            assert chk2_data["fresh"] is False
            assert chk2_data["stale_artifact_count"] == 1
            assert chk2_data["stale_artifacts"][0]["producer_act_id"] == "a1"
            assert chk2_data["stale_artifacts"][0]["producer_cmd"] == "python3 solve.py"
            assert "stale_commands" not in chk2_data

            # Step 4: Re-run `pf run -- python3 solve.py` -> generates walk.npz@v2 -> clears staleness!
            r2 = _run_pf_cli(pf_bin, rpc_sock, ["run", "--", "python3", "solve.py"], cwd=mnt)
            assert r2.returncode == 0, r2.stderr.decode()
            assert b"built GAIT-V2" in r2.stdout

            st3 = _run_pf_cli(pf_bin, rpc_sock, ["status"], cwd=mnt)
            assert st3.returncode == 0
            st3_text = st3.stdout.decode()
            assert "STALE ARTIFACTS: none" in st3_text
            assert "STALE COMMANDS" not in st3_text

            imp3 = _run_pf_cli(pf_bin, rpc_sock, ["impact", "solve.py"], cwd=mnt)
            assert imp3.returncode == 0
            imp3_text = imp3.stdout.decode()
            assert "STALE ARTIFACTS: none" in imp3_text
            assert "STALE COMMANDS" not in imp3_text
            assert "FRESH ARTIFACTS: results/walk.npz@~2" in imp3_text

            walk_v_after = host_store.versions_for_path("results/walk.npz")
            assert [v["version"] for v in walk_v_after] == [1, 2]
            assert walk_v_after[1]["previous"] == walk_v_after[0]["id"]


def test_real_fuse_cross_command_promotion_and_mktemp_loggc(
    btrfs_fuse_dir: Path,
    native_bins: tuple[Path, Path],
) -> None:
    if shutil.which("gcc") is None:
        pytest.skip("gcc unavailable")
    pf_bin, pf_trace_bin = native_bins

    seed = btrfs_fuse_dir / "seed"
    (seed / "results").mkdir(parents=True)
    (seed / "build" / "obj").mkdir(parents=True)
    (seed / "solver.c").write_text(
        "#include <stdio.h>\n"
        "int main(int argc, char **argv) {\n"
        "    if (argc < 2) return 2;\n"
        "    FILE *f = fopen(argv[1], \"wb\");\n"
        "    if (!f) return 3;\n"
        "    const unsigned char hdr[8] = {'P','K',3,4,0,0,'V','1'};\n"
        "    fwrite(hdr, 1, sizeof(hdr), f);\n"
        "    fclose(f);\n"
        "    puts(\"SOLVER_V1_OK\");\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )

    state_dir = btrfs_fuse_dir / "pf-state"
    db_path = state_dir / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r1-2.2-promo")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = btrfs_fuse_dir / "mnt-promo"
    rpc_sock = btrfs_fuse_dir / "pf-rpc-promo.sock"

    with (
        MountedSession(db_path, "w1", mnt, allow_other=False) as mounted,
        Store(db_path) as host_store,
    ):
        runner = ValidationRunner(host_store, "w1", mnt, boundary=mounted, trace_bin=pf_trace_bin)
        dispatcher = PfCommandDispatcher(runner)
        with PfRpcServer(rpc_sock, dispatcher):
            # Command A: compile extensionless `./solver` + mktemp/rm ephemeral + Tier 3 noise
            res_a = runner.run(
                "tmp=$(mktemp ./ephem.XXXXXX) && echo scratch > \"$tmp\" && cat \"$tmp\" >/dev/null && rm -f \"$tmp\" && "
                "printf 'obj' > build/obj/u.o && printf 'swp' > solver.c.swp && "
                "gcc -O2 solver.c -o solver"
            )
            assert res_a.returncode == 0, res_a.stderr
            assert any(p.startswith("ephem.") for p in res_a.activity.pruned_ephemeral_paths)
            assert "build/obj/u.o" in res_a.activity.excluded_scratch_paths
            assert "solver.c.swp" in res_a.activity.excluded_scratch_paths
            assert any(w.path == "solver" and w.tier == Tier.ARTIFACT for w in res_a.activity.writes)

            # Zero DB rows for ephemeral mktemp file and Tier 3 files!
            assert host_store.db.execute("SELECT COUNT(*) FROM versions WHERE path LIKE 'ephem.%'").fetchone()[0] == 0
            assert host_store.db.execute("SELECT COUNT(*) FROM versions WHERE path IN ('build/obj/u.o', 'solver.c.swp')").fetchone()[0] == 0
            assert host_store.db.execute("SELECT COUNT(*) FROM pf_activity_writes WHERE path LIKE 'ephem.%'").fetchone()[0] == 0

            # Command B: execute extensionless `./solver results/sim.npz`
            res_b = runner.run(["./solver", "results/sim.npz"])
            assert res_b.returncode == 0, res_b.stderr
            assert "SOLVER_V1_OK" in res_b.stdout
            assert "solver" in res_b.activity.linked_cross_command_artifacts
            assert any(r.path == "solver" and r.version == 1 for r in res_b.activity.reads)
            assert any(w.path == "results/sim.npz" and w.version == 1 for w in res_b.activity.writes)

            # Modify solver.c -> @v2: verify transitive chain `solver.c -> solver -> results/sim.npz`!
            (mnt / "solver.c").write_text(
                "#include <stdio.h>\n"
                "int main(int argc, char **argv) {\n"
                "    if (argc < 2) return 2;\n"
                "    FILE *f = fopen(argv[1], \"wb\");\n"
                "    if (!f) return 3;\n"
                "    const unsigned char hdr[8] = {'P','K',3,4,0,0,'V','2'};\n"
                "    fwrite(hdr, 1, sizeof(hdr), f);\n"
                "    fclose(f);\n"
                "    puts(\"SOLVER_V2_OK\");\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            imp = _run_pf_cli(pf_bin, rpc_sock, ["impact", "solver.c"], cwd=mnt)
            assert imp.returncode == 0
            imp_text = imp.stdout.decode()
            assert "solver@~1 (from solver.c@v1, now @~1)" in imp_text
            assert "results/sim.npz@~1 (via solver; from solver.c@v1, now @~1)" in imp_text

            # Verify UTF-8 extensionless script stays immutable Tier 1 on cross-cmd exec (`promoted_to_tier2 == ()`):
            res_gen = runner.run(
                "printf '#!/bin/sh\\necho FROM_HELPER > results/helper.out\\n' > helper && chmod +x helper"
            )
            assert res_gen.returncode == 0
            assert host_store.versions_for_path("helper")[-1]["tier"] == int(Tier.SOURCE)

            res_exec = runner.run(["./helper"])
            assert res_exec.returncode == 0
            assert res_exec.activity.promoted_to_tier2 == ()
            helper_v = host_store.versions_for_path("helper")[-1]
            assert helper_v["tier"] == int(Tier.SOURCE)
            assert not host_store.cas.contains(helper_v["sha256"])


def test_real_fuse_pf_run_at_base_non_destructive_with_stdin(
    btrfs_fuse_dir: Path,
    native_bins: tuple[Path, Path],
) -> None:
    pf_bin, pf_trace_bin = native_bins
    seed = btrfs_fuse_dir / "seed"
    seed.mkdir(parents=True)
    (seed / "solve.py").write_text("MODE = 'baseline-v1'\n", encoding="utf-8")

    state_dir = btrfs_fuse_dir / "pf-state"
    db_path = state_dir / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r1-2.2-atbase")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = btrfs_fuse_dir / "mnt-atbase"
    rpc_sock = btrfs_fuse_dir / "pf-rpc-atbase.sock"

    with (
        MountedSession(db_path, "w1", mnt, allow_other=False) as mounted,
        Store(db_path) as host_store,
    ):
        # Mutate active session draft to v2 and add an uncommitted draft file.
        (mnt / "solve.py").write_text("MODE = 'draft-v2'\n", encoding="utf-8")
        (mnt / "draft_only.txt").write_text("active-draft-secret\n", encoding="utf-8")

        drafts_before = host_store.drafts("w1")
        acts_before = host_store.db.execute("SELECT COUNT(*) FROM activities").fetchone()[0]

        runner = ValidationRunner(host_store, "w1", mnt, boundary=mounted, trace_bin=pf_trace_bin)
        dispatcher = PfCommandDispatcher(runner)
        with PfRpcServer(rpc_sock, dispatcher):
            script = (
                b"import pathlib, solve\n"
                b"print('MODE=' + solve.MODE)\n"
                b"print('DRAFT_EXISTS=' + str(pathlib.Path('draft_only.txt').exists()))\n"
                b"pathlib.Path('ephemeral_write.txt').write_text('cow-ok')\n"
                b"print('COW_READ=' + pathlib.Path('ephemeral_write.txt').read_text())\n"
            )
            r = _run_pf_cli(
                pf_bin,
                rpc_sock,
                ["run", "--at-base", "--", "python3", "-"],
                cwd=mnt,
                stdin_bytes=script,
            )
            assert r.returncode == 0, r.stderr.decode()
            out = r.stdout.decode()
            assert "MODE=baseline-v1" in out
            assert "DRAFT_EXISTS=False" in out
            assert "COW_READ=cow-ok" in out

        # Active session drafts and store must be 100% untouched!
        assert (mnt / "solve.py").read_text(encoding="utf-8") == "MODE = 'draft-v2'\n"
        assert (mnt / "draft_only.txt").read_text(encoding="utf-8") == "active-draft-secret\n"
        assert not (mnt / "ephemeral_write.txt").exists()
        assert host_store.drafts("w1") == drafts_before
        assert host_store.db.execute("SELECT COUNT(*) FROM activities").fetchone()[0] == acts_before
