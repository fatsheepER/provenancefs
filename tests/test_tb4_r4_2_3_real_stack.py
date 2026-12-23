"""Real Linux libfuse3 + C11 `pf-trace` + C11 `pf` CLI tests for TB4-R4-2.3.

Verifies non-test artifact lineage, byte-identical multi-source producer ambiguity,
pipe chains, external `/tmp` temp copies, same-command write-then-read, real `mv`
rename carry-forward, and deleted intermediate downstream `impact` over a real FUSE
mount and real `ptrace` syscall capture.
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

from pf_core.contracts import PF_RPC_SOCK_ENV
from pf_core.mount import MountedSession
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
    work = Path(tempfile.mkdtemp(prefix="pf-r4-23-", dir=base))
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


def test_real_fuse_pf_trace_ambiguity_pipe_tmpcopy_rename_and_delete(
    fuse_work_dir: Path,
    short_sock_dir: Path,
    native_bins: tuple[Path, Path],
) -> None:
    """End-to-end real FUSE + real `pf-trace` + real C11 `pf` CLI acceptance for TB4-R4-2.3."""
    pf_bin, pf_trace_bin = native_bins
    seed = fuse_work_dir / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "out").mkdir(parents=True)
    (seed / "src" / "a.txt").write_text("alpha-payload\n", encoding="utf-8")
    (seed / "src" / "b.txt").write_text("beta-payload\n", encoding="utf-8")
    (seed / "src" / "unrelated.txt").write_text("noise\n", encoding="utf-8")

    db_path = fuse_work_dir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r4-2.3-real")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = fuse_work_dir / "mnt-w1"
    rpc_sock = short_sock_dir / "pf-23.sock"
    tmp_stage = fuse_work_dir / "external_stage.tmp"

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
            # 1. Two distinct sources producing byte-identical out/same.elf
            r1 = _run_pf(
                pf_bin,
                rpc_sock,
                [
                    "run",
                    "--",
                    "python3",
                    "-c",
                    "open('src/a.txt').read(); open('out/same.elf', 'wb').write(b'\\x7fELF-SAME')",
                ],
                cwd=mnt,
            )
            assert r1.returncode == 0, r1.stderr.decode("utf-8", "replace")

            r2 = _run_pf(
                pf_bin,
                rpc_sock,
                [
                    "run",
                    "--",
                    "python3",
                    "-c",
                    "open('src/b.txt').read(); open('out/same.elf', 'wb').write(b'\\x7fELF-SAME')",
                ],
                cwd=mnt,
            )
            assert r2.returncode == 0, r2.stderr.decode("utf-8", "replace")

            # 2a. Real 3-stage single-writer pipe chain isolated from earlier unrelated read
            r_pipe = _run_pf(
                pf_bin,
                rpc_sock,
                [
                    "run",
                    "--",
                    "sh",
                    "-c",
                    "cat src/unrelated.txt >/dev/null && cat src/a.txt | tr a-z A-Z | cat > out/piped.elf",
                ],
                cwd=mnt,
            )
            assert r_pipe.returncode == 0, r_pipe.stderr.decode("utf-8", "replace")

            # 2b. Multi-writer pipe -> explicitly marked partial in unknown_coverage (never masquerades clean)
            r_mpipe = _run_pf(
                pf_bin,
                rpc_sock,
                [
                    "run",
                    "--",
                    "sh",
                    "-c",
                    "(cat src/a.txt; cat src/b.txt) | cat > out/multi_pipe.elf",
                ],
                cwd=mnt,
            )
            assert r_mpipe.returncode == 0, r_mpipe.stderr.decode("utf-8", "replace")

            # 3. External /tmp temp copy -> out/from_tmp.elf, then real `mv` -> out/renamed.elf
            r_tmp = _run_pf(
                pf_bin,
                rpc_sock,
                [
                    "run",
                    "--",
                    "sh",
                    "-c",
                    f"cp src/a.txt {tmp_stage} && (printf '\\177ELF-'; cat {tmp_stage}) > out/from_tmp.elf && rm -f {tmp_stage}",
                ],
                cwd=mnt,
            )
            assert r_tmp.returncode == 0, r_tmp.stderr.decode("utf-8", "replace")

            r_mv = _run_pf(
                pf_bin,
                rpc_sock,
                ["run", "--", "mv", "out/from_tmp.elf", "out/renamed.elf"],
                cwd=mnt,
            )
            assert r_mv.returncode == 0, r_mv.stderr.decode("utf-8", "replace")

            # 4. Same-command write-then-read: src/a.txt -> out/mid.a -> out/chained.elf
            r_wtr = _run_pf(
                pf_bin,
                rpc_sock,
                [
                    "run",
                    "--",
                    "sh",
                    "-c",
                    "(printf '!<arch>\\n'; cat src/a.txt) > out/mid.a && (printf '\\177ELF-'; cat out/mid.a) > out/chained.elf",
                ],
                cwd=mnt,
            )
            assert r_wtr.returncode == 0, r_wtr.stderr.decode("utf-8", "replace")

            # All freshly built; mutating unrelated.txt must NOT trigger any staleness.
            (mnt / "src" / "unrelated.txt").write_text("noise-v2\n", encoding="utf-8")
            st0 = json.loads(_run_pf(pf_bin, rpc_sock, ["status", "--json"], cwd=mnt).stdout.decode("utf-8"))
            assert st0["stale_artifact_count"] == 0
            assert st0["ambiguous_artifact_count"] == 1
            assert st0["ambiguous_artifacts"][0]["artifact_path"] == "out/same.elf"
            art_gaps = [u for u in st0.get("unknown_coverage", []) if u["target_kind"] == "artifact"]
            assert [u["target_id"] for u in art_gaps] == ["out/multi_pipe.elf"]
            assert art_gaps[0]["input_completeness"] == "partial"

            # 5. Delete intermediate out/mid.a and edit src/a.txt
            r_rm = _run_pf(pf_bin, rpc_sock, ["run", "--", "rm", "out/mid.a"], cwd=mnt)
            assert r_rm.returncode == 0
            (mnt / "src" / "a.txt").write_text("alpha-payload-v2\n", encoding="utf-8")

            # Verify `pf impact src/a.txt --json`:
            # - out/same.elf in ambiguous_artifacts (NOT hidden by a2!)
            # - out/piped.elf, out/renamed.elf, out/chained.elf in stale_artifacts
            # - deleted out/mid.a and retired out/from_tmp.elf NOT in stale_artifacts!
            imp = json.loads(
                _run_pf(pf_bin, rpc_sock, ["impact", "src/a.txt", "--json"], cwd=mnt).stdout.decode("utf-8")
            )
            stale_paths = {a["artifact_path"] for a in imp["stale_artifacts"]}
            ambig_paths = {a["artifact_path"] for a in imp.get("ambiguous_artifacts", [])}
            assert "out/same.elf" in ambig_paths
            assert {"out/piped.elf", "out/renamed.elf", "out/chained.elf"}.issubset(stale_paths)
            assert "out/mid.a" not in stale_paths
            assert "out/from_tmp.elf" not in stale_paths

            # Verify `pf show out/same.elf` exposes both producer candidates
            show_out = _run_pf(pf_bin, rpc_sock, ["show", "out/same.elf"], cwd=mnt).stdout.decode("utf-8")
            assert "PRODUCER CANDIDATES (ambiguous, 2):" in show_out
            show_json = json.loads(
                _run_pf(pf_bin, rpc_sock, ["show", "out/same.elf", "--json"], cwd=mnt).stdout.decode("utf-8")
            )
            assert show_json["producer_ambiguous"] is True
            assert len(show_json["producer_candidates"]) == 2
