"""Real Linux libfuse3 + Btrfs + C11 `pf-trace` + C11 `pf` acceptance tests for TB4-R1-2.3.

Validates the full plugin layer end-to-end against real OS primitives (no mocks!):
1. `wal-recovery-ordering` style `pytest -v -rA` run:
   - Persists case-level `pass` / `fail` / `skip` outcomes bound to parent `act_id`.
   - Resolves `.pyc -> .py` reads even when Python imports from Tier 3 `__pycache__/*.pyc`
     while keeping `.pyc` completely excluded from `versions` and `pf_activity_reads`.
   - Editing `pkg/wal.py` triggers `version_semantics` (`modified=['recover_wal']`) and causes
     real C11 `pf impact pkg/wal.py` to pinpoint ONLY the affected `tests/test_wal.py::*` cases
     (excluding unrelated `tests/test_checksum.py::*` cases!).
   - Re-running a single fixed case (`tests/test_wal.py::test_crash_recovery`) promotes only that
     case to `FRESH TESTS [pass]` while leaving un-rerun cases in `STALE TESTS`.
2. Custom non-test script (`python3 run_sim.py`):
   - Seamless fallback to base artifact lineage (`STALE ARTIFACTS`),
     0 rows in `pf_activity_test_cases`, zero warnings/errors.
3. Multi-language `version_semantics` persistence over real FUSE mount (`.py`, `.cpp`, `.rs`, `.ts`).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from pf_core.contracts import PF_RPC_SOCK_ENV
from pf_core.mount import MountedSession
from pf_core.plugin_api import TestCaseStatus
from pf_core.store import Store
from pf_core.validation import PfCommandDispatcher, PfRpcServer, ValidationRunner
from pf_plugins import build_default_registry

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
    work = Path(tempfile.mkdtemp(prefix="pf-plugins-e2e-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run_pf_cli(pf_bin: Path, sock_path: Path, args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[bytes]:
    env = {**os.environ, PF_RPC_SOCK_ENV: str(sock_path)}
    return subprocess.run(
        [str(pf_bin), *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        timeout=30.0,
        check=False,
    )


def test_real_fuse_wal_style_pytest_impact_and_custom_script_fallback(
    btrfs_fuse_dir: Path,
    native_bins: tuple[Path, Path],
) -> None:
    pf_bin, pf_trace_bin = native_bins
    seed = btrfs_fuse_dir / "seed"
    (seed / "pkg").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)

    (seed / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (seed / "pkg" / "wal.py").write_text(
        "def recover_wal(entries):\n"
        "    # Buggy v1: drops uncommitted order on crash marker\n"
        "    return [e for e in entries if e != 'CRASH']\n"
        "\n"
        "def ordering_key(item):\n"
        "    return int(item[0])\n",
        encoding="utf-8",
    )
    (seed / "pkg" / "checksum.py").write_text(
        "def crc32_simple(data: bytes) -> int:\n"
        "    return sum(data) % 65535\n",
        encoding="utf-8",
    )
    (seed / "tests" / "test_wal.py").write_text(
        "import pytest\n"
        "from pkg.wal import ordering_key, recover_wal\n"
        "\n"
        "def test_wal_ordering():\n"
        "    assert sorted([(2, 'b'), (1, 'a')], key=ordering_key) == [(1, 'a'), (2, 'b')]\n"
        "\n"
        "def test_crash_recovery():\n"
        "    assert recover_wal(['a', 'CRASH', 'b']) == ['a']\n"
        "\n"
        "@pytest.mark.skip(reason='optional hardware barrier')\n"
        "def test_skip_feature():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    (seed / "tests" / "test_checksum.py").write_text(
        "from pkg.checksum import crc32_simple\n"
        "\n"
        "def test_crc_valid():\n"
        "    assert crc32_simple(b'abc') == sum(b'abc')\n"
        "\n"
        "def test_crc_empty():\n"
        "    assert crc32_simple(b'') == 0\n",
        encoding="utf-8",
    )
    (seed / "run_sim.py").write_text(
        "from pathlib import Path\n"
        "TAG = b'SIM-V1'\n"
        "Path('results/sim.npz').write_bytes(b'PK\\x03\\x04\\x00' + TAG * 512)\n"
        "print('sim complete')\n",
        encoding="utf-8",
    )

    state_dir = btrfs_fuse_dir / "pf-state"
    db_path = state_dir / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r1-2.3-e2e")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = btrfs_fuse_dir / "mnt-w1"
    rpc_sock = btrfs_fuse_dir / "pf-rpc.sock"
    py_exe = sys.executable

    with (
        MountedSession(db_path, "w1", mnt, allow_other=False) as mounted,
        Store(db_path, plugins=build_default_registry()) as host_store,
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
            # 1. Run wal-style pytest suite via real C11 `pf run` -> 1 pass, 1 fail, 1 skip!
            r_wal = _run_pf_cli(
                pf_bin,
                rpc_sock,
                ["run", "--", py_exe, "-m", "pytest", "-v", "-rA", "tests/test_wal.py"],
                cwd=mnt,
            )
            assert r_wal.returncode == 1, r_wal.stderr.decode()

            wal_cases = host_store.get_activity_test_cases("a1")
            assert wal_cases is not None
            assert wal_cases.framework == "pytest"
            by_nid = {c.nodeid: c for c in wal_cases.cases}
            assert by_nid["tests/test_wal.py::test_wal_ordering"].status == TestCaseStatus.PASS
            assert by_nid["tests/test_wal.py::test_crash_recovery"].status == TestCaseStatus.FAIL
            assert "AssertionError" in (by_nid["tests/test_wal.py::test_crash_recovery"].message_head or "")
            assert by_nid["tests/test_wal.py::test_skip_feature"].status == TestCaseStatus.SKIP

            # Verify Tier 3 `__pycache__/*.pyc` was never recorded in `versions` or `pf_activity_reads`.
            assert host_store.db.execute("SELECT COUNT(*) FROM versions WHERE path LIKE '%.pyc'").fetchone()[0] == 0
            assert host_store.db.execute("SELECT COUNT(*) FROM pf_activity_reads WHERE path LIKE '%.pyc'").fetchone()[0] == 0

            # 2. Run unrelated checksum pytest suite -> 2 pass (bound to a2).
            r_crc = _run_pf_cli(
                pf_bin,
                rpc_sock,
                ["run", "--", py_exe, "-m", "pytest", "-v", "-rA", "tests/test_checksum.py"],
                cwd=mnt,
            )
            assert r_crc.returncode == 0, r_crc.stderr.decode()
            crc_cases = host_store.get_activity_test_cases("a2")
            assert crc_cases is not None
            assert crc_cases.passed_count == 2

            # 3. Run custom non-test script `python3 run_sim.py` -> seamless fallback to base command lineage!
            r_sim = _run_pf_cli(pf_bin, rpc_sock, ["run", "--", py_exe, "run_sim.py"], cwd=mnt)
            assert r_sim.returncode == 0, r_sim.stderr.decode()
            assert host_store.get_activity_test_cases("a3") is None

            # 4. Fix `recover_wal` in `pkg/wal.py` on live FUSE mount!
            (mnt / "pkg" / "wal.py").write_text(
                "def recover_wal(entries):\n"
                "    # Fixed v2: truncate log at first crash marker\n"
                "    out = []\n"
                "    for e in entries:\n"
                "        if e == 'CRASH':\n"
                "            break\n"
                "        out.append(e)\n"
                "    return out\n"
                "\n"
                "def ordering_key(item):\n"
                "    return int(item[0])\n",
                encoding="utf-8",
            )

            # Verify `version_semantics` was automatically recorded by FUSE daemon!
            wal_v2_id = int(host_store.versions_for_path("pkg/wal.py")[-1]["id"])
            wal_sem = host_store.get_version_semantics([wal_v2_id])[wal_v2_id]
            assert wal_sem.language == "python"
            assert wal_sem.modified == ("recover_wal",)
            assert wal_sem.added == ()
            assert wal_sem.removed == ()

            # 5. `pf impact pkg/wal.py` pinpoints ONLY the 3 `test_wal.py` cases (not `test_checksum.py`)!
            imp_wal = _run_pf_cli(pf_bin, rpc_sock, ["impact", "pkg/wal.py"], cwd=mnt)
            assert imp_wal.returncode == 0
            imp_wal_text = imp_wal.stdout.decode()
            assert "STALE TESTS (3):" in imp_wal_text
            assert "tests/test_wal.py::test_wal_ordering [pass, a1]" in imp_wal_text
            assert "tests/test_wal.py::test_crash_recovery [fail, a1]" in imp_wal_text
            assert "tests/test_wal.py::test_skip_feature [skip, a1]" in imp_wal_text
            assert "test_crc_valid" not in imp_wal_text

            imp_wal_json = json.loads(
                _run_pf_cli(pf_bin, rpc_sock, ["impact", "--json", "pkg/wal.py"], cwd=mnt).stdout.decode()
            )
            assert imp_wal_json["stale_test_count"] == 3
            assert {t["nodeid"] for t in imp_wal_json["stale_tests"]} == {
                "tests/test_wal.py::test_wal_ordering",
                "tests/test_wal.py::test_crash_recovery",
                "tests/test_wal.py::test_skip_feature",
            }

            # 6. Re-run ONLY `test_crash_recovery` -> moves to FRESH TESTS [pass], while other 2 stay STALE!
            r_fix = _run_pf_cli(
                pf_bin,
                rpc_sock,
                ["run", "--", py_exe, "-m", "pytest", "-v", "-rA", "tests/test_wal.py::test_crash_recovery"],
                cwd=mnt,
            )
            assert r_fix.returncode == 0, r_fix.stderr.decode()

            imp_after_fix = json.loads(
                _run_pf_cli(pf_bin, rpc_sock, ["impact", "--json", "pkg/wal.py"], cwd=mnt).stdout.decode()
            )
            assert {t["nodeid"] for t in imp_after_fix["fresh_tests"]} == {"tests/test_wal.py::test_crash_recovery"}
            assert imp_after_fix["fresh_tests"][0]["status"] == "pass"
            assert {t["nodeid"] for t in imp_after_fix["stale_tests"]} == {
                "tests/test_wal.py::test_wal_ordering",
                "tests/test_wal.py::test_skip_feature",
            }

            # 7. Edit custom script `run_sim.py` -> seamless fallback to command-level lineage with 0 stale tests!
            (mnt / "run_sim.py").write_text(
                "from pathlib import Path\n"
                "TAG = b'SIM-V2'\n"
                "Path('results/sim.npz').write_bytes(b'PK\\x03\\x04\\x00' + TAG * 512)\n"
                "print('sim v2 complete')\n",
                encoding="utf-8",
            )
            imp_sim_res = _run_pf_cli(pf_bin, rpc_sock, ["impact", "run_sim.py"], cwd=mnt)
            assert imp_sim_res.returncode == 0
            imp_sim_text = imp_sim_res.stdout.decode()
            assert "STALE ARTIFACTS: results/sim.npz@~1 (from run_sim.py@v1, now @~1)" in imp_sim_text
            assert "STALE COMMANDS" not in imp_sim_text
            assert "STALE TESTS" not in imp_sim_text

            # 8. Multi-language `version_semantics` over real FUSE mount (`.cpp`, `.rs`, `.ts`).
            (mnt / "fast.cpp").write_text("int add(int a, int b) { return a + b; }\n", encoding="utf-8")
            (mnt / "lib.rs").write_text("pub fn scale(x: f64) -> f64 { x * 2.0 }\n", encoding="utf-8")
            (mnt / "ui.ts").write_text("export function render(id: string): string { return id; }\n", encoding="utf-8")

            cpp_vid = int(host_store.versions_for_path("fast.cpp")[-1]["id"])
            rs_vid = int(host_store.versions_for_path("lib.rs")[-1]["id"])
            ts_vid = int(host_store.versions_for_path("ui.ts")[-1]["id"])
            sems = host_store.get_version_semantics([cpp_vid, rs_vid, ts_vid])
            assert sems[cpp_vid].language == "cpp" and sems[cpp_vid].added == ("add",)
            assert sems[rs_vid].language == "rust" and sems[rs_vid].added == ("scale",)
            assert sems[ts_vid].language == "typescript" and sems[ts_vid].added == ("render",)


def test_pyc_cython_read_resolution_testfile_precision_and_empty_registry_fallback(tmp_path: Path) -> None:
    """Verify `.pyc`/`.so` read resolution, single-test-file precision filtering, and empty-registry fallback."""
    import stat

    from pf_core.activity import ActivityRecorder
    from pf_core.observer import CommandObservation
    from pf_core.plugin_api import PluginRegistry
    from pf_core.staleness import StalenessEngine
    from pf_core.view import View

    seed = tmp_path / "seed"
    (seed / "pkg").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "pkg" / "wal.py").write_text("def step(): return 1\n", encoding="utf-8")
    (seed / "pkg" / "_fast.pyx").write_text("cpdef int accel(int x):\n    return x + 1\n", encoding="utf-8")
    (seed / "tests" / "test_wal.py").write_text("def test_a(): pass\n", encoding="utf-8")
    (seed / "tests" / "test_other.py").write_text("def test_b(): pass\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="res-test", plugins=build_default_registry()) as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        # Simulate a pytest run where pf-trace ONLY observed `.pyc` and Cython `.so` (NOT `.py` / `.pyx`)!
        scope = recorder.begin_activity("pytest -v tests/test_wal.py tests/test_other.py", ".")
        obs = CommandObservation(
            read_paths=(
                "pkg/__pycache__/wal.cpython-313.pyc",
                "build/cp313/pkg/_fast.cpython-313-x86_64-linux-gnu.so",
                "tests/test_wal.py",
                "tests/test_other.py",
            ),
            exit_code=0,
            duration_ms=25,
        )
        rec = recorder.finish_activity(
            scope,
            observation=obs,
            stdout=(
                "tests/test_wal.py::test_a PASSED [ 50%]\n"
                "tests/test_other.py::test_b PASSED [100%]\n"
            ),
        )
        assert set(rec.resolved_read_paths) == {"pkg/wal.py", "pkg/_fast.pyx"}
        assert "pkg/wal.py" in {r.path for r in rec.reads}
        assert "pkg/_fast.pyx" in {r.path for r in rec.reads}
        assert "pkg/__pycache__/wal.cpython-313.pyc" in rec.excluded_scratch_paths

        # Edit ONLY `tests/test_wal.py` -> precision filter pinpoints ONLY `tests/test_wal.py::test_a`!
        fh = view.open("tests/test_wal.py", os.O_WRONLY | os.O_TRUNC, pid=100)
        view.write(fh, b"def test_a(): assert True\n", 0, pid=100)
        view.flush(fh, pid=100)
        view.release(fh, pid=100)

        imp_test = engine.impact(["tests/test_wal.py"])
        assert [t.nodeid for t in imp_test.stale_tests] == ["tests/test_wal.py::test_a"]

        # Edit `pkg/_fast.pyx` (shared Cython source resolved from `.so`!) -> marks BOTH cases stale!
        fh2 = view.open("pkg/_fast.pyx", os.O_WRONLY | os.O_TRUNC, pid=100)
        view.write(fh2, b"cpdef int accel(int x):\n    return x + 2\n", 0, pid=100)
        view.flush(fh2, pid=100)
        view.release(fh2, pid=100)

        imp_pyx = engine.impact(["pkg/_fast.pyx"])
        assert {t.nodeid for t in imp_pyx.stale_tests} == {"tests/test_wal.py::test_a", "tests/test_other.py::test_b"}

        # Empty PluginRegistry: pytest command seamlessly falls back to pure command-level lineage!
        empty_recorder = ActivityRecorder(store, "w1", boundary=view, plugins=PluginRegistry())
        s2 = empty_recorder.begin_activity("pytest -v tests/test_other.py", ".")
        fh3 = view.create("marker.txt", stat.S_IFREG | 0o644, pid=100)
        view.write(fh3, b"ok", 0, pid=100)
        view.flush(fh3, pid=100)
        view.release(fh3, pid=100)
        rec2 = empty_recorder.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("tests/test_other.py",), exit_code=0),
            stdout="tests/test_other.py::test_b PASSED [100%]\n",
        )
        assert rec2.test_result is None
        assert store.get_activity_test_cases(rec2.act_id) is None

