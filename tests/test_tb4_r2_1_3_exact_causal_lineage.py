"""TB4-R2-1.3 regression tests: C11 pf-trace (proc_exit/tgid), execve-barrier exact causal graph,
`pf_artifact_inputs` persistence/staleness consumption, legacy DB compatibility, and the full
6-category real POSIX regression matrix (`pf-trace` + `libfuse3` + real no-Python BusyBox container).
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    CONTAINER_TRACE_BIN,
    PF_TRACE_DIR,
    STORE_REQUIRED_TABLES,
    TraceEventKind,
)
from pf_core.mount import MountedSession
from pf_core.observer import TimeoutBudget, run_observed_command
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
PF_TRACE_BIN = NATIVE_DIR / "build" / "pf-trace"
BUSYBOX_DOCKER_IMAGE = "swe-milestone-preflight/busybox:1.37.0"
HISTORICAL_RUNS_ROOT = Path("/home/feiyang/codes/provenancefs/runs")


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


def _has_gcc() -> bool:
    return shutil.which("gcc") is not None


def _docker_image_available(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    res = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        check=False,
    )
    return res.returncode == 0


@pytest.fixture(scope="module")
def built_pf_trace() -> Path:
    res = subprocess.run(
        ["make", "-C", str(NATIVE_DIR), "all"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"make failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert PF_TRACE_BIN.is_file()
    return PF_TRACE_BIN


@pytest.fixture
def fuse_workdir() -> Iterator[Path]:
    if not _has_fuse3():
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pf-r2-13-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _artifact_inputs_in_db(store: Store, act_id: str, artifact_path: str) -> set[str]:
    assert (
        store.db.execute(
            "SELECT COUNT(*) FROM pf_artifact_inputs WHERE act_id = ?",
            (act_id,),
        ).fetchone()[0]
        == 0
    )
    rows = store.db.execute(
        """
        SELECT g.input_path
        FROM pf_activity_writes w
        JOIN pf_artifact_input_groups g
          ON g.act_id = w.act_id AND g.input_group = w.input_group
        WHERE w.act_id = ? AND w.path = ? AND w.input_group IS NOT NULL
          AND g.input_path != w.path
        """,
        (act_id, artifact_path),
    ).fetchall()
    return {str(r["input_path"]) for r in rows}


# ---------------------------------------------------------------------------
# C11 pf-trace static build & proc_exit / tgid protocol verification
# ---------------------------------------------------------------------------


def test_pf_trace_emits_proc_exit_and_exact_tgid_for_threads_vs_fork(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    """Verify `pf-trace` emits `proc_exit` and exact `tgid` distinguishing CLONE_THREAD vs fork."""
    work = tmp_path / "work"
    work.mkdir()
    (work / "thread_in.txt").write_text("T", encoding="utf-8")
    (work / "fork_in.txt").write_text("F", encoding="utf-8")
    (work / "exec_in.txt").write_text("E", encoding="utf-8")
    (work / "probe.py").write_text(
        "import os, subprocess, threading\n"
        "def _t():\n"
        "    open('thread_in.txt').read()\n"
        "th = threading.Thread(target=_t)\n"
        "th.start(); th.join()\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    open('fork_in.txt').read()\n"
        "    os._exit(0)\n"
        "os.waitpid(pid, 0)\n"
        "subprocess.run(['/bin/cat', 'exec_in.txt'], stdout=subprocess.DEVNULL, check=True)\n",
        encoding="utf-8",
    )

    traced = run_observed_command(
        ["python3", "probe.py"],
        host_trace_path=tmp_path / "probe.jsonl",
        trace_bin=built_pf_trace,
        cwd=work,
        workspace_root=work,
    )
    assert traced.returncode == 0
    assert traced.observation.malformed_lines == 0

    root_pid = traced.observation.root_pid
    assert root_pid is not None

    thread_opens = [ev for ev in traced.events if ev.kind == TraceEventKind.OPEN and ev.path and ev.path.endswith("/thread_in.txt")]
    fork_opens = [ev for ev in traced.events if ev.kind == TraceEventKind.OPEN and ev.path and ev.path.endswith("/fork_in.txt")]
    exec_opens = [ev for ev in traced.events if ev.kind == TraceEventKind.OPEN and ev.path and ev.path.endswith("/exec_in.txt")]
    assert thread_opens and fork_opens and exec_opens

    # CLONE_THREAD worker has distinct tid != root_pid, but identical tgid == root_pid.
    th_ev = thread_opens[0]
    assert th_ev.pid != root_pid
    assert th_ev.tgid == root_pid

    # Forked non-exec child has tgid == child pid != root_pid.
    fk_ev = fork_opens[0]
    assert fk_ev.pid != root_pid
    assert fk_ev.tgid == fk_ev.pid

    # Subprocess exec'd child has tgid == child pid != root_pid and spawn_ns on its exec frame.
    ex_ev = exec_opens[0]
    assert ex_ev.pid != root_pid
    assert ex_ev.tgid == ex_ev.pid
    exec_frames = [ev for ev in traced.events if ev.kind == TraceEventKind.EXEC and ev.pid == ex_ev.pid]
    assert exec_frames
    assert isinstance(exec_frames[0].extra.get("spawn_ns"), int)
    assert exec_frames[0].extra["spawn_ns"] > 0

    # proc_exit emitted for thread, forked child, exec'd child, and root process.
    proc_exits = {ev.pid: ev for ev in traced.events if ev.kind == TraceEventKind.PROC_EXIT}
    assert th_ev.pid in proc_exits and proc_exits[th_ev.pid].tgid == root_pid
    assert fk_ev.pid in proc_exits and proc_exits[fk_ev.pid].tgid == fk_ev.pid
    assert ex_ev.pid in proc_exits and proc_exits[ex_ev.pid].tgid == ex_ev.pid
    assert root_pid in proc_exits and proc_exits[root_pid].tgid == root_pid


# ---------------------------------------------------------------------------
# Category (1): Build + smoke-test compound command (`&&` / `;`, 4.4-PF-001 a61)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_gcc(), reason="gcc unavailable")
def test_posix_cat1_compound_build_and_smoke_zero_fp(
    fuse_workdir: Path,
    built_pf_trace: Path,
) -> None:
    """Category (1): `python3 -m pkg._iso_build && python3 pkg/bench.py` over real libfuse3 + pf-trace.

    Reproduces 4.4-PF-001 a61:
    - `pkg/_iso_build.py` imports `pkg/__init__.py` & `pkg/pure_py.py`, then spawns `gcc` to build `pkg/ext.so`.
    - Sequential `&& python3 pkg/bench.py` runs smoke/benchmark tests reading `pkg/bench.py` and `pkg/ext.so`.
    - Result: `pkg/ext.so` MUST depend ONLY on `pkg/ext.c` (100% recall, 0% FP from any `.py` file).
    """
    seed = fuse_workdir / "seed"
    (seed / "pkg").mkdir(parents=True)
    (seed / "pkg" / "__init__.py").write_text("PKG_VER = 1\n", encoding="utf-8")
    (seed / "pkg" / "pure_py.py").write_text("def pure(x): return x + 1\n", encoding="utf-8")
    (seed / "pkg" / "ext.c").write_text("int fast_add(int a, int b) { return a + b; }\n", encoding="utf-8")
    (seed / "pkg" / "_iso_build.py").write_text(
        "import subprocess\n"
        "import pkg.pure_py\n"
        "assert pkg.pure_py.pure(1) == 2\n"
        "subprocess.run(['gcc', '-shared', '-fPIC', 'pkg/ext.c', '-o', 'pkg/ext.so'], check=True)\n",
        encoding="utf-8",
    )
    (seed / "pkg" / "bench.py").write_text(
        "import ctypes\n"
        "lib = ctypes.CDLL('./pkg/ext.so')\n"
        "assert lib.fast_add(2, 3) == 5\n"
        "print('BENCH_OK')\n",
        encoding="utf-8",
    )

    db_path = fuse_workdir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r2-1.3-cat1")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = fuse_workdir / "mnt"
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted, Store(db_path) as host_store:
        runner = ValidationRunner(host_store, "w1", mnt, boundary=mounted, trace_bin=built_pf_trace)
        res = runner.run(
            ["/bin/sh", "-c", "python3 -m pkg._iso_build && python3 pkg/bench.py"],
            cmd_label="python3 -m pkg._iso_build && python3 pkg/bench.py",
        )
        assert res.returncode == 0, res.stderr
        assert "BENCH_OK" in res.stdout

        exact_inputs = _artifact_inputs_in_db(host_store, res.activity.act_id, "pkg/ext.so")
        assert exact_inputs == {"pkg/ext.c"}

        # Mutate ALL unrelated pure-Python files -> 0% FP!
        for py_rel in ("pkg/__init__.py", "pkg/pure_py.py", "pkg/_iso_build.py", "pkg/bench.py"):
            (mnt / py_rel).write_text((mnt / py_rel).read_text(encoding="utf-8") + "# edit\n", encoding="utf-8")
        st_fp = StalenessEngine(host_store, "w1").analyze()
        assert st_fp.stale_artifacts == ()

        # Mutate actual C source -> 100% recall!
        (mnt / "pkg" / "ext.c").write_text("int fast_add(int a, int b) { return a + b + 1; }\n", encoding="utf-8")
        st_tp = StalenessEngine(host_store, "w1").analyze()
        assert [a.artifact_path for a in st_tp.stale_artifacts] == ["pkg/ext.so"]
        assert {d.input_path for d in st_tp.stale_artifacts[0].direct_drifts} == {"pkg/ext.c"}


# ---------------------------------------------------------------------------
# Category (2): Sequential shell script (`sh build_so.sh`, 4.4-PF-002 a654)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_gcc(), reason="gcc unavailable")
def test_posix_cat2_sequential_shell_script_zero_fp(
    fuse_workdir: Path,
    built_pf_trace: Path,
) -> None:
    """Category (2): `sh build_so.sh` (compile then smoke test) over real libfuse3 + pf-trace.

    Reproduces 4.4-PF-002 a654: sequential `gcc` followed by `python3 smoke.py` inside a shell
    script MUST strictly isolate `smoke.py` from `build/libkern.so`.
    """
    seed = fuse_workdir / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "build").mkdir(parents=True)
    (seed / "src" / "kern.c").write_text("int mul(int a, int b) { return a * b; }\n", encoding="utf-8")
    (seed / "smoke.py").write_text(
        "import ctypes\n"
        "lib = ctypes.CDLL('./build/libkern.so')\n"
        "assert lib.mul(3, 4) == 12\n"
        "print('SMOKE_OK')\n",
        encoding="utf-8",
    )
    (seed / "build_so.sh").write_text(
        "#!/bin/sh\n"
        "set -e\n"
        "gcc -shared -fPIC src/kern.c -o build/libkern.so\n"
        "python3 smoke.py\n",
        encoding="utf-8",
    )

    db_path = fuse_workdir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r2-1.3-cat2")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = fuse_workdir / "mnt"
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted, Store(db_path) as host_store:
        runner = ValidationRunner(host_store, "w1", mnt, boundary=mounted, trace_bin=built_pf_trace)
        res = runner.run(["/bin/sh", "build_so.sh"], cmd_label="sh build_so.sh")
        assert res.returncode == 0, res.stderr
        assert "SMOKE_OK" in res.stdout

        exact_inputs = _artifact_inputs_in_db(host_store, res.activity.act_id, "build/libkern.so")
        assert exact_inputs == {"src/kern.c"}
        assert "smoke.py" not in exact_inputs

        # Edit smoke.py -> 0% FP!
        (mnt / "smoke.py").write_text((mnt / "smoke.py").read_text(encoding="utf-8") + "# smoke edit\n", encoding="utf-8")
        assert StalenessEngine(host_store, "w1").analyze().stale_artifacts == ()

        # Edit src/kern.c -> 100% recall!
        (mnt / "src" / "kern.c").write_text("int mul(int a, int b) { return a * b + 1; }\n", encoding="utf-8")
        st = StalenessEngine(host_store, "w1").analyze()
        assert [a.artifact_path for a in st.stale_artifacts] == ["build/libkern.so"]
        assert {d.input_path for d in st.stale_artifacts[0].direct_drifts} == {"src/kern.c"}


# ---------------------------------------------------------------------------
# Category (3): Shell pipeline & redirection (host FUSE + real no-Python BusyBox container!)
# ---------------------------------------------------------------------------


def test_posix_cat3_pipeline_and_redirection_real_fuse(
    fuse_workdir: Path,
    built_pf_trace: Path,
) -> None:
    """Category (3a/3b): `cat in | python3 tr.py > out` and `python3 tr.py < in > out` over real libfuse3."""
    seed = fuse_workdir / "seed"
    (seed / "out").mkdir(parents=True)
    (seed / "pf.toml").write_text('[derived]\ninclude = ["*.bin"]\n', encoding="utf-8")
    (seed / "in_pipe.txt").write_text("hello pipe\n", encoding="utf-8")
    (seed / "in_redir.txt").write_text("hello redir\n", encoding="utf-8")
    (seed / "unrelated.txt").write_text("ignore me\n", encoding="utf-8")
    (seed / "tr.py").write_text(
        "import sys\n"
        "data = sys.stdin.buffer.read().upper()\n"
        "sys.stdout.buffer.write(b'\\x00BIN:' + data)\n",
        encoding="utf-8",
    )

    db_path = fuse_workdir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r2-1.3-cat3")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = fuse_workdir / "mnt"
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted, Store(db_path) as host_store:
        runner = ValidationRunner(host_store, "w1", mnt, boundary=mounted, trace_bin=built_pf_trace)

        # Single compound command executing BOTH pipeline AND `< in > out` redirection sequentially!
        cmd = (
            "cat in_pipe.txt | python3 tr.py > out/pipe.bin && "
            "python3 tr.py < in_redir.txt > out/redir.bin && "
            "cat unrelated.txt > /dev/null"
        )
        res = runner.run(["/bin/sh", "-c", cmd], cmd_label=cmd)
        assert res.returncode == 0, res.stderr

        pipe_inputs = _artifact_inputs_in_db(host_store, res.activity.act_id, "out/pipe.bin")
        redir_inputs = _artifact_inputs_in_db(host_store, res.activity.act_id, "out/redir.bin")
        assert pipe_inputs == {"in_pipe.txt", "tr.py"}
        assert redir_inputs == {"in_redir.txt", "tr.py"}

        # Edit unrelated.txt -> 0% FP!
        (mnt / "unrelated.txt").write_text("changed\n", encoding="utf-8")
        assert StalenessEngine(host_store, "w1").analyze().stale_artifacts == ()

        # Edit in_pipe.txt -> ONLY out/pipe.bin becomes stale!
        (mnt / "in_pipe.txt").write_text("hello pipe v2\n", encoding="utf-8")
        st_pipe = StalenessEngine(host_store, "w1").analyze()
        assert [a.artifact_path for a in st_pipe.stale_artifacts] == ["out/pipe.bin"]

        # Edit in_redir.txt -> BOTH out/pipe.bin and out/redir.bin stale, each with exact root drift!
        (mnt / "in_redir.txt").write_text("hello redir v2\n", encoding="utf-8")
        st_both = StalenessEngine(host_store, "w1").analyze()
        by_art = {a.artifact_path: {d.input_path for d in a.direct_drifts} for a in st_both.stale_artifacts}
        assert by_art == {"out/pipe.bin": {"in_pipe.txt"}, "out/redir.bin": {"in_redir.txt"}}


@pytest.mark.skipif(not _docker_image_available(BUSYBOX_DOCKER_IMAGE), reason="BusyBox Docker image unavailable")
def test_posix_cat3_no_python_busybox_docker_container_e2e(
    fuse_workdir: Path,
    built_pf_trace: Path,
) -> None:
    """Category (3) + (2) inside a REAL no-Python BusyBox Docker container (`pf-trace` + `ActivityRecorder`).

    Verifies:
    - Container genuinely has ZERO `python3` / `python` runtime.
    - Static C11 `pf-trace` runs natively inside BusyBox `/bin/sh` (`ash`).
    - Handles BusyBox `ash` parent-side `< in > out` redirections, concurrent `cat | sed > out`
      pipelines, and sequential shell scripts with 100% recall and 0% false positives.
    """
    seed = fuse_workdir / "seed"
    seed.mkdir(parents=True)
    (seed / "pf.toml").write_text('[derived]\ninclude = ["*.bin"]\n', encoding="utf-8")
    (seed / "in_pipe.txt").write_text("alpha\n", encoding="utf-8")
    (seed / "in_r1.txt").write_text("beta\n", encoding="utf-8")
    (seed / "in_r2.txt").write_text("gamma\n", encoding="utf-8")
    (seed / "smoke.txt").write_text("smoke\n", encoding="utf-8")
    (seed / "pipeline.sh").write_text(
        "#!/bin/sh\n"
        "set -e\n"
        "cat in_pipe.txt | sed 's/a/A/g' > out_pipe.bin\n"
        "tr a-z A-Z < in_r1.txt > out_r1.bin\n"
        "tr a-z A-Z < in_r2.txt > out_r2.bin\n"
        "cat smoke.txt > /dev/null\n",
        encoding="utf-8",
    )

    trace_dir = fuse_workdir / "pf-trace"
    trace_dir.mkdir()
    work_dir = fuse_workdir / "work"
    shutil.copytree(seed, work_dir)

    user_spec = f"{os.getuid()}:{os.getgid()}"
    docker_prefix = [
        "docker",
        "run",
        "--rm",
        "--user",
        user_spec,
        "-v",
        f"{built_pf_trace}:{CONTAINER_TRACE_BIN}:ro",
        "-v",
        f"{trace_dir}:{PF_TRACE_DIR}",
        "-v",
        f"{work_dir}:/work",
        "-w",
        "/work",
        BUSYBOX_DOCKER_IMAGE,
    ]

    # Confirm zero Python runtime inside container!
    no_py = subprocess.run([*docker_prefix, "/bin/sh", "-c", "command -v python3 || command -v python"], capture_output=True, check=False)
    assert no_py.returncode != 0

    traced = run_observed_command(
        ["/bin/sh", "pipeline.sh"],
        host_trace_path=trace_dir / "busybox_matrix.jsonl",
        container_trace_path=f"{PF_TRACE_DIR}/busybox_matrix.jsonl",
        trace_bin=CONTAINER_TRACE_BIN,
        exec_prefix=docker_prefix,
        attempt_id="att_bb_matrix",
        budget=TimeoutBudget(command_timeout_sec=20.0),
        workspace_root="/work",
    )
    assert traced.returncode == 0, traced.stderr.decode(errors="replace")
    assert traced.observation.malformed_lines == 0
    assert any(ev.kind == TraceEventKind.PROC_EXIT for ev in traced.events)

    causal = traced.observation.artifact_causal_inputs_map
    assert causal["out_pipe.bin"] == ("in_pipe.txt",)
    assert causal["out_r1.bin"] == ("in_r1.txt",)
    assert causal["out_r2.bin"] == ("in_r2.txt",)
    assert all("smoke.txt" not in vals for vals in causal.values())

    # Feed real BusyBox trace into Store + ActivityRecorder + StalenessEngine and verify end-to-end!
    db_path = fuse_workdir / "pf-state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="tb4-r2-1.3-busybox") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        scope = recorder.begin_activity("sh pipeline.sh", ".")
        for name in ("out_pipe.bin", "out_r1.bin", "out_r2.bin"):
            fh = view.create(name, 0o100644, os.getpid())
            view.write(fh, (work_dir / name).read_bytes(), 0, os.getpid())
            view.flush(fh, os.getpid())
            view.release(fh, os.getpid())
        rec = recorder.finish_activity(
            scope,
            observation=traced.observation,
            events=traced.events,
            workspace_root="/work",
        )
        assert _artifact_inputs_in_db(store, rec.act_id, "out_pipe.bin") == {"in_pipe.txt"}
        assert _artifact_inputs_in_db(store, rec.act_id, "out_r1.bin") == {"in_r1.txt"}
        assert _artifact_inputs_in_db(store, rec.act_id, "out_r2.bin") == {"in_r2.txt"}

        # Edit smoke.txt -> 0% FP!
        fh = view.open("smoke.txt", os.O_WRONLY | os.O_TRUNC, os.getpid())
        view.write(fh, b"smoke-v2\n", 0, os.getpid())
        view.flush(fh, os.getpid())
        view.release(fh, os.getpid())
        assert StalenessEngine(store, "w1").analyze().stale_artifacts == ()

        # Edit in_r1.txt -> ONLY out_r1.bin becomes stale!
        fh = view.open("in_r1.txt", os.O_WRONLY | os.O_TRUNC, os.getpid())
        view.write(fh, b"beta-v2\n", 0, os.getpid())
        view.flush(fh, os.getpid())
        view.release(fh, os.getpid())
        st = StalenessEngine(store, "w1").analyze()
        assert [a.artifact_path for a in st.stale_artifacts] == ["out_r1.bin"]


# ---------------------------------------------------------------------------
# Category (4): Multi-threading (`CLONE_THREAD`) & no-exec `os.fork()`
# ---------------------------------------------------------------------------


def test_posix_cat4_multithreading_and_no_exec_fork_full_recall(
    fuse_workdir: Path,
    built_pf_trace: Path,
) -> None:
    """Category (4): `ThreadPoolExecutor` (`CLONE_THREAD`) and no-exec `os.fork()` (child-writes & parent-writes)."""
    seed = fuse_workdir / "seed"
    (seed / "out").mkdir(parents=True)
    (seed / "pf.toml").write_text('[derived]\ninclude = ["*.bin"]\n', encoding="utf-8")
    (seed / "in_thread_a.txt").write_text("TA", encoding="utf-8")
    (seed / "in_thread_b.txt").write_text("TB", encoding="utf-8")
    (seed / "in_fork_parent.txt").write_text("FP", encoding="utf-8")
    (seed / "in_fork_child.txt").write_text("FC", encoding="utf-8")
    (seed / "in_pool_worker.txt").write_text("PW", encoding="utf-8")
    (seed / "unrelated_later.txt").write_text("UL", encoding="utf-8")

    (seed / "run_threaded.py").write_text(
        "from concurrent.futures import ThreadPoolExecutor\n"
        "from pathlib import Path\n"
        "def read_a(): return Path('in_thread_a.txt').read_bytes()\n"
        "def read_b(): return Path('in_thread_b.txt').read_bytes()\n"
        "def write_out(payload): Path('out/threaded.bin').write_bytes(b'\\x00TH:' + payload)\n"
        "with ThreadPoolExecutor(max_workers=3) as ex:\n"
        "    fa = ex.submit(read_a)\n"
        "    fb = ex.submit(read_b)\n"
        "    payload = fa.result() + fb.result()\n"
        "    ex.submit(write_out, payload).result()\n",
        encoding="utf-8",
    )
    (seed / "run_fork.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "parent_data = Path('in_fork_parent.txt').read_bytes()\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    child_data = Path('in_fork_child.txt').read_bytes()\n"
        "    Path('out/fork_child.bin').write_bytes(b'\\x00FK:' + parent_data + child_data)\n"
        "    os._exit(0)\n"
        "os.waitpid(pid, 0)\n"
        "# multiprocessing-style no-exec worker reads file & sends over pipe; parent writes artifact\n"
        "r_fd, w_fd = os.pipe()\n"
        "pid2 = os.fork()\n"
        "if pid2 == 0:\n"
        "    os.close(r_fd)\n"
        "    data = Path('in_pool_worker.txt').read_bytes()\n"
        "    os.write(w_fd, data)\n"
        "    os.close(w_fd)\n"
        "    os._exit(0)\n"
        "os.close(w_fd)\n"
        "got = os.read(r_fd, 64)\n"
        "os.close(r_fd)\n"
        "os.waitpid(pid2, 0)\n"
        "Path('out/fork_pool.bin').write_bytes(b'\\x00PL:' + got)\n",
        encoding="utf-8",
    )

    db_path = fuse_workdir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r2-1.3-cat4")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = fuse_workdir / "mnt"
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted, Store(db_path) as host_store:
        runner = ValidationRunner(host_store, "w1", mnt, boundary=mounted, trace_bin=built_pf_trace)
        cmd = "python3 run_threaded.py && python3 run_fork.py && cat unrelated_later.txt > /dev/null"
        res = runner.run(["/bin/sh", "-c", cmd], cmd_label=cmd)
        assert res.returncode == 0, res.stderr

        th_inputs = _artifact_inputs_in_db(host_store, res.activity.act_id, "out/threaded.bin")
        fk_inputs = _artifact_inputs_in_db(host_store, res.activity.act_id, "out/fork_child.bin")
        pl_inputs = _artifact_inputs_in_db(host_store, res.activity.act_id, "out/fork_pool.bin")

        assert {"run_threaded.py", "in_thread_a.txt", "in_thread_b.txt"}.issubset(th_inputs)
        assert "unrelated_later.txt" not in th_inputs
        assert "in_fork_parent.txt" not in th_inputs

        assert {"run_fork.py", "in_fork_parent.txt", "in_fork_child.txt"}.issubset(fk_inputs)
        assert "in_pool_worker.txt" not in fk_inputs
        assert "unrelated_later.txt" not in fk_inputs

        assert {"run_fork.py", "in_fork_parent.txt", "in_pool_worker.txt"}.issubset(pl_inputs)
        assert "unrelated_later.txt" not in pl_inputs

        # Edit unrelated_later.txt -> 0% FP!
        (mnt / "unrelated_later.txt").write_text("UL2", encoding="utf-8")
        assert StalenessEngine(host_store, "w1").analyze().stale_artifacts == ()

        # Edit in_thread_b.txt -> ONLY out/threaded.bin becomes stale!
        (mnt / "in_thread_b.txt").write_text("TB2", encoding="utf-8")
        assert [a.artifact_path for a in StalenessEngine(host_store, "w1").analyze().stale_artifacts] == [
            "out/threaded.bin"
        ]

        # Edit in_pool_worker.txt -> out/fork_pool.bin becomes stale (out/fork_child.bin NOT affected)!
        (mnt / "in_pool_worker.txt").write_text("PW2", encoding="utf-8")
        assert {a.artifact_path for a in StalenessEngine(host_store, "w1").analyze().stale_artifacts} == {
            "out/threaded.bin",
            "out/fork_pool.bin",
        }


# ---------------------------------------------------------------------------
# Category (5): Cross-`/tmp/a.o` intermediate object & code-generator chain
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_gcc(), reason="gcc unavailable")
def test_posix_cat5_cross_tmp_codegen_compile_link_chain(
    fuse_workdir: Path,
    built_pf_trace: Path,
) -> None:
    """Category (5): `codegen.py spec.txt /tmp/gen.c -> gcc -c /tmp/a.o -> gcc -shared libgen.so`."""
    seed = fuse_workdir / "seed"
    (seed / "build").mkdir(parents=True)
    (seed / "spec.txt").write_text("42\n", encoding="utf-8")
    (seed / "codegen.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "val = int(Path(sys.argv[1]).read_text().strip())\n"
        "Path(sys.argv[2]).write_text(f'int answer(void) {{ return {val}; }}\\n')\n",
        encoding="utf-8",
    )
    (seed / "smoke_gen.py").write_text(
        "import ctypes\n"
        "lib = ctypes.CDLL('./build/libgen.so')\n"
        "assert lib.answer() == 42\n"
        "print('GEN_OK')\n",
        encoding="utf-8",
    )

    db_path = fuse_workdir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r2-1.3-cat5")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = fuse_workdir / "mnt"
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted, Store(db_path) as host_store:
        runner = ValidationRunner(host_store, "w1", mnt, boundary=mounted, trace_bin=built_pf_trace)
        cmd = (
            "GEN=/tmp/pf_r2_gen_$$.c; OBJ=/tmp/pf_r2_a_$$.o; "
            "python3 codegen.py spec.txt \"$GEN\" && "
            "gcc -c -fPIC \"$GEN\" -o \"$OBJ\" && "
            "gcc -shared \"$OBJ\" -o build/libgen.so && "
            "rm -f \"$GEN\" \"$OBJ\" && "
            "python3 smoke_gen.py"
        )
        res = runner.run(["/bin/sh", "-c", cmd], cmd_label="codegen -> compile -> link && smoke")
        assert res.returncode == 0, res.stderr
        assert "GEN_OK" in res.stdout

        exact_inputs = _artifact_inputs_in_db(host_store, res.activity.act_id, "build/libgen.so")
        assert exact_inputs == {"codegen.py", "spec.txt"}
        assert "smoke_gen.py" not in exact_inputs

        # Edit smoke_gen.py -> 0% FP!
        (mnt / "smoke_gen.py").write_text((mnt / "smoke_gen.py").read_text(encoding="utf-8") + "# ok\n", encoding="utf-8")
        assert StalenessEngine(host_store, "w1").analyze().stale_artifacts == ()

        # Edit spec.txt -> 100% recall through /tmp/gen.c -> /tmp/a.o -> build/libgen.so!
        (mnt / "spec.txt").write_text("99\n", encoding="utf-8")
        st = StalenessEngine(host_store, "w1").analyze()
        assert [a.artifact_path for a in st.stale_artifacts] == ["build/libgen.so"]
        assert {d.input_path for d in st.stale_artifacts[0].direct_drifts} == {"spec.txt"}


# ---------------------------------------------------------------------------
# Category (6): Pseudo-fs & scratch noise (`/dev/null`, `/proc/*`, `__pycache__/*.pyc`)
# ---------------------------------------------------------------------------


def test_posix_cat6_pseudo_fs_and_pycache_scratch_no_graph_collapse(
    fuse_workdir: Path,
    built_pf_trace: Path,
) -> None:
    """Category (6): Shared `/dev/null`, `/proc/self/stat`, and `__pycache__/*.pyc` MUST NOT link unrelated jobs."""
    seed = fuse_workdir / "seed"
    (seed / "pkg").mkdir(parents=True)
    (seed / "out").mkdir(parents=True)
    (seed / "pf.toml").write_text('[derived]\ninclude = ["*.bin"]\n', encoding="utf-8")
    (seed / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (seed / "pkg" / "shared_util.py").write_text("def tag(b): return b'\\x00U:' + b\n", encoding="utf-8")
    (seed / "in_a.txt").write_text("AAA", encoding="utf-8")
    (seed / "in_b.txt").write_text("BBB", encoding="utf-8")
    (seed / "job_a.py").write_text(
        "from pathlib import Path\n"
        "from pkg.shared_util import tag\n"
        "Path('/dev/null').write_bytes(b'noise')\n"
        "_ = Path('/proc/self/stat').read_text()\n"
        "Path('out/art_a.bin').write_bytes(tag(Path('in_a.txt').read_bytes()))\n",
        encoding="utf-8",
    )
    (seed / "job_b.py").write_text(
        "from pathlib import Path\n"
        "from pkg.shared_util import tag\n"
        "_ = Path('/dev/null').read_bytes()\n"
        "_ = Path('/proc/self/stat').read_text()\n"
        "Path('out/art_b.bin').write_bytes(tag(Path('in_b.txt').read_bytes()))\n",
        encoding="utf-8",
    )

    db_path = fuse_workdir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r2-1.3-cat6")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = fuse_workdir / "mnt"
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted, Store(db_path) as host_store:
        runner = ValidationRunner(host_store, "w1", mnt, boundary=mounted, trace_bin=built_pf_trace)
        cmd = "env -u PYTHONDONTWRITEBYTECODE python3 job_a.py && env -u PYTHONDONTWRITEBYTECODE python3 job_b.py"
        res = runner.run(["/bin/sh", "-c", cmd], cmd_label=cmd)
        assert res.returncode == 0, res.stderr

        # Confirm job_a created __pycache__/shared_util.*.pyc (Tier.SCRATCH) and job_b read it!
        assert any(
            p.startswith("pkg/__pycache__/shared_util") and p.endswith(".pyc")
            for p in res.activity.excluded_scratch_paths
        ), f"expected __pycache__/shared_util*.pyc in excluded_scratch_paths: {res.activity.excluded_scratch_paths}"
        scratch_pycs = list(
            (fuse_workdir / "pf-state" / "sessions" / "w1" / "scratch" / "pkg" / "__pycache__").glob(
                "shared_util*.pyc"
            )
        )
        assert scratch_pycs, "expected Python bytecode cache file in Tier 3 scratch directory"

        inputs_a = _artifact_inputs_in_db(host_store, res.activity.act_id, "out/art_a.bin")
        inputs_b = _artifact_inputs_in_db(host_store, res.activity.act_id, "out/art_b.bin")

        assert "in_a.txt" in inputs_a and "job_a.py" in inputs_a and "pkg/shared_util.py" in inputs_a
        assert "in_b.txt" not in inputs_a and "job_b.py" not in inputs_a

        assert "in_b.txt" in inputs_b and "job_b.py" in inputs_b and "pkg/shared_util.py" in inputs_b
        assert "in_a.txt" not in inputs_b and "job_a.py" not in inputs_b

        # Edit in_a.txt -> ONLY out/art_a.bin becomes stale (ZERO collapse into out/art_b.bin)!
        (mnt / "in_a.txt").write_text("AAA-v2", encoding="utf-8")
        st = StalenessEngine(host_store, "w1").analyze()
        assert [a.artifact_path for a in st.stale_artifacts] == ["out/art_a.bin"]


# ---------------------------------------------------------------------------
# Backward compatibility, empty exact causal set, in-flight overlay, & legacy DBs
# ---------------------------------------------------------------------------


def test_empty_exact_causal_set_does_not_fallback_and_in_flight_overlay_converges(
    fuse_workdir: Path,
    built_pf_trace: Path,
) -> None:
    """Verify:
    1. An exact-causal artifact with 0 workspace inputs (`exact_causal=1`, 0 rows in `pf_artifact_inputs`)
       does NOT fall back to unrelated `pf_activity_reads`.
    2. `_overlay_in_flight_producers_in_tx` converges with `pf_artifact_inputs` during compound
       rebuild + `pf status`.
    """
    seed = fuse_workdir / "seed"
    (seed / "out").mkdir(parents=True)
    (seed / "pf.toml").write_text('[derived]\ninclude = ["*.bin"]\n', encoding="utf-8")
    (seed / "unrelated.py").write_text("X = 1\n", encoding="utf-8")
    (seed / "src.txt").write_text("V1\n", encoding="utf-8")
    (seed / "build.py").write_text(
        "from pathlib import Path\n"
        "Path('out/derived.bin').write_bytes(b'\\x00D:' + Path('src.txt').read_bytes())\n",
        encoding="utf-8",
    )

    db_path = fuse_workdir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r2-1.3-overlay")
    store.dispatch("w1", worker_id="w1")
    store.close()

    mnt = fuse_workdir / "mnt"
    with MountedSession(db_path, "w1", mnt, allow_other=False) as mounted, Store(db_path) as host_store:
        runner = ValidationRunner(host_store, "w1", mnt, boundary=mounted, trace_bin=built_pf_trace)
        cli = PFCliDispatcher(runner)

        # 1. Compound command: unrelated python read + zero-input binary write (`dd if=/dev/zero`) + derived write.
        cmd = "python3 unrelated.py && dd if=/dev/zero of=out/zero.bin bs=16 count=1 2>/dev/null && python3 build.py"
        res = runner.run(["/bin/sh", "-c", cmd], cmd_label=cmd)
        assert res.returncode == 0, res.stderr

        assert _artifact_inputs_in_db(host_store, res.activity.act_id, "out/zero.bin") == set()
        assert _artifact_inputs_in_db(host_store, res.activity.act_id, "out/derived.bin") == {"build.py", "src.txt"}

        # Edit unrelated.py -> NEITHER out/zero.bin NOR out/derived.bin becomes stale!
        (mnt / "unrelated.py").write_text("X = 2\n", encoding="utf-8")
        assert StalenessEngine(host_store, "w1").analyze().stale_artifacts == ()

        # 2. Edit src.txt -> out/derived.bin becomes stale; now open an in-flight compound activity,
        #    rebuild out/derived.bin, and query `pf status` BEFORE finish_activity()!
        (mnt / "src.txt").write_text("V2\n", encoding="utf-8")
        assert [a.artifact_path for a in StalenessEngine(host_store, "w1").analyze().stale_artifacts] == [
            "out/derived.bin"
        ]

        in_flight = runner.recorder.begin_activity("python3 build.py && pf status", ".")
        (mnt / "out" / "derived.bin").write_bytes(b"\x00D:V2\n")
        st_json = json.loads(cli.dispatch(["status", "--json"]).stdout)
        assert st_json["stale_artifacts"] == []
        assert st_json["fresh"] is True

        # Edit unrelated.py again mid-flight -> STILL fresh because in-flight overlay inherited exact inputs!
        (mnt / "unrelated.py").write_text("X = 3\n", encoding="utf-8")
        st_json2 = json.loads(cli.dispatch(["status", "--json"]).stdout)
        assert st_json2["stale_artifacts"] == []

        runner.recorder.finish_activity(in_flight, exit_code=0)


def test_store_required_tables_and_legacy_db_offline_read_compat(tmp_path: Path) -> None:
    """Verify `pf_artifact_inputs` and `pf_artifact_input_groups` are NOT in `STORE_REQUIRED_TABLES`,
    legacy DBs read cleanly offline, and writable reopen idempotently migrates.
    """
    assert "pf_artifact_inputs" not in STORE_REQUIRED_TABLES
    assert "pf_artifact_input_groups" not in STORE_REQUIRED_TABLES
    assert set(STORE_REQUIRED_TABLES) == {"events", "versions", "activities", "pf_dead_ends"}

    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "pf.toml").write_text('[derived]\ninclude = ["*.bin"]\n', encoding="utf-8")
    (seed / "solve.py").write_text("V = 1\n", encoding="utf-8")

    db_path = tmp_path / "pf-state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="legacy-compat") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        scope = rec.begin_activity("python3 solve.py", ".")
        fh = view.create("out.bin", 0o100644, os.getpid())
        view.write(fh, b"\x00BINV1", 0, os.getpid())
        view.flush(fh, os.getpid())
        view.release(fh, os.getpid())
        from pf_core.observer import CommandObservation

        rec.finish_activity(
            scope,
            observation=CommandObservation(read_paths=("solve.py",), write_paths=("out.bin",), exit_code=0),
        )
        # Edit solve.py -> out.bin stale.
        fh2 = view.open("solve.py", os.O_WRONLY | os.O_TRUNC, os.getpid())
        view.write(fh2, b"V = 2\n", 0, os.getpid())
        view.flush(fh2, os.getpid())
        view.release(fh2, os.getpid())

    # Simulate a legacy v2 DB created BEFORE TB4-R2-1.3 (no pf_artifact_inputs/groups tables, no exact_causal/input_group cols).
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("DROP TABLE pf_artifact_inputs")
        conn.execute("DROP TABLE pf_artifact_input_groups")
        conn.execute(
            """
            CREATE TABLE pf_activity_writes_legacy(
                act_id TEXT NOT NULL REFERENCES activities(act_id),
                path TEXT NOT NULL,
                version INTEGER NOT NULL REFERENCES versions(id),
                write_done_ns INTEGER,
                PRIMARY KEY(act_id, path, version)
            )
            """
        )
        conn.execute(
            "INSERT INTO pf_activity_writes_legacy SELECT act_id, path, version, write_done_ns FROM pf_activity_writes"
        )
        conn.execute("DROP TABLE pf_activity_writes")
        conn.execute("ALTER TABLE pf_activity_writes_legacy RENAME TO pf_activity_writes")
        conn.commit()
    finally:
        conn.close()

    # 1. Read-only open on legacy DB must NOT fail and must fall back cleanly to pf_activity_reads!
    with Store(db_path, read_only=True) as ro:
        tables = {r[0] for r in ro.db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "pf_artifact_inputs" not in tables
        assert "pf_artifact_input_groups" not in tables
        rep = StalenessEngine(ro, "w1").analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["out.bin"]
        assert {d.input_path for d in rep.stale_artifacts[0].direct_drifts} == {"solve.py"}

    # 2. Writable reopen idempotently migrates pf_artifact_input_groups + exact_causal + input_group while preserving staleness!
    with Store(db_path) as rw:
        tables = {r[0] for r in rw.db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "pf_artifact_inputs" in tables
        assert "pf_artifact_input_groups" in tables
        cols = {str(r["name"]) for r in rw.db.execute("PRAGMA table_info(pf_activity_writes)").fetchall()}
        assert "exact_causal" in cols
        assert "input_group" in cols
        rep2 = StalenessEngine(rw, "w1").analyze()
        assert [a.artifact_path for a in rep2.stale_artifacts] == ["out.bin"]


def test_real_historical_store_offline_readonly_compat() -> None:
    """If historical TB4 runs exist on host, verify read-only StalenessEngine works with zero errors."""
    if not HISTORICAL_RUNS_ROOT.is_dir():
        pytest.skip("no historical runs directory on host")
    stores = sorted(HISTORICAL_RUNS_ROOT.glob("*/pf-state/store.sqlite3"))
    if not stores:
        pytest.skip("no historical store.sqlite3 files found")
    sample = stores[-1]
    with Store(sample, read_only=True) as ro:
        sess_rows = ro.db.execute("SELECT id FROM sessions LIMIT 1").fetchall()
        if not sess_rows:
            pytest.skip("historical store has no sessions")
        rep = StalenessEngine(ro, str(sess_rows[0]["id"])).analyze()
        assert isinstance(rep.stale_artifacts, tuple)
