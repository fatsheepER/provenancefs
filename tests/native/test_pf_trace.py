"""Real host & Docker container integration tests for C11 static `pf-trace`."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest

from pf_core.contracts import (
    CONTAINER_TRACE_BIN,
    PF_TRACE_DIR,
    PF_TRACE_SCHEMA_VERSION,
    AccessMode,
    TraceEventKind,
)
from pf_core.observer import (
    RenameRecord,
    TimeoutBudget,
    parse_trace_file,
    run_observed_command,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "native"
PF_TRACE_BIN = NATIVE_DIR / "build" / "pf-trace"

PYTHON_DOCKER_IMAGE = "swe-milestone/scikit-learn_scikit-learn_1.5.2_1.6.0__base-offline:v1.0.2"
BUSYBOX_DOCKER_IMAGE = "swe-milestone-preflight/busybox:1.37.0"


def _docker_image_available(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    res = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        check=False,
    )
    return res.returncode == 0


def _pid_alive_or_zombie(pid: int) -> tuple[bool, bool]:
    """Return (exists_in_proc, is_zombie)."""
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return False, False
    try:
        raw = stat_path.read_bytes()
    except OSError:
        return False, False
    rparen = raw.rfind(b")")
    if rparen < 0:
        return True, False
    fields = raw[rparen + 2 :].split()
    state = fields[0] if fields else b""
    return True, state == b"Z"


def _wait_all_reaped(pids: list[int], timeout_s: float = 3.0) -> list[tuple[int, bool, bool]]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        survivors = []
        for pid in pids:
            exists, zombie = _pid_alive_or_zombie(pid)
            if exists:
                survivors.append((pid, exists, zombie))
        if not survivors:
            return []
        time.sleep(0.05)
    return [(pid, *_pid_alive_or_zombie(pid)) for pid in pids if _pid_alive_or_zombie(pid)[0]]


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


def test_pf_trace_is_static_elf_and_cli_flags(built_pf_trace: Path) -> None:
    file_out = subprocess.check_output(["file", str(built_pf_trace)], text=True)
    assert "ELF 64-bit" in file_out
    assert "statically linked" in file_out

    ldd_res = subprocess.run(["ldd", str(built_pf_trace)], capture_output=True, text=True, check=False)
    combined_ldd = (ldd_res.stdout + ldd_res.stderr).lower()
    assert ".so" not in combined_ldd
    assert ldd_res.returncode != 0 or "statically linked" in combined_ldd

    ver = subprocess.run([str(built_pf_trace), "--version"], capture_output=True, text=True, check=False)
    assert ver.returncode == 0
    assert ver.stdout.startswith("pf-trace ")

    hlp = subprocess.run([str(built_pf_trace), "--help"], capture_output=True, text=True, check=False)
    assert hlp.returncode == 0
    assert "--timeout-ms" in hlp.stdout

    bad_flag = subprocess.run([str(built_pf_trace), "--unknown-flag", "--", "true"], capture_output=True, check=False)
    assert bad_flag.returncode == 2

    bad_att = subprocess.run(
        [str(built_pf_trace), "--out", "/dev/null", "--attempt-id", "../escape", "--", "true"],
        capture_output=True,
        check=False,
    )
    assert bad_att.returncode == 2


def test_out_fd_and_env_output_routing(built_pf_trace: Path, tmp_path: Path) -> None:
    """Verify --out-fd and PF_TRACE_OUT stream JSONL cleanly without leaking trace fd to child."""
    # 1. --out-fd via pass_fds
    fd_trace = tmp_path / "via_fd.jsonl"
    with fd_trace.open("wb") as fh:
        res = subprocess.run(
            [str(built_pf_trace), "--out-fd", str(fh.fileno()), "--", "/bin/sh", "-c", "echo FD_OK"],
            pass_fds=(fh.fileno(),),
            capture_output=True,
            check=False,
        )
    assert res.returncode == 0
    assert res.stdout == b"FD_OK\n"
    assert res.stderr == b""
    parsed_fd = parse_trace_file(fd_trace)
    assert parsed_fd.malformed_lines == 0
    assert any(ev.kind == TraceEventKind.CMD_START for ev in parsed_fd.events)
    assert any(ev.kind == TraceEventKind.CMD_END and ev.exit_code == 0 for ev in parsed_fd.events)

    # 2. PF_TRACE_OUT env variable
    env_trace = tmp_path / "via_env.jsonl"
    env = {**os.environ, "PF_TRACE_OUT": str(env_trace), "PF_ATTEMPT_ID": "att_env_out"}
    res2 = subprocess.run(
        [str(built_pf_trace), "--", "/bin/sh", "-c", "echo ENV_OK"],
        env=env,
        capture_output=True,
        check=False,
    )
    assert res2.returncode == 0
    assert res2.stdout == b"ENV_OK\n"
    assert res2.stderr == b""
    parsed_env = parse_trace_file(env_trace)
    assert parsed_env.malformed_lines == 0
    assert parsed_env.events[0].attempt_id == "att_env_out"


def test_all_x86_64_syscalls_openat2_dirfd_and_failed_op_filtering(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    """Directly exercise open, creat, openat(dirfd+..), openat2(open_how), rename/at/at2, unlink/at, execve/at."""
    src = tmp_path / "exercise_syscalls.c"
    exe = tmp_path / "exercise_syscalls"
    helper_exe = tmp_path / "helper_exec"

    helper_src = tmp_path / "helper_exec.c"
    helper_src.write_text("#include <stdio.h>\nint main(void) { puts(\"HELPER_OK\"); return 0; }\n", encoding="utf-8")
    subprocess.run(["gcc", "-O2", str(helper_src), "-o", str(helper_exe)], check=True)

    src.write_text(
        """
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/openat2.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *work = argv[1];
    const char *helper = argv[2];
    if (chdir(work) != 0) return 3;

    mkdir("sub1", 0755);
    mkdir("sub2", 0755);

    /* 1. SYS_creat -> w_trunc */
    long fd = syscall(SYS_creat, "created.txt", 0644);
    if (fd < 0) return 10;
    write((int)fd, "abc", 3);
    close((int)fd);

    /* 2. SYS_open (O_RDONLY) -> r, plus SYS_open (O_RDWR) -> rw, plus SYS_open (O_WRONLY|O_APPEND) -> w */
    fd = syscall(SYS_open, "created.txt", O_RDONLY, 0);
    if (fd < 0) return 11;
    close((int)fd);

    fd = syscall(SYS_open, "rw_file.txt", O_RDWR | O_CREAT, 0644);
    if (fd < 0) return 12;
    close((int)fd);

    fd = syscall(SYS_open, "append.txt", O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return 13;
    close((int)fd);

    /* 3. Failed open (ENOENT) MUST NOT be emitted */
    (void)syscall(SYS_openat, AT_FDCWD, "does_not_exist_999.txt", O_RDONLY, 0);

    /* 4. SYS_openat with non-AT_FDCWD dirfd and .././ normalization */
    int dfd = (int)syscall(SYS_openat, AT_FDCWD, "sub1", O_RDONLY | O_DIRECTORY, 0);
    if (dfd < 0) return 14;
    fd = syscall(SYS_openat, dfd, "../sub2/./via_dirfd.txt", O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return 15;
    close((int)fd);

    /* 5. SYS_openat2 reading struct open_how flags from tracee memory */
    struct open_how how;
    memset(&how, 0, sizeof(how));
    how.flags = O_WRONLY | O_CREAT | O_TRUNC;
    how.mode = 0644;
    fd = syscall(SYS_openat2, dfd, "../sub2/via_openat2.txt", &how, sizeof(how));
    if (fd < 0) return 16;
    close((int)fd);

    /* 6. SYS_rename, SYS_renameat, SYS_renameat2 */
    if (syscall(SYS_rename, "created.txt", "renamed_1.txt") != 0) return 17;
    if (syscall(SYS_renameat, dfd, "../renamed_1.txt", dfd, "../sub2/renamed_2.txt") != 0) return 18;
    if (syscall(SYS_renameat2, AT_FDCWD, "sub2/renamed_2.txt", AT_FDCWD, "sub2/renamed_final.txt", 0) != 0) return 19;

    /* 7. SYS_unlink and SYS_unlinkat */
    if (syscall(SYS_unlink, "append.txt") != 0) return 20;
    if (syscall(SYS_unlinkat, dfd, "../sub2/via_dirfd.txt", 0) != 0) return 21;
    close(dfd);

    /* 8. Failed execve MUST NOT be emitted, then real execveat(AT_EMPTY_PATH) */
    char *bad_argv[] = { "no_such_bin", NULL };
    char *empty_env[] = { NULL };
    (void)syscall(SYS_execve, "/nonexistent_pf_trace_bin_xyz", bad_argv, empty_env);

    pid_t pid = fork();
    if (pid == 0) {
        int efd = open(helper, O_RDONLY | O_CLOEXEC);
        if (efd < 0) _exit(30);
        char *hargv[] = { "helper_exec", NULL };
        syscall(SYS_execveat, efd, "", hargv, empty_env, AT_EMPTY_PATH);
        _exit(31);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) return 22;
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", str(src), "-o", str(exe)], check=True)

    work = tmp_path / "work"
    work.mkdir()
    trace_path = tmp_path / "syscalls.jsonl"

    res = run_observed_command(
        [str(exe), str(work), str(helper_exe)],
        host_trace_path=trace_path,
        trace_bin=built_pf_trace,
        attempt_id="att_all_syscalls",
        workspace_root=work,
    )
    assert res.returncode == 0
    assert res.stdout == b"HELPER_OK\n"
    assert res.stderr == b""
    assert res.observation.malformed_lines == 0
    assert res.observation.exit_code == 0
    assert all(ev.schema_version == PF_TRACE_SCHEMA_VERSION for ev in res.events)

    # Check failed probes were excluded
    all_paths = {ev.path for ev in res.events if ev.path}
    assert not any("does_not_exist_999" in p for p in all_paths)
    assert "/nonexistent_pf_trace_bin_xyz" not in all_paths

    # Check exact syscall decoding & modes on events inside work
    work_prefix = str(work)
    open_modes = {
        (ev.syscall, ev.path.removeprefix(work_prefix + "/"), ev.mode)
        for ev in res.events
        if ev.kind == TraceEventKind.OPEN and ev.path and ev.path.startswith(work_prefix + "/")
    }
    assert ("creat", "created.txt", AccessMode.TRUNCATE) in open_modes
    assert ("open", "created.txt", AccessMode.READ) in open_modes
    assert ("open", "rw_file.txt", AccessMode.READ_WRITE) in open_modes
    assert ("open", "append.txt", AccessMode.WRITE) in open_modes
    assert ("openat", "sub2/via_dirfd.txt", AccessMode.TRUNCATE) in open_modes
    assert ("openat2", "sub2/via_openat2.txt", AccessMode.TRUNCATE) in open_modes

    # Check renames (resolved across dirfd + ..)
    assert res.observation.renamed_paths == (
        RenameRecord("created.txt", "renamed_1.txt"),
        RenameRecord("renamed_1.txt", "sub2/renamed_2.txt"),
        RenameRecord("sub2/renamed_2.txt", "sub2/renamed_final.txt"),
    )

    # Check unlinks
    assert res.observation.unlinked_paths == ("append.txt", "sub2/via_dirfd.txt")

    # Check execveat(AT_EMPTY_PATH)
    exec_events = [ev for ev in res.events if ev.kind == TraceEventKind.EXEC]
    assert any(ev.syscall == "execveat" and ev.path == str(helper_exe) for ev in exec_events)


def test_multithreaded_clone_vfork_and_nonleader_exec(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    """Verify multi-threaded clone + vfork + non-leader thread execve does not hang or lose events."""
    src = tmp_path / "mt_test.c"
    exe = tmp_path / "mt_test"
    src.write_text(
        """
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct {
    const char *dir;
    int idx;
} arg_t;

static void *worker(void *vp) {
    arg_t *a = (arg_t *)vp;
    char path[512];
    snprintf(path, sizeof(path), "%s/thread_%d.dat", a->dir, a->idx);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        write(fd, "ok", 2);
        close(fd);
    }
    /* Exercise vfork + _exit / execve concurrently across threads */
    pid_t p = vfork();
    if (p == 0) {
        char *argv[] = { "/bin/true", NULL };
        execv("/bin/true", argv);
        _exit(127);
    }
    if (p > 0) {
        int st = 0;
        waitpid(p, &st, 0);
    }
    return NULL;
}

static void *exec_from_thread(void *vp) {
    (void)vp;
    char *argv[] = { "/bin/echo", "THREAD_EXEC_OK", NULL };
    execv("/bin/echo", argv);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    pthread_t threads[8];
    arg_t args[8];
    for (int i = 0; i < 8; i++) {
        args[i].dir = argv[1];
        args[i].idx = i;
        if (pthread_create(&threads[i], NULL, worker, &args[i]) != 0) return 3;
    }
    for (int i = 0; i < 8; i++) {
        pthread_join(threads[i], NULL);
    }
    /* Now fork a child whose non-leader thread performs execve */
    pid_t child = fork();
    if (child == 0) {
        pthread_t t;
        pthread_create(&t, NULL, exec_from_thread, NULL);
        sleep(5);
        _exit(99);
    }
    int st = 0;
    waitpid(child, &st, 0);
    return (WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : 4;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", "-pthread", str(src), "-o", str(exe)], check=True)

    work = tmp_path / "mt_work"
    work.mkdir()
    trace_path = tmp_path / "mt.jsonl"

    res = run_observed_command(
        [str(exe), str(work)],
        host_trace_path=trace_path,
        trace_bin=built_pf_trace,
        budget=TimeoutBudget(command_timeout_sec=15.0),
        workspace_root=work,
    )
    assert res.returncode == 0
    assert res.stdout == b"THREAD_EXEC_OK\n"
    assert res.stderr == b""
    assert res.observation.malformed_lines == 0
    for i in range(8):
        assert f"thread_{i}.dat" in res.observation.write_paths
    assert "/bin/echo" in {ev.path for ev in res.events if ev.kind == TraceEventKind.EXEC}


def test_host_pipelines_python_npz_gcc_atomic_rename_and_byte_exact_stdio(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    """Verify byte-for-byte stdout/stderr/exit fidelity across bash, /bin/sh, Python .npz, and gcc+rename."""
    work = tmp_path / "work"
    work.mkdir()
    (work / "input.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

    # 1. Exact binary stdout/stderr & non-zero exit code comparison vs direct run
    pipeline_cmd = (
        "printf 'STDOUT_LINE\\x00\\x01\\xff\\n'; "
        "printf 'STDERR_LINE\\n' >&2; "
        "cat input.txt | tr 'a-z' 'A-Z' > upper.txt; "
        "exit 42"
    )
    for shell in ("/bin/bash", "/bin/sh"):
        direct = subprocess.run([shell, "-c", pipeline_cmd], cwd=work, capture_output=True, check=False)
        trace_file = tmp_path / f"pipe_{Path(shell).name}.jsonl"
        traced = run_observed_command(
            [shell, "-c", pipeline_cmd],
            host_trace_path=trace_file,
            trace_bin=built_pf_trace,
            cwd=work,
            workspace_root=work,
        )
        assert traced.returncode == direct.returncode == 42
        assert traced.stdout == direct.stdout
        assert traced.stderr == direct.stderr
        assert traced.observation.exit_code == 42
        assert "input.txt" in traced.observation.read_paths
        assert "upper.txt" in traced.observation.write_paths

    # 2. Python script reading .py and writing binary .npz (zip-format binary archive)
    solver = work / "solve.py"
    solver.write_text(
        "import pathlib, zipfile\n"
        "src = pathlib.Path('solve.py').read_text()\n"
        "pathlib.Path('results').mkdir(exist_ok=True)\n"
        "with zipfile.ZipFile('results/walk.npz', 'w') as zf:\n"
        "    zf.writestr('arr.npy', b'\\x93NUMPY' + str(len(src)).encode())\n"
        "print('NPZ_WRITTEN', len(src))\n",
        encoding="utf-8",
    )
    py_direct = subprocess.run(["python3", "solve.py"], cwd=work, capture_output=True, check=True)
    py_traced = run_observed_command(
        ["python3", "solve.py"],
        host_trace_path=tmp_path / "py_npz.jsonl",
        trace_bin=built_pf_trace,
        cwd=work,
        workspace_root=work,
    )
    assert py_traced.returncode == 0
    assert py_traced.stdout == py_direct.stdout
    assert py_traced.stderr == py_direct.stderr == b""
    assert "solve.py" in py_traced.observation.read_paths
    assert "results/walk.npz" in py_traced.observation.write_paths

    # 3. gcc compile + atomic rename replacing an executable + run
    (work / "prog.c").write_text("#include <stdio.h>\nint main(void){puts(\"BUILT_V2\");return 0;}\n", encoding="utf-8")
    (work / "prog").write_bytes(b"old-binary")
    gcc_cmd = "gcc -O2 prog.c -o prog.new && mv -f prog.new prog && ./prog"
    gcc_traced = run_observed_command(
        ["/bin/bash", "-c", gcc_cmd],
        host_trace_path=tmp_path / "gcc_rename.jsonl",
        trace_bin=built_pf_trace,
        cwd=work,
        workspace_root=work,
    )
    assert gcc_traced.returncode == 0
    assert gcc_traced.stdout == b"BUILT_V2\n"
    assert gcc_traced.stderr == b""
    assert "prog.c" in gcc_traced.observation.read_paths
    assert RenameRecord("prog.new", "prog") in gcc_traced.observation.renamed_paths
    assert "prog" in gcc_traced.observation.exec_paths


def test_timeout_and_sigterm_kills_entire_tree_including_setsid_grandchild(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    """Verify timeout and SIGTERM kill root + child + setsid() grandchild with zero zombies/orphans."""
    pids_file = tmp_path / "pids.txt"
    ready_file = tmp_path / "ready"

    hang_script = (
        "import os, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
        "grand = subprocess.Popen([sys.executable, '-c', 'import os, signal, time; os.setsid(); signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
        f"open({str(pids_file)!r}, 'w').write(f'{{os.getpid()}}\\n{{child.pid}}\\n{{grand.pid}}\\n')\n"
        f"open({str(ready_file)!r}, 'w').write('ready')\n"
        "while True: time.sleep(1)\n"
    )

    # Case 1: Inner pf-trace timeout with SIGTERM ignored -> escalates to SIGKILL after grace
    t0 = time.monotonic()
    res = run_observed_command(
        ["python3", "-c", hang_script],
        host_trace_path=tmp_path / "timeout.jsonl",
        trace_bin=built_pf_trace,
        attempt_id="att_timeout",
        budget=TimeoutBudget(command_timeout_sec=0.5, kill_grace_ms=250, host_buffer_sec=10.0),
    )
    elapsed = time.monotonic() - t0
    assert res.returncode == 124
    assert res.host_timed_out is False
    assert res.stdout == b""
    assert res.stderr == b""
    assert elapsed < 4.0
    assert res.observation.truncated is True
    assert res.observation.truncation_reason == "timeout"
    assert res.observation.signal in (signal.SIGTERM, signal.SIGKILL)

    recorded_pids = [int(x) for x in pids_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(recorded_pids) == 3
    survivors = _wait_all_reaped(recorded_pids, timeout_s=3.0)
    assert survivors == [], f"orphan/zombie processes survived timeout: {survivors}"

    # Case 2: External SIGTERM cancellation via cancel_event
    pids_file.unlink()
    ready_file.unlink()
    cancel = threading.Event()

    def _trigger_cancel() -> None:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        cancel.set()

    canceller = threading.Thread(target=_trigger_cancel, daemon=True)
    canceller.start()
    res_cancel = run_observed_command(
        ["python3", "-c", hang_script],
        host_trace_path=tmp_path / "cancel.jsonl",
        trace_bin=built_pf_trace,
        attempt_id="att_cancel",
        budget=TimeoutBudget(command_timeout_sec=30.0, kill_grace_ms=250, host_buffer_sec=10.0),
        cancel_event=cancel,
    )
    canceller.join(timeout=2.0)

    assert res_cancel.returncode == 128 + signal.SIGTERM
    assert res_cancel.stdout == b""
    assert res_cancel.stderr == b""
    assert res_cancel.observation.truncated is True
    assert res_cancel.observation.truncation_reason == "signal"

    recorded_pids_2 = [int(x) for x in pids_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(recorded_pids_2) == 3
    survivors_2 = _wait_all_reaped(recorded_pids_2, timeout_s=3.0)
    assert survivors_2 == [], f"orphan/zombie processes survived SIGTERM cancel: {survivors_2}"


@pytest.mark.skipif(not _docker_image_available(PYTHON_DOCKER_IMAGE), reason="Python Docker image unavailable")
@pytest.mark.parametrize("extra_docker_flags", [[], ["--cap-add=SYS_PTRACE"]], ids=["default-seccomp", "cap-sys-ptrace"])
def test_docker_python_container_full_scenarios(
    built_pf_trace: Path,
    tmp_path: Path,
    extra_docker_flags: list[str],
) -> None:
    """Test pf-trace in a real Python+numpy+gcc+dash+bash Docker container."""
    trace_dir = tmp_path / "pf-trace"
    work_dir = tmp_path / "work"
    trace_dir.mkdir()
    work_dir.mkdir()

    # Prepare workspace files
    (work_dir / "solve.py").write_text(
        "import numpy as np\n"
        "from pathlib import Path\n"
        "src = Path('/work/solve.py').read_text()\n"
        "Path('/work/results').mkdir(exist_ok=True)\n"
        "np.savez('/work/results/walk.npz', arr=np.array([1, 2, len(src)], dtype=np.int64))\n"
        "print('DOCKER_NPZ_OK', len(src))\n",
        encoding="utf-8",
    )
    (work_dir / "tool.c").write_text(
        "#include <stdio.h>\nint main(void){puts(\"DOCKER_GCC_OK\");return 0;}\n",
        encoding="utf-8",
    )
    (work_dir / "tool").write_bytes(b"placeholder")

    user_spec = f"{os.getuid()}:{os.getgid()}"
    docker_base = [
        "docker",
        "run",
        "--rm",
        "--user",
        user_spec,
        *extra_docker_flags,
        "-v",
        f"{built_pf_trace}:{CONTAINER_TRACE_BIN}:ro",
        "-v",
        f"{trace_dir}:{PF_TRACE_DIR}",
        "-v",
        f"{work_dir}:/work",
        "-w",
        "/work",
        PYTHON_DOCKER_IMAGE,
    ]

    # 1. Multi-stage pipeline under /bin/dash (POSIX /bin/sh) & /bin/bash + Python .npz + gcc atomic rename
    combined_cmd = (
        "python3 /work/solve.py && "
        "gcc -O2 /work/tool.c -o /work/tool.tmp && "
        "mv -f /work/tool.tmp /work/tool && "
        "/work/tool && "
        "/bin/dash -c 'printf \"DASH_PIPE\\n\" | cat > /work/dash_out.txt && cat /work/dash_out.txt'"
    )
    direct = subprocess.run([*docker_base, "/bin/bash", "-c", combined_cmd], capture_output=True, check=True)

    host_trace = trace_dir / "docker_py.jsonl"
    traced = run_observed_command(
        ["/bin/bash", "-c", combined_cmd],
        host_trace_path=host_trace,
        container_trace_path=f"{PF_TRACE_DIR}/docker_py.jsonl",
        trace_bin=CONTAINER_TRACE_BIN,
        exec_prefix=docker_base,
        attempt_id="att_docker_py",
        budget=TimeoutBudget(command_timeout_sec=30.0),
        workspace_root="/work",
    )
    assert traced.returncode == direct.returncode == 0
    assert traced.stdout == direct.stdout
    assert traced.stderr == direct.stderr == b""
    assert traced.observation.malformed_lines == 0
    assert "solve.py" in traced.observation.read_paths
    assert "results/walk.npz" in traced.observation.write_paths
    assert "tool.c" in traced.observation.read_paths
    assert RenameRecord("tool.tmp", "tool") in traced.observation.renamed_paths
    assert "tool" in traced.observation.exec_paths
    assert "dash_out.txt" in traced.observation.write_paths
    assert "dash_out.txt" in traced.observation.read_paths

    # 2. Infinite-loop child + grandchild timeout inside running Docker container (verify 0 surviving procs)
    cname = f"pf-trace-test-{os.getpid()}-{int(time.time() * 1000)}"
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--user",
            user_spec,
            "--name",
            cname,
            *extra_docker_flags,
            "-v",
            f"{built_pf_trace}:{CONTAINER_TRACE_BIN}:ro",
            "-v",
            f"{trace_dir}:{PF_TRACE_DIR}",
            PYTHON_DOCKER_IMAGE,
            "sleep",
            "120",
        ],
        check=True,
        capture_output=True,
    )
    try:
        loop_cmd = (
            "bash -c 'trap \"\" TERM; "
            "(trap \"\" TERM; while true; do sleep 1; done) & "
            "while true; do sleep 1; done'"
        )
        timeout_trace = trace_dir / "docker_timeout.jsonl"
        t_res = run_observed_command(
            ["/bin/bash", "-c", loop_cmd],
            host_trace_path=timeout_trace,
            container_trace_path=f"{PF_TRACE_DIR}/docker_timeout.jsonl",
            trace_bin=CONTAINER_TRACE_BIN,
            exec_prefix=["docker", "exec", cname],
            attempt_id="att_docker_timeout",
            budget=TimeoutBudget(command_timeout_sec=0.5, kill_grace_ms=250, host_buffer_sec=10.0),
        )
        assert t_res.returncode == 124
        assert t_res.observation.truncated is True
        assert t_res.observation.truncation_reason == "timeout"

        # Verify no bash / inner sleep descendants survived inside the container (only PID 1 + inspector)
        proc_check = (
            "import os, pathlib; "
            "self_pid = os.getpid(); "
            "survivors = []; "
            "[survivors.append((int(p.name), (p / 'stat').read_text().strip())) "
            "for p in pathlib.Path('/proc').iterdir() "
            "if p.name.isdigit() and int(p.name) not in (1, self_pid) and (p / 'stat').exists()]; "
            "print('\\n'.join(f'{pid}:{st}' for pid, st in survivors))"
        )
        ps_out = subprocess.check_output(
            ["docker", "exec", cname, "python3", "-c", proc_check],
            text=True,
        ).strip()
        assert ps_out == "", f"leaked processes inside container:\n{ps_out}"
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, check=False)


@pytest.mark.skipif(not _docker_image_available(BUSYBOX_DOCKER_IMAGE), reason="BusyBox Docker image unavailable")
def test_docker_pythonless_busybox_container(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    """Verify static pf-trace runs natively inside a Python-less BusyBox container (/bin/sh)."""
    trace_dir = tmp_path / "pf-trace"
    work_dir = tmp_path / "work"
    trace_dir.mkdir()
    work_dir.mkdir()
    (work_dir / "seed.txt").write_text("busybox-input\n", encoding="utf-8")

    user_spec = f"{os.getuid()}:{os.getgid()}"
    docker_base = [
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

    # Confirm image truly has no python3
    no_py = subprocess.run([*docker_base, "/bin/sh", "-c", "command -v python3"], capture_output=True, check=False)
    assert no_py.returncode != 0

    sh_cmd = (
        "cat /work/seed.txt > /work/stage.tmp && "
        "mv /work/stage.tmp /work/final.txt && "
        "rm /work/seed.txt && "
        "cat /work/final.txt && "
        "echo BUSYBOX_ERR >&2 && "
        "exit 7"
    )
    traced = run_observed_command(
        ["/bin/sh", "-c", sh_cmd],
        host_trace_path=trace_dir / "busybox.jsonl",
        container_trace_path=f"{PF_TRACE_DIR}/busybox.jsonl",
        trace_bin=CONTAINER_TRACE_BIN,
        exec_prefix=docker_base,
        attempt_id="att_busybox",
        budget=TimeoutBudget(command_timeout_sec=15.0),
        workspace_root="/work",
    )
    assert traced.returncode == 7
    assert traced.stdout == b"busybox-input\n"
    assert traced.stderr == b"BUSYBOX_ERR\n"
    assert traced.observation.exit_code == 7
    assert traced.observation.malformed_lines == 0
    assert "seed.txt" in traced.observation.read_paths
    assert "stage.tmp" in traced.observation.write_paths
    assert RenameRecord("stage.tmp", "final.txt") in traced.observation.renamed_paths
    assert "seed.txt" in traced.observation.unlinked_paths
    assert "final.txt" in traced.observation.read_paths

    # Also test PF_TRACE_DIR + PF_ATTEMPT_ID env-based output resolution in BusyBox
    env_res = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--user",
            user_spec,
            "-e",
            f"PF_TRACE_DIR={PF_TRACE_DIR}",
            "-e",
            "PF_ATTEMPT_ID=att_env_busybox",
            "-v",
            f"{built_pf_trace}:{CONTAINER_TRACE_BIN}:ro",
            "-v",
            f"{trace_dir}:{PF_TRACE_DIR}",
            BUSYBOX_DOCKER_IMAGE,
            CONTAINER_TRACE_BIN,
            "--timeout-ms",
            "400",
            "--kill-grace-ms",
            "200",
            "--",
            "/bin/sh",
            "-c",
            "(while true; do sleep 1; done) & while true; do sleep 1; done",
        ],
        capture_output=True,
        check=False,
    )
    assert env_res.returncode == 124
    assert env_res.stdout == b""
    assert env_res.stderr == b""
    env_trace = trace_dir / "att_env_busybox.jsonl"
    assert env_trace.is_file()
    parsed = parse_trace_file(env_trace)
    assert parsed.malformed_lines == 0
    assert any(ev.kind == TraceEventKind.TRUNCATED for ev in parsed.events)
    assert any(ev.kind == TraceEventKind.CMD_END for ev in parsed.events)
