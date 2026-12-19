"""WP-1 tests: pf-trace exec argv/unit_seq, proc_exit status, stdio capture, dynamic workspace filter, and Python wiring."""

from __future__ import annotations

import os
import shutil
import signal
import struct
import subprocess
from pathlib import Path

import pytest

from pf_core.contracts import (
    CONTAINER_TRACE_BIN,
    PF_TRACE_DIR,
    TraceEventKind,
)
from pf_core.observer import (
    PF_STDIO_MAGIC,
    StdioWriteFrame,
    TimeoutBudget,
    build_pf_trace_argv,
    derive_stdio_path,
    parse_stdio_bytes,
    parse_trace_file,
    read_stdio_frames,
    run_observed_command,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
PF_TRACE_BIN = NATIVE_DIR / "build" / "pf-trace"
BUSYBOX_DOCKER_IMAGE = "swe-milestone-preflight/busybox:1.37.0"


def _docker_image_available(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    res = subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False)
    return res.returncode == 0


@pytest.fixture(scope="module")
def built_pf_trace() -> Path:
    res = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"make failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert PF_TRACE_BIN.is_file()
    return PF_TRACE_BIN


# ---------------------------------------------------------------------------
# 1. EXEC bounded argv + monotonic unit_seq + fork/thread inheritance
# ---------------------------------------------------------------------------


def test_exec_argv_bounds_unit_seq_and_execveat(built_pf_trace: Path, tmp_path: Path) -> None:
    helper_src = tmp_path / "helper.c"
    helper_exe = tmp_path / "helper"
    helper_src.write_text("#include <stdio.h>\nint main(void) { puts(\"H\"); return 0; }\n", encoding="utf-8")
    subprocess.run(["gcc", "-O2", str(helper_src), "-o", str(helper_exe)], check=True)

    driver_src = tmp_path / "driver.c"
    driver_exe = tmp_path / "driver"
    driver_src.write_text(
        """
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

static const char *g_helper = NULL;

static void run_child_exec(char **argv) {
    pid_t p = fork();
    if (p == 0) {
        execv(g_helper, argv);
        _exit(127);
    }
    int st = 0;
    waitpid(p, &st, 0);
}

static void *mt_exec_fn(void *vp) {
    (void)vp;
    char *av[] = { "mt_helper", "from_thread", NULL };
    execv(g_helper, av);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    g_helper = argv[1];

    /* 1. Normal execve with multiple args */
    char *av1[] = { "helper_normal", "--flag", "", "val\\nquote\\\"ok", NULL };
    run_child_exec(av1);

    /* 2. >32 items -> capped at 32 */
    char *av32[46];
    char bufs32[45][16];
    for (int i = 0; i < 45; i++) {
        snprintf(bufs32[i], sizeof(bufs32[i]), "arg_%02d", i);
        av32[i] = bufs32[i];
    }
    av32[45] = NULL;
    run_child_exec(av32);

    /* 3. Single item >256 B -> truncated to 256 B */
    char big[400];
    memset(big, 'A', sizeof(big) - 1);
    big[sizeof(big) - 1] = '\\0';
    char *av_big[] = { "helper_big", big, NULL };
    run_child_exec(av_big);

    /* 4. Total bytes >2048 B -> capped at 2048 B */
    char chunk[200];
    memset(chunk, 'B', sizeof(chunk) - 1);
    chunk[sizeof(chunk) - 1] = '\\0';
    char *av_tot[21];
    av_tot[0] = "helper_tot";
    for (int i = 1; i < 20; i++) av_tot[i] = chunk;
    av_tot[20] = NULL;
    run_child_exec(av_tot);

    /* 5. execveat(AT_EMPTY_PATH) */
    pid_t p = fork();
    if (p == 0) {
        int fd = open(g_helper, O_RDONLY | O_CLOEXEC);
        char *av_at[] = { "helper_execveat", "via_at", NULL };
        char *env[] = { NULL };
        syscall(SYS_execveat, fd, "", av_at, env, AT_EMPTY_PATH);
        _exit(127);
    }
    int st = 0;
    waitpid(p, &st, 0);

    /* 6. Multi-threaded non-leader execve */
    p = fork();
    if (p == 0) {
        pthread_t th;
        pthread_create(&th, NULL, mt_exec_fn, NULL);
        sleep(5);
        _exit(99);
    }
    waitpid(p, &st, 0);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", "-pthread", str(driver_src), "-o", str(driver_exe)], check=True)

    res = run_observed_command(
        [str(driver_exe), str(helper_exe)],
        host_trace_path=tmp_path / "exec_argv.jsonl",
        trace_bin=built_pf_trace,
        attempt_id="att_exec_argv",
        workspace_root=tmp_path,
    )
    assert res.returncode == 0
    assert res.observation.malformed_lines == 0

    exec_events = [ev for ev in res.events if ev.kind == TraceEventKind.EXEC]
    assert len(exec_events) >= 7  # driver + 6 helpers

    unit_seqs = [ev.extra.get("unit_seq") for ev in exec_events]
    assert all(isinstance(s, int) and s >= 1 for s in unit_seqs)
    assert unit_seqs == list(range(1, len(exec_events) + 1))

    by_argv0 = {ev.extra["argv"][0]: ev for ev in exec_events if isinstance(ev.extra.get("argv"), list) and ev.extra["argv"]}

    assert by_argv0["helper_normal"].extra["argv"] == ["helper_normal", "--flag", "", 'val\nquote"ok']

    ev32 = by_argv0["arg_00"]
    assert len(ev32.extra["argv"]) == 32
    assert ev32.extra["argv"][0] == "arg_00"
    assert ev32.extra["argv"][31] == "arg_31"

    ev_big = by_argv0["helper_big"]
    assert len(ev_big.extra["argv"][1]) == 256
    assert ev_big.extra["argv"][1] == "A" * 256

    ev_tot = by_argv0["helper_tot"]
    total_len = sum(len(s.encode("utf-8")) for s in ev_tot.extra["argv"])
    assert total_len == 2048

    ev_at = by_argv0["helper_execveat"]
    assert ev_at.syscall == "execveat"
    assert ev_at.extra["argv"] == ["helper_execveat", "via_at"]

    ev_mt = by_argv0["mt_helper"]
    assert ev_mt.extra["argv"] == ["mt_helper", "from_thread"]


def test_fork_and_thread_inherit_unit_seq_until_exec(built_pf_trace: Path, tmp_path: Path) -> None:
    src = tmp_path / "inherit_seq.c"
    exe = tmp_path / "inherit_seq"
    src.write_text(
        """
#define _GNU_SOURCE
#include <pthread.h>
#include <sys/wait.h>
#include <unistd.h>

static void *th_fn(void *vp) {
    (void)vp;
    (void)write(1, "FROM_THREAD\\n", 12);
    return NULL;
}

int main(void) {
    (void)write(1, "FROM_PARENT\\n", 12);
    pthread_t th;
    pthread_create(&th, NULL, th_fn, NULL);
    pthread_join(th, NULL);

    pid_t p1 = fork();
    if (p1 == 0) {
        (void)write(1, "FROM_FORK_NOEXEC\\n", 17);
        _exit(0);
    }
    int st = 0;
    waitpid(p1, &st, 0);

    pid_t p2 = fork();
    if (p2 == 0) {
        char *av[] = { "/bin/echo", "FROM_EXEC_CHILD", NULL };
        execv("/bin/echo", av);
        _exit(127);
    }
    waitpid(p2, &st, 0);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", "-pthread", str(src), "-o", str(exe)], check=True)

    res = run_observed_command(
        [str(exe)],
        host_trace_path=tmp_path / "inherit.jsonl",
        trace_bin=built_pf_trace,
        workspace_root=tmp_path,
    )
    assert res.returncode == 0
    exec_events = [ev for ev in res.events if ev.kind == TraceEventKind.EXEC]
    assert len(exec_events) == 2
    parent_seq = exec_events[0].extra["unit_seq"]
    child_seq = exec_events[1].extra["unit_seq"]
    assert parent_seq == 1
    assert child_seq == 2

    frames_by_text = {f.data.decode("utf-8"): f.unit_seq for f in res.stdio_frames if f.fd == 1}
    assert frames_by_text["FROM_PARENT\n"] == parent_seq
    assert frames_by_text["FROM_THREAD\n"] == parent_seq
    assert frames_by_text["FROM_FORK_NOEXEC\n"] == parent_seq
    assert frames_by_text["FROM_EXEC_CHILD\n"] == child_seq


# ---------------------------------------------------------------------------
# 2. PROC_EXIT real exit_code and signal
# ---------------------------------------------------------------------------


def test_proc_exit_reports_real_exit_code_and_signal(built_pf_trace: Path, tmp_path: Path) -> None:
    src = tmp_path / "exit_status.c"
    exe = tmp_path / "exit_status"
    src.write_text(
        """
#define _GNU_SOURCE
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    pid_t c1 = fork();
    if (c1 == 0) _exit(17);
    int st = 0;
    waitpid(c1, &st, 0);

    pid_t c2 = fork();
    if (c2 == 0) {
        raise(SIGUSR1);
        _exit(0);
    }
    waitpid(c2, &st, 0);

    pid_t c3 = fork();
    if (c3 == 0) {
        raise(SIGKILL);
        _exit(0);
    }
    waitpid(c3, &st, 0);
    return 5;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", str(src), "-o", str(exe)], check=True)

    res = run_observed_command(
        [str(exe)],
        host_trace_path=tmp_path / "exit_status.jsonl",
        trace_bin=built_pf_trace,
    )
    assert res.returncode == 5
    proc_exits = [ev for ev in res.events if ev.kind == TraceEventKind.PROC_EXIT]
    exit_codes = {ev.exit_code for ev in proc_exits if ev.exit_code is not None}
    signals = {ev.signal for ev in proc_exits if ev.signal is not None}
    assert 17 in exit_codes
    assert 5 in exit_codes
    assert int(signal.SIGUSR1) in signals
    assert int(signal.SIGKILL) in signals
    # Mutually exclusive per event
    for ev in proc_exits:
        assert not (ev.exit_code is not None and ev.signal is not None)


# ---------------------------------------------------------------------------
# 3. Bounded (st_dev, st_ino)-tagged stdio capture
# ---------------------------------------------------------------------------


def test_stdio_capture_pipeline_tail_and_head_epipe(built_pf_trace: Path, tmp_path: Path) -> None:
    # 1. `| tail -8`: outer stdout has only 8 lines, while .stdio captures ALL 200 lines from producer!
    res_tail = run_observed_command(
        ["/bin/sh", "-c", "seq 1 200 | tail -n 8"],
        host_trace_path=tmp_path / "pipe_tail.jsonl",
        trace_bin=built_pf_trace,
        workspace_root=tmp_path,
    )
    assert res_tail.returncode == 0
    assert res_tail.stdout.decode().splitlines() == [str(i) for i in range(193, 201)]
    assert res_tail.stdio_path == tmp_path / "pipe_tail.stdio"
    assert res_tail.stdio_path.is_file()

    exec_by_seq = {
        ev.extra["unit_seq"]: ev
        for ev in res_tail.events
        if ev.kind == TraceEventKind.EXEC and "unit_seq" in ev.extra
    }
    seq_uid = next(uid for uid, ev in exec_by_seq.items() if ev.path and ev.path.endswith("/seq"))
    tail_uid = next(uid for uid, ev in exec_by_seq.items() if ev.path and ev.path.endswith("/tail"))

    seq_frames = [f for f in res_tail.stdio_frames if f.unit_seq == seq_uid and f.fd == 1]
    tail_frames = [f for f in res_tail.stdio_frames if f.unit_seq == tail_uid and f.fd == 1]
    seq_out = b"".join(f.data for f in seq_frames).decode("utf-8")
    tail_out = b"".join(f.data for f in tail_frames).decode("utf-8")
    assert seq_out.splitlines() == [str(i) for i in range(1, 201)]
    assert tail_out.splitlines() == [str(i) for i in range(193, 201)]
    # Pipe inode for seq stdout differs from outer stdout inode for tail!
    assert (seq_frames[0].dev, seq_frames[0].ino) != (tail_frames[0].dev, tail_frames[0].ino)

    # 2. `| head -1` EPIPE safety: producer with SIGPIPE ignored gets -EPIPE on write()
    epipe_src = tmp_path / "epipe_prod.c"
    epipe_exe = tmp_path / "epipe_prod"
    epipe_src.write_text(
        """
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int main(void) {
    signal(SIGPIPE, SIG_IGN);
    const char *ok_line = "LINE_OK_0001\\n";
    (void)write(1, ok_line, strlen(ok_line));
    /* Wait briefly so head -n 1 closes read end, then attempt writes that fail with EPIPE. */
    usleep(80000);
    const char *bogus = "BOGUS_EPIPE_PAYLOAD_MUST_NOT_APPEAR\\n";
    for (int i = 0; i < 50; i++) {
        ssize_t r = write(1, bogus, strlen(bogus));
        if (r < 0 && errno == EPIPE) {
            return 0;
        }
        usleep(10000);
    }
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", str(epipe_src), "-o", str(epipe_exe)], check=True)

    res_epipe = run_observed_command(
        ["/bin/sh", "-c", f"{epipe_exe} | head -n 1"],
        host_trace_path=tmp_path / "pipe_epipe.jsonl",
        trace_bin=built_pf_trace,
        workspace_root=tmp_path,
    )
    assert res_epipe.returncode == 0
    assert res_epipe.stdout == b"LINE_OK_0001\n"
    all_captured = b"".join(f.data for f in res_epipe.stdio_frames)
    assert b"LINE_OK_0001\n" in all_captured
    assert b"BOGUS_EPIPE_PAYLOAD_MUST_NOT_APPEAR" not in all_captured


def test_stdio_writev_short_write_dup2_invalidation_and_binary_cutoff(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    out_file1 = tmp_path / "redir1.txt"
    out_file2 = tmp_path / "redir2.txt"
    out_file3 = tmp_path / "redir3.txt"

    bin_child_src = tmp_path / "bin_child.c"
    bin_child_exe = tmp_path / "bin_child"
    bin_child_src.write_text(
        """
#include <unistd.h>
int main(void) {
    (void)write(1, "BIN_BEFORE\\n", 11);
    const char nul_chunk[] = { 'A', '\\0', 'B', '\\n' };
    (void)write(1, nul_chunk, sizeof(nul_chunk));
    (void)write(1, "BIN_AFTER\\n", 10);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", str(bin_child_src), "-o", str(bin_child_exe)], check=True)

    src = tmp_path / "stdio_edge.c"
    exe = tmp_path / "stdio_edge"
    src.write_text(
        """
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 5) return 2;
    const char *f1 = argv[1];
    const char *f2 = argv[2];
    const char *f3 = argv[3];
    const char *bin_child = argv[4];

    int saved_stdout = fcntl(1, F_DUPFD_CLOEXEC, 10);
    if (saved_stdout < 0) return 9;

    /* 1. writev on stdout (fd 1) and stderr (fd 2) */
    struct iovec iov1[3] = {
        { .iov_base = "WV_", .iov_len = 3 },
        { .iov_base = "PART_", .iov_len = 5 },
        { .iov_base = "ONE\\n", .iov_len = 4 },
    };
    if (writev(1, iov1, 3) != 12) return 10;

    struct iovec iov2[2] = {
        { .iov_base = "ERR_", .iov_len = 4 },
        { .iov_base = "TWO\\n", .iov_len = 4 },
    };
    if (writev(2, iov2, 2) != 8) return 11;

    /* 2. dup2(fd1, 1) -> inode must update */
    int fd1 = open(f1, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd1 < 0) return 12;
    if (dup2(fd1, 1) < 0) return 13;
    close(fd1);
    if (write(1, "AFTER_DUP2\\n", 11) != 11) return 14;

    /* 3. close(1) + open(f2) -> fd 1 gets f2, inode must update */
    close(1);
    int fd2 = open(f2, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd2 != 1) return 15;
    if (write(1, "AFTER_REOPEN\\n", 13) != 13) return 16;

    /* 4. close(1) + fcntl(F_DUPFD_CLOEXEC, 1) -> fd 1 gets f3, inode must update */
    int tmpfd = open(f3, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (tmpfd < 0) return 17;
    close(1);
    int fd3 = fcntl(tmpfd, F_DUPFD_CLOEXEC, 1);
    if (fd3 != 1) return 18;
    close(tmpfd);
    if (write(1, "AFTER_FCNTL\\n", 12) != 12) return 19;

    /* 5. writev short write on non-blocking pipe: capture ONLY rval bytes, no over-read */
    int pfd[2];
    if (pipe2(pfd, O_NONBLOCK | O_CLOEXEC) != 0) return 20;
    if (dup2(pfd[1], 1) < 0) return 21;
    close(pfd[1]);
    char bigA[100000];
    char bigB[100000];
    memset(bigA, 'Q', sizeof(bigA));
    memset(bigB, 'Z', sizeof(bigB));
    struct iovec short_iov[2] = {
        { .iov_base = bigA, .iov_len = sizeof(bigA) },
        { .iov_base = bigB, .iov_len = sizeof(bigB) },
    };
    ssize_t short_n = writev(1, short_iov, 2);
    if (short_n <= 0 || short_n >= (ssize_t)(sizeof(bigA) + sizeof(bigB))) return 22;
    close(pfd[0]);

    /* Restore original stdout (without FD_CLOEXEC) for exec children */
    if (dup2(saved_stdout, 1) < 0) return 23;
    close(saved_stdout);

    /* 6. Child unit writes text, then NUL binary chunk, then text -> binary unit stops capturing */
    pid_t c = fork();
    if (c == 0) {
        char *av[] = { "bin_child", NULL };
        execv(bin_child, av);
        _exit(127);
    }
    int st = 0;
    waitpid(c, &st, 0);

    /* 7. Separate child after binary unit still captures cleanly */
    pid_t c2 = fork();
    if (c2 == 0) {
        char *av[] = { "/bin/echo", "STILL_TEXT_OK", NULL };
        execv("/bin/echo", av);
        _exit(127);
    }
    waitpid(c2, &st, 0);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", str(src), "-o", str(exe)], check=True)

    res = run_observed_command(
        [str(exe), str(out_file1), str(out_file2), str(out_file3), str(bin_child_exe)],
        host_trace_path=tmp_path / "stdio_edge.jsonl",
        trace_bin=built_pf_trace,
        workspace_root=tmp_path,
    )
    assert res.returncode == 0

    frames = res.stdio_frames
    by_data = {(f.fd, f.data): f for f in frames}

    assert (1, b"WV_PART_ONE\n") in by_data
    assert (2, b"ERR_TWO\n") in by_data
    assert (1, b"AFTER_DUP2\n") in by_data
    assert (1, b"AFTER_REOPEN\n") in by_data
    assert (1, b"AFTER_FCNTL\n") in by_data

    # Verify short-write frame captured only the actual pipe-written prefix (<= 65536 bytes of 'Q')
    short_frames = [f for f in frames if f.fd == 1 and f.data.startswith(b"QQQQ")]
    assert len(short_frames) == 1
    assert 0 < len(short_frames[0].data) < 200_000
    assert set(short_frames[0].data) == {ord("Q")}

    st1 = out_file1.stat()
    st2 = out_file2.stat()
    st3 = out_file3.stat()

    f_orig = by_data[(1, b"WV_PART_ONE\n")]
    f_dup2 = by_data[(1, b"AFTER_DUP2\n")]
    f_reopen = by_data[(1, b"AFTER_REOPEN\n")]
    f_fcntl = by_data[(1, b"AFTER_FCNTL\n")]

    assert (f_orig.dev, f_orig.ino) != (f_dup2.dev, f_dup2.ino)
    assert (f_dup2.dev, f_dup2.ino) == (st1.st_dev, st1.st_ino)
    assert (f_reopen.dev, f_reopen.ino) == (st2.st_dev, st2.st_ino)
    assert (f_fcntl.dev, f_fcntl.ino) == (st3.st_dev, st3.st_ino)

    all_data = b"".join(f.data for f in frames)
    assert b"BIN_BEFORE\n" in all_data
    assert b"\x00" not in all_data
    assert b"BIN_AFTER\n" not in all_data
    assert b"STILL_TEXT_OK\n" in all_data


def test_stdio_multithreaded_dup2_exit_invalidation(built_pf_trace: Path, tmp_path: Path) -> None:
    target = tmp_path / "mt_redir.txt"
    src = tmp_path / "mt_dup2.c"
    exe = tmp_path / "mt_dup2"
    src.write_text(
        """
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

static pthread_barrier_t g_bar1;
static pthread_barrier_t g_bar2;

static void *writer_thread(void *vp) {
    (void)vp;
    /* Populate writer thread's stdout (dev, ino) cache before main calls dup2. */
    (void)write(1, "MT_BEFORE\\n", 10);
    pthread_barrier_wait(&g_bar1);
    /* Wait until main completes dup2(fd, 1) and exits syscall. */
    pthread_barrier_wait(&g_bar2);
    (void)write(1, "MT_AFTER\\n", 9);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    pthread_barrier_init(&g_bar1, NULL, 2);
    pthread_barrier_init(&g_bar2, NULL, 2);

    pthread_t th;
    if (pthread_create(&th, NULL, writer_thread, NULL) != 0) return 3;

    pthread_barrier_wait(&g_bar1);
    int fd = open(argv[1], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return 4;
    if (dup2(fd, 1) < 0) return 5;
    close(fd);
    pthread_barrier_wait(&g_bar2);

    pthread_join(th, NULL);
    pthread_barrier_destroy(&g_bar1);
    pthread_barrier_destroy(&g_bar2);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", "-pthread", str(src), "-o", str(exe)], check=True)

    res = run_observed_command(
        [str(exe), str(target)],
        host_trace_path=tmp_path / "mt_dup2.jsonl",
        trace_bin=built_pf_trace,
        workspace_root=tmp_path,
    )
    assert res.returncode == 0
    by_data = {f.data: f for f in res.stdio_frames if f.fd == 1}
    assert b"MT_BEFORE\n" in by_data
    assert b"MT_AFTER\n" in by_data
    st = target.stat()
    assert (by_data[b"MT_BEFORE\n"].dev, by_data[b"MT_BEFORE\n"].ino) != (st.st_dev, st.st_ino)
    assert (by_data[b"MT_AFTER\n"].dev, by_data[b"MT_AFTER\n"].ino) == (st.st_dev, st.st_ino)


def test_stdio_single_unit_512k_cap_and_default_burst_non_starvation(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    burst_src = tmp_path / "burst.c"
    burst_exe = tmp_path / "burst"
    burst_src.write_text(
        """
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    size_t target = (argc >= 2) ? (size_t)strtoull(argv[1], NULL, 10) : (600u * 1024u);
    char buf[4096];
    memset(buf, 'X', sizeof(buf));
    size_t written = 0;
    while (written < target) {
        size_t chunk = target - written;
        if (chunk > sizeof(buf)) chunk = sizeof(buf);
        ssize_t n = write(1, buf, chunk);
        if (n <= 0) return 1;
        written += (size_t)n;
    }
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", str(burst_src), "-o", str(burst_exe)], check=True)

    # 1. Single-unit 512 KiB cap under default quotas (16 MiB soft / 128 KiB floor / 64 MiB hard)
    res_single = run_observed_command(
        [str(burst_exe), str(600 * 1024)],
        host_trace_path=tmp_path / "single_cap.jsonl",
        trace_bin=built_pf_trace,
        workspace_root=tmp_path,
    )
    assert res_single.returncode == 0
    bytes_by_unit: dict[int, int] = {}
    for f in res_single.stdio_frames:
        bytes_by_unit[f.unit_seq] = bytes_by_unit.get(f.unit_seq, 0) + len(f.data)
    assert len(bytes_by_unit) == 1
    assert next(iter(bytes_by_unit.values())) == 512 * 1024

    # 2. Default-cap regression for Gate 4 scenario: 65x 42,144 B internal pipe probes (~2.61 MiB > old 2 MiB)
    # followed by a quiet test-runner unit -> ALL probes + test-runner output captured with zero truncation.
    driver_src = tmp_path / "gate4_driver.c"
    driver_exe = tmp_path / "gate4_driver"
    driver_src.write_text(
        """
#include <fcntl.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const char *burst = argv[1];
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull < 0) return 3;
    for (int i = 0; i < 65; i++) {
        pid_t p = fork();
        if (p == 0) {
            dup2(devnull, 1);
            close(devnull);
            char *av[] = { "probe", "42144", NULL };
            execv(burst, av);
            _exit(127);
        }
        int st = 0;
        waitpid(p, &st, 0);
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return 4;
    }
    close(devnull);
    pid_t runner = fork();
    if (runner == 0) {
        char *av[] = { "/bin/echo", "VITEST_ALL_7_FILES_PASSED", NULL };
        execv("/bin/echo", av);
        _exit(127);
    }
    int st = 0;
    waitpid(runner, &st, 0);
    return (WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : 5;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", str(driver_src), "-o", str(driver_exe)], check=True)

    res_burst = run_observed_command(
        [str(driver_exe), str(burst_exe)],
        host_trace_path=tmp_path / "default_burst.jsonl",
        trace_bin=built_pf_trace,
        workspace_root=tmp_path,
    )
    assert res_burst.returncode == 0
    total_captured = sum(len(f.data) for f in res_burst.stdio_frames)
    assert total_captured == 65 * 42_144 + len(b"VITEST_ALL_7_FILES_PASSED\n")
    assert any(b"VITEST_ALL_7_FILES_PASSED\n" in f.data for f in res_burst.stdio_frames)


def test_stdio_two_tier_fairness_anti_starvation_and_hard_cap(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    worker_src = tmp_path / "stdio_worker.c"
    worker_exe = tmp_path / "stdio_worker"
    worker_src.write_text(
        """
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *mode = argv[1];
    if (strcmp(mode, "fill") == 0) {
        size_t target = (size_t)strtoull(argv[2], NULL, 10);
        char ch = (argc >= 4 && argv[3][0]) ? argv[3][0] : 'N';
        char buf[4096];
        memset(buf, ch, sizeof(buf));
        size_t written = 0;
        while (written < target) {
            size_t chunk = target - written;
            if (chunk > sizeof(buf)) chunk = sizeof(buf);
            ssize_t n = write(1, buf, chunk);
            if (n <= 0) return 1;
            written += (size_t)n;
        }
        return 0;
    }
    if (strcmp(mode, "text") == 0) {
        const char *msg = argv[2];
        size_t len = strlen(msg);
        if (write(1, msg, len) != (ssize_t)len) return 1;
        return 0;
    }
    return 3;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", str(worker_src), "-o", str(worker_exe)], check=True)

    driver_src = tmp_path / "fairness_driver.c"
    driver_exe = tmp_path / "fairness_driver"
    driver_src.write_text(
        """
#include <fcntl.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

static int spawn_exec(const char *bin, char *const argv[], int out_fd) {
    pid_t p = fork();
    if (p == 0) {
        if (out_fd >= 0) {
            dup2(out_fd, 1);
            close(out_fd);
        }
        execv(bin, argv);
        _exit(127);
    }
    int st = 0;
    waitpid(p, &st, 0);
    return (WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 5) return 2;
    const char *worker = argv[1];
    int probe_count = atoi(argv[2]);
    char *probe_bytes = argv[3];
    char *runner_msg = argv[4];

    int devnull = open("/dev/null", O_WRONLY);
    if (devnull < 0) return 3;

    for (int i = 0; i < probe_count; i++) {
        char *av[] = { "noisy_probe", "fill", probe_bytes, "P", NULL };
        if (spawn_exec(worker, av, devnull) != 0) return 4;
    }

    /* Post-soft-cap noisy unit (exceeds unit_floor) to verify floor clamping */
    char *av_post_noisy[] = { "post_noisy", "fill", "16384", "Q", NULL };
    if (spawn_exec(worker, av_post_noisy, devnull) != 0) return 5;
    close(devnull);

    /* Quiet test-runner unit AFTER the noisy burst must capture 100% within unit_floor */
    char *av_runner[] = { "quiet_runner", "text", runner_msg, NULL };
    if (spawn_exec(worker, av_runner, -1) != 0) return 6;
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", str(driver_src), "-o", str(driver_exe)], check=True)

    # A. Soft-cap anti-starvation: 65 noisy probes * 12 KiB = 780 KiB >> 64 KiB soft cap,
    # unit floor = 4 KiB, hard cap = 1 MiB. Quiet runner (~1.5 KiB) MUST capture 100%!
    runner_payload = "\n".join(f"PASS tests/suite_{i}.test.ts (8 tests)" for i in range(40)) + "\n"
    assert len(runner_payload.encode("utf-8")) < 4096

    trace_fair = tmp_path / "fair.jsonl"
    stdio_fair = tmp_path / "fair.stdio"
    proc_fair = subprocess.run(
        [
            str(built_pf_trace),
            "--out",
            str(trace_fair),
            "--stdio-out",
            str(stdio_fair),
            "--stdio-soft-total-bytes",
            "65536",
            "--stdio-unit-floor-bytes",
            "4096",
            "--stdio-hard-total-bytes",
            "1048576",
            "--",
            str(driver_exe),
            str(worker_exe),
            "65",
            "12288",
            runner_payload,
        ],
        capture_output=True,
        check=False,
    )
    assert proc_fair.returncode == 0, proc_fair.stderr.decode(errors="replace")
    fair_parsed = parse_trace_file(trace_fair)
    fair_frames = read_stdio_frames(stdio_fair)

    exec_by_argv0: dict[str, list[int]] = {}
    for ev in fair_parsed.events:
        if ev.kind == TraceEventKind.EXEC and isinstance(ev.extra.get("argv"), list) and ev.extra["argv"]:
            exec_by_argv0.setdefault(ev.extra["argv"][0], []).append(ev.extra["unit_seq"])

    bytes_by_unit: dict[int, int] = {}
    data_by_unit: dict[int, bytearray] = {}
    for f in fair_frames:
        bytes_by_unit[f.unit_seq] = bytes_by_unit.get(f.unit_seq, 0) + len(f.data)
        data_by_unit.setdefault(f.unit_seq, bytearray()).extend(f.data)

    probe_seqs = exec_by_argv0["noisy_probe"]
    assert len(probe_seqs) == 65
    # Early probes under 64 KiB soft cap get full 12 KiB; later probes clamp to 4 KiB floor
    assert bytes_by_unit[probe_seqs[0]] == 12_288
    assert bytes_by_unit[probe_seqs[-1]] == 4_096

    # Post-soft-cap noisy unit writing 16 KiB gets clamped to exactly 4096 B floor
    post_noisy_seq = exec_by_argv0["post_noisy"][0]
    assert bytes_by_unit[post_noisy_seq] == 4_096

    # Quiet runner after 65+ noisy probes is NOT starved and captures 100% of its output!
    runner_seq = exec_by_argv0["quiet_runner"][0]
    assert bytes(data_by_unit[runner_seq]).decode("utf-8") == runner_payload
    assert sum(bytes_by_unit.values()) > 65_536
    assert sum(bytes_by_unit.values()) <= 1_048_576

    # B. Hard-cap global cutoff: never exceeds --stdio-hard-total-bytes
    trace_hard = tmp_path / "hard.jsonl"
    stdio_hard = tmp_path / "hard.stdio"
    proc_hard = subprocess.run(
        [
            str(built_pf_trace),
            "--out",
            str(trace_hard),
            "--stdio-out",
            str(stdio_hard),
            "--stdio-soft-total-bytes",
            "16384",
            "--stdio-unit-floor-bytes",
            "4096",
            "--stdio-hard-total-bytes",
            "32768",
            "--",
            str(driver_exe),
            str(worker_exe),
            "20",
            "8192",
            "AFTER_HARD_CAP\n",
        ],
        capture_output=True,
        check=False,
    )
    assert proc_hard.returncode == 0, proc_hard.stderr.decode(errors="replace")
    hard_frames = read_stdio_frames(stdio_hard)
    assert sum(len(f.data) for f in hard_frames) == 32_768

    # C. Standalone --stdio-hard-total-bytes (< default soft/floor) clamps cleanly and enforces exact ceiling
    trace_hard_only = tmp_path / "hard_only.jsonl"
    stdio_hard_only = tmp_path / "hard_only.stdio"
    proc_hard_only = subprocess.run(
        [
            str(built_pf_trace),
            "--out",
            str(trace_hard_only),
            "--stdio-out",
            str(stdio_hard_only),
            "--stdio-hard-total-bytes",
            "10000",
            "--",
            str(worker_exe),
            "fill",
            "32768",
            "H",
        ],
        capture_output=True,
        check=False,
    )
    assert proc_hard_only.returncode == 0, proc_hard_only.stderr.decode(errors="replace")
    hard_only_frames = read_stdio_frames(stdio_hard_only)
    assert sum(len(f.data) for f in hard_only_frames) == 10_000


def test_stdio_high_unit_seq_dynamic_growth_over_300_execs(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    helper_src = tmp_path / "emit_tag.c"
    helper_exe = tmp_path / "emit_tag"
    helper_src.write_text(
        """
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    size_t len = strlen(argv[1]);
    if (write(1, argv[1], len) != (ssize_t)len) return 1;
    if (write(1, "\\n", 1) != 1) return 1;
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", str(helper_src), "-o", str(helper_exe)], check=True)

    driver_src = tmp_path / "many_units.c"
    driver_exe = tmp_path / "many_units"
    driver_src.write_text(
        """
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const char *helper = argv[1];
    /* 20 sequential rounds x 16 parallel children = 320 child execs (>64/128/256 array growths) */
    int idx = 0;
    for (int round = 0; round < 20; round++) {
        pid_t pids[16];
        for (int k = 0; k < 16; k++) {
            int cur = idx++;
            pid_t p = fork();
            if (p == 0) {
                char tag[32];
                snprintf(tag, sizeof(tag), "UNIT_TAG_%04d", cur);
                char *av[] = { "emit_tag", tag, NULL };
                execv(helper, av);
                _exit(127);
            }
            pids[k] = p;
        }
        for (int k = 0; k < 16; k++) {
            int st = 0;
            waitpid(pids[k], &st, 0);
            if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return 3;
        }
    }
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", str(driver_src), "-o", str(driver_exe)], check=True)

    res = run_observed_command(
        [str(driver_exe), str(helper_exe)],
        host_trace_path=tmp_path / "many_units.jsonl",
        trace_bin=built_pf_trace,
        workspace_root=tmp_path,
    )
    assert res.returncode == 0
    assert res.observation.malformed_lines == 0

    exec_events = [ev for ev in res.events if ev.kind == TraceEventKind.EXEC]
    # 1 driver + 320 children = 321 exec units
    assert len(exec_events) == 321
    unit_seqs = [ev.extra["unit_seq"] for ev in exec_events]
    assert unit_seqs == list(range(1, 322))

    # Every single one of the 320 child units must have its exact tag captured under its unit_seq
    text_by_unit: dict[int, bytearray] = {}
    for f in res.stdio_frames:
        if f.fd == 1:
            text_by_unit.setdefault(f.unit_seq, bytearray()).extend(f.data)

    seen_tags: set[str] = set()
    for ev in exec_events:
        argv = ev.extra.get("argv")
        if isinstance(argv, list) and len(argv) == 2 and argv[0] == "emit_tag":
            uid = ev.extra["unit_seq"]
            expected_tag = argv[1]
            captured = bytes(text_by_unit.get(uid, b"")).decode("utf-8").strip()
            assert captured == expected_tag, f"unit {uid}: expected {expected_tag!r}, got {captured!r}"
            seen_tags.add(captured)
    assert len(seen_tags) == 320


# ---------------------------------------------------------------------------
# 4. Dynamic non-hardcoded outside-workspace filtering (--workspace-root)
# ---------------------------------------------------------------------------


def test_dynamic_workspace_filter_rule4_vs_system_reads_and_legacy_mode(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ext = tmp_path / "outside"
    ws.mkdir()
    ext.mkdir()
    (ws / "node_modules").mkdir()
    (ws / "node_modules" / "skip.js").write_text("skip\n", encoding="utf-8")
    (ws / "a.c").write_text("#include <stdio.h>\nint main(void){puts(\"RULE4_OK\");return 0;}\n", encoding="utf-8")
    (ext / "preexisting.txt").write_text("untouched\n", encoding="utf-8")
    (ext / "untouched_src.txt").write_text("mv_drop\n", encoding="utf-8")

    obj_tmp = ext / "a.o.tmp"
    obj_path = ext / "a.o"
    script = "\n".join(
        [
            "set -eu",
            "cat /etc/hosts > /dev/null",
            "cat /proc/self/cmdline > /dev/null",
            f"cat {ext / 'preexisting.txt'} > /dev/null",
            f"cat {ws / 'node_modules' / 'skip.js'} > /dev/null",
            # Rule 4: compile ws/a.c -> outside/a.o.tmp -> rename outside/a.o -> link outside/a.o -> ws/app
            f"gcc -c {ws / 'a.c'} -o {obj_tmp}",
            f"mv {obj_tmp} {obj_path}",
            f"gcc {obj_path} -o {ws / 'app'}",
            f"rm {obj_path}",
            # Untouched outside rename -> dropped
            f"mv {ext / 'untouched_src.txt'} {ext / 'untouched_dst.txt'}",
            f"{ws / 'app'}",
        ]
    )

    # A. With --workspace-root + --skip-prefix
    res = run_observed_command(
        ["/bin/sh", "-c", script],
        host_trace_path=tmp_path / "filtered.jsonl",
        trace_bin=built_pf_trace,
        workspace_root=ws,
        skip_prefixes=[ws / "node_modules"],
    )
    assert res.returncode == 0, res.stderr.decode(errors="replace")
    assert res.stdout == b"RULE4_OK\n"

    open_events = [ev for ev in res.events if ev.kind == TraceEventKind.OPEN]
    open_paths = {ev.path for ev in open_events}
    unlink_paths = {ev.path for ev in res.events if ev.kind == TraceEventKind.UNLINK}
    rename_pairs = {(ev.path, ev.dst_path) for ev in res.events if ev.kind == TraceEventKind.RENAME}

    # Outside untouched reads, pseudo-fs, skip_prefix, outside unlinks, untouched outside renames are DROPPED
    assert "/etc/hosts" not in open_paths
    assert "/dev/null" not in open_paths
    assert not any(p and p.startswith(("/dev/", "/proc/", "/sys/")) for p in open_paths)
    assert str(ext / "preexisting.txt") not in open_paths
    assert str(ws / "node_modules" / "skip.js") not in open_paths
    assert str(obj_path) not in unlink_paths
    assert (str(ext / "untouched_src.txt"), str(ext / "untouched_dst.txt")) not in rename_pairs

    # Rule 4 outside write -> rename -> read chain IS PRESERVED!
    assert str(obj_tmp) in open_paths
    assert (str(obj_tmp), str(obj_path)) in rename_pairs
    assert any(ev.path == str(obj_path) and ev.mode and str(ev.mode) == "r" for ev in open_events)
    assert "a.c" in res.observation.artifact_causal_inputs_map.get("app", ())

    # EXEC and PROC_EXIT always emitted unconditionally
    assert any(ev.kind == TraceEventKind.EXEC and ev.path and ev.path.endswith("/sh") for ev in res.events)
    assert any(ev.kind == TraceEventKind.PROC_EXIT for ev in res.events)

    # B. Legacy mode (NO --workspace-root): /etc/hosts IS emitted
    legacy_trace = tmp_path / "legacy.jsonl"
    proc = subprocess.run(
        [str(built_pf_trace), "--out", str(legacy_trace), "--", "/bin/sh", "-c", "cat /etc/hosts > /dev/null"],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    legacy_parsed = parse_trace_file(legacy_trace)
    legacy_opens = {ev.path for ev in legacy_parsed.events if ev.kind == TraceEventKind.OPEN}
    assert "/etc/hosts" in legacy_opens


def test_outside_written_overflow_degrades_safely_to_allow_all(built_pf_trace: Path, tmp_path: Path) -> None:
    ws = tmp_path / "ws_ovf"
    ext = tmp_path / "ext_ovf"
    ws.mkdir()
    ext.mkdir()

    src = tmp_path / "overflow_set.c"
    exe = tmp_path / "overflow_set"
    src.write_text(
        """
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const char *dir = argv[1];
    char path[512];
    /* Create 4105 distinct outside files (> 4096 slot capacity) */
    for (int i = 0; i < 4105; i++) {
        snprintf(path, sizeof(path), "%s/f_%05d.tmp", dir, i);
        int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) close(fd);
    }
    /* Now read /etc/hosts (never written) -> degraded allow-all MUST emit it (no false drops!) */
    int hfd = open("/etc/hosts", O_RDONLY);
    if (hfd >= 0) close(hfd);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-O2", str(src), "-o", str(exe)], check=True)

    res = run_observed_command(
        [str(exe), str(ext)],
        host_trace_path=tmp_path / "overflow.jsonl",
        trace_bin=built_pf_trace,
        workspace_root=ws,
    )
    assert res.returncode == 0
    open_paths = {ev.path for ev in res.events if ev.kind == TraceEventKind.OPEN}
    assert "/etc/hosts" in open_paths


def test_pf_trace_cli_validation_for_new_flags(built_pf_trace: Path, tmp_path: Path) -> None:
    hlp = subprocess.run([str(built_pf_trace), "--help"], capture_output=True, text=True, check=False)
    assert hlp.returncode == 0
    assert "--workspace-root" in hlp.stdout
    assert "--stdio-out" in hlp.stdout
    assert "--stdio-soft-total-bytes" in hlp.stdout
    assert "--stdio-unit-floor-bytes" in hlp.stdout
    assert "--stdio-hard-total-bytes" in hlp.stdout

    for bad_args in (
        ["--workspace-root"],
        ["--workspace-root", "relative/dir", "--", "true"],
        ["--workspace-root", "", "--", "true"],
        ["--stdio-out"],
        ["--stdio-out", "", "--", "true"],
        ["--stdio-soft-total-bytes"],
        ["--stdio-soft-total-bytes", "0", "--", "true"],
        ["--stdio-soft-total-bytes", "-100", "--", "true"],
        ["--stdio-soft-total-bytes", "+100", "--", "true"],
        ["--stdio-soft-total-bytes", "100x", "--", "true"],
        ["--stdio-unit-floor-bytes"],
        ["--stdio-unit-floor-bytes", "0", "--", "true"],
        ["--stdio-unit-floor-bytes", "524289", "--", "true"],
        ["--stdio-hard-total-bytes"],
        ["--stdio-hard-total-bytes", "0", "--", "true"],
        ["--stdio-hard-total-bytes", "-1", "--", "true"],
        ["--stdio-soft-total-bytes", "65536", "--stdio-hard-total-bytes", "32768", "--", "true"],
        ["--stdio-unit-floor-bytes", "16384", "--stdio-hard-total-bytes", "8192", "--", "true"],
    ):
        res = subprocess.run(
            [str(built_pf_trace), "--out", str(tmp_path / "bad.jsonl"), *bad_args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 2, f"expected rc=2 for {bad_args}, got {res.returncode}"


# ---------------------------------------------------------------------------
# 5. Python wiring: build_pf_trace_argv & binary .stdio frame decoder
# ---------------------------------------------------------------------------


def test_observer_argv_and_stdio_decoder_live_truncation(tmp_path: Path) -> None:
    assert derive_stdio_path("/a/b/att_1.jsonl") == "/a/b/att_1.stdio"
    assert derive_stdio_path(Path("/a/b/att.1.2.jsonl")) == "/a/b/att.1.2.stdio"
    assert derive_stdio_path("/a/b/att.1.2") == "/a/b/att.1.2.stdio"

    argv = build_pf_trace_argv(
        ["/bin/sh", "-c", "true"],
        out_path="/tmp/t.jsonl",
        stdio_out_path="/tmp/t.stdio",
        workspace_root="//app/work///",
    )
    assert argv == [
        CONTAINER_TRACE_BIN,
        "--out",
        "/tmp/t.jsonl",
        "--stdio-out",
        "/tmp/t.stdio",
        "--workspace-root",
        "/app/work",
        "--",
        "/bin/sh",
        "-c",
        "true",
    ]

    with pytest.raises(ValueError):
        build_pf_trace_argv(["true"], stdio_out_path="")
    with pytest.raises(ValueError):
        build_pf_trace_argv(["true"], workspace_root="relative/ws")

    # Decoder edge cases for live readers
    assert read_stdio_frames(tmp_path / "does_not_exist.stdio") == ()
    assert parse_stdio_bytes(b"") == ()
    assert parse_stdio_bytes(b"PFST") == ()
    with pytest.raises(ValueError):
        parse_stdio_bytes(b"BADMAGIC1234")
    with pytest.raises(ValueError):
        parse_stdio_bytes(b"XYZ")

    hdr = struct.Struct("<IB3xQQqI")
    f1_payload = b"hello stdout\n"
    f2_payload = b"hello stderr\n"
    f1 = hdr.pack(1, 1, 10, 200, 1000, len(f1_payload)) + f1_payload
    f2 = hdr.pack(2, 2, 11, 201, 2000, len(f2_payload)) + f2_payload
    full_blob = PF_STDIO_MAGIC + f1 + f2

    decoded = parse_stdio_bytes(full_blob)
    assert decoded == (
        StdioWriteFrame(unit_seq=1, fd=1, dev=10, ino=200, ts_ns=1000, data=f1_payload),
        StdioWriteFrame(unit_seq=2, fd=2, dev=11, ino=201, ts_ns=2000, data=f2_payload),
    )

    # Truncated mid-header of frame 2 -> returns frame 1 cleanly
    assert parse_stdio_bytes(PF_STDIO_MAGIC + f1 + f2[:15]) == (decoded[0],)
    # Truncated mid-payload of frame 2 -> returns frame 1 cleanly
    assert parse_stdio_bytes(PF_STDIO_MAGIC + f1 + f2[:-3]) == (decoded[0],)

    p = tmp_path / "live.stdio"
    p.write_bytes(PF_STDIO_MAGIC + f1 + f2[:-3])
    assert read_stdio_frames(p) == (decoded[0],)


@pytest.mark.skipif(not _docker_image_available(BUSYBOX_DOCKER_IMAGE), reason="BusyBox Docker image unavailable")
def test_wp1_real_busybox_container_stdio_argv_and_filter(built_pf_trace: Path, tmp_path: Path) -> None:
    trace_dir = tmp_path / "pf-trace"
    work_dir = tmp_path / "work"
    trace_dir.mkdir()
    work_dir.mkdir()
    (work_dir / "in.txt").write_text("line1\nline2\nline3\n", encoding="utf-8")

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

    cmd = "cat /etc/hosts > /dev/null && cat /work/in.txt > /dev/null && seq 1 20 | tail -n 2"
    res = run_observed_command(
        ["/bin/sh", "-c", cmd],
        host_trace_path=trace_dir / "bb_wp1.jsonl",
        container_trace_path=f"{PF_TRACE_DIR}/bb_wp1.jsonl",
        trace_bin=CONTAINER_TRACE_BIN,
        exec_prefix=docker_base,
        attempt_id="att_bb_wp1",
        budget=TimeoutBudget(command_timeout_sec=15.0),
        workspace_root="/work",
    )
    assert res.returncode == 0
    assert res.stdout == b"19\n20\n"
    assert res.stdio_path == trace_dir / "bb_wp1.stdio"
    combined_stdio = b"".join(f.data for f in res.stdio_frames if f.fd == 1)
    assert b"1\n2\n3\n" in combined_stdio and b"19\n20\n" in combined_stdio
    open_paths = {ev.path for ev in res.events if ev.kind == TraceEventKind.OPEN}
    assert "/etc/hosts" not in open_paths
    assert "/work/in.txt" in open_paths
    exec_events = [ev for ev in res.events if ev.kind == TraceEventKind.EXEC]
    assert all("unit_seq" in ev.extra and "argv" in ev.extra for ev in exec_events)
    assert any(ev.kind == TraceEventKind.PROC_EXIT and ev.exit_code == 0 for ev in res.events)
