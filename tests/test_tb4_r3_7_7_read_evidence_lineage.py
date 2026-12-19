"""Real-stack R10 & R11 verification for TB4-R3-7.7 (read-evidence PF lineage).

Exercises REAL `libfuse3`, REAL C11 `pf-trace`, REAL static C11 `pf` CLI, Python fixtures,
compiled C syscall fixtures, and zero-Python BusyBox Docker containers (`awk` + static C):
- Open-only (`unused.cfg`) produces 0 exact read edges and 0 staleness alerts.
- 0-byte EOF read and failed read (`-EBADF`) produce observations only, 0 exact edges.
- Real positive-byte reads (`read`, `pread64`, `readv`, `preadv`, `preadv2`) and input-side
  transfers (`copy_file_range`, `sendfile`, `splice`) produce exact version-aligned edges
  and trigger staleness alerts on update.
- `mmap` alone never implies content read (partial `map` observation, `exact_causal=0`,
  0 false staleness alerts, zero payload capture).
- FD identity & generation across `dup`/`dup2`/`dup3`, `fcntl` (`F_DUPFD`/`F_DUPFD_CLOEXEC`/
  `F_SETFD`), `close_range`, FD reuse, `O_CLOEXEC` across `execve`, `fork` inheritance,
  `pthread` (`clone(CLONE_FILES)`), `rename`, and `unlink`.
- Read-while-write concurrency, read-before-same-command-overwrite, CPR collapse, and
  external files (read-only external vs dynamically written `/tmp` intermediate).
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

from pf_core.contracts import (
    CONTAINER_PF_BIN,
    CONTAINER_TRACE_BIN,
    PF_RPC_SOCK_ENV,
    PF_TRACE_DIR,
    PF_TRACE_SCHEMA_VERSION,
)
from pf_core.mount import MountedSession
from pf_core.observer import TimeoutBudget, run_observed_command
from pf_core.reconcile import Reconciliation
from pf_core.store import Store
from pf_core.validation import PfCommandDispatcher, PfRpcServer, ValidationRunner

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
PF_TRACE_BIN = NATIVE_DIR / "build" / "pf-trace"
PF_CLI_BIN = NATIVE_DIR / "build" / "pf"
BUSYBOX_DOCKER_IMAGE = "swe-milestone-preflight/busybox:1.37.0"


C_HARNESS_SRC = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sendfile.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef SYS_preadv2
#define SYS_preadv2 327
#endif
#ifndef SYS_copy_file_range
#define SYS_copy_file_range 326
#endif
#ifndef SYS_close_range
#define SYS_close_range 436
#endif
#ifndef CLOSE_RANGE_CLOEXEC
#define CLOSE_RANGE_CLOEXEC (1U << 2)
#endif

static void write_str(const char *path, const char *s) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) _exit(10);
    size_t n = strlen(s);
    if (write(fd, s, n) != (ssize_t)n) _exit(11);
    close(fd);
}

static int run_open_only(int argc, char **argv) {
    if (argc < 5) return 2;
    int u = open(argv[2], O_RDONLY);
    if (u < 0) return 3;
    close(u);
    int d = open(argv[3], O_RDONLY);
    if (d < 0) return 4;
    char buf[64];
    ssize_t n = read(d, buf, sizeof(buf) - 1);
    close(d);
    if (n <= 0) return 5;
    buf[n] = '\0';
    write_str(argv[4], buf);
    return 0;
}

static int run_eof_and_error(int argc, char **argv) {
    if (argc < 6) return 2;
    /* 1. Empty file -> read returns 0 (EOF) */
    int e = open(argv[2], O_RDONLY);
    if (e < 0) return 3;
    char buf[64];
    if (read(e, buf, sizeof(buf)) != 0) return 4;
    close(e);
    /* 2. Failed read: open O_WRONLY then read -> -EBADF */
    int w = open(argv[3], O_WRONLY);
    if (w < 0) return 5;
    if (read(w, buf, sizeof(buf)) >= 0) return 6;
    close(w);
    /* 3. Real read on data */
    int d = open(argv[4], O_RDONLY);
    if (d < 0) return 7;
    ssize_t n = read(d, buf, sizeof(buf) - 1);
    close(d);
    if (n <= 0) return 8;
    buf[n] = '\0';
    write_str(argv[5], buf);
    return 0;
}

static int run_read_variants(int argc, char **argv) {
    if (argc < 9) return 2;
    char b1[32] = {0}, b2[32] = {0}, b3[32] = {0}, b4[32] = {0}, b5[32] = {0};
    /* open-only decoy */
    int u = open(argv[7], O_RDONLY);
    if (u >= 0) close(u);

    int f1 = open(argv[2], O_RDONLY);
    if (f1 < 0 || read(f1, b1, 16) <= 0) return 10;
    close(f1);

    int f2 = open(argv[3], O_RDONLY);
    if (f2 < 0 || pread(f2, b2, 16, 0) <= 0) return 11;
    close(f2);

    int f3 = open(argv[4], O_RDONLY);
    struct iovec iv3 = { b3, 16 };
    if (f3 < 0 || readv(f3, &iv3, 1) <= 0) return 12;
    close(f3);

    int f4 = open(argv[5], O_RDONLY);
    struct iovec iv4 = { b4, 16 };
    if (f4 < 0 || preadv(f4, &iv4, 1, 0) <= 0) return 13;
    close(f4);

    int f5 = open(argv[6], O_RDONLY);
    struct iovec iv5 = { b5, 16 };
    if (f5 < 0 || syscall(SYS_preadv2, f5, &iv5, 1, (long)0, (long)0, 0) <= 0) return 14;
    close(f5);

    write_str(argv[8], "read_variants_ok\n");
    return 0;
}

static int run_transfer_variants(int argc, char **argv) {
    if (argc < 7) return 2;
    /* open-only decoy */
    int u = open(argv[5], O_RDONLY);
    if (u >= 0) close(u);

    int out = open(argv[6], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out < 0) return 10;

    /* 1. copy_file_range */
    int f1 = open(argv[2], O_RDONLY);
    if (f1 < 0) return 11;
    ssize_t n1 = syscall(SYS_copy_file_range, f1, NULL, out, NULL, (size_t)64, 0);
    close(f1);
    if (n1 <= 0) return 12;

    /* 2. sendfile */
    int f2 = open(argv[3], O_RDONLY);
    if (f2 < 0) return 13;
    off_t off2 = 0;
    ssize_t n2 = sendfile(out, f2, &off2, 64);
    close(f2);
    if (n2 <= 0) return 14;

    /* 3. splice (file -> pipe -> file) */
    int pfd[2];
    if (pipe(pfd) != 0) return 15;
    int f3 = open(argv[4], O_RDONLY);
    if (f3 < 0) return 16;
    ssize_t n3 = splice(f3, NULL, pfd[1], NULL, 64, 0);
    close(f3);
    if (n3 <= 0) return 17;
    if (splice(pfd[0], NULL, out, NULL, (size_t)n3, 0) <= 0) return 18;
    close(pfd[0]);
    close(pfd[1]);
    close(out);
    return 0;
}

static int run_mmap_only(int argc, char **argv) {
    if (argc < 4) return 2;
    int fd = open(argv[2], O_RDONLY);
    if (fd < 0) return 3;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) return 4;
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) return 5;
    volatile char c = ((const char *)p)[0];
    (void)c;
    munmap(p, (size_t)st.st_size);
    close(fd);
    write_str(argv[3], "mapped\n");
    return 0;
}

static int run_fd_dup_reuse(int argc, char **argv) {
    if (argc < 5) return 2;
    const char *real_p = argv[2];
    const char *unused_p = argv[3];
    const char *out_p = argv[4];

    /* Open unused, close it, immediately reuse same fd slot for real */
    int fd1 = open(unused_p, O_RDONLY);
    if (fd1 < 0) return 10;
    close(fd1);

    int fd2 = open(real_p, O_RDONLY);
    if (fd2 < 0) return 11;
    int d1 = dup(fd2);
    if (d1 < 0) return 12;
    close(fd2);

    /* Open unused again -> reuses fd2, never read */
    int dec = open(unused_p, O_RDONLY);
    if (dec < 0) return 13;

    if (dup2(d1, 40) != 40) return 14;
    close(d1);
    if (dup3(40, 41, O_CLOEXEC) != 41) return 15;
    close(40);
    int d4 = fcntl(41, F_DUPFD, 42);
    if (d4 < 0) return 16;
    close(41);

    /* close_range on decoy slot range (non-cloexec close) */
    int dec2 = dup2(dec, 55);
    if (dec2 != 55) return 17;
    if (syscall(SYS_close_range, 55U, 56U, 0U) != 0) return 18;
    close(dec);

    char buf[64] = {0};
    ssize_t n = read(d4, buf, sizeof(buf) - 1);
    close(d4);
    if (n <= 0) return 19;
    write_str(out_p, buf);
    return 0;
}

static int run_fd_inherit_parent(int argc, char **argv) {
    if (argc < 5) return 2;
    const char *unused_p = argv[2];
    const char *keep_p = argv[3];
    const char *out_p = argv[4];

    /* Multiple O_CLOEXEC paths that MUST vanish across execve */
    int u1 = open(unused_p, O_RDONLY | O_CLOEXEC);
    int u2 = open(unused_p, O_RDONLY);
    if (u1 < 0 || u2 < 0) return 10;
    if (dup2(u2, 50) != 50) return 11;
    if (fcntl(50, F_SETFD, FD_CLOEXEC) != 0) return 12;
    int u3 = fcntl(u2, F_DUPFD_CLOEXEC, 51);
    if (u3 < 0) return 13;
    if (dup2(u2, 52) != 52) return 14;
    if (syscall(SYS_close_range, 52U, 53U, CLOSE_RANGE_CLOEXEC) != 0) return 15;
    close(u2);

    /* One non-CLOEXEC fd inherited across fork + execve */
    int k = open(keep_p, O_RDONLY);
    if (k < 0) return 16;
    if (dup2(k, 45) != 45) return 17;
    close(k);

    pid_t pid = fork();
    if (pid < 0) return 18;
    if (pid == 0) {
        char *cargv[] = { argv[0], "fd_inherit_child", (char *)unused_p, (char *)out_p, NULL };
        execv(argv[0], cargv);
        _exit(19);
    }
    close(u1);
    close(50);
    close(u3);
    close(52);
    close(45);
    int st = 0;
    if (waitpid(pid, &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) return 20;
    return 0;
}

static int run_fd_inherit_child(int argc, char **argv) {
    if (argc < 4) return 2;
    const char *unused_p = argv[2];
    const char *out_p = argv[3];
    char buf[64] = {0};
    /* Cloexec fds must be closed (EBADF) */
    if (read(50, buf, 4) >= 0 || read(51, buf, 4) >= 0 || read(52, buf, 4) >= 0) return 30;
    /* Open unused without reading (reuses low fd slot) */
    int u = open(unused_p, O_RDONLY);
    if (u >= 0) close(u);
    /* Read inherited fd 45 */
    ssize_t n = read(45, buf, sizeof(buf) - 1);
    close(45);
    if (n <= 0) return 31;
    write_str(out_p, buf);
    return 0;
}

struct thr_arg {
    int fd;
    const char *unused_p;
    const char *out_p;
    int rc;
};

static void *thr_reader(void *vp) {
    struct thr_arg *a = (struct thr_arg *)vp;
    char buf[64] = {0};
    ssize_t n = read(a->fd, buf, sizeof(buf) - 1);
    close(a->fd);
    /* Reuse same fd number for unused without reading */
    int u = open(a->unused_p, O_RDONLY);
    if (u >= 0) close(u);
    if (n <= 0) {
        a->rc = 40;
        return NULL;
    }
    write_str(a->out_p, buf);
    a->rc = 0;
    return NULL;
}

static int run_clone_files_thread(int argc, char **argv) {
    if (argc < 5) return 2;
    int dec = open(argv[3], O_RDONLY);
    int fd = open(argv[2], O_RDONLY);
    if (dec < 0 || fd < 0) return 10;
    close(dec);
    struct thr_arg arg = { fd, argv[3], argv[4], -1 };
    pthread_t th;
    if (pthread_create(&th, NULL, thr_reader, &arg) != 0) return 11;
    pthread_join(th, NULL);
    return arg.rc;
}

static int run_rename_unlink_detach(int argc, char **argv) {
    if (argc < 6) return 2;
    const char *r_file = argv[2];
    const char *u_file = argv[3];
    const char *good = argv[4];
    const char *out = argv[5];
    char moved[512];
    snprintf(moved, sizeof(moved), "%s.moved", r_file);

    int rf = open(r_file, O_RDONLY);
    if (rf < 0) return 10;
    if (rename(r_file, moved) != 0) return 11;
    char b1[32];
    if (read(rf, b1, sizeof(b1)) <= 0) return 12;
    close(rf);

    int uf = open(u_file, O_RDONLY);
    if (uf < 0) return 13;
    if (unlink(u_file) != 0) return 14;
    if (read(uf, b1, sizeof(b1)) <= 0) return 15;
    close(uf);

    int gf = open(good, O_RDONLY);
    if (gf < 0) return 16;
    ssize_t gn = read(gf, b1, sizeof(b1) - 1);
    close(gf);
    if (gn <= 0) return 17;
    b1[gn] = '\0';
    write_str(out, b1);
    return 0;
}

static int run_read_while_write(int argc, char **argv) {
    if (argc < 5) return 2;
    const char *race_f = argv[2];
    const char *good_f = argv[3];
    const char *out_f = argv[4];

    pid_t wp = fork();
    if (wp < 0) return 10;
    if (wp == 0) {
        char *wargv[] = { "/bin/sh", "-c", "exec 3>\"$1\"; printf 'v1\\n' >&3; sleep 0.12; printf 'v2\\n' >&3; exec 3>&-", "_", (char *)race_f, NULL };
        execv("/bin/sh", wargv);
        _exit(11);
    }
    usleep(30000);
    pid_t rp = fork();
    if (rp < 0) return 12;
    if (rp == 0) {
        char *rargv[] = { argv[0], "rww_reader", (char *)race_f, (char *)good_f, (char *)out_f, NULL };
        execv(argv[0], rargv);
        _exit(13);
    }
    int st1 = 0, st2 = 0;
    waitpid(rp, &st1, 0);
    waitpid(wp, &st2, 0);
    return (WIFEXITED(st1) && WEXITSTATUS(st1) == 0 && WIFEXITED(st2) && WEXITSTATUS(st2) == 0) ? 0 : 14;
}

static int run_rww_reader(int argc, char **argv) {
    if (argc < 5) return 2;
    char buf[64] = {0};
    int f1 = open(argv[2], O_RDONLY);
    if (f1 >= 0) {
        (void)read(f1, buf, sizeof(buf));
        close(f1);
    }
    int f2 = open(argv[3], O_RDONLY);
    if (f2 < 0) return 20;
    ssize_t n = read(f2, buf, sizeof(buf) - 1);
    close(f2);
    if (n <= 0) return 21;
    buf[n] = '\0';
    write_str(argv[4], buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if (strcmp(argv[1], "open_only") == 0) return run_open_only(argc, argv);
    if (strcmp(argv[1], "eof_and_error") == 0) return run_eof_and_error(argc, argv);
    if (strcmp(argv[1], "read_variants") == 0) return run_read_variants(argc, argv);
    if (strcmp(argv[1], "transfer_variants") == 0) return run_transfer_variants(argc, argv);
    if (strcmp(argv[1], "mmap_only") == 0) return run_mmap_only(argc, argv);
    if (strcmp(argv[1], "fd_dup_reuse") == 0) return run_fd_dup_reuse(argc, argv);
    if (strcmp(argv[1], "fd_inherit") == 0) return run_fd_inherit_parent(argc, argv);
    if (strcmp(argv[1], "fd_inherit_child") == 0) return run_fd_inherit_child(argc, argv);
    if (strcmp(argv[1], "clone_files_thread") == 0) return run_clone_files_thread(argc, argv);
    if (strcmp(argv[1], "rename_unlink_detach") == 0) return run_rename_unlink_detach(argc, argv);
    if (strcmp(argv[1], "read_while_write") == 0) return run_read_while_write(argc, argv);
    if (strcmp(argv[1], "rww_reader") == 0) return run_rww_reader(argc, argv);
    return 99;
}
"""


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


def _docker_image_available(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False).returncode == 0


def _ensure_native_bins() -> tuple[Path, Path]:
    if not (PF_TRACE_BIN.is_file() and PF_CLI_BIN.is_file()):
        if shutil.which("gcc") is None:
            pytest.skip("native binaries and gcc unavailable")
        res = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"make failed:\n{res.stdout}\n{res.stderr}"
    return PF_TRACE_BIN, PF_CLI_BIN


@pytest.fixture(scope="module")
def static_c_harness(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if shutil.which("gcc") is None:
        pytest.skip("gcc unavailable")
    d = tmp_path_factory.mktemp("t77_c_harness")
    src = d / "harness.c"
    exe = d / "harness"
    src.write_text(C_HARNESS_SRC, encoding="utf-8")
    res = subprocess.run(
        ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread", "-static", str(src), "-o", str(exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"harness compile failed:\n{res.stderr}"
    return exe


@pytest.fixture
def fuse_workdir() -> Iterator[Path]:
    if not _has_fuse3():
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pf-t77-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _pf_cli(pf_bin: Path, rpc_sock: Path, args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, **{PF_RPC_SOCK_ENV: str(rpc_sock)})
    return subprocess.run([str(pf_bin), *args], cwd=cwd, env=env, capture_output=True, text=True, check=False)


def _artifact_inputs(store: Store, act_id: str, path: str) -> tuple[int | None, dict[str, int]]:
    row = store.db.execute(
        "SELECT exact_causal, input_group FROM pf_activity_writes WHERE act_id = ? AND path = ?",
        (act_id, path),
    ).fetchone()
    assert row is not None, f"missing write row ({act_id}, {path})"
    exact = int(row["exact_causal"]) if row["exact_causal"] is not None else None
    gid = row["input_group"]
    if not gid:
        return exact, {}
    rows = store.db.execute(
        "SELECT input_path, input_version FROM pf_artifact_input_groups "
        "WHERE act_id = ? AND input_group = ? AND input_path != ?",
        (act_id, str(gid), path),
    ).fetchall()
    return exact, {str(r["input_path"]): int(r["input_version"]) for r in rows}


def _observations(store: Store, act_id: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for r in store.db.execute(
        "SELECT path, kind FROM pf_activity_read_observations WHERE act_id = ?",
        (act_id,),
    ).fetchall():
        out.setdefault(str(r["path"]), set()).add(str(r["kind"]))
    return out


# ---------------------------------------------------------------------------
# 1. Python fixture over real FUSE + pf-trace + static C11 pf CLI (R10 core)
# ---------------------------------------------------------------------------


def test_real_stack_python_open_only_vs_real_read_and_cli_staleness(fuse_workdir: Path) -> None:
    pf_trace_bin, pf_cli_bin = _ensure_native_bins()
    seed = fuse_workdir / "seed"
    (seed / "out").mkdir(parents=True)
    (seed / "out" / ".keep").write_text("", encoding="utf-8")
    (seed / "pf.toml").write_text('[derived]\ninclude = ["out/*.dat"]\n', encoding="utf-8")
    (seed / "unused.cfg").write_text("mode=a\n", encoding="utf-8")
    (seed / "data.txt").write_text("payload-v1\n", encoding="utf-8")

    db = fuse_workdir / "pf-state" / "store.sqlite3"
    with Store.initialize(db, seed, origin="t77:py-open-only") as s:
        s.dispatch("w1", worker_id="w1")
    mnt = fuse_workdir / "mnt"

    with tempfile.TemporaryDirectory(prefix="pf-t77-py-", dir="/tmp") as st:
        ctl, rpc = Path(st) / "ctl.sock", Path(st) / "pf.sock"
        with MountedSession(db, "w1", mnt, control_sock=ctl, allow_other=False) as mounted, Store(db) as store:
            runner = ValidationRunner(store, "w1", mnt, boundary=mounted, trace_bin=pf_trace_bin)
            with PfRpcServer(rpc, PfCommandDispatcher(runner)):
                py_code = (
                    "open('unused.cfg').close(); "
                    "open('out/r.dat', 'w').write(open('data.txt').read())"
                )
                scope = runner.recorder.begin_activity(f"python3 -c {py_code!r}", ".")
                tr = run_observed_command(
                    [sys.executable, "-c", py_code],
                    host_trace_path=fuse_workdir / "py.jsonl",
                    trace_bin=pf_trace_bin,
                    cwd=mnt,
                    workspace_root=mnt,
                    budget=TimeoutBudget(command_timeout_sec=20.0),
                )
                assert tr.returncode == 0, tr.stderr.decode("utf-8", "replace")
                assert all(ev.schema_version == PF_TRACE_SCHEMA_VERSION for ev in tr.events)
                act = runner.recorder.finish_activity(
                    scope,
                    observation=tr.observation,
                    events=tr.events,
                    exit_code=0,
                    workspace_root=mnt,
                )

                assert act.read_evidence == "syscall"
                assert sorted(r.path for r in act.reads) == ["data.txt"]
                exact, inputs = _artifact_inputs(store, act.act_id, "out/r.dat")
                assert exact == 1
                assert sorted(inputs) == ["data.txt"]
                assert _observations(store, act.act_id).get("unused.cfg") == {"open"}

                # `pf show` displays exact reads and non-read observation separately.
                show_out = _pf_cli(pf_cli_bin, rpc, ["show", act.act_id], cwd=mnt).stdout
                assert "READS: data.txt@v1" in show_out
                assert "NO READ EDGE: unused.cfg@v1 (open)" in show_out

                # Modifying unused.cfg MUST produce 0 staleness alerts!
                (mnt / "unused.cfg").write_text("mode=b\n", encoding="utf-8")
                assert "STALE ARTIFACTS: none" in _pf_cli(pf_cli_bin, rpc, ["status"], cwd=mnt).stdout
                assert "STALE ARTIFACTS: none" in _pf_cli(pf_cli_bin, rpc, ["impact", "unused.cfg"], cwd=mnt).stdout
                chk0 = json.loads(_pf_cli(pf_cli_bin, rpc, ["check", "--json"], cwd=mnt).stdout)
                assert chk0["fresh"] is True
                assert chk0["stale_artifact_count"] == 0

                # Modifying truly-read data.txt MUST trigger the exact version-aligned alert!
                (mnt / "data.txt").write_text("payload-v2\n", encoding="utf-8")
                st_data = _pf_cli(pf_cli_bin, rpc, ["status"], cwd=mnt).stdout
                imp_data = _pf_cli(pf_cli_bin, rpc, ["impact", "data.txt"], cwd=mnt).stdout
                assert "STALE ARTIFACTS: out/r.dat@~1 (from data.txt@v1, now @~1)" in st_data
                assert "STALE ARTIFACTS: out/r.dat@~1 (from data.txt@v1, now @~1)" in imp_data
                chk1 = json.loads(_pf_cli(pf_cli_bin, rpc, ["check", "--json"], cwd=mnt).stdout)
                assert chk1["stale_artifacts"][0]["producer_read_evidence"] == "syscall"


# ---------------------------------------------------------------------------
# 2. Compiled C fixture over real FUSE + pf-trace + C11 pf CLI covering ALL
#    read/transfer/mmap/FD/rename/unlink/concurrency/external scenarios
# ---------------------------------------------------------------------------


def test_real_stack_c_fixture_syscalls_fd_lifecycle_mmap_concurrency_and_externals(
    fuse_workdir: Path,
    static_c_harness: Path,
) -> None:
    pf_trace_bin, pf_cli_bin = _ensure_native_bins()
    seed = fuse_workdir / "seed"
    (seed / "out").mkdir(parents=True)
    (seed / "out" / ".keep").write_text("", encoding="utf-8")
    (seed / "pf.toml").write_text('[derived]\ninclude = ["out/*.dat"]\n', encoding="utf-8")
    for name, body in {
        "unused.cfg": "decoy=1\n",
        "empty.cfg": "",
        "err.cfg": "err-only\n",
        "f_read.txt": "r1\n",
        "f_pread.txt": "r2\n",
        "f_readv.txt": "r3\n",
        "f_preadv.txt": "r4\n",
        "f_preadv2.txt": "r5\n",
        "f_cfr.txt": "cfr\n",
        "f_sf.txt": "sf\n",
        "f_sp.txt": "sp\n",
        "mapped.bin": "MAP_BYTES\n",
        "real_dup.txt": "dup-real\n",
        "keep_inh.txt": "inh-real\n",
        "thr_shared.txt": "thr-real\n",
        "detach_ren.cfg": "ren-data\n",
        "detach_unl.cfg": "unl-data\n",
        "good.txt": "good-data\n",
        "race.cfg": "race-init\n",
        "live_rw.cfg": "live-v1\n",
        "ext_src.txt": "ext-src-v1\n",
    }.items():
        (seed / name).write_text(body, encoding="utf-8")

    # External read-only file outside workspace + path for external intermediate.
    ext_dir = fuse_workdir / "external"
    ext_dir.mkdir()
    ext_ro = ext_dir / "outside_ro.txt"
    ext_ro.write_text("outside-ro-payload\n", encoding="utf-8")
    ext_mid = ext_dir / "outside_mid.o"

    db = fuse_workdir / "pf-state" / "store.sqlite3"
    with Store.initialize(db, seed, origin="t77:c-matrix") as s:
        s.dispatch("w1", worker_id="w1")
    mnt = fuse_workdir / "mnt"
    traces = fuse_workdir / "traces"
    traces.mkdir()

    def _run_act(
        runner: ValidationRunner,
        name: str,
        argv: list[str],
    ) -> tuple[object, object]:
        scope = runner.recorder.begin_activity(name, ".")
        tr = run_observed_command(
            argv,
            host_trace_path=traces / f"{name}.jsonl",
            trace_bin=pf_trace_bin,
            cwd=mnt,
            workspace_root=mnt,
            budget=TimeoutBudget(command_timeout_sec=25.0),
        )
        assert tr.returncode == 0, f"{name} rc={tr.returncode} stderr={tr.stderr.decode('utf-8', 'replace')}"
        act = runner.recorder.finish_activity(
            scope,
            observation=tr.observation,
            events=tr.events,
            exit_code=0,
            workspace_root=mnt,
        )
        return act, tr

    with tempfile.TemporaryDirectory(prefix="pf-t77-c-", dir="/tmp") as st:
        ctl, rpc = Path(st) / "ctl.sock", Path(st) / "pf.sock"
        with MountedSession(db, "w1", mnt, control_sock=ctl, allow_other=False) as mounted, Store(db) as store:
            runner = ValidationRunner(store, "w1", mnt, boundary=mounted, trace_bin=pf_trace_bin)
            with PfRpcServer(rpc, PfCommandDispatcher(runner)):
                hx = str(static_c_harness)

                # (A) EOF + failed read + real read
                act_eof, _ = _run_act(
                    runner, "eof_err", [hx, "eof_and_error", "empty.cfg", "err.cfg", "good.txt", "out/eof.dat"]
                )
                assert sorted(r.path for r in act_eof.reads) == ["good.txt"]
                ex_eof, in_eof = _artifact_inputs(store, act_eof.act_id, "out/eof.dat")
                assert ex_eof == 1 and sorted(in_eof) == ["good.txt"]
                obs_eof = _observations(store, act_eof.act_id)
                assert "eof" in obs_eof.get("empty.cfg", set())
                assert "error" in obs_eof.get("err.cfg", set())

                # (B) All 5 read syscalls: read, pread64, readv, preadv, preadv2
                act_rv, _ = _run_act(
                    runner,
                    "read_variants",
                    [
                        hx,
                        "read_variants",
                        "f_read.txt",
                        "f_pread.txt",
                        "f_readv.txt",
                        "f_preadv.txt",
                        "f_preadv2.txt",
                        "unused.cfg",
                        "out/rv.dat",
                    ],
                )
                expected_rv = ["f_pread.txt", "f_preadv.txt", "f_preadv2.txt", "f_read.txt", "f_readv.txt"]
                assert sorted(r.path for r in act_rv.reads) == expected_rv
                ex_rv, in_rv = _artifact_inputs(store, act_rv.act_id, "out/rv.dat")
                assert ex_rv == 1 and sorted(in_rv) == expected_rv
                assert "unused.cfg" not in in_rv

                # (C) All 3 transfer syscalls (input side): copy_file_range, sendfile, splice
                act_tv, _ = _run_act(
                    runner,
                    "transfer_variants",
                    [hx, "transfer_variants", "f_cfr.txt", "f_sf.txt", "f_sp.txt", "unused.cfg", "out/tv.dat"],
                )
                expected_tv = ["f_cfr.txt", "f_sf.txt", "f_sp.txt"]
                assert sorted(r.path for r in act_tv.reads) == expected_tv
                ex_tv, in_tv = _artifact_inputs(store, act_tv.act_id, "out/tv.dat")
                assert ex_tv == 1 and sorted(in_tv) == expected_tv
                assert "unused.cfg" not in in_tv

                # (D) mmap alone: 0 exact read edges, partial map observation, exact_causal=0, no payload capture
                act_mm, tr_mm = _run_act(runner, "mmap_only", [hx, "mmap_only", "mapped.bin", "out/mm.dat"])
                assert act_mm.reads == ()
                ex_mm, in_mm = _artifact_inputs(store, act_mm.act_id, "out/mm.dat")
                assert ex_mm == 0 and in_mm == {}
                assert "map" in _observations(store, act_mm.act_id).get("mapped.bin", set())
                raw_mm_jsonl = (traces / "mmap_only.jsonl").read_text(encoding="utf-8")
                assert "MAP_BYTES" not in raw_mm_jsonl  # Never captures file payloads!
                assert any(ev.kind == "map" for ev in tr_mm.events)

                # (E) FD dup / dup2 / dup3 / fcntl(F_DUPFD) / close_range / FD reuse
                act_dup, _ = _run_act(
                    runner, "fd_dup_reuse", [hx, "fd_dup_reuse", "real_dup.txt", "unused.cfg", "out/dup.dat"]
                )
                assert sorted(r.path for r in act_dup.reads) == ["real_dup.txt"]
                ex_dup, in_dup = _artifact_inputs(store, act_dup.act_id, "out/dup.dat")
                assert ex_dup == 1 and sorted(in_dup) == ["real_dup.txt"]

                # (F) O_CLOEXEC (open, F_SETFD, F_DUPFD_CLOEXEC, close_range CLOEXEC) + fork/exec inheritance
                act_inh, _ = _run_act(
                    runner, "fd_inherit", [hx, "fd_inherit", "unused.cfg", "keep_inh.txt", "out/inh.dat"]
                )
                assert sorted(r.path for r in act_inh.reads) == ["keep_inh.txt"]
                ex_inh, in_inh = _artifact_inputs(store, act_inh.act_id, "out/inh.dat")
                assert ex_inh == 1 and sorted(in_inh) == ["keep_inh.txt"]

                # (G) pthread / clone(CLONE_FILES) shared FD table + FD reuse
                act_thr, _ = _run_act(
                    runner, "clone_files", [hx, "clone_files_thread", "thr_shared.txt", "unused.cfg", "out/thr.dat"]
                )
                assert sorted(r.path for r in act_thr.reads) == ["thr_shared.txt"]
                ex_thr, in_thr = _artifact_inputs(store, act_thr.act_id, "out/thr.dat")
                assert ex_thr == 1 and sorted(in_thr) == ["thr_shared.txt"]

                # (H) Rename & unlink between open and read -> unproven partial evidence, exact_causal=0
                act_det, _ = _run_act(
                    runner,
                    "rename_unlink",
                    [hx, "rename_unlink_detach", "detach_ren.cfg", "detach_unl.cfg", "good.txt", "out/det.dat"],
                )
                assert sorted(r.path for r in act_det.reads) == ["good.txt"]
                ex_det, in_det = _artifact_inputs(store, act_det.act_id, "out/det.dat")
                assert ex_det == 0 and sorted(in_det) == ["good.txt"]
                obs_det = _observations(store, act_det.act_id)
                assert "unproven" in obs_det.get("detach_ren.cfg", set())
                assert "unproven" in obs_det.get("detach_unl.cfg", set())

                # (I) Read-while-write concurrency: writer exits after reader -> ambiguous, exact_causal=0
                act_rww, _ = _run_act(
                    runner, "read_while_write", [hx, "read_while_write", "race.cfg", "good.txt", "out/rww.dat"]
                )
                ex_rww, in_rww = _artifact_inputs(store, act_rww.act_id, "out/rww.dat")
                assert ex_rww == 0
                assert "good.txt" in in_rww
                assert "race.cfg" not in in_rww

                # (J) Read-before-same-command-overwrite: binds v1, immediately stale after command!
                act_rbo, _ = _run_act(
                    runner,
                    "read_then_overwrite",
                    [
                        "/bin/sh",
                        "-c",
                        "cat live_rw.cfg > out/rbo.dat && printf 'live-v2\\n' > live_rw.cfg",
                    ],
                )
                ex_rbo, in_rbo = _artifact_inputs(store, act_rbo.act_id, "out/rbo.dat")
                assert ex_rbo == 1 and sorted(in_rbo) == ["live_rw.cfg"]
                st_rbo = _pf_cli(pf_cli_bin, rpc, ["status"], cwd=mnt).stdout
                assert "out/rbo.dat@~1 (from live_rw.cfg@v1, now @~1)" in st_rbo

                # (K) External files: read-only outside file ignored; dynamically written outside file
                # propagates Rule 4 dataflow ONLY when actually read (not when open-only).
                ext_cmd = (
                    f"cat {ext_ro} > /dev/null && "
                    f"cat ext_src.txt > {ext_mid} && "
                    f"cat {ext_mid} > out/ext_used.dat && "
                    f"exec 4<{ext_mid}; exec 4<&-; "
                    f"printf 'independent\\n' > out/ext_unopened.dat"
                )
                act_ext, _ = _run_act(runner, "external_files", ["/bin/sh", "-c", ext_cmd])
                assert sorted(r.path for r in act_ext.reads) == ["ext_src.txt"]
                ex_eu, in_eu = _artifact_inputs(store, act_ext.act_id, "out/ext_used.dat")
                assert ex_eu == 1 and sorted(in_eu) == ["ext_src.txt"]
                ex_e0, in_e0 = _artifact_inputs(store, act_ext.act_id, "out/ext_unopened.dat")
                assert ex_e0 == 1 and in_e0 == {}

                # Verify editing non-exact files (unused.cfg, empty.cfg, err.cfg, mapped.bin)
                # creates ZERO new staleness alerts (only out/rbo.dat from test J is stale).
                (mnt / "unused.cfg").write_text("decoy=2\n", encoding="utf-8")
                (mnt / "empty.cfg").write_text("now-nonempty\n", encoding="utf-8")
                (mnt / "err.cfg").write_text("err-edited\n", encoding="utf-8")
                (mnt / "mapped.bin").write_text("MAP_EDITED\n", encoding="utf-8")
                chk_clean = json.loads(_pf_cli(pf_cli_bin, rpc, ["check", "--json"], cwd=mnt).stdout)
                assert [a["artifact_path"] for a in chk_clean["stale_artifacts"]] == ["out/rbo.dat"]

                # Reconciliation reports `complete=False` on mmap-only out/mm.dat.
                with store.read_transaction():
                    head = int(store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
                    rec_eng = Reconciliation(store, "w1", head)
                    mm_prov = rec_eng.producer_provenance(rec_eng.local("out/mm.dat"), session_hint="w1")
                assert mm_prov["freshness"]["status"] == "unknown"
                assert mm_prov["freshness"]["complete"] is False
                assert mm_prov["freshness"]["read_evidence"] == "syscall"

                # Editing real inputs triggers exact staleness on their matching artifacts!
                (mnt / "f_preadv2.txt").write_text("r5-v2\n", encoding="utf-8")
                (mnt / "f_sp.txt").write_text("sp-v2\n", encoding="utf-8")
                (mnt / "real_dup.txt").write_text("dup-v2\n", encoding="utf-8")
                (mnt / "keep_inh.txt").write_text("inh-v2\n", encoding="utf-8")
                (mnt / "thr_shared.txt").write_text("thr-v2\n", encoding="utf-8")
                (mnt / "ext_src.txt").write_text("ext-src-v2\n", encoding="utf-8")
                chk_hit = json.loads(_pf_cli(pf_cli_bin, rpc, ["check", "--json"], cwd=mnt).stdout)
                stale_paths = {a["artifact_path"] for a in chk_hit["stale_artifacts"]}
                assert {
                    "out/rv.dat",
                    "out/tv.dat",
                    "out/dup.dat",
                    "out/inh.dat",
                    "out/thr.dat",
                    "out/ext_used.dat",
                }.issubset(stale_paths)
                assert "out/mm.dat" not in stale_paths
                assert "out/ext_unopened.dat" not in stale_paths


# ---------------------------------------------------------------------------
# 3. Non-Python BusyBox Docker container (awk + static C fixture) over real
#    allow_other FUSE + static pf-trace + static pf CLI
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _docker_image_available(BUSYBOX_DOCKER_IMAGE), reason="BusyBox Docker image unavailable")
def test_real_stack_no_python_busybox_docker_awk_and_c_fixture(
    fuse_workdir: Path,
    static_c_harness: Path,
) -> None:
    pf_trace_bin, pf_cli_bin = _ensure_native_bins()
    seed = fuse_workdir / "seed"
    (seed / "out").mkdir(parents=True)
    (seed / "out" / ".keep").write_text("", encoding="utf-8")
    (seed / "pf.toml").write_text('[derived]\ninclude = ["out/*.dat"]\n', encoding="utf-8")
    (seed / "unused.cfg").write_text("mode=a\n", encoding="utf-8")
    (seed / "data.txt").write_text("row 10\nrow 20\n", encoding="utf-8")
    (seed / "cfr_in.txt").write_text("from-cfr\n", encoding="utf-8")
    (seed / "sf_in.txt").write_text("from-sf\n", encoding="utf-8")
    (seed / "sp_in.txt").write_text("from-sp\n", encoding="utf-8")

    db = fuse_workdir / "pf-state" / "store.sqlite3"
    with Store.initialize(db, seed, origin="t77:busybox") as s:
        s.dispatch("w1", worker_id="w1")

    mnt = fuse_workdir / "mnt"
    trace_dir = fuse_workdir / "pf-trace"
    trace_dir.mkdir()
    os.chmod(fuse_workdir, 0o755)
    os.chmod(trace_dir, 0o777)

    # Copy static C harness into a readable mountable path.
    harness_copy = fuse_workdir / "t77-harness"
    shutil.copy2(static_c_harness, harness_copy)
    os.chmod(harness_copy, 0o755)

    user_spec = f"{os.getuid()}:{os.getgid()}"
    with tempfile.TemporaryDirectory(prefix="pf-t77-bb-", dir="/tmp") as sock_tmp:
        sock_root = Path(sock_tmp)
        os.chmod(sock_root, 0o755)
        ctl_sock = sock_root / "ctl.sock"
        rpc_dir = sock_root / "rpc"
        rpc_dir.mkdir()
        os.chmod(rpc_dir, 0o777)
        rpc_sock = rpc_dir / "pf.sock"

        docker_prefix = [
            "docker",
            "run",
            "--rm",
            "--user",
            user_spec,
            "-v",
            f"{pf_trace_bin}:{CONTAINER_TRACE_BIN}:ro",
            "-v",
            f"{pf_cli_bin}:{CONTAINER_PF_BIN}:ro",
            "-v",
            f"{harness_copy}:/usr/local/bin/t77-harness:ro",
            "-v",
            f"{trace_dir}:{PF_TRACE_DIR}",
            "-v",
            f"{rpc_dir}:/run/pf-rpc",
            "-v",
            f"{mnt}:/work",
            "-w",
            "/work",
            "-e",
            f"{PF_RPC_SOCK_ENV}=/run/pf-rpc/pf.sock",
            BUSYBOX_DOCKER_IMAGE,
        ]

        with MountedSession(db, "w1", mnt, control_sock=ctl_sock, allow_other=True) as mounted, Store(db) as store:
            # Confirm zero Python runtime inside container.
            no_py = subprocess.run(
                [*docker_prefix, "/bin/sh", "-c", "command -v python3 || command -v python"],
                capture_output=True,
                check=False,
            )
            assert no_py.returncode != 0

            runner = ValidationRunner(store, "w1", mnt, boundary=mounted, trace_bin=pf_trace_bin)
            with PfRpcServer(rpc_sock, PfCommandDispatcher(runner)):
                # 1) awk fixture: open+close unused.cfg via shell fd 3, awk reads data.txt
                awk_cmd = "exec 3<unused.cfg; exec 3<&-; awk '{s+=$2} END {print s}' data.txt > out/awk.dat"
                s1 = runner.recorder.begin_activity(awk_cmd, ".")
                tr1 = run_observed_command(
                    ["/bin/sh", "-c", awk_cmd],
                    host_trace_path=trace_dir / "awk.jsonl",
                    container_trace_path=f"{PF_TRACE_DIR}/awk.jsonl",
                    trace_bin=CONTAINER_TRACE_BIN,
                    exec_prefix=docker_prefix,
                    workspace_root="/work",
                    budget=TimeoutBudget(command_timeout_sec=25.0),
                )
                assert tr1.returncode == 0, tr1.stderr.decode("utf-8", "replace")
                a1 = runner.recorder.finish_activity(
                    s1, observation=tr1.observation, events=tr1.events, exit_code=0, workspace_root="/work"
                )
                assert sorted(r.path for r in a1.reads) == ["data.txt"]
                ex1, in1 = _artifact_inputs(store, a1.act_id, "out/awk.dat")
                assert ex1 == 1 and sorted(in1) == ["data.txt"]

                # 2) Static C fixture inside zero-Python container: transfer syscalls + unused.cfg open-only
                s2 = runner.recorder.begin_activity("t77-harness transfer_variants", ".")
                tr2 = run_observed_command(
                    [
                        "/usr/local/bin/t77-harness",
                        "transfer_variants",
                        "cfr_in.txt",
                        "sf_in.txt",
                        "sp_in.txt",
                        "unused.cfg",
                        "out/c_xfer.dat",
                    ],
                    host_trace_path=trace_dir / "xfer.jsonl",
                    container_trace_path=f"{PF_TRACE_DIR}/xfer.jsonl",
                    trace_bin=CONTAINER_TRACE_BIN,
                    exec_prefix=docker_prefix,
                    workspace_root="/work",
                    budget=TimeoutBudget(command_timeout_sec=25.0),
                )
                assert tr2.returncode == 0, tr2.stderr.decode("utf-8", "replace")
                a2 = runner.recorder.finish_activity(
                    s2, observation=tr2.observation, events=tr2.events, exit_code=0, workspace_root="/work"
                )
                assert sorted(r.path for r in a2.reads) == ["cfr_in.txt", "sf_in.txt", "sp_in.txt"]
                ex2, in2 = _artifact_inputs(store, a2.act_id, "out/c_xfer.dat")
                assert ex2 == 1 and sorted(in2) == ["cfr_in.txt", "sf_in.txt", "sp_in.txt"]

                # Container `pf status` after editing unused.cfg -> ZERO stale alerts!
                (mnt / "unused.cfg").write_text("mode=b\n", encoding="utf-8")
                st_cfg = subprocess.run(
                    [*docker_prefix, CONTAINER_PF_BIN, "status"], capture_output=True, text=True, check=False
                )
                assert st_cfg.returncode == 0, st_cfg.stderr
                assert "STALE ARTIFACTS: none" in st_cfg.stdout

                # Container `pf status` & `pf impact` after editing data.txt & sf_in.txt -> exact alerts!
                (mnt / "data.txt").write_text("row 10\nrow 99\n", encoding="utf-8")
                (mnt / "sf_in.txt").write_text("from-sf-v2\n", encoding="utf-8")
                st_real = subprocess.run(
                    [*docker_prefix, CONTAINER_PF_BIN, "status"], capture_output=True, text=True, check=False
                )
                imp_data = subprocess.run(
                    [*docker_prefix, CONTAINER_PF_BIN, "impact", "data.txt"], capture_output=True, text=True, check=False
                )
                assert "out/awk.dat@~1 (from data.txt@v1, now @~1)" in st_real.stdout
                assert "out/c_xfer.dat@~1 (from sf_in.txt@v1, now @~1)" in st_real.stdout
                assert "out/awk.dat@~1 (from data.txt@v1, now @~1)" in imp_data.stdout
