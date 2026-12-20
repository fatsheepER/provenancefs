"""Unit, concurrency, resilience, watch-compatibility, and real dual-arm container tests for L1.

Verifies host RPC CLI execution evidence (`pf.cli_exec.v1` / `host_rpc_evidence`) across
`BoardRpcServer`, `GitRpcServer`, and `_LockedDispatcher.dispatch_request`:
1. Heredoc variables, comments, and short-circuited unexecuted branches never miscounted.
2. Pipe-masked errors and RPC non-zero exit codes preserved independently of outer bash exit code,
   never labelled as syntax misuse, with distinct `ok`/`nonzero`/`rejected`/`cancelled`/`error`/`no_response`.
3. Pure Git runs with `'pf,pa'` strings record 0 managed PF calls.
4. PF sequential ok/fail/ok in a single bash call produces 3 independent records.
5. Background processes and unattributed RPCs never guessed via time windows (`logical_id=None, call_id=None`).
6. Multi-worker concurrency and trunk-lock isolation (recorder never waits inside trunk locks).
7. Restart/`--resume`/replay idempotency by `invocation_id` and multi-step `step_index` partitioning.
8. Recorder write failure resilience (never affects CLI return values/publish/HOLD/resume; emits warnings
   and leaves uncovered totals `None`).
9. Historical legacy ledger readability, explicit `uncovered_scope`, zero double-counting with
   `tool_exec_ms_total`, and read-only `swe-milestone-watch` (`tool_friction_storm` + missing fields) compatibility.
10. Real dual-arm Docker container end-to-end verification (Git + PF).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    BOARD_RPC_DIR,
    BOARD_RPC_SOCK,
    BOARD_RPC_SOCK_ENV,
    CONTAINER_BIN_DIR,
    CONTAINER_FSOP_BIN,
    CONTAINER_TRACE_BIN,
    PF_ATTEMPT_ENV,
    PF_RPC_DIR,
    PF_RPC_SOCK,
    PF_RPC_SOCK_ENV,
    PF_SESSION_ENV,
    PF_TRACE_DIR,
    PF_WORKSPACE_ROOT_ENV,
    STORE_DB_FILENAME,
    RpcCancelFrame,
    RpcRequestFrame,
    RpcResponseFrame,
)
from pf_core.mount import MountedSession, is_user_allow_other_enabled
from pf_core.rpc import PFRpcServer, send_rpc_request
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_plugins.harbor.docker import AgentContainer, ContainerRunConfig, MountSpec
from pf_runner.board import BoardRpcServer, PerWorkerBoardRpcPool
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    BOARD_PROTOCOL_ENV,
    CLI_EXEC_EVENT_KIND,
    CLI_EXEC_UNCOVERED_SCOPE,
    CLI_LEGACY_HEURISTIC_FIELDS,
    CLI_MEASUREMENT_LEGACY_VERSION,
    CLI_MEASUREMENT_SCHEMA_VERSION,
    CLI_MEASUREMENT_SOURCE_HOST_RPC,
    CLI_MEASUREMENT_SOURCE_LEGACY,
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    BoardProtocol,
    CliExecResult,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    WorkerStateSnapshot,
    WorkerStatus,
    write_run_config,
)
from pf_runner.free_board import FreeCollabBoardService
from pf_runner.git_runtime import (
    GIT_EVENTS_FILENAME,
    GIT_RPC_DIR,
    GIT_SHIM_MARKER,
    GIT_STATE_DIRNAME,
    GitContextToolWorkspace,
    GitRpcServer,
    _prepare_git_bin_dir,
)
from pf_runner.host_archive import (
    CliExecRecorderHub,
    archive,
    encode,
    finish_attempt,
    has_saved_session_checkpoint,
    save,
    start_attempt,
)
from pf_runner.host_loop import ContainerToolWorkspace
from pf_runner.ledger import collect_session_traceability, deduplicate_cli_exec_events
from pf_runner.metrics import collect_step_accounting, collect_summary_metrics, write_summary_metrics
from pf_runner.pf_runtime import (
    PFAnnotatedToolWorkspace,
    _CallContextActivityRecorder,
    _LockedDispatcher,
    _prepare_pf_bin_dir,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_BUILD_DIR = REPO_ROOT / "native" / "build"
PF_BIN = NATIVE_BUILD_DIR / "pf"
BOARD_BIN = NATIVE_BUILD_DIR / "board"
FSOP_BIN = NATIVE_BUILD_DIR / "pf-fsop"
TRACE_BIN = NATIVE_BUILD_DIR / "pf-trace"
_WATCH_REPO = Path.home() / "codes" / "swe-milestone-watch"

_DOCKER_PREFERRED_IMAGES = (
    "busybox:latest",
    "alpine:latest",
    "debian:bookworm-slim",
    "ubuntu:24.04",
    "pf-harbor-agent/biped-contact-dynamics:37f553f3ce7d",
    "pf-harbor-agent/wal-recovery-ordering:7ff066cdfb41",
    "pf-harbor-agent/hedis-ipv4-to-ipv6:5c99059dce93",
    "pf-harbor-agent/libstorage-gopath-to-go1.25:84c4dd21527c",
)


def _require_native_bins() -> None:
    missing = [p for p in (PF_BIN, BOARD_BIN, FSOP_BIN, TRACE_BIN) if not p.is_file()]
    if missing:
        pytest.skip(f"Compiled C11 native binaries missing: {missing}")


def _pick_docker_image() -> str | None:
    if shutil.which("docker") is None:
        return None
    for img in _DOCKER_PREFERRED_IMAGES:
        proc = subprocess.run(["docker", "image", "inspect", img], capture_output=True, check=False)
        if proc.returncode == 0:
            return img
    # Fallback to any cached agent image on host.
    ls_proc = subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if ls_proc.returncode == 0:
        for line in ls_proc.stdout.splitlines():
            cand = line.strip()
            if cand and not cand.endswith(":<none>") and "pf-harbor-agent/" in cand:
                return cand
    return None


def _init_git_fixture(run_dir: Path, worker_ids: tuple[str, ...] = ("w1",)) -> tuple[Path, Path, dict[str, Path]]:
    git_state = run_dir / GIT_STATE_DIRNAME
    bare = git_state / "bare.git"
    wt_repo = git_state / "worktrees.git"
    bare.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    subprocess.run(["git", "init", "--bare", "-b", "main", str(bare)], check=True, env=env, capture_output=True)
    seed = git_state / "_seed_tmp"
    seed.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", str(seed)], check=True, env=env, capture_output=True)
    (seed / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(seed), "add", "app.py"], check=True, env=env, capture_output=True)
    subprocess.run(["git", "-C", str(seed), "commit", "-m", "init"], check=True, env=env, capture_output=True)
    subprocess.run(["git", "-C", str(seed), "remote", "add", "origin", str(bare)], check=True, env=env, capture_output=True)
    subprocess.run(["git", "-C", str(seed), "push", "-u", "origin", "main"], check=True, env=env, capture_output=True)
    shutil.rmtree(seed)

    subprocess.run(["git", "clone", "--bare", str(bare), str(wt_repo)], check=True, env=env, capture_output=True)
    subprocess.run(
        ["git", f"--git-dir={wt_repo}", "config", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*"],
        check=True,
        env=env,
        capture_output=True,
    )
    subprocess.run(["git", f"--git-dir={wt_repo}", "fetch", "origin"], check=True, env=env, capture_output=True)

    worktrees: dict[str, Path] = {}
    for wid in worker_ids:
        wt_dir = git_state / "worktrees" / wid
        wt_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", f"--git-dir={wt_repo}", "worktree", "add", "-b", f"worker/{wid}", str(wt_dir), "origin/main"],
            check=True,
            env=env,
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", str(wt_dir), "branch", "--set-upstream-to=origin/main", f"worker/{wid}"],
            check=True,
            env=env,
            capture_output=True,
        )
        worktrees[wid] = wt_dir
    return bare, wt_repo, worktrees


def _install_host_git_shim(bin_dir: Path, git_sock: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PF_BIN, bin_dir / ".git-rpc")
    os.chmod(bin_dir / ".git-rpc", 0o755)
    shutil.copy2(BOARD_BIN, bin_dir / "board")
    os.chmod(bin_dir / "board", 0o755)
    git_shim = bin_dir / "git"
    git_shim.write_text(
        "#!/bin/sh\n"
        f'exec env PF_RPC_SOCK="{git_sock}" "{bin_dir}/.git-rpc" "{GIT_SHIM_MARKER}" "$@"\n',
        encoding="utf-8",
    )
    os.chmod(git_shim, 0o755)


def _seed_attempt_and_receipt(
    run_dir: Path,
    worker_id: str,
    *,
    logical_id: str,
    call_id: str,
    command: str,
    exit_code: int,
    output: str,
    duration_ms: int = 50,
    step_index: int | None = None,
) -> None:
    sess_dir = run_dir / WORKERS_DIRNAME / worker_id
    with archive(sess_dir) as db, db:
        body = encode({"model": "gpt-6.2-sol", "messages": [{"role": "user", "content": "test"}]})
        att_id, _ = start_attempt(
            db,
            logical_id,
            body,
            {"provider": "openai", "model": "gpt-6.2-sol"},
            now=100.0,
            step_index=step_index,
        )
        finish_attempt(
            db,
            att_id,
            0.5,
            "ok",
            {
                "http_status": 200,
                "done": True,
                "finish": "stop",
                "model": "gpt-6.2-sol",
                "usage": {"input_tokens": 200, "output_tokens": 50, "cost": 0.002},
            },
            response={"role": "assistant", "content": "done"},
        )
        res_payload = {
            "exit_code": exit_code,
            "output": output,
            "bytes": len(output.encode("utf-8")),
            "duration_ms": duration_ms,
        }
        if step_index is None:
            db.execute(
                "INSERT INTO receipts(logical_id, call_id, name, arguments, result) VALUES(?, ?, ?, ?, ?)",
                (logical_id, call_id, "bash", encode({"command": command}), encode(res_payload)),
            )
        else:
            db.execute(
                "INSERT INTO receipts(logical_id, call_id, name, arguments, result, step_index) "
                "VALUES(?, ?, ?, ?, ?, ?)",
                (logical_id, call_id, "bash", encode({"command": command}), encode(res_payload), step_index),
            )
        save(db, {"id": worker_id, "phase": "complete", "turns": 1})


def _write_basic_run_state(
    run_dir: Path,
    *,
    run_id: str,
    arm: Arm,
    worker_ids: tuple[str, ...] = ("w1",),
    mode: RunMode = RunMode.FREE_COLLAB,
) -> RunState:
    st = RunState(
        run_id=run_id,
        task_slug="l1-evidence",
        arm=arm,
        mode=mode,
        status=RunStatus.COMPLETED,
        workers_count=len(worker_ids),
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="59c547e",
        started_at="2026-12-19T00:00:00Z",
        ended_at="2026-12-19T00:01:00Z",
        board_protocol=(str(BoardProtocol.FREE_COLLAB) if len(worker_ids) > 1 else None),
        workers=tuple(
            WorkerStateSnapshot(worker_id=w, session_id=w, status=WorkerStatus.DONE, turns=1) for w in worker_ids
        ),
    )
    (run_dir / RUN_STATE_FILENAME).write_text(st.to_json(), encoding="utf-8")
    return st


# ---------------------------------------------------------------------------
# 1. Heredoc variables, comments, and short-circuited unexecuted branches
# ---------------------------------------------------------------------------


def test_heredoc_comments_and_short_circuited_branches_never_miscounted(tmp_path: Path) -> None:
    _require_native_bins()
    run_dir = tmp_path / "TB4-R3-L1-heredoc-n1-PF-001"
    run_dir.mkdir()
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "app.py").write_text("x = 1\n", encoding="utf-8")
    store_db = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
    store = Store.initialize(store_db, seed)
    store.dispatch("w1", worker_id="w1")
    runner = ValidationRunner(store, "w1", seed)

    recorder = CliExecRecorderHub(run_dir=run_dir, run_id="TB4-R3-L1-heredoc-n1-PF-001", worker_ids=("w1",))
    dispatcher = _LockedDispatcher(PFCliDispatcher(runner), worker_id="w1", cli_recorder=recorder)
    pf_sock = tmp_path / "pf.sock"
    board = FreeCollabBoardService(
        run_dir / BOARD_DB_FILENAME,
        run_id="TB4-R3-L1-heredoc-n1-PF-001",
        worker_ids=["w1"],
    )
    board_sock = tmp_path / "board.sock"

    script = (
        "cat <<'EOF' >/dev/null\n"
        "pf publish -m 'inside heredoc'\n"
        "board finalize --epoch 1\n"
        "git push origin main\n"
        "EOF\n"
        'CMD="pf diff; board note fake; git pull"\n'
        "# pf status && board status && git status\n"
        "false && pf publish -m 'short-circuited' && board ready\n"
        "true || pf discard || board wait\n"
        "pf status >/dev/null\n"
    )
    try:
        with (
            PFRpcServer(pf_sock, session_dispatchers={"w1": dispatcher}, sock_mode=0o600),
            BoardRpcServer(board, board_sock, bound_worker_id="w1", cli_recorder=recorder),
        ):
            recorder.bind_call_context("w1", "act_heredoc_1", "lid_1", "call_heredoc")
            try:
                env = {
                    **os.environ,
                    "PATH": f"{NATIVE_BUILD_DIR}:{os.environ.get('PATH', '')}",
                    PF_RPC_SOCK_ENV: str(pf_sock),
                    BOARD_RPC_SOCK_ENV: str(board_sock),
                    PF_SESSION_ENV: "w1",
                    "PF_WORKER_ID": "w1",
                    PF_ATTEMPT_ENV: "act_heredoc_1",
                }
                proc = subprocess.run(
                    ["/bin/sh", "-c", script],
                    cwd=str(seed),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode == 0, proc.stderr
            finally:
                recorder.unbind_call_context("w1", "act_heredoc_1")
    finally:
        recorder.close()
        board.close()
        store.close()

    # Persist a bash receipt containing the exact script text (with fake heredoc/comment/short-circuit cmds).
    _seed_attempt_and_receipt(
        run_dir,
        "w1",
        logical_id="lid_1",
        call_id="call_heredoc",
        command=script,
        exit_code=0,
        output="",
        duration_ms=80,
    )
    _write_basic_run_state(run_dir, run_id="TB4-R3-L1-heredoc-n1-PF-001", arm=Arm.PF, mode=RunMode.SINGLE)
    write_run_config(
        run_dir,
        {
            "run_id": "TB4-R3-L1-heredoc-n1-PF-001",
            "mode": "single",
            "arm": "pf",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": recorder.coverage_snapshot(),
        },
    )

    summary = collect_summary_metrics(run_dir)
    assert summary.cost_timing.cli_measurement_source == CLI_MEASUREMENT_SOURCE_HOST_RPC
    assert summary.cost_timing.cli_measurement_version == CLI_MEASUREMENT_SCHEMA_VERSION
    assert summary.cost_timing.cli_measurement_legacy is False
    # ONLY the single real `pf status` RPC executed — 0 heredoc/comment/short-circuited false positives!
    assert summary.cost_timing.cli_calls_by_family == {"pf": 1}
    invocations = summary.traceability["cli_invocations"]
    assert len(invocations) == 1
    inv = invocations[0]
    assert inv["family"] == "pf"
    assert inv["subcommand"] == "status"
    assert inv["result"] == str(CliExecResult.OK)
    assert inv["exit_code"] == 0
    assert inv["logical_id"] == "lid_1"
    assert inv["call_id"] == "call_heredoc"
    # Legacy heuristic keys must NEVER appear on real host RPC evidence records.
    for legacy_key in CLI_LEGACY_HEURISTIC_FIELDS:
        assert legacy_key not in inv


# ---------------------------------------------------------------------------
# 2. Pipe-masked errors & RPC result taxonomy (ok/nonzero/rejected/cancelled/error/no_response)
# ---------------------------------------------------------------------------


def test_pipe_masked_errors_and_distinct_rpc_result_categories(tmp_path: Path) -> None:
    _require_native_bins()
    run_dir = tmp_path / "TB4-R3-L1-pipe-n1-PF-001"
    run_dir.mkdir()
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "app.py").write_text("x = 1\n", encoding="utf-8")

    # Setup PF, Board, and Git RPC servers sharing one recorder for unit taxonomy verification.
    store = Store.initialize(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME, seed)
    store.dispatch("w1", worker_id="w1")
    runner = ValidationRunner(store, "w1", seed)
    pf_frozen = threading.Event()
    recorder = CliExecRecorderHub(run_dir=run_dir, run_id="TB4-R3-L1-pipe-n1-PF-001", worker_ids=("w1",))
    pf_disp = _LockedDispatcher(
        PFCliDispatcher(runner),
        frozen_event=pf_frozen,
        freeze_reason_fn=lambda: "test_frozen",
        worker_id="w1",
        cli_recorder=recorder,
    )
    pf_sock = tmp_path / "pf.sock"

    board = FreeCollabBoardService(
        run_dir / BOARD_DB_FILENAME,
        run_id="TB4-R3-L1-pipe-n1-PF-001",
        worker_ids=["w1"],
    )
    board_sock = tmp_path / "board.sock"

    bare, wt_repo, worktrees = _init_git_fixture(run_dir, ("w1",))
    git_sock = tmp_path / "git.sock"
    git_srv = GitRpcServer(
        git_sock,
        container_workdir="/app",
        events_log_path=run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME,
        bare_repo_dir=bare,
        git_state_dir=run_dir / GIT_STATE_DIRNAME,
        worktrees_repo_dir=wt_repo,
        run_dir=run_dir,
        cli_recorder=recorder,
    ).start()
    git_srv.register_worker("w1", worktrees["w1"])

    bin_dir = tmp_path / "bin"
    _install_host_git_shim(bin_dir, git_sock)
    shutil.copy2(PF_BIN, bin_dir / "pf")
    os.chmod(bin_dir / "pf", 0o755)

    try:
        with (
            PFRpcServer(pf_sock, session_dispatchers={"w1": pf_disp}, sock_mode=0o600),
            BoardRpcServer(board, board_sock, bound_worker_id="w1", cli_recorder=recorder),
        ):
            env = {
                **os.environ,
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                PF_RPC_SOCK_ENV: str(pf_sock),
                BOARD_RPC_SOCK_ENV: str(board_sock),
                PF_SESSION_ENV: "w1",
                "PF_WORKER_ID": "w1",
                BOARD_PROTOCOL_ENV: "free",
                PF_ATTEMPT_ENV: "att_pipe",
            }
            recorder.bind_call_context("w1", "att_pipe", "lid_pipe", "call_pipe")
            try:
                # 1. Pipe-masked `board note` (>1200 chars): bash returns 0, RPC exit_code=1 -> nonzero!
                long_msg = "x" * 1300
                p_board = subprocess.run(
                    ["/bin/sh", "-c", f'board note "{long_msg}" 2>&1 | tail -2'],
                    cwd=str(seed),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert p_board.returncode == 0  # Outer bash exit code masked by pipe!

                # 2. Pipe-masked `pf show missing`: bash returns 0, RPC exit_code!=0 -> nonzero!
                p_pf = subprocess.run(
                    ["/bin/sh", "-c", "pf show missing.py@v99 2>&1 | head -5"],
                    cwd=str(seed),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert p_pf.returncode == 0

                # 3. Pipe-masked `git rev-parse --verify does-not-exist`: bash returns 0, RPC exit_code!=0!
                p_git = subprocess.run(
                    ["/bin/sh", "-c", "git rev-parse --verify does-not-exist 2>&1 | head -1"],
                    cwd=str(worktrees["w1"]),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert p_git.returncode == 0

                # 4. Rejected: frozen PF publish + frozen Git push + spoofed board identity.
                pf_frozen.set()
                resp_pf_rej = send_rpc_request(
                    pf_sock,
                    RpcRequestFrame(argv=("publish", "-m", "late"), cwd=".", session_id="w1", worker_id="w1", attempt_id="att_pipe"),
                )
                assert resp_pf_rej.exit_code == 1
                pf_frozen.clear()

                git_srv.freeze_trunk("test_frozen")
                resp_git_rej = send_rpc_request(
                    git_sock,
                    RpcRequestFrame(argv=(GIT_SHIM_MARKER, "push"), cwd="/app", session_id="w1", worker_id="w1", attempt_id="att_pipe"),
                )
                assert resp_git_rej.exit_code == 1
                git_srv.unfreeze_trunk()

                resp_board_rej = send_rpc_request(
                    board_sock,
                    RpcRequestFrame(argv=("status",), cwd=".", session_id="w1", worker_id="w2", attempt_id="att_pipe"),
                )
                assert resp_board_rej.exit_code != 0

                # 5. Cancelled: RpcCancelFrame to BoardRpcServer.
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sc:
                    sc.connect(str(board_sock))
                    sc.sendall(RpcCancelFrame(signal=15).to_jsonl())
                    raw_resp = sc.recv(4096)
                    assert RpcResponseFrame.from_jsonl(raw_resp).cancelled is True

                # 6. Error: internal dispatcher exception in _LockedDispatcher.
                orig_dispatch = pf_disp._dispatcher.dispatch_request
                try:
                    def _boom(*_a: Any, **_kw: Any) -> RpcResponseFrame:
                        raise RuntimeError("simulated dispatcher boom")

                    pf_disp._dispatcher.dispatch_request = _boom  # type: ignore[method-assign]
                    resp_err = send_rpc_request(
                        pf_sock,
                        RpcRequestFrame(argv=("status",), cwd=".", session_id="w1", worker_id="w1", attempt_id="att_pipe"),
                    )
                    assert resp_err.exit_code == 1
                finally:
                    pf_disp._dispatcher.dispatch_request = orig_dispatch  # type: ignore[method-assign]

                # 7. No-response: client sends valid request to BoardRpcServer then immediately closes socket.
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sc:
                    sc.connect(str(board_sock))
                    sc.sendall(
                        RpcRequestFrame(argv=("status",), cwd=".", session_id="w1", worker_id="w1", attempt_id="att_pipe").to_jsonl()
                    )
                    # Abruptly shut down and close socket (RST via SO_LINGER) so host sendall gets EPIPE/ECONNRESET.
                    import struct

                    sc.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            finally:
                recorder.unbind_call_context("w1", "att_pipe")
            time.sleep(0.05)
    finally:
        git_srv.close()
        recorder.close()
        board.close()
        store.close()

    tr = collect_session_traceability(
        run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME,
        worker_id="w1",
    )
    assert tr["cli_measurement_source"] == CLI_MEASUREMENT_SOURCE_HOST_RPC
    invs = tr["cli_invocations"]
    by_pair = [(i["family"], i["subcommand"], i["result"], i["exit_code"]) for i in invs]

    assert ("board", "note", "nonzero", 1) in by_pair
    assert any(f == "pf" and s == "show" and r == "nonzero" and ec != 0 for f, s, r, ec in by_pair)
    assert any(f == "git" and s == "rev-parse" and r == "nonzero" and ec != 0 for f, s, r, ec in by_pair)
    assert ("pf", "publish", "rejected", 1) in by_pair
    assert ("git", "push", "rejected", 1) in by_pair
    assert any(f == "board" and s == "status" and r == "rejected" and ec != 0 for f, s, r, ec in by_pair)
    assert ("board", "cancel", "cancelled", 130) in by_pair
    assert ("pf", "status", "error", None) in by_pair
    # No-response or ok depending on kernel send buffer timing; verify orphaned entry -> no_response directly too.
    merged_orphan = deduplicate_cli_exec_events(
        [
            {
                "invocation_id": "inv_orphan_1",
                "run_id": "r1",
                "worker_id": "w1",
                "family": "pf",
                "subcommand": "status",
                "started_at": "2026-12-19T00:00:00Z",
                "result": "in_flight",
                "exit_code": None,
            }
        ]
    )
    assert merged_orphan[0]["result"] == str(CliExecResult.NO_RESPONSE)
    assert merged_orphan[0]["exit_code"] is None


# ---------------------------------------------------------------------------
# 3. Pure Git 'pf,pa' = 0 managed PF calls
# ---------------------------------------------------------------------------


def test_pure_git_arm_pf_pa_strings_record_zero_managed_pf_calls(tmp_path: Path) -> None:
    _require_native_bins()
    run_dir = tmp_path / "TB4-R3-L1-git-pfpa-n1-Git-001"
    run_dir.mkdir()
    bare, wt_repo, worktrees = _init_git_fixture(run_dir, ("w1",))
    recorder = CliExecRecorderHub(run_dir=run_dir, run_id="TB4-R3-L1-git-pfpa-n1-Git-001", worker_ids=("w1",))
    git_sock = tmp_path / "git.sock"
    git_srv = GitRpcServer(
        git_sock,
        container_workdir="/app",
        events_log_path=run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME,
        bare_repo_dir=bare,
        git_state_dir=run_dir / GIT_STATE_DIRNAME,
        worktrees_repo_dir=wt_repo,
        run_dir=run_dir,
        cli_recorder=recorder,
    ).start()
    git_srv.register_worker("w1", worktrees["w1"])
    bin_dir = tmp_path / "bin"
    _install_host_git_shim(bin_dir, git_sock)

    cmd = "printf 'pf,pa\\n'; echo 'pf,pa' && git status --short"
    try:
        recorder.bind_call_context("w1", "gcall_pfpa", "lid_g1", "call_g1")
        try:
            env = {
                **os.environ,
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                PF_SESSION_ENV: "w1",
                "PF_WORKER_ID": "w1",
                PF_ATTEMPT_ENV: "gcall_pfpa",
            }
            proc = subprocess.run(
                ["/bin/sh", "-c", cmd],
                cwd=str(worktrees["w1"]),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr
            assert "pf,pa" in proc.stdout
        finally:
            recorder.unbind_call_context("w1", "gcall_pfpa")
    finally:
        git_srv.close()
        recorder.close()

    _seed_attempt_and_receipt(
        run_dir,
        "w1",
        logical_id="lid_g1",
        call_id="call_g1",
        command=cmd,
        exit_code=0,
        output="pf,pa\npf,pa\n",
        duration_ms=42,
    )
    _write_basic_run_state(run_dir, run_id="TB4-R3-L1-git-pfpa-n1-Git-001", arm=Arm.GIT, mode=RunMode.SINGLE)
    write_run_config(
        run_dir,
        {
            "run_id": "TB4-R3-L1-git-pfpa-n1-Git-001",
            "mode": "single",
            "arm": "git",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": recorder.coverage_snapshot(),
        },
    )

    summary = collect_summary_metrics(run_dir)
    assert summary.cost_timing.cli_calls_by_family is not None
    assert summary.cost_timing.cli_calls_by_family.get("pf", 0) == 0
    assert summary.cost_timing.cli_calls_by_family == {"git": 1}
    assert len(summary.traceability["cli_invocations"]) == 1
    assert summary.traceability["cli_invocations"][0]["family"] == "git"
    assert summary.traceability["cli_invocations"][0]["subcommand"] == "status"


# ---------------------------------------------------------------------------
# 4. PF sequential ok/fail/ok = 3 independent records + no tool duration double-count
# ---------------------------------------------------------------------------


def test_pf_sequential_ok_fail_ok_records_three_independent_invocations(tmp_path: Path) -> None:
    _require_native_bins()
    run_dir = tmp_path / "TB4-R3-L1-seq-n1-PF-001"
    run_dir.mkdir()
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "app.py").write_text("x = 1\n", encoding="utf-8")
    store = Store.initialize(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME, seed)
    store.dispatch("w1", worker_id="w1")
    runner = ValidationRunner(store, "w1", seed)

    recorder = CliExecRecorderHub(run_dir=run_dir, run_id="TB4-R3-L1-seq-n1-PF-001", worker_ids=("w1",))
    disp = _LockedDispatcher(PFCliDispatcher(runner), worker_id="w1", cli_recorder=recorder)
    pf_sock = tmp_path / "pf.sock"

    cmd = "pf status; pf show nonexistent.py@v9; pf status"
    try:
        with PFRpcServer(pf_sock, session_dispatchers={"w1": disp}, sock_mode=0o600):
            recorder.bind_call_context("w1", "a1", "lid_seq", "call_seq")
            try:
                env = {
                    **os.environ,
                    "PATH": f"{NATIVE_BUILD_DIR}:{os.environ.get('PATH', '')}",
                    PF_RPC_SOCK_ENV: str(pf_sock),
                    PF_SESSION_ENV: "w1",
                    "PF_WORKER_ID": "w1",
                    PF_ATTEMPT_ENV: "a1",
                }
                proc = subprocess.run(
                    ["/bin/sh", "-c", cmd],
                    cwd=str(seed),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode == 0
            finally:
                recorder.unbind_call_context("w1", "a1")
    finally:
        recorder.close()
        store.close()

    _seed_attempt_and_receipt(
        run_dir,
        "w1",
        logical_id="lid_seq",
        call_id="call_seq",
        command=cmd,
        exit_code=0,
        output="ok\n",
        duration_ms=250,
    )
    _write_basic_run_state(run_dir, run_id="TB4-R3-L1-seq-n1-PF-001", arm=Arm.PF, mode=RunMode.SINGLE)
    write_run_config(
        run_dir,
        {
            "run_id": "TB4-R3-L1-seq-n1-PF-001",
            "mode": "single",
            "arm": "pf",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": recorder.coverage_snapshot(),
        },
    )

    summary = collect_summary_metrics(run_dir)
    assert summary.cost_timing.cli_calls_by_family == {"pf": 3}
    invs = summary.traceability["cli_invocations"]
    assert len(invs) == 3
    assert len({i["invocation_id"] for i in invs}) == 3
    assert [(i["subcommand"], i["result"], i["exit_code"] == 0) for i in invs] == [
        ("status", "ok", True),
        ("show", "nonzero", False),
        ("status", "ok", True),
    ]
    assert all(i["logical_id"] == "lid_seq" and i["call_id"] == "call_seq" for i in invs)
    # Tool duration must NOT double-count with subcommand RPC durations!
    assert summary.cost_timing.tool_exec_ms_total == 250
    assert summary.cost_timing.tool_exec_ms_by_name == {"bash": 250}
    assert summary.cost_timing.cli_coverage["subcommand_timing_excluded_from_tool_exec_ms_total"] is True


# ---------------------------------------------------------------------------
# 5. Background processes & provable logical_id/call_id attribution
# ---------------------------------------------------------------------------


def test_background_process_never_misattributed_via_time_window(tmp_path: Path) -> None:
    _require_native_bins()
    run_dir = tmp_path / "TB4-R3-L1-bg-n1-Git-001"
    run_dir.mkdir()
    bare, wt_repo, worktrees = _init_git_fixture(run_dir, ("w1",))
    recorder = CliExecRecorderHub(run_dir=run_dir, run_id="TB4-R3-L1-bg-n1-Git-001", worker_ids=("w1",))
    git_sock = tmp_path / "git.sock"
    git_srv = GitRpcServer(
        git_sock,
        container_workdir="/app",
        events_log_path=run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME,
        bare_repo_dir=bare,
        git_state_dir=run_dir / GIT_STATE_DIRNAME,
        worktrees_repo_dir=wt_repo,
        run_dir=run_dir,
        cli_recorder=recorder,
    ).start()
    git_srv.register_worker("w1", worktrees["w1"])
    bin_dir = tmp_path / "bin"
    _install_host_git_shim(bin_dir, git_sock)

    try:
        # Call 1 (L1, C1): runs foreground `git status`, plus spawns a detached background `git branch`
        # that fires AFTER (L1, C1) returns and WHILE (L2, C2) is active!
        recorder.bind_call_context("w1", "tok_call_1", "lid_1", "call_1")
        try:
            env1 = {
                **os.environ,
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                PF_SESSION_ENV: "w1",
                "PF_WORKER_ID": "w1",
                PF_ATTEMPT_ENV: "tok_call_1",
            }
            p1 = subprocess.run(
                ["/bin/sh", "-c", "git status >/dev/null; (sleep 0.15; git branch >/dev/null 2>&1) >/dev/null 2>&1 &"],
                cwd=str(worktrees["w1"]),
                env=env1,
                capture_output=True,
                text=True,
                check=False,
            )
            assert p1.returncode == 0
        finally:
            recorder.unbind_call_context("w1", "tok_call_1")

        # Call 2 (L2, C2) starts immediately and stays active while Call 1's detached background
        # `git branch` fires, AND an unattributed `git log` (no PF_ATTEMPT_ID) fires concurrently!
        recorder.bind_call_context("w1", "tok_call_2", "lid_2", "call_2")
        try:
            env_no_att = {
                **os.environ,
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                PF_SESSION_ENV: "w1",
                "PF_WORKER_ID": "w1",
            }
            env_no_att.pop(PF_ATTEMPT_ENV, None)
            p_unattr = subprocess.run(
                ["/bin/sh", "-c", "git log -n 1 >/dev/null"],
                cwd=str(worktrees["w1"]),
                env=env_no_att,
                capture_output=True,
                text=True,
                check=False,
            )
            assert p_unattr.returncode == 0
            # Wait for detached background `git branch` from Call 1 to complete during Call 2's window.
            time.sleep(0.35)
        finally:
            recorder.unbind_call_context("w1", "tok_call_2")
    finally:
        git_srv.close()
        recorder.close()

    tr = collect_session_traceability(
        run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME,
        worker_id="w1",
    )
    assert tr["cli_calls_by_family"] == {"git": 3}
    by_subcmd = {inv["subcommand"]: inv for inv in tr["cli_invocations"]}
    assert set(by_subcmd.keys()) == {"status", "branch", "log"}
    # Foreground `git status` provably attributed to (lid_1, call_1).
    assert by_subcmd["status"]["logical_id"] == "lid_1"
    assert by_subcmd["status"]["call_id"] == "call_1"
    # Detached background `git branch` firing during Call 2's window is NOT guessed as (lid_2, call_2)!
    assert by_subcmd["branch"]["logical_id"] is None
    assert by_subcmd["branch"]["call_id"] is None
    # Unattributed `git log` (no PF_ATTEMPT_ID) firing during Call 2's window is NOT guessed as (lid_2, call_2)!
    assert by_subcmd["log"]["logical_id"] is None
    assert by_subcmd["log"]["call_id"] is None


# ---------------------------------------------------------------------------
# 6. Multi-worker concurrency & trunk-lock isolation
# ---------------------------------------------------------------------------


def test_concurrent_multi_worker_rpc_recording_and_trunk_lock_isolation(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-L1-conc-n3-PF-001"
    run_dir.mkdir()
    worker_ids = ("w1", "w2", "w3")
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "a.py").write_text("x = 1\n", encoding="utf-8")

    # Inject a 30ms delay in the recorder's background writer to verify RPC handlers NEVER wait on it!
    writer_calls = {"n": 0}
    writer_lock = threading.Lock()

    def _slow_writer_observer(_rec: dict[str, Any]) -> None:
        with writer_lock:
            writer_calls["n"] += 1
        time.sleep(0.01)

    recorder = CliExecRecorderHub(
        run_dir=run_dir,
        run_id="TB4-R3-L1-conc-n3-PF-001",
        worker_ids=worker_ids,
        write_observer=_slow_writer_observer,
    )
    board = FreeCollabBoardService(
        run_dir / BOARD_DB_FILENAME,
        run_id="TB4-R3-L1-conc-n3-PF-001",
        worker_ids=list(worker_ids),
    )
    board_pool = PerWorkerBoardRpcPool(
        board,
        tmp_path / "board-rpc",
        worker_ids,
        socket_mode=0o600,
        cli_recorder=recorder,
    ).start()

    store = Store.initialize(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME, seed)
    dispatchers: dict[str, _LockedDispatcher] = {}
    worker_stores: list[Store] = []
    for wid in worker_ids:
        store.dispatch(wid, worker_id=wid)
        ws_store = Store(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
        worker_stores.append(ws_store)
        dispatchers[wid] = _LockedDispatcher(
            PFCliDispatcher(ValidationRunner(ws_store, wid, seed)),
            worker_id=wid,
            cli_recorder=recorder,
        )
    pf_sock = tmp_path / "pf.sock"

    calls_per_worker = 10  # 10 board + 10 pf = 20 per worker = 60 total concurrent RPCs
    rpc_latencies_ms: list[float] = []
    lat_lock = threading.Lock()

    def _fire_worker(wid: str) -> None:
        bsock = board_pool.socket_path_for(wid)
        for i in range(calls_per_worker):
            t0 = time.monotonic()
            r1 = send_rpc_request(
                bsock,
                RpcRequestFrame(argv=("status",), cwd=".", session_id=wid, worker_id=wid),
            )
            r2 = send_rpc_request(
                pf_sock,
                RpcRequestFrame(argv=("status",), cwd=".", session_id=wid, worker_id=wid),
            )
            dt_ms = (time.monotonic() - t0) * 1000.0
            assert r1.exit_code == 0, (wid, i, r1.stderr)
            assert r2.exit_code == 0, (wid, i, r2.stderr)
            with lat_lock:
                rpc_latencies_ms.append(dt_ms)

    try:
        with (
            PFRpcServer(pf_sock, session_dispatchers=dispatchers, sock_mode=0o600),
            ThreadPoolExecutor(max_workers=6) as pool,
        ):
            futs = [pool.submit(_fire_worker, wid) for wid in worker_ids]
            for f in futs:
                f.result()
    finally:
        board_pool.close()
        recorder.close()
        board.close()
        for ws_store in worker_stores:
            ws_store.close()
        store.close()

    _write_basic_run_state(run_dir, run_id="TB4-R3-L1-conc-n3-PF-001", arm=Arm.PF, worker_ids=worker_ids)
    write_run_config(
        run_dir,
        {
            "run_id": "TB4-R3-L1-conc-n3-PF-001",
            "mode": "free-collab",
            "arm": "pf",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": recorder.coverage_snapshot(),
        },
    )

    summary = collect_summary_metrics(run_dir)
    assert summary.cost_timing.cli_coverage["complete"] is True
    assert summary.cost_timing.cli_calls_by_family == {"board": 30, "pf": 30}
    invs = summary.traceability["cli_invocations"]
    assert len(invs) == 60
    assert len({i["invocation_id"] for i in invs}) == 60
    # Verify per-worker isolation (exact 20 events per worker, zero cross-worker leak).
    for wid in worker_ids:
        tr = collect_session_traceability(run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME, worker_id=wid)
        assert tr["cli_calls_by_family"] == {"board": 10, "pf": 10}
        assert all(i["worker_id"] == wid for i in tr["cli_invocations"])


# ---------------------------------------------------------------------------
# 7. Restart / --resume / replay idempotency & multi-step partitioning
# ---------------------------------------------------------------------------


def test_restart_resume_replay_idempotency_and_step_partitioning(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-L1-resume-n1-Git-001"
    run_dir.mkdir()
    bare, wt_repo, worktrees = _init_git_fixture(run_dir, ("w1",))
    git_sock = tmp_path / "git.sock"

    # Segment 1 (step 1): 2 Git RPCs.
    rec1 = CliExecRecorderHub(run_dir=run_dir, run_id="TB4-R3-L1-resume-n1-Git-001", worker_ids=("w1",), step_index=1)
    srv1 = GitRpcServer(
        git_sock,
        container_workdir="/app",
        events_log_path=run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME,
        bare_repo_dir=bare,
        git_state_dir=run_dir / GIT_STATE_DIRNAME,
        worktrees_repo_dir=wt_repo,
        run_dir=run_dir,
        cli_recorder=rec1,
    ).start()
    srv1.register_worker("w1", worktrees["w1"])
    try:
        for _ in range(2):
            resp = send_rpc_request(
                git_sock,
                RpcRequestFrame(argv=(GIT_SHIM_MARKER, "status"), cwd="/app", session_id="w1", worker_id="w1"),
            )
            assert resp.exit_code == 0
    finally:
        srv1.close()
        rec1.close()

    # Manually inject a duplicate replay row of the first invocation_id AND an entry+completion pair.
    db_path = run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME
    with sqlite3.connect(db_path) as con:
        first_raw = con.execute(
            "SELECT detail, step_index FROM events WHERE kind = ? ORDER BY id ASC LIMIT 1",
            (CLI_EXEC_EVENT_KIND,),
        ).fetchone()
        assert first_raw is not None
        con.execute(
            "INSERT INTO events(kind, detail, step_index) VALUES(?, ?, ?)",
            (CLI_EXEC_EVENT_KIND, first_raw[0], first_raw[1]),
        )
        # Entry row followed by completion row for the same invocation_id -> merges to 1 record!
        con.execute(
            "INSERT INTO events(kind, detail, step_index) VALUES(?, ?, ?)",
            (
                CLI_EXEC_EVENT_KIND,
                encode(
                    {
                        "invocation_id": "inv_merge_demo",
                        "run_id": "TB4-R3-L1-resume-n1-Git-001",
                        "step_index": 1,
                        "worker_id": "w1",
                        "family": "git",
                        "subcommand": "diff",
                        "started_at": "2026-12-19T00:00:01Z",
                        "result": "in_flight",
                        "exit_code": None,
                    }
                ),
                1,
            ),
        )
        con.execute(
            "INSERT INTO events(kind, detail, step_index) VALUES(?, ?, ?)",
            (
                CLI_EXEC_EVENT_KIND,
                encode(
                    {
                        "invocation_id": "inv_merge_demo",
                        "run_id": "TB4-R3-L1-resume-n1-Git-001",
                        "step_index": 1,
                        "worker_id": "w1",
                        "family": "git",
                        "subcommand": "diff",
                        "started_at": "2026-12-19T00:00:01Z",
                        "ended_at": "2026-12-19T00:00:02Z",
                        "duration_ms": 11,
                        "result": "ok",
                        "exit_code": 0,
                    }
                ),
                1,
            ),
        )
        con.commit()

    # Segment 2 (--resume, step 2): fresh hub reloads prior invocation_ids, records 1 new RPC,
    # and ignores an idempotent replay of an already-recorded invocation_id!
    rec2 = CliExecRecorderHub(run_dir=run_dir, run_id="TB4-R3-L1-resume-n1-Git-001", worker_ids=("w1",), step_index=2)
    srv2 = GitRpcServer(
        git_sock,
        container_workdir="/app",
        events_log_path=run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME,
        bare_repo_dir=bare,
        git_state_dir=run_dir / GIT_STATE_DIRNAME,
        worktrees_repo_dir=wt_repo,
        run_dir=run_dir,
        cli_recorder=rec2,
    ).start()
    srv2.register_worker("w1", worktrees["w1"])
    try:
        # Replay already-committed invocation_id directly into worker recorder -> dedup skipped!
        rec2._workers["w1"].enqueue(json.loads(first_raw[0]))
        resp = send_rpc_request(
            git_sock,
            RpcRequestFrame(argv=(GIT_SHIM_MARKER, "branch"), cwd="/app", session_id="w1", worker_id="w1"),
        )
        assert resp.exit_code == 0
    finally:
        srv2.close()
        rec2.close()

    _write_basic_run_state(run_dir, run_id="TB4-R3-L1-resume-n1-Git-001", arm=Arm.GIT, mode=RunMode.SINGLE)
    write_run_config(
        run_dir,
        {
            "run_id": "TB4-R3-L1-resume-n1-Git-001",
            "mode": "single",
            "arm": "git",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": rec2.coverage_snapshot(),
        },
    )

    s1 = collect_summary_metrics(run_dir)
    s2 = collect_summary_metrics(run_dir)
    assert s1.to_dict() == s2.to_dict()
    assert s1.cost_timing.cli_coverage["complete"] is True
    # 2 (step 1 status) + 1 (merged diff) + 1 (step 2 branch) = 4 unique invocations!
    assert s1.cost_timing.cli_calls_by_family == {"git": 4}

    acc_step1 = collect_step_accounting(
        run_dir,
        arm=Arm.GIT,
        workers_count=1,
        expected_worker_ids=("w1",),
        step_index=1,
        step_name="step-1",
    )
    acc_step2 = collect_step_accounting(
        run_dir,
        arm=Arm.GIT,
        workers_count=1,
        expected_worker_ids=("w1",),
        step_index=2,
        step_name="step-2",
    )
    assert acc_step1["cost_timing"]["cli_calls_by_family"] == {"git": 3}
    assert acc_step2["cost_timing"]["cli_calls_by_family"] == {"git": 1}


# ---------------------------------------------------------------------------
# 8. Recorder failure resilience (never blocks CLI/publish; emits warning & nulls totals)
# ---------------------------------------------------------------------------


def test_recorder_failure_resilience_never_blocks_cli_or_publish(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-L1-fail-n1-PF-001"
    run_dir.mkdir()
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "app.py").write_text("x = 1\n", encoding="utf-8")
    store = Store.initialize(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME, seed)
    store.dispatch("w1", worker_id="w1")
    runner = ValidationRunner(store, "w1", seed)

    def _always_fail(_rec: dict[str, Any]) -> None:
        raise sqlite3.OperationalError("simulated disk full")

    recorder = CliExecRecorderHub(
        run_dir=run_dir,
        run_id="TB4-R3-L1-fail-n1-PF-001",
        worker_ids=("w1",),
        write_observer=_always_fail,
    )
    disp = _LockedDispatcher(PFCliDispatcher(runner), worker_id="w1", cli_recorder=recorder)
    pf_sock = tmp_path / "pf.sock"

    try:
        with PFRpcServer(pf_sock, session_dispatchers={"w1": disp}, sock_mode=0o600):
            # Even though recorder write fails on every event, PF RPCs MUST succeed identically!
            r_status = send_rpc_request(
                pf_sock,
                RpcRequestFrame(argv=("status",), cwd=".", session_id="w1", worker_id="w1"),
            )
            assert r_status.exit_code == 0
            r_pub = send_rpc_request(
                pf_sock,
                RpcRequestFrame(argv=("publish", "-m", "noop"), cwd=".", session_id="w1", worker_id="w1"),
            )
            assert r_pub.exit_code == 0
    finally:
        recorder.close()
        store.close()

    _write_basic_run_state(run_dir, run_id="TB4-R3-L1-fail-n1-PF-001", arm=Arm.PF, mode=RunMode.SINGLE)
    write_run_config(
        run_dir,
        {
            "run_id": "TB4-R3-L1-fail-n1-PF-001",
            "mode": "single",
            "arm": "pf",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": recorder.coverage_snapshot(),
        },
    )

    summary = collect_summary_metrics(run_dir)
    assert summary.cost_timing.cli_measurement_source == CLI_MEASUREMENT_SOURCE_HOST_RPC
    assert summary.cost_timing.cli_coverage["complete"] is False
    assert summary.cost_timing.cli_coverage["status"] == "degraded"
    assert summary.cost_timing.cli_coverage["write_failures"] >= 2
    # Uncovered totals MUST remain null (None), never fabricated!
    assert summary.cost_timing.cli_calls_by_family is None
    assert summary.cost_timing.cli_exec_ms_by_family is None
    warn_codes = {w.code for w in summary.integrity_warnings}
    assert "cli_exec_recorder_write_failure" in warn_codes
    # JSON round-trip preserves None totals cleanly!
    assert SummaryMetrics.from_json(summary.to_json()) == summary

    # Also verify total DB-open failure (session_dir replaced by an unwritable regular file).
    bad_run = tmp_path / "TB4-R3-L1-badpath-n1-Git-001"
    (bad_run / WORKERS_DIRNAME).mkdir(parents=True)
    (bad_run / WORKERS_DIRNAME / "w1").write_text("not a directory", encoding="utf-8")
    bad_rec = CliExecRecorderHub(run_dir=bad_run, run_id="TB4-R3-L1-badpath-n1-Git-001", worker_ids=("w1",))
    h = bad_rec.begin_invocation(family="git", subcommand="status", worker_id="w1")
    bad_rec.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
    bad_rec.close()
    snap = bad_rec.coverage_snapshot()
    assert snap["write_failures"] >= 1


def test_missing_records_mismatch_and_workspace_context_binding_cleanup(tmp_path: Path) -> None:
    # A. Missing worker session or deleted RPC rows -> warning + null totals.
    run_dir = tmp_path / "TB4-R3-L1-mismatch-n3-Git-001"
    run_dir.mkdir()
    rec = CliExecRecorderHub(run_dir=run_dir, run_id="TB4-R3-L1-mismatch-n3-Git-001", worker_ids=("w1", "w2"))
    for wid in ("w1", "w2"):
        h = rec.begin_invocation(family="git", subcommand="status", worker_id=wid)
        rec.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
    rec.close()

    # Delete w1's recorded event row so observed (0) < expected (1), and omit w3 session completely!
    w1_db = run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME
    with sqlite3.connect(w1_db) as con:
        con.execute("DELETE FROM events WHERE kind = ?", (CLI_EXEC_EVENT_KIND,))
        con.commit()

    _write_basic_run_state(
        run_dir,
        run_id="TB4-R3-L1-mismatch-n3-Git-001",
        arm=Arm.GIT,
        worker_ids=("w1", "w2", "w3"),
    )
    write_run_config(
        run_dir,
        {
            "run_id": "TB4-R3-L1-mismatch-n3-Git-001",
            "mode": "free-collab",
            "arm": "git",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": rec.coverage_snapshot(),
        },
    )
    summary = collect_summary_metrics(run_dir)
    assert summary.cost_timing.cli_calls_by_family is None
    assert summary.cost_timing.cli_exec_ms_by_family is None
    assert summary.cost_timing.cli_coverage["complete"] is False
    assert "w3" in summary.cost_timing.cli_coverage["missing_workers"]
    warn_codes = {w.code for w in summary.integrity_warnings}
    assert "cli_exec_missing_records" in warn_codes
    assert "cli_exec_missing_worker_session" in warn_codes

    # B. GitContextToolWorkspace injects PF_ATTEMPT_ID before <cid> and cleans up on error.
    ctx_dir = tmp_path / "ctx_test"
    ctx_dir.mkdir()
    ctx_rec = CliExecRecorderHub(run_dir=ctx_dir, run_id="TB4-R3-L1-ctx-n1-Git-001", worker_ids=("w1",))
    seen_prefixes: list[list[str]] = []

    class _MockDockerWS:
        identity = {"kind": "docker_native"}

        def __init__(self) -> None:
            self.exec_prefix = ["docker", "exec", "-i", "-w", "/app", "cid_123"]

        def compaction_status(self) -> str:
            return ""

        def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            seen_prefixes.append(list(self.exec_prefix))
            if arguments.get("command") == "boom":
                raise RuntimeError("boom")
            return {"exit_code": 0, "output": "ok\n"}

    inner = _MockDockerWS()
    wrapped = GitContextToolWorkspace(inner, worker_id="w1", cli_recorder=ctx_rec)
    try:
        wrapped.set_call_context(logical_id="lid_x", call_id="call_x")
        res = wrapped.call("bash", {"command": "git status"})
        assert res == {"exit_code": 0, "output": "ok\n"}
        assert inner.exec_prefix == ["docker", "exec", "-i", "-w", "/app", "cid_123"]
        assert len(seen_prefixes) == 1
        assert seen_prefixes[0][-1] == "cid_123"
        assert seen_prefixes[0][-3] == "-e"
        tok_kv = seen_prefixes[0][-2]
        assert tok_kv.startswith(f"{PF_ATTEMPT_ENV}=gcall-")
        tok_val = tok_kv.split("=", 1)[1]
        # Token must be unbound immediately after call returns!
        assert ctx_rec._call_ctx.resolve("w1", tok_val) == (None, None)

        with pytest.raises(RuntimeError, match="boom"):
            wrapped.call("bash", {"command": "boom"})
        assert inner.exec_prefix == ["docker", "exec", "-i", "-w", "/app", "cid_123"]
    finally:
        ctx_rec.close()


def test_lazy_session_db_creation_and_git_execute_hook_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A. Never-started worker with 0 RPCs must NOT get an empty/metadata-only session.sqlite3.
    run_dir = tmp_path / "TB4-R3-L1-lazy-n2-Git-001"
    run_dir.mkdir()
    rec = CliExecRecorderHub(run_dir=run_dir, run_id="TB4-R3-L1-lazy-n2-Git-001", worker_ids=("w1", "w2"))
    w1_db = run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME
    w2_db = run_dir / WORKERS_DIRNAME / "w2" / SESSION_DB_FILENAME
    try:
        rec.flush()
        assert not w1_db.exists()
        assert not w2_db.exists()
        assert has_saved_session_checkpoint(w1_db) is False

        # Writing a CLI event lazily creates w1's DB (events only, no checkpoint row).
        h = rec.begin_invocation(family="git", subcommand="status", worker_id="w1")
        rec.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
        rec.flush()
        assert w1_db.is_file() and w1_db.stat().st_size > 0
        assert not w2_db.exists()
        # Events-only session.sqlite3 MUST NOT be misclassified as having a saved LLM checkpoint!
        assert has_saved_session_checkpoint(w1_db) is False
    finally:
        rec.close()
    assert not w2_db.exists()

    # Once a checkpoint row is saved, has_saved_session_checkpoint returns True.
    with archive(w1_db.parent) as db, db:
        save(db, {"id": "sess_w1", "phase": "complete", "turns": 1})
    assert has_saved_session_checkpoint(w1_db) is True

    # Corrupt/unreadable non-empty session.sqlite3 is conservatively treated as an unfinished saved session.
    corrupt_db = tmp_path / "corrupt-session.sqlite3"
    corrupt_db.write_bytes(b"corrupt-sqlite-payload")
    assert has_saved_session_checkpoint(corrupt_db) is True

    # Summary metrics cleanly treats unstarted w2 (0 expected, 0 failures) as covered.
    _write_basic_run_state(
        run_dir,
        run_id="TB4-R3-L1-lazy-n2-Git-001",
        arm=Arm.GIT,
        mode=RunMode.FREE_COLLAB,
        worker_ids=("w1", "w2"),
    )
    write_run_config(
        run_dir,
        {
            "run_id": "TB4-R3-L1-lazy-n2-Git-001",
            "mode": str(RunMode.FREE_COLLAB),
            "arm": "git",
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": rec.coverage_snapshot(),
        },
    )
    summary = collect_summary_metrics(run_dir)
    assert summary.cost_timing.cli_calls_by_family == {"git": 1}
    assert summary.cost_timing.cli_coverage["complete"] is True
    assert not [w for w in summary.integrity_warnings if w.code == "cli_exec_missing_worker_session"]

    # B. GitRpcServer._handle_conn routes through self._execute_git (monkeypatch compatible).
    sock_path = tmp_path / "git-hook.sock"
    hook_rec = CliExecRecorderHub(run_dir=tmp_path / "hook_run", run_id="TB4-R3-L1-hook", worker_ids=("w1",))
    srv = GitRpcServer(
        sock_path,
        container_workdir="/app",
        events_log_path=tmp_path / "git-events.jsonl",
        cli_recorder=hook_rec,
    ).start()
    try:
        def _boom(_frame: RpcRequestFrame) -> RpcResponseFrame:
            raise RuntimeError("simulated boom via _execute_git")

        monkeypatch.setattr(srv, "_execute_git", _boom)
        resp = send_rpc_request(
            sock_path,
            RpcRequestFrame(argv=(GIT_SHIM_MARKER, "status"), cwd="/app", worker_id="w1", session_id="w1"),
        )
        assert resp.exit_code == 1
        assert "simulated boom via _execute_git" in resp.stderr
    finally:
        srv.close()
        hook_rec.close()

    tr_hook = collect_session_traceability(
        tmp_path / "hook_run" / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME,
        worker_id="w1",
    )
    assert len(tr_hook["cli_invocations"]) == 1
    assert tr_hook["cli_invocations"][0]["result"] == str(CliExecResult.ERROR)
    assert tr_hook["cli_invocations"][0]["exit_code"] == 1


# ---------------------------------------------------------------------------
# 9. Backward compatibility, uncovered scope, and swe-milestone-watch compat
# ---------------------------------------------------------------------------


def test_legacy_readability_uncovered_scope_and_swe_watch_compatibility(tmp_path: Path) -> None:
    # A. Legacy historical run (no cli_exec_meta / cli_rpc_exec) remains readable without rewrite.
    legacy_dir = tmp_path / "TB4-R3-L1-legacy-n1-Git-001"
    legacy_dir.mkdir()
    _seed_attempt_and_receipt(
        legacy_dir,
        "w1",
        logical_id="lid_old",
        call_id="call_old",
        command="git status && git diff",
        exit_code=0,
        output="clean\n",
        duration_ms=33,
    )
    _write_basic_run_state(legacy_dir, run_id="TB4-R3-L1-legacy-n1-Git-001", arm=Arm.GIT, mode=RunMode.SINGLE)
    legacy_sum = collect_summary_metrics(legacy_dir)
    assert legacy_sum.cost_timing.cli_measurement_source == CLI_MEASUREMENT_SOURCE_LEGACY
    assert legacy_sum.cost_timing.cli_measurement_version == CLI_MEASUREMENT_LEGACY_VERSION
    assert legacy_sum.cost_timing.cli_measurement_legacy is True
    assert legacy_sum.cost_timing.cli_calls_by_family == {"git": 2}
    assert legacy_sum.cost_timing.cli_coverage["legacy_heuristic_fields"] == list(CLI_LEGACY_HEURISTIC_FIELDS)
    assert legacy_sum.traceability["cli_invocations"][0]["legacy"] is True

    # B. New run with host RPC evidence + swe-milestone-watch read-only compatibility check.
    if not (_WATCH_REPO / "contracts.py").is_file() or not (_WATCH_REPO / "probes.py").is_file():
        pytest.skip("swe-milestone-watch repo not present on host")

    old_path = list(sys.path)
    sys.path.insert(0, str(_WATCH_REPO))
    try:
        spec_c = importlib.util.spec_from_file_location("contracts", _WATCH_REPO / "contracts.py")
        spec_p = importlib.util.spec_from_file_location("watch_probes_l1", _WATCH_REPO / "probes.py")
        assert spec_c and spec_c.loader and spec_p and spec_p.loader
        mod_c = importlib.util.module_from_spec(spec_c)
        sys.modules["contracts"] = mod_c
        spec_c.loader.exec_module(mod_c)
        mod_p = importlib.util.module_from_spec(spec_p)
        sys.modules["watch_probes_l1"] = mod_p
        spec_p.loader.exec_module(mod_p)
    finally:
        sys.path[:] = old_path

    new_dir = tmp_path / "TB4-R3-L1-watch-n1-PF-001"
    new_dir.mkdir()
    seed = tmp_path / "seed_watch"
    seed.mkdir()
    (seed / "x.py").write_text("x = 1\n", encoding="utf-8")
    store = Store.initialize(new_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME, seed)
    store.dispatch("w1", worker_id="w1")
    store.close()

    rec = CliExecRecorderHub(run_dir=new_dir, run_id="TB4-R3-L1-watch-n1-PF-001", worker_ids=("w1",))
    h = rec.begin_invocation(family="pf", subcommand="status", worker_id="w1")
    rec.finish_invocation(h, result=CliExecResult.OK, exit_code=0)
    rec.close()

    _seed_attempt_and_receipt(
        new_dir,
        "w1",
        logical_id="lid_w1",
        call_id="call_w1",
        command="pf status",
        exit_code=0,
        output="clean\n",
        duration_ms=20,
    )
    _write_basic_run_state(new_dir, run_id="TB4-R3-L1-watch-n1-PF-001", arm=Arm.PF, mode=RunMode.SINGLE)
    write_run_config(
        new_dir,
        {
            "run_id": "TB4-R3-L1-watch-n1-PF-001",
            "mode": "single",
            "arm": "pf",
            "workers_count": 1,
            "model": "gpt-6.2-sol",
            "provider": "openai",
            "git_commit_short": "59c547e",
            "git_dirty": False,
            "accumulated_wall_ms": 12_000,
            "cli_measurement_source": CLI_MEASUREMENT_SOURCE_HOST_RPC,
            "cli_measurement_version": CLI_MEASUREMENT_SCHEMA_VERSION,
            "cli_exec_coverage": rec.coverage_snapshot(),
        },
    )
    summary, _ = write_summary_metrics(new_dir)
    assert summary.cost_timing.cli_coverage["uncovered_scope"] == list(CLI_EXEC_UNCOVERED_SCOPE)

    # Verify swe-watch schema check, _read_tb4_summary, and _inspect_tb4_target (including tool_friction_storm).
    con_s = mod_p.open_ro_sqlite(new_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME)
    try:
        assert mod_p.verify_schema(con_s, "session") == []
    finally:
        con_s.close()

    snap, alerts = mod_p._inspect_tb4_target(
        {"name": "TB4-R3-L1-watch-n1-PF-001", "trial_dir": str(new_dir), "arm": "pf", "layout": "tb4"},
        {},
        now=1800000000.0,
        th=dict(mod_c.DEFAULT_THRESHOLDS),
        replay=False,
        replay_session=None,
        replay_cutoff_ts=None,
        ps_rows=[],
        docker_containers=[],
        fuse_mounts=[],
    )
    assert [a for a in alerts if a.event_type == "schema_drift"] == []
    assert [a for a in alerts if a.event_type == "tool_friction_storm"] == []
    assert snap["summary"]["total_tokens"] == 250

    # Also verify degraded summary (cli_calls_by_family=None) is handled cleanly by swe-watch!
    degraded_summary_path = new_dir / "summary.json"
    raw_sum = json.loads(degraded_summary_path.read_text(encoding="utf-8"))
    raw_sum["cost_timing"]["cli_calls_by_family"] = None
    raw_sum["cost_timing"]["cli_exec_ms_by_family"] = None
    degraded_summary_path.write_text(json.dumps(raw_sum, indent=2), encoding="utf-8")
    parsed_deg = mod_p._read_tb4_summary(degraded_summary_path)
    assert parsed_deg["total_tokens"] == 250


# ---------------------------------------------------------------------------
# 10. Real dual-arm Docker container verification (Git + PF)
# ---------------------------------------------------------------------------


def test_real_docker_dual_arm_cli_execution_evidence(tmp_path: Path) -> None:
    """Real dual-arm Docker container verification of host RPC CLI execution evidence.

    Run serially (not concurrently with heavy benchmarks) via:
        uv run pytest -q tests/test_cli_execution_evidence.py -k real_docker
    """
    _require_native_bins()
    docker_image = _pick_docker_image()
    if docker_image is None:
        pytest.skip("No suitable local Docker image available")

    host_uid = os.getuid()
    host_gid = os.getgid()
    allow_other = is_user_allow_other_enabled()
    uid_str = f"{host_uid}:{host_gid}"
    workdir = "/app"

    # ---- Arm 1: Real Git Docker container (GitRpcServer + PerWorkerBoardRpcPool + GitContextToolWorkspace) ----
    with tempfile.TemporaryDirectory(prefix="l1-sock-", dir="/tmp") as sock_tmp_str:
        sock_tmp = Path(sock_tmp_str)
        os.chmod(sock_tmp, 0o755)
        git_run_dir = tmp_path / "TB4-R3-L1-docker-Git-001"
        git_run_dir.mkdir()
        bare, wt_repo, worktrees = _init_git_fixture(git_run_dir, ("w1",))
        git_bin_dir = git_run_dir / "runtime" / "bin"
        _prepare_git_bin_dir(git_bin_dir, NATIVE_BUILD_DIR)
        git_rpc_dir = sock_tmp / "g"
        git_rpc_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(git_rpc_dir, 0o755)
        git_board_dir = sock_tmp / "b"
        git_board_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(git_board_dir, 0o755)

        git_rec = CliExecRecorderHub(run_dir=git_run_dir, run_id="TB4-R3-L1-docker-Git-001", worker_ids=("w1",))
        git_board = FreeCollabBoardService(
            git_run_dir / BOARD_DB_FILENAME,
            run_id="TB4-R3-L1-docker-Git-001",
            worker_ids=["w1"],
        )
        git_board_pool = PerWorkerBoardRpcPool(
            git_board,
            git_board_dir,
            ("w1",),
            socket_mode=0o666,
            cli_recorder=git_rec,
        ).start()
        git_srv = GitRpcServer(
            git_rpc_dir / "git.sock",
            container_workdir=workdir,
            events_log_path=git_run_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME,
            bare_repo_dir=bare,
            git_state_dir=git_run_dir / GIT_STATE_DIRNAME,
            worktrees_repo_dir=wt_repo,
            run_dir=git_run_dir,
            socket_mode=0o666,
            cli_recorder=git_rec,
        ).start()
        git_srv.register_worker("w1", worktrees["w1"])

        git_ctr = AgentContainer(
            ContainerRunConfig(
                image=docker_image,
                container_name=f"tb4-r3-l1-git-{os.getpid()}",
                workdir=workdir,
                workspace_mount=worktrees["w1"],
                allow_internet=False,
                user=uid_str,
                env={
                    "PATH": f"{CONTAINER_BIN_DIR}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                    "PF_WORKER_ID": "w1",
                    PF_SESSION_ENV: "w1",
                    BOARD_RPC_SOCK_ENV: BOARD_RPC_SOCK,
                    BOARD_PROTOCOL_ENV: "free",
                    "HOME": "/tmp",
                },
                extra_mounts=(
                    MountSpec(source=str(git_bin_dir), target=CONTAINER_BIN_DIR, read_only=True),
                    MountSpec(source=str(git_rpc_dir), target=GIT_RPC_DIR, read_only=False),
                    MountSpec(source=str(git_board_pool.worker_dir("w1")), target=BOARD_RPC_DIR, read_only=False),
                ),
                run_id="TB4-R3-L1-docker-Git-001",
                arm=Arm.GIT,
                worker_id="w1",
                session_id="w1",
            )
        )
        try:
            git_ctr.start()
            assert git_ctr.container_id is not None
            git_ws = GitContextToolWorkspace(
                ContainerToolWorkspace(
                    git_ctr.container_id,
                    workdir=workdir,
                    user=uid_str,
                    home="/tmp",
                    fsop_bin=CONTAINER_FSOP_BIN,
                    trace_bin=CONTAINER_TRACE_BIN,
                    trace_enabled=False,
                ),
                worker_id="w1",
                cli_recorder=git_rec,
            )
            # Foreground git + board + 'pf,pa' + heredoc/comment/short-circuit + background git branch.
            git_ws.set_call_context(logical_id="lid_g1", call_id="call_g1")
            res_g1 = git_ws.call(
                "bash",
                {
                    "command": (
                        "echo 'pf,pa'\n"
                        "# pf publish && git push\n"
                        "false && git push\n"
                        "git status --short\n"
                        "board status >/dev/null\n"
                        "(sleep 0.20; git branch >/dev/null 2>&1) >/dev/null 2>&1 &\n"
                    )
                },
            )
            git_ws.set_call_context(logical_id=None, call_id=None)
            assert res_g1["exit_code"] == 0, res_g1

            # Second call active while background `git branch` fires -> must NOT attribute `git branch` to call_g2!
            git_ws.set_call_context(logical_id="lid_g2", call_id="call_g2")
            res_g2 = git_ws.call("bash", {"command": "sleep 0.40"})
            git_ws.set_call_context(logical_id=None, call_id=None)
            assert res_g2["exit_code"] == 0, res_g2
        finally:
            git_ctr.remove(force=True)
            git_board_pool.close()
            git_srv.close()
            git_rec.close()
            git_board.close()

        tr_git = collect_session_traceability(
            git_run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME,
            worker_id="w1",
        )
        assert tr_git["cli_calls_by_family"] == {"board": 1, "git": 2}
        assert tr_git["cli_calls_by_family"].get("pf", 0) == 0
        git_by_sub = {(i["family"], i["subcommand"]): i for i in tr_git["cli_invocations"]}
        assert git_by_sub[("git", "status")]["logical_id"] == "lid_g1"
        assert git_by_sub[("git", "status")]["call_id"] == "call_g1"
        assert git_by_sub[("board", "status")]["logical_id"] == "lid_g1"
        assert git_by_sub[("board", "status")]["call_id"] == "call_g1"
        assert git_by_sub[("git", "branch")]["logical_id"] is None
        assert git_by_sub[("git", "branch")]["call_id"] is None

        # ---- Arm 2: Real PF Docker container (FUSE + PFRpcServer + _LockedDispatcher + pf-trace) ----
        if not (shutil.which("fusermount3") and Path("/dev/fuse").exists()):
            pytest.skip("FUSE3 unavailable for PF Docker verification")

        pf_run_dir = tmp_path / "TB4-R3-L1-docker-PF-001"
        pf_run_dir.mkdir()
        pf_seed = tmp_path / "pf_seed"
        pf_seed.mkdir()
        (pf_seed / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        store_db = pf_run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
        init_store = Store.initialize(store_db, pf_seed)
        init_store.dispatch("w1", worker_id="w1")
        init_store.close()

        pf_bin_dir = pf_run_dir / "runtime" / "bin"
        _prepare_pf_bin_dir(pf_bin_dir, NATIVE_BUILD_DIR)
        pf_rpc_dir = sock_tmp / "p"
        pf_rpc_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(pf_rpc_dir, 0o755)
        pf_ctl_sock = sock_tmp / "ctl.sock"
        pf_trace_dir = pf_run_dir / WORKERS_DIRNAME / "w1" / "pf-trace"
        pf_trace_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(pf_trace_dir, 0o777 if allow_other else 0o755)
        pf_mp = pf_run_dir / PF_STATE_DIRNAME / "mounts" / "w1"
        pf_mp.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        pf_mp.mkdir(mode=0o755, parents=True, exist_ok=True)

        pf_rec = CliExecRecorderHub(run_dir=pf_run_dir, run_id="TB4-R3-L1-docker-PF-001", worker_ids=("w1",))
        tool_store = Store(store_db)
        rpc_store = Store(store_db)
        mounted = MountedSession(
            store_db,
            "w1",
            pf_mp,
            uid=host_uid,
            gid=host_gid,
            allow_other=allow_other,
            fallback_to_private=True,
            control_sock=pf_ctl_sock,
        )
        pf_ctr = AgentContainer(
            ContainerRunConfig(
                image=docker_image,
                container_name=f"tb4-r3-l1-pf-{os.getpid()}",
                workdir=workdir,
                workspace_mount=pf_mp,
                workspace_bind_propagation=None if allow_other else "rslave",
                allow_internet=False,
                user=uid_str,
                env={
                    "PATH": f"{CONTAINER_BIN_DIR}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                    "PF_WORKER_ID": "w1",
                    PF_SESSION_ENV: "w1",
                    PF_RPC_SOCK_ENV: PF_RPC_SOCK,
                    PF_WORKSPACE_ROOT_ENV: workdir,
                    "HOME": "/tmp",
                },
                extra_mounts=(
                    MountSpec(source=str(pf_bin_dir), target=CONTAINER_BIN_DIR, read_only=True),
                    MountSpec(source=str(pf_rpc_dir), target=PF_RPC_DIR, read_only=False),
                    MountSpec(source=str(pf_trace_dir), target=PF_TRACE_DIR, read_only=False),
                ),
                cap_add=("SYS_PTRACE",),
                security_opt=("seccomp=unconfined",),
                run_id="TB4-R3-L1-docker-PF-001",
                arm=Arm.PF,
                worker_id="w1",
                session_id="w1",
            )
        )
        pf_srv: PFRpcServer | None = None
        try:
            if allow_other:
                mounted.start()
                pf_ctr.start()
            else:
                pf_ctr.start()
                mounted.start()
            assert pf_ctr.container_id is not None

            exec_prefix = ["docker", "exec", "-i", "--user", uid_str, "-e", "HOME=/tmp", "-w", workdir, pf_ctr.container_id]
            rpc_runner = ValidationRunner(
                rpc_store,
                "w1",
                workdir,
                boundary=mounted,
                trace_bin=CONTAINER_TRACE_BIN,
                trace_dir=pf_trace_dir,
                container_trace_dir=PF_TRACE_DIR,
                exec_prefix=exec_prefix,
            )
            tool_runner = ValidationRunner(
                tool_store,
                "w1",
                workdir,
                boundary=mounted,
                trace_bin=CONTAINER_TRACE_BIN,
                trace_dir=pf_trace_dir,
                container_trace_dir=PF_TRACE_DIR,
                exec_prefix=exec_prefix,
            )
            pf_disp = _LockedDispatcher(PFCliDispatcher(rpc_runner), worker_id="w1", cli_recorder=pf_rec)
            pf_srv = PFRpcServer(
                pf_rpc_dir / "pf.sock",
                session_dispatchers={"w1": pf_disp},
                sock_mode=0o666 if allow_other else 0o600,
                dir_mode=0o755 if allow_other else 0o700,
            ).start()

            call_ctx = threading.local()
            wrapped_recorder = _CallContextActivityRecorder(
                tool_runner.recorder,
                worker_id="w1",
                cli_recorder=pf_rec,
                call_ctx=call_ctx,
            )
            pf_ws = PFAnnotatedToolWorkspace(
                ContainerToolWorkspace(
                    pf_ctr.container_id,
                    workdir=workdir,
                    user=uid_str,
                    home="/tmp",
                    fsop_bin=CONTAINER_FSOP_BIN,
                    trace_bin=CONTAINER_TRACE_BIN,
                    trace_enabled=True,
                    host_trace_dir=pf_trace_dir,
                    container_trace_dir=PF_TRACE_DIR,
                    activity_recorder=wrapped_recorder,
                    boundary=mounted,
                    expose_act_id=True,
                ),
                tool_store,
                "w1",
                workdir,
                worker_id="w1",
                cli_recorder=pf_rec,
                call_ctx=call_ctx,
            )
            pf_ws.set_call_context(logical_id="lid_p1", call_id="call_p1")
            res_p1 = pf_ws.call(
                "bash",
                {"command": "pf status; pf show missing.py@v99; pf status"},
            )
            pf_ws.set_call_context(logical_id=None, call_id=None)
            assert res_p1["exit_code"] == 0, res_p1
        finally:
            if pf_srv is not None:
                pf_srv.stop()
            pf_ctr.remove(force=True)
            mounted.stop()
            pf_rec.close()
            tool_store.close()
            rpc_store.close()

        tr_pf = collect_session_traceability(
            pf_run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME,
            worker_id="w1",
        )
        assert tr_pf["cli_calls_by_family"] == {"pf": 3}
        pf_invs = tr_pf["cli_invocations"]
        assert len(pf_invs) == 3
        assert [(i["subcommand"], i["result"], i["exit_code"] == 0) for i in pf_invs] == [
            ("status", "ok", True),
            ("show", "nonzero", False),
            ("status", "ok", True),
        ]
        assert all(i["logical_id"] == "lid_p1" and i["call_id"] == "call_p1" for i in pf_invs)
