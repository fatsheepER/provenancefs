#!/usr/bin/env python3
"""Reproducible L1 overhead & completeness benchmark for host RPC CLI execution evidence.

Alternates baseline (`cli_recorder=None`) and instrumented (`CliExecRecorderHub`) trials of
1,000 fixed no-op commands per arm (`git` and `pf`, each exercising its workspace RPC + `board` RPC)
to cancel thermal/cache drift and verify both L1 gates:
1. Accuracy gate: 0 missed, 0 duplicated, 0 misattributed covered requests.
2. Overhead gate: real total median duration increase <= 5% above baseline noise.

Run serially (not concurrently with heavy Docker/CPU workloads):
    uv run python scripts/bench_cli_exec_overhead.py --commands 1000 --trials 5
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    BOARD_RPC_SOCK_ENV,
    PF_ATTEMPT_ENV,
    PF_RPC_SOCK_ENV,
    PF_SESSION_ENV,
    STORE_DB_FILENAME,
    RpcRequestFrame,
)
from pf_core.rpc import PFRpcServer, send_rpc_request
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_runner.board import BoardRpcServer
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    BOARD_PROTOCOL_ENV,
    CLI_EXEC_EVENT_KIND,
    PF_STATE_DIRNAME,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
)
from pf_runner.free_board import FreeCollabBoardService
from pf_runner.git_runtime import (
    GIT_EVENTS_FILENAME,
    GIT_SHIM_MARKER,
    GIT_STATE_DIRNAME,
    GitRpcServer,
)
from pf_runner.host_archive import CliExecRecorderHub
from pf_runner.ledger import collect_session_traceability
from pf_runner.pf_runtime import _LockedDispatcher

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_BUILD_DIR = REPO_ROOT / "native" / "build"
PF_BIN = NATIVE_BUILD_DIR / "pf"
BOARD_BIN = NATIVE_BUILD_DIR / "board"


def _init_git_repo(root: Path) -> tuple[Path, Path, Path]:
    git_state = root / GIT_STATE_DIRNAME
    bare = git_state / "bare.git"
    wt_repo = git_state / "worktrees.git"
    wt_dir = git_state / "worktrees" / "w1"
    bare.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "bench",
        "GIT_AUTHOR_EMAIL": "bench@example.com",
        "GIT_COMMITTER_NAME": "bench",
        "GIT_COMMITTER_EMAIL": "bench@example.com",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    subprocess.run(["git", "init", "--bare", "-b", "main", str(bare)], check=True, env=env, capture_output=True)
    seed = git_state / "_seed"
    seed.mkdir(parents=True, exist_ok=True)
    (seed / "app.py").write_text("X = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main", str(seed)], check=True, env=env, capture_output=True)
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
    wt_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", f"--git-dir={wt_repo}", "worktree", "add", "-b", "worker/w1", str(wt_dir), "origin/main"],
        check=True,
        env=env,
        capture_output=True,
    )
    return bare, wt_repo, wt_dir


def _audit_instrumented_db(
    run_dir: Path,
    *,
    expected_total: int,
    expected_bound_count: int,
    expected_unbound_count: int,
    expected_lid: str,
    expected_cid: str,
    expected_families: dict[str, int],
) -> dict[str, int]:
    db_path = run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME
    with sqlite3.connect(db_path) as con:
        raw_rows = int(
            con.execute("SELECT COUNT(*) FROM events WHERE kind = ?", (CLI_EXEC_EVENT_KIND,)).fetchone()[0]
        )
    tr = collect_session_traceability(db_path, worker_id="w1")
    invs = tr["cli_invocations"]
    unique_count = len(invs)
    duplicated = max(0, raw_rows - unique_count)
    missed = max(0, expected_total - unique_count)
    if tr["cli_calls_by_family"] != expected_families:
        missed += abs(sum(expected_families.values()) - sum((tr["cli_calls_by_family"] or {}).values()))

    misattributed = 0
    bound_seen = 0
    unbound_seen = 0
    for inv in invs:
        if inv["worker_id"] != "w1":
            misattributed += 1
        elif inv["logical_id"] == expected_lid and inv["call_id"] == expected_cid:
            bound_seen += 1
        elif inv["logical_id"] is None and inv["call_id"] is None:
            unbound_seen += 1
        else:
            misattributed += 1
    if bound_seen != expected_bound_count or unbound_seen != expected_unbound_count:
        misattributed += abs(bound_seen - expected_bound_count) + abs(unbound_seen - expected_unbound_count)

    write_failures = int((tr.get("cli_coverage") or {}).get("write_failures") or 0)
    return {
        "expected": expected_total,
        "observed": unique_count,
        "missed": missed,
        "duplicated": duplicated,
        "misattributed": misattributed,
        "write_failures": write_failures,
    }


def _run_git_trial(*, commands: int, instrumented: bool, mode: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="l1-bench-git-") as td:
        root = Path(td)
        bare, wt_repo, wt_dir = _init_git_repo(root)
        board = FreeCollabBoardService(
            root / BOARD_DB_FILENAME,
            run_id="TB4-R3-L1-bench-Git-001",
            worker_ids=["w1"],
        )
        recorder = (
            CliExecRecorderHub(run_dir=root, run_id="TB4-R3-L1-bench-Git-001", worker_ids=("w1",))
            if instrumented
            else None
        )
        git_sock = root / "git.sock"
        board_sock = root / "board.sock"
        git_srv = GitRpcServer(
            git_sock,
            container_workdir="/app",
            events_log_path=root / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME,
            bare_repo_dir=bare,
            git_state_dir=root / GIT_STATE_DIRNAME,
            worktrees_repo_dir=wt_repo,
            run_dir=root,
            cli_recorder=recorder,
        ).start()
        git_srv.register_worker("w1", wt_dir)
        board_srv = BoardRpcServer(
            board,
            board_sock,
            bound_worker_id="w1",
            cli_recorder=recorder,
        ).start()

        git_count = commands // 2
        board_count = commands - git_count
        bound_count = commands // 2
        unbound_count = commands - bound_count
        lid, cid, tok = "lid_bench_git", "call_bench_git", "gcall_bench_1"
        if recorder is not None:
            recorder.bind_call_context("w1", tok, lid, cid)

        bin_dir = root / "bin"
        if mode == "cli":
            bin_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PF_BIN, bin_dir / ".git-rpc")
            shutil.copy2(BOARD_BIN, bin_dir / "board")
            (bin_dir / "git").write_text(
                "#!/bin/sh\n"
                f'exec env PF_RPC_SOCK="{git_sock}" "{bin_dir}/.git-rpc" "{GIT_SHIM_MARKER}" "$@"\n',
                encoding="utf-8",
            )
            os.chmod(bin_dir / "git", 0o755)

        t0 = time.perf_counter()
        try:
            for idx in range(commands):
                use_git = (idx % 2 == 0 and idx // 2 < git_count) or (idx - idx // 2 >= board_count)
                is_bound = idx < bound_count
                att = tok if is_bound else None
                if mode == "cli":
                    env = {
                        **os.environ,
                        "PATH": f"{bin_dir}:/usr/bin:/bin",
                        BOARD_RPC_SOCK_ENV: str(board_sock),
                        BOARD_PROTOCOL_ENV: "free",
                        PF_SESSION_ENV: "w1",
                        "PF_WORKER_ID": "w1",
                    }
                    if att:
                        env[PF_ATTEMPT_ENV] = att
                    else:
                        env.pop(PF_ATTEMPT_ENV, None)
                    argv = [str(bin_dir / "git"), "rev-parse", "--is-inside-work-tree"] if use_git else [str(bin_dir / "board"), "status"]
                    proc = subprocess.run(argv, cwd=str(wt_dir), env=env, capture_output=True, check=False)
                    if proc.returncode != 0:
                        raise RuntimeError(f"Git bench CLI failed (rc={proc.returncode}): {proc.stderr!r}")
                else:
                    if use_git:
                        resp = send_rpc_request(
                            git_sock,
                            RpcRequestFrame(
                                argv=(GIT_SHIM_MARKER, "rev-parse", "--is-inside-work-tree"),
                                cwd="/app",
                                session_id="w1",
                                worker_id="w1",
                                attempt_id=att,
                            ),
                        )
                    else:
                        resp = send_rpc_request(
                            board_sock,
                            RpcRequestFrame(
                                argv=("status",),
                                cwd="/app",
                                session_id="w1",
                                worker_id="w1",
                                attempt_id=att,
                            ),
                        )
                    if resp.exit_code != 0:
                        raise RuntimeError(f"Git bench RPC failed (rc={resp.exit_code}): {resp.stderr!r}")
            if recorder is not None:
                recorder.flush()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            if recorder is not None:
                recorder.unbind_call_context("w1", tok)
            board_srv.close()
            git_srv.close()
            if recorder is not None:
                recorder.close()
            board.close()

        audit = (
            _audit_instrumented_db(
                root,
                expected_total=commands,
                expected_bound_count=bound_count,
                expected_unbound_count=unbound_count,
                expected_lid=lid,
                expected_cid=cid,
                expected_families={"board": board_count, "git": git_count},
            )
            if instrumented
            else None
        )
        return {"elapsed_ms": elapsed_ms, "audit": audit}


def _run_pf_trial(*, commands: int, instrumented: bool, mode: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="l1-bench-pf-") as td:
        root = Path(td)
        seed = root / "seed"
        seed.mkdir()
        (seed / "app.py").write_text("X = 1\n", encoding="utf-8")
        store = Store.initialize(root / PF_STATE_DIRNAME / STORE_DB_FILENAME, seed)
        store.dispatch("w1", worker_id="w1")
        runner = ValidationRunner(store, "w1", seed)

        board = FreeCollabBoardService(
            root / BOARD_DB_FILENAME,
            run_id="TB4-R3-L1-bench-PF-001",
            worker_ids=["w1"],
        )
        recorder = (
            CliExecRecorderHub(run_dir=root, run_id="TB4-R3-L1-bench-PF-001", worker_ids=("w1",))
            if instrumented
            else None
        )
        pf_disp = _LockedDispatcher(PFCliDispatcher(runner), worker_id="w1", cli_recorder=recorder)
        pf_sock = root / "pf.sock"
        board_sock = root / "board.sock"
        pf_srv = PFRpcServer(pf_sock, session_dispatchers={"w1": pf_disp}, sock_mode=0o600).start()
        board_srv = BoardRpcServer(board, board_sock, bound_worker_id="w1", cli_recorder=recorder).start()

        pf_count = commands // 2
        board_count = commands - pf_count
        bound_count = commands // 2
        unbound_count = commands - bound_count
        lid, cid, tok = "lid_bench_pf", "call_bench_pf", "a_bench_1"
        if recorder is not None:
            recorder.bind_call_context("w1", tok, lid, cid)

        t0 = time.perf_counter()
        try:
            for idx in range(commands):
                use_pf = (idx % 2 == 0 and idx // 2 < pf_count) or (idx - idx // 2 >= board_count)
                is_bound = idx < bound_count
                att = tok if is_bound else None
                if mode == "cli":
                    env = {
                        **os.environ,
                        PF_RPC_SOCK_ENV: str(pf_sock),
                        BOARD_RPC_SOCK_ENV: str(board_sock),
                        BOARD_PROTOCOL_ENV: "free",
                        PF_SESSION_ENV: "w1",
                        "PF_WORKER_ID": "w1",
                    }
                    if att:
                        env[PF_ATTEMPT_ENV] = att
                    else:
                        env.pop(PF_ATTEMPT_ENV, None)
                    argv = [str(PF_BIN), "status"] if use_pf else [str(BOARD_BIN), "status"]
                    proc = subprocess.run(argv, cwd=str(seed), env=env, capture_output=True, check=False)
                    if proc.returncode != 0:
                        raise RuntimeError(f"PF bench CLI failed (rc={proc.returncode}): {proc.stderr!r}")
                else:
                    if use_pf:
                        resp = send_rpc_request(
                            pf_sock,
                            RpcRequestFrame(
                                argv=("status",),
                                cwd=".",
                                session_id="w1",
                                worker_id="w1",
                                attempt_id=att,
                            ),
                        )
                    else:
                        resp = send_rpc_request(
                            board_sock,
                            RpcRequestFrame(
                                argv=("status",),
                                cwd=".",
                                session_id="w1",
                                worker_id="w1",
                                attempt_id=att,
                            ),
                        )
                    if resp.exit_code != 0:
                        raise RuntimeError(f"PF bench RPC failed (rc={resp.exit_code}): {resp.stderr!r}")
            if recorder is not None:
                recorder.flush()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            if recorder is not None:
                recorder.unbind_call_context("w1", tok)
            board_srv.close()
            pf_srv.stop()
            if recorder is not None:
                recorder.close()
            board.close()
            store.close()

        audit = (
            _audit_instrumented_db(
                root,
                expected_total=commands,
                expected_bound_count=bound_count,
                expected_unbound_count=unbound_count,
                expected_lid=lid,
                expected_cid=cid,
                expected_families={"board": board_count, "pf": pf_count},
            )
            if instrumented
            else None
        )
        return {"elapsed_ms": elapsed_ms, "audit": audit}


def _summarize_arm(
    arm: str,
    *,
    commands: int,
    trials: int,
    mode: str,
    max_overhead_pct: float,
) -> dict[str, Any]:
    runner_fn = _run_git_trial if arm == "git" else _run_pf_trial
    # Warmup (excluded from timing).
    runner_fn(commands=min(20, commands), instrumented=False, mode=mode)
    runner_fn(commands=min(20, commands), instrumented=True, mode=mode)

    base_ms: list[float] = []
    inst_ms: list[float] = []
    audits: list[dict[str, int]] = []
    for t in range(trials):
        # Alternate A/B vs B/A order across trials to cancel drift.
        order = (False, True) if (t % 2 == 0) else (True, False)
        for inst in order:
            res = runner_fn(commands=commands, instrumented=inst, mode=mode)
            if inst:
                inst_ms.append(res["elapsed_ms"])
                assert res["audit"] is not None
                audits.append(res["audit"])
            else:
                base_ms.append(res["elapsed_ms"])

    med_base = statistics.median(base_ms)
    med_inst = statistics.median(inst_ms)
    increase_pct = ((med_inst - med_base) / med_base) * 100.0 if med_base > 0 else 0.0
    # Baseline noise estimated as normalized MAD (1.4826 * MAD / median * 100%).
    mad_base = statistics.median([abs(x - med_base) for x in base_ms]) if len(base_ms) > 1 else 0.0
    noise_pct = ((1.4826 * mad_base) / med_base) * 100.0 if med_base > 0 else 0.0

    total_missed = sum(a["missed"] for a in audits)
    total_dup = sum(a["duplicated"] for a in audits)
    total_misattr = sum(a["misattributed"] for a in audits)
    total_wf = sum(a["write_failures"] for a in audits)

    accuracy_ok = total_missed == 0 and total_dup == 0 and total_misattr == 0 and total_wf == 0
    overhead_ok = increase_pct <= (max_overhead_pct + noise_pct)
    return {
        "arm": arm,
        "mode": mode,
        "commands_per_trial": commands,
        "trials": trials,
        "baseline_ms": [round(x, 2) for x in base_ms],
        "instrumented_ms": [round(x, 2) for x in inst_ms],
        "baseline_median_ms": round(med_base, 2),
        "instrumented_median_ms": round(med_inst, 2),
        "median_increase_pct": round(increase_pct, 2),
        "baseline_noise_pct": round(noise_pct, 2),
        "effective_gate_pct": round(max_overhead_pct + noise_pct, 2),
        "total_missed": total_missed,
        "total_duplicated": total_dup,
        "total_misattributed": total_misattr,
        "total_write_failures": total_wf,
        "accuracy_gate_pass": accuracy_ok,
        "overhead_gate_pass": overhead_ok,
        "pass": accuracy_ok and overhead_ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark L1 host RPC CLI execution evidence overhead & accuracy.")
    parser.add_argument("--commands", type=int, default=1000, help="Fixed no-op commands per arm per trial (default: 1000)")
    parser.add_argument("--trials", type=int, default=5, help="Alternating baseline/instrumented pairs per arm (default: 5)")
    parser.add_argument("--mode", choices=("rpc", "cli"), default="rpc", help="Execution driver: direct UDS rpc or C11 cli (default: rpc)")
    parser.add_argument("--max-overhead-pct", type=float, default=5.0, help="Allowed median overhead %% above noise (default: 5.0)")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    if args.mode == "cli" and (not PF_BIN.is_file() or not BOARD_BIN.is_file()):
        raise SystemExit(f"Missing native binaries under {NATIVE_BUILD_DIR}; run `make -C native all` first.")

    report: dict[str, Any] = {
        "commands_per_trial": args.commands,
        "trials": args.trials,
        "mode": args.mode,
        "max_overhead_pct": args.max_overhead_pct,
        "arms": {},
    }
    all_pass = True
    for arm in ("git", "pf"):
        arm_res = _summarize_arm(
            arm,
            commands=args.commands,
            trials=args.trials,
            mode=args.mode,
            max_overhead_pct=args.max_overhead_pct,
        )
        report["arms"][arm] = arm_res
        all_pass = all_pass and bool(arm_res["pass"])
        print(
            f"[{arm.upper()}] median: {arm_res['baseline_median_ms']:.1f}ms -> {arm_res['instrumented_median_ms']:.1f}ms "
            f"({arm_res['median_increase_pct']:+.2f}%, noise={arm_res['baseline_noise_pct']:.2f}%, "
            f"gate<={arm_res['effective_gate_pct']:.2f}%) | "
            f"missed={arm_res['total_missed']} dup={arm_res['total_duplicated']} "
            f"misattr={arm_res['total_misattributed']} wf={arm_res['total_write_failures']} | "
            f"{'PASS' if arm_res['pass'] else 'FAIL'}"
        )

    report["overall_pass"] = all_pass
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
