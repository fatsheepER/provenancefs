"""Comprehensive acceptance & regression suite for TB4-R3-2.1 (free-collab communication board).

Covers NOTE-531 §5 test matrix items owned by TB4-R3-2.1 plus card verification requirements:
- T-01: Dual-mode isolation, legacy subcommand hiding, AXI stdout/exit codes, static ELF / ldd.
- T-02: Lossless detection & recovery of frozen historical `pf.board.v1` databases (copy-only).
- T-03: Anti-implicit-ready invariants & complete explicit member/global state machine transitions.
- T-19: Anti-spoofing enforcement via per-worker authenticated RPC sockets (`--worker`, env, raw RPC).
- Idempotency, lost-wakeup Defenses 1 & 2, truncation/unread gap tracking, concurrent `board ready`
  race (20 barrier rounds), concurrent wakeups (<200ms), all-waiting single-nudge & bounded cap,
  verifier isolation/reassignment, B-line step transitions, `metrics.py` dual-mode aggregation,
  and real Python-less BusyBox Docker container end-to-end execution.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import sqlite3
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from pf_core.contracts import BOARD_RPC_DIR, CONTAINER_BIN_DIR, RPC_SCHEMA_VERSION
from pf_runner.board import (
    BoardError,
    BoardRpcServer,
    BoardService,
    FinalizeGateResult,
    FreeBoardError,
    FreeCollabBoardService,
    PerWorkerBoardRpcPool,
    detect_board_protocol,
    dispatch_board_cli,
    load_collaboration_metrics,
    open_board_service,
    resolve_board_protocol_for_resume,
)
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    BOARD_SCHEMA_VERSION,
    BOARD_SCHEMA_VERSION_V2,
    RUN_STATE_FILENAME,
    RUNNER_REQUIRED_TABLES,
    Arm,
    BoardGlobalPhase,
    BoardProtocol,
    MemberLogicalState,
    RunMode,
    RunState,
    RunStatus,
)
from pf_runner.metrics import collect_summary_metrics
from tests.review_helpers import deliver_review

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
BUILD_DIR = NATIVE_DIR / "build"
BOARD_BIN = BUILD_DIR / "board"
PYTHONLESS_IMAGE = "swe-milestone-preflight/busybox:1.37.0"
HISTORICAL_V1_RUN_DIR = REPO_ROOT / "runs" / "TB4-R2-3.2-PF-010"


def _has_docker_image(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    proc = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


@pytest.fixture(scope="module")
def built_board_binary() -> Path:
    proc = subprocess.run(
        ["make", "-C", str(NATIVE_DIR), "build/board"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"make failed:\n{proc.stdout}\n{proc.stderr}"
    assert BOARD_BIN.is_file()
    return BOARD_BIN


def _run_c11_board(
    board_bin: Path,
    sock_path: Path | None,
    argv: list[str],
    *,
    worker_id: str | None = None,
    protocol: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if sock_path is not None:
        env["PF_BOARD_SOCK"] = str(sock_path)
    else:
        env.pop("PF_BOARD_SOCK", None)
    if worker_id is not None:
        env["PF_WORKER_ID"] = worker_id
    else:
        env.pop("PF_WORKER_ID", None)
    if protocol is not None:
        env["PF_BOARD_PROTOCOL"] = protocol
    else:
        env.pop("PF_BOARD_PROTOCOL", None)
    return subprocess.run(
        [str(board_bin), *argv],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _send_raw_rpc(sock_path: Path, frame: dict[str, Any]) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5.0)
        s.connect(str(sock_path))
        s.sendall((json.dumps(frame) + "\n").encode("utf-8"))
        buf = bytearray()
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
    return json.loads(buf.decode("utf-8"))


# ---------------------------------------------------------------------------
# T-01: Schema contract, dual-mode command hiding, AXI errors, static ELF
# ---------------------------------------------------------------------------


def test_t01_free_board_schema_command_hiding_axi_and_static_elf(
    tmp_path: Path, built_board_binary: Path
) -> None:
    # 1. Verify static ELF & zero dynamic library dependencies.
    file_out = subprocess.run(["file", str(built_board_binary)], capture_output=True, text=True, check=True).stdout
    assert "ELF" in file_out and "statically linked" in file_out
    ldd_proc = subprocess.run(["ldd", str(built_board_binary)], capture_output=True, text=True, check=False)
    combined_ldd = (ldd_proc.stdout + ldd_proc.stderr).lower()
    assert ldd_proc.returncode != 0 or "not a dynamic executable" in combined_ldd or "statically linked" in combined_ldd
    assert ".so" not in combined_ldd

    # Zero-RPC `--version` fast path.
    for flag in ("-v", "-V", "--version"):
        vp = _run_c11_board(built_board_binary, None, [flag])
        assert vp.returncode == 0
        assert vp.stdout.strip() == "0.2.0"

    db_path = tmp_path / BOARD_DB_FILENAME
    rpc_root = tmp_path / "board-rpc"

    with (
        FreeCollabBoardService(db_path, worker_ids=("w1", "w2", "w3"), initial_trunk_version="pub:0") as board,
        PerWorkerBoardRpcPool(board, rpc_root, ("w1", "w2", "w3")) as pool,
    ):
        # Verify exact RUNNER_REQUIRED_TABLES["board_v2"] compliance and zero `tasks` table.
        conn = sqlite3.connect(str(db_path))
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            assert "tasks" not in tables, f"pf.board.v2 must never create dead `tasks` table: {tables}"
            for tbl, req_cols in RUNNER_REQUIRED_TABLES["board_v2"].items():
                assert tbl in tables
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
                assert req_cols.issubset(cols)
            sv = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]
            pm = conn.execute("SELECT value FROM meta WHERE key='protocol_mode'").fetchone()[0]
            assert sv == BOARD_SCHEMA_VERSION_V2
            assert pm == str(BoardProtocol.FREE_COLLAB)
        finally:
            conn.close()

        # Unbound RPC server construction is structurally rejected for v2.
        with pytest.raises(ValueError, match="bound_worker_id"):
            BoardRpcServer(board, tmp_path / "unbound.sock")

        w1_sock = pool.socket_path_for("w1")

        # Bare `board` and `board --json` default to `status` (AXI Content-First).
        bare = _run_c11_board(built_board_binary, w1_sock, [], worker_id="w1", protocol="free")
        assert bare.returncode == 0, bare.stdout + bare.stderr
        assert "phase: running (step 1," in bare.stdout
        assert "members[3]{worker_id,state,trunk,note}:" in bare.stdout

        bare_json = _run_c11_board(built_board_binary, w1_sock, ["--json"], worker_id="w1", protocol="free")
        assert bare_json.returncode == 0
        bj = json.loads(bare_json.stdout)
        assert bj["schema_version"] == BOARD_SCHEMA_VERSION_V2
        assert bj["global_phase"] == "running"
        assert len(bj["members"]) == 3

        # Help via live host RPC & offline default contains ZERO legacy claim-board terms.
        for sock_arg in (w1_sock, None):
            for hargv in (["--help"], ["status", "--help"], ["note", "--help"], ["wait", "--help"], ["ready", "--help"], ["wake", "--help"], ["finalize", "--help"]):
                hp = _run_c11_board(built_board_binary, sock_arg, hargv, worker_id="w1")
                assert hp.returncode == 0, hp.stdout + hp.stderr
                assert "usage:" in hp.stdout
                for forbidden in ("claim", "release", "[INTEGRATION]", "board post", "board done", "board cancel"):
                    assert forbidden not in hp.stdout, f"legacy term {forbidden!r} leaked in {hargv}: {hp.stdout}"

        # All legacy claim-board subcommands rejected with exit 2 + unknown_subcommand.
        for legacy_cmd in ("list", "show", "post", "claim", "done", "cancel", "release"):
            proc = _run_c11_board(built_board_binary, w1_sock, [legacy_cmd, "--json"], worker_id="w1")
            assert proc.returncode == 2, f"{legacy_cmd} unexpectedly returned {proc.returncode}: {proc.stdout}"
            err = json.loads(proc.stdout)
            assert err["error_code"] == "unknown_subcommand"
            assert "status, note, wait, ready, wake, finalize" in err["help"]
            assert "claim" not in err["help"]

        # Attachment flags strictly rejected across all mutation subcommands (exit 2).
        for argv in (
            ["note", "hi", "--file", "/etc/hosts", "--json"],
            ["note", "hi", "-a", "foo.txt", "--json"],
            ["wait", "--attach", "x", "--json"],
            ["ready", "-f", "y", "--json"],
            ["wake", "w2", "-m", "check", "--attachment", "z", "--json"],
            ["finalize", "--epoch", "1", "--file", "out.bin", "--json"],
        ):
            proc = _run_c11_board(built_board_binary, w1_sock, argv, worker_id="w1")
            assert proc.returncode == 2, f"{argv} expected exit 2, got {proc.returncode}: {proc.stdout}"
            assert json.loads(proc.stdout)["error_code"] == "attachments_forbidden"

        # Unknown flags fail loud with inline valid flags (exit 2).
        uf = _run_c11_board(built_board_binary, w1_sock, ["status", "--bogus", "1"], worker_id="w1")
        assert uf.returncode == 2
        assert "error: unknown flag --bogus for `status`" in uf.stdout
        assert "help: valid flags for `status`:" in uf.stdout


# ---------------------------------------------------------------------------
# T-02: Historical `pf.board.v1` detection, zero-block resume & lossless guard
# ---------------------------------------------------------------------------


def test_t02_legacy_v1_detection_lossless_recovery_and_cross_guards(
    tmp_path: Path, built_board_binary: Path
) -> None:
    # Build a representative legacy v1 DB and also test a copy of a real frozen run if present.
    v1_db = tmp_path / "legacy_v1" / BOARD_DB_FILENAME
    with BoardService(v1_db) as legacy:
        t1, _ = legacy.post_task("Legacy task 1", desc="Keep intact", worker_id="w1")
        legacy.claim_task(t1.id, worker_id="w1")
        legacy.post_note("Legacy broadcast", worker_id="w2")

    # 1. Read-only protocol detection & zero-block `--resume` drift warning.
    proto, source = detect_board_protocol(v1_db)
    assert proto == BoardProtocol.CLAIM_BOARD
    assert source == "board_db_v1"

    resolved, warnings = resolve_board_protocol_for_resume(
        v1_db,
        explicit_mode=RunMode.FREE_COLLAB,
    )
    assert resolved == BoardProtocol.CLAIM_BOARD
    assert len(warnings) == 1
    assert warnings[0].code == "board_protocol_drift"

    # 2. Cross-protocol guards prevent destructive mutation in both directions.
    with pytest.raises(FreeBoardError) as exc_v2:
        FreeCollabBoardService(v1_db)
    assert exc_v2.value.code == "board_protocol_mismatch"

    v2_db = tmp_path / "free_v2" / BOARD_DB_FILENAME
    with FreeCollabBoardService(v2_db, worker_ids=("w1", "w2", "w3")):
        pass
    with pytest.raises(BoardError) as exc_v1:
        BoardService(v2_db)
    assert exc_v1.value.code == "board_protocol_mismatch"

    # 3. `open_board_service` routes legacy DB to `BoardService` without mutating schema_version.
    reopened = open_board_service(v1_db)
    assert isinstance(reopened, BoardService)
    try:
        sock = tmp_path / "legacy.sock"
        with BoardRpcServer(reopened, sock):
            # Bare C11 `board` against legacy server still resolves to `list`!
            bare = _run_c11_board(built_board_binary, sock, ["--json"], worker_id="w1")
            assert bare.returncode == 0, bare.stdout + bare.stderr
            payload = json.loads(bare.stdout)
            assert payload["schema_version"] == BOARD_SCHEMA_VERSION
            assert len(payload["tasks"]) == 1
            assert payload["tasks"][0]["id"] == "t1"
            assert payload["tasks"][0]["claimed_by"] == "w1"
            # Live `--help` from legacy server still exposes legacy commands.
            lhelp = _run_c11_board(built_board_binary, sock, ["--help"], worker_id="w1")
            assert lhelp.returncode == 0
            assert "claim" in lhelp.stdout
    finally:
        reopened.close()

    # 4. Copy-only regression against real historical frozen run TB4-R2-3.2-PF-010 (if present on host).
    real_v1 = HISTORICAL_V1_RUN_DIR / BOARD_DB_FILENAME
    if real_v1.is_file():
        copy_dir = tmp_path / "frozen_copy"
        copy_dir.mkdir()
        for suffix in ("", "-wal", "-shm"):
            src = Path(str(real_v1) + suffix)
            if src.is_file():
                shutil.copyfile(src, copy_dir / (BOARD_DB_FILENAME + suffix))
        copied_db = copy_dir / BOARD_DB_FILENAME
        p_real, src_real = detect_board_protocol(copied_db)
        assert p_real == BoardProtocol.CLAIM_BOARD
        assert src_real == "board_db_v1"

        before_conn = sqlite3.connect(str(copied_db))
        before_tasks = before_conn.execute("SELECT id, status, claimed_by FROM tasks ORDER BY seq").fetchall()
        before_conn.close()
        assert len(before_tasks) > 0

        svc = open_board_service(copied_db)
        assert isinstance(svc, BoardService)
        try:
            after_tasks = [(t.id, str(t.status), t.claimed_by) for t in svc.list_tasks(limit=100)]
            assert after_tasks == before_tasks
        finally:
            svc.close()

        # Schema version remains pf.board.v1 (never overwritten to v2).
        check_conn = sqlite3.connect(str(copied_db))
        assert check_conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == BOARD_SCHEMA_VERSION
        check_conn.close()


# ---------------------------------------------------------------------------
# T-19: Anti-spoofing (per-worker authenticated sockets reject impersonation)
# ---------------------------------------------------------------------------


def test_t19_anti_spoofing_rejects_flag_env_and_raw_rpc_impersonation(
    tmp_path: Path, built_board_binary: Path
) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    rpc_root = tmp_path / "board-rpc"

    with (
        FreeCollabBoardService(db_path, worker_ids=("w1", "w2", "w3"), initial_trunk_version="pub:3") as board,
        PerWorkerBoardRpcPool(board, rpc_root, ("w1", "w2", "w3")) as pool,
    ):
        w1_sock = pool.socket_path_for("w1")
        w2_sock = pool.socket_path_for("w2")
        w3_sock = pool.socket_path_for("w3")

        # 1. `--worker w2` on w1's socket rejected for ready/wake/finalize (both with & without PF_BOARD_PROTOCOL).
        for proto_env in (None, "free"):
            for argv in (
                ["--worker", "w2", "ready", "--json"],
                ["ready", "--worker=w2", "--json"],
                ["wake", "w3", "--worker", "w2", "-m", "spoof", "--json"],
                ["finalize", "--worker", "w2", "--epoch", "1", "--json"],
            ):
                proc = _run_c11_board(built_board_binary, w1_sock, argv, worker_id="w1", protocol=proto_env)
                assert proc.returncode == 2, f"expected exit 2 for {argv} (env={proto_env}): {proc.stdout}"
                assert json.loads(proc.stdout)["error_code"] == "worker_override_forbidden"
        assert board.get_member("w2").state == MemberLogicalState.WORKING  # type: ignore[union-attr]

        # 2. Spoofed `PF_WORKER_ID=w2` sent over w1's socket rejected with exit 1 (`worker_identity_mismatch`).
        for argv in (
            ["ready", "-m", "spoofed ready", "--json"],
            ["wake", "w3", "-m", "spoofed wake", "--json"],
            ["finalize", "--epoch", "1", "--json"],
            ["note", "spoofed note", "--json"],
        ):
            proc = _run_c11_board(built_board_binary, w1_sock, argv, worker_id="w2", protocol="free")
            assert proc.returncode == 1, f"expected exit 1 for spoofed env on {argv}: {proc.stdout}"
            err = json.loads(proc.stdout)
            assert err["error_code"] == "worker_identity_mismatch"
            assert err["authenticated_worker"] == "w1"
            assert err["claimed_worker"] == "w2"
        assert board.get_member("w2").state == MemberLogicalState.WORKING  # type: ignore[union-attr]
        assert board.get_member("w1").state == MemberLogicalState.WORKING  # type: ignore[union-attr]

        # 3. Bring board to VERIFYING with w2 as the active verifier, then attempt raw JSONL spoofing over w1's socket.
        assert _run_c11_board(built_board_binary, w1_sock, ["ready", "--json"], worker_id="w1").returncode == 0
        assert _run_c11_board(built_board_binary, w3_sock, ["ready", "--json"], worker_id="w3").returncode == 0
        r2 = _run_c11_board(built_board_binary, w2_sock, ["ready", "--json"], worker_id="w2")
        assert r2.returncode == 0
        assert json.loads(r2.stdout)["role"] == "verifier"
        assert json.loads(r2.stdout)["acceptance_epoch"] == 1

        # Raw RPC frame sent to w1's socket claiming worker_id="w2" to finalize epoch 1 MUST FAIL!
        raw_resp = _send_raw_rpc(
            w1_sock,
            {
                "schema_version": RPC_SCHEMA_VERSION,
                "argv": ["finalize", "--epoch", "1", "--json"],
                "cwd": "/app",
                "worker_id": "w2",
            },
        )
        assert raw_resp["exit_code"] == 1
        assert json.loads(raw_resp["stdout"])["error_code"] == "worker_identity_mismatch"
        assert not board.is_finalized()

        # Even omitting worker_id on w1's socket binds strictly to w1 (who is not the verifier!).
        raw_no_wid = _send_raw_rpc(
            w1_sock,
            {
                "schema_version": RPC_SCHEMA_VERSION,
                "argv": ["finalize", "--epoch", "1", "--json"],
                "cwd": "/app",
            },
        )
        assert raw_no_wid["exit_code"] == 1
        assert json.loads(raw_no_wid["stdout"])["error_code"] == "not_verifier"
        assert not board.is_finalized()

        # Legitimate w2 connection finalizes epoch 1 cleanly.
        ok_fin = _run_c11_board(
            built_board_binary, w2_sock, ["finalize", "--epoch", "1", "-m", "Verified", "--json"], worker_id="w2"
        )
        assert ok_fin.returncode == 0
        assert board.is_finalized()


# ---------------------------------------------------------------------------
# T-03 + State transitions, idempotency, revocations, isolation & step switch
# ---------------------------------------------------------------------------


def test_t03_state_machine_idempotency_revocations_isolation_and_steps(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    current_trunk = ["pub:1"]
    in_flight: list[dict[str, Any]] = []
    frozen_calls: list[tuple[str, str]] = []
    gate_releases: list[int] = []

    def _acquire_gate() -> FinalizeGateResult:
        if in_flight:
            return FinalizeGateResult(acquired=False, active_writers=tuple(in_flight))
        return FinalizeGateResult(acquired=True, trunk_version=current_trunk[0])

    with FreeCollabBoardService(
        db_path,
        worker_ids=("w1", "w2", "w3"),
        run_id="TB4-R3-2.1-test-001",
        initial_trunk_version="pub:1",
        get_trunk_version_fn=lambda: current_trunk[0],
        get_in_flight_writes_fn=lambda: tuple(in_flight),
        acquire_finalize_gate_fn=_acquire_gate,
        release_finalize_gate_fn=lambda: gate_releases.append(1),
        freeze_trunk_fn=lambda reason, ver: frozen_calls.append((reason, ver)),
        require_review_ready=True,
    ) as board:
        # Anti-implicit-ready: status/notes/waits never mark any member READY.
        board.status_snapshot(worker_id="w1")
        board.post_note("Starting exploration", worker_id="w1")
        assert all(m.state == MemberLogicalState.WORKING for m in board.list_members())

        # `board ready` idempotency for non-verifier.
        r1 = board.declare_ready("w1", summary="Part A done")
        assert r1["role"] == "parked" and r1["already_ready"] is False
        r1_dup = board.declare_ready("w1", summary="Part A done (updated)")
        assert r1_dup["already_ready"] is True
        assert board.get_member("w1").ready_note == "Part A done (updated)"  # type: ignore[union-attr]

        # In-flight write defers VERIFYING even when all members become READY.
        in_flight.append({"worker_id": "w2", "op": "publish"})
        r2 = board.declare_ready("w2", summary="Part B")
        assert r2["role"] == "parked"
        r3 = board.declare_ready("w3", summary="Part C")
        assert r3["role"] == "parked" and r3["waiting_inflight_writes"] is True
        assert board.summary().global_phase == BoardGlobalPhase.RUNNING

        # Draining in-flight writes assigns epoch 1 to last_ready_worker (w3) at latest trunk!
        in_flight.clear()
        current_trunk[0] = "pub:2"
        ep1 = board.on_trunk_writes_drained("pub:2")
        assert ep1 is not None and ep1.epoch == 1 and ep1.verifier_id == "w3" and ep1.bound_trunk_version == "pub:2"
        assert board.get_member("w3").state == MemberLogicalState.VERIFYING  # type: ignore[union-attr]

        # Idempotent `board ready` by active verifier returns current epoch without incrementing.
        r3_again = board.declare_ready("w3")
        assert r3_again["role"] == "verifier" and r3_again["already_verifying"] is True and r3_again["acceptance_epoch"] == 1

        # Missing --epoch rejected (exit 2); review not ready rejected (exit 1) without revoking epoch 1.
        no_ep = dispatch_board_cli(board, ["finalize", "--json"], worker_id="w3")
        assert no_ep.exit_code == 2 and json.loads(no_ep.stdout)["error_code"] == "missing_epoch"

        not_ready_rev = dispatch_board_cli(board, ["finalize", "--epoch", "1", "--json"], worker_id="w3")
        assert not_ready_rev.exit_code == 1
        assert json.loads(not_ready_rev.stdout)["error_code"] == "review_view_not_ready"
        assert len(gate_releases) == 1
        assert board.summary().acceptance_epoch == 1 and board.summary().global_phase == BoardGlobalPhase.VERIFYING

        # Stale epoch rejected WITHOUT revoking active epoch 1.
        stale_ep = dispatch_board_cli(board, ["finalize", "--epoch", "99", "--json"], worker_id="w3")
        assert stale_ep.exit_code == 1 and json.loads(stale_ep.stdout)["error_code"] == "stale_acceptance_epoch"
        assert board.summary().global_phase == BoardGlobalPhase.VERIFYING

        # In-flight write during VERIFYING blocks finalize immediately WITHOUT freezing trunk or revoking epoch 1.
        in_flight.append({"worker_id": "w1", "op": "publish"})
        if_err = dispatch_board_cli(board, ["finalize", "--epoch", "1", "--json"], worker_id="w3")
        assert if_err.exit_code == 1
        if_payload = json.loads(if_err.stdout)
        assert if_payload["error_code"] == "in_flight_writes_active"
        assert if_payload["active_writers"] == ["w1"]
        assert frozen_calls == []
        assert board.summary().global_phase == BoardGlobalPhase.VERIFYING
        in_flight.clear()

        # Revocation #1: `board wake` immediately revokes epoch 1 -> RUNNING.
        wk = board.wake_members("w3", "w1", reason="Fix edge case")
        assert wk["revoked_epoch"] == 1
        assert wk["woken_workers"] == ["w1"]
        assert board.summary().global_phase == BoardGlobalPhase.RUNNING
        assert board.get_member("w1").state == MemberLogicalState.WORKING  # type: ignore[union-attr]
        assert board.get_member("w3").state == MemberLogicalState.WORKING  # type: ignore[union-attr]
        assert board.get_member("w2").state == MemberLogicalState.READY  # type: ignore[union-attr]

        # Idempotent `wake` on already-WORKING target returns already_working=True (exit 0).
        wk_dup = board.wake_members("w3", "w1", reason="Follow-up note")
        assert wk_dup["already_working"] is True

        # Re-ready -> epoch 2 assigned to w1; then Revocation #2: verifier self-publish revokes epoch 2, keeps peers READY.
        board.declare_ready("w3")
        ep2_res = board.declare_ready("w1")
        assert ep2_res["role"] == "verifier" and ep2_res["acceptance_epoch"] == 2
        current_trunk[0] = "pub:3"
        pub_res = board.record_trunk_publish("w1", "pub:3", summary="Verifier hotfix")
        assert pub_res["revoked_epoch"] == 2
        assert board.get_member("w1").state == MemberLogicalState.WORKING  # type: ignore[union-attr]
        assert board.get_member("w2").state == MemberLogicalState.READY  # type: ignore[union-attr]
        assert board.get_member("w3").state == MemberLogicalState.READY  # type: ignore[union-attr]

        # w1 re-ready -> epoch 3 at pub:3; then Revocation #3: verifier w1 isolated -> survivor w3 reassigned epoch 4!
        ep3_res = board.declare_ready("w1")
        assert ep3_res["role"] == "verifier" and ep3_res["acceptance_epoch"] == 3 and ep3_res["bound_trunk_version"] == "pub:3"
        iso = board.isolate_member(
            "w1",
            "container_oom",
            last_published_trunk="pub:3",
            unpublished_draft_count=2,
            unpublished_draft_preview=("src/a.py", "tests/b.py"),
        )
        assert iso["revoked_epoch"] == 3
        assert iso["all_isolated"] is False
        assert iso["reassigned_verifier"] == "w3"
        assert iso["new_acceptance_epoch"] == 4
        assert board.get_member("w1").state == MemberLogicalState.ISOLATED  # type: ignore[union-attr]
        assert board.get_member("w3").state == MemberLogicalState.VERIFYING  # type: ignore[union-attr]
        assert board.summary().degraded is True

        # Isolated worker cannot post notes, wait, ready, or wake.
        for bad_argv in (["note", "hi"], ["wait"], ["ready"], ["wake", "w2", "-m", "hi"]):
            r_iso = dispatch_board_cli(board, [*bad_argv, "--json"], worker_id="w1")
            assert r_iso.exit_code == 1 and json.loads(r_iso.stdout)["error_code"] == "worker_isolated"

        # Prepare review view + persist prompt for epoch 4 -> finalize succeeds and freezes trunk ONCE.
        board.set_review_view_ready(4, review_dir="/review/4", manifest_digest="sha256:abc123")
        deliver_review(board, 4)
        fin_ok = dispatch_board_cli(board, ["finalize", "--epoch", "4", "-m", "Verified pub:3", "--json"], worker_id="w3")
        assert fin_ok.exit_code == 0, fin_ok.stdout
        fin_data = json.loads(fin_ok.stdout)
        assert fin_data["finalized"] is True and fin_data["already_finalized"] is False and fin_data["acceptance_epoch"] == 4
        assert frozen_calls == [("board_finalized", "pub:3")]

        # Idempotent duplicate finalize by same verifier on same epoch returns exit 0 without re-freezing!
        fin_dup = dispatch_board_cli(board, ["finalize", "--epoch", "4", "-m", "Retry", "--json"], worker_id="w3")
        assert fin_dup.exit_code == 0
        assert json.loads(fin_dup.stdout)["already_finalized"] is True
        assert len(frozen_calls) == 1

        # B-line `open_next_step(2)` advances epoch floor, resets survivors to WORKING, keeps w1 ISOLATED!
        step2 = board.open_next_step(2, step_name="step-2-repro", trunk_version="pub:3")
        assert step2["step_index"] == 2
        assert step2["acceptance_epoch_floor"] == 5
        assert not board.is_finalized()
        assert board.get_member("w1").state == MemberLogicalState.ISOLATED  # type: ignore[union-attr]
        assert board.get_member("w2").state == MemberLogicalState.WORKING  # type: ignore[union-attr]
        assert board.get_member("w3").state == MemberLogicalState.WORKING  # type: ignore[union-attr]

        # Old step-1 epoch 4 is permanently rejected in step 2.
        cross_step = dispatch_board_cli(board, ["finalize", "--epoch", "4", "--json"], worker_id="w3")
        assert cross_step.exit_code == 1

        # Isolating all remaining survivors leaves board NOT finalized (`all_isolated=True`).
        board.isolate_member("w2", "oom")
        iso_last = board.isolate_member("w3", "oom")
        assert iso_last["all_isolated"] is True
        assert not board.is_finalized()

    # Reopen persisted `pf.board.v2` DB (simulating `--resume`) -> exact logical states preserved without reset!
    with open_board_service(db_path, worker_ids=("w1", "w2", "w3")) as reopened:
        assert isinstance(reopened, FreeCollabBoardService)
        assert reopened.summary().step_index == 2
        assert reopened.summary().degraded is True
        assert reopened.summary().acceptance_epoch == 5
        assert all(m.state == MemberLogicalState.ISOLATED for m in reopened.list_members())

    # Verify trunk_version_changed during finalize revokes epoch and releases finalize gate.
    drift_db = tmp_path / "drift" / BOARD_DB_FILENAME
    drift_trunk = ["pub:10"]
    drift_releases: list[int] = []
    with FreeCollabBoardService(
        drift_db,
        worker_ids=("w1", "w2"),
        initial_trunk_version="pub:10",
        get_trunk_version_fn=lambda: drift_trunk[0],
        acquire_finalize_gate_fn=lambda: FinalizeGateResult(acquired=True, trunk_version=drift_trunk[0]),
        release_finalize_gate_fn=lambda: drift_releases.append(1),
    ) as dboard:
        dboard.declare_ready("w1")
        ev = dboard.declare_ready("w2")
        assert ev["role"] == "verifier" and ev["acceptance_epoch"] == 1
        drift_trunk[0] = "pub:11"
        drift_res = dispatch_board_cli(dboard, ["finalize", "--epoch", "1", "--json"], worker_id="w2")
        assert drift_res.exit_code == 1
        assert json.loads(drift_res.stdout)["error_code"] == "trunk_version_changed"
        assert len(drift_releases) == 1
        assert dboard.summary().global_phase == BoardGlobalPhase.RUNNING
        assert dboard.get_member("w2").state == MemberLogicalState.WORKING  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Concurrency: Lost-wakeup Defenses 1 & 2, truncation gaps, concurrent ready & wake
# ---------------------------------------------------------------------------


def test_lost_wakeup_defenses_truncation_gaps_and_all_waiting_cap(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    with FreeCollabBoardService(
        db_path,
        worker_ids=("w1", "w2", "w3"),
        max_all_waiting_nudges=3,
    ) as board:
        # Publish 12 notes (including 1 long >200 char note) from w1 -> test truncation & unread gaps.
        long_body = "LONG_BODY_" + ("x" * 260) + "_END_MARKER"
        seqs: list[int] = []
        for idx in range(1, 13):
            body = long_body if idx == 11 else f"note-{idx}"
            seqs.append(board.post_note(body, worker_id="w1").event_seq)

        # Default `board status` returns oldest 10 unacked notes in ASC order without truncating
        # valid notes (<= 1200 chars), and does NOT auto-ack `last_acked_seq`.
        st = board.status_snapshot(worker_id="w2")
        assert st["notes_shown"] == 10
        assert st["notes_total"] == 12
        assert [n["seq"] for n in st["notes"]] == seqs[:10]
        assert st["delivered_event_seqs"] == seqs[:10]
        assert st["truncated_seqs"] == []
        assert st["has_more_unread"] is True
        assert st["has_more"] is True
        assert st["unread_count"] == 12
        assert st["earliest_unread_seq"] == seqs[0]
        assert board.get_member("w2").last_acked_seq == 0  # type: ignore[union-attr]

        # Negative or future `--since` returns exit 2.
        neg_w = dispatch_board_cli(board, ["wait", "--since", "-1", "--json"], worker_id="w2")
        assert neg_w.exit_code == 2 and json.loads(neg_w.stdout)["error_code"] == "invalid_since_seq"
        fut_w = dispatch_board_cli(board, ["wait", "--since", "99999", "--json"], worker_id="w2")
        assert fut_w.exit_code == 2 and json.loads(fut_w.stdout)["error_code"] == "invalid_since_seq"

        # Passing ahead `--since` cannot skip unread gap (min(since, last_acked_seq) == 0);
        # delivers batch 1 (first 10) with full bodies.
        w_batch1 = board.register_wait("w2", reason="wait test", since_seq=seqs[-1])
        assert w_batch1["immediate_wakeup"] is True and w_batch1["parked"] is False
        assert w_batch1["delivered_event_seqs"] == seqs[:10]
        assert w_batch1["has_more"] is True
        assert w_batch1["next_unread_seq"] == seqs[10]

        # Crash before persisting receipt -> calling `wait` again still delivers earliest unread gap!
        w_retry = board.register_wait("w2")
        assert w_retry["delivered_event_seqs"] == seqs[:10]

        # Persist batch 1 (deduped) -> `last_acked_seq` advances to seqs[9].
        acked1 = board.acknowledge_events("w2", seqs[:10], message_id="msg-1", request_id="req-1")
        assert acked1 == seqs[9]
        # Duplicate ack is idempotent.
        assert board.acknowledge_events("w2", seqs[:10], message_id="msg-1", request_id="req-1") == seqs[9]

        # Batch 2 delivers seqs[10] (FULL untruncated body!) and seqs[11].
        w_batch2 = board.register_wait("w2")
        assert w_batch2["immediate_wakeup"] is True
        assert w_batch2["delivered_event_seqs"] == seqs[10:]
        assert w_batch2["events"][0]["detail"]["body"] == long_body
        assert w_batch2["has_more"] is False

        # Truncated preview ack MUST NOT advance `last_acked_seq` past seqs[10].
        assert board.acknowledge_events("w2", [seqs[11]], truncated_seqs=[seqs[10]]) == seqs[9]
        # Full ack of seqs[10] closes the gap and jumps contiguous upper bound to seqs[11]!
        assert board.acknowledge_events("w2", [seqs[10]], message_id="msg-2") == seqs[11]

        # Now `board wait` cleanly parks w2 in WAITING (and second call is idempotent no-op).
        w_park = board.register_wait("w2", reason="waiting for w1")
        assert w_park["parked"] is True and w_park["state"] == "waiting"
        w_park_dup = board.register_wait("w2", reason="still waiting")
        assert w_park_dup["already_waiting"] is True

        # Defense 2: commit a note BEFORE host thread enters wait_for_member_wakeup -> 0ms immediate wake!
        late_note = board.post_note("Microsecond window event", worker_id="w1")
        t0 = time.monotonic()
        res2 = board.wait_for_member_wakeup("w2", timeout=2.0)
        assert res2.woken is True and res2.reason == "board_event"
        assert late_note.event_seq in res2.delivered_event_seqs
        assert (time.monotonic() - t0) < 0.2
        board.acknowledge_events("w2", res2.delivered_event_seqs)

        # All-waiting deterministic single-member rotation + bounded deadlock cap (`max_all_waiting_nudges=3`).
        for wid in ("w1", "w2", "w3"):
            all_rel = [e.id for e in board.list_events() if e.id > 0]
            board.acknowledge_events(wid, all_rel)
        board.declare_ready("w3", summary="ready")
        board.register_wait("w1", reason="waiting on w2")
        board.register_wait("w2", reason="waiting on w1")

        # Nudge 1 -> w1; Nudge 2 -> w2 (rotation); Nudge 3 -> w1; 4th check -> deadlock_exceeded!
        b1 = board.check_and_break_all_waiting()
        assert b1["woken_worker"] == "w1" and b1["all_waiting_nudges"] == 1
        assert board.get_member("w2").state == MemberLogicalState.WAITING  # type: ignore[union-attr]
        assert board.get_member("w3").state == MemberLogicalState.READY  # type: ignore[union-attr]
        board.acknowledge_events("w1", [b1["event_seq"]])
        board.register_wait("w1", reason="still waiting")

        b2 = board.check_and_break_all_waiting()
        assert b2["woken_worker"] == "w2" and b2["all_waiting_nudges"] == 2
        board.acknowledge_events("w2", [b2["event_seq"]])
        board.register_wait("w2", reason="still waiting")

        b3 = board.check_and_break_all_waiting()
        assert b3["woken_worker"] == "w1" and b3["all_waiting_nudges"] == 3
        board.acknowledge_events("w1", [b3["event_seq"]])
        board.register_wait("w1", reason="still waiting")

        b4 = board.check_and_break_all_waiting()
        assert b4["deadlock_exceeded"] is True and b4["woken_worker"] is None
        assert not board.is_finalized()


def test_concurrent_wakeups_ready_isolation_and_20_round_ready_race(
    tmp_path: Path, built_board_binary: Path
) -> None:
    # Part A: Concurrent wakeup latency (<200ms) + ordinary publish does NOT wake READY peers.
    db_path = tmp_path / "wake" / BOARD_DB_FILENAME
    rpc_root = tmp_path / "wake-rpc"
    with (
        FreeCollabBoardService(db_path, worker_ids=("w1", "w2", "w3")) as board,
        PerWorkerBoardRpcPool(board, rpc_root, ("w1", "w2", "w3")) as pool,
    ):
        assert board.register_wait("w2", reason="waiting for API")["parked"] is True
        assert board.declare_ready("w3", summary="done")["role"] == "parked"

        w2_results: list[Any] = []
        w3_results: list[Any] = []
        stop_w3 = threading.Event()
        t_w2 = threading.Thread(target=lambda: w2_results.append(board.wait_for_member_wakeup("w2", timeout=3.0)))
        t_w3 = threading.Thread(
            target=lambda: w3_results.append(board.wait_for_member_wakeup("w3", timeout=3.0, stop_event=stop_w3))
        )
        t_w2.start()
        t_w3.start()
        time.sleep(0.05)

        t_note = time.monotonic()
        note_proc = _run_c11_board(
            built_board_binary,
            pool.socket_path_for("w1"),
            ["note", "API committed", "--json"],
            worker_id="w1",
        )
        assert note_proc.returncode == 0
        t_w2.join(timeout=2.0)
        wake_ms = (time.monotonic() - t_note) * 1000.0
        assert len(w2_results) == 1 and w2_results[0].woken is True and w2_results[0].reason == "board_event"
        assert wake_ms < 200.0, f"expected wakeup < 200ms, got {wake_ms:.1f}ms"

        # Ordinary trunk publish also does NOT wake READY w3.
        board.record_trunk_publish("w1", "pub:5", summary="Normal publish")
        time.sleep(0.1)
        assert t_w3.is_alive(), "READY peer w3 must not be woken by ordinary note or publish"

        # Explicit `board wake w3` wakes READY w3 in <200ms!
        t_wk = time.monotonic()
        wk_proc = _run_c11_board(
            built_board_binary,
            pool.socket_path_for("w1"),
            ["wake", "w3", "-m", "Need review", "--json"],
            worker_id="w1",
        )
        assert wk_proc.returncode == 0
        t_w3.join(timeout=2.0)
        wk_ms = (time.monotonic() - t_wk) * 1000.0
        assert len(w3_results) == 1 and w3_results[0].woken is True
        assert wk_ms < 200.0

    # Part B: 20 rounds of simultaneous barrier `board ready` by w2 & w3 over real UDS RPC -> strictly 1 verifier!
    for rnd in range(20):
        rdb = tmp_path / f"race_{rnd}" / BOARD_DB_FILENAME
        rrpc = tmp_path / f"race_rpc_{rnd}"
        with (
            FreeCollabBoardService(rdb, worker_ids=("w1", "w2", "w3"), initial_trunk_version=f"pub:{rnd}") as rboard,
            PerWorkerBoardRpcPool(rboard, rrpc, ("w1", "w2", "w3")) as rpool,
        ):
            assert rboard.declare_ready("w1")["role"] == "parked"
            barrier = threading.Barrier(2)

            def _call_ready(wid: str, b: threading.Barrier = barrier, p: PerWorkerBoardRpcPool = rpool) -> dict[str, Any]:
                b.wait(timeout=5.0)
                resp = _send_raw_rpc(
                    p.socket_path_for(wid),
                    {
                        "schema_version": RPC_SCHEMA_VERSION,
                        "argv": ["ready", "-m", f"race-{wid}", "--json"],
                        "cwd": "/app",
                        "worker_id": wid,
                    },
                )
                assert resp["exit_code"] == 0, resp
                return json.loads(resp["stdout"])

            with ThreadPoolExecutor(max_workers=2) as ex:
                f2 = ex.submit(_call_ready, "w2")
                f3 = ex.submit(_call_ready, "w3")
                res2, res3 = f2.result(timeout=5.0), f3.result(timeout=5.0)

            roles = sorted([res2["role"], res3["role"]])
            assert roles == ["parked", "verifier"], f"round {rnd}: split-brain roles {roles}"
            summary = rboard.summary()
            assert summary.global_phase == BoardGlobalPhase.VERIFYING
            assert summary.acceptance_epoch == 1
            assert summary.verifier_id in ("w2", "w3")


# ---------------------------------------------------------------------------
# Real Python-less Docker container (BusyBox) end-to-end verification + metrics
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_docker_image(PYTHONLESS_IMAGE), reason=f"Docker image {PYTHONLESS_IMAGE} unavailable")
def test_pythonless_container_free_collab_e2e_and_metrics(
    tmp_path: Path, built_board_binary: Path
) -> None:
    # 1. Prove container truly has NO python runtime.
    chk = subprocess.run(
        ["docker", "run", "--rm", PYTHONLESS_IMAGE, "sh", "-c", "command -v python3 || command -v python || echo NO_PYTHON"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert chk.stdout.strip() == "NO_PYTHON"

    run_dir = tmp_path / "TB4-R3-2.1-free-smoke-001"
    run_dir.mkdir(parents=True)
    db_path = run_dir / BOARD_DB_FILENAME
    rpc_root = tmp_path / "board-rpc"
    os.chmod(tmp_path, 0o755)
    rpc_root.mkdir()
    os.chmod(rpc_root, 0o755)

    with (
        FreeCollabBoardService(
            db_path,
            worker_ids=("w1", "w2", "w3"),
            run_id="TB4-R3-2.1-free-smoke-001",
            initial_trunk_version="pub:7",
        ) as board,
        PerWorkerBoardRpcPool(board, rpc_root, ("w1", "w2", "w3"), socket_mode=0o666) as pool,
    ):
        for wid in ("w1", "w2", "w3"):
            os.chmod(pool.worker_dir(wid), 0o777)

        def _exec_in_busybox(wid: str, script: str, *, env_worker: str | None = None) -> subprocess.CompletedProcess[str]:
            cmd = [
                "docker",
                "run",
                "--rm",
                "-v", f"{BUILD_DIR}:{CONTAINER_BIN_DIR}:ro",
                "-v", f"{pool.worker_dir(wid)}:{BOARD_RPC_DIR}",
                "-e", f"PF_WORKER_ID={env_worker if env_worker is not None else wid}",
                "-e", "PF_BOARD_PROTOCOL=free",
                PYTHONLESS_IMAGE,
                "sh",
                "-c",
                script,
            ]
            return subprocess.run(cmd, capture_output=True, text=True, check=False)

        # w1: version, help, bare status, hidden legacy command, spoof attempt, note, ready.
        w1_out = _exec_in_busybox(
            "w1",
            r"""
set -eu
B=/e2e_workspace/bin/board
echo "===VER==="
"$B" --version
echo "===HELP==="
"$B" --help
echo "===BARE==="
"$B"
echo "===LEGACY_ERR==="
"$B" claim t1 || echo "RC=$?"
echo "===SPOOF_ENV==="
PF_WORKER_ID=w2 "$B" ready --json || echo "RC=$?"
echo "===NOTE==="
"$B" note "Parser fix published on pub:7"
echo "===READY==="
"$B" ready -m "w1 deliverables published"
""",
        )
        assert w1_out.returncode == 0, f"w1 container failed:\n{w1_out.stdout}\n{w1_out.stderr}"
        assert "0.2.0" in w1_out.stdout
        assert "phase: running (step 1," in w1_out.stdout
        assert "error: unknown subcommand 'claim'" in w1_out.stdout
        assert "RC=2" in w1_out.stdout
        assert "worker_identity_mismatch" in w1_out.stdout
        assert "RC=1" in w1_out.stdout
        assert 'note: seq #' in w1_out.stdout
        assert "ready: w1 (parked" in w1_out.stdout

        # w2: wait hits w1's unread note immediately (no sleep), then declares ready.
        w2_out = _exec_in_busybox(
            "w2",
            r"""
set -eu
B=/e2e_workspace/bin/board
echo "===WAIT_HIT==="
"$B" wait -m "waiting for w1"
echo "===READY==="
"$B" ready -m "w2 verified unit tests"
""",
        )
        assert w2_out.returncode == 0, f"w2 container failed:\n{w2_out.stdout}\n{w2_out.stderr}"
        assert "wait: immediate_wakeup (working, 1 event(s))" in w2_out.stdout
        assert "Parser fix published on pub:7" in w2_out.stdout
        assert "ready: w2 (parked" in w2_out.stdout

        # w3: declares ready -> atomically wins epoch 1; wakes w1 (revokes epoch 1).
        w3_step1 = _exec_in_busybox(
            "w3",
            r"""
set -eu
B=/e2e_workspace/bin/board
echo "===READY_E1==="
"$B" ready -m "w3 ready"
echo "===WAKE_W1==="
"$B" wake w1 -m "Need one extra edge check"
""",
        )
        assert w3_step1.returncode == 0, f"w3 step1 failed:\n{w3_step1.stdout}\n{w3_step1.stderr}"
        assert "ready: w3 (verifying, epoch 1, bound_trunk pub:7)" in w3_step1.stdout
        assert "wake: w1 -> working" in w3_step1.stdout
        assert "revoked epoch 1" in w3_step1.stdout

        # w1 & w3 re-ready -> w3 wins epoch 2; stale epoch 1 rejected; epoch 2 finalizes + idempotent retry.
        assert _exec_in_busybox("w1", '/e2e_workspace/bin/board ready -m "edge check done"').returncode == 0
        w3_step2 = _exec_in_busybox(
            "w3",
            r"""
set -eu
B=/e2e_workspace/bin/board
echo "===READY_E2==="
"$B" ready -m "re-ready after check"
echo "===STALE_FIN==="
"$B" finalize --epoch 1 || echo "RC=$?"
echo "===FIN_E2==="
"$B" finalize --epoch 2 -m "All checks green on pub:7"
echo "===FIN_DUP==="
"$B" finalize --epoch 2 -m "Duplicate retry"
echo "===FINAL_STATUS==="
"$B" status
""",
        )
        assert w3_step2.returncode == 0, f"w3 step2 failed:\n{w3_step2.stdout}\n{w3_step2.stderr}"
        assert "ready: w3 (verifying, epoch 2, bound_trunk pub:7)" in w3_step2.stdout
        assert "stale acceptance epoch 1" in w3_step2.stdout
        assert "finalized: epoch 2 (by w3, trunk pub:7)" in w3_step2.stdout
        assert "finalized: epoch 2 already finalized" in w3_step2.stdout
        assert "phase: finalized" in w3_step2.stdout

    # Verify offline `load_collaboration_metrics` & `collect_summary_metrics` on `pf.board.v2` run_dir.
    run_state = RunState(
        run_id="TB4-R3-2.1-free-smoke-001",
        task_slug="synthetic-free-collab",
        arm=Arm.PF,
        mode=RunMode.FREE_COLLAB,
        status=RunStatus.COMPLETED,
        workers_count=3,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="298765a",
        board_protocol=str(BoardProtocol.FREE_COLLAB),
        board_phase=str(BoardGlobalPhase.FINALIZED),
        verifier_id="w3",
        acceptance_epoch=2,
        bound_trunk_version="pub:7",
    )
    (run_dir / RUN_STATE_FILENAME).write_text(run_state.to_json(), encoding="utf-8")

    offline_cm = load_collaboration_metrics(db_path)
    summary = collect_summary_metrics(run_dir)
    for cm in (offline_cm, summary.collaboration):
        assert cm.board_posts == 0
        assert cm.board_claims == 0
        assert cm.board_notes == 1
        assert cm.board_status_calls == 2
        assert cm.board_readies == 5
        assert cm.board_wakes == 1
        assert cm.board_finalize_attempts == 2
        assert cm.board_finalize_success == 1
        assert cm.verifier_assignments == 2
        assert cm.verifier_revocations == 1
    assert summary.cost_timing.avg_task_duration_ms is None
